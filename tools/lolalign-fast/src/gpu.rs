//! CUDA back end (cuda/lol_cuda.cu), loaded at run time with dlopen so the binary itself links only
//! libc/libm/libgcc_s. The GPU computes the alignment core of every pair (seed search, refinement, best seed);
//! the host finishes each pair with the shared C code (lol_post), so GPU and CPU results are identical.
//!
//! Library search: $LOLALIGN_CUDA_LIB (colon-separated), else next to the executable and in ../lib:
//! liblolalign_cuda.so (CUDA 13) first, then liblolalign_cuda_cu12.so (CUDA 12, for older drivers).

use crate::ffi::{self, Workspace};
use crate::output::Hit;
use crate::search::Job;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const RTLD_NOW: c_int = 2;
const LIB_CU13: &str = "liblolalign_cuda.so";
const LIB_CU12: &str = "liblolalign_cuda_cu12.so";
const ABI_VERSION: c_int = 2;
/// Pairs per GPU batch (bounds host/device buffers; the host finishes a batch while nothing else runs).
const BATCH_PAIRS: usize = 1 << 18;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[repr(C)]
struct LolGpuBatch {
    nchains: c_int,
    len: *const c_int,
    off: *const i64,
    nres: i64,
    x: *const f32,
    y: *const f32,
    z: *const f32,
    aa: *const u8,
    ss: *const u8,
    npairs: c_int,
    pq: *const c_int,
    pt: *const c_int,
    fl_off: *const i64,
    fl_total: i64,
    ps: *const f32,
    sd: *const f32,
    sdmax: c_int,
    fbpar: *const f32,
    multidomain: c_int,
    max_len: c_int,
    mem_budget: i64,
    out_f: *mut f32,
    out_al: *mut c_int,
    out_flags: *mut u8,
    kernel_ms: f64,
    ws_bytes: i64,
    slots: c_int,
    dev_bytes: i64,
}

type FnAbi = unsafe extern "C" fn() -> c_int;
type FnInfo = unsafe extern "C" fn(*mut c_char, c_int) -> c_int;
type FnErr = unsafe extern "C" fn() -> *const c_char;
type FnRun = unsafe extern "C" fn(*mut LolGpuBatch) -> c_int;

struct Lib {
    info: String,
    path: PathBuf,
    run: FnRun,
    err: FnErr,
}

fn dl_error() -> String {
    unsafe {
        let e = dlerror();
        if e.is_null() { "unknown dlerror".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() }
    }
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("missing symbol {}: {}", name, dl_error()));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

fn candidates() -> Vec<PathBuf> {
    if let Ok(p) = std::env::var("LOLALIGN_CUDA_LIB") {
        return p.split(':').filter(|s| !s.is_empty()).map(PathBuf::from).collect();
    }
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe().and_then(|e| e.canonicalize()) {
        if let Some(d) = exe.parent() {
            dirs.push(d.to_path_buf());
            dirs.push(d.join("../lib"));
        }
    }
    let mut out = Vec::new();
    for lib in [LIB_CU13, LIB_CU12] {
        for d in &dirs {
            out.push(d.join(lib));
        }
    }
    out
}

fn no_device_reason() -> Option<String> {
    if let Ok(v) = std::env::var("CUDA_VISIBLE_DEVICES") {
        let v = v.trim();
        if v.is_empty() || v == "-1" || v.eq_ignore_ascii_case("NoDevFiles") {
            return Some(format!("CUDA_VISIBLE_DEVICES={:?} hides every device", v));
        }
    }
    if !std::path::Path::new("/dev/nvidiactl").exists() {
        return Some("no NVIDIA driver (/dev/nvidiactl missing)".into());
    }
    None
}

fn open_one(path: &Path) -> Result<Lib, String> {
    let c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
    let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
    if h.is_null() {
        return Err(dl_error());
    }
    unsafe {
        let abi: FnAbi = sym(h, "lol_cuda_abi_version")?;
        if abi() != ABI_VERSION {
            return Err(format!("ABI version {} (want {})", abi(), ABI_VERSION));
        }
        let info: FnInfo = sym(h, "lol_cuda_info")?;
        let run: FnRun = sym(h, "lol_cuda_run")?;
        let err: FnErr = sym(h, "lol_cuda_last_error")?;
        let mut buf = vec![0 as c_char; 512];
        let n = info(buf.as_mut_ptr(), buf.len() as c_int);
        let s = CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned();
        if n <= 0 {
            return Err(s);
        }
        Ok(Lib { info: s, path: path.to_path_buf(), run, err })
    }
}

fn open() -> Result<Lib, String> {
    if let Some(why) = no_device_reason() {
        return Err(why);
    }
    let mut why = Vec::new();
    for p in candidates() {
        if !p.exists() {
            continue;
        }
        match open_one(&p) {
            Ok(l) => return Ok(l),
            Err(e) => why.push(format!("{}: {}", p.display(), e)),
        }
    }
    if why.is_empty() { Err("no CUDA library found next to the executable (set LOLALIGN_CUDA_LIB)".into()) } else { Err(why.join("; ")) }
}

/// Device self-test of the float-only expf/logf against the FP64 code; returns the number of mismatches.
pub fn selftest(n: i64) -> Result<i64, String> {
    let lib = open()?;
    let h = unsafe { dlopen(CString::new(lib.path.to_string_lossy().as_bytes()).unwrap().as_ptr(), RTLD_NOW) };
    let f: unsafe extern "C" fn(i64) -> i64 = unsafe { sym(h, "lol_cuda_selftest")? };
    let r = unsafe { f(n) };
    if r < 0 { Err(unsafe { CStr::from_ptr((lib.err)()).to_string_lossy().into_owned() }) } else { Ok(r) }
}

/// Runs the whole search on the GPU. Self pairs of a self-search are aligned like any other pair, as upstream does.
pub fn run(job: &Job, verbose: u32) -> Result<Vec<Vec<Hit>>, String> {
    let lib = open()?;
    if verbose >= 3 {
        eprintln!("lolalign-fast: GPU {} [{}]", lib.info, lib.path.display());
    }
    let nq = job.queries.len();
    // chains: queries, then targets (shared when searching a set against itself)
    let mut chains: Vec<&crate::prep::Prepared> = job.queries.iter().collect();
    let toff = if job.same_db { 0 } else { chains.extend(job.targets.iter()); nq };
    let mut len = Vec::with_capacity(chains.len());
    let mut off = Vec::with_capacity(chains.len());
    let (mut x, mut y, mut z, mut aa, mut ss) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for c in &chains {
        len.push(c.len as c_int);
        off.push(x.len() as i64);
        x.extend_from_slice(&c.x);
        y.extend_from_slice(&c.y);
        z.extend_from_slice(&c.z);
        aa.extend_from_slice(&c.aa);
        ss.extend_from_slice(&c.ss);
    }
    let max_len = chains.iter().map(|c| c.len).max().unwrap_or(1);
    let sdmax = 2 * max_len as c_int + 16;
    let mut ps = vec![0f32; 420 * 420];
    let mut sd = vec![0f32; 2 * sdmax as usize + 1];
    let mut fbpar = vec![0f32; 128];
    unsafe { ffi::lol_gpu_tables(ps.as_mut_ptr(), sd.as_mut_ptr(), sdmax, fbpar.as_mut_ptr()) };

    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for q in 0..nq {
        for t in 0..job.targets.len() {
            pairs.push((q as u32, t as u32));
        }
    }
    // Length classes: the device workspace of a batch is sized by its longest chain, so pairs are grouped by
    // max(qLen, tLen); short pairs then get many more resident warps. Inside a batch the costliest pairs go first.
    let lmax = |p: &(u32, u32)| job.queries[p.0 as usize].len.max(job.targets[p.1 as usize].len);
    let cost = |p: &(u32, u32)| job.queries[p.0 as usize].len * job.targets[p.1 as usize].len;
    pairs.sort_by(|a, b| lmax(b).cmp(&lmax(a)).then(a.cmp(b)));
    let mut batches: Vec<Vec<(u32, u32)>> = Vec::new();
    {
        let min_batch = 2048usize;
        let mut s = 0;
        while s < pairs.len() {
            let top = lmax(&pairs[s]);
            let mut e = s;
            while e < pairs.len() && e - s < BATCH_PAIRS && (lmax(&pairs[e]) * 5 >= top * 4 || e - s < min_batch) {
                e += 1;
            }
            // do not leave a tiny remainder
            if pairs.len() - e < min_batch / 2 && e - s + (pairs.len() - e) <= BATCH_PAIRS {
                e = pairs.len();
            }
            let mut b = pairs[s..e].to_vec();
            b.sort_by(|x, y| cost(y).cmp(&cost(x)).then(x.cmp(y)));
            batches.push(b);
            s = e;
        }
    }

    let mem_budget = std::env::var("LOLALIGN_GPU_MEM_MB").ok().and_then(|v| v.parse::<i64>().ok()).map(|m| m << 20).unwrap_or(0);
    let out: Mutex<Vec<Vec<Hit>>> = Mutex::new((0..nq).map(|_| Vec::new()).collect());
    let mut kernel_s = 0.0;
    let mut peak_dev: i64 = 0;
    let host = Host { lens_q: job.queries, lens_t: job.targets, toff, chains_len: &len, chains_off: &off, x: &x, y: &y, z: &z, aa: &aa, ss: &ss, ps: &ps, sd: &sd, sdmax, fbpar: &fbpar, md: job.multidomain, mem_budget };
    let mut prev: Option<(Vec<(u32, u32)>, Done)> = None;
    let fallback = AtomicUsize::new(0);
    for (bi, batch) in batches.iter().enumerate() {
        let res = std::thread::scope(|sc| {
            let gpu = sc.spawn(|| host.launch(&lib, batch));
            if let Some((pb, done)) = prev.take() {
                finish(job, &pb, &done, &out, &fallback);
            }
            gpu.join().unwrap()
        })?;
        kernel_s += res.kernel_ms / 1000.0;
        peak_dev = peak_dev.max(res.dev_bytes);
        if verbose >= 3 {
            let bl = batch.iter().map(&lmax).max().unwrap_or(0);
            eprintln!("lolalign-fast: GPU batch {} pairs={} maxlen={} kernel={:.3}s warps={} workspace={:.0} MiB",
                      bi, batch.len(), bl, res.kernel_ms / 1000.0, res.slots, res.ws_bytes as f64 / 1048576.0);
        }
        if std::env::var("LOLALIGN_GPU_PROF").is_ok() {
            print_prof(&lib);
        }
        prev = Some((batch.clone(), res));
    }
    if let Some((pb, done)) = prev.take() {
        finish(job, &pb, &done, &out, &fallback);
    }
    if verbose >= 3 {
        eprintln!("lolalign-fast: GPU kernel time {:.3}s, {} pairs recomputed on the CPU, peak device allocation {:.0} MiB",
                  kernel_s, fallback.load(Ordering::Relaxed), peak_dev as f64 / 1048576.0);
    }
    Ok(out.into_inner().unwrap())
}

/// Device results of one batch.
struct Done {
    out_f: Vec<f32>,
    out_al: Vec<c_int>,
    flags: Vec<u8>,
    fl_off: Vec<i64>,
    kernel_ms: f64,
    ws_bytes: i64,
    slots: c_int,
    dev_bytes: i64,
}

/// Host-side inputs shared by all batches.
struct Host<'a> {
    lens_q: &'a [crate::prep::Prepared],
    lens_t: &'a [crate::prep::Prepared],
    toff: usize,
    chains_len: &'a [c_int],
    chains_off: &'a [i64],
    x: &'a [f32],
    y: &'a [f32],
    z: &'a [f32],
    aa: &'a [u8],
    ss: &'a [u8],
    ps: &'a [f32],
    sd: &'a [f32],
    sdmax: c_int,
    fbpar: &'a [f32],
    md: bool,
    mem_budget: i64,
}

// raw pointers inside are only read during the call
unsafe impl Sync for Host<'_> {}
unsafe impl Sync for Lib {}

impl Host<'_> {
    fn launch(&self, lib: &Lib, batch: &[(u32, u32)]) -> Result<Done, String> {
        let n = batch.len();
        let pq: Vec<c_int> = batch.iter().map(|p| p.0 as c_int).collect();
        let pt: Vec<c_int> = batch.iter().map(|p| p.1 as c_int + self.toff as c_int).collect();
        let mut fl_off = Vec::with_capacity(n);
        let mut tot = 0i64;
        let mut max_len = 1;
        for p in batch {
            fl_off.push(tot);
            let (a, b) = (self.lens_q[p.0 as usize].len, self.lens_t[p.1 as usize].len);
            tot += (a + b) as i64;
            max_len = max_len.max(a).max(b);
        }
        let mut d = Done { out_f: vec![0f32; 3 * n], out_al: vec![0; n], flags: vec![0u8; tot.max(1) as usize], fl_off, kernel_ms: 0.0, ws_bytes: 0, slots: 0, dev_bytes: 0 };
        let mut b = LolGpuBatch {
            nchains: self.chains_len.len() as c_int,
            len: self.chains_len.as_ptr(),
            off: self.chains_off.as_ptr(),
            nres: self.x.len() as i64,
            x: self.x.as_ptr(),
            y: self.y.as_ptr(),
            z: self.z.as_ptr(),
            aa: self.aa.as_ptr(),
            ss: self.ss.as_ptr(),
            npairs: n as c_int,
            pq: pq.as_ptr(),
            pt: pt.as_ptr(),
            fl_off: d.fl_off.as_ptr(),
            fl_total: tot,
            ps: self.ps.as_ptr(),
            sd: self.sd.as_ptr(),
            sdmax: self.sdmax,
            fbpar: self.fbpar.as_ptr(),
            multidomain: self.md as c_int,
            max_len: max_len as c_int,
            mem_budget: self.mem_budget,
            out_f: d.out_f.as_mut_ptr(),
            out_al: d.out_al.as_mut_ptr(),
            out_flags: d.flags.as_mut_ptr(),
            kernel_ms: 0.0,
            ws_bytes: 0,
            slots: 0,
            dev_bytes: 0,
        };
        let rc = unsafe { (lib.run)(&mut b) };
        if rc != 0 {
            return Err(unsafe { CStr::from_ptr((lib.err)()).to_string_lossy().into_owned() });
        }
        d.kernel_ms = b.kernel_ms;
        d.ws_bytes = b.ws_bytes;
        d.slots = b.slots;
        d.dev_bytes = b.dev_bytes;
        Ok(d)
    }
}

fn print_prof(lib: &Lib) {
    unsafe {
        let h = dlopen(CString::new(lib.path.to_string_lossy().as_bytes()).unwrap().as_ptr(), RTLD_NOW);
        if let Ok(f) = sym::<unsafe extern "C" fn(*mut u64)>(h, "lol_cuda_prof") {
            let mut pr = [0u64; 32];
            f(pr.as_mut_ptr());
            let tot: u64 = pr[..8].iter().sum();
            eprintln!("lolalign-fast: GPU flags: posterior NaN {} forward NaN {} retries exhausted {}", pr[24], pr[25], pr[26]);
            pr[24] = 0; pr[25] = 0; pr[26] = 0;
            eprint!("lolalign-fast: GPU phases (share of warp clocks):");
            for (k, v) in pr.iter().enumerate() {
                if *v > 0 {
                    eprint!(" {}:{:.3}", k, *v as f64 / tot.max(1) as f64);
                }
            }
            eprintln!();
            if pr[27] > 0 {
                eprintln!("lolalign-fast: sweep wall cycles per row-step per warp {:.0} (row-steps {})", pr[11] as f64 / pr[27] as f64, pr[27]);
            }
            if pr[20] > 0 {
                eprintln!("lolalign-fast: pass lane utilisation {:.3}, real columns per active chain-row {:.2}",
                          pr[21] as f64 / pr[20] as f64, pr[22] as f64 / pr[21].max(1) as f64);
            }
        }
    }
}

/// Host finish of one batch (lol_post), grouped by query with one workspace per thread.
fn finish(job: &Job, batch: &[(u32, u32)], d: &Done, out: &Mutex<Vec<Vec<Hit>>>, fallback: &AtomicUsize) {
    let n = batch.len();
    let max_len = job.queries.iter().chain(job.targets.iter()).map(|p| p.len).max().unwrap_or(1);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&k| (batch[k].0, batch[k].1));
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut s = 0;
    while s < n {
        let mut e = s;
        while e < n && batch[order[e]].0 == batch[order[s]].0 && e - s < 256 {
            e += 1;
        }
        groups.push((s, e));
        s = e;
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..job.threads.max(1).min(groups.len().max(1)) {
            sc.spawn(|| {
                let mut ws = Workspace::new(max_len);
                let mut buf = vec![0u8; 2 * max_len + 16];
                let mut local: Vec<(usize, Vec<Hit>)> = Vec::new();
                loop {
                    let g = next.fetch_add(1, Ordering::Relaxed);
                    if g >= groups.len() {
                        break;
                    }
                    let (gs, ge) = groups[g];
                    let qi = batch[order[gs]].0 as usize;
                    let q = &job.queries[qi];
                    ws.set_query(&q.chain(), job.multidomain);
                    let mut hits = Vec::with_capacity(ge - gs);
                    for &k in &order[gs..ge] {
                        let ti = batch[k].1 as usize;
                        let t = &job.targets[ti];
                        let fo = d.fl_off[k] as usize;
                        let aqf = &d.flags[fo..fo + q.len];
                        let atf = &d.flags[fo + q.len..fo + q.len + t.len];
                        let raw = [d.out_f[3 * k], d.out_f[3 * k + 1], d.out_f[3 * k + 2]];
                        let cig = if job.want_cigar { Some(&mut buf[..]) } else { None };
                        let r = if d.out_al[k] < 0 {
                            // pathological numerics flagged by the kernel: exact CPU engine
                            fallback.fetch_add(1, Ordering::Relaxed);
                            ws.align(&t.chain(), job.multidomain, cig)
                        } else {
                            ws.post(&t.chain(), job.multidomain, aqf, atf, d.out_al[k], raw, cig)
                        };
                        hits.push(Hit {
                            target: ti as u32,
                            eval: r.eval,
                            score: r.score,
                            seqid: r.seqid,
                            qstart: r.qstart,
                            qend: r.qend,
                            tstart: r.tstart,
                            tend: r.tend,
                            cigar: if job.want_cigar { buf[..r.cigar_len as usize].to_vec() } else { Vec::new() },
                        });
                    }
                    local.push((qi, hits));
                }
                let mut o = out.lock().unwrap();
                for (qi, h) in local {
                    o[qi].extend(h);
                }
            });
        }
    });
}
