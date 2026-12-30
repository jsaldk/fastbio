//! dlopen-based Dual CUDA 13 / CUDA 12 GPU backend for foldseek-fast v0.3.0.
//! Links zero CUDA libraries at build time; probes libfoldseek_fast_cuda.so (CU13)
//! then libfoldseek_fast_cuda_cu12.so (CU12), falling back seamlessly to CPU if unavailable.

use crate::align::{compute_cov, passes_cov, score_to_stats, AlignParams, SwEnd};
use crate::fsdb::StructDb;
use crate::matrix::{SubMatrix, ALPH};
use crate::prefilter::{cmp_pref_hits, PrefHit, PrefParams, UngappedProfile};
use crate::tmscore::{tm_d0, QueryLddtIndex};
use crate::util::{effective_threads, par_for, par_map, prof_enabled, SendPtr};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
const CUDA_ERROR_NO_DEVICE: i32 = 100;
const SHIM_CU13: &str = "libfoldseek_fast_cuda.so";
const SHIM_CU12: &str = "libfoldseek_fast_cuda_cu12.so";
const KS: [u32; 6] = [2, 4, 6, 8, 12, 16];
const WARPS: u32 = 8;
const TB_WARPS: u32 = 4;
const LDDT_WARPS: u32 = 4;
const PAD_CODE: u8 = 21;

type FnOpen = unsafe extern "C" fn(*mut c_char, c_int) -> c_int;
type FnStr = unsafe extern "C" fn(c_int) -> *const c_char;
type FnFlavor = unsafe extern "C" fn() -> *const c_char;
type FnInt = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnInfo = unsafe extern "C" fn(
    c_int,
    *mut c_char,
    c_int,
    *mut usize,
    *mut c_int,
    *mut c_int,
    *mut c_int,
    *mut c_int,
    *mut c_int,
) -> c_int;
type FnInitDev = unsafe extern "C" fn(c_int) -> c_int;
type FnFunc = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type FnAlloc = unsafe extern "C" fn(*mut u64, usize) -> c_int;
type FnFree = unsafe extern "C" fn(u64) -> c_int;
type FnHtoD = unsafe extern "C" fn(u64, *const c_void, usize) -> c_int;
type FnDtoH = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
type FnMemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type FnSync = unsafe extern "C" fn() -> c_int;
type FnLaunch = unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut *mut c_void) -> c_int;

#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    pub flavor: String,
    pub lib: PathBuf,
    pub driver_version: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sms: i32,
    pub mem_total: usize,
}

struct Shim {
    handle: *mut c_void,
    flavor: String,
    error_string: FnStr,
    init_device: FnInitDev,
    function: FnFunc,
    alloc: FnAlloc,
    free: FnFree,
    htod: FnHtoD,
    dtoh: FnDtoH,
    mem_info: FnMemInfo,
    sync: FnSync,
    launch: FnLaunch,
    driver_version: FnInt,
    device_count: FnInt,
    device_info: FnInfo,
}

unsafe impl Send for Shim {}
unsafe impl Sync for Shim {}

impl Shim {
    fn err(&self, code: i32) -> String {
        let s = unsafe { CStr::from_ptr((self.error_string)(code)) };
        format!("CUDA error {code} ({})", s.to_string_lossy())
    }
    fn check(&self, code: i32, what: &str) -> Result<(), String> {
        if code == 0 {
            Ok(())
        } else {
            Err(format!("{what}: {}", self.err(code)))
        }
    }
}

struct Gpu {
    shim: Shim,
    info: GpuInfo,
}

struct DevBuf<'a> {
    shim: &'a Shim,
    ptr: u64,
    bytes: usize,
}

impl<'a> Drop for DevBuf<'a> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.shim.free)(self.ptr);
            }
        }
    }
}

impl Gpu {
    fn alloc(&self, bytes: usize) -> Result<DevBuf<'_>, String> {
        let mut ptr = 0u64;
        let rc = unsafe { (self.shim.alloc)(&mut ptr, bytes.max(1)) };
        self.shim.check(rc, "cuMemAlloc")?;
        Ok(DevBuf { shim: &self.shim, ptr, bytes })
    }

    fn upload<T>(&self, data: &[T]) -> Result<DevBuf<'_>, String> {
        let bytes = std::mem::size_of_val(data);
        let buf = self.alloc(bytes.max(1))?;
        if bytes > 0 {
            let rc = unsafe { (self.shim.htod)(buf.ptr, data.as_ptr() as *const c_void, bytes) };
            self.shim.check(rc, "cuMemcpyHtoD")?;
        }
        Ok(buf)
    }

    fn download<T>(&self, buf: &DevBuf<'_>, out: &mut [T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(out);
        debug_assert!(bytes <= buf.bytes);
        if bytes > 0 {
            let rc = unsafe { (self.shim.dtoh)(out.as_mut_ptr() as *mut c_void, buf.ptr, bytes) };
            self.shim.check(rc, "cuMemcpyDtoH")?;
        }
        Ok(())
    }

    fn mem_free(&self) -> Result<usize, String> {
        let (mut free, mut total) = (0usize, 0usize);
        let rc = unsafe { (self.shim.mem_info)(&mut free, &mut total) };
        self.shim.check(rc, "cuMemGetInfo")?;
        Ok(free)
    }

    fn function(&self, name: &str) -> Result<*mut c_void, String> {
        let c = CString::new(name).unwrap();
        let mut f = std::ptr::null_mut();
        let rc = unsafe { (self.shim.function)(c.as_ptr(), &mut f) };
        self.shim.check(rc, name)?;
        Ok(f)
    }

    fn launch<T>(&self, f: *mut c_void, grid: (u32, u32), block: u32, args: &T, what: &str) -> Result<(), String> {
        let mut ptr = args as *const T as *mut c_void;
        let rc = unsafe { (self.shim.launch)(f, grid.0, grid.1, 1, block, 1, 1, 0, &mut ptr) };
        self.shim.check(rc, what)
    }

    fn sync(&self, what: &str) -> Result<(), String> {
        let rc = unsafe { (self.shim.sync)() };
        self.shim.check(rc, what)
    }
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("shim lacks symbol {name}"));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

unsafe fn open_shim(path: &Path) -> Result<Shim, String> {
    let c = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| "bad shim path".to_string())?;
    let h = dlopen(c.as_ptr(), RTLD_NOW);
    if h.is_null() {
        let e = dlerror();
        let msg = if e.is_null() { "unknown".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() };
        return Err(format!("cannot load {}: {msg}", path.display()));
    }
    let r = (|| -> Result<Shim, String> {
        let flavor: FnFlavor = sym(h, "fsf_cuda_flavor")?;
        Ok(Shim {
            handle: h,
            flavor: CStr::from_ptr(flavor()).to_string_lossy().into_owned(),
            error_string: sym(h, "fsf_cuda_error_string")?,
            init_device: sym(h, "fsf_cuda_init_device")?,
            function: sym(h, "fsf_cuda_function")?,
            alloc: sym(h, "fsf_cuda_alloc")?,
            free: sym(h, "fsf_cuda_free")?,
            htod: sym(h, "fsf_cuda_htod")?,
            dtoh: sym(h, "fsf_cuda_dtoh")?,
            mem_info: sym(h, "fsf_cuda_mem_info")?,
            sync: sym(h, "fsf_cuda_sync")?,
            launch: sym(h, "fsf_cuda_launch")?,
            driver_version: sym(h, "fsf_cuda_driver_version")?,
            device_count: sym(h, "fsf_cuda_device_count")?,
            device_info: sym(h, "fsf_cuda_device_info")?,
        })
    })();
    if r.is_err() {
        dlclose(h);
    }
    r
}

fn shim_candidates() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("FOLDSEEK_FAST_CUDA_LIB") {
        if !p.is_empty() {
            return vec![PathBuf::from(p)];
        }
    }
    let mut out = Vec::new();
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.to_path_buf())) {
        for d in [dir.join("..").join("lib"), dir.clone(), dir.join("lib")] {
            for name in [SHIM_CU13, SHIM_CU12] {
                let p = d.join(name);
                if p.is_file() {
                    out.push(p);
                }
            }
        }
    }
    out
}

static GPU_STATE: OnceLock<Result<Mutex<Gpu>, String>> = OnceLock::new();

fn probe_gpu() -> Result<Mutex<Gpu>, String> {
    let cands = shim_candidates();
    if cands.is_empty() {
        return Err("no CUDA shim library found alongside executable".into());
    }
    let mut reasons = Vec::new();
    for path in cands {
        unsafe {
            let shim = match open_shim(&path) {
                Ok(s) => s,
                Err(e) => {
                    reasons.push(e);
                    continue;
                }
            };
            let open: FnOpen = match sym(shim.handle, "fsf_cuda_open") {
                Ok(f) => f,
                Err(e) => {
                    reasons.push(e);
                    continue;
                }
            };
            let mut ebuf = [0 as c_char; 512];
            let rc = open(ebuf.as_mut_ptr(), ebuf.len() as c_int);
            if rc != 0 {
                let msg = CStr::from_ptr(ebuf.as_ptr()).to_string_lossy().into_owned();
                if rc == -1 || rc == CUDA_ERROR_NO_DEVICE {
                    return Err(msg);
                }
                reasons.push(format!("{}: {msg}", path.display()));
                continue;
            }
            let (mut drv, mut n) = (0, 0);
            if (shim.driver_version)(&mut drv) != 0 || (shim.device_count)(&mut n) != 0 || n == 0 {
                return Err("no visible CUDA device".into());
            }
            if shim.flavor == "cu13" && drv < 13000 {
                reasons.push(format!("driver CUDA {}.{} < 13, skipping {}", drv / 1000, (drv % 1000) / 10, path.display()));
                continue;
            }
            let rc = (shim.init_device)(0);
            if rc != 0 {
                reasons.push(format!("{}: module load failed: {}", path.display(), shim.err(rc)));
                continue;
            }
            let mut name = [0 as c_char; 256];
            let (mut mem, mut maj, mut min, mut sms, mut clk, mut bus) = (0usize, 0, 0, 0, 0, 0);
            let rc = (shim.device_info)(0, name.as_mut_ptr(), 256, &mut mem, &mut maj, &mut min, &mut sms, &mut clk, &mut bus);
            if rc != 0 {
                reasons.push(format!("device info failed: {}", shim.err(rc)));
                continue;
            }
            let info = GpuInfo {
                name: CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(),
                flavor: shim.flavor.clone(),
                lib: path,
                driver_version: drv,
                cc_major: maj,
                cc_minor: min,
                sms,
                mem_total: mem,
            };
            return Ok(Mutex::new(Gpu { shim, info }));
        }
    }
    Err(reasons.join("; "))
}

pub fn gpu_available() -> Option<GpuInfo> {
    match GPU_STATE.get_or_init(probe_gpu) {
        Ok(m) => Some(m.lock().unwrap().info.clone()),
        Err(_) => None,
    }
}

pub fn gpu_probe_error() -> String {
    match GPU_STATE.get_or_init(probe_gpu) {
        Ok(_) => String::new(),
        Err(e) => e.clone(),
    }
}

// ==================== 1. GPU Ungapped 3Di Prefilter ====================

#[repr(C)]
struct UngappedArgs {
    tres: u64,
    toff: u64,
    tlen: u64,
    tkey: u64,
    nt: u32,
    qprof: u64,
    qprof_off: u64,
    qlen: u64,
    qcap: u64,
    tile_start: u32,
    first_tile: u32,
    last_tile: u32,
    bnd: u64,
    scores: u64,
    score_stride: u64,
}

#[repr(C)]
struct SelectArgs {
    scores: u64,
    score_stride: u64,
    nkeys: u32,
    tlen_by_key: u64,
    qlen: u64,
    qkey: u64,
    same_db: u32,
    min_score: i32,
    cov_thr: f32,
    cov_mode: i32,
    max_seqs: u32,
    out_key: u64,
    out_score: u64,
    out_count: u64,
}

fn choose_k(qlen: usize) -> (u32, u32) {
    if qlen > 64 * 16 {
        return (16, qlen.div_ceil(64 * 16) as u32);
    }
    let mut best = (KS[0], 1u32, u64::MAX);
    for &k in &KS {
        let tiles = qlen.div_ceil(64 * k as usize).max(1) as u32;
        let cost = tiles as u64 * (2 * k as u64 + 10);
        if cost < best.2 {
            best = (k, tiles, cost);
        }
    }
    (best.0, best.1)
}

pub fn gpu_ungapped_prefilter(q: &StructDb, t: &StructDb, p: &PrefParams) -> Result<Vec<Vec<PrefHit>>, String> {
    let lock = GPU_STATE.get_or_init(probe_gpu).as_ref().map_err(|e| e.clone())?;
    let g = lock.lock().unwrap();
    let nq = q.n();
    let nt = t.n();
    let mut out = vec![Vec::new(); nq];
    if nq == 0 || nt == 0 {
        return Ok(out);
    }
    let m = SubMatrix::mat3di(2.0);
    let threads = effective_threads(p.threads);

    let tp0 = std::time::Instant::now();
    let mut order: Vec<u32> = (0..nt as u32).collect();
    order.sort_unstable_by_key(|&i| (std::cmp::Reverse(t.len[i as usize]), i));

    let mut toff = Vec::with_capacity(nt);
    let mut tlenp = Vec::with_capacity(nt);
    let mut total_words = 0usize;
    for &i in &order {
        let lp = (t.len[i as usize] as usize).div_ceil(4) * 4;
        toff.push(total_words as u32);
        tlenp.push(lp as u32);
        total_words += lp / 4;
    }
    let mut words = vec![0u32; total_words + 1];
    let wp = SendPtr(words.as_mut_ptr());
    par_for(nt, threads, 256, |_, idx| {
        let wp = &wp;
        let ti = order[idx] as usize;
        let s = t.ss(ti);
        let nw = (tlenp[idx] / 4) as usize;
        let base = toff[idx] as usize;
        for c in 0..nw {
            let mut w = 0u32;
            for b in 0..4 {
                let r = s.get(c * 4 + b).copied().unwrap_or(PAD_CODE);
                w |= (r as u32) << (8 * b);
            }
            unsafe { *wp.0.add(base + c) = w };
        }
    });

    let d_tres = g.upload(&words)?;
    let d_toff = g.upload(&toff)?;
    let d_tlen = g.upload(&tlenp)?;
    let d_tkey = g.upload(&order)?;
    let d_tlen_key = g.upload(&t.len)?;
    let total_res = words.len() * 4;
    drop(words);
    let tp_pack = tp0.elapsed();

    let f_sel = g.function("fsf_select_topk")?;
    let mut f_k = Vec::new();
    for k in KS {
        f_k.push((k, g.function(&format!("fsf_ungapped_k{k}"))?));
    }

    let kseq = p.max_seqs.min(nt) as u32;
    let free = g.mem_free()?;
    let per_query = nt + kseq as usize * 5 + 64;
    let budget = (free / 3).min(512usize << 20);
    // Clamp bmax strictly to nq so small query sets never over-allocate gigabytes of VRAM
    let bmax = (budget / per_query.max(1)).clamp(1, 65535).min(nq);
    let d_scores = g.alloc(bmax * nt)?;
    let d_okey = g.alloc(bmax * kseq.max(1) as usize * 4)?;
    let d_oscore = g.alloc(bmax * kseq.max(1) as usize)?;
    let d_ocount = g.alloc(bmax * 4)?;
    let mut d_bnd = None;

    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); KS.len()];
    let mut long: Vec<usize> = Vec::new();
    for qi in 0..nq {
        let (k, tiles) = choose_k(q.len[qi] as usize);
        if tiles > 1 {
            long.push(qi);
        } else {
            groups[KS.iter().position(|&x| x == k).unwrap()].push(qi);
        }
    }
    let mut batches: Vec<(u32, u32, Vec<usize>)> = Vec::new();
    for (gi, list) in groups.into_iter().enumerate() {
        for chunk in list.chunks(bmax) {
            batches.push((KS[gi], 1, chunk.to_vec()));
        }
    }
    for qi in long {
        let (k, tiles) = choose_k(q.len[qi] as usize);
        batches.push((k, tiles, vec![qi]));
    }

    let sms = g.info.sms.max(1) as usize;
    for (k, tiles, qs) in batches {
        let b = qs.len();
        let profs: Vec<(Vec<i8>, u8)> = par_map(b, threads, 4, |_, i| {
            let pr = UngappedProfile::new(q.ss(qs[i]), &m, p.comp_bias_corr, p.comp_bias_corr_scale);
            let s: Vec<i8> = pr.lin.iter().map(|&v| (v as i32 - pr.bias as i32) as i8).collect();
            (s, pr.cap)
        });
        let mut qprof: Vec<i8> = Vec::new();
        let mut qoff: Vec<u64> = Vec::with_capacity(b);
        let mut qcap: Vec<u8> = Vec::with_capacity(b);
        for (s, cap) in &profs {
            qoff.push(qprof.len() as u64);
            qprof.extend_from_slice(s);
            qcap.push(*cap);
        }
        qprof.push(0);
        let qlen: Vec<u32> = qs.iter().map(|&i| q.len[i]).collect();
        let qkey: Vec<u32> = qs.iter().map(|&i| i as u32).collect();
        let d_qprof = g.upload(&qprof)?;
        let d_qoff = g.upload(&qoff)?;
        let d_qlen = g.upload(&qlen)?;
        let d_qcap = g.upload(&qcap)?;
        let d_qkey = g.upload(&qkey)?;
        if tiles > 1 && d_bnd.is_none() {
            d_bnd = Some(g.alloc(total_res * 2)?);
        }
        let f = f_k.iter().find(|(kk, _)| *kk == k).unwrap().1;
        let gx = sms.saturating_mul(16).div_ceil(b).clamp(1, nt.div_ceil(WARPS as usize)) as u32;
        for tile in 0..tiles {
            let args = UngappedArgs {
                tres: d_tres.ptr,
                toff: d_toff.ptr,
                tlen: d_tlen.ptr,
                tkey: d_tkey.ptr,
                nt: nt as u32,
                qprof: d_qprof.ptr,
                qprof_off: d_qoff.ptr,
                qlen: d_qlen.ptr,
                qcap: d_qcap.ptr,
                tile_start: tile * 64 * k,
                first_tile: (tile == 0) as u32,
                last_tile: (tile + 1 == tiles) as u32,
                bnd: if tiles > 1 { d_bnd.as_ref().unwrap().ptr } else { 0 },
                scores: d_scores.ptr,
                score_stride: nt as u64,
            };
            g.launch(f, (gx, b as u32), WARPS * 32, &args, "fsf_ungapped")?;
        }
        let sargs = SelectArgs {
            scores: d_scores.ptr,
            score_stride: nt as u64,
            nkeys: nt as u32,
            tlen_by_key: d_tlen_key.ptr,
            qlen: d_qlen.ptr,
            qkey: d_qkey.ptr,
            same_db: p.same_db as u32,
            min_score: p.min_ungapped_score,
            cov_thr: p.cov,
            cov_mode: p.cov_mode as i32,
            max_seqs: kseq,
            out_key: d_okey.ptr,
            out_score: d_oscore.ptr,
            out_count: d_ocount.ptr,
        };
        g.launch(f_sel, (b as u32, 1), 1024, &sargs, "fsf_select_topk")?;
        g.sync("gpu prefilter")?;

        let mut cnt = vec![0u32; b];
        let mut keys = vec![0u32; b * kseq as usize];
        let mut scs = vec![0u8; b * kseq as usize];
        g.download(&d_ocount, &mut cnt)?;
        g.download(&d_okey, &mut keys)?;
        g.download(&d_oscore, &mut scs)?;
        for (i, &qi) in qs.iter().enumerate() {
            let c = cnt[i] as usize;
            let base = i * kseq as usize;
            let mut v: Vec<PrefHit> = (0..c)
                .map(|j| PrefHit {
                    target: keys[base + j],
                    score: scs[base + j] as i32,
                    diag: 0,
                })
                .collect();
            v.sort_unstable_by(cmp_pref_hits);
            out[qi] = v;
        }
    }
    if prof_enabled() {
        eprintln!(
            "[PROF]   gpu_ungapped nq={} nt={} bmax={} pack+up={:.3}s kern+dl={:.3}s",
            nq,
            nt,
            bmax,
            tp_pack.as_secs_f64(),
            (tp0.elapsed() - tp_pack).as_secs_f64()
        );
    }
    Ok(out)
}

// ==================== 2. Full GPU Stage 2 Engine (Fwd SW + Rev SW + Traceback + LDDT + TM) ====================

#[repr(C)]
struct SwFwdArgs {
    q_ss: u64,
    q_aa: u64,
    q_cb: u64,
    q_off: u64,
    q_len: u64,
    t_ss: u64,
    t_aa: u64,
    t_off: u64,
    t_len: u64,
    mat_ss: u64,
    mat_aa: u64,
    pair_q: u64,
    pair_t: u64,
    pair_out: u64,
    n_pairs: u32,
    gap_open: i32,
    gap_extend: i32,
    dual: i32,
    bnd_hf: u64,
    bnd_stride: u32,
    out_score: u64,
    out_qend: u64,
    out_tend: u64,
}

#[repr(C)]
struct SwRevArgs {
    q_ss: u64,
    q_aa: u64,
    q_cb: u64,
    q_off: u64,
    t_ss: u64,
    t_aa: u64,
    t_off: u64,
    mat_ss: u64,
    mat_aa: u64,
    pair_q: u64,
    pair_t: u64,
    pair_qend: u64,
    pair_tend: u64,
    pair_tscore: u64,
    pair_out: u64,
    n_pairs: u32,
    gap_open: i32,
    gap_extend: i32,
    dual: i32,
    bnd_hf: u64,
    bnd_stride: u32,
    out_qstart: u64,
    out_tstart: u64,
}

#[repr(C)]
struct TracebackArgs {
    q_ss: u64,
    q_aa: u64,
    q_cb: u64,
    q_off: u64,
    t_ss: u64,
    t_aa: u64,
    t_off: u64,
    mat_ss: u64,
    mat_aa: u64,
    pair_q: u64,
    pair_t: u64,
    pair_qs: u64,
    pair_qe: u64,
    pair_ts: u64,
    pair_te: u64,
    pair_tscore: u64,
    pair_out: u64,
    pair_aln_off: u64,
    pair_ops_off: u64,
    n_pairs: u32,
    gap_open: i32,
    gap_extend: i32,
    dual: i32,
    dir_buf: u64,
    dir_slot_bytes: u32,
    ops_scratch: u64,
    max_ops: u32,
    out_status: u64,
    out_alnlen: u64,
    out_nident: u64,
    out_mismatch: u64,
    out_gapopen: u64,
    out_npairs: u64,
    out_pq: u64,
    out_pt: u64,
    out_ops: u64,
}

#[repr(C)]
struct LddtBatchArgs {
    q_lddt_off: u64,
    q_lddt_nbr_j: u64,
    q_lddt_nbr_d: u64,
    q_off_base: u64,
    q_nbr_base: u64,
    q_len: u64,
    t_ca: u64,
    t_ca_off: u64,
    t_ca_len: u64,
    pair_q: u64,
    pair_tc: u64,
    pair_aln_off: u64,
    pair_npairs: u64,
    aln_pq: u64,
    aln_pt: u64,
    pair_out: u64,
    n_pairs: u32,
    out_lddt: u64,
}

#[repr(C)]
struct TmBatchArgs {
    q_ca: u64,
    q_ca_off: u64,
    q_len: u64,
    t_ca: u64,
    t_ca_off: u64,
    t_ca_len: u64,
    d0_table: u64,
    d0_table_len: u32,
    pair_q: u64,
    pair_tc: u64,
    pair_aln_off: u64,
    pair_npairs: u64,
    aln_pq: u64,
    aln_pt: u64,
    pair_out: u64,
    n_pairs: u32,
    out_alntm: u64,
    out_qtm: u64,
    out_ttm: u64,
    out_rmsd: u64,
}

/// Compact per-surviving-pair GPU Stage 2 results (allocated only for E-value passing pairs).
#[derive(Clone, Copy, Debug)]
pub struct GpuExtraRes {
    pub bits: i32,
    pub evalue: f64,
    pub prob: f64,
    pub has_rev: bool,
    pub q_start: u32,
    pub t_start: u32,
    pub has_tb: bool,
    pub alnlen: u32,
    pub nident: u32,
    pub mismatch: u32,
    pub gapopen: u32,
    pub has_tm: bool,
    pub alntm: f32,
    pub qtm: f32,
    pub ttm: f32,
    pub rmsd: f32,
    pub has_lddt: bool,
    pub lddt: f32,
    pub ops_off: u64,
}

pub struct GpuStage2Batch {
    pub fwd: Vec<SwEnd>,
    pub extra_idx: Vec<u32>, // u32::MAX if rejected/self, else index into `extra`
    pub extra: Vec<GpuExtraRes>,
    pub ops_buf: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_align_stage2(
    q: &StructDb,
    t: &StructDb,
    pref: &[Vec<PrefHit>],
    q_cbs: &[Vec<i16>],
    mat_ss: &SubMatrix,
    mat_aa: &SubMatrix,
    dual: bool,
    go: i32,
    ge: i32,
    p: &AlignParams,
    need_trace: bool,
    need_metrics: bool,
) -> Result<GpuStage2Batch, String> {
    let total_pairs: usize = pref.iter().map(|v| v.len()).sum();
    if total_pairs == 0 {
        return Ok(GpuStage2Batch {
            fwd: Vec::new(),
            extra_idx: Vec::new(),
            extra: Vec::new(),
            ops_buf: Vec::new(),
        });
    }
    let t0 = std::time::Instant::now();
    let lock = GPU_STATE.get_or_init(probe_gpu).as_ref().map_err(|e| e.clone())?;
    let g = lock.lock().unwrap();

    let f_fwd = g.function("fsf_sw_fwd_128")?;
    let f_rev = g.function("fsf_sw_rev_128")?;
    let f_tb = g.function("fsf_banded_traceback")?;
    let f_lddt = g.function("fsf_lddt_batch")?;
    let f_tm = g.function("fsf_tm_batch")?;

    let threads = effective_threads(p.threads);
    let nq = q.n();
    let nt = t.n();
    let same_ptr = std::ptr::eq(q, t);

    // Upload sequence/matrix buffers ONCE for all Stage 2 kernels
    let mut flat_cb = vec![0i16; q.total_residues().max(1)];
    for (qi, cb) in q_cbs.iter().enumerate() {
        let o = q.off[qi];
        flat_cb[o..o + cb.len()].copy_from_slice(cb);
    }
    let q_off64: Vec<u64> = q.off.iter().map(|&o| o as u64).collect();
    let d_qss = g.upload(&q.ss_enc)?;
    let d_qaa = g.upload(&q.aa_enc)?;
    let d_qcb = g.upload(&flat_cb)?;
    let d_qoff = g.upload(&q_off64)?;
    let d_qlen = g.upload(&q.len)?;

    let t_bufs = if same_ptr {
        None
    } else {
        let t_off64: Vec<u64> = t.off.iter().map(|&o| o as u64).collect();
        Some((
            g.upload(&t.ss_enc)?,
            g.upload(&t.aa_enc)?,
            g.upload(&t_off64)?,
            g.upload(&t.len)?,
        ))
    };
    let (d_tss_ptr, d_taa_ptr, d_toff_ptr, d_tlen_ptr) = match &t_bufs {
        Some((s, a, o, l)) => (s.ptr, a.ptr, o.ptr, l.ptr),
        None => (d_qss.ptr, d_qaa.ptr, d_qoff.ptr, d_qlen.ptr),
    };
    let mss = mat_ss.flat_i16();
    let maa = mat_aa.flat_i16();
    let d_mss = g.upload(&mss)?;
    let d_maa = g.upload(&maa)?;

    let mut fwd_out = vec![SwEnd { score: 0, db_end: -1, q_end: 0 }; total_pairs];

    // Sort queries (O(nq log nq), ~0.1ms) by length so warps get coherent lengths without O(P log P) pair sort!
    let mut q_off_pair = Vec::with_capacity(nq + 1);
    q_off_pair.push(0u32);
    for hits in pref {
        q_off_pair.push(q_off_pair.last().unwrap() + hits.len() as u32);
    }
    let mut q_order: Vec<usize> = (0..nq).collect();
    q_order.sort_unstable_by_key(|&qi| q.len[qi]);

    let mut fwd_q: Vec<u32> = Vec::with_capacity(total_pairs);
    let mut fwd_t: Vec<u32> = Vec::with_capacity(total_pairs);
    let mut fwd_orig: Vec<u32> = Vec::with_capacity(total_pairs);
    for &qi in &q_order {
        let base = q_off_pair[qi];
        for (hi, h) in pref[qi].iter().enumerate() {
            let ti = h.target as usize;
            if !(p.same_db && qi == ti && p.alignment_type != 1) {
                fwd_q.push(qi as u32);
                fwd_t.push(h.target);
                fwd_orig.push(base + hi as u32);
            }
        }
    }

    let max_tlen = t.len.iter().copied().max().unwrap_or(1).max(1) as usize;
    let sms = g.info.sms.max(1) as usize;
    let max_warps_mem = (128usize << 20) / (max_tlen * 8).max(8);
    let sw_blocks = (sms * 8).min(max_warps_mem / WARPS as usize).max(1);
    let sw_total_warps = sw_blocks * WARPS as usize;
    let d_bnd_hf = g.alloc(sw_total_warps * max_tlen * 8)?;

    let t_up = t0.elapsed();

    // -------- Stage 2a: Forward 4-rows/lane Gotoh SW --------
    if !fwd_q.is_empty() {
        let n_fwd = fwd_q.len();
        let chunk_sz = 2_000_000usize;
        let mut pout_buf: Vec<u32> = Vec::new();
        for start in (0..n_fwd).step_by(chunk_sz) {
            let end = (start + chunk_sz).min(n_fwd);
            let cnt = end - start;
            if pout_buf.len() < cnt {
                pout_buf = (0..cnt as u32).collect();
            }
            let d_pq = g.upload(&fwd_q[start..end])?;
            let d_pt = g.upload(&fwd_t[start..end])?;
            let d_pout = g.upload(&pout_buf[..cnt])?;
            let d_os = g.alloc(cnt * 4)?;
            let d_oq = g.alloc(cnt * 4)?;
            let d_ot = g.alloc(cnt * 4)?;
            let gx = sw_blocks.min(cnt.div_ceil(WARPS as usize)).max(1) as u32;
            let args = SwFwdArgs {
                q_ss: d_qss.ptr,
                q_aa: d_qaa.ptr,
                q_cb: d_qcb.ptr,
                q_off: d_qoff.ptr,
                q_len: d_qlen.ptr,
                t_ss: d_tss_ptr,
                t_aa: d_taa_ptr,
                t_off: d_toff_ptr,
                t_len: d_tlen_ptr,
                mat_ss: d_mss.ptr,
                mat_aa: d_maa.ptr,
                pair_q: d_pq.ptr,
                pair_t: d_pt.ptr,
                pair_out: d_pout.ptr,
                n_pairs: cnt as u32,
                gap_open: go,
                gap_extend: ge,
                dual: dual as i32,
                bnd_hf: d_bnd_hf.ptr,
                bnd_stride: max_tlen as u32,
                out_score: d_os.ptr,
                out_qend: d_oq.ptr,
                out_tend: d_ot.ptr,
            };
            g.launch(f_fwd, (gx, 1), WARPS * 32, &args, "fsf_sw_fwd_128")?;
            g.sync("fsf_sw_fwd_128")?;

            let mut sc = vec![0i32; cnt];
            let mut qe = vec![0i32; cnt];
            let mut te = vec![0i32; cnt];
            g.download(&d_os, &mut sc)?;
            g.download(&d_oq, &mut qe)?;
            g.download(&d_ot, &mut te)?;
            for li in 0..cnt {
                let orig = fwd_orig[start + li] as usize;
                fwd_out[orig] = SwEnd { score: sc[li], db_end: te[li], q_end: qe[li] };
            }
        }
    }
    drop(fwd_q);
    drop(fwd_t);
    drop(fwd_orig);
    let t_fwd = t0.elapsed();

    // -------- Stage 2b: Reverse 4-rows/lane Gotoh SW for E-value passing pairs --------
    let mut extra_idx = vec![u32::MAX; total_pairs];
    let mut extra: Vec<GpuExtraRes> = Vec::new();
    let mut rev_items: Vec<(u32, u32, u32, u32, i32, u32)> = Vec::new(); // (qi, ti, qe, te, score, extra_i)
    let mut flat_idx = 0usize;
    for (qi, hits) in pref.iter().enumerate() {
        let qlen = q.len[qi] as usize;
        for h in hits {
            let ti = h.target as usize;
            let orig = flat_idx;
            flat_idx += 1;
            if p.same_db && qi == ti && p.alignment_type != 1 {
                continue;
            }
            let fwd = fwd_out[orig];
            if fwd.score <= 0 || fwd.db_end < 0 || qlen == 0 || t.len[ti] == 0 {
                continue;
            }
            let (bits, evalue, prob) = score_to_stats(fwd.score, p.alignment_type, qlen, t.len[ti] as usize, nt);
            if p.alignment_type != 1 && evalue > p.evalue_thr {
                continue;
            }
            let qe = (fwd.q_end as usize).min(qlen - 1) as u32;
            let te = (fwd.db_end as usize).min(t.len[ti] as usize - 1) as u32;
            let ei = extra.len() as u32;
            extra_idx[orig] = ei;
            extra.push(GpuExtraRes {
                bits,
                evalue,
                prob,
                has_rev: false,
                q_start: 0,
                t_start: 0,
                has_tb: false,
                alnlen: 0,
                nident: 0,
                mismatch: 0,
                gapopen: 0,
                has_tm: false,
                alntm: 0.0,
                qtm: 0.0,
                ttm: 0.0,
                rmsd: 0.0,
                has_lddt: false,
                lddt: 0.0,
                ops_off: 0,
            });
            rev_items.push((qi as u32, ti as u32, qe, te, fwd.score, ei));
        }
    }

    if !rev_items.is_empty() {
        rev_items.sort_unstable_by_key(|&(_, _, qe, te, _, _)| (qe, te));
        let n_rev = rev_items.len();
        let chunk_sz = 2_000_000usize;
        for start in (0..n_rev).step_by(chunk_sz) {
            let end = (start + chunk_sz).min(n_rev);
            let cnt = end - start;
            let mut pq = Vec::with_capacity(cnt);
            let mut pt = Vec::with_capacity(cnt);
            let mut pqe = Vec::with_capacity(cnt);
            let mut pte = Vec::with_capacity(cnt);
            let mut psc = Vec::with_capacity(cnt);
            let mut pout = Vec::with_capacity(cnt);
            for (li, &(qi, ti, qe, te, sc, _)) in rev_items[start..end].iter().enumerate() {
                pq.push(qi);
                pt.push(ti);
                pqe.push(qe);
                pte.push(te);
                psc.push(sc);
                pout.push(li as u32);
            }
            let d_pq = g.upload(&pq)?;
            let d_pt = g.upload(&pt)?;
            let d_pqe = g.upload(&pqe)?;
            let d_pte = g.upload(&pte)?;
            let d_psc = g.upload(&psc)?;
            let d_pout = g.upload(&pout)?;
            let d_oqs = g.alloc(cnt * 4)?;
            let d_ots = g.alloc(cnt * 4)?;
            let gx = sw_blocks.min(cnt.div_ceil(WARPS as usize)).max(1) as u32;
            let args = SwRevArgs {
                q_ss: d_qss.ptr,
                q_aa: d_qaa.ptr,
                q_cb: d_qcb.ptr,
                q_off: d_qoff.ptr,
                t_ss: d_tss_ptr,
                t_aa: d_taa_ptr,
                t_off: d_toff_ptr,
                mat_ss: d_mss.ptr,
                mat_aa: d_maa.ptr,
                pair_q: d_pq.ptr,
                pair_t: d_pt.ptr,
                pair_qend: d_pqe.ptr,
                pair_tend: d_pte.ptr,
                pair_tscore: d_psc.ptr,
                pair_out: d_pout.ptr,
                n_pairs: cnt as u32,
                gap_open: go,
                gap_extend: ge,
                dual: dual as i32,
                bnd_hf: d_bnd_hf.ptr,
                bnd_stride: max_tlen as u32,
                out_qstart: d_oqs.ptr,
                out_tstart: d_ots.ptr,
            };
            g.launch(f_rev, (gx, 1), WARPS * 32, &args, "fsf_sw_rev_128")?;
            g.sync("fsf_sw_rev_128")?;

            let mut qst = vec![0i32; cnt];
            let mut tst = vec![0i32; cnt];
            g.download(&d_oqs, &mut qst)?;
            g.download(&d_ots, &mut tst)?;
            for (li, &(_, _, _, _, _, ei)) in rev_items[start..end].iter().enumerate() {
                let r = &mut extra[ei as usize];
                r.has_rev = true;
                r.q_start = qst[li].max(0) as u32;
                r.t_start = tst[li].max(0) as u32;
            }
        }
    }
    drop(d_bnd_hf);
    let t_rev = t0.elapsed();

    // -------- Stage 2c + 2d: GPU Banded Traceback + GPU LDDT & Kabsch TM-Score --------
    let mut ops_buf: Vec<u8> = Vec::new();
    let run_gpu_tb = need_trace && p.alignment_type != 1;
    let run_gpu_metrics = run_gpu_tb && need_metrics && q.has_ca && t.has_ca;

    struct TbItem {
        qi: u32,
        ti: u32,
        qs: u32,
        qe: u32,
        ts: u32,
        te: u32,
        score: i32,
        bits: i32,
        ei: u32,
    }
    let mut tb_items: Vec<TbItem> = Vec::new();
    if run_gpu_tb {
        for &(qi, ti, qe, te, score, ei) in &rev_items {
            let r = extra[ei as usize];
            if !r.has_rev {
                continue;
            }
            let qcov = compute_cov(r.q_start, qe, q.len[qi as usize]);
            let tcov = compute_cov(r.t_start, te, t.len[ti as usize]);
            if !passes_cov(p.cov, p.cov_mode, qcov, tcov) {
                continue;
            }
            tb_items.push(TbItem {
                qi,
                ti,
                qs: r.q_start,
                qe,
                ts: r.t_start,
                te,
                score,
                bits: r.bits,
                ei,
            });
        }
    }

    let mut t_tb = t_rev;
    let mut t_met = t_rev;
    if !tb_items.is_empty() {
        tb_items.sort_unstable_by_key(|x| ((x.qe - x.qs + 1).max(x.te - x.ts + 1), x.qi));

        struct MetricDev<'a> {
            _d_qca: DevBuf<'a>,
            _d_qca_off: DevBuf<'a>,
            _d_qoff: DevBuf<'a>,
            _d_qnbr_j: DevBuf<'a>,
            _d_qnbr_d: DevBuf<'a>,
            _d_qoff_base: DevBuf<'a>,
            _d_qnbr_base: DevBuf<'a>,
            _d_tca: DevBuf<'a>,
            _d_tca_off: DevBuf<'a>,
            _d_tca_len: DevBuf<'a>,
            _d_d0: DevBuf<'a>,
            d0_len: u32,
            t_to_compact: Vec<u32>,
        }
        let metric_dev = if run_gpu_metrics {
            let mut q_used = vec![false; nq];
            let mut t_to_compact = vec![u32::MAX; nt];
            let mut uniq_t: Vec<usize> = Vec::new();
            for it in &tb_items {
                q_used[it.qi as usize] = true;
                if t_to_compact[it.ti as usize] == u32::MAX {
                    t_to_compact[it.ti as usize] = uniq_t.len() as u32;
                    uniq_t.push(it.ti as usize);
                }
            }

            let q_built: Vec<Option<(Vec<[f32; 4]>, QueryLddtIndex)>> = par_map(nq, threads, 2, |_, qi| {
                if !q_used[qi] {
                    return None;
                }
                let mut ca = Vec::new();
                q.decode_ca_into(qi, &mut ca);
                let lddt_idx = QueryLddtIndex::build(&ca);
                let ca4: Vec<[f32; 4]> = ca.iter().map(|c| [c[0], c[1], c[2], 0.0]).collect();
                Some((ca4, lddt_idx))
            });
            let mut q_ca_flat: Vec<[f32; 4]> = Vec::new();
            let mut q_ca_off: Vec<u64> = vec![0; nq];
            let mut q_lddt_off: Vec<u32> = Vec::new();
            let mut q_lddt_nbr_j: Vec<u32> = Vec::new();
            let mut q_lddt_nbr_d: Vec<f32> = Vec::new();
            let mut q_off_base: Vec<u64> = vec![0; nq];
            let mut q_nbr_base: Vec<u64> = vec![0; nq];
            for (qi, opt) in q_built.into_iter().enumerate() {
                if let Some((ca4, idx)) = opt {
                    q_ca_off[qi] = q_ca_flat.len() as u64;
                    q_ca_flat.extend_from_slice(&ca4);
                    q_off_base[qi] = q_lddt_off.len() as u64;
                    q_lddt_off.extend_from_slice(&idx.off);
                    q_nbr_base[qi] = q_lddt_nbr_j.len() as u64;
                    q_lddt_nbr_j.extend_from_slice(&idx.nbr_j);
                    q_lddt_nbr_d.extend_from_slice(&idx.nbr_d);
                }
            }

            let nu = uniq_t.len();
            let mut t_ca_off = Vec::with_capacity(nu);
            let mut t_ca_len = Vec::with_capacity(nu);
            let mut tot_tca = 0usize;
            for &ti in &uniq_t {
                t_ca_off.push(tot_tca as u64);
                t_ca_len.push(t.len[ti]);
                tot_tca += t.len[ti] as usize;
            }
            let mut t_ca_flat = vec![[0.0f32; 4]; tot_tca.max(1)];
            let tp_ca = SendPtr(t_ca_flat.as_mut_ptr());
            let ca_bufs: Vec<Mutex<Vec<[f32; 3]>>> = (0..threads).map(|_| Mutex::new(Vec::with_capacity(512))).collect();
            par_for(nu, threads, 64, |th, ui| {
                let tp_ca = &tp_ca;
                let mut buf = ca_bufs[th].lock().unwrap();
                let ti = uniq_t[ui];
                t.decode_ca_into(ti, &mut buf);
                let base = t_ca_off[ui] as usize;
                for (k, c) in buf.iter().enumerate() {
                    unsafe { *tp_ca.0.add(base + k) = [c[0], c[1], c[2], 0.0] };
                }
            });

            let max_qlen = q.len.iter().copied().max().unwrap_or(1) as usize;
            let max_tlen_u = t_ca_len.iter().copied().max().unwrap_or(1) as usize;
            let d0_len = (max_qlen.max(max_tlen_u) + 2).min(65536);
            let d0_tab: Vec<f64> = (0..d0_len).map(tm_d0).collect();

            Some(MetricDev {
                _d_qca: g.upload(&q_ca_flat)?,
                _d_qca_off: g.upload(&q_ca_off)?,
                _d_qoff: g.upload(&q_lddt_off)?,
                _d_qnbr_j: g.upload(&q_lddt_nbr_j)?,
                _d_qnbr_d: g.upload(&q_lddt_nbr_d)?,
                _d_qoff_base: g.upload(&q_off_base)?,
                _d_qnbr_base: g.upload(&q_nbr_base)?,
                _d_tca: g.upload(&t_ca_flat)?,
                _d_tca_off: g.upload(&t_ca_off)?,
                _d_tca_len: g.upload(&t_ca_len)?,
                _d_d0: g.upload(&d0_tab)?,
                d0_len: d0_len as u32,
                t_to_compact,
            })
        } else {
            None
        };

        // 512 KB/warp dir scratch handles up to bw=254 (99.9%+ of domain pairs on GPU) within 128 MiB VRAM
        const DIR_SLOT_BYTES: u32 = 524288;
        const MAX_OPS: u32 = 4096;
        let tb_blocks = (sms * 2).min(256 / TB_WARPS as usize).max(1);
        let tb_warps = tb_blocks * TB_WARPS as usize;
        let d_dir = g.alloc(tb_warps * DIR_SLOT_BYTES as usize)?;
        let d_ops_scr = g.alloc(tb_warps * MAX_OPS as usize)?;

        let mut idx = 0usize;
        while idx < tb_items.len() {
            let mut end = idx;
            let mut sum_aln = 0u64;
            let mut sum_ops = 0u64;
            let mut aln_off = Vec::new();
            let mut ops_off = Vec::new();
            while end < tb_items.len() {
                let it = &tb_items[end];
                let ql = (it.qe - it.qs + 1) as u64;
                let tl = (it.te - it.ts + 1) as u64;
                let add_aln = ql.min(tl);
                let add_ops = ql + tl;
                if end > idx && (sum_aln + add_aln > 16_000_000 || sum_ops + add_ops > 32_000_000) {
                    break;
                }
                aln_off.push(sum_aln);
                ops_off.push(sum_ops);
                sum_aln += add_aln;
                sum_ops += add_ops;
                end += 1;
            }
            let cnt = end - idx;
            let slice = &tb_items[idx..end];
            let mut pq = Vec::with_capacity(cnt);
            let mut pt = Vec::with_capacity(cnt);
            let mut pqs = Vec::with_capacity(cnt);
            let mut pqe = Vec::with_capacity(cnt);
            let mut pts = Vec::with_capacity(cnt);
            let mut pte = Vec::with_capacity(cnt);
            let mut psc = Vec::with_capacity(cnt);
            let mut pout = Vec::with_capacity(cnt);
            for (li, it) in slice.iter().enumerate() {
                pq.push(it.qi);
                pt.push(it.ti);
                pqs.push(it.qs);
                pqe.push(it.qe);
                pts.push(it.ts);
                pte.push(it.te);
                psc.push(it.score);
                pout.push(li as u32);
            }
            let d_pq = g.upload(&pq)?;
            let d_pt = g.upload(&pt)?;
            let d_pqs = g.upload(&pqs)?;
            let d_pqe = g.upload(&pqe)?;
            let d_pts = g.upload(&pts)?;
            let d_pte = g.upload(&pte)?;
            let d_psc = g.upload(&psc)?;
            let d_pout = g.upload(&pout)?;
            let d_aoff = if run_gpu_metrics { Some(g.upload(&aln_off)?) } else { None };
            let d_ooff = if p.need_cigar { Some(g.upload(&ops_off)?) } else { None };

            let d_status = g.alloc(cnt)?;
            let d_alnlen = g.alloc(cnt * 4)?;
            let d_nident = g.alloc(cnt * 4)?;
            let d_mm = g.alloc(cnt * 4)?;
            let d_go = g.alloc(cnt * 4)?;
            let d_np = g.alloc(cnt * 4)?;
            let d_out_pq = if run_gpu_metrics { Some(g.alloc((sum_aln.max(1) as usize) * 4)?) } else { None };
            let d_out_pt = if run_gpu_metrics { Some(g.alloc((sum_aln.max(1) as usize) * 4)?) } else { None };
            let d_out_ops = if p.need_cigar { Some(g.alloc(sum_ops.max(1) as usize)?) } else { None };

            let gx = tb_blocks.min(cnt.div_ceil(TB_WARPS as usize)).max(1) as u32;
            let tb_args = TracebackArgs {
                q_ss: d_qss.ptr,
                q_aa: d_qaa.ptr,
                q_cb: d_qcb.ptr,
                q_off: d_qoff.ptr,
                t_ss: d_tss_ptr,
                t_aa: d_taa_ptr,
                t_off: d_toff_ptr,
                mat_ss: d_mss.ptr,
                mat_aa: d_maa.ptr,
                pair_q: d_pq.ptr,
                pair_t: d_pt.ptr,
                pair_qs: d_pqs.ptr,
                pair_qe: d_pqe.ptr,
                pair_ts: d_pts.ptr,
                pair_te: d_pte.ptr,
                pair_tscore: d_psc.ptr,
                pair_out: d_pout.ptr,
                pair_aln_off: d_aoff.as_ref().map_or(0, |b| b.ptr),
                pair_ops_off: d_ooff.as_ref().map_or(0, |b| b.ptr),
                n_pairs: cnt as u32,
                gap_open: go,
                gap_extend: ge,
                dual: dual as i32,
                dir_buf: d_dir.ptr,
                dir_slot_bytes: DIR_SLOT_BYTES,
                ops_scratch: d_ops_scr.ptr,
                max_ops: MAX_OPS,
                out_status: d_status.ptr,
                out_alnlen: d_alnlen.ptr,
                out_nident: d_nident.ptr,
                out_mismatch: d_mm.ptr,
                out_gapopen: d_go.ptr,
                out_npairs: d_np.ptr,
                out_pq: d_out_pq.as_ref().map_or(0, |b| b.ptr),
                out_pt: d_out_pt.as_ref().map_or(0, |b| b.ptr),
                out_ops: d_out_ops.as_ref().map_or(0, |b| b.ptr),
            };
            g.launch(f_tb, (gx, 1), TB_WARPS * 32, &tb_args, "fsf_banded_traceback")?;
            g.sync("fsf_banded_traceback")?;
            t_tb = t0.elapsed();

            let mut status = vec![0u8; cnt];
            let mut alnlen = vec![0u32; cnt];
            let mut nident = vec![0u32; cnt];
            let mut mm = vec![0u32; cnt];
            let mut gapo = vec![0u32; cnt];
            let mut npairs = vec![0u32; cnt];
            g.download(&d_status, &mut status)?;
            g.download(&d_alnlen, &mut alnlen)?;
            g.download(&d_nident, &mut nident)?;
            g.download(&d_mm, &mut mm)?;
            g.download(&d_go, &mut gapo)?;
            g.download(&d_np, &mut npairs)?;

            let ops_base = ops_buf.len() as u64;
            if let Some(ref d_o) = d_out_ops {
                let mut chunk_ops = vec![0u8; sum_ops as usize];
                g.download(d_o, &mut chunk_ops)?;
                ops_buf.extend_from_slice(&chunk_ops);
            }

            let mut met_indices: Vec<usize> = Vec::new();
            for (li, it) in slice.iter().enumerate() {
                if status[li] != 0 {
                    continue;
                }
                let r = &mut extra[it.ei as usize];
                r.has_tb = true;
                r.alnlen = alnlen[li];
                r.nident = nident[li];
                r.mismatch = mm[li];
                r.gapopen = gapo[li];
                r.ops_off = ops_base + ops_off[li];

                if run_gpu_metrics && npairs[li] >= 3 && (alnlen[li] as usize) >= p.min_aln_len {
                    let ql = q.len[it.qi as usize] as usize;
                    let tl = t.len[it.ti as usize] as usize;
                    let denom = match p.seq_id_mode {
                        1 => ql.min(tl).max(1) as f32,
                        2 => ql.max(tl).max(1) as f32,
                        _ => alnlen[li].max(1) as f32,
                    };
                    let fident = nident[li] as f32 / denom;
                    if fident >= p.min_seq_id
                        && (p.need_tm || p.need_lddt || p.tmscore_thr > 0.0 || p.lddt_thr > 0.0 || it.bits > 0)
                    {
                        met_indices.push(li);
                    }
                }
            }

            if let (Some(ref md), Some(ref d_apq), Some(ref d_apt)) = (&metric_dev, &d_out_pq, &d_out_pt) {
                if !met_indices.is_empty() {
                    met_indices.sort_unstable_by_key(|&li| npairs[li]);
                    let nm = met_indices.len();
                    let mut mpq = Vec::with_capacity(nm);
                    let mut mptc = Vec::with_capacity(nm);
                    let mut maoff = Vec::with_capacity(nm);
                    let mut mnp = Vec::with_capacity(nm);
                    let mut mpout = Vec::with_capacity(nm);
                    for (mi, &li) in met_indices.iter().enumerate() {
                        let it = &slice[li];
                        mpq.push(it.qi);
                        mptc.push(md.t_to_compact[it.ti as usize]);
                        maoff.push(aln_off[li]);
                        mnp.push(npairs[li]);
                        mpout.push(mi as u32);
                    }
                    let d_mpq = g.upload(&mpq)?;
                    let d_mptc = g.upload(&mptc)?;
                    let d_maoff = g.upload(&maoff)?;
                    let d_mnp = g.upload(&mnp)?;
                    let d_mpout = g.upload(&mpout)?;

                    let d_olddt = g.alloc(nm * 4)?;
                    let d_oalntm = g.alloc(nm * 4)?;
                    let d_oqtm = g.alloc(nm * 4)?;
                    let d_ottm = g.alloc(nm * 4)?;
                    let d_ormsd = g.alloc(nm * 4)?;

                    let gx_lddt = (sms * 8).min(nm.div_ceil(LDDT_WARPS as usize)).max(1) as u32;
                    let lddt_args = LddtBatchArgs {
                        q_lddt_off: md._d_qoff.ptr,
                        q_lddt_nbr_j: md._d_qnbr_j.ptr,
                        q_lddt_nbr_d: md._d_qnbr_d.ptr,
                        q_off_base: md._d_qoff_base.ptr,
                        q_nbr_base: md._d_qnbr_base.ptr,
                        q_len: d_qlen.ptr,
                        t_ca: md._d_tca.ptr,
                        t_ca_off: md._d_tca_off.ptr,
                        t_ca_len: md._d_tca_len.ptr,
                        pair_q: d_mpq.ptr,
                        pair_tc: d_mptc.ptr,
                        pair_aln_off: d_maoff.ptr,
                        pair_npairs: d_mnp.ptr,
                        aln_pq: d_apq.ptr,
                        aln_pt: d_apt.ptr,
                        pair_out: d_mpout.ptr,
                        n_pairs: nm as u32,
                        out_lddt: d_olddt.ptr,
                    };
                    g.launch(f_lddt, (gx_lddt, 1), LDDT_WARPS * 32, &lddt_args, "fsf_lddt_batch")?;

                    let gx_tm = nm.div_ceil(128).max(1) as u32;
                    let tm_args = TmBatchArgs {
                        q_ca: md._d_qca.ptr,
                        q_ca_off: md._d_qca_off.ptr,
                        q_len: d_qlen.ptr,
                        t_ca: md._d_tca.ptr,
                        t_ca_off: md._d_tca_off.ptr,
                        t_ca_len: md._d_tca_len.ptr,
                        d0_table: md._d_d0.ptr,
                        d0_table_len: md.d0_len,
                        pair_q: d_mpq.ptr,
                        pair_tc: d_mptc.ptr,
                        pair_aln_off: d_maoff.ptr,
                        pair_npairs: d_mnp.ptr,
                        aln_pq: d_apq.ptr,
                        aln_pt: d_apt.ptr,
                        pair_out: d_mpout.ptr,
                        n_pairs: nm as u32,
                        out_alntm: d_oalntm.ptr,
                        out_qtm: d_oqtm.ptr,
                        out_ttm: d_ottm.ptr,
                        out_rmsd: d_ormsd.ptr,
                    };
                    g.launch(f_tm, (gx_tm, 1), 128, &tm_args, "fsf_tm_batch")?;
                    g.sync("fsf_tm_lddt_batch")?;

                    let mut lddt_v = vec![0.0f32; nm];
                    let mut alntm_v = vec![0.0f32; nm];
                    let mut qtm_v = vec![0.0f32; nm];
                    let mut ttm_v = vec![0.0f32; nm];
                    let mut rmsd_v = vec![0.0f32; nm];
                    g.download(&d_olddt, &mut lddt_v)?;
                    g.download(&d_oalntm, &mut alntm_v)?;
                    g.download(&d_oqtm, &mut qtm_v)?;
                    g.download(&d_ottm, &mut ttm_v)?;
                    g.download(&d_ormsd, &mut rmsd_v)?;

                    for (mi, &li) in met_indices.iter().enumerate() {
                        let r = &mut extra[slice[li].ei as usize];
                        if lddt_v[mi] >= 0.0 {
                            r.has_lddt = true;
                            r.lddt = lddt_v[mi];
                        }
                        if alntm_v[mi] >= 0.0 {
                            r.has_tm = true;
                            r.alntm = alntm_v[mi];
                            r.qtm = qtm_v[mi];
                            r.ttm = ttm_v[mi];
                            r.rmsd = rmsd_v[mi];
                        }
                    }
                }
            }
            t_met = t0.elapsed();
            idx = end;
        }
    }

    if prof_enabled() {
        eprintln!(
            "[PROF]   gpu_stage2 pairs={} rev={} tb={} up={:.3}s fwd={:.3}s rev={:.3}s tb={:.3}s tm+lddt={:.3}s",
            total_pairs,
            rev_items.len(),
            tb_items.len(),
            t_up.as_secs_f64(),
            (t_fwd - t_up).as_secs_f64(),
            (t_rev - t_fwd).as_secs_f64(),
            (t_tb - t_rev).as_secs_f64(),
            (t_met - t_tb).as_secs_f64(),
        );
    }
    let _ = ALPH;
    Ok(GpuStage2Batch { fwd: fwd_out, extra_idx, extra, ops_buf })
}
