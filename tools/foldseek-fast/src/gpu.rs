//! dlopen-based Dual CUDA 13 / CUDA 12 GPU backend for foldseek-fast.
//! Links zero CUDA libraries at build time; probes libfoldseek_fast_cuda.so (CU13)
//! then libfoldseek_fast_cuda_cu12.so (CU12), falling back seamlessly to CPU if unavailable.

use crate::align::SwEnd;
use crate::fsdb::StructDb;
use crate::matrix::{SubMatrix, ALPH};
use crate::prefilter::{cmp_pref_hits, PrefHit, PrefParams, UngappedProfile};
use crate::util::{effective_threads, par_map};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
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

unsafe fn open_shim(path: &PathBuf) -> Result<Shim, String> {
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

// ==================== GPU Ungapped 3Di Prefilter ====================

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

    let mut order: Vec<u32> = (0..nt as u32).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(t.len[i as usize]), i));
    let mut toff = Vec::with_capacity(nt);
    let mut tlenp = Vec::with_capacity(nt);
    let mut words: Vec<u32> = Vec::new();
    for &i in &order {
        let i = i as usize;
        let l = t.len[i] as usize;
        let lp = l.div_ceil(4) * 4;
        toff.push(words.len() as u32);
        tlenp.push(lp as u32);
        let s = t.ss(i);
        for c in 0..lp / 4 {
            let mut w = 0u32;
            for b in 0..4 {
                let r = s.get(c * 4 + b).copied().unwrap_or(PAD_CODE);
                w |= (r as u32) << (8 * b);
            }
            words.push(w);
        }
    }
    words.push(0);
    let d_tres = g.upload(&words)?;
    let d_toff = g.upload(&toff)?;
    let d_tlen = g.upload(&tlenp)?;
    let d_tkey = g.upload(&order)?;
    let d_tlen_key = g.upload(&t.len)?;
    let total_res = words.len() * 4;
    drop(words);

    let f_sel = g.function("fsf_select_topk")?;
    let mut f_k = Vec::new();
    for k in KS {
        f_k.push((k, g.function(&format!("fsf_ungapped_k{k}"))?));
    }

    let kseq = p.max_seqs.min(nt) as u32;
    let free = g.mem_free()?;
    let per_query = nt + kseq as usize * 5 + 64;
    let budget = (free / 3).min(4usize << 30);
    let bmax = (budget / per_query.max(1)).clamp(1, 65535);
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
    Ok(out)
}

// ==================== GPU Dual-Alphabet 3Di+AA Gotoh Smith-Waterman ====================

#[repr(C)]
struct SwBatchArgs {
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
    n_pairs: u32,
    gap_open: i32,
    gap_extend: i32,
    dual: i32,
    bnd_h: u64,
    bnd_f: u64,
    bnd_stride: u32,
    out_score: u64,
    out_qend: u64,
    out_tend: u64,
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_sw_batch(
    q: &StructDb,
    t: &StructDb,
    q_cbs: &[Vec<i16>],
    mat_ss: &SubMatrix,
    mat_aa: &SubMatrix,
    dual: bool,
    go: i32,
    ge: i32,
    pair_q: &[u32],
    pair_t: &[u32],
) -> Result<Vec<SwEnd>, String> {
    let n_pairs = pair_q.len();
    if n_pairs == 0 {
        return Ok(Vec::new());
    }
    let lock = GPU_STATE.get_or_init(probe_gpu).as_ref().map_err(|e| e.clone())?;
    let g = lock.lock().unwrap();
    let f_sw = g.function("fsf_sw_batch")?;

    // Flatten q_cb aligned with q.off
    let mut flat_cb = vec![0i16; q.total_residues().max(1)];
    for (qi, cb) in q_cbs.iter().enumerate() {
        let o = q.off[qi];
        flat_cb[o..o + cb.len()].copy_from_slice(cb);
    }
    let q_off64: Vec<u64> = q.off.iter().map(|&o| o as u64).collect();
    let t_off64: Vec<u64> = t.off.iter().map(|&o| o as u64).collect();
    let d_qss = g.upload(&q.ss_enc)?;
    let d_qaa = g.upload(&q.aa_enc)?;
    let d_qcb = g.upload(&flat_cb)?;
    let d_qoff = g.upload(&q_off64)?;
    let d_qlen = g.upload(&q.len)?;
    let d_tss = g.upload(&t.ss_enc)?;
    let d_taa = g.upload(&t.aa_enc)?;
    let d_toff = g.upload(&t_off64)?;
    let d_tlen = g.upload(&t.len)?;
    let mss = mat_ss.flat_i16();
    let maa = mat_aa.flat_i16();
    let d_mss = g.upload(&mss)?;
    let d_maa = g.upload(&maa)?;

    let max_tlen = t.len.iter().copied().max().unwrap_or(1).max(1) as usize;
    let sms = g.info.sms.max(1) as usize;
    let grid_blocks = (sms * 8).min(n_pairs.div_ceil(WARPS as usize)).max(1);
    let total_warps = grid_blocks * WARPS as usize;
    let bnd_bytes = total_warps * max_tlen * 4;
    let d_bnd_h = g.alloc(bnd_bytes)?;
    let d_bnd_f = g.alloc(bnd_bytes)?;

    // Process in chunks of up to 2M pairs to bound VRAM
    let chunk_size = 2_000_000usize;
    let mut results = Vec::with_capacity(n_pairs);
    for start in (0..n_pairs).step_by(chunk_size) {
        let end = (start + chunk_size).min(n_pairs);
        let cnt = end - start;
        let d_pq = g.upload(&pair_q[start..end])?;
        let d_pt = g.upload(&pair_t[start..end])?;
        let d_os = g.alloc(cnt * 4)?;
        let d_oq = g.alloc(cnt * 4)?;
        let d_ot = g.alloc(cnt * 4)?;

        let gx = grid_blocks.min(cnt.div_ceil(WARPS as usize)).max(1) as u32;
        let args = SwBatchArgs {
            q_ss: d_qss.ptr,
            q_aa: d_qaa.ptr,
            q_cb: d_qcb.ptr,
            q_off: d_qoff.ptr,
            q_len: d_qlen.ptr,
            t_ss: d_tss.ptr,
            t_aa: d_taa.ptr,
            t_off: d_toff.ptr,
            t_len: d_tlen.ptr,
            mat_ss: d_mss.ptr,
            mat_aa: d_maa.ptr,
            pair_q: d_pq.ptr,
            pair_t: d_pt.ptr,
            n_pairs: cnt as u32,
            gap_open: go,
            gap_extend: ge,
            dual: dual as i32,
            bnd_h: d_bnd_h.ptr,
            bnd_f: d_bnd_f.ptr,
            bnd_stride: max_tlen as u32,
            out_score: d_os.ptr,
            out_qend: d_oq.ptr,
            out_tend: d_ot.ptr,
        };
        g.launch(f_sw, (gx, 1), WARPS * 32, &args, "fsf_sw_batch")?;
        g.sync("fsf_sw_batch")?;

        let mut sc = vec![0i32; cnt];
        let mut qe = vec![0i32; cnt];
        let mut te = vec![0i32; cnt];
        g.download(&d_os, &mut sc)?;
        g.download(&d_oq, &mut qe)?;
        g.download(&d_ot, &mut te)?;
        for i in 0..cnt {
            results.push(SwEnd {
                score: sc[i],
                db_end: te[i],
                q_end: qe[i],
            });
        }
    }
    let _ = ALPH;
    Ok(results)
}
