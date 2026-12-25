//! dlopen-based Dual CUDA 13 / CUDA 12 GPU backend for foldmason-fast.
//! Links zero CUDA libraries at build time; probes libfoldmason_fast_cuda.so (CU13)
//! then libfoldmason_fast_cuda_cu12.so (CU12), falling back seamlessly to CPU if unavailable.

use crate::fsdb::StructDb;
use crate::matrix::ALPH;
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
const SHIM_CU13: &str = "libfoldmason_fast_cuda.so";
const SHIM_CU12: &str = "libfoldmason_fast_cuda_cu12.so";
const SW_WARPS: u32 = 8;
const LDDT_THREADS: u32 = 256;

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
type FnLaunch = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut *mut c_void,
) -> c_int;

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
        Ok(DevBuf {
            shim: &self.shim,
            ptr,
            bytes: bytes.max(1),
        })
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

    fn launch<T>(
        &self,
        f: *mut c_void,
        grid: (u32, u32),
        block: u32,
        args: &T,
        what: &str,
    ) -> Result<(), String> {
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
    let c = CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| "bad shim path".to_string())?;
    let h = dlopen(c.as_ptr(), RTLD_NOW);
    if h.is_null() {
        let e = dlerror();
        let msg = if e.is_null() {
            "unknown".into()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        };
        return Err(format!("cannot load {}: {msg}", path.display()));
    }
    let r = (|| -> Result<Shim, String> {
        let flavor: FnFlavor = sym(h, "fmf_cuda_flavor")?;
        Ok(Shim {
            handle: h,
            flavor: CStr::from_ptr(flavor()).to_string_lossy().into_owned(),
            error_string: sym(h, "fmf_cuda_error_string")?,
            init_device: sym(h, "fmf_cuda_init_device")?,
            function: sym(h, "fmf_cuda_function")?,
            alloc: sym(h, "fmf_cuda_alloc")?,
            free: sym(h, "fmf_cuda_free")?,
            htod: sym(h, "fmf_cuda_htod")?,
            dtoh: sym(h, "fmf_cuda_dtoh")?,
            mem_info: sym(h, "fmf_cuda_mem_info")?,
            sync: sym(h, "fmf_cuda_sync")?,
            launch: sym(h, "fmf_cuda_launch")?,
            driver_version: sym(h, "fmf_cuda_driver_version")?,
            device_count: sym(h, "fmf_cuda_device_count")?,
            device_info: sym(h, "fmf_cuda_device_info")?,
        })
    })();
    if r.is_err() {
        dlclose(h);
    }
    r
}

fn shim_candidates() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("FOLDMASON_FAST_CUDA_LIB") {
        if !p.is_empty() {
            return vec![PathBuf::from(p)];
        }
    }
    let mut out = Vec::new();
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.to_path_buf()))
    {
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
    if let Some(cvd) = std::env::var_os("CUDA_VISIBLE_DEVICES") {
        let s = cvd.to_string_lossy();
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed == "-1" || trimmed.eq_ignore_ascii_case("none") {
            return Err("no visible CUDA device (CUDA_VISIBLE_DEVICES disables GPUs)".into());
        }
    }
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
            let open: FnOpen = match sym(shim.handle, "fmf_cuda_open") {
                Ok(f) => f,
                Err(e) => {
                    reasons.push(e);
                    dlclose(shim.handle);
                    continue;
                }
            };
            let mut ebuf = [0 as c_char; 512];
            let rc = open(ebuf.as_mut_ptr(), ebuf.len() as c_int);
            if rc != 0 {
                let msg = CStr::from_ptr(ebuf.as_ptr()).to_string_lossy().into_owned();
                dlclose(shim.handle);
                if rc == -1 || rc == CUDA_ERROR_NO_DEVICE {
                    return Err(msg);
                }
                reasons.push(format!("{}: {msg}", path.display()));
                continue;
            }
            let (mut drv, mut n) = (0, 0);
            if (shim.driver_version)(&mut drv) != 0 || (shim.device_count)(&mut n) != 0 || n == 0 {
                dlclose(shim.handle);
                return Err("no visible CUDA device".into());
            }
            if shim.flavor == "cu13" && drv < 13000 {
                reasons.push(format!(
                    "driver CUDA {}.{} < 13, skipping {}",
                    drv / 1000,
                    (drv % 1000) / 10,
                    path.display()
                ));
                dlclose(shim.handle);
                continue;
            }
            let rc = (shim.init_device)(0);
            if rc != 0 {
                reasons.push(format!(
                    "{}: module load failed: {}",
                    path.display(),
                    shim.err(rc)
                ));
                dlclose(shim.handle);
                continue;
            }
            let mut name = [0 as c_char; 256];
            let (mut mem, mut maj, mut min, mut sms, mut clk, mut bus) =
                (0usize, 0, 0, 0, 0, 0);
            let rc = (shim.device_info)(
                0,
                name.as_mut_ptr(),
                256,
                &mut mem,
                &mut maj,
                &mut min,
                &mut sms,
                &mut clk,
                &mut bus,
            );
            if rc != 0 {
                reasons.push(format!("device info failed: {}", shim.err(rc)));
                dlclose(shim.handle);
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

// ==================== 1. GPU All-vs-All Dual-Alphabet 3Di+AA Gotoh SW ====================

#[repr(C)]
struct SwAllPairsArgs {
    seq_aa: u64,
    seq_3di: u64,
    seq_bias: u64,
    seq_off: u64,
    seq_len: u64,
    mat_aa: u64,
    mat_3di: u64,
    pair_i: u64,
    pair_j: u64,
    pair_out: u64,
    n_pairs: u32,
    gap_open: i32,
    gap_extend: i32,
    bnd_he: u64,
    bnd_stride: u32,
    out_score: u64,
}

/// Compute exact upper-triangular all-vs-all Gotoh SW scores on GPU.
/// Returns `rows[i][j - i]` for `0 <= i <= j < n`, byte-identical to CPU `sw_batch_scores`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_sw_allpairs(
    db: &StructDb,
    flat_bias: Option<&[i16]>,
    sub_aa: &[i16; ALPH * ALPH],
    sub_3di: &[i16; ALPH * ALPH],
    gap_open: i32,
    gap_extend: i32,
) -> Result<(Vec<Vec<i32>>, GpuInfo), String> {
    let n = db.n();
    if n == 0 {
        return Err("empty database".into());
    }
    let lock = GPU_STATE
        .get_or_init(probe_gpu)
        .as_ref()
        .map_err(|e| e.clone())?;
    let g = lock.lock().unwrap();
    let f_sw = g.function("fmf_sw_allpairs")?;

    let total_pairs = n * (n + 1) / 2;
    let mut work: Vec<(u64, u32, u32, u32)> = Vec::with_capacity(total_pairs);
    let mut out_idx = 0u32;
    for i in 0..n {
        let li = db.len[i] as u64;
        for j in i..n {
            let cost = li * db.len[j] as u64;
            work.push((cost, i as u32, j as u32, out_idx));
            out_idx += 1;
        }
    }
    // Schedule longest pairs first to eliminate tail warp imbalance; output index preserves exact order.
    work.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut pair_i = Vec::with_capacity(total_pairs);
    let mut pair_j = Vec::with_capacity(total_pairs);
    let mut pair_out = Vec::with_capacity(total_pairs);
    for &(_, pi, pj, po) in &work {
        pair_i.push(pi);
        pair_j.push(pj);
        pair_out.push(po);
    }
    drop(work);

    let seq_off64: Vec<u64> = db.off.iter().map(|&o| o as u64).collect();
    let d_aa = g.upload(&db.aa_enc)?;
    let d_3di = g.upload(&db.ss_enc)?;
    let d_bias = match flat_bias {
        Some(b) => Some(g.upload(b)?),
        None => None,
    };
    let d_off = g.upload(&seq_off64)?;
    let d_len = g.upload(&db.len)?;
    let d_maa = g.upload(sub_aa)?;
    let d_m3d = g.upload(sub_3di)?;

    let max_len = db.len.iter().copied().max().unwrap_or(1).max(1) as usize;
    let sms = g.info.sms.max(1) as usize;
    let free = g.mem_free().unwrap_or(1usize << 30);
    // Keep boundary buffer bounded well within available VRAM.
    let max_warps_by_mem = (free / 4) / (max_len * 8).max(1);
    let target_blocks = (sms * 8).min(total_pairs.div_ceil(SW_WARPS as usize)).max(1);
    let grid_blocks = target_blocks
        .min((max_warps_by_mem / SW_WARPS as usize).max(1))
        .max(1);
    let total_warps = grid_blocks * SW_WARPS as usize;
    let d_bnd = g.alloc(total_warps * max_len * 8)?;
    let d_scores = g.alloc(total_pairs * 4)?;

    // Launch in chunks of up to 4M pairs to cap transient pair-index VRAM.
    let chunk_size = 4_000_000usize;
    for start in (0..total_pairs).step_by(chunk_size) {
        let end = (start + chunk_size).min(total_pairs);
        let cnt = end - start;
        let d_pi = g.upload(&pair_i[start..end])?;
        let d_pj = g.upload(&pair_j[start..end])?;
        let d_po = g.upload(&pair_out[start..end])?;
        let gx = grid_blocks.min(cnt.div_ceil(SW_WARPS as usize)).max(1) as u32;
        let args = SwAllPairsArgs {
            seq_aa: d_aa.ptr,
            seq_3di: d_3di.ptr,
            seq_bias: d_bias.as_ref().map_or(0, |b| b.ptr),
            seq_off: d_off.ptr,
            seq_len: d_len.ptr,
            mat_aa: d_maa.ptr,
            mat_3di: d_m3d.ptr,
            pair_i: d_pi.ptr,
            pair_j: d_pj.ptr,
            pair_out: d_po.ptr,
            n_pairs: cnt as u32,
            gap_open,
            gap_extend,
            bnd_he: d_bnd.ptr,
            bnd_stride: max_len as u32,
            out_score: d_scores.ptr,
        };
        g.launch(f_sw, (gx, 1), SW_WARPS * 32, &args, "fmf_sw_allpairs")?;
    }
    g.sync("fmf_sw_allpairs")?;

    let mut flat_scores = vec![0i32; total_pairs];
    g.download(&d_scores, &mut flat_scores)?;

    let mut rows = Vec::with_capacity(n);
    let mut pos = 0usize;
    for i in 0..n {
        let len = n - i;
        rows.push(flat_scores[pos..pos + len].to_vec());
        pos += len;
    }
    Ok((rows, g.info.clone()))
}

// ==================== 2. GPU Exact C-alpha MSA LDDT ====================

#[repr(C)]
struct MsaLddtArgs {
    coords: u64,
    occ_flag: u64,
    k: u32,
    aln_len: u32,
    stride: u32,
    out_preserved: u64,
    out_total: u64,
    out_used: u64,
}

/// Compute exact average pairwise C-alpha MSA LDDT on GPU, bit-identical to CPU `compute_msa_lddt`.
pub fn gpu_compute_msa_lddt(
    db: &StructDb,
    seq_ids: &[usize],
    aa_rows: &[Vec<u8>],
    gap: u8,
) -> Result<f64, String> {
    let k = seq_ids.len();
    if k < 2 || aa_rows.is_empty() {
        return Ok(0.0);
    }
    let aln_len = aa_rows[0].len();
    if aln_len == 0 {
        return Ok(0.0);
    }
    let lock = GPU_STATE
        .get_or_init(probe_gpu)
        .as_ref()
        .map_err(|e| e.clone())?;
    let g = lock.lock().unwrap();
    let f_lddt = g.function("fmf_msa_lddt")?;

    let max_pairs = 4096usize;
    let total_pairs = k * (k - 1) / 2;
    let stride = if total_pairs > max_pairs {
        total_pairs.div_ceil(max_pairs)
    } else {
        1
    };

    let mut coords = vec![[0.0f32; 4]; k * aln_len];
    let mut occ_flag = vec![0u8; aln_len * k];
    for r in 0..k {
        let ca = db.ca_coords(seq_ids[r]);
        let mut res_idx = 0usize;
        for c in 0..aln_len {
            if aa_rows[r][c] != gap {
                if res_idx < ca.len() {
                    let p = ca[res_idx];
                    coords[r * aln_len + c] = [p[0], p[1], p[2], 1.0];
                    occ_flag[c * k + r] = 2;
                } else {
                    occ_flag[c * k + r] = 1;
                }
                res_idx += 1;
            }
        }
    }

    let d_coords = g.upload(&coords)?;
    let d_flags = g.upload(&occ_flag)?;
    let d_pres = g.alloc(aln_len * 8)?;
    let d_tot = g.alloc(aln_len * 8)?;
    let d_used = g.alloc(aln_len)?;

    let args = MsaLddtArgs {
        coords: d_coords.ptr,
        occ_flag: d_flags.ptr,
        k: k as u32,
        aln_len: aln_len as u32,
        stride: stride as u32,
        out_preserved: d_pres.ptr,
        out_total: d_tot.ptr,
        out_used: d_used.ptr,
    };
    g.launch(f_lddt, (aln_len as u32, 1), LDDT_THREADS, &args, "fmf_msa_lddt")?;
    g.sync("fmf_msa_lddt")?;

    let mut pres = vec![0u64; aln_len];
    let mut tot = vec![0u64; aln_len];
    let mut used = vec![0u8; aln_len];
    g.download(&d_pres, &mut pres)?;
    g.download(&d_tot, &mut tot)?;
    g.download(&d_used, &mut used)?;

    let mut col_sum = 0.0f64;
    let mut cols_used = 0usize;
    for c in 0..aln_len {
        if used[c] != 0 {
            cols_used += 1;
            if tot[c] > 0 {
                col_sum += pres[c] as f64 / tot[c] as f64;
            }
        }
    }
    Ok(if cols_used == 0 {
        0.0
    } else {
        col_sum / cols_used as f64
    })
}
