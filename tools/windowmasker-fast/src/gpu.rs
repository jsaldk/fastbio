//! Optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 GPU backend.
//!
//! IMPORTANT: In default `--device cpu` mode, nothing in this module calls `dlopen`,
//! ensuring 0 MiB VRAM and zero CUDA/NVIDIA library loads (`LD_DEBUG=libs`).

use crate::counts::UnitCounts;
use crate::mask::ExtComp;
use std::env;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

pub const WM_CUDA_OK: c_int = 0;
pub const WM_CUDA_ERR_OVERFLOW: c_int = 2;
pub const WM_CUDA_ERR_UNSUPP: c_int = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WmCudaComp {
    pub seq_id: u32,
    pub ext_start: u32,
    pub ext_end: u32,
    pub trig_start: u32,
    pub trig_end: u32,
}

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type ProbeFn = unsafe extern "C" fn(*mut c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> c_int;
type FlavorFn = unsafe extern "C" fn() -> *const c_char;
type MkCountsFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u64,
    *const u32,
    u32,
    u32,
    u32,
    u32,
    *mut u64,
    *mut u64,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut u32,
    u32,
    *mut u32,
) -> c_int;
type MaskBatchFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u64,
    *const u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *const u16,
    usize,
    *mut WmCudaComp,
    u32,
    *mut u32,
) -> c_int;
type DustBatchFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u64,
    *const u32,
    u32,
    u32,
    u32,
    *mut u32,
    *mut u32,
    *mut u32,
    u32,
    *mut u32,
) -> c_int;
type CleanupFn = unsafe extern "C" fn();

pub struct CudaBackend {
    handle: *mut c_void,
    mk_counts: MkCountsFn,
    mask_batch: MaskBatchFn,
    dust_batch: DustBatchFn,
    cleanup: CleanupFn,
    pub flavor: String,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub lib_path: String,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            (self.cleanup)();
            if !self.handle.is_null() {
                dlclose(self.handle);
            }
        }
    }
}

fn cuda_disabled_by_env() -> bool {
    if let Ok(v) = env::var("CUDA_VISIBLE_DEVICES") {
        let t = v.trim();
        if t.is_empty()
            || t == "-1"
            || t.eq_ignore_ascii_case("none")
            || t.eq_ignore_ascii_case("novisibledevices")
        {
            return true;
        }
    }
    false
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(p) = env::var("WINDOWMASKER_FAST_CUDA_LIB") {
        if !p.trim().is_empty() {
            paths.push(PathBuf::from(p));
            return paths;
        }
    }
    let names = [
        "libwindowmasker_fast_cuda.so",
        "libwindowmasker_fast_cuda_cu12.so",
    ];
    if let Ok(exe) = env::current_exe() {
        let resolved = exe.canonicalize().unwrap_or(exe);
        if let Some(dir) = resolved.parent() {
            for n in &names {
                paths.push(dir.join("../lib").join(n));
                paths.push(dir.join("lib").join(n));
                paths.push(dir.join(n));
            }
        }
    }
    for n in &names {
        paths.push(PathBuf::from(n));
    }
    paths
}

impl CudaBackend {
    pub fn try_load() -> Result<Self, String> {
        if cuda_disabled_by_env() {
            return Err("CUDA disabled via CUDA_VISIBLE_DEVICES".to_string());
        }

        let mut last_err = String::from("no CUDA backend library found");
        for path in candidate_lib_paths() {
            let path_str = path.to_string_lossy().into_owned();
            if path.components().count() > 1 && !path.exists() {
                continue;
            }
            let Ok(cpath) = CString::new(path_str.as_str()) else {
                continue;
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                last_err = format!("dlopen failed for {path_str}");
                continue;
            }
            unsafe {
                let probe_sym = dlsym(handle, c"wm_cuda_probe".as_ptr());
                let flavor_sym = dlsym(handle, c"wm_cuda_flavor".as_ptr());
                let mk_sym = dlsym(handle, c"wm_cuda_mk_counts".as_ptr());
                let mask_sym = dlsym(handle, c"wm_cuda_mask_batch".as_ptr());
                let dust_sym = dlsym(handle, c"wm_cuda_dust_batch".as_ptr());
                let clean_sym = dlsym(handle, c"wm_cuda_cleanup".as_ptr());
                if probe_sym.is_null()
                    || flavor_sym.is_null()
                    || mk_sym.is_null()
                    || mask_sym.is_null()
                    || dust_sym.is_null()
                    || clean_sym.is_null()
                {
                    dlclose(handle);
                    last_err = format!("missing required symbols in {path_str}");
                    continue;
                }
                let probe: ProbeFn = std::mem::transmute(probe_sym);
                let flavor_fn: FlavorFn = std::mem::transmute(flavor_sym);
                let mk_counts: MkCountsFn = std::mem::transmute(mk_sym);
                let mask_batch: MaskBatchFn = std::mem::transmute(mask_sym);
                let dust_batch: DustBatchFn = std::mem::transmute(dust_sym);
                let cleanup: CleanupFn = std::mem::transmute(clean_sym);

                let mut dev_count: c_int = 0;
                let mut name_buf = [0u8; 256];
                let mut cc_maj: c_int = 0;
                let mut cc_min: c_int = 0;
                let rc = probe(
                    &mut dev_count,
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len(),
                    &mut cc_maj,
                    &mut cc_min,
                );
                if rc != WM_CUDA_OK || dev_count <= 0 {
                    dlclose(handle);
                    last_err = format!(
                        "CUDA probe failed for {path_str} (rc={rc}, devices={dev_count})"
                    );
                    continue;
                }
                let flavor_ptr = flavor_fn();
                let flavor = if flavor_ptr.is_null() {
                    "unknown".to_string()
                } else {
                    CStr::from_ptr(flavor_ptr).to_string_lossy().into_owned()
                };
                let dev_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                return Ok(Self {
                    handle,
                    mk_counts,
                    mask_batch,
                    dust_batch,
                    cleanup,
                    flavor,
                    device_name: dev_name,
                    cc_major: cc_maj,
                    cc_minor: cc_min,
                    lib_path: path_str,
                });
            }
        }
        Err(last_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mk_counts(
        &self,
        flat_ascii: &[u8],
        seq_offsets: &[u64],
        seq_lens: &[u32],
        unit_len: u32,
        user_t_low: Option<u32>,
        user_t_high: Option<u32>,
        meta: Option<String>,
    ) -> Result<Option<UnitCounts>, String> {
        if unit_len == 0 || unit_len > 13 {
            return Ok(None);
        }
        let table_size = 1usize << (2 * unit_len);
        let mut cap: usize = (table_size / 8).clamp(65_536, 16_777_216);
        loop {
            let mut hist = [0u64; 501];
            let mut ecodes: u64 = 0;
            let mut t_low: u32 = 0;
            let mut t_extend: u32 = 0;
            let mut t_thres: u32 = 0;
            let mut t_high: u32 = 0;
            let mut out_codes = vec![0u32; cap];
            let mut out_counts = vec![0u32; cap];
            let mut n_entries: u32 = 0;

            let rc = unsafe {
                (self.mk_counts)(
                    flat_ascii.as_ptr(),
                    flat_ascii.len(),
                    seq_offsets.as_ptr(),
                    seq_lens.as_ptr(),
                    seq_lens.len() as u32,
                    unit_len,
                    user_t_low.unwrap_or(0),
                    user_t_high.unwrap_or(0),
                    hist.as_mut_ptr(),
                    &mut ecodes,
                    &mut t_low,
                    &mut t_extend,
                    &mut t_thres,
                    &mut t_high,
                    out_codes.as_mut_ptr(),
                    out_counts.as_mut_ptr(),
                    cap as u32,
                    &mut n_entries,
                )
            };
            if rc == WM_CUDA_ERR_UNSUPP {
                return Ok(None);
            }
            if rc == WM_CUDA_ERR_OVERFLOW {
                cap = (n_entries as usize).saturating_add(4096);
                continue;
            }
            if rc != WM_CUDA_OK {
                return Err(format!("CUDA mk_counts failed with status {rc}"));
            }
            let n = n_entries as usize;
            let mut entries = Vec::with_capacity(n);
            for i in 0..n {
                entries.push((out_codes[i], out_counts[i]));
            }
            let store_low = user_t_low.unwrap_or(t_low);
            return Ok(Some(UnitCounts {
                unit_len,
                t_low,
                t_extend,
                t_threshold: t_thres,
                t_high,
                meta,
                entries,
                ecodes: Some(ecodes),
                hist_501: Some(hist),
                store_low,
            }));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mask_batch(
        &self,
        flat_ascii: &[u8],
        seq_offsets: &[u64],
        seq_lens: &[u32],
        unit_len: u32,
        win_len: usize,
        ext_sum: u64,
        thr_sum: u64,
        scores_table: &[u16],
    ) -> Result<Option<Vec<(u32, ExtComp)>>, String> {
        if unit_len == 0
            || unit_len > 13
            || win_len > 128
            || ext_sum > u32::MAX as u64
            || thr_sum > u32::MAX as u64
        {
            return Ok(None);
        }
        let mut cap: usize = (flat_ascii.len() / 32).clamp(65_536, 32_000_000);
        loop {
            let mut out = vec![
                WmCudaComp {
                    seq_id: 0,
                    ext_start: 0,
                    ext_end: 0,
                    trig_start: u32::MAX,
                    trig_end: 0,
                };
                cap
            ];
            let mut n_comps: u32 = 0;
            let rc = unsafe {
                (self.mask_batch)(
                    flat_ascii.as_ptr(),
                    flat_ascii.len(),
                    seq_offsets.as_ptr(),
                    seq_lens.as_ptr(),
                    seq_lens.len() as u32,
                    unit_len,
                    win_len as u32,
                    ext_sum as u32,
                    thr_sum as u32,
                    scores_table.as_ptr(),
                    scores_table.len(),
                    out.as_mut_ptr(),
                    cap as u32,
                    &mut n_comps,
                )
            };
            if rc == WM_CUDA_ERR_UNSUPP {
                return Ok(None);
            }
            if rc == WM_CUDA_ERR_OVERFLOW {
                cap = (n_comps as usize).saturating_add(4096);
                continue;
            }
            if rc != WM_CUDA_OK {
                return Err(format!("CUDA mask_batch failed with status {rc}"));
            }
            let n = n_comps as usize;
            let mut res = Vec::with_capacity(n);
            for c in out.iter().take(n) {
                res.push((
                    c.seq_id,
                    ExtComp {
                        ext_start: c.ext_start,
                        ext_end: c.ext_end,
                        trig_start: c.trig_start,
                        trig_end: c.trig_end,
                    },
                ));
            }
            return Ok(Some(res));
        }
    }

    pub fn dust_batch(
        &self,
        flat_ascii: &[u8],
        seq_offsets: &[u64],
        seq_lens: &[u32],
        window: usize,
        level: usize,
    ) -> Result<Vec<(u32, u32, u32)>, String> {
        let mut cap: usize = (flat_ascii.len() / 64).clamp(65_536, 32_000_000);
        loop {
            let mut out_sid = vec![0u32; cap];
            let mut out_from = vec![0u32; cap];
            let mut out_to = vec![0u32; cap];
            let mut hit_count: u32 = 0;
            let rc = unsafe {
                (self.dust_batch)(
                    flat_ascii.as_ptr(),
                    flat_ascii.len(),
                    seq_offsets.as_ptr(),
                    seq_lens.as_ptr(),
                    seq_lens.len() as u32,
                    window as u32,
                    level as u32,
                    out_sid.as_mut_ptr(),
                    out_from.as_mut_ptr(),
                    out_to.as_mut_ptr(),
                    cap as u32,
                    &mut hit_count,
                )
            };
            if rc == WM_CUDA_ERR_OVERFLOW {
                cap = (hit_count as usize).saturating_add(4096);
                continue;
            }
            if rc != WM_CUDA_OK {
                return Err(format!("CUDA dust_batch failed with status {rc}"));
            }
            let n = hit_count as usize;
            let mut res = Vec::with_capacity(n);
            for i in 0..n {
                res.push((out_sid[i], out_from[i], out_to[i]));
            }
            return Ok(res);
        }
    }
}
