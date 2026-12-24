use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

pub const SIMD_AUTO: c_int = 0;
pub const SIMD_SCALAR: c_int = 1;
pub const SIMD_AVX2: c_int = 2;
pub const SIMD_AVX512: c_int = 3;

extern "C" {
    pub fn gmap_simd_init(requested_tier: c_int) -> c_int;
    pub fn gmap_simd_active_tier() -> c_int;
    pub fn gmap_simd_tier_name(tier: c_int) -> *const c_char;
    pub fn gmap_count_mismatches(q: *const u8, r: *const u8, len: usize) -> u32;
    pub fn gmap_count_mismatches_capped(
        q: *const u8,
        r: *const u8,
        len: usize,
        max_mm: u32,
    ) -> u32;
    pub fn gmap_prefix_matches(
        q: *const u8,
        left_ref: *const u8,
        len: usize,
        pref: *mut u32,
    );
    pub fn gmap_suffix_matches(
        q: *const u8,
        right_ref: *const u8,
        len: usize,
        suff: *mut u32,
    );
}

pub fn simd_init(tier: c_int) -> &'static str {
    let active = unsafe { gmap_simd_init(tier) };
    let ptr = unsafe { gmap_simd_tier_name(active) };
    if ptr.is_null() {
        "scalar"
    } else {
        unsafe { CStr::from_ptr(ptr).to_str().unwrap_or("scalar") }
    }
}

pub fn simd_active_name() -> &'static str {
    let active = unsafe { gmap_simd_active_tier() };
    let ptr = unsafe { gmap_simd_tier_name(active) };
    if ptr.is_null() {
        "scalar"
    } else {
        unsafe { CStr::from_ptr(ptr).to_str().unwrap_or("scalar") }
    }
}

#[inline]
pub fn count_mismatches(q: &[u8], r: &[u8]) -> u32 {
    debug_assert_eq!(q.len(), r.len());
    unsafe { gmap_count_mismatches(q.as_ptr(), r.as_ptr(), q.len()) }
}

#[inline]
pub fn count_mismatches_capped(q: &[u8], r: &[u8], max_mm: u32) -> u32 {
    debug_assert_eq!(q.len(), r.len());
    unsafe { gmap_count_mismatches_capped(q.as_ptr(), r.as_ptr(), q.len(), max_mm) }
}

#[inline]
pub fn prefix_matches(q: &[u8], left_ref: &[u8], pref: &mut [u32]) {
    let len = q.len();
    debug_assert_eq!(left_ref.len(), len);
    debug_assert!(pref.len() > len);
    unsafe { gmap_prefix_matches(q.as_ptr(), left_ref.as_ptr(), len, pref.as_mut_ptr()) };
}

#[inline]
pub fn suffix_matches(q: &[u8], right_ref: &[u8], suff: &mut [u32]) {
    let len = q.len();
    debug_assert_eq!(right_ref.len(), len);
    debug_assert!(suff.len() > len);
    unsafe { gmap_suffix_matches(q.as_ptr(), right_ref.as_ptr(), len, suff.as_mut_ptr()) };
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type CudaInitFn = unsafe extern "C" fn(*const u8, usize, *mut c_char, usize) -> c_int;
type CudaBatchFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u32,
    *const u32,
    usize,
    *const u32,
    *const u32,
    usize,
    u32,
    *mut u32,
) -> c_int;
type CudaFreeFn = unsafe extern "C" fn();

pub struct CudaBackend {
    handle: *mut c_void,
    init_fn: CudaInitFn,
    batch_fn: CudaBatchFn,
    free_fn: CudaFreeFn,
    pub info: String,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl CudaBackend {
    pub fn try_load(genome: &[u8]) -> Result<Self, String> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(p) = std::env::var("GMAP_FAST_CUDA_LIB") {
            if !p.is_empty() {
                candidates.push(PathBuf::from(p));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("libgmap_fast_cuda.so"));
                candidates.push(dir.join("../lib/libgmap_fast_cuda.so"));
                candidates.push(dir.join("libgmap_fast_cuda_cu12.so"));
                candidates.push(dir.join("../lib/libgmap_fast_cuda_cu12.so"));
            }
        }
        candidates.push(PathBuf::from("libgmap_fast_cuda.so"));
        candidates.push(PathBuf::from("libgmap_fast_cuda_cu12.so"));

        let driver_c = CString::new("libcuda.so.1").unwrap();
        let driver = unsafe { dlopen(driver_c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if driver.is_null() {
            return Err("libcuda.so.1 not available".to_string());
        }
        let mut cu_driver_ver: c_int = 0;
        let sym_ver = CString::new("cuDriverGetVersion").unwrap();
        let p_ver = unsafe { dlsym(driver, sym_ver.as_ptr()) };
        if !p_ver.is_null() {
            let f: unsafe extern "C" fn(*mut c_int) -> c_int =
                unsafe { std::mem::transmute(p_ver) };
            let _ = unsafe { f(&mut cu_driver_ver) };
        }
        unsafe { dlclose(driver) };

        if cu_driver_ver > 0 && cu_driver_ver < 13000 {
            candidates.sort_by_key(|p| {
                if p.to_string_lossy().contains("cu12") {
                    0
                } else {
                    1
                }
            });
        }

        let mut last_err = "no CUDA plugin found".to_string();
        for path in candidates {
            let s = match path.to_str() {
                Some(s) => s,
                None => continue,
            };
            let c_path = match CString::new(s) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                continue;
            }
            let s_init = CString::new("gmap_cuda_init").unwrap();
            let s_batch = CString::new("gmap_cuda_batch_mismatch").unwrap();
            let s_free = CString::new("gmap_cuda_free").unwrap();
            let p_init = unsafe { dlsym(handle, s_init.as_ptr()) };
            let p_batch = unsafe { dlsym(handle, s_batch.as_ptr()) };
            let p_free = unsafe { dlsym(handle, s_free.as_ptr()) };
            if p_init.is_null() || p_batch.is_null() || p_free.is_null() {
                unsafe { dlclose(handle) };
                last_err = format!("missing symbols in {}", path.display());
                continue;
            }
            let init_fn: CudaInitFn = unsafe { std::mem::transmute(p_init) };
            let batch_fn: CudaBatchFn = unsafe { std::mem::transmute(p_batch) };
            let free_fn: CudaFreeFn = unsafe { std::mem::transmute(p_free) };
            let mut info_buf = vec![0u8; 256];
            let rc = unsafe {
                init_fn(
                    genome.as_ptr(),
                    genome.len(),
                    info_buf.as_mut_ptr() as *mut c_char,
                    info_buf.len(),
                )
            };
            let info = unsafe {
                CStr::from_ptr(info_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            if rc != 0 {
                unsafe { dlclose(handle) };
                last_err = format!("{}: {}", path.display(), info);
                continue;
            }
            return Ok(Self {
                handle,
                init_fn,
                batch_fn,
                free_fn,
                info: format!("{} via {}", info, path.file_name().unwrap_or_default().to_string_lossy()),
            });
        }
        Err(last_err)
    }

    pub fn batch_mismatch(
        &self,
        queries: &[u8],
        q_starts: &[u32],
        q_lens: &[u32],
        cand_q_idx: &[u32],
        cand_offsets: &[u32],
        max_mm: u32,
        out_mm: &mut [u32],
    ) -> Result<(), String> {
        let _ = self.init_fn;
        let rc = unsafe {
            (self.batch_fn)(
                queries.as_ptr(),
                queries.len(),
                q_starts.as_ptr(),
                q_lens.as_ptr(),
                q_lens.len(),
                cand_q_idx.as_ptr(),
                cand_offsets.as_ptr(),
                cand_offsets.len(),
                max_mm,
                out_mm.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("gmap_cuda_batch_mismatch failed with rc={rc}"))
        }
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            (self.free_fn)();
            dlclose(self.handle);
        }
    }
}
