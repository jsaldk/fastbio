//! Runtime `dlopen` loader for optional dual CUDA 13 / CUDA 12 GPU backend.
//! Never invoked in default `--device cpu` mode, guaranteeing 0 CUDA/NVIDIA library opens.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

#[repr(C)]
pub struct KmcCudaHandle {
    _private: [u8; 0],
}

type FnAbiVersion = unsafe extern "C" fn() -> u32;
type FnFlavor = unsafe extern "C" fn() -> *const c_char;
type FnLastError = unsafe extern "C" fn() -> *const c_char;
type FnProbe = unsafe extern "C" fn(*mut c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> c_int;
type FnCreate = unsafe extern "C" fn(c_int, c_int, u64) -> *mut KmcCudaHandle;
type FnDestroy = unsafe extern "C" fn(*mut KmcCudaHandle);
type FnIngest = unsafe extern "C" fn(*mut KmcCudaHandle, *const u8, usize, *mut u64) -> c_int;
type FnCountOcc = unsafe extern "C" fn(*mut KmcCudaHandle, *mut u64) -> c_int;
type FnExtractFiltered = unsafe extern "C" fn(
    *mut KmcCudaHandle,
    u64,
    u64,
    u64,
    *mut u64,
    *mut u32,
    usize,
    *mut usize,
    *mut u64,
    *mut u64,
    *mut u64,
    c_int,
) -> c_int;
type FnMemInfo = unsafe extern "C" fn(*mut KmcCudaHandle, *mut u64, *mut u64);

pub struct CudaBackend {
    dl_handle: *mut c_void,
    pub lib_path: PathBuf,
    pub flavor: String,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    fn_last_error: FnLastError,
    fn_create: FnCreate,
    fn_destroy: FnDestroy,
    fn_ingest: FnIngest,
    fn_count_occ: FnCountOcc,
    fn_extract_filtered: FnExtractFiltered,
    fn_mem_info: FnMemInfo,
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.dl_handle.is_null() {
            unsafe {
                dlclose(self.dl_handle);
            }
            self.dl_handle = std::ptr::null_mut();
        }
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Result<T, String> {
    let p = dlsym(handle, name.as_ptr() as *const c_char);
    if p.is_null() {
        let e = dlerror();
        let msg = if e.is_null() {
            "missing symbol".to_string()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        };
        return Err(format!("dlsym failed: {msg}"));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("KMC_FAST_CUDA_LIB") {
        if !p.is_empty() {
            out.push(PathBuf::from(p));
            return out;
        }
    }
    let names = ["libkmc_fast_cuda.so", "libkmc_fast_cuda_cu12.so"];
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(canon) = std::fs::canonicalize(&exe) {
            if let Some(dir) = canon.parent() {
                for name in &names {
                    out.push(dir.join("../lib").join(name));
                    out.push(dir.join(name));
                }
            }
        }
    }
    for name in &names {
        out.push(PathBuf::from(name));
    }
    out
}

impl CudaBackend {
    pub fn try_load() -> Result<Self, String> {
        let candidates = candidate_lib_paths();
        let mut errors = Vec::new();

        for path in candidates {
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                let err = unsafe {
                    let e = dlerror();
                    if e.is_null() {
                        "dlopen failed".to_string()
                    } else {
                        CStr::from_ptr(e).to_string_lossy().into_owned()
                    }
                };
                errors.push(format!("{}: {err}", path.display()));
                continue;
            }

            let loaded = unsafe {
                (|| -> Result<Self, String> {
                    let fn_abi: FnAbiVersion = load_sym(handle, b"kmc_cuda_abi_version\0")?;
                    let abi = fn_abi();
                    if abi != 1 {
                        return Err(format!("ABI mismatch: expected 1, got {abi}"));
                    }
                    let fn_flavor: FnFlavor = load_sym(handle, b"kmc_cuda_flavor\0")?;
                    let fn_last_error: FnLastError = load_sym(handle, b"kmc_cuda_last_error\0")?;
                    let fn_probe: FnProbe = load_sym(handle, b"kmc_cuda_probe\0")?;
                    let fn_create: FnCreate = load_sym(handle, b"kmc_cuda_create\0")?;
                    let fn_destroy: FnDestroy = load_sym(handle, b"kmc_cuda_destroy\0")?;
                    let fn_ingest: FnIngest = load_sym(handle, b"kmc_cuda_ingest\0")?;
                    let fn_count_occ: FnCountOcc = load_sym(handle, b"kmc_cuda_count_occupied\0")?;
                    let fn_extract_filtered: FnExtractFiltered =
                        load_sym(handle, b"kmc_cuda_extract_filtered\0")?;
                    let fn_mem_info: FnMemInfo = load_sym(handle, b"kmc_cuda_mem_info\0")?;

                    let mut dev_cnt: c_int = 0;
                    let mut name_buf = [0u8; 128];
                    let mut cc_maj: c_int = 0;
                    let mut cc_min: c_int = 0;
                    let prc = fn_probe(
                        &mut dev_cnt,
                        name_buf.as_mut_ptr() as *mut c_char,
                        name_buf.len(),
                        &mut cc_maj,
                        &mut cc_min,
                    );
                    if prc != 0 || dev_cnt <= 0 {
                        let eptr = fn_last_error();
                        let emsg = if eptr.is_null() {
                            "no CUDA device".to_string()
                        } else {
                            CStr::from_ptr(eptr).to_string_lossy().into_owned()
                        };
                        return Err(format!("CUDA probe failed: {emsg}"));
                    }
                    let flavor = CStr::from_ptr(fn_flavor()).to_string_lossy().into_owned();
                    let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .into_owned();
                    Ok(Self {
                        dl_handle: handle,
                        lib_path: path.clone(),
                        flavor,
                        device_name,
                        cc_major: cc_maj,
                        cc_minor: cc_min,
                        fn_last_error,
                        fn_create,
                        fn_destroy,
                        fn_ingest,
                        fn_count_occ,
                        fn_extract_filtered,
                        fn_mem_info,
                    })
                })()
            };

            match loaded {
                Ok(b) => return Ok(b),
                Err(e) => {
                    unsafe {
                        dlclose(handle);
                    }
                    errors.push(format!("{}: {e}", path.display()));
                }
            }
        }

        Err(format!(
            "failed to load usable CUDA backend ({})",
            errors.join("; ")
        ))
    }

    pub fn last_error(&self) -> String {
        unsafe {
            let p = (self.fn_last_error)();
            if p.is_null() {
                "unknown CUDA error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    pub fn create_ctx(
        &self,
        k: usize,
        canonical: bool,
        requested_slots: u64,
    ) -> Result<CudaCounterCtx<'_>, String> {
        let raw = unsafe { (self.fn_create)(k as c_int, if canonical { 1 } else { 0 }, requested_slots) };
        if raw.is_null() {
            return Err(format!("kmc_cuda_create failed: {}", self.last_error()));
        }
        let mut slots = 0u64;
        let mut vram = 0u64;
        unsafe {
            (self.fn_mem_info)(raw, &mut slots, &mut vram);
        }
        Ok(CudaCounterCtx {
            backend: self,
            raw,
            table_slots: slots,
            vram_bytes: vram,
        })
    }
}

pub struct CudaCounterCtx<'a> {
    backend: &'a CudaBackend,
    raw: *mut KmcCudaHandle,
    pub table_slots: u64,
    pub vram_bytes: u64,
}

impl<'a> Drop for CudaCounterCtx<'a> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                (self.backend.fn_destroy)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

pub struct CudaExtractStats {
    pub kept: usize,
    pub below_min: u64,
    pub above_max: u64,
    pub total_kmers: u64,
}

impl<'a> CudaCounterCtx<'a> {
    pub fn ingest(&mut self, seq: &[u8]) -> Result<(u64, bool), (i32, String)> {
        let mut dist = 0u64;
        let rc = unsafe { (self.backend.fn_ingest)(self.raw, seq.as_ptr(), seq.len(), &mut dist) };
        if rc < 0 {
            return Err((rc, self.backend.last_error()));
        }
        Ok((dist, rc == 1))
    }

    pub fn count_occupied(&self) -> Result<u64, String> {
        let mut n = 0u64;
        let rc = unsafe { (self.backend.fn_count_occ)(self.raw, &mut n) };
        if rc != 0 {
            return Err(self.backend.last_error());
        }
        Ok(n)
    }

    pub fn extract_filtered(
        &mut self,
        min_cnt: u64,
        max_cnt: u64,
        max_counter: u64,
        keys: &mut Vec<u64>,
        counts: &mut Vec<u32>,
        reset_after: bool,
    ) -> Result<CudaExtractStats, String> {
        let occ = self.count_occupied()? as usize;
        if occ == 0 {
            keys.clear();
            counts.clear();
            if reset_after {
                let mut n = 0usize;
                let mut bm = 0u64;
                let mut am = 0u64;
                let mut tk = 0u64;
                let rc = unsafe {
                    (self.backend.fn_extract_filtered)(
                        self.raw,
                        min_cnt,
                        max_cnt,
                        max_counter,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        0,
                        &mut n,
                        &mut bm,
                        &mut am,
                        &mut tk,
                        1,
                    )
                };
                if rc != 0 {
                    return Err(self.backend.last_error());
                }
            }
            return Ok(CudaExtractStats {
                kept: 0,
                below_min: 0,
                above_max: 0,
                total_kmers: 0,
            });
        }
        keys.resize(occ, 0);
        counts.resize(occ, 0);
        let mut actual = 0usize;
        let mut below_min = 0u64;
        let mut above_max = 0u64;
        let mut total_kmers = 0u64;
        let rc = unsafe {
            (self.backend.fn_extract_filtered)(
                self.raw,
                min_cnt,
                max_cnt,
                max_counter,
                keys.as_mut_ptr(),
                counts.as_mut_ptr(),
                occ,
                &mut actual,
                &mut below_min,
                &mut above_max,
                &mut total_kmers,
                if reset_after { 1 } else { 0 },
            )
        };
        if rc != 0 {
            return Err(format!(
                "kmc_cuda_extract_filtered failed: {}",
                self.backend.last_error()
            ));
        }
        keys.truncate(actual);
        counts.truncate(actual);
        Ok(CudaExtractStats {
            kept: actual,
            below_min,
            above_max,
            total_kmers,
        })
    }
}
