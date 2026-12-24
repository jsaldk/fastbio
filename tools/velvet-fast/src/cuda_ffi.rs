//! Runtime `dlopen` loader for the optional CUDA 13 / CUDA 12 shims.
//! Never loads any CUDA library in default `--device cpu` mode.

use std::env;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuKmerRec {
    pub key: u64,
    pub count: u32,
    pub pad: u32,
    pub edge_cov: [u8; 8],
}

type ProbeFn = unsafe extern "C" fn(*mut c_int, *mut c_char, usize) -> c_int;
type ExtractFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u64,
    usize,
    u32,
    c_int,
    *mut GpuKmerRec,
    usize,
    *mut usize,
    *mut c_char,
    usize,
) -> c_int;
type MajorFn = unsafe extern "C" fn() -> c_int;

pub struct CudaBackend {
    handle: *mut c_void,
    probe_fn: ProbeFn,
    extract_fn: ExtractFn,
    major_fn: MajorFn,
    pub device_name: String,
    pub toolkit_major: i32,
    pub lib_path: String,
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = env::var("VELVET_FAST_CUDA_LIB") {
        if !p.is_empty() {
            out.push(PathBuf::from(p));
        }
    }
    let names = ["libvelvet_fast_cuda.so", "libvelvet_fast_cuda_cu12.so"];
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in &names {
                out.push(dir.join(n));
                out.push(dir.join("../lib").join(n));
            }
        }
    }
    for n in &names {
        out.push(PathBuf::from(n));
    }
    out
}

impl CudaBackend {
    pub fn try_load() -> Result<Self, String> {
        let mut last_err = String::from("no CUDA shim library found");
        for path in candidate_lib_paths() {
            if !path.exists() && path.is_absolute() {
                continue;
            }
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                last_err = format!("dlopen failed for {}", path.display());
                continue;
            }
            unsafe {
                let p_sym = dlsym(handle, b"vf_cuda_probe\0".as_ptr() as *const c_char);
                let e_sym = dlsym(handle, b"vf_cuda_extract_kmers\0".as_ptr() as *const c_char);
                let m_sym = dlsym(handle, b"vf_cuda_toolkit_major\0".as_ptr() as *const c_char);
                if p_sym.is_null() || e_sym.is_null() || m_sym.is_null() {
                    dlclose(handle);
                    last_err = format!("missing required symbols in {}", path.display());
                    continue;
                }
                let probe_fn: ProbeFn = std::mem::transmute(p_sym);
                let extract_fn: ExtractFn = std::mem::transmute(e_sym);
                let major_fn: MajorFn = std::mem::transmute(m_sym);

                let mut ndev: c_int = 0;
                let mut name_buf = [0u8; 256];
                let ok = probe_fn(&mut ndev, name_buf.as_mut_ptr() as *mut c_char, name_buf.len());
                if ok != 1 || ndev < 1 {
                    dlclose(handle);
                    last_err = format!(
                        "CUDA device unavailable via {} (ok={ok}, ndev={ndev})",
                        path.display()
                    );
                    continue;
                }
                let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                let toolkit_major = major_fn();
                return Ok(Self {
                    handle,
                    probe_fn,
                    extract_fn,
                    major_fn,
                    device_name,
                    toolkit_major,
                    lib_path: path.display().to_string(),
                });
            }
        }
        Err(last_err)
    }

    pub fn probe_again(&self) -> bool {
        let mut ndev: c_int = 0;
        let mut name_buf = [0u8; 64];
        unsafe { (self.probe_fn)(&mut ndev, name_buf.as_mut_ptr() as *mut c_char, name_buf.len()) == 1 && ndev >= 1 }
    }

    pub fn major(&self) -> i32 {
        unsafe { (self.major_fn)() }
    }

    pub fn extract_kmers(
        &self,
        codes: &[u8],
        offsets: &[u64],
        k: u32,
        strand_specific: bool,
    ) -> Result<Vec<GpuKmerRec>, String> {
        let n_reads = offsets.len().saturating_sub(1);
        let mut err_buf = [0u8; 512];
        let mut count: usize = 0;

        // First call with NULL buffer to query exact number of unique k-mers.
        let rc = unsafe {
            (self.extract_fn)(
                codes.as_ptr(),
                codes.len(),
                offsets.as_ptr(),
                n_reads,
                k,
                if strand_specific { 1 } else { 0 },
                std::ptr::null_mut(),
                0,
                &mut count,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe {
                CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(format!("CUDA k-mer extraction failed (rc={rc}): {msg}"));
        }

        let mut out = vec![GpuKmerRec::default(); count];
        let mut written: usize = 0;
        let rc2 = unsafe {
            (self.extract_fn)(
                codes.as_ptr(),
                codes.len(),
                offsets.as_ptr(),
                n_reads,
                k,
                if strand_specific { 1 } else { 0 },
                out.as_mut_ptr(),
                out.len(),
                &mut written,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if rc2 != 0 {
            let msg = unsafe {
                CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(format!("CUDA k-mer download failed (rc={rc2}): {msg}"));
        }
        out.truncate(written);
        Ok(out)
    }
}
