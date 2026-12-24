use std::ffi::{c_char, c_int, c_void, CString};
use std::path::PathBuf;

use crate::kmer::Kmer;

const RTLD_NOW: c_int = 2;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FnInit = unsafe extern "C" fn() -> c_int;
type FnUploadReads = unsafe extern "C" fn(*const u8, usize, *const usize, usize) -> c_int;
type FnCountEdges = unsafe extern "C" fn(
    usize,          // k
    u32,            // min_count
    *mut *mut u64,  // out_keys (4 * u64 per edge)
    *mut *mut u32,  // out_counts (u32 per edge)
    *mut usize,     // out_n
) -> c_int;
type FnFreeEdges = unsafe extern "C" fn(*mut u64, *mut u32);
type FnShutdown = unsafe extern "C" fn();

pub struct GpuCtx {
    handle: *mut c_void,
    fn_upload: FnUploadReads,
    fn_count: FnCountEdges,
    fn_free_edges: FnFreeEdges,
    fn_shutdown: FnShutdown,
    pub shim_name: String,
}

unsafe impl Send for GpuCtx {}

impl Drop for GpuCtx {
    fn drop(&mut self) {
        unsafe {
            (self.fn_shutdown)();
            if !self.handle.is_null() {
                dlclose(self.handle);
            }
        }
    }
}

fn candidate_paths() -> Vec<PathBuf> {
    let names = ["libidba_fast_cuda.so", "libidba_fast_cuda_cu12.so"];
    let mut paths = Vec::new();
    if let Ok(env_dir) = std::env::var("IDBA_FAST_CUDA_DIR") {
        let p = PathBuf::from(env_dir);
        for n in &names {
            paths.push(p.join(n));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in &names {
                paths.push(dir.join(n));
            }
            if let Some(parent) = dir.parent() {
                for n in &names {
                    paths.push(parent.join("lib").join(n));
                    paths.push(parent.join("cuda").join(n));
                }
            }
        }
    }
    for n in &names {
        paths.push(PathBuf::from(n));
    }
    paths
}

impl GpuCtx {
    pub fn try_init() -> Result<Self, String> {
        let mut last_err = String::from("no CUDA shim library found");
        for path in candidate_paths() {
            if !path.exists() {
                continue;
            }
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            unsafe {
                let handle = dlopen(cpath.as_ptr(), RTLD_NOW);
                if handle.is_null() {
                    last_err = format!("dlopen failed for {}", path.display());
                    continue;
                }
                let sym = |name: &str| -> Option<*mut c_void> {
                    let cn = CString::new(name).ok()?;
                    let p = dlsym(handle, cn.as_ptr());
                    if p.is_null() { None } else { Some(p) }
                };
                let (Some(p_init), Some(p_up), Some(p_cnt), Some(p_free), Some(p_shut)) = (
                    sym("idba_gpu_init"),
                    sym("idba_gpu_upload_reads"),
                    sym("idba_gpu_count_edges"),
                    sym("idba_gpu_free_edges"),
                    sym("idba_gpu_shutdown"),
                ) else {
                    dlclose(handle);
                    last_err = format!("missing symbols in {}", path.display());
                    continue;
                };
                let fn_init: FnInit = std::mem::transmute(p_init);
                let rc = fn_init();
                if rc != 0 {
                    dlclose(handle);
                    last_err = format!("idba_gpu_init returned {} for {}", rc, path.display());
                    continue;
                }
                return Ok(Self {
                    handle,
                    fn_upload: std::mem::transmute::<*mut c_void, FnUploadReads>(p_up),
                    fn_count: std::mem::transmute::<*mut c_void, FnCountEdges>(p_cnt),
                    fn_free_edges: std::mem::transmute::<*mut c_void, FnFreeEdges>(p_free),
                    fn_shutdown: std::mem::transmute::<*mut c_void, FnShutdown>(p_shut),
                    shim_name: path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("cuda")
                        .to_string(),
                });
            }
        }
        Err(last_err)
    }

    pub fn upload_reads(&self, data: &[u8], offsets: &[usize]) -> Result<(), String> {
        let n_reads = offsets.len().saturating_sub(1);
        let rc = unsafe {
            (self.fn_upload)(data.as_ptr(), data.len(), offsets.as_ptr(), n_reads)
        };
        if rc != 0 {
            return Err(format!("idba_gpu_upload_reads failed with rc={}", rc));
        }
        Ok(())
    }

    pub fn count_edges(&self, k: usize, min_count: u32) -> Result<Vec<(Kmer, u32)>, String> {
        let mut keys_ptr: *mut u64 = std::ptr::null_mut();
        let mut counts_ptr: *mut u32 = std::ptr::null_mut();
        let mut out_n: usize = 0;
        let rc = unsafe {
            (self.fn_count)(k, min_count, &mut keys_ptr, &mut counts_ptr, &mut out_n)
        };
        if rc != 0 {
            return Err(format!("idba_gpu_count_edges failed with rc={}", rc));
        }
        let mut res = Vec::with_capacity(out_n);
        if out_n > 0 && !keys_ptr.is_null() && !counts_ptr.is_null() {
            unsafe {
                let keys = std::slice::from_raw_parts(keys_ptr, out_n * 4);
                let counts = std::slice::from_raw_parts(counts_ptr, out_n);
                for (i, &cnt) in counts.iter().enumerate().take(out_n) {
                    let base = i * 4;
                    res.push((
                        Kmer {
                            w: [keys[base], keys[base + 1], keys[base + 2], keys[base + 3]],
                        },
                        cnt,
                    ));
                }
                (self.fn_free_edges)(keys_ptr, counts_ptr);
            }
        }
        Ok(res)
    }
}
