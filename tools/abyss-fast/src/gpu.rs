use std::ffi::{c_char, c_int, c_void, CString};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FnInit = unsafe extern "C" fn() -> c_int;
type FnCountKmers = unsafe extern "C" fn(
    *const u8,      // read_data
    usize,          // data_len
    *const usize,   // offsets (n_reads + 1)
    usize,          // n_reads
    usize,          // k
    *mut *mut u64,  // out_keys
    *mut *mut u32,  // out_cov_fwd
    *mut *mut u32,  // out_cov_rev
    *mut *mut u8,   // out_edges
    *mut usize,     // out_n
) -> c_int;
type FnFreeResult = unsafe extern "C" fn(*mut u64, *mut u32, *mut u32, *mut u8);
type FnShutdown = unsafe extern "C" fn();

pub struct GpuKmerBatch {
    pub keys: Vec<u64>,
    pub cov_fwd: Vec<u32>,
    pub cov_rev: Vec<u32>,
    pub edges: Vec<u8>,
}

pub struct GpuCtx {
    handle: *mut c_void,
    fn_count: FnCountKmers,
    fn_free: FnFreeResult,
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
    let names = ["libabyss_fast_cuda.so", "libabyss_fast_cuda_cu12.so"];
    let mut paths = Vec::new();
    if let Ok(env_dir) = std::env::var("ABYSS_FAST_CUDA_DIR") {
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
                let (Some(p_init), Some(p_cnt), Some(p_free), Some(p_shut)) = (
                    sym("abyss_gpu_init"),
                    sym("abyss_gpu_count_kmers"),
                    sym("abyss_gpu_free_result"),
                    sym("abyss_gpu_shutdown"),
                ) else {
                    dlclose(handle);
                    last_err = format!("missing symbols in {}", path.display());
                    continue;
                };
                let fn_init: FnInit = std::mem::transmute(p_init);
                let rc = fn_init();
                if rc != 0 {
                    dlclose(handle);
                    last_err = format!("abyss_gpu_init returned {} for {}", rc, path.display());
                    continue;
                }
                return Ok(Self {
                    handle,
                    fn_count: std::mem::transmute(p_cnt),
                    fn_free: std::mem::transmute(p_free),
                    fn_shutdown: std::mem::transmute(p_shut),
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

    pub fn count_kmers(&self, data: &[u8], offsets: &[usize], k: usize) -> Result<GpuKmerBatch, String> {
        let n_reads = offsets.len().saturating_sub(1);
        let mut keys_ptr: *mut u64 = std::ptr::null_mut();
        let mut cf_ptr: *mut u32 = std::ptr::null_mut();
        let mut cr_ptr: *mut u32 = std::ptr::null_mut();
        let mut ed_ptr: *mut u8 = std::ptr::null_mut();
        let mut out_n: usize = 0;

        let rc = unsafe {
            (self.fn_count)(
                data.as_ptr(),
                data.len(),
                offsets.as_ptr(),
                n_reads,
                k,
                &mut keys_ptr,
                &mut cf_ptr,
                &mut cr_ptr,
                &mut ed_ptr,
                &mut out_n,
            )
        };
        if rc != 0 {
            return Err(format!("abyss_gpu_count_kmers failed with rc={}", rc));
        }

        let mut keys = Vec::with_capacity(out_n);
        let mut cov_fwd = Vec::with_capacity(out_n);
        let mut cov_rev = Vec::with_capacity(out_n);
        let mut edges = Vec::with_capacity(out_n);
        if out_n > 0 && !keys_ptr.is_null() {
            unsafe {
                keys.extend_from_slice(std::slice::from_raw_parts(keys_ptr, out_n));
                cov_fwd.extend_from_slice(std::slice::from_raw_parts(cf_ptr, out_n));
                cov_rev.extend_from_slice(std::slice::from_raw_parts(cr_ptr, out_n));
                edges.extend_from_slice(std::slice::from_raw_parts(ed_ptr, out_n));
                (self.fn_free)(keys_ptr, cf_ptr, cr_ptr, ed_ptr);
            }
        }
        Ok(GpuKmerBatch { keys, cov_fwd, cov_rev, edges })
    }
}
