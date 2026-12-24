// Optional dynamic loader for libcufflinks_fast_cuda.so / libcufflinks_fast_cuda_cu12.so.
// Never called in default --device cpu mode (zero CUDA libraries opened).

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CudaInfoRaw {
    pub flavor: [c_char; 16],
    pub device_name: [c_char; 128],
    pub device_index: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub total_mem_bytes: u64,
}

type FnInit = unsafe extern "C" fn(i32, *mut CudaInfoRaw) -> i32;
type FnEmBatch = unsafe extern "C" fn(
    u32,
    u32,
    u32,
    u32,
    *const u32,
    *const u32,
    *const f64,
    *const f64,
    *const u32,
    *const u32,
    u32,
    f64,
    *mut f64,
    *mut f64,
    *mut i32,
) -> i32;
type FnShutdown = unsafe extern "C" fn();

pub struct CudaBackend {
    handle: *mut c_void,
    fn_em_batch: FnEmBatch,
    fn_shutdown: FnShutdown,
    pub flavor: String,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(p) = std::env::var("CUFFLINKS_FAST_CUDA_LIB") {
        if !p.is_empty() {
            paths.push(PathBuf::from(p));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = exe.parent() {
            for sub in ["../lib", ".", "lib"] {
                for name in ["libcufflinks_fast_cuda.so", "libcufflinks_fast_cuda_cu12.so"] {
                    paths.push(dir.join(sub).join(name));
                }
            }
        }
    }
    paths.push(PathBuf::from("libcufflinks_fast_cuda.so"));
    paths.push(PathBuf::from("libcufflinks_fast_cuda_cu12.so"));
    paths
}

impl CudaBackend {
    pub fn try_load(device_index: i32) -> Result<Self, String> {
        let mut last_err = String::from("no CUDA shim library found");
        for path in candidate_lib_paths() {
            if path.is_absolute() && !path.exists() {
                continue;
            }
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(s) => s,
                Err(_) => continue,
            };
            unsafe {
                let handle = dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL);
                if handle.is_null() {
                    last_err = format!("dlopen failed for {}", path.display());
                    continue;
                }
                let sym_init = dlsym(handle, b"cufflinks_cuda_init\0".as_ptr() as *const c_char);
                let sym_em =
                    dlsym(handle, b"cufflinks_cuda_em_batch\0".as_ptr() as *const c_char);
                let sym_down =
                    dlsym(handle, b"cufflinks_cuda_shutdown\0".as_ptr() as *const c_char);
                if sym_init.is_null() || sym_em.is_null() || sym_down.is_null() {
                    dlclose(handle);
                    last_err = format!("missing CUDA shim symbols in {}", path.display());
                    continue;
                }
                let fn_init: FnInit = std::mem::transmute(sym_init);
                let fn_em_batch: FnEmBatch = std::mem::transmute(sym_em);
                let fn_shutdown: FnShutdown = std::mem::transmute(sym_down);

                let mut info = CudaInfoRaw {
                    flavor: [0; 16],
                    device_name: [0; 128],
                    device_index: 0,
                    cc_major: 0,
                    cc_minor: 0,
                    total_mem_bytes: 0,
                };
                let rc = fn_init(device_index, &mut info);
                if rc != 0 {
                    dlclose(handle);
                    last_err = format!("cufflinks_cuda_init returned {rc} for {}", path.display());
                    continue;
                }
                let flavor = CStr::from_ptr(info.flavor.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                let device_name = CStr::from_ptr(info.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                return Ok(Self {
                    handle,
                    fn_em_batch,
                    fn_shutdown,
                    flavor,
                    device_name,
                    cc_major: info.cc_major,
                    cc_minor: info.cc_minor,
                });
            }
        }
        Err(last_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn em_batch(
        &self,
        n_loci: u32,
        total_tx: u32,
        total_ec: u32,
        total_nnz: u32,
        locus_tx_off: &[u32],
        locus_ec_off: &[u32],
        eff_len: &[f64],
        ec_counts: &[f64],
        ec_offsets: &[u32],
        ec_tx_idx: &[u32],
        max_iter: u32,
        tol: f64,
        out_alpha: &mut [f64],
        out_counts: &mut [f64],
        out_iters: &mut [i32],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.fn_em_batch)(
                n_loci,
                total_tx,
                total_ec,
                total_nnz,
                locus_tx_off.as_ptr(),
                locus_ec_off.as_ptr(),
                eff_len.as_ptr(),
                ec_counts.as_ptr(),
                ec_offsets.as_ptr(),
                ec_tx_idx.as_ptr(),
                max_iter,
                tol,
                out_alpha.as_mut_ptr(),
                out_counts.as_mut_ptr(),
                out_iters.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("cufflinks_cuda_em_batch returned {rc}"))
        }
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            (self.fn_shutdown)();
            dlclose(self.handle);
        }
    }
}
