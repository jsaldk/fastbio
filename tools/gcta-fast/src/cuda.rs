use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;

type FnInit = unsafe extern "C" fn() -> c_int;
type FnShutdown = unsafe extern "C" fn();
type FnDeviceName = unsafe extern "C" fn(buf: *mut c_char, len: c_int) -> c_int;
type FnSyrkAccum = unsafe extern "C" fn(
    w_host: *const f64,
    n: usize,
    k_padded: usize,
    c_host: *mut f64,
) -> c_int;
type FnSyrkInitAcc = unsafe extern "C" fn(n: usize) -> c_int;
type FnSyrkPushChunk = unsafe extern "C" fn(w_host: *const f64, n: usize, k_padded: usize) -> c_int;
type FnSyrkFinalize = unsafe extern "C" fn(c_host: *mut f64, n: usize) -> c_int;
type FnSyrkFree = unsafe extern "C" fn();

pub struct CudaBackend {
    handle: *mut c_void,
    fn_shutdown: FnShutdown,
    fn_device_name: FnDeviceName,
    fn_syrk_accum: FnSyrkAccum,
    fn_syrk_init_acc: Option<FnSyrkInitAcc>,
    fn_syrk_push_chunk: Option<FnSyrkPushChunk>,
    fn_syrk_finalize: Option<FnSyrkFinalize>,
    fn_syrk_free: Option<FnSyrkFree>,
    pub lib_path: String,
    pub device_name: String,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            if let Some(f) = self.fn_syrk_free {
                f();
            }
            (self.fn_shutdown)();
            if !self.handle.is_null() {
                dlclose(self.handle);
            }
        }
    }
}

fn candidate_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(p) = std::env::var("GCTA_FAST_CUDA_LIB") {
        if !p.is_empty() {
            paths.push(PathBuf::from(p));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let exe_real = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = exe_real.parent() {
            paths.push(dir.join("../lib/libgcta_fast_cuda.so"));
            paths.push(dir.join("../lib/libgcta_fast_cuda_cu12.so"));
            paths.push(dir.join("libgcta_fast_cuda.so"));
            paths.push(dir.join("libgcta_fast_cuda_cu12.so"));
        }
    }
    paths.push(PathBuf::from("libgcta_fast_cuda.so"));
    paths.push(PathBuf::from("libgcta_fast_cuda_cu12.so"));
    paths
}

impl CudaBackend {
    pub fn load() -> Result<Self, String> {
        let mut errors = Vec::new();
        for path in candidate_paths() {
            let p_str = path.to_string_lossy().into_owned();
            if path.is_absolute() && !path.exists() {
                continue;
            }
            let c_path = match CString::new(p_str.as_str()) {
                Ok(s) => s,
                Err(_) => continue,
            };
            unsafe {
                let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
                if handle.is_null() {
                    let err_p = dlerror();
                    let err = if err_p.is_null() {
                        "unknown dlopen error".to_string()
                    } else {
                        CStr::from_ptr(err_p).to_string_lossy().into_owned()
                    };
                    errors.push(format!("{}: {}", p_str, err));
                    continue;
                }

                let sym_init = dlsym(handle, b"gcta_cuda_init\0".as_ptr() as *const c_char);
                let sym_shutdown = dlsym(handle, b"gcta_cuda_shutdown\0".as_ptr() as *const c_char);
                let sym_name = dlsym(handle, b"gcta_cuda_device_name\0".as_ptr() as *const c_char);
                let sym_syrk = dlsym(handle, b"gcta_cuda_syrk_accum_f64\0".as_ptr() as *const c_char);

                if sym_init.is_null() || sym_shutdown.is_null() || sym_name.is_null() || sym_syrk.is_null() {
                    dlclose(handle);
                    errors.push(format!("{}: missing required symbols", p_str));
                    continue;
                }

                let fn_init: FnInit = std::mem::transmute(sym_init);
                let fn_shutdown: FnShutdown = std::mem::transmute(sym_shutdown);
                let fn_device_name: FnDeviceName = std::mem::transmute(sym_name);
                let fn_syrk_accum: FnSyrkAccum = std::mem::transmute(sym_syrk);

                let rc = fn_init();
                if rc != 0 {
                    dlclose(handle);
                    errors.push(format!("{}: gcta_cuda_init returned {}", p_str, rc));
                    continue;
                }

                let mut name_buf = [0u8; 256];
                let name_rc = fn_device_name(name_buf.as_mut_ptr() as *mut c_char, name_buf.len() as c_int);
                let device_name = if name_rc == 0 {
                    CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .into_owned()
                } else {
                    "CUDA device".to_string()
                };

                let sym_init_acc = dlsym(handle, b"gcta_cuda_syrk_init_acc\0".as_ptr() as *const c_char);
                let sym_push = dlsym(handle, b"gcta_cuda_syrk_push_chunk\0".as_ptr() as *const c_char);
                let sym_fin = dlsym(handle, b"gcta_cuda_syrk_finalize\0".as_ptr() as *const c_char);
                let sym_free = dlsym(handle, b"gcta_cuda_syrk_free\0".as_ptr() as *const c_char);

                return Ok(Self {
                    handle,
                    fn_shutdown,
                    fn_device_name,
                    fn_syrk_accum,
                    fn_syrk_init_acc: if sym_init_acc.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute(sym_init_acc))
                    },
                    fn_syrk_push_chunk: if sym_push.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute(sym_push))
                    },
                    fn_syrk_finalize: if sym_fin.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute(sym_fin))
                    },
                    fn_syrk_free: if sym_free.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute(sym_free))
                    },
                    lib_path: p_str,
                    device_name,
                });
            }
        }
        Err(format!(
            "failed to load CUDA backend library: {}",
            if errors.is_empty() {
                "no candidate libraries found".to_string()
            } else {
                errors.join("; ")
            }
        ))
    }

    pub fn has_streaming_syrk(&self) -> bool {
        self.fn_syrk_init_acc.is_some()
            && self.fn_syrk_push_chunk.is_some()
            && self.fn_syrk_finalize.is_some()
            && self.fn_syrk_free.is_some()
    }

    pub fn syrk_init_acc(&self, n: usize) -> Result<(), String> {
        let f = self.fn_syrk_init_acc.ok_or("streaming syrk unavailable")?;
        let rc = unsafe { f(n) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("gcta_cuda_syrk_init_acc failed with code {}", rc))
        }
    }

    pub fn syrk_push_chunk(&self, w_host: &[f64], n: usize, k_padded: usize) -> Result<(), String> {
        let f = self.fn_syrk_push_chunk.ok_or("streaming syrk unavailable")?;
        let rc = unsafe { f(w_host.as_ptr(), n, k_padded) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("gcta_cuda_syrk_push_chunk failed with code {}", rc))
        }
    }

    pub fn syrk_finalize(&self, c_host: &mut [f64], n: usize) -> Result<(), String> {
        let f = self.fn_syrk_finalize.ok_or("streaming syrk unavailable")?;
        let rc = unsafe { f(c_host.as_mut_ptr(), n) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("gcta_cuda_syrk_finalize failed with code {}", rc))
        }
    }

    #[allow(dead_code)]
    pub fn syrk_accum(&self, w_host: &[f64], n: usize, k_padded: usize, c_host: &mut [f64]) -> Result<(), String> {
        let rc = unsafe { (self.fn_syrk_accum)(w_host.as_ptr(), n, k_padded, c_host.as_mut_ptr()) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("gcta_cuda_syrk_accum_f64 failed with code {}", rc))
        }
    }

    #[allow(dead_code)]
    pub fn refresh_device_name(&self) -> String {
        let mut name_buf = [0u8; 256];
        let rc = unsafe { (self.fn_device_name)(name_buf.as_mut_ptr() as *mut c_char, name_buf.len() as c_int) };
        if rc == 0 {
            unsafe {
                CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            }
        } else {
            self.device_name.clone()
        }
    }
}
