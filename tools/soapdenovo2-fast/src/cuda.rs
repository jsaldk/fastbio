use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaEdgeCount {
    pub edge: u64,
    pub count: u32,
    pub _pad: u32,
}

type FnDeviceCount = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnDeviceInfo =
    unsafe extern "C" fn(c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> c_int;
type FnExtractAndCount = unsafe extern "C" fn(
    c_int,
    *const u8,
    usize,
    *const u64,
    usize,
    c_int,
    u32,
    *mut CudaEdgeCount,
    usize,
    *mut usize,
) -> c_int;

pub struct CudaBackend {
    pub lib_path: String,
    device_count_fn: FnDeviceCount,
    device_info_fn: FnDeviceInfo,
    extract_fn: FnExtractAndCount,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let names = [
        "libsoapdenovo2_fast_cuda.so",
        "libsoapdenovo2_fast_cuda_cu12.so",
    ];
    if let Ok(explicit) = std::env::var("SOAPDENOVO2_FAST_CUDA_LIB") {
        if !explicit.is_empty() {
            out.push(PathBuf::from(explicit));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = exe.parent() {
            for n in &names {
                out.push(dir.join(n));
                out.push(dir.join("../lib").join(n));
            }
        }
    }
    out
}

fn load_cuda_backend() -> Result<CudaBackend, String> {
    if let Ok(cvd) = std::env::var("CUDA_VISIBLE_DEVICES") {
        if cvd.trim().is_empty() || cvd.trim() == "-1" {
            return Err("CUDA_VISIBLE_DEVICES disables GPUs".to_string());
        }
    }
    let mut last_err = String::from("no CUDA shim library found");
    for path in candidate_lib_paths() {
        if !path.is_file() {
            continue;
        }
        let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
            Ok(s) => s,
            Err(_) => continue,
        };
        unsafe {
            dlerror();
            let handle = dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL);
            if handle.is_null() {
                let err_p = dlerror();
                last_err = if err_p.is_null() {
                    format!("dlopen failed for {}", path.display())
                } else {
                    CStr::from_ptr(err_p).to_string_lossy().into_owned()
                };
                continue;
            }
            let s_cnt = dlsym(handle, c"sd2_cuda_device_count".as_ptr());
            let s_info = dlsym(handle, c"sd2_cuda_device_info".as_ptr());
            let s_ext = dlsym(handle, c"sd2_cuda_extract_and_count_k31".as_ptr());
            if s_cnt.is_null() || s_info.is_null() || s_ext.is_null() {
                last_err = format!("missing expected symbols in {}", path.display());
                continue;
            }
            let device_count_fn: FnDeviceCount = std::mem::transmute(s_cnt);
            let device_info_fn: FnDeviceInfo = std::mem::transmute(s_info);
            let extract_fn: FnExtractAndCount = std::mem::transmute(s_ext);
            let mut n: c_int = 0;
            let rc = device_count_fn(&mut n);
            if rc != 0 || n <= 0 {
                last_err = format!("{} reported {} CUDA devices (rc={})", path.display(), n, rc);
                continue;
            }
            return Ok(CudaBackend {
                lib_path: path.display().to_string(),
                device_count_fn,
                device_info_fn,
                extract_fn,
            });
        }
    }
    Err(last_err)
}

static CUDA_BACKEND: OnceLock<Result<CudaBackend, String>> = OnceLock::new();

pub fn get_backend() -> Result<&'static CudaBackend, &'static str> {
    match CUDA_BACKEND.get_or_init(load_cuda_backend) {
        Ok(b) => Ok(b),
        Err(e) => Err(e.as_str()),
    }
}

impl CudaBackend {
    pub fn device_count(&self) -> Result<i32, i32> {
        let mut n: c_int = 0;
        let rc = unsafe { (self.device_count_fn)(&mut n) };
        if rc == 0 {
            Ok(n)
        } else {
            Err(rc)
        }
    }

    pub fn device_info(&self, device_id: i32) -> Result<(String, i32, i32), i32> {
        let mut buf = [0u8; 256];
        let mut maj: c_int = 0;
        let mut min: c_int = 0;
        let rc = unsafe {
            (self.device_info_fn)(
                device_id,
                buf.as_mut_ptr() as *mut c_char,
                buf.len(),
                &mut maj,
                &mut min,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let name = String::from_utf8_lossy(&buf[..end]).into_owned();
        Ok((name, maj, min))
    }

    pub fn extract_and_count_k31(
        &self,
        device_id: i32,
        read_bytes: &[u8],
        read_offsets: &[u64],
        k: usize,
        min_count: u32,
    ) -> Result<Vec<(u64, u32)>, String> {
        if read_offsets.len() < 2 {
            return Ok(Vec::new());
        }
        let n_reads = read_offsets.len() - 1;
        let mut cap = (read_bytes.len().saturating_sub(n_reads * k)).max(1024);
        let mut out_buf: Vec<CudaEdgeCount> = vec![CudaEdgeCount::default(); cap];
        let mut out_len: usize = 0;

        loop {
            let rc = unsafe {
                (self.extract_fn)(
                    device_id,
                    read_bytes.as_ptr(),
                    read_bytes.len(),
                    read_offsets.as_ptr(),
                    n_reads,
                    k as c_int,
                    min_count,
                    out_buf.as_mut_ptr(),
                    cap,
                    &mut out_len,
                )
            };
            if rc == 0 {
                let mut res = Vec::with_capacity(out_len);
                for e in &out_buf[..out_len] {
                    res.push((e.edge, e.count));
                }
                return Ok(res);
            } else if rc == 2 && out_len > cap {
                cap = out_len;
                out_buf.resize(cap, CudaEdgeCount::default());
            } else {
                return Err(format!("CUDA edge extraction failed with rc={rc}"));
            }
        }
    }
}
