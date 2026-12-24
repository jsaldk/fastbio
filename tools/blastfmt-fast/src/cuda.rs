use crate::simd::BfInterval;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_LAZY: c_int = 1;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FnDeviceCount = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnDeviceInfo = unsafe extern "C" fn(c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> c_int;
type FnScanLowerRuns = unsafe extern "C" fn(
    c_int,
    *const u8,
    usize,
    *mut BfInterval,
    usize,
    *mut usize,
    *mut u64,
) -> c_int;
type FnScanFastaBatch = unsafe extern "C" fn(
    c_int,
    *const u8,
    usize,
    *const u64,
    *const u64,
    usize,
    *mut BfInterval,
    usize,
    *mut u64,
    *mut usize,
) -> c_int;

pub struct CudaShim {
    handle: *mut c_void,
    fn_count: FnDeviceCount,
    fn_info: FnDeviceInfo,
    fn_scan_lower: FnScanLowerRuns,
    fn_scan_batch: FnScanFastaBatch,
    pub path: String,
}

unsafe impl Send for CudaShim {}
unsafe impl Sync for CudaShim {}

impl Drop for CudaShim {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

fn candidate_paths(explicit: Option<&str>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(p) = explicit {
        out.push(PathBuf::from(p));
        return out;
    }
    if let Ok(env_p) = std::env::var("BLASTFMT_CUDA_LIB") {
        if !env_p.is_empty() {
            out.push(PathBuf::from(env_p));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for lib in ["libblastfmt_fast_cuda.so", "libblastfmt_fast_cuda_cu12.so"] {
                out.push(dir.join("../lib").join(lib));
                out.push(dir.join("lib").join(lib));
                out.push(dir.join(lib));
            }
        }
    }
    for lib in ["libblastfmt_fast_cuda.so", "libblastfmt_fast_cuda_cu12.so"] {
        out.push(PathBuf::from(lib));
    }
    out
}

impl CudaShim {
    pub fn try_load(explicit: Option<&str>) -> Option<Self> {
        // Respect CUDA_VISIBLE_DEVICES="" cleanly without touching libcuda.
        if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES") {
            let t = vis.trim();
            if t.is_empty() || t == "-1" || t.eq_ignore_ascii_case("none") {
                return None;
            }
        }
        for path in candidate_paths(explicit) {
            if path.is_absolute() && !path.exists() {
                continue;
            }
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let h = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY) };
            if h.is_null() {
                continue;
            }
            let p_count = unsafe { dlsym(h, b"bf_cuda_device_count\0".as_ptr() as *const c_char) };
            let p_info = unsafe { dlsym(h, b"bf_cuda_device_info\0".as_ptr() as *const c_char) };
            let p_scan = unsafe { dlsym(h, b"bf_cuda_scan_lower_runs\0".as_ptr() as *const c_char) };
            let p_batch = unsafe { dlsym(h, b"bf_cuda_scan_fasta_batch\0".as_ptr() as *const c_char) };
            if p_count.is_null() || p_info.is_null() || p_scan.is_null() || p_batch.is_null() {
                unsafe { dlclose(h) };
                continue;
            }
            let shim = unsafe {
                CudaShim {
                    handle: h,
                    fn_count: std::mem::transmute::<*mut c_void, FnDeviceCount>(p_count),
                    fn_info: std::mem::transmute::<*mut c_void, FnDeviceInfo>(p_info),
                    fn_scan_lower: std::mem::transmute::<*mut c_void, FnScanLowerRuns>(p_scan),
                    fn_scan_batch: std::mem::transmute::<*mut c_void, FnScanFastaBatch>(p_batch),
                    path: path.to_string_lossy().into_owned(),
                }
            };
            let mut n: c_int = 0;
            let rc = unsafe { (shim.fn_count)(&mut n) };
            if rc == 0 && n > 0 {
                return Some(shim);
            }
        }
        None
    }

    pub fn device_count(&self) -> i32 {
        let mut n: c_int = 0;
        let rc = unsafe { (self.fn_count)(&mut n) };
        if rc == 0 {
            n
        } else {
            0
        }
    }

    pub fn device_name(&self, device_id: i32) -> Option<(String, i32, i32)> {
        let mut buf = [0u8; 256];
        let mut maj = 0i32;
        let mut min = 0i32;
        let rc = unsafe {
            (self.fn_info)(
                device_id,
                buf.as_mut_ptr() as *mut c_char,
                buf.len(),
                &mut maj,
                &mut min,
            )
        };
        if rc != 0 {
            return None;
        }
        let s = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .into_owned();
        Some((s, maj, min))
    }

    pub fn scan_lower_runs(&self, device_id: i32, data: &[u8]) -> Result<(Vec<BfInterval>, u64), i32> {
        let mut cap = (data.len() / 16).max(1024);
        let mut out = vec![BfInterval { from: 0, to: 0 }; cap];
        let mut count: usize = 0;
        let mut non_nl: u64 = 0;
        let mut rc = unsafe {
            (self.fn_scan_lower)(
                device_id,
                data.as_ptr(),
                data.len(),
                out.as_mut_ptr(),
                cap,
                &mut count,
                &mut non_nl,
            )
        };
        if rc == 2 {
            cap = count;
            out.resize(cap, BfInterval { from: 0, to: 0 });
            rc = unsafe {
                (self.fn_scan_lower)(
                    device_id,
                    data.as_ptr(),
                    data.len(),
                    out.as_mut_ptr(),
                    cap,
                    &mut count,
                    &mut non_nl,
                )
            };
        }
        if rc != 0 {
            return Err(rc);
        }
        out.truncate(count);
        Ok((out, non_nl))
    }

    pub fn scan_fasta_batch(
        &self,
        device_id: i32,
        raw: &[u8],
        starts: &[u64],
        ends: &[u64],
    ) -> Result<(Vec<BfInterval>, Vec<u64>), i32> {
        let n_seqs = starts.len();
        let mut offsets = vec![0u64; n_seqs + 1];
        let mut cap = (raw.len() / 16).max(1024);
        let mut out = vec![BfInterval { from: 0, to: 0 }; cap];
        let mut total: usize = 0;
        let mut rc = unsafe {
            (self.fn_scan_batch)(
                device_id,
                raw.as_ptr(),
                raw.len(),
                starts.as_ptr(),
                ends.as_ptr(),
                n_seqs,
                out.as_mut_ptr(),
                cap,
                offsets.as_mut_ptr(),
                &mut total,
            )
        };
        if rc == 2 {
            cap = total;
            out.resize(cap, BfInterval { from: 0, to: 0 });
            rc = unsafe {
                (self.fn_scan_batch)(
                    device_id,
                    raw.as_ptr(),
                    raw.len(),
                    starts.as_ptr(),
                    ends.as_ptr(),
                    n_seqs,
                    out.as_mut_ptr(),
                    cap,
                    offsets.as_mut_ptr(),
                    &mut total,
                )
            };
        }
        if rc != 0 {
            return Err(rc);
        }
        out.truncate(total);
        Ok((out, offsets))
    }
}
