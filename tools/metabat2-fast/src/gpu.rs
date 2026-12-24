//! Runtime-loaded (dlopen) Dual CUDA 13 / CUDA 12 GPU backend for metabat2-fast.
//!
//! CRITICAL: In default `--device cpu` mode, this module is NEVER invoked and
//! performs ZERO `dlopen` / CUDA / NVIDIA driver lookups.

use crate::cli::DeviceMode;
use crate::simd::Mb2GraphParams;
use std::env;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
const LIB_CU13: &str = "libmetabat2_fast_cuda.so";
const LIB_CU12: &str = "libmetabat2_fast_cuda_cu12.so";

#[repr(C)]
struct Mb2GpuDeviceInfoRaw {
    name: [c_char; 128],
    cc_major: i32,
    cc_minor: i32,
    sms: i32,
    runtime_ver: i32,
    driver_ver: i32,
    total_mem: u64,
    free_mem: u64,
}

type FnFlavor = unsafe extern "C" fn() -> *const c_char;
type FnDevCount = unsafe extern "C" fn(*mut i32) -> i32;
type FnDevInfo = unsafe extern "C" fn(i32, *mut Mb2GpuDeviceInfoRaw) -> i32;
type FnBuildKnn = unsafe extern "C" fn(
    i32,
    *const i16,
    *const f32,
    *const f32,
    *const f32,
    *const Mb2GraphParams,
    *mut u32,
    *mut u32,
    *mut u16,
    *mut u32,
    *mut u16,
) -> i32;

pub struct GpuBackend {
    handle: *mut c_void,
    pub device_id: i32,
    pub flavor: String,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub lib_path: String,
    fn_build_knn: FnBuildKnn,
}

unsafe impl Send for GpuBackend {}

impl Drop for GpuBackend {
    fn drop(&mut self) {
        unsafe {
            if !self.handle.is_null() {
                dlclose(self.handle);
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    let p = dlsym(handle, name.as_ptr() as *const c_char);
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&p))
    }
}

fn candidate_lib_paths() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(explicit) = env::var("METABAT2_FAST_CUDA_LIB") {
        if !explicit.trim().is_empty() {
            out.push(explicit);
            return out;
        }
    }
    if let Ok(exe) = env::current_exe() {
        let resolved = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = resolved.parent() {
            for lib in [LIB_CU13, LIB_CU12] {
                let p1: PathBuf = dir.join("../lib").join(lib);
                if p1.exists() {
                    out.push(p1.to_string_lossy().into_owned());
                }
                let p2: PathBuf = dir.join(lib);
                if p2.exists() {
                    out.push(p2.to_string_lossy().into_owned());
                }
            }
        }
    }
    for lib in [LIB_CU13, LIB_CU12] {
        out.push(lib.to_string());
    }
    out
}

pub fn try_init_gpu(mode: DeviceMode, gpu_id: i32) -> Result<Option<GpuBackend>, String> {
    if mode == DeviceMode::Cpu {
        return Ok(None);
    }

    // Fast short-circuit when CUDA_VISIBLE_DEVICES is explicitly empty in auto mode
    if let Ok(vis) = env::var("CUDA_VISIBLE_DEVICES") {
        let trimmed = vis.trim();
        if trimmed.is_empty() || trimmed == "-1" || trimmed.eq_ignore_ascii_case("NoDevFiles") {
            if mode == DeviceMode::Auto {
                return Ok(None);
            }
        }
    }

    let mut errors = Vec::new();
    for path in candidate_lib_paths() {
        let cpath = match CString::new(path.as_str()) {
            Ok(c) => c,
            Err(_) => continue,
        };
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            errors.push(format!("{path}: dlopen failed"));
            continue;
        }
        unsafe {
            let fn_flavor: Option<FnFlavor> = load_sym(handle, b"mb2_cuda_flavor\0");
            let fn_count: Option<FnDevCount> = load_sym(handle, b"mb2_cuda_device_count\0");
            let fn_info: Option<FnDevInfo> = load_sym(handle, b"mb2_cuda_device_info\0");
            let fn_build_knn: Option<FnBuildKnn> = load_sym(handle, b"mb2_cuda_build_knn\0");

            let (Some(fn_flavor), Some(fn_count), Some(fn_info), Some(fn_build_knn)) =
                (fn_flavor, fn_count, fn_info, fn_build_knn)
            else {
                dlclose(handle);
                errors.push(format!("{path}: missing symbols"));
                continue;
            };

            let mut dev_count = 0i32;
            let rc_cnt = fn_count(&mut dev_count);
            if rc_cnt != 0 || dev_count <= 0 {
                dlclose(handle);
                errors.push(format!("{path}: no usable CUDA devices (rc={rc_cnt}, count={dev_count})"));
                continue;
            }
            if gpu_id >= dev_count {
                dlclose(handle);
                errors.push(format!("{path}: gpu_id={gpu_id} >= device_count={dev_count}"));
                continue;
            }

            let mut raw_info = Mb2GpuDeviceInfoRaw {
                name: [0; 128],
                cc_major: 0,
                cc_minor: 0,
                sms: 0,
                runtime_ver: 0,
                driver_ver: 0,
                total_mem: 0,
                free_mem: 0,
            };
            let rc_info = fn_info(gpu_id, &mut raw_info);
            if rc_info != 0 {
                dlclose(handle);
                errors.push(format!("{path}: device_info failed (rc={rc_info})"));
                continue;
            }

            let flavor_ptr = fn_flavor();
            let flavor = if flavor_ptr.is_null() {
                "cuda".to_string()
            } else {
                CStr::from_ptr(flavor_ptr).to_string_lossy().into_owned()
            };
            let device_name = CStr::from_ptr(raw_info.name.as_ptr())
                .to_string_lossy()
                .into_owned();

            return Ok(Some(GpuBackend {
                handle,
                device_id: gpu_id,
                flavor,
                device_name,
                cc_major: raw_info.cc_major,
                cc_minor: raw_info.cc_minor,
                lib_path: path,
                fn_build_knn,
            }));
        }
    }

    match mode {
        DeviceMode::Auto => Ok(None),
        DeviceMode::Gpu => Err(format!(
            "Requested --device gpu, but no CUDA backend could be initialized: {}",
            errors.join("; ")
        )),
        DeviceMode::Cpu => Ok(None),
    }
}

impl GpuBackend {
    #[allow(clippy::too_many_arguments)]
    pub fn build_knn(
        &self,
        tnf_q14: &[i16],
        inv_len: &[f32],
        abd_mean: &[f32],
        abd_var: &[f32],
        params: &Mb2GraphParams,
        out_nbr: &mut [u32],
        out_score: &mut [u32],
        out_ptnf: &mut [u16],
        out_deg: &mut [u32],
        out_best_tnf: &mut [u16],
    ) -> Result<(), String> {
        let mean_ptr = if abd_mean.is_empty() {
            std::ptr::null()
        } else {
            abd_mean.as_ptr()
        };
        let var_ptr = if abd_var.is_empty() {
            std::ptr::null()
        } else {
            abd_var.as_ptr()
        };
        let rc = unsafe {
            (self.fn_build_knn)(
                self.device_id,
                tnf_q14.as_ptr(),
                inv_len.as_ptr(),
                mean_ptr,
                var_ptr,
                params as *const Mb2GraphParams,
                out_nbr.as_mut_ptr(),
                out_score.as_mut_ptr(),
                out_ptnf.as_mut_ptr(),
                out_deg.as_mut_ptr(),
                out_best_tnf.as_mut_ptr(),
            )
        };
        if rc != 0 {
            Err(format!("CUDA kernel mb2_cuda_build_knn failed with cudaError={rc}"))
        } else {
            Ok(())
        }
    }
}
