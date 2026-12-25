use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;

#[repr(C)]
pub struct Am3dLocationWeights {
    pub conv1_w: *const f32, pub conv1_b: *const f32,
    pub conv2_w: *const f32, pub conv2_b: *const f32,
    pub conv3_w: *const f32, pub conv3_b: *const f32,
    pub conv4_w: *const f32, pub conv4_b: *const f32,
    pub conv5_w: *const f32, pub conv5_b: *const f32,
    pub conv6_w: *const f32, pub conv6_b: *const f32,
    pub conv7_w: *const f32, pub conv7_b: *const f32,
}

#[repr(C)]
pub struct Am3dIdentityWeights {
    pub conv1_w: *const f32, pub conv1_b: *const f32,
    pub conv2_w: *const f32, pub conv2_b: *const f32,
    pub conv4_w: *const f32, pub conv4_b: *const f32,
    pub conv5_w: *const f32, pub conv5_b: *const f32,
    pub conv6_w: *const f32, pub conv6_b: *const f32,
    pub fc1_id_w: *const f32, pub fc1_id_b: *const f32,
    pub fc2_id_w: *const f32, pub fc2_id_b: *const f32,
    pub fc3_id_w: *const f32, pub fc3_id_b: *const f32,
    pub fc1_geo_w: *const f32, pub fc1_geo_b: *const f32,
    pub fc2_geo_w: *const f32, pub fc2_geo_b: *const f32,
    pub fc3_geo_w: *const f32, pub fc3_geo_b: *const f32,
}

extern "C" {
    pub fn am3d_cpu_simd_level() -> c_int;
    pub fn am3d_cpu_loc_create(w: *const Am3dLocationWeights, num_threads: c_int) -> *mut c_void;
    pub fn am3d_cpu_loc_destroy(ctx: *mut c_void);
    pub fn am3d_cpu_scratch_create() -> *mut c_void;
    pub fn am3d_cpu_scratch_destroy(scratch: *mut c_void);
    pub fn am3d_cpu_loc_forward_box_scratch(
        ctx: *const c_void,
        scratch: *mut c_void,
        input_box: *const f32,
        output_box: *mut f32,
    );
    pub fn am3d_cpu_id_forward_site(
        w: *const Am3dIdentityWeights,
        input_box: *const f32,
        prob: f32,
        out_id6: *mut f32,
        out_geo7: *mut f32,
    );

    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

pub type FnCudaAvailable = unsafe extern "C" fn(*mut c_char, c_int, *mut usize) -> c_int;
pub type FnCudaLocCreate = unsafe extern "C" fn(*const Am3dLocationWeights) -> *mut c_void;
pub type FnCudaLocDestroy = unsafe extern "C" fn(*mut c_void);
pub type FnCudaLocForward =
    unsafe extern "C" fn(*mut c_void, *const f32, *mut f32, c_int, c_int) -> c_int;
pub type FnCudaIdForward = unsafe extern "C" fn(
    *const Am3dIdentityWeights,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    c_int,
) -> c_int;
pub type FnCudaPeakVram = unsafe extern "C" fn(*mut c_void) -> usize;

pub struct CudaLib {
    handle: *mut c_void,
    pub so_path: String,
    pub dev_name: String,
    pub total_mem_bytes: usize,
    pub loc_create: FnCudaLocCreate,
    pub loc_destroy: FnCudaLocDestroy,
    pub loc_forward: FnCudaLocForward,
    pub id_forward: FnCudaIdForward,
    pub peak_vram: FnCudaPeakVram,
}

impl Drop for CudaLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&ptr))
    }
}

/// Try loading dual CUDA 13/12 helper libraries via dlopen (cu13 first, then cu12).
pub fn try_load_cuda() -> Option<CudaLib> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("liballmetal3d_cuda_cu13.so"));
            candidates.push(dir.join("liballmetal3d_cuda_cu12.so"));
            candidates.push(dir.join("liballmetal3d_cuda.so"));
        }
    }
    if let Some(p) = option_env!("AM3D_CUDA_CU13_SO") {
        candidates.push(PathBuf::from(p));
    }
    if let Some(p) = option_env!("AM3D_CUDA_CU12_SO") {
        candidates.push(PathBuf::from(p));
    }

    for cand in candidates {
        if !cand.exists() {
            continue;
        }
        let Ok(cpath) = CString::new(cand.to_string_lossy().as_bytes()) else {
            continue;
        };
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            let err = unsafe {
                let p = dlerror();
                if p.is_null() { "unknown".to_string() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
            };
            eprintln!("[allmetal3d-fast] dlopen({}) skipped: {err}", cand.display());
            continue;
        }
        unsafe {
            let Some(f_avail) = load_sym::<FnCudaAvailable>(handle, "am3d_cuda_available") else {
                dlclose(handle);
                continue;
            };
            let mut name_buf = [0i8; 256];
            let mut total_mem: usize = 0;
            if f_avail(name_buf.as_mut_ptr(), 256, &mut total_mem) == 0 {
                dlclose(handle);
                continue;
            }
            let dev_name = CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned();
            let (
                Some(loc_create),
                Some(loc_destroy),
                Some(loc_forward),
                Some(id_forward),
                Some(peak_vram),
            ) = (
                load_sym::<FnCudaLocCreate>(handle, "am3d_cuda_loc_create"),
                load_sym::<FnCudaLocDestroy>(handle, "am3d_cuda_loc_destroy"),
                load_sym::<FnCudaLocForward>(handle, "am3d_cuda_loc_forward"),
                load_sym::<FnCudaIdForward>(handle, "am3d_cuda_id_forward"),
                load_sym::<FnCudaPeakVram>(handle, "am3d_cuda_peak_vram_bytes"),
            ) else {
                dlclose(handle);
                continue;
            };
            return Some(CudaLib {
                handle,
                so_path: cand.display().to_string(),
                dev_name,
                total_mem_bytes: total_mem,
                loc_create,
                loc_destroy,
                loc_forward,
                id_forward,
                peak_vram,
            });
        }
    }
    None
}
