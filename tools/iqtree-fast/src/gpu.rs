use std::env;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FnFlavor = unsafe extern "C" fn() -> *const c_char;
type FnDevCount = unsafe extern "C" fn() -> i32;
type FnDevName = unsafe extern "C" fn(i32, *mut c_char, i32) -> i32;
type FnCreate = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const u8,
    *const u32,
    *const f64,
    *const f64,
) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnSetModel = unsafe extern "C" fn(
    *mut c_void,
    *const f64,
    *const f64,
    *const f64,
    *const f64,
    *const f64,
    *const f64,
    f64,
    *const f64,
) -> i32;
type FnPrune = unsafe extern "C" fn(*mut c_void, i32, i32, i32, f64, i32, i32, f64) -> i32;
type FnCopySlot = unsafe extern "C" fn(*mut c_void, i32, i32) -> i32;
type FnBranchEval = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    f64,
    i32,
    *mut f64,
    *mut f64,
    *mut f64,
) -> i32;
type FnOptBranch = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    f64,
    f64,
    f64,
    f64,
    i32,
    *mut f64,
    *mut f64,
    *mut i32,
) -> i32;
type FnSiteLnl =
    unsafe extern "C" fn(*mut c_void, i32, i32, i32, i32, f64, *mut f64, *mut f64) -> i32;

pub struct CudaApi {
    _handle: *mut c_void,
    pub lib_path: String,
    pub flavor: String,
    pub dev_count: i32,
    fn_dev_name: FnDevName,
    fn_create: FnCreate,
    fn_destroy: FnDestroy,
    fn_set_model: FnSetModel,
    fn_prune: FnPrune,
    fn_copy_slot: FnCopySlot,
    fn_branch_eval: FnBranchEval,
    fn_opt_branch: FnOptBranch,
    fn_site_lnl: FnSiteLnl,
}

unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

static CUDA_API: OnceLock<Option<CudaApi>> = OnceLock::new();

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = dlsym(handle, c.as_ptr());
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

fn try_load_path(path: &str) -> Option<CudaApi> {
    let cpath = CString::new(path).ok()?;
    unsafe {
        let handle = dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL);
        if handle.is_null() {
            return None;
        }
        let fn_flavor: FnFlavor = match load_sym(handle, "iq_cuda_flavor") {
            Some(f) => f,
            None => {
                dlclose(handle);
                return None;
            }
        };
        let fn_dev_count: FnDevCount = match load_sym(handle, "iq_cuda_device_count") {
            Some(f) => f,
            None => {
                dlclose(handle);
                return None;
            }
        };
        let fn_dev_name: FnDevName = match load_sym(handle, "iq_cuda_device_name") {
            Some(f) => f,
            None => {
                dlclose(handle);
                return None;
            }
        };
        let fn_create: FnCreate = match load_sym(handle, "iq_gpu_create") {
            Some(f) => f,
            None => {
                dlclose(handle);
                return None;
            }
        };
        let fn_destroy: FnDestroy = match load_sym(handle, "iq_gpu_destroy") {
            Some(f) => f,
            None => {
                dlclose(handle);
                return None;
            }
        };
        let fn_set_model: FnSetModel = match load_sym(handle, "iq_gpu_set_model") {
            Some(f) => f,
            None => {
                dlclose(handle);
                return None;
            }
        };
        let fn_prune: FnPrune = match load_sym(handle, "iq_gpu_prune") {
            Some(f) => f,
            None => {
                dlclose(handle);
                return None;
            }
        };
        let fn_copy_slot: FnCopySlot = match load_sym(handle, "iq_gpu_copy_slot") {
            Some(f) => f,
            None => {
                dlclose(handle);
                return None;
            }
        };
        let fn_branch_eval: FnBranchEval = match load_sym(handle, "iq_gpu_branch_eval") {
            Some(f) => f,
            None => {
                dlclose(handle);
                return None;
            }
        };
        let fn_opt_branch: FnOptBranch = match load_sym(handle, "iq_gpu_opt_branch") {
            Some(f) => f,
            None => {
                dlclose(handle);
                return None;
            }
        };
        let fn_site_lnl: FnSiteLnl = match load_sym(handle, "iq_gpu_site_lnl") {
            Some(f) => f,
            None => {
                dlclose(handle);
                return None;
            }
        };

        let dev_count = fn_dev_count();
        if dev_count <= 0 {
            dlclose(handle);
            return None;
        }
        let fptr = fn_flavor();
        let flavor = if fptr.is_null() {
            "unknown".to_string()
        } else {
            CStr::from_ptr(fptr).to_string_lossy().into_owned()
        };

        Some(CudaApi {
            _handle: handle,
            lib_path: path.to_string(),
            flavor,
            dev_count,
            fn_dev_name,
            fn_create,
            fn_destroy,
            fn_set_model,
            fn_prune,
            fn_copy_slot,
            fn_branch_eval,
            fn_opt_branch,
            fn_site_lnl,
        })
    }
}

pub fn load_cuda_api() -> Option<&'static CudaApi> {
    CUDA_API
        .get_or_init(|| {
            // Respect explicit CUDA_VISIBLE_DEVICES=""
            if let Ok(cvd) = env::var("CUDA_VISIBLE_DEVICES") {
                let t = cvd.trim();
                if t.is_empty() || t == "-1" || t.eq_ignore_ascii_case("none") {
                    return None;
                }
            }

            // 1. Explicit override via IQTREE_FAST_CUDA_LIB
            if let Ok(explicit) = env::var("IQTREE_FAST_CUDA_LIB") {
                if !explicit.trim().is_empty() {
                    return try_load_path(explicit.trim());
                }
            }

            // 2. Search relative to executable: <exe>/../lib, <exe>/lib, <exe>/ (CU13 before CU12)
            let names = ["libiqtree_fast_cuda.so", "libiqtree_fast_cuda_cu12.so"];
            let mut candidates: Vec<PathBuf> = Vec::new();
            if let Ok(exe) = env::current_exe() {
                if let Some(dir) = exe.parent() {
                    if let Some(parent) = dir.parent() {
                        for n in &names {
                            candidates.push(parent.join("lib").join(n));
                        }
                    }
                    for n in &names {
                        candidates.push(dir.join("lib").join(n));
                    }
                    for n in &names {
                        candidates.push(dir.join(n));
                    }
                }
            }
            for n in &names {
                candidates.push(PathBuf::from(n));
            }
            for cand in candidates {
                if let Some(s) = cand.to_str() {
                    if let Some(api) = try_load_path(s) {
                        return Some(api);
                    }
                }
            }
            None
        })
        .as_ref()
}

impl CudaApi {
    pub fn device_name(&self, dev: i32) -> String {
        let mut buf = [0u8; 256];
        let rc = unsafe { (self.fn_dev_name)(dev, buf.as_mut_ptr() as *mut c_char, 256) };
        if rc != 0 {
            return format!("GPU {}", dev);
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).into_owned()
    }
}

pub struct GpuContext {
    api: &'static CudaApi,
    raw: *mut c_void,
    pub device: i32,
    pub device_name: String,
    pub flavor: String,
}

impl GpuContext {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        api: &'static CudaApi,
        device: i32,
        m: usize,
        k: usize,
        s: usize,
        n_tips: usize,
        n_slots: usize,
        tip_st_flat: &[u8],
        tip_mk_flat: &[u32],
        pat_w: &[f64],
        invar_lh: &[f64],
    ) -> Result<Self, String> {
        if device < 0 || device >= api.dev_count {
            return Err(format!(
                "Requested GPU index {} out of range (available: 0..{})",
                device, api.dev_count
            ));
        }
        let raw = unsafe {
            (api.fn_create)(
                device,
                m as i32,
                k as i32,
                s as i32,
                n_tips as i32,
                n_slots as i32,
                tip_st_flat.as_ptr(),
                tip_mk_flat.as_ptr(),
                pat_w.as_ptr(),
                invar_lh.as_ptr(),
            )
        };
        if raw.is_null() {
            return Err(format!(
                "Failed to initialize CUDA context on device {}",
                device
            ));
        }
        Ok(Self {
            api,
            raw,
            device,
            device_name: api.device_name(device),
            flavor: api.flavor.clone(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_model(
        &mut self,
        u: &[f64],
        uinv: &[f64],
        eval: &[f64],
        pi: &[f64],
        cat_r: &[f64],
        cat_w: &[f64],
        p_inv: f64,
        invar_lh: &[f64],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.api.fn_set_model)(
                self.raw,
                u.as_ptr(),
                uinv.as_ptr(),
                eval.as_ptr(),
                pi.as_ptr(),
                cat_r.as_ptr(),
                cat_w.as_ptr(),
                p_inv,
                invar_lh.as_ptr(),
            )
        };
        if rc != 0 {
            Err("CUDA set_model failed".to_string())
        } else {
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prune(
        &mut self,
        out_slot: usize,
        l_is_tip: bool,
        l_id: usize,
        t_l: f64,
        r_is_tip: bool,
        r_id: usize,
        t_r: f64,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.api.fn_prune)(
                self.raw,
                out_slot as i32,
                if l_is_tip { 1 } else { 0 },
                l_id as i32,
                t_l,
                if r_is_tip { 1 } else { 0 },
                r_id as i32,
                t_r,
            )
        };
        if rc != 0 {
            Err("CUDA prune kernel failed".to_string())
        } else {
            Ok(())
        }
    }

    pub fn copy_slot(&mut self, dst_slot: usize, src_slot: usize) -> Result<(), String> {
        let rc = unsafe { (self.api.fn_copy_slot)(self.raw, dst_slot as i32, src_slot as i32) };
        if rc != 0 {
            Err("CUDA copy_slot failed".to_string())
        } else {
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn branch_eval(
        &mut self,
        l_is_tip: bool,
        l_id: usize,
        r_is_tip: bool,
        r_id: usize,
        t: f64,
        compute_derivs: bool,
    ) -> Result<(f64, f64, f64), String> {
        let mut lnl = 0.0;
        let mut d1 = 0.0;
        let mut d2 = 0.0;
        let rc = unsafe {
            (self.api.fn_branch_eval)(
                self.raw,
                if l_is_tip { 1 } else { 0 },
                l_id as i32,
                if r_is_tip { 1 } else { 0 },
                r_id as i32,
                t,
                if compute_derivs { 1 } else { 0 },
                &mut lnl,
                &mut d1,
                &mut d2,
            )
        };
        if rc != 0 {
            Err("CUDA branch_eval kernel failed".to_string())
        } else {
            Ok((lnl, d1, d2))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn opt_branch(
        &mut self,
        l_is_tip: bool,
        l_id: usize,
        r_is_tip: bool,
        r_id: usize,
        t_init: f64,
        t_min: f64,
        t_max: f64,
        tol: f64,
        max_iter: i32,
    ) -> Result<(f64, f64, bool), String> {
        let mut out_t = t_init;
        let mut out_lnl = f64::NEG_INFINITY;
        let mut needs_brent = 0i32;
        let rc = unsafe {
            (self.api.fn_opt_branch)(
                self.raw,
                if l_is_tip { 1 } else { 0 },
                l_id as i32,
                if r_is_tip { 1 } else { 0 },
                r_id as i32,
                t_init,
                t_min,
                t_max,
                tol,
                max_iter,
                &mut out_t,
                &mut out_lnl,
                &mut needs_brent,
            )
        };
        if rc != 0 {
            Err("CUDA opt_branch kernel failed".to_string())
        } else {
            Ok((out_t, out_lnl, needs_brent != 0))
        }
    }

    pub fn site_lnl(
        &mut self,
        l_is_tip: bool,
        l_id: usize,
        r_is_tip: bool,
        r_id: usize,
        t: f64,
        out_site: &mut [f64],
    ) -> Result<f64, String> {
        let mut total = 0.0;
        let rc = unsafe {
            (self.api.fn_site_lnl)(
                self.raw,
                if l_is_tip { 1 } else { 0 },
                l_id as i32,
                if r_is_tip { 1 } else { 0 },
                r_id as i32,
                t,
                out_site.as_mut_ptr(),
                &mut total,
            )
        };
        if rc != 0 {
            Err("CUDA site_lnl kernel failed".to_string())
        } else {
            Ok(total)
        }
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                (self.api.fn_destroy)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}
