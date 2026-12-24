//! Optional runtime `dlopen` loader for dual CUDA 13 / CUDA 12 offload libraries
//! (`libraxml_fast_cuda.so` and `libraxml_fast_cuda_cu12.so`).
//!
//! NEVER invoked in default `--device cpu` mode (guaranteed 0 MiB VRAM and zero
//! CUDA/NVIDIA shared-library loading).

use std::env;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::Arc;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// Packed task descriptor for batched GPU CLV operations
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GpuClvTask {
    pub kind: i32,     // 0=TT, 1=TI, 2=II
    pub out_slot: i32, // destination CLV slot
    pub left_idx: i32, // tip index (if TT/TI) or CLV slot (if II)
    pub right_idx: i32, // tip index (if TT) or CLV slot (if TI/II)
    pub bl_left: f64,
    pub bl_right: f64,
}

/// Packed task descriptor for batched GPU spectral branch optimization
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GpuBranchTask {
    pub is_tip_left: i32,
    pub left_idx: i32,
    pub right_slot: i32,
    pub weight_set_idx: i32, // index into uploaded weight sets (0 for main alignment)
    pub t_init: f64,
    pub max_iter: i32,
    pub pad: i32,
}

/// Packed task descriptor for batched GPU SPR candidate evaluation (merge midpoint + opt attached branch)
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GpuSprCand {
    pub is_tip_a: i32,
    pub idx_a: i32,
    pub is_tip_b: i32,
    pub idx_b: i32,
    pub is_tip_s: i32,
    pub idx_s: i32,
    pub weight_set_idx: i32,
    pub max_iter: i32,
    pub t_half: f64,
    pub t_s_init: f64,
}

/// Packed task descriptor for batched GPU Q_S preparation (1 per pruned subtree)
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GpuQsTask {
    pub is_tip_s: i32,
    pub idx_s: i32,
    pub qs_slot: i32,
    pub pad: i32,
    pub bl_s: f64,
}

/// Packed task descriptor for batched GPU zero-Z SPR screening (uses precomputed Q_S slot!)
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GpuSprScreenTask {
    pub is_tip_a: i32,
    pub idx_a: i32,
    pub is_tip_b: i32,
    pub idx_b: i32,
    pub qs_slot: i32,
    pub weight_set_idx: i32,
    pub t_half: f64,
}

type FnInit = unsafe extern "C" fn(c_int, *mut c_char, c_int, *mut c_char, c_int) -> c_int;
type FnCreate = unsafe extern "C" fn(
    c_int, // S
    c_int, // R
    c_int, // n_taxa
    c_int, // n_patterns
    c_int, // stride
    c_int, // n_clv_slots
    c_int, // n_weight_sets
    *const u8,  // tip_seqs_flat
    *const f64, // weights_flat (n_weight_sets * stride)
    *const f64, // invar_pi (stride)
) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnSetModel = unsafe extern "C" fn(
    *mut c_void,
    *const f64, // u_mat (S*S)
    *const f64, // u_inv (S*S)
    *const f64, // w_mat (S*S)
    *const f64, // w_tip (n_codes*S)
    *const f64, // pi (S)
    *const f64, // eigenvals (S)
    *const f64, // rates (R)
    f64,        // pinv
    *const f64, // invar_pi (stride)
) -> c_int;
type FnRunClvBatch = unsafe extern "C" fn(*mut c_void, c_int, *const GpuClvTask) -> c_int;
type FnEvalBranchBatch = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const GpuBranchTask,
    *mut f64, // out_t
    *mut f64, // out_lnl
) -> c_int;
type FnEvalSprBatch = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const GpuSprCand,
    *mut f64, // out_t
    *mut f64, // out_lnl
) -> c_int;
type FnBuildQsBatch = unsafe extern "C" fn(*mut c_void, c_int, *const GpuQsTask) -> c_int;
type FnScreenSprBatch =
    unsafe extern "C" fn(*mut c_void, c_int, *const GpuSprScreenTask, *mut f64) -> c_int;
type FnGetVramMb = unsafe extern "C" fn(*mut c_void) -> f64;

struct GpuLibInner {
    handle: *mut c_void,
    pub device_name: String,
    pub cuda_flavor: String,
    pub lib_path: String,
    fn_create: FnCreate,
    fn_destroy: FnDestroy,
    fn_set_model: FnSetModel,
    fn_run_clv_batch: FnRunClvBatch,
    fn_eval_branch_batch: FnEvalBranchBatch,
    fn_eval_spr_batch: FnEvalSprBatch,
    fn_build_qs_batch: FnBuildQsBatch,
    fn_screen_spr_batch: FnScreenSprBatch,
    fn_get_vram_mb: FnGetVramMb,
}

// SAFETY: CUDA runtime calls are synchronized through host calls; GpuLibInner is immutable after init.
unsafe impl Send for GpuLibInner {}
unsafe impl Sync for GpuLibInner {}

impl Drop for GpuLibInner {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

#[derive(Clone)]
pub struct GpuBackend {
    inner: Arc<GpuLibInner>,
}

pub struct GpuSession {
    lib: GpuBackend,
    ctx: *mut c_void,
}

unsafe impl Send for GpuSession {}

impl Drop for GpuSession {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                (self.lib.inner.fn_destroy)(self.ctx);
            }
        }
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let ptr = dlsym(handle, c.as_ptr());
    if ptr.is_null() {
        return Err(format!("missing symbol '{name}' in CUDA library"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

impl GpuBackend {
    pub fn try_load(explicit_path: Option<&str>) -> Result<Self, String> {
        // Respect CUDA_VISIBLE_DEVICES="" cleanly without touching driver if empty
        if let Ok(v) = env::var("CUDA_VISIBLE_DEVICES") {
            if v.trim().is_empty() || v.trim() == "-1" {
                return Err("CUDA_VISIBLE_DEVICES is empty; no GPU available".to_string());
            }
        }

        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(p) = explicit_path {
            candidates.push(PathBuf::from(p));
        } else {
            let names = ["libraxml_fast_cuda.so", "libraxml_fast_cuda_cu12.so"];
            if let Ok(exe) = env::current_exe() {
                if let Some(dir) = exe.parent() {
                    for n in names {
                        candidates.push(dir.join("../lib").join(n));
                        candidates.push(dir.join(n));
                    }
                }
            }
            for n in names {
                candidates.push(PathBuf::from(n));
            }
        }

        let mut errors = Vec::new();
        for cand in candidates {
            let s = cand.to_string_lossy().to_string();
            let cstr = match CString::new(s.as_str()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cstr.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                errors.push(format!("{s}: dlopen failed"));
                continue;
            }
            let init_res: Result<FnInit, String> = unsafe { load_sym(handle, "raxml_gpu_init") };
            let fn_init = match init_res {
                Ok(f) => f,
                Err(e) => {
                    unsafe { dlclose(handle) };
                    errors.push(format!("{s}: {e}"));
                    continue;
                }
            };
            let mut name_buf = [0u8; 256];
            let mut flav_buf = [0u8; 64];
            let rc = unsafe {
                fn_init(
                    0,
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len() as c_int,
                    flav_buf.as_mut_ptr() as *mut c_char,
                    flav_buf.len() as c_int,
                )
            };
            if rc != 0 {
                unsafe { dlclose(handle) };
                errors.push(format!("{s}: raxml_gpu_init returned {rc}"));
                continue;
            }

            let load_all = unsafe {
                || -> Result<GpuLibInner, String> {
                    let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .to_string();
                    let cuda_flavor = CStr::from_ptr(flav_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .to_string();
                    Ok(GpuLibInner {
                        handle,
                        device_name,
                        cuda_flavor,
                        lib_path: s.clone(),
                        fn_create: load_sym(handle, "raxml_gpu_create")?,
                        fn_destroy: load_sym(handle, "raxml_gpu_destroy")?,
                        fn_set_model: load_sym(handle, "raxml_gpu_set_model")?,
                        fn_run_clv_batch: load_sym(handle, "raxml_gpu_run_clv_batch")?,
                        fn_eval_branch_batch: load_sym(handle, "raxml_gpu_eval_branch_batch")?,
                        fn_eval_spr_batch: load_sym(handle, "raxml_gpu_eval_spr_batch")?,
                        fn_build_qs_batch: load_sym(handle, "raxml_gpu_build_qs_batch")?,
                        fn_screen_spr_batch: load_sym(handle, "raxml_gpu_screen_spr_batch")?,
                        fn_get_vram_mb: load_sym(handle, "raxml_gpu_get_vram_mb")?,
                    })
                }()
            };

            match load_all {
                Ok(inner) => {
                    return Ok(Self {
                        inner: Arc::new(inner),
                    })
                }
                Err(e) => {
                    unsafe { dlclose(handle) };
                    errors.push(format!("{s}: {e}"));
                }
            }
        }

        Err(format!(
            "Failed to initialize CUDA backend ({})",
            errors.join("; ")
        ))
    }

    pub fn device_name(&self) -> &str {
        &self.inner.device_name
    }

    pub fn cuda_flavor(&self) -> &str {
        &self.inner.cuda_flavor
    }

    pub fn lib_path(&self) -> &str {
        &self.inner.lib_path
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_session(
        &self,
        s: usize,
        r: usize,
        n_taxa: usize,
        n_patterns: usize,
        stride: usize,
        n_clv_slots: usize,
        n_weight_sets: usize,
        tip_seqs_flat: &[u8],
        weights_flat: &[f64],
        invar_pi: &[f64],
    ) -> Result<GpuSession, String> {
        let ctx = unsafe {
            (self.inner.fn_create)(
                s as c_int,
                r as c_int,
                n_taxa as c_int,
                n_patterns as c_int,
                stride as c_int,
                n_clv_slots as c_int,
                n_weight_sets as c_int,
                tip_seqs_flat.as_ptr(),
                weights_flat.as_ptr(),
                invar_pi.as_ptr(),
            )
        };
        if ctx.is_null() {
            return Err("raxml_gpu_create failed (out of GPU memory or CUDA error)".to_string());
        }
        Ok(GpuSession {
            lib: self.clone(),
            ctx,
        })
    }
}

impl GpuSession {
    #[allow(clippy::too_many_arguments)]
    pub fn set_model(
        &mut self,
        u_mat: &[f64],
        u_inv: &[f64],
        w_mat: &[f64],
        w_tip: &[f64],
        pi: &[f64],
        eigenvals: &[f64],
        rates: &[f64],
        pinv: f64,
        invar_pi: &[f64],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.lib.inner.fn_set_model)(
                self.ctx,
                u_mat.as_ptr(),
                u_inv.as_ptr(),
                w_mat.as_ptr(),
                w_tip.as_ptr(),
                pi.as_ptr(),
                eigenvals.as_ptr(),
                rates.as_ptr(),
                pinv,
                invar_pi.as_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("raxml_gpu_set_model failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn run_clv_batch(&mut self, tasks: &[GpuClvTask]) -> Result<(), String> {
        if tasks.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.lib.inner.fn_run_clv_batch)(self.ctx, tasks.len() as c_int, tasks.as_ptr())
        };
        if rc != 0 {
            return Err(format!("raxml_gpu_run_clv_batch failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn eval_branch_batch(
        &mut self,
        tasks: &[GpuBranchTask],
        out_t: &mut [f64],
        out_lnl: &mut [f64],
    ) -> Result<(), String> {
        if tasks.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.lib.inner.fn_eval_branch_batch)(
                self.ctx,
                tasks.len() as c_int,
                tasks.as_ptr(),
                out_t.as_mut_ptr(),
                out_lnl.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("raxml_gpu_eval_branch_batch failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn eval_spr_batch(
        &mut self,
        cands: &[GpuSprCand],
        out_t: &mut [f64],
        out_lnl: &mut [f64],
    ) -> Result<(), String> {
        if cands.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.lib.inner.fn_eval_spr_batch)(
                self.ctx,
                cands.len() as c_int,
                cands.as_ptr(),
                out_t.as_mut_ptr(),
                out_lnl.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("raxml_gpu_eval_spr_batch failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn build_qs_batch(&mut self, tasks: &[GpuQsTask]) -> Result<(), String> {
        if tasks.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.lib.inner.fn_build_qs_batch)(self.ctx, tasks.len() as c_int, tasks.as_ptr())
        };
        if rc != 0 {
            return Err(format!("raxml_gpu_build_qs_batch failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn screen_spr_batch(
        &mut self,
        tasks: &[GpuSprScreenTask],
        out_lnl: &mut [f64],
    ) -> Result<(), String> {
        if tasks.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.lib.inner.fn_screen_spr_batch)(
                self.ctx,
                tasks.len() as c_int,
                tasks.as_ptr(),
                out_lnl.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("raxml_gpu_screen_spr_batch failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn vram_mb(&self) -> f64 {
        unsafe { (self.lib.inner.fn_get_vram_mb)(self.ctx) }
    }
}
