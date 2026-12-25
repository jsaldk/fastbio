use crate::graph::{GraspGraph, IncomingCsrGraph};
use crate::weights::{GraspWeights, NUM_LAYERS};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;

const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

#[repr(C)]
struct GraspCudaWeightsDesc {
    pre_norm_w: *const f32,
    pre_norm_b: *const f32,
    enc0_w: *const f32,
    enc1_w: *const f32,
    enc1_b: *const f32,
    enc3_w: *const f32,
    enc4_w: *const f32,
    enc4_b: *const f32,
    att: [*const f32; 12],
    aggr_w: [*const f32; 12],
    aggr_b: [*const f32; 12],
    lin_l_w: [*const f32; 12],
    lin_r_w: [*const f32; 12],
    lin_edge_w_t: [*const f32; 12],
    norm_w: [*const f32; 12],
    norm_b: [*const f32; 12],
    dec_w: [*const f32; 6],
    dec_b: [*const f32; 6],
}

type FnCreate = unsafe extern "C" fn(c_int, *const GraspCudaWeightsDesc, *mut c_char, usize) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnDeviceName = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnPeakVram = unsafe extern "C" fn(*const c_void) -> usize;
type FnInfer = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    *const f32,
    *const u32,
    *const u32,
    *const f32,
    *mut f32,
    *mut f32,
    *mut c_char,
    usize,
) -> c_int;

pub struct CudaEngine {
    dl_handle: *mut c_void,
    ctx: *mut c_void,
    fn_destroy: FnDestroy,
    fn_peak_vram: FnPeakVram,
    fn_infer: FnInfer,
    pub device_name: String,
    pub lib_path: String,
}

unsafe impl Send for CudaEngine {}

impl Drop for CudaEngine {
    fn drop(&mut self) {
        unsafe {
            if !self.ctx.is_null() {
                (self.fn_destroy)(self.ctx);
                self.ctx = std::ptr::null_mut();
            }
            if !self.dl_handle.is_null() {
                dlclose(self.dl_handle);
                self.dl_handle = std::ptr::null_mut();
            }
        }
    }
}

fn candidate_cuda_libs() -> Vec<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(p) = std::env::var("GRASP_CUDA_LIB") {
        cands.push(PathBuf::from(p));
    }
    let names = ["libgrasp_cuda_cu13.so", "libgrasp_cuda_cu12.so", "libgrasp_cuda.so"];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in names {
                cands.push(dir.join(n));
            }
            if let Some(parent) = dir.parent() {
                for n in names {
                    cands.push(parent.join(n));
                }
            }
        }
    }
    if let Some(p) = option_env!("GRASP_CUDA13_SO_PATH") {
        cands.push(PathBuf::from(p));
    }
    if let Some(p) = option_env!("GRASP_CUDA12_SO_PATH") {
        cands.push(PathBuf::from(p));
    }
    for n in names {
        cands.push(PathBuf::from(n));
    }
    cands
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let c_name = CString::new(name).unwrap();
    let ptr = dlsym(handle, c_name.as_ptr());
    if ptr.is_null() {
        return Err(format!("Missing symbol {name}"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

impl CudaEngine {
    pub fn try_new(device_id: i32, weights: &GraspWeights) -> Result<Self, String> {
        let mut lin_edge_w_t: Vec<Vec<f32>> = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let mut wt = vec![0.0f32; 7 * 64];
            let src = &weights.layers[l].lin_edge_w;
            for c in 0..64 {
                for d in 0..7 {
                    wt[d * 64 + c] = src[c * 7 + d];
                }
            }
            lin_edge_w_t.push(wt);
        }

        let mut desc = GraspCudaWeightsDesc {
            pre_norm_w: weights.pre_norm_w.as_ptr(),
            pre_norm_b: weights.pre_norm_b.as_ptr(),
            enc0_w: weights.enc0_w.as_ptr(),
            enc1_w: weights.enc1_w.as_ptr(),
            enc1_b: weights.enc1_b.as_ptr(),
            enc3_w: weights.enc3_w.as_ptr(),
            enc4_w: weights.enc4_w.as_ptr(),
            enc4_b: weights.enc4_b.as_ptr(),
            att: [std::ptr::null(); 12],
            aggr_w: [std::ptr::null(); 12],
            aggr_b: [std::ptr::null(); 12],
            lin_l_w: [std::ptr::null(); 12],
            lin_r_w: [std::ptr::null(); 12],
            lin_edge_w_t: [std::ptr::null(); 12],
            norm_w: [std::ptr::null(); 12],
            norm_b: [std::ptr::null(); 12],
            dec_w: [std::ptr::null(); 6],
            dec_b: [std::ptr::null(); 6],
        };
        for (l, wt) in lin_edge_w_t.iter().enumerate().take(12) {
            desc.att[l] = weights.layers[l].att.as_ptr();
            desc.aggr_w[l] = weights.layers[l].aggr_w.as_ptr();
            desc.aggr_b[l] = weights.layers[l].aggr_b.as_ptr();
            desc.lin_l_w[l] = weights.layers[l].lin_l_w.as_ptr();
            desc.lin_r_w[l] = weights.layers[l].lin_r_w.as_ptr();
            desc.lin_edge_w_t[l] = wt.as_ptr();
            desc.norm_w[l] = weights.layers[l].norm_w.as_ptr();
            desc.norm_b[l] = weights.layers[l].norm_b.as_ptr();
        }
        for i in 0..6 {
            desc.dec_w[i] = weights.decoder[i].weight.as_ptr();
            desc.dec_b[i] = weights.decoder[i].bias.as_ptr();
        }

        let mut last_err = String::from("No CUDA helper library found");
        for path in candidate_cuda_libs() {
            let p_str = match path.to_str() {
                Some(s) => s,
                None => continue,
            };
            let c_path = match CString::new(p_str) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
            if handle.is_null() {
                let err_ptr = unsafe { dlerror() };
                if !err_ptr.is_null() {
                    last_err = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
                }
                continue;
            }

            let res = unsafe {
                (|| -> Result<Self, String> {
                    let fn_create: FnCreate = load_sym(handle, "grasp_cuda_create")?;
                    let fn_destroy: FnDestroy = load_sym(handle, "grasp_cuda_destroy")?;
                    let fn_dev_name: FnDeviceName = load_sym(handle, "grasp_cuda_device_name")?;
                    let fn_peak_vram: FnPeakVram = load_sym(handle, "grasp_cuda_peak_vram_bytes")?;
                    let fn_infer: FnInfer = load_sym(handle, "grasp_cuda_infer")?;

                    let mut err_buf = [0u8; 512];
                    let ctx = fn_create(
                        device_id as c_int,
                        &desc,
                        err_buf.as_mut_ptr() as *mut c_char,
                        err_buf.len(),
                    );
                    if ctx.is_null() {
                        let msg = CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                            .to_string_lossy()
                            .into_owned();
                        return Err(msg);
                    }
                    let name_ptr = fn_dev_name(ctx);
                    let device_name = if name_ptr.is_null() {
                        "CUDA GPU".to_string()
                    } else {
                        CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
                    };
                    Ok(CudaEngine {
                        dl_handle: handle,
                        ctx,
                        fn_destroy,
                        fn_peak_vram,
                        fn_infer,
                        device_name,
                        lib_path: p_str.to_string(),
                    })
                })()
            };

            match res {
                Ok(engine) => return Ok(engine),
                Err(e) => {
                    unsafe { dlclose(handle); }
                    last_err = format!("{p_str}: {e}");
                }
            }
        }
        Err(last_err)
    }

    pub fn peak_vram_bytes(&self) -> usize {
        unsafe { (self.fn_peak_vram)(self.ctx) }
    }

    pub fn infer_csr(&mut self, x_in: &[f32], csr: &IncomingCsrGraph) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n = csr.n_nodes;
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut logits = vec![0.0f32; n * 2];
        let mut probs = vec![0.0f32; n];
        let mut err_buf = [0u8; 512];
        let rc = unsafe {
            (self.fn_infer)(
                self.ctx,
                n as c_int,
                csr.n_edges as c_int,
                x_in.as_ptr(),
                csr.row_ptr.as_ptr(),
                csr.src.as_ptr(),
                csr.edge_attr.as_ptr(),
                logits.as_mut_ptr(),
                probs.as_mut_ptr(),
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe {
                CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(msg);
        }
        Ok((logits, probs))
    }

    pub fn infer_graph(&mut self, g: &GraspGraph) -> Result<(Vec<f32>, Vec<f32>), String> {
        let csr = g.to_incoming_csr();
        self.infer_csr(&g.x, &csr)
    }
}
