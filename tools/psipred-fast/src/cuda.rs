//! Runtime dlopen loader for dual CUDA 13 (`libpsipred_fast_cuda.so`) and
//! CUDA 12 (`libpsipred_fast_cuda_cu12.so`) pure Driver API shims.
//! Default `--device cpu` never invokes `dlopen` and opens ZERO CUDA/NVIDIA libraries.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

use crate::weights::{Stage1Weights, Stage2Weights};

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FnProbe = unsafe extern "C" fn(*mut c_int, *mut c_char, c_int) -> c_int;
type FnCreate = unsafe extern "C" fn(
    c_int,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *mut *mut c_void,
) -> c_int;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnStage1Batch = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    u32,
    *const u32,
    u32,
    *mut f32,
) -> c_int;
type FnStage2Iter = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const u32,
    u32,
    u32,
    *mut f32,
) -> c_int;
type FnPeakVram = unsafe extern "C" fn(*mut c_void) -> u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

impl DeviceMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "gpu" | "cuda" => Ok(Self::Gpu),
            "auto" => Ok(Self::Auto),
            _ => Err(format!(
                "Invalid --device value '{s}' (expected cpu|gpu|auto)"
            )),
        }
    }
}

pub struct CudaBackend {
    lib_handle: *mut c_void,
    pub lib_path: String,
    pub device_name: String,
    fn_create: FnCreate,
    fn_destroy: FnDestroy,
    fn_stage1_batch: FnStage1Batch,
    fn_stage2_iter: FnStage2Iter,
    fn_peak_vram: FnPeakVram,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.lib_handle.is_null() {
            unsafe {
                dlclose(self.lib_handle);
            }
        }
    }
}

pub struct OwnedCudaSession {
    pub backend: CudaBackend,
    handle: *mut c_void,
}

impl Drop for OwnedCudaSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                (self.backend.fn_destroy)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

impl OwnedCudaSession {
    /// Load CUDA shim and create a GPU session in a single primary-context init,
    /// automatically falling back from CU13 (`libpsipred_fast_cuda.so`) to
    /// CU12 (`libpsipred_fast_cuda_cu12.so`) if the driver rejects the CU13 fatbin.
    pub fn open(
        s1_models: &[Stage1Weights],
        s2_model: Option<&Stage2Weights>,
    ) -> Result<Self, String> {
        if cuda_visible_is_empty() {
            return Err("CUDA disabled (CUDA_VISIBLE_DEVICES is empty)".to_string());
        }
        let mut last_err = "No CUDA shim library found".to_string();
        for path in candidate_lib_paths() {
            let backend = match CudaBackend::try_load_path(&path) {
                Ok(b) => b,
                Err(e) => {
                    last_err = e;
                    continue;
                }
            };
            match backend.create_raw_handle(s1_models, s2_model) {
                Ok(handle) => return Ok(Self { backend, handle }),
                Err(e) => {
                    last_err = format!("{e} via {path}");
                }
            }
        }
        Err(last_err)
    }

    pub fn run_stage1_batch(
        &self,
        feat_slab: &[f32],
        n_feat_rows: u32,
        res_feat_row: &[u32],
        out_probs: &mut [f32],
    ) -> Result<(), String> {
        let n_res = res_feat_row.len();
        debug_assert_eq!(out_probs.len(), n_res * 3);
        let rc = unsafe {
            (self.backend.fn_stage1_batch)(
                self.handle,
                feat_slab.as_ptr(),
                n_feat_rows,
                res_feat_row.as_ptr(),
                n_res as u32,
                out_probs.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("CUDA Stage-1 batch kernel failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn run_stage2_iter(
        &self,
        in_probs: &[f32],
        seq_offsets: &[u32],
        out_probs: &mut [f32],
    ) -> Result<(), String> {
        let n_seqs = seq_offsets.len().saturating_sub(1);
        let n_res = in_probs.len() / 3;
        debug_assert_eq!(out_probs.len(), n_res * 3);
        let rc = unsafe {
            (self.backend.fn_stage2_iter)(
                self.handle,
                in_probs.as_ptr(),
                seq_offsets.as_ptr(),
                n_seqs as u32,
                n_res as u32,
                out_probs.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("CUDA Stage-2 iteration kernel failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn peak_vram_bytes(&self) -> u64 {
        unsafe { (self.backend.fn_peak_vram)(self.handle) }
    }
}

pub struct CudaSession<'a> {
    backend: &'a CudaBackend,
    handle: *mut c_void,
}

impl<'a> Drop for CudaSession<'a> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                (self.backend.fn_destroy)(self.handle);
            }
        }
    }
}

fn candidate_lib_paths() -> Vec<String> {
    let mut paths = Vec::new();
    if let Ok(p) = std::env::var("PSIPRED_FAST_CUDA_LIB") {
        if !p.is_empty() {
            paths.push(p);
        }
    }
    let names = [
        "libpsipred_fast_cuda.so",
        "libpsipred_fast_cuda_cu12.so",
    ];
    if let Ok(exe) = std::env::current_exe() {
        let canon = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = canon.parent() {
            for name in &names {
                let p1 = dir.join("../lib").join(name);
                if p1.exists() {
                    paths.push(p1.to_string_lossy().into_owned());
                }
                let p2 = dir.join("lib").join(name);
                if p2.exists() {
                    paths.push(p2.to_string_lossy().into_owned());
                }
                let p3 = dir.join(name);
                if p3.exists() {
                    paths.push(p3.to_string_lossy().into_owned());
                }
            }
        }
    }
    // Fallback to dynamic linker search path
    for name in &names {
        let pb = PathBuf::from(name);
        paths.push(pb.to_string_lossy().into_owned());
    }
    paths
}

fn cuda_visible_is_empty() -> bool {
    match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(v) => {
            let t = v.trim();
            t.is_empty() || t == "-1" || t.eq_ignore_ascii_case("none")
        }
        Err(_) => false,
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

impl CudaBackend {
    fn try_load_path(path: &str) -> Result<Self, String> {
        let cpath = CString::new(path).map_err(|_| format!("Invalid library path {path}"))?;
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            return Err(format!("dlopen failed for {path}"));
        }
        let syms = unsafe {
            (
                load_sym::<FnProbe>(handle, "psipred_cuda_probe"),
                load_sym::<FnCreate>(handle, "psipred_cuda_create"),
                load_sym::<FnDestroy>(handle, "psipred_cuda_destroy"),
                load_sym::<FnStage1Batch>(handle, "psipred_cuda_stage1_batch"),
                load_sym::<FnStage2Iter>(handle, "psipred_cuda_stage2_iter"),
                load_sym::<FnPeakVram>(handle, "psipred_cuda_peak_vram_bytes"),
            )
        };
        let (
            Some(fn_probe),
            Some(fn_create),
            Some(fn_destroy),
            Some(fn_stage1_batch),
            Some(fn_stage2_iter),
            Some(fn_peak_vram),
        ) = syms
        else {
            unsafe { dlclose(handle) };
            return Err(format!("Missing expected symbols in {path}"));
        };

        let mut dev_count: c_int = 0;
        let mut name_buf = [0u8; 256];
        let rc = unsafe {
            fn_probe(
                &mut dev_count,
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len() as c_int,
            )
        };
        if rc == 0 && dev_count > 0 {
            let device_name = unsafe {
                CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            return Ok(Self {
                lib_handle: handle,
                lib_path: path.to_string(),
                device_name,
                fn_create,
                fn_destroy,
                fn_stage1_batch,
                fn_stage2_iter,
                fn_peak_vram,
            });
        }
        unsafe { dlclose(handle) };
        Err(format!("CUDA probe failed (rc={rc}, devices={dev_count}) via {path}"))
    }

    /// Attempt to load and probe a working CUDA shim (CU13 first, then CU12 fallback).
    pub fn try_load() -> Result<Self, String> {
        if cuda_visible_is_empty() {
            return Err("CUDA disabled (CUDA_VISIBLE_DEVICES is empty)".to_string());
        }
        let mut last_err = "No CUDA shim library found".to_string();
        for path in candidate_lib_paths() {
            match Self::try_load_path(&path) {
                Ok(b) => return Ok(b),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    fn create_raw_handle(
        &self,
        s1_models: &[Stage1Weights],
        s2_model: Option<&Stage2Weights>,
    ) -> Result<*mut c_void, String> {
        let n_models = s1_models.len();
        let mut w1_all = Vec::with_capacity(n_models * 1215 * 369);
        let mut b1_all = Vec::with_capacity(n_models * 1215);
        let mut w2_all = Vec::with_capacity(n_models * 40 * 1215);
        let mut b2_all = Vec::with_capacity(n_models * 40);
        let mut w3_all = Vec::with_capacity(n_models * 3 * 40);
        let mut b3_all = Vec::with_capacity(n_models * 3);
        for m in s1_models {
            w1_all.extend_from_slice(&m.w1);
            b1_all.extend_from_slice(&m.b1);
            w2_all.extend_from_slice(&m.w2);
            b2_all.extend_from_slice(&m.b2);
            w3_all.extend_from_slice(&m.w3);
            b3_all.extend_from_slice(&m.b3);
        }

        let (s2_w1, s2_b1, s2_w2, s2_b2) = match s2_model {
            Some(m) => (
                m.w1.as_ptr(),
                m.b1.as_ptr(),
                m.w2.as_ptr(),
                m.b2.as_ptr(),
            ),
            None => (
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            ),
        };

        let mut handle: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            (self.fn_create)(
                n_models as c_int,
                w1_all.as_ptr(),
                b1_all.as_ptr(),
                w2_all.as_ptr(),
                b2_all.as_ptr(),
                w3_all.as_ptr(),
                b3_all.as_ptr(),
                s2_w1,
                s2_b1,
                s2_w2,
                s2_b2,
                &mut handle,
            )
        };
        if rc != 0 || handle.is_null() {
            return Err(format!("CUDA session initialization failed (rc={rc})"));
        }
        Ok(handle)
    }

    pub fn create_session(
        &self,
        s1_models: &[Stage1Weights],
        s2_model: Option<&Stage2Weights>,
    ) -> Result<CudaSession<'_>, String> {
        let handle = self.create_raw_handle(s1_models, s2_model)?;
        Ok(CudaSession {
            backend: self,
            handle,
        })
    }
}

impl<'a> CudaSession<'a> {
    pub fn run_stage1_batch(
        &self,
        feat_slab: &[f32],
        n_feat_rows: u32,
        res_feat_row: &[u32],
        out_probs: &mut [f32],
    ) -> Result<(), String> {
        let n_res = res_feat_row.len();
        debug_assert_eq!(out_probs.len(), n_res * 3);
        let rc = unsafe {
            (self.backend.fn_stage1_batch)(
                self.handle,
                feat_slab.as_ptr(),
                n_feat_rows,
                res_feat_row.as_ptr(),
                n_res as u32,
                out_probs.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("CUDA Stage-1 batch kernel failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn run_stage2_iter(
        &self,
        in_probs: &[f32],
        seq_offsets: &[u32],
        out_probs: &mut [f32],
    ) -> Result<(), String> {
        let n_seqs = seq_offsets.len().saturating_sub(1);
        let n_res = in_probs.len() / 3;
        debug_assert_eq!(out_probs.len(), n_res * 3);
        let rc = unsafe {
            (self.backend.fn_stage2_iter)(
                self.handle,
                in_probs.as_ptr(),
                seq_offsets.as_ptr(),
                n_seqs as u32,
                n_res as u32,
                out_probs.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("CUDA Stage-2 iteration kernel failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn peak_vram_bytes(&self) -> u64 {
        unsafe { (self.backend.fn_peak_vram)(self.handle) }
    }
}
