//! Dynamic `dlopen` loader for dual CUDA 13 (`libpear_fast_cuda.so`) and
//! CUDA 12 (`libpear_fast_cuda_cu12.so`) GPU backends.
//!
//! NEVER invoked in default pure-CPU mode (`--device cpu`), guaranteeing 0 MiB VRAM
//! and zero CUDA/NVIDIA shared-library loading unless explicitly requested via
//! `--device gpu`, `--gpu 1`, or `--device auto`.

use crate::simd::PearAlignResult;
use crate::stats::PearTables;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::PathBuf;

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

const RTLD_NOW: i32 = 2;
const RTLD_LOCAL: i32 = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PearCudaParams {
    pub min_overlap: i32,
    pub min_asm_len: i32,
    pub max_asm_len: i32,
    pub score_method: i32,
    pub test_method: i32,
    pub p_test_enabled: i32,
    pub nbase_match: i32,
    pub crit_len: i32,
}

type FnAbiVersion = unsafe extern "C" fn() -> i32;
type FnDeviceCount = unsafe extern "C" fn() -> i32;
type FnDeviceInfo =
    unsafe extern "C" fn(i32, *mut c_char, i32, *mut i32, *mut i32, *mut u64) -> i32;
type FnCreate = unsafe extern "C" fn(i32) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnSetTables = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const i32,
    *const i32,
    *const i32,
    i32,
    i32,
    *const i64,
    i32,
) -> i32;
type FnAlignBatch = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *const u8,
    *const u8,
    *const u32,
    *const u32,
    u64,
    *const u8,
    *const u8,
    *const u32,
    *const u32,
    u64,
    *const PearCudaParams,
    *mut PearAlignResult,
) -> i32;

pub struct CudaBackend {
    handle: *mut c_void,
    ctx: *mut c_void,
    pub lib_path: String,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub vram_bytes: u64,
    fn_destroy: FnDestroy,
    fn_set_tables: FnSetTables,
    fn_align_batch: FnAlignBatch,
}

unsafe impl Send for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { (self.fn_destroy)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
        if !self.handle.is_null() {
            unsafe { dlclose(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).unwrap();
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        return Err(format!("missing CUDA symbol '{name}'"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(explicit) = std::env::var("PEAR_FAST_CUDA_LIB") {
        if !explicit.is_empty() {
            paths.push(PathBuf::from(explicit));
            return paths;
        }
    }
    let names = ["libpear_fast_cuda.so", "libpear_fast_cuda_cu12.so"];
    if let Ok(dir) = std::env::var("PEAR_FAST_CUDA_DIR") {
        if !dir.is_empty() {
            for n in &names {
                paths.push(PathBuf::from(&dir).join(n));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in &names {
                paths.push(dir.join(n));
                paths.push(dir.join("..").join("lib").join(n));
            }
        }
    }
    for n in &names {
        paths.push(PathBuf::from(n));
    }
    paths
}

impl CudaBackend {
    pub fn try_load(device_id: i32) -> Result<Self, String> {
        if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES") {
            let trimmed = vis.trim();
            if trimmed.is_empty() || trimmed == "-1" || trimmed == "NoDevFiles" {
                return Err("CUDA_VISIBLE_DEVICES hides all GPUs".into());
            }
        }

        let mut last_err = "no CUDA shared library found".to_string();
        for p in candidate_lib_paths() {
            let p_str = p.to_string_lossy().to_string();
            let cpath = match CString::new(p_str.as_str()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                last_err = format!("dlopen failed for {p_str}");
                continue;
            }
            match Self::init_from_handle(handle, p_str, device_id) {
                Ok(b) => return Ok(b),
                Err(e) => {
                    unsafe { dlclose(handle) };
                    last_err = e;
                }
            }
        }
        Err(last_err)
    }

    fn init_from_handle(
        handle: *mut c_void,
        lib_path: String,
        device_id: i32,
    ) -> Result<Self, String> {
        unsafe {
            let fn_abi: FnAbiVersion = load_sym(handle, "pear_cuda_abi_version")?;
            if fn_abi() != 1 {
                return Err(format!("{lib_path}: incompatible CUDA ABI version (need 1)"));
            }
            let fn_cnt: FnDeviceCount = load_sym(handle, "pear_cuda_device_count")?;
            let count = fn_cnt();
            if count <= 0 || device_id < 0 || device_id >= count {
                return Err(format!("{lib_path}: no usable CUDA device (count={count})"));
            }
            let fn_info: FnDeviceInfo = load_sym(handle, "pear_cuda_device_info")?;
            let mut name_buf = [0 as c_char; 128];
            let mut cc_major = 0i32;
            let mut cc_minor = 0i32;
            let mut vram_bytes = 0u64;
            if fn_info(
                device_id,
                name_buf.as_mut_ptr(),
                name_buf.len() as i32,
                &mut cc_major,
                &mut cc_minor,
                &mut vram_bytes,
            ) != 0
            {
                return Err(format!("{lib_path}: cudaGetDeviceProperties failed"));
            }
            let device_name = CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .to_string();

            let fn_create: FnCreate = load_sym(handle, "pear_cuda_create")?;
            let fn_destroy: FnDestroy = load_sym(handle, "pear_cuda_destroy")?;
            let fn_set_tables: FnSetTables = load_sym(handle, "pear_cuda_set_tables")?;
            let fn_align_batch: FnAlignBatch = load_sym(handle, "pear_cuda_align_batch")?;

            let ctx = fn_create(device_id);
            if ctx.is_null() {
                return Err(format!(
                    "{lib_path}: pear_cuda_create failed on device {device_id}"
                ));
            }

            Ok(Self {
                handle,
                ctx,
                lib_path,
                device_name,
                cc_major,
                cc_minor,
                vram_bytes,
                fn_destroy,
                fn_set_tables,
                fn_align_batch,
            })
        }
    }

    pub fn set_tables(&mut self, tables: &PearTables) -> Result<(), String> {
        let rc = unsafe {
            (self.fn_set_tables)(
                self.ctx,
                tables.score_match_lut.as_ptr(),
                tables.score_mismatch_lut.as_ptr(),
                tables.oes_match_lut.as_ptr(),
                tables.oes_mismatch_lut.as_ptr(),
                tables.score_n_val,
                tables.oes_n_val,
                tables.oes_crit_scaled.as_ptr(),
                tables.oes_crit_scaled.len() as i32,
            )
        };
        if rc != 0 {
            return Err(format!("pear_cuda_set_tables failed (rc={rc})"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn align_batch(
        &mut self,
        r1_seq: &[u8],
        r1_qual: &[u8],
        r1_off: &[u32],
        r1_len: &[u32],
        r2_seq: &[u8],
        r2_qual: &[u8],
        r2_off: &[u32],
        r2_len: &[u32],
        params: &PearCudaParams,
        out_pairs: &mut [PearAlignResult],
    ) -> Result<(), String> {
        let n_pairs = r1_len.len();
        if n_pairs == 0 {
            return Ok(());
        }
        debug_assert_eq!(out_pairs.len(), n_pairs);
        let rc = unsafe {
            (self.fn_align_batch)(
                self.ctx,
                n_pairs as i32,
                r1_seq.as_ptr(),
                r1_qual.as_ptr(),
                r1_off.as_ptr(),
                r1_len.as_ptr(),
                r1_seq.len() as u64,
                r2_seq.as_ptr(),
                r2_qual.as_ptr(),
                r2_off.as_ptr(),
                r2_len.as_ptr(),
                r2_seq.len() as u64,
                params as *const PearCudaParams,
                out_pairs.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("pear_cuda_align_batch failed (rc={rc})"));
        }
        Ok(())
    }
}
