//! Dynamic `dlopen` loader for dual CUDA 13 (`libdialignt_fast_cuda.so`) and
//! CUDA 12 (`libdialignt_fast_cuda_cu12.so`) GPU backends.
//! NEVER loaded when running in default `--device cpu` mode.

use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::PathBuf;

use crate::simd::RawFrag;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaPairJob {
    pub seq_i: u32,
    pub seq_j: u32,
    pub log_f_q16: i32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaScanParams {
    pub min_len: i32,
    pub max_frag_len: i32,
    pub score_stride: i32,
    pub max_single_score: i32,
    pub r_thresh_q16: i32,
    pub low_win_max: i32,
    pub min_win_sum: i32,
    pub is_dna_id: i32,
}

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

const RTLD_NOW: i32 = 2;
const RTLD_LOCAL: i32 = 0;

type FnAbiVersion = unsafe extern "C" fn() -> i32;
type FnDeviceCount = unsafe extern "C" fn() -> i32;
type FnDeviceInfo =
    unsafe extern "C" fn(i32, *mut c_char, i32, *mut i32, *mut i32, *mut u64) -> i32;
type FnCreate = unsafe extern "C" fn(i32) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnUploadTables =
    unsafe extern "C" fn(*mut c_void, *const u8, *const i32, i32, *const i32, i32) -> i32;
type FnUploadSeqs =
    unsafe extern "C" fn(*mut c_void, *const u8, u64, *const u64, *const u32, u32) -> i32;
type FnScanPairs = unsafe extern "C" fn(
    *mut c_void,
    *const CudaPairJob,
    u32,
    *const CudaScanParams,
    u32,
    *mut RawFrag,
    *mut u32,
    *mut u8,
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
    fn_upload_tables: FnUploadTables,
    fn_upload_seqs: FnUploadSeqs,
    fn_scan_pairs: FnScanPairs,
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
    if let Ok(explicit) = std::env::var("DIALIGNT_FAST_CUDA_LIB") {
        if !explicit.is_empty() {
            paths.push(PathBuf::from(explicit));
            return paths;
        }
    }
    let names = [
        "libdialignt_fast_cuda.so",
        "libdialignt_fast_cuda_cu12.so",
    ];
    if let Ok(dir) = std::env::var("DIALIGNT_FAST_CUDA_DIR") {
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
            let fn_abi: FnAbiVersion = load_sym(handle, "dialignt_cuda_abi_version")?;
            if fn_abi() != 1 {
                return Err(format!(
                    "{lib_path}: incompatible CUDA ABI version (need 1)"
                ));
            }
            let fn_cnt: FnDeviceCount = load_sym(handle, "dialignt_cuda_device_count")?;
            let count = fn_cnt();
            if count <= 0 || device_id < 0 || device_id >= count {
                return Err(format!(
                    "{lib_path}: no usable CUDA device (count={count})"
                ));
            }
            let fn_info: FnDeviceInfo = load_sym(handle, "dialignt_cuda_device_info")?;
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

            let fn_create: FnCreate = load_sym(handle, "dialignt_cuda_create")?;
            let fn_destroy: FnDestroy = load_sym(handle, "dialignt_cuda_destroy")?;
            let fn_upload_tables: FnUploadTables =
                load_sym(handle, "dialignt_cuda_upload_tables")?;
            let fn_upload_seqs: FnUploadSeqs = load_sym(handle, "dialignt_cuda_upload_seqs")?;
            let fn_scan_pairs: FnScanPairs = load_sym(handle, "dialignt_cuda_scan_pairs")?;

            let ctx = fn_create(device_id);
            if ctx.is_null() {
                return Err(format!(
                    "{lib_path}: dialignt_cuda_create failed on device {device_id}"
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
                fn_upload_tables,
                fn_upload_seqs,
                fn_scan_pairs,
            })
        }
    }

    pub fn upload_tables(
        &mut self,
        score_mat: &[u8; 1024],
        neg_ln_p: &[i32],
        corr_lut: &[i32],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.fn_upload_tables)(
                self.ctx,
                score_mat.as_ptr(),
                neg_ln_p.as_ptr(),
                neg_ln_p.len() as i32,
                corr_lut.as_ptr(),
                corr_lut.len() as i32,
            )
        };
        if rc != 0 {
            return Err("CUDA upload_tables failed".into());
        }
        Ok(())
    }

    pub fn upload_seqs(
        &mut self,
        seq_concat: &[u8],
        seq_offsets: &[u64],
        seq_lens: &[u32],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.fn_upload_seqs)(
                self.ctx,
                seq_concat.as_ptr(),
                seq_concat.len() as u64,
                seq_offsets.as_ptr(),
                seq_lens.as_ptr(),
                seq_offsets.len() as u32,
            )
        };
        if rc != 0 {
            return Err("CUDA upload_seqs failed".into());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scan_pairs(
        &mut self,
        jobs: &[CudaPairJob],
        params: &CudaScanParams,
        max_frags_per_pair: u32,
        out_frags: &mut [RawFrag],
        out_counts: &mut [u32],
        out_overflow: &mut [u8],
    ) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.fn_scan_pairs)(
                self.ctx,
                jobs.as_ptr(),
                jobs.len() as u32,
                params as *const CudaScanParams,
                max_frags_per_pair,
                out_frags.as_mut_ptr(),
                out_counts.as_mut_ptr(),
                out_overflow.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err("CUDA scan_pairs failed".into());
        }
        Ok(())
    }
}
