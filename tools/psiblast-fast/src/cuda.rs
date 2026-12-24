//! Dynamic `dlopen` loader for dual CUDA 13 (`libpsiblast_fast_cuda.so`) and
//! CUDA 12 (`libpsiblast_fast_cuda_cu12.so`) GPU backends.
//!
//! NEVER invoked in default pure-CPU mode (`--device cpu`), guaranteeing 0 MiB VRAM
//! and zero CUDA library loading unless explicitly requested via `--device gpu|auto` or `--gpu 1`.

use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::PathBuf;

use crate::simd::RawHit;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GapTask {
    pub subj_oid: u32,
    pub s_off: u32,
    pub s_len: u32,
    pub seed_q: u32,
    pub seed_s: u32,
    pub cutoff: i32,
    pub _pad0: u32,
    pub _pad1: u32,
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
type FnUploadDb = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    u64,
    *const u32,
    *const u32,
    u32,
) -> i32;
type FnUploadPssm = unsafe extern "C" fn(
    *mut c_void,
    *const i8,
    *const u8,
    u32,
    *const u32,
    *const u32,
    *const u32,
    u32,
) -> i32;
type FnScanPssm = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    *mut RawHit,
    u32,
    *mut u32,
) -> i32;
type FnGappedScoreBatch = unsafe extern "C" fn(
    *mut c_void,
    *const GapTask,
    u32,
    i32,
    i32,
    i32,
    *mut i32,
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
    fn_upload_db: FnUploadDb,
    fn_upload_pssm: FnUploadPssm,
    fn_scan_pssm: FnScanPssm,
    fn_gapped_score_batch: FnGappedScoreBatch,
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
    if let Ok(explicit) = std::env::var("PSIBLAST_FAST_CUDA_LIB") {
        if !explicit.is_empty() {
            paths.push(PathBuf::from(explicit));
            return paths;
        }
    }
    let names = ["libpsiblast_fast_cuda.so", "libpsiblast_fast_cuda_cu12.so"];
    if let Ok(dir) = std::env::var("PSIBLAST_FAST_CUDA_DIR") {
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
            let fn_abi: FnAbiVersion = load_sym(handle, "psiblast_cuda_abi_version")?;
            if fn_abi() != 1 {
                return Err(format!("{lib_path}: incompatible CUDA ABI version (need 1)"));
            }
            let fn_cnt: FnDeviceCount = load_sym(handle, "psiblast_cuda_device_count")?;
            let count = fn_cnt();
            if count <= 0 || device_id < 0 || device_id >= count {
                return Err(format!("{lib_path}: no usable CUDA device (count={count})"));
            }
            let fn_info: FnDeviceInfo = load_sym(handle, "psiblast_cuda_device_info")?;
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

            let fn_create: FnCreate = load_sym(handle, "psiblast_cuda_create")?;
            let fn_destroy: FnDestroy = load_sym(handle, "psiblast_cuda_destroy")?;
            let fn_upload_db: FnUploadDb = load_sym(handle, "psiblast_cuda_upload_db")?;
            let fn_upload_pssm: FnUploadPssm = load_sym(handle, "psiblast_cuda_upload_pssm")?;
            let fn_scan_pssm: FnScanPssm = load_sym(handle, "psiblast_cuda_scan_pssm")?;
            let fn_gapped_score_batch: FnGappedScoreBatch =
                load_sym(handle, "psiblast_cuda_gapped_score_batch")?;

            let ctx = fn_create(device_id);
            if ctx.is_null() {
                return Err(format!(
                    "{lib_path}: psiblast_cuda_create failed on device {device_id}"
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
                fn_upload_db,
                fn_upload_pssm,
                fn_scan_pssm,
                fn_gapped_score_batch,
            })
        }
    }

    pub fn upload_db(
        &mut self,
        subj_concat: &[u8],
        subj_offsets: &[u32],
        subj_lens: &[u32],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.fn_upload_db)(
                self.ctx,
                subj_concat.as_ptr(),
                subj_concat.len() as u64,
                subj_offsets.as_ptr(),
                subj_lens.as_ptr(),
                subj_lens.len() as u32,
            )
        };
        if rc != 0 {
            return Err(format!("CUDA upload_db failed (rc={rc})"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_pssm(
        &mut self,
        pssm_32: &[i8],
        q_valid: &[u8],
        q_len: u32,
        pv_250: &[u32; 250],
        offsets_8001: &[u32],
        entries: &[u32],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.fn_upload_pssm)(
                self.ctx,
                pssm_32.as_ptr(),
                q_valid.as_ptr(),
                q_len,
                pv_250.as_ptr(),
                offsets_8001.as_ptr(),
                entries.as_ptr(),
                entries.len() as u32,
            )
        };
        if rc != 0 {
            return Err(format!("CUDA upload_pssm failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn scan_pssm(
        &mut self,
        threshold: i32,
        window_size: i32,
        x_drop_ungap: i32,
        ungapped_cutoff: i32,
        out_hits: &mut Vec<RawHit>,
    ) -> Result<(), String> {
        let mut cap = out_hits.capacity().max(1_048_576);
        out_hits.resize(cap, RawHit::default());
        loop {
            let mut count = 0u32;
            let rc = unsafe {
                (self.fn_scan_pssm)(
                    self.ctx,
                    threshold,
                    window_size,
                    x_drop_ungap,
                    ungapped_cutoff,
                    out_hits.as_mut_ptr(),
                    cap as u32,
                    &mut count,
                )
            };
            if rc != 0 {
                return Err(format!("CUDA scan_pssm failed (rc={rc})"));
            }
            if (count as usize) <= cap {
                out_hits.truncate(count as usize);
                return Ok(());
            }
            cap = (count as usize).next_power_of_two();
            out_hits.resize(cap, RawHit::default());
        }
    }

    pub fn gapped_score_batch(
        &mut self,
        tasks: &[GapTask],
        gap_open: i32,
        gap_extend: i32,
        x_drop_gap: i32,
        out_scores: &mut Vec<i32>,
    ) -> Result<(), String> {
        out_scores.resize(tasks.len(), 0);
        if tasks.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.fn_gapped_score_batch)(
                self.ctx,
                tasks.as_ptr(),
                tasks.len() as u32,
                gap_open,
                gap_extend,
                x_drop_gap,
                out_scores.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("CUDA gapped_score_batch failed (rc={rc})"));
        }
        Ok(())
    }
}
