//! Dynamic `dlopen` loader for dual CUDA 13 (`libstar_fast_cuda.so`) and
//! CUDA 12 (`libstar_fast_cuda_cu12.so`) GPU backends.
//!
//! NEVER invoked in default pure-CPU mode (`--device cpu`), guaranteeing 0 MiB VRAM
//! and zero CUDA/NVIDIA shared-library loading unless explicitly requested via
//! `--device gpu`, `--gpu 1`, or `--device auto`.

use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::PathBuf;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaSeed {
    pub sa_lo: u32,
    pub sa_hi: u32,
    pub q_pos: u16,
    pub mmp_len: u16,
    pub strand: u8,
    pub _pad0: u8,
    pub _pad1: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaSwTask {
    pub q_off: u32,
    pub g_off: u32,
    pub q_len: u16,
    pub g_len: u16,
    pub band: i32,
    pub del_open: i32,
    pub del_base: i32,
    pub ins_open: i32,
    pub ins_base: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaSwResult {
    pub best_score: i32,
    pub best_q_end: u16,
    pub best_g_end: u16,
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
type FnUploadIndex = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    u64,
    *const u32,
    u64,
    *const u32,
    u64,
    u32,
) -> i32;
type FnSeedBatch = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    *const u8,
    u64,
    *const u32,
    *const u16,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut CudaSeed,
    *mut u16,
) -> i32;
type FnBandedSwBatch = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    u64,
    *const CudaSwTask,
    u32,
    *mut CudaSwResult,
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
    fn_upload_index: FnUploadIndex,
    fn_seed_batch: FnSeedBatch,
    fn_banded_sw_batch: FnBandedSwBatch,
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
    if let Ok(explicit) = std::env::var("STAR_FAST_CUDA_LIB") {
        if !explicit.is_empty() {
            paths.push(PathBuf::from(explicit));
            return paths;
        }
    }
    let names = ["libstar_fast_cuda.so", "libstar_fast_cuda_cu12.so"];
    if let Ok(dir) = std::env::var("STAR_FAST_CUDA_DIR") {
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
            let fn_abi: FnAbiVersion = load_sym(handle, "star_cuda_abi_version")?;
            if fn_abi() != 1 {
                return Err(format!("{lib_path}: incompatible CUDA ABI version (need 1)"));
            }
            let fn_cnt: FnDeviceCount = load_sym(handle, "star_cuda_device_count")?;
            let count = fn_cnt();
            if count <= 0 || device_id < 0 || device_id >= count {
                return Err(format!("{lib_path}: no usable CUDA device (count={count})"));
            }
            let fn_info: FnDeviceInfo = load_sym(handle, "star_cuda_device_info")?;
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

            let fn_create: FnCreate = load_sym(handle, "star_cuda_create")?;
            let fn_destroy: FnDestroy = load_sym(handle, "star_cuda_destroy")?;
            let fn_upload_index: FnUploadIndex = load_sym(handle, "star_cuda_upload_index")?;
            let fn_seed_batch: FnSeedBatch = load_sym(handle, "star_cuda_seed_batch")?;
            let fn_banded_sw_batch: FnBandedSwBatch =
                load_sym(handle, "star_cuda_banded_sw_batch")?;

            let ctx = fn_create(device_id);
            if ctx.is_null() {
                return Err(format!(
                    "{lib_path}: star_cuda_create failed on device {device_id}"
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
                fn_upload_index,
                fn_seed_batch,
                fn_banded_sw_batch,
            })
        }
    }

    pub fn upload_index(
        &mut self,
        genome: &[u8],
        sa: &[u32],
        sa_index: &[u32],
        k_bases: u32,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.fn_upload_index)(
                self.ctx,
                genome.as_ptr(),
                genome.len() as u64,
                sa.as_ptr(),
                sa.len() as u64,
                sa_index.as_ptr(),
                sa_index.len() as u64,
                k_bases,
            )
        };
        if rc != 0 {
            return Err(format!("CUDA upload_index failed (rc={rc})"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn seed_batch(
        &mut self,
        reads_fwd: &[u8],
        reads_rc: &[u8],
        read_offsets: &[u32],
        read_lens: &[u16],
        seed_split_min: u32,
        seed_multimap_nmax: u32,
        seed_search_start_lmax: u32,
        max_seeds_per_read: u32,
        out_seeds: &mut Vec<CudaSeed>,
        out_seed_counts: &mut Vec<u16>,
    ) -> Result<(), String> {
        let n_reads = read_lens.len();
        out_seed_counts.resize(n_reads, 0);
        out_seeds.resize(n_reads * max_seeds_per_read as usize, CudaSeed::default());
        if n_reads == 0 {
            return Ok(());
        }
        let rc = unsafe {
            (self.fn_seed_batch)(
                self.ctx,
                reads_fwd.as_ptr(),
                reads_rc.as_ptr(),
                reads_fwd.len() as u64,
                read_offsets.as_ptr(),
                read_lens.as_ptr(),
                n_reads as u32,
                seed_split_min,
                seed_multimap_nmax,
                seed_search_start_lmax,
                max_seeds_per_read,
                out_seeds.as_mut_ptr(),
                out_seed_counts.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("CUDA seed_batch failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn banded_sw_batch(
        &mut self,
        read_buf: &[u8],
        tasks: &[CudaSwTask],
        out_results: &mut Vec<CudaSwResult>,
    ) -> Result<(), String> {
        out_results.resize(tasks.len(), CudaSwResult::default());
        if tasks.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.fn_banded_sw_batch)(
                self.ctx,
                read_buf.as_ptr(),
                read_buf.len() as u64,
                tasks.as_ptr(),
                tasks.len() as u32,
                out_results.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("CUDA banded_sw_batch failed (rc={rc})"));
        }
        Ok(())
    }
}
