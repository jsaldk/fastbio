//! Dynamic `dlopen` loader for dual CUDA 13 (`libtrnascan_fast_cuda.so`) and
//! CUDA 12 (`libtrnascan_fast_cuda_cu12.so`) GPU backends.
//!
//! NEVER invoked in default pure-CPU mode (`--device cpu`), guaranteeing 0 MiB VRAM
//! and zero CUDA/NVIDIA shared-library loading unless explicitly requested via
//! `--device gpu`, `--gpu 1`, or `--device auto`.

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

type FnAbiVersion = unsafe extern "C" fn() -> i32;
type FnDeviceCount = unsafe extern "C" fn() -> i32;
type FnDeviceInfo =
    unsafe extern "C" fn(i32, *mut c_char, i32, *mut i32, *mut i32, *mut u64) -> i32;
type FnCreate = unsafe extern "C" fn(i32) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnScanBlocks = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    u64,
    u64,
    u32,
    i32,
    i32,
    i32,
    i32,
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
    fn_scan_blocks: FnScanBlocks,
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
    if let Ok(explicit) = std::env::var("TRNASCAN_FAST_CUDA_LIB") {
        if !explicit.is_empty() {
            paths.push(PathBuf::from(explicit));
            return paths;
        }
    }
    let names = ["libtrnascan_fast_cuda.so", "libtrnascan_fast_cuda_cu12.so"];
    if let Ok(dir) = std::env::var("TRNASCAN_FAST_CUDA_DIR") {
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
            let fn_abi: FnAbiVersion = load_sym(handle, "trnascan_cuda_abi_version")?;
            if fn_abi() != 1 {
                return Err(format!("{lib_path}: incompatible CUDA ABI version (need 1)"));
            }
            let fn_cnt: FnDeviceCount = load_sym(handle, "trnascan_cuda_device_count")?;
            let count = fn_cnt();
            if count <= 0 || device_id < 0 || device_id >= count {
                return Err(format!("{lib_path}: no usable CUDA device (count={count})"));
            }
            let fn_info: FnDeviceInfo = load_sym(handle, "trnascan_cuda_device_info")?;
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

            let fn_create: FnCreate = load_sym(handle, "trnascan_cuda_create")?;
            let fn_destroy: FnDestroy = load_sym(handle, "trnascan_cuda_destroy")?;
            let fn_scan_blocks: FnScanBlocks = load_sym(handle, "trnascan_cuda_scan_blocks")?;

            let ctx = fn_create(device_id);
            if ctx.is_null() {
                return Err(format!(
                    "{lib_path}: trnascan_cuda_create failed on device {device_id}"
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
                fn_scan_blocks,
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scan_blocks(
        &mut self,
        enc_seq: &[u8],
        n_blocks: usize,
        max_ba_dist: u32,
        b_prefilter: i32,
        t_arm_thresh: i32,
        t_arm_strong: i32,
        a_thresh: i32,
        out_flags: &mut [u8],
    ) -> Result<(), String> {
        if n_blocks == 0 {
            return Ok(());
        }
        debug_assert!(out_flags.len() >= n_blocks);
        let seq_len = enc_seq.len();

        // Bound VRAM (< 64 MiB): process in chunks of up to 524,288 blocks (32 Mbp)
        // with exact left/right context halo >= max_ba_dist + 64 so chunk boundaries
        // are 100% bit-exact with a single full-sequence scan.
        const MAX_CHUNK_BLOCKS: usize = 524_288;
        let halo_blocks = ((max_ba_dist as usize) + 128) / 64 + 1;
        let right_halo_bytes = (max_ba_dist as usize) + 128;

        let mut blk_off = 0usize;
        let mut tmp_flags: Vec<u8> = Vec::new();
        while blk_off < n_blocks {
            let chunk_blocks = (n_blocks - blk_off).min(MAX_CHUNK_BLOCKS);
            let left_ovl = blk_off.min(halo_blocks);
            let start_blk = blk_off - left_ovl;
            let total_chunk_blocks = chunk_blocks + left_ovl;
            let base_byte = start_blk * 64;
            let end_byte = ((blk_off + chunk_blocks) * 64 + right_halo_bytes).min(seq_len);
            let slice = &enc_seq[base_byte..end_byte];

            if left_ovl == 0 && blk_off + chunk_blocks == n_blocks {
                let rc = unsafe {
                    (self.fn_scan_blocks)(
                        self.ctx,
                        slice.as_ptr(),
                        slice.len() as u64,
                        chunk_blocks as u64,
                        max_ba_dist,
                        b_prefilter,
                        t_arm_thresh,
                        t_arm_strong,
                        a_thresh,
                        out_flags.as_mut_ptr().add(blk_off),
                    )
                };
                if rc != 0 {
                    return Err(format!("CUDA scan_blocks failed (rc={rc})"));
                }
            } else {
                tmp_flags.resize(total_chunk_blocks, 0);
                let rc = unsafe {
                    (self.fn_scan_blocks)(
                        self.ctx,
                        slice.as_ptr(),
                        slice.len() as u64,
                        total_chunk_blocks as u64,
                        max_ba_dist,
                        b_prefilter,
                        t_arm_thresh,
                        t_arm_strong,
                        a_thresh,
                        tmp_flags.as_mut_ptr(),
                    )
                };
                if rc != 0 {
                    return Err(format!("CUDA scan_blocks failed (rc={rc})"));
                }
                out_flags[blk_off..blk_off + chunk_blocks]
                    .copy_from_slice(&tmp_flags[left_ovl..left_ovl + chunk_blocks]);
            }
            blk_off += chunk_blocks;
        }
        Ok(())
    }
}
