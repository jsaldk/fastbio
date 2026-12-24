//! Runtime `dlopen` loader for dual CUDA 13 (`libtblastx_fast_cuda.so`) and
//! CUDA 12 (`libtblastx_fast_cuda_cu12.so`) GPU backends.
//! In default `--device cpu` mode, ZERO CUDA/NVIDIA shared libraries are opened.

use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::PathBuf;

use crate::simd::RawHsp;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaQueryBlockMeta {
    pub q_base: u32,
    pub q_len: u32,
    pub off_base: u32,
    pub ent_base: u32,
    pub bitset_base: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaSubjTileMeta {
    pub s_off: u32,
    pub s_len: u32,
    pub s_frame_idx: u32,
    pub scan_start: u32,
    pub scan_end: u32,
    pub _pad: u32,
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
type FnSetMatrix = unsafe extern "C" fn(*mut c_void, *const i8) -> i32;
type FnUploadQueries = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    u32,
    *const CudaQueryBlockMeta,
    u32,
    *const u32,
    u32,
    *const u16,
    u32,
    *const u32,
    u32,
    u32,
    u32,
    u32,
) -> i32;
type FnScanBatch = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    u32,
    *const CudaSubjTileMeta,
    u32,
    i32,
    i32,
    i32,
    *mut RawHsp,
    u32,
    *mut u32,
    *mut u32,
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
    fn_set_matrix: FnSetMatrix,
    fn_upload_queries: FnUploadQueries,
    fn_scan_batch: FnScanBatch,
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
    if let Ok(explicit) = std::env::var("TBLASTX_FAST_CUDA_LIB") {
        if !explicit.is_empty() {
            paths.push(PathBuf::from(explicit));
            return paths;
        }
    }
    let names = ["libtblastx_fast_cuda.so", "libtblastx_fast_cuda_cu12.so"];
    if let Ok(dir) = std::env::var("TBLASTX_FAST_CUDA_DIR") {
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
            let t = vis.trim();
            if t.is_empty() || t == "-1" || t == "NoDevFiles" {
                return Err("CUDA_VISIBLE_DEVICES hides all GPUs".into());
            }
        }
        let mut last_err = "no CUDA shared library found".to_string();
        for p in candidate_lib_paths() {
            let p_str = p.to_string_lossy().to_string();
            let Ok(cpath) = CString::new(p_str.as_str()) else { continue; };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                last_err = format!("could not load {p_str}");
                continue;
            }
            let init = unsafe {
                (|| -> Result<Self, String> {
                    let f_abi: FnAbiVersion = load_sym(handle, "tblastx_cuda_abi_version")?;
                    if f_abi() != 2 {
                        return Err("CUDA ABI version mismatch".into());
                    }
                    let f_cnt: FnDeviceCount = load_sym(handle, "tblastx_cuda_device_count")?;
                    let cnt = f_cnt();
                    if cnt <= 0 || device_id < 0 || device_id >= cnt {
                        return Err(format!("no usable CUDA device {device_id} (count={cnt})"));
                    }
                    let f_info: FnDeviceInfo = load_sym(handle, "tblastx_cuda_device_info")?;
                    let mut name_buf = [0 as c_char; 256];
                    let mut cc_major = 0i32;
                    let mut cc_minor = 0i32;
                    let mut vram_bytes = 0u64;
                    if f_info(
                        device_id,
                        name_buf.as_mut_ptr(),
                        name_buf.len() as i32,
                        &mut cc_major,
                        &mut cc_minor,
                        &mut vram_bytes,
                    ) != 0
                    {
                        return Err("tblastx_cuda_device_info failed".into());
                    }
                    let device_name = CStr::from_ptr(name_buf.as_ptr())
                        .to_string_lossy()
                        .to_string();

                    let f_create: FnCreate = load_sym(handle, "tblastx_cuda_create")?;
                    let f_destroy: FnDestroy = load_sym(handle, "tblastx_cuda_destroy")?;
                    let f_set_mat: FnSetMatrix = load_sym(handle, "tblastx_cuda_set_matrix")?;
                    let f_upload_q: FnUploadQueries =
                        load_sym(handle, "tblastx_cuda_upload_queries")?;
                    let f_scan: FnScanBatch = load_sym(handle, "tblastx_cuda_scan_batch")?;

                    let ctx = f_create(device_id);
                    if ctx.is_null() {
                        return Err("tblastx_cuda_create failed".into());
                    }
                    Ok(Self {
                        handle,
                        ctx,
                        lib_path: p_str.clone(),
                        device_name,
                        cc_major,
                        cc_minor,
                        vram_bytes,
                        fn_destroy: f_destroy,
                        fn_set_matrix: f_set_mat,
                        fn_upload_queries: f_upload_q,
                        fn_scan_batch: f_scan,
                    })
                })()
            };
            match init {
                Ok(b) => return Ok(b),
                Err(e) => {
                    unsafe { dlclose(handle) };
                    last_err = format!("{p_str}: {e}");
                }
            }
        }
        Err(last_err)
    }

    pub fn set_matrix(&self, mat: &[i8; 26 * 26]) -> Result<(), String> {
        let rc = unsafe { (self.fn_set_matrix)(self.ctx, mat.as_ptr()) };
        if rc != 0 {
            Err("tblastx_cuda_set_matrix failed".into())
        } else {
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_queries(
        &self,
        q_concat: &[u8],
        blocks: &[CudaQueryBlockMeta],
        all_offsets: &[u32],
        all_entries: &[u16],
        all_bitsets: &[u32],
        word_size: u32,
        table_size: u32,
        bitset_words: u32,
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.fn_upload_queries)(
                self.ctx,
                q_concat.as_ptr(),
                q_concat.len() as u32,
                blocks.as_ptr(),
                blocks.len() as u32,
                all_offsets.as_ptr(),
                all_offsets.len() as u32,
                all_entries.as_ptr(),
                all_entries.len() as u32,
                all_bitsets.as_ptr(),
                all_bitsets.len() as u32,
                word_size,
                table_size,
                bitset_words,
            )
        };
        if rc != 0 {
            Err("tblastx_cuda_upload_queries failed".into())
        } else {
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scan_batch(
        &self,
        s_concat: &[u8],
        s_tiles: &[CudaSubjTileMeta],
        window_size: i32,
        xdrop_raw: i32,
        min_score: i32,
        out_hsps: &mut Vec<RawHsp>,
    ) -> Result<(), String> {
        let mut cap = 65536usize.max(s_tiles.len() * 4);
        let mut buf = vec![
            RawHsp {
                q_start: 0,
                q_end: 0,
                s_frame_idx: 0,
                s_start: 0,
                s_end: 0,
                score: 0,
            };
            cap
        ];
        loop {
            let mut count = 0u32;
            let mut overflow = 0u32;
            let rc = unsafe {
                (self.fn_scan_batch)(
                    self.ctx,
                    s_concat.as_ptr(),
                    s_concat.len() as u32,
                    s_tiles.as_ptr(),
                    s_tiles.len() as u32,
                    window_size,
                    xdrop_raw,
                    min_score,
                    buf.as_mut_ptr(),
                    cap as u32,
                    &mut count,
                    &mut overflow,
                )
            };
            if rc != 0 {
                return Err("tblastx_cuda_scan_batch failed".into());
            }
            if overflow == 0 {
                out_hsps.extend_from_slice(&buf[..count as usize]);
                return Ok(());
            }
            let needed = (cap + overflow as usize).next_power_of_two();
            cap = needed.max(cap * 2);
            buf.resize(
                cap,
                RawHsp {
                    q_start: 0,
                    q_end: 0,
                    s_frame_idx: 0,
                    s_start: 0,
                    s_end: 0,
                    score: 0,
                },
            );
        }
    }
}
