//! Dynamic `dlopen` loader for dual CUDA 13 (`libfimo_fast_cuda.so`) and
//! CUDA 12 (`libfimo_fast_cuda_cu12.so`) GPU backends with zero CUDA init on pure-CPU mode.

use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::PathBuf;

use crate::simd::RawHit;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaTile {
    pub seq_idx: u32,
    pub seq_off: u32,
    pub seq_len: u32,
    pub tile_start: u32,
    pub tile_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaMotifMeta {
    pub pssm_off: u32,
    pub width: u32,
    pub min_score: i32,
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
type FnToolkitMajor = unsafe extern "C" fn() -> i32;
type FnDeviceCount = unsafe extern "C" fn() -> i32;
type FnDeviceInfo =
    unsafe extern "C" fn(i32, *mut c_char, i32, *mut i32, *mut i32, *mut u64) -> i32;
type FnCreate = unsafe extern "C" fn(i32) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnUploadMotifs = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    *const CudaMotifMeta,
    *const i16,
    *const i16,
    u32,
) -> i32;
type FnScanBatch = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    u32,
    u32,
    *const CudaTile,
    u32,
    i32,
    i32,
    i32,
    i32,
    *mut i32,
    *mut i32,
    *mut RawHit,
    u32,
    *mut u32,
) -> i32;

pub struct CudaBackend {
    handle: *mut c_void,
    ctx: *mut c_void,
    pub lib_path: String,
    pub toolkit_major: i32,
    pub device_id: i32,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub vram_bytes: u64,
    fn_destroy: FnDestroy,
    fn_upload_motifs: FnUploadMotifs,
    fn_scan_batch: FnScanBatch,
}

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
    if let Ok(explicit) = std::env::var("FIMO_FAST_CUDA_LIB") {
        if !explicit.is_empty() {
            paths.push(PathBuf::from(explicit));
            return paths;
        }
    }
    let names = ["libfimo_fast_cuda.so", "libfimo_fast_cuda_cu12.so"];
    if let Ok(dir) = std::env::var("FIMO_FAST_CUDA_DIR") {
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
        let mut last_err = String::from("no CUDA shared library found");
        for path in candidate_lib_paths() {
            let Some(pstr) = path.to_str() else { continue };
            let Ok(cpath) = CString::new(pstr) else {
                continue;
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                last_err = format!("dlopen failed for '{pstr}'");
                continue;
            }
            match unsafe { Self::init_from_handle(handle, pstr.to_string(), device_id) } {
                Ok(b) => return Ok(b),
                Err(e) => {
                    unsafe { dlclose(handle) };
                    last_err = format!("{pstr}: {e}");
                }
            }
        }
        Err(last_err)
    }

    unsafe fn init_from_handle(
        handle: *mut c_void,
        lib_path: String,
        device_id: i32,
    ) -> Result<Self, String> {
        let fn_abi: FnAbiVersion = load_sym(handle, "fimo_cuda_abi_version")?;
        if fn_abi() != 1 {
            return Err(format!("unsupported CUDA ABI version {}", fn_abi()));
        }
        let fn_tk: FnToolkitMajor = load_sym(handle, "fimo_cuda_toolkit_major")?;
        let fn_cnt: FnDeviceCount = load_sym(handle, "fimo_cuda_device_count")?;
        let fn_info: FnDeviceInfo = load_sym(handle, "fimo_cuda_device_info")?;
        let fn_create: FnCreate = load_sym(handle, "fimo_cuda_create")?;
        let fn_destroy: FnDestroy = load_sym(handle, "fimo_cuda_destroy")?;
        let fn_upload_motifs: FnUploadMotifs = load_sym(handle, "fimo_cuda_upload_motifs")?;
        let fn_scan_batch: FnScanBatch = load_sym(handle, "fimo_cuda_scan_batch")?;

        let count = fn_cnt();
        if count <= 0 {
            return Err("no CUDA devices available".into());
        }
        if device_id < 0 || device_id >= count {
            return Err(format!(
                "requested CUDA device {device_id} out of range (0..{count})"
            ));
        }

        let mut name_buf = [0 as c_char; 256];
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
            return Err(format!("failed to query CUDA device {device_id}"));
        }
        let device_name = CStr::from_ptr(name_buf.as_ptr())
            .to_string_lossy()
            .into_owned();

        let ctx = fn_create(device_id);
        if ctx.is_null() {
            return Err(format!("failed to create CUDA context on device {device_id}"));
        }

        Ok(Self {
            handle,
            ctx,
            lib_path,
            toolkit_major: fn_tk(),
            device_id,
            device_name,
            cc_major,
            cc_minor,
            vram_bytes,
            fn_destroy,
            fn_upload_motifs,
            fn_scan_batch,
        })
    }

    pub fn upload_motifs(
        &mut self,
        alen: u32,
        metas: &[CudaMotifMeta],
        pssm_fwd: &[i16],
        pssm_rev: Option<&[i16]>,
    ) -> Result<(), String> {
        let rev_ptr = pssm_rev.map_or(std::ptr::null(), |s| s.as_ptr());
        let rc = unsafe {
            (self.fn_upload_motifs)(
                self.ctx,
                alen,
                metas.len() as u32,
                metas.as_ptr(),
                pssm_fwd.as_ptr(),
                rev_ptr,
                pssm_fwd.len() as u32,
            )
        };
        if rc != 0 {
            return Err(format!("fimo_cuda_upload_motifs failed (rc={rc})"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scan_batch(
        &mut self,
        seq_concat: &[u8],
        n_batch_seqs: u32,
        tiles: &[CudaTile],
        scan_rc: bool,
        allow_ambig: bool,
        track_best: bool,
        sep_strands: bool,
        out_best_fwd: Option<&mut [i32]>,
        out_best_rev: Option<&mut [i32]>,
        out_hits: &mut Vec<RawHit>,
    ) -> Result<(), String> {
        if tiles.is_empty() || n_batch_seqs == 0 {
            return Ok(());
        }
        let mut cap = 65536usize;
        let bf_ptr = out_best_fwd.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let br_ptr = out_best_rev.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());

        loop {
            let base = out_hits.len();
            out_hits.resize(
                base + cap,
                RawHit {
                    seq_idx: 0,
                    pos: 0,
                    motif_idx: 0,
                    strand: 0,
                    _pad: 0,
                    score: 0,
                },
            );
            let mut total = 0u32;
            let rc = unsafe {
                (self.fn_scan_batch)(
                    self.ctx,
                    seq_concat.as_ptr(),
                    seq_concat.len() as u32,
                    n_batch_seqs,
                    tiles.as_ptr(),
                    tiles.len() as u32,
                    if scan_rc { 1 } else { 0 },
                    if allow_ambig { 1 } else { 0 },
                    if track_best { 1 } else { 0 },
                    if sep_strands { 1 } else { 0 },
                    bf_ptr,
                    br_ptr,
                    out_hits[base..].as_mut_ptr(),
                    cap as u32,
                    &mut total,
                )
            };
            if rc != 0 {
                out_hits.truncate(base);
                return Err(format!("fimo_cuda_scan_batch failed (rc={rc})"));
            }
            if (total as usize) <= cap {
                out_hits.truncate(base + total as usize);
                return Ok(());
            }
            // Retry with exact required capacity
            out_hits.truncate(base);
            cap = total as usize;
        }
    }
}

pub fn probe_cuda_info() -> String {
    match CudaBackend::try_load(0) {
        Ok(b) => format!(
            "available: {} (CC {}.{}, {:.2} GiB VRAM, CU{}, {})",
            b.device_name,
            b.cc_major,
            b.cc_minor,
            b.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            b.toolkit_major,
            b.lib_path
        ),
        Err(e) => format!("unavailable ({e})"),
    }
}
