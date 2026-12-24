//! Optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 GPU backend.
//!
//! Default `--device cpu` never calls `dlopen`, guaranteeing 0 MiB VRAM and
//! zero CUDA/NVIDIA shared library loads (`LD_DEBUG=libs`).

use std::env;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

pub const GFF_CUDA_OK: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GffCudaSeg {
    pub genome_off: u64,
    pub dst_off: u64,
    pub seg_len: u32,
    pub is_rev: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GffCudaCds {
    pub dna_off: u64,
    pub prot_off: u64,
    pub n_codons: u32,
    pub pad: u32,
}

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FlavorFn = unsafe extern "C" fn() -> *const c_char;
type ProbeFn = unsafe extern "C" fn(c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> c_int;
type ExtractTranslateFn = unsafe extern "C" fn(
    c_int,
    *const u8,
    usize,
    *const GffCudaSeg,
    usize,
    *mut u8,
    usize,
    *const GffCudaCds,
    usize,
    *mut u8,
    usize,
    *mut u8,
) -> c_int;
type CleanupFn = unsafe extern "C" fn();

pub struct CudaBackend {
    handle: *mut c_void,
    extract_translate: ExtractTranslateFn,
    cleanup: CleanupFn,
    pub flavor: String,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub lib_path: String,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            (self.cleanup)();
            if !self.handle.is_null() {
                dlclose(self.handle);
            }
        }
    }
}

fn cuda_disabled_by_env() -> bool {
    if let Ok(v) = env::var("CUDA_VISIBLE_DEVICES") {
        let t = v.trim();
        if t.is_empty()
            || t == "-1"
            || t.eq_ignore_ascii_case("none")
            || t.eq_ignore_ascii_case("novisibledevices")
        {
            return true;
        }
    }
    false
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(p) = env::var("GFFREAD_FAST_CUDA_LIB") {
        if !p.trim().is_empty() {
            paths.push(PathBuf::from(p));
            return paths;
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            paths.push(dir.join("../lib/libgffread_fast_cuda.so"));
            paths.push(dir.join("../lib/libgffread_fast_cuda_cu12.so"));
            paths.push(dir.join("libgffread_fast_cuda.so"));
            paths.push(dir.join("libgffread_fast_cuda_cu12.so"));
        }
    }
    paths.push(PathBuf::from("libgffread_fast_cuda.so"));
    paths.push(PathBuf::from("libgffread_fast_cuda_cu12.so"));
    paths
}

impl CudaBackend {
    pub fn try_load(device_id: i32) -> Result<Self, String> {
        if cuda_disabled_by_env() {
            return Err("CUDA disabled by CUDA_VISIBLE_DEVICES".into());
        }
        let mut last_err = String::from("no CUDA shim found");
        for path in candidate_lib_paths() {
            let Some(p_str) = path.to_str() else { continue };
            let Ok(cpath) = CString::new(p_str) else { continue };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                last_err = format!("dlopen failed for {p_str}");
                continue;
            }
            unsafe {
                let s_flavor = dlsym(handle, b"gff_cuda_flavor\0".as_ptr() as *const c_char);
                let s_probe = dlsym(handle, b"gff_cuda_probe\0".as_ptr() as *const c_char);
                let s_run = dlsym(handle, b"gff_cuda_extract_and_translate\0".as_ptr() as *const c_char);
                let s_cleanup = dlsym(handle, b"gff_cuda_cleanup\0".as_ptr() as *const c_char);
                if s_flavor.is_null() || s_probe.is_null() || s_run.is_null() || s_cleanup.is_null() {
                    dlclose(handle);
                    last_err = format!("missing symbols in {p_str}");
                    continue;
                }
                let flavor_fn: FlavorFn = std::mem::transmute(s_flavor);
                let probe_fn: ProbeFn = std::mem::transmute(s_probe);
                let extract_translate: ExtractTranslateFn = std::mem::transmute(s_run);
                let cleanup: CleanupFn = std::mem::transmute(s_cleanup);

                let mut name_buf = [0u8; 128];
                let mut maj = 0i32;
                let mut min = 0i32;
                if probe_fn(
                    device_id,
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len(),
                    &mut maj,
                    &mut min,
                ) != GFF_CUDA_OK
                {
                    dlclose(handle);
                    last_err = format!("cuda probe failed on device {device_id} via {p_str}");
                    continue;
                }
                let flavor = CStr::from_ptr(flavor_fn()).to_string_lossy().into_owned();
                let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                return Ok(Self {
                    handle,
                    extract_translate,
                    cleanup,
                    flavor,
                    device_name,
                    cc_major: maj,
                    cc_minor: min,
                    lib_path: p_str.to_string(),
                });
            }
        }
        Err(last_err)
    }

    pub fn extract_and_translate(
        &self,
        device_id: i32,
        genome: &[u8],
        segs: &[GffCudaSeg],
        dna_out: &mut [u8],
        cds: &[GffCudaCds],
        prot_out: &mut [u8],
        cds_flags: Option<&mut [u8]>,
    ) -> Result<(), String> {
        let flags_ptr = match cds_flags {
            Some(s) => s.as_mut_ptr(),
            None => std::ptr::null_mut(),
        };
        let rc = unsafe {
            (self.extract_translate)(
                device_id,
                genome.as_ptr(),
                genome.len(),
                segs.as_ptr(),
                segs.len(),
                dna_out.as_mut_ptr(),
                dna_out.len(),
                cds.as_ptr(),
                cds.len(),
                prot_out.as_mut_ptr(),
                prot_out.len(),
                flags_ptr,
            )
        };
        if rc == GFF_CUDA_OK {
            Ok(())
        } else {
            Err(format!("CUDA extract_and_translate failed with code {rc}"))
        }
    }
}
