//! Optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 GPU backend.
//!
//! Default `--device cpu` never invokes `dlopen`, guaranteeing zero CUDA/NVIDIA
//! library loads (`LD_DEBUG=libs`) and 0 MiB VRAM.

use std::env;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

use crate::simd;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

pub const VS_CUDA_OK: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VsGpuSampleDesc {
    pub base_off: u64,
    pub qual_off: u64,
    pub base_len: u32,
    pub qual_len: u32,
    pub ref_code: u8,
    pub min_qual_ascii: u8,
    pub _pad: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VsGpuSampleOut {
    pub qual_depth: u32,
    pub ref_fwd: u32,
    pub ref_rev: u32,
    pub a_fwd: u32,
    pub a_rev: u32,
    pub c_fwd: u32,
    pub c_rev: u32,
    pub g_fwd: u32,
    pub g_rev: u32,
    pub t_fwd: u32,
    pub t_rev: u32,
    pub star_cnt: u32,
    pub n_cnt: u32,
    pub ref_qsum: u32,
    pub a_qsum: u32,
    pub c_qsum: u32,
    pub g_qsum: u32,
    pub t_qsum: u32,
    pub has_indel: u32,
    pub _pad: u32,
    pub best_var_pval: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VsGpuSomaticPair {
    pub n_r1: u32,
    pub n_r2: u32,
    pub t_r1: u32,
    pub t_r2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VsGpuSomaticPvals {
    pub p_right: f64,
    pub p_left: f64,
    pub p_combined_var: f64,
}

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FlavorFn = unsafe extern "C" fn() -> *const c_char;
type InitFn = unsafe extern "C" fn(
    *const f64,
    usize,
    *mut c_char,
    usize,
    *mut c_int,
    *mut c_int,
) -> c_int;
type TallyBatchFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const VsGpuSampleDesc,
    u32,
    *mut VsGpuSampleOut,
) -> c_int;
type SomaticBatchFn = unsafe extern "C" fn(
    *const VsGpuSomaticPair,
    u32,
    *mut VsGpuSomaticPvals,
) -> c_int;
type CleanupFn = unsafe extern "C" fn();

#[allow(dead_code)]
pub struct CudaBackend {
    handle: *mut c_void,
    tally_batch_fn: TallyBatchFn,
    somatic_batch_fn: SomaticBatchFn,
    cleanup_fn: CleanupFn,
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
            (self.cleanup_fn)();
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
    if let Ok(p) = env::var("VARSCAN_FAST_CUDA_LIB") {
        if !p.trim().is_empty() {
            paths.push(PathBuf::from(p));
            return paths;
        }
    }
    let names = [
        "libvarscan_fast_cuda.so",
        "libvarscan_fast_cuda_cu12.so",
    ];
    if let Ok(exe) = env::current_exe() {
        let resolved = exe.canonicalize().unwrap_or(exe);
        if let Some(dir) = resolved.parent() {
            for n in &names {
                paths.push(dir.join("../lib").join(n));
                paths.push(dir.join("lib").join(n));
                paths.push(dir.join(n));
            }
        }
    }
    for n in &names {
        paths.push(PathBuf::from(n));
    }
    paths
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let sym = dlsym(handle, cname.as_ptr());
    if sym.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&sym))
    }
}

impl CudaBackend {
    pub fn try_load() -> Result<Self, String> {
        if cuda_disabled_by_env() {
            return Err("CUDA disabled by CUDA_VISIBLE_DEVICES".to_string());
        }
        let lf = simd::log_fact_slice();
        let mut last_err = String::from("no CUDA shared library found");

        for path in candidate_lib_paths() {
            let pstr = path.to_string_lossy().into_owned();
            let cpath = match CString::new(pstr.as_str()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                continue;
            }
            let syms = unsafe {
                (
                    load_sym::<FlavorFn>(handle, "vs_cuda_flavor"),
                    load_sym::<InitFn>(handle, "vs_cuda_init"),
                    load_sym::<TallyBatchFn>(handle, "vs_cuda_tally_batch"),
                    load_sym::<SomaticBatchFn>(handle, "vs_cuda_somatic_fisher_batch"),
                    load_sym::<CleanupFn>(handle, "vs_cuda_cleanup"),
                )
            };
            let (Some(flavor_fn), Some(init_fn), Some(tally_fn), Some(somatic_fn), Some(cleanup_fn)) =
                syms
            else {
                unsafe {
                    dlclose(handle);
                }
                last_err = format!("missing symbols in {pstr}");
                continue;
            };

            let mut dev_buf = [0u8; 256];
            let mut cc_maj: c_int = 0;
            let mut cc_min: c_int = 0;
            let rc = unsafe {
                init_fn(
                    lf.as_ptr(),
                    lf.len(),
                    dev_buf.as_mut_ptr() as *mut c_char,
                    dev_buf.len(),
                    &mut cc_maj,
                    &mut cc_min,
                )
            };
            if rc != VS_CUDA_OK {
                unsafe {
                    cleanup_fn();
                    dlclose(handle);
                }
                last_err = format!("vs_cuda_init failed (rc={rc}) for {pstr}");
                continue;
            }

            let flavor = unsafe {
                let p = flavor_fn();
                if p.is_null() {
                    "unknown".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            let device_name = unsafe {
                CStr::from_ptr(dev_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            };

            return Ok(Self {
                handle,
                tally_batch_fn: tally_fn,
                somatic_batch_fn: somatic_fn,
                cleanup_fn,
                flavor,
                device_name,
                cc_major: cc_maj,
                cc_minor: cc_min,
                lib_path: pstr,
            });
        }
        Err(last_err)
    }

    pub fn tally_batch(
        &self,
        raw: &[u8],
        descs: &[VsGpuSampleDesc],
        outs: &mut [VsGpuSampleOut],
    ) -> Result<(), String> {
        if descs.is_empty() {
            return Ok(());
        }
        if outs.len() < descs.len() {
            return Err("GPU output buffer too small".to_string());
        }
        let rc = unsafe {
            (self.tally_batch_fn)(
                raw.as_ptr(),
                raw.len(),
                descs.as_ptr(),
                descs.len() as u32,
                outs.as_mut_ptr(),
            )
        };
        if rc == VS_CUDA_OK {
            Ok(())
        } else {
            Err(format!("vs_cuda_tally_batch failed (rc={rc})"))
        }
    }

    pub fn somatic_fisher_batch(
        &self,
        pairs: &[VsGpuSomaticPair],
        outs: &mut [VsGpuSomaticPvals],
    ) -> Result<(), String> {
        if pairs.is_empty() {
            return Ok(());
        }
        if outs.len() < pairs.len() {
            return Err("GPU somatic output buffer too small".to_string());
        }
        let rc = unsafe {
            (self.somatic_batch_fn)(pairs.as_ptr(), pairs.len() as u32, outs.as_mut_ptr())
        };
        if rc == VS_CUDA_OK {
            Ok(())
        } else {
            Err(format!("vs_cuda_somatic_fisher_batch failed (rc={rc})"))
        }
    }
}
