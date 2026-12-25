//! Optional runtime-loaded (dlopen) dual CUDA 13 / CUDA 12 GPU backend.
//!
//! IMPORTANT: In default `--device cpu` mode, nothing in this module calls `dlopen`,
//! ensuring 0 MiB VRAM and zero CUDA/NVIDIA library loads (`LD_DEBUG=libs`).

use std::env;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

pub const MINCED_CUDA_OK: c_int = 0;
pub const MINCED_CUDA_ERR_OVERFLOW: c_int = 2;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type ProbeFn = unsafe extern "C" fn(*mut c_int, *mut c_char, usize, *mut c_int, *mut c_int) -> c_int;
type FlavorFn = unsafe extern "C" fn() -> *const c_char;
type ScanBatchFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u64,
    *const u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut u32,
    *mut u32,
    u32,
    *mut u32,
) -> c_int;
type CleanupFn = unsafe extern "C" fn();

pub struct CudaBackend {
    handle: *mut c_void,
    scan_batch: ScanBatchFn,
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
        if t.is_empty() || t == "-1" || t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("novisibledevices") {
            return true;
        }
    }
    false
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(p) = env::var("MINCED_FAST_CUDA_LIB") {
        if !p.trim().is_empty() {
            paths.push(PathBuf::from(p));
            return paths;
        }
    }
    let names = ["libminced_fast_cuda.so", "libminced_fast_cuda_cu12.so"];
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

impl CudaBackend {
    pub fn try_load() -> Result<Self, String> {
        if cuda_disabled_by_env() {
            return Err("CUDA disabled via CUDA_VISIBLE_DEVICES".to_string());
        }

        let mut last_err = String::from("no CUDA backend library found");
        for path in candidate_lib_paths() {
            let path_str = path.to_string_lossy().into_owned();
            // Skip nonexistent absolute/relative file paths quickly before dlopen
            if path.components().count() > 1 && !path.exists() {
                continue;
            }
            let Ok(cpath) = CString::new(path_str.as_str()) else {
                continue;
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                last_err = format!("dlopen failed for {path_str}");
                continue;
            }
            unsafe {
                let probe_sym = dlsym(handle, c"minced_cuda_probe".as_ptr());
                let flavor_sym = dlsym(handle, c"minced_cuda_flavor".as_ptr());
                let scan_sym = dlsym(handle, c"minced_cuda_scan_batch".as_ptr());
                let clean_sym = dlsym(handle, c"minced_cuda_cleanup".as_ptr());
                if probe_sym.is_null() || flavor_sym.is_null() || scan_sym.is_null() || clean_sym.is_null() {
                    dlclose(handle);
                    last_err = format!("missing required symbols in {path_str}");
                    continue;
                }
                let probe: ProbeFn = std::mem::transmute(probe_sym);
                let flavor_fn: FlavorFn = std::mem::transmute(flavor_sym);
                let scan_batch: ScanBatchFn = std::mem::transmute(scan_sym);
                let cleanup: CleanupFn = std::mem::transmute(clean_sym);

                let mut dev_count: c_int = 0;
                let mut name_buf = [0u8; 256];
                let mut cc_maj: c_int = 0;
                let mut cc_min: c_int = 0;
                let rc = probe(
                    &mut dev_count,
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len(),
                    &mut cc_maj,
                    &mut cc_min,
                );
                if rc != MINCED_CUDA_OK || dev_count <= 0 {
                    dlclose(handle);
                    last_err = format!("CUDA probe failed for {path_str} (rc={rc}, devices={dev_count})");
                    continue;
                }
                let flavor_ptr = flavor_fn();
                let flavor = if flavor_ptr.is_null() {
                    "unknown".to_string()
                } else {
                    CStr::from_ptr(flavor_ptr).to_string_lossy().into_owned()
                };
                let dev_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                return Ok(Self {
                    handle,
                    scan_batch,
                    cleanup,
                    flavor,
                    device_name: dev_name,
                    cc_major: cc_maj,
                    cc_minor: cc_min,
                    lib_path: path_str,
                });
            }
        }
        Err(last_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scan_batch(
        &self,
        flat_seq: &[u8],
        contig_offsets: &[u64],
        contig_lens: &[u32],
        k: usize,
        step: usize,
        d_min: usize,
        d_max: usize,
    ) -> Result<Vec<(u32, u32)>, String> {
        let mut cap: usize = (flat_seq.len() / 256).clamp(65536, 16_000_000);
        loop {
            let mut out_cids = vec![0u32; cap];
            let mut out_pos = vec![0u32; cap];
            let mut hit_count: u32 = 0;
            let rc = unsafe {
                (self.scan_batch)(
                    flat_seq.as_ptr(),
                    flat_seq.len(),
                    contig_offsets.as_ptr(),
                    contig_lens.as_ptr(),
                    contig_lens.len() as u32,
                    k as u32,
                    step as u32,
                    d_min as u32,
                    d_max as u32,
                    out_cids.as_mut_ptr(),
                    out_pos.as_mut_ptr(),
                    cap as u32,
                    &mut hit_count,
                )
            };
            if rc == MINCED_CUDA_ERR_OVERFLOW {
                cap = (hit_count as usize).saturating_add(1024);
                continue;
            }
            if rc != MINCED_CUDA_OK {
                return Err(format!("CUDA scan_batch failed with status {rc}"));
            }
            let n = hit_count as usize;
            let mut pairs = Vec::with_capacity(n);
            for i in 0..n {
                pairs.push((out_cids[i], out_pos[i]));
            }
            pairs.sort_unstable();
            return Ok(pairs);
        }
    }
}
