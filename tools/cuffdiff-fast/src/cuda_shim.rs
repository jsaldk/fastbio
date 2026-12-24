// Runtime dlopen loader for optional dual CUDA 13 / CUDA 12 Driver API shims.
// Never called in default --device cpu mode, guaranteeing 0 libcuda hits in LD_DEBUG=libs.

use std::env;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[repr(C)]
#[derive(Clone)]
pub struct CudaInfo {
    pub flavor: [u8; 16],
    pub device_name: [u8; 128],
    pub device_index: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub total_mem_bytes: u64,
}

impl CudaInfo {
    pub fn flavor_str(&self) -> String {
        let len = self.flavor.iter().position(|&b| b == 0).unwrap_or(self.flavor.len());
        String::from_utf8_lossy(&self.flavor[..len]).to_string()
    }
    pub fn device_name_str(&self) -> String {
        let len = self
            .device_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.device_name.len());
        String::from_utf8_lossy(&self.device_name[..len]).to_string()
    }
}

type FnInit = unsafe extern "C" fn(i32, *mut CudaInfo) -> i32;
type FnShutdown = unsafe extern "C" fn();
type FnEmBatch = unsafe extern "C" fn(
    u32,
    u32,
    u32,
    u32,
    *const u32,
    *const u32,
    *const f64,
    *const f64,
    *const u32,
    *const u32,
    u32,
    f64,
    u32,
    u64,
    *mut f64,
    *mut f64,
    *mut f64,
) -> i32;

pub struct CudaBackend {
    handle: *mut c_void,
    fn_shutdown: FnShutdown,
    fn_em_batch: FnEmBatch,
    pub info: CudaInfo,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            (self.fn_shutdown)();
            dlclose(self.handle);
        }
    }
}

fn candidate_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = env::var("CUFFDIFF_FAST_CUDA_LIB") {
        if !p.is_empty() {
            out.push(PathBuf::from(p));
        }
    }
    let names = ["libcuffdiff_fast_cuda.so", "libcuffdiff_fast_cuda_cu12.so"];
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in &names {
                out.push(dir.join(n));
                out.push(dir.join("../lib").join(n));
                out.push(dir.join("lib").join(n));
            }
        }
    }
    for n in &names {
        out.push(PathBuf::from(n));
    }
    out
}

impl CudaBackend {
    pub fn try_load(device_index: i32) -> Result<Self, String> {
        let mut last_err = String::from("no CUDA shim library found");
        for path in candidate_paths() {
            if !path.exists() {
                continue;
            }
            let cpath = match CString::new(path.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                last_err = format!("dlopen failed for {}", path.display());
                continue;
            }
            unsafe {
                let s_init = dlsym(handle, CStr::from_bytes_with_nul_unchecked(b"cuffdiff_cuda_init\0").as_ptr());
                let s_shut = dlsym(handle, CStr::from_bytes_with_nul_unchecked(b"cuffdiff_cuda_shutdown\0").as_ptr());
                let s_em = dlsym(handle, CStr::from_bytes_with_nul_unchecked(b"cuffdiff_cuda_em_batch\0").as_ptr());
                if s_init.is_null() || s_shut.is_null() || s_em.is_null() {
                    dlclose(handle);
                    last_err = format!("missing symbols in {}", path.display());
                    continue;
                }
                let fn_init: FnInit = std::mem::transmute(s_init);
                let fn_shutdown: FnShutdown = std::mem::transmute(s_shut);
                let fn_em_batch: FnEmBatch = std::mem::transmute(s_em);

                let mut info = CudaInfo {
                    flavor: [0; 16],
                    device_name: [0; 128],
                    device_index: 0,
                    cc_major: 0,
                    cc_minor: 0,
                    total_mem_bytes: 0,
                };
                let rc = fn_init(device_index, &mut info);
                if rc != 0 {
                    dlclose(handle);
                    last_err = format!("cuffdiff_cuda_init({}) returned {} for {}", device_index, rc, path.display());
                    continue;
                }
                return Ok(Self {
                    handle,
                    fn_shutdown,
                    fn_em_batch,
                    info,
                });
            }
        }
        Err(last_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn em_batch(
        &self,
        n_loci: u32,
        total_tx: u32,
        total_ec: u32,
        total_nnz: u32,
        locus_tx_off: &[u32],
        locus_ec_off: &[u32],
        eff_len: &[f64],
        ec_counts: &[f64],
        ec_offsets: &[u32],
        ec_tx_idx: &[u32],
        max_iter: u32,
        tol: f64,
        n_boot: u32,
        seed: u64,
        out_alpha: &mut [f64],
        out_counts: &mut [f64],
        out_boot_var: &mut [f64],
    ) -> Result<(), i32> {
        let rc = unsafe {
            (self.fn_em_batch)(
                n_loci,
                total_tx,
                total_ec,
                total_nnz,
                locus_tx_off.as_ptr(),
                locus_ec_off.as_ptr(),
                eff_len.as_ptr(),
                ec_counts.as_ptr(),
                ec_offsets.as_ptr(),
                ec_tx_idx.as_ptr(),
                max_iter,
                tol,
                n_boot,
                seed,
                out_alpha.as_mut_ptr(),
                out_counts.as_mut_ptr(),
                out_boot_var.as_mut_ptr(),
            )
        };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }
}
