//! Opt-in dual CUDA 13 / CUDA 12 backend loaded exclusively via `dlopen`.
//! NEVER invoked when `--device cpu` (the default) is active, guaranteeing
//! 0 MiB VRAM and zero CUDA/NVIDIA shared library loads on pure-CPU runs.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CcmCudaParams {
    pub nrow: i32,
    pub ncol: i32,
    pub device_id: i32,
    pub max_iter: i32,
    pub last_k: i32,
    pub no_apc: i32,
    pub renorm: i32,
    pub has_init: i32,
    pub quiet: i32,
    pub id_thresh: f64,
    pub lfactor: f64,
    pub epsilon: f64,
    pub lambda_v: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CcmCudaStats {
    pub b_eff: f64,
    pub w_mean: f64,
    pub w_min: f64,
    pub w_max: f64,
    pub final_fx: f64,
    pub x_norm: f64,
    pub iters: i32,
    pub evals: i32,
    pub status: i32,
}

type ProbeFn = unsafe extern "C" fn(i32, *mut c_char, c_int) -> i32;
type RunFn = unsafe extern "C" fn(
    *const u8,
    *const CcmCudaParams,
    *mut f32,
    *mut f32,
    *mut f64,
    *mut CcmCudaStats,
    *mut c_char,
    c_int,
) -> i32;

pub struct GpuEngine {
    handle: *mut c_void,
    run_fn: RunFn,
    pub desc: String,
}

impl Drop for GpuEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

fn candidates() -> Vec<PathBuf> {
    if let Ok(p) = std::env::var("CCMPRED_FAST_CUDA_LIB") {
        return p
            .split(':')
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect();
    }
    let mut v = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let resolved = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = resolved.parent() {
            for base in [dir.join("../lib"), dir.join("lib"), dir.to_path_buf()] {
                v.push(base.join("libccmpred_fast_cuda.so"));
                v.push(base.join("libccmpred_fast_cuda_cu12.so"));
            }
        }
    }
    v
}

fn last_dlerror() -> String {
    unsafe {
        let e = dlerror();
        if e.is_null() {
            "unknown dlopen error".to_string()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    }
}

impl GpuEngine {
    pub fn open(device_id: i32) -> Result<Self, String> {
        if std::env::var("CUDA_VISIBLE_DEVICES")
            .map(|v| {
                let t = v.trim();
                t.is_empty() || t == "-1"
            })
            .unwrap_or(false)
        {
            return Err("CUDA_VISIBLE_DEVICES hides all GPU devices".to_string());
        }
        let mut errors = Vec::new();
        for path in candidates() {
            if !path.exists() {
                continue;
            }
            let c = CString::new(path.to_string_lossy().as_bytes())
                .map_err(|_| "Invalid CUDA library path".to_string())?;
            let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if h.is_null() {
                errors.push(format!("{}: {}", path.display(), last_dlerror()));
                continue;
            }
            let probe = unsafe { dlsym(h, b"ccmc_probe\0".as_ptr() as *const c_char) };
            let run = unsafe { dlsym(h, b"ccmc_run\0".as_ptr() as *const c_char) };
            if probe.is_null() || run.is_null() {
                errors.push(format!("{}: missing CUDA ABI symbols", path.display()));
                unsafe { dlclose(h) };
                continue;
            }
            let probe: ProbeFn = unsafe { std::mem::transmute(probe) };
            let run_fn: RunFn = unsafe { std::mem::transmute(run) };
            let mut buf = vec![0 as c_char; 512];
            let rc = unsafe { probe(device_id, buf.as_mut_ptr(), buf.len() as c_int) };
            let desc = unsafe { CStr::from_ptr(buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if rc != 0 {
                errors.push(format!(
                    "{}: {}",
                    path.file_name().unwrap().to_string_lossy(),
                    desc
                ));
                unsafe { dlclose(h) };
                continue;
            }
            let lib = path.file_name().unwrap().to_string_lossy().into_owned();
            return Ok(GpuEngine {
                handle: h,
                run_fn,
                desc: format!("{} via {}", desc, lib),
            });
        }
        if errors.is_empty() {
            Err("CUDA library (libccmpred_fast_cuda.so / _cu12.so) not found".to_string())
        } else {
            Err(errors.join("; "))
        }
    }

    pub fn run(
        &self,
        seqs: &[u8],
        params: &CcmCudaParams,
        v_io: &mut [f32],
        e_u_io: &mut [f32],
        mat_out: &mut [f64],
    ) -> Result<CcmCudaStats, String> {
        let l = params.ncol as usize;
        let n = params.nrow as usize;
        assert_eq!(seqs.len(), n * l);
        assert_eq!(v_io.len(), l * 20);
        assert_eq!(e_u_io.len(), (l * (l - 1) / 2) * 441);
        assert_eq!(mat_out.len(), l * l);

        let mut stats = CcmCudaStats::default();
        let mut err_buf = vec![0 as c_char; 512];
        let rc = unsafe {
            (self.run_fn)(
                seqs.as_ptr(),
                params as *const CcmCudaParams,
                v_io.as_mut_ptr(),
                e_u_io.as_mut_ptr(),
                mat_out.as_mut_ptr(),
                &mut stats as *mut CcmCudaStats,
                err_buf.as_mut_ptr(),
                err_buf.len() as c_int,
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(if msg.is_empty() {
                format!("CUDA PLM engine failed with code {}", rc)
            } else {
                msg
            });
        }
        Ok(stats)
    }
}
