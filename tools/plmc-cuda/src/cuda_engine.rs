//! Dynamic `dlopen` CUDA backend (`libplmc_cuda.so` / `libplmc_cuda_cu12.so`).
//! Zero hard link dependency on CUDA libraries: gracefully unavailable on CPU-only nodes
//! or when `CUDA_VISIBLE_DEVICES` is empty.

use crate::lbfgs::LbfgsBackend;
use crate::msa::{exact_reweight_cutoff, Alignment};
use anyhow::{anyhow, bail, Result};
use libloading::{Library, Symbol};
use std::ffi::{c_char, c_double, c_float, c_int, c_void, CStr};
use std::path::PathBuf;

pub const PLMC_PREC_FP64: i32 = 0;
pub const PLMC_PREC_FP32: i32 = 1;
pub const PLMC_PREC_TF32: i32 = 2;
pub const PLMC_PREC_FP16: i32 = 3;

type FnProbe = unsafe extern "C" fn(
    c_int,
    *mut c_char,
    usize,
    *mut c_int,
    *mut c_int,
    *mut usize,
) -> c_int;
type FnReweight = unsafe extern "C" fn(
    c_int,
    *const u8,
    c_int,
    c_int,
    c_int,
    *mut u32,
    *mut c_char,
    usize,
) -> c_int;
type FnMarginalsFij = unsafe extern "C" fn(
    c_int,
    *const u8,
    *const c_double,
    c_double,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut c_float,
    *mut c_char,
    usize,
) -> c_int;
type FnCreate = unsafe extern "C" fn(
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const u8,
    *const c_double,
    *const c_double,
    *const c_double,
    c_double,
    c_int,
    *mut c_char,
    usize,
) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnDeviceName = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnSize = unsafe extern "C" fn(*const c_void) -> usize;
type FnUploadX = unsafe extern "C" fn(*mut c_void, *const c_double) -> c_int;
type FnDownloadX = unsafe extern "C" fn(*mut c_void, *mut c_double) -> c_int;
type FnUpdateLambdas =
    unsafe extern "C" fn(*mut c_void, *const c_double, *const c_double, c_int) -> c_int;
type FnEvalObjGrad = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    *mut c_double,
    *mut c_double,
) -> c_int;
type FnVec2 = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
type FnVecScale = unsafe extern "C" fn(*mut c_void, c_int, c_double) -> c_int;
type FnVecAxpy = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_double) -> c_int;
type FnVecCopyAxpy = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, c_double) -> c_int;
type FnVecDot = unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut c_double) -> c_int;
type FnVecDiffDots = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut c_double,
    *mut c_double,
) -> c_int;
type FnHENorms = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    *mut c_double,
    *mut c_double,
    *mut c_double,
    *mut c_double,
) -> c_int;

#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    pub device_id: i32,
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub vram_bytes: usize,
    pub lib_path: PathBuf,
}

fn cuda_hidden_by_env() -> bool {
    if let Ok(val) = std::env::var("CUDA_VISIBLE_DEVICES") {
        let trimmed = val.trim();
        if trimmed.is_empty() || trimmed == "-1" || trimmed.eq_ignore_ascii_case("NoDevFiles") {
            return true;
        }
    }
    false
}

fn cuda_lib_candidates() -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("PLMC_CUDA_LIB") {
        candidates.push(PathBuf::from(p));
    }
    let lib_names = ["libplmc_cuda.so", "libplmc_cuda_cu12.so"];
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(canon) = std::fs::canonicalize(&exe) {
            if let Some(dir) = canon.parent() {
                for name in lib_names {
                    candidates.push(dir.join(name));
                }
                if let Some(parent) = dir.parent() {
                    for name in lib_names {
                        candidates.push(parent.join(name));
                    }
                }
            }
        }
        if let Some(dir) = exe.parent() {
            for name in lib_names {
                let p = dir.join(name);
                if !candidates.contains(&p) {
                    candidates.push(p);
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let share = PathBuf::from(home).join(".local/share/fastbio/plmc-cuda/lib");
        for name in lib_names {
            let p = share.join(name);
            if !candidates.contains(&p) {
                candidates.push(p);
            }
        }
    }
    if let Some(built) = option_env!("PLMC_CUDA_SO_PATH") {
        let bp = PathBuf::from(built);
        if !candidates.contains(&bp) {
            candidates.push(bp.clone());
        }
        if let Some(dir) = bp.parent() {
            let cu12 = dir.join("libplmc_cuda_cu12.so");
            if !candidates.contains(&cu12) {
                candidates.push(cu12);
            }
        }
    }
    for name in lib_names {
        candidates.push(PathBuf::from(name));
    }
    candidates
}

/// Find a working CUDA shared library (tries CUDA 13 then CUDA 12) and verifies `plmc_cuda_probe`.
pub fn load_working_cuda_lib(device_id: i32) -> Result<(Library, CudaDeviceInfo)> {
    if cuda_hidden_by_env() {
        bail!("CUDA disabled by CUDA_VISIBLE_DEVICES");
    }
    let mut last_err = String::from("no candidate found");
    for path in cuda_lib_candidates() {
        let lib = match unsafe { Library::new(&path) } {
            Ok(l) => l,
            Err(e) => {
                last_err = format!("{}: {e}", path.display());
                continue;
            }
        };
        let probe_res = unsafe {
            let fn_probe: Symbol<FnProbe> = match lib.get(b"plmc_cuda_probe\0") {
                Ok(s) => s,
                Err(e) => {
                    last_err = format!("{} missing plmc_cuda_probe: {e}", path.display());
                    continue;
                }
            };
            let mut name_buf = [0u8; 256];
            let mut sm_maj: c_int = 0;
            let mut sm_min: c_int = 0;
            let mut vram: usize = 0;
            let rc = fn_probe(
                device_id as c_int,
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len(),
                &mut sm_maj,
                &mut sm_min,
                &mut vram,
            );
            if rc == 0 {
                let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                Ok(CudaDeviceInfo {
                    device_id,
                    name,
                    sm_major: sm_maj,
                    sm_minor: sm_min,
                    vram_bytes: vram,
                    lib_path: path.clone(),
                })
            } else {
                Err(format!("{}: plmc_cuda_probe(dev={device_id}) returned {rc}", path.display()))
            }
        };
        match probe_res {
            Ok(info) => return Ok((lib, info)),
            Err(msg) => last_err = msg,
        }
    }
    Err(anyhow!("CUDA unavailable: {last_err}"))
}

pub fn probe_cuda(device_id: i32) -> Option<CudaDeviceInfo> {
    load_working_cuda_lib(device_id).ok().map(|(_, info)| info)
}

pub fn reweight_counts_cuda(lib: &Library, device_id: i32, ali: &Alignment, theta: f64) -> Result<Vec<u32>> {
    let n = ali.n_seqs;
    if n <= 1 {
        return Ok(vec![1u32; n]);
    }
    let cutoff = exact_reweight_cutoff(theta, ali.n_sites);
    let mut counts = vec![1u32; n];
    let mut err_buf = [0u8; 512];
    unsafe {
        let fn_rw: Symbol<FnReweight> = lib.get(b"plmc_cuda_reweight\0")?;
        let rc = fn_rw(
            device_id as c_int,
            ali.seq_row_major.as_ptr(),
            n as c_int,
            ali.n_sites as c_int,
            cutoff as c_int,
            counts.as_mut_ptr(),
            err_buf.as_mut_ptr() as *mut c_char,
            err_buf.len(),
        );
        if rc != 0 {
            let msg = CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned();
            bail!("plmc_cuda_reweight failed (rc={rc}): {msg}");
        }
    }
    Ok(counts)
}

#[allow(clippy::too_many_arguments)]
pub fn count_pair_marginals_cuda(
    lib: &Library,
    device_id: i32,
    seq_t: &[u8],
    weights: &[f64],
    n_eff: f64,
    n_sites: usize,
    n_seqs: usize,
    q: usize,
    gap_reduce: bool,
) -> Result<Vec<f32>> {
    let n_pairs = n_sites * (n_sites - 1) / 2;
    let mut fij = vec![0.0f32; n_pairs * q * q];
    if n_pairs == 0 {
        return Ok(fij);
    }
    let mut err_buf = [0u8; 512];
    unsafe {
        let fn_fij: Symbol<FnMarginalsFij> = lib.get(b"plmc_cuda_marginals_fij\0")?;
        let rc = fn_fij(
            device_id as c_int,
            seq_t.as_ptr(),
            weights.as_ptr(),
            n_eff,
            n_sites as c_int,
            n_seqs as c_int,
            q as c_int,
            if gap_reduce { 1 } else { 0 },
            fij.as_mut_ptr(),
            err_buf.as_mut_ptr() as *mut c_char,
            err_buf.len(),
        );
        if rc != 0 {
            let msg = CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned();
            bail!("plmc_cuda_marginals_fij failed (rc={rc}): {msg}");
        }
    }
    Ok(fij)
}

pub struct CudaBackend {
    _lib: Library,
    handle: *mut c_void,
    fn_destroy: FnDestroy,
    fn_upload_x: FnUploadX,
    fn_download_x: FnDownloadX,
    fn_update_lambdas: FnUpdateLambdas,
    fn_eval: FnEvalObjGrad,
    fn_copy: FnVec2,
    fn_ncopy: FnVec2,
    fn_scale: FnVecScale,
    fn_axpy: FnVecAxpy,
    fn_copy_axpy: FnVecCopyAxpy,
    fn_dot: FnVecDot,
    fn_diff_dots: FnVecDiffDots,
    fn_he_norms: FnHENorms,
    pub device_name: String,
    pub vram_bytes: usize,
    pub workspace_bytes: usize,
    pub n_params: usize,
}

impl CudaBackend {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lib: Library,
        device_id: i32,
        n_sites: usize,
        n_seqs: usize,
        q: usize,
        gap_reduce: bool,
        precision: i32,
        seq_t: &[u8],
        weights: &[f64],
        lambda_h: &[f64],
        lambda_e: &[f64],
        lambda_group: f64,
        zero_apc_pass: i32,
        x_init: &[f64],
    ) -> Result<Self> {
        unsafe {
            let fn_create: Symbol<FnCreate> = lib.get(b"plmc_cuda_create\0")?;
            let fn_destroy: FnDestroy = *lib.get::<FnDestroy>(b"plmc_cuda_destroy\0")?;
            let fn_name: Symbol<FnDeviceName> = lib.get(b"plmc_cuda_device_name\0")?;
            let fn_vram: Symbol<FnSize> = lib.get(b"plmc_cuda_vram_bytes\0")?;
            let fn_ws: Symbol<FnSize> = lib.get(b"plmc_cuda_workspace_bytes\0")?;
            let fn_upload_x: FnUploadX = *lib.get::<FnUploadX>(b"plmc_cuda_upload_x\0")?;
            let fn_download_x: FnDownloadX = *lib.get::<FnDownloadX>(b"plmc_cuda_download_x\0")?;
            let fn_update_lambdas: FnUpdateLambdas =
                *lib.get::<FnUpdateLambdas>(b"plmc_cuda_update_lambdas\0")?;
            let fn_eval: FnEvalObjGrad = *lib.get::<FnEvalObjGrad>(b"plmc_cuda_eval_obj_grad\0")?;
            let fn_copy: FnVec2 = *lib.get::<FnVec2>(b"plmc_cuda_vec_copy\0")?;
            let fn_ncopy: FnVec2 = *lib.get::<FnVec2>(b"plmc_cuda_vec_ncopy\0")?;
            let fn_scale: FnVecScale = *lib.get::<FnVecScale>(b"plmc_cuda_vec_scale\0")?;
            let fn_axpy: FnVecAxpy = *lib.get::<FnVecAxpy>(b"plmc_cuda_vec_axpy\0")?;
            let fn_copy_axpy: FnVecCopyAxpy =
                *lib.get::<FnVecCopyAxpy>(b"plmc_cuda_vec_copy_axpy\0")?;
            let fn_dot: FnVecDot = *lib.get::<FnVecDot>(b"plmc_cuda_vec_dot\0")?;
            let fn_diff_dots: FnVecDiffDots =
                *lib.get::<FnVecDiffDots>(b"plmc_cuda_vec_diff_dots\0")?;
            let fn_he_norms: FnHENorms = *lib.get::<FnHENorms>(b"plmc_cuda_h_e_norms\0")?;

            let mut err_buf = [0u8; 512];
            let handle = fn_create(
                device_id as c_int,
                n_sites as c_int,
                n_seqs as c_int,
                q as c_int,
                if gap_reduce { 1 } else { 0 },
                precision as c_int,
                seq_t.as_ptr(),
                weights.as_ptr(),
                lambda_h.as_ptr(),
                lambda_e.as_ptr(),
                lambda_group,
                zero_apc_pass as c_int,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            );
            if handle.is_null() {
                let msg = CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                bail!("plmc_cuda_create failed: {msg}");
            }

            let device_name = CStr::from_ptr(fn_name(handle))
                .to_string_lossy()
                .into_owned();
            let vram_bytes = fn_vram(handle);
            let workspace_bytes = fn_ws(handle);

            let rc = fn_upload_x(handle, x_init.as_ptr());
            if rc != 0 {
                fn_destroy(handle);
                bail!("plmc_cuda_upload_x failed with cudaError={rc}");
            }

            Ok(Self {
                _lib: lib,
                handle,
                fn_destroy,
                fn_upload_x,
                fn_download_x,
                fn_update_lambdas,
                fn_eval,
                fn_copy,
                fn_ncopy,
                fn_scale,
                fn_axpy,
                fn_copy_axpy,
                fn_dot,
                fn_diff_dots,
                fn_he_norms,
                device_name,
                vram_bytes,
                workspace_bytes,
                n_params: x_init.len(),
            })
        }
    }

    pub fn upload_x(&mut self, x: &[f64]) -> Result<()> {
        let rc = unsafe { (self.fn_upload_x)(self.handle, x.as_ptr()) };
        if rc != 0 {
            bail!("plmc_cuda_upload_x failed with cudaError={rc}");
        }
        Ok(())
    }

    pub fn download_x(&self) -> Result<Vec<f64>> {
        let mut out = vec![0.0f64; self.n_params];
        let rc = unsafe { (self.fn_download_x)(self.handle, out.as_mut_ptr()) };
        if rc != 0 {
            bail!("plmc_cuda_download_x failed with cudaError={rc}");
        }
        Ok(out)
    }

    pub fn update_lambdas(
        &mut self,
        lambda_h: &[f64],
        lambda_e: &[f64],
        zero_apc_pass: i32,
    ) -> Result<()> {
        let rc = unsafe {
            (self.fn_update_lambdas)(
                self.handle,
                lambda_h.as_ptr(),
                lambda_e.as_ptr(),
                zero_apc_pass as c_int,
            )
        };
        if rc != 0 {
            bail!("plmc_cuda_update_lambdas failed with cudaError={rc}");
        }
        Ok(())
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.fn_destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl LbfgsBackend for CudaBackend {
    fn eval_obj_grad(&mut self, x_slot: usize, g_slot: usize) -> Result<(f64, f64)> {
        let mut fx = 0.0f64;
        let mut nll = 0.0f64;
        let rc = unsafe {
            (self.fn_eval)(
                self.handle,
                x_slot as c_int,
                g_slot as c_int,
                &mut fx,
                &mut nll,
            )
        };
        if rc != 0 {
            bail!("plmc_cuda_eval_obj_grad failed with cudaError={rc}");
        }
        Ok((fx, nll))
    }

    fn vec_copy(&mut self, dst: usize, src: usize) -> Result<()> {
        let rc = unsafe { (self.fn_copy)(self.handle, dst as c_int, src as c_int) };
        if rc != 0 {
            bail!("plmc_cuda_vec_copy failed with cudaError={rc}");
        }
        Ok(())
    }

    fn vec_ncopy(&mut self, dst: usize, src: usize) -> Result<()> {
        let rc = unsafe { (self.fn_ncopy)(self.handle, dst as c_int, src as c_int) };
        if rc != 0 {
            bail!("plmc_cuda_vec_ncopy failed with cudaError={rc}");
        }
        Ok(())
    }

    fn vec_scale(&mut self, slot: usize, alpha: f64) -> Result<()> {
        let rc = unsafe { (self.fn_scale)(self.handle, slot as c_int, alpha) };
        if rc != 0 {
            bail!("plmc_cuda_vec_scale failed with cudaError={rc}");
        }
        Ok(())
    }

    fn vec_axpy(&mut self, y: usize, x: usize, alpha: f64) -> Result<()> {
        let rc = unsafe { (self.fn_axpy)(self.handle, y as c_int, x as c_int, alpha) };
        if rc != 0 {
            bail!("plmc_cuda_vec_axpy failed with cudaError={rc}");
        }
        Ok(())
    }

    fn vec_copy_axpy(&mut self, dst: usize, xp: usize, d: usize, step: f64) -> Result<()> {
        let rc = unsafe {
            (self.fn_copy_axpy)(
                self.handle,
                dst as c_int,
                xp as c_int,
                d as c_int,
                step,
            )
        };
        if rc != 0 {
            bail!("plmc_cuda_vec_copy_axpy failed with cudaError={rc}");
        }
        Ok(())
    }

    fn vec_dot(&mut self, a: usize, b: usize) -> Result<f64> {
        let mut dot = 0.0f64;
        let rc = unsafe { (self.fn_dot)(self.handle, a as c_int, b as c_int, &mut dot) };
        if rc != 0 {
            bail!("plmc_cuda_vec_dot failed with cudaError={rc}");
        }
        Ok(dot)
    }

    fn vec_diff_dots(
        &mut self,
        s: usize,
        x: usize,
        xp: usize,
        y: usize,
        g: usize,
        gp: usize,
    ) -> Result<(f64, f64)> {
        let mut ys = 0.0f64;
        let mut yy = 0.0f64;
        let rc = unsafe {
            (self.fn_diff_dots)(
                self.handle,
                s as c_int,
                x as c_int,
                xp as c_int,
                y as c_int,
                g as c_int,
                gp as c_int,
                &mut ys,
                &mut yy,
            )
        };
        if rc != 0 {
            bail!("plmc_cuda_vec_diff_dots failed with cudaError={rc}");
        }
        Ok((ys, yy))
    }

    fn h_e_norms(&mut self, x: usize, g: usize) -> Result<(f64, f64, f64, f64)> {
        let mut hn = 0.0f64;
        let mut en = 0.0f64;
        let mut xn = 0.0f64;
        let mut gn = 0.0f64;
        let rc = unsafe {
            (self.fn_he_norms)(
                self.handle,
                x as c_int,
                g as c_int,
                &mut hn,
                &mut en,
                &mut xn,
                &mut gn,
            )
        };
        if rc != 0 {
            bail!("plmc_cuda_h_e_norms failed with cudaError={rc}");
        }
        Ok((hn, en, xn, gn))
    }
}
