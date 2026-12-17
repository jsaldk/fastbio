//! Dynamic `dlopen` CUDA GPU engine supporting dual CUDA 13 + CUDA 12 shared libs
//! (`libalphasurf_cuda.so` / `libalphasurf_cuda_cu12.so`, `sm_75..sm_120`).
//! Zero hard link to CUDA in `alphasurf-fast` binary (`ldd` links only libc/libm/libgcc_s).

use crate::cpu_engine::{
    alphasurf_ldl_factor, alphasurf_ldl_free, compute_spectral_basis_cpu, AsurfLdlFactor,
};
use crate::surface::PreparedSurface;
use crate::weights::AlphaSurfWeights;
use anyhow::{anyhow, bail, Result};
use libloading::{Library, Symbol};
use rayon::prelude::*;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;

pub const ASURF_CUDA_PREC_BF16: i32 = 0;
pub const ASURF_CUDA_PREC_FP32: i32 = 1;
pub const ASURF_CUDA_PREC_TF32: i32 = 2;
pub const ASURF_CUDA_PREC_FP16: i32 = 3;

#[repr(C)]
struct AsurfCudaWeightsDesc {
    dim: i32,
    depth: i32,
    stem_in_dim: i32,
    output_dim: i32,
    max_modes: i32,
    stem_0_w: *const f32,
    stem_0_b: *const f32,
    stem_2_w: *const f32,
    stem_2_b: *const f32,
    block_time: *const *const f32,
    block_update_0_w: *const *const f32,
    block_update_0_b: *const *const f32,
    block_update_2_w: *const *const f32,
    block_update_2_b: *const *const f32,
    block_norm_w: *const *const f32,
    block_norm_b: *const *const f32,
    out_norm_w: *const f32,
    out_norm_b: *const f32,
    out_w: *const f32,
    out_b: *const f32,
}

#[repr(C)]
struct AsurfCudaBatchDesc {
    batch_size: i32,
    total_vertices: i32,
    total_grad_edges: i32,
    total_ldl_nnz: i32,
    total_comps: i32,

    struct_v_off: *const i32,
    struct_k: *const i32,
    struct_use_gpu_sp: *const i32,
    struct_lp_off: *const i32,
    struct_li_off: *const i32,
    struct_comp_off: *const i32,
    struct_sigma_pos: *const f64,

    encoder_inputs: *const f32,
    mass_f32: *const f32,
    grad_ptr: *const i32,
    grad_nbr: *const i32,
    grad_inv_deg: *const f32,

    ldl_lp: *const i32,
    ldl_li: *const i32,
    ldl_lx: *const f64,
    ldl_d_inv: *const f64,
    ldl_perm: *const i32,
    ldl_inv_sqrt_m: *const f64,
    ldl_comp_id: *const i32,
    ldl_comp_norm: *const f64,

    host_evals: *const f32,
    host_evecs: *const f32,

    out_vertex_emb: *mut f32,
    out_pooled_emb: *mut f32,
}

type FnCreate = unsafe extern "C" fn(
    c_int,
    c_int,
    *const AsurfCudaWeightsDesc,
    *mut c_char,
    usize,
) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnDeviceName = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnIntQuery = unsafe extern "C" fn(*const c_void) -> c_int;
type FnVramBytes = unsafe extern "C" fn(*const c_void) -> usize;
type FnRunBatch =
    unsafe extern "C" fn(*mut c_void, *const AsurfCudaBatchDesc, *mut c_char, usize) -> c_int;

pub struct CudaEngine {
    _lib: Library,
    handle: *mut c_void,
    fn_destroy: FnDestroy,
    fn_run_batch: FnRunBatch,
    pub device_id: i32,
    pub device_name: String,
    pub sm_version: i32,
    pub effective_precision: i32,
    pub vram_bytes: usize,
    pub max_modes: usize,
    pub output_dim: usize,
}

unsafe impl Send for CudaEngine {}

impl Drop for CudaEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.fn_destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

fn candidate_cuda_libs() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(p) = std::env::var("ALPHASURF_CUDA_LIB") {
        candidates.push(PathBuf::from(p));
    }
    let names = ["libalphasurf_cuda.so", "libalphasurf_cuda_cu12.so"];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in names {
                candidates.push(dir.join(name));
            }
            if let Some(parent) = dir.parent() {
                for name in names {
                    candidates.push(parent.join(name));
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let share = PathBuf::from(home).join(".local/share/fastbio/alphasurf-fast/lib");
        for name in names {
            candidates.push(share.join(name));
        }
    }
    if let Some(built) = option_env!("ALPHASURF_CUDA_SO_PATH") {
        let bp = PathBuf::from(built);
        candidates.push(bp.clone());
        if let Some(dir) = bp.parent() {
            candidates.push(dir.join("libalphasurf_cuda_cu12.so"));
        }
    }
    for name in names {
        candidates.push(PathBuf::from(name));
    }
    candidates
}

impl CudaEngine {
    pub fn new(device_id: i32, precision: i32, weights: &AlphaSurfWeights) -> Result<Self> {
        let candidates = candidate_cuda_libs();
        let mut last_err = String::from("no CUDA shared library candidates found");

        let block_time: Vec<*const f32> = weights.blocks.iter().map(|b| b.time.as_ptr()).collect();
        let block_u0_w: Vec<*const f32> = weights
            .blocks
            .iter()
            .map(|b| b.update_0_weight.as_ptr())
            .collect();
        let block_u0_b: Vec<*const f32> = weights
            .blocks
            .iter()
            .map(|b| b.update_0_bias.as_ptr())
            .collect();
        let block_u2_w: Vec<*const f32> = weights
            .blocks
            .iter()
            .map(|b| b.update_2_weight.as_ptr())
            .collect();
        let block_u2_b: Vec<*const f32> = weights
            .blocks
            .iter()
            .map(|b| b.update_2_bias.as_ptr())
            .collect();
        let block_nw: Vec<*const f32> = weights
            .blocks
            .iter()
            .map(|b| b.norm_weight.as_ptr())
            .collect();
        let block_nb: Vec<*const f32> = weights
            .blocks
            .iter()
            .map(|b| b.norm_bias.as_ptr())
            .collect();

        let wdesc = AsurfCudaWeightsDesc {
            dim: weights.dim as i32,
            depth: weights.depth as i32,
            stem_in_dim: weights.stem_in_dim as i32,
            output_dim: weights.output_dim as i32,
            max_modes: weights.eigenvectors as i32,
            stem_0_w: weights.stem_0_weight.as_ptr(),
            stem_0_b: weights.stem_0_bias.as_ptr(),
            stem_2_w: weights.stem_2_weight.as_ptr(),
            stem_2_b: weights.stem_2_bias.as_ptr(),
            block_time: block_time.as_ptr(),
            block_update_0_w: block_u0_w.as_ptr(),
            block_update_0_b: block_u0_b.as_ptr(),
            block_update_2_w: block_u2_w.as_ptr(),
            block_update_2_b: block_u2_b.as_ptr(),
            block_norm_w: block_nw.as_ptr(),
            block_norm_b: block_nb.as_ptr(),
            out_norm_w: weights.output_norm_weight.as_ptr(),
            out_norm_b: weights.output_norm_bias.as_ptr(),
            out_w: weights.output_weight.as_ptr(),
            out_b: weights.output_bias.as_ptr(),
        };

        for path in &candidates {
            let lib = match unsafe { Library::new(path) } {
                Ok(l) => l,
                Err(e) => {
                    last_err = format!("{}: {e}", path.display());
                    continue;
                }
            };
            let create: Symbol<FnCreate> = match unsafe { lib.get(b"alphasurf_cuda_create") } {
                Ok(s) => s,
                Err(e) => {
                    last_err = format!("{} missing create: {e}", path.display());
                    continue;
                }
            };
            let destroy: FnDestroy = unsafe { *lib.get::<FnDestroy>(b"alphasurf_cuda_destroy")? };
            let dev_name: FnDeviceName =
                unsafe { *lib.get::<FnDeviceName>(b"alphasurf_cuda_device_name")? };
            let sm_ver: FnIntQuery =
                unsafe { *lib.get::<FnIntQuery>(b"alphasurf_cuda_sm_version")? };
            let eff_prec: FnIntQuery =
                unsafe { *lib.get::<FnIntQuery>(b"alphasurf_cuda_effective_precision")? };
            let vram_fn: FnVramBytes =
                unsafe { *lib.get::<FnVramBytes>(b"alphasurf_cuda_vram_bytes")? };
            let run_batch: FnRunBatch =
                unsafe { *lib.get::<FnRunBatch>(b"alphasurf_cuda_run_batch")? };

            let mut err_buf = [0i8; 512];
            let handle =
                unsafe { create(device_id, precision, &wdesc, err_buf.as_mut_ptr(), err_buf.len()) };
            if handle.is_null() {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()).to_string_lossy().into_owned() };
                last_err = format!("{} init failed: {msg}", path.display());
                continue;
            }
            let device_name = unsafe {
                CStr::from_ptr(dev_name(handle))
                    .to_string_lossy()
                    .into_owned()
            };
            let sm_version = unsafe { sm_ver(handle) };
            let effective_precision = unsafe { eff_prec(handle) };
            let vram_bytes = unsafe { vram_fn(handle) };

            return Ok(Self {
                _lib: lib,
                handle,
                fn_destroy: destroy,
                fn_run_batch: run_batch,
                device_id,
                device_name,
                sm_version,
                effective_precision,
                vram_bytes,
                max_modes: weights.eigenvectors,
                output_dim: weights.output_dim,
            });
        }

        Err(anyhow!("CUDA unavailable: {last_err}"))
    }

    pub fn precision_name(&self) -> &'static str {
        match self.effective_precision {
            ASURF_CUDA_PREC_BF16 => "bf16",
            ASURF_CUDA_PREC_FP32 => "fp32",
            ASURF_CUDA_PREC_TF32 => "tf32",
            ASURF_CUDA_PREC_FP16 => "fp16",
            _ => "unknown",
        }
    }
}

pub enum CudaPrepItem {
    GpuLdl {
        k: usize,
        lp: Vec<i32>,
        li: Vec<i32>,
        lx: Vec<f64>,
        d_inv: Vec<f64>,
        perm: Vec<i32>,
        inv_sqrt_m: Vec<f64>,
        comp_id: Vec<i32>,
        comp_norm: Vec<f64>,
        sigma_pos: f64,
    },
    HostBasis {
        k: usize,
        evals: Vec<f32>,
        evecs: Vec<f32>,
    },
}

/// Prepare spectral data for one surface (either CPU Thick-Restart Lanczos or AMD+LDL^T for GPU Lanczos).
pub fn prepare_cuda_spectral(
    surf: &PreparedSurface,
    max_modes: usize,
    gpu_spectral: bool,
) -> Result<CudaPrepItem> {
    let n = surf.n_vertices;
    if n < 4 {
        bail!("mesh too small for spectral basis: {n} vertices");
    }
    let k = max_modes.min(n - 2);
    if k < 2 {
        bail!("mesh too small for spectral basis: {n} vertices");
    }
    if gpu_spectral && n > 140 {
        let mut f = AsurfLdlFactor {
            n: 0,
            nnz_l: 0,
            sigma_pos: 0.0,
            n_comp: 0,
            perm: std::ptr::null_mut(),
            inv_perm: std::ptr::null_mut(),
            lp: std::ptr::null_mut(),
            li: std::ptr::null_mut(),
            lx: std::ptr::null_mut(),
            d_inv: std::ptr::null_mut(),
            inv_sqrt_m: std::ptr::null_mut(),
            comp_id: std::ptr::null_mut(),
            comp_norm: std::ptr::null_mut(),
        };
        let rc = unsafe {
            alphasurf_ldl_factor(
                n as i32,
                surf.laplacian_lower.col_ptr.as_ptr(),
                surf.laplacian_lower.row_idx.as_ptr(),
                surf.laplacian_lower.values.as_ptr(),
                surf.mass.as_ptr(),
                &mut f,
            )
        };
        if rc == 0 && (f.n_comp as usize) < k {
            let nnz = f.nnz_l as usize;
            let nc = f.n_comp as usize;
            let item = unsafe {
                CudaPrepItem::GpuLdl {
                    k,
                    lp: std::slice::from_raw_parts(f.lp, n + 1).to_vec(),
                    li: std::slice::from_raw_parts(f.li, nnz).to_vec(),
                    lx: std::slice::from_raw_parts(f.lx, nnz).to_vec(),
                    d_inv: std::slice::from_raw_parts(f.d_inv, n).to_vec(),
                    perm: std::slice::from_raw_parts(f.perm, n).to_vec(),
                    inv_sqrt_m: std::slice::from_raw_parts(f.inv_sqrt_m, n).to_vec(),
                    comp_id: std::slice::from_raw_parts(f.comp_id, n).to_vec(),
                    comp_norm: std::slice::from_raw_parts(f.comp_norm, nc).to_vec(),
                    sigma_pos: f.sigma_pos,
                }
            };
            unsafe { alphasurf_ldl_free(&mut f) };
            return Ok(item);
        }
        unsafe { alphasurf_ldl_free(&mut f) };
    }
    let basis = compute_spectral_basis_cpu(surf, max_modes)?;
    Ok(CudaPrepItem::HostBasis {
        k: basis.k,
        evals: basis.eigenvalues,
        evecs: basis.eigenvectors,
    })
}

impl CudaEngine {
    pub fn encode_batch(
        &mut self,
        surfaces: &[&PreparedSurface],
        need_vertex: bool,
        gpu_spectral: bool,
    ) -> Result<(Vec<Option<Vec<f32>>>, Vec<Vec<f32>>)> {
        let max_modes = self.max_modes;
        let prep_items: Result<Vec<CudaPrepItem>> = surfaces
            .par_iter()
            .map(|surf| prepare_cuda_spectral(surf, max_modes, gpu_spectral))
            .collect();
        let prep_items = prep_items?;
        self.encode_prepared_batch(surfaces, &prep_items, need_vertex)
    }

    pub fn encode_prepared_batch(
        &mut self,
        surfaces: &[&PreparedSurface],
        prep_items: &[CudaPrepItem],
        need_vertex: bool,
    ) -> Result<(Vec<Option<Vec<f32>>>, Vec<Vec<f32>>)> {
        let b = surfaces.len();
        if b == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let max_modes = self.max_modes;

        // Pack batch arrays
        let mut struct_v_off = Vec::with_capacity(b + 1);
        let mut struct_k = Vec::with_capacity(b);
        let mut struct_use_gpu_sp = Vec::with_capacity(b);
        let mut struct_lp_off = Vec::with_capacity(b + 1);
        let mut struct_li_off = Vec::with_capacity(b + 1);
        let mut struct_comp_off = Vec::with_capacity(b + 1);
        let mut struct_sigma_pos = Vec::with_capacity(b);

        struct_v_off.push(0i32);
        struct_lp_off.push(0i32);
        struct_li_off.push(0i32);
        struct_comp_off.push(0i32);

        let mut total_v = 0usize;
        let mut total_ge = 0usize;
        for (surf, item) in surfaces.iter().zip(prep_items.iter()) {
            total_v += surf.n_vertices;
            total_ge += surf.grad_nbr.len();
            struct_v_off.push(total_v as i32);
            match item {
                CudaPrepItem::GpuLdl {
                    k,
                    lp,
                    li,
                    comp_norm,
                    sigma_pos,
                    ..
                } => {
                    struct_k.push(*k as i32);
                    struct_use_gpu_sp.push(1);
                    struct_lp_off.push(struct_lp_off.last().unwrap() + lp.len() as i32);
                    struct_li_off.push(struct_li_off.last().unwrap() + li.len() as i32);
                    struct_comp_off.push(struct_comp_off.last().unwrap() + comp_norm.len() as i32);
                    struct_sigma_pos.push(*sigma_pos);
                }
                CudaPrepItem::HostBasis { k, .. } => {
                    struct_k.push(*k as i32);
                    struct_use_gpu_sp.push(0);
                    struct_lp_off.push(*struct_lp_off.last().unwrap());
                    struct_li_off.push(*struct_li_off.last().unwrap());
                    struct_comp_off.push(*struct_comp_off.last().unwrap());
                    struct_sigma_pos.push(1e-8);
                }
            }
        }

        let total_ldl_nnz = *struct_li_off.last().unwrap() as usize;
        let total_comps = *struct_comp_off.last().unwrap() as usize;

        let mut encoder_inputs = Vec::with_capacity(total_v * 14);
        let mut mass_f32 = Vec::with_capacity(total_v);
        let mut grad_ptr = Vec::with_capacity(total_v + 1);
        let mut grad_nbr = Vec::with_capacity(total_ge);
        let mut grad_inv_deg = Vec::with_capacity(total_v);
        grad_ptr.push(0i32);

        let mut ldl_lp = Vec::with_capacity((*struct_lp_off.last().unwrap() as usize).max(1));
        let mut ldl_li = Vec::with_capacity(total_ldl_nnz.max(1));
        let mut ldl_lx = Vec::with_capacity(total_ldl_nnz.max(1));
        let mut ldl_d_inv = vec![1.0f64; total_v];
        let mut ldl_perm = vec![0i32; total_v];
        let mut ldl_inv_sqrt_m = vec![1.0f64; total_v];
        let mut ldl_comp_id = vec![0i32; total_v];
        let mut ldl_comp_norm = Vec::with_capacity(total_comps.max(1));

        let mut host_evals = vec![0.0f32; b * max_modes];
        let mut host_evecs = vec![0.0f32; total_v * max_modes];

        for (si, (surf, item)) in surfaces.iter().zip(prep_items.iter()).enumerate() {
            let v0 = struct_v_off[si] as usize;
            let n = surf.n_vertices;
            encoder_inputs.extend_from_slice(&surf.encoder_inputs);
            for &m in &surf.mass {
                mass_f32.push(m as f32);
            }
            let e_base = *grad_ptr.last().unwrap();
            for &p in &surf.grad_ptr[1..] {
                grad_ptr.push(e_base + p);
            }
            for &nbr in &surf.grad_nbr {
                grad_nbr.push(nbr + v0 as i32);
            }
            grad_inv_deg.extend_from_slice(&surf.grad_inv_deg);

            match item {
                CudaPrepItem::GpuLdl {
                    lp,
                    li,
                    lx,
                    d_inv,
                    perm,
                    inv_sqrt_m,
                    comp_id,
                    comp_norm,
                    ..
                } => {
                    ldl_lp.extend_from_slice(lp);
                    ldl_li.extend_from_slice(li);
                    ldl_lx.extend_from_slice(lx);
                    ldl_d_inv[v0..v0 + n].copy_from_slice(d_inv);
                    ldl_perm[v0..v0 + n].copy_from_slice(perm);
                    ldl_inv_sqrt_m[v0..v0 + n].copy_from_slice(inv_sqrt_m);
                    ldl_comp_id[v0..v0 + n].copy_from_slice(comp_id);
                    ldl_comp_norm.extend_from_slice(comp_norm);
                }
                CudaPrepItem::HostBasis { k, evals, evecs } => {
                    host_evals[si * max_modes..si * max_modes + *k].copy_from_slice(evals);
                    for i in 0..n {
                        host_evecs[(v0 + i) * max_modes..(v0 + i) * max_modes + *k]
                            .copy_from_slice(&evecs[i * *k..(i + 1) * *k]);
                    }
                }
            }
        }

        if ldl_lp.is_empty() {
            ldl_lp.push(0);
        }
        if ldl_li.is_empty() {
            ldl_li.push(0);
            ldl_lx.push(0.0);
        }
        if ldl_comp_norm.is_empty() {
            ldl_comp_norm.push(1.0);
        }

        let mut out_vertex = if need_vertex {
            vec![0.0f32; total_v * self.output_dim]
        } else {
            Vec::new()
        };
        let mut out_pooled = vec![0.0f32; b * 4 * self.output_dim];

        let desc = AsurfCudaBatchDesc {
            batch_size: b as i32,
            total_vertices: total_v as i32,
            total_grad_edges: total_ge as i32,
            total_ldl_nnz: total_ldl_nnz as i32,
            total_comps: total_comps as i32,
            struct_v_off: struct_v_off.as_ptr(),
            struct_k: struct_k.as_ptr(),
            struct_use_gpu_sp: struct_use_gpu_sp.as_ptr(),
            struct_lp_off: struct_lp_off.as_ptr(),
            struct_li_off: struct_li_off.as_ptr(),
            struct_comp_off: struct_comp_off.as_ptr(),
            struct_sigma_pos: struct_sigma_pos.as_ptr(),
            encoder_inputs: encoder_inputs.as_ptr(),
            mass_f32: mass_f32.as_ptr(),
            grad_ptr: grad_ptr.as_ptr(),
            grad_nbr: grad_nbr.as_ptr(),
            grad_inv_deg: grad_inv_deg.as_ptr(),
            ldl_lp: ldl_lp.as_ptr(),
            ldl_li: ldl_li.as_ptr(),
            ldl_lx: ldl_lx.as_ptr(),
            ldl_d_inv: ldl_d_inv.as_ptr(),
            ldl_perm: ldl_perm.as_ptr(),
            ldl_inv_sqrt_m: ldl_inv_sqrt_m.as_ptr(),
            ldl_comp_id: ldl_comp_id.as_ptr(),
            ldl_comp_norm: ldl_comp_norm.as_ptr(),
            host_evals: host_evals.as_ptr(),
            host_evecs: host_evecs.as_ptr(),
            out_vertex_emb: if need_vertex {
                out_vertex.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            },
            out_pooled_emb: out_pooled.as_mut_ptr(),
        };

        let mut err_buf = [0i8; 512];
        let rc = unsafe { (self.fn_run_batch)(self.handle, &desc, err_buf.as_mut_ptr(), err_buf.len()) };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()).to_string_lossy().into_owned() };
            bail!("CUDA batch execution failed (code {rc}): {msg}");
        }

        let mut verts_out = Vec::with_capacity(b);
        let mut pooled_out = Vec::with_capacity(b);
        for si in 0..b {
            let v0 = struct_v_off[si] as usize;
            let v1 = struct_v_off[si + 1] as usize;
            if need_vertex {
                verts_out.push(Some(
                    out_vertex[v0 * self.output_dim..v1 * self.output_dim].to_vec(),
                ));
            } else {
                verts_out.push(None);
            }
            let pdim = 4 * self.output_dim;
            pooled_out.push(out_pooled[si * pdim..(si + 1) * pdim].to_vec());
        }

        Ok((verts_out, pooled_out))
    }
}
