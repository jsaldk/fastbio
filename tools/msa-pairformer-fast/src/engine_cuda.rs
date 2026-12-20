use crate::weights::MpfWeights;
use anyhow::{anyhow, bail, Result};
use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;

pub const MPF_PREC_BF16: i32 = 0;
pub const MPF_PREC_FP32: i32 = 1;

pub fn prec_name(p: i32) -> &'static str {
    match p {
        MPF_PREC_BF16 => "bf16",
        MPF_PREC_FP32 => "fp32",
        _ => "unknown",
    }
}

pub fn parse_precision(s: &str) -> Result<i32> {
    match s.to_ascii_lowercase().as_str() {
        "bf16" => Ok(MPF_PREC_BF16),
        "fp32" | "f32" => Ok(MPF_PREC_FP32),
        _ => bail!("Unknown precision '{s}' (expected bf16|fp32)"),
    }
}

#[repr(C)]
struct MpfPwaWeights {
    msa_ln_w: *const u16,
    msa_ln_b: *const u16,
    msa_vg_w: *const u16,
    pair_ln_w: *const u16,
    pair_ln_b: *const u16,
    pair_attn_w: *const u16,
    to_out_w: *const u16,
}

#[repr(C)]
struct MpfTransWeights {
    norm_w: *const u16,
    norm_b: *const u16,
    w0: *const u16,
    w2: *const u16,
}

#[repr(C)]
struct MpfOpmWeights {
    norm_w: *const u16,
    norm_b: *const u16,
    left_w: *const u16,
    right_w: *const u16,
    to_pair_w: *const u16,
    to_pair_b: *const u16,
    q_proj_w: *const u16,
    k_proj_w: *const u16,
    q_norm_w: *const u16,
    q_norm_b: *const u16,
    k_norm_w: *const u16,
    k_norm_b: *const u16,
    lambda_q1: *const u16,
    lambda_k1: *const u16,
    lambda_q2: *const u16,
    lambda_k2: *const u16,
    lambda_init_bf16: f32,
}

#[repr(C)]
struct MpfTriMultWeights {
    norm_w: *const u16,
    norm_b: *const u16,
    lr_proj_w: *const u16,
    out_gate_w: *const u16,
    out_norm_w: *const u16,
    out_norm_b: *const u16,
    to_out_w: *const u16,
}

#[repr(C)]
struct MpfLayerWeights {
    pwa: MpfPwaWeights,
    msa_trans: MpfTransWeights,
    opm: MpfOpmWeights,
    tri_out: MpfTriMultWeights,
    tri_in: MpfTriMultWeights,
    pair_trans: MpfTransWeights,
}

#[repr(C)]
struct MpfContactWeights {
    norm_w: *const f32,
    norm_b: *const f32,
    weight: *const f32,
    bias: f32,
}

#[repr(C)]
struct MpfWeightsDesc {
    depth: c_int,
    dim_msa: c_int,
    dim_pair: c_int,
    dim_logits: c_int,
    dim_msa_in: c_int,
    dim_opm: c_int,
    dim_qk: c_int,
    heads: c_int,
    head_dim: c_int,
    contact_layer: c_int,
    confind_layer: c_int,
    rpe_w: *const u16,
    token_bond_w: *const u16,
    msa_init_w: *const u16,
    layers: *const MpfLayerWeights,
    final_pwa: MpfPwaWeights,
    final_trans: MpfTransWeights,
    lm_init_ln_w: *const u16,
    lm_init_ln_b: *const u16,
    lm_dense_w: *const u16,
    lm_dense_b: *const u16,
    lm_pre_ln_w: *const u16,
    lm_pre_ln_b: *const u16,
    lm_w: *const u16,
    lm_b: *const u16,
    cb_head: MpfContactWeights,
    confind_head: MpfContactWeights,
}

type FnProbe = unsafe extern "C" fn(c_int, *mut c_char, usize, *mut c_int, *mut usize, *mut usize) -> c_int;
type FnCreate = unsafe extern "C" fn(c_int, c_int, c_int, c_int, c_int, *const MpfWeightsDesc, *mut c_char, usize) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnDeviceName = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnGetInt = unsafe extern "C" fn(*const c_void) -> c_int;
type FnGetSize = unsafe extern "C" fn(*const c_void) -> usize;
type FnEstSlab = unsafe extern "C" fn(c_int, c_int, c_int, c_int) -> usize;
type FnUploadTokens = unsafe extern "C" fn(*mut c_void, *const i32, c_int, c_int) -> c_int;
type FnForwardBatchEx = unsafe extern "C" fn(*mut c_void, c_int, *const i32, c_int, *mut f32, *mut f32, *mut f32, *mut f32) -> c_int;
type FnScoreBatch = unsafe extern "C" fn(*mut c_void, c_int, *const i32, *mut f32) -> c_int;

fn cuda_lib_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(p) = std::env::var("MPF_CUDA_LIB") {
        candidates.push(PathBuf::from(p));
    }
    let names = ["libmpf_cuda_cu13.so", "libmpf_cuda_cu12.so", "libmpf_cuda.so"];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in names {
                candidates.push(dir.join(n));
            }
            if let Some(parent) = dir.parent() {
                for n in names {
                    candidates.push(parent.join(n));
                }
            }
        }
    }
    if let Some(p) = option_env!("MPF_CUDA_CU13_PATH") {
        candidates.push(PathBuf::from(p));
    }
    if let Some(p) = option_env!("MPF_CUDA_CU12_PATH") {
        candidates.push(PathBuf::from(p));
    }
    for n in names {
        candidates.push(PathBuf::from(n));
    }
    let mut seen = std::collections::HashSet::new();
    candidates.retain(|p| seen.insert(p.clone()));
    candidates
}

pub fn probe_cuda(device_id: i32) -> Option<(i32, String, i32, usize, usize, PathBuf)> {
    for path in cuda_lib_candidates() {
        let Ok(lib) = (unsafe { Library::new(&path) }) else {
            continue;
        };
        unsafe {
            let Ok(fn_probe) = lib.get::<FnProbe>(b"mpf_cuda_probe\0") else {
                continue;
            };
            let mut name_buf = [0u8; 256];
            let mut sm = 0i32;
            let mut free_mem = 0usize;
            let mut total_mem = 0usize;
            let count = fn_probe(
                device_id,
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len(),
                &mut sm,
                &mut free_mem,
                &mut total_mem,
            );
            if count > 0 {
                let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                return Some((count, name, sm, free_mem, total_mem, path));
            }
        }
    }
    None
}

pub fn pick_auto_batch(
    precision: i32,
    num_seqs: usize,
    seq_len: usize,
    n_positions: usize,
    budget_bytes: usize,
) -> usize {
    let w_bytes = if precision == MPF_PREC_BF16 {
        224usize * 1024 * 1024
    } else {
        448usize * 1024 * 1024
    };
    let cublas_overhead = if budget_bytes > 2usize * 1024 * 1024 * 1024 {
        256usize * 1024 * 1024
    } else {
        64usize * 1024 * 1024
    };
    let avail = budget_bytes.saturating_sub(w_bytes + cublas_overhead);

    let est_fn = cuda_lib_candidates().into_iter().find_map(|p| unsafe {
        let lib = Library::new(&p).ok()?;
        let sym = *lib.get::<FnEstSlab>(b"mpf_cuda_estimate_slab_bytes\0").ok()?;
        Some((lib, sym))
    });

    if let Some((_lib, est)) = est_fn {
        let mut best = 1usize;
        for &cand in &[1usize, 2, 4, 8, 16, 32] {
            if cand > n_positions.max(1) {
                break;
            }
            let need = unsafe { est(precision, cand as c_int, num_seqs as c_int, seq_len as c_int) };
            if need <= avail {
                best = cand;
            } else {
                break;
            }
        }
        return best;
    }
    1
}

pub struct CudaMpfEngine {
    _lib: Library,
    handle: *mut c_void,
    fn_destroy: FnDestroy,
    fn_upload: FnUploadTokens,
    fn_forward_ex: FnForwardBatchEx,
    fn_score: FnScoreBatch,
    pub lib_path: PathBuf,
    pub device_name: String,
    pub precision: i32,
    pub max_batch: usize,
    pub vram_weights_bytes: usize,
    pub vram_slab_bytes: usize,
}

unsafe impl Send for CudaMpfEngine {}

impl CudaMpfEngine {
    pub fn new(
        weights: &MpfWeights,
        device_id: i32,
        precision: i32,
        max_batch: usize,
        num_seqs: usize,
        seq_len: usize,
    ) -> Result<Self> {
        let pwa_desc = |p: &crate::weights::PwaRefs| MpfPwaWeights {
            msa_ln_w: weights.ptr_u16(p.msa_ln_w),
            msa_ln_b: weights.ptr_u16(p.msa_ln_b),
            msa_vg_w: weights.ptr_u16(p.msa_vg_w),
            pair_ln_w: weights.ptr_u16(p.pair_ln_w),
            pair_ln_b: weights.ptr_u16(p.pair_ln_b),
            pair_attn_w: weights.ptr_u16(p.pair_attn_w),
            to_out_w: weights.ptr_u16(p.to_out_w),
        };
        let trans_desc = |t: &crate::weights::TransRefs| MpfTransWeights {
            norm_w: weights.ptr_u16(t.norm_w),
            norm_b: weights.ptr_u16(t.norm_b),
            w0: weights.ptr_u16(t.w0),
            w2: weights.ptr_u16(t.w2),
        };
        let tri_desc = |t: &crate::weights::TriMultRefs| MpfTriMultWeights {
            norm_w: weights.ptr_u16(t.norm_w),
            norm_b: weights.ptr_u16(t.norm_b),
            lr_proj_w: weights.ptr_u16(t.lr_proj_w),
            out_gate_w: weights.ptr_u16(t.out_gate_w),
            out_norm_w: weights.ptr_u16(t.out_norm_w),
            out_norm_b: weights.ptr_u16(t.out_norm_b),
            to_out_w: weights.ptr_u16(t.to_out_w),
        };

        let layers: Vec<MpfLayerWeights> = weights
            .layers
            .iter()
            .map(|l| MpfLayerWeights {
                pwa: pwa_desc(&l.pwa),
                msa_trans: trans_desc(&l.msa_trans),
                opm: MpfOpmWeights {
                    norm_w: weights.ptr_u16(l.opm.norm_w),
                    norm_b: weights.ptr_u16(l.opm.norm_b),
                    left_w: weights.ptr_u16(l.opm.left_w),
                    right_w: weights.ptr_u16(l.opm.right_w),
                    to_pair_w: weights.ptr_u16(l.opm.to_pair_w),
                    to_pair_b: weights.ptr_u16(l.opm.to_pair_b),
                    q_proj_w: weights.ptr_u16(l.opm.q_proj_w),
                    k_proj_w: weights.ptr_u16(l.opm.k_proj_w),
                    q_norm_w: weights.ptr_u16(l.opm.q_norm_w),
                    q_norm_b: weights.ptr_u16(l.opm.q_norm_b),
                    k_norm_w: weights.ptr_u16(l.opm.k_norm_w),
                    k_norm_b: weights.ptr_u16(l.opm.k_norm_b),
                    lambda_q1: weights.ptr_u16(l.opm.lambda_q1),
                    lambda_k1: weights.ptr_u16(l.opm.lambda_k1),
                    lambda_q2: weights.ptr_u16(l.opm.lambda_q2),
                    lambda_k2: weights.ptr_u16(l.opm.lambda_k2),
                    lambda_init_bf16: l.opm.lambda_init_bf16,
                },
                tri_out: tri_desc(&l.tri_out),
                tri_in: tri_desc(&l.tri_in),
                pair_trans: trans_desc(&l.pair_trans),
            })
            .collect();

        let desc = MpfWeightsDesc {
            depth: weights.meta.depth as c_int,
            dim_msa: weights.meta.dim_msa as c_int,
            dim_pair: weights.meta.dim_pair as c_int,
            dim_logits: weights.meta.dim_logits as c_int,
            dim_msa_in: weights.meta.dim_msa_in as c_int,
            dim_opm: weights.meta.dim_opm as c_int,
            dim_qk: weights.meta.dim_qk as c_int,
            heads: weights.meta.heads as c_int,
            head_dim: weights.meta.head_dim as c_int,
            contact_layer: weights.meta.contact_layer as c_int,
            confind_layer: weights.meta.confind_layer as c_int,
            rpe_w: weights.ptr_u16(weights.rpe_w),
            token_bond_w: weights.ptr_u16(weights.token_bond_w),
            msa_init_w: weights.ptr_u16(weights.msa_init_w),
            layers: layers.as_ptr(),
            final_pwa: pwa_desc(&weights.final_pwa),
            final_trans: trans_desc(&weights.final_trans),
            lm_init_ln_w: weights.ptr_u16(weights.lm_init_ln_w),
            lm_init_ln_b: weights.ptr_u16(weights.lm_init_ln_b),
            lm_dense_w: weights.ptr_u16(weights.lm_dense_w),
            lm_dense_b: weights.ptr_u16(weights.lm_dense_b),
            lm_pre_ln_w: weights.ptr_u16(weights.lm_pre_ln_w),
            lm_pre_ln_b: weights.ptr_u16(weights.lm_pre_ln_b),
            lm_w: weights.ptr_u16(weights.lm_w),
            lm_b: weights.ptr_u16(weights.lm_b),
            cb_head: MpfContactWeights {
                norm_w: weights.ptr_f32(weights.cb_head.norm_w),
                norm_b: weights.ptr_f32(weights.cb_head.norm_b),
                weight: weights.ptr_f32(weights.cb_head.weight),
                bias: weights.scalar_f32(weights.cb_head.bias),
            },
            confind_head: MpfContactWeights {
                norm_w: weights.ptr_f32(weights.confind_head.norm_w),
                norm_b: weights.ptr_f32(weights.confind_head.norm_b),
                weight: weights.ptr_f32(weights.confind_head.weight),
                bias: weights.scalar_f32(weights.confind_head.bias),
            },
        };

        let mut errs = Vec::new();
        for path in cuda_lib_candidates() {
            let lib = match unsafe { Library::new(&path) } {
                Ok(l) => l,
                Err(e) => {
                    errs.push(format!("{}: {e}", path.display()));
                    continue;
                }
            };
            unsafe {
                let Ok(fn_create) = lib.get::<FnCreate>(b"mpf_cuda_create\0") else { continue };
                let Ok(fn_destroy_sym) = lib.get::<FnDestroy>(b"mpf_cuda_destroy\0") else { continue };
                let Ok(fn_name) = lib.get::<FnDeviceName>(b"mpf_cuda_device_name\0") else { continue };
                let Ok(fn_prec) = lib.get::<FnGetInt>(b"mpf_cuda_resolved_precision\0") else { continue };
                let Ok(fn_mb) = lib.get::<FnGetInt>(b"mpf_cuda_max_batch\0") else { continue };
                let Ok(fn_wb) = lib.get::<FnGetSize>(b"mpf_cuda_vram_weights_bytes\0") else { continue };
                let Ok(fn_sb) = lib.get::<FnGetSize>(b"mpf_cuda_vram_slab_bytes\0") else { continue };
                let Ok(fn_up) = lib.get::<FnUploadTokens>(b"mpf_cuda_upload_tokens\0") else { continue };
                let Ok(fn_fw) = lib.get::<FnForwardBatchEx>(b"mpf_cuda_forward_batch_ex\0") else { continue };
                let Ok(fn_sc) = lib.get::<FnScoreBatch>(b"mpf_cuda_score_batch\0") else { continue };

                let fn_destroy = *fn_destroy_sym;
                let fn_upload = *fn_up;
                let fn_forward_ex = *fn_fw;
                let fn_score = *fn_sc;
                let mut err_buf = [0u8; 512];
                let handle = fn_create(
                    device_id as c_int,
                    precision as c_int,
                    max_batch as c_int,
                    num_seqs as c_int,
                    seq_len as c_int,
                    &desc,
                    err_buf.as_mut_ptr() as *mut c_char,
                    err_buf.len(),
                );
                if handle.is_null() {
                    let msg = CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .into_owned();
                    errs.push(format!("{}: {msg}", path.display()));
                    continue;
                }
                let dev_name = CStr::from_ptr(fn_name(handle)).to_string_lossy().into_owned();
                let res_prec = fn_prec(handle);
                let res_mb = fn_mb(handle) as usize;
                let wb = fn_wb(handle);
                let sb = fn_sb(handle);
                return Ok(Self {
                    _lib: lib,
                    handle,
                    fn_destroy,
                    fn_upload,
                    fn_forward_ex,
                    fn_score,
                    lib_path: path,
                    device_name: dev_name,
                    precision: res_prec,
                    max_batch: res_mb,
                    vram_weights_bytes: wb,
                    vram_slab_bytes: sb,
                });
            }
        }
        Err(anyhow!("failed to initialize CUDA backend:\n{}", errs.join("\n")))
    }

    pub fn upload_tokens(&mut self, tokens: &[i32], num_seqs: usize, seq_len: usize) -> Result<()> {
        let rc = unsafe { (self.fn_upload)(self.handle, tokens.as_ptr(), num_seqs as c_int, seq_len as c_int) };
        if rc != 0 {
            bail!("mpf_cuda_upload_tokens failed with rc={rc}");
        }
        Ok(())
    }

    pub fn forward_batch(
        &mut self,
        mask_positions: &[i32],
        want_contacts: bool,
        logits_out: Option<&mut [f32]>,
        cb_out: Option<&mut [f32]>,
        confind_out: Option<&mut [f32]>,
        query_emb_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let b = mask_positions.len();
        let l_ptr = logits_out.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let cb_ptr = cb_out.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let cf_ptr = confind_out.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let qe_ptr = query_emb_out.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let rc = unsafe {
            (self.fn_forward_ex)(
                self.handle,
                b as c_int,
                mask_positions.as_ptr(),
                if want_contacts { 1 } else { 0 },
                l_ptr,
                cb_ptr,
                cf_ptr,
                qe_ptr,
            )
        };
        if rc != 0 {
            bail!("mpf_cuda_forward_batch_ex failed with rc={rc}");
        }
        Ok(())
    }

    pub fn score_batch(&mut self, mask_positions: &[i32], masked_logits_out: &mut [f32]) -> Result<()> {
        let b = mask_positions.len();
        let rc = unsafe {
            (self.fn_score)(self.handle, b as c_int, mask_positions.as_ptr(), masked_logits_out.as_mut_ptr())
        };
        if rc != 0 {
            bail!("mpf_cuda_score_batch failed with rc={rc}");
        }
        Ok(())
    }
}

impl Drop for CudaMpfEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.fn_destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}
