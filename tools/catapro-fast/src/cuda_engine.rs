use crate::weights::T5Weights;
use anyhow::{anyhow, bail, Result};
use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;

pub const PREC_FP16: i32 = 0;
pub const PREC_BF16: i32 = 1;
pub const PREC_TF32: i32 = 2;
pub const PREC_FP32: i32 = 3;

pub fn prec_name(p: i32) -> &'static str {
    match p {
        PREC_FP16 => "fp16",
        PREC_BF16 => "bf16",
        PREC_TF32 => "tf32",
        PREC_FP32 => "fp32",
        _ => "unknown",
    }
}

#[repr(C)]
struct CataproT5WeightsDesc {
    vocab_size: c_int,
    d_model: c_int,
    d_kv: c_int,
    num_heads: c_int,
    d_ff: c_int,
    num_layers: c_int,
    num_buckets: c_int,
    max_distance: c_int,
    ffn_type: c_int,
    weight_dtype: c_int,
    rms_eps: f32,
    embed_tokens: *const c_void,
    rel_attn_bias: *const f32,
    final_ln: *const f32,
    attn_ln: *const *const f32,
    qkv: *const *const c_void,
    o_proj: *const *const c_void,
    ffn_ln: *const *const f32,
    wi: *const *const c_void,
    wo: *const *const c_void,
}

type FnProbe = unsafe extern "C" fn(c_int, *mut c_char, usize, *mut c_int) -> c_int;
type FnCreate = unsafe extern "C" fn(c_int, c_int, c_int, *const CataproT5WeightsDesc, *mut c_char, usize) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnDeviceName = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnGetInt = unsafe extern "C" fn(*const c_void) -> c_int;
type FnVram = unsafe extern "C" fn(*const c_void) -> usize;
type FnEncodeVarlen = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    *const i32,
    *const i32,
    *mut f32,
    *mut f32,
) -> c_int;

fn cuda_lib_candidates() -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("CATAPRO_CUDA_LIB") {
        candidates.push(PathBuf::from(p));
    }
    let lib_names = ["libcatapro_cuda.so", "libcatapro_cuda_cu12.so"];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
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
    if let Ok(home) = std::env::var("HOME") {
        let share = PathBuf::from(home).join(".local/share/fastbio/catapro-fast/lib");
        for name in lib_names {
            candidates.push(share.join(name));
        }
    }
    if let Some(built) = option_env!("CATAPRO_CUDA_SO_PATH") {
        let bp = PathBuf::from(built);
        candidates.push(bp.clone());
        if let Some(dir) = bp.parent() {
            candidates.push(dir.join("libcatapro_cuda_cu12.so"));
        }
    }
    for name in lib_names {
        candidates.push(PathBuf::from(name));
    }
    // Deduplicate preserving order
    let mut seen = std::collections::HashSet::new();
    candidates.retain(|p| seen.insert(p.clone()));
    candidates
}

pub fn probe_cuda(device_id: i32) -> Option<(i32, String, i32)> {
    // Loop across all candidate CUDA 13 / CUDA 12 libraries so a CUDA-12-driver node
    // that happens to have libcudart.so.13 on disk seamlessly falls through to libcatapro_cuda_cu12.so.
    for path in cuda_lib_candidates() {
        let Ok(lib) = (unsafe { Library::new(&path) }) else {
            continue;
        };
        unsafe {
            let Ok(fn_probe) = lib.get::<FnProbe>(b"catapro_cuda_probe\0") else {
                continue;
            };
            let mut name_buf = [0u8; 256];
            let mut sm = 0i32;
            let count = fn_probe(device_id, name_buf.as_mut_ptr() as *mut c_char, name_buf.len(), &mut sm);
            if count > 0 {
                let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                return Some((count, name, sm));
            }
        }
    }
    None
}

pub struct CudaT5Engine {
    _lib: Library,
    handle: *mut c_void,
    fn_destroy: FnDestroy,
    fn_encode: FnEncodeVarlen,
    pub device_id: i32,
    pub device_name: String,
    pub precision: i32,
    pub d_model: usize,
    pub max_tokens: usize,
    pub max_seqs: usize,
    pub vram_bytes: usize,
}

unsafe impl Send for CudaT5Engine {}

impl CudaT5Engine {
    pub fn new(weights: &T5Weights, device_id: i32, precision: i32, max_tokens: usize) -> Result<Self> {
        let nl = weights.cfg.num_layers;
        let mut attn_ln_ptrs = Vec::with_capacity(nl);
        let mut qkv_ptrs = Vec::with_capacity(nl);
        let mut o_ptrs = Vec::with_capacity(nl);
        let mut ffn_ln_ptrs = Vec::with_capacity(nl);
        let mut wi_ptrs = Vec::with_capacity(nl);
        let mut wo_ptrs = Vec::with_capacity(nl);

        for l in &weights.layers {
            attn_ln_ptrs.push(weights.ptr_at(l.attn_ln) as *const f32);
            qkv_ptrs.push(weights.ptr_at(l.qkv) as *const c_void);
            o_ptrs.push(weights.ptr_at(l.o_proj) as *const c_void);
            ffn_ln_ptrs.push(weights.ptr_at(l.ffn_ln) as *const f32);
            wi_ptrs.push(weights.ptr_at(l.wi) as *const c_void);
            wo_ptrs.push(weights.ptr_at(l.wo) as *const c_void);
        }

        let desc = CataproT5WeightsDesc {
            vocab_size: weights.cfg.vocab_size as c_int,
            d_model: weights.cfg.d_model as c_int,
            d_kv: weights.cfg.d_kv as c_int,
            num_heads: weights.cfg.num_heads as c_int,
            d_ff: weights.cfg.d_ff as c_int,
            num_layers: nl as c_int,
            num_buckets: weights.cfg.num_buckets as c_int,
            max_distance: weights.cfg.max_distance as c_int,
            ffn_type: weights.cfg.ffn_type as c_int,
            weight_dtype: weights.cfg.weight_dtype as c_int,
            rms_eps: weights.cfg.rms_eps,
            embed_tokens: weights.ptr_at(weights.embed_off) as *const c_void,
            rel_attn_bias: weights.ptr_at(weights.rel_bias_off) as *const f32,
            final_ln: weights.ptr_at(weights.final_ln_off) as *const f32,
            attn_ln: attn_ln_ptrs.as_ptr(),
            qkv: qkv_ptrs.as_ptr(),
            o_proj: o_ptrs.as_ptr(),
            ffn_ln: ffn_ln_ptrs.as_ptr(),
            wi: wi_ptrs.as_ptr(),
            wo: wo_ptrs.as_ptr(),
        };

        let mut last_err = String::from("no CUDA shared libraries found");
        for path in cuda_lib_candidates() {
            let lib = match unsafe { Library::new(&path) } {
                Ok(l) => l,
                Err(e) => {
                    last_err = format!("{}: {e}", path.display());
                    continue;
                }
            };
            unsafe {
                let Ok(fn_create) = lib.get::<FnCreate>(b"catapro_t5_cuda_create\0") else {
                    continue;
                };
                let Ok(fn_destroy_sym) = lib.get::<FnDestroy>(b"catapro_t5_cuda_destroy\0") else {
                    continue;
                };
                let Ok(fn_name) = lib.get::<FnDeviceName>(b"catapro_t5_cuda_device_name\0") else {
                    continue;
                };
                let Ok(fn_prec) = lib.get::<FnGetInt>(b"catapro_t5_cuda_resolved_precision\0") else {
                    continue;
                };
                let Ok(fn_mt) = lib.get::<FnGetInt>(b"catapro_t5_cuda_max_tokens\0") else {
                    continue;
                };
                let Ok(fn_ms) = lib.get::<FnGetInt>(b"catapro_t5_cuda_max_seqs\0") else {
                    continue;
                };
                let Ok(fn_vram) = lib.get::<FnVram>(b"catapro_t5_cuda_vram_bytes\0") else {
                    continue;
                };
                let Ok(fn_encode_sym) = lib.get::<FnEncodeVarlen>(b"catapro_t5_cuda_encode_varlen\0") else {
                    continue;
                };
                let fn_destroy = *fn_destroy_sym;
                let fn_encode = *fn_encode_sym;

                let mut err_buf = [0u8; 512];
                let handle = fn_create(
                    device_id,
                    precision,
                    max_tokens as c_int,
                    &desc,
                    err_buf.as_mut_ptr() as *mut c_char,
                    err_buf.len(),
                );
                if handle.is_null() {
                    let msg = CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .into_owned();
                    last_err = format!("{}: {msg}", path.display());
                    continue;
                }
                let device_name = CStr::from_ptr(fn_name(handle)).to_string_lossy().into_owned();
                let resolved_prec = fn_prec(handle);
                let actual_mt = fn_mt(handle) as usize;
                let actual_ms = fn_ms(handle) as usize;
                let vram_bytes = fn_vram(handle);

                return Ok(Self {
                    _lib: lib,
                    handle,
                    fn_destroy,
                    fn_encode,
                    device_id,
                    device_name,
                    precision: resolved_prec,
                    d_model: weights.cfg.d_model,
                    max_tokens: actual_mt,
                    max_seqs: actual_ms,
                    vram_bytes,
                });
            }
        }
        Err(anyhow!("CUDA initialization failed across all candidate libraries (last error: {last_err})"))
    }

    /// Encode arbitrary number of tokenized sequences via length-sorted VarLen micro-batching.
    /// Restores exact original sequence ordering. Returns (mean_embs [N * d_model], opt per-seq Vec<Vec<f32>>).
    #[allow(clippy::type_complexity)]
    pub fn encode_batch(
        &mut self,
        seqs: &[Vec<i32>],
        want_per_tok: bool,
    ) -> Result<(Vec<f32>, Option<Vec<Vec<f32>>>)> {
        let n_total = seqs.len();
        if n_total == 0 {
            return Ok((Vec::new(), if want_per_tok { Some(Vec::new()) } else { None }));
        }
        // Sort indices by sequence length ascending for optimal FlashAttention load balancing
        let mut order: Vec<usize> = (0..n_total).collect();
        order.sort_by_key(|&i| seqs[i].len());

        let mut mean_all = vec![0.0f32; n_total * self.d_model];
        let mut per_tok_all: Option<Vec<Vec<f32>>> = if want_per_tok {
            Some(vec![Vec::new(); n_total])
        } else {
            None
        };

        let mut flat_ids: Vec<i32> = Vec::with_capacity(self.max_tokens);
        let mut cu: Vec<i32> = Vec::with_capacity(self.max_seqs + 1);
        let mut batch_orig_idx: Vec<usize> = Vec::with_capacity(self.max_seqs);
        let mut mean_buf = vec![0.0f32; self.max_seqs * self.d_model];
        let mut per_tok_buf = if want_per_tok {
            vec![0.0f32; self.max_tokens * self.d_model]
        } else {
            Vec::new()
        };

        let mut pos = 0usize;
        while pos < n_total {
            flat_ids.clear();
            cu.clear();
            cu.push(0);
            batch_orig_idx.clear();

            while pos < n_total && batch_orig_idx.len() < self.max_seqs {
                let idx = order[pos];
                let slen = seqs[idx].len();
                if slen > self.max_tokens {
                    bail!(
                        "sequence {} has {} tokens > max_tokens {} (increase CATAPRO_CUDA_MAX_TOKENS)",
                        idx, slen, self.max_tokens
                    );
                }
                if !batch_orig_idx.is_empty() && flat_ids.len() + slen > self.max_tokens {
                    break;
                }
                flat_ids.extend_from_slice(&seqs[idx]);
                cu.push(flat_ids.len() as i32);
                batch_orig_idx.push(idx);
                pos += 1;
            }

            let nb = batch_orig_idx.len();
            let tot = flat_ids.len();
            let rc = unsafe {
                (self.fn_encode)(
                    self.handle,
                    nb as c_int,
                    tot as c_int,
                    flat_ids.as_ptr(),
                    cu.as_ptr(),
                    mean_buf.as_mut_ptr(),
                    if want_per_tok { per_tok_buf.as_mut_ptr() } else { std::ptr::null_mut() },
                )
            };
            if rc != 0 {
                bail!("catapro_t5_cuda_encode_varlen failed with rc={rc}");
            }

            for (bi, &orig_idx) in batch_orig_idx.iter().enumerate() {
                let src = &mean_buf[bi * self.d_model..(bi + 1) * self.d_model];
                mean_all[orig_idx * self.d_model..(orig_idx + 1) * self.d_model].copy_from_slice(src);
                if let Some(ref mut pt_out) = per_tok_all {
                    let s0 = cu[bi] as usize;
                    let s1 = cu[bi + 1] as usize;
                    // Drop final EOS token to match ProtT5 per-residue semantics
                    let real_len = s1.saturating_sub(s0).saturating_sub(1);
                    pt_out[orig_idx] = per_tok_buf[s0 * self.d_model..(s0 + real_len) * self.d_model].to_vec();
                }
            }
        }

        Ok((mean_all, per_tok_all))
    }
}

impl Drop for CudaT5Engine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.fn_destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}
