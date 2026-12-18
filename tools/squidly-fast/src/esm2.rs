use crate::weights::Esm2Weights;
use anyhow::{anyhow, bail, Result};
use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;

pub const ESM2_PREC_FP16: i32 = 0;
pub const ESM2_PREC_BF16: i32 = 1;
pub const ESM2_PREC_TF32: i32 = 2;
pub const ESM2_PREC_FP32: i32 = 3;

pub fn prec_name(p: i32) -> &'static str {
    match p {
        ESM2_PREC_FP16 => "fp16",
        ESM2_PREC_BF16 => "bf16",
        ESM2_PREC_TF32 => "tf32",
        ESM2_PREC_FP32 => "fp32",
        _ => "unknown",
    }
}

pub fn parse_precision(s: &str) -> Result<i32> {
    match s.to_ascii_lowercase().as_str() {
        "fp16" | "f16" => Ok(ESM2_PREC_FP16),
        "bf16" => Ok(ESM2_PREC_BF16),
        "tf32" => Ok(ESM2_PREC_TF32),
        "fp32" | "f32" => Ok(ESM2_PREC_FP32),
        _ => bail!("Unknown precision '{s}' (expected fp16|bf16|tf32|fp32)"),
    }
}

/// Exact ESM-1b / ESM2 alphabet mapping:
/// ['<cls>', '<pad>', '<eos>', '<unk>', 'L', 'A', 'G', 'V', 'S', 'E', 'R', 'T', 'I', 'D', 'P',
///  'K', 'Q', 'N', 'F', 'Y', 'M', 'H', 'W', 'C', 'X', 'B', 'U', 'Z', 'O', '.', '-', '<null_1>', '<mask>']
#[inline]
pub fn esm2_aa_to_id(b: u8) -> i32 {
    match b.to_ascii_uppercase() {
        b'L' => 4,
        b'A' => 5,
        b'G' => 6,
        b'V' => 7,
        b'S' => 8,
        b'E' => 9,
        b'R' => 10,
        b'T' => 11,
        b'I' => 12,
        b'D' => 13,
        b'P' => 14,
        b'K' => 15,
        b'Q' => 16,
        b'N' => 17,
        b'F' => 18,
        b'Y' => 19,
        b'M' => 20,
        b'H' => 21,
        b'W' => 22,
        b'C' => 23,
        b'X' => 24,
        b'B' => 25,
        b'U' => 26,
        b'Z' => 27,
        b'O' => 28,
        b'.' => 29,
        b'-' => 30,
        _ => 3, // <unk>
    }
}

pub fn tokenize_esm2(seq: &str) -> Vec<i32> {
    let mut toks = Vec::with_capacity(seq.len() + 2);
    toks.push(0); // <cls>
    for &b in seq.as_bytes() {
        if !b.is_ascii_whitespace() {
            toks.push(esm2_aa_to_id(b));
        }
    }
    toks.push(2); // <eos>
    toks
}

extern "C" {
    pub fn squidly_cpu_init() -> c_int;
    pub fn squidly_cpu_sgemm_nt(
        m: c_int,
        n: c_int,
        k: c_int,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        c: *mut f32,
        ldc: c_int,
    );
    pub fn squidly_cpu_sgemm_nt_accum(
        m: c_int,
        n: c_int,
        k: c_int,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );
    pub fn squidly_cpu_matvec_add(
        r: c_int,
        k: c_int,
        w: *const f32,
        h: *const f32,
        xg: *const f32,
        bias: *const f32,
        out: *mut f32,
    );
    pub fn squidly_cpu_f16_to_f32(src: *const u16, dst: *mut f32, n: usize);
    pub fn squidly_cpu_gelu_erf_inplace(x: *mut f32, n: usize);
}

#[repr(C)]
struct Esm2WeightsDesc {
    vocab_size: c_int,
    d_model: c_int,
    num_heads: c_int,
    head_dim: c_int,
    d_ff: c_int,
    num_layers: c_int,
    weight_dtype: c_int,
    token_dropout: c_int,
    ln_eps: f32,
    embed_tokens: *const f32,
    final_ln_w: *const f32,
    final_ln_b: *const f32,
    attn_ln_w: *const *const f32,
    attn_ln_b: *const *const f32,
    qkv_w: *const *const c_void,
    qkv_b: *const *const f32,
    o_w: *const *const c_void,
    o_b: *const *const f32,
    ffn_ln_w: *const *const f32,
    ffn_ln_b: *const *const f32,
    fc1_w: *const *const c_void,
    fc1_b: *const *const f32,
    fc2_w: *const *const c_void,
    fc2_b: *const *const f32,
}

type FnProbe = unsafe extern "C" fn(c_int, *mut c_char, usize, *mut c_int) -> c_int;
type FnCreate = unsafe extern "C" fn(c_int, c_int, c_int, *const Esm2WeightsDesc, *mut c_char, usize) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnDeviceName = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnGetInt = unsafe extern "C" fn(*const c_void) -> c_int;
type FnVram = unsafe extern "C" fn(*const c_void) -> usize;
type FnEncodeVarlen = unsafe extern "C" fn(*mut c_void, c_int, c_int, *const i32, *const i32, *mut f32) -> c_int;

fn cuda_lib_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(p) = std::env::var("SQUIDLY_CUDA_LIB") {
        candidates.push(PathBuf::from(p));
    }
    let names = ["libsquidly_cuda_cu13.so", "libsquidly_cuda_cu12.so", "libsquidly_cuda.so"];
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
    if let Some(p) = option_env!("SQUIDLY_CUDA_CU13_PATH") {
        candidates.push(PathBuf::from(p));
    }
    if let Some(p) = option_env!("SQUIDLY_CUDA_CU12_PATH") {
        candidates.push(PathBuf::from(p));
    }
    for n in names {
        candidates.push(PathBuf::from(n));
    }
    let mut seen = std::collections::HashSet::new();
    candidates.retain(|p| seen.insert(p.clone()));
    candidates
}

pub fn probe_cuda(device_id: i32) -> Option<(i32, String, i32)> {
    for path in cuda_lib_candidates() {
        let Ok(lib) = (unsafe { Library::new(&path) }) else {
            continue;
        };
        unsafe {
            let Ok(fn_probe) = lib.get::<FnProbe>(b"esm2_cuda_probe\0") else {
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

pub struct CudaEsm2Engine {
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

unsafe impl Send for CudaEsm2Engine {}

impl CudaEsm2Engine {
    pub fn new(weights: &Esm2Weights, device_id: i32, precision: i32, max_tokens: usize) -> Result<Self> {
        let nl = weights.cfg.num_layers;
        let mut attn_ln_w = Vec::with_capacity(nl);
        let mut attn_ln_b = Vec::with_capacity(nl);
        let mut qkv_w = Vec::with_capacity(nl);
        let mut qkv_b = Vec::with_capacity(nl);
        let mut o_w = Vec::with_capacity(nl);
        let mut o_b = Vec::with_capacity(nl);
        let mut ffn_ln_w = Vec::with_capacity(nl);
        let mut ffn_ln_b = Vec::with_capacity(nl);
        let mut fc1_w = Vec::with_capacity(nl);
        let mut fc1_b = Vec::with_capacity(nl);
        let mut fc2_w = Vec::with_capacity(nl);
        let mut fc2_b = Vec::with_capacity(nl);

        for l in &weights.layers {
            attn_ln_w.push(weights.ptr_at(l.attn_ln_w) as *const f32);
            attn_ln_b.push(weights.ptr_at(l.attn_ln_b) as *const f32);
            qkv_w.push(weights.ptr_at(l.qkv_w) as *const c_void);
            qkv_b.push(weights.ptr_at(l.qkv_b) as *const f32);
            o_w.push(weights.ptr_at(l.o_w) as *const c_void);
            o_b.push(weights.ptr_at(l.o_b) as *const f32);
            ffn_ln_w.push(weights.ptr_at(l.ffn_ln_w) as *const f32);
            ffn_ln_b.push(weights.ptr_at(l.ffn_ln_b) as *const f32);
            fc1_w.push(weights.ptr_at(l.fc1_w) as *const c_void);
            fc1_b.push(weights.ptr_at(l.fc1_b) as *const f32);
            fc2_w.push(weights.ptr_at(l.fc2_w) as *const c_void);
            fc2_b.push(weights.ptr_at(l.fc2_b) as *const f32);
        }

        let desc = Esm2WeightsDesc {
            vocab_size: weights.cfg.vocab_size as c_int,
            d_model: weights.cfg.d_model as c_int,
            num_heads: weights.cfg.num_heads as c_int,
            head_dim: weights.cfg.head_dim as c_int,
            d_ff: weights.cfg.d_ff as c_int,
            num_layers: nl as c_int,
            weight_dtype: weights.cfg.weight_dtype as c_int,
            token_dropout: if weights.cfg.token_dropout { 1 } else { 0 },
            ln_eps: weights.cfg.ln_eps,
            embed_tokens: weights.ptr_at(weights.embed_off) as *const f32,
            final_ln_w: weights.ptr_at(weights.final_ln_w_off) as *const f32,
            final_ln_b: weights.ptr_at(weights.final_ln_b_off) as *const f32,
            attn_ln_w: attn_ln_w.as_ptr(),
            attn_ln_b: attn_ln_b.as_ptr(),
            qkv_w: qkv_w.as_ptr(),
            qkv_b: qkv_b.as_ptr(),
            o_w: o_w.as_ptr(),
            o_b: o_b.as_ptr(),
            ffn_ln_w: ffn_ln_w.as_ptr(),
            ffn_ln_b: ffn_ln_b.as_ptr(),
            fc1_w: fc1_w.as_ptr(),
            fc1_b: fc1_b.as_ptr(),
            fc2_w: fc2_w.as_ptr(),
            fc2_b: fc2_b.as_ptr(),
        };

        let mut errs: Vec<String> = Vec::new();
        for path in cuda_lib_candidates() {
            let lib = match unsafe { Library::new(&path) } {
                Ok(l) => l,
                Err(e) => {
                    errs.push(format!("{}: {e}", path.display()));
                    continue;
                }
            };
            unsafe {
                let Ok(fn_create) = lib.get::<FnCreate>(b"esm2_cuda_create\0") else { continue };
                let Ok(fn_destroy_sym) = lib.get::<FnDestroy>(b"esm2_cuda_destroy\0") else { continue };
                let Ok(fn_name) = lib.get::<FnDeviceName>(b"esm2_cuda_device_name\0") else { continue };
                let Ok(fn_prec) = lib.get::<FnGetInt>(b"esm2_cuda_resolved_precision\0") else { continue };
                let Ok(fn_mt) = lib.get::<FnGetInt>(b"esm2_cuda_max_tokens\0") else { continue };
                let Ok(fn_ms) = lib.get::<FnGetInt>(b"esm2_cuda_max_seqs\0") else { continue };
                let Ok(fn_vram) = lib.get::<FnVram>(b"esm2_cuda_vram_bytes\0") else { continue };
                let Ok(fn_encode_sym) = lib.get::<FnEncodeVarlen>(b"esm2_cuda_encode_varlen\0") else { continue };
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
                    errs.push(format!("{}: {msg}", path.display()));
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
        Err(anyhow!("Failed to initialize ESM2 CUDA engine:\n  {}", errs.join("\n  ")))
    }

    pub fn encode_varlen(&self, token_ids: &[i32], cu_seqlens: &[i32]) -> Result<Vec<f32>> {
        let n_seqs = cu_seqlens.len().saturating_sub(1);
        let total_tokens = token_ids.len();
        let mut out = vec![0.0f32; total_tokens * self.d_model];
        let rc = unsafe {
            (self.fn_encode)(
                self.handle,
                n_seqs as c_int,
                total_tokens as c_int,
                token_ids.as_ptr(),
                cu_seqlens.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            bail!("esm2_cuda_encode_varlen failed with code {rc}");
        }
        Ok(out)
    }
}

impl Drop for CudaEsm2Engine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.fn_destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Pure Rust + C CPU fallback for ESM2 (uses OpenBLAS if dlopen'd, else portable C SGEMM)
pub struct CpuEsm2Engine<'a> {
    weights: &'a Esm2Weights,
    has_openblas: bool,
}

impl<'a> CpuEsm2Engine<'a> {
    pub fn new(weights: &'a Esm2Weights) -> Self {
        let has_openblas = unsafe { squidly_cpu_init() != 0 };
        Self { weights, has_openblas }
    }

    pub fn backend_desc(&self) -> String {
        if self.has_openblas {
            "CPU (OpenBLAS dlopen FP32)".to_string()
        } else {
            "CPU (portable C FP32)".to_string()
        }
    }

    pub fn encode_single(&self, token_ids: &[i32]) -> Vec<f32> {
        let cfg = &self.weights.cfg;
        let t_len = token_ids.len();
        let d = cfg.d_model;
        let h = cfg.num_heads;
        let hd = cfg.head_dim;
        let half_d = hd / 2;
        let d_ff = cfg.d_ff;
        let eps = cfg.ln_eps;
        let q_scale = 1.0f32 / (hd as f32).sqrt();

        let embed = self.weights.f32_slice(self.weights.embed_off, cfg.vocab_size * d);
        let mask_cnt = token_ids.iter().filter(|&&id| id == 32).count();
        let sc = if cfg.token_dropout && t_len > 0 {
            (1.0f32 - 0.15 * 0.8) / (1.0f32 - (mask_cnt as f32 / t_len as f32))
        } else {
            1.0f32
        };

        let mut x = vec![0.0f32; t_len * d];
        for (t, &id) in token_ids.iter().enumerate() {
            if cfg.token_dropout && id == 32 {
                continue;
            }
            let src = &embed[(id as usize) * d..(id as usize + 1) * d];
            let dst = &mut x[t * d..(t + 1) * d];
            for j in 0..d {
                dst[j] = src[j] * sc;
            }
        }

        // Precompute RoPE tables for this sequence length
        let mut rope_cos = vec![0.0f32; t_len * half_d];
        let mut rope_sin = vec![0.0f32; t_len * half_d];
        let inv_freq: Vec<f64> = (0..half_d)
            .map(|i| 1.0 / 10000.0f64.powf((2 * i) as f64 / hd as f64))
            .collect();
        for pos in 0..t_len {
            for i in 0..half_d {
                let ang = pos as f64 * inv_freq[i];
                rope_cos[pos * half_d + i] = ang.cos() as f32;
                rope_sin[pos * half_d + i] = ang.sin() as f32;
            }
        }

        let mut norm = vec![0.0f32; t_len * d];
        let mut qkv = vec![0.0f32; t_len * 3 * d];
        let mut attn_out = vec![0.0f32; t_len * d];
        let mut delta = vec![0.0f32; t_len * d];
        let mut ffn = vec![0.0f32; t_len * d_ff];
        let mut w_buf = vec![0.0f32; (3 * d * d).max(d_ff * d)];

        let layernorm = |src: &[f32], w: &[f32], b: &[f32], dst: &mut [f32]| {
            for t in 0..t_len {
                let row = &src[t * d..(t + 1) * d];
                let out = &mut dst[t * d..(t + 1) * d];
                let mean = row.iter().copied().sum::<f32>() / d as f32;
                let var = row.iter().map(|&v| { let diff = v - mean; diff * diff }).sum::<f32>() / d as f32;
                let inv_std = 1.0f32 / (var + eps).sqrt();
                for j in 0..d {
                    out[j] = (row[j] - mean) * inv_std * w[j] + b[j];
                }
            }
        };

        let load_w = |off: usize, n_elems: usize, buf: &mut [f32]| {
            if cfg.weight_dtype == 1 {
                let src = self.weights.u16_slice(off, n_elems);
                unsafe { squidly_cpu_f16_to_f32(src.as_ptr(), buf.as_mut_ptr(), n_elems) };
            } else {
                let src = self.weights.f32_slice(off, n_elems);
                buf[..n_elems].copy_from_slice(src);
            }
        };

        for lw in &self.weights.layers {
            let attn_ln_w = self.weights.f32_slice(lw.attn_ln_w, d);
            let attn_ln_b = self.weights.f32_slice(lw.attn_ln_b, d);
            layernorm(&x, attn_ln_w, attn_ln_b, &mut norm);

            // QKV GEMM
            load_w(lw.qkv_w, 3 * d * d, &mut w_buf);
            unsafe {
                squidly_cpu_sgemm_nt(
                    t_len as c_int, (3 * d) as c_int, d as c_int,
                    norm.as_ptr(), d as c_int,
                    w_buf.as_ptr(), d as c_int,
                    qkv.as_mut_ptr(), (3 * d) as c_int,
                );
            }

            // Bias + Q scale + RoPE
            let qkv_b = self.weights.f32_slice(lw.qkv_b, 3 * d);
            for t in 0..t_len {
                let row = &mut qkv[t * 3 * d..(t + 1) * 3 * d];
                let c_row = &rope_cos[t * half_d..(t + 1) * half_d];
                let s_row = &rope_sin[t * half_d..(t + 1) * half_d];
                for hi in 0..h {
                    for di in 0..half_d {
                        let i0 = hi * hd + di;
                        let i1 = i0 + half_d;
                        let cv = c_row[di];
                        let sv = s_row[di];

                        let q0 = (row[i0] + qkv_b[i0]) * q_scale;
                        let q1 = (row[i1] + qkv_b[i1]) * q_scale;
                        row[i0] = q0 * cv - q1 * sv;
                        row[i1] = q1 * cv + q0 * sv;

                        let k0 = row[d + i0] + qkv_b[d + i0];
                        let k1 = row[d + i1] + qkv_b[d + i1];
                        row[d + i0] = k0 * cv - k1 * sv;
                        row[d + i1] = k1 * cv + k0 * sv;

                        row[2 * d + i0] += qkv_b[2 * d + i0];
                        row[2 * d + i1] += qkv_b[2 * d + i1];
                    }
                }
            }

            // Multi-head attention
            let mut scores = vec![0.0f32; t_len];
            for hi in 0..h {
                let h_off = hi * hd;
                for qi in 0..t_len {
                    let q_vec = &qkv[qi * 3 * d + h_off..qi * 3 * d + h_off + hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for ki in 0..t_len {
                        let k_vec = &qkv[ki * 3 * d + d + h_off..ki * 3 * d + d + h_off + hd];
                        let mut dot = 0.0f32;
                        for di in 0..hd {
                            dot += q_vec[di] * k_vec[di];
                        }
                        scores[ki] = dot;
                        if dot > max_s {
                            max_s = dot;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for ki in 0..t_len {
                        let e = (scores[ki] - max_s).exp();
                        scores[ki] = e;
                        sum_e += e;
                    }
                    let inv_sum = 1.0f32 / sum_e;
                    let o_vec = &mut attn_out[qi * d + h_off..qi * d + h_off + hd];
                    o_vec.fill(0.0);
                    for ki in 0..t_len {
                        let p = scores[ki] * inv_sum;
                        let v_vec = &qkv[ki * 3 * d + 2 * d + h_off..ki * 3 * d + 2 * d + h_off + hd];
                        for di in 0..hd {
                            o_vec[di] += p * v_vec[di];
                        }
                    }
                }
            }

            // O projection + residual
            load_w(lw.o_w, d * d, &mut w_buf);
            unsafe {
                squidly_cpu_sgemm_nt(
                    t_len as c_int, d as c_int, d as c_int,
                    attn_out.as_ptr(), d as c_int,
                    w_buf.as_ptr(), d as c_int,
                    delta.as_mut_ptr(), d as c_int,
                );
            }
            let o_b = self.weights.f32_slice(lw.o_b, d);
            for t in 0..t_len {
                for j in 0..d {
                    x[t * d + j] += delta[t * d + j] + o_b[j];
                }
            }

            // FFN LayerNorm
            let ffn_ln_w = self.weights.f32_slice(lw.ffn_ln_w, d);
            let ffn_ln_b = self.weights.f32_slice(lw.ffn_ln_b, d);
            layernorm(&x, ffn_ln_w, ffn_ln_b, &mut norm);

            // FC1 + bias + exact erf GELU
            load_w(lw.fc1_w, d_ff * d, &mut w_buf);
            unsafe {
                squidly_cpu_sgemm_nt(
                    t_len as c_int, d_ff as c_int, d as c_int,
                    norm.as_ptr(), d as c_int,
                    w_buf.as_ptr(), d as c_int,
                    ffn.as_mut_ptr(), d_ff as c_int,
                );
            }
            let fc1_b = self.weights.f32_slice(lw.fc1_b, d_ff);
            for t in 0..t_len {
                let row = &mut ffn[t * d_ff..(t + 1) * d_ff];
                for j in 0..d_ff {
                    row[j] += fc1_b[j];
                }
            }
            unsafe { squidly_cpu_gelu_erf_inplace(ffn.as_mut_ptr(), t_len * d_ff) };

            // FC2 + bias + residual
            load_w(lw.fc2_w, d * d_ff, &mut w_buf);
            unsafe {
                squidly_cpu_sgemm_nt(
                    t_len as c_int, d as c_int, d_ff as c_int,
                    ffn.as_ptr(), d_ff as c_int,
                    w_buf.as_ptr(), d_ff as c_int,
                    delta.as_mut_ptr(), d as c_int,
                );
            }
            let fc2_b = self.weights.f32_slice(lw.fc2_b, d);
            for t in 0..t_len {
                for j in 0..d {
                    x[t * d + j] += delta[t * d + j] + fc2_b[j];
                }
            }
        }

        let final_ln_w = self.weights.f32_slice(self.weights.final_ln_w_off, d);
        let final_ln_b = self.weights.f32_slice(self.weights.final_ln_b_off, d);
        layernorm(&x, final_ln_w, final_ln_b, &mut norm);
        norm
    }
}

pub enum Esm2Engine<'a> {
    Cuda(CudaEsm2Engine),
    Cpu(CpuEsm2Engine<'a>),
}

impl<'a> Esm2Engine<'a> {
    pub fn new(
        weights: &'a Esm2Weights,
        device: &str,
        device_id: i32,
        precision: i32,
        max_tokens: usize,
    ) -> Result<Self> {
        match device.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu(CpuEsm2Engine::new(weights))),
            "cuda" | "gpu" => {
                let eng = CudaEsm2Engine::new(weights, device_id, precision, max_tokens)?;
                Ok(Self::Cuda(eng))
            }
            "auto" => {
                if probe_cuda(device_id).is_some() {
                    match CudaEsm2Engine::new(weights, device_id, precision, max_tokens) {
                        Ok(eng) => Ok(Self::Cuda(eng)),
                        Err(e) => {
                            eprintln!("[squidly-fast] CUDA init failed ({e}); falling back to CPU");
                            Ok(Self::Cpu(CpuEsm2Engine::new(weights)))
                        }
                    }
                } else {
                    Ok(Self::Cpu(CpuEsm2Engine::new(weights)))
                }
            }
            other => bail!("Unknown device '{other}' (expected auto|cuda|cpu)"),
        }
    }

    pub fn d_model(&self) -> usize {
        match self {
            Self::Cuda(c) => c.d_model,
            Self::Cpu(c) => c.weights.cfg.d_model,
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Self::Cuda(c) => format!(
                "CUDA {} [{}], max_tokens={}, vram={:.2} GiB",
                c.device_name,
                prec_name(c.precision),
                c.max_tokens,
                c.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            ),
            Self::Cpu(c) => c.backend_desc(),
        }
    }

    /// Encode a batch of protein sequences into per-residue [L_i, d_model] FP32 embeddings
    /// (with `<cls>` and `<eos>` stripped, matching ESM2 `t[i, 1 : L + 1]`).
    pub fn encode_sequences(&self, seqs: &[&str]) -> Result<Vec<Vec<f32>>> {
        let d = self.d_model();
        let tokenized: Vec<Vec<i32>> = seqs.iter().map(|s| tokenize_esm2(s)).collect();

        match self {
            Self::Cpu(cpu) => {
                let mut results = Vec::with_capacity(seqs.len());
                for toks in &tokenized {
                    let full = cpu.encode_single(toks);
                    let res_len = toks.len().saturating_sub(2);
                    results.push(full[d..(res_len + 1) * d].to_vec());
                }
                Ok(results)
            }
            Self::Cuda(cuda) => {
                let mut results: Vec<Vec<f32>> = vec![Vec::new(); seqs.len()];
                // Sort indices by length descending for compact VarLen micro-batches
                let mut order: Vec<usize> = (0..seqs.len()).collect();
                order.sort_by_key(|&i| std::cmp::Reverse(tokenized[i].len()));

                let mut idx = 0;
                while idx < order.len() {
                    let mut batch_indices = Vec::new();
                    let mut batch_toks = Vec::new();
                    let mut cu_seqlens = vec![0i32];

                    while idx < order.len() {
                        let si = order[idx];
                        let tlen = tokenized[si].len();
                        if tlen > cuda.max_tokens {
                            bail!(
                                "Sequence length {} (+2 special tokens = {}) exceeds --max-tokens {}",
                                seqs[si].len(),
                                tlen,
                                cuda.max_tokens
                            );
                        }
                        if !batch_indices.is_empty()
                            && (batch_toks.len() + tlen > cuda.max_tokens
                                || batch_indices.len() >= cuda.max_seqs)
                        {
                            break;
                        }
                        batch_indices.push(si);
                        batch_toks.extend_from_slice(&tokenized[si]);
                        cu_seqlens.push(batch_toks.len() as i32);
                        idx += 1;
                    }

                    let full = cuda.encode_varlen(&batch_toks, &cu_seqlens)?;
                    for (bi, &si) in batch_indices.iter().enumerate() {
                        let s0 = cu_seqlens[bi] as usize;
                        let s1 = cu_seqlens[bi + 1] as usize;
                        let res_len = (s1 - s0).saturating_sub(2);
                        let start = (s0 + 1) * d;
                        let end = (s0 + 1 + res_len) * d;
                        results[si] = full[start..end].to_vec();
                    }
                }
                Ok(results)
            }
        }
    }
}
