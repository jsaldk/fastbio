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
    pub fn squidly_cpu_openblas_active() -> c_int;
    pub fn squidly_cpu_isa_level() -> c_int;
    pub fn squidly_cpu_set_isa_override(mode: c_int);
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
    pub fn squidly_cpu_gemm_f16_nt_rows(
        m: c_int,
        n_start: c_int,
        n_end: c_int,
        k: c_int,
        a: *const f32,
        lda: c_int,
        b_f16: *const u16,
        ldb: c_int,
        c: *mut f32,
        ldc: c_int,
        bias: *const f32,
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
    pub fn squidly_cpu_dot_f32(k: c_int, a: *const f32, b: *const f32) -> f32;
    pub fn squidly_cpu_axpy_f32(k: c_int, alpha: f32, x: *const f32, y: *mut f32);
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

/// Pure Rust + C CPU fallback for ESM2 (fused FP16 GEMM + SIMD attention + rayon parallelism)
#[derive(Copy, Clone)]
struct SyncMutPtr(*mut f32);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

fn gemm_f16_nt_parallel(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_f16: &[u16],
    c: &mut [f32],
    bias: &[f32],
) {
    use rayon::prelude::*;
    if m == 0 || n == 0 {
        return;
    }
    // Crossover: tiny token counts (m < 96) are B-bandwidth-bound so direct in-register F16C
    // avoids writing an intermediate FP32 strip; for m >= 96 (typical enzymes/batches), strip
    // FP16->FP32 + OpenBLAS SGEMM is compute-bound and 3.5x-4x faster.
    let use_blas = m >= 96 && unsafe { squidly_cpu_openblas_active() != 0 };
    if use_blas {
        const N_CHUNK: usize = 128;
        let n_chunks = n.div_ceil(N_CHUNK);
        let c_ptr = SyncMutPtr(c.as_mut_ptr());
        let run_chunk = |b_strip: &mut Vec<f32>, ci: usize| {
            let n_start = ci * N_CHUNK;
            let n_end = (n_start + N_CHUNK).min(n);
            let n_len = n_end - n_start;
            let elems = n_len * k;
            if b_strip.len() < elems {
                b_strip.resize(elems, 0.0f32);
            }
            unsafe {
                squidly_cpu_f16_to_f32(
                    b_f16.as_ptr().add(n_start * k),
                    b_strip.as_mut_ptr(),
                    elems,
                );
                let c_raw = c_ptr;
                squidly_cpu_sgemm_nt(
                    m as c_int,
                    n_len as c_int,
                    k as c_int,
                    a.as_ptr(),
                    k as c_int,
                    b_strip.as_ptr(),
                    k as c_int,
                    c_raw.0.add(n_start),
                    n as c_int,
                );
                let bias_sl = &bias[n_start..n_end];
                for row in 0..m {
                    let row_ptr = c_raw.0.add(row * n + n_start);
                    let dst = std::slice::from_raw_parts_mut(row_ptr, n_len);
                    for j in 0..n_len {
                        dst[j] += bias_sl[j];
                    }
                }
            }
        };
        if rayon::current_num_threads() <= 1 || n_chunks <= 1 {
            let mut b_strip = Vec::new();
            for ci in 0..n_chunks {
                run_chunk(&mut b_strip, ci);
            }
        } else {
            (0..n_chunks)
                .into_par_iter()
                .for_each_init(Vec::<f32>::new, |b_strip, ci| run_chunk(b_strip, ci));
        }
        return;
    }

    const N_CHUNK: usize = 64;
    let n_chunks = n.div_ceil(N_CHUNK);
    if rayon::current_num_threads() <= 1 || n_chunks <= 1 {
        unsafe {
            squidly_cpu_gemm_f16_nt_rows(
                m as c_int,
                0,
                n as c_int,
                k as c_int,
                a.as_ptr(),
                k as c_int,
                b_f16.as_ptr(),
                k as c_int,
                c.as_mut_ptr(),
                n as c_int,
                bias.as_ptr(),
            );
        }
        return;
    }
    let c_ptr = SyncMutPtr(c.as_mut_ptr());
    (0..n_chunks).into_par_iter().for_each(|ci| {
        let n_start = ci * N_CHUNK;
        let n_end = (n_start + N_CHUNK).min(n);
        let c_raw = c_ptr;
        unsafe {
            squidly_cpu_gemm_f16_nt_rows(
                m as c_int,
                n_start as c_int,
                n_end as c_int,
                k as c_int,
                a.as_ptr(),
                k as c_int,
                b_f16.as_ptr(),
                k as c_int,
                c_raw.0,
                n as c_int,
                bias.as_ptr(),
            );
        }
    });
}

fn gelu_erf_parallel(x: &mut [f32]) {
    use rayon::prelude::*;
    if rayon::current_num_threads() <= 1 || x.len() < 8192 {
        unsafe { squidly_cpu_gelu_erf_inplace(x.as_mut_ptr(), x.len()) };
        return;
    }
    let chunk = (x.len() / (rayon::current_num_threads() * 2)).max(4096);
    x.par_chunks_mut(chunk).for_each(|slice| unsafe {
        squidly_cpu_gelu_erf_inplace(slice.as_mut_ptr(), slice.len());
    });
}

fn isa_label(lvl: c_int) -> &'static str {
    match lvl {
        2 => "AVX-512F",
        1 => "AVX2+FMA",
        _ => "scalar",
    }
}

pub struct CpuEsm2Engine<'a> {
    weights: &'a Esm2Weights,
    has_openblas: bool,
    isa: c_int,
}

impl<'a> CpuEsm2Engine<'a> {
    pub fn new(weights: &'a Esm2Weights) -> Self {
        let has_openblas = unsafe { squidly_cpu_init() != 0 };
        let isa = unsafe { squidly_cpu_isa_level() };
        Self { weights, has_openblas, isa }
    }

    pub fn backend_desc(&self) -> String {
        if self.has_openblas {
            format!("CPU ({} + OpenBLAS dlopen FP32)", isa_label(self.isa))
        } else {
            format!("CPU ({} FP32/FP16)", isa_label(self.isa))
        }
    }

    pub fn encode_single(&self, token_ids: &[i32]) -> Vec<f32> {
        self.encode_batch(&[token_ids])
    }

    pub fn encode_batch(&self, seq_tokens: &[&[i32]]) -> Vec<f32> {
        use rayon::prelude::*;
        let cfg = &self.weights.cfg;
        let d = cfg.d_model;
        let h = cfg.num_heads;
        let hd = cfg.head_dim;
        let half_d = hd / 2;
        let d_ff = cfg.d_ff;
        let eps = cfg.ln_eps;
        let q_scale = 1.0f32 / (hd as f32).sqrt();

        let mut cu_seqlens = Vec::with_capacity(seq_tokens.len() + 1);
        cu_seqlens.push(0usize);
        let mut max_seq_len = 0usize;
        for toks in seq_tokens {
            max_seq_len = max_seq_len.max(toks.len());
            cu_seqlens.push(cu_seqlens.last().copied().unwrap() + toks.len());
        }
        let t_total = *cu_seqlens.last().unwrap();

        let embed = self.weights.f32_slice(self.weights.embed_off, cfg.vocab_size * d);
        let mut x = vec![0.0f32; t_total * d];
        for (si, toks) in seq_tokens.iter().enumerate() {
            let s0 = cu_seqlens[si];
            let s_len = toks.len();
            let mask_cnt = toks.iter().filter(|&&id| id == 32).count();
            let sc = if cfg.token_dropout && s_len > 0 {
                (1.0f32 - 0.15 * 0.8) / (1.0f32 - (mask_cnt as f32 / s_len as f32))
            } else {
                1.0f32
            };
            for (t, &id) in toks.iter().enumerate() {
                if cfg.token_dropout && id == 32 {
                    continue;
                }
                let src = &embed[(id as usize) * d..(id as usize + 1) * d];
                let dst = &mut x[(s0 + t) * d..(s0 + t + 1) * d];
                for j in 0..d {
                    dst[j] = src[j] * sc;
                }
            }
        }

        // Precompute RoPE tables once up to max_seq_len
        let mut rope_cos = vec![0.0f32; max_seq_len * half_d];
        let mut rope_sin = vec![0.0f32; max_seq_len * half_d];
        let inv_freq: Vec<f64> = (0..half_d)
            .map(|i| 1.0 / 10000.0f64.powf((2 * i) as f64 / hd as f64))
            .collect();
        for pos in 0..max_seq_len {
            for i in 0..half_d {
                let ang = pos as f64 * inv_freq[i];
                rope_cos[pos * half_d + i] = ang.cos() as f32;
                rope_sin[pos * half_d + i] = ang.sin() as f32;
            }
        }

        let mut norm = vec![0.0f32; t_total * d];
        let mut qkv = vec![0.0f32; t_total * 3 * d];
        let mut attn_out = vec![0.0f32; t_total * d];
        let mut delta = vec![0.0f32; t_total * d];
        let mut ffn = vec![0.0f32; t_total * d_ff];
        let mut w_buf = if cfg.weight_dtype == 1 {
            Vec::new()
        } else {
            vec![0.0f32; (3 * d * d).max(d_ff * d)]
        };

        let layernorm = |src: &[f32], w: &[f32], b: &[f32], dst: &mut [f32]| {
            if rayon::current_num_threads() <= 1 || t_total < 8 {
                for t in 0..t_total {
                    let row = &src[t * d..(t + 1) * d];
                    let out = &mut dst[t * d..(t + 1) * d];
                    let mean = row.iter().copied().sum::<f32>() / d as f32;
                    let var = row.iter().map(|&v| { let diff = v - mean; diff * diff }).sum::<f32>() / d as f32;
                    let inv_std = 1.0f32 / (var + eps).sqrt();
                    for j in 0..d {
                        out[j] = (row[j] - mean) * inv_std * w[j] + b[j];
                    }
                }
            } else {
                dst.par_chunks_mut(d).enumerate().for_each(|(t, out)| {
                    let row = &src[t * d..(t + 1) * d];
                    let mean = row.iter().copied().sum::<f32>() / d as f32;
                    let var = row.iter().map(|&v| { let diff = v - mean; diff * diff }).sum::<f32>() / d as f32;
                    let inv_std = 1.0f32 / (var + eps).sqrt();
                    for j in 0..d {
                        out[j] = (row[j] - mean) * inv_std * w[j] + b[j];
                    }
                });
            }
        };

        let linear_nt_bias = |m: usize, n: usize, k: usize, a: &[f32], w_off: usize, bias: &[f32], c: &mut [f32], w_buf: &mut [f32]| {
            if cfg.weight_dtype == 1 {
                let b_f16 = self.weights.u16_slice(w_off, n * k);
                gemm_f16_nt_parallel(m, n, k, a, b_f16, c, bias);
            } else {
                let src = self.weights.f32_slice(w_off, n * k);
                w_buf[..n * k].copy_from_slice(src);
                unsafe {
                    squidly_cpu_sgemm_nt(
                        m as c_int, n as c_int, k as c_int,
                        a.as_ptr(), k as c_int,
                        w_buf.as_ptr(), k as c_int,
                        c.as_mut_ptr(), n as c_int,
                    );
                }
                for t in 0..m {
                    let row = &mut c[t * n..(t + 1) * n];
                    for j in 0..n {
                        row[j] += bias[j];
                    }
                }
            }
        };

        let n_seqs = seq_tokens.len();
        let n_tasks = n_seqs * h;
        let use_par_attn = rayon::current_num_threads() > 1 && n_tasks > 1;
        let mut seq_scores = if use_par_attn { Vec::new() } else { vec![0.0f32; max_seq_len] };

        for (li, lw) in self.weights.layers.iter().enumerate() {
            let attn_ln_w = self.weights.f32_slice(lw.attn_ln_w, d);
            let attn_ln_b = self.weights.f32_slice(lw.attn_ln_b, d);
            layernorm(&x, attn_ln_w, attn_ln_b, &mut norm);

            // QKV GEMM + bias fused (no w_buf when FP16)
            let qkv_b = self.weights.f32_slice(lw.qkv_b, 3 * d);
            linear_nt_bias(t_total, 3 * d, d, &norm, lw.qkv_w, qkv_b, &mut qkv, &mut w_buf);

            // Q scale + RoPE per sequence
            for si in 0..n_seqs {
                let s0 = cu_seqlens[si];
                let s_len = cu_seqlens[si + 1] - s0;
                qkv[s0 * 3 * d..(s0 + s_len) * 3 * d]
                    .par_chunks_mut(3 * d)
                    .enumerate()
                    .for_each(|(pos, row)| {
                        let c_row = &rope_cos[pos * half_d..(pos + 1) * half_d];
                        let s_row = &rope_sin[pos * half_d..(pos + 1) * half_d];
                        for hi in 0..h {
                            for di in 0..half_d {
                                let i0 = hi * hd + di;
                                let i1 = i0 + half_d;
                                let cv = c_row[di];
                                let sv = s_row[di];

                                let q0 = row[i0] * q_scale;
                                let q1 = row[i1] * q_scale;
                                row[i0] = q0 * cv - q1 * sv;
                                row[i1] = q1 * cv + q0 * sv;

                                let k0 = row[d + i0];
                                let k1 = row[d + i1];
                                row[d + i0] = k0 * cv - k1 * sv;
                                row[d + i1] = k1 * cv + k0 * sv;
                            }
                        }
                    });
            }

            // Multi-head attention (per sequence, SIMD dot + axpy with reused scores buffer)
            if use_par_attn {
                let attn_ptr = SyncMutPtr(attn_out.as_mut_ptr());
                let qkv_ref = &qkv;
                let cu_ref = &cu_seqlens;
                (0..n_tasks).into_par_iter().for_each_init(Vec::<f32>::new, |scores, task| {
                    let si = task / h;
                    let hi = task % h;
                    let s0 = cu_ref[si];
                    let s_len = cu_ref[si + 1] - s0;
                    let h_off = hi * hd;
                    if scores.len() < s_len {
                        scores.resize(s_len, 0.0f32);
                    }
                    let o_base = attn_ptr;
                    for qi in 0..s_len {
                        let q_ptr = unsafe { qkv_ref.as_ptr().add((s0 + qi) * 3 * d + h_off) };
                        let mut max_s = f32::NEG_INFINITY;
                        for (ki, score) in scores.iter_mut().enumerate().take(s_len) {
                            let k_ptr = unsafe { qkv_ref.as_ptr().add((s0 + ki) * 3 * d + d + h_off) };
                            let dot = unsafe { squidly_cpu_dot_f32(hd as c_int, q_ptr, k_ptr) };
                            *score = dot;
                            if dot > max_s {
                                max_s = dot;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for score in scores.iter_mut().take(s_len) {
                            let e = (*score - max_s).exp();
                            *score = e;
                            sum_e += e;
                        }
                        let inv_sum = 1.0f32 / sum_e;
                        let o_ptr = unsafe { o_base.0.add((s0 + qi) * d + h_off) };
                        unsafe {
                            let o_slice = std::slice::from_raw_parts_mut(o_ptr, hd);
                            o_slice.fill(0.0);
                            for (ki, &score) in scores.iter().enumerate().take(s_len) {
                                let p = score * inv_sum;
                                let v_ptr = qkv_ref.as_ptr().add((s0 + ki) * 3 * d + 2 * d + h_off);
                                squidly_cpu_axpy_f32(hd as c_int, p, v_ptr, o_ptr);
                            }
                        }
                    }
                });
            } else {
                for si in 0..n_seqs {
                    let s0 = cu_seqlens[si];
                    let s_len = cu_seqlens[si + 1] - s0;
                    for hi in 0..h {
                        let h_off = hi * hd;
                        for qi in 0..s_len {
                            let q_ptr = unsafe { qkv.as_ptr().add((s0 + qi) * 3 * d + h_off) };
                            let mut max_s = f32::NEG_INFINITY;
                            for (ki, score) in seq_scores.iter_mut().enumerate().take(s_len) {
                                let k_ptr = unsafe { qkv.as_ptr().add((s0 + ki) * 3 * d + d + h_off) };
                                let dot = unsafe { squidly_cpu_dot_f32(hd as c_int, q_ptr, k_ptr) };
                                *score = dot;
                                if dot > max_s {
                                    max_s = dot;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for score in seq_scores.iter_mut().take(s_len) {
                                let e = (*score - max_s).exp();
                                *score = e;
                                sum_e += e;
                            }
                            let inv_sum = 1.0f32 / sum_e;
                            let o_slice = &mut attn_out[(s0 + qi) * d + h_off..(s0 + qi) * d + h_off + hd];
                            o_slice.fill(0.0);
                            let o_ptr = o_slice.as_mut_ptr();
                            for (ki, &score) in seq_scores.iter().enumerate().take(s_len) {
                                let p = score * inv_sum;
                                let v_ptr = unsafe { qkv.as_ptr().add((s0 + ki) * 3 * d + 2 * d + h_off) };
                                unsafe { squidly_cpu_axpy_f32(hd as c_int, p, v_ptr, o_ptr) };
                            }
                        }
                    }
                }
            }

            // O projection + bias + residual
            let o_b = self.weights.f32_slice(lw.o_b, d);
            linear_nt_bias(t_total, d, d, &attn_out, lw.o_w, o_b, &mut delta, &mut w_buf);
            x.par_chunks_mut(d)
                .zip(delta.par_chunks(d))
                .for_each(|(xr, dr)| {
                    for j in 0..d {
                        xr[j] += dr[j];
                    }
                });

            // FFN LayerNorm
            let ffn_ln_w = self.weights.f32_slice(lw.ffn_ln_w, d);
            let ffn_ln_b = self.weights.f32_slice(lw.ffn_ln_b, d);
            layernorm(&x, ffn_ln_w, ffn_ln_b, &mut norm);

            // FC1 + bias + exact erf GELU
            let fc1_b = self.weights.f32_slice(lw.fc1_b, d_ff);
            linear_nt_bias(t_total, d_ff, d, &norm, lw.fc1_w, fc1_b, &mut ffn, &mut w_buf);
            gelu_erf_parallel(&mut ffn);

            // FC2 + bias + residual
            let fc2_b = self.weights.f32_slice(lw.fc2_b, d);
            linear_nt_bias(t_total, d, d_ff, &ffn, lw.fc2_w, fc2_b, &mut delta, &mut w_buf);
            x.par_chunks_mut(d)
                .zip(delta.par_chunks(d))
                .for_each(|(xr, dr)| {
                    for j in 0..d {
                        xr[j] += dr[j];
                    }
                });

            if t_total >= 96 {
                if let Some(&(lo, hi)) = self.weights.layer_byte_ranges.get(li) {
                    self.weights.release_range(lo, hi);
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
                if tokenized.is_empty() {
                    return Ok(Vec::new());
                }
                let refs: Vec<&[i32]> = tokenized.iter().map(|v| v.as_slice()).collect();
                let full = cpu.encode_batch(&refs);
                let mut results = Vec::with_capacity(seqs.len());
                let mut offset = 0usize;
                for toks in &tokenized {
                    let tlen = toks.len();
                    let res_len = tlen.saturating_sub(2);
                    let start = (offset + 1) * d;
                    let end = (offset + 1 + res_len) * d;
                    results.push(full[start..end].to_vec());
                    offset += tlen;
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
