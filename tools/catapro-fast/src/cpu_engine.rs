use crate::weights::{CataproHeads, T5LayerOffsets, T5Weights};
use anyhow::Result;
use memmap2::Mmap;
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

pub const CPU_CAP_AVX2: u32 = 1 << 0;
pub const CPU_CAP_AVX512F: u32 = 1 << 1;
pub const CPU_CAP_AVX512_BF16: u32 = 1 << 2;
pub const CPU_CAP_AMX_BF16: u32 = 1 << 3;
pub const CPU_CAP_OPENBLAS: u32 = 1 << 4;
pub const CPU_CAP_F16C: u32 = 1 << 5;

const ACT_NONE: i32 = 0;
const ACT_RELU: i32 = 1;

extern "C" {
    fn catapro_cpu_init() -> u32;
    fn catapro_cpu_sgemm_nt(
        m: i32, n: i32, k: i32,
        a: *const f32, lda: i32,
        b: *const f32, ldb: i32,
        c: *mut f32, ldc: i32,
    );
    fn catapro_cpu_sgemm_nn(
        m: i32, n: i32, k: i32,
        a: *const f32, lda: i32,
        b: *const f32, ldb: i32,
        c: *mut f32, ldc: i32,
    );
    fn catapro_cpu_sgemm_nt_simd(
        m: i32, n: i32, k: i32,
        a: *const f32, lda: i32,
        b: *const f32, ldb: i32,
        c: *mut f32, ldc: i32,
    );
    fn catapro_cpu_sgemm_nn_simd(
        m: i32, n: i32, k: i32,
        a: *const f32, lda: i32,
        b: *const f32, ldb: i32,
        c: *mut f32, ldc: i32,
    );
    fn catapro_cpu_rmsnorm_f32(
        m: i32, d: i32, eps: f32,
        x: *const f32, w: *const f32,
        out: *mut f32,
    );
    fn catapro_cpu_f32_to_bf16(src: *const f32, dst: *mut u16, n: usize);
    fn catapro_cpu_f16_to_f32(src: *const u16, dst: *mut f32, n: usize);
    fn catapro_cpu_amx_pack_b_f32(w_nk: *const f32, b_packed: *mut u16, n: i32, k: i32);
    fn catapro_cpu_amx_pack_b_f16(w_nk: *const u16, b_packed: *mut u16, n: i32, k: i32);
    fn catapro_cpu_amx_gemm_bf16(
        m_pad: i32, n: i32, k: i32,
        a_bf16: *const u16, lda: i32,
        b_packed: *const u16,
        c_f32: *mut f32, ldc_f32: i32,
        c_bf16: *mut u16, ldc_bf16: i32,
        act_mode: i32,
    );
    fn catapro_cpu_avx512_gemm_bf16(
        m: i32, n: i32, k: i32,
        a_bf16: *const u16, lda: i32,
        b_packed: *const u16,
        c_f32: *mut f32, ldc_f32: i32,
        c_bf16: *mut u16, ldc_bf16: i32,
        act_mode: i32,
    );
    fn catapro_cpu_gated_gelu_f32(m: i32, d_ff: i32, in_2d: *const f32, out: *mut f32);
    fn catapro_cpu_relu_f32(x: *mut f32, n: usize);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuBackend {
    AmxBf16,
    Avx512Bf16,
    OpenBlasFp32,
    SimdFp32,
}

impl CpuBackend {
    pub fn label(self) -> &'static str {
        match self {
            CpuBackend::AmxBf16 => "cpu_amx_bf16",
            CpuBackend::Avx512Bf16 => "cpu_avx512_bf16",
            CpuBackend::OpenBlasFp32 => "cpu_openblas_fp32",
            CpuBackend::SimdFp32 => "cpu_simd_fp32",
        }
    }
}

pub fn cpu_caps() -> u32 {
    static CAPS: OnceLock<u32> = OnceLock::new();
    *CAPS.get_or_init(|| unsafe { catapro_cpu_init() })
}

pub fn format_cpu_caps(caps: u32) -> String {
    let mut parts = Vec::new();
    if caps & CPU_CAP_AMX_BF16 != 0 { parts.push("AMX-BF16"); }
    if caps & CPU_CAP_AVX512_BF16 != 0 { parts.push("AVX-512-BF16"); }
    if caps & CPU_CAP_AVX512F != 0 { parts.push("AVX-512F"); }
    if caps & CPU_CAP_AVX2 != 0 { parts.push("AVX2+FMA"); }
    if caps & CPU_CAP_F16C != 0 { parts.push("F16C"); }
    if caps & CPU_CAP_OPENBLAS != 0 { parts.push("OpenBLAS(dlopen)"); }
    if parts.is_empty() { parts.push("scalar"); }
    parts.join(", ")
}

pub fn select_cpu_backend(force_fp32: bool, no_openblas: bool) -> CpuBackend {
    let caps = cpu_caps();
    if !force_fp32 {
        if caps & CPU_CAP_AMX_BF16 != 0 {
            return CpuBackend::AmxBf16;
        }
        if caps & CPU_CAP_AVX512_BF16 != 0 {
            return CpuBackend::Avx512Bf16;
        }
    }
    if !no_openblas && (caps & CPU_CAP_OPENBLAS != 0) {
        CpuBackend::OpenBlasFp32
    } else {
        CpuBackend::SimdFp32
    }
}

/// Safe wrapper for raw pointers shared across disjoint Rayon slices
#[derive(Clone, Copy)]
struct SendPtr<T>(*const T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline]
    fn get(self) -> *const T { self.0 }
}

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}
impl<T> SendMutPtr<T> {
    #[inline]
    fn get(self) -> *mut T { self.0 }
}

enum LayerWeightsCpu {
    Bf16 {
        qkv: Vec<u16>,
        o_proj: Vec<u16>,
        wi: Vec<u16>,
        wo: Vec<u16>,
    },
    Fp32 {
        qkv: Vec<f32>,
        o_proj: Vec<f32>,
        wi: Vec<f32>,
        wo: Vec<f32>,
    },
    Fp16Stream(T5LayerOffsets),
}

pub struct CpuT5Engine {
    pub backend: CpuBackend,
    pub d_model: usize,
    pub d_kv: usize,
    pub num_heads: usize,
    pub d_ff: usize,
    pub num_layers: usize,
    pub ffn_type: u32,
    pub rms_eps: f32,
    embed_f32: Vec<f32>,
    rel_bias_hb: Vec<f32>, // [num_heads, num_buckets]
    rel_lut: [u8; 257],    // delta in -128..=128 -> bucket
    attn_lns: Vec<Vec<f32>>,
    ffn_lns: Vec<Vec<f32>>,
    final_ln: Vec<f32>,
    layers: Vec<LayerWeightsCpu>,
    fp16_mmap: Option<Arc<Mmap>>,
}

fn release_mmap_range(mmap: &Mmap, start_off: usize, end_off: usize) {
    let page_mask = !4095usize;
    let start = (start_off + 4095) & page_mask;
    let end = end_off.min(mmap.len()) & page_mask;
    if end > start {
        unsafe {
            let ptr = mmap.as_ptr().add(start) as *mut libc::c_void;
            let _ = libc::madvise(ptr, end - start, libc::MADV_DONTNEED);
        }
    }
}

fn build_rel_lut(num_buckets: usize, max_distance: usize) -> [u8; 257] {
    let mut lut = [0u8; 257];
    let half_b = num_buckets / 2;
    let max_exact = half_b / 2;
    let log_denom = ((max_distance as f64) / (max_exact as f64)).ln();
    for rel in -128i32..=128i32 {
        let mut b = if rel > 0 { half_b } else { 0 };
        let n = rel.unsigned_abs() as usize;
        if n < max_exact {
            b += n;
        } else {
            let val = max_exact
                + ((((n as f64) / (max_exact as f64)).ln() / log_denom) * ((half_b - max_exact) as f64)) as usize;
            b += val.min(half_b - 1);
        }
        lut[(rel + 128) as usize] = b as u8;
    }
    lut
}

fn load_matrix_f32(w: &T5Weights, off: usize, n_elems: usize) -> Vec<f32> {
    if w.cfg.weight_dtype == 0 {
        w.slice_f32(off, n_elems).to_vec()
    } else {
        let src = w.slice_u16(off, n_elems);
        let mut dst = vec![0.0f32; n_elems];
        unsafe { catapro_cpu_f16_to_f32(src.as_ptr(), dst.as_mut_ptr(), n_elems) };
        dst
    }
}

fn pack_matrix_bf16(w: &T5Weights, off: usize, n: usize, k: usize) -> Vec<u16> {
    let mut packed = vec![0u16; n * k];
    if w.cfg.weight_dtype == 0 {
        let src = w.slice_f32(off, n * k);
        unsafe { catapro_cpu_amx_pack_b_f32(src.as_ptr(), packed.as_mut_ptr(), n as i32, k as i32) };
    } else {
        let src = w.slice_u16(off, n * k);
        unsafe { catapro_cpu_amx_pack_b_f16(src.as_ptr(), packed.as_mut_ptr(), n as i32, k as i32) };
    }
    packed
}

impl CpuT5Engine {
    pub fn new(weights: &T5Weights, force_fp32: bool, no_openblas: bool) -> Result<Self> {
        let cfg = &weights.cfg;
        let mut backend = select_cpu_backend(force_fp32, no_openblas);
        let hd = cfg.num_heads * cfg.d_kv;
        // BF16 VNNI packing requires N % 32 == 0 and K % 32 == 0 (true for ProtT5 & MolT5)
        if matches!(backend, CpuBackend::AmxBf16 | CpuBackend::Avx512Bf16)
            && (!cfg.d_model.is_multiple_of(32) || !hd.is_multiple_of(32) || !cfg.d_ff.is_multiple_of(32))
        {
            backend = select_cpu_backend(true, no_openblas);
        }

        let embed_f32 = load_matrix_f32(weights, weights.embed_off, cfg.vocab_size * cfg.d_model);
        let rel_bias_hb = weights.rel_bias().to_vec();
        let rel_lut = build_rel_lut(cfg.num_buckets, cfg.max_distance);
        let final_ln = weights.final_ln().to_vec();

        let attn_lns: Vec<Vec<f32>> = weights
            .layers
            .iter()
            .map(|l| weights.slice_f32(l.attn_ln, cfg.d_model).to_vec())
            .collect();
        let ffn_lns: Vec<Vec<f32>> = weights
            .layers
            .iter()
            .map(|l| weights.slice_f32(l.ffn_ln, cfg.d_model).to_vec())
            .collect();

        let wi_rows = if cfg.ffn_type == 1 { 2 * cfg.d_ff } else { cfg.d_ff };
        let use_bf16 = matches!(backend, CpuBackend::AmxBf16 | CpuBackend::Avx512Bf16);
        let stream_fp16 = !use_bf16 && cfg.weight_dtype == 1;

        let elem_bytes = if cfg.weight_dtype == 1 { 2 } else { 4 };
        let (layers, fp16_mmap) = if stream_fp16 {
            let ls = weights.layers.iter().copied().map(LayerWeightsCpu::Fp16Stream).collect();
            (ls, Some(weights.mmap_arc()))
        } else {
            let ls: Vec<LayerWeightsCpu> = (0..cfg.num_layers)
                .into_par_iter()
                .map(|li| {
                    let lo = &weights.layers[li];
                    let layer_w = if use_bf16 {
                        LayerWeightsCpu::Bf16 {
                            qkv: pack_matrix_bf16(weights, lo.qkv, 3 * hd, cfg.d_model),
                            o_proj: pack_matrix_bf16(weights, lo.o_proj, cfg.d_model, hd),
                            wi: pack_matrix_bf16(weights, lo.wi, wi_rows, cfg.d_model),
                            wo: pack_matrix_bf16(weights, lo.wo, cfg.d_model, cfg.d_ff),
                        }
                    } else {
                        LayerWeightsCpu::Fp32 {
                            qkv: load_matrix_f32(weights, lo.qkv, 3 * hd * cfg.d_model),
                            o_proj: load_matrix_f32(weights, lo.o_proj, cfg.d_model * hd),
                            wi: load_matrix_f32(weights, lo.wi, wi_rows * cfg.d_model),
                            wo: load_matrix_f32(weights, lo.wo, cfg.d_model * cfg.d_ff),
                        }
                    };
                    weights.release_range(lo.attn_ln, lo.wo + cfg.d_model * cfg.d_ff * elem_bytes);
                    layer_w
                })
                .collect();
            (ls, None)
        };

        Ok(Self {
            backend,
            d_model: cfg.d_model,
            d_kv: cfg.d_kv,
            num_heads: cfg.num_heads,
            d_ff: cfg.d_ff,
            num_layers: cfg.num_layers,
            ffn_type: cfg.ffn_type,
            rms_eps: cfg.rms_eps,
            embed_f32,
            rel_bias_hb,
            rel_lut,
            attn_lns,
            ffn_lns,
            final_ln,
            layers,
            fp16_mmap,
        })
    }

    /// Parallel tiled BF16 GEMM: C[M, N] = A_bf16[M_pad, K] @ B_packed^T
    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_par(
        &self,
        m_real: usize,
        m_pad: usize,
        n: usize,
        k: usize,
        a_bf16: &[u16],
        b_packed: &[u16],
        mut c_f32: Option<&mut [f32]>,
        mut c_bf16: Option<&mut [u16]>,
        act_mode: i32,
    ) {
        let is_amx = self.backend == CpuBackend::AmxBf16;
        let k_blocks = k / 32;
        let b_panel_stride = k_blocks * 512;
        let strip_n = if n >= 4096 { 256 } else if n >= 1024 { 64 } else { 32 };
        let n_strips = n.div_ceil(strip_n);

        // Also tile M when N is small (like wo: N=1024) and M is large
        let m_chunk = if is_amx {
            if n_strips < 16 && m_pad >= 64 { (m_pad / 32).div_ceil(4).max(1) * 32 } else { m_pad }
        } else {
            if n_strips < 16 && m_real >= 32 { m_real.div_ceil(4).max(1) } else { m_real }
        };
        let m_eff = if is_amx { m_pad } else { m_real };
        let m_tiles = m_eff.div_ceil(m_chunk);
        let total_tasks = m_tiles * n_strips;

        let a_ptr = SendPtr(a_bf16.as_ptr());
        let b_ptr = SendPtr(b_packed.as_ptr());
        let cf_ptr = SendMutPtr(c_f32.as_mut().map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()));
        let cb_ptr = SendMutPtr(c_bf16.as_mut().map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()));

        (0..total_tasks).into_par_iter().for_each(|task| {
            let mt = task / n_strips;
            let ns = task % n_strips;
            let m0 = mt * m_chunk;
            let m_len = (m_eff - m0).min(m_chunk);
            let n0 = ns * strip_n;
            let n_len = (n - n0).min(strip_n);
            if m_len == 0 || n_len == 0 { return; }
            unsafe {
                let ap = a_ptr.get().add(m0 * k);
                let bp = b_ptr.get().add((n0 / 16) * b_panel_stride);
                let cfp = if cf_ptr.get().is_null() { std::ptr::null_mut() } else { cf_ptr.get().add(m0 * n + n0) };
                let cbp = if cb_ptr.get().is_null() { std::ptr::null_mut() } else { cb_ptr.get().add(m0 * n + n0) };
                if is_amx {
                    catapro_cpu_amx_gemm_bf16(
                        m_len as i32, n_len as i32, k as i32,
                        ap, k as i32, bp,
                        cfp, n as i32,
                        cbp, n as i32,
                        act_mode,
                    );
                } else {
                    catapro_cpu_avx512_gemm_bf16(
                        m_len as i32, n_len as i32, k as i32,
                        ap, k as i32, bp,
                        cfp, n as i32,
                        cbp, n as i32,
                        act_mode,
                    );
                }
            }
        });
    }

    /// Parallel tiled FP32 GEMM: C[M, N] = A[M, K] @ B[N, K]^T
    /// Deterministic L2-friendly tiling independent of thread count (guarantees 1t == 8t == 16t byte-exact parity).
    fn gemm_fp32_par(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
        let use_blas = self.backend == CpuBackend::OpenBlasFp32;
        let strip_n = if n >= 4096 { 256 } else { 64 };
        let n_strips = n.div_ceil(strip_n);
        let m_chunk = if n_strips < 16 && m >= 32 { m.div_ceil(4).max(1) } else { m };
        let m_tiles = m.div_ceil(m_chunk);
        let total_tasks = m_tiles * n_strips;

        let a_ptr = SendPtr(a.as_ptr());
        let b_ptr = SendPtr(b.as_ptr());
        let c_ptr = SendMutPtr(c.as_mut_ptr());

        (0..total_tasks).into_par_iter().for_each(|task| {
            let mt = task / n_strips;
            let ns = task % n_strips;
            let m0 = mt * m_chunk;
            let m_len = (m - m0).min(m_chunk);
            let n0 = ns * strip_n;
            let n_len = (n - n0).min(strip_n);
            if m_len == 0 || n_len == 0 { return; }
            unsafe {
                let ap = a_ptr.get().add(m0 * k);
                let bp = b_ptr.get().add(n0 * k);
                let cp = c_ptr.get().add(m0 * n + n0);
                if use_blas {
                    catapro_cpu_sgemm_nt(m_len as i32, n_len as i32, k as i32, ap, k as i32, bp, k as i32, cp, n as i32);
                } else {
                    catapro_cpu_sgemm_nt_simd(m_len as i32, n_len as i32, k as i32, ap, k as i32, bp, k as i32, cp, n as i32);
                }
            }
        });
    }

    /// Streaming FP16->FP32 strip GEMM: converts each N-strip of mmap'd FP16 weights directly into
    /// a thread-local L2/L3-hot FP32 buffer and runs bit-exact FP32 GEMM without materializing 4.6 GB.
    fn gemm_fp16_stream_par(&self, m: usize, n: usize, k: usize, a: &[f32], b_off: usize, c: &mut [f32]) {
        let mmap = self.fp16_mmap.as_ref().expect("fp16_mmap must exist for Fp16Stream");
        let b_u16: &[u16] = bytemuck::cast_slice(&mmap[b_off..b_off + n * k * 2]);
        let use_blas = self.backend == CpuBackend::OpenBlasFp32;
        let strip_n = if n >= 4096 { 256 } else { 64 };
        let n_strips = n.div_ceil(strip_n);
        let m_chunk = if n_strips < 16 && m >= 32 { m.div_ceil(4).max(1) } else { m };
        let m_tiles = m.div_ceil(m_chunk);
        let total_tasks = m_tiles * n_strips;

        let a_ptr = SendPtr(a.as_ptr());
        let b_ptr = SendPtr(b_u16.as_ptr());
        let c_ptr = SendMutPtr(c.as_mut_ptr());

        (0..total_tasks).into_par_iter().for_each_init(Vec::<f32>::new, |b_strip, task| {
            let mt = task / n_strips;
            let ns = task % n_strips;
            let m0 = mt * m_chunk;
            let m_len = (m - m0).min(m_chunk);
            let n0 = ns * strip_n;
            let n_len = (n - n0).min(strip_n);
            if m_len == 0 || n_len == 0 { return; }
            let elems = n_len * k;
            if b_strip.len() < elems {
                b_strip.resize(elems, 0.0f32);
            }
            unsafe {
                catapro_cpu_f16_to_f32(b_ptr.get().add(n0 * k), b_strip.as_mut_ptr(), elems);
                let ap = a_ptr.get().add(m0 * k);
                let cp = c_ptr.get().add(m0 * n + n0);
                if use_blas {
                    catapro_cpu_sgemm_nt(m_len as i32, n_len as i32, k as i32, ap, k as i32, b_strip.as_ptr(), k as i32, cp, n as i32);
                } else {
                    catapro_cpu_sgemm_nt_simd(m_len as i32, n_len as i32, k as i32, ap, k as i32, b_strip.as_ptr(), k as i32, cp, n as i32);
                }
            }
        });
    }

    /// Encode a batch of tokenized sequences (each ending with EOS=1).
    /// Returns (mean_embeddings [n_seqs * d_model], optional per_token_hidden [total_tokens * d_model]).
    pub fn encode_batch(
        &self,
        seqs: &[Vec<i32>],
        want_per_tok: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let n_seqs = seqs.len();
        if n_seqs == 0 {
            return Ok((Vec::new(), if want_per_tok { Some(Vec::new()) } else { None }));
        }

        let mut cu = Vec::with_capacity(n_seqs + 1);
        cu.push(0usize);
        let mut flat_ids = Vec::new();
        for s in seqs {
            flat_ids.extend_from_slice(s);
            cu.push(flat_ids.len());
        }
        let total_tok = flat_ids.len();
        let d_model = self.d_model;
        let h_cnt = self.num_heads;
        let d_kv = self.d_kv;
        let hd = h_cnt * d_kv;
        let d_ff = self.d_ff;
        let wi_rows = if self.ffn_type == 1 { 2 * d_ff } else { d_ff };
        let use_bf16 = matches!(self.backend, CpuBackend::AmxBf16 | CpuBackend::Avx512Bf16);
        let m_pad = if self.backend == CpuBackend::AmxBf16 {
            (total_tok + 31) & !31
        } else {
            total_tok
        };

        // Residual stream x in FP32 [total_tok, d_model]
        let mut x = vec![0.0f32; total_tok * d_model];
        x.par_chunks_mut(d_model).enumerate().for_each(|(t, dst)| {
            let id = flat_ids[t] as usize;
            let src = &self.embed_f32[id * d_model..(id + 1) * d_model];
            dst.copy_from_slice(src);
        });

        let mut norm_f32 = vec![0.0f32; m_pad * d_model];
        let mut norm_bf16 = if use_bf16 { vec![0u16; m_pad * d_model] } else { Vec::new() };
        let mut qkv = vec![0.0f32; m_pad * 3 * hd];
        let mut attn_out = vec![0.0f32; m_pad * hd];
        let mut attn_bf16 = if use_bf16 { vec![0u16; m_pad * hd] } else { Vec::new() };
        let mut delta = vec![0.0f32; m_pad * d_model];
        let mut ffn_mid_f32 = if !use_bf16 || self.ffn_type == 1 {
            vec![0.0f32; m_pad * wi_rows]
        } else {
            Vec::new()
        };
        let mut ffn_act_f32 = if !use_bf16 && self.ffn_type == 1 {
            vec![0.0f32; m_pad * d_ff]
        } else {
            Vec::new()
        };
        let mut ffn_act_bf16 = if use_bf16 { vec![0u16; m_pad * d_ff] } else { Vec::new() };
        let mut ffn_gelu_tmp_f32 = if use_bf16 && self.ffn_type == 1 {
            vec![0.0f32; m_pad * d_ff]
        } else {
            Vec::new()
        };

        let use_blas = self.backend == CpuBackend::OpenBlasFp32;
        let qkv_stride = (3 * hd) as i32;
        let attn_stride = hd as i32;

        for li in 0..self.num_layers {
            // 1. Attention RMSNorm
            let ln_w = &self.attn_lns[li];
            norm_f32[..total_tok * d_model]
                .par_chunks_mut(d_model)
                .zip(x.par_chunks(d_model))
                .for_each(|(dst, src)| unsafe {
                    catapro_cpu_rmsnorm_f32(1, d_model as i32, self.rms_eps, src.as_ptr(), ln_w.as_ptr(), dst.as_mut_ptr());
                });

            // 2. Fused QKV GEMM -> qkv[total_tok, 3 * hd] (FP32)
            match &self.layers[li] {
                LayerWeightsCpu::Bf16 { qkv: w_qkv, .. } => {
                    unsafe { catapro_cpu_f32_to_bf16(norm_f32.as_ptr(), norm_bf16.as_mut_ptr(), m_pad * d_model) };
                    self.gemm_bf16_par(total_tok, m_pad, 3 * hd, d_model, &norm_bf16, w_qkv, Some(&mut qkv), None, ACT_NONE);
                }
                LayerWeightsCpu::Fp32 { qkv: w_qkv, .. } => {
                    self.gemm_fp32_par(total_tok, 3 * hd, d_model, &norm_f32, w_qkv, &mut qkv);
                }
                LayerWeightsCpu::Fp16Stream(lo) => {
                    self.gemm_fp16_stream_par(total_tok, 3 * hd, d_model, &norm_f32, lo.qkv, &mut qkv);
                }
            }

            // 3. VarLen Multi-Head T5 Self-Attention parallel over (seq_id, head)
            // Zero-copy strided Q/K/V GEMMs with per-worker reused scores buffer (no per-task heap churn).
            let qkv_ptr = SendPtr(qkv.as_ptr());
            let attn_ptr = SendMutPtr(attn_out.as_mut_ptr());
            let n_tasks = n_seqs * h_cnt;
            let rel_bias_hb = &self.rel_bias_hb;
            let rel_lut = &self.rel_lut;
            (0..n_tasks).into_par_iter().for_each_init(
                Vec::<f32>::new,
                |scores, task| {
                    let s = task / h_cnt;
                    let h = task % h_cnt;
                    let s0 = cu[s];
                    let slen = cu[s + 1] - s0;
                    if slen == 0 { return; }

                    let need = slen * slen;
                    if scores.len() < need {
                        scores.resize(need, 0.0f32);
                    }
                    let h_off = h * d_kv;
                    let q_base = s0 * 3 * hd + h_off;
                    let k_base = q_base + hd;
                    let v_base = q_base + 2 * hd;
                    let out_base = s0 * hd + h_off;

                    // Scores[slen, slen] = Q_h @ K_h^T (NO 1/sqrt(d_kv) in T5!)
                    unsafe {
                        let qp = qkv_ptr.get().add(q_base);
                        let kp = qkv_ptr.get().add(k_base);
                        if use_blas {
                            catapro_cpu_sgemm_nt(
                                slen as i32, slen as i32, d_kv as i32,
                                qp, qkv_stride, kp, qkv_stride,
                                scores.as_mut_ptr(), slen as i32,
                            );
                        } else {
                            catapro_cpu_sgemm_nt_simd(
                                slen as i32, slen as i32, d_kv as i32,
                                qp, qkv_stride, kp, qkv_stride,
                                scores.as_mut_ptr(), slen as i32,
                            );
                        }
                    }

                    // Add T5 relative position bias & row softmax
                    let bias_h = &rel_bias_hb[h * 32..(h + 1) * 32];
                    for i in 0..slen {
                        let row = &mut scores[i * slen..(i + 1) * slen];
                        let mut rmax = f32::NEG_INFINITY;
                        for (j, cell) in row.iter_mut().enumerate() {
                            let rel = ((j as i32) - (i as i32)).clamp(-128, 128);
                            let bkt = rel_lut[(rel + 128) as usize] as usize;
                            let v = *cell + bias_h[bkt];
                            *cell = v;
                            if v > rmax { rmax = v; }
                        }
                        let mut rsum = 0.0f32;
                        for v in row.iter_mut() {
                            let e = (*v - rmax).exp();
                            *v = e;
                            rsum += e;
                        }
                        let inv = 1.0f32 / rsum;
                        for v in row.iter_mut() {
                            *v *= inv;
                        }
                    }

                    // O_h[slen, d_kv] = P[slen, slen] @ V_h[slen, d_kv] directly (no V transpose, no output copy!)
                    unsafe {
                        let vp = qkv_ptr.get().add(v_base);
                        let op = attn_ptr.get().add(out_base);
                        if use_blas {
                            catapro_cpu_sgemm_nn(
                                slen as i32, d_kv as i32, slen as i32,
                                scores.as_ptr(), slen as i32,
                                vp, qkv_stride,
                                op, attn_stride,
                            );
                        } else {
                            catapro_cpu_sgemm_nn_simd(
                                slen as i32, d_kv as i32, slen as i32,
                                scores.as_ptr(), slen as i32,
                                vp, qkv_stride,
                                op, attn_stride,
                            );
                        }
                    }
                },
            );

            // 4. O projection -> delta + residual add
            match &self.layers[li] {
                LayerWeightsCpu::Bf16 { o_proj, .. } => {
                    unsafe { catapro_cpu_f32_to_bf16(attn_out.as_ptr(), attn_bf16.as_mut_ptr(), m_pad * hd) };
                    self.gemm_bf16_par(total_tok, m_pad, d_model, hd, &attn_bf16, o_proj, Some(&mut delta), None, ACT_NONE);
                }
                LayerWeightsCpu::Fp32 { o_proj, .. } => {
                    self.gemm_fp32_par(total_tok, d_model, hd, &attn_out, o_proj, &mut delta);
                }
                LayerWeightsCpu::Fp16Stream(lo) => {
                    self.gemm_fp16_stream_par(total_tok, d_model, hd, &attn_out, lo.o_proj, &mut delta);
                }
            }
            x.par_chunks_mut(d_model)
                .zip(delta[..total_tok * d_model].par_chunks(d_model))
                .for_each(|(xr, dr)| {
                    for j in 0..d_model { xr[j] += dr[j]; }
                });

            // 5. FFN RMSNorm
            let fln_w = &self.ffn_lns[li];
            norm_f32[..total_tok * d_model]
                .par_chunks_mut(d_model)
                .zip(x.par_chunks(d_model))
                .for_each(|(dst, src)| unsafe {
                    catapro_cpu_rmsnorm_f32(1, d_model as i32, self.rms_eps, src.as_ptr(), fln_w.as_ptr(), dst.as_mut_ptr());
                });

            // 6. FFN
            match &self.layers[li] {
                LayerWeightsCpu::Bf16 { wi, wo, .. } => {
                    unsafe { catapro_cpu_f32_to_bf16(norm_f32.as_ptr(), norm_bf16.as_mut_ptr(), m_pad * d_model) };
                    if self.ffn_type == 0 {
                        // Fused ReLU + BF16 write directly from AMX/AVX-512 GEMM!
                        self.gemm_bf16_par(total_tok, m_pad, d_ff, d_model, &norm_bf16, wi, None, Some(&mut ffn_act_bf16), ACT_RELU);
                    } else {
                        self.gemm_bf16_par(total_tok, m_pad, 2 * d_ff, d_model, &norm_bf16, wi, Some(&mut ffn_mid_f32), None, ACT_NONE);
                        ffn_gelu_tmp_f32[..total_tok * d_ff]
                            .par_chunks_mut(d_ff)
                            .zip(ffn_mid_f32[..total_tok * 2 * d_ff].par_chunks(2 * d_ff))
                            .for_each(|(o, inp)| unsafe {
                                catapro_cpu_gated_gelu_f32(1, d_ff as i32, inp.as_ptr(), o.as_mut_ptr());
                            });
                        unsafe { catapro_cpu_f32_to_bf16(ffn_gelu_tmp_f32.as_ptr(), ffn_act_bf16.as_mut_ptr(), m_pad * d_ff) };
                    }
                    self.gemm_bf16_par(total_tok, m_pad, d_model, d_ff, &ffn_act_bf16, wo, Some(&mut delta), None, ACT_NONE);
                }
                LayerWeightsCpu::Fp32 { wi, wo, .. } => {
                    self.gemm_fp32_par(total_tok, wi_rows, d_model, &norm_f32, wi, &mut ffn_mid_f32);
                    if self.ffn_type == 0 {
                        ffn_mid_f32[..total_tok * d_ff]
                            .par_chunks_mut(d_ff)
                            .for_each(|row| unsafe { catapro_cpu_relu_f32(row.as_mut_ptr(), d_ff) });
                        self.gemm_fp32_par(total_tok, d_model, d_ff, &ffn_mid_f32, wo, &mut delta);
                    } else {
                        ffn_act_f32[..total_tok * d_ff]
                            .par_chunks_mut(d_ff)
                            .zip(ffn_mid_f32[..total_tok * 2 * d_ff].par_chunks(2 * d_ff))
                            .for_each(|(o, inp)| unsafe {
                                catapro_cpu_gated_gelu_f32(1, d_ff as i32, inp.as_ptr(), o.as_mut_ptr());
                            });
                        self.gemm_fp32_par(total_tok, d_model, d_ff, &ffn_act_f32, wo, &mut delta);
                    }
                }
                LayerWeightsCpu::Fp16Stream(lo) => {
                    self.gemm_fp16_stream_par(total_tok, wi_rows, d_model, &norm_f32, lo.wi, &mut ffn_mid_f32);
                    if self.ffn_type == 0 {
                        ffn_mid_f32[..total_tok * d_ff]
                            .par_chunks_mut(d_ff)
                            .for_each(|row| unsafe { catapro_cpu_relu_f32(row.as_mut_ptr(), d_ff) });
                        self.gemm_fp16_stream_par(total_tok, d_model, d_ff, &ffn_mid_f32, lo.wo, &mut delta);
                    } else {
                        ffn_act_f32[..total_tok * d_ff]
                            .par_chunks_mut(d_ff)
                            .zip(ffn_mid_f32[..total_tok * 2 * d_ff].par_chunks(2 * d_ff))
                            .for_each(|(o, inp)| unsafe {
                                catapro_cpu_gated_gelu_f32(1, d_ff as i32, inp.as_ptr(), o.as_mut_ptr());
                            });
                        self.gemm_fp16_stream_par(total_tok, d_model, d_ff, &ffn_act_f32, lo.wo, &mut delta);
                    }
                    if let Some(ref mmap) = self.fp16_mmap {
                        release_mmap_range(mmap, lo.attn_ln, lo.wo + d_model * d_ff * 2);
                    }
                }
            }

            // 7. Residual add
            x.par_chunks_mut(d_model)
                .zip(delta[..total_tok * d_model].par_chunks(d_model))
                .for_each(|(xr, dr)| {
                    for j in 0..d_model { xr[j] += dr[j]; }
                });
        }

        // 8. Final RMSNorm
        let mut h_final = vec![0.0f32; total_tok * d_model];
        h_final
            .par_chunks_mut(d_model)
            .zip(x.par_chunks(d_model))
            .for_each(|(dst, src)| unsafe {
                catapro_cpu_rmsnorm_f32(1, d_model as i32, self.rms_eps, src.as_ptr(), self.final_ln.as_ptr(), dst.as_mut_ptr());
            });

        // 9. Mean pool excluding final EOS token (in FP64 for exact parity)
        let mut mean_out = vec![0.0f32; n_seqs * d_model];
        mean_out.par_chunks_mut(d_model).enumerate().for_each(|(s, dst)| {
            let s0 = cu[s];
            let s1 = cu[s + 1];
            let len = (s1 - s0).saturating_sub(1).max(1);
            let inv = 1.0f64 / (len as f64);
            if d_model <= 1024 {
                let mut acc = [0.0f64; 1024];
                for t in s0..s0 + len {
                    let row = &h_final[t * d_model..(t + 1) * d_model];
                    for j in 0..d_model {
                        acc[j] += row[j] as f64;
                    }
                }
                for j in 0..d_model {
                    dst[j] = (acc[j] * inv) as f32;
                }
            } else {
                let mut acc = vec![0.0f64; d_model];
                for t in s0..s0 + len {
                    let row = &h_final[t * d_model..(t + 1) * d_model];
                    for j in 0..d_model {
                        acc[j] += row[j] as f64;
                    }
                }
                for j in 0..d_model {
                    dst[j] = (acc[j] * inv) as f32;
                }
            }
        });

        Ok((mean_out, if want_per_tok { Some(h_final) } else { None }))
    }
}

/// Fused 10-fold CataPro kinetics head evaluator (runs in exact FP32, <1ms for hundreds of pairs).
pub fn eval_catapro_heads(
    heads: &CataproHeads,
    uniq_prot_embs: &[f32], // [n_prot, 1024]
    n_prot: usize,
    uniq_sbt_feats: &[f32], // [n_sbt, 935]
    n_sbt: usize,
    pair_prot_idx: &[usize],
    pair_sbt_idx: &[usize],
) -> Vec<[f32; 3]> {
    let n_pairs = pair_prot_idx.len();
    if n_pairs == 0 {
        return Vec::new();
    }
    let nf = heads.n_folds;
    let hd = heads.hidden_dim;
    let total_h = heads.n_branches() * hd; // 50 * 256 = 12800
    let p_dim = heads.prot_dim;
    let s_dim = heads.sbt_dim();

    let w_prot = heads.w_prot_all();
    let w_sbt = heads.w_sbt_all();
    let b_dec = heads.b_dec_all();
    let w_out = heads.w_out_all();
    let b_out = heads.b_out_all();
    let w_attn = heads.w_attn_act();
    let b_attn = heads.b_attn_act();
    let alpha = heads.alpha;
    let one_minus_alpha = 1.0f32 - alpha;

    let caps = cpu_caps();
    let use_blas = (caps & CPU_CAP_OPENBLAS) != 0;

    let mut p_proj = vec![0.0f32; n_prot * total_h];
    let mut s_proj = vec![0.0f32; n_sbt * total_h];

    // Parallel N-strip GEMM for unique proteins: [n_prot, 1024] @ [12800, 1024]^T
    {
        let strip = 256usize;
        let n_strips = total_h.div_ceil(strip);
        let a_ptr = SendPtr(uniq_prot_embs.as_ptr());
        let b_ptr = SendPtr(w_prot.as_ptr());
        let c_ptr = SendMutPtr(p_proj.as_mut_ptr());
        (0..n_strips).into_par_iter().for_each(|ns| {
            let n0 = ns * strip;
            let nl = (total_h - n0).min(strip);
            unsafe {
                if use_blas {
                    catapro_cpu_sgemm_nt(n_prot as i32, nl as i32, p_dim as i32, a_ptr.get(), p_dim as i32, b_ptr.get().add(n0 * p_dim), p_dim as i32, c_ptr.get().add(n0), total_h as i32);
                } else {
                    catapro_cpu_sgemm_nt_simd(n_prot as i32, nl as i32, p_dim as i32, a_ptr.get(), p_dim as i32, b_ptr.get().add(n0 * p_dim), p_dim as i32, c_ptr.get().add(n0), total_h as i32);
                }
            }
        });
    }

    // Parallel N-strip GEMM for unique substrates: [n_sbt, 935] @ [12800, 935]^T
    {
        let strip = 256usize;
        let n_strips = total_h.div_ceil(strip);
        let a_ptr = SendPtr(uniq_sbt_feats.as_ptr());
        let b_ptr = SendPtr(w_sbt.as_ptr());
        let c_ptr = SendMutPtr(s_proj.as_mut_ptr());
        (0..n_strips).into_par_iter().for_each(|ns| {
            let n0 = ns * strip;
            let nl = (total_h - n0).min(strip);
            unsafe {
                if use_blas {
                    catapro_cpu_sgemm_nt(n_sbt as i32, nl as i32, s_dim as i32, a_ptr.get(), s_dim as i32, b_ptr.get().add(n0 * s_dim), s_dim as i32, c_ptr.get().add(n0), total_h as i32);
                } else {
                    catapro_cpu_sgemm_nt_simd(n_sbt as i32, nl as i32, s_dim as i32, a_ptr.get(), s_dim as i32, b_ptr.get().add(n0 * s_dim), s_dim as i32, c_ptr.get().add(n0), total_h as i32);
                }
            }
        });
    }

    // Evaluate all pairs in parallel across all 10 folds
    let inv_nf = 1.0f64 / (nf as f64);
    (0..n_pairs)
        .into_par_iter()
        .map(|i| {
            let pp = &p_proj[pair_prot_idx[i] * total_h..(pair_prot_idx[i] + 1) * total_h];
            let sp = &s_proj[pair_sbt_idx[i] * total_h..(pair_sbt_idx[i] + 1) * total_h];

            let eval_simple = |branch: usize| -> f32 {
                let off = branch * hd;
                let wo = &w_out[off..off + hd];
                let mut acc = b_out[branch];
                for j in 0..hd {
                    let h = (pp[off + j] + sp[off + j] + b_dec[off + j]).max(0.0);
                    acc += h * wo[j];
                }
                acc
            };

            let mut sum_kcat = 0.0f64;
            let mut sum_km = 0.0f64;
            let mut sum_act = 0.0f64;
            let mut h_act = [0.0f32; 256];
            let mut logits = [0.0f32; 256];

            for f in 0..nf {
                sum_kcat += eval_simple(f) as f64;
                sum_km += eval_simple(nf + f) as f64;

                let ak = eval_simple(2 * nf + f);
                let am = eval_simple(3 * nf + f);
                let act_branch = 4 * nf + f;
                let off = act_branch * hd;
                for j in 0..hd {
                    h_act[j] = (pp[off + j] + sp[off + j] + b_dec[off + j]).max(0.0);
                }
                let wa = &w_attn[f * hd * hd..(f + 1) * hd * hd];
                let ba = &b_attn[f * hd..(f + 1) * hd];
                let mut lmax = f32::NEG_INFINITY;
                for r in 0..hd {
                    let wrow = &wa[r * hd..(r + 1) * hd];
                    let mut dot = ba[r];
                    for c in 0..hd {
                        dot += wrow[c] * h_act[c];
                    }
                    logits[r] = dot;
                    if dot > lmax { lmax = dot; }
                }
                let mut esum = 0.0f32;
                for v in &mut logits[..hd] {
                    let e = (*v - lmax).exp();
                    *v = e;
                    esum += e;
                }
                let inv_e = 1.0f32 / esum;
                let wo = &w_out[off..off + hd];
                let mut a2 = b_out[act_branch];
                for j in 0..hd {
                    a2 += (logits[j] * inv_e * h_act[j]) * wo[j];
                }
                let act = (ak - am) * one_minus_alpha + a2 * alpha;
                sum_act += act as f64;
            }

            [(sum_kcat * inv_nf) as f32, (sum_km * inv_nf) as f32, (sum_act * inv_nf) as f32]
        })
        .collect()
}
