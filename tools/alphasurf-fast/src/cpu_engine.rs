//! Multi-ISA CPU spectral solver and AlphaSurfCleanroomEncoder engine.
//! Supports Intel AMX-BF16, AVX-512 BF16, lock-free register-blocked AVX-512F / AVX2+FMA FP32,
//! optional dlopen OpenBLAS, and portable scalar fallback.

use crate::surface::PreparedSurface;
use crate::weights::AlphaSurfWeights;
use anyhow::{bail, Result};

pub const ASURF_CPU_AMX_BF16: u32 = 1 << 0;
pub const ASURF_CPU_AVX512_BF16: u32 = 1 << 1;
pub const ASURF_CPU_AVX512F: u32 = 1 << 2;
pub const ASURF_CPU_AVX2: u32 = 1 << 3;
pub const ASURF_CPU_OPENBLAS: u32 = 1 << 4;

#[repr(C)]
pub struct AsurfLdlFactor {
    pub n: i32,
    pub nnz_l: i32,
    pub sigma_pos: f64,
    pub n_comp: i32,
    pub perm: *mut i32,
    pub inv_perm: *mut i32,
    pub lp: *mut i32,
    pub li: *mut i32,
    pub lx: *mut f64,
    pub d_inv: *mut f64,
    pub inv_sqrt_m: *mut f64,
    pub comp_id: *mut i32,
    pub comp_norm: *mut f64,
}

extern "C" {
    pub fn alphasurf_cpu_init() -> u32;
    pub fn alphasurf_cpu_sgemm_nt(
        m: i32,
        n: i32,
        k: i32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        c: *mut f32,
        ldc: i32,
    );
    pub fn alphasurf_cpu_sgemm_nn_bias(
        m: i32,
        n: i32,
        k: i32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        bias: *const f32,
        c: *mut f32,
        ldc: i32,
    );
    pub fn alphasurf_cpu_sgemm_nn(
        m: i32,
        n: i32,
        k: i32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        c: *mut f32,
        ldc: i32,
    );
    pub fn alphasurf_cpu_sgemm_tn(
        m: i32,
        n: i32,
        k: i32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        c: *mut f32,
        ldc: i32,
    );
    pub fn alphasurf_cpu_f32_to_bf16(src: *const f32, dst: *mut u16, n: usize);
    pub fn alphasurf_cpu_amx_pack_b_bf16(w_nk: *const f32, b_packed: *mut u16, n: i32, k: i32);
    pub fn alphasurf_cpu_amx_gemm_bf16_bias(
        m_pad: i32,
        n: i32,
        k: i32,
        a_bf16: *const u16,
        lda: i32,
        b_packed: *const u16,
        bias: *const f32,
        c_f32: *mut f32,
        ldc_f32: i32,
    );
    pub fn alphasurf_cpu_avx512_gemm_bf16_bias(
        m: i32,
        n: i32,
        k: i32,
        a_bf16: *const u16,
        lda: i32,
        b_packed: *const u16,
        bias: *const f32,
        c_f32: *mut f32,
        ldc_f32: i32,
    );
    pub fn alphasurf_ldl_factor(
        n: i32,
        l_col_ptr: *const i32,
        l_row_idx: *const i32,
        l_val: *const f64,
        mass: *const f64,
        out: *mut AsurfLdlFactor,
    ) -> i32;
    pub fn alphasurf_ldl_free(f: *mut AsurfLdlFactor);
    pub fn alphasurf_spectral_solve_cpu(
        n: i32,
        k: i32,
        l_col_ptr: *const i32,
        l_row_idx: *const i32,
        l_val: *const f64,
        mass: *const f64,
        evals_out: *mut f32,
        evecs_out: *mut f32,
    ) -> i32;
    pub fn alphasurf_cpu_gelu_f32(x: *mut f32, n: usize);
    pub fn alphasurf_cpu_layernorm_f32(
        n: i32,
        d: i32,
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
    );
    pub fn alphasurf_cpu_res_layernorm_f32(
        n: i32,
        d: i32,
        x: *const f32,
        delta: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
    );
    pub fn alphasurf_cpu_edge_grad_concat_f32(
        n: i32,
        d: i32,
        features: *const f32,
        diffused: *const f32,
        grad_ptr: *const i32,
        grad_nbr: *const i32,
        grad_inv_deg: *const f32,
        cat_out: *mut f32,
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuPrecision {
    Fp32,
    Bf16,
}

pub fn cpu_caps() -> u32 {
    unsafe { alphasurf_cpu_init() }
}

pub fn cpu_caps_string(caps: u32) -> String {
    let mut parts = Vec::new();
    if (caps & ASURF_CPU_AMX_BF16) != 0 {
        parts.push("AMX-BF16");
    }
    if (caps & ASURF_CPU_AVX512_BF16) != 0 {
        parts.push("AVX-512-BF16");
    }
    if (caps & ASURF_CPU_AVX512F) != 0 {
        parts.push("AVX-512F");
    }
    if (caps & ASURF_CPU_AVX2) != 0 {
        parts.push("AVX2+FMA");
    }
    if (caps & ASURF_CPU_OPENBLAS) != 0 {
        parts.push("OpenBLAS(dlopen)");
    }
    if parts.is_empty() {
        "scalar".to_string()
    } else {
        parts.join(", ")
    }
}

/// Spectral eigenbasis (`k'` smallest eigenpairs of `L phi = lambda M phi`, f32).
#[derive(Debug, Clone)]
pub struct SpectralBasis {
    pub n_points: usize,
    pub k: usize,
    pub eigenvalues: Vec<f32>,  // [k] ascending, >= 0
    pub eigenvectors: Vec<f32>, // [n_points, k] row-major, M-orthonormal
}

/// Compute `k' = min(k_req, n_vertices - 2)` smallest eigenpairs on CPU.
pub fn compute_spectral_basis_cpu(surf: &PreparedSurface, k_req: usize) -> Result<SpectralBasis> {
    let n = surf.n_vertices;
    if n < 4 {
        bail!("mesh too small for a spectral basis: {n} vertices");
    }
    let k = k_req.min(n - 2);
    if k < 2 {
        bail!("mesh too small for a spectral basis: {n} vertices");
    }
    let mut evals = vec![0.0f32; k];
    let mut evecs = vec![0.0f32; n * k];
    let rc = unsafe {
        alphasurf_spectral_solve_cpu(
            n as i32,
            k as i32,
            surf.laplacian_lower.col_ptr.as_ptr(),
            surf.laplacian_lower.row_idx.as_ptr(),
            surf.laplacian_lower.values.as_ptr(),
            surf.mass.as_ptr(),
            evals.as_mut_ptr(),
            evecs.as_mut_ptr(),
        )
    };
    if rc != 0 {
        bail!("CPU spectral eigensolver failed with code {rc} (n={n}, k={k})");
    }
    Ok(SpectralBasis {
        n_points: n,
        k,
        eigenvalues: evals,
        eigenvectors: evecs,
    })
}

fn transpose_nk_to_kn(w_nk: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut w_kn = vec![0.0f32; k * n];
    for r in 0..n {
        for c in 0..k {
            w_kn[c * n + r] = w_nk[r * k + c];
        }
    }
    w_kn
}

/// Pre-transposed FP32 weights `[K, N]` for zero-reduction register-blocked `sgemm_nn_bias`.
struct TransposedFp32Weights {
    stem_0: Vec<f32>,
    stem_2: Vec<f32>,
    update_0: Vec<Vec<f32>>,
    update_2: Vec<Vec<f32>>,
    output_1: Vec<f32>,
}

/// Packed BF16 weights for AMX-BF16 / AVX-512 BF16 linear layers.
struct PackedBf16Weights {
    stem_2: Vec<u16>,
    update_0: Vec<Vec<u16>>,
    update_2: Vec<Vec<u16>>,
    output_1: Vec<u16>,
}

pub struct CpuEngine {
    pub weights: AlphaSurfWeights,
    pub caps: u32,
    pub precision: CpuPrecision,
    fp32_kn: TransposedFp32Weights,
    packed_bf16: Option<PackedBf16Weights>,
}

impl CpuEngine {
    pub fn new(weights: AlphaSurfWeights, precision: CpuPrecision) -> Self {
        let caps = cpu_caps();
        let d = weights.dim;
        let od = weights.output_dim;
        let stem_in = weights.stem_in_dim;

        let fp32_kn = TransposedFp32Weights {
            stem_0: transpose_nk_to_kn(&weights.stem_0_weight, d, stem_in),
            stem_2: transpose_nk_to_kn(&weights.stem_2_weight, d, d),
            update_0: weights
                .blocks
                .iter()
                .map(|b| transpose_nk_to_kn(&b.update_0_weight, 2 * d, 3 * d))
                .collect(),
            update_2: weights
                .blocks
                .iter()
                .map(|b| transpose_nk_to_kn(&b.update_2_weight, d, 2 * d))
                .collect(),
            output_1: transpose_nk_to_kn(&weights.output_weight, od, d),
        };

        let use_bf16 = precision == CpuPrecision::Bf16
            && (caps & (ASURF_CPU_AMX_BF16 | ASURF_CPU_AVX512_BF16)) != 0
            && (d % 32 == 0)
            && (od % 32 == 0);

        let packed_bf16 = if use_bf16 {
            let pack = |w: &[f32], n: usize, k: usize| -> Vec<u16> {
                let mut buf = vec![0u16; n * k];
                unsafe {
                    alphasurf_cpu_amx_pack_b_bf16(w.as_ptr(), buf.as_mut_ptr(), n as i32, k as i32);
                }
                buf
            };
            let stem_2 = pack(&weights.stem_2_weight, d, d);
            let mut update_0 = Vec::with_capacity(weights.depth);
            let mut update_2 = Vec::with_capacity(weights.depth);
            for b in &weights.blocks {
                update_0.push(pack(&b.update_0_weight, 2 * d, 3 * d));
                update_2.push(pack(&b.update_2_weight, d, 2 * d));
            }
            let output_1 = pack(&weights.output_weight, od, d);
            Some(PackedBf16Weights {
                stem_2,
                update_0,
                update_2,
                output_1,
            })
        } else {
            None
        };

        Self {
            weights,
            caps,
            precision,
            fp32_kn,
            packed_bf16,
        }
    }

    pub fn backend_name(&self) -> &'static str {
        if self.packed_bf16.is_some() {
            if (self.caps & ASURF_CPU_AMX_BF16) != 0 {
                "CPU-AMX-BF16"
            } else {
                "CPU-AVX512-BF16"
            }
        } else if (self.caps & ASURF_CPU_OPENBLAS) != 0 {
            "CPU-OpenBLAS-FP32"
        } else if (self.caps & ASURF_CPU_AVX512F) != 0 {
            "CPU-AVX512F-FP32"
        } else if (self.caps & ASURF_CPU_AVX2) != 0 {
            "CPU-AVX2-FP32"
        } else {
            "CPU-Scalar-FP32"
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn linear_add_bias(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        w_kn: &[f32],
        w_bf16: Option<&[u16]>,
        bias: &[f32],
        out: &mut [f32],
        a_bf16_scratch: &mut [u16],
        amx_c_scratch: &mut [f32],
    ) {
        if let Some(bp) = w_bf16 {
            if (self.caps & ASURF_CPU_AMX_BF16) != 0 {
                let m_pad = ((m + 31) / 32) * 32;
                unsafe {
                    alphasurf_cpu_f32_to_bf16(a.as_ptr(), a_bf16_scratch.as_mut_ptr(), m * k);
                }
                if m_pad > m {
                    a_bf16_scratch[m * k..m_pad * k].fill(0);
                }
                if m_pad == m {
                    unsafe {
                        alphasurf_cpu_amx_gemm_bf16_bias(
                            m_pad as i32,
                            n as i32,
                            k as i32,
                            a_bf16_scratch.as_ptr(),
                            k as i32,
                            bp.as_ptr(),
                            bias.as_ptr(),
                            out.as_mut_ptr(),
                            n as i32,
                        );
                    }
                } else {
                    unsafe {
                        alphasurf_cpu_amx_gemm_bf16_bias(
                            m_pad as i32,
                            n as i32,
                            k as i32,
                            a_bf16_scratch.as_ptr(),
                            k as i32,
                            bp.as_ptr(),
                            bias.as_ptr(),
                            amx_c_scratch.as_mut_ptr(),
                            n as i32,
                        );
                    }
                    out[..m * n].copy_from_slice(&amx_c_scratch[..m * n]);
                }
                return;
            } else {
                unsafe {
                    alphasurf_cpu_f32_to_bf16(a.as_ptr(), a_bf16_scratch.as_mut_ptr(), m * k);
                    alphasurf_cpu_avx512_gemm_bf16_bias(
                        m as i32,
                        n as i32,
                        k as i32,
                        a_bf16_scratch.as_ptr(),
                        k as i32,
                        bp.as_ptr(),
                        bias.as_ptr(),
                        out.as_mut_ptr(),
                        n as i32,
                    );
                }
                return;
            }
        }
        unsafe {
            alphasurf_cpu_sgemm_nn_bias(
                m as i32,
                n as i32,
                k as i32,
                a.as_ptr(),
                k as i32,
                w_kn.as_ptr(),
                n as i32,
                bias.as_ptr(),
                out.as_mut_ptr(),
                n as i32,
            );
        }
    }

    /// Encode one prepared surface + spectral basis into per-vertex `[N, output_dim]` f32 embeddings.
    /// Matches `AlphaSurfCleanroomEncoder(execution_mode="serial_fused_cached")`.
    pub fn encode_surface(
        &self,
        surf: &PreparedSurface,
        basis: &SpectralBasis,
    ) -> Result<Vec<f32>> {
        let n = surf.n_vertices;
        let k = basis.k;
        let d = self.weights.dim;
        let od = self.weights.output_dim;
        let stem_in = self.weights.stem_in_dim;

        // Pre-allocate reusable scratch buffers (zero heap allocs inside the 6-block loop!)
        let m_pad = ((n + 31) / 32) * 32;
        let mut a_bf16_scratch = if self.packed_bf16.is_some() {
            vec![0u16; m_pad * (3 * d)]
        } else {
            Vec::new()
        };
        let mut amx_c_scratch = if self.packed_bf16.is_some() && m_pad != n {
            vec![0.0f32; m_pad * od.max(2 * d)]
        } else {
            Vec::new()
        };

        // 1. Stem: Linear(14 -> 128) + GELU + Linear(128 -> 128)
        let mut x = vec![0.0f32; n * d];
        let mut h = vec![0.0f32; n * d];
        self.linear_add_bias(
            n,
            d,
            stem_in,
            &surf.encoder_inputs,
            &self.fp32_kn.stem_0,
            None, // K=14 not multiple of 32; keep FP32 exact
            &self.weights.stem_0_bias,
            &mut h,
            &mut a_bf16_scratch,
            &mut amx_c_scratch,
        );
        unsafe {
            alphasurf_cpu_gelu_f32(h.as_mut_ptr(), h.len());
        }
        self.linear_add_bias(
            n,
            d,
            d,
            &h,
            &self.fp32_kn.stem_2,
            self.packed_bf16.as_ref().map(|p| p.stem_2.as_slice()),
            &self.weights.stem_2_bias,
            &mut x,
            &mut a_bf16_scratch,
            &mut amx_c_scratch,
        );

        // Precompute weighted eigenvectors `phi_m[n, k] = phi[n, k] * mass[n]` (f32)
        let mut phi_m = vec![0.0f32; n * k];
        for i in 0..n {
            let mi = surf.mass[i] as f32;
            let src = &basis.eigenvectors[i * k..(i + 1) * k];
            let dst = &mut phi_m[i * k..(i + 1) * k];
            for j in 0..k {
                dst[j] = src[j] * mi;
            }
        }

        let mut coeffs = vec![0.0f32; k * d];
        let mut diffused = vec![0.0f32; n * d];
        let mut cat_buf = vec![0.0f32; n * 3 * d];
        let mut mlp_hid = vec![0.0f32; n * 2 * d];
        let mut delta = vec![0.0f32; n * d];
        let mut x_next = vec![0.0f32; n * d];

        for (bi, blk) in self.weights.blocks.iter().enumerate() {
            unsafe {
                alphasurf_cpu_sgemm_tn(
                    k as i32,
                    d as i32,
                    n as i32,
                    phi_m.as_ptr(),
                    k as i32,
                    x.as_ptr(),
                    d as i32,
                    coeffs.as_mut_ptr(),
                    d as i32,
                );
            }
            for m in 0..k {
                let ev = basis.eigenvalues[m];
                let crow = &mut coeffs[m * d..(m + 1) * d];
                for c in 0..d {
                    crow[c] *= (-ev * blk.time[c]).exp();
                }
            }
            unsafe {
                alphasurf_cpu_sgemm_nn(
                    n as i32,
                    d as i32,
                    k as i32,
                    basis.eigenvectors.as_ptr(),
                    k as i32,
                    coeffs.as_ptr(),
                    d as i32,
                    diffused.as_mut_ptr(),
                    d as i32,
                );
                alphasurf_cpu_edge_grad_concat_f32(
                    n as i32,
                    d as i32,
                    x.as_ptr(),
                    diffused.as_ptr(),
                    surf.grad_ptr.as_ptr(),
                    surf.grad_nbr.as_ptr(),
                    surf.grad_inv_deg.as_ptr(),
                    cat_buf.as_mut_ptr(),
                );
            }
            self.linear_add_bias(
                n,
                2 * d,
                3 * d,
                &cat_buf,
                &self.fp32_kn.update_0[bi],
                self.packed_bf16.as_ref().map(|p| p.update_0[bi].as_slice()),
                &blk.update_0_bias,
                &mut mlp_hid,
                &mut a_bf16_scratch,
                &mut amx_c_scratch,
            );
            unsafe {
                alphasurf_cpu_gelu_f32(mlp_hid.as_mut_ptr(), mlp_hid.len());
            }
            self.linear_add_bias(
                n,
                d,
                2 * d,
                &mlp_hid,
                &self.fp32_kn.update_2[bi],
                self.packed_bf16.as_ref().map(|p| p.update_2[bi].as_slice()),
                &blk.update_2_bias,
                &mut delta,
                &mut a_bf16_scratch,
                &mut amx_c_scratch,
            );
            unsafe {
                alphasurf_cpu_res_layernorm_f32(
                    n as i32,
                    d as i32,
                    x.as_ptr(),
                    delta.as_ptr(),
                    blk.norm_weight.as_ptr(),
                    blk.norm_bias.as_ptr(),
                    x_next.as_mut_ptr(),
                );
            }
            std::mem::swap(&mut x, &mut x_next);
        }

        unsafe {
            alphasurf_cpu_layernorm_f32(
                n as i32,
                d as i32,
                x.as_ptr(),
                self.weights.output_norm_weight.as_ptr(),
                self.weights.output_norm_bias.as_ptr(),
                h.as_mut_ptr(),
            );
        }
        let mut out = vec![0.0f32; n * od];
        self.linear_add_bias(
            n,
            od,
            d,
            &h,
            &self.fp32_kn.output_1,
            self.packed_bf16.as_ref().map(|p| p.output_1.as_slice()),
            &self.weights.output_bias,
            &mut out,
            &mut a_bf16_scratch,
            &mut amx_c_scratch,
        );
        Ok(out)
    }
}

/// Mean|std(ddof=0)|min|max pooling of per-vertex `[n_points, dim]` embeddings -> `[4*dim]` f32.
/// Matches `alphasurf.runtime.alphasurf.pool_alphasurf_embeddings` exactly.
pub fn pool_protein_embeddings(point_embeddings: &[f32], dim: usize) -> Vec<f32> {
    let n = point_embeddings.len() / dim;
    let mut out = vec![0.0f32; 4 * dim];
    if n == 0 {
        return out;
    }
    let inv_n = 1.0 / (n as f64);
    let mut mean = vec![0.0f64; dim];
    let mut min_v = vec![f32::INFINITY; dim];
    let mut max_v = vec![f32::NEG_INFINITY; dim];

    for i in 0..n {
        let row = &point_embeddings[i * dim..(i + 1) * dim];
        for c in 0..dim {
            let v = row[c];
            mean[c] += v as f64;
            if v < min_v[c] {
                min_v[c] = v;
            }
            if v > max_v[c] {
                max_v[c] = v;
            }
        }
    }
    for c in 0..dim {
        mean[c] *= inv_n;
    }
    let mut var = vec![0.0f64; dim];
    for i in 0..n {
        let row = &point_embeddings[i * dim..(i + 1) * dim];
        for c in 0..dim {
            let d = (row[c] as f64) - mean[c];
            var[c] += d * d;
        }
    }
    for c in 0..dim {
        out[c] = mean[c] as f32;
        out[dim + c] = (var[c] * inv_n).sqrt() as f32;
        out[2 * dim + c] = min_v[c];
        out[3 * dim + c] = max_v[c];
    }
    out
}

/// Area-weighted per-residue pooling matching standard `alphasurf_residue.parquet` pooling.
/// Returns `(residue_embeddings[n_res * dim], surface_area[n_res], n_points[n_res])`.
/// Buried residues (0 surface points) get NaN embedding and 0.0 surface area (quantized to -1).
pub fn pool_residue_embeddings(
    point_embeddings: &[f32],
    vertex_area: &[f64],
    vertex_residue: &[i32],
    n_residues: usize,
    dim: usize,
) -> (Vec<f32>, Vec<f32>, Vec<i32>) {
    let n_pts = vertex_area.len();
    let mut sums = vec![0.0f64; n_residues * dim];
    let mut weights = vec![0.0f64; n_residues];
    let mut counts = vec![0i32; n_residues];

    for i in 0..n_pts {
        let r = vertex_residue[i] as usize;
        if r >= n_residues {
            continue;
        }
        let a = vertex_area[i];
        weights[r] += a;
        counts[r] += 1;
        let src = &point_embeddings[i * dim..(i + 1) * dim];
        let dst = &mut sums[r * dim..(r + 1) * dim];
        for c in 0..dim {
            dst[c] += (src[c] as f64) * a;
        }
    }

    let mut res_emb = vec![f32::NAN; n_residues * dim];
    let mut surf_area = vec![0.0f32; n_residues];
    for r in 0..n_residues {
        if counts[r] == 0 {
            continue;
        }
        let w = weights[r];
        surf_area[r] = w as f32;
        let inv_w = 1.0 / w.max(1e-12);
        let src = &sums[r * dim..(r + 1) * dim];
        let dst = &mut res_emb[r * dim..(r + 1) * dim];
        for c in 0..dim {
            dst[c] = (src[c] * inv_w) as f32;
        }
    }
    (res_emb, surf_area, counts)
}
