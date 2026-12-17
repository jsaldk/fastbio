use crate::graph::CsrGraph;
use crate::pdb::ParsedStructure;
use crate::weights::{
    SlaeWeights, T_EDGE_0, T_EDGE_1, T_ENV0, T_ENV1, T_FINAL_0, T_FINAL_1, T_FINAL_2, T_FINAL_3,
    T_LAT0_1, T_LAT0_2, T_LAT0_3, T_LAT0_CENTER, T_LAT0_NEIGHBOR, T_LAT0_RAD, T_LAT1_0, T_LAT1_1,
    T_LAT1_2, T_LAT1_3, T_LIN0_G0, T_LIN0_G1, T_LIN0_G2,
};
use rayon::prelude::*;
use std::sync::OnceLock;

const SQRT_3: f32 = 1.7320508075688772;
const SQRT_5_HALF: f32 = 1.118033988749895;
const SQRT_15: f32 = 3.872983346207417;
const SQRT_15_HALF: f32 = 1.9364916731037085;
const W_INDEX: [usize; 9] = [0, 1, 1, 1, 2, 2, 2, 2, 2];

pub const SLAE_CPU_AMX_BF16: u32 = 1 << 0;
pub const SLAE_CPU_AVX512_BF16: u32 = 1 << 1;
pub const SLAE_CPU_AVX512F: u32 = 1 << 2;
pub const SLAE_CPU_AVX2: u32 = 1 << 3;
pub const SLAE_CPU_OPENBLAS: u32 = 1 << 4;

extern "C" {
    pub fn slae_cpu_init() -> u32;
    pub fn slae_cpu_sgemm_nt(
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
    pub fn slae_cpu_sgemm_nt_simd(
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
    pub fn slae_cpu_silu_f32(x: *mut f32, n: usize);
    pub fn slae_cpu_f32_to_bf16(src: *const f32, dst: *mut u16, n: usize);
    pub fn slae_cpu_amx_pack_b_bf16(w_nk: *const f32, b_packed: *mut u16, n: i32, k: i32);
    pub fn slae_cpu_amx_gemm_bf16(
        m_pad: i32,
        n: i32,
        k: i32,
        a_bf16: *const u16,
        lda: i32,
        b_packed: *const u16,
        c_f32: *mut f32,
        ldc_f32: i32,
        c_bf16: *mut u16,
        ldc_bf16: i32,
        apply_silu: i32,
    );
    pub fn slae_cpu_avx512_gemm_bf16(
        m: i32,
        n: i32,
        k: i32,
        a_bf16: *const u16,
        lda: i32,
        b_packed: *const u16,
        c_f32: *mut f32,
        ldc_f32: i32,
        c_bf16: *mut u16,
        ldc_bf16: i32,
        apply_silu: i32,
    );
    pub fn slae_cpu_tp0_sparse_avx512_bf16(
        n_tile: i32,
        a0: i32,
        e0: i32,
        row_ptr: *const u32,
        sh: *const f32,
        w0_all: *const f32,
        env0: *const f32,
        tp0_g0_bf16: *mut u16,
        tp0_g1_bf16: *mut u16,
        tp0_g2_bf16: *mut u16,
        buf_bf16: *mut u16,
    );
}

static CPU_CAPS: OnceLock<u32> = OnceLock::new();

pub fn cpu_caps() -> u32 {
    *CPU_CAPS.get_or_init(|| unsafe { slae_cpu_init() })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuBackend {
    Auto,
    Amx,
    Avx512Bf16,
    Blas,
    Simd,
    Rust,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuPrecision {
    Auto,
    Bf16,
    Fp32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedCpuMode {
    AmxBf16,
    Avx512Bf16,
    BlasFp32,
    SimdFp32,
    RustFp32,
}

pub struct PackedBf16Weights {
    pub w_lat0_1: Vec<u16>,
    pub w_lat0_2: Vec<u16>,
    pub w_lat0_3: Vec<u16>,
    pub w_env0: Vec<u16>,
    pub w_lin0_g0: Vec<u16>,
    pub w_lin0_g1: Vec<u16>,
    pub w_lin0_g2: Vec<u16>,
    pub w_lat1_0: Vec<u16>,
    pub w_lat1_1: Vec<u16>,
    pub w_lat1_2: Vec<u16>,
    pub w_lat1_3: Vec<u16>,
    pub w_env1: Vec<u16>,
    pub w_final_0: Vec<u16>,
    pub w_final_1: Vec<u16>,
    pub w_final_2: Vec<u16>,
    pub w_final_3: Vec<u16>,
    pub w_edge_0: Vec<u16>,
    pub w_edge_1: Vec<u16>,
}

fn pack_tensor(weights: &SlaeWeights, idx: usize) -> Vec<u16> {
    let (n, k) = weights.shape(idx);
    assert!(n % 32 == 0 && k % 32 == 0, "tensor {idx} ({n}x{k}) not 32-aligned");
    let mut out = vec![0u16; n * k];
    unsafe {
        slae_cpu_amx_pack_b_bf16(weights.tensor(idx).as_ptr(), out.as_mut_ptr(), n as i32, k as i32);
    }
    out
}

pub struct CpuEncoder<'a> {
    pub weights: &'a SlaeWeights,
    pub mode: ResolvedCpuMode,
    pub packed_bf16: Option<PackedBf16Weights>,
}

impl<'a> CpuEncoder<'a> {
    pub fn new(weights: &'a SlaeWeights, backend: CpuBackend, precision: CpuPrecision) -> Self {
        let caps = cpu_caps();
        let fp32_fallback = if (caps & SLAE_CPU_OPENBLAS) != 0 {
            ResolvedCpuMode::BlasFp32
        } else {
            ResolvedCpuMode::SimdFp32
        };
        let mode = match (backend, precision) {
            (CpuBackend::Rust, _) => ResolvedCpuMode::RustFp32,
            (CpuBackend::Simd, _) => ResolvedCpuMode::SimdFp32,
            (CpuBackend::Blas, _) | (_, CpuPrecision::Fp32) => fp32_fallback,
            (CpuBackend::Amx, _) => {
                if (caps & SLAE_CPU_AMX_BF16) != 0 {
                    ResolvedCpuMode::AmxBf16
                } else {
                    fp32_fallback
                }
            }
            (CpuBackend::Avx512Bf16, _) => {
                if (caps & SLAE_CPU_AVX512_BF16) != 0 {
                    ResolvedCpuMode::Avx512Bf16
                } else {
                    fp32_fallback
                }
            }
            (CpuBackend::Auto, CpuPrecision::Auto | CpuPrecision::Bf16) => {
                if (caps & SLAE_CPU_AMX_BF16) != 0 {
                    ResolvedCpuMode::AmxBf16
                } else if (caps & SLAE_CPU_AVX512_BF16) != 0 {
                    ResolvedCpuMode::Avx512Bf16
                } else {
                    fp32_fallback
                }
            }
        };

        let packed_bf16 = match mode {
            ResolvedCpuMode::AmxBf16 | ResolvedCpuMode::Avx512Bf16 => Some(PackedBf16Weights {
                w_lat0_1: pack_tensor(weights, T_LAT0_1),
                w_lat0_2: pack_tensor(weights, T_LAT0_2),
                w_lat0_3: pack_tensor(weights, T_LAT0_3),
                w_env0: pack_tensor(weights, T_ENV0),
                w_lin0_g0: pack_tensor(weights, T_LIN0_G0),
                w_lin0_g1: pack_tensor(weights, T_LIN0_G1),
                w_lin0_g2: pack_tensor(weights, T_LIN0_G2),
                w_lat1_0: pack_tensor(weights, T_LAT1_0),
                w_lat1_1: pack_tensor(weights, T_LAT1_1),
                w_lat1_2: pack_tensor(weights, T_LAT1_2),
                w_lat1_3: pack_tensor(weights, T_LAT1_3),
                w_env1: pack_tensor(weights, T_ENV1),
                w_final_0: pack_tensor(weights, T_FINAL_0),
                w_final_1: pack_tensor(weights, T_FINAL_1),
                w_final_2: pack_tensor(weights, T_FINAL_2),
                w_final_3: pack_tensor(weights, T_FINAL_3),
                w_edge_0: pack_tensor(weights, T_EDGE_0),
                w_edge_1: pack_tensor(weights, T_EDGE_1),
            }),
            _ => None,
        };

        Self {
            weights,
            mode,
            packed_bf16,
        }
    }

    pub fn mode_name(&self) -> &'static str {
        match self.mode {
            ResolvedCpuMode::AmxBf16 => "cpu_amx_bf16",
            ResolvedCpuMode::Avx512Bf16 => "cpu_avx512_bf16",
            ResolvedCpuMode::BlasFp32 => "cpu_openblas_fp32",
            ResolvedCpuMode::SimdFp32 => "cpu_simd_fp32",
            ResolvedCpuMode::RustFp32 => "cpu_rust_fp32",
        }
    }

    /// Encode a single structure into atom embeddings `[n_atoms, 128]`.
    /// Parallelizes across disjoint center-atom tiles using Rayon with zero atomics.
    pub fn encode_atoms(&self, structure: &ParsedStructure, graph: &CsrGraph) -> Vec<f32> {
        let n_atoms = structure.pos.len();
        let tile_atoms = 64usize;
        let n_tiles = (n_atoms + tile_atoms - 1) / tile_atoms;
        let mut atom_out = vec![0.0f32; n_atoms * 128];

        atom_out
            .par_chunks_mut(tile_atoms * 128)
            .enumerate()
            .for_each_init(TileScratch::default, |scratch, (tile_idx, out_slice)| {
                let a0 = tile_idx * tile_atoms;
                let a1 = (a0 + tile_atoms).min(n_atoms);
                debug_assert_eq!(out_slice.len(), (a1 - a0) * 128);
                let _ = n_tiles;
                self.encode_atom_tile(structure, graph, a0, a1, out_slice, scratch);
            });

        atom_out
    }

    fn gemm_fp32(&self, m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], c: &mut [f32], ldc: usize) {
        if m == 0 {
            return;
        }
        match self.mode {
            ResolvedCpuMode::RustFp32 => unsafe {
                // C[m, n] = A[m, k] @ B[n, k]^T -> B has row stride k, col stride 1 -> B^T has rs=1, cs=k
                matrixmultiply::sgemm(
                    m,
                    k,
                    n,
                    1.0,
                    a.as_ptr(),
                    lda as isize,
                    1,
                    b.as_ptr(),
                    1,
                    k as isize,
                    0.0,
                    c.as_mut_ptr(),
                    ldc as isize,
                    1,
                );
            },
            ResolvedCpuMode::SimdFp32 => unsafe {
                slae_cpu_sgemm_nt_simd(
                    m as i32,
                    n as i32,
                    k as i32,
                    a.as_ptr(),
                    lda as i32,
                    b.as_ptr(),
                    k as i32,
                    c.as_mut_ptr(),
                    ldc as i32,
                );
            },
            _ => unsafe {
                slae_cpu_sgemm_nt(
                    m as i32,
                    n as i32,
                    k as i32,
                    a.as_ptr(),
                    lda as i32,
                    b.as_ptr(),
                    k as i32,
                    c.as_mut_ptr(),
                    ldc as i32,
                );
            },
        }
    }

    fn gemm_bf16(
        &self,
        m_real: usize,
        m_pad: usize,
        n: usize,
        k: usize,
        a: &[u16],
        lda: usize,
        b_packed: &[u16],
        c_f32: Option<(&mut [f32], usize)>,
        c_bf16: Option<(&mut [u16], usize)>,
        apply_silu: bool,
    ) {
        let (cf_ptr, ldc_f) = match c_f32 {
            Some((s, l)) => (s.as_mut_ptr(), l as i32),
            None => (std::ptr::null_mut(), 0),
        };
        let (cb_ptr, ldc_b) = match c_bf16 {
            Some((s, l)) => (s.as_mut_ptr(), l as i32),
            None => (std::ptr::null_mut(), 0),
        };
        let silu_flag = if apply_silu { 1 } else { 0 };
        match self.mode {
            ResolvedCpuMode::AmxBf16 => unsafe {
                slae_cpu_amx_gemm_bf16(
                    m_pad as i32,
                    n as i32,
                    k as i32,
                    a.as_ptr(),
                    lda as i32,
                    b_packed.as_ptr(),
                    cf_ptr,
                    ldc_f,
                    cb_ptr,
                    ldc_b,
                    silu_flag,
                );
            },
            ResolvedCpuMode::Avx512Bf16 => unsafe {
                slae_cpu_avx512_gemm_bf16(
                    m_real as i32,
                    n as i32,
                    k as i32,
                    a.as_ptr(),
                    lda as i32,
                    b_packed.as_ptr(),
                    cf_ptr,
                    ldc_f,
                    cb_ptr,
                    ldc_b,
                    silu_flag,
                );
            },
            _ => unreachable!(),
        }
    }

    fn encode_atom_tile(
        &self,
        st: &ParsedStructure,
        graph: &CsrGraph,
        a0: usize,
        a1: usize,
        atom_out: &mut [f32],
        sc: &mut TileScratch,
    ) {
        let n_tile = a1 - a0;
        let e0 = graph.row_ptr[a0] as usize;
        let e1 = graph.row_ptr[a1] as usize;
        let e_tile = e1 - e0;
        if e_tile == 0 {
            atom_out.fill(0.0);
            return;
        }
        let e_pad = (e_tile + 31) & !31;
        let use_bf16 = self.packed_bf16.is_some();
        sc.ensure(n_tile, e_pad, use_bf16);

        let w = self.weights;
        let w_c = w.tensor(T_LAT0_CENTER);
        let w_n = w.tensor(T_LAT0_NEIGHBOR);
        let w_r = w.tensor(T_LAT0_RAD);

        // 1. Fused geometry + SH + Bessel + poly cutoff + lat0_0 + SiLU
        let r_max = w.r_max;
        let inv_rmax = 1.0 / r_max;
        let poly_p = w.poly_p;
        let c0_r = w.per_layer_cutoffs[0];
        let c1_r = w.per_layer_cutoffs[1];
        let c2_r = w.per_layer_cutoffs[2];
        let same_cut = c0_r == r_max && c1_r == r_max && c2_r == r_max;

        for local_a in 0..n_tile {
            let ga = a0 + local_a;
            let pa = st.pos[ga];
            let tc = st.atom_type[ga] as usize;
            let wc_row = &w_c[tc * 128..(tc + 1) * 128];
            let re0 = graph.row_ptr[ga] as usize;
            let re1 = graph.row_ptr[ga + 1] as usize;
            for ge in re0..re1 {
                let le = ge - e0;
                let gn = graph.col_idx[ge] as usize;
                let pn = st.pos[gn];
                let tn = st.atom_type[gn] as usize;
                let wn_row = &w_n[tn * 128..(tn + 1) * 128];

                let dx = pa[0] - pn[0];
                let dy = pa[1] - pn[1];
                let dz = pa[2] - pn[2];
                let d_raw = (dx * dx + dy * dy + dz * dz).sqrt();
                let d = d_raw.max(1e-6);

                let (ux, uy, uz) = if d_raw > 0.0 {
                    let inv = 1.0 / d_raw;
                    (dx * inv, dy * inv, dz * inv)
                } else {
                    (0.0, 0.0, 0.0)
                };

                let sh = &mut sc.sh[le * 9..(le + 1) * 9];
                sh[0] = 1.0;
                sh[1] = SQRT_3 * ux;
                sh[2] = SQRT_3 * uy;
                sh[3] = SQRT_3 * uz;
                sh[4] = SQRT_15 * ux * uz;
                sh[5] = SQRT_15 * ux * uy;
                sh[6] = SQRT_5_HALF * (3.0 * uy * uy - 1.0);
                sh[7] = SQRT_15 * uy * uz;
                sh[8] = SQRT_15_HALF * (uz * uz - ux * ux);

                let cut_rb = poly_cutoff_scalar(d * inv_rmax, poly_p);
                if same_cut {
                    sc.cut0[le] = cut_rb;
                    sc.cut1[le] = cut_rb;
                    sc.cut2[le] = cut_rb;
                } else {
                    sc.cut0[le] = poly_cutoff_scalar(d / c0_r, poly_p);
                    sc.cut1[le] = poly_cutoff_scalar(d / c1_r, poly_p);
                    sc.cut2[le] = poly_cutoff_scalar(d / c2_r, poly_p);
                }

                let inv_d = w.bessel_prefactor / d;
                let mut e_emb = [0.0f32; 8];
                for b in 0..8 {
                    let raw = (w.bessel_weights[b] * d * inv_rmax).sin() * inv_d;
                    e_emb[b] = (raw - w.rb_mean[b]) * w.rb_inv_std[b] * cut_rb;
                }

                let h0_row = &mut sc.h0[le * 128..(le + 1) * 128];
                for j in 0..128 {
                    let mut v = wc_row[j] + wn_row[j];
                    for b in 0..8 {
                        v += e_emb[b] * w_r[b * 128 + j];
                    }
                    h0_row[j] = v / (1.0 + (-v).exp());
                }
            }
        }
        // Zero pad trailing rows for AMX
        if use_bf16 {
            for le in e_tile..e_pad {
                sc.h0[le * 128..(le + 1) * 128].fill(0.0);
            }
            unsafe {
                slae_cpu_f32_to_bf16(sc.h0.as_ptr(), sc.a_bf16.as_mut_ptr(), e_pad * 128);
            }
        }

        // 2. Pass 1 MLPs: h0(128) -> h1(256) -> h2(512) -> lat_raw(1024) -> *cut0 -> env0_weights(384)
        if let Some(pb) = &self.packed_bf16 {
            self.gemm_bf16(e_tile, e_pad, 256, 128, &sc.a_bf16, 128, &pb.w_lat0_1, None, Some((&mut sc.b_bf16, 256)), true);
            self.gemm_bf16(e_tile, e_pad, 512, 256, &sc.b_bf16, 256, &pb.w_lat0_2, None, Some((&mut sc.a_bf16, 512)), true);
            self.gemm_bf16(e_tile, e_pad, 1024, 512, &sc.a_bf16, 512, &pb.w_lat0_3, Some((&mut sc.lat, 1024)), None, false);

            for le in 0..e_tile {
                let c0 = sc.cut0[le];
                let row = &mut sc.lat[le * 1024..(le + 1) * 1024];
                for j in 0..1024 {
                    row[j] *= c0;
                }
                unsafe {
                    slae_cpu_f32_to_bf16(row.as_ptr(), sc.buf_bf16.as_mut_ptr().add(le * 1216), 1024);
                }
            }
            for le in e_tile..e_pad {
                sc.buf_bf16[le * 1216..(le + 1) * 1216].fill(0);
            }
            self.gemm_bf16(e_tile, e_pad, 384, 1024, &sc.buf_bf16, 1216, &pb.w_env0, Some((&mut sc.w0, 384)), None, false);
        } else {
            self.gemm_fp32(e_tile, 256, 128, &sc.h0, 128, w.tensor(T_LAT0_1), &mut sc.t0, 256);
            unsafe { slae_cpu_silu_f32(sc.t0.as_mut_ptr(), e_tile * 256); }
            self.gemm_fp32(e_tile, 512, 256, &sc.t0, 256, w.tensor(T_LAT0_2), &mut sc.t1, 512);
            unsafe { slae_cpu_silu_f32(sc.t1.as_mut_ptr(), e_tile * 512); }
            self.gemm_fp32(e_tile, 1024, 512, &sc.t1, 512, w.tensor(T_LAT0_3), &mut sc.lat, 1024);
            for le in 0..e_tile {
                let c0 = sc.cut0[le];
                let row = &mut sc.lat[le * 1024..(le + 1) * 1024];
                let dst = &mut sc.buf_f32[le * 1216..le * 1216 + 1024];
                for j in 0..1024 {
                    let v = row[j] * c0;
                    row[j] = v;
                    dst[j] = v;
                }
            }
            self.gemm_fp32(e_tile, 384, 1024, &sc.lat, 1024, w.tensor(T_ENV0), &mut sc.w0, 384);
        }

        // 3. Zero-atomic CSR environment reduction -> env0[n_tile, 9, 64]
        csr_env_reduce(
            n_tile,
            a0,
            e0,
            &graph.row_ptr,
            &graph.node_norm,
            &sc.sh,
            &sc.w0,
            384,
            192,
            &mut sc.env,
        );

        // 4. Pass 2: Sparse TP0 (83 non-zeros) + Linear0
        if let Some(pb) = &self.packed_bf16 {
            unsafe {
                slae_cpu_tp0_sparse_avx512_bf16(
                    n_tile as i32,
                    a0 as i32,
                    e0 as i32,
                    graph.row_ptr.as_ptr(),
                    sc.sh.as_ptr(),
                    sc.w0.as_ptr(),
                    sc.env.as_ptr(),
                    sc.tp0_g0_bf16.as_mut_ptr(),
                    sc.tp0_g1_bf16.as_mut_ptr(),
                    sc.tp0_g2_bf16.as_mut_ptr(),
                    sc.buf_bf16.as_mut_ptr(),
                );
            }
            let e3_pad = (e_tile * 3 + 31) & !31;
            let e5_pad = (e_tile * 5 + 31) & !31;
            if e_pad > e_tile {
                sc.tp0_g0_bf16[e_tile * 192..e_pad * 192].fill(0);
            }
            if e3_pad > e_tile * 3 {
                sc.tp0_g1_bf16[e_tile * 3 * 256..e3_pad * 256].fill(0);
            }
            if e5_pad > e_tile * 5 {
                sc.tp0_g2_bf16[e_tile * 5 * 256..e5_pad * 256].fill(0);
            }
            self.gemm_bf16(e_tile, e_pad, 64, 192, &sc.tp0_g0_bf16, 192, &pb.w_lin0_g0, Some((&mut sc.f0, 64)), None, false);
            self.gemm_bf16(e_tile * 3, e3_pad, 64, 256, &sc.tp0_g1_bf16, 256, &pb.w_lin0_g1, Some((&mut sc.f1, 64)), None, false);
            self.gemm_bf16(e_tile * 5, e5_pad, 64, 256, &sc.tp0_g2_bf16, 256, &pb.w_lin0_g2, Some((&mut sc.f2, 64)), None, false);
        } else {
            tp0_sparse_cpu(
                n_tile,
                a0,
                e0,
                &graph.row_ptr,
                &sc.sh,
                &sc.w0,
                &sc.env,
                &w.w3j0,
                &mut sc.tp0_g0,
                &mut sc.tp0_g1,
                &mut sc.tp0_g2,
                Some(&mut sc.buf_f32),
                None,
            );
            self.gemm_fp32(e_tile, 64, 192, &sc.tp0_g0, 192, w.tensor(T_LIN0_G0), &mut sc.f0, 64);
            self.gemm_fp32(e_tile * 3, 64, 256, &sc.tp0_g1, 256, w.tensor(T_LIN0_G1), &mut sc.f1, 64);
            self.gemm_fp32(e_tile * 5, 64, 256, &sc.tp0_g2, 256, w.tensor(T_LIN0_G2), &mut sc.f2, 64);
        }

        // Latent1 MLP + ResNet1 + Env1 weights
        let r_old0 = w.res_old[0];
        let r_new0 = w.res_new[0];
        if let Some(pb) = &self.packed_bf16 {
            self.gemm_bf16(e_tile, e_pad, 1024, 1216, &sc.buf_bf16, 1216, &pb.w_lat1_0, None, Some((&mut sc.a_bf16, 1024)), true);
            self.gemm_bf16(e_tile, e_pad, 1024, 1024, &sc.a_bf16, 1024, &pb.w_lat1_1, None, Some((&mut sc.b_bf16, 1024)), true);
            self.gemm_bf16(e_tile, e_pad, 1024, 1024, &sc.b_bf16, 1024, &pb.w_lat1_2, None, Some((&mut sc.a_bf16, 1024)), true);
            self.gemm_bf16(e_tile, e_pad, 1024, 1024, &sc.a_bf16, 1024, &pb.w_lat1_3, Some((&mut sc.t0, 1024)), None, false);

            for le in 0..e_tile {
                let s = r_new0 * sc.cut1[le];
                let lat_row = &mut sc.lat[le * 1024..(le + 1) * 1024];
                let new_row = &sc.t0[le * 1024..(le + 1) * 1024];
                for j in 0..1024 {
                    lat_row[j] = r_old0 * lat_row[j] + s * new_row[j];
                }
                unsafe {
                    slae_cpu_f32_to_bf16(lat_row.as_ptr(), sc.buf_bf16.as_mut_ptr().add(le * 1216), 1024);
                }
            }
            self.gemm_bf16(e_tile, e_pad, 192, 1024, &sc.buf_bf16, 1216, &pb.w_env1, Some((&mut sc.w1, 192)), None, false);
        } else {
            self.gemm_fp32(e_tile, 1024, 1216, &sc.buf_f32, 1216, w.tensor(T_LAT1_0), &mut sc.t0, 1024);
            unsafe { slae_cpu_silu_f32(sc.t0.as_mut_ptr(), e_tile * 1024); }
            self.gemm_fp32(e_tile, 1024, 1024, &sc.t0, 1024, w.tensor(T_LAT1_1), &mut sc.t1, 1024);
            unsafe { slae_cpu_silu_f32(sc.t1.as_mut_ptr(), e_tile * 1024); }
            self.gemm_fp32(e_tile, 1024, 1024, &sc.t1, 1024, w.tensor(T_LAT1_2), &mut sc.t0, 1024);
            unsafe { slae_cpu_silu_f32(sc.t0.as_mut_ptr(), e_tile * 1024); }
            self.gemm_fp32(e_tile, 1024, 1024, &sc.t0, 1024, w.tensor(T_LAT1_3), &mut sc.t1, 1024);
            for le in 0..e_tile {
                let s = r_new0 * sc.cut1[le];
                let lat_row = &mut sc.lat[le * 1024..(le + 1) * 1024];
                let new_row = &sc.t1[le * 1024..(le + 1) * 1024];
                let dst = &mut sc.buf_f32[le * 1216..le * 1216 + 1024];
                for j in 0..1024 {
                    let v = r_old0 * lat_row[j] + s * new_row[j];
                    lat_row[j] = v;
                    dst[j] = v;
                }
            }
            self.gemm_fp32(e_tile, 192, 1024, &sc.lat, 1024, w.tensor(T_ENV1), &mut sc.w1, 192);
        }

        // 5. Zero-atomic CSR environment reduction -> env1[n_tile, 9, 64]
        csr_env_reduce(
            n_tile,
            a0,
            e0,
            &graph.row_ptr,
            &graph.node_norm,
            &sc.sh,
            &sc.w1,
            192,
            0,
            &mut sc.env,
        );

        // 6. Pass 3: Diagonal TP1 -> buf[:, 1024..1216]
        tp1_diag_cpu(
            n_tile,
            a0,
            e0,
            &graph.row_ptr,
            &sc.f0,
            &sc.f1,
            &sc.f2,
            &sc.env,
            w.w3j1_diag,
            if use_bf16 { None } else { Some(&mut sc.buf_f32) },
            if use_bf16 { Some(&mut sc.buf_bf16) } else { None },
        );

        // Final MLP + ResNet2 + Edge MLP
        let r_old1 = w.res_old[1];
        let r_new1 = w.res_new[1];
        if let Some(pb) = &self.packed_bf16 {
            self.gemm_bf16(e_tile, e_pad, 1024, 1216, &sc.buf_bf16, 1216, &pb.w_final_0, None, Some((&mut sc.a_bf16, 1024)), true);
            self.gemm_bf16(e_tile, e_pad, 1024, 1024, &sc.a_bf16, 1024, &pb.w_final_1, None, Some((&mut sc.b_bf16, 1024)), true);
            self.gemm_bf16(e_tile, e_pad, 1024, 1024, &sc.b_bf16, 1024, &pb.w_final_2, None, Some((&mut sc.a_bf16, 1024)), true);
            self.gemm_bf16(e_tile, e_pad, 1024, 1024, &sc.a_bf16, 1024, &pb.w_final_3, Some((&mut sc.t0, 1024)), None, false);

            for le in 0..e_tile {
                let s = r_new1 * sc.cut2[le];
                let lat_row = &mut sc.lat[le * 1024..(le + 1) * 1024];
                let new_row = &sc.t0[le * 1024..(le + 1) * 1024];
                for j in 0..1024 {
                    lat_row[j] = r_old1 * lat_row[j] + s * new_row[j];
                }
                unsafe {
                    slae_cpu_f32_to_bf16(lat_row.as_ptr(), sc.a_bf16.as_mut_ptr().add(le * 1024), 1024);
                }
            }
            for le in e_tile..e_pad {
                sc.a_bf16[le * 1024..(le + 1) * 1024].fill(0);
            }
            self.gemm_bf16(e_tile, e_pad, 1024, 1024, &sc.a_bf16, 1024, &pb.w_edge_0, None, Some((&mut sc.b_bf16, 1024)), true);
            self.gemm_bf16(e_tile, e_pad, 128, 1024, &sc.b_bf16, 1024, &pb.w_edge_1, Some((&mut sc.edge_eng, 128)), None, false);
        } else {
            self.gemm_fp32(e_tile, 1024, 1216, &sc.buf_f32, 1216, w.tensor(T_FINAL_0), &mut sc.t0, 1024);
            unsafe { slae_cpu_silu_f32(sc.t0.as_mut_ptr(), e_tile * 1024); }
            self.gemm_fp32(e_tile, 1024, 1024, &sc.t0, 1024, w.tensor(T_FINAL_1), &mut sc.t1, 1024);
            unsafe { slae_cpu_silu_f32(sc.t1.as_mut_ptr(), e_tile * 1024); }
            self.gemm_fp32(e_tile, 1024, 1024, &sc.t1, 1024, w.tensor(T_FINAL_2), &mut sc.t0, 1024);
            unsafe { slae_cpu_silu_f32(sc.t0.as_mut_ptr(), e_tile * 1024); }
            self.gemm_fp32(e_tile, 1024, 1024, &sc.t0, 1024, w.tensor(T_FINAL_3), &mut sc.t1, 1024);
            for le in 0..e_tile {
                let s = r_new1 * sc.cut2[le];
                let lat_row = &mut sc.lat[le * 1024..(le + 1) * 1024];
                let new_row = &sc.t1[le * 1024..(le + 1) * 1024];
                for j in 0..1024 {
                    lat_row[j] = r_old1 * lat_row[j] + s * new_row[j];
                }
            }
            self.gemm_fp32(e_tile, 1024, 1024, &sc.lat, 1024, w.tensor(T_EDGE_0), &mut sc.t0, 1024);
            unsafe { slae_cpu_silu_f32(sc.t0.as_mut_ptr(), e_tile * 1024); }
            self.gemm_fp32(e_tile, 128, 1024, &sc.t0, 1024, w.tensor(T_EDGE_1), &mut sc.edge_eng, 128);
        }

        // 7. Zero-atomic CSR edge -> atom sum + node_norm
        for local_a in 0..n_tile {
            let ga = a0 + local_a;
            let re0 = graph.row_ptr[ga] as usize;
            let re1 = graph.row_ptr[ga + 1] as usize;
            let dst = &mut atom_out[local_a * 128..(local_a + 1) * 128];
            dst.fill(0.0);
            for ge in re0..re1 {
                let le = ge - e0;
                let src = &sc.edge_eng[le * 128..(le + 1) * 128];
                for j in 0..128 {
                    dst[j] += src[j];
                }
            }
            let norm = graph.node_norm[ga];
            for j in 0..128 {
                dst[j] *= norm;
            }
        }
    }
}

#[inline]
fn poly_cutoff_scalar(u: f32, p: f32) -> f32 {
    if u >= 1.0 {
        return 0.0;
    }
    if p == 6.0 {
        let u2 = u * u;
        let u4 = u2 * u2;
        let u6 = u4 * u2;
        1.0 - 28.0 * u6 + 48.0 * (u6 * u) - 21.0 * (u6 * u2)
    } else {
        let up = u.powf(p);
        1.0 - ((p + 1.0) * (p + 2.0) * 0.5) * up
            + (p * (p + 2.0)) * (up * u)
            - (p * (p + 1.0) * 0.5) * (up * u * u)
    }
}

fn csr_env_reduce(
    n_tile: usize,
    a0: usize,
    e0: usize,
    row_ptr: &[u32],
    node_norm: &[f32],
    sh: &[f32],
    w_all: &[f32],
    w_stride: usize,
    w_col_off: usize,
    env: &mut [f32], // [n_tile, 9, 64]
) {
    for local_a in 0..n_tile {
        let ga = a0 + local_a;
        let re0 = row_ptr[ga] as usize;
        let re1 = row_ptr[ga + 1] as usize;
        let env_a = &mut env[local_a * 576..(local_a + 1) * 576];
        env_a.fill(0.0);
        for ge in re0..re1 {
            let le = ge - e0;
            let sh_e = &sh[le * 9..(le + 1) * 9];
            let w_base = le * w_stride + w_col_off;
            for i in 0..9 {
                let s = sh_e[i];
                let w_l = &w_all[w_base + W_INDEX[i] * 64..w_base + (W_INDEX[i] + 1) * 64];
                let dst = &mut env_a[i * 64..(i + 1) * 64];
                for u in 0..64 {
                    dst[u] += s * w_l[u];
                }
            }
        }
        let norm = node_norm[ga];
        for v in env_a.iter_mut() {
            *v *= norm;
        }
    }
}

fn tp0_sparse_cpu(
    n_tile: usize,
    a0: usize,
    e0: usize,
    row_ptr: &[u32],
    sh: &[f32],
    w0_all: &[f32], // [E, 384], edge weights at [0..192] = [l=3, u=64]
    env0: &[f32],   // [n_tile, 9, 64]
    w3j0: &[crate::weights::W3jEntry],
    tp0_g0: &mut [f32], // [E, 3*64]
    tp0_g1: &mut [f32], // [E*3, 4*64]
    tp0_g2: &mut [f32], // [E*5, 4*64]
    mut buf_f32: Option<&mut [f32]>,
    mut buf_bf16: Option<&mut [u16]>,
) {
    let mut x1 = [0.0f32; 9 * 64];
    let mut out_k = [0.0f32; 35 * 64];

    for local_a in 0..n_tile {
        let ga = a0 + local_a;
        let re0 = row_ptr[ga] as usize;
        let re1 = row_ptr[ga + 1] as usize;
        let x2 = &env0[local_a * 576..(local_a + 1) * 576];

        for ge in re0..re1 {
            let le = ge - e0;
            let sh_e = &sh[le * 9..(le + 1) * 9];
            let w_e = &w0_all[le * 384..le * 384 + 192];
            for i in 0..9 {
                let s = sh_e[i];
                let wl = &w_e[W_INDEX[i] * 64..(W_INDEX[i] + 1) * 64];
                let dst = &mut x1[i * 64..(i + 1) * 64];
                for u in 0..64 {
                    dst[u] = s * wl[u];
                }
            }
            out_k.fill(0.0);
            for entry in w3j0 {
                let c = entry.val;
                let a = &x1[entry.i as usize * 64..(entry.i as usize + 1) * 64];
                let b = &x2[entry.j as usize * 64..(entry.j as usize + 1) * 64];
                let dst = &mut out_k[entry.k as usize * 64..(entry.k as usize + 1) * 64];
                for u in 0..64 {
                    dst[u] += c * a[u] * b[u];
                }
            }

            // k=0..3 -> tp0_g0[le, 0..192] AND scalars0 in buf[le, 1024..1216]
            tp0_g0[le * 192..(le + 1) * 192].copy_from_slice(&out_k[0..192]);
            if let Some(bf) = buf_f32.as_deref_mut() {
                bf[le * 1216 + 1024..le * 1216 + 1216].copy_from_slice(&out_k[0..192]);
            }
            if let Some(bb) = buf_bf16.as_deref_mut() {
                unsafe {
                    slae_cpu_f32_to_bf16(
                        out_k.as_ptr(),
                        bb.as_mut_ptr().add(le * 1216 + 1024),
                        192,
                    );
                }
            }

            // k=3..15 -> p in 0..4, m in 0..3 -> tp0_g1[(le*3 + m)*256 + p*64..+64]
            for p in 0..4 {
                for m in 0..3 {
                    let k = 3 + p * 3 + m;
                    let dst = (le * 3 + m) * 256 + p * 64;
                    tp0_g1[dst..dst + 64].copy_from_slice(&out_k[k * 64..(k + 1) * 64]);
                }
            }
            // k=15..35 -> p in 0..4, m in 0..5 -> tp0_g2[(le*5 + m)*256 + p*64..+64]
            for p in 0..4 {
                for m in 0..5 {
                    let k = 15 + p * 5 + m;
                    let dst = (le * 5 + m) * 256 + p * 64;
                    tp0_g2[dst..dst + 64].copy_from_slice(&out_k[k * 64..(k + 1) * 64]);
                }
            }
        }
    }
}

fn tp1_diag_cpu(
    n_tile: usize,
    a0: usize,
    e0: usize,
    row_ptr: &[u32],
    f0: &[f32], // [E, 64]
    f1: &[f32], // [E*3, 64]
    f2: &[f32], // [E*5, 64]
    env1: &[f32], // [n_tile, 9, 64]
    w3j1_diag: [f32; 3],
    mut buf_f32: Option<&mut [f32]>,
    mut buf_bf16: Option<&mut [u16]>,
) {
    let mut s = [0.0f32; 192];
    for local_a in 0..n_tile {
        let ga = a0 + local_a;
        let re0 = row_ptr[ga] as usize;
        let re1 = row_ptr[ga + 1] as usize;
        let e1 = &env1[local_a * 576..(local_a + 1) * 576];

        for ge in re0..re1 {
            let le = ge - e0;
            let f0_e = &f0[le * 64..(le + 1) * 64];
            let f1_e = &f1[le * 192..(le + 1) * 192];
            let f2_e = &f2[le * 320..(le + 1) * 320];

            let c0 = w3j1_diag[0];
            let c1 = w3j1_diag[1];
            let c2 = w3j1_diag[2];
            for u in 0..64 {
                s[u] = f0_e[u] * e1[u] * c0;
                s[64 + u] = (f1_e[u] * e1[64 + u]
                    + f1_e[64 + u] * e1[128 + u]
                    + f1_e[128 + u] * e1[192 + u])
                    * c1;
                s[128 + u] = (f2_e[u] * e1[256 + u]
                    + f2_e[64 + u] * e1[320 + u]
                    + f2_e[128 + u] * e1[384 + u]
                    + f2_e[192 + u] * e1[448 + u]
                    + f2_e[256 + u] * e1[512 + u])
                    * c2;
            }
            if let Some(bf) = buf_f32.as_deref_mut() {
                bf[le * 1216 + 1024..le * 1216 + 1216].copy_from_slice(&s);
            }
            if let Some(bb) = buf_bf16.as_deref_mut() {
                unsafe {
                    slae_cpu_f32_to_bf16(s.as_ptr(), bb.as_mut_ptr().add(le * 1216 + 1024), 192);
                }
            }
        }
    }
}

#[derive(Default)]
struct TileScratch {
    sh: Vec<f32>,
    cut0: Vec<f32>,
    cut1: Vec<f32>,
    cut2: Vec<f32>,
    h0: Vec<f32>,
    lat: Vec<f32>,
    w0: Vec<f32>,
    w1: Vec<f32>,
    env: Vec<f32>,
    tp0_g0: Vec<f32>,
    tp0_g1: Vec<f32>,
    tp0_g2: Vec<f32>,
    f0: Vec<f32>,
    f1: Vec<f32>,
    f2: Vec<f32>,
    t0: Vec<f32>,
    t1: Vec<f32>,
    buf_f32: Vec<f32>,
    edge_eng: Vec<f32>,
    // BF16 buffers
    a_bf16: Vec<u16>,
    b_bf16: Vec<u16>,
    buf_bf16: Vec<u16>,
    tp0_g0_bf16: Vec<u16>,
    tp0_g1_bf16: Vec<u16>,
    tp0_g2_bf16: Vec<u16>,
}

impl TileScratch {
    fn ensure(&mut self, n_tile: usize, e_pad: usize, use_bf16: bool) {
        if self.sh.len() < e_pad * 9 {
            self.sh.resize(e_pad * 9, 0.0);
            self.cut0.resize(e_pad, 0.0);
            self.cut1.resize(e_pad, 0.0);
            self.cut2.resize(e_pad, 0.0);
            self.h0.resize(e_pad * 128, 0.0);
            self.lat.resize(e_pad * 1024, 0.0);
            self.w0.resize(e_pad * 384, 0.0);
            self.w1.resize(e_pad * 192, 0.0);
            self.f0.resize(e_pad * 64, 0.0);
            self.f1.resize((e_pad * 3 + 32) * 64, 0.0);
            self.f2.resize((e_pad * 5 + 32) * 64, 0.0);
            self.t0.resize(e_pad * 1024, 0.0);
            self.t1.resize(e_pad * 1024, 0.0);
            self.edge_eng.resize(e_pad * 128, 0.0);
            if !use_bf16 {
                self.tp0_g0.resize(e_pad * 192, 0.0);
                self.tp0_g1.resize(e_pad * 3 * 256, 0.0);
                self.tp0_g2.resize(e_pad * 5 * 256, 0.0);
                self.buf_f32.resize(e_pad * 1216, 0.0);
            }
        }
        if use_bf16 && self.buf_bf16.len() < e_pad * 1216 {
            self.a_bf16.resize(e_pad * 1024, 0);
            self.b_bf16.resize(e_pad * 1024, 0);
            self.buf_bf16.resize(e_pad * 1216, 0);
            self.tp0_g0_bf16.resize(e_pad * 192, 0);
            self.tp0_g1_bf16.resize((e_pad * 3 + 32) * 256, 0);
            self.tp0_g2_bf16.resize((e_pad * 5 + 32) * 256, 0);
        }
        if self.env.len() < n_tile * 576 {
            self.env.resize(n_tile * 576, 0.0);
        }
    }
}

/// Pool contiguous atom embeddings `[n_atoms, 128]` into residue embeddings `[n_res, 128]` (mean)
/// and protein embedding `[128]` (mean over residues or atoms).
pub fn pool_embeddings(
    atom_emb: &[f32],
    res_atom_ptr: &[u32],
    atom_level_graph_pool: bool,
) -> (Vec<f32>, [f32; 128]) {
    let n_res = res_atom_ptr.len().saturating_sub(1);
    let mut res_emb = vec![0.0f32; n_res * 128];
    for r in 0..n_res {
        let a0 = res_atom_ptr[r] as usize;
        let a1 = res_atom_ptr[r + 1] as usize;
        let cnt = (a1 - a0).max(1) as f32;
        let inv = 1.0 / cnt;
        let dst = &mut res_emb[r * 128..(r + 1) * 128];
        for a in a0..a1 {
            let src = &atom_emb[a * 128..(a + 1) * 128];
            for j in 0..128 {
                dst[j] += src[j];
            }
        }
        for j in 0..128 {
            dst[j] *= inv;
        }
    }

    let mut prot_emb = [0.0f32; 128];
    if atom_level_graph_pool {
        let n_atoms = atom_emb.len() / 128;
        if n_atoms > 0 {
            let inv = 1.0 / (n_atoms as f32);
            for a in 0..n_atoms {
                let src = &atom_emb[a * 128..(a + 1) * 128];
                for j in 0..128 {
                    prot_emb[j] += src[j];
                }
            }
            for j in 0..128 {
                prot_emb[j] *= inv;
            }
        }
    } else if n_res > 0 {
        let inv = 1.0 / (n_res as f32);
        for r in 0..n_res {
            let src = &res_emb[r * 128..(r + 1) * 128];
            for j in 0..128 {
                prot_emb[j] += src[j];
            }
        }
        for j in 0..128 {
            prot_emb[j] *= inv;
        }
    }
    (res_emb, prot_emb)
}
