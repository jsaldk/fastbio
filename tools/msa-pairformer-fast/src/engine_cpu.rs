use crate::msa::{DIM_LOGITS, MASK_TOK, PAD_TOK};
use crate::weights::{ContactRefs, LayerRefs, MpfWeights, OpmRefs, PwaRefs, TransRefs, TriMultRefs};
use rayon::prelude::*;
use std::ffi::c_int;

const DIM_MSA: usize = 464;
const DIM_PAIR: usize = 256;
const DIM_MSA_IN: usize = 28;
const DIM_OPM: usize = 16;
const DIM_QK: usize = 128;
const HEADS: usize = 8;
const HEAD_DIM: usize = 32;
const DIM_INNER: usize = HEADS * HEAD_DIM;
const MSA_TRANS_INNER: usize = DIM_MSA * 4;
const PAIR_TRANS_INNER: usize = DIM_PAIR * 4;
const RPE_IN: usize = 139;
const LN_EPS: f32 = 1e-5;
const OPM_EPS: f32 = 1e-32;

extern "C" {
    pub fn mpf_cpu_init() -> c_int;
    pub fn mpf_cpu_has_avx2() -> c_int;
    pub fn mpf_cpu_has_openblas() -> c_int;
    fn mpf_cpu_sgemm_nt(
        m: c_int, n: c_int, k: c_int,
        a: *const f32, lda: c_int,
        b: *const f32, ldb: c_int,
        beta: f32, c: *mut f32, ldc: c_int,
    );
    fn mpf_cpu_sgemm_nn(
        m: c_int, n: c_int, k: c_int,
        a: *const f32, lda: c_int,
        b: *const f32, ldb: c_int,
        beta: f32, c: *mut f32, ldc: c_int,
    );
    fn mpf_cpu_sgemm_tn(
        m: c_int, n: c_int, k: c_int,
        a: *const f32, lda: c_int,
        b: *const f32, ldb: c_int,
        beta: f32, c: *mut f32, ldc: c_int,
    );
}

#[inline]
fn sgemm_nt_par(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
    if m >= 16 {
        let chunk = (m / rayon::current_num_threads().max(1)).clamp(8, 64);
        c.par_chunks_mut(chunk * n)
            .enumerate()
            .for_each(|(ci, c_blk)| {
                let r0 = ci * chunk;
                let rm = c_blk.len() / n;
                let a_blk = &a[r0 * k..(r0 + rm) * k];
                unsafe {
                    mpf_cpu_sgemm_nt(
                        rm as c_int, n as c_int, k as c_int,
                        a_blk.as_ptr(), k as c_int,
                        b.as_ptr(), k as c_int,
                        beta, c_blk.as_mut_ptr(), n as c_int,
                    );
                }
            });
    } else {
        unsafe {
            mpf_cpu_sgemm_nt(
                m as c_int, n as c_int, k as c_int,
                a.as_ptr(), k as c_int,
                b.as_ptr(), k as c_int,
                beta, c.as_mut_ptr(), n as c_int,
            );
        }
    }
}

#[inline]
fn sgemm_nt_strided_par(
    m: usize, n: usize, k: usize,
    a: &[f32], lda: usize,
    b: &[f32], beta: f32, c: &mut [f32],
) {
    let chunk = (m / rayon::current_num_threads().max(1)).clamp(8, 64);
    c.par_chunks_mut(chunk * n)
        .enumerate()
        .for_each(|(ci, c_blk)| {
            let r0 = ci * chunk;
            let rm = c_blk.len() / n;
            let a_blk = &a[r0 * lda..];
            unsafe {
                mpf_cpu_sgemm_nt(
                    rm as c_int, n as c_int, k as c_int,
                    a_blk.as_ptr(), lda as c_int,
                    b.as_ptr(), k as c_int,
                    beta, c_blk.as_mut_ptr(), n as c_int,
                );
            }
        });
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn layernorm_rows(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32], d: usize) {
    out.par_chunks_mut(d)
        .zip(x.par_chunks(d))
        .for_each(|(yr, xr)| {
            let mut sum = 0.0f32;
            for &v in xr {
                sum += v;
            }
            let mean = sum / d as f32;
            let mut var = 0.0f32;
            for &v in xr {
                let diff = v - mean;
                var += diff * diff;
            }
            let inv_std = 1.0 / (var / d as f32 + LN_EPS).sqrt();
            for j in 0..d {
                yr[j] = (xr[j] - mean) * inv_std * w[j] + b[j];
            }
        });
}

struct CpuPwa {
    msa_ln_w: Vec<f32>,
    msa_ln_b: Vec<f32>,
    msa_vg_w: Vec<f32>,
    pair_ln_w: Vec<f32>,
    pair_ln_b: Vec<f32>,
    pair_attn_w: Vec<f32>,
    to_out_w: Vec<f32>,
}

struct CpuTrans {
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    w0: Vec<f32>,
    w2: Vec<f32>,
}

struct CpuOpm {
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    left_w: Vec<f32>,
    right_w: Vec<f32>,
    to_pair_w: Vec<f32>,
    to_pair_b: Vec<f32>,
    q_proj_w: Vec<f32>,
    k_proj_w: Vec<f32>,
    q_norm_w: Vec<f32>,
    q_norm_b: Vec<f32>,
    k_norm_w: Vec<f32>,
    k_norm_b: Vec<f32>,
    lambda_full: f32,
}

struct CpuTri {
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    lr_proj_w: Vec<f32>,
    out_gate_w: Vec<f32>,
    out_norm_w: Vec<f32>,
    out_norm_b: Vec<f32>,
    to_out_w: Vec<f32>,
}

struct CpuLayer {
    pwa: CpuPwa,
    msa_trans: CpuTrans,
    opm: CpuOpm,
    tri_out: CpuTri,
    tri_in: CpuTri,
    pair_trans: CpuTrans,
}

struct CpuContact {
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    weight: Vec<f32>,
    bias: f32,
}

pub struct CpuMpfEngine {
    pub depth: usize,
    pub contact_layer: usize,
    pub confind_layer: usize,
    rpe_w: Vec<f32>,
    token_bond_w: Vec<f32>,
    msa_init_w: Vec<f32>,
    layers: Vec<CpuLayer>,
    final_pwa: CpuPwa,
    final_trans: CpuTrans,
    lm_init_ln_w: Vec<f32>,
    lm_init_ln_b: Vec<f32>,
    lm_dense_w: Vec<f32>,
    lm_dense_b: Vec<f32>,
    lm_pre_ln_w: Vec<f32>,
    lm_pre_ln_b: Vec<f32>,
    lm_w: Vec<f32>,
    lm_b: Vec<f32>,
    cb_head: CpuContact,
    confind_head: CpuContact,
}

impl CpuMpfEngine {
    pub fn backend_desc() -> String {
        let blas = unsafe { mpf_cpu_init() } == 1;
        let avx2 = unsafe { mpf_cpu_has_avx2() } == 1;
        if blas {
            "openblas+rayon".to_string()
        } else if avx2 {
            "avx2+fma+rayon".to_string()
        } else {
            "scalar+rayon".to_string()
        }
    }

    pub fn from_weights(w: &MpfWeights) -> Self {
        unsafe { mpf_cpu_init() };
        let load_pwa = |p: &PwaRefs| CpuPwa {
            msa_ln_w: w.bf16_slice_as_f32(p.msa_ln_w, DIM_MSA),
            msa_ln_b: w.bf16_slice_as_f32(p.msa_ln_b, DIM_MSA),
            msa_vg_w: w.bf16_slice_as_f32(p.msa_vg_w, DIM_INNER * 2 * DIM_MSA),
            pair_ln_w: w.bf16_slice_as_f32(p.pair_ln_w, DIM_PAIR),
            pair_ln_b: w.bf16_slice_as_f32(p.pair_ln_b, DIM_PAIR),
            pair_attn_w: w.bf16_slice_as_f32(p.pair_attn_w, HEADS * DIM_PAIR),
            to_out_w: w.bf16_slice_as_f32(p.to_out_w, DIM_MSA * DIM_INNER),
        };
        let load_trans = |t: &TransRefs, d: usize, d_in: usize| CpuTrans {
            norm_w: w.bf16_slice_as_f32(t.norm_w, d),
            norm_b: w.bf16_slice_as_f32(t.norm_b, d),
            w0: w.bf16_slice_as_f32(t.w0, d_in * 2 * d),
            w2: w.bf16_slice_as_f32(t.w2, d * d_in),
        };
        let load_tri = |t: &TriMultRefs| CpuTri {
            norm_w: w.bf16_slice_as_f32(t.norm_w, DIM_PAIR),
            norm_b: w.bf16_slice_as_f32(t.norm_b, DIM_PAIR),
            lr_proj_w: w.bf16_slice_as_f32(t.lr_proj_w, DIM_PAIR * 4 * DIM_PAIR),
            out_gate_w: w.bf16_slice_as_f32(t.out_gate_w, DIM_PAIR * DIM_PAIR),
            out_norm_w: w.bf16_slice_as_f32(t.out_norm_w, DIM_PAIR),
            out_norm_b: w.bf16_slice_as_f32(t.out_norm_b, DIM_PAIR),
            to_out_w: w.bf16_slice_as_f32(t.to_out_w, DIM_PAIR * DIM_PAIR),
        };
        let load_opm = |o: &OpmRefs| {
            let lq1 = w.bf16_slice_as_f32(o.lambda_q1, DIM_QK);
            let lk1 = w.bf16_slice_as_f32(o.lambda_k1, DIM_QK);
            let lq2 = w.bf16_slice_as_f32(o.lambda_q2, DIM_QK);
            let lk2 = w.bf16_slice_as_f32(o.lambda_k2, DIM_QK);
            let mut d1 = 0.0f64;
            let mut d2 = 0.0f64;
            for i in 0..DIM_QK {
                d1 += lq1[i] as f64 * lk1[i] as f64;
                d2 += lq2[i] as f64 * lk2[i] as f64;
            }
            let lambda_full = (d1 as f32).exp() - (d2 as f32).exp() + o.lambda_init_bf16;
            CpuOpm {
                norm_w: w.bf16_slice_as_f32(o.norm_w, DIM_MSA),
                norm_b: w.bf16_slice_as_f32(o.norm_b, DIM_MSA),
                left_w: w.bf16_slice_as_f32(o.left_w, DIM_OPM * DIM_MSA),
                right_w: w.bf16_slice_as_f32(o.right_w, DIM_OPM * DIM_MSA),
                to_pair_w: w.bf16_slice_as_f32(o.to_pair_w, DIM_PAIR * 2 * DIM_OPM * DIM_OPM),
                to_pair_b: w.bf16_slice_as_f32(o.to_pair_b, DIM_PAIR * 2),
                q_proj_w: w.bf16_slice_as_f32(o.q_proj_w, DIM_QK * 2 * DIM_MSA),
                k_proj_w: w.bf16_slice_as_f32(o.k_proj_w, DIM_QK * 2 * DIM_MSA),
                q_norm_w: w.bf16_slice_as_f32(o.q_norm_w, DIM_QK),
                q_norm_b: w.bf16_slice_as_f32(o.q_norm_b, DIM_QK),
                k_norm_w: w.bf16_slice_as_f32(o.k_norm_w, DIM_QK),
                k_norm_b: w.bf16_slice_as_f32(o.k_norm_b, DIM_QK),
                lambda_full,
            }
        };
        let load_contact = |c: &ContactRefs| CpuContact {
            norm_w: w.f32_slice(c.norm_w, DIM_PAIR),
            norm_b: w.f32_slice(c.norm_b, DIM_PAIR),
            weight: w.f32_slice(c.weight, DIM_PAIR),
            bias: w.scalar_f32(c.bias),
        };
        let layers: Vec<CpuLayer> = w
            .layers
            .iter()
            .map(|l: &LayerRefs| CpuLayer {
                pwa: load_pwa(&l.pwa),
                msa_trans: load_trans(&l.msa_trans, DIM_MSA, MSA_TRANS_INNER),
                opm: load_opm(&l.opm),
                tri_out: load_tri(&l.tri_out),
                tri_in: load_tri(&l.tri_in),
                pair_trans: load_trans(&l.pair_trans, DIM_PAIR, PAIR_TRANS_INNER),
            })
            .collect();

        Self {
            depth: w.meta.depth,
            contact_layer: w.meta.contact_layer,
            confind_layer: w.meta.confind_layer,
            rpe_w: w.bf16_slice_as_f32(w.rpe_w, DIM_PAIR * RPE_IN),
            token_bond_w: w.bf16_slice_as_f32(w.token_bond_w, DIM_PAIR),
            msa_init_w: w.bf16_slice_as_f32(w.msa_init_w, DIM_MSA * DIM_MSA_IN),
            layers,
            final_pwa: load_pwa(&w.final_pwa),
            final_trans: load_trans(&w.final_trans, DIM_MSA, MSA_TRANS_INNER),
            lm_init_ln_w: w.bf16_slice_as_f32(w.lm_init_ln_w, DIM_MSA),
            lm_init_ln_b: w.bf16_slice_as_f32(w.lm_init_ln_b, DIM_MSA),
            lm_dense_w: w.bf16_slice_as_f32(w.lm_dense_w, DIM_MSA * 2 * DIM_MSA),
            lm_dense_b: w.bf16_slice_as_f32(w.lm_dense_b, DIM_MSA * 2),
            lm_pre_ln_w: w.bf16_slice_as_f32(w.lm_pre_ln_w, DIM_MSA),
            lm_pre_ln_b: w.bf16_slice_as_f32(w.lm_pre_ln_b, DIM_MSA),
            lm_w: w.bf16_slice_as_f32(w.lm_w, DIM_LOGITS * DIM_MSA),
            lm_b: w.bf16_slice_as_f32(w.lm_b, DIM_LOGITS),
            cb_head: load_contact(&w.cb_head),
            confind_head: load_contact(&w.confind_head),
        }
    }

    pub fn forward(
        &self,
        base_tokens: &[i32],
        s: usize,
        l: usize,
        mask_pos: Option<usize>,
        want_contacts: bool,
    ) -> (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>) {
        let (logits, cb, cf, _) = self.forward_with_embeddings(base_tokens, s, l, mask_pos, want_contacts);
        (logits, cb, cf)
    }

    /// Run forward pass and also return the final query MSA representation
    /// `[L, 464]` float32 after `final_msa_transition`, right before `LMHead.init_ln`.
    pub fn forward_with_embeddings(
        &self,
        base_tokens: &[i32],
        s: usize,
        l: usize,
        mask_pos: Option<usize>,
        want_contacts: bool,
    ) -> (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>, Vec<f32>) {
        let ll = l * l;
        // Build masks
        let mut full_mask = vec![false; s * l];
        let mut col_mask = vec![false; l];
        let mut row_mask = vec![false; s];
        for si in 0..s {
            for i in 0..l {
                let valid = base_tokens[si * l + i] != PAD_TOK;
                full_mask[si * l + i] = valid;
                if valid {
                    col_mask[i] = true;
                    row_mask[si] = true;
                }
            }
        }

        // Init MSA [S, L, 464]
        let mut msa = vec![0.0f32; s * l * DIM_MSA];
        for si in 0..s {
            for i in 0..l {
                let mut tok = base_tokens[si * l + i];
                if si == 0 && mask_pos == Some(i) {
                    tok = MASK_TOK;
                }
                let t = if (0..DIM_MSA_IN as i32).contains(&tok) { tok as usize } else { 20 };
                let dst = &mut msa[(si * l + i) * DIM_MSA..(si * l + i + 1) * DIM_MSA];
                for d in 0..DIM_MSA {
                    dst[d] = self.msa_init_w[d * DIM_MSA_IN + t];
                }
            }
        }

        // Init Pair [L, L, 256]
        let mut pair = vec![0.0f32; ll * DIM_PAIR];
        for i in 0..l {
            for j in 0..l {
                let diff = i as isize - j as isize;
                let d_tok = (diff + 32).clamp(0, 64) as usize;
                let is_bond = diff == 1 || diff == -1;
                let dst = &mut pair[(i * l + j) * DIM_PAIR..(i * l + j + 1) * DIM_PAIR];
                for d in 0..DIM_PAIR {
                    let base = d * RPE_IN;
                    let mut v = self.rpe_w[base + 32]
                        + self.rpe_w[base + 66 + d_tok]
                        + self.rpe_w[base + 132]
                        + self.rpe_w[base + 138];
                    if is_bond {
                        v += self.token_bond_w[d];
                    }
                    dst[d] = v;
                }
            }
        }

        let mut cb_out = None;
        let mut confind_out = None;

        for li in 0..self.depth {
            let lw = &self.layers[li];
            self.run_pwa(&lw.pwa, &mut msa, &pair, &col_mask, s, l, false);
            self.run_trans(&lw.msa_trans, &mut msa, s * l, DIM_MSA, MSA_TRANS_INNER);
            self.run_opm(&lw.opm, &msa, &mut pair, &col_mask, &row_mask, &full_mask, s, l);
            self.run_tri_mult(&lw.tri_out, &mut pair, &col_mask, l, false);
            self.run_tri_mult(&lw.tri_in, &mut pair, &col_mask, l, true);
            self.run_trans(&lw.pair_trans, &mut pair, ll, DIM_PAIR, PAIR_TRANS_INNER);

            if want_contacts {
                if li == self.contact_layer {
                    cb_out = Some(self.run_contact(&self.cb_head, &pair, l));
                }
                if li == self.confind_layer {
                    confind_out = Some(self.run_contact(&self.confind_head, &pair, l));
                }
            }
        }

        // Final query row only
        let mut msa_q = msa[..l * DIM_MSA].to_vec();
        self.run_pwa(&self.final_pwa, &mut msa_q, &pair, &col_mask, 1, l, true);
        self.run_trans(&self.final_trans, &mut msa_q, l, DIM_MSA, MSA_TRANS_INNER);
        let logits = self.run_lm_head(&msa_q, l);

        (logits, cb_out, confind_out, msa_q)
    }

    fn run_pwa(&self, pw: &CpuPwa, msa: &mut [f32], pair: &[f32], col_mask: &[bool], s: usize, l: usize, _qonly: bool) {
        let ll = l * l;
        let mut zn = vec![0.0f32; ll * DIM_PAIR];
        layernorm_rows(pair, &pw.pair_ln_w, &pw.pair_ln_b, &mut zn, DIM_PAIR);
        let mut b_raw = vec![0.0f32; ll * HEADS];
        sgemm_nt_par(ll, HEADS, DIM_PAIR, &zn, &pw.pair_attn_w, 0.0, &mut b_raw);

        let mut attn_w = vec![0.0f32; HEADS * ll];
        attn_w.par_chunks_mut(l).enumerate().for_each(|(hi, row)| {
            let h = hi / l;
            let i = hi % l;
            let mut mx = f32::NEG_INFINITY;
            for j in 0..l {
                if col_mask[j] {
                    let v = b_raw[(i * l + j) * HEADS + h];
                    if v > mx { mx = v; }
                }
            }
            let mut sum = 0.0f32;
            for j in 0..l {
                if col_mask[j] {
                    let e = (b_raw[(i * l + j) * HEADS + h] - mx).exp();
                    row[j] = e;
                    sum += e;
                } else {
                    row[j] = 0.0;
                }
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for v in row.iter_mut() {
                *v *= inv;
            }
        });

        let sl = s * l;
        let mut mn = vec![0.0f32; sl * DIM_MSA];
        layernorm_rows(msa, &pw.msa_ln_w, &pw.msa_ln_b, &mut mn, DIM_MSA);
        let mut vg = vec![0.0f32; sl * DIM_INNER * 2];
        sgemm_nt_par(sl, DIM_INNER * 2, DIM_MSA, &mn, &pw.msa_vg_w, 0.0, &mut vg);

        // Pack V [H, L, S*32]
        let sd = s * HEAD_DIM;
        let mut v_pk = vec![0.0f32; HEADS * l * sd];
        for si in 0..s {
            for i in 0..l {
                let row = &vg[(si * l + i) * DIM_INNER * 2..];
                for h in 0..HEADS {
                    let dst = &mut v_pk[(h * l + i) * sd + si * HEAD_DIM..(h * l + i) * sd + (si + 1) * HEAD_DIM];
                    dst.copy_from_slice(&row[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                }
            }
        }

        let mut out_pk = vec![0.0f32; HEADS * l * sd];
        out_pk.par_chunks_mut(l * sd).enumerate().for_each(|(h, ob)| {
            let ab = &attn_w[h * ll..(h + 1) * ll];
            let vb = &v_pk[h * l * sd..(h + 1) * l * sd];
            unsafe {
                mpf_cpu_sgemm_nn(
                    l as c_int, sd as c_int, l as c_int,
                    ab.as_ptr(), l as c_int,
                    vb.as_ptr(), sd as c_int,
                    0.0, ob.as_mut_ptr(), sd as c_int,
                );
            }
        });

        let mut out_final = vec![0.0f32; sl * DIM_INNER];
        out_final.par_chunks_mut(DIM_INNER).enumerate().for_each(|(idx, dst)| {
            let si = idx / l;
            let i = idx % l;
            let g_row = &vg[idx * DIM_INNER * 2 + DIM_INNER..];
            for h in 0..HEADS {
                let pk = &out_pk[(h * l + i) * sd + si * HEAD_DIM..];
                for d in 0..HEAD_DIM {
                    let k = h * HEAD_DIM + d;
                    dst[k] = pk[d] * sigmoid(g_row[k]);
                }
            }
        });

        sgemm_nt_par(sl, DIM_MSA, DIM_INNER, &out_final, &pw.to_out_w, 1.0, msa);
    }

    fn run_trans(&self, tw: &CpuTrans, x: &mut [f32], rows: usize, dim: usize, dim_in: usize) {
        let mut xn = vec![0.0f32; rows * dim];
        layernorm_rows(x, &tw.norm_w, &tw.norm_b, &mut xn, dim);
        let mut h = vec![0.0f32; rows * dim_in * 2];
        sgemm_nt_par(rows, dim_in * 2, dim, &xn, &tw.w0, 0.0, &mut h);
        h.par_chunks_mut(dim_in * 2).for_each(|row| {
            for k in 0..dim_in {
                row[k] = silu(row[dim_in + k]) * row[k];
            }
        });
        sgemm_nt_strided_par(rows, dim, dim_in, &h, dim_in * 2, &tw.w2, 1.0, x);
    }

    fn run_opm(
        &self, opm: &CpuOpm, msa: &[f32], pair: &mut [f32],
        col_mask: &[bool], row_mask: &[bool], full_mask: &[bool], s: usize, l: usize,
    ) {
        let sl = s * l;
        let ll = l * l;
        let mut mn = vec![0.0f32; sl * DIM_MSA];
        layernorm_rows(msa, &opm.norm_w, &opm.norm_b, &mut mn, DIM_MSA);

        let mut q = vec![0.0f32; l * DIM_QK * 2];
        sgemm_nt_par(l, DIM_QK * 2, DIM_MSA, &mn[..l * DIM_MSA], &opm.q_proj_w, 0.0, &mut q);
        let mut k = vec![0.0f32; sl * DIM_QK * 2];
        sgemm_nt_par(sl, DIM_QK * 2, DIM_MSA, &mn, &opm.k_proj_w, 0.0, &mut k);

        let mut qn = vec![0.0f32; l * DIM_QK * 2];
        let mut kn = vec![0.0f32; sl * DIM_QK * 2];
        layernorm_rows(&q, &opm.q_norm_w, &opm.q_norm_b, &mut qn, DIM_QK);
        layernorm_rows(&k, &opm.k_norm_w, &opm.k_norm_b, &mut kn, DIM_QK);

        let scale = (DIM_QK as f32).powf(-0.5);
        let mut diff_logits = vec![-1e9f32; s];
        diff_logits.par_iter_mut().enumerate().for_each(|(si, out)| {
            if !row_mask[si] { return; }
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            let mut cnt = 0.0f32;
            for i in 0..l {
                if !full_mask[si * l + i] { continue; }
                cnt += 1.0;
                let q0 = &qn[i * 2 * DIM_QK..i * 2 * DIM_QK + DIM_QK];
                let q1 = &qn[i * 2 * DIM_QK + DIM_QK..(i + 1) * 2 * DIM_QK];
                let k0 = &kn[(si * l + i) * 2 * DIM_QK..(si * l + i) * 2 * DIM_QK + DIM_QK];
                let k1 = &kn[(si * l + i) * 2 * DIM_QK + DIM_QK..(si * l + i + 1) * 2 * DIM_QK];
                let mut d0 = 0.0f32;
                let mut d1 = 0.0f32;
                for d in 0..DIM_QK {
                    d0 += q0[d] * k0[d];
                    d1 += q1[d] * k1[d];
                }
                sum0 += d0 * scale;
                sum1 += d1 * scale;
            }
            let inv = 1.0 / (cnt + OPM_EPS);
            *out = (sum0 * inv) - opm.lambda_full * (sum1 * inv);
        });

        let mx = diff_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<f32> = diff_logits.iter().map(|&v| (v - mx).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        for e in exps.iter_mut() {
            *e = (*e / sum_e + OPM_EPS).sqrt();
        }

        let mut a = vec![0.0f32; sl * DIM_OPM];
        let mut b = vec![0.0f32; sl * DIM_OPM];
        sgemm_nt_par(sl, DIM_OPM, DIM_MSA, &mn, &opm.left_w, 0.0, &mut a);
        sgemm_nt_par(sl, DIM_OPM, DIM_MSA, &mn, &opm.right_w, 0.0, &mut b);
        for si in 0..s {
            for i in 0..l {
                let m = if full_mask[si * l + i] { exps[si] } else { 0.0 };
                let off = (si * l + i) * DIM_OPM;
                for c in 0..DIM_OPM {
                    a[off + c] *= m;
                    b[off + c] *= m;
                }
            }
        }

        let l16 = l * DIM_OPM;
        let mut outer_raw = vec![0.0f32; l16 * l16];
        unsafe {
            mpf_cpu_sgemm_tn(
                l16 as c_int, l16 as c_int, s as c_int,
                a.as_ptr(), l16 as c_int,
                b.as_ptr(), l16 as c_int,
                0.0, outer_raw.as_mut_ptr(), l16 as c_int,
            );
        }

        let mut outer_256 = vec![0.0f32; ll * DIM_PAIR];
        outer_256.par_chunks_mut(DIM_PAIR).enumerate().for_each(|(ij, dst)| {
            let i = ij / l;
            let j = ij % l;
            for c in 0..DIM_OPM {
                let sr = &outer_raw[(i * DIM_OPM + c) * l16 + j * DIM_OPM..];
                dst[c * DIM_OPM..(c + 1) * DIM_OPM].copy_from_slice(&sr[..DIM_OPM]);
            }
        });

        let mut h = vec![0.0f32; ll * DIM_PAIR * 2];
        sgemm_nt_par(ll, DIM_PAIR * 2, DIM_PAIR, &outer_256, &opm.to_pair_w, 0.0, &mut h);
        pair.par_chunks_mut(DIM_PAIR)
            .zip(h.par_chunks(DIM_PAIR * 2))
            .enumerate()
            .for_each(|(ij, (pr, hr))| {
                let i = ij / l;
                let j = ij % l;
                if col_mask[i] && col_mask[j] {
                    for d in 0..DIM_PAIR {
                        let xv = hr[d] + opm.to_pair_b[d];
                        let gv = hr[DIM_PAIR + d] + opm.to_pair_b[DIM_PAIR + d];
                        pr[d] += silu(gv) * xv;
                    }
                }
            });
    }

    fn run_tri_mult(&self, tri: &CpuTri, pair: &mut [f32], col_mask: &[bool], l: usize, incoming: bool) {
        let ll = l * l;
        let mut z = vec![0.0f32; ll * DIM_PAIR];
        layernorm_rows(pair, &tri.norm_w, &tri.norm_b, &mut z, DIM_PAIR);

        let mut lr = vec![0.0f32; ll * DIM_PAIR * 4];
        sgemm_nt_par(ll, DIM_PAIR * 4, DIM_PAIR, &z, &tri.lr_proj_w, 0.0, &mut lr);

        let mut lt = vec![0.0f32; DIM_PAIR * ll];
        let mut rt = vec![0.0f32; DIM_PAIR * ll];
        for i in 0..l {
            for j in 0..l {
                if !col_mask[i] || !col_mask[j] { continue; }
                let ij = i * l + j;
                let row = &lr[ij * DIM_PAIR * 4..];
                for d in 0..DIM_PAIR {
                    lt[d * ll + ij] = row[d] * sigmoid(row[2 * DIM_PAIR + d]);
                    rt[d * ll + ij] = row[DIM_PAIR + d] * sigmoid(row[3 * DIM_PAIR + d]);
                }
            }
        }

        let mut ot = vec![0.0f32; DIM_PAIR * ll];
        ot.par_chunks_mut(ll).enumerate().for_each(|(d, ob)| {
            let lb = &lt[d * ll..(d + 1) * ll];
            let rb = &rt[d * ll..(d + 1) * ll];
            unsafe {
                if !incoming {
                    mpf_cpu_sgemm_nt(
                        l as c_int, l as c_int, l as c_int,
                        lb.as_ptr(), l as c_int,
                        rb.as_ptr(), l as c_int,
                        0.0, ob.as_mut_ptr(), l as c_int,
                    );
                } else {
                    mpf_cpu_sgemm_tn(
                        l as c_int, l as c_int, l as c_int,
                        rb.as_ptr(), l as c_int,
                        lb.as_ptr(), l as c_int,
                        0.0, ob.as_mut_ptr(), l as c_int,
                    );
                }
            }
        });

        let mut out = vec![0.0f32; ll * DIM_PAIR];
        out.par_chunks_mut(DIM_PAIR).enumerate().for_each(|(ij, row)| {
            for d in 0..DIM_PAIR {
                row[d] = ot[d * ll + ij];
            }
        });
        let mut out_n = vec![0.0f32; ll * DIM_PAIR];
        layernorm_rows(&out, &tri.out_norm_w, &tri.out_norm_b, &mut out_n, DIM_PAIR);

        let mut to_out = vec![0.0f32; ll * DIM_PAIR];
        sgemm_nt_par(ll, DIM_PAIR, DIM_PAIR, &out_n, &tri.to_out_w, 0.0, &mut to_out);
        let mut gate = vec![0.0f32; ll * DIM_PAIR];
        sgemm_nt_par(ll, DIM_PAIR, DIM_PAIR, &z, &tri.out_gate_w, 0.0, &mut gate);

        pair.par_iter_mut()
            .zip(to_out.par_iter().zip(gate.par_iter()))
            .for_each(|(p, (&o, &g))| *p += o * sigmoid(g));
    }

    fn run_lm_head(&self, q0: &[f32], l: usize) -> Vec<f32> {
        let mut x = vec![0.0f32; l * DIM_MSA];
        layernorm_rows(q0, &self.lm_init_ln_w, &self.lm_init_ln_b, &mut x, DIM_MSA);
        let mut dense = vec![0.0f32; l * DIM_MSA * 2];
        sgemm_nt_par(l, DIM_MSA * 2, DIM_MSA, &x, &self.lm_dense_w, 0.0, &mut dense);
        let mut act = vec![0.0f32; l * DIM_MSA];
        for i in 0..l {
            let dr = &dense[i * DIM_MSA * 2..];
            for k in 0..DIM_MSA {
                let xv = dr[k] + self.lm_dense_b[k];
                let gv = dr[DIM_MSA + k] + self.lm_dense_b[DIM_MSA + k];
                act[i * DIM_MSA + k] = silu(gv) * xv;
            }
        }
        let mut act_n = vec![0.0f32; l * DIM_MSA];
        layernorm_rows(&act, &self.lm_pre_ln_w, &self.lm_pre_ln_b, &mut act_n, DIM_MSA);
        let mut logits = vec![0.0f32; l * DIM_LOGITS];
        sgemm_nt_par(l, DIM_LOGITS, DIM_MSA, &act_n, &self.lm_w, 0.0, &mut logits);
        for i in 0..l {
            for k in 0..DIM_LOGITS {
                logits[i * DIM_LOGITS + k] += self.lm_b[k];
            }
        }
        logits
    }

    fn run_contact(&self, ch: &CpuContact, pair: &[f32], l: usize) -> Vec<f32> {
        let ll = l * l;
        let mut raw = vec![0.0f32; ll];
        raw.par_iter_mut().enumerate().for_each(|(ij, out)| {
            let pr = &pair[ij * DIM_PAIR..(ij + 1) * DIM_PAIR];
            let mut sum = 0.0f32;
            for &v in pr { sum += v; }
            let mean = sum / DIM_PAIR as f32;
            let mut var = 0.0f32;
            for &v in pr { let d = v - mean; var += d * d; }
            let inv_std = 1.0 / (var / DIM_PAIR as f32 + LN_EPS).sqrt();
            let mut dot = 0.0f32;
            for d in 0..DIM_PAIR {
                let xn = (pr[d] - mean) * inv_std * ch.norm_w[d] + ch.norm_b[d];
                dot += xn * ch.weight[d];
            }
            *out = 1.0 / (1.0 + (-(dot + ch.bias)).exp());
        });
        let mut sym = vec![0.0f32; ll];
        for i in 0..l {
            for j in 0..l {
                sym[i * l + j] = 0.5 * (raw[i * l + j] + raw[j * l + i]);
            }
        }
        sym
    }
}
