//! SIMD + Rayon protein pairwise evolutionary distance engine.
//!
//! Supports p-distance, F81-like, ScoreDist (BLOSUM62), and all 11 empirical ML models
//! (LG, WAG, JTT, Dayhoff, DCMut, CpREV, MtREV, RtREV, HIVb, HIVw, FLU) with optional
//! continuous Gamma rate variation (-g) and empirical AA frequencies (-e).

use rayon::prelude::*;

use crate::cli::ProteinModel;
use crate::io::{Alignment, DistanceMatrix};
use crate::prot_models::{build_protein_eigen_model, ProteinEigenModel, BLOSUM62, PAIR_INDEX};
use crate::simd::{
    count_ne_u8_with_level, detect_simd, protein_derivs_only_batch, protein_grad_only_batch,
    protein_nll_derivs_batch, protein_nll_only_batch, SimdLevel,
};

const DIAG_PAIR_INDEX: [usize; 20] = {
    let mut d = [0usize; 20];
    let mut a = 0usize;
    while a < 20 {
        d[a] = PAIR_INDEX[a * 20 + a] as usize;
        a += 1;
    }
    d
};

const MAX_DIST: f64 = 20.0;
const ML_MAX_T: f64 = 20.0;
const SCOREDIST_C: f64 = 1.3370;

const AA_LUT: [u8; 256] = {
    let mut t = [255u8; 256];
    let pairs = [
        (b'A', 0), (b'a', 0), (b'R', 1), (b'r', 1), (b'N', 2), (b'n', 2), (b'D', 3), (b'd', 3),
        (b'C', 4), (b'c', 4), (b'Q', 5), (b'q', 5), (b'E', 6), (b'e', 6), (b'G', 7), (b'g', 7),
        (b'H', 8), (b'h', 8), (b'I', 9), (b'i', 9), (b'L', 10), (b'l', 10), (b'K', 11), (b'k', 11),
        (b'M', 12), (b'm', 12), (b'F', 13), (b'f', 13), (b'P', 14), (b'p', 14), (b'S', 15), (b's', 15),
        (b'T', 16), (b't', 16), (b'W', 17), (b'w', 17), (b'Y', 18), (b'y', 18), (b'V', 19), (b'v', 19),
    ];
    let mut i = 0;
    while i < pairs.len() {
        t[pairs[i].0 as usize] = pairs[i].1;
        i += 1;
    }
    t
};

/// Encode ASCII amino acid to `0..20` in `A R N D C Q E G H I L K M F P S T W Y V` order,
/// or `255` for gaps / unknown (`-`, `X`, `?`, `*`, `B`, `Z`, `J`, `O`, `U`).
#[inline]
pub fn encode_aa_byte(b: u8) -> u8 {
    AA_LUT[b as usize]
}

/// Pre-encoded protein alignment so bootstrap avoids repeated ASCII decoding.
pub struct PreEncodedProtein {
    pub n_taxa: usize,
    pub n_sites: usize,
    pub seqs: Vec<u8>,
}

impl PreEncodedProtein {
    pub fn from_alignment(aln: &Alignment) -> Self {
        let n_taxa = aln.n_taxa();
        let n_sites = aln.seq_len;
        let mut seqs = Vec::with_capacity(n_taxa * n_sites);
        for t in 0..n_taxa {
            for &b in &aln.seqs[t] {
                seqs.push(AA_LUT[b as usize]);
            }
        }
        PreEncodedProtein {
            n_taxa,
            n_sites,
            seqs,
        }
    }
}

pub struct EncodedProtein {
    pub n_taxa: usize,
    pub n_sites: usize,
    /// Flat `[taxon * n_sites + site]` encoded amino acids (`0..20` or `255`).
    pub seqs: Vec<u8>,
    /// Compact sequences with all-gap columns stripped for ML / ScoreDist counting.
    pub compact_sites: usize,
    pub compact_words: usize,
    pub compact_seqs: Vec<u8>,
    /// 1-bit valid mask (`aa < 20`) over `compact_sites`: `[taxon * compact_words + word]`.
    pub valid_bits: Vec<u64>,
    /// Scratch reused during `fill_from_preencoded_cols`.
    non_empty_cols: Vec<usize>,
    /// Alignment-wide empirical AA frequencies for ML `-e`:
    /// `(count[a] + n_gap / 20.0) / (n_taxa * n_sites)` (exact FastME 2.1.5 convention).
    pub empirical_pi: [f64; 20],
    /// Raw alignment-wide AA frequencies `count[a] / (n_taxa * n_sites)` for F81-like (`-pF`).
    pub f81_pi: [f64; 20],
    /// Average random BLOSUM62 score `sum_{a,b} pi_a pi_b BLOSUM62[a][b]` for ScoreDist.
    pub blosum62_random_expected: f64,
}

impl EncodedProtein {
    pub fn new(n_taxa: usize, n_sites: usize) -> Self {
        let words = n_sites.div_ceil(64);
        EncodedProtein {
            n_taxa,
            n_sites,
            seqs: vec![255u8; n_taxa * n_sites],
            compact_sites: n_sites,
            compact_words: words,
            compact_seqs: Vec::new(),
            valid_bits: Vec::new(),
            non_empty_cols: Vec::new(),
            empirical_pi: [0.05f64; 20],
            f81_pi: [0.05f64; 20],
            blosum62_random_expected: 0.0,
        }
    }

    pub fn from_alignment(aln: &Alignment, remove_gap: bool) -> Self {
        let n_taxa = aln.n_taxa();
        let raw_len = aln.seq_len;
        let kept_cols: Vec<usize> = if remove_gap {
            (0..raw_len)
                .filter(|&col| (0..n_taxa).all(|t| encode_aa_byte(aln.seqs[t][col]) < 20))
                .collect()
        } else {
            (0..raw_len).collect()
        };
        let pre = PreEncodedProtein::from_alignment(aln);
        let mut out = EncodedProtein::new(n_taxa, kept_cols.len());
        out.fill_from_preencoded_cols(&pre, &kept_cols);
        out
    }

    pub fn fill_from_preencoded_cols(&mut self, pre: &PreEncodedProtein, cols: &[usize]) {
        let n_taxa = pre.n_taxa;
        let n_sites = cols.len();
        let raw_len = pre.n_sites;
        let needed = n_taxa * n_sites;
        self.n_taxa = n_taxa;
        self.n_sites = n_sites;
        if self.seqs.len() != needed {
            self.seqs.resize(needed, 255);
        }

        let mut counts = [0u64; 20];
        let mut n_gap = 0u64;
        let mut col_non_empty = vec![false; n_sites];

        for t in 0..n_taxa {
            let src = &pre.seqs[t * raw_len..(t + 1) * raw_len];
            let dst = &mut self.seqs[t * n_sites..(t + 1) * n_sites];
            for (k, &col) in cols.iter().enumerate() {
                // SAFETY: col < raw_len by caller construction.
                let c = unsafe { *src.get_unchecked(col) };
                dst[k] = c;
                if c < 20 {
                    counts[c as usize] += 1;
                    col_non_empty[k] = true;
                } else {
                    n_gap += 1;
                }
            }
        }

        self.non_empty_cols.clear();
        for (k, &ok) in col_non_empty.iter().enumerate() {
            if ok {
                self.non_empty_cols.push(k);
            }
        }
        let c_sites = self.non_empty_cols.len();
        let c_words = c_sites.div_ceil(64);
        self.compact_sites = c_sites;
        self.compact_words = c_words;
        let c_seq_len = n_taxa * c_sites;
        if self.compact_seqs.len() != c_seq_len {
            self.compact_seqs.resize(c_seq_len, 255);
        }
        let vb_len = n_taxa * c_words;
        if self.valid_bits.len() != vb_len {
            self.valid_bits.resize(vb_len, 0);
        } else {
            self.valid_bits.fill(0);
        }

        if c_sites == n_sites {
            self.compact_seqs.copy_from_slice(&self.seqs);
            for t in 0..n_taxa {
                let row = &self.seqs[t * n_sites..(t + 1) * n_sites];
                let vrow = &mut self.valid_bits[t * c_words..(t + 1) * c_words];
                for (k, &c) in row.iter().enumerate() {
                    if c < 20 {
                        vrow[k >> 6] |= 1u64 << (k & 63);
                    }
                }
            }
        } else {
            for t in 0..n_taxa {
                let src = &self.seqs[t * n_sites..(t + 1) * n_sites];
                let dst = &mut self.compact_seqs[t * c_sites..(t + 1) * c_sites];
                let vrow = &mut self.valid_bits[t * c_words..(t + 1) * c_words];
                for (ck, &orig_k) in self.non_empty_cols.iter().enumerate() {
                    let c = unsafe { *src.get_unchecked(orig_k) };
                    dst[ck] = c;
                    if c < 20 {
                        vrow[ck >> 6] |= 1u64 << (ck & 63);
                    }
                }
            }
        }

        let total_cells = (n_taxa * n_sites) as f64;
        self.empirical_pi = [0.05f64; 20];
        self.f81_pi = [0.05f64; 20];
        if total_cells > 0.0 {
            let inv = 1.0 / total_cells;
            let gap_share = (n_gap as f64) * 0.05;
            for a in 0..20 {
                self.empirical_pi[a] = ((counts[a] as f64) + gap_share) * inv;
                self.f81_pi[a] = (counts[a] as f64) * inv;
            }
        }

        let mut s0 = 0.0;
        for (a, row) in BLOSUM62.iter().enumerate() {
            for (b, &score) in row.iter().enumerate() {
                s0 += self.empirical_pi[a] * self.empirical_pi[b] * (score as f64);
            }
        }
        self.blosum62_random_expected = s0;
    }
}

#[inline]
fn fill_e_vec(
    t: f64,
    eigen: &ProteinEigenModel,
    gamma_alpha: Option<f64>,
    e: &mut [f64; 20],
    inv_base: &mut [f64; 20],
) -> bool {
    match gamma_alpha {
        None => {
            for k in 0..20 {
                e[k] = (eigen.evals[k] * t).exp();
            }
            true
        }
        Some(alpha) => {
            let inv_a = 1.0 / alpha;
            for k in 0..20 {
                let base = 1.0 - eigen.evals[k] * t * inv_a;
                if base <= 1e-300 {
                    return false;
                }
                e[k] = base.powf(-alpha);
                inv_base[k] = 1.0 / base;
            }
            true
        }
    }
}

#[inline]
fn fill_de_d2e_from_e(
    eigen: &ProteinEigenModel,
    gamma_alpha: Option<f64>,
    e: &[f64; 20],
    inv_base: &[f64; 20],
    de: &mut [f64; 20],
    d2e: &mut [f64; 20],
) {
    match gamma_alpha {
        None => {
            for k in 0..20 {
                let lam = eigen.evals[k];
                let ek = e[k];
                de[k] = lam * ek;
                d2e[k] = lam * lam * ek;
            }
        }
        Some(alpha) => {
            let one_plus_inv_a = 1.0 + 1.0 / alpha;
            for k in 0..20 {
                let lam = eigen.evals[k];
                let ek = e[k];
                let ib = inv_base[k];
                de[k] = lam * ek * ib;
                d2e[k] = lam * lam * one_plus_inv_a * ek * ib * ib;
            }
        }
    }
}

#[inline]
fn fill_de_from_e(
    eigen: &ProteinEigenModel,
    gamma_alpha: Option<f64>,
    e: &[f64; 20],
    inv_base: &[f64; 20],
    de: &mut [f64; 20],
) {
    match gamma_alpha {
        None => {
            for k in 0..20 {
                de[k] = eigen.evals[k] * e[k];
            }
        }
        Some(_) => {
            for k in 0..20 {
                de[k] = eigen.evals[k] * e[k] * inv_base[k];
            }
        }
    }
}

/// Precompute `ln(p_zero[pidx])` at `t = 1e-12` once per alignment using the exact same
/// SIMD dot product as `eval_nll_only` (`f64::NAN` marks `p <= 1e-300`).
fn precompute_ln_p_zero(
    simd: SimdLevel,
    eigen: &ProteinEigenModel,
    gamma_alpha: Option<f64>,
) -> [f64; 210] {
    let mut e = [0.0f64; 20];
    let mut inv_base = [0.0f64; 20];
    let mut out = [f64::NAN; 210];
    if !fill_e_vec(1e-12, eigen, gamma_alpha, &mut e, &mut inv_base) {
        return out;
    }
    for pidx in 0..210usize {
        let nll = protein_nll_only_batch(simd, &eigen.weights, &[(pidx as u16, 1.0)], &e);
        if nll != 1e300 {
            out[pidx] = -nll;
        }
    }
    out
}

#[inline]
fn eval_nll_only(
    simd: SimdLevel,
    t: f64,
    active_pairs: &[(u16, f64)],
    eigen: &ProteinEigenModel,
    gamma_alpha: Option<f64>,
) -> f64 {
    let mut e = [0.0f64; 20];
    let mut inv_base = [0.0f64; 20];
    if !fill_e_vec(t, eigen, gamma_alpha, &mut e, &mut inv_base) {
        return 1e300;
    }
    protein_nll_only_batch(simd, &eigen.weights, active_pairs, &e)
}

/// Fast analytical Newton-Raphson with bracketed Brent safeguard to `1e-10`.
/// Reuses `f_cur` and `e[20]` across iterations and precomputed `ln_p_zero[210]`
/// while preserving bit-identical arithmetic to the uncached baseline.
fn optimize_ml_distance(
    simd: SimdLevel,
    active_pairs: &[(u16, f64)],
    p_diff: f64,
    eigen: &ProteinEigenModel,
    gamma_alpha: Option<f64>,
    ln_p_zero: &[f64; 210],
) -> f64 {
    // Closed-form F81/Poisson initial guess
    let mut t = if p_diff < 0.90 {
        let base = -0.95 * (1.0 - p_diff / 0.95).ln();
        match gamma_alpha {
            None => base,
            Some(a) => 0.95 * a * ((1.0 - p_diff / 0.95).powf(-1.0 / a) - 1.0),
        }
    } else {
        3.0
    };
    t = t.clamp(1e-7, ML_MAX_T - 1e-3);

    let mut e_cur = [0.0f64; 20];
    let mut inv_base_cur = [0.0f64; 20];
    let mut e_try = [0.0f64; 20];
    let mut inv_base_try = [0.0f64; 20];
    let mut de = [0.0f64; 20];
    let mut d2e = [0.0f64; 20];

    let mut have_cached_f = false;
    let mut f_cur = 0.0f64;

    // Damped Newton-Raphson: typically converges in 3-5 iterations.
    let mut converged = false;
    for _ in 0..16 {
        let (f, g, h) = if !have_cached_f {
            if !fill_e_vec(t, eigen, gamma_alpha, &mut e_cur, &mut inv_base_cur) {
                (1e300, 0.0, 0.0)
            } else {
                fill_de_d2e_from_e(eigen, gamma_alpha, &e_cur, &inv_base_cur, &mut de, &mut d2e);
                let (fv, gv, hv) =
                    protein_nll_derivs_batch(simd, &eigen.weights, active_pairs, &e_cur, &de, &d2e);
                f_cur = fv;
                have_cached_f = true;
                (fv, gv, hv)
            }
        } else {
            fill_de_d2e_from_e(eigen, gamma_alpha, &e_cur, &inv_base_cur, &mut de, &mut d2e);
            match protein_derivs_only_batch(simd, &eigen.weights, active_pairs, &e_cur, &de, &d2e) {
                Some((gv, hv)) => (f_cur, gv, hv),
                None => (1e300, 0.0, 0.0),
            }
        };

        if !f.is_finite() || !g.is_finite() || !h.is_finite() {
            break;
        }
        if g.abs() < 1e-10 {
            converged = true;
            break;
        }
        if h > 1e-14 {
            let mut step = -g / h;
            if t + step <= 1e-10 {
                step = 0.5 * (1e-10 - t);
            } else if t + step >= ML_MAX_T {
                step = 0.5 * (ML_MAX_T - t);
            }
            let mut alpha_ls = 1.0;
            let mut accepted = false;
            for _ in 0..8 {
                let tn = t + alpha_ls * step;
                let valid_e = fill_e_vec(tn, eigen, gamma_alpha, &mut e_try, &mut inv_base_try);
                let fn_val = if valid_e {
                    protein_nll_only_batch(simd, &eigen.weights, active_pairs, &e_try)
                } else {
                    1e300
                };
                if fn_val <= f + 1e-14 {
                    t = tn;
                    f_cur = fn_val;
                    e_cur = e_try;
                    inv_base_cur = inv_base_try;
                    have_cached_f = valid_e;
                    accepted = true;
                    break;
                }
                alpha_ls *= 0.5;
            }
            if !accepted {
                break;
            }
            if (alpha_ls * step).abs() < 1e-10 * (1.0 + t) {
                let g_chk = if have_cached_f {
                    fill_de_from_e(eigen, gamma_alpha, &e_cur, &inv_base_cur, &mut de);
                    protein_grad_only_batch(simd, &eigen.weights, active_pairs, &e_cur, &de)
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                if g_chk.abs() < 1e-7 || t <= 1e-9 || t >= ML_MAX_T - 1e-6 {
                    converged = true;
                    break;
                }
            }
        } else {
            break;
        }
    }

    if converged {
        let f_final = if have_cached_f {
            f_cur
        } else {
            eval_nll_only(simd, t, active_pairs, eigen, gamma_alpha)
        };
        let mut ll_zero = 0.0;
        let mut zero_ok = true;
        for &(pidx, cnt) in active_pairs {
            let lnp = unsafe { *ln_p_zero.get_unchecked(pidx as usize) };
            if lnp.is_nan() {
                zero_ok = false;
                break;
            }
            ll_zero += cnt * lnp;
        }
        let f_zero = if zero_ok { -ll_zero } else { 1e300 };
        return if f_zero < f_final { 0.0 } else { t };
    }

    brent_min(1e-10, ML_MAX_T, 1e-10, |x| {
        eval_nll_only(simd, x, active_pairs, eigen, gamma_alpha)
    })
}

fn brent_min<F: Fn(f64) -> f64>(mut a: f64, mut b: f64, tol: f64, f: F) -> f64 {
    const CGOLD: f64 = 0.3819660112501051;
    let mut x = a + CGOLD * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x);
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0f64;
    let mut e = 0.0f64;

    for _ in 0..80 {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-12;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return x;
        }
        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if xm >= x { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = f(u);
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    x
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_protein_pair_dist(
    simd: SimdLevel,
    enc: &EncodedProtein,
    i: usize,
    j: usize,
    model: ProteinModel,
    eigen: Option<&ProteinEigenModel>,
    ln_p_zero: Option<&[f64; 210]>,
    gamma_alpha: Option<f64>,
    f81_b: f64,
    pair_buf: &mut [u32; 210],
    active_buf: &mut Vec<(u16, f64)>,
) -> f64 {
    let l = enc.n_sites;

    match model {
        ProteinModel::PDist => {
            if l == 0 {
                return MAX_DIST;
            }
            let s1 = &enc.seqs[i * l..(i + 1) * l];
            let s2 = &enc.seqs[j * l..(j + 1) * l];
            let diff = count_ne_u8_with_level(simd, s1, s2);
            (diff as f64) / (l as f64)
        }
        ProteinModel::F81 => {
            if l == 0 {
                return MAX_DIST;
            }
            let s1 = &enc.seqs[i * l..(i + 1) * l];
            let s2 = &enc.seqs[j * l..(j + 1) * l];
            let diff = count_ne_u8_with_level(simd, s1, s2);
            if diff == 0 {
                return 0.0;
            }
            let p = (diff as f64) / (l as f64);
            let arg = 1.0 - p / f81_b;
            if arg <= 0.0 {
                MAX_DIST
            } else {
                let d = match gamma_alpha {
                    None => -f81_b * arg.ln(),
                    Some(a) => f81_b * a * (arg.powf(-1.0 / a) - 1.0),
                };
                if d.is_finite() {
                    d.max(0.0).min(MAX_DIST)
                } else {
                    MAX_DIST
                }
            }
        }
        ProteinModel::ScoreDist => {
            let cl = enc.compact_sites;
            let cw = enc.compact_words;
            if cl == 0 {
                return MAX_DIST;
            }
            let s1 = &enc.compact_seqs[i * cl..(i + 1) * cl];
            let s2 = &enc.compact_seqs[j * cl..(j + 1) * cl];
            let v1 = &enc.valid_bits[i * cw..(i + 1) * cw];
            let v2 = &enc.valid_bits[j * cw..(j + 1) * cw];
            let mut valid = 0u32;
            let mut diff = 0u32;
            let mut s_ab = 0i64;
            let mut s_aa = 0i64;
            let mut s_bb = 0i64;
            for w in 0..cw {
                let mut mask = unsafe { *v1.get_unchecked(w) & *v2.get_unchecked(w) };
                if mask == 0 {
                    continue;
                }
                let base_k = w << 6;
                if mask == !0u64 {
                    valid += 64;
                    for off in 0..64 {
                        let k = base_k + off;
                        let ai = unsafe { *s1.get_unchecked(k) as usize };
                        let bi = unsafe { *s2.get_unchecked(k) as usize };
                        if ai != bi {
                            diff += 1;
                        }
                        s_ab += BLOSUM62[ai][bi] as i64;
                        s_aa += BLOSUM62[ai][ai] as i64;
                        s_bb += BLOSUM62[bi][bi] as i64;
                    }
                } else {
                    valid += mask.count_ones();
                    while mask != 0 {
                        let tz = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let k = base_k + tz;
                        let ai = unsafe { *s1.get_unchecked(k) as usize };
                        let bi = unsafe { *s2.get_unchecked(k) as usize };
                        if ai != bi {
                            diff += 1;
                        }
                        s_ab += BLOSUM62[ai][bi] as i64;
                        s_aa += BLOSUM62[ai][ai] as i64;
                        s_bb += BLOSUM62[bi][bi] as i64;
                    }
                }
            }
            if valid == 0 {
                return MAX_DIST;
            }
            if diff == 0 {
                return 0.0;
            }
            let sr = (valid as f64) * enc.blosum62_random_expected;
            let su = 0.5 * ((s_aa + s_bb) as f64);
            let denom = su - sr;
            let numer = (s_ab as f64) - sr;
            if denom <= 0.0 || numer <= 0.0 {
                return MAX_DIST;
            }
            let d = -SCOREDIST_C * (numer / denom).ln();
            if d.is_finite() {
                d.max(0.0).min(MAX_DIST)
            } else {
                MAX_DIST
            }
        }
        _ => {
            let eigen = eigen.expect("ML protein model must have eigensystem");
            let lnp0 = ln_p_zero.expect("ML protein model must have precomputed ln_p_zero");
            let cl = enc.compact_sites;
            let cw = enc.compact_words;
            if cl == 0 {
                return MAX_DIST;
            }
            let s1 = &enc.compact_seqs[i * cl..(i + 1) * cl];
            let s2 = &enc.compact_seqs[j * cl..(j + 1) * cl];
            let v1 = &enc.valid_bits[i * cw..(i + 1) * cw];
            let v2 = &enc.valid_bits[j * cw..(j + 1) * cw];

            pair_buf.fill(0);
            let mut valid = 0u32;
            for w in 0..cw {
                let mut mask = unsafe { *v1.get_unchecked(w) & *v2.get_unchecked(w) };
                if mask == 0 {
                    continue;
                }
                let base_k = w << 6;
                if mask == !0u64 {
                    valid += 64;
                    for off in 0..64 {
                        let k = base_k + off;
                        unsafe {
                            let a = *s1.get_unchecked(k) as usize;
                            let b = *s2.get_unchecked(k) as usize;
                            let pidx = *PAIR_INDEX.get_unchecked(a * 20 + b) as usize;
                            *pair_buf.get_unchecked_mut(pidx) += 1;
                        }
                    }
                } else {
                    valid += mask.count_ones();
                    while mask != 0 {
                        let tz = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let k = base_k + tz;
                        unsafe {
                            let a = *s1.get_unchecked(k) as usize;
                            let b = *s2.get_unchecked(k) as usize;
                            let pidx = *PAIR_INDEX.get_unchecked(a * 20 + b) as usize;
                            *pair_buf.get_unchecked_mut(pidx) += 1;
                        }
                    }
                }
            }
            if valid == 0 {
                return MAX_DIST;
            }
            let mut same = 0u32;
            for &didx in &DIAG_PAIR_INDEX {
                same += unsafe { *pair_buf.get_unchecked(didx) };
            }
            let diff = valid - same;
            if diff == 0 {
                return 0.0;
            }
            active_buf.clear();
            for (pidx, &c) in pair_buf.iter().enumerate() {
                if c > 0 {
                    active_buf.push((pidx as u16, c as f64));
                }
            }
            let p_diff = (diff as f64) / (valid as f64);
            optimize_ml_distance(simd, active_buf, p_diff, eigen, gamma_alpha, lnp0)
        }
    }
}

/// Compute the full symmetric protein distance matrix in parallel with Rayon.
pub fn compute_protein_distance_matrix(
    aln: &Alignment,
    model: ProteinModel,
    gamma_alpha: Option<f64>,
    remove_gap: bool,
    empirical_freqs: bool,
) -> DistanceMatrix {
    // FastME 2.1.5 -pp and -pF retain all alignment sites even with -r.
    let drop_gaps = remove_gap && !matches!(model, ProteinModel::PDist | ProteinModel::F81);
    let enc = EncodedProtein::from_alignment(aln, drop_gaps);
    compute_protein_from_encoded(
        &aln.names,
        &enc,
        model,
        gamma_alpha,
        empirical_freqs,
        true,
    )
}

pub fn compute_protein_from_encoded(
    names: &[String],
    enc: &EncodedProtein,
    model: ProteinModel,
    gamma_alpha: Option<f64>,
    empirical_freqs: bool,
    parallel: bool,
) -> DistanceMatrix {
    let n = enc.n_taxa;
    let mut upper = vec![0.0f64; DistanceMatrix::upper_len(n)];
    compute_protein_from_encoded_into(
        enc,
        model,
        gamma_alpha,
        empirical_freqs,
        parallel,
        &mut upper,
    );
    DistanceMatrix {
        names: names.to_vec(),
        upper,
    }
}

pub fn compute_protein_from_encoded_into(
    enc: &EncodedProtein,
    model: ProteinModel,
    gamma_alpha: Option<f64>,
    empirical_freqs: bool,
    parallel: bool,
    upper: &mut [f64],
) {
    let n = enc.n_taxa;
    debug_assert_eq!(upper.len(), DistanceMatrix::upper_len(n));
    if n < 2 {
        return;
    }
    let simd = detect_simd();
    let eigen = build_protein_eigen_model(
        model,
        if empirical_freqs {
            Some(&enc.empirical_pi)
        } else {
            None
        },
    );
    let ln_p_zero = eigen
        .as_ref()
        .map(|eig| precompute_ln_p_zero(simd, eig, gamma_alpha));
    let pi_sq: f64 = enc.f81_pi.iter().map(|&x| x * x).sum();
    let f81_b = (1.0 - pi_sq).max(1e-6);

    if parallel && n >= 16 {
        #[derive(Clone, Copy)]
        struct SendPtr(*mut f64);
        // SAFETY: Each row `i` exclusively writes to its disjoint upper-triangle slice.
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}

        let ptr = SendPtr(upper.as_mut_ptr());
        let n_rows = n - 1;
        let half = n_rows.div_ceil(2);
        (0..half).into_par_iter().for_each_init(
            || ([0u32; 210], Vec::with_capacity(64)),
            |(pair_buf, active_buf), k| {
                let p = ptr;
                let base = p.0;
                let rows = [k, n_rows - 1 - k];
                let count = if rows[0] == rows[1] { 1 } else { 2 };
                for &i in &rows[..count] {
                    let row_off = DistanceMatrix::upper_row_offset(n, i);
                    unsafe {
                        let row_ptr = base.add(row_off);
                        for j in (i + 1)..n {
                            let d = compute_protein_pair_dist(
                                simd,
                                enc,
                                i,
                                j,
                                model,
                                eigen.as_ref(),
                                ln_p_zero.as_ref(),
                                gamma_alpha,
                                f81_b,
                                pair_buf,
                                active_buf,
                            );
                            *row_ptr.add(j - i - 1) = d;
                        }
                    }
                }
            },
        );
    } else {
        let mut pair_buf = [0u32; 210];
        let mut active_buf = Vec::with_capacity(64);
        for i in 0..(n - 1) {
            let row_off = DistanceMatrix::upper_row_offset(n, i);
            for j in (i + 1)..n {
                upper[row_off + (j - i - 1)] = compute_protein_pair_dist(
                    simd,
                    enc,
                    i,
                    j,
                    model,
                    eigen.as_ref(),
                    ln_p_zero.as_ref(),
                    gamma_alpha,
                    f81_b,
                    &mut pair_buf,
                    &mut active_buf,
                );
            }
        }
    }
}
