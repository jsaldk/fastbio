//! SIMD + Rayon protein pairwise evolutionary distance engine.
//!
//! Supports p-distance, F81-like, ScoreDist (BLOSUM62), and all 11 empirical ML models
//! (LG, WAG, JTT, Dayhoff, DCMut, CpREV, MtREV, RtREV, HIVb, HIVw, FLU) with optional
//! continuous Gamma rate variation (-g) and empirical AA frequencies (-e).

use rayon::prelude::*;

use crate::cli::ProteinModel;
use crate::io::{Alignment, DistanceMatrix};
use crate::prot_models::{build_protein_eigen_model, ProteinEigenModel, BLOSUM62, PAIR_INDEX};
use crate::simd::{detect_simd, protein_nll_derivs_batch, protein_nll_only_batch, SimdLevel};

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
        EncodedProtein {
            n_taxa,
            n_sites,
            seqs: vec![255u8; n_taxa * n_sites],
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

        for t in 0..n_taxa {
            let src = &pre.seqs[t * raw_len..(t + 1) * raw_len];
            let dst = &mut self.seqs[t * n_sites..(t + 1) * n_sites];
            for (k, &col) in cols.iter().enumerate() {
                // SAFETY: col < raw_len by caller construction.
                let c = unsafe { *src.get_unchecked(col) };
                dst[k] = c;
                if c < 20 {
                    counts[c as usize] += 1;
                } else {
                    n_gap += 1;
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

/// Evaluate `(nll, d1, d2)` for negative log-likelihood `-L(t)` using register-resident AVX2 FMA.
#[inline]
fn eval_nll_derivs(
    simd: SimdLevel,
    t: f64,
    active_pairs: &[(u16, f64)],
    eigen: &ProteinEigenModel,
    gamma_alpha: Option<f64>,
) -> (f64, f64, f64) {
    let mut e = [0.0f64; 20];
    let mut de = [0.0f64; 20];
    let mut d2e = [0.0f64; 20];

    match gamma_alpha {
        None => {
            for k in 0..20 {
                let lam = eigen.evals[k];
                let ek = (lam * t).exp();
                e[k] = ek;
                de[k] = lam * ek;
                d2e[k] = lam * lam * ek;
            }
        }
        Some(alpha) => {
            let inv_a = 1.0 / alpha;
            for k in 0..20 {
                let lam = eigen.evals[k];
                let base = 1.0 - lam * t * inv_a;
                if base <= 1e-300 {
                    return (1e300, 0.0, 0.0);
                }
                let ek = base.powf(-alpha);
                let inv_base = 1.0 / base;
                let dek = lam * ek * inv_base;
                let d2ek = lam * lam * (1.0 + inv_a) * ek * inv_base * inv_base;
                e[k] = ek;
                de[k] = dek;
                d2e[k] = d2ek;
            }
        }
    }

    protein_nll_derivs_batch(simd, &eigen.weights, active_pairs, &e, &de, &d2e)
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
    match gamma_alpha {
        None => {
            for k in 0..20 {
                e[k] = (eigen.evals[k] * t).exp();
            }
        }
        Some(alpha) => {
            let inv_a = 1.0 / alpha;
            for k in 0..20 {
                let base = 1.0 - eigen.evals[k] * t * inv_a;
                if base <= 1e-300 {
                    return 1e300;
                }
                e[k] = base.powf(-alpha);
            }
        }
    }

    protein_nll_only_batch(simd, &eigen.weights, active_pairs, &e)
}

/// Fast analytical Newton-Raphson with bracketed Brent safeguard to `1e-10`.
fn optimize_ml_distance(
    simd: SimdLevel,
    active_pairs: &[(u16, f64)],
    p_diff: f64,
    eigen: &ProteinEigenModel,
    gamma_alpha: Option<f64>,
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

    // Damped Newton-Raphson: typically converges in 3-5 iterations.
    let mut converged = false;
    for _ in 0..16 {
        let (f, g, h) = eval_nll_derivs(simd, t, active_pairs, eigen, gamma_alpha);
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
                let fn_val = eval_nll_only(simd, tn, active_pairs, eigen, gamma_alpha);
                if fn_val <= f + 1e-14 {
                    t = tn;
                    accepted = true;
                    break;
                }
                alpha_ls *= 0.5;
            }
            if !accepted {
                break;
            }
            if (alpha_ls * step).abs() < 1e-10 * (1.0 + t) {
                let (_, g_chk, _) = eval_nll_derivs(simd, t, active_pairs, eigen, gamma_alpha);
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
        let f_cur = eval_nll_only(simd, t, active_pairs, eigen, gamma_alpha);
        let f_zero = eval_nll_only(simd, 1e-12, active_pairs, eigen, gamma_alpha);
        return if f_zero < f_cur { 0.0 } else { t };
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
    gamma_alpha: Option<f64>,
    f81_b: f64,
    pair_buf: &mut [u32; 210],
    active_buf: &mut Vec<(u16, f64)>,
) -> f64 {
    let l = enc.n_sites;
    let s1 = &enc.seqs[i * l..(i + 1) * l];
    let s2 = &enc.seqs[j * l..(j + 1) * l];

    match model {
        ProteinModel::PDist => {
            // FastME 2.1.5 -pp compares encoded states directly across all L sites
            // (all gaps/unknowns map to state 255: single-sided gap/X is a mismatch,
            // gap-vs-gap / X-vs-X / gap-vs-X match).
            if l == 0 {
                return MAX_DIST;
            }
            let mut diff = 0u32;
            for k in 0..l {
                if s1[k] != s2[k] {
                    diff += 1;
                }
            }
            (diff as f64) / (l as f64)
        }
        ProteinModel::F81 => {
            if l == 0 {
                return MAX_DIST;
            }
            let mut diff = 0u32;
            for k in 0..l {
                if s1[k] != s2[k] {
                    diff += 1;
                }
            }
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
            let mut valid = 0u32;
            let mut diff = 0u32;
            let mut s_ab = 0i64;
            let mut s_aa = 0i64;
            let mut s_bb = 0i64;
            for k in 0..l {
                let a = s1[k];
                let b = s2[k];
                if a < 20 && b < 20 {
                    valid += 1;
                    if a != b {
                        diff += 1;
                    }
                    let ai = a as usize;
                    let bi = b as usize;
                    s_ab += BLOSUM62[ai][bi] as i64;
                    s_aa += BLOSUM62[ai][ai] as i64;
                    s_bb += BLOSUM62[bi][bi] as i64;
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
            pair_buf.fill(0);
            let mut valid = 0u32;
            let mut diff = 0u32;
            for k in 0..l {
                // SAFETY: s1 and s2 both have length l.
                let a = unsafe { *s1.get_unchecked(k) };
                let b = unsafe { *s2.get_unchecked(k) };
                if a < 20 && b < 20 {
                    valid += 1;
                    if a != b {
                        diff += 1;
                    }
                    // SAFETY: a < 20 && b < 20 so a*20+b < 400 and pidx < 210.
                    unsafe {
                        let pidx = *PAIR_INDEX.get_unchecked((a as usize) * 20 + (b as usize)) as usize;
                        *pair_buf.get_unchecked_mut(pidx) += 1;
                    }
                }
            }
            if valid == 0 {
                return MAX_DIST;
            }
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
            optimize_ml_distance(simd, active_buf, p_diff, eigen, gamma_alpha)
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
    let mut data = vec![0.0f64; n * n];
    compute_protein_from_encoded_into(
        enc,
        model,
        gamma_alpha,
        empirical_freqs,
        parallel,
        &mut data,
    );
    DistanceMatrix {
        names: names.to_vec(),
        data,
    }
}

pub fn compute_protein_from_encoded_into(
    enc: &EncodedProtein,
    model: ProteinModel,
    gamma_alpha: Option<f64>,
    empirical_freqs: bool,
    parallel: bool,
    data: &mut [f64],
) {
    let n = enc.n_taxa;
    debug_assert_eq!(data.len(), n * n);
    let simd = detect_simd();
    let eigen = build_protein_eigen_model(
        model,
        if empirical_freqs {
            Some(&enc.empirical_pi)
        } else {
            None
        },
    );
    let pi_sq: f64 = enc.f81_pi.iter().map(|&x| x * x).sum();
    let f81_b = (1.0 - pi_sq).max(1e-6);

    if parallel && n >= 16 {
        #[derive(Clone, Copy)]
        struct SendPtr(*mut f64);
        // SAFETY: Each row `i` only writes to disjoint cells `(i, j)` and `(j, i)` for `j > i`.
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}

        let ptr = SendPtr(data.as_mut_ptr());
        (0..n).into_par_iter().for_each_init(
            || ([0u32; 210], Vec::with_capacity(64)),
            |(pair_buf, active_buf), i| {
                let p = ptr;
                let base = p.0;
                unsafe {
                    *base.add(i * n + i) = 0.0;
                    for j in (i + 1)..n {
                        let d = compute_protein_pair_dist(
                            simd,
                            enc,
                            i,
                            j,
                            model,
                            eigen.as_ref(),
                            gamma_alpha,
                            f81_b,
                            pair_buf,
                            active_buf,
                        );
                        *base.add(i * n + j) = d;
                        *base.add(j * n + i) = d;
                    }
                }
            },
        );
    } else {
        let mut pair_buf = [0u32; 210];
        let mut active_buf = Vec::with_capacity(64);
        for i in 0..n {
            data[i * n + i] = 0.0;
            for j in (i + 1)..n {
                let d = compute_protein_pair_dist(
                    simd,
                    enc,
                    i,
                    j,
                    model,
                    eigen.as_ref(),
                    gamma_alpha,
                    f81_b,
                    &mut pair_buf,
                    &mut active_buf,
                );
                data[i * n + j] = d;
                data[j * n + i] = d;
            }
        }
    }
}
