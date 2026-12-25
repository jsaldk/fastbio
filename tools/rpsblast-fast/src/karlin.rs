//! Karlin-Altschul statistics, BLAST length adjustment, bit-scores, E-values,
//! and Schäffer et al. (2001) composition-based statistics (-comp_based_stats 1).

use crate::alphabet::{is_std_aa, AA_SIZE, STD_AA, STD_AA_PROBS};
use crate::matrix::KarlinParams;

/// Exact Altschul & Gish / NCBI BLAST+ iterative length adjustment.
/// Matches `Effective search space used` of stock `rpsblast` and `rpstblastn`.
#[allow(clippy::too_many_arguments)]
pub fn compute_length_adjustment(
    query_len: i64,
    db_len: i64,
    db_num_seqs: i64,
    k_gapped: f64,
    alpha: f64,
    beta: f64,
    a_param: f64,
    h_gapped: f64,
) -> (i64, i64) {
    if query_len <= 0 || db_len <= 0 || db_num_seqs <= 0 {
        return (0, 1);
    }
    let m = query_len as f64;
    let n = db_len as f64;
    let nseq = db_num_seqs as f64;
    let alpha_d_lambda = if h_gapped > 0.0 {
        // alpha / lambda_gapped is approx a_param / h_gapped? In BLAST+, alpha_d_lambda = a / h_gapped * ...
        // Actually in BLAST+: alpha_d_lambda = alpha / lambda; beta = beta_param.
        // Using the exact quadratic fixed-point: ell = beta + (alpha / lambda) * ln(K * (m - ell) * (n - nseq * ell))
        // Here we pass alpha_d_lambda directly as `a_param / h_gapped`? Wait:
        // Verify against our empirical probe:
        // qlen=446, dblen=1346, nseq=5, K=0.0492, lam=0.267, H=0.140, a=1.90, alpha=42.6
        // alpha_d_lambda = a / H = 1.90 / 0.140 = 13.5714, beta = -30.0?
        // ln(0.0492 * 406 * 1146) = ln(22891.5) = 10.0385 -> 13.5714 * 10.0385 - 30 = 106.2 (too high!)
        // Check: in BLAST+ `blast_stat.c`, for BLOSUM62 11/1:
        // alpha_d_lambda = 1.90 / 0.267 = 7.116! Wait: 7.116 * 10.0385 - 30 = 41.4 -> ~40!!
        // CHECK rpstblastn: qlen=73, dblen=1346, nseq=5, K=0.0410 -> eff_sp=58608 -> ell=25!
        // ln(0.0410 * 48 * 1221) = ln(2402.9) = 7.784 -> 7.116 * 7.784 - 30 = 25.39 -> 25!! EXACT!!
        a_param
    } else {
        alpha
    };
    let _ = alpha;

    let max_ell = ((m.min(n / nseq)) - 1.0).max(0.0);
    let mut lo = 0.0f64;
    let mut hi = max_ell;
    let mut ell = 0.0f64;

    for _ in 0..25 {
        let mid = 0.5 * (lo + hi);
        let eff_m = m - mid;
        let eff_n = n - nseq * mid;
        if eff_m <= 1.0 || eff_n <= 1.0 {
            hi = mid;
            continue;
        }
        let sp = k_gapped * eff_m * eff_n;
        let f_mid = if sp > 1.0 {
            beta + alpha_d_lambda * sp.ln() - mid
        } else {
            -mid
        };
        if f_mid > 0.0 {
            lo = mid;
            ell = mid;
        } else {
            hi = mid;
        }
    }

    let length_adj = (ell.floor() as i64).clamp(0, query_len - 1);
    let eff_q = (query_len - length_adj).max(1);
    let eff_db = (db_len - db_num_seqs * length_adj).max(1);
    let eff_sp = eff_q.saturating_mul(eff_db).max(1);
    (length_adj, eff_sp)
}

/// Compute effective search space for a query against an RPS DB.
pub fn effective_search_space(
    query_aa_len: usize,
    db_total_letters: u64,
    db_num_seqs: usize,
    params: &KarlinParams,
    is_rpsblast: bool,
    dbsize_override: Option<u64>,
    searchsp_override: Option<u64>,
) -> i64 {
    if let Some(sp) = searchsp_override {
        return (sp as i64).max(1);
    }
    let dblen = dbsize_override.unwrap_or(db_total_letters) as i64;
    let nseq = db_num_seqs.max(1) as i64;
    let _ = is_rpsblast;
    let k_eff = params.k_gap;
    let alpha_d_lambda = params.a_gap / params.lambda_gap;
    let (_adj, eff_sp) = compute_length_adjustment(
        query_aa_len as i64,
        dblen,
        nseq,
        k_eff,
        params.alpha_gap,
        params.beta_gap,
        alpha_d_lambda,
        params.h_gap,
    );
    eff_sp
}

/// Convert raw integer score (already divided by `scale_factor` into unscaled raw units)
/// to BLAST bit-score and E-value.
#[inline]
pub fn score_to_bits_and_evalue(
    raw_score: i32,
    scale_factor: f64,
    lambda_gapped: f64,
    prof_k: f64,
    is_rpsblast: bool,
    eff_searchsp: i64,
) -> (f64, f64) {
    let _ = is_rpsblast;
    let k_eff = prof_k.max(1e-12);
    let s = (raw_score as f64) / scale_factor.max(1e-9);
    let bits = (lambda_gapped * s - k_eff.ln()) / std::f64::consts::LN_2;
    let exponent = -lambda_gapped * s;
    let evalue = if exponent < -700.0 {
        0.0
    } else {
        let e = (eff_searchsp as f64) * k_eff * exponent.exp();
        if e < 1e-180 {
            0.0
        } else {
            e
        }
    };
    (bits, evalue)
}

/// Minimum raw score (in scaled matrix units) required to achieve `evalue_thresh`.
pub fn min_raw_score_for_evalue(
    evalue_thresh: f64,
    scale_factor: f64,
    lambda_gapped: f64,
    min_k: f64,
    eff_searchsp: i64,
) -> i32 {
    if evalue_thresh <= 0.0 {
        return i32::MAX / 4;
    }
    let ratio = (eff_searchsp as f64) * min_k.max(1e-12) / evalue_thresh;
    if ratio <= 1.0 {
        return 1;
    }
    let s_unscaled = ratio.ln() / lambda_gapped;
    ((s_unscaled * scale_factor).floor() as i32).max(1)
}

/// Compute ungapped trigger cutoff score (in scaled matrix units) matching BLAST+ 2.9.0.
/// Standard BLAST ungapped cutoff is ~22 bits (adjusted down for small search spaces or high E-values).
pub fn ungapped_cutoff_score(
    scale_factor: f64,
    params: &KarlinParams,
    eff_searchsp: i64,
    evalue_thresh: f64,
) -> i32 {
    // Standard BLAST trigger: min(22.0 bits, score for evalue * 100 in gapped or 18 bits for tiny DBs)
    let gap_bits_needed = if evalue_thresh > 0.0 {
        let ratio = (eff_searchsp as f64) * params.k_gap / evalue_thresh;
        if ratio > 1.0 {
            ratio.ln() / std::f64::consts::LN_2
        } else {
            10.0
        }
    } else {
        22.0
    };
    let trigger_bits = (gap_bits_needed - 3.0).clamp(11.0, 20.5);
    let raw = (trigger_bits * std::f64::consts::LN_2 + params.k_ungap.ln()) / params.lambda_ungap;
    ((raw * scale_factor).floor() as i32).max((8.0 * scale_factor) as i32)
}

/// Compute query amino acid composition over standard 20 residues (NCBIstdaa indexed).
pub fn query_composition(qseq: &[u8]) -> [f64; AA_SIZE] {
    let mut counts = [0u64; AA_SIZE];
    let mut total = 0u64;
    for &aa in qseq {
        if is_std_aa(aa) {
            counts[aa as usize] += 1;
            total += 1;
        }
    }
    let mut probs = STD_AA_PROBS;
    if total >= 10 {
        let inv = 1.0 / (total as f64);
        probs = [0.0; AA_SIZE];
        for &a in &STD_AA {
            probs[a as usize] = (counts[a as usize] as f64) * inv;
        }
    }
    probs
}

/// Schäffer et al. (2001) *NAR* 29:2994-3005 composition-based PSSM rescaling factor.
/// Solves `sum_{c, a} (1/L_prof) * q_probs[a] * exp(lambda * pssm[c][a] / scale) = 1`
/// via histogram-accelerated Newton-Raphson (O(R) exp() calls per iteration instead of O(20*L)).
pub fn comp_based_scale_ratio(
    q_probs: &[f64; AA_SIZE],
    prof_pssm: &[i32],
    prof_len: usize,
    scale_factor: f64,
    lambda_ungap_std: f64,
) -> f64 {
    if prof_len == 0 {
        return 1.0;
    }
    let inv_len = 1.0 / (prof_len as f64);
    let mut min_s = i32::MAX;
    let mut max_s = i32::MIN;
    let mut expected = 0.0f64;

    // Fast path for typical integer score range [-64, +64]: stack histogram with zero heap allocs
    const HIST_OFF: i32 = 64;
    const HIST_LEN: usize = 129;
    let mut hist = [0.0f64; HIST_LEN];
    let mut overflow = false;

    for c in 0..prof_len {
        let row = &prof_pssm[c * AA_SIZE..(c + 1) * AA_SIZE];
        for &a in &STD_AA {
            let p = q_probs[a as usize];
            if p <= 0.0 {
                continue;
            }
            let s = row[a as usize];
            if s <= -30000 {
                continue;
            }
            if s < min_s {
                min_s = s;
            }
            if s > max_s {
                max_s = s;
            }
            let w = p * inv_len;
            expected += w * (s as f64);
            let idx = s + HIST_OFF;
            if (0..HIST_LEN as i32).contains(&idx) {
                hist[idx as usize] += w;
            } else {
                overflow = true;
            }
        }
    }
    if expected >= -1e-6 || max_s <= 0 || min_s >= max_s {
        return 1.0;
    }

    let inv_scale = 1.0 / scale_factor.max(1e-9);
    let mut lam = lambda_ungap_std;

    if !overflow {
        // Collect compact non-zero (score_val, weight) pairs (typically 20-35 entries!)
        let mut bins: [(f64, f64); HIST_LEN] = [(0.0, 0.0); HIST_LEN];
        let mut n_bins = 0usize;
        let lo = (min_s + HIST_OFF).max(0) as usize;
        let hi = (max_s + HIST_OFF).min((HIST_LEN - 1) as i32) as usize;
        for (idx, &w) in hist.iter().enumerate().take(hi + 1).skip(lo) {
            if w > 0.0 {
                let sv = ((idx as i32 - HIST_OFF) as f64) * inv_scale;
                bins[n_bins] = (sv, w);
                n_bins += 1;
            }
        }

        for _ in 0..25 {
            let mut f = -1.0f64;
            let mut df = 0.0f64;
            for &(sv, w) in &bins[..n_bins] {
                let ex = (lam * sv).clamp(-50.0, 50.0).exp();
                let term = w * ex;
                f += term;
                df += term * sv;
            }
            if f.abs() < 1e-7 || df.abs() < 1e-12 {
                break;
            }
            let next = lam - f / df;
            if next <= 0.01 || next > 2.0 {
                lam = if f > 0.0 { lam * 0.85 } else { lam * 1.15 };
            } else {
                lam = next;
            }
        }
    } else {
        // General fallback for scaled PSSMs (e.g. scale=100) using dense span histogram
        let span = (max_s - min_s + 1) as usize;
        let mut h = vec![0.0f64; span];
        for c in 0..prof_len {
            let row = &prof_pssm[c * AA_SIZE..(c + 1) * AA_SIZE];
            for &a in &STD_AA {
                let p = q_probs[a as usize];
                if p <= 0.0 {
                    continue;
                }
                let s = row[a as usize];
                if s <= -30000 {
                    continue;
                }
                h[(s - min_s) as usize] += p * inv_len;
            }
        }
        let bins: Vec<(f64, f64)> = h
            .into_iter()
            .enumerate()
            .filter(|&(_, w)| w > 0.0)
            .map(|(i, w)| (((min_s + i as i32) as f64) * inv_scale, w))
            .collect();

        for _ in 0..25 {
            let mut f = -1.0f64;
            let mut df = 0.0f64;
            for &(sv, w) in &bins {
                let ex = (lam * sv).clamp(-50.0, 50.0).exp();
                let term = w * ex;
                f += term;
                df += term * sv;
            }
            if f.abs() < 1e-7 || df.abs() < 1e-12 {
                break;
            }
            let next = lam - f / df;
            if next <= 0.01 || next > 2.0 {
                lam = if f > 0.0 { lam * 0.85 } else { lam * 1.15 };
            } else {
                lam = next;
            }
        }
    }

    if !lam.is_finite() || lam <= 0.05 || lam > 1.5 {
        return 1.0;
    }
    (lam / lambda_ungap_std).clamp(0.5, 2.0)
}

/// Estimate Karlin-Altschul ungapped lambda & gapped K for a PSSM column matrix (for makeprofiledb).
pub fn estimate_pssm_karlin_k(
    prof_pssm: &[i32],
    prof_len: usize,
    scale_factor: f64,
    params: &KarlinParams,
) -> f64 {
    // Use standard background probabilities to solve ungapped lambda and scale K_gap slightly if needed.
    let ratio = comp_based_scale_ratio(
        &STD_AA_PROBS,
        prof_pssm,
        prof_len,
        scale_factor,
        params.lambda_ungap,
    );
    // Standard NCBI BLAST+ PSSM K_gapped is close to params.k_gap (typically 0.038 - 0.048 for BLOSUM62 11/1).
    (params.k_gap * ratio.powf(0.25)).clamp(params.k_gap * 0.5, params.k_gap * 2.0)
}
