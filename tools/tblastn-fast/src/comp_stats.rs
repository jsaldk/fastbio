//! Clean-room composition-based statistics (`comp_based_stats 0` and `2`).
//!
//! Aggregates `p_i * q_j` into discrete integer score bins before Newton-Raphson,
//! solving `sum_s w_s exp(lambda * s) = 1` in ~16 bins instead of 400 `exp()` calls.

use crate::alphabet::NUM_STD_AA;
use crate::matrix::ScoreMatrix;

const STD_BG_FREQ: [f64; NUM_STD_AA] = [
    0.078047, 0.051295, 0.044873, 0.053640, 0.019246,
    0.042644, 0.062949, 0.073772, 0.021992, 0.051420,
    0.090191, 0.057438, 0.022425, 0.038556, 0.052028,
    0.071198, 0.058413, 0.013298, 0.032165, 0.064409,
];

const SCORE_MIN: i32 = -16;
const SCORE_BINS: usize = 33; // covers integer scores -16 ..= +16

fn aa_frequencies(seq: &[u8]) -> [f64; NUM_STD_AA] {
    let mut counts = [0.0_f64; NUM_STD_AA];
    let mut total = 0.0_f64;
    for &b in seq {
        if (b as usize) < NUM_STD_AA {
            counts[b as usize] += 1.0;
            total += 1.0;
        }
    }
    let pseudo = 25.0_f64;
    let denom = total + pseudo;
    let mut freqs = [0.0_f64; NUM_STD_AA];
    for i in 0..NUM_STD_AA {
        freqs[i] = (counts[i] + pseudo * STD_BG_FREQ[i]) / denom;
    }
    freqs
}

fn solve_compositional_lambda(
    p: &[f64; NUM_STD_AA],
    q: &[f64; NUM_STD_AA],
    matrix: &ScoreMatrix,
) -> Option<f64> {
    let mut bins = [0.0_f64; SCORE_BINS];
    let mut expected = 0.0_f64;
    for (i, &pi) in p.iter().enumerate().take(NUM_STD_AA) {
        let row = i * crate::alphabet::ALPHABET_SIZE;
        for (j, &qj) in q.iter().enumerate().take(NUM_STD_AA) {
            let s = matrix.scores[row + j] as i32;
            let w = pi * qj;
            expected += w * (s as f64);
            let idx = (s - SCORE_MIN).clamp(0, (SCORE_BINS - 1) as i32) as usize;
            bins[idx] += w;
        }
    }
    if expected >= -1e-4 {
        return None;
    }

    // Collect compact list of active score bins (typically 12..16 entries for BLOSUM62)
    let mut active_s = [0.0_f64; SCORE_BINS];
    let mut active_w = [0.0_f64; SCORE_BINS];
    let mut n_active = 0usize;
    for (idx, &bw) in bins.iter().enumerate().take(SCORE_BINS) {
        if bw > 0.0 {
            active_s[n_active] = (idx as i32 + SCORE_MIN) as f64;
            active_w[n_active] = bw;
            n_active += 1;
        }
    }

    let mut lam = matrix.ungapped.lambda;
    for _ in 0..20 {
        let mut f = -1.0_f64;
        let mut df = 0.0_f64;
        for k in 0..n_active {
            let s = active_s[k];
            let term = active_w[k] * (lam * s).exp();
            f += term;
            df += term * s;
        }
        if f.abs() < 1e-8 {
            break;
        }
        if df.abs() < 1e-12 || !df.is_finite() {
            return None;
        }
        let next = lam - f / df;
        if next <= 0.01 || next > 2.0 || !next.is_finite() {
            lam = (lam * 0.5).max(0.02);
        } else {
            lam = next;
        }
    }
    if lam > 0.01 && lam.is_finite() {
        Some(lam)
    } else {
        None
    }
}

/// Compute `(bitscore, evalue)` with optional composition-based score adjustment (`cbs == 2`).
/// Because `ratio <= 1.0`, adjusted E-value is always `>=` standard Karlin-Altschul E-value.
pub fn score_with_comp_stats(
    raw_score: i32,
    query_seq: &[u8],
    subj_window: &[u8],
    matrix: &ScoreMatrix,
    search_space: f64,
    cbs_mode: u8,
) -> (f64, f64) {
    if cbs_mode == 0 {
        let bs = matrix.bitscore(raw_score);
        let ev = matrix.evalue(raw_score, search_space);
        return (bs, ev);
    }

    let p = aa_frequencies(query_seq);
    let q = aa_frequencies(subj_window);
    let ratio = match solve_compositional_lambda(&p, &q, matrix) {
        Some(lam_comp) => (lam_comp / matrix.ungapped.lambda).clamp(0.45, 1.0),
        None => 0.45,
    };
    let lam_g = matrix.gapped.lambda * ratio;
    let bs = matrix.bitscore_with(raw_score, lam_g, matrix.gapped.k);
    let ev = matrix.evalue_with(raw_score, search_space, lam_g, matrix.gapped.k);
    (bs, ev)
}
