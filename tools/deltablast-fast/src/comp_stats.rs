//! Clean-room composition-based statistics for PSI-BLAST:
//! - Mode 0: disabled (standard Karlin-Altschul)
//! - Mode 1: Schaffer et al. (2001) composition-based statistics for PSSMs & matrices
//! - Mode 2: Yu & Altschul (2005) conditioned compositional score adjustment for Round 1
//!   (automatically switches to mode 1 on PSSMs, matching NCBI BLAST+ 2.9.0 `psiblast`)
//!
//! Uses a precomputed `[20][65]` per-PSSM score histogram (`PssmCompCache`) so scoring each
//! candidate subject takes ~400 FLOPs instead of `q_len * 20` (~8,000) iterations (~20x faster).

use crate::alphabet::{ALPHABET_SIZE, NUM_STD_AA, PSSM_STRIDE};
use crate::matrix::{ScoreMatrix, STD_BG_FREQ};
use crate::pssm::Pssm;

const SCORE_MIN: i32 = -32;
const SCORE_BINS: usize = 65; // -32 ..= +32

/// Precomputed per-query/PSSM composition statistics cache (built ONCE per round).
pub struct PssmCompCache {
    pub is_profile: bool,
    pub ref_ungapped_lambda: f64,
    /// For PSSM mode: `col_hist[aa][bin]` = fraction of query positions where `P[c][aa] == bin + SCORE_MIN`.
    /// Also tracks active `[min_bin..=max_bin]` for ultra-fast dot products.
    col_hist: [[f64; SCORE_BINS]; NUM_STD_AA],
    min_bin: usize,
    max_bin: usize,
    /// For Round-1 matrix mode: query amino acid frequencies `p[0..20]`.
    query_freq: [f64; NUM_STD_AA],
}

impl PssmCompCache {
    pub fn build(pssm: &Pssm, matrix: &ScoreMatrix) -> Self {
        let mut col_hist = [[0.0_f64; SCORE_BINS]; NUM_STD_AA];
        let mut min_bin = SCORE_BINS;
        let mut max_bin = 0usize;

        if pssm.is_profile && pssm.q_len > 0 {
            let inv_l = 1.0 / (pssm.q_len as f64);
            for c in 0..pssm.q_len {
                let row = &pssm.scores[c * PSSM_STRIDE..];
                for j in 0..NUM_STD_AA {
                    let s = row[j] as i32;
                    let idx = (s - SCORE_MIN).clamp(0, (SCORE_BINS - 1) as i32) as usize;
                    col_hist[j][idx] += inv_l;
                    if idx < min_bin {
                        min_bin = idx;
                    }
                    if idx > max_bin {
                        max_bin = idx;
                    }
                }
            }
        } else {
            min_bin = 0;
            max_bin = SCORE_BINS - 1;
        }

        let query_freq = aa_frequencies(&pssm.query_seq);
        let ref_ungapped_lambda = if pssm.is_profile {
            pssm.ungapped_lambda
        } else {
            matrix.ungapped.lambda
        };

        Self {
            is_profile: pssm.is_profile,
            ref_ungapped_lambda,
            col_hist,
            min_bin,
            max_bin,
            query_freq,
        }
    }

    /// Compute `(bitscore, evalue)` for `raw_score` against `subj_seq` using cached histograms.
    pub fn score(
        &self,
        raw_score: i32,
        subj_seq: &[u8],
        matrix: &ScoreMatrix,
        search_space: f64,
        cbs_mode: u8,
    ) -> (f64, f64) {
        if cbs_mode == 0 {
            let bs = matrix.bitscore(raw_score);
            let ev = matrix.evalue(raw_score, search_space);
            return (bs, ev);
        }

        let q = aa_frequencies(subj_seq);

        if self.is_profile {
            let ratio = match self.solve_pssm_comp_lambda(&q, matrix.ungapped.lambda) {
                Some(lam_comp) => (lam_comp / self.ref_ungapped_lambda).clamp(0.55, 1.18),
                None => 0.55,
            };
            let lam_g = matrix.gapped.lambda * ratio;
            let bs = matrix.bitscore_with(raw_score, lam_g, matrix.gapped.k);
            let ev = matrix.evalue_with(raw_score, search_space, lam_g, matrix.gapped.k);
            return (bs, ev);
        }

        let raw_ratio = match solve_matrix_comp_lambda(&self.query_freq, &q, matrix) {
            Some(lam_comp) => lam_comp / matrix.ungapped.lambda,
            None => 0.50,
        };

        let ratio = if cbs_mode == 1 {
            raw_ratio.clamp(0.50, 1.05)
        } else if raw_ratio >= 0.95 {
            1.0
        } else {
            (raw_ratio / 0.95).clamp(0.50, 1.0)
        };

        let lam_g = matrix.gapped.lambda * ratio;
        let bs = matrix.bitscore_with(raw_score, lam_g, matrix.gapped.k);
        let ev = matrix.evalue_with(raw_score, search_space, lam_g, matrix.gapped.k);
        (bs, ev)
    }

    fn solve_pssm_comp_lambda(&self, q: &[f64; NUM_STD_AA], init_lambda: f64) -> Option<f64> {
        if self.min_bin > self.max_bin {
            return None;
        }
        let mut bins = [0.0_f64; SCORE_BINS];
        for (j, &qj) in q.iter().enumerate().take(NUM_STD_AA) {
            let ch = &self.col_hist[j];
            for (idx, b_slot) in bins.iter_mut().enumerate().take(self.max_bin + 1).skip(self.min_bin) {
                *b_slot += qj * ch[idx];
            }
        }
        let mut expected = 0.0_f64;
        for (idx, &bv) in bins.iter().enumerate().take(self.max_bin + 1).skip(self.min_bin) {
            if bv > 0.0 {
                expected += bv * ((idx as i32 + SCORE_MIN) as f64);
            }
        }
        solve_bins_lambda(&bins, self.min_bin, self.max_bin, expected, init_lambda)
    }
}

fn aa_frequencies(seq: &[u8]) -> [f64; NUM_STD_AA] {
    let mut counts = [0u32; NUM_STD_AA];
    let mut total = 0u32;
    for &b in seq {
        if (b as usize) < NUM_STD_AA {
            counts[b as usize] += 1;
            total += 1;
        }
    }
    let pseudo = 25.0_f64;
    let inv_denom = 1.0 / ((total as f64) + pseudo);
    let mut freqs = [0.0_f64; NUM_STD_AA];
    for i in 0..NUM_STD_AA {
        freqs[i] = ((counts[i] as f64) + pseudo * STD_BG_FREQ[i]) * inv_denom;
    }
    freqs
}

fn solve_bins_lambda(
    bins: &[f64; SCORE_BINS],
    min_bin: usize,
    max_bin: usize,
    expected: f64,
    init_lambda: f64,
) -> Option<f64> {
    if expected >= -1e-4 {
        return None;
    }
    let mut act_s = [0.0_f64; SCORE_BINS];
    let mut act_w = [0.0_f64; SCORE_BINS];
    let mut n_act = 0usize;
    for (idx, &bv) in bins.iter().enumerate().take(max_bin + 1).skip(min_bin) {
        if bv > 0.0 {
            act_s[n_act] = (idx as i32 + SCORE_MIN) as f64;
            act_w[n_act] = bv;
            n_act += 1;
        }
    }
    let mut lam = init_lambda;
    for _ in 0..20 {
        let mut f = -1.0_f64;
        let mut df = 0.0_f64;
        for k in 0..n_act {
            let s = act_s[k];
            let term = act_w[k] * (lam * s).exp();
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

fn solve_matrix_comp_lambda(
    p: &[f64; NUM_STD_AA],
    q: &[f64; NUM_STD_AA],
    matrix: &ScoreMatrix,
) -> Option<f64> {
    let mut bins = [0.0_f64; SCORE_BINS];
    let mut expected = 0.0_f64;
    for (i, &pi) in p.iter().enumerate().take(NUM_STD_AA) {
        let row = i * ALPHABET_SIZE;
        for (j, &qj) in q.iter().enumerate().take(NUM_STD_AA) {
            let s = matrix.scores[row + j] as i32;
            let w = pi * qj;
            expected += w * (s as f64);
            let idx = (s - SCORE_MIN).clamp(0, (SCORE_BINS - 1) as i32) as usize;
            bins[idx] += w;
        }
    }
    solve_bins_lambda(&bins, 16, 48, expected, matrix.ungapped.lambda)
}
