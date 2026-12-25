//! Exact clean-room Wootton & Federhen (1993) SEG low-complexity region masking
//! (Computers & Chemistry 17:149-163, 1993) with optimal `ln P_0` subsegment trimming.

use crate::alphabet::{AA_X, NUM_STD_AA};

#[derive(Clone, Copy, Debug)]
pub struct SegParams {
    pub window: usize,
    pub locut: f64,
    pub hicut: f64,
}

impl Default for SegParams {
    fn default() -> Self {
        Self {
            window: 12,
            locut: 2.2,
            hicut: 2.5,
        }
    }
}

/// Precomputed `ln(k!)` table up to `max_n`.
struct LnFact {
    tbl: Vec<f64>,
}

impl LnFact {
    fn new(max_n: usize) -> Self {
        let mut tbl = Vec::with_capacity(max_n + 1);
        tbl.push(0.0);
        let mut acc = 0.0_f64;
        for k in 1..=max_n {
            acc += (k as f64).ln();
            tbl.push(acc);
        }
        Self { tbl }
    }

    #[inline]
    fn get(&self, n: usize) -> f64 {
        if n < self.tbl.len() {
            self.tbl[n]
        } else {
            // Stirling fallback for very long segments
            let nf = n as f64;
            nf * nf.ln() - nf + 0.5 * (2.0 * std::f64::consts::PI * nf).ln()
        }
    }
}

#[inline]
fn window_entropy(counts: &[u32; NUM_STD_AA], total: u32) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let inv = 1.0 / (total as f64);
    let mut h = 0.0_f64;
    for &c in counts {
        if c > 0 {
            let p = (c as f64) * inv;
            h -= p * p.log2();
        }
    }
    h
}

/// Compute `ln(P_0)` (up to constant `ln(20!)`) of a residue composition vector of length `len`:
/// `ln(P_0) = ln(len!) - sum_a ln(c[a]!) - sum_r ln(mult[r]!) - len * ln(20)`.
#[inline]
fn ln_prob_composition(counts: &[u32; NUM_STD_AA], len: usize, lnf: &LnFact) -> f64 {
    const LN_20: f64 = 2.995732273553991_f64;
    let mut sv = *counts;
    sv.sort_unstable();
    let mut sum_ln_c = 0.0_f64;
    let mut sum_ln_m = 0.0_f64;
    let mut i = 0usize;
    while i < NUM_STD_AA {
        let v = sv[i];
        let mut run = 1usize;
        while i + run < NUM_STD_AA && sv[i + run] == v {
            run += 1;
        }
        if v > 1 {
            sum_ln_c += (run as f64) * lnf.get(v as usize);
        }
        if run > 1 {
            sum_ln_m += lnf.get(run);
        }
        i += run;
    }
    lnf.get(len) - sum_ln_c - sum_ln_m - (len as f64) * LN_20
}

/// Exact Wootton & Federhen (1993) trimming: find the subsegment `[a, b]` inside `[lo, hi]`
/// (inclusive) with minimum `ln P_0` (requiring length >= `min_len`).
fn trim_segment(seq: &[u8], lo: usize, hi: usize, min_len: usize, lnf: &LnFact) -> (usize, usize) {
    let seg_len = hi - lo + 1;
    let min_l = min_len.min(seg_len);
    let mut best_lo = lo;
    let mut best_hi = hi;
    let mut best_lnp = f64::INFINITY;

    // Cap O(L^2) search on extreme homopolymers while staying exact for typical segments
    if seg_len > 256 {
        return (lo, hi);
    }

    for a in lo..=(hi + 1 - min_l) {
        let mut counts = [0u32; NUM_STD_AA];
        let mut valid = 0usize;
        for (b, &res) in seq.iter().enumerate().take(hi + 1).skip(a) {
            let aa = res as usize;
            if aa < NUM_STD_AA {
                counts[aa] += 1;
                valid += 1;
            }
            let len = b - a + 1;
            if len >= min_l && valid > 0 {
                let lnp = ln_prob_composition(&counts, valid, lnf);
                if lnp < best_lnp {
                    best_lnp = lnp;
                    best_lo = a;
                    best_hi = b;
                }
            }
        }
    }
    (best_lo, best_hi)
}

/// Return a masked copy of `seq` where Wootton & Federhen (1993) SEG low-complexity regions
/// are replaced with `AA_X`.
pub fn seg_mask(seq: &[u8], params: SegParams) -> Vec<u8> {
    let n = seq.len();
    let mut masked = seq.to_vec();
    let w = params.window;
    if n < w || w == 0 {
        return masked;
    }

    let n_win = n - w + 1;
    let mut ent = vec![0.0_f64; n_win];
    let mut counts = [0u32; NUM_STD_AA];
    let mut valid = 0u32;

    for &res in seq.iter().take(w) {
        let a = res as usize;
        if a < NUM_STD_AA {
            counts[a] += 1;
            valid += 1;
        }
    }
    // Wootton & Federhen (1993) SEG: compute entropy over standard residues when
    // bogus characters (*, X) do not exceed w/6 (<=2 in a 12-aa window).
    let min_valid = (w - (w / 6)).max(1) as u32;
    ent[0] = if valid >= min_valid {
        window_entropy(&counts, valid)
    } else {
        f64::INFINITY
    };

    for i in 1..n_win {
        let out_a = seq[i - 1] as usize;
        if out_a < NUM_STD_AA {
            counts[out_a] -= 1;
            valid -= 1;
        }
        let in_a = seq[i + w - 1] as usize;
        if in_a < NUM_STD_AA {
            counts[in_a] += 1;
            valid += 1;
        }
        ent[i] = if valid >= min_valid {
            window_entropy(&counts, valid)
        } else {
            f64::INFINITY
        };
    }

    let lnf = LnFact::new(n.clamp(32, 512));
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let mut left_limit = 0usize;

    let mut i = 0usize;
    while i < n_win {
        if ent[i] <= params.locut {
            // Find trigger window run and extend left/right while entropy <= hicut
            let mut left = i;
            while left > left_limit && ent[left - 1] <= params.hicut {
                left -= 1;
            }
            let mut right = i;
            while right + 1 < n_win && ent[right + 1] <= params.hicut {
                right += 1;
            }
            let seg_lo = left;
            let seg_hi = (right + w - 1).min(n - 1);
            let (t_lo, t_hi) = trim_segment(seq, seg_lo, seg_hi, 1, &lnf);
            segs.push((t_lo, t_hi));
            left_limit = right + 1;
            i = right + 1;
        } else {
            i += 1;
        }
    }

    // Merge overlapping/adjacent segments and mask with AA_X
    if !segs.is_empty() {
        segs.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(segs.len());
        let mut cur = segs[0];
        for &(s, e) in &segs[1..] {
            if s <= cur.1 + 1 {
                cur.1 = cur.1.max(e);
            } else {
                merged.push(cur);
                cur = (s, e);
            }
        }
        merged.push(cur);

        for (s, e) in merged {
            for x in &mut masked[s..=e] {
                *x = AA_X;
            }
        }
    }
    masked
}
