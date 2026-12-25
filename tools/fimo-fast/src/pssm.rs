//! Exact PSSM scaling, DP p-value distributions, conservative u8 SIMD LUTs,
//! Benjamini-Hochberg q-values, and Bailey-Gribskov (1998) MAST combined p-values.

use crate::meme::{Alphabet, Motif};

pub const PSSM_SCALE_RANGE: f64 = 1000.0;

#[derive(Clone, Debug)]
pub struct Pssm {
    pub motif_idx: usize,
    pub id: String,
    pub alt_id: String,
    pub index_1based: usize,
    pub width: usize,
    pub alen: usize,
    pub stride: usize, // alen + 1
    pub scale: f64,
    pub offset: f64,
    /// Exact integer scaled PSSM (+ strand), length = width * stride, entries in [0, 1000].
    pub q_fwd: Vec<i16>,
    /// Reverse-complement scaled PSSM (DNA only), length = width * stride.
    pub q_rev: Vec<i16>,
    /// Conservative u8 upper-bound divisor D >= 1 (0 if width > 250).
    pub u8_div: u32,
    /// DNA: [width * 16] u8 upper-bound LUT (+ strand).
    pub u8_fwd: Vec<u8>,
    /// DNA: [width * 16] u8 upper-bound LUT (- strand).
    pub u8_rev: Vec<u8>,
    /// Protein: [width * 16] u8 LUT for residues 0..15.
    pub u8_lo: Vec<u8>,
    /// Protein: [width * 16] u8 LUT for residues 16..19 + ambig at slot 4.
    pub u8_hi: Vec<u8>,
    /// Exact DP survival CDF: cdf[s] = P(scaled_score >= s).
    pub cdf: Vec<f64>,
    /// Maximum possible integer scaled score on non-ambig residues.
    pub max_scaled_score: i32,
    /// Minimum integer scaled score passing the active p-value threshold.
    pub min_scaled_score: i32,
    /// Conservative u8 prefilter threshold corresponding to `min_scaled_score`.
    pub u8_thresh: u8,
    /// Consensus sequence string.
    pub consensus: String,
}

impl Pssm {
    pub fn build(
        motif_idx: usize,
        motif: &Motif,
        alpha: Alphabet,
        lo_bg: &[f64],
        dp_bg: &[f64],
        pseudo: f64,
        allow_ambig: bool,
        pvalue_thresh: f64,
    ) -> Self {
        let alen = alpha.len();
        let stride = alen + 1;
        let w = motif.width;

        // 1. Compute log2-odds matrix (bits) with background pseudocount
        let mut lo = vec![0.0f64; w * alen];
        let mut min_lo = f64::INFINITY;
        let mut max_lo = f64::NEG_INFINITY;
        let denom = motif.nsites + pseudo;

        for j in 0..w {
            for a in 0..alen {
                let p = motif.probs[j * alen + a];
                let bg = lo_bg[a].max(1e-12);
                let p_adj = (p * motif.nsites + pseudo * bg) / denom;
                let v = (p_adj.max(1e-300) / bg).log2();
                lo[j * alen + a] = v;
                if v < min_lo {
                    min_lo = v;
                }
                if v > max_lo {
                    max_lo = v;
                }
            }
        }

        let span = max_lo - min_lo;
        let scale = if span > 1e-12 {
            (PSSM_SCALE_RANGE / span).floor().max(1.0)
        } else {
            1.0
        };
        let offset = min_lo;

        // 2. Integer-scaled PSSM (all entries >= 0, <= 1000)
        let mut q_fwd = vec![0i16; w * stride];
        let mut max_scaled_score = 0i32;
        for j in 0..w {
            let mut col_max = 0i32;
            let mut exp_lo = 0.0f64;
            for a in 0..alen {
                let v = lo[j * alen + a];
                exp_lo += dp_bg[a] * v;
                let q = ((v - offset) * scale).round().clamp(0.0, 1000.0) as i16;
                q_fwd[j * stride + a] = q;
                if (q as i32) > col_max {
                    col_max = q as i32;
                }
            }
            let q_ambig = ((exp_lo - offset) * scale).round().clamp(0.0, 1000.0) as i16;
            q_fwd[j * stride + alen] = q_ambig;
            max_scaled_score += col_max;
        }

        // Reverse-complement PSSM for DNA
        let mut q_rev = Vec::new();
        if alpha == Alphabet::Dna {
            q_rev.resize(w * stride, 0i16);
            for j in 0..w {
                let rj = w - 1 - j;
                for a in 0..4 {
                    q_rev[j * stride + a] = q_fwd[rj * stride + (3 - a)];
                }
                q_rev[j * stride + 4] = q_fwd[rj * stride + 4];
            }
        }

        // 3. Exact DP PDF -> CDF survival distribution
        let cdf = compute_dp_cdf(&q_fwd, w, alen, stride, dp_bg, max_scaled_score as usize);

        // 4. Minimum scaled score achieving p <= pvalue_thresh
        let min_scaled_score = min_score_for_pvalue(&cdf, pvalue_thresh);

        // 5. Conservative u8 upper-bound LUTs for AVX2/AVX-512 vpshufb prefilter
        let (u8_div, u8_fwd, u8_rev, u8_lo, u8_hi) =
            build_u8_luts(&q_fwd, &q_rev, w, alpha, allow_ambig);
        let u8_thresh = calc_u8_thresh(min_scaled_score, u8_div);

        Self {
            motif_idx,
            id: motif.id.clone(),
            alt_id: motif.alt_id.clone(),
            index_1based: motif.index_1based,
            width: w,
            alen,
            stride,
            scale,
            offset,
            q_fwd,
            q_rev,
            u8_div,
            u8_fwd,
            u8_rev,
            u8_lo,
            u8_hi,
            cdf,
            max_scaled_score,
            min_scaled_score,
            u8_thresh,
            consensus: motif.consensus(alpha),
        }
    }

    #[inline]
    pub fn unscaled_score(&self, scaled: i32) -> f64 {
        (scaled as f64) / self.scale + (self.width as f64) * self.offset
    }

    #[inline]
    pub fn pvalue(&self, scaled: i32) -> f64 {
        if scaled <= 0 {
            1.0
        } else if (scaled as usize) >= self.cdf.len() {
            *self.cdf.last().unwrap_or(&1e-300)
        } else {
            self.cdf[scaled as usize]
        }
    }

    /// Recompute exact DP CDF under a custom sequence-composition background (`mast -comp`).
    pub fn cdf_for_background(&self, bg: &[f64]) -> Vec<f64> {
        compute_dp_cdf(
            &self.q_fwd,
            self.width,
            self.alen,
            self.stride,
            bg,
            self.max_scaled_score as usize,
        )
    }
}

pub fn compute_dp_cdf(
    q_fwd: &[i16],
    width: usize,
    alen: usize,
    stride: usize,
    bg: &[f64],
    max_sum: usize,
) -> Vec<f64> {
    let mut pdf = vec![0.0f64; max_sum + 1];
    let mut nxt = vec![0.0f64; max_sum + 1];
    pdf[0] = 1.0;
    let mut cur_max = 0usize;

    for j in 0..width {
        let row = &q_fwd[j * stride..j * stride + alen];
        let mut rmax = 0usize;
        for &q in row {
            if (q as usize) > rmax {
                rmax = q as usize;
            }
        }
        let next_max = (cur_max + rmax).min(max_sum);
        for v in &mut nxt[..=next_max] {
            *v = 0.0;
        }
        for s in 0..=cur_max {
            let p = pdf[s];
            if p == 0.0 {
                continue;
            }
            for a in 0..alen {
                let dst = s + row[a] as usize;
                if dst <= next_max {
                    nxt[dst] += p * bg[a];
                }
            }
        }
        std::mem::swap(&mut pdf, &mut nxt);
        cur_max = next_max;
    }

    let mut cdf = vec![0.0f64; max_sum + 1];
    let mut acc = 0.0f64;
    for s in (0..=max_sum).rev() {
        acc += pdf[s];
        cdf[s] = acc.clamp(1e-300, 1.0);
    }
    cdf
}

pub fn min_score_for_pvalue(cdf: &[f64], thresh: f64) -> i32 {
    if thresh >= 1.0 {
        return 0;
    }
    if thresh <= 0.0 {
        return i32::MAX;
    }
    // cdf is monotonically non-increasing; binary search for first s where cdf[s] <= thresh
    let mut lo = 0usize;
    let mut hi = cdf.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if cdf[mid] <= thresh {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if lo >= cdf.len() {
        i32::MAX
    } else {
        lo as i32
    }
}

pub fn calc_u8_thresh(min_score: i32, u8_div: u32) -> u8 {
    if u8_div == 0 || min_score <= 0 {
        return 0;
    }
    if min_score == i32::MAX {
        return 255;
    }
    let t = (min_score as u64).div_ceil(u8_div as u64);
    t.min(255) as u8
}

fn build_u8_luts(
    q_fwd: &[i16],
    q_rev: &[i16],
    width: usize,
    alpha: Alphabet,
    allow_ambig: bool,
) -> (u32, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    if width == 0 || width > 250 {
        return (0, Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let alen = alpha.len();
    let stride = alen + 1;
    let check_len = if allow_ambig { stride } else { alen };

    let mut col_max = vec![0u32; width];
    let mut total_max = 0u32;
    for j in 0..width {
        let mut mx = 0u32;
        for a in 0..check_len {
            let v = q_fwd[j * stride + a].max(0) as u32;
            if v > mx {
                mx = v;
            }
        }
        col_max[j] = mx;
        total_max += mx;
    }

    // Find smallest integer divisor D >= 1 such that sum_j ceil(col_max[j] / D) <= 254
    let mut div = ((total_max as f64) / 254.0).ceil().max(1.0) as u32;
    loop {
        let mut sum_u8 = 0u32;
        for &mx in &col_max {
            sum_u8 += mx.div_ceil(div);
        }
        if sum_u8 <= 254 {
            break;
        }
        div += 1;
    }

    let ceil_div = |val: i16| -> u8 {
        let v = val.max(0) as u32;
        (v.div_ceil(div).min(254)) as u8
    };

    match alpha {
        Alphabet::Dna => {
            let mut u8_fwd = vec![0u8; width * 16];
            let mut u8_rev = vec![0u8; width * 16];
            for j in 0..width {
                for a in 0..4 {
                    u8_fwd[j * 16 + a] = ceil_div(q_fwd[j * stride + a]);
                    u8_rev[j * 16 + a] = ceil_div(q_rev[j * stride + a]);
                }
                if allow_ambig {
                    u8_fwd[j * 16 + 4] = ceil_div(q_fwd[j * stride + 4]);
                    u8_rev[j * 16 + 4] = ceil_div(q_rev[j * stride + 4]);
                }
            }
            (div, u8_fwd, u8_rev, Vec::new(), Vec::new())
        }
        Alphabet::Protein => {
            let mut u8_lo = vec![0u8; width * 16];
            let mut u8_hi = vec![0u8; width * 16];
            for j in 0..width {
                for a in 0..16 {
                    u8_lo[j * 16 + a] = ceil_div(q_fwd[j * stride + a]);
                }
                for a in 16..20 {
                    u8_hi[j * 16 + (a - 16)] = ceil_div(q_fwd[j * stride + a]);
                }
                if allow_ambig {
                    u8_hi[j * 16 + 4] = ceil_div(q_fwd[j * stride + 20]);
                }
            }
            (div, Vec::new(), Vec::new(), u8_lo, u8_hi)
        }
    }
}

/// Sequence p-value from single-position p-value over `n_pos` independent windows:
/// `1 - (1 - p_pos)^n_pos`, computed stably for arbitrarily tiny `p_pos`.
#[inline]
pub fn seq_pvalue_from_pos(p_pos: f64, n_pos: u64) -> f64 {
    if n_pos == 0 || p_pos >= 1.0 {
        return 1.0;
    }
    if p_pos <= 0.0 {
        return 0.0;
    }
    let n = n_pos as f64;
    if p_pos < 1e-6 && n * p_pos < 1e-4 {
        (n * p_pos * (1.0 - 0.5 * (n - 1.0) * p_pos)).clamp(1e-300, 1.0)
    } else {
        (-(n * (-p_pos).ln_1p()).exp_m1()).clamp(1e-300, 1.0)
    }
}

/// Exact Bailey & Gribskov (1998) product-of-p-values combined p-value:
/// `Q_m(P) = P * sum_{k=0}^{m-1} (-ln P)^k / k!` where `P = prod_i p_i`.
/// Uses log-space accumulation (`x = sum_i (-ln p_i)`) to avoid underflow/overflow.
pub fn combined_pvalue_product(seq_pvalues: &[f64]) -> f64 {
    let m = seq_pvalues.len();
    if m == 0 {
        return 1.0;
    }
    if m == 1 {
        return seq_pvalues[0].clamp(0.0, 1.0);
    }
    let mut x = 0.0f64;
    for &p in seq_pvalues {
        if p <= 0.0 {
            return 0.0;
        }
        if p < 1.0 {
            x -= p.ln();
        }
    }
    if x <= 0.0 {
        return 1.0;
    }

    // Compute log terms: t_k = -x + k * ln(x) - ln(k!)
    let ln_x = x.ln();
    let mut stack_terms = [0.0f64; 64];
    let mut heap_terms: Vec<f64>;
    let log_terms: &mut [f64] = if m <= stack_terms.len() {
        &mut stack_terms[..m]
    } else {
        heap_terms = vec![0.0f64; m];
        &mut heap_terms[..]
    };
    let mut log_fact = 0.0f64;
    let mut max_lt = f64::NEG_INFINITY;
    for (k, slot) in log_terms.iter_mut().enumerate() {
        if k > 0 {
            log_fact += (k as f64).ln();
        }
        let lt = -x + (k as f64) * ln_x - log_fact;
        if lt > max_lt {
            max_lt = lt;
        }
        *slot = lt;
    }
    let sum_exp: f64 = log_terms.iter().map(|&lt| (lt - max_lt).exp()).sum();
    let log_q = max_lt + sum_exp.ln();
    if log_q >= 0.0 {
        1.0
    } else if log_q < -700.0 {
        0.0
    } else {
        log_q.exp().clamp(0.0, 1.0)
    }
}

/// Compute Benjamini-Hochberg q-values for a slice of p-values sorted ascending,
/// given `n_tests` total hypotheses tested.
pub fn benjamini_hochberg(sorted_pvalues: &[f64], n_tests: u64) -> Vec<f64> {
    let n = sorted_pvalues.len();
    if n == 0 {
        return Vec::new();
    }
    let m = (n_tests.max(n as u64)) as f64;
    let mut q = vec![0.0f64; n];
    for (i, &p) in sorted_pvalues.iter().enumerate() {
        q[i] = ((m * p) / ((i + 1) as f64)).clamp(0.0, 1.0);
    }
    for i in (0..n.saturating_sub(1)).rev() {
        if q[i] > q[i + 1] {
            q[i] = q[i + 1];
        }
    }
    q
}

/// Compute pairwise Pearson correlation between two motifs (for MAST header summary).
pub fn motif_correlation(a: &Motif, b: &Motif, alen: usize) -> f64 {
    let wa = a.width;
    let wb = b.width;
    let mut best_r = -1.0f64;
    let min_ov = wa.min(wb);
    if min_ov == 0 {
        return 0.0;
    }
    for shift in -(wb as isize - 1)..=(wa as isize - 1) {
        let a_start = shift.max(0) as usize;
        let b_start = (-shift).max(0) as usize;
        let ov = (wa - a_start).min(wb - b_start);
        if ov < min_ov {
            continue;
        }
        let n = (ov * alen) as f64;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut syy = 0.0;
        let mut sxy = 0.0;
        for k in 0..ov {
            let ra = &a.probs[(a_start + k) * alen..(a_start + k + 1) * alen];
            let rb = &b.probs[(b_start + k) * alen..(b_start + k + 1) * alen];
            for c in 0..alen {
                let x = ra[c];
                let y = rb[c];
                sx += x;
                sy += y;
                sxx += x * x;
                syy += y * y;
                sxy += x * y;
            }
        }
        let denom = ((n * sxx - sx * sx) * (n * syy - sy * sy)).max(0.0).sqrt();
        let r = if denom > 1e-12 {
            (n * sxy - sx * sy) / denom
        } else {
            0.0
        };
        if r > best_r {
            best_r = r;
        }
    }
    best_r
}
