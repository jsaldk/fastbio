//! Exact OES / AS / NoQ fixed-point (1e9 scale) lookup tables and statistical
//! critical-value precomputation following Zhang et al. (Bioinformatics 2014).

pub const LUT_DIM: usize = 96;
pub const LUT_SIZE: usize = LUT_DIM * LUT_DIM;
pub const SCORE_SCALE: i64 = 1_000_000_000;
pub const CRIT_TABLE_LEN: usize = 2048;

pub struct PearTables {
    pub score_match_lut: [i32; LUT_SIZE],
    pub score_mismatch_lut: [i32; LUT_SIZE],
    pub oes_match_lut: [i32; LUT_SIZE],
    pub oes_mismatch_lut: [i32; LUT_SIZE],
    pub score_n_val: i32,
    pub oes_n_val: i32,
    pub oes_crit_scaled: Vec<i64>,
    pub p_match: f64,
}

/// Precomputed ln(n!) table for fast, overflow-free binomial probabilities.
fn build_lfact(max_n: usize) -> Vec<f64> {
    let mut lf = vec![0.0f64; max_n + 1];
    for i in 1..=max_n {
        lf[i] = lf[i - 1] + (i as f64).ln();
    }
    lf
}

/// Exact probability that a random walk (+1 w.p. q, -1 w.p. 1-q) hits >= k at some step l >= l_min.
pub fn oes_p_value(l_min: usize, q: f64, k: i32) -> f64 {
    let lf = build_lfact(l_min + 130);
    oes_p_value_with_lfact(l_min, q, k, &lf)
}

fn oes_p_value_with_lfact(l_min: usize, q: f64, k: i32, lfact: &[f64]) -> f64 {
    if k <= 0 {
        return 1.0;
    }
    if q <= 0.0 {
        return 0.0;
    }
    if q >= 0.5 {
        return 1.0;
    }
    let r = q / (1.0 - q);
    let log_r = r.ln();
    let inv_drift = 1.0 / (1.0 - 2.0 * q);

    if k as usize >= l_min {
        let p = (k as f64 * log_r).exp() * inv_drift;
        return p.min(1.0);
    }

    let log_q = q.ln();
    let log_1mq = (1.0 - q).ln();
    let mut tot = 0.0f64;
    let l_end = (l_min + 128).min(lfact.len() - 1);
    for l in l_min..=l_end {
        let m_min = ((l as i32 + k + 1) / 2).max(0) as usize;
        if m_min > l {
            continue;
        }
        let lfact_l = lfact[l];
        let mut p_l = 0.0f64;
        for m in m_min..=l {
            let log_pm = lfact_l - lfact[m] - lfact[l - m]
                + (m as f64) * log_q
                + ((l - m) as f64) * log_1mq;
            let term = log_pm.exp();
            p_l += term;
            if term < 1e-15 && m > m_min + 4 {
                break;
            }
        }
        tot += p_l;
        if p_l < 1e-12 && l > l_min + 16 {
            break;
        }
    }
    tot.min(1.0)
}

impl PearTables {
    pub fn build(score_method: i32, p_value: f64, base_freqs: [f64; 4], nbase_match: bool) -> Self {
        let mut oes_match_lut = [0i32; LUT_SIZE];
        let mut oes_mismatch_lut = [0i32; LUT_SIZE];
        let mut as_match_lut = [0i32; LUT_SIZE];
        let mut as_mismatch_lut = [0i32; LUT_SIZE];
        let mut noq_match_lut = [SCORE_SCALE as i32; LUT_SIZE];
        let mut noq_mismatch_lut = [-(SCORE_SCALE as i32); LUT_SIZE];

        let mut errs = [0.0f64; LUT_DIM];
        for (q, err) in errs.iter_mut().enumerate() {
            *err = 10.0f64.powf(-(q as f64) / 10.0).min(1.0);
        }

        for (q1, &e1) in errs.iter().enumerate() {
            let c1 = 1.0 - e1;
            for (q2, &e2) in errs.iter().enumerate() {
                let c2 = 1.0 - e2;
                let idx = q1 * LUT_DIM + q2;

                // OES (Zhang et al. 2014):
                // Match:    P(same) = c1*c2 + (1/3)*e1*e2 => 2*P - 1 = 1 - 2(e1+e2) + (8/3)e1*e2
                // Mismatch: P(same) = (1/3)*(e1 + e2 - e1*e2) => 2*P - 1 = -1 + (2/3)*(e1 + e2 - e1*e2)
                let p_same_m = c1 * c2 + (1.0 / 3.0) * e1 * e2;
                let oes_m = (2.0 * p_same_m - 1.0).clamp(-1.0, 1.0);

                let p_same_mm = (1.0 / 3.0) * (e1 + e2 - e1 * e2);
                let oes_mm = (2.0 * p_same_mm - 1.0).clamp(-1.0, 0.0);

                // AS / Scaled score (-s 2): +/-(1 - e1)*(1 - e2)
                let w = (c1 * c2).clamp(0.0, 1.0);

                oes_match_lut[idx] = (oes_m * SCORE_SCALE as f64).round() as i32;
                oes_mismatch_lut[idx] = (oes_mm * SCORE_SCALE as f64).round() as i32;
                as_match_lut[idx] = (w * SCORE_SCALE as f64).round() as i32;
                as_mismatch_lut[idx] = -(as_match_lut[idx]);
                noq_match_lut[idx] = SCORE_SCALE as i32;
                noq_mismatch_lut[idx] = -(SCORE_SCALE as i32);
            }
        }

        let (score_match_lut, score_mismatch_lut) = match score_method {
            1 => (oes_match_lut, oes_mismatch_lut),
            3 => (noq_match_lut, noq_mismatch_lut),
            _ => (as_match_lut, as_mismatch_lut),
        };

        let n_val = if nbase_match {
            SCORE_SCALE as i32
        } else {
            -(SCORE_SCALE as i32 / 2) // -0.50 (expected random match 0.25 -> 2*0.25 - 1 = -0.5)
        };

        let p_match: f64 = base_freqs.iter().map(|&f| f * f).sum();

        // Precompute integer critical OES threshold crit[l_min] (test passes when best_oes > crit[l_min] * SCALE)
        let mut oes_crit_scaled = vec![0i64; CRIT_TABLE_LEN];
        if p_value < 0.999999 {
            if p_match >= 0.5 {
                oes_crit_scaled.fill(4096 * SCORE_SCALE);
            } else {
                let lfact = build_lfact(CRIT_TABLE_LEN + 130);
                let mut cur_k: i32 = 1;
                while cur_k < 4096 && oes_p_value_with_lfact(1, p_match, cur_k, &lfact) > p_value {
                    cur_k += 1;
                }
                oes_crit_scaled[0] = (cur_k as i64) * SCORE_SCALE;
                oes_crit_scaled[1] = (cur_k as i64) * SCORE_SCALE;
                for (l_min, slot) in oes_crit_scaled.iter_mut().enumerate().skip(2) {
                    while cur_k > 1
                        && oes_p_value_with_lfact(l_min, p_match, cur_k - 1, &lfact) <= p_value
                    {
                        cur_k -= 1;
                    }
                    *slot = (cur_k as i64) * SCORE_SCALE;
                }
            }
        }

        Self {
            score_match_lut,
            score_mismatch_lut,
            oes_match_lut,
            oes_mismatch_lut,
            score_n_val: n_val,
            oes_n_val: n_val,
            oes_crit_scaled,
            p_match,
        }
    }
}
