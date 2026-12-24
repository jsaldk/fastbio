use crate::eval::eval_structure;
use crate::params::{encode_seq, pair_type, EnergyParams, FoldConfig, MAXLOOP, REV_PAIR, TURN};
use crate::simd::dot_f64;

#[derive(Clone, Debug)]
pub struct PfResult {
    pub ensemble_kcal: f64,
    pub prob_summary: String,
    pub centroid_struct: String,
    pub centroid_dcal: i32,
    pub centroid_dist: f64,
    pub mfe_freq: f64,
    pub diversity: f64,
    pub mea_struct: Option<String>,
    pub mea_dcal: Option<i32>,
    pub mea_score: Option<f64>,
}

#[inline(always)]
fn can_close_loop(t: u8, no_closing_gu: bool) -> bool {
    t != 0 && !(no_closing_gu && (t == 3 || t == 4))
}

#[inline(always)]
fn exp_boltz(dcal: i32, kt_dcal: f64) -> f64 {
    (-(dcal as f64) / kt_dcal).exp()
}

/// Precomputed Boltzmann weights for fast McCaskill partition function DP.
struct PfExp {
    kt_dcal: f64,
    kt_kcal: f64,
    scale: Vec<f64>, // scale[k] = pf_scale^(-k)
    log_pf_scale: f64,
    exp_ml_close: f64,
    exp_ml_base: f64,
    exp_term_au: f64,
    exp_stack: [[f64; 7]; 7],
    exp_bulge: [f64; 31],
    exp_dangle5: [[f64; 5]; 7],
    exp_dangle3: [[f64; 5]; 7],
    exp_mismatch_m: [[[f64; 5]; 5]; 7],
    exp_mismatch_ext: [[[f64; 5]; 5]; 7],
    exp_mismatch_i: [[[f64; 5]; 5]; 7],
    exp_mismatch_1ni: [[[f64; 5]; 5]; 7],
    exp_mismatch_23i: [[[f64; 5]; 5]; 7],
    exp_size_ninio_rev: [f64; 32 * 32],
    exp_int11: Vec<f64>,
    exp_int21: Vec<f64>,
    exp_int22: Vec<f64>,
    exp_ml_intern: f64,
}

impl PfExp {
    fn new(params: &EnergyParams, n: usize, mfe_dcal: i32) -> Self {
        let kt_dcal = params.kt_dcal;
        let kt_kcal = params.kt_kcal;
        let mfe_kcal = (mfe_dcal as f64) / 100.0;
        let pf_scale = if n > 0 {
            (-1.07 * mfe_kcal.min(0.0) / ((n as f64) * kt_kcal)).exp().max(1.0)
        } else {
            1.0
        };
        let log_pf_scale = pf_scale.ln();
        let mut scale = vec![1.0f64; (n + 2).max(34)];
        let inv = 1.0 / pf_scale;
        for k in 1..scale.len() {
            scale[k] = scale[k - 1] * inv;
        }

        let mut exp_stack = [[0.0; 7]; 7];
        for i in 1..7 {
            for j in 1..7 {
                exp_stack[i][j] = exp_boltz(params.stack[i][j], kt_dcal);
            }
        }
        let mut exp_bulge = [0.0; 31];
        for i in 0..31 {
            exp_bulge[i] = exp_boltz(params.bulge[i], kt_dcal);
        }
        let mut exp_dangle5 = [[1.0; 5]; 7];
        let mut exp_dangle3 = [[1.0; 5]; 7];
        for t in 1..7 {
            for x in 1..5 {
                exp_dangle5[t][x] = exp_boltz(params.dangle5[t][x], kt_dcal);
                exp_dangle3[t][x] = exp_boltz(params.dangle3[t][x], kt_dcal);
            }
        }
        let mut exp_mismatch_m = [[[1.0; 5]; 5]; 7];
        let mut exp_mismatch_ext = [[[1.0; 5]; 5]; 7];
        let mut exp_mismatch_i = [[[1.0; 5]; 5]; 7];
        let mut exp_mismatch_1ni = [[[1.0; 5]; 5]; 7];
        let mut exp_mismatch_23i = [[[1.0; 5]; 5]; 7];
        for t in 1..7 {
            for x in 1..5 {
                for y in 1..5 {
                    exp_mismatch_m[t][x][y] = exp_boltz(params.mismatch_m[t][x][y], kt_dcal);
                    exp_mismatch_ext[t][x][y] = exp_boltz(params.mismatch_ext[t][x][y], kt_dcal);
                    exp_mismatch_i[t][x][y] = exp_boltz(params.mismatch_i[t][x][y], kt_dcal);
                    exp_mismatch_1ni[t][x][y] = exp_boltz(params.mismatch_1ni[t][x][y], kt_dcal);
                    exp_mismatch_23i[t][x][y] = exp_boltz(params.mismatch_23i[t][x][y], kt_dcal);
                }
            }
        }
        let mut exp_size_ninio_rev = [0.0f64; 32 * 32];
        for u1 in 1..=30usize {
            for u2 in 1..=(30 - u1) {
                let dcal = params.size_ninio_rev[u1 * 32 + (30 - u2)];
                exp_size_ninio_rev[u1 * 32 + (30 - u2)] =
                    exp_boltz(dcal, kt_dcal) * scale[u1 + u2 + 2];
            }
        }
        let exp_int11: Vec<f64> = params.int11.iter().map(|&e| exp_boltz(e, kt_dcal)).collect();
        let exp_int21: Vec<f64> = params.int21.iter().map(|&e| exp_boltz(e, kt_dcal)).collect();
        let exp_int22: Vec<f64> = params.int22.iter().map(|&e| exp_boltz(e, kt_dcal)).collect();

        Self {
            kt_dcal,
            kt_kcal,
            scale,
            log_pf_scale,
            exp_ml_close: exp_boltz(params.ml_closing, kt_dcal),
            exp_ml_base: exp_boltz(params.ml_base, kt_dcal),
            exp_term_au: exp_boltz(params.terminal_au, kt_dcal),
            exp_stack,
            exp_bulge,
            exp_dangle5,
            exp_dangle3,
            exp_mismatch_m,
            exp_mismatch_ext,
            exp_mismatch_i,
            exp_mismatch_1ni,
            exp_mismatch_23i,
            exp_size_ninio_rev,
            exp_int11,
            exp_int21,
            exp_int22,
            exp_ml_intern: exp_boltz(params.ml_intern, kt_dcal),
        }
    }

    #[inline(always)]
    fn ext_stem(&self, t: u8, s5: u8, s3: u8, dangles: i32) -> f64 {
        let mut w = if t > 2 { self.exp_term_au } else { 1.0 };
        if dangles == 2 {
            if s5 != 0 && s3 != 0 {
                w *= self.exp_mismatch_ext[t as usize][s5 as usize][s3 as usize];
            } else if s5 != 0 {
                w *= self.exp_dangle5[t as usize][s5 as usize];
            } else if s3 != 0 {
                w *= self.exp_dangle3[t as usize][s3 as usize];
            }
        }
        w
    }

    #[inline(always)]
    fn ml_stem(&self, t: u8, s5: u8, s3: u8, dangles: i32) -> f64 {
        let mut w = self.exp_ml_intern * if t > 2 { self.exp_term_au } else { 1.0 };
        if dangles == 2 {
            if s5 != 0 && s3 != 0 {
                w *= self.exp_mismatch_m[t as usize][s5 as usize][s3 as usize];
            } else if s5 != 0 {
                w *= self.exp_dangle5[t as usize][s5 as usize];
            } else if s3 != 0 {
                w *= self.exp_dangle3[t as usize][s3 as usize];
            }
        }
        w
    }

    #[inline(always)]
    fn int11(&self, t1: u8, t2: u8, x: u8, y: u8) -> f64 {
        if t1 == 0 || t2 == 0 || x == 0 || y == 0 { return 0.0; }
        let idx = ((((t1 as usize - 1) * 6 + (t2 as usize - 1)) * 4 + (x as usize - 1)) * 4) + (y as usize - 1);
        self.exp_int11[idx]
    }
    #[inline(always)]
    fn int21(&self, t1: u8, t2: u8, x: u8, y: u8, z: u8) -> f64 {
        if t1 == 0 || t2 == 0 || x == 0 || y == 0 || z == 0 { return 0.0; }
        let idx = (((((t1 as usize - 1) * 6 + (t2 as usize - 1)) * 4 + (x as usize - 1)) * 4 + (y as usize - 1)) * 4) + (z as usize - 1);
        self.exp_int21[idx]
    }
    #[inline(always)]
    fn int22(&self, t1: u8, t2: u8, x1: u8, x2: u8, y2: u8, y1: u8) -> f64 {
        if t1 == 0 || t2 == 0 || x1 == 0 || x2 == 0 || y2 == 0 || y1 == 0 { return 0.0; }
        let idx = ((((((t1 as usize - 1) * 6 + (t2 as usize - 1)) * 4 + (x1 as usize - 1)) * 4 + (x2 as usize - 1)) * 4 + (y2 as usize - 1)) * 4) + (y1 as usize - 1);
        self.exp_int22[idx]
    }

    #[inline(always)]
    fn exp_loop_int_full(
        &self,
        t1: u8,
        t2: u8,
        u1: usize,
        u2: usize,
        s_i1: u8,
        s_j1: u8,
        s_p1: u8,
        s_q1: u8,
        params: &EnergyParams,
    ) -> f64 {
        let usum = u1 + u2;
        let sc = self.scale[usum + 2];
        if usum == 0 {
            return self.exp_stack[t1 as usize][t2 as usize] * sc;
        }
        let rt2 = REV_PAIR[t2 as usize];
        if u1 == 0 || u2 == 0 {
            let b = if usum <= MAXLOOP {
                self.exp_bulge[usum]
            } else {
                exp_boltz(
                    params.bulge[30] + (params.lxc * ((usum as f64) / 30.0).ln()) as i32,
                    self.kt_dcal,
                )
            };
            if usum == 1 {
                return b * self.exp_stack[t1 as usize][t2 as usize] * sc;
            }
            let mut w = b * sc;
            if t1 > 2 { w *= self.exp_term_au; }
            if t2 > 2 { w *= self.exp_term_au; }
            return w;
        }
        if u1 == 1 && u2 == 1 {
            return self.int11(t1, t2, s_i1, s_j1) * sc;
        }
        if u1 == 1 && u2 == 2 {
            return self.int21(t1, t2, s_i1, s_j1, s_q1) * sc;
        }
        if u1 == 2 && u2 == 1 {
            let rt1 = REV_PAIR[t1 as usize];
            return self.int21(rt2, rt1, s_j1, s_p1, s_i1) * sc;
        }
        if u1 == 2 && u2 == 2 {
            return self.int22(t1, t2, s_i1, s_p1, s_q1, s_j1) * sc;
        }
        let base_sc = if usum <= MAXLOOP {
            self.exp_size_ninio_rev[u1 * 32 + (30 - u2)]
        } else {
            let diff = if u1 > u2 { u1 - u2 } else { u2 - u1 } as i32;
            let asym = (diff * params.ninio).min(params.max_ninio);
            let e = params.internal[30]
                + (params.lxc * ((usum as f64) / 30.0).ln()) as i32
                + asym;
            exp_boltz(e, self.kt_dcal) * sc
        };
        if u1 == 1 || u2 == 1 {
            base_sc
                * self.exp_mismatch_1ni[t1 as usize][s_i1 as usize][s_j1 as usize]
                * self.exp_mismatch_1ni[rt2 as usize][s_q1 as usize][s_p1 as usize]
        } else if usum == 5 {
            base_sc
                * self.exp_mismatch_23i[t1 as usize][s_i1 as usize][s_j1 as usize]
                * self.exp_mismatch_23i[rt2 as usize][s_q1 as usize][s_p1 as usize]
        } else {
            base_sc
                * self.exp_mismatch_i[t1 as usize][s_i1 as usize][s_j1 as usize]
                * self.exp_mismatch_i[rt2 as usize][s_q1 as usize][s_p1 as usize]
        }
    }
}

/// Compute McCaskill partition function, base-pair probabilities, centroid, diversity, and optional MEA.
pub fn compute_pf(
    seq_str: &str,
    mfe_dcal: i32,
    params: &EnergyParams,
    cfg: &FoldConfig,
) -> PfResult {
    let seq = encode_seq(seq_str.as_bytes());
    let n = seq.len();
    if n < TURN + 2 {
        let empty = ".".repeat(n);
        return PfResult {
            ensemble_kcal: 0.0,
            prob_summary: empty.clone(),
            centroid_struct: empty.clone(),
            centroid_dcal: 0,
            centroid_dist: 0.0,
            mfe_freq: 1.0,
            diversity: 0.0,
            mea_struct: if cfg.mea { Some(empty) } else { None },
            mea_dcal: if cfg.mea { Some(0) } else { None },
            mea_score: if cfg.mea { Some(n as f64) } else { None },
        };
    }

    let stride = ((n + 7) / 8) * 8;
    let total = n * stride;
    let pf = PfExp::new(params, n, mfe_dcal);
    // Note: in ViennaRNA -p, dangles=1 is treated as dangles=2 for PF (documented ViennaRNA behavior).
    let dangles_pf = if cfg.dangles == 0 { 0 } else { 2 };

    let mut qb = vec![0.0f64; total];
    let mut qb_use = vec![0.0f64; total];
    let mut qb_mmi = vec![0.0f64; total];
    let mut qm = vec![0.0f64; total];
    let mut qm_t = vec![0.0f64; total];
    let mut qm1 = vec![0.0f64; total];
    let mut qm1_t = vec![0.0f64; total];
    let mut q1 = vec![0.0f64; total];
    let mut qm2 = vec![0.0f64; total];

    let ml_step = pf.exp_ml_base * pf.scale[1];

    // Inside algorithm: i from n-1 down to 0, j from i+TURN+1 to n-1
    for i in (0..(n - TURN - 1)).rev() {
        for j in (i + TURN + 1)..n {
            let idx = i * stride + j;
            let t1 = if cfg.max_bp_span < 0 || (j - i + 1) as i32 <= cfg.max_bp_span {
                pair_type(seq[i], seq[j], cfg.no_gu)
            } else {
                0
            };

            if t1 != 0 {
                // 0. Stack
                let mut q_stack = 0.0f64;
                if j - i >= TURN + 3 {
                    let p = i + 1;
                    let q = j - 1;
                    let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
                    if t2 != 0 {
                        let inner = qb[p * stride + q];
                        if inner > 0.0 {
                            q_stack = inner * pf.exp_stack[t1 as usize][t2 as usize] * pf.scale[2];
                        }
                    }
                }

                let mut q_loop = 0.0f64;
                if can_close_loop(t1, cfg.no_closing_gu) {
                    // 1. Hairpin
                    let hp_e = params.e_hairpin(&seq, i, j, t1, cfg.no_tetra);
                    q_loop += exp_boltz(hp_e, pf.kt_dcal) * pf.scale[j - i + 1];

                    // 2. Bulges + special internal + SIMD generic internal
                    let max_u = ((j - i).saturating_sub(TURN + 3)).min(MAXLOOP);
                    if max_u >= 1 {
                        let s_i1 = seq[i + 1];
                        let s_j1 = seq[j - 1];
                        let rt1 = REV_PAIR[t1 as usize];

                        // Left bulges (u2 = 0)
                        let q_b = j - 1;
                        let sb = seq[q_b];
                        for u1 in 1..=max_u {
                            let p = i + 1 + u1;
                            let t2 = pair_type(seq[p], sb, cfg.no_gu);
                            if can_close_loop(t2, cfg.no_closing_gu) {
                                let inner = qb_use[p * stride + q_b];
                                if inner > 0.0 {
                                    let w = if u1 == 1 {
                                        pf.exp_bulge[1] * pf.exp_stack[t1 as usize][t2 as usize] * pf.scale[3]
                                    } else {
                                        let mut ww = pf.exp_bulge[u1] * pf.scale[u1 + 2];
                                        if t1 > 2 { ww *= pf.exp_term_au; }
                                        if t2 > 2 { ww *= pf.exp_term_au; }
                                        ww
                                    };
                                    q_loop += inner * w;
                                }
                            }
                        }

                        // Right bulges (u1 = 0)
                        let p_b = i + 1;
                        let sa = seq[p_b];
                        for u2 in 1..=max_u {
                            let q = j - 1 - u2;
                            let t2 = pair_type(sa, seq[q], cfg.no_gu);
                            if can_close_loop(t2, cfg.no_closing_gu) {
                                let inner = qb_use[p_b * stride + q];
                                if inner > 0.0 {
                                    let w = if u2 == 1 {
                                        pf.exp_bulge[1] * pf.exp_stack[t1 as usize][t2 as usize] * pf.scale[3]
                                    } else {
                                        let mut ww = pf.exp_bulge[u2] * pf.scale[u2 + 2];
                                        if t1 > 2 { ww *= pf.exp_term_au; }
                                        if t2 > 2 { ww *= pf.exp_term_au; }
                                        ww
                                    };
                                    q_loop += inner * w;
                                }
                            }
                        }

                        // u1 == 1
                        if max_u >= 2 {
                            let p = i + 2;
                            let sa = seq[p];
                            // 1x1
                            let q = j - 2;
                            let t2 = pair_type(sa, seq[q], cfg.no_gu);
                            if can_close_loop(t2, cfg.no_closing_gu) {
                                let inner = qb_use[p * stride + q];
                                if inner > 0.0 {
                                    q_loop += inner * pf.int11(t1, t2, s_i1, s_j1) * pf.scale[4];
                                }
                            }
                            // 1x2
                            if max_u >= 3 {
                                let q = j - 3;
                                let t2 = pair_type(sa, seq[q], cfg.no_gu);
                                if can_close_loop(t2, cfg.no_closing_gu) {
                                    let inner = qb_use[p * stride + q];
                                    if inner > 0.0 {
                                        q_loop += inner * pf.int21(t1, t2, s_i1, s_j1, seq[q + 1]) * pf.scale[5];
                                    }
                                }
                            }
                            // 1x(u2 >= 3)
                            if max_u >= 4 {
                                let mm_out = pf.exp_mismatch_1ni[t1 as usize][s_i1 as usize][s_j1 as usize];
                                let s_p1 = seq[p - 1] as usize;
                                for u2 in 3..=(max_u - 1) {
                                    let q = j - 1 - u2;
                                    let t2 = pair_type(sa, seq[q], cfg.no_gu);
                                    if can_close_loop(t2, cfg.no_closing_gu) {
                                        let inner = qb_use[p * stride + q];
                                        if inner > 0.0 {
                                            let rt2 = REV_PAIR[t2 as usize] as usize;
                                            q_loop += inner
                                                * pf.exp_size_ninio_rev[1 * 32 + (30 - u2)]
                                                * mm_out
                                                * pf.exp_mismatch_1ni[rt2][seq[q + 1] as usize][s_p1];
                                        }
                                    }
                                }
                            }
                        }

                        // u2 == 1 (2x1 and >=3 x 1)
                        if max_u >= 3 {
                            let q = j - 2;
                            let sb = seq[q];
                            let p = i + 3;
                            let t2 = pair_type(seq[p], sb, cfg.no_gu);
                            if can_close_loop(t2, cfg.no_closing_gu) {
                                let inner = qb_use[p * stride + q];
                                if inner > 0.0 {
                                    let rt2 = REV_PAIR[t2 as usize];
                                    q_loop += inner * pf.int21(rt2, rt1, s_j1, seq[p - 1], s_i1) * pf.scale[5];
                                }
                            }
                            if max_u >= 4 {
                                let mm_out = pf.exp_mismatch_1ni[t1 as usize][s_i1 as usize][s_j1 as usize];
                                let s_q1 = seq[q + 1] as usize;
                                for u1 in 3..=(max_u - 1) {
                                    let p = i + 1 + u1;
                                    let t2 = pair_type(seq[p], sb, cfg.no_gu);
                                    if can_close_loop(t2, cfg.no_closing_gu) {
                                        let inner = qb_use[p * stride + q];
                                        if inner > 0.0 {
                                            let rt2 = REV_PAIR[t2 as usize] as usize;
                                            q_loop += inner
                                                * pf.exp_size_ninio_rev[u1 * 32 + (30 - 1)]
                                                * mm_out
                                                * pf.exp_mismatch_1ni[rt2][s_q1][seq[p - 1] as usize];
                                        }
                                    }
                                }
                            }
                        }

                        // 2x2, 2x3, 3x2
                        if max_u >= 4 {
                            let p = i + 3;
                            let q = j - 3;
                            let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
                            if can_close_loop(t2, cfg.no_closing_gu) {
                                let inner = qb_use[p * stride + q];
                                if inner > 0.0 {
                                    q_loop += inner * pf.int22(t1, t2, s_i1, seq[p - 1], seq[q + 1], s_j1) * pf.scale[6];
                                }
                            }
                        }
                        if max_u >= 5 {
                            let mm23_out = pf.exp_mismatch_23i[t1 as usize][s_i1 as usize][s_j1 as usize];
                            let b23 = pf.exp_size_ninio_rev[2 * 32 + (30 - 3)] * mm23_out;
                            // 2x3
                            let (p, q) = (i + 3, j - 4);
                            let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
                            if can_close_loop(t2, cfg.no_closing_gu) {
                                let inner = qb_use[p * stride + q];
                                if inner > 0.0 {
                                    let rt2 = REV_PAIR[t2 as usize] as usize;
                                    q_loop += inner * b23 * pf.exp_mismatch_23i[rt2][seq[q + 1] as usize][seq[p - 1] as usize];
                                }
                            }
                            // 3x2
                            let (p, q) = (i + 4, j - 3);
                            let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
                            if can_close_loop(t2, cfg.no_closing_gu) {
                                let inner = qb_use[p * stride + q];
                                if inner > 0.0 {
                                    let rt2 = REV_PAIR[t2 as usize] as usize;
                                    q_loop += inner * b23 * pf.exp_mismatch_23i[rt2][seq[q + 1] as usize][seq[p - 1] as usize];
                                }
                            }
                        }

                        // Generic internal loops u1 >= 2, u2 >= 2, 6 <= u1+u2 <= 30 (vectorized SIMD dot!)
                        if max_u >= 6 {
                            let u1_max = (max_u - 2).min(28);
                            let mut gen_sum = 0.0f64;
                            for u1 in 2..=u1_max {
                                let p = i + 1 + u1;
                                let u2_min = if u1 == 2 { 4 } else if u1 == 3 { 3 } else { 2 };
                                let u2_max = max_u - u1;
                                if u2_max < u2_min { continue; }
                                let q_lo = j - 1 - u2_max;
                                let count = u2_max - u2_min + 1;
                                let a = &qb_mmi[p * stride + q_lo..p * stride + q_lo + count];
                                let sn_off = u1 * 32 + (30 - u2_max);
                                let b = &pf.exp_size_ninio_rev[sn_off..sn_off + count];
                                gen_sum += dot_f64(a, b);
                            }
                            q_loop += gen_sum * pf.exp_mismatch_i[t1 as usize][s_i1 as usize][s_j1 as usize];
                        }
                    }

                    // 3. Multiloop closure (using unambiguous Qm2[i+1, j-1])
                    if j - i >= 2 * (TURN + 2) + 1 {
                        let q2 = qm2[(i + 1) * stride + (j - 1)];
                        if q2 > 0.0 {
                            let rt = REV_PAIR[t1 as usize];
                            q_loop += q2
                                * pf.exp_ml_close
                                * pf.ml_stem(rt, seq[j - 1], seq[i + 1], dangles_pf)
                                * pf.scale[2];
                        }
                    }
                }

                let q_tot = q_loop + q_stack;
                let q_u = if cfg.no_lp { q_stack } else { q_tot };
                qb[idx] = q_tot;
                qb_use[idx] = q_u;
                if q_u > 0.0 && can_close_loop(t1, cfg.no_closing_gu) && i > 0 && j + 1 < n {
                    let rt = REV_PAIR[t1 as usize] as usize;
                    qb_mmi[idx] = q_u * pf.exp_mismatch_i[rt][seq[j + 1] as usize][seq[i - 1] as usize];
                }
            }

            // Qm1[i, j] = Qm1[i, j-1] * ml_step + Qb_use[i, j] * exp_ml_stem(i, j)
            let mut v_qm1 = if j > i { qm1[idx - 1] * ml_step } else { 0.0 };
            if t1 != 0 && qb_use[idx] > 0.0 {
                let s5 = if i > 0 { seq[i - 1] } else if cfg.circ { seq[n - 1] } else { 0 };
                let s3 = if j + 1 < n { seq[j + 1] } else if cfg.circ { seq[0] } else { 0 };
                v_qm1 += qb_use[idx] * pf.ml_stem(t1, s5, s3, dangles_pf);
            }
            qm1[idx] = v_qm1;
            qm1_t[j * stride + i] = v_qm1;

            // Unambiguous Q1[i, j] = Qm1[i, j] + Q1[i+1, j] * ml_step (exactly 1 stem in [i..=j])
            let v_q1 = v_qm1 + if i + 1 < j { q1[(i + 1) * stride + j] * ml_step } else { 0.0 };
            q1[idx] = v_q1;

            // Unambiguous Qm2[i, j] = sum_{k=i+TURN+1 .. j-TURN-1} Qm[i, k] * Qm1_T[j, k+1] (>= 2 stems)
            let v_qm2 = if j >= i + 2 * (TURN + 1) + 1 {
                let k_start = i + TURN + 1;
                let k_end = j - TURN - 1;
                if k_end > k_start {
                    let len = k_end - k_start;
                    dot_f64(
                        &qm[i * stride + k_start..i * stride + k_start + len],
                        &qm1_t[j * stride + (k_start + 1)..j * stride + (k_start + 1) + len],
                    )
                } else {
                    0.0
                }
            } else {
                0.0
            };
            qm2[idx] = v_qm2;

            // Unambiguous Qm[i, j] = Q1[i, j] + Qm2[i, j] (>= 1 stem)
            let v_qm = v_q1 + v_qm2;
            qm[idx] = v_qm;
            qm_t[j * stride + i] = v_qm;
        }
    }

    // Exterior partition function (linear or circular)
    let mut q_pref = vec![0.0f64; n + 1]; // q_pref[k] = Z of [0..k) (k=0..=n)
    let mut q_suff = vec![0.0f64; n + 1]; // q_suff[i] = Z of [i..n) (i=0..=n)
    q_pref[0] = 1.0;
    q_suff[n] = 1.0;

    let z_total: f64;
    let mut w_out = vec![0.0f64; total]; // outside weight W[i, j] such that P[i, j] = Qb_use[i, j] * W[i, j] / Z

    if !cfg.circ {
        for j in 0..n {
            let mut sum = q_pref[j] * pf.scale[1];
            let s3 = if j + 1 < n { seq[j + 1] } else { 0 };
            for i in 0..j.saturating_sub(TURN) {
                let qv = qb_use[i * stride + j];
                if qv > 0.0 {
                    let t = pair_type(seq[i], seq[j], cfg.no_gu);
                    let s5 = if i > 0 { seq[i - 1] } else { 0 };
                    sum += q_pref[i] * qv * pf.ext_stem(t, s5, s3, dangles_pf);
                }
            }
            q_pref[j + 1] = sum;
        }
        for i in (0..n).rev() {
            let mut sum = q_suff[i + 1] * pf.scale[1];
            let s5 = if i > 0 { seq[i - 1] } else { 0 };
            for j in (i + TURN + 1)..n {
                let qv = qb_use[i * stride + j];
                if qv > 0.0 {
                    let t = pair_type(seq[i], seq[j], cfg.no_gu);
                    let s3 = if j + 1 < n { seq[j + 1] } else { 0 };
                    sum += qv * pf.ext_stem(t, s5, s3, dangles_pf) * q_suff[j + 1];
                }
            }
            q_suff[i] = sum;
        }
        z_total = q_pref[n];

        // Initialize outside W[i, j] from exterior loop
        for i in 0..n {
            let s5 = if i > 0 { seq[i - 1] } else { 0 };
            let qp = q_pref[i];
            for j in (i + TURN + 1)..n {
                if qb_use[i * stride + j] > 0.0 {
                    let t = pair_type(seq[i], seq[j], cfg.no_gu);
                    let s3 = if j + 1 < n { seq[j + 1] } else { 0 };
                    w_out[i * stride + j] = qp * pf.ext_stem(t, s5, s3, dangles_pf) * q_suff[j + 1];
                }
            }
        }
    } else {
        // Circular exterior partition function Z = scale[n] + Z_hp + Z_int + Z_ml
        let mut zc = pf.scale[n];
        // 1) Hairpin exterior
        for i in 0..n {
            for j in (i + TURN + 1)..n {
                let qv = qb_use[i * stride + j];
                if qv <= 0.0 || n - (j - i + 1) < TURN { continue; }
                let t = pair_type(seq[i], seq[j], cfg.no_gu);
                if !can_close_loop(t, cfg.no_closing_gu) { continue; }
                let rt = REV_PAIR[t as usize];
                let e = params.e_hairpin_circ(&seq, i, j, rt, cfg.no_tetra);
                let w = exp_boltz(e, pf.kt_dcal) * pf.scale[n - (j - i + 1)];
                zc += qv * w;
                w_out[i * stride + j] += w;
            }
        }
        // 2) 2-stem circular interior exterior
        let p1_max = MAXLOOP.min(n - 1);
        for p1 in 0..=p1_max {
            for q2_inv in 0..=(MAXLOOP - p1) {
                if q2_inv >= n { break; }
                let q2 = n - 1 - q2_inv;
                if q2 <= p1 + 2 * (TURN + 1) { continue; }
                let u2 = p1 + q2_inv;
                let max_u1 = MAXLOOP - u2;
                for q1 in (p1 + TURN + 1)..q2 {
                    let qv1 = qb_use[p1 * stride + q1];
                    if qv1 <= 0.0 { continue; }
                    let t1 = pair_type(seq[p1], seq[q1], cfg.no_gu);
                    let rt1 = REV_PAIR[t1 as usize];
                    let p2_hi = (q1 + 1 + max_u1).min(q2.saturating_sub(TURN + 1));
                    for p2 in (q1 + 1)..=p2_hi {
                        let qv2 = qb_use[p2 * stride + q2];
                        if qv2 <= 0.0 { continue; }
                        let t2 = pair_type(seq[p2], seq[q2], cfg.no_gu);
                        let u1 = p2 - q1 - 1;
                        if u1 + u2 > 0 && (!can_close_loop(t1, cfg.no_closing_gu) || !can_close_loop(t2, cfg.no_closing_gu)) {
                            continue;
                        }
                        // Note: exp_loop_int_full includes scale[u1+u2+2], remove scale[2] because both stems already scaled their own endpoints!
                        let w_loop = pf.exp_loop_int_full(
                            rt1,
                            t2,
                            u1,
                            u2,
                            seq[(q1 + 1) % n],
                            seq[(p1 + n - 1) % n],
                            seq[(p2 + n - 1) % n],
                            seq[(q2 + 1) % n],
                            params,
                        ) / pf.scale[2];
                        zc += qv1 * qv2 * w_loop;
                        w_out[p1 * stride + q1] += qv2 * w_loop;
                        w_out[p2 * stride + q2] += qv1 * w_loop;
                    }
                }
            }
        }
        // 3) >= 3-stem circular multiloop exterior:
        //    Decompose unambiguously by first stem starting at i (all bases 0..i-1 unpaired),
        //    remaining [i..n-1] split into Qm1[i, k] * Qm2[k+1, n-1]!
        //    Wait: even simpler, Qm2_circ = sum_{k} Q1[0, k] * Qm2[k+1, n-1] -> counts every >=3-stem circular ML EXACTLY ONCE!
        //    Verify: in any >=3-stem configuration, the LEFTMOST stem is in Q1[0, k] (ending right before stem 2 at k+1?
        //    No, Qm1 allows trailing unpaired bases! So split uniquely at the START of stem 2:
        //    left [0..k] has 1 stem ending at k (wait: use Qb_use[i, k] * scale[i]) and right [k+1..n-1] has >=2 stems (Qm2[k+1, n-1])!
        //    Or split uniquely at the START of the LAST stem: left [0..k] has >=2 stems (Qm2[0, k]) and right [k+1..n-1] starts with the last stem (Qm1[k+1, n-1])!
        for k in (2 * (TURN + 1))..(n.saturating_sub(TURN + 1)) {
            zc += pf.exp_ml_close * qm2[0 * stride + k] * qm1[(k + 1) * stride + (n - 1)];
        }
        // Circular exterior multiloop outside contribution for each stem (i, j)
        for i in 0..n {
            for j in (i + TURN + 1)..n {
                if qb_use[i * stride + j] <= 0.0 { continue; }
                let t = pair_type(seq[i], seq[j], cfg.no_gu);
                let s5 = seq[(i + n - 1) % n];
                let s3 = seq[(j + 1) % n];
                let stem_w = pf.exp_ml_close * pf.ml_stem(t, s5, s3, dangles_pf);
                // Other >= 2 stems can be:
                // (a) all in [0..i-1]: Qm2[0, i-1] * scale[n-1-j]
                // (b) all in [j+1..n-1]: scale[i] * Qm2[j+1, n-1]
                // (c) >=1 in [0..i-1] AND >=1 in [j+1..n-1]: Qm[0, i-1] * Qm[j+1, n-1]
                let mut other = 0.0f64;
                if i > 0 {
                    other += qm2[0 * stride + (i - 1)] * pf.scale[n - 1 - j] * pf.exp_ml_base.powi((n - 1 - j) as i32);
                }
                if j + 1 < n {
                    other += pf.scale[i] * pf.exp_ml_base.powi(i as i32) * qm2[(j + 1) * stride + (n - 1)];
                }
                if i > 0 && j + 1 < n {
                    other += qm[0 * stride + (i - 1)] * qm[(j + 1) * stride + (n - 1)];
                }
                w_out[i * stride + j] += stem_w * other;
            }
        }
        z_total = zc;
    }

    // Outside algorithm: propagate W[i, j] from outer pairs (h, l) to inner pairs (i, j)
    // Auxiliary matrices for O(L^3) multiloop outside propagation:
    // w_close[h, l] = W[h, l] * exp_ml_close * ml_stem(rev(t), s[l-1], s[h+1]) * scale[2]
    // r_nonempty_t[j, h] = sum_{l > j} w_close[h, l] * Qm[j+1, l-1]
    // r_any_t[j, h]      = r_nonempty_t[j, h] + sum_{l > j} w_close[h, l] * (ml_step)^(l-1-j)
    let mut r_nonempty_t = vec![0.0f64; total];
    let mut r_any_t = vec![0.0f64; total];
    let mut w_close_row = vec![0.0f64; n];
    // For --noLP: keep separate W_stack[i, j] (outside weight entering via stack ONLY) vs W_all[i, j] (entering via any loop)
    // Wait: if no_lp is false, W_all == W_out and every pair propagates both stack and non-stack!
    // If no_lp is true:
    //   - W_out[h, l] is outside weight for Qb_use[h, l] = Qb_stack[h, l].
    //   - Qb_stack[h, l] ONLY comes from stacking onto Qb[h+1, l-1]!
    //   - So W_out[h, l] pushes to W_inner[h+1, l-1] (which feeds BOTH stack and non-stack loops of (h+1, l-1))!
    //   - And W_inner[h, l] pushes:
    //     * stack -> W_inner[h+1, l-1]
    //     * hairpin (absorbed)
    //     * non-stack internal/bulge/ML -> W_out[p, q] (since internal/ML use Qb_use = Qb_stack!)
    //   - And final P[i, j] = (Qb_use[i, j] * W_out[i, j] + Qb[i, j] * W_inner[i, j] ... wait: careful not to double count!)
    //     Check exact --noLP probability identity:
    //     In a valid noLP structure, pair (i, j) is EITHER:
    //     - the outermost pair of a helix (enclosed by exterior/internal/ML): outside = W_out[i, j], inside = Qb_stack[i, j]
    //     - OR stacked inside (i-1, j+1): outside = W_inner[i, j], inside = Qb[i, j] (which is Qb_stack + Qb_loop)!
    //     And those two cases are MUTUALLY EXCLUSIVE!
    //     SO P[i, j] = (Qb_stack[i, j] * W_out[i, j] + Qb[i, j] * W_inner[i, j]) / Z!!
    //     WHOA!! CHECK THAT IDENTITY!!
    //     - Every helix of length >= 2 has its outermost pair counted by Qb_stack * W_out, and every inner pair counted by Qb * W_inner!
    //     - A lonely pair has Qb_stack = 0 AND W_inner = 0, so P = 0!!
    let mut w_inner = if cfg.no_lp { vec![0.0f64; total] } else { Vec::new() };
    let mut l_empty = vec![0.0f64; n]; // running sum over h < i of ml_step^(i-1-h) * r_nonempty_t[j, h]

    for i in 0..n {
        // First add incoming multiloop outside weights to row i (from all h < i)
        if i > 0 {
            let qm_row_t = &qm_t[(i - 1) * stride..];
            for j in (i + TURN + 1)..n {
                // Update l_empty[j] for h = i - 1:
                // l_empty_new[j] = l_empty_old[j] * ml_step + r_nonempty_t[j, i-1]
                let le = l_empty[j] * ml_step + r_nonempty_t[j * stride + (i - 1)];
                l_empty[j] = le;

                if qb_use[i * stride + j] <= 0.0 {
                    continue;
                }
                let t = pair_type(seq[i], seq[j], cfg.no_gu);
                // sum_{h=0..i-1} Qm[h+1, i-1] * r_any_t[j, h]
                // Qm[h+1, i-1] = qm_t[i-1, h+1]
                let mut ml_w = le;
                if i >= 2 {
                    let len = i - 1;
                    // h runs 0..i-1 => h+1 runs 1..i
                    ml_w += dot_f64(&qm_row_t[1..1 + len], &r_any_t[j * stride..j * stride + len]);
                }
                if ml_w > 0.0 {
                    let s5 = seq[i - 1];
                    let s3 = if j + 1 < n { seq[j + 1] } else if cfg.circ { seq[0] } else { 0 };
                    w_out[i * stride + j] += ml_w * pf.ml_stem(t, s5, s3, dangles_pf);
                }
            }
        }

        // Now propagate from row i = h to inner pairs (p, q) with p > i, q < j
        // Clear w_close_row for this h = i
        for x in w_close_row.iter_mut() {
            *x = 0.0;
        }
        let mut any_ml_close = false;

        for j in ((i + TURN + 1)..n).rev() {
            let idx = i * stride + j;
            let t1 = pair_type(seq[i], seq[j], cfg.no_gu);
            if t1 == 0 {
                continue;
            }
            let w_for_stack = if cfg.no_lp {
                w_out[idx] + w_inner[idx]
            } else {
                w_out[idx]
            };
            let w_for_loops = if cfg.no_lp { w_inner[idx] } else { w_out[idx] };

            // 1. Push stack to (i+1, j-1)
            if w_for_stack > 0.0 && j - i >= TURN + 3 {
                let p = i + 1;
                let q = j - 1;
                let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
                if t2 != 0 && qb[p * stride + q] > 0.0 {
                    let contrib = w_for_stack * pf.exp_stack[t1 as usize][t2 as usize] * pf.scale[2];
                    if cfg.no_lp {
                        w_inner[p * stride + q] += contrib;
                    } else {
                        w_out[p * stride + q] += contrib;
                    }
                }
            }

            if w_for_loops <= 0.0 || !can_close_loop(t1, cfg.no_closing_gu) {
                continue;
            }

            // 2. Push bulge & internal loops to (p, q)
            let max_u = ((j - i).saturating_sub(TURN + 3)).min(MAXLOOP);
            if max_u >= 1 {
                let s_i1 = seq[i + 1];
                let s_j1 = seq[j - 1];
                let mm_i_out = pf.exp_mismatch_i[t1 as usize][s_i1 as usize][s_j1 as usize];

                for u1 in 0..=max_u {
                    let p = i + 1 + u1;
                    let max_u2 = max_u - u1;
                    for u2 in 0..=max_u2 {
                        if u1 == 0 && u2 == 0 {
                            continue;
                        }
                        let q = j - 1 - u2;
                        if qb_use[p * stride + q] <= 0.0 {
                            continue;
                        }
                        let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
                        if !can_close_loop(t2, cfg.no_closing_gu) {
                            continue;
                        }
                        let w_int = if u1 >= 2 && u2 >= 2 && u1 + u2 >= 6 {
                            let rt2 = REV_PAIR[t2 as usize] as usize;
                            pf.exp_size_ninio_rev[u1 * 32 + (30 - u2)]
                                * mm_i_out
                                * pf.exp_mismatch_i[rt2][seq[q + 1] as usize][seq[p - 1] as usize]
                        } else {
                            pf.exp_loop_int_full(
                                t1,
                                t2,
                                u1,
                                u2,
                                s_i1,
                                s_j1,
                                seq[p - 1],
                                seq[q + 1],
                                params,
                            )
                        };
                        w_out[p * stride + q] += w_for_loops * w_int;
                    }
                }
            }

            // 3. Record multiloop closure weight for this (h=i, l=j)
            if j - i >= 2 * (TURN + 2) + 1 {
                let rt = REV_PAIR[t1 as usize];
                let wc = w_for_loops
                    * pf.exp_ml_close
                    * pf.ml_stem(rt, seq[j - 1], seq[i + 1], dangles_pf)
                    * pf.scale[2];
                if wc > 0.0 {
                    w_close_row[j] = wc;
                    any_ml_close = true;
                }
            }
        }

        // Update r_nonempty_t[j, i] and r_any_t[j, i] for all j > i
        if any_ml_close {
            let mut r_emp = 0.0f64;
            for j in ((i + 1)..(n - 1)).rev() {
                // r_emp(j) = r_emp(j+1) * ml_step + w_close_row[j+1]
                r_emp = r_emp * ml_step + w_close_row[j + 1];
                // r_nonempty(j) = sum_{l = j+2 .. n-1} w_close_row[l] * Qm[j+1, l-1]
                // Notice Qm[j+1, l-1] for l = j+2..n-1 is contiguous in qm[(j+1)*stride + (j+1 .. n-1)]!
                let r_ne = if j + 2 < n {
                    let len = n - (j + 2);
                    dot_f64(
                        &w_close_row[j + 2..j + 2 + len],
                        &qm[(j + 1) * stride + (j + 1)..(j + 1) * stride + (j + 1) + len],
                    )
                } else {
                    0.0
                };
                r_nonempty_t[j * stride + i] = r_ne;
                r_any_t[j * stride + i] = r_ne + r_emp;
            }
        }
    }

    // Compute final base pair probabilities P[i, j], marginal left/right/unpaired probs, centroid, diversity
    let inv_z = if z_total > 0.0 { 1.0 / z_total } else { 0.0 };
    let mut bpp = vec![0.0f64; total];
    let mut p_left = vec![0.0f64; n];
    let mut p_right = vec![0.0f64; n];
    let mut centroid_bytes = vec![b'.'; n];
    let mut diversity = 0.0f64;
    let mut centroid_dist = 0.0f64;

    for i in 0..n {
        for j in (i + TURN + 1)..n {
            let idx = i * stride + j;
            let raw = if cfg.no_lp {
                qb_use[idx] * w_out[idx] + qb[idx] * w_inner[idx]
            } else {
                qb[idx] * w_out[idx]
            };
            if raw > 0.0 {
                let p = (raw * inv_z).clamp(0.0, 1.0);
                bpp[idx] = p;
                p_left[i] += p;
                p_right[j] += p;
                diversity += 2.0 * p * (1.0 - p);
                if p > 0.5 {
                    centroid_bytes[i] = b'(';
                    centroid_bytes[j] = b')';
                    centroid_dist += 1.0 - p;
                } else {
                    centroid_dist += p;
                }
            }
        }
    }

    // Build probability summary string (ViennaRNA bppm_symbol rules)
    let mut summary = String::with_capacity(n);
    for i in 0..n {
        let pl = p_left[i];
        let pr = p_right[i];
        let pu = (1.0 - pl - pr).max(0.0);
        let ch = if pu > 0.66 {
            '.'
        } else if pl > 0.66 {
            '('
        } else if pr > 0.66 {
            ')'
        } else if pu > 0.33 {
            ','
        } else if pl > 0.33 {
            '{'
        } else if pr > 0.33 {
            '}'
        } else {
            '|'
        };
        summary.push(ch);
    }

    let ensemble_kcal = if z_total > 0.0 {
        -pf.kt_kcal * (z_total.ln() + (n as f64) * pf.log_pf_scale)
    } else {
        0.0
    };
    let mfe_kcal = (mfe_dcal as f64) / 100.0;
    let mfe_freq = ((ensemble_kcal - mfe_kcal) / pf.kt_kcal).exp().clamp(0.0, 1.0);

    let centroid_struct = String::from_utf8(centroid_bytes).unwrap();
    let centroid_dcal = eval_structure(seq_str, &centroid_struct, params, cfg, false)
        .map(|r| r.energy_dcal)
        .unwrap_or(0);

    let (mea_struct, mea_dcal, mea_score) = if cfg.mea {
        let (ms, score) = compute_mea(n, stride, &bpp, &p_left, &p_right, cfg.mea_gamma);
        let md = eval_structure(seq_str, &ms, params, cfg, false)
            .map(|r| r.energy_dcal)
            .unwrap_or(0);
        (Some(ms), Some(md), Some(score))
    } else {
        (None, None, None)
    };

    PfResult {
        ensemble_kcal,
        prob_summary: summary,
        centroid_struct,
        centroid_dcal,
        centroid_dist,
        mfe_freq,
        diversity,
        mea_struct,
        mea_dcal,
        mea_score,
    }
}

fn compute_mea(
    n: usize,
    stride: usize,
    bpp: &[f64],
    p_left: &[f64],
    p_right: &[f64],
    gamma: f64,
) -> (String, f64) {
    let mut pu = vec![0.0f64; n];
    for i in 0..n {
        pu[i] = (1.0 - p_left[i] - p_right[i]).max(0.0);
    }
    let mut m = vec![0.0f64; n * stride];
    for i in 0..n {
        m[i * stride + i] = pu[i];
    }
    let g2 = 2.0 * gamma;
    for span in 1..n {
        for i in 0..(n - span) {
            let j = i + span;
            let mut best = m[i * stride + (j - 1)] + pu[j];
            if span >= TURN + 1 {
                let p = bpp[i * stride + j];
                if p > 0.0 {
                    let v = g2 * p + m[(i + 1) * stride + (j - 1)];
                    if v > best {
                        best = v;
                    }
                }
                for k in i..(j.saturating_sub(TURN)) {
                    let pk = bpp[k * stride + j];
                    if pk > 0.0 {
                        let left = if k > i { m[i * stride + (k - 1)] } else { 0.0 };
                        let mid = if k + 1 <= j - 1 { m[(k + 1) * stride + (j - 1)] } else { 0.0 };
                        let v = left + g2 * pk + mid;
                        if v > best {
                            best = v;
                        }
                    }
                }
            }
            m[i * stride + j] = best;
        }
    }

    let mut db = vec![b'.'; n];
    fn bt_mea(
        i: usize,
        j: usize,
        stride: usize,
        m: &[f64],
        bpp: &[f64],
        pu: &[f64],
        g2: f64,
        db: &mut [u8],
    ) {
        if i >= j {
            return;
        }
        let target = m[i * stride + j];
        if (m[i * stride + (j - 1)] + pu[j] - target).abs() <= 1e-12 {
            bt_mea(i, j - 1, stride, m, bpp, pu, g2, db);
            return;
        }
        if j - i >= TURN + 1 {
            let p = bpp[i * stride + j];
            if p > 0.0 && (g2 * p + m[(i + 1) * stride + (j - 1)] - target).abs() <= 1e-12 {
                db[i] = b'(';
                db[j] = b')';
                bt_mea(i + 1, j - 1, stride, m, bpp, pu, g2, db);
                return;
            }
            for k in i..(j.saturating_sub(TURN)) {
                let pk = bpp[k * stride + j];
                if pk > 0.0 {
                    let left = if k > i { m[i * stride + (k - 1)] } else { 0.0 };
                    let mid = if k + 1 <= j - 1 { m[(k + 1) * stride + (j - 1)] } else { 0.0 };
                    if (left + g2 * pk + mid - target).abs() <= 1e-12 {
                        db[k] = b'(';
                        db[j] = b')';
                        if k > i {
                            bt_mea(i, k - 1, stride, m, bpp, pu, g2, db);
                        }
                        if k + 1 <= j - 1 {
                            bt_mea(k + 1, j - 1, stride, m, bpp, pu, g2, db);
                        }
                        return;
                    }
                }
            }
        }
        bt_mea(i, j - 1, stride, m, bpp, pu, g2, db);
    }

    bt_mea(0, n - 1, stride, &m, bpp, &pu, g2, &mut db);
    (String::from_utf8(db).unwrap(), m[0 * stride + (n - 1)])
}
