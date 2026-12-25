use crate::eval::eval_structure;
use crate::params::{encode_seq_into, pair_type, EnergyParams, FoldConfig, MAXLOOP, REV_PAIR, TURN};
use crate::simd::{get_ops, SimdOps};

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

/// Precomputed Boltzmann weights reusable across sequences at the same temperature.
struct PfExp {
    kt_dcal: f64,
    kt_kcal: f64,
    scale: Vec<f64>,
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
    exp_size_ninio_base: [f64; 32 * 32],
    exp_size_ninio_rev: [f64; 32 * 32],
    exp_int11: Vec<f64>,
    exp_int21: Vec<f64>,
    exp_int22: Vec<f64>,
    exp_ml_intern: f64,
}

impl PfExp {
    fn new_for_temp(params: &EnergyParams) -> Self {
        let kt_dcal = params.kt_dcal;
        let kt_kcal = params.kt_kcal;

        let mut exp_stack = [[0.0; 7]; 7];
        for (i, row) in exp_stack.iter_mut().enumerate().skip(1) {
            for (j, cell) in row.iter_mut().enumerate().skip(1) {
                *cell = exp_boltz(params.stack[i][j], kt_dcal);
            }
        }
        let mut exp_bulge = [0.0; 31];
        for (i, cell) in exp_bulge.iter_mut().enumerate() {
            *cell = exp_boltz(params.bulge[i], kt_dcal);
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
        let mut exp_size_ninio_base = [0.0f64; 32 * 32];
        for u1 in 1..=30usize {
            for u2 in 1..=(30 - u1) {
                let dcal = params.size_ninio_rev[u1 * 32 + (30 - u2)];
                exp_size_ninio_base[u1 * 32 + (30 - u2)] = exp_boltz(dcal, kt_dcal);
            }
        }
        let exp_int11: Vec<f64> = params.int11.iter().map(|&e| exp_boltz(e, kt_dcal)).collect();
        let exp_int21: Vec<f64> = params.int21.iter().map(|&e| exp_boltz(e, kt_dcal)).collect();
        let exp_int22: Vec<f64> = params.int22.iter().map(|&e| exp_boltz(e, kt_dcal)).collect();

        Self {
            kt_dcal,
            kt_kcal,
            scale: Vec::new(),
            log_pf_scale: 0.0,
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
            exp_size_ninio_base,
            exp_size_ninio_rev: [0.0f64; 32 * 32],
            exp_int11,
            exp_int21,
            exp_int22,
            exp_ml_intern: exp_boltz(params.ml_intern, kt_dcal),
        }
    }

    fn set_scale(&mut self, n: usize, mfe_dcal: i32) {
        let mfe_kcal = (mfe_dcal as f64) / 100.0;
        let pf_scale = if n > 0 {
            (-1.07 * mfe_kcal.min(0.0) / ((n as f64) * self.kt_kcal))
                .exp()
                .max(1.0)
        } else {
            1.0
        };
        self.log_pf_scale = pf_scale.ln();
        let need = (n + 2).max(34);
        if self.scale.len() < need {
            self.scale.resize(need, 1.0);
        }
        self.scale[0] = 1.0;
        let inv = 1.0 / pf_scale;
        for k in 1..need {
            self.scale[k] = self.scale[k - 1] * inv;
        }
        for u1 in 1..=30usize {
            let row = u1 * 32;
            for u2 in 1..=(30 - u1) {
                let idx = row + (30 - u2);
                self.exp_size_ninio_rev[idx] = self.exp_size_ninio_base[idx] * self.scale[u1 + u2 + 2];
            }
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
        if t1 == 0 || t2 == 0 || x == 0 || y == 0 {
            return 0.0;
        }
        let idx = ((((t1 as usize - 1) * 6 + (t2 as usize - 1)) * 4 + (x as usize - 1)) * 4)
            + (y as usize - 1);
        self.exp_int11[idx]
    }
    #[inline(always)]
    fn int21(&self, t1: u8, t2: u8, x: u8, y: u8, z: u8) -> f64 {
        if t1 == 0 || t2 == 0 || x == 0 || y == 0 || z == 0 {
            return 0.0;
        }
        let idx = (((((t1 as usize - 1) * 6 + (t2 as usize - 1)) * 4 + (x as usize - 1)) * 4
            + (y as usize - 1))
            * 4)
            + (z as usize - 1);
        self.exp_int21[idx]
    }
    #[inline(always)]
    fn int22(&self, t1: u8, t2: u8, x1: u8, x2: u8, y2: u8, y1: u8) -> f64 {
        if t1 == 0 || t2 == 0 || x1 == 0 || x2 == 0 || y2 == 0 || y1 == 0 {
            return 0.0;
        }
        let idx = ((((((t1 as usize - 1) * 6 + (t2 as usize - 1)) * 4 + (x1 as usize - 1)) * 4
            + (x2 as usize - 1))
            * 4
            + (y2 as usize - 1))
            * 4)
            + (y1 as usize - 1);
        self.exp_int22[idx]
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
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
            if t1 > 2 {
                w *= self.exp_term_au;
            }
            if t2 > 2 {
                w *= self.exp_term_au;
            }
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
            let diff = u1.abs_diff(u2) as i32;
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

/// Reusable McCaskill PF scratch workspace (avoids per-sequence allocations and .exp() table rebuilds).
#[derive(Default)]
pub struct PfWorkspace {
    exp: Option<(f64, PfExp)>,
    seq: Vec<u8>,
    qb: Vec<f64>,
    qb_use: Vec<f64>,
    qb_mmi: Vec<f64>,
    qm: Vec<f64>,
    qm_t: Vec<f64>,
    qm1: Vec<f64>,
    qm1_t: Vec<f64>,
    q1: Vec<f64>,
    qm2: Vec<f64>,
    q_pref: Vec<f64>,
    q_suff: Vec<f64>,
    w_out: Vec<f64>,
    r_nonempty_t: Vec<f64>,
    r_any_t: Vec<f64>,
    w_close_row: Vec<f64>,
    w_inner: Vec<f64>,
    l_empty: Vec<f64>,
    bpp: Vec<f64>,
    p_left: Vec<f64>,
    p_right: Vec<f64>,
    pu: Vec<f64>,
    mea_m: Vec<f64>,
}

impl PfWorkspace {
    pub fn new() -> Self {
        Self::default()
    }
}

#[inline(always)]
fn zero_resize(v: &mut Vec<f64>, len: usize) {
    if v.len() < len {
        v.resize(len, 0.0);
    }
    v[..len].fill(0.0);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compute_pf_cell_inside(
    i: usize,
    j: usize,
    n: usize,
    stride: usize,
    seq: &[u8],
    params: &EnergyParams,
    cfg: &FoldConfig,
    pf: &PfExp,
    dangles_pf: i32,
    ml_step: f64,
    qb: &mut [f64],
    qb_use: &mut [f64],
    qb_mmi: &mut [f64],
    qm1: &mut [f64],
    qm1_t: &mut [f64],
    q1: &mut [f64],
    qm2: &[f64],
    ops: &SimdOps,
) {
    let idx = i * stride + j;
    let t1 = if cfg.max_bp_span < 0 || (j - i + 1) as i32 <= cfg.max_bp_span {
        pair_type(seq[i], seq[j], cfg.no_gu)
    } else {
        0
    };

    if t1 != 0 {
        let mut q_stack = 0.0f64;
        if j - i >= TURN + 3 {
            let p = i + 1;
            let q = j - 1;
            let inner = qb[p * stride + q];
            if inner > 0.0 {
                let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
                if t2 != 0 {
                    q_stack = inner * pf.exp_stack[t1 as usize][t2 as usize] * pf.scale[2];
                }
            }
        }

        let mut q_loop = 0.0f64;
        if can_close_loop(t1, cfg.no_closing_gu) {
            let hp_e = params.e_hairpin(seq, i, j, t1, cfg.no_tetra);
            q_loop += exp_boltz(hp_e, pf.kt_dcal) * pf.scale[j - i + 1];

            let max_u = ((j - i).saturating_sub(TURN + 3)).min(MAXLOOP);
            if max_u >= 1 {
                let qu_read: &[f64] = if cfg.no_lp { qb_use } else { qb };
                let s_i1 = seq[i + 1];
                let s_j1 = seq[j - 1];
                let rt1 = REV_PAIR[t1 as usize];
                let t1_au = if t1 > 2 { pf.exp_term_au } else { 1.0 };
                let no_gu = cfg.no_gu;
                let no_closing_gu = cfg.no_closing_gu;

                // Left bulges (u2 = 0)
                {
                    let q_b = j - 1;
                    let sb = seq[q_b];
                    let mut p = i + 2;
                    let mut bidx = p * stride + q_b;
                    for u1 in 1..=max_u {
                        let inner = qu_read[bidx];
                        if inner > 0.0 {
                            let t2 = pair_type(seq[p], sb, no_gu);
                            if can_close_loop(t2, no_closing_gu) {
                                let w = if u1 == 1 {
                                    pf.exp_bulge[1]
                                        * pf.exp_stack[t1 as usize][t2 as usize]
                                        * pf.scale[3]
                                } else {
                                    let mut ww = pf.exp_bulge[u1] * pf.scale[u1 + 2] * t1_au;
                                    if t2 > 2 {
                                        ww *= pf.exp_term_au;
                                    }
                                    ww
                                };
                                q_loop += inner * w;
                            }
                        }
                        p += 1;
                        bidx += stride;
                    }
                }

                // Right bulges (u1 = 0)
                {
                    let p_b = i + 1;
                    let sa = seq[p_b];
                    let row_p = &qu_read[p_b * stride..];
                    let mut q = j - 2;
                    for u2 in 1..=max_u {
                        let inner = row_p[q];
                        if inner > 0.0 {
                            let t2 = pair_type(sa, seq[q], no_gu);
                            if can_close_loop(t2, no_closing_gu) {
                                let w = if u2 == 1 {
                                    pf.exp_bulge[1]
                                        * pf.exp_stack[t1 as usize][t2 as usize]
                                        * pf.scale[3]
                                } else {
                                    let mut ww = pf.exp_bulge[u2] * pf.scale[u2 + 2] * t1_au;
                                    if t2 > 2 {
                                        ww *= pf.exp_term_au;
                                    }
                                    ww
                                };
                                q_loop += inner * w;
                            }
                        }
                        q = q.wrapping_sub(1);
                    }
                }

                // u1 == 1
                if max_u >= 2 {
                    let p = i + 2;
                    let sa = seq[p];
                    let row_p = &qu_read[p * stride..];
                    // 1x1
                    let q = j - 2;
                    let inner = row_p[q];
                    if inner > 0.0 {
                        let t2 = pair_type(sa, seq[q], no_gu);
                        if can_close_loop(t2, no_closing_gu) {
                            q_loop += inner * pf.int11(t1, t2, s_i1, s_j1) * pf.scale[4];
                        }
                    }
                    // 1x2
                    if max_u >= 3 {
                        let q = j - 3;
                        let inner = row_p[q];
                        if inner > 0.0 {
                            let t2 = pair_type(sa, seq[q], no_gu);
                            if can_close_loop(t2, no_closing_gu) {
                                q_loop += inner
                                    * pf.int21(t1, t2, s_i1, s_j1, seq[q + 1])
                                    * pf.scale[5];
                            }
                        }
                    }
                    // 1x(u2 >= 3)
                    if max_u >= 4 {
                        let mm_out = pf.exp_mismatch_1ni[t1 as usize][s_i1 as usize][s_j1 as usize];
                        let s_p1 = s_i1 as usize;
                        let mut q = j - 4;
                        for u2 in 3..=(max_u - 1) {
                            let inner = row_p[q];
                            if inner > 0.0 {
                                let t2 = pair_type(sa, seq[q], no_gu);
                                if can_close_loop(t2, no_closing_gu) {
                                    let rt2 = REV_PAIR[t2 as usize] as usize;
                                    q_loop += inner
                                        * pf.exp_size_ninio_rev[32 + (30 - u2)]
                                        * mm_out
                                        * pf.exp_mismatch_1ni[rt2][seq[q + 1] as usize][s_p1];
                                }
                            }
                            q = q.wrapping_sub(1);
                        }
                    }
                }

                // u2 == 1 (2x1 and >=3 x 1)
                if max_u >= 3 {
                    let q = j - 2;
                    let sb = seq[q];
                    let p = i + 3;
                    let inner = qu_read[p * stride + q];
                    if inner > 0.0 {
                        let t2 = pair_type(seq[p], sb, no_gu);
                        if can_close_loop(t2, no_closing_gu) {
                            let rt2 = REV_PAIR[t2 as usize];
                            q_loop += inner
                                * pf.int21(rt2, rt1, s_j1, seq[p - 1], s_i1)
                                * pf.scale[5];
                        }
                    }
                    if max_u >= 4 {
                        let mm_out = pf.exp_mismatch_1ni[t1 as usize][s_i1 as usize][s_j1 as usize];
                        let s_q1 = s_j1 as usize;
                        let mut p = i + 4;
                        let mut bidx = p * stride + q;
                        for u1 in 3..=(max_u - 1) {
                            let inner = qu_read[bidx];
                            if inner > 0.0 {
                                let t2 = pair_type(seq[p], sb, no_gu);
                                if can_close_loop(t2, no_closing_gu) {
                                    let rt2 = REV_PAIR[t2 as usize] as usize;
                                    q_loop += inner
                                        * pf.exp_size_ninio_rev[u1 * 32 + 29]
                                        * mm_out
                                        * pf.exp_mismatch_1ni[rt2][s_q1][seq[p - 1] as usize];
                                }
                            }
                            p += 1;
                            bidx += stride;
                        }
                    }
                }

                // 2x2, 2x3, 3x2
                if max_u >= 4 {
                    let p = i + 3;
                    let q = j - 3;
                    let inner = qu_read[p * stride + q];
                    if inner > 0.0 {
                        let t2 = pair_type(seq[p], seq[q], no_gu);
                        if can_close_loop(t2, no_closing_gu) {
                            q_loop += inner
                                * pf.int22(t1, t2, s_i1, seq[p - 1], seq[q + 1], s_j1)
                                * pf.scale[6];
                        }
                    }
                }
                if max_u >= 5 {
                    let mm23_out = pf.exp_mismatch_23i[t1 as usize][s_i1 as usize][s_j1 as usize];
                    let b23 = pf.exp_size_ninio_rev[2 * 32 + 27] * mm23_out;
                    let (p, q) = (i + 3, j - 4);
                    let inner = qu_read[p * stride + q];
                    if inner > 0.0 {
                        let t2 = pair_type(seq[p], seq[q], no_gu);
                        if can_close_loop(t2, no_closing_gu) {
                            let rt2 = REV_PAIR[t2 as usize] as usize;
                            q_loop += inner
                                * b23
                                * pf.exp_mismatch_23i[rt2][seq[q + 1] as usize][seq[p - 1] as usize];
                        }
                    }
                    let (p, q) = (i + 4, j - 3);
                    let inner = qu_read[p * stride + q];
                    if inner > 0.0 {
                        let t2 = pair_type(seq[p], seq[q], no_gu);
                        if can_close_loop(t2, no_closing_gu) {
                            let rt2 = REV_PAIR[t2 as usize] as usize;
                            q_loop += inner
                                * b23
                                * pf.exp_mismatch_23i[rt2][seq[q + 1] as usize][seq[p - 1] as usize];
                        }
                    }
                }

                // Generic internal loops u1 >= 2, u2 >= 2, 6 <= u1+u2 <= 30 (fused SIMD)
                if max_u >= 6 {
                    let gen_sum = unsafe {
                        (ops.int_generic_dot_f64)(
                            qb_mmi.as_ptr(),
                            stride as i32,
                            pf.exp_size_ninio_rev.as_ptr(),
                            i as i32,
                            j as i32,
                            max_u as i32,
                        )
                    };
                    q_loop += gen_sum * pf.exp_mismatch_i[t1 as usize][s_i1 as usize][s_j1 as usize];
                }
            }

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
        let q_u = if cfg.no_lp {
            qb_use[idx] = q_stack;
            q_stack
        } else {
            q_tot
        };
        qb[idx] = q_tot;
        if q_u > 0.0 && can_close_loop(t1, cfg.no_closing_gu) && i > 0 && j + 1 < n {
            let rt = REV_PAIR[t1 as usize] as usize;
            qb_mmi[idx] = q_u * pf.exp_mismatch_i[rt][seq[j + 1] as usize][seq[i - 1] as usize];
        }
    }

    let mut v_qm1 = if j > i { qm1[idx - 1] * ml_step } else { 0.0 };
    if t1 != 0 {
        let q_u = if cfg.no_lp { qb_use[idx] } else { qb[idx] };
        if q_u > 0.0 {
            let s5 = if i > 0 {
                seq[i - 1]
            } else if cfg.circ {
                seq[n - 1]
            } else {
                0
            };
            let s3 = if j + 1 < n {
                seq[j + 1]
            } else if cfg.circ {
                seq[0]
            } else {
                0
            };
            v_qm1 += q_u * pf.ml_stem(t1, s5, s3, dangles_pf);
        }
    }
    qm1[idx] = v_qm1;
    qm1_t[j * stride + i] = v_qm1;

    let v_q1 = v_qm1
        + if i + 1 < j {
            q1[(i + 1) * stride + j] * ml_step
        } else {
            0.0
        };
    q1[idx] = v_q1;
}

/// Compute McCaskill partition function using a reusable `PfWorkspace`.
pub fn compute_pf_with_ws(
    seq_str: &str,
    mfe_dcal: i32,
    params: &EnergyParams,
    cfg: &FoldConfig,
    ws: &mut PfWorkspace,
) -> PfResult {
    encode_seq_into(seq_str.as_bytes(), &mut ws.seq);
    let n = ws.seq.len();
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

    let needs_rebuild = match ws.exp {
        Some((t, _)) => t != params.temp_c,
        None => true,
    };
    if needs_rebuild {
        ws.exp = Some((params.temp_c, PfExp::new_for_temp(params)));
    }
    let pf = &mut ws.exp.as_mut().unwrap().1;
    pf.set_scale(n, mfe_dcal);

    let stride = n.div_ceil(8) * 8;
    let total = n * stride;
    let dangles_pf = if cfg.dangles == 0 { 0 } else { 2 };
    let ops = get_ops();

    zero_resize(&mut ws.qb, total);
    if cfg.no_lp {
        zero_resize(&mut ws.qb_use, total);
    }
    zero_resize(&mut ws.qb_mmi, total);
    zero_resize(&mut ws.qm, total);
    zero_resize(&mut ws.qm_t, total);
    zero_resize(&mut ws.qm1, total);
    zero_resize(&mut ws.qm1_t, total);
    zero_resize(&mut ws.q1, total);
    zero_resize(&mut ws.qm2, total);
    zero_resize(&mut ws.q_pref, n + 1);
    zero_resize(&mut ws.q_suff, n + 1);
    zero_resize(&mut ws.w_out, total);
    zero_resize(&mut ws.r_nonempty_t, total);
    zero_resize(&mut ws.r_any_t, total);
    zero_resize(&mut ws.w_close_row, n);
    if cfg.no_lp {
        zero_resize(&mut ws.w_inner, total);
    }
    zero_resize(&mut ws.l_empty, n);
    zero_resize(&mut ws.bpp, total);
    zero_resize(&mut ws.p_left, n);
    zero_resize(&mut ws.p_right, n);

    let seq = &ws.seq;
    let qb = &mut ws.qb[..total];
    let qb_use: &mut [f64] = if cfg.no_lp {
        &mut ws.qb_use[..total]
    } else {
        &mut []
    };
    let qb_mmi = &mut ws.qb_mmi[..total];
    let qm = &mut ws.qm[..total];
    let qm_t = &mut ws.qm_t[..total];
    let qm1 = &mut ws.qm1[..total];
    let qm1_t = &mut ws.qm1_t[..total];
    let q1 = &mut ws.q1[..total];
    let qm2 = &mut ws.qm2[..total];

    let ml_step = pf.exp_ml_base * pf.scale[1];

    // Inside algorithm with 4-column batched qm2 via dot4_f64
    for i in (0..(n - TURN - 1)).rev() {
        let row_i = i * stride;
        let k_start = i + TURN + 1;
        let mut j = k_start;
        while j + 4 <= n {
            for jj in j..j + 4 {
                compute_pf_cell_inside(
                    i, jj, n, stride, seq, params, cfg, pf, dangles_pf, ml_step, qb, qb_use,
                    qb_mmi, qm1, qm1_t, q1, qm2, ops,
                );
            }
            let k_end0 = j.saturating_sub(TURN + 1);
            if k_end0 > k_start {
                let common_len = k_end0 - k_start;
                let mut v_qm2 = [0.0f64; 4];
                unsafe {
                    (ops.dot4_f64)(
                        qm.as_ptr().add(row_i + k_start),
                        qm1_t.as_ptr().add(j * stride + k_start + 1),
                        qm1_t.as_ptr().add((j + 1) * stride + k_start + 1),
                        qm1_t.as_ptr().add((j + 2) * stride + k_start + 1),
                        qm1_t.as_ptr().add((j + 3) * stride + k_start + 1),
                        common_len as i32,
                        v_qm2.as_mut_ptr(),
                    );
                }
                for (off, vq) in v_qm2.iter_mut().enumerate() {
                    let jj = j + off;
                    let k_end = jj - TURN - 1;
                    let bj = jj * stride;
                    let mut extra = 0.0f64;
                    for k in k_end0..k_end {
                        extra += qm[row_i + k] * qm1_t[bj + k + 1];
                    }
                    *vq += extra;
                    let idx = row_i + jj;
                    qm2[idx] = *vq;
                    let v_qm = q1[idx] + *vq;
                    qm[idx] = v_qm;
                    qm_t[bj + i] = v_qm;
                }
            } else {
                for jj in j..j + 4 {
                    let k_end = jj.saturating_sub(TURN + 1);
                    let v_qm2 = if k_end > k_start {
                        let len = k_end - k_start;
                        unsafe {
                            (ops.dot_f64)(
                                qm.as_ptr().add(row_i + k_start),
                                qm1_t.as_ptr().add(jj * stride + k_start + 1),
                                len as i32,
                            )
                        }
                    } else {
                        0.0
                    };
                    let idx = row_i + jj;
                    qm2[idx] = v_qm2;
                    let v_qm = q1[idx] + v_qm2;
                    qm[idx] = v_qm;
                    qm_t[jj * stride + i] = v_qm;
                }
            }
            j += 4;
        }
        while j < n {
            compute_pf_cell_inside(
                i, j, n, stride, seq, params, cfg, pf, dangles_pf, ml_step, qb, qb_use, qb_mmi,
                qm1, qm1_t, q1, qm2, ops,
            );
            let v_qm2 = if j > i + 2 * (TURN + 1) {
                let k_end = j - TURN - 1;
                if k_end > k_start {
                    let len = k_end - k_start;
                    unsafe {
                        (ops.dot_f64)(
                            qm.as_ptr().add(row_i + k_start),
                            qm1_t.as_ptr().add(j * stride + k_start + 1),
                            len as i32,
                        )
                    }
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let idx = row_i + j;
            qm2[idx] = v_qm2;
            let v_qm = q1[idx] + v_qm2;
            qm[idx] = v_qm;
            qm_t[j * stride + i] = v_qm;
            j += 1;
        }
    }

    let qu_view: &[f64] = if cfg.no_lp { qb_use } else { qb };

    let q_pref = &mut ws.q_pref[..n + 1];
    let q_suff = &mut ws.q_suff[..n + 1];
    q_pref[0] = 1.0;
    q_suff[n] = 1.0;
    let w_out = &mut ws.w_out[..total];
    let z_total: f64;

    if !cfg.circ {
        for j in 0..n {
            let mut sum = q_pref[j] * pf.scale[1];
            let s3 = if j + 1 < n { seq[j + 1] } else { 0 };
            let mut idx = j;
            for i in 0..j.saturating_sub(TURN) {
                let qv = qu_view[idx];
                if qv > 0.0 {
                    let t = pair_type(seq[i], seq[j], cfg.no_gu);
                    let s5 = if i > 0 { seq[i - 1] } else { 0 };
                    sum += q_pref[i] * qv * pf.ext_stem(t, s5, s3, dangles_pf);
                }
                idx += stride;
            }
            q_pref[j + 1] = sum;
        }
        for i in (0..n).rev() {
            let mut sum = q_suff[i + 1] * pf.scale[1];
            let s5 = if i > 0 { seq[i - 1] } else { 0 };
            let row_i = &qu_view[i * stride..];
            for j in (i + TURN + 1)..n {
                let qv = row_i[j];
                if qv > 0.0 {
                    let t = pair_type(seq[i], seq[j], cfg.no_gu);
                    let s3 = if j + 1 < n { seq[j + 1] } else { 0 };
                    sum += qv * pf.ext_stem(t, s5, s3, dangles_pf) * q_suff[j + 1];
                }
            }
            q_suff[i] = sum;
        }
        z_total = q_pref[n];

        for i in 0..n {
            let s5 = if i > 0 { seq[i - 1] } else { 0 };
            let qp = q_pref[i];
            let row_i = i * stride;
            for j in (i + TURN + 1)..n {
                if qu_view[row_i + j] > 0.0 {
                    let t = pair_type(seq[i], seq[j], cfg.no_gu);
                    let s3 = if j + 1 < n { seq[j + 1] } else { 0 };
                    w_out[row_i + j] = qp * pf.ext_stem(t, s5, s3, dangles_pf) * q_suff[j + 1];
                }
            }
        }
    } else {
        let mut zc = pf.scale[n];
        for i in 0..n {
            for j in (i + TURN + 1)..n {
                let qv = qu_view[i * stride + j];
                if qv <= 0.0 || n - (j - i + 1) < TURN {
                    continue;
                }
                let t = pair_type(seq[i], seq[j], cfg.no_gu);
                if !can_close_loop(t, cfg.no_closing_gu) {
                    continue;
                }
                let rt = REV_PAIR[t as usize];
                let e = params.e_hairpin_circ(seq, i, j, rt, cfg.no_tetra);
                let w = exp_boltz(e, pf.kt_dcal) * pf.scale[n - (j - i + 1)];
                zc += qv * w;
                w_out[i * stride + j] += w;
            }
        }
        let p1_max = MAXLOOP.min(n - 1);
        for p1 in 0..=p1_max {
            for q2_inv in 0..=(MAXLOOP - p1) {
                if q2_inv >= n {
                    break;
                }
                let q2 = n - 1 - q2_inv;
                if q2 <= p1 + 2 * (TURN + 1) {
                    continue;
                }
                let u2 = p1 + q2_inv;
                let max_u1 = MAXLOOP - u2;
                for q1 in (p1 + TURN + 1)..q2 {
                    let qv1 = qu_view[p1 * stride + q1];
                    if qv1 <= 0.0 {
                        continue;
                    }
                    let t1 = pair_type(seq[p1], seq[q1], cfg.no_gu);
                    let rt1 = REV_PAIR[t1 as usize];
                    let p2_hi = (q1 + 1 + max_u1).min(q2.saturating_sub(TURN + 1));
                    for p2 in (q1 + 1)..=p2_hi {
                        let qv2 = qu_view[p2 * stride + q2];
                        if qv2 <= 0.0 {
                            continue;
                        }
                        let t2 = pair_type(seq[p2], seq[q2], cfg.no_gu);
                        let u1 = p2 - q1 - 1;
                        if u1 + u2 > 0
                            && (!can_close_loop(t1, cfg.no_closing_gu)
                                || !can_close_loop(t2, cfg.no_closing_gu))
                        {
                            continue;
                        }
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
        for k in (2 * (TURN + 1))..(n.saturating_sub(TURN + 1)) {
            zc += pf.exp_ml_close * qm2[k] * qm1[(k + 1) * stride + (n - 1)];
        }
        for i in 0..n {
            for j in (i + TURN + 1)..n {
                if qu_view[i * stride + j] <= 0.0 {
                    continue;
                }
                let t = pair_type(seq[i], seq[j], cfg.no_gu);
                let s5 = seq[(i + n - 1) % n];
                let s3 = seq[(j + 1) % n];
                let stem_w = pf.exp_ml_close * pf.ml_stem(t, s5, s3, dangles_pf);
                let mut other = 0.0f64;
                if i > 0 {
                    other += qm2[i - 1]
                        * pf.scale[n - 1 - j]
                        * pf.exp_ml_base.powi((n - 1 - j) as i32);
                }
                if j + 1 < n {
                    other += pf.scale[i]
                        * pf.exp_ml_base.powi(i as i32)
                        * qm2[(j + 1) * stride + (n - 1)];
                }
                if i > 0 && j + 1 < n {
                    other += qm[i - 1] * qm[(j + 1) * stride + (n - 1)];
                }
                w_out[i * stride + j] += stem_w * other;
            }
        }
        z_total = zc;
    }

    let r_nonempty_t = &mut ws.r_nonempty_t[..total];
    let r_any_t = &mut ws.r_any_t[..total];
    let w_close_row = &mut ws.w_close_row[..n];
    let w_inner: &mut [f64] = if cfg.no_lp {
        &mut ws.w_inner[..total]
    } else {
        &mut []
    };
    let l_empty = &mut ws.l_empty[..n];

    // Outside algorithm
    for i in 0..n {
        if i > 0 {
            let qm_row_ptr = unsafe { qm_t.as_ptr().add((i - 1) * stride + 1) };
            let row_i = i * stride;
            for j in (i + TURN + 1)..n {
                let le = l_empty[j] * ml_step + r_nonempty_t[j * stride + (i - 1)];
                l_empty[j] = le;

                if qu_view[row_i + j] <= 0.0 {
                    continue;
                }
                let t = pair_type(seq[i], seq[j], cfg.no_gu);
                let mut ml_w = le;
                if i >= 2 {
                    let len = i - 1;
                    ml_w += unsafe {
                        (ops.dot_f64)(
                            qm_row_ptr,
                            r_any_t.as_ptr().add(j * stride),
                            len as i32,
                        )
                    };
                }
                if ml_w > 0.0 {
                    let s5 = seq[i - 1];
                    let s3 = if j + 1 < n {
                        seq[j + 1]
                    } else if cfg.circ {
                        seq[0]
                    } else {
                        0
                    };
                    w_out[row_i + j] += ml_w * pf.ml_stem(t, s5, s3, dangles_pf);
                }
            }
        }

        w_close_row.fill(0.0);
        let mut any_ml_close = false;
        let row_i = i * stride;

        for j in ((i + TURN + 1)..n).rev() {
            let idx = row_i + j;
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

            if w_for_stack > 0.0 && j - i >= TURN + 3 {
                let p = i + 1;
                let q = j - 1;
                if qb[p * stride + q] > 0.0 {
                    let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
                    if t2 != 0 {
                        let contrib =
                            w_for_stack * pf.exp_stack[t1 as usize][t2 as usize] * pf.scale[2];
                        if cfg.no_lp {
                            w_inner[p * stride + q] += contrib;
                        } else {
                            w_out[p * stride + q] += contrib;
                        }
                    }
                }
            }

            if w_for_loops <= 0.0 || !can_close_loop(t1, cfg.no_closing_gu) {
                continue;
            }

            let max_u = ((j - i).saturating_sub(TURN + 3)).min(MAXLOOP);
            if max_u >= 1 {
                let s_i1 = seq[i + 1];
                let s_j1 = seq[j - 1];
                let mm_i_out = pf.exp_mismatch_i[t1 as usize][s_i1 as usize][s_j1 as usize];
                let no_gu = cfg.no_gu;
                let no_closing_gu = cfg.no_closing_gu;
                let mut p_row = (i + 1) * stride;

                for u1 in 0..=max_u {
                    let p = i + 1 + u1;
                    let max_u2 = max_u - u1;
                    let sp = seq[p];
                    let s_p1 = seq[p - 1];
                    let mut q = j - 1;
                    for u2 in 0..=max_u2 {
                        if u1 != 0 || u2 != 0 {
                            let pq_idx = p_row + q;
                            if qu_view[pq_idx] > 0.0 {
                                let t2 = pair_type(sp, seq[q], no_gu);
                                if can_close_loop(t2, no_closing_gu) {
                                    let w_int = if u1 >= 2 && u2 >= 2 && u1 + u2 >= 6 {
                                        let rt2 = REV_PAIR[t2 as usize] as usize;
                                        pf.exp_size_ninio_rev[u1 * 32 + (30 - u2)]
                                            * mm_i_out
                                            * pf.exp_mismatch_i[rt2][seq[q + 1] as usize]
                                                [s_p1 as usize]
                                    } else {
                                        pf.exp_loop_int_full(
                                            t1,
                                            t2,
                                            u1,
                                            u2,
                                            s_i1,
                                            s_j1,
                                            s_p1,
                                            seq[q + 1],
                                            params,
                                        )
                                    };
                                    w_out[pq_idx] += w_for_loops * w_int;
                                }
                            }
                        }
                        q = q.wrapping_sub(1);
                    }
                    p_row += stride;
                }
            }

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

        if any_ml_close {
            let mut r_emp = 0.0f64;
            for j in ((i + 1)..(n - 1)).rev() {
                r_emp = r_emp * ml_step + w_close_row[j + 1];
                let r_ne = if j + 2 < n {
                    let len = n - (j + 2);
                    unsafe {
                        (ops.dot_f64)(
                            w_close_row.as_ptr().add(j + 2),
                            qm.as_ptr().add((j + 1) * stride + j + 1),
                            len as i32,
                        )
                    }
                } else {
                    0.0
                };
                r_nonempty_t[j * stride + i] = r_ne;
                r_any_t[j * stride + i] = r_ne + r_emp;
            }
        }
    }

    let inv_z = if z_total > 0.0 { 1.0 / z_total } else { 0.0 };
    let bpp = &mut ws.bpp[..total];
    let p_left = &mut ws.p_left[..n];
    let p_right = &mut ws.p_right[..n];
    let mut centroid_bytes = vec![b'.'; n];
    let mut diversity = 0.0f64;
    let mut centroid_dist = 0.0f64;

    for i in 0..n {
        let row_i = i * stride;
        for j in (i + TURN + 1)..n {
            let idx = row_i + j;
            let raw = if cfg.no_lp {
                qu_view[idx] * w_out[idx] + qb[idx] * w_inner[idx]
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
    let mfe_freq = ((ensemble_kcal - mfe_kcal) / pf.kt_kcal)
        .exp()
        .clamp(0.0, 1.0);

    let centroid_struct = String::from_utf8(centroid_bytes).unwrap();
    let centroid_dcal = eval_structure(seq_str, &centroid_struct, params, cfg, false)
        .map(|r| r.energy_dcal)
        .unwrap_or(0);

    let (mea_struct, mea_dcal, mea_score) = if cfg.mea {
        let (ms, score) = compute_mea(
            n,
            stride,
            bpp,
            p_left,
            p_right,
            cfg.mea_gamma,
            &mut ws.pu,
            &mut ws.mea_m,
        );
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

/// Compute McCaskill partition function, base-pair probabilities, centroid, diversity, and optional MEA.
pub fn compute_pf(
    seq_str: &str,
    mfe_dcal: i32,
    params: &EnergyParams,
    cfg: &FoldConfig,
) -> PfResult {
    let mut ws = PfWorkspace::new();
    compute_pf_with_ws(seq_str, mfe_dcal, params, cfg, &mut ws)
}

#[allow(clippy::too_many_arguments)]
fn compute_mea(
    n: usize,
    stride: usize,
    bpp: &[f64],
    p_left: &[f64],
    p_right: &[f64],
    gamma: f64,
    pu_buf: &mut Vec<f64>,
    m_buf: &mut Vec<f64>,
) -> (String, f64) {
    zero_resize(pu_buf, n);
    zero_resize(m_buf, n * stride);
    let pu = &mut pu_buf[..n];
    let m = &mut m_buf[..n * stride];
    for i in 0..n {
        pu[i] = (1.0 - p_left[i] - p_right[i]).max(0.0);
        m[i * stride + i] = pu[i];
    }
    let g2 = 2.0 * gamma;
    for span in 1..n {
        for i in 0..(n - span) {
            let j = i + span;
            let mut best = m[i * stride + (j - 1)] + pu[j];
            if span > TURN {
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
                        let mid = if k + 1 < j {
                            m[(k + 1) * stride + (j - 1)]
                        } else {
                            0.0
                        };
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
    #[allow(clippy::too_many_arguments)]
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
                    let mid = if k + 1 < j {
                        m[(k + 1) * stride + (j - 1)]
                    } else {
                        0.0
                    };
                    if (left + g2 * pk + mid - target).abs() <= 1e-12 {
                        db[k] = b'(';
                        db[j] = b')';
                        if k > i {
                            bt_mea(i, k - 1, stride, m, bpp, pu, g2, db);
                        }
                        if k + 1 < j {
                            bt_mea(k + 1, j - 1, stride, m, bpp, pu, g2, db);
                        }
                        return;
                    }
                }
            }
        }
        bt_mea(i, j - 1, stride, m, bpp, pu, g2, db);
    }

    bt_mea(0, n - 1, stride, m, bpp, pu, g2, &mut db);
    (String::from_utf8(db).unwrap(), m[n - 1])
}
