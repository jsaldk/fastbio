/// HMMER 3.4-style `null2` composition-bias correction via exact local Viterbi
/// traceback on surviving hits.
///
/// Runs only on hits that already passed MSV + raw Viterbi thresholds, using
/// the deterministic `(end_m, end_t)` returned identically by scalar, AVX2,
/// AVX-512, and CUDA Viterbi kernels.
use crate::hmm::{AA_BG, DNA_BG};
use crate::matrix::SCORE_SCALE;

const NEG_INF: i32 = -1_000_000_000;
const MAX_TB_ROWS: usize = 2048;

/// Prior probability of a compositionally biased region (`1/256`, matching HMMER 3.4).
pub const NULL2_OMEGA: f64 = 1.0 / 256.0;

#[derive(Default)]
pub struct Null2Work {
    m_prev: Vec<i32>,
    m_curr: Vec<i32>,
    i_prev: Vec<i32>,
    i_curr: Vec<i32>,
    d_curr: Vec<i32>,
    tb_m: Vec<u8>,
    tb_i: Vec<u8>,
    tb_d: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
pub struct Null2Result {
    pub bias_bits: f64,
    pub from_m: i32,
    pub from_t: i32,
}

#[inline]
fn log2_sum_exp2(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp2() + (b - m).exp2()).log2()
}

/// Apply HMMER 3.4 `null2` mixture prior: `log2((1 - omega) + omega * 2^raw_bits)`.
#[inline]
pub fn null2_prior_bias(raw_null2_bits: f64, omega: f64) -> f64 {
    let y = (1.0 - omega).log2();
    let x = omega.log2() + raw_null2_bits;
    log2_sum_exp2(y, x).max(0.0)
}

/// Compute `null2` composition bias (in bits) and exact local alignment start
/// coordinates `(from_m, from_t)` for a single hit ending at `(end_m, end_t)`.
///
/// The DP recurrence matches `csrc/phmmer_kern.c` (`phmmer_viterbi_i32`) so
/// traceback follows the exact optimal path scored by CPU and GPU kernels.
pub fn compute_null2_bias(
    seq: &[u8],
    emit_i32: &[i32],
    m_len: usize,
    k_alpha: usize,
    gap_open: i32,
    gap_ext: i32,
    end_m: i32,
    end_t: i32,
    work: &mut Null2Work,
) -> Null2Result {
    let em = end_m.max(0) as usize;
    let et = end_t.max(0) as usize;
    if m_len == 0 || seq.is_empty() || em == 0 || et == 0 || em > m_len || et > seq.len() {
        return Null2Result {
            bias_bits: 0.0,
            from_m: 1,
            from_t: 1,
        };
    }

    // Bound traceback window on very long sequences (e.g., chromosome-scale nhmmscan).
    let win_len = (m_len + 256).min(MAX_TB_ROWS).min(et);
    let t_start = if et > MAX_TB_ROWS { et - win_len } else { 0 };
    let t_len = et - t_start;
    let m_win = em; // Optimal path ending at (et, em) never uses columns > em.
    let cols = m_win + 1;
    let cells = (t_len + 1) * cols;

    work.m_prev.resize(cols, 0);
    work.m_curr.resize(cols, 0);
    work.i_prev.resize(cols, NEG_INF);
    work.i_curr.resize(cols, NEG_INF);
    work.d_curr.resize(cols, NEG_INF);
    work.tb_m.resize(cells, 0);
    work.tb_i.resize(cells, 0);
    work.tb_d.resize(cells, 0);

    for j in 0..cols {
        work.m_prev[j] = 0;
        work.i_prev[j] = NEG_INF;
        work.tb_m[j] = 0;
        work.tb_i[j] = 0;
        work.tb_d[j] = 0;
    }

    let go_ext = gap_open + gap_ext;

    for ti in 0..t_len {
        let mut a = seq[t_start + ti] as usize;
        if a > k_alpha {
            a = k_alpha;
        }
        let row_off = a * m_len;
        let tb_row = (ti + 1) * cols;

        work.m_curr[0] = 0;
        work.i_curr[0] = NEG_INF;
        work.tb_m[tb_row] = 0;
        work.tb_i[tb_row] = 0;
        work.tb_d[tb_row] = 0;

        for j in 1..cols {
            let from_m_i = work.m_prev[j] - go_ext;
            let from_i_i = work.i_prev[j] - gap_ext;
            let (iv, tbi) = if from_i_i > from_m_i {
                (from_i_i, 1u8)
            } else {
                (from_m_i, 0u8)
            };
            work.i_curr[j] = iv;
            work.tb_i[tb_row + j] = tbi;

            let mp1 = work.m_prev[j - 1];
            let ip1 = work.i_prev[j - 1];
            let (diag, diag_src) = if ip1 > mp1 && ip1 > 0 {
                (ip1, 2u8)
            } else if mp1 > 0 {
                (mp1, 1u8)
            } else {
                (0, 3u8)
            };
            let match_sc = diag + emit_i32[row_off + (j - 1)];

            let mut sc = 0;
            let mut tbm = 0u8;
            if match_sc > sc {
                sc = match_sc;
                tbm = diag_src;
            }
            if iv > sc {
                sc = iv;
                tbm = 4u8;
            }
            work.m_curr[j] = sc;
            work.tb_m[tb_row + j] = tbm;
        }

        let mut d_val = NEG_INF;
        work.d_curr[0] = NEG_INF;
        for k in 1..cols {
            let from_m_d = work.m_curr[k - 1] - go_ext;
            let from_d_d = d_val - gap_ext;
            let (dv, tbd) = if from_d_d > from_m_d {
                (from_d_d, 1u8)
            } else {
                (from_m_d, 0u8)
            };
            d_val = dv;
            work.d_curr[k] = dv;
            work.tb_d[tb_row + k] = tbd;

            if dv > work.m_curr[k] {
                work.m_curr[k] = dv;
                work.tb_m[tb_row + k] = 5u8;
            }
        }

        std::mem::swap(&mut work.m_prev, &mut work.m_curr);
        std::mem::swap(&mut work.i_prev, &mut work.i_curr);
    }

    // Traceback from (t_len, m_win) to local start.
    // State: 0 = M, 1 = I, 2 = D.
    let mut ti = t_len;
    let mut j = m_win;
    let mut state = 0u8;
    let mut n_match = 0usize;
    let mut min_m = m_win;
    let mut min_t = t_len;

    let mut f_sum = [0.0f64; 20];
    let mut res_counts = [0u32; 20];
    let k_eff = k_alpha.min(20);
    let inv_scale = 1.0 / SCORE_SCALE;

    let max_steps = (t_len + m_win) * 2 + 4;
    for _ in 0..max_steps {
        if ti == 0 || j == 0 {
            break;
        }
        let idx = ti * cols + j;
        match state {
            0 => {
                let tbm = work.tb_m[idx];
                match tbm {
                    0 => break,
                    1 | 2 | 3 => {
                        let m_col = j - 1;
                        let a = seq[t_start + ti - 1] as usize;
                        if m_col < min_m {
                            min_m = m_col;
                        }
                        if ti - 1 < min_t {
                            min_t = ti - 1;
                        }
                        n_match += 1;
                        for sym in 0..k_eff {
                            let bits = emit_i32[sym * m_len + m_col] as f64 * inv_scale;
                            f_sum[sym] += bits.exp2();
                        }
                        if a < k_eff {
                            res_counts[a] += 1;
                        }
                        ti -= 1;
                        j -= 1;
                        state = match tbm {
                            2 => 1,
                            3 => break,
                            _ => 0,
                        };
                    }
                    4 => {
                        state = 1;
                    }
                    5 => {
                        state = 2;
                    }
                    _ => break,
                }
            }
            1 => {
                let tbi = work.tb_i[idx];
                let a = seq[t_start + ti - 1] as usize;
                if ti - 1 < min_t {
                    min_t = ti - 1;
                }
                if a < k_eff {
                    res_counts[a] += 1;
                }
                ti -= 1;
                state = if tbi == 1 { 1 } else { 0 };
            }
            _ => {
                let tbd = work.tb_d[idx];
                if j - 1 < min_m {
                    min_m = j - 1;
                }
                j -= 1;
                state = if tbd == 1 { 2 } else { 0 };
            }
        }
    }

    let from_m = (min_m + 1) as i32;
    let from_t = (t_start + min_t + 1) as i32;

    if n_match == 0 {
        return Null2Result {
            bias_bits: 0.0,
            from_m,
            from_t,
        };
    }

    // Average emission odds ratio P(a | M_k) / P_0(a) over aligned match columns,
    // normalized under the null background so q[a] = P_0(a) * f[a] sums to 1.
    let inv_n = 1.0 / (n_match as f64);
    let mut norm = 0.0f64;
    for sym in 0..k_eff {
        f_sum[sym] *= inv_n;
        let bg = if k_alpha == 4 {
            DNA_BG[sym]
        } else if k_alpha == 20 {
            AA_BG[sym]
        } else {
            1.0 / (k_eff as f64)
        };
        norm += bg * f_sum[sym];
    }
    let inv_norm = if norm > 0.0 { 1.0 / norm } else { 1.0 };

    let mut raw_null2_bits = 0.0f64;
    for sym in 0..k_eff {
        let cnt = res_counts[sym];
        if cnt == 0 {
            continue;
        }
        let ratio = (f_sum[sym] * inv_norm).max(1e-30);
        raw_null2_bits += (cnt as f64) * ratio.log2();
    }

    let bias_bits = null2_prior_bias(raw_null2_bits, NULL2_OMEGA);

    Null2Result {
        bias_bits,
        from_m,
        from_t,
    }
}
