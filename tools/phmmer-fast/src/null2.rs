/// HMMER 3.4-style `null2` composition-bias correction via exact local Viterbi
/// traceback on surviving hits.
///
/// Runs only on hits that already passed MSV + raw Viterbi thresholds, using
/// the deterministic `(end_m, end_t)` returned identically by scalar, AVX2,
/// AVX-512, and CUDA Viterbi kernels.
use crate::ffi::{viterbi_tb_i32, SIMD_AUTO};
use crate::hmm::{AA_BG, DNA_BG};
use crate::matrix::SCORE_SCALE;

const MAX_TB_ROWS: usize = 2048;

/// Prior probability of a compositionally biased region (`1/256`, matching HMMER 3.4).
pub const NULL2_OMEGA: f64 = 1.0 / 256.0;

#[derive(Default)]
pub struct Null2Work {
    work_i32: Vec<i32>,
    tb_packed: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
pub struct Null2Result {
    pub bias_bits: f64,
    pub from_m: i32,
    pub from_t: i32,
}

/// Precompute column-major emission odds `2^(emit_i32[sym * m_len + col] / SCORE_SCALE)`
/// once per profile (`m_len * k_eff` doubles) to eliminate `exp2()` in hit traceback.
pub fn precompute_emit_odds(emit_i32: &[i32], m_len: usize, k_alpha: usize) -> Vec<f64> {
    let k_eff = k_alpha.min(20);
    let inv_scale = 1.0 / SCORE_SCALE;
    let mut odds = vec![0.0f64; m_len * k_eff];
    for col in 0..m_len {
        let base = col * k_eff;
        for sym in 0..k_eff {
            let bits = emit_i32[sym * m_len + col] as f64 * inv_scale;
            odds[base + sym] = bits.exp2();
        }
    }
    odds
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
/// Preserves the public signature while dispatching to the SIMD-accelerated
/// packed-traceback implementation (`SIMD_AUTO`).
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
    compute_null2_bias_fast(
        seq,
        emit_i32,
        None,
        m_len,
        k_alpha,
        gap_open,
        gap_ext,
        end_m,
        end_t,
        SIMD_AUTO,
        work,
    )
}

/// SIMD-accelerated `null2` bias computation using a 1-byte/cell packed traceback
/// matrix (`3x` lower memory) and optional precomputed `emit_odds` table.
#[allow(clippy::too_many_arguments)]
pub fn compute_null2_bias_fast(
    seq: &[u8],
    emit_i32: &[i32],
    emit_odds: Option<&[f64]>,
    m_len: usize,
    k_alpha: usize,
    gap_open: i32,
    gap_ext: i32,
    end_m: i32,
    end_t: i32,
    simd_level: i32,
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

    if work.work_i32.len() < 4 * cols {
        work.work_i32.resize(4 * cols, 0);
    }
    if work.tb_packed.len() < cells {
        work.tb_packed.resize(cells, 0);
    }

    viterbi_tb_i32(
        &seq[t_start..et],
        emit_i32,
        m_len,
        m_win,
        k_alpha,
        gap_open,
        gap_ext,
        &mut work.work_i32,
        &mut work.tb_packed[..cells],
        simd_level,
    );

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
        let tb = work.tb_packed[idx];
        match state {
            0 => {
                let tbm = tb & 7u8;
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
                        if let Some(odds) = emit_odds {
                            let base = m_col * k_eff;
                            for sym in 0..k_eff {
                                f_sum[sym] += odds[base + sym];
                            }
                        } else {
                            for sym in 0..k_eff {
                                let bits = emit_i32[sym * m_len + m_col] as f64 * inv_scale;
                                f_sum[sym] += bits.exp2();
                            }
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
                let tbi = (tb >> 3) & 1u8;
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
                let tbd = (tb >> 4) & 1u8;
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
