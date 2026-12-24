use crate::params::{encode_seq, pair_type, EnergyParams, FoldConfig, MAXLOOP, REV_PAIR, TURN};
use crate::simd::{int_generic_min_i32, min_add4_i32, min_add_i32, INF};

#[derive(Clone, Debug)]
pub struct FoldResult {
    pub energy_dcal: i32,
    pub structure: String,
}

/// Complete DP matrices returned when needed by traceback or debugging.
pub struct MfeDp {
    pub n: usize,
    pub stride: usize,
    pub seq: Vec<u8>,
    pub c: Vec<i32>,       // C[i, j] (optimal paired energy of [i..=j])
    pub c_use: Vec<i32>,   // C_stacked[i, j] if no_lp else C[i, j]
    pub fm: Vec<i32>,      // FM[i, j] (>= 1 stem in [i..=j])
    pub fm1: Vec<i32>,     // FM1[i, j] (1 stem starting at i in [i..=j])
    pub fm2: Vec<i32>,     // FM2[i, j] (>= 2 stems in [i..=j], needed for O(1) ML close)
    pub f: Vec<i32>,       // F[j] (optimal exterior energy of prefix [0..=j])
    pub energy_dcal: i32,
    // Circular exterior best decomposition info
    pub circ_kind: u8,     // 0=empty, 1=hairpin, 2=interior, 3=multiloop
    pub circ_p1: usize,
    pub circ_q1: usize,
    pub circ_p2: usize,
    pub circ_q2: usize,
}

#[inline(always)]
fn can_close_loop(t: u8, no_closing_gu: bool) -> bool {
    t != 0 && !(no_closing_gu && (t == 3 || t == 4))
}

#[inline(always)]
fn span_allowed(i: usize, j: usize, max_bp_span: i32) -> bool {
    max_bp_span < 0 || (j - i + 1) as i32 <= max_bp_span
}

/// Evaluate best bulge + special internal loops (stack, bulges 1..30, 1x1, 1x2, 2x1, 2x2, 1xn, nx1, 2x3, 3x2)
/// PLUS SIMD vectorized generic internal loops (u1 >= 2, u2 >= 2, 6 <= u1+u2 <= 30) for closing pair (i, j).
#[inline(always)]
fn compute_best_internal(
    seq: &[u8],
    i: usize,
    j: usize,
    t1: u8,
    params: &EnergyParams,
    cfg: &FoldConfig,
    c_all: &[i32],
    c_use: &[i32],
    c_mmi: &[i32],
    stride: usize,
) -> (i32, i32) {
    // Returns (best_stack_only, best_non_stack_internal)
    let span = j - i;
    let mut best_stack = INF;

    // 0) Stack: (i+1, j-1) — note: stack ALWAYS reads c_all (allows 2-bp stem in --noLP!)
    if span >= TURN + 3 {
        let p = i + 1;
        let q = j - 1;
        let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
        if t2 != 0 {
            let inner = c_all[p * stride + q];
            if inner < INF {
                best_stack = params.stack[t1 as usize][t2 as usize] + inner;
            }
        }
    }

    if !can_close_loop(t1, cfg.no_closing_gu) {
        return (best_stack, INF);
    }

    let mut best = INF;
    let max_u = (span.saturating_sub(TURN + 3)).min(MAXLOOP);
    if max_u == 0 {
        return (best_stack, best);
    }

    let s_i1 = seq[i + 1];
    let s_j1 = seq[j - 1];
    let rt1 = REV_PAIR[t1 as usize];

    // 1) Left bulges: u1 = 1..=max_u, u2 = 0 (p = i + 1 + u1, q = j - 1)
    {
        let q = j - 1;
        let sb = seq[q];
        for u1 in 1..=max_u {
            let p = i + 1 + u1;
            let inner = c_use[p * stride + q];
            if inner < INF {
                let t2 = pair_type(seq[p], sb, cfg.no_gu);
                if can_close_loop(t2, cfg.no_closing_gu) {
                    let e = if u1 == 1 {
                        params.bulge[1] + params.stack[t1 as usize][t2 as usize] + inner
                    } else {
                        params.bulge[u1]
                            + if t1 > 2 { params.terminal_au } else { 0 }
                            + if t2 > 2 { params.terminal_au } else { 0 }
                            + inner
                    };
                    if e < best {
                        best = e;
                    }
                }
            }
        }
    }

    // 2) Right bulges: u1 = 0, u2 = 1..=max_u (p = i + 1, q = j - 1 - u2)
    {
        let p = i + 1;
        let sa = seq[p];
        let row_p = &c_use[p * stride..];
        for u2 in 1..=max_u {
            let q = j - 1 - u2;
            let inner = row_p[q];
            if inner < INF {
                let t2 = pair_type(sa, seq[q], cfg.no_gu);
                if can_close_loop(t2, cfg.no_closing_gu) {
                    let e = if u2 == 1 {
                        params.bulge[1] + params.stack[t1 as usize][t2 as usize] + inner
                    } else {
                        params.bulge[u2]
                            + if t1 > 2 { params.terminal_au } else { 0 }
                            + if t2 > 2 { params.terminal_au } else { 0 }
                            + inner
                    };
                    if e < best {
                        best = e;
                    }
                }
            }
        }
    }

    // 3) u1 == 1 (p = i + 2): 1x1, 1x2, and 1x3..1x29
    if max_u >= 2 {
        let p = i + 2;
        let sa = seq[p];
        let row_p = &c_use[p * stride..];
        // 1x1 (u2 = 1, q = j - 2)
        {
            let q = j - 2;
            let t2 = pair_type(sa, seq[q], cfg.no_gu);
            if can_close_loop(t2, cfg.no_closing_gu) {
                let inner = row_p[q];
                if inner < INF {
                    let e = params.e_int11(t1, t2, s_i1, s_j1) + inner;
                    if e < best {
                        best = e;
                    }
                }
            }
        }
        // 1x2 (u2 = 2, q = j - 3)
        if max_u >= 3 {
            let q = j - 3;
            let t2 = pair_type(sa, seq[q], cfg.no_gu);
            if can_close_loop(t2, cfg.no_closing_gu) {
                let inner = row_p[q];
                if inner < INF {
                    let e = params.e_int21(t1, t2, s_i1, s_j1, seq[q + 1]) + inner;
                    if e < best {
                        best = e;
                    }
                }
            }
        }
        // 1x(u2 >= 3)
        if max_u >= 4 {
            let mm_out = params.mismatch_1ni[t1 as usize][s_i1 as usize][s_j1 as usize];
            let s_p1 = seq[p - 1] as usize; // == s_i1
            for u2 in 3..=(max_u - 1) {
                let q = j - 1 - u2;
                let t2 = pair_type(sa, seq[q], cfg.no_gu);
                if can_close_loop(t2, cfg.no_closing_gu) {
                    let inner = row_p[q];
                    if inner < INF {
                        let rt2 = REV_PAIR[t2 as usize] as usize;
                        let e = params.size_ninio_rev[1 * 32 + (30 - u2)]
                            + mm_out
                            + params.mismatch_1ni[rt2][seq[q + 1] as usize][s_p1]
                            + inner;
                        if e < best {
                            best = e;
                        }
                    }
                }
            }
        }
    }

    // 4) u2 == 1 (q = j - 2): 2x1 and (u1 >= 3)x1
    if max_u >= 3 {
        let q = j - 2;
        let sb = seq[q];
        // 2x1 (u1 = 2, p = i + 3)
        {
            let p = i + 3;
            let t2 = pair_type(seq[p], sb, cfg.no_gu);
            if can_close_loop(t2, cfg.no_closing_gu) {
                let inner = c_use[p * stride + q];
                if inner < INF {
                    let rt2 = REV_PAIR[t2 as usize];
                    let e = params.e_int21(rt2, rt1, s_j1, seq[p - 1], s_i1) + inner;
                    if e < best {
                        best = e;
                    }
                }
            }
        }
        // (u1 >= 3)x1
        if max_u >= 4 {
            let mm_out = params.mismatch_1ni[t1 as usize][s_i1 as usize][s_j1 as usize];
            let s_q1 = seq[q + 1] as usize; // == s_j1
            for u1 in 3..=(max_u - 1) {
                let p = i + 1 + u1;
                let t2 = pair_type(seq[p], sb, cfg.no_gu);
                if can_close_loop(t2, cfg.no_closing_gu) {
                    let inner = c_use[p * stride + q];
                    if inner < INF {
                        let rt2 = REV_PAIR[t2 as usize] as usize;
                        let e = params.size_ninio_rev[u1 * 32 + (30 - 1)]
                            + mm_out
                            + params.mismatch_1ni[rt2][s_q1][seq[p - 1] as usize]
                            + inner;
                        if e < best {
                            best = e;
                        }
                    }
                }
            }
        }
    }

    // 5) 2x2 (u1=2, u2=2), 2x3 (u1=2, u2=3), 3x2 (u1=3, u2=2)
    if max_u >= 4 {
        let p = i + 3;
        let q = j - 3;
        let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
        if can_close_loop(t2, cfg.no_closing_gu) {
            let inner = c_use[p * stride + q];
            if inner < INF {
                let e = params.e_int22(t1, t2, s_i1, seq[p - 1], seq[q + 1], s_j1) + inner;
                if e < best {
                    best = e;
                }
            }
        }
    }
    if max_u >= 5 {
        let mm23_out = params.mismatch_23i[t1 as usize][s_i1 as usize][s_j1 as usize];
        let base23 = params.internal[5] + params.ninio + mm23_out;
        // 2x3: p = i+3, q = j-4
        {
            let p = i + 3;
            let q = j - 4;
            let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
            if can_close_loop(t2, cfg.no_closing_gu) {
                let inner = c_use[p * stride + q];
                if inner < INF {
                    let rt2 = REV_PAIR[t2 as usize] as usize;
                    let e = base23
                        + params.mismatch_23i[rt2][seq[q + 1] as usize][seq[p - 1] as usize]
                        + inner;
                    if e < best {
                        best = e;
                    }
                }
            }
        }
        // 3x2: p = i+4, q = j-3
        {
            let p = i + 4;
            let q = j - 3;
            let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
            if can_close_loop(t2, cfg.no_closing_gu) {
                let inner = c_use[p * stride + q];
                if inner < INF {
                    let rt2 = REV_PAIR[t2 as usize] as usize;
                    let e = base23
                        + params.mismatch_23i[rt2][seq[q + 1] as usize][seq[p - 1] as usize]
                        + inner;
                    if e < best {
                        best = e;
                    }
                }
            }
        }
    }

    // 6) Generic internal loops: u1 >= 2, u2 >= 2, 6 <= u1+u2 <= 30 — VECTORIZED AVX-512 / AVX2!
    if max_u >= 6 {
        let gen_min = int_generic_min_i32(c_mmi, stride, &params.size_ninio_rev, i, j);
        if gen_min < INF {
            let e = gen_min + params.mismatch_i[t1 as usize][s_i1 as usize][s_j1 as usize];
            if e < best {
                best = e;
            }
        }
    }

    (best_stack, best)
}

#[inline(always)]
fn compute_cell(
    i: usize,
    j: usize,
    n: usize,
    stride: usize,
    seq: &[u8],
    params: &EnergyParams,
    cfg: &FoldConfig,
    c: &mut [i32],
    c_use: &mut [i32],
    c_mmi: &mut [i32],
    fm: &mut [i32],
    fm1: &mut [i32],
    fm1_t: &mut [i32],
    fm2: &mut [i32],
) {
    let idx = i * stride + j;
    let t = if span_allowed(i, j, cfg.max_bp_span) {
        pair_type(seq[i], seq[j], cfg.no_gu)
    } else {
        0
    };

    if t != 0 {
        // 1. Hairpin
        let mut best_loop = if can_close_loop(t, cfg.no_closing_gu) {
            params.e_hairpin(seq, i, j, t, cfg.no_tetra)
        } else {
            INF
        };

        // 2. Stack + Bulge + Internal
        let (best_stack, best_int) =
            compute_best_internal(seq, i, j, t, params, cfg, c, c_use, c_mmi, stride);
        if best_int < best_loop {
            best_loop = best_int;
        }

        // 3. Multiloop closure of (i, j) from precomputed FM2[i+1, j-1] (or +-1 for dangles=1)
        if j - i >= 2 * (TURN + 2) + 1 && can_close_loop(t, cfg.no_closing_gu) {
            let rt = REV_PAIR[t as usize];
            let ml_e = if cfg.dangles == 1 {
                let base = params.ml_closing
                    + params.ml_intern
                    + if rt > 2 { params.terminal_au } else { 0 };
                let s3 = seq[i + 1] as usize;
                let s5 = seq[j - 1] as usize;
                let mut m = fm2[(i + 1) * stride + (j - 1)];
                if i + 2 < j - 1 {
                    let e3 = fm2[(i + 2) * stride + (j - 1)]
                        + params.dangle3[rt as usize][s3]
                        + params.ml_base;
                    if e3 < m {
                        m = e3;
                    }
                    let e5 = fm2[(i + 1) * stride + (j - 2)]
                        + params.dangle5[rt as usize][s5]
                        + params.ml_base;
                    if e5 < m {
                        m = e5;
                    }
                    if i + 2 < j - 2 {
                        let emm = fm2[(i + 2) * stride + (j - 2)]
                            + params.mismatch_m[rt as usize][s5][s3]
                            + 2 * params.ml_base;
                        if emm < m {
                            m = emm;
                        }
                    }
                }
                if m < INF { base + m } else { INF }
            } else {
                let f2 = fm2[(i + 1) * stride + (j - 1)];
                if f2 < INF {
                    params.ml_closing
                        + params.e_ml_stem_d02(rt, seq[j - 1], seq[i + 1], cfg.dangles)
                        + f2
                } else {
                    INF
                }
            };
            if ml_e < best_loop {
                best_loop = ml_e;
            }
        }

        let cij = best_loop.min(best_stack);
        let cuse_ij = if cfg.no_lp { best_stack } else { cij };
        c[idx] = cij;
        c_use[idx] = cuse_ij;

        if cuse_ij < INF && can_close_loop(t, cfg.no_closing_gu) && i > 0 && j + 1 < n {
            let rt = REV_PAIR[t as usize] as usize;
            c_mmi[idx] = cuse_ij + params.mismatch_i[rt][seq[j + 1] as usize][seq[i - 1] as usize];
        } else {
            c_mmi[idx] = INF;
        }
    }

    // Update FM1[i, j] (1 stem in [i..=j] starting at i; for dangles=1, may start at i+1 with 5' dangle at i)
    let mut f1 = if j > i {
        let prev = fm1[idx - 1];
        if prev < INF { prev + params.ml_base } else { INF }
    } else {
        INF
    };

    if cfg.dangles == 1 {
        // 1) stem (i, j) no dangles
        if t != 0 && c_use[idx] < INF {
            let e = c_use[idx] + params.ml_intern + if t > 2 { params.terminal_au } else { 0 };
            if e < f1 { f1 = e; }
        }
        // 2) stem (i+1, j) with 5' dangle at i
        if i + 1 + TURN < j {
            let t5 = pair_type(seq[i + 1], seq[j], cfg.no_gu);
            if t5 != 0 {
                let cv = c_use[(i + 1) * stride + j];
                if cv < INF {
                    let e = cv
                        + params.ml_intern
                        + if t5 > 2 { params.terminal_au } else { 0 }
                        + params.dangle5[t5 as usize][seq[i] as usize]
                        + params.ml_base;
                    if e < f1 { f1 = e; }
                }
            }
        }
        // 3) stem (i, j-1) with 3' dangle at j
        if i + TURN < j - 1 {
            let t3 = pair_type(seq[i], seq[j - 1], cfg.no_gu);
            if t3 != 0 {
                let cv = c_use[i * stride + (j - 1)];
                if cv < INF {
                    let e = cv
                        + params.ml_intern
                        + if t3 > 2 { params.terminal_au } else { 0 }
                        + params.dangle3[t3 as usize][seq[j] as usize]
                        + params.ml_base;
                    if e < f1 { f1 = e; }
                }
            }
        }
        // 4) stem (i+1, j-1) with mismatchM(i, j)
        if i + 1 + TURN < j - 1 {
            let tm = pair_type(seq[i + 1], seq[j - 1], cfg.no_gu);
            if tm != 0 {
                let cv = c_use[(i + 1) * stride + (j - 1)];
                if cv < INF {
                    let e = cv
                        + params.ml_intern
                        + if tm > 2 { params.terminal_au } else { 0 }
                        + params.mismatch_m[tm as usize][seq[i] as usize][seq[j] as usize]
                        + 2 * params.ml_base;
                    if e < f1 { f1 = e; }
                }
            }
        }
    } else if t != 0 && c_use[idx] < INF {
        let s5 = if i > 0 { seq[i - 1] } else if cfg.circ { seq[n - 1] } else { 0 };
        let s3 = if j + 1 < n { seq[j + 1] } else if cfg.circ { seq[0] } else { 0 };
        let e = c_use[idx] + params.e_ml_stem_d02(t, s5, s3, cfg.dangles);
        if e < f1 {
            f1 = e;
        }
    }

    fm1[idx] = f1;
    fm1_t[j * stride + i] = f1;

    // FM2[i, j] = min_{k = i+TURN+1 .. j-TURN-2} (FM[i, k] + FM1_T[j, k+1])
    // Note: in dangles=1, FM1 can start at k+1 with 5' dangle at k+1, so min stem length is TURN+2.
    let split = if j >= i + 2 * (TURN + 1) + 1 {
        let k_start = i + TURN + 1;
        let k_end = j - TURN - 1; // exclusive upper bound for k+1 <= j-TURN => k < j-TURN
        if k_end > k_start {
            let len = k_end - k_start;
            let row_fm = &fm[i * stride + k_start..i * stride + k_start + len];
            let row_fm1_t = &fm1_t[j * stride + (k_start + 1)..j * stride + (k_start + 1) + len];
            min_add_i32(row_fm, row_fm1_t)
        } else {
            INF
        }
    } else {
        INF
    };
    fm2[idx] = split;

    let mut fm_ij = f1.min(split);
    if i + 1 < j {
        let down = fm[(i + 1) * stride + j];
        if down < INF {
            let v = down + params.ml_base;
            if v < fm_ij {
                fm_ij = v;
            }
        }
    }
    fm[idx] = fm_ij;
}

/// Vectorized sequential row-major DP sweep (super fast & cache-hot for L < 600 or threads == 1).
fn fill_dp_sequential(
    n: usize,
    stride: usize,
    seq: &[u8],
    params: &EnergyParams,
    cfg: &FoldConfig,
    c: &mut [i32],
    c_use: &mut [i32],
    c_mmi: &mut [i32],
    fm: &mut [i32],
    fm1: &mut [i32],
    fm1_t: &mut [i32],
    fm2: &mut [i32],
) {
    if n <= TURN + 1 {
        return;
    }
    // Sweep i from n-1 down to 0; within row i, compute C & FM1 first, then batch FM2 splits 4-at-a-time!
    for i in (0..(n - TURN - 1)).rev() {
        let j_min = i + TURN + 1;
        // Pass 1: C[i, j], C_use[i, j], C_mmi[i, j], FM1[i, j], FM1_T[j, i]
        // Note: FM[i, k] for k < j only depends on smaller k in the SAME row i!
        // Because FM[i, j] depends on FM[i, k] for k <= j - TURN - 2, we can compute FM2 in blocks of 4
        // (since j, j+1, j+2, j+3 all only read FM[i, k] up to k <= j + 3 - TURN - 2 = j - 2 < j,
        //  Wait: for TURN=3, j+3 - 4 = j - 1, so ALL 4 columns j..j+3 depend ONLY on k <= j-1 which are ALREADY computed!!)
        let mut j = j_min;
        while j + 4 <= n {
            // First compute C and FM1 for j, j+1, j+2, j+3 (they only read rows > i and FM1[i, j-1])
            for jj in j..j + 4 {
                compute_c_and_fm1(
                    i, jj, n, stride, seq, params, cfg, c, c_use, c_mmi, fm1, fm1_t, fm2,
                );
            }
            // Now compute FM2 for j..j+4 using fused 4-column SIMD min_add4_i32!
            let k_start = i + TURN + 1;
            let k_end0 = (j).saturating_sub(TURN + 1);
            if k_end0 > k_start {
                let common_len = k_end0 - k_start;
                let row_fm = &fm[i * stride + k_start..i * stride + k_start + common_len];
                let b0 = &fm1_t[j * stride + (k_start + 1)..j * stride + (k_start + 1) + common_len];
                let b1 = &fm1_t[(j + 1) * stride + (k_start + 1)..(j + 1) * stride + (k_start + 1) + common_len];
                let b2 = &fm1_t[(j + 2) * stride + (k_start + 1)..(j + 2) * stride + (k_start + 1) + common_len];
                let b3 = &fm1_t[(j + 3) * stride + (k_start + 1)..(j + 3) * stride + (k_start + 1) + common_len];
                let mut splits = min_add4_i32(row_fm, b0, b1, b2, b3, common_len);
                // Handle the 0..3 extra tail k values for j+1, j+2, j+3
                for off in 0..4usize {
                    let jj = j + off;
                    let k_end = jj - TURN - 1;
                    for k in k_end0..k_end {
                        let s = fm[i * stride + k] + fm1_t[jj * stride + (k + 1)];
                        if s < splits[off] {
                            splits[off] = s;
                        }
                    }
                    let idx = i * stride + jj;
                    fm2[idx] = splits[off];
                    let mut fm_val = fm1[idx].min(splits[off]);
                    let down = fm[(i + 1) * stride + jj];
                    if down < INF {
                        let v = down + params.ml_base;
                        if v < fm_val {
                            fm_val = v;
                        }
                    }
                    fm[idx] = fm_val;
                }
            } else {
                for jj in j..j + 4 {
                    let k_end = jj.saturating_sub(TURN + 1);
                    let mut sp = INF;
                    if k_end > k_start {
                        let len = k_end - k_start;
                        sp = min_add_i32(
                            &fm[i * stride + k_start..i * stride + k_start + len],
                            &fm1_t[jj * stride + (k_start + 1)..jj * stride + (k_start + 1) + len],
                        );
                    }
                    let idx = i * stride + jj;
                    fm2[idx] = sp;
                    let mut fm_val = fm1[idx].min(sp);
                    let down = fm[(i + 1) * stride + jj];
                    if down < INF {
                        let v = down + params.ml_base;
                        if v < fm_val {
                            fm_val = v;
                        }
                    }
                    fm[idx] = fm_val;
                }
            }
            j += 4;
        }
        while j < n {
            compute_cell(
                i, j, n, stride, seq, params, cfg, c, c_use, c_mmi, fm, fm1, fm1_t, fm2,
            );
            j += 1;
        }
    }
}

#[inline(always)]
fn compute_c_and_fm1(
    i: usize,
    j: usize,
    n: usize,
    stride: usize,
    seq: &[u8],
    params: &EnergyParams,
    cfg: &FoldConfig,
    c: &mut [i32],
    c_use: &mut [i32],
    c_mmi: &mut [i32],
    fm1: &mut [i32],
    fm1_t: &mut [i32],
    fm2: &[i32],
) {
    let idx = i * stride + j;
    let t = if span_allowed(i, j, cfg.max_bp_span) {
        pair_type(seq[i], seq[j], cfg.no_gu)
    } else {
        0
    };

    if t != 0 {
        let mut best_loop = if can_close_loop(t, cfg.no_closing_gu) {
            params.e_hairpin(seq, i, j, t, cfg.no_tetra)
        } else {
            INF
        };
        let (best_stack, best_int) =
            compute_best_internal(seq, i, j, t, params, cfg, c, c_use, c_mmi, stride);
        if best_int < best_loop {
            best_loop = best_int;
        }
        if j - i >= 2 * (TURN + 2) + 1 && can_close_loop(t, cfg.no_closing_gu) {
            let rt = REV_PAIR[t as usize];
            let ml_e = if cfg.dangles == 1 {
                let base = params.ml_closing
                    + params.ml_intern
                    + if rt > 2 { params.terminal_au } else { 0 };
                let s3 = seq[i + 1] as usize;
                let s5 = seq[j - 1] as usize;
                let mut m = fm2[(i + 1) * stride + (j - 1)];
                if i + 2 < j - 1 {
                    let e3 = fm2[(i + 2) * stride + (j - 1)]
                        + params.dangle3[rt as usize][s3]
                        + params.ml_base;
                    if e3 < m { m = e3; }
                    let e5 = fm2[(i + 1) * stride + (j - 2)]
                        + params.dangle5[rt as usize][s5]
                        + params.ml_base;
                    if e5 < m { m = e5; }
                    if i + 2 < j - 2 {
                        let emm = fm2[(i + 2) * stride + (j - 2)]
                            + params.mismatch_m[rt as usize][s5][s3]
                            + 2 * params.ml_base;
                        if emm < m { m = emm; }
                    }
                }
                if m < INF { base + m } else { INF }
            } else {
                let f2 = fm2[(i + 1) * stride + (j - 1)];
                if f2 < INF {
                    params.ml_closing
                        + params.e_ml_stem_d02(rt, seq[j - 1], seq[i + 1], cfg.dangles)
                        + f2
                } else {
                    INF
                }
            };
            if ml_e < best_loop {
                best_loop = ml_e;
            }
        }
        let cij = best_loop.min(best_stack);
        let cuse_ij = if cfg.no_lp { best_stack } else { cij };
        c[idx] = cij;
        c_use[idx] = cuse_ij;
        if cuse_ij < INF && can_close_loop(t, cfg.no_closing_gu) && i > 0 && j + 1 < n {
            let rt = REV_PAIR[t as usize] as usize;
            c_mmi[idx] = cuse_ij + params.mismatch_i[rt][seq[j + 1] as usize][seq[i - 1] as usize];
        } else {
            c_mmi[idx] = INF;
        }
    }

    let mut f1 = if j > i {
        let prev = fm1[idx - 1];
        if prev < INF { prev + params.ml_base } else { INF }
    } else {
        INF
    };
    if cfg.dangles == 1 {
        if t != 0 && c_use[idx] < INF {
            let e = c_use[idx] + params.ml_intern + if t > 2 { params.terminal_au } else { 0 };
            if e < f1 { f1 = e; }
        }
        if i + 1 + TURN < j {
            let t5 = pair_type(seq[i + 1], seq[j], cfg.no_gu);
            if t5 != 0 {
                let cv = c_use[(i + 1) * stride + j];
                if cv < INF {
                    let e = cv
                        + params.ml_intern
                        + if t5 > 2 { params.terminal_au } else { 0 }
                        + params.dangle5[t5 as usize][seq[i] as usize]
                        + params.ml_base;
                    if e < f1 { f1 = e; }
                }
            }
        }
        if i + TURN < j - 1 {
            let t3 = pair_type(seq[i], seq[j - 1], cfg.no_gu);
            if t3 != 0 {
                let cv = c_use[i * stride + (j - 1)];
                if cv < INF {
                    let e = cv
                        + params.ml_intern
                        + if t3 > 2 { params.terminal_au } else { 0 }
                        + params.dangle3[t3 as usize][seq[j] as usize]
                        + params.ml_base;
                    if e < f1 { f1 = e; }
                }
            }
        }
        if i + 1 + TURN < j - 1 {
            let tm = pair_type(seq[i + 1], seq[j - 1], cfg.no_gu);
            if tm != 0 {
                let cv = c_use[(i + 1) * stride + (j - 1)];
                if cv < INF {
                    let e = cv
                        + params.ml_intern
                        + if tm > 2 { params.terminal_au } else { 0 }
                        + params.mismatch_m[tm as usize][seq[i] as usize][seq[j] as usize]
                        + 2 * params.ml_base;
                    if e < f1 { f1 = e; }
                }
            }
        }
    } else if t != 0 && c_use[idx] < INF {
        let s5 = if i > 0 { seq[i - 1] } else if cfg.circ { seq[n - 1] } else { 0 };
        let s3 = if j + 1 < n { seq[j + 1] } else if cfg.circ { seq[0] } else { 0 };
        let e = c_use[idx] + params.e_ml_stem_d02(t, s5, s3, cfg.dangles);
        if e < f1 { f1 = e; }
    }
    fm1[idx] = f1;
    fm1_t[j * stride + i] = f1;
}

/// Anti-diagonal tiled parallel DP sweep for long RNAs (L >= 600, threads > 1).
/// Every tile (ti, ti + d) on the same anti-diagonal d writes strictly disjoint (i, j) AND (j, i) slices,
/// producing 100% bit-exact identical results to `fill_dp_sequential`.
fn fill_dp_tiled_parallel(
    n: usize,
    stride: usize,
    seq: &[u8],
    params: &EnergyParams,
    cfg: &FoldConfig,
    threads: usize,
    c: &mut [i32],
    c_use: &mut [i32],
    c_mmi: &mut [i32],
    fm: &mut [i32],
    fm1: &mut [i32],
    fm1_t: &mut [i32],
    fm2: &mut [i32],
) {
    const TILE: usize = 32;
    let nt = (n + TILE - 1) / TILE;

    #[derive(Clone, Copy)]
    struct SyncPtr(*mut i32);
    impl SyncPtr {
        #[inline(always)]
        unsafe fn as_slice_mut(self, len: usize) -> &'static mut [i32] {
            std::slice::from_raw_parts_mut(self.0, len)
        }
    }
    unsafe impl Send for SyncPtr {}
    unsafe impl Sync for SyncPtr {}

    let p_c = SyncPtr(c.as_mut_ptr());
    let p_cu = SyncPtr(c_use.as_mut_ptr());
    let p_cm = SyncPtr(c_mmi.as_mut_ptr());
    let p_fm = SyncPtr(fm.as_mut_ptr());
    let p_fm1 = SyncPtr(fm1.as_mut_ptr());
    let p_fm1t = SyncPtr(fm1_t.as_mut_ptr());
    let p_fm2 = SyncPtr(fm2.as_mut_ptr());
    let total_elems = n * stride;

    for d in 0..nt {
        let num_tiles = nt - d;
        let active_threads = threads.min(num_tiles);
        if active_threads <= 1 {
            for ti in 0..num_tiles {
                let tj = ti + d;
                let i_lo = ti * TILE;
                let i_hi = ((ti + 1) * TILE).min(n);
                let j_lo = tj * TILE;
                let j_hi = ((tj + 1) * TILE).min(n);
                for i in (i_lo..i_hi).rev() {
                    let jj_start = j_lo.max(i + TURN + 1);
                    if jj_start >= j_hi { continue; }
                    let mut j = jj_start;
                    while j + 4 <= j_hi {
                        for jj in j..j + 4 {
                            compute_c_and_fm1(i, jj, n, stride, seq, params, cfg, c, c_use, c_mmi, fm1, fm1_t, fm2);
                        }
                        let k_start = i + TURN + 1;
                        let k_end0 = j.saturating_sub(TURN + 1);
                        if k_end0 > k_start {
                            let cl = k_end0 - k_start;
                            let rfm = &fm[i * stride + k_start..i * stride + k_start + cl];
                            let b0 = &fm1_t[j * stride + (k_start + 1)..j * stride + (k_start + 1) + cl];
                            let b1 = &fm1_t[(j + 1) * stride + (k_start + 1)..(j + 1) * stride + (k_start + 1) + cl];
                            let b2 = &fm1_t[(j + 2) * stride + (k_start + 1)..(j + 2) * stride + (k_start + 1) + cl];
                            let b3 = &fm1_t[(j + 3) * stride + (k_start + 1)..(j + 3) * stride + (k_start + 1) + cl];
                            let mut sp = min_add4_i32(rfm, b0, b1, b2, b3, cl);
                            for off in 0..4 {
                                let jj = j + off;
                                let ke = jj - TURN - 1;
                                for k in k_end0..ke {
                                    let s = fm[i * stride + k] + fm1_t[jj * stride + (k + 1)];
                                    if s < sp[off] { sp[off] = s; }
                                }
                                let idx = i * stride + jj;
                                fm2[idx] = sp[off];
                                let mut fv = fm1[idx].min(sp[off]);
                                let dn = fm[(i + 1) * stride + jj];
                                if dn < INF {
                                    let v = dn + params.ml_base;
                                    if v < fv { fv = v; }
                                }
                                fm[idx] = fv;
                            }
                        } else {
                            for jj in j..j + 4 {
                                compute_cell(i, jj, n, stride, seq, params, cfg, c, c_use, c_mmi, fm, fm1, fm1_t, fm2);
                            }
                        }
                        j += 4;
                    }
                    while j < j_hi {
                        compute_cell(i, j, n, stride, seq, params, cfg, c, c_use, c_mmi, fm, fm1, fm1_t, fm2);
                        j += 1;
                    }
                }
            }
        } else {
            let next_tile = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..active_threads {
                    s.spawn(|| {
                        // SAFETY: tiles (ti, ti + d) on diagonal d write strictly disjoint (i, j) and (j, i) ranges,
                        // and only read cells from strictly smaller diagonals d' < d (completed before this scope).
                        let c_s = unsafe { p_c.as_slice_mut(total_elems) };
                        let cu_s = unsafe { p_cu.as_slice_mut(total_elems) };
                        let cm_s = unsafe { p_cm.as_slice_mut(total_elems) };
                        let fm_s = unsafe { p_fm.as_slice_mut(total_elems) };
                        let fm1_s = unsafe { p_fm1.as_slice_mut(total_elems) };
                        let fm1t_s = unsafe { p_fm1t.as_slice_mut(total_elems) };
                        let fm2_s = unsafe { p_fm2.as_slice_mut(total_elems) };
                        loop {
                            let ti = next_tile.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if ti >= num_tiles {
                                break;
                            }
                            let tj = ti + d;
                            let i_lo = ti * TILE;
                            let i_hi = ((ti + 1) * TILE).min(n);
                            let j_lo = tj * TILE;
                            let j_hi = ((tj + 1) * TILE).min(n);
                            for i in (i_lo..i_hi).rev() {
                                let jj_start = j_lo.max(i + TURN + 1);
                                if jj_start >= j_hi { continue; }
                                let mut j = jj_start;
                                while j + 4 <= j_hi {
                                    for jj in j..j + 4 {
                                        compute_c_and_fm1(i, jj, n, stride, seq, params, cfg, c_s, cu_s, cm_s, fm1_s, fm1t_s, fm2_s);
                                    }
                                    let k_start = i + TURN + 1;
                                    let k_end0 = j.saturating_sub(TURN + 1);
                                    if k_end0 > k_start {
                                        let cl = k_end0 - k_start;
                                        let rfm = &fm_s[i * stride + k_start..i * stride + k_start + cl];
                                        let b0 = &fm1t_s[j * stride + (k_start + 1)..j * stride + (k_start + 1) + cl];
                                        let b1 = &fm1t_s[(j + 1) * stride + (k_start + 1)..(j + 1) * stride + (k_start + 1) + cl];
                                        let b2 = &fm1t_s[(j + 2) * stride + (k_start + 1)..(j + 2) * stride + (k_start + 1) + cl];
                                        let b3 = &fm1t_s[(j + 3) * stride + (k_start + 1)..(j + 3) * stride + (k_start + 1) + cl];
                                        let mut sp = min_add4_i32(rfm, b0, b1, b2, b3, cl);
                                        for off in 0..4 {
                                            let jj = j + off;
                                            let ke = jj - TURN - 1;
                                            for k in k_end0..ke {
                                                let s = fm_s[i * stride + k] + fm1t_s[jj * stride + (k + 1)];
                                                if s < sp[off] { sp[off] = s; }
                                            }
                                            let idx = i * stride + jj;
                                            fm2_s[idx] = sp[off];
                                            let mut fv = fm1_s[idx].min(sp[off]);
                                            let dn = fm_s[(i + 1) * stride + jj];
                                            if dn < INF {
                                                let v = dn + params.ml_base;
                                                if v < fv { fv = v; }
                                            }
                                            fm_s[idx] = fv;
                                        }
                                    } else {
                                        for jj in j..j + 4 {
                                            compute_cell(i, jj, n, stride, seq, params, cfg, c_s, cu_s, cm_s, fm_s, fm1_s, fm1t_s, fm2_s);
                                        }
                                    }
                                    j += 4;
                                }
                                while j < j_hi {
                                    compute_cell(i, j, n, stride, seq, params, cfg, c_s, cu_s, cm_s, fm_s, fm1_s, fm1t_s, fm2_s);
                                    j += 1;
                                }
                            }
                        }
                    });
                }
            });
        }
    }
}

pub fn compute_mfe_dp(
    seq_str: &str,
    params: &EnergyParams,
    cfg: &FoldConfig,
    intra_threads: usize,
) -> MfeDp {
    let seq = encode_seq(seq_str.as_bytes());
    let n = seq.len();
    // Pad stride to multiple of 16 for SIMD alignment friendliness
    let stride = ((n + 15) / 16) * 16;
    let total = n * stride;

    let mut c = vec![INF; total];
    let mut c_use = vec![INF; total];
    let mut c_mmi = vec![INF; total];
    let mut fm = vec![INF; total];
    let mut fm1 = vec![INF; total];
    let mut fm1_t = vec![INF; total];
    let mut fm2 = vec![INF; total];

    if n >= TURN + 2 {
        if intra_threads > 1 && n >= 600 {
            fill_dp_tiled_parallel(
                n, stride, &seq, params, cfg, intra_threads, &mut c, &mut c_use, &mut c_mmi,
                &mut fm, &mut fm1, &mut fm1_t, &mut fm2,
            );
        } else {
            fill_dp_sequential(
                n, stride, &seq, params, cfg, &mut c, &mut c_use, &mut c_mmi, &mut fm, &mut fm1,
                &mut fm1_t, &mut fm2,
            );
        }
    }

    let mut f = vec![0i32; n];
    let mut energy_dcal = 0i32;
    let mut circ_kind = 0u8;
    let mut circ_p1 = 0usize;
    let mut circ_q1 = 0usize;
    let mut circ_p2 = 0usize;
    let mut circ_q2 = 0usize;

    if !cfg.circ {
        // Linear exterior loop F[j]
        for j in 0..n {
            let mut best = if j > 0 { f[j - 1] } else { 0 };
            if cfg.dangles == 1 {
                for i in 0..j {
                    // 1) stem (i, j) no dangle
                    if j >= i + TURN + 1 {
                        let t = pair_type(seq[i], seq[j], cfg.no_gu);
                        if t != 0 {
                            let cv = c_use[i * stride + j];
                            if cv < INF {
                                let prev = if i > 0 { f[i - 1] } else { 0 };
                                let e = prev + cv + if t > 2 { params.terminal_au } else { 0 };
                                if e < best { best = e; }
                                // 2) stem (i, j) with 5' dangle at i-1
                                if i >= 1 {
                                    let prev2 = if i >= 2 { f[i - 2] } else { 0 };
                                    let e5 = prev2
                                        + cv
                                        + if t > 2 { params.terminal_au } else { 0 }
                                        + params.dangle5[t as usize][seq[i - 1] as usize];
                                    if e5 < best { best = e5; }
                                }
                            }
                        }
                    }
                    // 3) stem (i, j-1) with 3' dangle at j (or mismatchExt with i-1 and j)
                    if j >= i + TURN + 2 {
                        let t = pair_type(seq[i], seq[j - 1], cfg.no_gu);
                        if t != 0 {
                            let cv = c_use[i * stride + (j - 1)];
                            if cv < INF {
                                let prev = if i > 0 { f[i - 1] } else { 0 };
                                let tau = if t > 2 { params.terminal_au } else { 0 };
                                let e3 = prev + cv + tau + params.dangle3[t as usize][seq[j] as usize];
                                if e3 < best { best = e3; }
                                if i >= 1 {
                                    let prev2 = if i >= 2 { f[i - 2] } else { 0 };
                                    let em = prev2
                                        + cv
                                        + tau
                                        + params.mismatch_ext[t as usize][seq[i - 1] as usize][seq[j] as usize];
                                    if em < best { best = em; }
                                }
                            }
                        }
                    }
                }
            } else {
                // dangles == 0 or dangles == 2
                let s3 = if j + 1 < n { seq[j + 1] } else { 0 };
                let i_lim = j.saturating_sub(TURN);
                for i in 0..i_lim {
                    let t = pair_type(seq[i], seq[j], cfg.no_gu);
                    if t != 0 {
                        let cv = c_use[i * stride + j];
                        if cv < INF {
                            let s5 = if i > 0 { seq[i - 1] } else { 0 };
                            let prev = if i > 0 { f[i - 1] } else { 0 };
                            let e = prev + cv + params.e_ext_stem_d02(t, s5, s3, cfg.dangles);
                            if e < best {
                                best = e;
                            }
                        }
                    }
                }
            }
            f[j] = best;
        }
        energy_dcal = if n > 0 { f[n - 1] } else { 0 };
    } else if n >= TURN + 2 {
        // Circular exterior loop: min(0, FcH, FcI, FcM)
        energy_dcal = 0;
        circ_kind = 0;

        // 1) FcH: 1 stem (p, q) whose exterior is a hairpin of size n - (q - p + 1) >= TURN
        for p in 0..n {
            for q in (p + TURN + 1)..n {
                let cv = c_use[p * stride + q];
                if cv >= INF { continue; }
                if n - (q - p + 1) < TURN { continue; }
                let t = pair_type(seq[p], seq[q], cfg.no_gu);
                if !can_close_loop(t, cfg.no_closing_gu) { continue; }
                let rt = REV_PAIR[t as usize];
                let e = cv + params.e_hairpin_circ(&seq, p, q, rt, cfg.no_tetra);
                if e < energy_dcal {
                    energy_dcal = e;
                    circ_kind = 1;
                    circ_p1 = p;
                    circ_q1 = q;
                }
            }
        }

        // 2) FcI: 2 stems (p1, q1) and (p2, q2) with q1 < p2 and exterior internal loop u1+u2 <= MAXLOOP
        //    u1 = p2 - q1 - 1, u2 = (n - 1 - q2) + p1.
        //    Notice u2 <= MAXLOOP => p1 <= MAXLOOP and n - 1 - q2 <= MAXLOOP - p1!
        let p1_max = MAXLOOP.min(n - 1);
        for p1 in 0..=p1_max {
            for q2_inv in 0..=(MAXLOOP - p1) {
                if q2_inv >= n { break; }
                let q2 = n - 1 - q2_inv;
                if q2 <= p1 + 2 * (TURN + 1) { continue; }
                let u2 = p1 + q2_inv;
                let max_u1 = MAXLOOP - u2;
                for q1 in (p1 + TURN + 1)..q2 {
                    let cv1 = c_use[p1 * stride + q1];
                    if cv1 >= INF { continue; }
                    let t1 = pair_type(seq[p1], seq[q1], cfg.no_gu);
                    let rt1 = REV_PAIR[t1 as usize];
                    let p2_lo = q1 + 1;
                    let p2_hi = (q1 + 1 + max_u1).min(q2.saturating_sub(TURN + 1));
                    if p2_lo > p2_hi { continue; }
                    for p2 in p2_lo..=p2_hi {
                        let cv2 = c_use[p2 * stride + q2];
                        if cv2 >= INF { continue; }
                        let t2 = pair_type(seq[p2], seq[q2], cfg.no_gu);
                        let u1 = p2 - q1 - 1;
                        if u1 + u2 > 0 && (!can_close_loop(t1, cfg.no_closing_gu) || !can_close_loop(t2, cfg.no_closing_gu)) {
                            continue;
                        }
                        let e_loop = params.e_loop_int(
                            rt1,
                            t2,
                            u1,
                            u2,
                            seq[(q1 + 1) % n],
                            seq[(p1 + n - 1) % n],
                            seq[(p2 + n - 1) % n],
                            seq[(q2 + 1) % n],
                        );
                        let e = cv1 + cv2 + e_loop;
                        if e < energy_dcal {
                            energy_dcal = e;
                            circ_kind = 2;
                            circ_p1 = p1;
                            circ_q1 = q1;
                            circ_p2 = p2;
                            circ_q2 = q2;
                        }
                    }
                }
            }
        }

        // 3) FcM: >= 3 stems forming a circular exterior multiloop:
        //    Split at k between stem 1..k (FM[0, k], >=1 stem) and k+1..n-1 (FM2[k+1, n-1], >=2 stems)!
        //    Wait: in dangles=2/0, FM1 already used circular neighbors seq[n-1] for i=0 and seq[0] for j=n-1!
        for k in (TURN + 1)..(n.saturating_sub(2 * (TURN + 1))) {
            let l = fm[0 * stride + k];
            let r = fm2[(k + 1) * stride + (n - 1)];
            if l < INF && r < INF {
                let e = params.ml_closing + l + r;
                if e < energy_dcal {
                    energy_dcal = e;
                    circ_kind = 3;
                    circ_p1 = k;
                }
            }
        }
    }

    MfeDp {
        n,
        stride,
        seq,
        c,
        c_use,
        fm,
        fm1,
        fm2,
        f,
        energy_dcal,
        circ_kind,
        circ_p1,
        circ_q1,
        circ_p2,
        circ_q2,
    }
}

pub fn traceback(dp: &MfeDp, params: &EnergyParams, cfg: &FoldConfig) -> String {
    let n = dp.n;
    let mut db = vec![b'.'; n];
    if n < TURN + 2 || dp.energy_dcal >= 0 && !cfg.circ && dp.f[n - 1] == 0 {
        return String::from_utf8(db).unwrap();
    }

    // Helper closures for recursive backtracking
    fn bt_pair(
        i: usize,
        j: usize,
        must_stack: bool,
        dp: &MfeDp,
        params: &EnergyParams,
        cfg: &FoldConfig,
        db: &mut [u8],
    ) {
        db[i] = b'(';
        db[j] = b')';
        let n = dp.n;
        let stride = dp.stride;
        let seq = &dp.seq;
        let t1 = pair_type(seq[i], seq[j], cfg.no_gu);
        let target = if must_stack {
            dp.c_use[i * stride + j]
        } else {
            dp.c[i * stride + j]
        };

        // Check stack (i+1, j-1)
        if j - i >= TURN + 3 {
            let p = i + 1;
            let q = j - 1;
            let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
            if t2 != 0 {
                let inner = dp.c[p * stride + q];
                if inner < INF && params.stack[t1 as usize][t2 as usize] + inner == target {
                    bt_pair(p, q, false, dp, params, cfg, db);
                    return;
                }
            }
        }

        if must_stack {
            return;
        }

        // Check hairpin
        if can_close_loop(t1, cfg.no_closing_gu)
            && params.e_hairpin(seq, i, j, t1, cfg.no_tetra) == target
        {
            return;
        }

        // Check bulge & internal loops (p, q) with u1 + u2 in 1..=MAXLOOP
        let max_u = ((j - i).saturating_sub(TURN + 3)).min(MAXLOOP);
        if can_close_loop(t1, cfg.no_closing_gu) {
            for u1 in 0..=max_u {
                let p = i + 1 + u1;
                for u2 in 0..=(max_u - u1) {
                    if u1 == 0 && u2 == 0 {
                        continue;
                    }
                    let q = j - 1 - u2;
                    let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
                    if !can_close_loop(t2, cfg.no_closing_gu) {
                        continue;
                    }
                    let inner = dp.c_use[p * stride + q];
                    if inner >= INF {
                        continue;
                    }
                    let e = params.e_loop_int(
                        t1,
                        t2,
                        u1,
                        u2,
                        seq[i + 1],
                        seq[j - 1],
                        seq[p - 1],
                        seq[q + 1],
                    ) + inner;
                    if e == target {
                        bt_pair(p, q, cfg.no_lp, dp, params, cfg, db);
                        return;
                    }
                }
            }
        }

        // Otherwise multiloop closure
        let rt = REV_PAIR[t1 as usize];
        if cfg.dangles == 1 {
            let base = params.ml_closing
                + params.ml_intern
                + if rt > 2 { params.terminal_au } else { 0 };
            let s3 = seq[i + 1] as usize;
            let s5 = seq[j - 1] as usize;
            if base + dp.fm2[(i + 1) * stride + (j - 1)] == target {
                bt_fm2(i + 1, j - 1, dp, params, cfg, db);
                return;
            }
            if i + 2 < j - 1 {
                if base
                    + dp.fm2[(i + 2) * stride + (j - 1)]
                    + params.dangle3[rt as usize][s3]
                    + params.ml_base
                    == target
                {
                    bt_fm2(i + 2, j - 1, dp, params, cfg, db);
                    return;
                }
                if base
                    + dp.fm2[(i + 1) * stride + (j - 2)]
                    + params.dangle5[rt as usize][s5]
                    + params.ml_base
                    == target
                {
                    bt_fm2(i + 1, j - 2, dp, params, cfg, db);
                    return;
                }
                if i + 2 < j - 2
                    && base
                        + dp.fm2[(i + 2) * stride + (j - 2)]
                        + params.mismatch_m[rt as usize][s5][s3]
                        + 2 * params.ml_base
                        == target
                {
                    bt_fm2(i + 2, j - 2, dp, params, cfg, db);
                    return;
                }
            }
        } else {
            let _ = n;
            bt_fm2(i + 1, j - 1, dp, params, cfg, db);
        }
    }

    fn bt_fm2(
        i: usize,
        j: usize,
        dp: &MfeDp,
        params: &EnergyParams,
        cfg: &FoldConfig,
        db: &mut [u8],
    ) {
        let stride = dp.stride;
        let target = dp.fm2[i * stride + j];
        let k_start = i + TURN + 1;
        let k_end = j.saturating_sub(TURN + 1);
        for k in k_start..k_end {
            let l = dp.fm[i * stride + k];
            let r = dp.fm1[(k + 1) * stride + j];
            if l < INF && r < INF && l + r == target {
                bt_fm(i, k, dp, params, cfg, db);
                bt_fm1(k + 1, j, dp, params, cfg, db);
                return;
            }
        }
    }

    fn bt_fm(
        i: usize,
        j: usize,
        dp: &MfeDp,
        params: &EnergyParams,
        cfg: &FoldConfig,
        db: &mut [u8],
    ) {
        let stride = dp.stride;
        let target = dp.fm[i * stride + j];
        if dp.fm1[i * stride + j] == target {
            bt_fm1(i, j, dp, params, cfg, db);
            return;
        }
        if i + 1 < j && dp.fm[(i + 1) * stride + j] + params.ml_base == target {
            bt_fm(i + 1, j, dp, params, cfg, db);
            return;
        }
        if dp.fm2[i * stride + j] == target {
            bt_fm2(i, j, dp, params, cfg, db);
            return;
        }
    }

    fn bt_fm1(
        i: usize,
        mut j: usize,
        dp: &MfeDp,
        params: &EnergyParams,
        cfg: &FoldConfig,
        db: &mut [u8],
    ) {
        let n = dp.n;
        let stride = dp.stride;
        let seq = &dp.seq;
        while j > i + TURN {
            let target = dp.fm1[i * stride + j];
            if dp.fm1[i * stride + (j - 1)] < INF
                && dp.fm1[i * stride + (j - 1)] + params.ml_base == target
            {
                j -= 1;
                continue;
            }
            if cfg.dangles == 1 {
                let t = pair_type(seq[i], seq[j], cfg.no_gu);
                if t != 0 && dp.c_use[i * stride + j] < INF {
                    let e = dp.c_use[i * stride + j]
                        + params.ml_intern
                        + if t > 2 { params.terminal_au } else { 0 };
                    if e == target {
                        bt_pair(i, j, cfg.no_lp, dp, params, cfg, db);
                        return;
                    }
                }
                if i + 1 + TURN < j {
                    let t5 = pair_type(seq[i + 1], seq[j], cfg.no_gu);
                    if t5 != 0 && dp.c_use[(i + 1) * stride + j] < INF {
                        let e = dp.c_use[(i + 1) * stride + j]
                            + params.ml_intern
                            + if t5 > 2 { params.terminal_au } else { 0 }
                            + params.dangle5[t5 as usize][seq[i] as usize]
                            + params.ml_base;
                        if e == target {
                            bt_pair(i + 1, j, cfg.no_lp, dp, params, cfg, db);
                            return;
                        }
                    }
                }
                if i + TURN < j - 1 {
                    let t3 = pair_type(seq[i], seq[j - 1], cfg.no_gu);
                    if t3 != 0 && dp.c_use[i * stride + (j - 1)] < INF {
                        let e = dp.c_use[i * stride + (j - 1)]
                            + params.ml_intern
                            + if t3 > 2 { params.terminal_au } else { 0 }
                            + params.dangle3[t3 as usize][seq[j] as usize]
                            + params.ml_base;
                        if e == target {
                            bt_pair(i, j - 1, cfg.no_lp, dp, params, cfg, db);
                            return;
                        }
                    }
                }
                if i + 1 + TURN < j - 1 {
                    let tm = pair_type(seq[i + 1], seq[j - 1], cfg.no_gu);
                    if tm != 0 && dp.c_use[(i + 1) * stride + (j - 1)] < INF {
                        let e = dp.c_use[(i + 1) * stride + (j - 1)]
                            + params.ml_intern
                            + if tm > 2 { params.terminal_au } else { 0 }
                            + params.mismatch_m[tm as usize][seq[i] as usize][seq[j] as usize]
                            + 2 * params.ml_base;
                        if e == target {
                            bt_pair(i + 1, j - 1, cfg.no_lp, dp, params, cfg, db);
                            return;
                        }
                    }
                }
                return;
            } else {
                let t = pair_type(seq[i], seq[j], cfg.no_gu);
                if t != 0 && dp.c_use[i * stride + j] < INF {
                    let s5 = if i > 0 { seq[i - 1] } else if cfg.circ { seq[n - 1] } else { 0 };
                    let s3 = if j + 1 < n { seq[j + 1] } else if cfg.circ { seq[0] } else { 0 };
                    let e = dp.c_use[i * stride + j] + params.e_ml_stem_d02(t, s5, s3, cfg.dangles);
                    if e == target {
                        bt_pair(i, j, cfg.no_lp, dp, params, cfg, db);
                        return;
                    }
                }
                j -= 1;
            }
        }
    }

    if cfg.circ {
        match dp.circ_kind {
            0 => {}
            1 => bt_pair(dp.circ_p1, dp.circ_q1, cfg.no_lp, dp, params, cfg, &mut db),
            2 => {
                let must = cfg.no_lp && ((dp.circ_p2 - dp.circ_q1 - 1) + (n - 1 - dp.circ_q2) + dp.circ_p1 > 0);
                bt_pair(dp.circ_p1, dp.circ_q1, must, dp, params, cfg, &mut db);
                bt_pair(dp.circ_p2, dp.circ_q2, must, dp, params, cfg, &mut db);
            }
            3 => {
                bt_fm(0, dp.circ_p1, dp, params, cfg, &mut db);
                bt_fm2(dp.circ_p1 + 1, n - 1, dp, params, cfg, &mut db);
            }
            _ => {}
        }
        return String::from_utf8(db).unwrap();
    }

    // Linear exterior traceback from j = n - 1 down to 0
    let mut j = n - 1;
    let stride = dp.stride;
    let seq = &dp.seq;
    loop {
        if j == 0 {
            break;
        }
        let target = dp.f[j];
        if dp.f[j - 1] == target {
            j -= 1;
            continue;
        }
        let mut found = false;
        if cfg.dangles == 1 {
            for i in 0..j {
                if j >= i + TURN + 1 {
                    let t = pair_type(seq[i], seq[j], cfg.no_gu);
                    if t != 0 && dp.c_use[i * stride + j] < INF {
                        let cv = dp.c_use[i * stride + j];
                        let prev = if i > 0 { dp.f[i - 1] } else { 0 };
                        let tau = if t > 2 { params.terminal_au } else { 0 };
                        if prev + cv + tau == target {
                            bt_pair(i, j, cfg.no_lp, dp, params, cfg, &mut db);
                            if i == 0 { return String::from_utf8(db).unwrap(); }
                            j = i - 1;
                            found = true;
                            break;
                        }
                        if i >= 1 {
                            let prev2 = if i >= 2 { dp.f[i - 2] } else { 0 };
                            if prev2 + cv + tau + params.dangle5[t as usize][seq[i - 1] as usize] == target {
                                bt_pair(i, j, cfg.no_lp, dp, params, cfg, &mut db);
                                if i <= 1 { return String::from_utf8(db).unwrap(); }
                                j = i - 2;
                                found = true;
                                break;
                            }
                        }
                    }
                }
                if j >= i + TURN + 2 {
                    let t = pair_type(seq[i], seq[j - 1], cfg.no_gu);
                    if t != 0 && dp.c_use[i * stride + (j - 1)] < INF {
                        let cv = dp.c_use[i * stride + (j - 1)];
                        let prev = if i > 0 { dp.f[i - 1] } else { 0 };
                        let tau = if t > 2 { params.terminal_au } else { 0 };
                        if prev + cv + tau + params.dangle3[t as usize][seq[j] as usize] == target {
                            bt_pair(i, j - 1, cfg.no_lp, dp, params, cfg, &mut db);
                            if i == 0 { return String::from_utf8(db).unwrap(); }
                            j = i - 1;
                            found = true;
                            break;
                        }
                        if i >= 1 {
                            let prev2 = if i >= 2 { dp.f[i - 2] } else { 0 };
                            if prev2 + cv + tau + params.mismatch_ext[t as usize][seq[i - 1] as usize][seq[j] as usize] == target {
                                bt_pair(i, j - 1, cfg.no_lp, dp, params, cfg, &mut db);
                                if i <= 1 { return String::from_utf8(db).unwrap(); }
                                j = i - 2;
                                found = true;
                                break;
                            }
                        }
                    }
                }
            }
        } else {
            let s3 = if j + 1 < n { seq[j + 1] } else { 0 };
            let i_lim = j.saturating_sub(TURN);
            for i in 0..i_lim {
                let t = pair_type(seq[i], seq[j], cfg.no_gu);
                if t != 0 && dp.c_use[i * stride + j] < INF {
                    let s5 = if i > 0 { seq[i - 1] } else { 0 };
                    let prev = if i > 0 { dp.f[i - 1] } else { 0 };
                    let e = prev + dp.c_use[i * stride + j] + params.e_ext_stem_d02(t, s5, s3, cfg.dangles);
                    if e == target {
                        bt_pair(i, j, cfg.no_lp, dp, params, cfg, &mut db);
                        if i == 0 {
                            return String::from_utf8(db).unwrap();
                        }
                        j = i - 1;
                        found = true;
                        break;
                    }
                }
            }
        }
        if !found {
            break;
        }
    }

    String::from_utf8(db).unwrap()
}

pub fn fold_mfe(
    seq_str: &str,
    params: &EnergyParams,
    cfg: &FoldConfig,
    intra_threads: usize,
) -> FoldResult {
    let dp = compute_mfe_dp(seq_str, params, cfg, intra_threads);
    let structure = traceback(&dp, params, cfg);
    FoldResult {
        energy_dcal: dp.energy_dcal,
        structure,
    }
}
