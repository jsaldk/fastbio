use std::sync::atomic::{AtomicUsize, Ordering};

use crate::params::{encode_seq_into, pair_type, EnergyParams, FoldConfig, MAXLOOP, REV_PAIR, TURN};
use crate::simd::{get_ops, SimdOps, INF};

#[derive(Clone, Debug)]
pub struct FoldResult {
    pub energy_dcal: i32,
    pub structure: String,
}

/// Reusable DP scratch workspace to avoid per-sequence allocations in batch folding.
#[derive(Default)]
pub struct MfeWorkspace {
    pub seq: Vec<u8>,
    pub c: Vec<i32>,
    pub c_use: Vec<i32>,
    pub c_mmi: Vec<i32>,
    pub fm: Vec<i32>,
    pub fm1: Vec<i32>,
    pub fm1_t: Vec<i32>,
    pub fm2: Vec<i32>,
    pub f: Vec<i32>,
}

impl MfeWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline(always)]
    fn prepare(&mut self, n: usize, stride: usize, need_c_use: bool) {
        let total = n * stride;
        let fill_inf = |v: &mut Vec<i32>, len: usize| {
            if v.len() < len {
                v.resize(len, INF);
            }
            v[..len].fill(INF);
        };
        fill_inf(&mut self.c, total);
        if need_c_use {
            fill_inf(&mut self.c_use, total);
        }
        fill_inf(&mut self.c_mmi, total);
        fill_inf(&mut self.fm, total);
        fill_inf(&mut self.fm1, total);
        fill_inf(&mut self.fm1_t, total);
        fill_inf(&mut self.fm2, total);
        if self.f.len() < n {
            self.f.resize(n, 0);
        } else {
            self.f[..n].fill(0);
        }
    }
}

/// Complete DP matrices returned when needed by traceback or debugging.
pub struct MfeDp {
    pub n: usize,
    pub stride: usize,
    pub seq: Vec<u8>,
    pub c: Vec<i32>,
    pub c_use: Vec<i32>,
    pub fm: Vec<i32>,
    pub fm1: Vec<i32>,
    pub fm2: Vec<i32>,
    pub f: Vec<i32>,
    pub energy_dcal: i32,
    pub circ_kind: u8,
    pub circ_p1: usize,
    pub circ_q1: usize,
    pub circ_p2: usize,
    pub circ_q2: usize,
}

#[derive(Clone, Copy)]
struct CircMeta {
    kind: u8,
    p1: usize,
    q1: usize,
    p2: usize,
    q2: usize,
}

#[inline(always)]
fn can_close_loop(t: u8, no_closing_gu: bool) -> bool {
    t != 0 && !(no_closing_gu && (t == 3 || t == 4))
}

#[inline(always)]
fn span_allowed(i: usize, j: usize, max_bp_span: i32) -> bool {
    max_bp_span < 0 || (j - i + 1) as i32 <= max_bp_span
}

/// Evaluate best stack, bulge, special internal loops, and SIMD generic internal loops.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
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
    ops: &SimdOps,
) -> (i32, i32) {
    let span = j - i;
    let mut best_stack = INF;

    // 0) Stack: (i+1, j-1) — always reads c_all (allows 2-bp stem in --noLP).
    if span >= TURN + 3 {
        let p = i + 1;
        let q = j - 1;
        let inner = c_all[p * stride + q];
        if inner < INF {
            let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
            if t2 != 0 {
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
    let t1_au = if t1 > 2 { params.terminal_au } else { 0 };
    let no_gu = cfg.no_gu;
    let no_closing_gu = cfg.no_closing_gu;

    // 1) Left bulges: u1 = 1..=max_u, u2 = 0 (p = i + 1 + u1, q = j - 1)
    {
        let q = j - 1;
        let sb = seq[q];
        let mut p = i + 2;
        let mut idx = p * stride + q;
        for u1 in 1..=max_u {
            let inner = c_use[idx];
            if inner < INF {
                let t2 = pair_type(seq[p], sb, no_gu);
                if can_close_loop(t2, no_closing_gu) {
                    let e = if u1 == 1 {
                        params.bulge[1] + params.stack[t1 as usize][t2 as usize] + inner
                    } else {
                        params.bulge[u1]
                            + t1_au
                            + if t2 > 2 { params.terminal_au } else { 0 }
                            + inner
                    };
                    if e < best {
                        best = e;
                    }
                }
            }
            p += 1;
            idx += stride;
        }
    }

    // 2) Right bulges: u1 = 0, u2 = 1..=max_u (p = i + 1, q = j - 1 - u2)
    {
        let p = i + 1;
        let sa = seq[p];
        let row_p = &c_use[p * stride..];
        let mut q = j - 2;
        for u2 in 1..=max_u {
            let inner = row_p[q];
            if inner < INF {
                let t2 = pair_type(sa, seq[q], no_gu);
                if can_close_loop(t2, no_closing_gu) {
                    let e = if u2 == 1 {
                        params.bulge[1] + params.stack[t1 as usize][t2 as usize] + inner
                    } else {
                        params.bulge[u2]
                            + t1_au
                            + if t2 > 2 { params.terminal_au } else { 0 }
                            + inner
                    };
                    if e < best {
                        best = e;
                    }
                }
            }
            q = q.wrapping_sub(1);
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
            let inner = row_p[q];
            if inner < INF {
                let t2 = pair_type(sa, seq[q], no_gu);
                if can_close_loop(t2, no_closing_gu) {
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
            let inner = row_p[q];
            if inner < INF {
                let t2 = pair_type(sa, seq[q], no_gu);
                if can_close_loop(t2, no_closing_gu) {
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
            let s_p1 = s_i1 as usize;
            let mut q = j - 4;
            for u2 in 3..=(max_u - 1) {
                let inner = row_p[q];
                if inner < INF {
                    let t2 = pair_type(sa, seq[q], no_gu);
                    if can_close_loop(t2, no_closing_gu) {
                        let rt2 = REV_PAIR[t2 as usize] as usize;
                        let e = params.size_ninio_rev[32 + (30 - u2)]
                            + mm_out
                            + params.mismatch_1ni[rt2][seq[q + 1] as usize][s_p1]
                            + inner;
                        if e < best {
                            best = e;
                        }
                    }
                }
                q = q.wrapping_sub(1);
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
            let inner = c_use[p * stride + q];
            if inner < INF {
                let t2 = pair_type(seq[p], sb, no_gu);
                if can_close_loop(t2, no_closing_gu) {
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
            let s_q1 = s_j1 as usize;
            let mut p = i + 4;
            let mut idx = p * stride + q;
            for u1 in 3..=(max_u - 1) {
                let inner = c_use[idx];
                if inner < INF {
                    let t2 = pair_type(seq[p], sb, no_gu);
                    if can_close_loop(t2, no_closing_gu) {
                        let rt2 = REV_PAIR[t2 as usize] as usize;
                        let e = params.size_ninio_rev[u1 * 32 + 29]
                            + mm_out
                            + params.mismatch_1ni[rt2][s_q1][seq[p - 1] as usize]
                            + inner;
                        if e < best {
                            best = e;
                        }
                    }
                }
                p += 1;
                idx += stride;
            }
        }
    }

    // 5) 2x2, 2x3, 3x2
    if max_u >= 4 {
        let p = i + 3;
        let q = j - 3;
        let inner = c_use[p * stride + q];
        if inner < INF {
            let t2 = pair_type(seq[p], seq[q], no_gu);
            if can_close_loop(t2, no_closing_gu) {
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
        // 2x3
        {
            let p = i + 3;
            let q = j - 4;
            let inner = c_use[p * stride + q];
            if inner < INF {
                let t2 = pair_type(seq[p], seq[q], no_gu);
                if can_close_loop(t2, no_closing_gu) {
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
        // 3x2
        {
            let p = i + 4;
            let q = j - 3;
            let inner = c_use[p * stride + q];
            if inner < INF {
                let t2 = pair_type(seq[p], seq[q], no_gu);
                if can_close_loop(t2, no_closing_gu) {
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

    // 6) Generic internal loops: u1 >= 2, u2 >= 2, 6 <= u1+u2 <= 30 (SIMD)
    if max_u >= 6 {
        let gen_min = unsafe {
            (ops.int_generic_min_i32)(
                c_mmi.as_ptr(),
                stride as i32,
                params.size_ninio_rev.as_ptr(),
                i as i32,
                j as i32,
            )
        };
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
#[allow(clippy::too_many_arguments)]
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
    ops: &SimdOps,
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
        let cu_read: &[i32] = if cfg.no_lp { c_use } else { c };
        let (best_stack, best_int) =
            compute_best_internal(seq, i, j, t, params, cfg, c, cu_read, c_mmi, stride, ops);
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
                if m < INF {
                    base + m
                } else {
                    INF
                }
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
        let cuse_ij = if cfg.no_lp {
            c_use[idx] = best_stack;
            best_stack
        } else {
            cij
        };
        c[idx] = cij;
        if cuse_ij < INF && can_close_loop(t, cfg.no_closing_gu) && i > 0 && j + 1 < n {
            let rt = REV_PAIR[t as usize] as usize;
            c_mmi[idx] = cuse_ij + params.mismatch_i[rt][seq[j + 1] as usize][seq[i - 1] as usize];
        } else {
            c_mmi[idx] = INF;
        }
    }

    let mut f1 = if j > i {
        let prev = fm1[idx - 1];
        if prev < INF {
            prev + params.ml_base
        } else {
            INF
        }
    } else {
        INF
    };
    let cu_read: &[i32] = if cfg.no_lp { c_use } else { c };
    if cfg.dangles == 1 {
        if t != 0 && cu_read[idx] < INF {
            let e = cu_read[idx] + params.ml_intern + if t > 2 { params.terminal_au } else { 0 };
            if e < f1 {
                f1 = e;
            }
        }
        if i + 1 + TURN < j {
            let cv = cu_read[(i + 1) * stride + j];
            if cv < INF {
                let t5 = pair_type(seq[i + 1], seq[j], cfg.no_gu);
                if t5 != 0 {
                    let e = cv
                        + params.ml_intern
                        + if t5 > 2 { params.terminal_au } else { 0 }
                        + params.dangle5[t5 as usize][seq[i] as usize]
                        + params.ml_base;
                    if e < f1 {
                        f1 = e;
                    }
                }
            }
        }
        if i + TURN < j - 1 {
            let cv = cu_read[i * stride + (j - 1)];
            if cv < INF {
                let t3 = pair_type(seq[i], seq[j - 1], cfg.no_gu);
                if t3 != 0 {
                    let e = cv
                        + params.ml_intern
                        + if t3 > 2 { params.terminal_au } else { 0 }
                        + params.dangle3[t3 as usize][seq[j] as usize]
                        + params.ml_base;
                    if e < f1 {
                        f1 = e;
                    }
                }
            }
        }
        if i + 1 + TURN < j - 1 {
            let cv = cu_read[(i + 1) * stride + (j - 1)];
            if cv < INF {
                let tm = pair_type(seq[i + 1], seq[j - 1], cfg.no_gu);
                if tm != 0 {
                    let e = cv
                        + params.ml_intern
                        + if tm > 2 { params.terminal_au } else { 0 }
                        + params.mismatch_m[tm as usize][seq[i] as usize][seq[j] as usize]
                        + 2 * params.ml_base;
                    if e < f1 {
                        f1 = e;
                    }
                }
            }
        }
    } else if t != 0 && cu_read[idx] < INF {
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
        let e = cu_read[idx] + params.e_ml_stem_d02(t, s5, s3, cfg.dangles);
        if e < f1 {
            f1 = e;
        }
    }
    fm1[idx] = f1;
    fm1_t[j * stride + i] = f1;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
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
    ops: &SimdOps,
) {
    compute_c_and_fm1(
        i, j, n, stride, seq, params, cfg, c, c_use, c_mmi, fm1, fm1_t, fm2, ops,
    );
    let idx = i * stride + j;
    let split = if j > i + 2 * (TURN + 1) {
        let k_start = i + TURN + 1;
        let k_end = j - TURN - 1;
        if k_end > k_start {
            let len = k_end - k_start;
            unsafe {
                (ops.min_add_i32)(
                    fm.as_ptr().add(i * stride + k_start),
                    fm1_t.as_ptr().add(j * stride + k_start + 1),
                    len as i32,
                )
            }
        } else {
            INF
        }
    } else {
        INF
    };
    fm2[idx] = split;

    let mut fm_ij = fm1[idx].min(split);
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

#[allow(clippy::too_many_arguments)]
fn fill_range_4col(
    i: usize,
    j_start: usize,
    j_end: usize,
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
    ops: &SimdOps,
) {
    let mut j = j_start;
    let row_i = i * stride;
    let row_i1 = (i + 1) * stride;
    let k_start = i + TURN + 1;
    let ml_base = params.ml_base;
    while j + 4 <= j_end {
        for jj in j..j + 4 {
            compute_c_and_fm1(
                i, jj, n, stride, seq, params, cfg, c, c_use, c_mmi, fm1, fm1_t, fm2, ops,
            );
        }
        let k_end0 = j.saturating_sub(TURN + 1);
        if k_end0 > k_start {
            let cl = k_end0 - k_start;
            let mut sp = [INF; 4];
            unsafe {
                let rfm = fm.as_ptr().add(row_i + k_start);
                let b0 = fm1_t.as_ptr().add(j * stride + k_start + 1);
                let b1 = fm1_t.as_ptr().add((j + 1) * stride + k_start + 1);
                let b2 = fm1_t.as_ptr().add((j + 2) * stride + k_start + 1);
                let b3 = fm1_t.as_ptr().add((j + 3) * stride + k_start + 1);
                (ops.min_add4_i32)(rfm, b0, b1, b2, b3, cl as i32, sp.as_mut_ptr());
            }
            for (off, sp_v) in sp.iter_mut().enumerate() {
                let jj = j + off;
                let ke = jj - TURN - 1;
                let bj = jj * stride;
                for k in k_end0..ke {
                    let s = fm[row_i + k] + fm1_t[bj + k + 1];
                    if s < *sp_v {
                        *sp_v = s;
                    }
                }
                let idx = row_i + jj;
                fm2[idx] = *sp_v;
                let mut fv = fm1[idx].min(*sp_v);
                let dn = fm[row_i1 + jj];
                if dn < INF {
                    let v = dn + ml_base;
                    if v < fv {
                        fv = v;
                    }
                }
                fm[idx] = fv;
            }
        } else {
            for jj in j..j + 4 {
                let k_end = jj.saturating_sub(TURN + 1);
                let sp = if k_end > k_start {
                    let len = k_end - k_start;
                    unsafe {
                        (ops.min_add_i32)(
                            fm.as_ptr().add(row_i + k_start),
                            fm1_t.as_ptr().add(jj * stride + k_start + 1),
                            len as i32,
                        )
                    }
                } else {
                    INF
                };
                let idx = row_i + jj;
                fm2[idx] = sp;
                let mut fv = fm1[idx].min(sp);
                let dn = fm[row_i1 + jj];
                if dn < INF {
                    let v = dn + ml_base;
                    if v < fv {
                        fv = v;
                    }
                }
                fm[idx] = fv;
            }
        }
        j += 4;
    }
    while j < j_end {
        compute_cell(
            i, j, n, stride, seq, params, cfg, c, c_use, c_mmi, fm, fm1, fm1_t, fm2, ops,
        );
        j += 1;
    }
}

#[allow(clippy::too_many_arguments)]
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
    ops: &SimdOps,
) {
    if n <= TURN + 1 {
        return;
    }
    for i in (0..(n - TURN - 1)).rev() {
        fill_range_4col(
            i,
            i + TURN + 1,
            n,
            n,
            stride,
            seq,
            params,
            cfg,
            c,
            c_use,
            c_mmi,
            fm,
            fm1,
            fm1_t,
            fm2,
            ops,
        );
    }
}

/// Persistent sense-reversing barrier so tiled parallel DP spawns OS threads ONCE per sequence.
struct SpinBarrier {
    target: usize,
    arrived: AtomicUsize,
    generation: AtomicUsize,
}

impl SpinBarrier {
    fn new(target: usize) -> Self {
        Self {
            target,
            arrived: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn wait(&self) {
        let gen = self.generation.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.target {
            self.arrived.store(0, Ordering::Release);
            self.generation.fetch_add(1, Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.generation.load(Ordering::Acquire) == gen {
                spins += 1;
                if spins < 256 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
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
    ops: &SimdOps,
) {
    const TILE: usize = 32;
    let nt = n.div_ceil(TILE);
    let n_workers = threads.min(nt);
    if n_workers <= 1 {
        fill_dp_sequential(n, stride, seq, params, cfg, c, c_use, c_mmi, fm, fm1, fm1_t, fm2, ops);
        return;
    }

    #[derive(Clone, Copy)]
    struct SyncPtr(*mut i32);
    impl SyncPtr {
        #[inline(always)]
        unsafe fn as_slice_mut(self, len: usize) -> &'static mut [i32] {
            if len == 0 {
                &mut []
            } else {
                std::slice::from_raw_parts_mut(self.0, len)
            }
        }
    }
    unsafe impl Send for SyncPtr {}
    unsafe impl Sync for SyncPtr {}

    let total_elems = n * stride;
    let cu_len = if cfg.no_lp { total_elems } else { 0 };
    let p_c = SyncPtr(c.as_mut_ptr());
    let p_cu = SyncPtr(c_use.as_mut_ptr());
    let p_cm = SyncPtr(c_mmi.as_mut_ptr());
    let p_fm = SyncPtr(fm.as_mut_ptr());
    let p_fm1 = SyncPtr(fm1.as_mut_ptr());
    let p_fm1t = SyncPtr(fm1_t.as_mut_ptr());
    let p_fm2 = SyncPtr(fm2.as_mut_ptr());

    let barrier = SpinBarrier::new(n_workers);

    std::thread::scope(|s| {
        for tid in 0..n_workers {
            let barrier_ref = &barrier;
            s.spawn(move || {
                // SAFETY: tiles (ti, ti + d) on diagonal d write strictly disjoint (i, j) and (j, i) ranges,
                // and read only cells from strictly smaller diagonals d' < d completed before the barrier.
                let c_s = unsafe { p_c.as_slice_mut(total_elems) };
                let cu_s = unsafe { p_cu.as_slice_mut(cu_len) };
                let cm_s = unsafe { p_cm.as_slice_mut(total_elems) };
                let fm_s = unsafe { p_fm.as_slice_mut(total_elems) };
                let fm1_s = unsafe { p_fm1.as_slice_mut(total_elems) };
                let fm1t_s = unsafe { p_fm1t.as_slice_mut(total_elems) };
                let fm2_s = unsafe { p_fm2.as_slice_mut(total_elems) };

                for d in 0..nt {
                    let num_tiles = nt - d;
                    let mut ti = tid;
                    while ti < num_tiles {
                        let tj = ti + d;
                        let i_lo = ti * TILE;
                        let i_hi = ((ti + 1) * TILE).min(n);
                        let j_lo = tj * TILE;
                        let j_hi = ((tj + 1) * TILE).min(n);
                        for i in (i_lo..i_hi).rev() {
                            let jj_start = j_lo.max(i + TURN + 1);
                            if jj_start >= j_hi {
                                continue;
                            }
                            fill_range_4col(
                                i, jj_start, j_hi, n, stride, seq, params, cfg, c_s, cu_s, cm_s,
                                fm_s, fm1_s, fm1t_s, fm2_s, ops,
                            );
                        }
                        ti += n_workers;
                    }
                    barrier_ref.wait();
                }
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn fill_exterior(
    n: usize,
    stride: usize,
    seq: &[u8],
    c_use: &[i32],
    fm: &[i32],
    fm2: &[i32],
    f: &mut [i32],
    params: &EnergyParams,
    cfg: &FoldConfig,
) -> (i32, CircMeta) {
    let mut energy_dcal = 0i32;
    let mut meta = CircMeta {
        kind: 0,
        p1: 0,
        q1: 0,
        p2: 0,
        q2: 0,
    };

    if !cfg.circ {
        for j in 0..n {
            let mut best = if j > 0 { f[j - 1] } else { 0 };
            if cfg.dangles == 1 {
                for i in 0..j {
                    if j > i + TURN {
                        let cv = c_use[i * stride + j];
                        if cv < INF {
                            let t = pair_type(seq[i], seq[j], cfg.no_gu);
                            if t != 0 {
                                let prev = if i > 0 { f[i - 1] } else { 0 };
                                let tau = if t > 2 { params.terminal_au } else { 0 };
                                let e = prev + cv + tau;
                                if e < best {
                                    best = e;
                                }
                                if i >= 1 {
                                    let prev2 = if i >= 2 { f[i - 2] } else { 0 };
                                    let e5 = prev2
                                        + cv
                                        + tau
                                        + params.dangle5[t as usize][seq[i - 1] as usize];
                                    if e5 < best {
                                        best = e5;
                                    }
                                }
                            }
                        }
                    }
                    if j >= i + TURN + 2 {
                        let cv = c_use[i * stride + (j - 1)];
                        if cv < INF {
                            let t = pair_type(seq[i], seq[j - 1], cfg.no_gu);
                            if t != 0 {
                                let prev = if i > 0 { f[i - 1] } else { 0 };
                                let tau = if t > 2 { params.terminal_au } else { 0 };
                                let e3 = prev
                                    + cv
                                    + tau
                                    + params.dangle3[t as usize][seq[j] as usize];
                                if e3 < best {
                                    best = e3;
                                }
                                if i >= 1 {
                                    let prev2 = if i >= 2 { f[i - 2] } else { 0 };
                                    let em = prev2
                                        + cv
                                        + tau
                                        + params.mismatch_ext[t as usize][seq[i - 1] as usize]
                                            [seq[j] as usize];
                                    if em < best {
                                        best = em;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                let s3 = if j + 1 < n { seq[j + 1] } else { 0 };
                let i_lim = j.saturating_sub(TURN);
                let mut idx = j;
                for i in 0..i_lim {
                    let cv = c_use[idx];
                    if cv < INF {
                        let t = pair_type(seq[i], seq[j], cfg.no_gu);
                        if t != 0 {
                            let s5 = if i > 0 { seq[i - 1] } else { 0 };
                            let prev = if i > 0 { f[i - 1] } else { 0 };
                            let e = prev + cv + params.e_ext_stem_d02(t, s5, s3, cfg.dangles);
                            if e < best {
                                best = e;
                            }
                        }
                    }
                    idx += stride;
                }
            }
            f[j] = best;
        }
        energy_dcal = if n > 0 { f[n - 1] } else { 0 };
    } else if n >= TURN + 2 {
        for p in 0..n {
            for q in (p + TURN + 1)..n {
                let cv = c_use[p * stride + q];
                if cv >= INF || n - (q - p + 1) < TURN {
                    continue;
                }
                let t = pair_type(seq[p], seq[q], cfg.no_gu);
                if !can_close_loop(t, cfg.no_closing_gu) {
                    continue;
                }
                let rt = REV_PAIR[t as usize];
                let e = cv + params.e_hairpin_circ(seq, p, q, rt, cfg.no_tetra);
                if e < energy_dcal {
                    energy_dcal = e;
                    meta = CircMeta {
                        kind: 1,
                        p1: p,
                        q1: q,
                        p2: 0,
                        q2: 0,
                    };
                }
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
                    let cv1 = c_use[p1 * stride + q1];
                    if cv1 >= INF {
                        continue;
                    }
                    let t1 = pair_type(seq[p1], seq[q1], cfg.no_gu);
                    let rt1 = REV_PAIR[t1 as usize];
                    let p2_lo = q1 + 1;
                    let p2_hi = (q1 + 1 + max_u1).min(q2.saturating_sub(TURN + 1));
                    if p2_lo > p2_hi {
                        continue;
                    }
                    for p2 in p2_lo..=p2_hi {
                        let cv2 = c_use[p2 * stride + q2];
                        if cv2 >= INF {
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
                            meta = CircMeta {
                                kind: 2,
                                p1,
                                q1,
                                p2,
                                q2,
                            };
                        }
                    }
                }
            }
        }
        for k in (TURN + 1)..(n.saturating_sub(2 * (TURN + 1))) {
            let l = fm[k];
            let r = fm2[(k + 1) * stride + (n - 1)];
            if l < INF && r < INF {
                let e = params.ml_closing + l + r;
                if e < energy_dcal {
                    energy_dcal = e;
                    meta = CircMeta {
                        kind: 3,
                        p1: k,
                        q1: 0,
                        p2: 0,
                        q2: 0,
                    };
                }
            }
        }
    }

    (energy_dcal, meta)
}

#[allow(clippy::too_many_arguments)]
fn traceback_slices(
    n: usize,
    stride: usize,
    seq: &[u8],
    c: &[i32],
    c_use: &[i32],
    fm: &[i32],
    fm1: &[i32],
    fm2: &[i32],
    f: &[i32],
    energy_dcal: i32,
    meta: CircMeta,
    params: &EnergyParams,
    cfg: &FoldConfig,
) -> String {
    let mut db = vec![b'.'; n];
    if n < TURN + 2 || (energy_dcal >= 0 && !cfg.circ && f[n - 1] == 0) {
        return String::from_utf8(db).unwrap();
    }

    struct BtCtx<'a> {
        n: usize,
        stride: usize,
        seq: &'a [u8],
        c: &'a [i32],
        c_use: &'a [i32],
        fm: &'a [i32],
        fm1: &'a [i32],
        fm2: &'a [i32],
        params: &'a EnergyParams,
        cfg: &'a FoldConfig,
    }

    fn bt_pair(i: usize, j: usize, must_stack: bool, ctx: &BtCtx<'_>, db: &mut [u8]) {
        db[i] = b'(';
        db[j] = b')';
        let stride = ctx.stride;
        let seq = ctx.seq;
        let params = ctx.params;
        let cfg = ctx.cfg;
        let t1 = pair_type(seq[i], seq[j], cfg.no_gu);
        let target = if must_stack {
            ctx.c_use[i * stride + j]
        } else {
            ctx.c[i * stride + j]
        };

        if j - i >= TURN + 3 {
            let p = i + 1;
            let q = j - 1;
            let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
            if t2 != 0 {
                let inner = ctx.c[p * stride + q];
                if inner < INF && params.stack[t1 as usize][t2 as usize] + inner == target {
                    bt_pair(p, q, false, ctx, db);
                    return;
                }
            }
        }
        if must_stack {
            return;
        }
        if can_close_loop(t1, cfg.no_closing_gu)
            && params.e_hairpin(seq, i, j, t1, cfg.no_tetra) == target
        {
            return;
        }

        let max_u = ((j - i).saturating_sub(TURN + 3)).min(MAXLOOP);
        if can_close_loop(t1, cfg.no_closing_gu) {
            for u1 in 0..=max_u {
                let p = i + 1 + u1;
                for u2 in 0..=(max_u - u1) {
                    if u1 == 0 && u2 == 0 {
                        continue;
                    }
                    let q = j - 1 - u2;
                    let inner = ctx.c_use[p * stride + q];
                    if inner >= INF {
                        continue;
                    }
                    let t2 = pair_type(seq[p], seq[q], cfg.no_gu);
                    if !can_close_loop(t2, cfg.no_closing_gu) {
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
                        bt_pair(p, q, cfg.no_lp, ctx, db);
                        return;
                    }
                }
            }
        }

        let rt = REV_PAIR[t1 as usize];
        if cfg.dangles == 1 {
            let base = params.ml_closing
                + params.ml_intern
                + if rt > 2 { params.terminal_au } else { 0 };
            let s3 = seq[i + 1] as usize;
            let s5 = seq[j - 1] as usize;
            if base + ctx.fm2[(i + 1) * stride + (j - 1)] == target {
                bt_fm2(i + 1, j - 1, ctx, db);
                return;
            }
            if i + 2 < j - 1 {
                if base
                    + ctx.fm2[(i + 2) * stride + (j - 1)]
                    + params.dangle3[rt as usize][s3]
                    + params.ml_base
                    == target
                {
                    bt_fm2(i + 2, j - 1, ctx, db);
                    return;
                }
                if base
                    + ctx.fm2[(i + 1) * stride + (j - 2)]
                    + params.dangle5[rt as usize][s5]
                    + params.ml_base
                    == target
                {
                    bt_fm2(i + 1, j - 2, ctx, db);
                    return;
                }
                if i + 2 < j - 2
                    && base
                        + ctx.fm2[(i + 2) * stride + (j - 2)]
                        + params.mismatch_m[rt as usize][s5][s3]
                        + 2 * params.ml_base
                        == target
                {
                    bt_fm2(i + 2, j - 2, ctx, db);
                }
            }
        } else {
            bt_fm2(i + 1, j - 1, ctx, db);
        }
    }

    fn bt_fm2(i: usize, j: usize, ctx: &BtCtx<'_>, db: &mut [u8]) {
        let stride = ctx.stride;
        let target = ctx.fm2[i * stride + j];
        let k_start = i + TURN + 1;
        let k_end = j.saturating_sub(TURN + 1);
        for k in k_start..k_end {
            let l = ctx.fm[i * stride + k];
            let r = ctx.fm1[(k + 1) * stride + j];
            if l < INF && r < INF && l + r == target {
                bt_fm(i, k, ctx, db);
                bt_fm1(k + 1, j, ctx, db);
                return;
            }
        }
    }

    fn bt_fm(i: usize, j: usize, ctx: &BtCtx<'_>, db: &mut [u8]) {
        let stride = ctx.stride;
        let target = ctx.fm[i * stride + j];
        if ctx.fm1[i * stride + j] == target {
            bt_fm1(i, j, ctx, db);
            return;
        }
        if i + 1 < j && ctx.fm[(i + 1) * stride + j] + ctx.params.ml_base == target {
            bt_fm(i + 1, j, ctx, db);
            return;
        }
        if ctx.fm2[i * stride + j] == target {
            bt_fm2(i, j, ctx, db);
        }
    }

    fn bt_fm1(i: usize, mut j: usize, ctx: &BtCtx<'_>, db: &mut [u8]) {
        let n = ctx.n;
        let stride = ctx.stride;
        let seq = ctx.seq;
        let params = ctx.params;
        let cfg = ctx.cfg;
        while j > i + TURN {
            let target = ctx.fm1[i * stride + j];
            if ctx.fm1[i * stride + (j - 1)] < INF
                && ctx.fm1[i * stride + (j - 1)] + params.ml_base == target
            {
                j -= 1;
                continue;
            }
            if cfg.dangles == 1 {
                let t = pair_type(seq[i], seq[j], cfg.no_gu);
                if t != 0 && ctx.c_use[i * stride + j] < INF {
                    let e = ctx.c_use[i * stride + j]
                        + params.ml_intern
                        + if t > 2 { params.terminal_au } else { 0 };
                    if e == target {
                        bt_pair(i, j, cfg.no_lp, ctx, db);
                        return;
                    }
                }
                if i + 1 + TURN < j {
                    let t5 = pair_type(seq[i + 1], seq[j], cfg.no_gu);
                    if t5 != 0 && ctx.c_use[(i + 1) * stride + j] < INF {
                        let e = ctx.c_use[(i + 1) * stride + j]
                            + params.ml_intern
                            + if t5 > 2 { params.terminal_au } else { 0 }
                            + params.dangle5[t5 as usize][seq[i] as usize]
                            + params.ml_base;
                        if e == target {
                            bt_pair(i + 1, j, cfg.no_lp, ctx, db);
                            return;
                        }
                    }
                }
                if i + TURN < j - 1 {
                    let t3 = pair_type(seq[i], seq[j - 1], cfg.no_gu);
                    if t3 != 0 && ctx.c_use[i * stride + (j - 1)] < INF {
                        let e = ctx.c_use[i * stride + (j - 1)]
                            + params.ml_intern
                            + if t3 > 2 { params.terminal_au } else { 0 }
                            + params.dangle3[t3 as usize][seq[j] as usize]
                            + params.ml_base;
                        if e == target {
                            bt_pair(i, j - 1, cfg.no_lp, ctx, db);
                            return;
                        }
                    }
                }
                if i + 1 + TURN < j - 1 {
                    let tm = pair_type(seq[i + 1], seq[j - 1], cfg.no_gu);
                    if tm != 0 && ctx.c_use[(i + 1) * stride + (j - 1)] < INF {
                        let e = ctx.c_use[(i + 1) * stride + (j - 1)]
                            + params.ml_intern
                            + if tm > 2 { params.terminal_au } else { 0 }
                            + params.mismatch_m[tm as usize][seq[i] as usize][seq[j] as usize]
                            + 2 * params.ml_base;
                        if e == target {
                            bt_pair(i + 1, j - 1, cfg.no_lp, ctx, db);
                            return;
                        }
                    }
                }
                return;
            } else {
                let t = pair_type(seq[i], seq[j], cfg.no_gu);
                if t != 0 && ctx.c_use[i * stride + j] < INF {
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
                    let e = ctx.c_use[i * stride + j] + params.e_ml_stem_d02(t, s5, s3, cfg.dangles);
                    if e == target {
                        bt_pair(i, j, cfg.no_lp, ctx, db);
                        return;
                    }
                }
                j -= 1;
            }
        }
    }

    let ctx = BtCtx {
        n,
        stride,
        seq,
        c,
        c_use,
        fm,
        fm1,
        fm2,
        params,
        cfg,
    };

    if cfg.circ {
        match meta.kind {
            0 => {}
            1 => bt_pair(meta.p1, meta.q1, cfg.no_lp, &ctx, &mut db),
            2 => {
                let must = cfg.no_lp && ((meta.p2 - meta.q1 - 1) + (n - 1 - meta.q2) + meta.p1 > 0);
                bt_pair(meta.p1, meta.q1, must, &ctx, &mut db);
                bt_pair(meta.p2, meta.q2, must, &ctx, &mut db);
            }
            3 => {
                bt_fm(0, meta.p1, &ctx, &mut db);
                bt_fm2(meta.p1 + 1, n - 1, &ctx, &mut db);
            }
            _ => {}
        }
        return String::from_utf8(db).unwrap();
    }

    let mut j = n - 1;
    loop {
        if j == 0 {
            break;
        }
        let target = f[j];
        if f[j - 1] == target {
            j -= 1;
            continue;
        }
        let mut found = false;
        let mut next_j_opt = None;
        if cfg.dangles == 1 {
            for i in 0..j {
                if j > i + TURN {
                    let t = pair_type(seq[i], seq[j], cfg.no_gu);
                    if t != 0 && c_use[i * stride + j] < INF {
                        let cv = c_use[i * stride + j];
                        let prev = if i > 0 { f[i - 1] } else { 0 };
                        let tau = if t > 2 { params.terminal_au } else { 0 };
                        if prev + cv + tau == target {
                            bt_pair(i, j, cfg.no_lp, &ctx, &mut db);
                            if i == 0 {
                                return String::from_utf8(db).unwrap();
                            }
                            next_j_opt = Some(i - 1);
                            found = true;
                            break;
                        }
                        if i >= 1 {
                            let prev2 = if i >= 2 { f[i - 2] } else { 0 };
                            if prev2 + cv + tau + params.dangle5[t as usize][seq[i - 1] as usize]
                                == target
                            {
                                bt_pair(i, j, cfg.no_lp, &ctx, &mut db);
                                if i <= 1 {
                                    return String::from_utf8(db).unwrap();
                                }
                                next_j_opt = Some(i - 2);
                                found = true;
                                break;
                            }
                        }
                    }
                }
                if j >= i + TURN + 2 {
                    let t = pair_type(seq[i], seq[j - 1], cfg.no_gu);
                    if t != 0 && c_use[i * stride + (j - 1)] < INF {
                        let cv = c_use[i * stride + (j - 1)];
                        let prev = if i > 0 { f[i - 1] } else { 0 };
                        let tau = if t > 2 { params.terminal_au } else { 0 };
                        if prev + cv + tau + params.dangle3[t as usize][seq[j] as usize] == target {
                            bt_pair(i, j - 1, cfg.no_lp, &ctx, &mut db);
                            if i == 0 {
                                return String::from_utf8(db).unwrap();
                            }
                            next_j_opt = Some(i - 1);
                            found = true;
                            break;
                        }
                        if i >= 1 {
                            let prev2 = if i >= 2 { f[i - 2] } else { 0 };
                            if prev2
                                + cv
                                + tau
                                + params.mismatch_ext[t as usize][seq[i - 1] as usize]
                                    [seq[j] as usize]
                                == target
                            {
                                bt_pair(i, j - 1, cfg.no_lp, &ctx, &mut db);
                                if i <= 1 {
                                    return String::from_utf8(db).unwrap();
                                }
                                next_j_opt = Some(i - 2);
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
                let cv = c_use[i * stride + j];
                if cv < INF {
                    let t = pair_type(seq[i], seq[j], cfg.no_gu);
                    if t != 0 {
                        let s5 = if i > 0 { seq[i - 1] } else { 0 };
                        let prev = if i > 0 { f[i - 1] } else { 0 };
                        let e = prev + cv + params.e_ext_stem_d02(t, s5, s3, cfg.dangles);
                        if e == target {
                            bt_pair(i, j, cfg.no_lp, &ctx, &mut db);
                            if i == 0 {
                                return String::from_utf8(db).unwrap();
                            }
                            next_j_opt = Some(i - 1);
                            found = true;
                            break;
                        }
                    }
                }
            }
        }
        if let Some(next_j) = next_j_opt {
            j = next_j;
        }
        if !found {
            break;
        }
    }

    String::from_utf8(db).unwrap()
}

pub fn compute_mfe_dp(
    seq_str: &str,
    params: &EnergyParams,
    cfg: &FoldConfig,
    intra_threads: usize,
) -> MfeDp {
    let mut ws = MfeWorkspace::new();
    encode_seq_into(seq_str.as_bytes(), &mut ws.seq);
    let n = ws.seq.len();
    let stride = n.div_ceil(16) * 16;
    ws.prepare(n, stride, cfg.no_lp);
    let total = n * stride;
    let ops = get_ops();

    if n >= TURN + 2 {
        if intra_threads > 1 && n >= 600 {
            fill_dp_tiled_parallel(
                n,
                stride,
                &ws.seq,
                params,
                cfg,
                intra_threads,
                &mut ws.c[..total],
                if cfg.no_lp { &mut ws.c_use[..total] } else { &mut [] },
                &mut ws.c_mmi[..total],
                &mut ws.fm[..total],
                &mut ws.fm1[..total],
                &mut ws.fm1_t[..total],
                &mut ws.fm2[..total],
                ops,
            );
        } else {
            fill_dp_sequential(
                n,
                stride,
                &ws.seq,
                params,
                cfg,
                &mut ws.c[..total],
                if cfg.no_lp { &mut ws.c_use[..total] } else { &mut [] },
                &mut ws.c_mmi[..total],
                &mut ws.fm[..total],
                &mut ws.fm1[..total],
                &mut ws.fm1_t[..total],
                &mut ws.fm2[..total],
                ops,
            );
        }
    }

    let c_use_view: &[i32] = if cfg.no_lp { &ws.c_use[..total] } else { &ws.c[..total] };
    let (energy_dcal, meta) = fill_exterior(
        n,
        stride,
        &ws.seq,
        c_use_view,
        &ws.fm[..total],
        &ws.fm2[..total],
        &mut ws.f[..n],
        params,
        cfg,
    );

    let c_use_out = if cfg.no_lp {
        ws.c_use[..total].to_vec()
    } else {
        ws.c[..total].to_vec()
    };

    MfeDp {
        n,
        stride,
        seq: ws.seq,
        c: ws.c,
        c_use: c_use_out,
        fm: ws.fm,
        fm1: ws.fm1,
        fm2: ws.fm2,
        f: ws.f,
        energy_dcal,
        circ_kind: meta.kind,
        circ_p1: meta.p1,
        circ_q1: meta.q1,
        circ_p2: meta.p2,
        circ_q2: meta.q2,
    }
}

pub fn traceback(dp: &MfeDp, params: &EnergyParams, cfg: &FoldConfig) -> String {
    traceback_slices(
        dp.n,
        dp.stride,
        &dp.seq,
        &dp.c,
        &dp.c_use,
        &dp.fm,
        &dp.fm1,
        &dp.fm2,
        &dp.f,
        dp.energy_dcal,
        CircMeta {
            kind: dp.circ_kind,
            p1: dp.circ_p1,
            q1: dp.circ_q1,
            p2: dp.circ_p2,
            q2: dp.circ_q2,
        },
        params,
        cfg,
    )
}

pub fn fold_mfe_with_ws(
    seq_str: &str,
    params: &EnergyParams,
    cfg: &FoldConfig,
    intra_threads: usize,
    ws: &mut MfeWorkspace,
) -> FoldResult {
    encode_seq_into(seq_str.as_bytes(), &mut ws.seq);
    let n = ws.seq.len();
    let stride = n.div_ceil(16) * 16;
    ws.prepare(n, stride, cfg.no_lp);
    let total = n * stride;
    let ops = get_ops();

    if n >= TURN + 2 {
        if intra_threads > 1 && n >= 600 {
            fill_dp_tiled_parallel(
                n,
                stride,
                &ws.seq,
                params,
                cfg,
                intra_threads,
                &mut ws.c[..total],
                if cfg.no_lp { &mut ws.c_use[..total] } else { &mut [] },
                &mut ws.c_mmi[..total],
                &mut ws.fm[..total],
                &mut ws.fm1[..total],
                &mut ws.fm1_t[..total],
                &mut ws.fm2[..total],
                ops,
            );
        } else {
            fill_dp_sequential(
                n,
                stride,
                &ws.seq,
                params,
                cfg,
                &mut ws.c[..total],
                if cfg.no_lp { &mut ws.c_use[..total] } else { &mut [] },
                &mut ws.c_mmi[..total],
                &mut ws.fm[..total],
                &mut ws.fm1[..total],
                &mut ws.fm1_t[..total],
                &mut ws.fm2[..total],
                ops,
            );
        }
    }

    let c_use_view: &[i32] = if cfg.no_lp { &ws.c_use[..total] } else { &ws.c[..total] };
    let (energy_dcal, meta) = fill_exterior(
        n,
        stride,
        &ws.seq,
        c_use_view,
        &ws.fm[..total],
        &ws.fm2[..total],
        &mut ws.f[..n],
        params,
        cfg,
    );
    let structure = traceback_slices(
        n,
        stride,
        &ws.seq,
        &ws.c[..total],
        c_use_view,
        &ws.fm[..total],
        &ws.fm1[..total],
        &ws.fm2[..total],
        &ws.f[..n],
        energy_dcal,
        meta,
        params,
        cfg,
    );
    FoldResult {
        energy_dcal,
        structure,
    }
}

pub fn fold_mfe(
    seq_str: &str,
    params: &EnergyParams,
    cfg: &FoldConfig,
    intra_threads: usize,
) -> FoldResult {
    let mut ws = MfeWorkspace::new();
    fold_mfe_with_ws(seq_str, params, cfg, intra_threads, &mut ws)
}
