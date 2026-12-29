use crate::cuda_loader::{CudaBackend, FamsaDpTaskDesc};
use crate::lcs::famsa_cpu_dp_dot_row;
use crate::params::{
    Params, GAP_EXT, GAP_OPEN, GAP_SYM, GAP_TERM_EXT, GAP_TERM_OPEN, NO_AMINOACIDS,
    NO_AMINOACIDS_AND_GAPS, NO_SYMBOLS, SCORE_INF,
};
use crate::sequence::{GappedSeq, Sequence};
use crate::tree::TreeStructure;
use rayon::prelude::*;

mod batches;

pub const DIR_D: u8 = 0;
pub const DIR_H: u8 = 1;
pub const DIR_V: u8 = 2;

#[derive(Clone)]
pub struct Profile {
    pub width: usize,
    pub n_seqs: usize,
    pub counters: Vec<[i32; NO_SYMBOLS]>, // len = width + 1 (1-based)
    pub scores: Vec<[i64; NO_SYMBOLS]>,   // len = width + 1 (1-based)
    pub total_score: i64,
}

impl Profile {
    pub fn from_single_seq(seq: &Sequence, params: &Params) -> Self {
        let w = seq.data.len();
        let sm = params.matrix_type.table();
        let mut counters = vec![[0i32; NO_SYMBOLS]; w + 1];
        let mut scores = vec![[0i64; NO_SYMBOLS]; w + 1];

        scores[0][GAP_OPEN] = params.gap_open;
        scores[0][GAP_EXT] = params.gap_ext;
        scores[0][GAP_TERM_OPEN] = params.gap_term_open;
        scores[0][GAP_TERM_EXT] = params.gap_term_ext;

        for (idx, &sym) in seq.data.iter().enumerate() {
            let col = idx + 1;
            let s = sym as usize;
            counters[col][s] = 1;
            let row = &sm[s];
            scores[col][..NO_AMINOACIDS].copy_from_slice(&row[..NO_AMINOACIDS]);
            scores[col][GAP_OPEN] = params.gap_open;
            scores[col][GAP_TERM_OPEN] = params.gap_term_open;
            scores[col][GAP_EXT] = params.gap_ext;
            scores[col][GAP_TERM_EXT] = params.gap_term_ext;
        }

        Self {
            width: w,
            n_seqs: 1,
            counters,
            scores,
            total_score: 0,
        }
    }

    pub fn from_gapped_seqs(seqs: &[GappedSeq], params: &Params) -> Self {
        if seqs.is_empty() {
            return Self {
                width: 0,
                n_seqs: 0,
                counters: Vec::new(),
                scores: Vec::new(),
                total_score: 0,
            };
        }
        let width = seqs[0].gapped_size;
        let n_seqs = seqs.len();
        let mut counters = vec![[0i32; NO_SYMBOLS]; width + 1];

        for gs in seqs {
            let first_non_gap = gs.n_gaps[0] as usize + 1;
            let last_non_gap = gs.gapped_size - gs.n_gaps[gs.symbols.len()] as usize;

            if first_non_gap > 1 {
                counters[1][GAP_TERM_OPEN] += 1;
                for c in counters.iter_mut().take(first_non_gap).skip(2) {
                    c[GAP_TERM_EXT] += 1;
                }
            }
            if last_non_gap < width {
                counters[last_non_gap + 1][GAP_TERM_OPEN] += 1;
                for c in counters.iter_mut().take(width + 1).skip(last_non_gap + 2) {
                    c[GAP_TERM_EXT] += 1;
                }
            }

            if !gs.symbols.is_empty() {
                let mut seq_pos = first_non_gap;
                for i in 0..(gs.symbols.len() - 1) {
                    counters[seq_pos][gs.symbols[i] as usize] += 1;
                    seq_pos += 1;
                    let ng = gs.n_gaps[i + 1] as usize;
                    if ng > 0 {
                        counters[seq_pos][GAP_OPEN] += 1;
                        for j in 1..ng {
                            counters[seq_pos + j][GAP_EXT] += 1;
                        }
                    }
                    seq_pos += ng;
                }
                counters[seq_pos][*gs.symbols.last().unwrap() as usize] += 1;
            }
        }

        let scores = compute_scores_from_counters(&counters, width, n_seqs, params);
        Self {
            width,
            n_seqs,
            counters,
            scores,
            total_score: 0,
        }
    }

    pub fn count_non_zeros(&self) -> usize {
        let mut nnz = 0usize;
        for col in 1..=self.width {
            let c = &self.counters[col];
            for &v in c.iter().take(NO_AMINOACIDS_AND_GAPS) {
                if v != 0 {
                    nnz += 1;
                }
            }
        }
        nnz
    }
}

pub fn compute_scores_from_counters(
    counters: &[[i32; NO_SYMBOLS]],
    width: usize,
    n_seqs: usize,
    params: &Params,
) -> Vec<[i64; NO_SYMBOLS]> {
    let sm = params.matrix_type.table();
    let mut scores = vec![[0i64; NO_SYMBOLS]; width + 1];
    scores[0][GAP_OPEN] = n_seqs as i64 * params.gap_open;
    scores[0][GAP_EXT] = n_seqs as i64 * params.gap_ext;
    scores[0][GAP_TERM_OPEN] = n_seqs as i64 * params.gap_term_open;
    scores[0][GAP_TERM_EXT] = n_seqs as i64 * params.gap_term_ext;

    for i in 1..=width {
        let c = &counters[i];
        let mut gap_cost = 0i64;
        if c[GAP_OPEN] != 0 {
            gap_cost += c[GAP_OPEN] as i64 * params.gap_open;
        }
        if c[GAP_TERM_OPEN] != 0 {
            gap_cost += c[GAP_TERM_OPEN] as i64 * params.gap_term_open;
        }
        if c[GAP_EXT] != 0 {
            gap_cost += c[GAP_EXT] as i64 * params.gap_ext;
        }
        if c[GAP_TERM_EXT] != 0 {
            gap_cost += c[GAP_TERM_EXT] as i64 * params.gap_term_ext;
        }

        let s_col = &mut scores[i];
        for s in s_col.iter_mut().take(NO_AMINOACIDS) {
            *s = gap_cost;
        }

        let mut tot_n_sym = 0i64;
        for sym in 0..NO_AMINOACIDS {
            let n_sym = c[sym] as i64;
            if n_sym != 0 {
                let row = &sm[sym];
                for k in 0..NO_AMINOACIDS {
                    s_col[k] += row[k] * n_sym;
                }
                tot_n_sym += n_sym;
            }
        }

        s_col[GAP_OPEN] = tot_n_sym * params.gap_open;
        s_col[GAP_TERM_OPEN] = tot_n_sym * params.gap_term_open;
        s_col[GAP_EXT] = tot_n_sym * params.gap_ext;
        s_col[GAP_TERM_EXT] = tot_n_sym * params.gap_term_ext;
    }
    scores
}

#[derive(Clone, Copy, Default)]
pub struct DpElem {
    d: i64,
    h: i64,
    v: i64,
}

#[derive(Clone, Copy, Default)]
struct GapCorr {
    start_open: i64,
    start_ext: i64,
    start_term_open: i64,
    start_term_ext: i64,
    cont_ext: i64,
    cont_term_ext: i64,
}

#[inline]
fn dp_gap_start(col_id: usize, width: usize, card: usize, prof: &Profile) -> (i64, i64, i64, i64) {
    if col_id >= width {
        let c = &prof.counters[col_id];
        let cnt = (c[GAP_TERM_OPEN] + c[GAP_TERM_EXT]) as i64;
        (0, 0, card as i64 - cnt, cnt)
    } else {
        let n_term_open = prof.counters[col_id + 1][GAP_TERM_OPEN] as i64;
        let c = &prof.counters[col_id];
        let n_term_ext = (c[GAP_TERM_OPEN] + c[GAP_TERM_EXT]) as i64;
        let n_ext = (c[GAP_OPEN] + c[GAP_EXT]) as i64;
        let n_open = card as i64 - n_ext - n_term_open - n_term_ext;
        (n_open, n_ext, n_term_open, n_term_ext)
    }
}

#[inline]
fn dp_gap_cont(col_id: usize, width: usize, card: usize, prof: &Profile) -> (i64, i64) {
    if col_id == width {
        (0, card as i64)
    } else {
        let mut n_term_ext = prof.counters[col_id + 1][GAP_TERM_OPEN] as i64;
        let c = &prof.counters[col_id];
        n_term_ext += (c[GAP_TERM_OPEN] + c[GAP_TERM_EXT]) as i64;
        let n_ext = card as i64 - n_term_ext;
        (n_ext, n_term_ext)
    }
}

/// Compute guided banded DP row ranges from column mappings (exact FAMSA2 FindRowRanges).
pub fn find_row_ranges(
    col_map1: &[i32],
    col_map2: &[i32],
    radius: i32,
) -> Vec<(usize, usize)> {
    let size = col_map1.len();
    let width = col_map2.len();
    let mut row_ranges = vec![(width + 1, 0usize); size + 2];

    let mut cm1 = col_map1.to_vec();
    let mut cm2 = col_map2.to_vec();
    let i_res_max = (*cm1.last().unwrap_or(&0)).max(*cm2.last().unwrap_or(&0));
    cm1.push(i_res_max + 1);
    cm2.push(i_res_max + 1);

    let mut i1 = 0usize;
    let mut i2 = 0usize;
    for i_res in 0..=i_res_max {
        if cm1[i1] == i_res {
            i1 += 1;
        }
        if cm2[i2] == i_res {
            i2 += 1;
        }
        let lo = if (i2 as i32) - radius < 0 {
            0
        } else {
            (i2 as i32 - radius) as usize
        };
        row_ranges[i1].0 = row_ranges[i1].0.min(lo);

        let hi = ((i2 as i32 + radius) as usize).min(width);
        row_ranges[i1].1 = row_ranges[i1].1.max(hi);

        if (i1 as i32) - radius > 0 {
            let r = (i1 as i32 - radius) as usize;
            row_ranges[r].1 = row_ranges[r].1.max(i2);
        }
        if i1 + (radius as usize) <= size {
            let r = i1 + (radius as usize);
            row_ranges[r].0 = row_ranges[r].0.min(i2);
        }
    }

    let start_tail = if (i1 as i32) - radius > 0 {
        (i1 as i32 - radius) as usize
    } else {
        0
    };
    for rr in row_ranges.iter_mut().take(size + 1).skip(start_tail) {
        rr.1 = width;
    }
    for rr in row_ranges.iter_mut().take(size.min(radius as usize) + 1) {
        rr.0 = 1;
    }
    row_ranges
}

/// Reusable scratch buffers for DP to eliminate heap allocations in hot loops / refinement.
#[derive(Default)]
pub struct DpScratch {
    pub dp_mat: Vec<u8>,
    pub prev_row: Vec<DpElem>,
    pub curr_row: Vec<DpElem>,
    pub s2_soa: Vec<i64>,
    pub t_row: Vec<i64>,
    pub p2_gap_open: Vec<i64>,
    pub p2_gap_ext: Vec<i64>,
    pub p2_gap_term_open: Vec<i64>,
    pub p2_gap_term_ext: Vec<i64>,
    gap_corr2: Vec<GapCorr>,
    pub gaps_p2_change: Vec<i64>,
    pub row_ranges: Vec<(usize, usize)>,
}

type AlignNodeResult = (usize, Profile, Vec<u8>, bool);

#[inline]
fn should_swap_profiles(p1: &Profile, p2: &Profile) -> bool {
    if p1.n_seqs == 1 {
        false
    } else if p2.n_seqs == 1 {
        true
    } else {
        p1.count_non_zeros() * p2.width >= p2.count_non_zeros() * p1.width
    }
}

/// Align two profiles and return (merged Profile, forward traceback path of DIR_D/DIR_H/DIR_V, swapped).
/// If `swapped == true`, `DIR_H` inserts a gap in `p2` and `DIR_V` inserts a gap in `p1`.
/// If `swapped == false`, `DIR_H` inserts a gap in `p1` and `DIR_V` inserts a gap in `p2`.
pub fn align_two_profiles(
    p1: &Profile,
    p2: &Profile,
    params: &Params,
    col_map1: Option<&[i32]>,
    col_map2: Option<&[i32]>,
    scratch: &mut DpScratch,
) -> (Profile, Vec<u8>, bool) {
    // Choose sparser profile as first (exact FAMSA2 heuristic)
    let swap_order = should_swap_profiles(p1, p2);

    let (a, b, cm_a, cm_b) = if swap_order {
        (p2, p1, col_map2, col_map1)
    } else {
        (p1, p2, col_map1, col_map2)
    };

    let (merged, path) = align_prof_prof_ordered(a, b, params, cm_a, cm_b, scratch);
    (merged, path, swap_order)
}

fn align_prof_prof_ordered(
    p1: &Profile,
    p2: &Profile,
    params: &Params,
    col_map1: Option<&[i32]>,
    col_map2: Option<&[i32]>,
    scratch: &mut DpScratch,
) -> (Profile, Vec<u8>) {
    let w1 = p1.width;
    let w2 = p2.width;
    let card1 = p1.n_seqs as i64;
    let card2 = p2.n_seqs as i64;
    let gap_open = params.gap_open;
    let gap_ext = params.gap_ext;
    let gap_term_open = params.gap_term_open;
    let gap_term_ext = params.gap_term_ext;

    let stride = w2 + 1;
    let mat_len = (w1 + 1) * stride;
    scratch.dp_mat.resize(mat_len, 0);
    // Boundary rows/cols are written explicitly; interior cells are overwritten completely
    scratch.prev_row.resize(stride, DpElem::default());
    scratch.curr_row.resize(stride, DpElem::default());

    // Pre-transpose p2.scores into unit-stride SoA [30][w2+1] for AVX-512/AVX2 row dot products
    let use_soa = w2 >= 32;
    if use_soa {
        scratch.s2_soa.resize(NO_AMINOACIDS_AND_GAPS * stride, 0);
        scratch.t_row.resize(stride, 0);
        for j in 1..=w2 {
            let s2j = &p2.scores[j];
            for (k, &val) in s2j.iter().enumerate().take(NO_AMINOACIDS_AND_GAPS) {
                scratch.s2_soa[k * stride + j] = val;
            }
        }
    }

    let is_guided = col_map1.is_some() && col_map2.is_some();
    if is_guided {
        scratch.row_ranges =
            find_row_ranges(col_map1.unwrap(), col_map2.unwrap(), params.guided_alignment_radius);
    }

    // Reuse profile2 gap score and correction buffers across merges
    scratch.p2_gap_open.resize(w2 + 1, 0);
    scratch.p2_gap_ext.resize(w2 + 1, 0);
    scratch.p2_gap_term_open.resize(w2 + 1, 0);
    scratch.p2_gap_term_ext.resize(w2 + 1, 0);
    scratch.gap_corr2.resize(w2 + 1, GapCorr::default());
    scratch.gaps_p2_change.resize(w2 + 1, 0);

    for j in 0..=w2 {
        scratch.p2_gap_open[j] = p2.scores[j][GAP_OPEN];
        scratch.p2_gap_ext[j] = p2.scores[j][GAP_EXT];
        scratch.p2_gap_term_open[j] = p2.scores[j][GAP_TERM_OPEN];
        scratch.p2_gap_term_ext[j] = p2.scores[j][GAP_TERM_EXT];
    }

    for j in 1..=w2 {
        let (so, se, sto, ste) = dp_gap_start(j, w2, p2.n_seqs, p2);
        let (ce, cte) = dp_gap_cont(j, w2, p2.n_seqs, p2);
        scratch.gap_corr2[j] = GapCorr {
            start_open: so,
            start_ext: se,
            start_term_open: sto,
            start_term_ext: ste,
            cont_ext: ce,
            cont_term_ext: cte,
        };
        let n_chg = p2.counters[j][GAP_OPEN] as i64;
        let n_tchg = p2.counters[j][GAP_TERM_OPEN] as i64;
        scratch.gaps_p2_change[j] =
            n_chg * (gap_ext - gap_open) + n_tchg * (gap_term_ext - gap_term_open);
    }

    let dp_mat = &mut scratch.dp_mat;
    let prev_row = &mut scratch.prev_row;
    let curr_row = &mut scratch.curr_row;
    let s2_soa = &scratch.s2_soa;
    let t_row = &mut scratch.t_row;
    let row_ranges = &scratch.row_ranges;
    let p2_gap_open = &scratch.p2_gap_open;
    let p2_gap_ext = &scratch.p2_gap_ext;
    let p2_gap_term_open = &scratch.p2_gap_term_open;
    let p2_gap_term_ext = &scratch.p2_gap_term_ext;
    let gap_corr2 = &scratch.gap_corr2;
    let gaps_p2_change = &scratch.gaps_p2_change;

    // Row 0 boundary
    prev_row[0] = DpElem { d: 0, h: -SCORE_INF, v: -SCORE_INF };
    dp_mat[0] = 0;
    if w2 >= 1 {
        prev_row[1] = DpElem {
            d: -SCORE_INF,
            h: p2_gap_term_open[1] * card1,
            v: -SCORE_INF,
        };
        dp_mat[1] = DIR_H | (DIR_H << 2) | (DIR_H << 4);
    }
    for j in 2..=w2 {
        prev_row[j] = DpElem {
            d: -SCORE_INF,
            h: prev_row[j - 1].h + p2_gap_term_ext[j] * card1,
            v: -SCORE_INF,
        };
        dp_mat[j] = DIR_H | (DIR_H << 2) | (DIR_H << 4);
    }
    if w2 >= 1 {
        prev_row[w2].h = -SCORE_INF;
    }

    let mut col1_syms = [0u32; 32];
    let mut col1_cnts = [0i64; 32];

    for i in 1..=w1 {
        let p1_go = p1.scores[i][GAP_OPEN];
        let p1_gto = p1.scores[i][GAP_TERM_OPEN];
        let p1_ge = p1.scores[i][GAP_EXT];
        let p1_gte = p1.scores[i][GAP_TERM_EXT];

        curr_row[0].d = -SCORE_INF;
        curr_row[0].h = -SCORE_INF;
        let row_off = i * stride;
        dp_mat[row_off] = DIR_V | (DIR_V << 2) | (DIR_V << 4);

        let (r_lo, r_hi_raw) = if is_guided { row_ranges[i] } else { (0, w2) };
        let r_hi = r_hi_raw.min(w2);
        if r_lo > 0 {
            curr_row[r_lo - 1] = DpElem { d: -SCORE_INF, h: -SCORE_INF, v: -SCORE_INF };
        }

        if i < w1 {
            let prev0 = prev_row[0].d.max(prev_row[0].v);
            curr_row[0].v = prev0 + if i == 1 { p1_gto } else { p1_gte } * card2;
            if is_guided {
                let next_hi = row_ranges[i + 1].1.min(w2);
                for cell in curr_row.iter_mut().take(next_hi + 1).skip(r_hi + 1) {
                    *cell = DpElem { d: -SCORE_INF, h: -SCORE_INF, v: -SCORE_INF };
                }
            }
        } else {
            curr_row[0].v = -SCORE_INF;
        }

        // Sparse non-zeros in column i of profile1
        let mut col1_size = 0usize;
        let mut col1_n_non_gaps = 0i64;
        let c1 = &p1.counters[i];
        for (k, &raw_cnt) in c1.iter().enumerate().take(NO_AMINOACIDS_AND_GAPS) {
            let cnt = raw_cnt as i64;
            if cnt != 0 {
                col1_syms[col1_size] = k as u32;
                col1_cnts[col1_size] = cnt;
                col1_size += 1;
                if k < NO_AMINOACIDS {
                    col1_n_non_gaps += cnt;
                }
            }
        }

        let (p1_so, p1_se, p1_sto, p1_ste) = dp_gap_start(i, w1, p1.n_seqs, p1);
        let (p1_ce, p1_cte) = dp_gap_cont(i, w1, p1.n_seqs, p1);
        let n_chg1 = c1[GAP_OPEN] as i64;
        let n_tchg1 = c1[GAP_TERM_OPEN] as i64;
        let has_chg1 = (n_chg1 | n_tchg1) != 0;

        let j_start = r_lo.max(1);
        let p2_scores = &p2.scores;

        if use_soa && j_start <= r_hi {
            unsafe {
                famsa_cpu_dp_dot_row(
                    s2_soa.as_ptr(),
                    stride as u32,
                    col1_syms.as_ptr(),
                    col1_cnts.as_ptr(),
                    col1_size as u32,
                    j_start as u32,
                    r_hi as u32,
                    t_row.as_mut_ptr(),
                );
            }
        }

        for j in j_start..=r_hi {
            let s2 = &p2_scores[j];

            let t: i64 = if use_soa {
                t_row[j]
            } else {
                match col1_size {
                    1 => col1_cnts[0] * s2[col1_syms[0] as usize],
                    2 => {
                        col1_cnts[0] * s2[col1_syms[0] as usize]
                            + col1_cnts[1] * s2[col1_syms[1] as usize]
                    }
                    3 => {
                        col1_cnts[0] * s2[col1_syms[0] as usize]
                            + col1_cnts[1] * s2[col1_syms[1] as usize]
                            + col1_cnts[2] * s2[col1_syms[2] as usize]
                    }
                    0 => 0,
                    _ => {
                        let mut acc = 0i64;
                        for k in 0..col1_size {
                            acc += col1_cnts[k] * s2[col1_syms[k] as usize];
                        }
                        acc
                    }
                }
            };

            // D state
            let pv = prev_row[j - 1];
            let td = pv.d + t;
            let th = if has_chg1 {
                let delta_t = n_chg1 * (s2[GAP_EXT] - s2[GAP_OPEN])
                    + n_tchg1 * (s2[GAP_TERM_EXT] - s2[GAP_TERM_OPEN]);
                pv.h + t + delta_t
            } else {
                pv.h + t
            };
            let tv = pv.v + t + gaps_p2_change[j] * col1_n_non_gaps;

            let (best_d, dir_d) = if td > th && td > tv {
                (td, DIR_D)
            } else if th > tv {
                (th, DIR_H)
            } else {
                (tv, DIR_V)
            };
            curr_row[j].d = best_d;

            // H state (gap in profile 1)
            let left = curr_row[j - 1];
            let gap_corr_h = p2_gap_open[j] * p1_so
                + p2_gap_ext[j] * p1_se
                + p2_gap_term_open[j] * p1_sto
                + p2_gap_term_ext[j] * p1_ste;
            let hd = left.d + gap_corr_h;
            let hh = left.h + p2_gap_ext[j] * p1_ce + p2_gap_term_ext[j] * p1_cte;
            let (best_h, dir_h) = if i > 1 && j > 1 {
                let hv = left.v + gap_corr_h;
                if hd > hh && hd > hv {
                    (hd, DIR_D)
                } else if hv > hh {
                    (hv, DIR_V)
                } else {
                    (hh, DIR_H)
                }
            } else if hd > hh {
                (hd, DIR_D)
            } else {
                (hh, DIR_H)
            };
            curr_row[j].h = best_h;

            // V state (gap in profile 2)
            let up = prev_row[j];
            let gc2 = gap_corr2[j];
            let gap_corr_v = p1_go * gc2.start_open
                + p1_ge * gc2.start_ext
                + p1_gto * gc2.start_term_open
                + p1_gte * gc2.start_term_ext;
            let vd = up.d + gap_corr_v;
            let vv = up.v + p1_ge * gc2.cont_ext + p1_gte * gc2.cont_term_ext;
            let (best_v, dir_v) = if i > 1 && j > 1 {
                let vh = up.h + gap_corr_v;
                if vd > vh && vd > vv {
                    (vd, DIR_D)
                } else if vh > vv {
                    (vh, DIR_H)
                } else {
                    (vv, DIR_V)
                }
            } else if vd > vv {
                (vd, DIR_D)
            } else {
                (vv, DIR_V)
            };
            curr_row[j].v = best_v;

            dp_mat[row_off + j] = dir_d | (dir_h << 2) | (dir_v << 4);
        }

        std::mem::swap(prev_row, curr_row);
    }

    // Traceback
    let last = prev_row[w2];
    let (mut dir, total_score) = if last.d >= last.h && last.d >= last.v {
        (DIR_D, last.d)
    } else if last.h > last.v {
        (DIR_H, last.h)
    } else {
        (DIR_V, last.v)
    };

    let mut rev_path: Vec<u8> = Vec::with_capacity(w1 + w2);
    let mut ii = w1;
    let mut jj = w2;
    while ii > 0 || jj > 0 {
        rev_path.push(dir);
        let cell = dp_mat[ii * stride + jj];
        match dir {
            DIR_D => {
                dir = cell & 0x03;
                ii -= 1;
                jj -= 1;
            }
            DIR_H => {
                dir = (cell >> 2) & 0x03;
                jj -= 1;
            }
            DIR_V => {
                dir = (cell >> 4) & 0x03;
                ii -= 1;
            }
            _ => unreachable!(),
        }
    }
    rev_path.reverse();
    let path = rev_path;

    // Construct merged profile counters & scores cleanly without mutating p1 or p2
    let merged = construct_merged_profile(p1, p2, &path, total_score, params);
    (merged, path)
}

fn solve_gaps_starting(
    source_col_id: usize,
    prof_width: usize,
    prof_size: i32,
    prof: &Profile,
) -> (i32, i32, i32, i32, i32, i32) {
    // Returns (n_gap_to_transfer, n_gap_term_to_transfer, n_open, n_ext, n_term_open, n_term_ext)
    if source_col_id == 0 {
        let t_term = prof.counters[1][GAP_TERM_OPEN];
        (0, t_term, 0, 0, prof_size, 0)
    } else if source_col_id >= prof_width {
        let cnt = prof.counters[source_col_id][GAP_TERM_OPEN]
            + prof.counters[source_col_id][GAP_TERM_EXT];
        (0, 0, 0, 0, prof_size - cnt, cnt)
    } else {
        let n_term_open = prof.counters[source_col_id + 1][GAP_TERM_OPEN];
        let t_term = n_term_open;
        let c = &prof.counters[source_col_id];
        let n_term_ext = c[GAP_TERM_OPEN] + c[GAP_TERM_EXT];
        let n_ext = c[GAP_OPEN] + c[GAP_EXT];
        let t_gap = prof.counters[source_col_id + 1][GAP_OPEN];
        let n_open = prof_size - n_ext - n_term_open - n_term_ext;
        (t_gap, t_term, n_open, n_ext, n_term_open, n_term_ext)
    }
}

fn solve_gaps_continuing(
    source_col_id: usize,
    prof_width: usize,
    prof_size: i32,
    open_left: i32,
    ext_left: i32,
    term_open_left: i32,
    term_ext_left: i32,
) -> (i32, i32, i32, i32) {
    if source_col_id == prof_width || source_col_id == 0 {
        (0, 0, 0, prof_size)
    } else {
        let n_term_ext = term_open_left + term_ext_left;
        let n_ext = open_left + ext_left;
        let n_open = prof_size - n_ext - n_term_ext;
        (n_open, n_ext, 0, n_term_ext)
    }
}

fn construct_merged_profile(
    p1: &Profile,
    p2: &Profile,
    path: &[u8],
    total_score: i64,
    params: &Params,
) -> Profile {
    let new_w = path.len();
    let n_seqs = p1.n_seqs + p2.n_seqs;
    let gap_open = params.gap_open;
    let gap_ext = params.gap_ext;
    let gap_term_open = params.gap_term_open;
    let gap_term_ext = params.gap_term_ext;

    let mut counters = vec![[0i32; NO_SYMBOLS]; new_w + 1];
    let mut scores = vec![[0i64; NO_SYMBOLS]; new_w + 1];

    scores[0][GAP_OPEN] = gap_open * n_seqs as i64;
    scores[0][GAP_EXT] = gap_ext * n_seqs as i64;
    scores[0][GAP_TERM_OPEN] = gap_term_open * n_seqs as i64;
    scores[0][GAP_TERM_EXT] = gap_term_ext * n_seqs as i64;

    let add_col_with_transfer = |dst_c: &mut [i32; NO_SYMBOLS],
                                 dst_s: &mut [i64; NO_SYMBOLS],
                                 src_c: &[i32; NO_SYMBOLS],
                                 src_s: &[i64; NO_SYMBOLS],
                                 t_gap: i32,
                                 t_term: i32| {
        for k in 0..NO_SYMBOLS {
            dst_c[k] += src_c[k];
            dst_s[k] += src_s[k];
        }
        if t_gap != 0 || t_term != 0 {
            dst_c[GAP_EXT] += t_gap;
            dst_c[GAP_OPEN] -= t_gap;
            dst_c[GAP_TERM_EXT] += t_term;
            dst_c[GAP_TERM_OPEN] -= t_term;
            let gc = t_gap as i64 * (gap_ext - gap_open)
                + t_term as i64 * (gap_term_ext - gap_term_open);
            for s in dst_s.iter_mut().take(NO_AMINOACIDS) {
                *s += gc;
            }
        }
    };

    let add_gap_col = |dst_c: &mut [i32; NO_SYMBOLS],
                       dst_s: &mut [i64; NO_SYMBOLS],
                       prof_size: i32,
                       no: i32,
                       ne: i32,
                       nto: i32,
                       nte: i32| {
        dst_c[GAP_OPEN] += no;
        dst_c[GAP_EXT] += ne;
        dst_c[GAP_TERM_OPEN] += nto;
        dst_c[GAP_TERM_EXT] += nte;
        dst_c[GAP_SYM as usize] += prof_size;
        let gc = no as i64 * gap_open
            + ne as i64 * gap_ext
            + nto as i64 * gap_term_open
            + nte as i64 * gap_term_ext;
        for s in dst_s.iter_mut().take(NO_AMINOACIDS) {
            *s += gc;
        }
    };

    let mut i = 0usize;
    let mut j = 0usize;
    let mut prev_dir = DIR_D;
    let mut t_gap1 = 0i32;
    let mut t_term1 = 0i32;
    let mut t_gap2 = 0i32;
    let mut t_term2 = 0i32;
    let mut left1 = (0i32, 0i32, 0i32, 0i32);
    let mut left2 = (0i32, 0i32, 0i32, 0i32);

    for (idx, &dir) in path.iter().enumerate() {
        let col = idx + 1;
        let dst_c = &mut counters[col];
        let dst_s = &mut scores[col];
        match dir {
            DIR_D => {
                i += 1;
                j += 1;
                add_col_with_transfer(dst_c, dst_s, &p1.counters[i], &p1.scores[i], t_gap1, t_term1);
                t_gap1 = 0;
                t_term1 = 0;
                add_col_with_transfer(dst_c, dst_s, &p2.counters[j], &p2.scores[j], t_gap2, t_term2);
                t_gap2 = 0;
                t_term2 = 0;
                left1 = (0, 0, 0, 0);
                left2 = (0, 0, 0, 0);
            }
            DIR_H => {
                let (no, ne, nto, nte) = if prev_dir == DIR_H {
                    solve_gaps_continuing(i, p1.width, p1.n_seqs as i32, left1.0, left1.1, left1.2, left1.3)
                } else {
                    let (tg, tt, no, ne, nto, nte) = solve_gaps_starting(i, p1.width, p1.n_seqs as i32, p1);
                    t_gap1 += tg;
                    t_term1 = tt;
                    (no, ne, nto, nte)
                };
                left1 = (no, ne, nto, nte);
                add_gap_col(dst_c, dst_s, p1.n_seqs as i32, no, ne, nto, nte);
                j += 1;
                add_col_with_transfer(dst_c, dst_s, &p2.counters[j], &p2.scores[j], t_gap2, t_term2);
                t_gap2 = 0;
                t_term2 = 0;
            }
            DIR_V => {
                let (no, ne, nto, nte) = if prev_dir == DIR_V {
                    solve_gaps_continuing(j, p2.width, p2.n_seqs as i32, left2.0, left2.1, left2.2, left2.3)
                } else {
                    let (tg, tt, no, ne, nto, nte) = solve_gaps_starting(j, p2.width, p2.n_seqs as i32, p2);
                    t_gap2 += tg;
                    t_term2 = tt;
                    (no, ne, nto, nte)
                };
                left2 = (no, ne, nto, nte);
                i += 1;
                add_col_with_transfer(dst_c, dst_s, &p1.counters[i], &p1.scores[i], t_gap1, t_term1);
                t_gap1 = 0;
                t_term1 = 0;
                add_gap_col(dst_c, dst_s, p2.n_seqs as i32, no, ne, nto, nte);
            }
            _ => unreachable!(),
        }
        prev_dir = dir;
    }

    Profile {
        width: new_w,
        n_seqs,
        counters,
        scores,
        total_score,
    }
}

/// Apply a traceback path to materialize gapped sequences from two child GappedSeq slices (used in refinement & 2-profile mode).
pub fn apply_path_to_gapped_seqs(
    seqs1: &[GappedSeq],
    seqs2: &[GappedSeq],
    path: &[u8],
    swapped: bool,
) -> Vec<GappedSeq> {
    let new_w = path.len();
    let (a, b) = if swapped { (seqs2, seqs1) } else { (seqs1, seqs2) };

    // Build column maps for a (positions of D/V in path) and b (positions of D/H in path)
    let mut map_a = Vec::new();
    let mut map_b = Vec::new();
    for (col, &dir) in path.iter().enumerate() {
        match dir {
            DIR_D => {
                map_a.push(col as u32);
                map_b.push(col as u32);
            }
            DIR_H => map_b.push(col as u32),
            DIR_V => map_a.push(col as u32),
            _ => unreachable!(),
        }
    }

    let remap_seq = |gs: &GappedSeq, col_map: &[u32]| -> GappedSeq {
        let mut new_gaps = vec![0u32; gs.symbols.len() + 1];
        if gs.symbols.is_empty() {
            new_gaps[0] = new_w as u32;
        } else {
            let mut old_col = gs.n_gaps[0] as usize;
            let mut prev_new_col = col_map[old_col];
            new_gaps[0] = prev_new_col;
            for (i, slot) in new_gaps.iter_mut().enumerate().take(gs.symbols.len()).skip(1) {
                old_col += 1 + gs.n_gaps[i] as usize;
                let cur_new_col = col_map[old_col];
                *slot = cur_new_col - prev_new_col - 1;
                prev_new_col = cur_new_col;
            }
            new_gaps[gs.symbols.len()] = (new_w as u32) - prev_new_col - 1;
        }
        GappedSeq {
            id: gs.id.clone(),
            original_no: gs.original_no,
            sequence_no: gs.sequence_no,
            symbols: gs.symbols.clone(),
            n_gaps: new_gaps,
            gapped_size: new_w,
            uppercase: gs.uppercase.clone(),
            extra_symbols: gs.extra_symbols.clone(),
        }
    };

    let mut out = Vec::with_capacity(a.len() + b.len());
    for gs in b {
        out.push(remap_seq(gs, &map_b));
    }
    for gs in a {
        out.push(remap_seq(gs, &map_a));
    }
    out
}

/// Progressive alignment with Wave-Parallel GPU/CPU Scheduling + Lazy Tree-Op Gap Materialization.
/// Returns (root_width, unique_leaf_col_maps[0..n_unique-1], root_profile).
pub fn run_progressive_alignment(
    unique_seqs: &[&Sequence],
    tree: &TreeStructure,
    params: &Params,
    cuda: Option<&CudaBackend>,
) -> (usize, Vec<Vec<u32>>, Profile) {
    // Experimental CPU scheduling. CUDA keeps its original batch shapes.
    let width = if cuda.is_none() && std::env::var("FAMSA_CRITICAL_BATCH").as_deref() == Ok("1") {
        Some(4 * rayon::current_num_threads())
    } else {
        None
    };
    run_progressive_impl(unique_seqs, tree, params, cuda, width)
}

fn run_progressive_impl(
    unique_seqs: &[&Sequence],
    tree: &TreeStructure,
    params: &Params,
    cuda: Option<&CudaBackend>,
    batch_width: Option<usize>,
) -> (usize, Vec<Vec<u32>>, Profile) {
    let n = unique_seqs.len();
    if n == 1 {
        let p = Profile::from_single_seq(unique_seqs[0], params);
        let cmap: Vec<u32> = (0..unique_seqs[0].data.len() as u32).collect();
        return (unique_seqs[0].data.len(), vec![cmap], p);
    }

    let n_nodes = tree.len(); // 2*n - 1
    let mut parent = vec![usize::MAX; n_nodes];
    let mut ready_count = vec![0u8; n_nodes];
    let mut ready: Vec<usize> = Vec::new();

    for u in n..n_nodes {
        let (c1, c2) = (tree[u].0 as usize, tree[u].1 as usize);
        parent[c1] = u;
        parent[c2] = u;
        let mut rc = 0u8;
        if c1 < n {
            rc += 1;
        }
        if c2 < n {
            rc += 1;
        }
        ready_count[u] = rc;
        if rc == 2 {
            ready.push(u);
        }
    }

    let mut profiles: Vec<Option<Profile>> = (0..n_nodes).map(|_| None).collect();
    let mut node_ops: Vec<(Vec<u8>, bool)> = vec![(Vec::new(), false); n_nodes];

    let mut batches = batch_width.map(|width| batches::CriticalBatches::new(tree, n, width));
    loop {
        if let Some(queue) = &mut batches {
            queue.select(&mut ready);
        }
        if ready.is_empty() {
            break;
        }
        // Materialize the selected inputs only after scheduling.
        let tasks: Vec<(usize, Profile, Profile)> = ready
            .iter()
            .map(|&u| {
                let (c1, c2) = (tree[u].0 as usize, tree[u].1 as usize);
                let p1 = if c1 < n {
                    Profile::from_single_seq(unique_seqs[c1], params)
                } else {
                    profiles[c1].take().expect("child1 profile missing")
                };
                let p2 = if c2 < n {
                    Profile::from_single_seq(unique_seqs[c2], params)
                } else {
                    profiles[c2].take().expect("child2 profile missing")
                };
                (u, p1, p2)
            })
            .collect();

        // Decide whether this wave is large enough to offload to GPU anti-diagonal DP
        let total_dp_cells: u64 = tasks
            .iter()
            .map(|(_, p1, p2)| (p1.width as u64) * (p2.width as u64))
            .sum();

        let gpu_results: Option<Vec<AlignNodeResult>> = if let Some(gpu) = cuda {
            if (32_768..=500_000_000).contains(&total_dp_cells) {
                // Determine exact canonical ordering (swapped) per task and pack compact batch buffers
                let mut ordered: Vec<(usize, bool)> = Vec::with_capacity(tasks.len());
                let mut descs: Vec<FamsaDpTaskDesc> = Vec::with_capacity(tasks.len());
                let mut c1_cols_tot = 0u64;
                let mut c2_cols_tot = 0u64;
                let mut paths_cap = 0u64;

                for (idx, (_, p1, p2)) in tasks.iter().enumerate() {
                    let swap_order = should_swap_profiles(p1, p2);
                    let (a, b) = if swap_order { (p2, p1) } else { (p1, p2) };
                    ordered.push((idx, swap_order));
                    descs.push(FamsaDpTaskDesc {
                        w1: a.width as u32,
                        w2: b.width as u32,
                        card1: a.n_seqs as u32,
                        card2: b.n_seqs as u32,
                        c1_off: c1_cols_tot,
                        s1_off: c1_cols_tot,
                        c2_off: c2_cols_tot,
                        s2_off: c2_cols_tot,
                        path_off: paths_cap,
                    });
                    c1_cols_tot += (a.width + 1) as u64;
                    c2_cols_tot += (b.width + 1) as u64;
                    paths_cap += (a.width + b.width + 1) as u64;
                }

                let mut c1_buf = Vec::<i32>::with_capacity(c1_cols_tot as usize * NO_SYMBOLS);
                let mut s1_buf = Vec::<i64>::with_capacity(c1_cols_tot as usize * NO_SYMBOLS);
                let mut c2_buf = Vec::<i32>::with_capacity(c2_cols_tot as usize * NO_SYMBOLS);
                let mut s2_buf = Vec::<i64>::with_capacity(c2_cols_tot as usize * NO_SYMBOLS);

                for &(idx, swap_order) in &ordered {
                    let (_, ref p1, ref p2) = tasks[idx];
                    let (a, b) = if swap_order { (p2, p1) } else { (p1, p2) };
                    for col in &a.counters {
                        c1_buf.extend_from_slice(col);
                    }
                    for col in &a.scores {
                        s1_buf.extend_from_slice(col);
                    }
                    for col in &b.counters {
                        c2_buf.extend_from_slice(col);
                    }
                    for col in &b.scores {
                        s2_buf.extend_from_slice(col);
                    }
                }

                let mut out_paths = vec![0u8; paths_cap as usize];
                let mut out_plens = vec![0u32; tasks.len()];
                let mut out_scores = vec![0i64; tasks.len()];

                if gpu
                    .align_wave_batch(
                        &descs,
                        &c1_buf,
                        c1_cols_tot,
                        &s1_buf,
                        c1_cols_tot,
                        &c2_buf,
                        c2_cols_tot,
                        &s2_buf,
                        c2_cols_tot,
                        params.gap_open,
                        params.gap_ext,
                        params.gap_term_open,
                        params.gap_term_ext,
                        &mut out_paths,
                        &mut out_plens,
                        &mut out_scores,
                    )
                    .is_ok()
                {
                    let res: Vec<(usize, Profile, Vec<u8>, bool)> = (0..tasks.len())
                        .into_par_iter()
                        .map(|k| {
                            let (u, ref p1, ref p2) = tasks[k];
                            let swap_order = ordered[k].1;
                            let (a, b) = if swap_order { (p2, p1) } else { (p1, p2) };
                            let poff = descs[k].path_off as usize;
                            let plen = out_plens[k] as usize;
                            let path = out_paths[poff..poff + plen].to_vec();
                            let merged = construct_merged_profile(a, b, &path, out_scores[k], params);
                            (u, merged, path, swap_order)
                        })
                        .collect();
                    Some(res)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let results: Vec<(usize, Profile, Vec<u8>, bool)> = if let Some(gr) = gpu_results {
            gr
        } else if tasks.len() >= 2 {
            tasks
                .into_par_iter()
                .map_init(DpScratch::default, |scratch, (u, p1, p2)| {
                    let (merged, path, swapped) =
                        align_two_profiles(&p1, &p2, params, None, None, scratch);
                    (u, merged, path, swapped)
                })
                .collect()
        } else {
            let mut scratch = DpScratch::default();
            tasks
                .into_iter()
                .map(|(u, p1, p2)| {
                    let (merged, path, swapped) =
                        align_two_profiles(&p1, &p2, params, None, None, &mut scratch);
                    (u, merged, path, swapped)
                })
                .collect()
        };

        let mut next_ready: Vec<usize> = Vec::new();
        for (u, merged, path, swapped) in results {
            profiles[u] = Some(merged);
            node_ops[u] = (path, swapped);
            let par = parent[u];
            if par != usize::MAX {
                ready_count[par] += 1;
                if ready_count[par] == 2 {
                    next_ready.push(par);
                }
            }
        }
        ready = next_ready;
    }

    let root = n_nodes - 1;
    let root_profile = profiles[root].take().expect("root profile missing");
    let root_width = root_profile.width;

    // Lazy Top-Down Column Mapping: O(N * W) total, zero O(N^2) eager gap shifting!
    let mut leaf_col_maps: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut stack: Vec<(usize, Vec<u32>)> = Vec::with_capacity(1024);
    stack.push((root, (0..root_width as u32).collect()));

    while let Some((u, map_u)) = stack.pop() {
        if u < n {
            leaf_col_maps[u] = map_u;
            continue;
        }
        let (c1, c2) = (tree[u].0 as usize, tree[u].1 as usize);
        let (ref path, swapped) = node_ops[u];
        let mut map_a = Vec::with_capacity(map_u.len());
        let mut map_b = Vec::with_capacity(map_u.len());
        for (&dir, &root_col) in path.iter().zip(map_u.iter()) {
            match dir {
                DIR_D => {
                    map_a.push(root_col);
                    map_b.push(root_col);
                }
                DIR_H => map_b.push(root_col),
                DIR_V => map_a.push(root_col),
                _ => unreachable!(),
            }
        }
        let (map_c1, map_c2) = if swapped {
            (map_b, map_a)
        } else {
            (map_a, map_b)
        };
        stack.push((c1, map_c1));
        stack.push((c2, map_c2));
    }

    (root_width, leaf_col_maps, root_profile)
}
