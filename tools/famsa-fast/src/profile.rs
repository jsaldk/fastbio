use crate::cuda_loader::{CudaBackend, FamsaDpTaskDesc};
use crate::lcs::{
    famsa_cpu_dp_dot_row, famsa_cpu_dp_row_profprof, famsa_cpu_dp_row_seqprof,
    famsa_cpu_dp_row_seqseq,
};
use crate::params::{
    Params, GAP_EXT, GAP_OPEN, GAP_SYM, GAP_TERM_EXT, GAP_TERM_OPEN, NO_AMINOACIDS,
    NO_AMINOACIDS_AND_GAPS, NO_SYMBOLS, SCORE_INF,
};
use crate::sequence::{GappedSeq, Sequence};
use crate::tree::TreeStructure;
use rayon::prelude::*;

mod batches;
mod wavefront;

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
        // Match FAMSA 2.5.2 CProfileValues<counter_t, NO_SYMBOLS>::get_num_of_non_zeros()
        // which counts all 32 entries including GAP_SYM (index 30).
        let mut nnz = 0usize;
        for col in 1..=self.width {
            let c = &self.counters[col];
            for &v in c.iter() {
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
    pub prev_d: Vec<i64>,
    pub prev_h: Vec<i64>,
    pub prev_v: Vec<i64>,
    pub curr_d: Vec<i64>,
    pub curr_h: Vec<i64>,
    pub curr_v: Vec<i64>,
    pub s2_soa: Vec<i64>,
    pub t_row: Vec<i64>,
    pub p2_n_sym: Vec<i64>,
    pub p2_gap_open: Vec<i64>,
    pub p2_gap_ext: Vec<i64>,
    pub p2_gap_term_open: Vec<i64>,
    pub p2_gap_term_ext: Vec<i64>,
    pub v_gap_start: Vec<i64>,
    pub v_gap_cont: Vec<i64>,
    pub gaps_p2_change: Vec<i64>,
    pub seq1_syms: Vec<u8>,
    pub seq2_syms: Vec<u8>,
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

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dp_cell_edge(
    prev_d: &[i64],
    prev_h: &[i64],
    prev_v: &[i64],
    curr_d: &mut [i64],
    curr_h: &mut [i64],
    curr_v: &mut [i64],
    j: usize,
    t: i64,
    delta_t: i64,
    g2_delta: i64,
    gap_corr_h: i64,
    cont_h: i64,
    gap_corr_v: i64,
    cont_v: i64,
    dp_cell: &mut u8,
) {
    let pd = prev_d[j - 1];
    let th = prev_h[j - 1] + delta_t;
    let tv = prev_v[j - 1] + g2_delta;
    let (best_d, dir_d) = if pd > th && pd > tv {
        (pd + t, DIR_D)
    } else if th > tv {
        (th + t, DIR_H)
    } else {
        (tv + t, DIR_V)
    };
    curr_d[j] = best_d;

    let hd = curr_d[j - 1] + gap_corr_h;
    let hh = curr_h[j - 1] + cont_h;
    let (best_h, dir_h) = if hd > hh {
        (hd, DIR_D)
    } else {
        (hh, DIR_H)
    };
    curr_h[j] = best_h;

    let vd = prev_d[j] + gap_corr_v;
    let vv = prev_v[j] + cont_v;
    let (best_v, dir_v) = if vd > vv {
        (vd, DIR_D)
    } else {
        (vv, DIR_V)
    };
    curr_v[j] = best_v;

    *dp_cell = dir_d | (dir_h << 2) | (dir_v << 4);
}

fn detect_single_ungapped(p1: &Profile, out_syms: &mut Vec<u8>) -> bool {
    if p1.n_seqs != 1 {
        return false;
    }
    let w1 = p1.width;
    out_syms.clear();
    out_syms.reserve(w1);
    for i in 1..=w1 {
        let c = &p1.counters[i];
        if (c[GAP_OPEN] | c[GAP_EXT] | c[GAP_TERM_OPEN] | c[GAP_TERM_EXT]) != 0 {
            return false;
        }
        let mut found = u8::MAX;
        for (k, &v) in c.iter().enumerate().take(NO_AMINOACIDS) {
            if v != 0 {
                if v != 1 || found != u8::MAX {
                    return false;
                }
                found = k as u8;
            }
        }
        if found == u8::MAX {
            return false;
        }
        out_syms.push(found);
    }
    true
}

fn align_prof_prof_ordered(
    p1: &Profile,
    p2: &Profile,
    params: &Params,
    col_map1: Option<&[i32]>,
    col_map2: Option<&[i32]>,
    scratch: &mut DpScratch,
) -> (Profile, Vec<u8>) {
    let (path, total_score) = align_prof_prof_path(p1, p2, params, col_map1, col_map2, scratch);
    let merged = construct_merged_profile(p1, p2, &path, total_score, params);
    (merged, path)
}

fn align_prof_prof_owned(
    p1: Profile,
    p2: Profile,
    params: &Params,
    scratch: &mut DpScratch,
) -> (Profile, Vec<u8>) {
    let (path, total_score) = align_prof_prof_path(&p1, &p2, params, None, None, scratch);
    let merged = construct_merged_profile_in_place(&p1, p2, &path, total_score, params);
    (merged, path)
}

fn align_prof_prof_path(
    p1: &Profile,
    p2: &Profile,
    params: &Params,
    col_map1: Option<&[i32]>,
    col_map2: Option<&[i32]>,
    scratch: &mut DpScratch,
) -> (Vec<u8>, i64) {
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
    scratch.prev_d.resize(stride, 0);
    scratch.prev_h.resize(stride, 0);
    scratch.prev_v.resize(stride, 0);
    scratch.curr_d.resize(stride, 0);
    scratch.curr_h.resize(stride, 0);
    scratch.curr_v.resize(stride, 0);

    let is_guided = col_map1.is_some() && col_map2.is_some();
    if is_guided {
        scratch.row_ranges =
            find_row_ranges(col_map1.unwrap(), col_map2.unwrap(), params.guided_alignment_radius);
    }

    let p1_ungapped = detect_single_ungapped(p1, &mut scratch.seq1_syms);
    let is_seq_seq = p1_ungapped && detect_single_ungapped(p2, &mut scratch.seq2_syms);
    let is_seq_prof = !is_guided && p1_ungapped;

    if is_seq_seq {
        let sm = params.matrix_type.table();
        let dp_mat = &mut scratch.dp_mat;
        let prev_d = &mut scratch.prev_d;
        let prev_h = &mut scratch.prev_h;
        let prev_v = &mut scratch.prev_v;
        let curr_d = &mut scratch.curr_d;
        let curr_h = &mut scratch.curr_h;
        let curr_v = &mut scratch.curr_v;
        let seq1_syms = &scratch.seq1_syms;
        let seq2_syms = &scratch.seq2_syms;

        prev_d[0] = 0;
        prev_h[0] = -SCORE_INF;
        prev_v[0] = -SCORE_INF;
        dp_mat[0] = 0;
        if w2 >= 1 {
            prev_d[1] = -SCORE_INF;
            prev_h[1] = gap_term_open;
            prev_v[1] = -SCORE_INF;
            dp_mat[1] = DIR_H | (DIR_H << 2) | (DIR_H << 4);
        }
        for j in 2..=w2 {
            prev_d[j] = -SCORE_INF;
            prev_h[j] = prev_h[j - 1] + gap_term_ext;
            prev_v[j] = -SCORE_INF;
            dp_mat[j] = DIR_H | (DIR_H << 2) | (DIR_H << 4);
        }
        if w2 >= 1 {
            prev_h[w2] = -SCORE_INF;
        }

        for i in 1..=w1 {
            curr_d[0] = -SCORE_INF;
            curr_h[0] = -SCORE_INF;
            let row_off = i * stride;
            let dp_row = &mut dp_mat[row_off..row_off + stride];
            dp_row[0] = DIR_V | (DIR_V << 2) | (DIR_V << 4);
            curr_v[0] = if i < w1 {
                prev_d[0].max(prev_v[0]) + if i == 1 { gap_term_open } else { gap_term_ext }
            } else {
                -SCORE_INF
            };

            let score_row = &sm[seq1_syms[i - 1] as usize];
            let (h_go, h_ge) = if i < w1 {
                (gap_open, gap_ext)
            } else {
                (gap_term_open, gap_term_ext)
            };

            if w2 >= 2 {
                unsafe {
                    famsa_cpu_dp_row_seqseq(
                        prev_d.as_ptr(),
                        prev_h.as_ptr(),
                        prev_v.as_ptr(),
                        curr_d.as_mut_ptr(),
                        curr_h.as_mut_ptr(),
                        curr_v.as_mut_ptr(),
                        score_row.as_ptr(),
                        seq2_syms.as_ptr(),
                        h_go,
                        h_ge,
                        gap_open,
                        gap_ext,
                        1,
                        (w2 - 1) as u32,
                        dp_row.as_mut_ptr(),
                    );
                }
            }
            if w2 >= 1 {
                // Terminal column j == w2 uses terminal V gap penalties.
                unsafe {
                    famsa_cpu_dp_row_seqseq(
                        prev_d.as_ptr(),
                        prev_h.as_ptr(),
                        prev_v.as_ptr(),
                        curr_d.as_mut_ptr(),
                        curr_h.as_mut_ptr(),
                        curr_v.as_mut_ptr(),
                        score_row.as_ptr(),
                        seq2_syms.as_ptr(),
                        h_go,
                        h_ge,
                        gap_term_open,
                        gap_term_ext,
                        w2 as u32,
                        w2 as u32,
                        dp_row.as_mut_ptr(),
                    );
                }
            }

            std::mem::swap(prev_d, curr_d);
            std::mem::swap(prev_h, curr_h);
            std::mem::swap(prev_v, curr_v);
        }

        let (last_d, last_h, last_v) = (prev_d[w2], prev_h[w2], prev_v[w2]);
        let (mut dir, total_score) = if last_d >= last_h && last_d >= last_v {
            (DIR_D, last_d)
        } else if last_h > last_v {
            (DIR_H, last_h)
        } else {
            (DIR_V, last_v)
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
        return (rev_path, total_score);
    }

    // Precompute factorized column-2 gap costs once for the whole DP
    scratch.p2_n_sym.resize(stride, 0);
    scratch.v_gap_start.resize(stride, 0);
    scratch.v_gap_cont.resize(stride, 0);
    scratch.gaps_p2_change.resize(stride, 0);
    if is_seq_prof {
        scratch.p2_gap_open.resize(stride, 0);
        scratch.p2_gap_ext.resize(stride, 0);
        scratch.p2_gap_term_open.resize(stride, 0);
        scratch.p2_gap_term_ext.resize(stride, 0);
        for j in 0..=w2 {
            scratch.p2_gap_open[j] = p2.scores[j][GAP_OPEN];
            scratch.p2_gap_ext[j] = p2.scores[j][GAP_EXT];
            scratch.p2_gap_term_open[j] = p2.scores[j][GAP_TERM_OPEN];
            scratch.p2_gap_term_ext[j] = p2.scores[j][GAP_TERM_EXT];
        }
    }

    for j in 1..=w2 {
        let c2 = &p2.counters[j];
        let mut n_sym = 0i64;
        for &v in c2.iter().take(NO_AMINOACIDS) {
            n_sym += v as i64;
        }
        scratch.p2_n_sym[j] = n_sym;
        let (so, se, sto, ste) = dp_gap_start(j, w2, p2.n_seqs, p2);
        let (ce, cte) = dp_gap_cont(j, w2, p2.n_seqs, p2);
        scratch.v_gap_start[j] =
            gap_open * so + gap_ext * se + gap_term_open * sto + gap_term_ext * ste;
        scratch.v_gap_cont[j] = gap_ext * ce + gap_term_ext * cte;
        let n_chg = c2[GAP_OPEN] as i64;
        let n_tchg = c2[GAP_TERM_OPEN] as i64;
        scratch.gaps_p2_change[j] =
            n_chg * (gap_ext - gap_open) + n_tchg * (gap_term_ext - gap_term_open);
    }

    // Pre-transpose p2.scores into unit-stride SoA in a single sequential pass over p2.scores.
    let use_soa = is_seq_prof || w2 >= 8;
    if is_seq_prof {
        let mut used_mask = 0u32;
        for &sym in &scratch.seq1_syms {
            used_mask |= 1u32 << sym;
        }
        let mut active_syms = [0usize; NO_AMINOACIDS];
        let mut n_active = 0usize;
        let mut m = used_mask;
        while m != 0 {
            let k = m.trailing_zeros() as usize;
            m &= m - 1;
            active_syms[n_active] = k;
            n_active += 1;
        }
        scratch.s2_soa.resize(NO_AMINOACIDS * stride, 0);
        let soa = scratch.s2_soa.as_mut_ptr();
        for j in 1..=w2 {
            let s2j = &p2.scores[j];
            for &k in &active_syms[..n_active] {
                unsafe {
                    *soa.add(k * stride + j) = s2j[k];
                }
            }
        }
    } else if use_soa {
        scratch.s2_soa.resize(NO_AMINOACIDS_AND_GAPS * stride, 0);
        scratch.t_row.resize(stride, 0);
        for j in 1..=w2 {
            let s2j = &p2.scores[j];
            for (k, &val) in s2j.iter().enumerate().take(NO_AMINOACIDS_AND_GAPS) {
                scratch.s2_soa[k * stride + j] = val;
            }
        }
    } else {
        scratch.t_row.resize(stride, 0);
    }

    let dp_mat = &mut scratch.dp_mat;
    let prev_d = &mut scratch.prev_d;
    let prev_h = &mut scratch.prev_h;
    let prev_v = &mut scratch.prev_v;
    let curr_d = &mut scratch.curr_d;
    let curr_h = &mut scratch.curr_h;
    let curr_v = &mut scratch.curr_v;
    let s2_soa = &scratch.s2_soa;
    let t_row = &mut scratch.t_row;
    let row_ranges = &scratch.row_ranges;
    let p2_n_sym = &scratch.p2_n_sym;
    let p2_gap_open = &scratch.p2_gap_open;
    let p2_gap_ext = &scratch.p2_gap_ext;
    let p2_gap_term_open = &scratch.p2_gap_term_open;
    let p2_gap_term_ext = &scratch.p2_gap_term_ext;
    let v_gap_start = &scratch.v_gap_start;
    let v_gap_cont = &scratch.v_gap_cont;
    let gaps_p2_change = &scratch.gaps_p2_change;
    let seq1_syms = &scratch.seq1_syms;

    // Row 0 boundary
    prev_d[0] = 0;
    prev_h[0] = -SCORE_INF;
    prev_v[0] = -SCORE_INF;
    dp_mat[0] = 0;
    if w2 >= 1 {
        prev_d[1] = -SCORE_INF;
        prev_h[1] = p2.scores[1][GAP_TERM_OPEN] * card1;
        prev_v[1] = -SCORE_INF;
        dp_mat[1] = DIR_H | (DIR_H << 2) | (DIR_H << 4);
    }
    for j in 2..=w2 {
        prev_d[j] = -SCORE_INF;
        prev_h[j] = prev_h[j - 1] + p2.scores[j][GAP_TERM_EXT] * card1;
        prev_v[j] = -SCORE_INF;
        dp_mat[j] = DIR_H | (DIR_H << 2) | (DIR_H << 4);
    }
    if w2 >= 1 {
        prev_h[w2] = -SCORE_INF;
    }

    if is_seq_prof {
        let p1_gto_card2 = gap_term_open * card2;
        let p1_gte_card2 = gap_term_ext * card2;
        for i in 1..=w1 {
            curr_d[0] = -SCORE_INF;
            curr_h[0] = -SCORE_INF;
            let row_off = i * stride;
            let dp_row = &mut dp_mat[row_off..row_off + stride];
            dp_row[0] = DIR_V | (DIR_V << 2) | (DIR_V << 4);
            curr_v[0] = if i < w1 {
                prev_d[0].max(prev_v[0]) + if i == 1 { p1_gto_card2 } else { p1_gte_card2 }
            } else {
                -SCORE_INF
            };

            let sym = seq1_syms[i - 1] as usize;
            let t_slice = &s2_soa[sym * stride..sym * stride + stride];
            let (h_start_slice, h_cont_slice): (&[i64], &[i64]) = if i < w1 {
                (p2_gap_open, p2_gap_ext)
            } else {
                (p2_gap_term_open, p2_gap_term_ext)
            };

            if i == 1 {
                for j in 1..=w2 {
                    dp_cell_edge(
                        prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
                        j, t_slice[j], 0, gaps_p2_change[j],
                        h_start_slice[j], h_cont_slice[j],
                        v_gap_start[j], v_gap_cont[j],
                        &mut dp_row[j],
                    );
                }
            } else if w2 >= 1 {
                dp_cell_edge(
                    prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
                    1, t_slice[1], 0, gaps_p2_change[1],
                    h_start_slice[1], h_cont_slice[1],
                    v_gap_start[1], v_gap_cont[1],
                    &mut dp_row[1],
                );
                if w2 >= 2 {
                    unsafe {
                        famsa_cpu_dp_row_seqprof(
                            prev_d.as_ptr(),
                            prev_h.as_ptr(),
                            prev_v.as_ptr(),
                            curr_d.as_mut_ptr(),
                            curr_h.as_mut_ptr(),
                            curr_v.as_mut_ptr(),
                            t_slice.as_ptr(),
                            gaps_p2_change.as_ptr(),
                            h_start_slice.as_ptr(),
                            h_cont_slice.as_ptr(),
                            v_gap_start.as_ptr(),
                            v_gap_cont.as_ptr(),
                            2,
                            w2 as u32,
                            dp_row.as_mut_ptr(),
                        );
                    }
                }
            }

            std::mem::swap(prev_d, curr_d);
            std::mem::swap(prev_h, curr_h);
            std::mem::swap(prev_v, curr_v);
        }
    } else {
        let mut col1_syms = [0u32; 32];
        let mut col1_cnts = [0i64; 32];
        let p2_scores = &p2.scores;

        for i in 1..=w1 {
            let p1_gto = p1.scores[i][GAP_TERM_OPEN];
            let p1_gte = p1.scores[i][GAP_TERM_EXT];

            curr_d[0] = -SCORE_INF;
            curr_h[0] = -SCORE_INF;
            let row_off = i * stride;
            let dp_row = &mut dp_mat[row_off..row_off + stride];
            dp_row[0] = DIR_V | (DIR_V << 2) | (DIR_V << 4);

            let (r_lo, r_hi_raw) = if is_guided { row_ranges[i] } else { (0, w2) };
            let r_hi = r_hi_raw.min(w2);
            if r_lo > 0 {
                curr_d[r_lo - 1] = -SCORE_INF;
                curr_h[r_lo - 1] = -SCORE_INF;
                curr_v[r_lo - 1] = -SCORE_INF;
            }

            if i < w1 {
                let prev0 = prev_d[0].max(prev_v[0]);
                curr_v[0] = prev0 + if i == 1 { p1_gto } else { p1_gte } * card2;
                if is_guided {
                    let next_hi = row_ranges[i + 1].1.min(w2);
                    for j in (r_hi + 1)..=next_hi {
                        curr_d[j] = -SCORE_INF;
                        curr_h[j] = -SCORE_INF;
                        curr_v[j] = -SCORE_INF;
                    }
                }
            } else {
                curr_v[0] = -SCORE_INF;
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
            let row_delta_t =
                n_chg1 * (gap_ext - gap_open) + n_tchg1 * (gap_term_ext - gap_term_open);
            let row_h_start =
                gap_open * p1_so + gap_ext * p1_se + gap_term_open * p1_sto + gap_term_ext * p1_ste;
            let row_h_cont = gap_ext * p1_ce + gap_term_ext * p1_cte;

            let j_start = r_lo.max(1);
            if j_start <= r_hi {
                if use_soa {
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
                } else {
                    for (j, slot) in t_row.iter_mut().enumerate().take(r_hi + 1).skip(j_start) {
                        let s2 = &p2_scores[j];
                        let mut acc = 0i64;
                        for k in 0..col1_size {
                            acc += col1_cnts[k] * s2[col1_syms[k] as usize];
                        }
                        *slot = acc;
                    }
                }

                if i == 1 {
                    for j in j_start..=r_hi {
                        let n2 = p2_n_sym[j];
                        dp_cell_edge(
                            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
                            j, t_row[j], n2 * row_delta_t, gaps_p2_change[j] * col1_n_non_gaps,
                            n2 * row_h_start, n2 * row_h_cont,
                            v_gap_start[j] * col1_n_non_gaps, v_gap_cont[j] * col1_n_non_gaps,
                            &mut dp_row[j],
                        );
                    }
                } else {
                    let mut simd_start = j_start;
                    if j_start == 1 {
                        let n2 = p2_n_sym[1];
                        dp_cell_edge(
                            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
                            1, t_row[1], n2 * row_delta_t, gaps_p2_change[1] * col1_n_non_gaps,
                            n2 * row_h_start, n2 * row_h_cont,
                            v_gap_start[1] * col1_n_non_gaps, v_gap_cont[1] * col1_n_non_gaps,
                            &mut dp_row[1],
                        );
                        simd_start = 2;
                    }
                    if simd_start <= r_hi {
                        unsafe {
                            famsa_cpu_dp_row_profprof(
                                prev_d.as_ptr(),
                                prev_h.as_ptr(),
                                prev_v.as_ptr(),
                                curr_d.as_mut_ptr(),
                                curr_h.as_mut_ptr(),
                                curr_v.as_mut_ptr(),
                                t_row.as_ptr(),
                                gaps_p2_change.as_ptr(),
                                p2_n_sym.as_ptr(),
                                v_gap_start.as_ptr(),
                                v_gap_cont.as_ptr(),
                                col1_n_non_gaps,
                                row_delta_t,
                                row_h_start,
                                row_h_cont,
                                simd_start as u32,
                                r_hi as u32,
                                dp_row.as_mut_ptr(),
                            );
                        }
                    }
                }
            }

            std::mem::swap(prev_d, curr_d);
            std::mem::swap(prev_h, curr_h);
            std::mem::swap(prev_v, curr_v);
        }
    }

    // Traceback
    let (last_d, last_h, last_v) = (prev_d[w2], prev_h[w2], prev_v[w2]);
    let (mut dir, total_score) = if last_d >= last_h && last_d >= last_v {
        (DIR_D, last_d)
    } else if last_h > last_v {
        (DIR_H, last_h)
    } else {
        (DIR_V, last_v)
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
    (rev_path, total_score)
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

    let mut counters = Vec::with_capacity(new_w + 1);
    let mut scores = Vec::with_capacity(new_w + 1);
    counters.push([0i32; NO_SYMBOLS]);
    let mut s0 = [0i64; NO_SYMBOLS];
    s0[GAP_OPEN] = gap_open * n_seqs as i64;
    s0[GAP_EXT] = gap_ext * n_seqs as i64;
    s0[GAP_TERM_OPEN] = gap_term_open * n_seqs as i64;
    s0[GAP_TERM_EXT] = gap_term_ext * n_seqs as i64;
    scores.push(s0);

    let d_gap = gap_ext - gap_open;
    let d_term = gap_term_ext - gap_term_open;

    let mut i = 0usize;
    let mut j = 0usize;
    let mut prev_dir = DIR_D;
    let mut t_gap1 = 0i32;
    let mut t_term1 = 0i32;
    let mut t_gap2 = 0i32;
    let mut t_term2 = 0i32;
    let mut left1 = (0i32, 0i32, 0i32, 0i32);
    let mut left2 = (0i32, 0i32, 0i32, 0i32);

    for &dir in path {
        match dir {
            DIR_D => {
                i += 1;
                j += 1;
                let p1c = &p1.counters[i];
                let p1s = &p1.scores[i];
                let p2c = &p2.counters[j];
                let p2s = &p2.scores[j];
                let mut c = [0i32; NO_SYMBOLS];
                let mut s = [0i64; NO_SYMBOLS];
                for k in 0..NO_SYMBOLS {
                    c[k] = p1c[k] + p2c[k];
                    s[k] = p1s[k] + p2s[k];
                }
                let tg = t_gap1 + t_gap2;
                let tt = t_term1 + t_term2;
                if (tg | tt) != 0 {
                    c[GAP_EXT] += tg;
                    c[GAP_OPEN] -= tg;
                    c[GAP_TERM_EXT] += tt;
                    c[GAP_TERM_OPEN] -= tt;
                    let gc = tg as i64 * d_gap + tt as i64 * d_term;
                    for v in s.iter_mut().take(NO_AMINOACIDS) {
                        *v += gc;
                    }
                }
                counters.push(c);
                scores.push(s);
                t_gap1 = 0;
                t_term1 = 0;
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
                j += 1;
                let mut c = p2.counters[j];
                let mut s = p2.scores[j];
                c[GAP_OPEN] += no - t_gap2;
                c[GAP_EXT] += ne + t_gap2;
                c[GAP_TERM_OPEN] += nto - t_term2;
                c[GAP_TERM_EXT] += nte + t_term2;
                c[GAP_SYM as usize] += p1.n_seqs as i32;
                let gc = no as i64 * gap_open
                    + ne as i64 * gap_ext
                    + nto as i64 * gap_term_open
                    + nte as i64 * gap_term_ext
                    + t_gap2 as i64 * d_gap
                    + t_term2 as i64 * d_term;
                if gc != 0 {
                    for v in s.iter_mut().take(NO_AMINOACIDS) {
                        *v += gc;
                    }
                }
                counters.push(c);
                scores.push(s);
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
                let mut c = p1.counters[i];
                let mut s = p1.scores[i];
                c[GAP_OPEN] += no - t_gap1;
                c[GAP_EXT] += ne + t_gap1;
                c[GAP_TERM_OPEN] += nto - t_term1;
                c[GAP_TERM_EXT] += nte + t_term1;
                c[GAP_SYM as usize] += p2.n_seqs as i32;
                let gc = no as i64 * gap_open
                    + ne as i64 * gap_ext
                    + nto as i64 * gap_term_open
                    + nte as i64 * gap_term_ext
                    + t_gap1 as i64 * d_gap
                    + t_term1 as i64 * d_term;
                if gc != 0 {
                    for v in s.iter_mut().take(NO_AMINOACIDS) {
                        *v += gc;
                    }
                }
                counters.push(c);
                scores.push(s);
                t_gap1 = 0;
                t_term1 = 0;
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

/// Parallel-safe range slice of `construct_merged_profile_in_place` for a single ungapped sequence
/// `p1` merged into `p2` with zero `DIR_V` steps (`path.len() == p2.width`).
/// `j_lo..=j_hi` are 1-based column indices; `i_before` is the count of `DIR_D` entries in `path[0..j_lo-1]`.
/// SAFETY: Callers must ensure disjoint `j_lo..=j_hi` ranges when invoked concurrently on `p2`.
pub(crate) unsafe fn merge_seqprof_inplace_range(
    p1: &Profile,
    p2_counters_ptr: *mut [i32; NO_SYMBOLS],
    p2_scores_ptr: *mut [i64; NO_SYMBOLS],
    path: &[u8],
    j_lo: usize,
    j_hi: usize,
    i_before: usize,
    params: &Params,
) {
    let gap_open = params.gap_open;
    let gap_ext = params.gap_ext;
    let gap_term_open = params.gap_term_open;
    let gap_term_ext = params.gap_term_ext;
    let c_base = p2_counters_ptr as *mut i32;
    let s_base = p2_scores_ptr as *mut i64;
    let mut i = i_before;
    let mut idx = j_lo - 1;
    let end_idx = j_hi;
    while idx < end_idx {
        if path[idx] == DIR_D {
            i += 1;
            let j = idx + 1;
            crate::lcs::famsa_cpu_merge_col_d(
                (*p2_counters_ptr.add(j)).as_mut_ptr(),
                p1.counters[i].as_ptr(),
                (*p2_scores_ptr.add(j)).as_mut_ptr(),
                p1.scores[i].as_ptr(),
            );
            idx += 1;
        } else {
            let run_start = idx;
            while idx < end_idx && path[idx] == DIR_H {
                idx += 1;
            }
            let run_end = idx;
            let is_term = i == 0 || i == p1.width;
            let continued_from_left = run_start > 0 && path[run_start - 1] == DIR_H;
            let first_j = (run_start + 1) as u32;
            let last_j = run_end as u32;
            let (open_slot, open_gc, ext_slot, ext_gc) = if is_term {
                (GAP_TERM_OPEN as u32, gap_term_open, GAP_TERM_EXT as u32, gap_term_ext)
            } else {
                (GAP_OPEN as u32, gap_open, GAP_EXT as u32, gap_ext)
            };
            if continued_from_left {
                crate::lcs::famsa_cpu_merge_seqprof_h_run(
                    c_base, s_base, first_j, last_j, ext_slot, ext_gc,
                );
            } else {
                crate::lcs::famsa_cpu_merge_seqprof_h_run(
                    c_base, s_base, first_j, first_j, open_slot, open_gc,
                );
                if first_j < last_j {
                    crate::lcs::famsa_cpu_merge_seqprof_h_run(
                        c_base, s_base, first_j + 1, last_j, ext_slot, ext_gc,
                    );
                }
            }
        }
    }
}

/// Fast zero-allocation merge when `path` inserts no new columns into `p2` (`path.len() == p2.width`,
/// i.e., zero `DIR_V` steps); mutates owned `p2` in place with bit-identical counters and scores.
fn construct_merged_profile_in_place(
    p1: &Profile,
    mut p2: Profile,
    path: &[u8],
    total_score: i64,
    params: &Params,
) -> Profile {
    if path.len() != p2.width {
        return construct_merged_profile(p1, &p2, path, total_score, params);
    }

    let n_seqs = p1.n_seqs + p2.n_seqs;
    let gap_open = params.gap_open;
    let gap_ext = params.gap_ext;
    let gap_term_open = params.gap_term_open;
    let gap_term_ext = params.gap_term_ext;
    let d_gap = gap_ext - gap_open;
    let d_term = gap_term_ext - gap_term_open;

    p2.n_seqs = n_seqs;
    p2.total_score = total_score;
    p2.scores[0][GAP_OPEN] = gap_open * n_seqs as i64;
    p2.scores[0][GAP_EXT] = gap_ext * n_seqs as i64;
    p2.scores[0][GAP_TERM_OPEN] = gap_term_open * n_seqs as i64;
    p2.scores[0][GAP_TERM_EXT] = gap_term_ext * n_seqs as i64;

    // Fast path: p1 is a single ungapped sequence (the dominant >90% case in large single-linkage trees).
    // Because p1 has zero gap counters, t_gap1 == t_term1 == 0 everywhere and contiguous DIR_H runs
    // update counters/scores with AVX2 run-length batching.
    if p1.n_seqs == 1
        && p1.counters[1..=p1.width]
            .iter()
            .all(|c| c[GAP_SYM as usize] == 0)
    {
        let c_ptr = p2.counters.as_mut_ptr() as *mut i32;
        let s_ptr = p2.scores.as_mut_ptr() as *mut i64;
        let mut i = 0usize;
        let mut idx = 0usize;
        let w2 = path.len();
        while idx < w2 {
            if path[idx] == DIR_D {
                i += 1;
                let j = idx + 1;
                unsafe {
                    crate::lcs::famsa_cpu_merge_col_d(
                        p2.counters[j].as_mut_ptr(),
                        p1.counters[i].as_ptr(),
                        p2.scores[j].as_mut_ptr(),
                        p1.scores[i].as_ptr(),
                    );
                }
                idx += 1;
            } else {
                // Contiguous DIR_H run [idx..run_end) -> columns [idx+1..=run_end]
                let run_start = idx;
                while idx < w2 && path[idx] == DIR_H {
                    idx += 1;
                }
                let run_end = idx;
                let is_term = i == 0 || i == p1.width;
                let first_j = (run_start + 1) as u32;
                let last_j = run_end as u32;
                let (open_slot, open_gc, ext_slot, ext_gc) = if is_term {
                    (GAP_TERM_OPEN as u32, gap_term_open, GAP_TERM_EXT as u32, gap_term_ext)
                } else {
                    (GAP_OPEN as u32, gap_open, GAP_EXT as u32, gap_ext)
                };
                unsafe {
                    crate::lcs::famsa_cpu_merge_seqprof_h_run(
                        c_ptr, s_ptr, first_j, first_j, open_slot, open_gc,
                    );
                    if first_j < last_j {
                        crate::lcs::famsa_cpu_merge_seqprof_h_run(
                            c_ptr, s_ptr, first_j + 1, last_j, ext_slot, ext_gc,
                        );
                    }
                }
            }
        }
        return p2;
    }

    let mut i = 0usize;
    let mut j = 0usize;
    let mut prev_dir = DIR_D;
    let mut t_gap1 = 0i32;
    let mut t_term1 = 0i32;
    let mut left1 = (0i32, 0i32, 0i32, 0i32);

    for &dir in path {
        match dir {
            DIR_D => {
                i += 1;
                j += 1;
                unsafe {
                    crate::lcs::famsa_cpu_merge_col_d(
                        p2.counters[j].as_mut_ptr(),
                        p1.counters[i].as_ptr(),
                        p2.scores[j].as_mut_ptr(),
                        p1.scores[i].as_ptr(),
                    );
                }
                if (t_gap1 | t_term1) != 0 {
                    let c = &mut p2.counters[j];
                    c[GAP_EXT] += t_gap1;
                    c[GAP_OPEN] -= t_gap1;
                    c[GAP_TERM_EXT] += t_term1;
                    c[GAP_TERM_OPEN] -= t_term1;
                    let gc = t_gap1 as i64 * d_gap + t_term1 as i64 * d_term;
                    unsafe {
                        crate::lcs::famsa_cpu_add_gc_24(p2.scores[j].as_mut_ptr(), gc);
                    }
                }
                t_gap1 = 0;
                t_term1 = 0;
                left1 = (0, 0, 0, 0);
            }
            DIR_H => {
                let (no, ne, nto, nte) = if prev_dir == DIR_H {
                    solve_gaps_continuing(
                        i,
                        p1.width,
                        p1.n_seqs as i32,
                        left1.0,
                        left1.1,
                        left1.2,
                        left1.3,
                    )
                } else {
                    let (tg, tt, no, ne, nto, nte) =
                        solve_gaps_starting(i, p1.width, p1.n_seqs as i32, p1);
                    t_gap1 += tg;
                    t_term1 = tt;
                    (no, ne, nto, nte)
                };
                left1 = (no, ne, nto, nte);
                j += 1;
                let c = &mut p2.counters[j];
                c[GAP_OPEN] += no;
                c[GAP_EXT] += ne;
                c[GAP_TERM_OPEN] += nto;
                c[GAP_TERM_EXT] += nte;
                c[GAP_SYM as usize] += p1.n_seqs as i32;
                let gc = no as i64 * gap_open
                    + ne as i64 * gap_ext
                    + nto as i64 * gap_term_open
                    + nte as i64 * gap_term_ext;
                if gc != 0 {
                    unsafe {
                        crate::lcs::famsa_cpu_add_gc_24(p2.scores[j].as_mut_ptr(), gc);
                    }
                }
            }
            _ => unreachable!("path.len() == p2.width forbids DIR_V"),
        }
        prev_dir = dir;
    }

    p2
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage2ExecInfo {
    pub backend: String,
    pub gpu_waves: usize,
    pub cpu_waves: usize,
    pub gpu_fallbacks: usize,
}

fn want_gpu_wave_dp(cuda: Option<&CudaBackend>) -> bool {
    if cuda.is_none() {
        return false;
    }
    std::env::var("FAMSA_GPU_WAVE_DP")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Progressive alignment returning `(root_width, leaf_col_maps, root_profile, actual_stage2_exec_info)`.
/// Always reports the ACTUAL executed backend after alignment completes (never claiming `cuda_wave_dp`
/// when waves fell below the 32,768-cell threshold or fell back to CPU).
pub fn run_progressive_alignment_with_info(
    unique_seqs: &[&Sequence],
    tree: &TreeStructure,
    params: &Params,
    cuda: Option<&CudaBackend>,
) -> (usize, Vec<Vec<u32>>, Profile, Stage2ExecInfo) {
    if !want_gpu_wave_dp(cuda) {
        let (w, cm, p) = wavefront::run_progressive_cpu_dynamic(unique_seqs, tree, params);
        return (
            w,
            cm,
            p,
            Stage2ExecInfo {
                backend: "cpu_simd_wavefront".to_string(),
                gpu_waves: 0,
                cpu_waves: 0,
                gpu_fallbacks: 0,
            },
        );
    }
    run_progressive_impl(unique_seqs, tree, params, cuda, None)
}

/// Progressive alignment with Dynamic Critical-Path + Wavefront CPU SIMD Scheduling by default
/// (or opt-in legacy Wave-Parallel GPU DP via `FAMSA_GPU_WAVE_DP=1`) and Lazy Tree-Op Gap Materialization.
/// Returns (root_width, unique_leaf_col_maps[0..n_unique-1], root_profile).
pub fn run_progressive_alignment(
    unique_seqs: &[&Sequence],
    tree: &TreeStructure,
    params: &Params,
    cuda: Option<&CudaBackend>,
) -> (usize, Vec<Vec<u32>>, Profile) {
    let (w, cm, p, _) = run_progressive_alignment_with_info(unique_seqs, tree, params, cuda);
    (w, cm, p)
}

fn run_progressive_impl(
    unique_seqs: &[&Sequence],
    tree: &TreeStructure,
    params: &Params,
    cuda: Option<&CudaBackend>,
    batch_width: Option<usize>,
) -> (usize, Vec<Vec<u32>>, Profile, Stage2ExecInfo) {
    let n = unique_seqs.len();
    if n == 1 {
        let p = Profile::from_single_seq(unique_seqs[0], params);
        let cmap: Vec<u32> = (0..unique_seqs[0].data.len() as u32).collect();
        return (
            unique_seqs[0].data.len(),
            vec![cmap],
            p,
            Stage2ExecInfo {
                backend: "trivial".to_string(),
                gpu_waves: 0,
                cpu_waves: 0,
                gpu_fallbacks: 0,
            },
        );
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
    let mut gpu_waves = 0usize;
    let mut cpu_waves = 0usize;
    let mut gpu_fallbacks = 0usize;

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
                    gpu_waves += 1;
                    Some(res)
                } else {
                    gpu_fallbacks += 1;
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
        } else {
            cpu_waves += 1;
            if tasks.len() >= 2 {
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
            }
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

    let backend = if gpu_waves > 0 && cpu_waves == 0 {
        "cuda_wave_dp"
    } else if gpu_waves > 0 {
        "cuda_wave_dp_hybrid"
    } else {
        "cpu_wave_fallback"
    }
    .to_string();

    (
        root_width,
        leaf_col_maps,
        root_profile,
        Stage2ExecInfo {
            backend,
            gpu_waves,
            cpu_waves,
            gpu_fallbacks,
        },
    )
}
