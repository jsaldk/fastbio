//! Dynamic critical-path CPU scheduler + lock-free staggered column-band wavefront DP.
//! Integrates `#97`'s iterative critical-path depth priority without wave barriers,
//! lets idle workers join large tail merges in parallel with band-local L2 cache slices,
//! and preserves 100% bit-identical DP cells, traceback paths, and merged profiles.

use super::batches::compute_node_depths;
use super::{
    align_prof_prof_owned, construct_merged_profile, construct_merged_profile_in_place,
    detect_single_ungapped, dp_cell_edge, dp_gap_cont, dp_gap_start, merge_seqprof_inplace_range,
    should_swap_profiles, DpScratch, Profile, DIR_D, DIR_H, DIR_V,
};
use crate::lcs::{
    famsa_cpu_dp_dot_row, famsa_cpu_dp_row_profprof, famsa_cpu_dp_row_seqprof,
};
use crate::params::{
    Params, GAP_EXT, GAP_OPEN, GAP_TERM_EXT, GAP_TERM_OPEN, NO_AMINOACIDS,
    NO_AMINOACIDS_AND_GAPS, SCORE_INF,
};
use crate::sequence::Sequence;
use crate::tree::TreeStructure;
use std::cell::UnsafeCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

const SCRATCH_DP_CAP_BYTES: usize = 32 * 1024 * 1024;
const WF_POOL_DP_CAP_BYTES: usize = 64 * 1024 * 1024;

#[repr(align(64))]
struct BandProgress {
    done_row: AtomicUsize,
}

struct BoundaryStrip {
    d: Vec<i64>,
    h: Vec<i64>,
    v: Vec<i64>,
}

struct Row1Meta {
    col1_size: u8,
    col1_syms: [u32; NO_AMINOACIDS_AND_GAPS],
    col1_cnts: [i64; NO_AMINOACIDS_AND_GAPS],
    col1_n_non_gaps: i64,
    row_delta_t: i64,
    row_h_start: i64,
    row_h_cont: i64,
    p1_gto: i64,
    p1_gte: i64,
}

enum WavefrontMode {
    SeqProf {
        seq1_syms: Vec<u8>,
        used_mask: u32,
    },
    ProfProf {
        rows: Vec<Row1Meta>,
    },
}

struct MergePlan {
    path: Vec<u8>,
    ranges: Vec<(usize, usize, usize)>, // (j_lo, j_hi, i_before)
    b_counters_ptr: *mut [i32; crate::params::NO_SYMBOLS],
    b_scores_ptr: *mut [i64; crate::params::NO_SYMBOLS],
}

pub(super) struct WavefrontJob {
    a: Profile,
    b: UnsafeCell<Profile>,
    gap_open: i64,
    gap_ext: i64,
    gap_term_open: i64,
    gap_term_ext: i64,
    stride: usize,
    block_rows: usize,
    bands: Vec<(usize, usize)>,
    row0_h: Vec<i64>,
    mode: WavefrontMode,
    dp_mat: UnsafeCell<Vec<u8>>,
    strips: Vec<UnsafeCell<BoundaryStrip>>,
    progress: Vec<BandProgress>,
    next_band: AtomicUsize,
    bands_done: AtomicUsize,
    final_cell: Mutex<(i64, i64, i64)>,
    merge_plan: UnsafeCell<Option<MergePlan>>,
    merge_ready: AtomicUsize,
    merge_next: AtomicUsize,
    merge_done: AtomicUsize,
}

// SAFETY:
// - `dp_mat` rows 1..=w1 are written exclusively by band `b` on disjoint columns `bands[b]`
//   (plus col 0 for band 0), and read only after `bands_done == bands.len()`.
// - `strips[b]` is written only by band `b` before `progress[b].done_row.store(..., Release)`
//   and read only by band `b + 1` after `progress[b].done_row.load(Acquire) >= row_end`.
// - `merge_plan` raw pointers point into `self.b`'s owned buffers and are written only on
//   disjoint `[j_lo..=j_hi]` column ranges after `bands_done == bands.len()` and before
//   `merge_done == n_chunks`.
unsafe impl Sync for WavefrontJob {}
unsafe impl Send for WavefrontJob {}

#[derive(Default)]
pub(super) struct BandScratch {
    v_gap_start: Vec<i64>,
    v_gap_cont: Vec<i64>,
    gaps_p2_change: Vec<i64>,
    prev_d: Vec<i64>,
    prev_h: Vec<i64>,
    prev_v: Vec<i64>,
    curr_d: Vec<i64>,
    curr_h: Vec<i64>,
    curr_v: Vec<i64>,
    p2_gap_open: Vec<i64>,
    p2_gap_ext: Vec<i64>,
    p2_gap_term_open: Vec<i64>,
    p2_gap_term_ext: Vec<i64>,
    p2_n_sym: Vec<i64>,
    s2_soa: Vec<i64>,
    t_row: Vec<i64>,
}

fn compute_bands(w1: usize, w2: usize, max_k: usize) -> Vec<(usize, usize)> {
    let k = max_k.min(w2 / 128).min(w1 / 4).max(1);
    let mut bands = Vec::with_capacity(k);
    let mut lo = 1usize;
    for b in 1..k {
        let target = (b * w2) / k;
        let rem_bands = k - b;
        let max_lo = w2.saturating_sub(rem_bands * 64);
        let min_lo = lo + 64;
        if min_lo > max_lo {
            break;
        }
        let next_lo = ((target + 31) & !63).clamp(min_lo, max_lo);
        bands.push((lo, next_lo - 1));
        lo = next_lo;
    }
    bands.push((lo, w2));
    bands
}

impl WavefrontJob {
    pub(super) fn new(
        a: Profile,
        b: Profile,
        params: &Params,
        max_k: usize,
        mut dp_mat: Vec<u8>,
    ) -> Result<Self, (Profile, Profile, Vec<u8>)> {
        let w1 = a.width;
        let w2 = b.width;
        if w1 < 16 || w2 < 256 || max_k < 2 || (a.n_seqs == 1 && b.n_seqs == 1) {
            return Err((a, b, dp_mat));
        }
        let bands = compute_bands(w1, w2, max_k);
        if bands.len() < 2 {
            return Err((a, b, dp_mat));
        }
        let block_rows = (w1 / (4 * bands.len())).clamp(4, 16);

        let mut seq1_syms = Vec::new();
        let is_seq_prof = detect_single_ungapped(&a, &mut seq1_syms);
        let mode = if is_seq_prof {
            let mut used_mask = 0u32;
            for &sym in &seq1_syms {
                used_mask |= 1u32 << sym;
            }
            WavefrontMode::SeqProf {
                seq1_syms,
                used_mask,
            }
        } else {
            let mut rows = Vec::with_capacity(w1 + 1);
            rows.push(Row1Meta {
                col1_size: 0,
                col1_syms: [0; NO_AMINOACIDS_AND_GAPS],
                col1_cnts: [0; NO_AMINOACIDS_AND_GAPS],
                col1_n_non_gaps: 0,
                row_delta_t: 0,
                row_h_start: 0,
                row_h_cont: 0,
                p1_gto: 0,
                p1_gte: 0,
            });
            for i in 1..=w1 {
                let c1 = &a.counters[i];
                let mut col1_syms = [0u32; NO_AMINOACIDS_AND_GAPS];
                let mut col1_cnts = [0i64; NO_AMINOACIDS_AND_GAPS];
                let mut col1_size = 0usize;
                let mut col1_n_non_gaps = 0i64;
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
                let (p1_so, p1_se, p1_sto, p1_ste) = dp_gap_start(i, w1, a.n_seqs, &a);
                let (p1_ce, p1_cte) = dp_gap_cont(i, w1, a.n_seqs, &a);
                let n_chg1 = c1[GAP_OPEN] as i64;
                let n_tchg1 = c1[GAP_TERM_OPEN] as i64;
                let row_delta_t = n_chg1 * (params.gap_ext - params.gap_open)
                    + n_tchg1 * (params.gap_term_ext - params.gap_term_open);
                let row_h_start = params.gap_open * p1_so
                    + params.gap_ext * p1_se
                    + params.gap_term_open * p1_sto
                    + params.gap_term_ext * p1_ste;
                let row_h_cont = params.gap_ext * p1_ce + params.gap_term_ext * p1_cte;
                rows.push(Row1Meta {
                    col1_size: col1_size as u8,
                    col1_syms,
                    col1_cnts,
                    col1_n_non_gaps,
                    row_delta_t,
                    row_h_start,
                    row_h_cont,
                    p1_gto: a.scores[i][GAP_TERM_OPEN],
                    p1_gte: a.scores[i][GAP_TERM_EXT],
                });
            }
            WavefrontMode::ProfProf { rows }
        };

        // Pad row stride to 64-byte alignment so band boundaries never share cache lines.
        let stride = (w2 + 1 + 63) & !63;
        let needed = (w1 + 1) * stride;
        if dp_mat.len() < needed {
            dp_mat.resize(needed, 0);
        }
        let card1 = a.n_seqs as i64;
        let mut row0_h = vec![-SCORE_INF; w2 + 1];
        dp_mat[0] = 0;
        if w2 >= 1 {
            row0_h[1] = b.scores[1][GAP_TERM_OPEN] * card1;
            dp_mat[1] = DIR_H | (DIR_H << 2) | (DIR_H << 4);
        }
        for j in 2..=w2 {
            row0_h[j] = row0_h[j - 1] + b.scores[j][GAP_TERM_EXT] * card1;
            dp_mat[j] = DIR_H | (DIR_H << 2) | (DIR_H << 4);
        }
        if w2 >= 1 {
            row0_h[w2] = -SCORE_INF;
        }

        let n_bands = bands.len();
        let mut strips = Vec::with_capacity(n_bands.saturating_sub(1));
        for &( _, col_hi) in bands.iter().take(n_bands - 1) {
            let mut d = vec![0i64; w1 + 1];
            let mut h = vec![0i64; w1 + 1];
            let mut v = vec![0i64; w1 + 1];
            d[0] = -SCORE_INF;
            h[0] = row0_h[col_hi];
            v[0] = -SCORE_INF;
            strips.push(UnsafeCell::new(BoundaryStrip { d, h, v }));
        }
        let progress = (0..n_bands.saturating_sub(1))
            .map(|_| BandProgress {
                done_row: AtomicUsize::new(0),
            })
            .collect();

        Ok(Self {
            a,
            b: UnsafeCell::new(b),
            gap_open: params.gap_open,
            gap_ext: params.gap_ext,
            gap_term_open: params.gap_term_open,
            gap_term_ext: params.gap_term_ext,
            stride,
            block_rows,
            bands,
            row0_h,
            mode,
            dp_mat: UnsafeCell::new(dp_mat),
            strips,
            progress,
            next_band: AtomicUsize::new(0),
            bands_done: AtomicUsize::new(0),
            final_cell: Mutex::new((0, 0, 0)),
            merge_plan: UnsafeCell::new(None),
            merge_ready: AtomicUsize::new(0),
            merge_next: AtomicUsize::new(0),
            merge_done: AtomicUsize::new(0),
        })
    }

    #[inline]
    pub(super) fn claim_band(&self) -> Option<usize> {
        let b = self.next_band.fetch_add(1, Ordering::AcqRel);
        if b < self.bands.len() {
            Some(b)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn claim_merge_chunk(&self) -> Option<usize> {
        let n_chunks = self.merge_ready.load(Ordering::Acquire);
        if n_chunks == 0 {
            return None;
        }
        let c = self.merge_next.fetch_add(1, Ordering::AcqRel);
        if c < n_chunks {
            Some(c)
        } else {
            None
        }
    }

    pub(super) fn execute_merge_chunk(&self, chunk_idx: usize, params: &Params) {
        unsafe {
            let plan = (*self.merge_plan.get()).as_ref().expect("merge plan ready");
            let (j_lo, j_hi, i_before) = plan.ranges[chunk_idx];
            merge_seqprof_inplace_range(
                &self.a,
                plan.b_counters_ptr,
                plan.b_scores_ptr,
                &plan.path,
                j_lo,
                j_hi,
                i_before,
                params,
            );
        }
        self.merge_done.fetch_add(1, Ordering::Release);
    }

    pub(super) fn execute_band(&self, band_idx: usize, bs: &mut BandScratch) {
        let b_prof = unsafe { &*self.b.get() };
        let w1 = self.a.width;
        let w2 = b_prof.width;
        let card2 = b_prof.n_seqs as i64;
        let n_bands = self.bands.len();
        let (col_lo, col_hi) = self.bands[band_idx];
        let local_w = col_hi - col_lo + 1;
        let local_stride = local_w + 1;

        let gap_open = self.gap_open;
        let gap_ext = self.gap_ext;
        let gap_term_open = self.gap_term_open;
        let gap_term_ext = self.gap_term_ext;

        // Band-local precomputation (reused per-worker scratch, zero per-band heap allocs).
        bs.v_gap_start.resize(local_stride, 0);
        bs.v_gap_cont.resize(local_stride, 0);
        bs.gaps_p2_change.resize(local_stride, 0);
        let v_gap_start = &mut bs.v_gap_start;
        let v_gap_cont = &mut bs.v_gap_cont;
        let gaps_p2_change = &mut bs.gaps_p2_change;

        for lj in 1..=local_w {
            let gj = col_lo + lj - 1;
            let c2 = &b_prof.counters[gj];
            let (so, se, sto, ste) = dp_gap_start(gj, w2, b_prof.n_seqs, b_prof);
            let (ce, cte) = dp_gap_cont(gj, w2, b_prof.n_seqs, b_prof);
            v_gap_start[lj] =
                gap_open * so + gap_ext * se + gap_term_open * sto + gap_term_ext * ste;
            v_gap_cont[lj] = gap_ext * ce + gap_term_ext * cte;
            let n_chg = c2[GAP_OPEN] as i64;
            let n_tchg = c2[GAP_TERM_OPEN] as i64;
            gaps_p2_change[lj] =
                n_chg * (gap_ext - gap_open) + n_tchg * (gap_term_ext - gap_term_open);
        }

        bs.prev_d.resize(local_stride, -SCORE_INF);
        bs.prev_h.resize(local_stride, -SCORE_INF);
        bs.prev_v.resize(local_stride, -SCORE_INF);
        bs.curr_d.resize(local_stride, 0);
        bs.curr_h.resize(local_stride, 0);
        bs.curr_v.resize(local_stride, 0);
        bs.prev_d[..local_stride].fill(-SCORE_INF);
        bs.prev_v[..local_stride].fill(-SCORE_INF);
        let prev_d = &mut bs.prev_d;
        let prev_h = &mut bs.prev_h;
        let prev_v = &mut bs.prev_v;
        let curr_d = &mut bs.curr_d;
        let curr_h = &mut bs.curr_h;
        let curr_v = &mut bs.curr_v;

        if band_idx == 0 {
            prev_d[0] = 0;
            prev_h[0] = -SCORE_INF;
            prev_v[0] = -SCORE_INF;
        } else {
            prev_d[0] = -SCORE_INF;
            prev_h[0] = self.row0_h[col_lo - 1];
            prev_v[0] = -SCORE_INF;
        }
        for lj in 1..=local_w {
            prev_h[lj] = self.row0_h[col_lo + lj - 1];
        }

        let dp_base_ptr = unsafe { (*self.dp_mat.get()).as_mut_ptr() };
        let stride = self.stride;

        match &self.mode {
            WavefrontMode::SeqProf {
                seq1_syms,
                used_mask,
            } => {
                bs.p2_gap_open.resize(local_stride, 0);
                bs.p2_gap_ext.resize(local_stride, 0);
                bs.p2_gap_term_open.resize(local_stride, 0);
                bs.p2_gap_term_ext.resize(local_stride, 0);
                let p2_gap_open = &mut bs.p2_gap_open;
                let p2_gap_ext = &mut bs.p2_gap_ext;
                let p2_gap_term_open = &mut bs.p2_gap_term_open;
                let p2_gap_term_ext = &mut bs.p2_gap_term_ext;

                let mut active_syms = [0usize; NO_AMINOACIDS];
                let mut n_active = 0usize;
                let mut m = *used_mask;
                while m != 0 {
                    let k = m.trailing_zeros() as usize;
                    m &= m - 1;
                    active_syms[n_active] = k;
                    n_active += 1;
                }
                bs.s2_soa.resize(NO_AMINOACIDS * local_stride, 0);
                let soa_ptr = bs.s2_soa.as_mut_ptr();
                // Single sequential pass over b_prof.scores[col_lo..=col_hi] (19x fewer L3 reads!)
                for lj in 1..=local_w {
                    let s2j = &b_prof.scores[col_lo + lj - 1];
                    p2_gap_open[lj] = s2j[GAP_OPEN];
                    p2_gap_ext[lj] = s2j[GAP_EXT];
                    p2_gap_term_open[lj] = s2j[GAP_TERM_OPEN];
                    p2_gap_term_ext[lj] = s2j[GAP_TERM_EXT];
                    for &k in &active_syms[..n_active] {
                        unsafe {
                            *soa_ptr.add(k * local_stride + lj) = s2j[k];
                        }
                    }
                }
                let s2_soa = &bs.s2_soa;

                let p1_gto_card2 = gap_term_open * card2;
                let p1_gte_card2 = gap_term_ext * card2;
                let block_rows = self.block_rows;

                let mut row_start = 1usize;
                while row_start <= w1 {
                    let row_end = (row_start + block_rows - 1).min(w1);
                    if band_idx > 0 {
                        let mut spins = 0u32;
                        while self.progress[band_idx - 1].done_row.load(Ordering::Acquire) < row_end
                        {
                            spins = spins.wrapping_add(1);
                            if (spins & 255) == 0 {
                                std::thread::yield_now();
                            } else {
                                std::hint::spin_loop();
                            }
                        }
                    }

                    for i in row_start..=row_end {
                        // Raw base pointer offset by (col_lo - 1) so local j=1..=local_w maps to
                        // disjoint global columns col_lo..=col_hi. Never dereference index 0 for b > 0.
                        let dp_row_ptr = unsafe { dp_base_ptr.add(i * stride + col_lo - 1) };

                        if band_idx == 0 {
                            curr_d[0] = -SCORE_INF;
                            curr_h[0] = -SCORE_INF;
                            unsafe { *dp_row_ptr = DIR_V | (DIR_V << 2) | (DIR_V << 4); }
                            curr_v[0] = if i < w1 {
                                prev_d[0].max(prev_v[0])
                                    + if i == 1 { p1_gto_card2 } else { p1_gte_card2 }
                            } else {
                                -SCORE_INF
                            };
                        } else {
                            let left_strip = unsafe { &*self.strips[band_idx - 1].get() };
                            curr_d[0] = left_strip.d[i];
                            curr_h[0] = left_strip.h[i];
                            curr_v[0] = left_strip.v[i];
                        }

                        let sym = seq1_syms[i - 1] as usize;
                        let t_slice = &s2_soa[sym * local_stride..sym * local_stride + local_stride];
                        let (h_s, h_c): (&[i64], &[i64]) = if i < w1 {
                            (&p2_gap_open, &p2_gap_ext)
                        } else {
                            (&p2_gap_term_open, &p2_gap_term_ext)
                        };

                        if i == 1 {
                            for lj in 1..=local_w {
                                dp_cell_edge(
                                    prev_d, prev_h, prev_v,
                                    curr_d, curr_h, curr_v,
                                    lj, t_slice[lj], 0, gaps_p2_change[lj],
                                    h_s[lj], h_c[lj],
                                    v_gap_start[lj], v_gap_cont[lj],
                                    unsafe { &mut *dp_row_ptr.add(lj) },
                                );
                            }
                        } else if band_idx == 0 {
                            dp_cell_edge(
                                prev_d, prev_h, prev_v,
                                curr_d, curr_h, curr_v,
                                1, t_slice[1], 0, gaps_p2_change[1],
                                h_s[1], h_c[1],
                                v_gap_start[1], v_gap_cont[1],
                                unsafe { &mut *dp_row_ptr.add(1) },
                            );
                            if local_w >= 2 {
                                unsafe {
                                    famsa_cpu_dp_row_seqprof(
                                        prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                                        curr_d.as_mut_ptr(), curr_h.as_mut_ptr(), curr_v.as_mut_ptr(),
                                        t_slice.as_ptr(), gaps_p2_change.as_ptr(),
                                        h_s.as_ptr(), h_c.as_ptr(),
                                        v_gap_start.as_ptr(), v_gap_cont.as_ptr(),
                                        2, local_w as u32, dp_row_ptr,
                                    );
                                }
                            }
                        } else {
                            unsafe {
                                famsa_cpu_dp_row_seqprof(
                                    prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                                    curr_d.as_mut_ptr(), curr_h.as_mut_ptr(), curr_v.as_mut_ptr(),
                                    t_slice.as_ptr(), gaps_p2_change.as_ptr(),
                                    h_s.as_ptr(), h_c.as_ptr(),
                                    v_gap_start.as_ptr(), v_gap_cont.as_ptr(),
                                    1, local_w as u32, dp_row_ptr,
                                );
                            }
                        }

                        if band_idx + 1 < n_bands {
                            let my_strip = unsafe { &mut *self.strips[band_idx].get() };
                            my_strip.d[i] = curr_d[local_w];
                            my_strip.h[i] = curr_h[local_w];
                            my_strip.v[i] = curr_v[local_w];
                        }

                        std::mem::swap(prev_d, curr_d);
                        std::mem::swap(prev_h, curr_h);
                        std::mem::swap(prev_v, curr_v);
                    }

                    if band_idx + 1 < n_bands {
                        self.progress[band_idx].done_row.store(row_end, Ordering::Release);
                    }
                    row_start = row_end + 1;
                }
            }
            WavefrontMode::ProfProf { rows } => {
                bs.p2_n_sym.resize(local_stride, 0);
                bs.s2_soa.resize(NO_AMINOACIDS_AND_GAPS * local_stride, 0);
                bs.t_row.resize(local_stride, 0);
                let p2_n_sym = &mut bs.p2_n_sym;
                let s2_soa = &mut bs.s2_soa;
                let t_row = &mut bs.t_row;
                for lj in 1..=local_w {
                    let gj = col_lo + lj - 1;
                    let c2 = &b_prof.counters[gj];
                    let mut n_sym = 0i64;
                    for &v in c2.iter().take(NO_AMINOACIDS) {
                        n_sym += v as i64;
                    }
                    p2_n_sym[lj] = n_sym;
                    let s2j = &b_prof.scores[gj];
                    for (k, &val) in s2j.iter().enumerate().take(NO_AMINOACIDS_AND_GAPS) {
                        s2_soa[k * local_stride + lj] = val;
                    }
                }

                let block_rows = self.block_rows;
                let mut row_start = 1usize;
                while row_start <= w1 {
                    let row_end = (row_start + block_rows - 1).min(w1);
                    if band_idx > 0 {
                        let mut spins = 0u32;
                        while self.progress[band_idx - 1].done_row.load(Ordering::Acquire) < row_end
                        {
                            spins = spins.wrapping_add(1);
                            if (spins & 255) == 0 {
                                std::thread::yield_now();
                            } else {
                                std::hint::spin_loop();
                            }
                        }
                    }

                    for i in row_start..=row_end {
                        let rm = &rows[i];
                        let dp_row_ptr = unsafe { dp_base_ptr.add(i * stride + col_lo - 1) };

                        if band_idx == 0 {
                            curr_d[0] = -SCORE_INF;
                            curr_h[0] = -SCORE_INF;
                            unsafe { *dp_row_ptr = DIR_V | (DIR_V << 2) | (DIR_V << 4); }
                            curr_v[0] = if i < w1 {
                                prev_d[0].max(prev_v[0])
                                    + if i == 1 { rm.p1_gto } else { rm.p1_gte } * card2
                            } else {
                                -SCORE_INF
                            };
                        } else {
                            let left_strip = unsafe { &*self.strips[band_idx - 1].get() };
                            curr_d[0] = left_strip.d[i];
                            curr_h[0] = left_strip.h[i];
                            curr_v[0] = left_strip.v[i];
                        }

                        unsafe {
                            famsa_cpu_dp_dot_row(
                                s2_soa.as_ptr(),
                                local_stride as u32,
                                rm.col1_syms.as_ptr(),
                                rm.col1_cnts.as_ptr(),
                                rm.col1_size as u32,
                                1,
                                local_w as u32,
                                t_row.as_mut_ptr(),
                            );
                        }

                        if i == 1 {
                            for lj in 1..=local_w {
                                let n2 = p2_n_sym[lj];
                                dp_cell_edge(
                                    prev_d, prev_h, prev_v,
                                    curr_d, curr_h, curr_v,
                                    lj, t_row[lj], n2 * rm.row_delta_t,
                                    gaps_p2_change[lj] * rm.col1_n_non_gaps,
                                    n2 * rm.row_h_start, n2 * rm.row_h_cont,
                                    v_gap_start[lj] * rm.col1_n_non_gaps,
                                    v_gap_cont[lj] * rm.col1_n_non_gaps,
                                    unsafe { &mut *dp_row_ptr.add(lj) },
                                );
                            }
                        } else if band_idx == 0 {
                            let n2 = p2_n_sym[1];
                            dp_cell_edge(
                                prev_d, prev_h, prev_v,
                                curr_d, curr_h, curr_v,
                                1, t_row[1], n2 * rm.row_delta_t,
                                gaps_p2_change[1] * rm.col1_n_non_gaps,
                                n2 * rm.row_h_start, n2 * rm.row_h_cont,
                                v_gap_start[1] * rm.col1_n_non_gaps,
                                v_gap_cont[1] * rm.col1_n_non_gaps,
                                unsafe { &mut *dp_row_ptr.add(1) },
                            );
                            if local_w >= 2 {
                                unsafe {
                                    famsa_cpu_dp_row_profprof(
                                        prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                                        curr_d.as_mut_ptr(), curr_h.as_mut_ptr(), curr_v.as_mut_ptr(),
                                        t_row.as_ptr(), gaps_p2_change.as_ptr(),
                                        p2_n_sym.as_ptr(), v_gap_start.as_ptr(), v_gap_cont.as_ptr(),
                                        rm.col1_n_non_gaps, rm.row_delta_t,
                                        rm.row_h_start, rm.row_h_cont,
                                        2, local_w as u32, dp_row_ptr,
                                    );
                                }
                            }
                        } else {
                            unsafe {
                                famsa_cpu_dp_row_profprof(
                                    prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                                    curr_d.as_mut_ptr(), curr_h.as_mut_ptr(), curr_v.as_mut_ptr(),
                                    t_row.as_ptr(), gaps_p2_change.as_ptr(),
                                    p2_n_sym.as_ptr(), v_gap_start.as_ptr(), v_gap_cont.as_ptr(),
                                    rm.col1_n_non_gaps, rm.row_delta_t,
                                    rm.row_h_start, rm.row_h_cont,
                                    1, local_w as u32, dp_row_ptr,
                                );
                            }
                        }

                        if band_idx + 1 < n_bands {
                            let my_strip = unsafe { &mut *self.strips[band_idx].get() };
                            my_strip.d[i] = curr_d[local_w];
                            my_strip.h[i] = curr_h[local_w];
                            my_strip.v[i] = curr_v[local_w];
                        }

                        std::mem::swap(prev_d, curr_d);
                        std::mem::swap(prev_h, curr_h);
                        std::mem::swap(prev_v, curr_v);
                    }

                    if band_idx + 1 < n_bands {
                        self.progress[band_idx].done_row.store(row_end, Ordering::Release);
                    }
                    row_start = row_end + 1;
                }
            }
        }

        if band_idx + 1 == n_bands {
            *self.final_cell.lock().unwrap() = (prev_d[local_w], prev_h[local_w], prev_v[local_w]);
        }
        self.bands_done.fetch_add(1, Ordering::Release);
    }

    fn traceback(&self) -> (Vec<u8>, i64) {
        let b_prof = unsafe { &*self.b.get() };
        let w1 = self.a.width;
        let w2 = b_prof.width;
        let stride = self.stride;
        let (last_d, last_h, last_v) = *self.final_cell.lock().unwrap();
        let (mut dir, total_score) = if last_d >= last_h && last_d >= last_v {
            (DIR_D, last_d)
        } else if last_h > last_v {
            (DIR_H, last_h)
        } else {
            (DIR_V, last_v)
        };

        let dp_mat = unsafe { &*self.dp_mat.get() };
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

    pub(super) fn finish(&self, params: &Params) -> (Profile, Vec<u8>) {
        let (path, total_score) = self.traceback();
        let b_prof = unsafe { &*self.b.get() };
        let merged = construct_merged_profile(&self.a, b_prof, &path, total_score, params);
        (merged, path)
    }

    pub(super) fn finish_owned(self, params: &Params) -> (Profile, Vec<u8>, Vec<u8>) {
        let (path, total_score) = self.traceback();
        let dp_mat = self.dp_mat.into_inner();
        let b_prof = self.b.into_inner();
        let merged = construct_merged_profile_in_place(&self.a, b_prof, &path, total_score, params);
        (merged, path, dp_mat)
    }

    /// Try to launch parallel in-place SeqProf merge across active workers (zero DIR_V, w2 >= 1536).
    /// Returns `Some((n_chunks, total_score))` if parallel merge was published.
    pub(super) fn try_publish_parallel_merge(&self, max_chunks: usize, params: &Params) -> Option<(usize, i64)> {
        if !matches!(self.mode, WavefrontMode::SeqProf { .. }) {
            return None;
        }
        let b_prof = unsafe { &mut *self.b.get() };
        let w2 = b_prof.width;
        if w2 < 1536 || max_chunks < 2 {
            return None;
        }
        let (path, total_score) = self.traceback();
        if path.len() != w2 {
            return None;
        }
        let n_chunks = max_chunks.min(w2 / 512).max(2);
        let n_seqs = self.a.n_seqs + b_prof.n_seqs;
        b_prof.n_seqs = n_seqs;
        b_prof.total_score = total_score;
        b_prof.scores[0][GAP_OPEN] = params.gap_open * n_seqs as i64;
        b_prof.scores[0][GAP_EXT] = params.gap_ext * n_seqs as i64;
        b_prof.scores[0][GAP_TERM_OPEN] = params.gap_term_open * n_seqs as i64;
        b_prof.scores[0][GAP_TERM_EXT] = params.gap_term_ext * n_seqs as i64;

        let mut ranges = Vec::with_capacity(n_chunks);
        let mut i_acc = 0usize;
        for c in 0..n_chunks {
            let j_lo = 1 + (c * w2) / n_chunks;
            let j_hi = ((c + 1) * w2) / n_chunks;
            ranges.push((j_lo, j_hi, i_acc));
            for &dir in &path[(j_lo - 1)..j_hi] {
                if dir == DIR_D {
                    i_acc += 1;
                }
            }
        }
        let b_counters_ptr = b_prof.counters.as_mut_ptr();
        let b_scores_ptr = b_prof.scores.as_mut_ptr();
        unsafe {
            *self.merge_plan.get() = Some(MergePlan {
                path,
                ranges,
                b_counters_ptr,
                b_scores_ptr,
            });
        }
        self.merge_ready.store(n_chunks, Ordering::Release);
        Some((n_chunks, total_score))
    }

    pub(super) fn take_parallel_merged(self) -> (Profile, Vec<u8>, Vec<u8>) {
        let dp_mat = self.dp_mat.into_inner();
        let b_prof = self.b.into_inner();
        let plan = self.merge_plan.into_inner().expect("merge plan present");
        (b_prof, plan.path, dp_mat)
    }
}

enum ChildInput {
    Leaf(usize),
    Internal(Profile),
}

enum WorkItem {
    HelpBand(Arc<WavefrontJob>, usize),
    HelpMerge(Arc<WavefrontJob>, usize),
    Merge {
        u: usize,
        c1: ChildInput,
        c2: ChildInput,
        ready_hint: usize,
    },
}

struct SchedState {
    ready: BinaryHeap<(usize, Reverse<usize>)>,
    profiles: Vec<Option<Profile>>,
    ready_count: Vec<u8>,
    node_ops: Vec<(Vec<u8>, bool)>,
    node_widths: Vec<u32>,
    in_flight: usize,
    done: bool,
    active_wf: Vec<Arc<WavefrontJob>>,
    free_dp_mats: Vec<Vec<u8>>,
}

#[inline]
fn cap_scratch(scratch: &mut DpScratch) {
    if scratch.dp_mat.capacity() > SCRATCH_DP_CAP_BYTES {
        scratch.dp_mat = Vec::new();
    }
}

pub(super) fn build_leaf_col_maps(
    n: usize,
    tree: &TreeStructure,
    node_ops: &mut [(Vec<u8>, bool)],
    node_widths: &[u32],
    root: usize,
    root_width: usize,
) -> Vec<Vec<u32>> {
    let mut leaf_col_maps: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut stack: Vec<(usize, Vec<u32>)> = Vec::with_capacity(1024);
    stack.push((root, (0..root_width as u32).collect()));

    while let Some((u, map_u)) = stack.pop() {
        if u < n {
            leaf_col_maps[u] = map_u;
            continue;
        }
        let (c1, c2) = (tree[u].0 as usize, tree[u].1 as usize);
        let (path, swapped) = std::mem::take(&mut node_ops[u]);
        let (wa, wb) = if swapped {
            (node_widths[c2] as usize, node_widths[c1] as usize)
        } else {
            (node_widths[c1] as usize, node_widths[c2] as usize)
        };
        let mut map_a = Vec::with_capacity(wa);
        let mut map_b = Vec::with_capacity(wb);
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
        drop(path);
        let (map_c1, map_c2) = if swapped {
            (map_b, map_a)
        } else {
            (map_a, map_b)
        };
        stack.push((c1, map_c1));
        stack.push((c2, map_c2));
    }
    leaf_col_maps
}

pub(super) fn run_progressive_cpu_dynamic(
    unique_seqs: &[&Sequence],
    tree: &TreeStructure,
    params: &Params,
) -> (usize, Vec<Vec<u32>>, Profile) {
    let n = unique_seqs.len();
    if n == 1 {
        let p = Profile::from_single_seq(unique_seqs[0], params);
        let cmap: Vec<u32> = (0..unique_seqs[0].data.len() as u32).collect();
        return (unique_seqs[0].data.len(), vec![cmap], p);
    }

    let n_nodes = tree.len();
    let depth = compute_node_depths(tree, n);
    let mut parent = vec![usize::MAX; n_nodes];
    let mut ready_count = vec![0u8; n_nodes];
    let mut ready: BinaryHeap<(usize, Reverse<usize>)> = BinaryHeap::new();
    let mut node_widths = vec![0u32; n_nodes];
    for (i, s) in unique_seqs.iter().enumerate() {
        node_widths[i] = s.data.len() as u32;
    }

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
            ready.push((depth[u], Reverse(u)));
        }
    }

    let n_threads = rayon::current_num_threads().max(1);

    // Single-threaded fast path: zero locks, critical-path low-RSS order, persistent DpScratch.
    if n_threads == 1 {
        let mut profiles: Vec<Option<Profile>> = (0..n_nodes).map(|_| None).collect();
        let mut node_ops: Vec<(Vec<u8>, bool)> = vec![(Vec::new(), false); n_nodes];
        let mut scratch = DpScratch::default();

        while let Some((_, Reverse(u))) = ready.pop() {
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
            let swap_order = should_swap_profiles(&p1, &p2);
            let (a, b) = if swap_order { (p2, p1) } else { (p1, p2) };
            let (merged, path) = align_prof_prof_owned(a, b, params, &mut scratch);
            cap_scratch(&mut scratch);

            node_widths[u] = merged.width as u32;
            profiles[u] = Some(merged);
            node_ops[u] = (path, swap_order);
            let par = parent[u];
            if par != usize::MAX {
                ready_count[par] += 1;
                if ready_count[par] == 2 {
                    ready.push((depth[par], Reverse(par)));
                }
            }
        }

        let root = n_nodes - 1;
        let root_profile = profiles[root].take().expect("root profile missing");
        let root_width = root_profile.width;
        drop(profiles);
        let leaf_col_maps = build_leaf_col_maps(n, tree, &mut node_ops, &node_widths, root, root_width);
        return (root_width, leaf_col_maps, root_profile);
    }

    let sched = Mutex::new(SchedState {
        ready,
        profiles: (0..n_nodes).map(|_| None).collect(),
        ready_count,
        node_ops: vec![(Vec::new(), false); n_nodes],
        node_widths,
        in_flight: 0,
        done: false,
        active_wf: Vec::new(),
        free_dp_mats: Vec::with_capacity(2),
    });
    let cv = Condvar::new();

    let prof_aln = std::env::var("FAMSA_CPU_PROF")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let wf_jobs_cnt = AtomicUsize::new(0);
    let wf_seqprof_cnt = AtomicUsize::new(0);
    let serial_cnt = AtomicUsize::new(0);
    let serial_seqprof_cnt = AtomicUsize::new(0);
    let wf_setup_ns = std::sync::atomic::AtomicU64::new(0);
    let wf_wait_ns = std::sync::atomic::AtomicU64::new(0);
    let wf_finish_ns = std::sync::atomic::AtomicU64::new(0);
    let wf_band_ns = std::sync::atomic::AtomicU64::new(0);
    let serial_ns = std::sync::atomic::AtomicU64::new(0);
    let lock_wait_ns = std::sync::atomic::AtomicU64::new(0);
    let wf_cells_tot = std::sync::atomic::AtomicU64::new(0);
    let serial_cells_tot = std::sync::atomic::AtomicU64::new(0);

    let sched_ref = &sched;
    let cv_ref = &cv;
    let parent_ref = &parent;
    let depth_ref = &depth;
    let wf_jobs_ref = &wf_jobs_cnt;
    let wf_seqprof_ref = &wf_seqprof_cnt;
    let serial_cnt_ref = &serial_cnt;
    let serial_seqprof_ref = &serial_seqprof_cnt;
    let wf_setup_ref = &wf_setup_ns;
    let wf_wait_ref = &wf_wait_ns;
    let wf_finish_ref = &wf_finish_ns;
    let wf_band_ref = &wf_band_ns;
    let serial_ns_ref = &serial_ns;
    let lock_wait_ref = &lock_wait_ns;
    let wf_cells_ref = &wf_cells_tot;
    let serial_cells_ref = &serial_cells_tot;

    std::thread::scope(|scope| {
        for _ in 0..n_threads {
            scope.spawn(move || {
                let mut scratch = DpScratch::default();
                let mut band_scratch = BandScratch::default();

                loop {
                    let t_lk = if prof_aln { Some(std::time::Instant::now()) } else { None };
                    let work = {
                        let mut st = sched_ref.lock().unwrap();
                        loop {
                            // 1. Prefer helping an active wavefront merge (DP band or parallel in-place merge).
                            let mut claimed: Option<WorkItem> = None;
                            for wf in &st.active_wf {
                                if let Some(b) = wf.claim_band() {
                                    claimed = Some(WorkItem::HelpBand(Arc::clone(wf), b));
                                    break;
                                }
                                if let Some(mc) = wf.claim_merge_chunk() {
                                    claimed = Some(WorkItem::HelpMerge(Arc::clone(wf), mc));
                                    break;
                                }
                            }
                            if let Some(item) = claimed {
                                break Some(item);
                            }

                            // 2. Otherwise pop the deepest critical-path ready merge.
                            if let Some((_, Reverse(u))) = st.ready.pop() {
                                let (c1_id, c2_id) = (tree[u].0 as usize, tree[u].1 as usize);
                                let c1 = if c1_id < n {
                                    ChildInput::Leaf(c1_id)
                                } else {
                                    ChildInput::Internal(
                                        st.profiles[c1_id].take().expect("child1 profile missing"),
                                    )
                                };
                                let c2 = if c2_id < n {
                                    ChildInput::Leaf(c2_id)
                                } else {
                                    ChildInput::Internal(
                                        st.profiles[c2_id].take().expect("child2 profile missing"),
                                    )
                                };
                                st.in_flight += 1;
                                let ready_hint = st.ready.len();
                                break Some(WorkItem::Merge {
                                    u,
                                    c1,
                                    c2,
                                    ready_hint,
                                });
                            }

                            if st.in_flight == 0 {
                                st.done = true;
                                cv_ref.notify_all();
                                break None;
                            }
                            if st.done {
                                break None;
                            }
                            st = cv_ref.wait(st).unwrap();
                        }
                    };
                    if let Some(t) = t_lk {
                        lock_wait_ref.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }

                    let Some(item) = work else { break };
                    match item {
                        WorkItem::HelpBand(wf, band_idx) => {
                            let tb = if prof_aln { Some(std::time::Instant::now()) } else { None };
                            wf.execute_band(band_idx, &mut band_scratch);
                            if let Some(t) = tb {
                                wf_band_ref.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            }
                        }
                        WorkItem::HelpMerge(wf, chunk_idx) => {
                            wf.execute_merge_chunk(chunk_idx, params);
                        }
                        WorkItem::Merge {
                            u,
                            c1,
                            c2,
                            ready_hint,
                        } => {
                            let p1 = match c1 {
                                ChildInput::Leaf(idx) => {
                                    Profile::from_single_seq(unique_seqs[idx], params)
                                }
                                ChildInput::Internal(p) => p,
                            };
                            let p2 = match c2 {
                                ChildInput::Leaf(idx) => {
                                    Profile::from_single_seq(unique_seqs[idx], params)
                                }
                                ChildInput::Internal(p) => p,
                            };

                            let swap_order = should_swap_profiles(&p1, &p2);
                            let (a, b) = if swap_order { (p2, p1) } else { (p1, p2) };
                            let cells = a.width * b.width;
                            let is_both_single = a.n_seqs == 1 && b.n_seqs == 1;
                            let is_one_single = a.n_seqs == 1 && b.n_seqs > 1;

                            let want_bands = if !is_both_single
                                && a.width >= 16
                                && b.width >= 256
                                && cells >= 100_000
                            {
                                if ready_hint == 0 {
                                    n_threads
                                } else {
                                    let share = n_threads / (ready_hint + 1);
                                    if cells >= 1_000_000 {
                                        share.max((n_threads / 2).max(2))
                                    } else {
                                        share
                                    }
                                }
                            } else {
                                1
                            };

                            let (merged, path) = if want_bands >= 2 {
                                let t_su = if prof_aln { Some(std::time::Instant::now()) } else { None };
                                let recycled_dp = {
                                    let mut st = sched_ref.lock().unwrap();
                                    st.free_dp_mats.pop().unwrap_or_default()
                                };
                                match WavefrontJob::new(a, b, params, want_bands, recycled_dp) {
                                    Ok(wf) => {
                                        if prof_aln {
                                            wf_jobs_ref.fetch_add(1, Ordering::Relaxed);
                                            if is_one_single { wf_seqprof_ref.fetch_add(1, Ordering::Relaxed); }
                                            wf_cells_ref.fetch_add(cells as u64, Ordering::Relaxed);
                                        }
                                        let wf = Arc::new(wf);
                                        let n_bands = wf.bands.len();
                                        {
                                            let mut st = sched_ref.lock().unwrap();
                                            st.active_wf.push(Arc::clone(&wf));
                                        }
                                        cv_ref.notify_all();
                                        if let Some(t) = t_su {
                                            wf_setup_ref.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                        }

                                        while let Some(b_idx) = wf.claim_band() {
                                            let tb = if prof_aln { Some(std::time::Instant::now()) } else { None };
                                            wf.execute_band(b_idx, &mut band_scratch);
                                            if let Some(t) = tb {
                                                wf_band_ref.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                            }
                                        }
                                        let t_wt = if prof_aln { Some(std::time::Instant::now()) } else { None };
                                        let mut spins = 0u32;
                                        while wf.bands_done.load(Ordering::Acquire) < n_bands {
                                            spins = spins.wrapping_add(1);
                                            if (spins & 255) == 0 {
                                                std::thread::yield_now();
                                            } else {
                                                std::hint::spin_loop();
                                            }
                                        }
                                        if let Some(t) = t_wt {
                                            wf_wait_ref.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                        }
                                        let t_fn = if prof_aln { Some(std::time::Instant::now()) } else { None };
                                        let did_par_merge = if let Some((n_chunks, _)) = wf.try_publish_parallel_merge(n_threads.min(8), params) {
                                            cv_ref.notify_all();
                                            while let Some(c_idx) = wf.claim_merge_chunk() {
                                                wf.execute_merge_chunk(c_idx, params);
                                            }
                                            let mut mspins = 0u32;
                                            while wf.merge_done.load(Ordering::Acquire) < n_chunks {
                                                mspins = mspins.wrapping_add(1);
                                                if (mspins & 255) == 0 {
                                                    std::thread::yield_now();
                                                } else {
                                                    std::hint::spin_loop();
                                                }
                                            }
                                            true
                                        } else {
                                            false
                                        };
                                        {
                                            let mut st = sched_ref.lock().unwrap();
                                            st.active_wf.retain(|x| !Arc::ptr_eq(x, &wf));
                                        }
                                        let mut wf_state = Arc::try_unwrap(wf);
                                        for _ in 0..64 {
                                            match wf_state {
                                                Ok(_) => break,
                                                Err(a) => {
                                                    std::hint::spin_loop();
                                                    wf_state = Arc::try_unwrap(a);
                                                }
                                            }
                                        }
                                        let out = if did_par_merge {
                                            // Wait for any worker dropping its Arc clone after merge_done Release.
                                            while let Err(a) = wf_state {
                                                std::thread::yield_now();
                                                wf_state = Arc::try_unwrap(a);
                                            }
                                            let job = wf_state.ok().unwrap();
                                            let (m, p, dp_buf) = job.take_parallel_merged();
                                            if dp_buf.capacity() <= WF_POOL_DP_CAP_BYTES {
                                                let mut st = sched_ref.lock().unwrap();
                                                if st.free_dp_mats.len() < 2 {
                                                    st.free_dp_mats.push(dp_buf);
                                                }
                                            }
                                            (m, p)
                                        } else {
                                            match wf_state {
                                                Ok(job) => {
                                                    let (m, p, dp_buf) = job.finish_owned(params);
                                                    if dp_buf.capacity() <= WF_POOL_DP_CAP_BYTES {
                                                        let mut st = sched_ref.lock().unwrap();
                                                        if st.free_dp_mats.len() < 2 {
                                                            st.free_dp_mats.push(dp_buf);
                                                        }
                                                    }
                                                    (m, p)
                                                }
                                                Err(wf_ref) => wf_ref.finish(params),
                                            }
                                        };
                                        if let Some(t) = t_fn {
                                            wf_finish_ref.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                        }
                                        out
                                    }
                                    Err((a, b, dp_buf)) => {
                                        if !dp_buf.is_empty() && dp_buf.capacity() <= WF_POOL_DP_CAP_BYTES {
                                            let mut st = sched_ref.lock().unwrap();
                                            if st.free_dp_mats.len() < 2 {
                                                st.free_dp_mats.push(dp_buf);
                                            }
                                        }
                                        let ts = if prof_aln { Some(std::time::Instant::now()) } else { None };
                                        let res = align_prof_prof_owned(a, b, params, &mut scratch);
                                        cap_scratch(&mut scratch);
                                        if let Some(t) = ts {
                                            serial_cnt_ref.fetch_add(1, Ordering::Relaxed);
                                            if is_one_single { serial_seqprof_ref.fetch_add(1, Ordering::Relaxed); }
                                            serial_cells_ref.fetch_add(cells as u64, Ordering::Relaxed);
                                            serial_ns_ref.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                        }
                                        res
                                    }
                                }
                            } else {
                                let ts = if prof_aln { Some(std::time::Instant::now()) } else { None };
                                let res = align_prof_prof_owned(a, b, params, &mut scratch);
                                cap_scratch(&mut scratch);
                                if let Some(t) = ts {
                                    serial_cnt_ref.fetch_add(1, Ordering::Relaxed);
                                    if is_one_single { serial_seqprof_ref.fetch_add(1, Ordering::Relaxed); }
                                    serial_cells_ref.fetch_add(cells as u64, Ordering::Relaxed);
                                    serial_ns_ref.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                }
                                res
                            };

                            let mut st = sched_ref.lock().unwrap();
                            st.node_widths[u] = merged.width as u32;
                            st.profiles[u] = Some(merged);
                            st.node_ops[u] = (path, swap_order);
                            st.in_flight -= 1;
                            let par = parent_ref[u];
                            if par != usize::MAX {
                                st.ready_count[par] += 1;
                                if st.ready_count[par] == 2 {
                                    st.ready.push((depth_ref[par], Reverse(par)));
                                    cv_ref.notify_one();
                                }
                            }
                            if st.in_flight == 0 && st.ready.is_empty() {
                                st.done = true;
                                cv_ref.notify_all();
                            }
                        }
                    }
                }
            });
        }
    });

    let mut st = sched.into_inner().unwrap();
    let root = n_nodes - 1;
    let root_profile = st.profiles[root].take().expect("root profile missing");
    let root_width = root_profile.width;
    st.profiles.clear();
    st.free_dp_mats.clear();
    let t_cm = if prof_aln { Some(std::time::Instant::now()) } else { None };
    let leaf_col_maps =
        build_leaf_col_maps(n, tree, &mut st.node_ops, &st.node_widths, root, root_width);
    if let Some(t) = t_cm {
        let max_d = depth.iter().copied().max().unwrap_or(0);
        eprintln!(
            "[famsa_aln_prof] t={} n={} max_depth={} wf_jobs={} (seqprof={}) serial={} (seqprof={}) wf_cells={}M ser_cells={}M setup_ms={:.1} band_cpu_ms={:.1} wf_wait_ms={:.1} finish_ms={:.1} serial_cpu_ms={:.1} lock_wait_cpu_ms={:.1} colmap_ms={:.1}",
            n_threads,
            n,
            max_d,
            wf_jobs_cnt.load(Ordering::Relaxed),
            wf_seqprof_cnt.load(Ordering::Relaxed),
            serial_cnt.load(Ordering::Relaxed),
            serial_seqprof_cnt.load(Ordering::Relaxed),
            wf_cells_tot.load(Ordering::Relaxed) / 1_000_000,
            serial_cells_tot.load(Ordering::Relaxed) / 1_000_000,
            (wf_setup_ns.load(Ordering::Relaxed) as f64) * 1e-6,
            (wf_band_ns.load(Ordering::Relaxed) as f64) * 1e-6,
            (wf_wait_ns.load(Ordering::Relaxed) as f64) * 1e-6,
            (wf_finish_ns.load(Ordering::Relaxed) as f64) * 1e-6,
            (serial_ns.load(Ordering::Relaxed) as f64) * 1e-6,
            (lock_wait_ns.load(Ordering::Relaxed) as f64) * 1e-6,
            t.elapsed().as_secs_f64() * 1e3,
        );
    }
    (root_width, leaf_col_maps, root_profile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::align_two_profiles;

    fn synth_profile(n_seqs: usize, width: usize, seed: u64, params: &Params) -> Profile {
        let mut s = seed;
        let mut next = || -> u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s >> 33
        };
        let mut gapped = Vec::with_capacity(n_seqs);
        for id in 0..n_seqs {
            let mut symbols = Vec::new();
            let mut n_gaps = vec![0u32];
            for _ in 0..width {
                if n_seqs > 1 && next() % 5 == 0 {
                    *n_gaps.last_mut().unwrap() += 1;
                } else {
                    symbols.push((next() % 20) as u8);
                    n_gaps.push(0);
                }
            }
            if symbols.is_empty() {
                symbols.push(0);
                n_gaps[0] = (width - 1) as u32;
                n_gaps.push(0);
            }
            let len = symbols.len();
            gapped.push(crate::sequence::GappedSeq {
                id: format!(">s{id}"),
                original_no: id,
                sequence_no: id,
                symbols,
                n_gaps,
                gapped_size: width,
                uppercase: vec![true; len],
                extra_symbols: Vec::new(),
            });
        }
        Profile::from_gapped_seqs(&gapped, params)
    }

    #[test]
    fn wavefront_bands_match_serial_dp_exact() {
        let mut params = Params::default();
        params.adjust_for_n_seqs(64);
        let cases = [
            (synth_profile(1, 37, 11, &params), synth_profile(8, 311, 22, &params)),
            (synth_profile(6, 43, 33, &params), synth_profile(9, 419, 44, &params)),
        ];
        for (p1, p2) in cases {
            let mut scratch = DpScratch::default();
            let (ref_prof, ref_path, swapped) =
                align_two_profiles(&p1, &p2, &params, None, None, &mut scratch);
            let (a, b) = if swapped { (p2, p1) } else { (p1, p2) };
            for max_k in [2usize, 3, 4] {
                let wf = WavefrontJob::new(a.clone(), b.clone(), &params, max_k, Vec::new())
                    .ok()
                    .unwrap();
                let n_bands = wf.bands.len();
                let wf = Arc::new(wf);
                std::thread::scope(|sc| {
                    for _ in 0..n_bands {
                        let wf_c = Arc::clone(&wf);
                        sc.spawn(move || {
                            let mut bs = BandScratch::default();
                            while let Some(bi) = wf_c.claim_band() {
                                wf_c.execute_band(bi, &mut bs);
                            }
                        });
                    }
                });
                let job = Arc::try_unwrap(wf).ok().unwrap();
                let (wf_prof, wf_path, _) = job.finish_owned(&params);
                assert_eq!(wf_path, ref_path);
                assert_eq!(wf_prof.total_score, ref_prof.total_score);
                assert_eq!(wf_prof.counters, ref_prof.counters);
                assert_eq!(wf_prof.scores, ref_prof.scores);
            }
        }
    }

    #[test]
    fn in_place_merge_matches_out_of_place_exact() {
        let mut params = Params::default();
        params.adjust_for_n_seqs(16);
        let p2 = synth_profile(6, 30, 77, &params);
        let p1 = synth_profile(1, 12, 88, &params);
        // Zero-DIR_V path of length p2.width (12 DIR_D + 18 DIR_H across runs)
        let mut path = Vec::with_capacity(30);
        path.extend_from_slice(&[DIR_H; 3]);
        path.extend_from_slice(&[DIR_D; 4]);
        path.extend_from_slice(&[DIR_H; 5]);
        path.extend_from_slice(&[DIR_D; 5]);
        path.extend_from_slice(&[DIR_H; 6]);
        path.extend_from_slice(&[DIR_D; 3]);
        path.extend_from_slice(&[DIR_H; 4]);
        assert_eq!(path.len(), p2.width);
        let ref_m = construct_merged_profile(&p1, &p2, &path, 12345, &params);
        let inp_m = construct_merged_profile_in_place(&p1, p2.clone(), &path, 12345, &params);
        assert_eq!(inp_m.width, ref_m.width);
        assert_eq!(inp_m.n_seqs, ref_m.n_seqs);
        assert_eq!(inp_m.total_score, ref_m.total_score);
        assert_eq!(inp_m.counters, ref_m.counters);
        assert_eq!(inp_m.scores, ref_m.scores);
    }
}
