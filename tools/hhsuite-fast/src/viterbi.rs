//! HMM-HMM Viterbi search (port of hhviterbialgorithm.cpp, hhviterbi.cpp, hhviterbimatrix*,
//! hhviterbirunner.cpp).
//!
//! Upstream runs the DP on AVX2 vectors holding eight templates (lanes) at once. The lanes never
//! interact in local mode, so [`viterbi_align`] is the per-lane arithmetic written as scalar Rust:
//! the same adds in the same order, `_mm256_max_ps(a, b)` emulated as `if a > b { a } else { b }`,
//! the backtrace byte layout of `ViterbiMatrix` (bit 7 cell-off, 6 MI<-MM, 5 DG<-MM, 4 IM<-MM,
//! 3 GD<-MM, bits 0-2 the predecessor of MM) and `log2f4` (degree-4 minimax log2) for the
//! profile-profile score. The only cross-lane effect upstream is the batch-wide choice of the
//! cell-off kernel, which adds `+0.0` to cells that are not switched off; [`search`] reproduces the
//! batching (blocks sorted by `HHDatabaseEntryCompare` with libstdc++ `std::sort`, eight entries per
//! batch) so that choice and the order of the returned hits match upstream.
//!
//! Only local mode (`-loc`, the default) is supported; global mode depends on the padded lane
//! width upstream and panics. Secondary-structure scoring is not ported and panics.

use std::collections::HashMap;

use crate::hit::{assert_no_ss, log_pvalue, nn_inputs, lamda_nn, mu_nn, Hit, DG, GD, IM, MI, MM, STOP};
use crate::hmm::Hmm;
use crate::params::{Parameters, NAA, NTRANS, D2D, D2M, I2I, I2M, M2D, M2I, M2M, VITERBI_PATH_WIDTH};
use crate::prefilter::std_sort;
use crate::util::fast_log2;

/// Number of templates per upstream AVX2 batch (`VECSIZE_FLOAT`).
pub const LANES: usize = 8;
/// Templates per early-stopping block in the first hhblits pass.
pub const EARLY_STOP_BLOCK: usize = 2000;

const CELL_OFF: u8 = 0x80;
const MI_MM: u8 = 0x40;
const DG_MM: u8 = 0x20;
const IM_MM: u8 = 0x10;
const GD_MM: u8 = 0x08;

/// A database entry handed to the Viterbi search: its ffindex name, the `sequence_length`
/// used for upstream's length-descending sort, and the prepared template HMM
/// (after `PrepareTemplateHMM`, i.e. with the null model divided out, log2 transitions).
#[derive(Clone, Copy, Debug)]
pub struct DbEntry<'a> {
    pub name: &'a str,
    pub seq_len: i32,
    pub hmm: &'a Hmm,
}

/// `_mm256_max_ps(a, b)` for one lane.
#[inline(always)]
fn maxps(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// `log2f4` (hhutil-inl.h): degree-4 minimax polynomial log2 used by the SIMD Viterbi.
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub fn log2f4(x: f32) -> f32 {
    let i = x.to_bits();
    let e = (((i & 0x7F80_0000) >> 23) as i32 - 127) as f32;
    let m = f32::from_bits((i & 0x007F_FFFF) | 1.0f32.to_bits());
    // POLY3(m, c0, c1, c2, c3) = ((c3*m + c2)*m + c1)*m + c0
    let mut p = -0.107254423828329604454f32 * m + 0.688243882994381274313f32;
    p = p * m + -1.75647175389045657003f32;
    p = p * m + 2.61761038894603480148f32;
    p *= m - 1.0;
    p + e
}

/// `ScalarProd20Vec` for one lane: four interleaved partial sums, combined pairwise.
#[inline(always)]
pub fn scalar_prod20_vec(qi: &[f32; NAA], tj: &[f32; NAA]) -> f32 {
    let mut r0 = tj[0] * qi[0];
    let mut r1 = tj[1] * qi[1];
    let mut r2 = tj[2] * qi[2];
    let mut r3 = tj[3] * qi[3];
    let mut k = 4;
    while k < NAA {
        r0 += tj[k] * qi[k];
        r1 += tj[k + 1] * qi[k + 1];
        r2 += tj[k + 2] * qi[k + 2];
        r3 += tj[k + 3] * qi[k + 3];
        k += 4;
    }
    (r0 + r1) + (r2 + r3)
}

/// Scalar `ScalarProd20` (hhhit-inl.h, non-SSE build): left-to-right sum.
#[inline(always)]
pub fn scalar_prod20(qi: &[f32; NAA], tj: &[f32; NAA]) -> f32 {
    let mut s = tj[0] * qi[0];
    for a in 1..NAA {
        s += tj[a] * qi[a];
    }
    s
}

/// `Score(qi, tj)` = fast_log2(ScalarProd20).
#[inline(always)]
pub fn score_col(qi: &[f32; NAA], tj: &[f32; NAA]) -> f32 {
    fast_log2(scalar_prod20(qi, tj))
}

/// Best local Viterbi cell: score and end position (i2, j2); (0, 0) if no cell beat -FLT_MAX.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViterbiEnd {
    pub score: f32,
    pub i2: i32,
    pub j2: i32,
}

/// Per-lane port of `Viterbi::AlignWithOutCellOff` / `AlignWithCellOff` (local mode).
///
/// `bt` is the backtrace matrix, row-major with `width = lt + 1` columns; on entry bit 7 of
/// `bt[i*width+j]` marks switched-off cells (read only when `cell_off_kernel`), on exit every cell
/// (1..=lq, 1..=lt) holds the backtrace byte with bit 7 cleared. `row` needs `lt + 1` entries.
#[allow(clippy::too_many_arguments)]
pub fn viterbi_align(
    q_p: &[[f32; NAA]],
    q_tr: &[[f32; NTRANS]],
    t_p: &[[f32; NAA]],
    t_tr: &[[f32; NTRANS]],
    lq: usize,
    lt: usize,
    shift: f32,
    egq: f32,
    egt: f32,
    cell_off_kernel: bool,
    bt: &mut [u8],
    row: &mut [[f32; 5]],
) -> ViterbiEnd {
    const FMIN: f32 = -f32::MAX;
    const SMIN: f32 = 0.0;
    let width = lt + 1;
    // row[j] = [sMM, sDG, sMI, sGD, sIM] of the previous (or, left of j, the current) row
    for (j, r) in row.iter_mut().enumerate().take(lt + 1) {
        *r = [(-(j as i32)) as f32 * egt, FMIN, FMIN, FMIN, FMIN];
    }
    let mut score = FMIN;
    let (mut i2, mut j2) = (0i32, 0i32);
    for i in 1..=lq {
        let mut mm_d = (-(i as i32 - 1)) as f32 * egq;
        let (mut dg_d, mut mi_d, mut gd_d, mut im_d) = (FMIN, FMIN, FMIN, FMIN);
        row[0] = [(-(i as i32)) as f32 * egq, FMIN, FMIN, FMIN, FMIN];
        let qp = &q_tr[i - 1];
        let qc = &q_tr[i];
        let (q_m2m, q_m2d, q_d2m, q_d2d, q_i2m) = (qp[M2M], qp[M2D], qp[D2M], qp[D2D], qp[I2M]);
        let (q_i2i, q_m2i) = (qc[I2I], qc[M2I]);
        let qpi = &q_p[i];
        let bt_row = &mut bt[i * width..i * width + width];
        for j in 1..=lt {
            let tp = &t_tr[j - 1];
            let tc = &t_tr[j];
            let (t_m2m, t_m2d, t_d2m, t_d2d, t_i2m) = (tp[M2M], tp[M2D], tp[D2M], tp[D2D], tp[I2M]);
            let (t_i2i, t_m2i) = (tc[I2I], tc[M2I]);

            let mm = (mm_d + q_m2m) + t_m2m;
            let mut code: u8 = if mm > SMIN { MM } else { STOP };
            let mut smm = maxps(SMIN, mm);
            let gd = (gd_d + q_m2m) + t_d2m;
            if gd > smm {
                code |= GD;
            }
            smm = maxps(smm, gd);
            let im = (im_d + q_i2m) + t_m2m;
            if im > smm {
                code = code.max(IM);
            }
            smm = maxps(smm, im);
            let dg = (dg_d + q_d2m) + t_m2m;
            if dg > smm {
                code = code.max(DG);
            }
            smm = maxps(smm, dg);
            let mi = (mi_d + q_m2m) + t_i2m;
            if mi > smm {
                code = code.max(MI);
            }
            smm = maxps(smm, mi);

            let si = log2f4(scalar_prod20_vec(qpi, &t_p[j])) + shift;
            smm += si;

            let left = row[j - 1];
            let up = row[j];
            mm_d = up[0];
            dg_d = up[1];
            mi_d = up[2];
            gd_d = up[3];
            im_d = up[4];

            let mm_gd = left[0] + t_m2d;
            let gd_gd = left[3] + t_d2d;
            if mm_gd > gd_gd {
                code |= GD_MM;
            }
            let mut sgd = maxps(mm_gd, gd_gd);

            let mm_im = (left[0] + q_m2i) + t_m2m;
            let im_im = (left[4] + q_i2i) + t_m2m;
            if mm_im > im_im {
                code |= IM_MM;
            }
            let mut sim = maxps(mm_im, im_im);

            let mm_dg = up[0] + q_m2d;
            let dg_dg = up[1] + q_d2d;
            if mm_dg > dg_dg {
                code |= DG_MM;
            }
            let mut sdg = maxps(mm_dg, dg_dg);

            let mm_mi = (up[0] + q_m2m) + t_m2i;
            let mi_mi = (up[2] + q_m2m) + t_i2i;
            if mm_mi > mi_mi {
                code |= MI_MM;
            }
            let mut smi = maxps(mm_mi, mi_mi);

            if cell_off_kernel {
                let add = if bt_row[j] & CELL_OFF != 0 { FMIN } else { 0.0 };
                smm += add;
                sgd += add;
                sim += add;
                sdg += add;
                smi += add;
            }
            row[j] = [smm, sdg, smi, sgd, sim];
            bt_row[j] = code;

            if smm > score {
                i2 = i as i32;
                j2 = j as i32;
            }
            score = maxps(smm, score);
        }
    }
    ViterbiEnd { score, i2, j2 }
}

/// Alignment path from `Viterbi::Backtrace`: step 1 = last pair (i2, j2), step `nsteps` = first.
#[derive(Clone, Debug, Default)]
pub struct Backtrace {
    pub i: Vec<i32>,
    pub j: Vec<i32>,
    pub states: Vec<u8>,
    pub nsteps: i32,
    pub matched_cols: i32,
}

/// Port of `Viterbi::Backtrace` over the byte matrix written by [`viterbi_align`].
pub fn backtrace(bt: &[u8], width: usize, i2: i32, j2: i32) -> Backtrace {
    let cap = (i2 + j2 + 2) as usize;
    let mut out = Backtrace { i: vec![0; cap], j: vec![0; cap], states: vec![0; cap], nsteps: 0, matched_cols: 0 };
    let (mut i, mut j) = (i2, j2);
    let mut state = MM;
    let mut step = 0usize;
    let cell = |i: i32, j: i32| bt[i as usize * width + j as usize];
    while state != STOP {
        step += 1;
        out.states[step] = state;
        out.i[step] = i;
        out.j[step] = j;
        match state {
            MM => {
                out.matched_cols += 1;
                state = if i <= 1 || j <= 1 { STOP } else { cell(i, j) & 7 };
                if i > 1 && j > 1 {
                    i -= 1;
                    j -= 1;
                }
            }
            GD => {
                if j <= 1 {
                    state = STOP;
                } else {
                    if cell(i, j) & GD_MM != 0 {
                        state = MM;
                    }
                    j -= 1;
                }
            }
            IM => {
                if j <= 1 {
                    state = STOP;
                } else {
                    if cell(i, j) & IM_MM != 0 {
                        state = MM;
                    }
                    j -= 1;
                }
            }
            DG => {
                if i <= 1 {
                    state = STOP;
                } else {
                    if cell(i, j) & DG_MM != 0 {
                        state = MM;
                    }
                    i -= 1;
                }
            }
            MI => {
                if i <= 1 {
                    state = STOP;
                } else {
                    if cell(i, j) & MI_MM != 0 {
                        state = MM;
                    }
                    i -= 1;
                }
            }
            _ => panic!("unallowed state value {state} during Viterbi backtrace at step {step}, (i,j)=({i},{j})"),
        }
    }
    out.states[step] = MM;
    out.nsteps = step as i32;
    out.i.truncate(step + 1);
    out.j.truncate(step + 1);
    out.states.truncate(step + 1);
    out
}

/// Per-step match scores and final score of a Viterbi path (port of `Viterbi::ScoreForBacktrace`
/// without SS): returns (score, S[]) with the column-correlation term added.
pub fn score_for_backtrace(q: &Hmm, t: &Hmm, bt: &Backtrace, alignment_score: f32, corr: f32, ssm: i32) -> (f32, Vec<f32>) {
    let n = bt.nsteps as usize;
    let mut s = vec![0.0f32; n + 1];
    let score_ss = 0.0f32;
    for (step, slot) in s.iter_mut().enumerate().skip(1) {
        if bt.states[step] == MM {
            *slot = score_col(&q.p[bt.i[step] as usize], &t.p[bt.j[step] as usize]);
        }
    }
    let mut score = alignment_score;
    if ssm == 2 {
        score -= score_ss;
    }
    let mut scorr = 0.0f32;
    if n > 0 {
        for d in 1..=4 {
            for step in (d + 1)..=n {
                scorr += s[step] * s[step - d];
            }
        }
        score += corr * scorr;
    }
    (score, s)
}

/// Port of `Viterbi::ExcludeAlignment`: switch off cells within `VITERBI_PATH_WIDTH` of a path
/// (steps 1..nsteps-1). Returns whether any cell was switched off.
pub fn exclude_alignment(bt: &mut [u8], width: usize, lq: i32, lt: i32, i_steps: &[i32], j_steps: &[i32], nsteps: i32) -> bool {
    let mut any = false;
    for step in 1..nsteps as usize {
        let (i, j) = (i_steps[step], j_steps[step]);
        for ii in (i - VITERBI_PATH_WIDTH).max(1)..=(i + VITERBI_PATH_WIDTH).min(lq) {
            bt[ii as usize * width + j as usize] |= CELL_OFF;
            any = true;
        }
        for jj in (j - VITERBI_PATH_WIDTH).max(1)..=(j + VITERBI_PATH_WIDTH).min(lt) {
            bt[i as usize * width + jj as usize] |= CELL_OFF;
            any = true;
        }
    }
    any
}

/// Reusable DP buffers for one search thread.
#[derive(Default)]
pub struct ViterbiWorkspace {
    bt: Vec<u8>,
    row: Vec<[f32; 5]>,
}

/// A previous Viterbi path of a template, excluded from later alternative alignments.
#[derive(Clone, Debug)]
pub struct ExcludedPath {
    pub i: Vec<i32>,
    pub j: Vec<i32>,
    pub nsteps: i32,
}

/// Align one template (one upstream lane) and build its hit
/// (`ViterbiConsumerThread::align` + `Hit::initHitFromHMM`).
pub fn align_entry(
    par: &Parameters,
    q: &Hmm,
    entry: &DbEntry,
    idx: usize,
    excluded: &[ExcludedPath],
    batch_has_cell_off: bool,
    ws: &mut ViterbiWorkspace,
) -> Hit {
    let t = entry.hmm;
    assert_no_ss(q, t);
    let (lq, lt) = (q.l, t.l);
    let width = lt + 1;
    let cells = (lq + 1) * width;
    if ws.bt.len() < cells {
        ws.bt.resize(cells, 0);
    }
    if ws.row.len() < width {
        ws.row.resize(width, [0.0; 5]);
    }
    let bt = &mut ws.bt[..cells];
    bt.fill(0);
    for p in excluded {
        exclude_alignment(bt, width, lq as i32, lt as i32, &p.i, &p.j, p.nsteps);
    }
    let end = viterbi_align(&q.p, &q.tr, &t.p, &t.tr, lq, lt, par.shift, par.egq, par.egt, batch_has_cell_off, bt, &mut ws.row);
    let path = backtrace(bt, width, end.i2, end.j2);
    let (score, s) = score_for_backtrace(q, t, &path, end.score, par.corr, par.ssm);
    let mut hit = Hit::init_from_hmm(q, t, par.nseqdis, par.ssm);
    hit.entry = idx;
    hit.entry_name = entry.name.to_string();
    hit.realign_around_viterbi = false;
    hit.score = score;
    hit.score_ss = 0.0;
    hit.score_aass = -score;
    hit.s_ss = vec![0.0; s.len()];
    hit.s = s;
    let n = path.nsteps as usize;
    hit.i1 = path.i[n];
    hit.j1 = path.j[n];
    hit.nsteps = path.nsteps;
    hit.matched_cols = path.matched_cols;
    hit.i = path.i;
    hit.j = path.j;
    hit.states = path.states;
    hit.i2 = end.i2;
    hit.j2 = end.j2;
    hit
}

/// Hit for a first-pass result computed elsewhere (GPU or SIMD lanes): the second half of
/// [`align_entry`] (`ScoreForBacktrace` + `Hit::initHitFromHMM`).
pub fn hit_from_vitout(par: &Parameters, q: &Hmm, t: &Hmm, idx: usize, name: &str, vo: crate::viterbi_simd::VitOut) -> Hit {
    assert_no_ss(q, t);
    let path = Backtrace { i: vo.i_steps, j: vo.j_steps, states: vo.states, nsteps: vo.nsteps, matched_cols: vo.matched_cols };
    let (score, s) = score_for_backtrace(q, t, &path, vo.score, par.corr, par.ssm);
    let mut hit = Hit::init_from_hmm(q, t, par.nseqdis, par.ssm);
    hit.entry = idx;
    hit.entry_name = name.to_string();
    hit.realign_around_viterbi = false;
    hit.score = score;
    hit.score_ss = 0.0;
    hit.score_aass = -score;
    hit.s_ss = vec![0.0; s.len()];
    hit.s = s;
    let n = path.nsteps as usize;
    hit.i1 = path.i[n];
    hit.j1 = path.j[n];
    hit.nsteps = path.nsteps;
    hit.matched_cols = path.matched_cols;
    hit.i = path.i;
    hit.j = path.j;
    hit.states = path.states;
    hit.i2 = vo.i2;
    hit.j2 = vo.j2;
    hit
}

/// Port of `ViterbiRunner::calculateEarlyStop`: sum of 1/(1+E) over hits from `start`.
pub fn calculate_early_stop(par: &Parameters, q: &Hmm, hits: &[Hit], start: usize) -> f32 {
    let mut sum = 0.0f32;
    for h in &hits[start..] {
        let (lq, lt, q_neff, hit_neff) = nn_inputs(q.l as i32, h.l, q.neff_hmm, h.neff_hmm);
        let lamda = lamda_nn(lq, lt, q_neff, hit_neff);
        let mu = mu_nn(lq, lt, q_neff, hit_neff);
        let log_pval = log_pvalue(h.score, lamda, mu);
        let mut alpha = 0.0f32;
        let log_pcut = (par.prefilter_evalue_thresh / par.dbsize as f64).ln() as f32;
        let log_dbsize = (par.dbsize as f64).ln() as f32;
        if par.prefilter {
            alpha = par.alphaa + par.alphab * (hit_neff - 1.0) * (1.0 - par.alphac * (q_neff - 1.0));
        }
        let eval = (log_pval + log_dbsize as f64 + (alpha * log_pcut) as f64).exp();
        sum += (1.0 / (1.0 + eval)) as f32;
    }
    sum
}

/// Port of `ViterbiRunner::alignment`: Viterbi-align the query with every entry, then look for up
/// to `par.altali - 1` alternative alignments per template (passes 2..) that exclude the previous
/// paths, for templates whose last alignment scored above `par.smin`.
///
/// Returns all hits in upstream order (pass by pass, each pass in sorted-entry order) with `irep`
/// set to the pass number. `Hit::entry` indexes `entries`.
pub fn search(par: &Parameters, q: &Hmm, entries: &[DbEntry]) -> Vec<Hit> {
    if !par.loc {
        panic!("global alignment mode (-glob) not yet supported");
    }
    let mut ws = ViterbiWorkspace::default();
    let mut ret: Vec<Hit> = Vec::new();
    let mut to_align: Vec<usize> = (0..entries.len()).collect();
    let mut excluded: HashMap<String, Vec<ExcludedPath>> = HashMap::new();
    for alignment in 0..par.altali {
        let all = to_align.len();
        let block = if alignment == 0 && par.early_stopping_filter { EARLY_STOP_BLOCK } else { all };
        let mut start = 0usize;
        while start < all {
            let size = (all - start).min(block);
            std_sort(&mut to_align[start..start + size], |a, b| entries[*a].seq_len > entries[*b].seq_len);
            let mut block_hits: Vec<Hit> = Vec::with_capacity(size);
            let mut batch = start;
            while batch < start + size {
                let lanes = &to_align[batch..(batch + LANES).min(start + size)];
                // ExcludeAlignment switches off at least one cell iff a path has nsteps > 1
                let has_cell_off = lanes
                    .iter()
                    .any(|&k| excluded.get(entries[k].name).is_some_and(|ps| ps.iter().any(|p| p.nsteps > 1)));
                for &k in lanes {
                    let ex = excluded.get(entries[k].name).map(|v| v.as_slice()).unwrap_or(&[]);
                    block_hits.push(align_entry(par, q, &entries[k], k, ex, has_cell_off, &mut ws));
                }
                batch += LANES;
            }
            for mut hit in block_hits {
                hit.irep = alignment + 1;
                if hit.score > par.smin {
                    to_align.push(hit.entry);
                    excluded.entry(hit.entry_name.clone()).or_default().push(ExcludedPath {
                        i: hit.i.clone(),
                        j: hit.j.clone(),
                        nsteps: hit.nsteps,
                    });
                }
                ret.push(hit);
            }
            if alignment == 0 && par.early_stopping_filter {
                let sum = calculate_early_stop(par, q, &ret, start);
                let cutoff = (size as f64 * par.filter_thresh) as f32;
                if sum < cutoff {
                    break;
                }
            }
            start += block;
        }
        to_align.drain(0..all);
    }
    ret
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log2f4_exact_at_one_and_powers() {
        assert_eq!(log2f4(1.0), 0.0);
        assert_eq!(log2f4(2.0), 1.0);
        assert_eq!(log2f4(0.25), -2.0);
        // degree-4 minimax: absolute error up to ~2.3e-4 inside [1, 2)
        assert!((log2f4(3.0) - 3.0f32.log2()).abs() < 3e-4);
    }
}
