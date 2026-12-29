//! Maximum-accuracy (MAC) realignment of Viterbi hits (port of hhposteriordecoderrunner.cpp,
//! hhposteriordecoder.cpp, hhforwardalgorithm.cpp, hhbackwardalgorithm.cpp, hhmacalgorithm.cpp,
//! hhbacktracemac.cpp, and `HHblits::perform_realign` / `HHblits::premerge` from hhblits.cpp).
//!
//! The kernels ([`forward`], [`backward`], [`mac`], [`backtrace_mac`]) are pure functions over flat
//! row-major matrices of width `lt + 1`:
//! - `cells: &mut [u8]` mirrors upstream's `ViterbiMatrix` bytes: bit 7 = cell off, bits 0-2 = MAC
//!   predecessor state;
//! - `p_mm: &mut [f32]` is the `PosteriorMatrix` (forward values, then posteriors).
//!
//! Upstream computes the forward/backward recursions in double with float transition and profile
//! inputs; every expression keeps the C++ evaluation order and promotions. Secondary-structure
//! factors (`fpow2(ScoreSS(..))`) are 1.0 without SS and kept as such; SS-aware realignment is not
//! ported (`hit::assert_no_ss`). Only local mode is supported. The forward/backward/posterior
//! sparse matrices written for `-omat` (`writeProfilesToHits`) are not produced.
//!
//! Driver responsibilities kept outside this module: building templates for realignment
//! (`PrepareTemplateHMM(..., linear transitions)`, served through [`RealignTemplates`]) and, in
//! [`premerge`], merging a realigned hit's MSA into the query alignment and rebuilding the query.

use std::collections::BTreeMap;

use crate::hit::{assert_no_ss, Hit, HitList, IM, MI, MM, STOP};
use crate::hmm::Hmm;
use crate::params::{Parameters, NAA, NTRANS, D2D, D2M, FWD_BKW_PATHWITDH, I2I, I2M, M2D, M2I, M2M};
use crate::util::fpow2;
use crate::viterbi::{scalar_prod20, score_col};

const CELL_OFF: u8 = 0x80;
const DBL_MIN_100: f64 = f64::MIN_POSITIVE * 100.0;

/// Supplies the template HMM used for realignment of `hit` (upstream: `getTemplateHMM` with
/// `par.wg`, then `PrepareTemplateHMM(par, q, t, format, true, pb, R)`, i.e. linear transitions
/// and null model computed against the current realignment query `q`).
pub trait RealignTemplates {
    fn template(&mut self, hit: &Hit, q: &Hmm) -> Hmm;
}

/// `ProbFwd(qi, tj)` = ScalarProd20.
#[inline(always)]
fn prob_fwd(qi: &[f32; NAA], tj: &[f32; NAA]) -> f32 {
    scalar_prod20(qi, tj)
}

/// `pow(2.0, shift)` in double; the base is opaque so LLVM cannot rewrite it as `exp2`.
#[inline]
fn cshift(shift: f32) -> f64 {
    std::hint::black_box(2.0f64).powf(shift as f64)
}

/// SS factor `fpow2(ScoreSS(..))` without secondary structure.
#[inline(always)]
fn ss_factor() -> f64 {
    fpow2(0.0) as f64
}

/// Port of `HMM::Log2LinTransitionProbs(1.0)` followed by
/// `PosteriorDecoderRunner::initializeQueryHMMTransitions` (both modify the query in place).
pub fn prepare_query(q: &mut Hmm) {
    if !q.trans_lin {
        q.trans_lin = true;
        let two = std::hint::black_box(2.0f32);
        for i in 0..=q.l {
            for a in 0..NTRANS {
                q.tr[i][a] = two.powf(1.0f32 * q.tr[i][a]);
            }
        }
    }
    let l = q.l;
    for a in [M2D, M2I, I2M, I2I, D2M, D2D] {
        q.tr[0][a] = 0.0;
    }
    q.tr[l] = [0.0; NTRANS];
    q.tr[l][M2M] = 1.0;
    q.tr[l][D2M] = 1.0;
}

/// Begin/end transitions set on the template by `PosteriorDecoder::initializeForAlignment`.
fn init_template_transitions(t: &mut Hmm) {
    t.tr[0] = [0.0; NTRANS];
    t.tr[0][M2M] = 1.0;
    let l = t.l;
    t.tr[l] = [0.0; NTRANS];
    t.tr[l][M2M] = 1.0;
    t.tr[l][D2M] = 1.0;
}

/// Port of `maskViterbiAlignment`: switch off every cell except the rectangles before (i1, j1)
/// and after (i2, j2), then switch on a band of `FWD_BKW_PATHWITDH` around the current path.
/// (`Viterbi::InitializeForAlignment`, called just before upstream, only touches cells that this
/// overwrites, plus row 0 which no kernel reads.)
pub fn mask_viterbi_alignment(cells: &mut [u8], width: usize, lq: i32, lt: i32, hit: &Hit) {
    for i in 1..=lq {
        for j in 1..=lt {
            let on = (i < hit.i1 && j < hit.j1) || (i > hit.i2 && j > hit.j2);
            let c = &mut cells[i as usize * width + j as usize];
            *c = if on { *c & !CELL_OFF } else { *c | CELL_OFF };
        }
    }
    for step in (1..=hit.nsteps as usize).rev() {
        let (hi, hj) = (hit.i[step], hit.j[step]);
        for i in (hi - FWD_BKW_PATHWITDH).max(1)..=(hi + FWD_BKW_PATHWITDH).min(lq) {
            cells[i as usize * width + hj as usize] &= !CELL_OFF;
        }
    }
    for step in (1..=hit.nsteps as usize).rev() {
        let (hi, hj) = (hit.i[step], hit.j[step]);
        for j in (hj - FWD_BKW_PATHWITDH).max(1)..=(hj + FWD_BKW_PATHWITDH).min(lt) {
            cells[hi as usize * width + j as usize] &= !CELL_OFF;
        }
    }
}

/// Port of `excludeMACAlignment`: switch off cells within 2 of a previous MAC path.
pub fn exclude_mac_alignment(cells: &mut [u8], width: usize, lq: i32, lt: i32, alt_i: &[i32], alt_j: &[i32]) {
    for (&i, &j) in alt_i.iter().zip(alt_j) {
        for ii in (i - 2).max(1)..=(i + 2).min(lq) {
            cells[ii as usize * width + j as usize] |= CELL_OFF;
        }
        for jj in (j - 2).max(1)..=(j + 2).min(lt) {
            cells[i as usize * width + jj as usize] |= CELL_OFF;
        }
    }
}

/// Forward/backward DP column: (mm, gd, im, dg, mi).
#[derive(Clone, Copy, Default)]
struct Col {
    mm: f64,
    gd: f64,
    im: f64,
    dg: f64,
    mi: f64,
}

/// Reusable buffers for one realignment thread.
#[derive(Default)]
pub struct PosteriorWorkspace {
    cells: Vec<u8>,
    p_mm: Vec<f32>,
    prob: Vec<f32>,
    t_soa: Vec<f32>,
    jlo: Vec<usize>,
    jhi: Vec<usize>,
    scale: Vec<f64>,
    prev: Vec<Col>,
    curr: Vec<Col>,
    s_prev: Vec<f32>,
    s_curr: Vec<f32>,
}

impl PosteriorWorkspace {
    fn reset(&mut self, lq: usize, lt: usize) {
        let n = (lq + 1) * (lt + 1);
        self.cells.clear();
        self.cells.resize(n, 0);
        if self.p_mm.len() < n {
            self.p_mm.resize(n, 0.0);
        }
        if self.prob.len() < n {
            self.prob.resize(n, 0.0);
        }
        self.jlo.clear();
        self.jlo.resize(lq + 2, 1);
        self.jhi.clear();
        self.jhi.resize(lq + 2, 0);
        self.scale.clear();
        self.scale.resize(lq + 2, 0.0);
        for v in [&mut self.prev, &mut self.curr] {
            v.clear();
            v.resize(lt + 2, Col::default());
        }
        for v in [&mut self.s_prev, &mut self.s_curr] {
            v.clear();
            v.resize(lt + 1, 0.0);
        }
    }
}

/// Transpose `t_p[0..=lt]` into 8-wide SoA blocks `[(blk * 20 + a) * 8 + lane]` so AVX2 can
/// compute exact left-to-right `a = 0..20` `scalar_prod20` across 8 adjacent `j` columns at once.
fn build_t_soa(t_p: &[[f32; NAA]], lt: usize, t_soa: &mut Vec<f32>) {
    let nblk = (lt + 1).div_ceil(8);
    t_soa.clear();
    t_soa.resize(nblk * NAA * 8, 0.0);
    for blk in 0..nblk {
        let j0 = blk * 8;
        let lim = (lt + 1 - j0).min(8);
        let base = blk * NAA * 8;
        for lane in 0..lim {
            let tp = &t_p[j0 + lane];
            for a in 0..NAA {
                t_soa[base + a * 8 + lane] = tp[a];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prob_row_avx2(qp: &[f32; NAA], t_soa: &[f32], jlo: usize, jhi: usize, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let b0 = jlo / 8;
    let b1 = jhi / 8;
    let qptr = qp.as_ptr();
    let sptr = t_soa.as_ptr();
    let dptr = dst.as_mut_ptr();
    for blk in b0..=b1 {
        let bp = sptr.add(blk * NAA * 8);
        let mut s = _mm256_mul_ps(_mm256_set1_ps(*qptr), _mm256_loadu_ps(bp));
        let mut a = 1usize;
        while a < NAA {
            s = _mm256_add_ps(s, _mm256_mul_ps(_mm256_set1_ps(*qptr.add(a)), _mm256_loadu_ps(bp.add(a * 8))));
            a += 1;
        }
        let j0 = blk * 8;
        let mut tmp = [0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), s);
        let lo = jlo.max(j0);
        let hi = jhi.min(j0 + 7);
        for j in lo..=hi {
            *dptr.add(j) = tmp[j - j0];
        }
    }
}

/// Compute exact active column spans `[jlo[i]..=jhi[i]]` and precompute `prob[i*w + j]` once
/// for every cell read by `forward` or `backward` (exact bit-identical `scalar_prod20`).
fn precompute_spans_and_prob(
    q_p: &[[f32; NAA]],
    t_p: &[[f32; NAA]],
    lq: usize,
    lt: usize,
    ws: &mut PosteriorWorkspace,
) {
    let w = lt + 1;
    for i in 1..=lq {
        let row = &ws.cells[i * w..i * w + w];
        let mut lo = w;
        let mut hi = 0usize;
        for j in 1..=lt {
            if row[j] & CELL_OFF == 0 {
                if lo == w {
                    lo = j;
                }
                hi = j;
            }
        }
        ws.jlo[i] = lo;
        ws.jhi[i] = hi;
    }
    ws.jlo[0] = w;
    ws.jhi[0] = 0;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    if use_avx2 {
        build_t_soa(t_p, lt, &mut ws.t_soa);
    }

    for i in 1..=lq {
        let mut lo = ws.jlo[i];
        let mut hi = ws.jhi[i];
        // Backward at (i-1, j-1) reads prob[(i, j)] whenever (i-1, j-1) is active.
        if i > 1 && ws.jlo[i - 1] <= ws.jhi[i - 1] {
            let plo = (ws.jlo[i - 1] + 1).min(lt);
            let phi = (ws.jhi[i - 1] + 1).min(lt);
            if plo <= phi {
                lo = lo.min(plo);
                hi = hi.max(phi);
            }
        }
        if lo > hi {
            continue;
        }
        let dst = &mut ws.prob[i * w..i * w + w];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                prob_row_avx2(&q_p[i], &ws.t_soa, lo, hi, dst);
            }
            continue;
        }
        for j in lo..=hi {
            dst[j] = prob_fwd(&q_p[i], &t_p[j]);
        }
    }
}

/// Port of `PosteriorDecoder::forwardAlgorithm` (local, non-self). Writes forward values to
/// `p_mm`, scale factors to `scale` (len lq+2) and returns `Pforward`.
#[allow(clippy::too_many_arguments)]
fn forward(
    q_tr: &[[f32; NTRANS]],
    t_tr: &[[f32; NTRANS]],
    lq: usize,
    lt: usize,
    shift: f32,
    cells: &[u8],
    prob: &[f32],
    jlo: &[usize],
    jhi: &[usize],
    p_mm: &mut [f32],
    scale: &mut [f64],
    prev: &mut Vec<Col>,
    curr: &mut Vec<Col>,
) -> f64 {
    let w = lt + 1;
    let off = |i: usize, j: usize| cells[i * w + j] & CELL_OFF != 0;
    let mut pmin = 1.0f64;
    let cs = cshift(shift);
    let ssf = ss_factor();
    let mut scale_prod = 1.0f64;

    curr[0] = Col::default();
    for j in 1..=lt {
        if off(1, j) {
            curr[j] = Col::default();
        } else {
            let l = curr[j - 1];
            let tp = &t_tr[j - 1];
            curr[j] = Col {
                mm: prob[w + j] as f64 * cs,
                mi: 0.0,
                dg: 0.0,
                im: l.mm * q_tr[1][M2I] as f64 * tp[M2M] as f64 + l.im * q_tr[1][I2I] as f64 * tp[M2M] as f64,
                gd: l.mm * tp[M2D] as f64 + l.gd * tp[D2D] as f64,
            };
        }
    }
    for j in 0..=lt {
        p_mm[w + j] = curr[j].mm as f32;
        prev[j] = curr[j];
    }
    scale[0] = 1.0;
    scale[1] = 1.0;
    scale[2] = 1.0;

    for i in 2..=lq {
        let jmin = 1usize;
        if scale_prod < DBL_MIN_100 {
            scale_prod = 0.0;
        } else {
            scale_prod *= scale[i];
        }
        let qp = &q_tr[i - 1];
        let qc = &q_tr[i];
        let si = scale[i];
        let prow = &prob[i * w..i * w + w];
        let row_pmm = &mut p_mm[i * w..i * w + w];
        row_pmm[0] = 0.0;
        if off(i, jmin) {
            curr[jmin] = Col::default();
            row_pmm[jmin] = 0.0;
        } else {
            let p = prev[jmin];
            let tc = &t_tr[jmin];
            let mm1 = scale_prod * ssf * prow[jmin] as f64 * cs;
            curr[jmin] = Col {
                mm: mm1,
                im: 0.0,
                gd: 0.0,
                mi: si * (p.mm * qp[M2M] as f64 * tc[M2I] as f64 + p.mi * qp[M2M] as f64 * tc[I2I] as f64),
                dg: si * (p.mm * qp[M2D] as f64 + p.dg * qp[D2D] as f64),
            };
            row_pmm[jmin] = mm1 as f32;
        }
        let mut pmax_i = 0.0f64;
        for c in curr[jmin + 1..=lt].iter_mut() {
            *c = Col::default();
        }
        let lo = jlo[i].max(jmin + 1);
        let hi = jhi[i];
        for v in row_pmm[jmin + 1..lo.min(lt + 1)].iter_mut() {
            *v = 0.0;
        }
        if lo <= hi {
            let c_row = &cells[i * w..i * w + w];
            for j in lo..=hi {
                if c_row[j] & CELL_OFF != 0 {
                    row_pmm[j] = 0.0;
                    continue;
                }
                let d = prev[j - 1];
                let u = prev[j];
                let l = curr[j - 1];
                let tp = &t_tr[j - 1];
                let tc = &t_tr[j];
                let mm = prow[j] as f64 * cs * ssf * si
                    * (pmin
                        + d.mm * qp[M2M] as f64 * tp[M2M] as f64
                        + d.gd * qp[M2M] as f64 * tp[D2M] as f64
                        + d.im * qp[I2M] as f64 * tp[M2M] as f64
                        + d.dg * qp[D2M] as f64 * tp[M2M] as f64
                        + d.mi * qp[M2M] as f64 * tp[I2M] as f64);
                curr[j] = Col {
                    mm,
                    gd: l.mm * tp[M2D] as f64 + l.gd * tp[D2D] as f64,
                    im: l.mm * qc[M2I] as f64 * tp[M2M] as f64 + l.im * qc[I2I] as f64 * tp[M2M] as f64,
                    dg: si * (u.mm * qp[M2D] as f64 + u.dg * qp[D2D] as f64),
                    mi: si * (u.mm * qp[M2M] as f64 * tc[M2I] as f64 + u.mi * qp[M2M] as f64 * tc[I2I] as f64),
                };
                row_pmm[j] = mm as f32;
                pmax_i = pmax_i.max(mm);
            }
            for v in row_pmm[hi + 1..=lt].iter_mut() {
                *v = 0.0;
            }
        } else {
            for v in row_pmm[jmin + 1..=lt].iter_mut() {
                *v = 0.0;
            }
        }
        std::mem::swap(prev, curr);
        pmin *= si;
        if pmin < DBL_MIN_100 {
            pmin = 0.0;
        }
        scale[i + 1] = 1.0 / (pmax_i + 1.0);
    }

    let mut pforward = 1.0f64;
    for i in 1..=lq {
        let lo = jlo[i];
        let hi = jhi[i];
        if lo <= hi {
            let row_pmm = &p_mm[i * w..i * w + w];
            for &v in &row_pmm[lo..=hi] {
                pforward += v as f64;
            }
        }
        pforward *= scale[i + 1];
    }
    pforward
}

/// Port of `PosteriorDecoder::backwardAlgorithm` (local, non-self): turns the forward values in
/// `p_mm` into posterior probabilities of the MM state.
#[allow(clippy::too_many_arguments)]
fn backward(
    q_tr: &[[f32; NTRANS]],
    t_tr: &[[f32; NTRANS]],
    lq: usize,
    lt: usize,
    shift: f32,
    cells: &[u8],
    prob: &[f32],
    jlo: &[usize],
    jhi: &[usize],
    p_mm: &mut [f32],
    scale: &[f64],
    pforward: f64,
    prev: &mut Vec<Col>,
    curr: &mut Vec<Col>,
) {
    let w = lt + 1;
    let off = |i: usize, j: usize| cells[i * w + j] & CELL_OFF != 0;
    let cs = cshift(shift);
    let ssf = ss_factor();
    let mut scale_prod = scale[lq + 1];
    for j in (1..=lt).rev() {
        if off(lq, j) {
            p_mm[lq * w + j] = 0.0;
            prev[j].mm = 0.0;
        } else {
            prev[j].mm = scale[lq + 1];
            p_mm[lq * w + j] = (p_mm[lq * w + j] as f64 * scale[lq + 1] / pforward) as f32;
        }
        prev[j].mi = 0.0;
        prev[j].dg = 0.0;
    }
    let mut pmin = scale[lq + 1];

    for i in (1..lq).rev() {
        let jmin = 1usize;
        let s1 = scale[i + 1];
        scale_prod *= s1;
        if scale_prod < DBL_MIN_100 {
            scale_prod = 0.0;
        }
        if off(i, lt) {
            p_mm[i * w + lt] = 0.0;
            curr[lt].mm = 0.0;
        } else {
            curr[lt].mm = scale_prod;
            p_mm[i * w + lt] = (p_mm[i * w + lt] as f64 * scale_prod / pforward) as f32;
        }
        pmin *= s1;
        if pmin < DBL_MIN_100 {
            pmin = 0.0;
        }
        curr[lt].im = 0.0;
        curr[lt].mi = 0.0;
        curr[lt].dg = 0.0;
        curr[lt].gd = 0.0;
        for c in curr[jmin..lt].iter_mut() {
            *c = Col::default();
        }
        let qi = &q_tr[i];
        let lo = jlo[i].max(jmin);
        let hi = jhi[i].min(lt.saturating_sub(1));
        if lo <= hi {
            let c_row = &cells[i * w..i * w + w];
            let p_next = &prob[(i + 1) * w..(i + 1) * w + w];
            let row_pmm = &mut p_mm[i * w..i * w + w];
            for j in (lo..=hi).rev() {
                if c_row[j] & CELL_OFF != 0 {
                    row_pmm[j] = 0.0;
                    continue;
                }
                let tj = &t_tr[j];
                let pmatch = prev[j + 1].mm * p_next[j + 1] as f64 * ssf * cs * s1;
                let r = curr[j + 1];
                let u = prev[j];
                let mm = pmin
                    + pmatch * qi[M2M] as f64 * tj[M2M] as f64
                    + r.gd * tj[M2D] as f64
                    + r.im * qi[M2I] as f64 * tj[M2M] as f64
                    + u.dg * qi[M2D] as f64 * s1
                    + u.mi * qi[M2M] as f64 * tj[M2I] as f64 * s1;
                curr[j] = Col {
                    mm,
                    gd: pmatch * qi[M2M] as f64 * tj[D2M] as f64 + r.gd * tj[D2D] as f64,
                    im: pmatch * qi[I2M] as f64 * tj[M2M] as f64 + r.im * qi[I2I] as f64 * tj[M2M] as f64,
                    dg: pmatch * qi[D2M] as f64 * tj[M2M] as f64 + u.dg * qi[D2D] as f64 * s1,
                    mi: pmatch * qi[M2M] as f64 * tj[I2M] as f64 + u.mi * qi[M2M] as f64 * tj[I2I] as f64 * s1,
                };
                row_pmm[j] *= (mm / pforward) as f32;
            }
        }
        std::mem::swap(prev, curr);
    }
}

/// Port of `PosteriorDecoder::macAlgorithm` (local): maximise the summed posterior minus `mact`
/// per aligned pair. Writes predecessor states into bits 0-2 of `cells`; returns (i2, j2).
fn mac(p_mm: &[f32], cells: &mut [u8], lq: usize, lt: usize, mact: f32, s_prev: &mut [f32], s_curr: &mut [f32]) -> (i32, i32) {
    let w = lt + 1;
    let set_state = |c: &mut u8, v: u8| *c = (*c & 0xF8) | v;
    for v in s_prev.iter_mut() {
        *v = 0.0;
    }
    let mut score_mac = -f32::MAX;
    let (mut i2, mut j2) = (0i32, 0i32);
    set_state(&mut cells[0], STOP);
    let half_mact = 0.5 * mact as f64;
    for i in 1..=lq {
        s_curr[0] = 0.0;
        for j in 1..=lt {
            let c = &mut cells[i * w + j];
            set_state(c, 0);
            if *c & CELL_OFF != 0 {
                s_curr[j] = -f32::MIN_POSITIVE;
                set_state(c, STOP);
                continue;
            }
            let p = p_mm[i * w + j];
            let term1 = p - mact;
            let term2 = s_prev[j - 1] + p - mact;
            let term3 = (s_prev[j] as f64 - half_mact) as f32;
            let term4 = (s_curr[j - 1] as f64 - half_mact) as f32;
            let (mut best, mut b) = if term1 > term2 { (term1, STOP) } else { (term2, MM) };
            if term3 > best {
                best = term3;
                b = MI;
            }
            if term4 > best {
                best = term4;
                b = IM;
            }
            s_curr[j] = best;
            set_state(c, b);
            if best > score_mac {
                i2 = i as i32;
                j2 = j as i32;
                score_mac = best;
            }
        }
        s_prev[..=lt].copy_from_slice(&s_curr[..=lt]);
    }
    (i2, j2)
}

/// Result of [`backtrace_mac`]: path arrays as in `Hit` (step 1 = last pair).
#[derive(Clone, Debug, Default)]
pub struct MacPath {
    pub i: Vec<i32>,
    pub j: Vec<i32>,
    pub states: Vec<u8>,
    pub nsteps: i32,
    pub matched_cols: i32,
    pub alt_i: Vec<i32>,
    pub alt_j: Vec<i32>,
}

/// Port of the path part of `PosteriorDecoder::backtraceMAC`.
pub fn backtrace_mac(cells: &mut [u8], lq: usize, lt: usize, i2: i32, j2: i32) -> MacPath {
    let w = lt + 1;
    for i in 0..=lq {
        cells[i * w + 1] &= 0xF8;
    }
    for j in 1..=lt {
        cells[w + j] &= 0xF8;
    }
    let cap = (i2 + j2 + 2) as usize;
    let mut p = MacPath { i: vec![0; cap], j: vec![0; cap], states: vec![0; cap], matched_cols: 1, ..Default::default() };
    let (mut i, mut j) = (i2, j2);
    let mut step = 0usize;
    let state_at = |c: &[u8], i: i32, j: i32| c[i as usize * w + j as usize] & 7;
    if state_at(cells, i, j) != MM {
        p.i[0] = i;
        p.j[0] = j;
        p.alt_i.push(i);
        p.alt_j.push(j);
    } else {
        loop {
            step += 1;
            let state = state_at(cells, i, j);
            p.states[step] = state;
            p.i[step] = i;
            p.j[step] = j;
            p.alt_i.push(i);
            p.alt_j.push(j);
            match state {
                MM => {
                    p.matched_cols += 1;
                    i -= 1;
                    j -= 1;
                }
                IM => j -= 1,
                MI => i -= 1,
                STOP => break,
                _ => panic!("unallowed state value {state} during MAC backtrace at step {step}, (i,j)=({i},{j})"),
            }
        }
    }
    p.states[step] = MM;
    p.nsteps = step as i32;
    p.i.truncate(step + 1);
    p.j.truncate(step + 1);
    p.states.truncate(step + 1);
    p
}

/// Port of `PosteriorDecoder::realign`: Forward, Backward, MAC and MAC backtrace for one hit.
/// `q` must be prepared with [`prepare_query`]; `t` is the realignment template (its begin/end
/// transitions are reset here, as upstream). `excluded` holds the MAC paths of earlier ireps of
/// the same template. Scores and statistics of the hit are left unchanged (upstream memorises
/// and restores them); its path, S, P_posterior and sum_of_probs are replaced.
pub fn realign(par: &Parameters, q: &Hmm, t: &mut Hmm, hit: &mut Hit, excluded: &[(Vec<i32>, Vec<i32>)], ws: &mut PosteriorWorkspace) {
    if !par.loc {
        panic!("global alignment mode (-glob) not yet supported");
    }
    assert_no_ss(q, t);
    let (lq, lt) = (q.l, t.l);
    let w = lt + 1;
    ws.reset(lq, lt);
    init_template_transitions(t);
    hit.alt_i.clear();
    hit.alt_j.clear();
    hit.realign_around_viterbi = true;
    mask_viterbi_alignment(&mut ws.cells, w, lq as i32, lt as i32, hit);
    for (ai, aj) in excluded {
        exclude_mac_alignment(&mut ws.cells, w, lq as i32, hit.l, ai, aj);
    }
    precompute_spans_and_prob(&q.p, &t.p, lq, lt, ws);
    let pforward = forward(
        &q.tr, &t.tr, lq, lt, par.shift, &ws.cells, &ws.prob, &ws.jlo, &ws.jhi, &mut ws.p_mm, &mut ws.scale,
        &mut ws.prev, &mut ws.curr,
    );
    backward(
        &q.tr, &t.tr, lq, lt, par.shift, &ws.cells, &ws.prob, &ws.jlo, &ws.jhi, &mut ws.p_mm, &ws.scale, pforward,
        &mut ws.prev, &mut ws.curr,
    );
    let (i2, j2) = mac(&ws.p_mm, &mut ws.cells, lq, lt, par.mact as f32, &mut ws.s_prev, &mut ws.s_curr);
    let path = backtrace_mac(&mut ws.cells, lq, lt, i2, j2);

    let n = path.nsteps as usize;
    let mut s = vec![0.0f32; n + 1];
    let mut pp = vec![0.0f32; n + 1];
    let mut sum_of_probs = 0.0f32;
    for step in 1..=n {
        if path.states[step] == MM {
            let (i, j) = (path.i[step] as usize, path.j[step] as usize);
            s[step] = score_col(&q.p[i], &t.p[j]);
            pp[step] = ws.p_mm[i * w + j];
            if t.nss_dssp < 0 || t.ss_dssp[j] > 0 {
                sum_of_probs += pp[step];
            }
        }
    }
    hit.pforward = pforward;
    hit.i2 = i2;
    hit.j2 = j2;
    hit.i1 = path.i[n];
    hit.j1 = path.j[n];
    hit.nsteps = path.nsteps;
    hit.matched_cols = path.matched_cols;
    hit.i = path.i;
    hit.j = path.j;
    hit.states = path.states;
    hit.s_ss = vec![0.0; n + 1];
    hit.s = s;
    hit.p_posterior = Some(pp);
    hit.sum_of_probs = sum_of_probs;
    hit.alt_i = path.alt_i;
    hit.alt_j = path.alt_j;
}

/// `Lmaxmem` of perform_realign / premerge: longest template that fits `-maxmem`.
pub fn lmaxmem(par: &Parameters, q_l: usize) -> i64 {
    ((par.maxmem as f64 - 0.5) * 1024.0 * 1024.0 * 1024.0 / 24.0 / q_l as f64 / par.threads as f64) as i64
}

/// Port of `PosteriorDecoderRunner::executeComputation` for the hits at `idx` of `list`:
/// prepares the query, groups hits by database entry (ordered by entry name, then irep), fetches
/// one realignment template per entry and realigns the group in irep order.
pub fn execute_computation(
    par: &Parameters,
    q: &mut Hmm,
    list: &mut HitList,
    idx: &[usize],
    templates: &mut dyn RealignTemplates,
    ws: &mut PosteriorWorkspace,
) {
    prepare_query(q);
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for &k in idx {
        groups.entry(list.hits[k].entry_name.clone()).or_default().push(k);
    }
    for (_, mut g) in groups {
        g.sort_by_key(|&k| list.hits[k].irep);
        let mut t = templates.template(&list.hits[g[0]], q);
        let mut excluded: Vec<(Vec<i32>, Vec<i32>)> = Vec::new();
        for k in g {
            let hit = &mut list.hits[k];
            realign(par, q, &mut t, hit, &excluded, ws);
            excluded.push((hit.alt_i.clone(), hit.alt_j.clone()));
        }
    }
}

/// Port of `HHblits::premerge`: realign up to `par.premerge` top hits one by one and hand each to
/// `merge` (the driver merges the hit's MSA into the query alignment and rebuilds `q`, as
/// upstream's mergeHitsToQuery + FrequenciesAndTransitions + pseudocounts + Log2Lin). The
/// realigned hit replaces the original in place.
pub fn premerge(
    par: &Parameters,
    q: &mut Hmm,
    list: &mut HitList,
    templates: &mut dyn RealignTemplates,
    merge: &mut dyn FnMut(&Hit, &mut Hmm),
) {
    let lmax_mem = lmaxmem(par, q.l);
    let bz = par.big_b.max(par.big_z);
    let small_bz = par.b.max(par.z);
    let mut ws = PosteriorWorkspace::default();
    let mut merged = 0;
    let mut k = 0;
    while k < list.hits.len() && merged < par.premerge {
        let h = &list.hits[k];
        k += 1;
        if h.l as i64 > lmax_mem {
            continue;
        }
        if merged >= bz {
            break;
        }
        if merged >= small_bz && h.probab < par.p {
            break;
        }
        if merged >= small_bz && h.eval > par.big_e {
            continue;
        }
        merged += 1;
        if h.eval > par.e {
            continue;
        }
        execute_computation(par, q, list, &[k - 1], templates, &mut ws);
        merge(&list.hits[k - 1], q);
    }
}

/// Select hit indices for MAC realignment using the -e/-E/-p/-b/-B/-z/-Z/-realign_max rules
/// and the `-maxmem` limit.
pub fn select_for_realign(par: &Parameters, q_l: usize, list: &HitList) -> Vec<usize> {
    let lmax_mem = lmaxmem(par, q_l);
    let bz = par.big_b.max(par.big_z);
    let small_bz = par.b.max(par.z);
    let mut selected = Vec::new();
    let mut n_realignments = 0;
    for (k, h) in list.hits.iter().enumerate() {
        if n_realignments >= par.realign_max && n_realignments >= bz {
            break;
        }
        if h.eval > par.e {
            if n_realignments >= bz {
                continue;
            }
            if n_realignments >= small_bz && h.probab < par.p {
                continue;
            }
            if n_realignments >= small_bz && h.eval > par.big_e {
                continue;
            }
        }
        if h.l as i64 > lmax_mem {
            continue;
        }
        selected.push(k);
        n_realignments += 1;
    }
    selected
}

/// First half of `HHblits::perform_realign`: select hits by the -e/-E/-p/-b/-B/-z/-Z/-realign_max
/// rules and the memory limit, then MAC-realign them.
pub fn realign_selected(par: &Parameters, q: &mut Hmm, list: &mut HitList, templates: &mut dyn RealignTemplates) {
    let selected = select_for_realign(par, q.l, list);
    let mut ws = PosteriorWorkspace::default();
    execute_computation(par, q, list, &selected, templates, &mut ws);
}

/// Second half of `HHblits::perform_realign`: delete hits with fewer than `min_col_realign`
/// matched columns (within the same -e/-E/-p/-b/-B/-z/-Z window).
pub fn delete_short_alignments(par: &Parameters, list: &mut HitList, min_col_realign: i32) {
    let bz = par.big_b.max(par.big_z);
    let small_bz = par.b.max(par.z);
    let mut nhits = 0;
    let mut k = 0;
    while k < list.hits.len() {
        let h = &list.hits[k];
        if nhits > par.realign_max && nhits >= bz {
            break;
        }
        if h.eval > par.e
            && (nhits >= bz || (nhits >= small_bz && h.probab < par.p) || (nhits >= small_bz && h.eval > par.big_e))
        {
            k += 1;
            continue;
        }
        if h.matched_cols < min_col_realign {
            list.hits.remove(k);
        } else {
            k += 1;
        }
        nhits += 1;
    }
}

/// Port of `HHblits::perform_realign` = [`realign_selected`] + [`delete_short_alignments`].
pub fn perform_realign(par: &Parameters, q: &mut Hmm, list: &mut HitList, templates: &mut dyn RealignTemplates, min_col_realign: i32) {
    realign_selected(par, q, list, templates);
    delete_short_alignments(par, list, min_col_realign);
}
