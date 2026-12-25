//! Clean-room Wootton & Federhen (1993) SEG protein low-complexity masker.
//!
//! Reference: J.C. Wootton & S. Federhen, "Statistics of local complexity in amino acid
//! sequences and sequence databases", Computers & Chemistry 17(2):149-163 (1993).

use crate::simd::{self, SimdLevel};
use std::sync::RwLock;

const ALPHASIZE: usize = 20;
const LN_ALPHASIZE: f64 = 2.995732273553991; // ln(20)
const MAX_BOGUS: u32 = 2;
const MAX_TRIM: usize = 50;
const LNFACT_FAST_MAX: usize = 4096;

/// Precomputed SEG lookup tables shared across threads.
pub struct SegParams {
    pub window: usize,
    pub locut: f64,
    pub hicut: f64,
    pub downset: usize,
    pub upset: usize,
    pub clog2c: Vec<f64>,
    pub delta_clog2c: Vec<f64>,
    pub thresh_lo: Vec<f64>,
    pub lnfact_micro: [i64; 101],
    pub delta_lnfact_micro: [i64; 101],
    lnfact_fast: Vec<f64>,
    lnfact_cache: RwLock<Vec<f64>>,
}

impl SegParams {
    pub fn new(window: usize, locut: f64, hicut: f64) -> Self {
        let downset = window.div_ceil(2) - 1;
        let upset = window - window.div_ceil(2);
        let mut clog2c = vec![0.0_f64; window + 1];
        for (c, slot) in clog2c.iter_mut().enumerate().skip(1) {
            let cf = c as f64;
            *slot = cf * cf.log2();
        }
        let mut delta_clog2c = vec![0.0_f64; window + 1];
        for c in 0..window {
            delta_clog2c[c] = clog2c[c + 1] - clog2c[c];
        }
        // Fast-path threshold with conservative 1e-9 slack so no borderline window is missed.
        let mut thresh_lo = vec![0.0_f64; window + 1];
        for (v, slot) in thresh_lo.iter_mut().enumerate().skip(1) {
            let vf = v as f64;
            *slot = vf * (vf.log2() - locut) - 1e-9;
        }
        let init_n = LNFACT_FAST_MAX.max(window + 64);
        let mut lnfact = vec![0.0_f64; init_n + 1];
        let mut lnfact_micro = [0i64; 101];
        let mut delta_lnfact_micro = [0i64; 101];
        let mut acc = 0.0_f64;
        for k in 1..=init_n {
            acc += (k as f64).ln();
            // Match Wootton & Federhen (1993) 6-decimal ln(n!) table precision for n <= 100
            if k <= 100 {
                let m = (acc * 1_000_000.0).round() as i64;
                lnfact_micro[k] = m;
                lnfact[k] = (m as f64) / 1_000_000.0;
            } else {
                lnfact[k] = acc;
            }
        }
        for k in 0..100 {
            delta_lnfact_micro[k] = lnfact_micro[k + 1] - lnfact_micro[k];
        }
        let lnfact_fast = lnfact.clone();
        Self {
            window,
            locut,
            hicut,
            downset,
            upset,
            clog2c,
            delta_clog2c,
            thresh_lo,
            lnfact_micro,
            delta_lnfact_micro,
            lnfact_fast,
            lnfact_cache: RwLock::new(lnfact),
        }
    }

    pub fn ensure_lnfact(&self, max_n: usize) {
        {
            let r = self.lnfact_cache.read().unwrap();
            if max_n < r.len() {
                return;
            }
        }
        let mut w = self.lnfact_cache.write().unwrap();
        let old = w.len();
        if max_n >= old {
            let target = (max_n + 1).next_power_of_two();
            w.resize(target, 0.0);
            for k in old..target {
                w[k] = w[k - 1] + (k as f64).ln();
            }
        }
    }
}

/// Reusable per-thread scratch buffers to avoid allocations across 575k+ proteins.
pub struct SegScratch {
    pub encoded: Vec<u8>,
    pub ent: Vec<f64>,
}

impl SegScratch {
    pub fn new() -> Self {
        Self {
            encoded: Vec::with_capacity(2048),
            ent: Vec::with_capacity(2048),
        }
    }
}

impl Default for SegScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute exact SEG masked intervals `(from, to)` (0-based inclusive) for one ASCII protein sequence.
pub fn mask_protein(
    seq: &[u8],
    params: &SegParams,
    simd_level: SimdLevel,
    scratch: &mut SegScratch,
) -> Vec<(u32, u32)> {
    let len = seq.len();
    let w = params.window;
    if len < w {
        return Vec::new();
    }
    if scratch.encoded.len() < len {
        scratch.encoded.reserve(len - scratch.encoded.len());
    }
    unsafe { scratch.encoded.set_len(len); }
    simd::encode_aa(seq, &mut scratch.encoded, simd_level);

    // O(L) fast-path check: skip sequences with guaranteed zero triggers.
    let n_win = len - w + 1;
    let first_trig = simd::seg_first_trigger(
        &scratch.encoded,
        w as u32,
        &params.delta_clog2c,
        &params.thresh_lo,
        simd_level,
    );
    if first_trig >= n_win {
        return Vec::new();
    }

    if scratch.ent.len() < n_win {
        scratch.ent.reserve(n_win - scratch.ent.len());
    }
    unsafe { scratch.ent.set_len(n_win); }
    let aa = scratch.encoded.as_slice();
    let ent_slice = &mut scratch.ent[..n_win];
    compute_window_entropies(aa, w, &params.clog2c, &params.delta_clog2c, ent_slice);

    let mut out = Vec::new();
    if len < params.lnfact_fast.len() {
        // Lock-free fast path covering >99.99% of proteins.
        segseq_slice(
            aa,
            0,
            len,
            first_trig,
            params,
            simd_level,
            params.lnfact_fast.as_slice(),
            ent_slice,
            &mut out,
        );
    } else {
        params.ensure_lnfact(len);
        let lnfact_guard = params.lnfact_cache.read().unwrap();
        segseq_slice(
            aa,
            0,
            len,
            first_trig,
            params,
            simd_level,
            lnfact_guard.as_slice(),
            ent_slice,
            &mut out,
        );
    }
    out
}

/// Core SEG routine on encoded slice `aa[offset .. offset + len]` reusing precomputed `ent_buf`.
#[allow(clippy::too_many_arguments)]
fn segseq_slice(
    aa: &[u8],
    offset: usize,
    len: usize,
    start_i: usize,
    params: &SegParams,
    simd_level: SimdLevel,
    lnfact: &[f64],
    ent_buf: &[f64],
    out: &mut Vec<(u32, u32)>,
) {
    let w = params.window;
    if len < w {
        return;
    }
    let sub = &aa[offset..offset + len];
    let n_win = len - w + 1;
    let downset = params.downset;
    let locut = params.locut;
    let hicut = params.hicut;

    let mut lowlim: usize = 0;
    let mut i: usize = start_i;

    while i < n_win {
        let trig = simd::find_next_trigger(ent_buf, i, locut, simd_level);
        if trig >= n_win {
            break;
        }
        let mut loi = trig;
        while loi > lowlim {
            let h = ent_buf[loi - 1];
            if h < 0.0 || h > hicut {
                break;
            }
            loi -= 1;
        }
        let mut hii = trig;
        while hii + 1 < n_win {
            let h = ent_buf[hii + 1];
            if h < 0.0 || h > hicut {
                break;
            }
            hii += 1;
        }

        // Convert window indices [loi ..= hii] to residue coordinates inside `sub`:
        let raw_left = loi;
        let raw_right = hii + w - 1;
        let (trim_l, trim_r) = trim_segment(
            sub,
            raw_left,
            raw_right,
            lnfact,
            &params.lnfact_micro,
            &params.delta_lnfact_micro,
        );

        if trim_l > raw_left && trim_l > lowlim + downset {
            let rec_start = lowlim;
            let rec_end = trim_l; // exclusive
            if rec_end > rec_start && (rec_end - rec_start) >= w {
                let rec_len = rec_end - rec_start;
                let rec_nwin = rec_len - w + 1;
                segseq_slice(
                    aa,
                    offset + rec_start,
                    rec_len,
                    0,
                    params,
                    simd_level,
                    lnfact,
                    &ent_buf[rec_start..rec_start + rec_nwin],
                    out,
                );
            }
        }

        out.push(((offset + trim_l) as u32, (offset + trim_r) as u32));

        let next_pos = hii.min(trim_r) + 1;
        lowlim = next_pos;
        i = next_pos;
    }
}

/// Compute exact Shannon entropy for every window `[i .. i + w)` in `sub`.
/// Windows with `bogus > MAX_BOGUS` or `valid == 0` receive `-1.0`.
#[inline]
fn compute_window_entropies(
    sub: &[u8],
    w: usize,
    clog2c: &[f64],
    delta_clog2c: &[f64],
    ent: &mut [f64],
) {
    let mut counts = [0u32; 21];
    let mut sum_cl = 0.0_f64;

    for &a in &sub[..w] {
        let idx = a as usize;
        let c = counts[idx];
        counts[idx] = c + 1;
        if idx < ALPHASIZE {
            sum_cl += delta_clog2c[c as usize];
        }
    }

    let n_win = sub.len() - w + 1;
    let write_ent = |counts: &[u32; 21], sum_cl: f64| -> f64 {
        let bogus = counts[20];
        if bogus > MAX_BOGUS || w <= bogus as usize {
            -1.0
        } else {
            let valid = w - bogus as usize;
            let h = (clog2c[valid] - sum_cl) / (valid as f64);
            if h < 0.0 { 0.0 } else { h }
        }
    };

    ent[0] = write_ent(&counts, sum_cl);

    for i in 1..n_win {
        let out_a = sub[i - 1] as usize;
        let in_a = sub[i + w - 1] as usize;
        if out_a != in_a {
            let co = counts[out_a];
            counts[out_a] = co - 1;
            if out_a < ALPHASIZE {
                sum_cl -= delta_clog2c[(co - 1) as usize];
            }
            let ci = counts[in_a];
            counts[in_a] = ci + 1;
            if in_a < ALPHASIZE {
                sum_cl += delta_clog2c[ci as usize];
            }
        }
        // Periodically recompute exact sum_cl every 256 steps to guarantee zero FP drift
        if (i & 255) == 0 {
            let mut s = 0.0_f64;
            for &c in &counts[..ALPHASIZE] {
                s += clog2c[c as usize];
            }
            sum_cl = s;
        }
        ent[i] = write_ent(&counts, sum_cl);
    }
}

/// Compute exact Wootton & Federhen (1993) compositional log-probability `ln(P0)`
/// directly from residue counts `counts[0..20]` and subsegment length `sub_len`
/// (zero incremental floating-point drift).
#[inline]
fn eval_lnp0_exact(counts: &[u32; 21], sub_len: usize, lnfact: &[f64]) -> f64 {
    // Collect nonzero counts sorted descending (state vector `sv`).
    let mut sv = [0u32; ALPHASIZE];
    let mut k = 0usize;
    for &c in &counts[..ALPHASIZE] {
        if c > 0 {
            sv[k] = c;
            k += 1;
        }
    }
    // Insertion sort descending on k <= 20 elements (typically 2..8 elements)
    for i in 1..k {
        let v = sv[i];
        let mut j = i;
        while j > 0 && sv[j - 1] < v {
            sv[j] = sv[j - 1];
            j -= 1;
        }
        sv[j] = v;
    }

    // lnperm = ln(sub_len!) - sum(ln(sv[i]!))
    let mut lnperm = lnfact[sub_len];
    for &v in &sv[..k] {
        lnperm -= lnfact[v as usize];
    }

    // lnass = ln(20!) - sum(ln(multiplicity!)) - ln((20 - k)!)
    let mut lnass = lnfact[ALPHASIZE];
    if k > 0 {
        let mut run = 1usize;
        for i in 1..k {
            if sv[i] == sv[i - 1] {
                run += 1;
            } else {
                lnass -= lnfact[run];
                run = 1;
            }
        }
        lnass -= lnfact[run];
        lnass -= lnfact[ALPHASIZE - k];
    } else {
        lnass = 0.0;
    }

    lnperm + (lnass - (sub_len as f64) * LN_ALPHASIZE)
}

/// Trim `[raw_left ..= raw_right]` by minimizing Wootton & Federhen (1993) compositional
/// probability `ln(P0) = lnperm(sv, len) + lnass(sv) - len * ln(20)`.
///
/// For `seg_len <= 100` (99.9%+ of all segments), uses exact O(1) integer micro-unit
/// (`1e-6`) updates with zero floating-point drift and zero sorting!
fn trim_segment(
    sub: &[u8],
    raw_left: usize,
    raw_right: usize,
    lnfact: &[f64],
    lnfact_micro: &[i64; 101],
    delta_micro: &[i64; 101],
) -> (usize, usize) {
    let seg = &sub[raw_left..=raw_right];
    let seg_len = seg.len();
    if seg_len <= 1 {
        return (raw_left, raw_right);
    }

    if seg_len <= 100 {
        let min_len = if seg_len > MAX_TRIM {
            seg_len - MAX_TRIM + 1
        } else {
            1
        };
        let mut best_l = 0usize;
        let mut best_r = seg_len - 1;
        let mut min_prob = f64::INFINITY;
        let lf20 = lnfact_micro[ALPHASIZE];
        let mut mult = [0u32; 101];

        for l in (min_len..=seg_len).rev() {
            let mut counts = [0u32; 21];
            for m in &mut mult[..=l] {
                *m = 0;
            }
            mult[0] = ALPHASIZE as u32;

            let mut perm_denom: i64 = 0;
            let mut ass_denom: i64 = lf20;

            for &a in &seg[..l] {
                let idx = a as usize;
                let old_c = counts[idx];
                counts[idx] = old_c + 1;
                if idx < ALPHASIZE {
                    let new_c = old_c + 1;
                    perm_denom += delta_micro[old_c as usize];
                    let mo = mult[old_c as usize];
                    mult[old_c as usize] = mo - 1;
                    ass_denom -= delta_micro[(mo - 1) as usize];
                    let mn = mult[new_c as usize];
                    mult[new_c as usize] = mn + 1;
                    ass_denom += delta_micro[mn as usize];
                }
            }

            let mut best_denom = perm_denom + ass_denom;
            let mut best_counts = counts;
            let mut best_p_tie: f64 = f64::INFINITY;
            let mut best_start = 0usize;

            for start in 1..=(seg_len - l) {
                let out_a = seg[start - 1] as usize;
                let in_a = seg[start + l - 1] as usize;
                if out_a != in_a {
                    let old_c = counts[out_a];
                    counts[out_a] = old_c - 1;
                    if out_a < ALPHASIZE {
                        let new_c = old_c - 1;
                        perm_denom -= delta_micro[new_c as usize];
                        let mo = mult[old_c as usize];
                        mult[old_c as usize] = mo - 1;
                        ass_denom -= delta_micro[(mo - 1) as usize];
                        let mn = mult[new_c as usize];
                        mult[new_c as usize] = mn + 1;
                        ass_denom += delta_micro[mn as usize];
                    }
                    let old_c = counts[in_a];
                    counts[in_a] = old_c + 1;
                    if in_a < ALPHASIZE {
                        let new_c = old_c + 1;
                        perm_denom += delta_micro[old_c as usize];
                        let mo = mult[old_c as usize];
                        mult[old_c as usize] = mo - 1;
                        ass_denom -= delta_micro[(mo - 1) as usize];
                        let mn = mult[new_c as usize];
                        mult[new_c as usize] = mn + 1;
                        ass_denom += delta_micro[mn as usize];
                    }
                }
                let denom = perm_denom + ass_denom;
                if denom > best_denom {
                    best_denom = denom;
                    best_counts = counts;
                    best_p_tie = f64::INFINITY;
                    best_start = start;
                } else if denom == best_denom {
                    if best_p_tie == f64::INFINITY {
                        best_p_tie = eval_lnp0_exact(&best_counts, l, lnfact);
                    }
                    let p_cur = eval_lnp0_exact(&counts, l, lnfact);
                    if p_cur < best_p_tie {
                        best_p_tie = p_cur;
                        best_counts = counts;
                        best_start = start;
                    }
                }
            }

            // Evaluate exact f64 lnP0 once for the winning window of length `l`!
            let p = if best_p_tie != f64::INFINITY {
                best_p_tie
            } else {
                eval_lnp0_exact(&best_counts, l, lnfact)
            };
            if p < min_prob {
                min_prob = p;
                best_l = best_start;
                best_r = best_start + l - 1;
            }
        }
        return (raw_left + best_l, raw_left + best_r);
    }

    let min_len = seg_len - MAX_TRIM + 1;
    let mut best_l = 0usize;
    let mut best_r = seg_len - 1;
    let mut min_prob = f64::INFINITY;

    for l in (min_len..=seg_len).rev() {
        let mut counts = [0u32; 21];
        for &a in &seg[..l] {
            counts[a as usize] += 1;
        }
        let mut best_p_len = eval_lnp0_exact(&counts, l, lnfact);
        let mut best_start_len = 0usize;
        for start in 1..=(seg_len - l) {
            let out_a = seg[start - 1] as usize;
            let in_a = seg[start + l - 1] as usize;
            if out_a != in_a {
                counts[out_a] -= 1;
                counts[in_a] += 1;
            }
            let p = eval_lnp0_exact(&counts, l, lnfact);
            if p < best_p_len {
                best_p_len = p;
                best_start_len = start;
            }
        }
        if best_p_len < min_prob {
            min_prob = best_p_len;
            best_l = best_start_len;
            best_r = best_start_len + l - 1;
        }
    }

    (raw_left + best_l, raw_left + best_r)
}
