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
const FIX_SCALE: f64 = 1_048_576.0; // 2^20
const FIX_SLACK: i64 = 64; // > max rounding error across 20 terms (<= 10)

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
    pub delta_fix: Vec<i64>,
    pub thresh_lo_fix: Vec<i64>,
    pub thresh_lo_sure: Vec<i64>,
    pub thresh_hi_fix: Vec<i64>,
    pub thresh_hi_sure: Vec<i64>,
    pub lnfact_micro: [i32; 101],
    pub delta_lnfact_micro: [i32; 101],
    pub trim_base_f64: [f64; 101],
    lnfact_fast: Vec<f64>,
    lnfact_cache: RwLock<Vec<f64>>,
}

impl SegParams {
    pub fn new(window: usize, locut: f64, hicut: f64) -> Self {
        let downset = window.div_ceil(2) - 1;
        let upset = window - window.div_ceil(2);
        let mut clog2c = vec![0.0_f64; window + 1];
        let mut clog2c_fix = vec![0i64; window + 1];
        for c in 1..=window {
            let cf = c as f64;
            let v = cf * cf.log2();
            clog2c[c] = v;
            clog2c_fix[c] = (v * FIX_SCALE).round() as i64;
        }
        let mut delta_clog2c = vec![0.0_f64; window + 1];
        let mut delta_fix = vec![0i64; window + 1];
        for c in 0..window {
            delta_clog2c[c] = clog2c[c + 1] - clog2c[c];
            delta_fix[c] = clog2c_fix[c + 1] - clog2c_fix[c];
        }
        // Two-sided provably lossless fixed-point bands for locut and hicut:
        //   sum_fix < thresh_*_fix   => guaranteed h > cut
        //   sum_fix >= thresh_*_sure => guaranteed h <= cut
        //   otherwise                => evaluate exact f64 entropy
        let mut thresh_lo = vec![0.0_f64; window + 1];
        let mut thresh_lo_fix = vec![i64::MIN; window + 1];
        let mut thresh_lo_sure = vec![i64::MAX; window + 1];
        let mut thresh_hi_fix = vec![i64::MIN; window + 1];
        let mut thresh_hi_sure = vec![i64::MAX; window + 1];
        for v in 1..=window {
            let vf = v as f64;
            let log2v = vf.log2();
            let t_lo_exact = vf * (log2v - locut);
            let t_hi_exact = vf * (log2v - hicut);
            thresh_lo[v] = t_lo_exact - 1e-9;
            thresh_lo_fix[v] = (t_lo_exact * FIX_SCALE).floor() as i64 - FIX_SLACK;
            thresh_lo_sure[v] = (t_lo_exact * FIX_SCALE).ceil() as i64 + FIX_SLACK;
            thresh_hi_fix[v] = (t_hi_exact * FIX_SCALE).floor() as i64 - FIX_SLACK;
            thresh_hi_sure[v] = (t_hi_exact * FIX_SCALE).ceil() as i64 + FIX_SLACK;
        }
        let init_n = LNFACT_FAST_MAX.max(window + 64);
        let mut lnfact = vec![0.0_f64; init_n + 1];
        let mut lnfact_micro = [0i32; 101];
        let mut delta_lnfact_micro = [0i32; 101];
        let mut acc = 0.0_f64;
        for k in 1..=init_n {
            acc += (k as f64).ln();
            // Match Wootton & Federhen (1993) 6-decimal ln(n!) table precision for n <= 100
            if k <= 100 {
                let m = (acc * 1_000_000.0).round() as i32;
                lnfact_micro[k] = m;
                lnfact[k] = (m as f64) / 1_000_000.0;
            } else {
                lnfact[k] = acc;
            }
        }
        for k in 0..100 {
            delta_lnfact_micro[k] = lnfact_micro[k + 1] - lnfact_micro[k];
        }
        let mut trim_base_f64 = [0.0_f64; 101];
        let lf20_f = lnfact[ALPHASIZE];
        for l in 1..=100 {
            trim_base_f64[l] = lnfact[l] + lf20_f - (l as f64) * LN_ALPHASIZE;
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
            delta_fix,
            thresh_lo_fix,
            thresh_lo_sure,
            thresh_hi_fix,
            thresh_hi_sure,
            lnfact_micro,
            delta_lnfact_micro,
            trim_base_f64,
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
}

impl SegScratch {
    pub fn new() -> Self {
        Self {
            encoded: Vec::with_capacity(2048),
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
    let mut out = Vec::new();
    mask_protein_into(seq, params, simd_level, scratch, &mut out);
    out
}

/// Same as `mask_protein`, appending into caller-owned `out` (reusable across sequences).
pub fn mask_protein_into(
    seq: &[u8],
    params: &SegParams,
    simd_level: SimdLevel,
    scratch: &mut SegScratch,
    out: &mut Vec<(u32, u32)>,
) {
    out.clear();
    let len = seq.len();
    let w = params.window;
    if len < w {
        return;
    }
    if scratch.encoded.len() < len {
        scratch.encoded.reserve(len - scratch.encoded.len());
    }
    unsafe { scratch.encoded.set_len(len); }
    let has_bogus = simd::encode_aa_has_bogus(seq, &mut scratch.encoded, simd_level);

    let aa = scratch.encoded.as_slice();
    if len < params.lnfact_fast.len() {
        segseq_single_pass(
            aa,
            0,
            len,
            0,
            has_bogus,
            params,
            params.lnfact_fast.as_slice(),
            out,
        );
    } else {
        params.ensure_lnfact(len);
        let lnfact_guard = params.lnfact_cache.read().unwrap();
        segseq_single_pass(
            aa,
            0,
            len,
            0,
            has_bogus,
            params,
            lnfact_guard.as_slice(),
            out,
        );
    }
}

#[inline(always)]
fn exact_entropy_clean(counts: &[u32; 21], w: usize, clog2c: &[f64]) -> f64 {
    let mut sum_cl = 0.0_f64;
    for &c in &counts[..ALPHASIZE] {
        sum_cl += clog2c[c as usize];
    }
    let h = (clog2c[w] - sum_cl) / (w as f64);
    if h < 0.0 { 0.0 } else { h }
}

#[inline(always)]
fn exact_entropy_general(counts: &[u32; 21], w: usize, clog2c: &[f64]) -> f64 {
    let bogus = counts[20];
    if bogus > MAX_BOGUS || w <= bogus as usize {
        return -1.0;
    }
    let valid = w - bogus as usize;
    let mut sum_cl = 0.0_f64;
    for &c in &counts[..ALPHASIZE] {
        sum_cl += clog2c[c as usize];
    }
    let h = (clog2c[valid] - sum_cl) / (valid as f64);
    if h < 0.0 { 0.0 } else { h }
}

/// Single-pass integer-filtered SEG scanner with zero `ent` buffer allocation and zero
/// floating-point work outside the microscopic fixed-point boundary band.
#[allow(clippy::too_many_arguments)]
fn segseq_single_pass(
    aa: &[u8],
    offset: usize,
    len: usize,
    start_i: usize,
    has_bogus: bool,
    params: &SegParams,
    lnfact: &[f64],
    out: &mut Vec<(u32, u32)>,
) {
    let w = params.window;
    if len < w {
        return;
    }
    let sub = &aa[offset..offset + len];
    let n_win = len - w + 1;
    if start_i >= n_win {
        return;
    }

    if !has_bogus {
        segseq_clean(aa, sub, offset, n_win, start_i, params, lnfact, out);
    } else {
        segseq_general(aa, sub, offset, n_win, start_i, params, lnfact, out);
    }
}

/// Fast path for standard-20-AA sequences (99.5%+ of proteins).
#[allow(clippy::too_many_arguments)]
fn segseq_clean(
    aa: &[u8],
    sub: &[u8],
    offset: usize,
    n_win: usize,
    start_i: usize,
    params: &SegParams,
    lnfact: &[f64],
    out: &mut Vec<(u32, u32)>,
) {
    let w = params.window;
    let downset = params.downset;
    let locut = params.locut;
    let hicut = params.hicut;
    let delta_fix = params.delta_fix.as_slice();
    let clog2c = params.clog2c.as_slice();
    let thresh_lo_w = params.thresh_lo_fix[w];
    let thresh_lo_sure_w = params.thresh_lo_sure[w];
    let thresh_hi_w = params.thresh_hi_fix[w];
    let thresh_hi_sure_w = params.thresh_hi_sure[w];

    let mut lowlim: usize = 0;
    let mut i: usize = start_i;
    let mut counts = [0u32; 21];
    let mut sum_fix: i64 = 0;
    let mut window_valid = false;

    while i < n_win {
        if !window_valid {
            counts = [0u32; 21];
            sum_fix = 0;
            for &a in &sub[i..i + w] {
                let idx = a as usize;
                let c = counts[idx];
                counts[idx] = c + 1;
                sum_fix += delta_fix[c as usize];
            }
        }

        // Scan forward until a true trigger window `trig` is found.
        let mut trig = n_win;
        if sum_fix >= thresh_lo_sure_w
            || (sum_fix >= thresh_lo_w && exact_entropy_clean(&counts, w, clog2c) <= locut)
        {
            trig = i;
        }
        if trig == n_win {
            let mut pos = i + 1;
            while pos < n_win {
                // SAFETY: `pos < n_win` => `pos - 1 < sub.len()` and `pos + w - 1 < sub.len()`.
                // `!has_bogus` => every byte in `sub` is in `0..20`.
                unsafe {
                    let out_a = *sub.get_unchecked(pos - 1) as usize;
                    let in_a = *sub.get_unchecked(pos + w - 1) as usize;
                    if out_a != in_a {
                        let co = *counts.get_unchecked(out_a) - 1;
                        *counts.get_unchecked_mut(out_a) = co;
                        let ci = *counts.get_unchecked(in_a);
                        *counts.get_unchecked_mut(in_a) = ci + 1;
                        sum_fix += *delta_fix.get_unchecked(ci as usize)
                            - *delta_fix.get_unchecked(co as usize);
                    }
                }
                if sum_fix >= thresh_lo_w {
                    if sum_fix >= thresh_lo_sure_w
                        || exact_entropy_clean(&counts, w, clog2c) <= locut
                    {
                        trig = pos;
                        break;
                    }
                }
                pos += 1;
            }
        }

        if trig >= n_win {
            break;
        }

        // Extend left from `trig` down to `lowlim` while entropy <= hicut.
        let mut loi = trig;
        if loi > lowlim {
            let mut l_counts = counts;
            let mut l_sum = sum_fix;
            while loi > lowlim {
                let prev = loi - 1;
                unsafe {
                    let out_a = *sub.get_unchecked(prev + w) as usize;
                    let in_a = *sub.get_unchecked(prev) as usize;
                    if out_a != in_a {
                        let co = *l_counts.get_unchecked(out_a) - 1;
                        *l_counts.get_unchecked_mut(out_a) = co;
                        let ci = *l_counts.get_unchecked(in_a);
                        *l_counts.get_unchecked_mut(in_a) = ci + 1;
                        l_sum += *delta_fix.get_unchecked(ci as usize)
                            - *delta_fix.get_unchecked(co as usize);
                    }
                }
                if l_sum < thresh_hi_w {
                    break;
                }
                if l_sum < thresh_hi_sure_w && exact_entropy_clean(&l_counts, w, clog2c) > hicut {
                    break;
                }
                loi = prev;
            }
        }

        // Extend right from `trig` up to `n_win - 1` while entropy <= hicut.
        let mut hii = trig;
        let mut advanced_to_next = false;
        while hii + 1 < n_win {
            let next = hii + 1;
            unsafe {
                let out_a = *sub.get_unchecked(next - 1) as usize;
                let in_a = *sub.get_unchecked(next + w - 1) as usize;
                if out_a != in_a {
                    let co = *counts.get_unchecked(out_a) - 1;
                    *counts.get_unchecked_mut(out_a) = co;
                    let ci = *counts.get_unchecked(in_a);
                    *counts.get_unchecked_mut(in_a) = ci + 1;
                    sum_fix += *delta_fix.get_unchecked(ci as usize)
                        - *delta_fix.get_unchecked(co as usize);
                }
            }
            if sum_fix < thresh_hi_w {
                advanced_to_next = true;
                break;
            }
            if sum_fix < thresh_hi_sure_w && exact_entropy_clean(&counts, w, clog2c) > hicut {
                advanced_to_next = true;
                break;
            }
            hii = next;
        }

        let raw_left = loi;
        let raw_right = hii + w - 1;
        let (trim_l, trim_r) = trim_segment(sub, raw_left, raw_right, false, params, lnfact);

        // Recurse on [lowlim .. trim_l) only if it can possibly contain a trigger (>= trig).
        if trim_l > raw_left && trim_l > lowlim + downset && trim_l >= trig + w {
            let rec_len = trim_l - lowlim;
            segseq_clean(
                aa,
                &aa[offset + lowlim..offset + trim_l],
                offset + lowlim,
                rec_len - w + 1,
                trig - lowlim,
                params,
                lnfact,
                out,
            );
        }

        out.push(((offset + trim_l) as u32, (offset + trim_r) as u32));

        let next_pos = hii.min(trim_r) + 1;
        lowlim = next_pos;
        i = next_pos;
        window_valid = advanced_to_next && next_pos == hii + 1;
    }
}

/// General path handling sequences containing bogus/ambiguous characters (code 20).
#[allow(clippy::too_many_arguments)]
fn segseq_general(
    aa: &[u8],
    sub: &[u8],
    offset: usize,
    n_win: usize,
    start_i: usize,
    params: &SegParams,
    lnfact: &[f64],
    out: &mut Vec<(u32, u32)>,
) {
    let w = params.window;
    let downset = params.downset;
    let locut = params.locut;
    let hicut = params.hicut;
    let delta_fix = params.delta_fix.as_slice();
    let clog2c = params.clog2c.as_slice();
    let thresh_lo_fix = params.thresh_lo_fix.as_slice();
    let thresh_lo_sure = params.thresh_lo_sure.as_slice();
    let thresh_hi_fix = params.thresh_hi_fix.as_slice();
    let thresh_hi_sure = params.thresh_hi_sure.as_slice();

    let mut lowlim: usize = 0;
    let mut i: usize = start_i;
    let mut counts = [0u32; 21];
    let mut sum_fix: i64 = 0;
    let mut window_valid = false;

    while i < n_win {
        if !window_valid {
            counts = [0u32; 21];
            sum_fix = 0;
            for &a in &sub[i..i + w] {
                let idx = a as usize;
                let c = counts[idx];
                counts[idx] = c + 1;
                if idx < ALPHASIZE {
                    sum_fix += delta_fix[c as usize];
                }
            }
        }

        let mut trig = n_win;
        {
            let bogus = counts[20];
            if bogus <= MAX_BOGUS && w > bogus as usize {
                let valid = w - bogus as usize;
                if sum_fix >= thresh_lo_sure[valid]
                    || (sum_fix >= thresh_lo_fix[valid]
                        && {
                            let h = exact_entropy_general(&counts, w, clog2c);
                            h >= 0.0 && h <= locut
                        })
                {
                    trig = i;
                }
            }
        }
        if trig == n_win {
            let mut pos = i + 1;
            while pos < n_win {
                let out_a = sub[pos - 1] as usize;
                let in_a = sub[pos + w - 1] as usize;
                if out_a != in_a {
                    let co = counts[out_a];
                    counts[out_a] = co - 1;
                    if out_a < ALPHASIZE {
                        sum_fix -= delta_fix[(co - 1) as usize];
                    }
                    let ci = counts[in_a];
                    counts[in_a] = ci + 1;
                    if in_a < ALPHASIZE {
                        sum_fix += delta_fix[ci as usize];
                    }
                }
                let bogus = counts[20];
                if bogus <= MAX_BOGUS && w > bogus as usize {
                    let valid = w - bogus as usize;
                    if sum_fix >= thresh_lo_fix[valid] {
                        if sum_fix >= thresh_lo_sure[valid] {
                            trig = pos;
                            break;
                        }
                        let h = exact_entropy_general(&counts, w, clog2c);
                        if h >= 0.0 && h <= locut {
                            trig = pos;
                            break;
                        }
                    }
                }
                pos += 1;
            }
        }

        if trig >= n_win {
            break;
        }

        let mut loi = trig;
        if loi > lowlim {
            let mut l_counts = counts;
            let mut l_sum = sum_fix;
            while loi > lowlim {
                let prev = loi - 1;
                let out_a = sub[prev + w] as usize;
                let in_a = sub[prev] as usize;
                if out_a != in_a {
                    let co = l_counts[out_a];
                    l_counts[out_a] = co - 1;
                    if out_a < ALPHASIZE {
                        l_sum -= delta_fix[(co - 1) as usize];
                    }
                    let ci = l_counts[in_a];
                    l_counts[in_a] = ci + 1;
                    if in_a < ALPHASIZE {
                        l_sum += delta_fix[ci as usize];
                    }
                }
                let bogus = l_counts[20];
                if bogus > MAX_BOGUS || w <= bogus as usize {
                    break;
                }
                let valid = w - bogus as usize;
                if l_sum < thresh_hi_fix[valid] {
                    break;
                }
                if l_sum < thresh_hi_sure[valid] {
                    let h = exact_entropy_general(&l_counts, w, clog2c);
                    if h < 0.0 || h > hicut {
                        break;
                    }
                }
                loi = prev;
            }
        }

        let mut hii = trig;
        let mut advanced_to_next = false;
        while hii + 1 < n_win {
            let next = hii + 1;
            let out_a = sub[next - 1] as usize;
            let in_a = sub[next + w - 1] as usize;
            if out_a != in_a {
                let co = counts[out_a];
                counts[out_a] = co - 1;
                if out_a < ALPHASIZE {
                    sum_fix -= delta_fix[(co - 1) as usize];
                }
                let ci = counts[in_a];
                counts[in_a] = ci + 1;
                if in_a < ALPHASIZE {
                    sum_fix += delta_fix[ci as usize];
                }
            }
            let bogus = counts[20];
            if bogus > MAX_BOGUS || w <= bogus as usize {
                advanced_to_next = true;
                break;
            }
            let valid = w - bogus as usize;
            if sum_fix < thresh_hi_fix[valid] {
                advanced_to_next = true;
                break;
            }
            if sum_fix < thresh_hi_sure[valid] {
                let h = exact_entropy_general(&counts, w, clog2c);
                if h < 0.0 || h > hicut {
                    advanced_to_next = true;
                    break;
                }
            }
            hii = next;
        }

        let raw_left = loi;
        let raw_right = hii + w - 1;
        let (trim_l, trim_r) = trim_segment(sub, raw_left, raw_right, true, params, lnfact);

        if trim_l > raw_left && trim_l > lowlim + downset && trim_l >= trig + w {
            let rec_len = trim_l - lowlim;
            segseq_general(
                aa,
                &aa[offset + lowlim..offset + trim_l],
                offset + lowlim,
                rec_len - w + 1,
                trig - lowlim,
                params,
                lnfact,
                out,
            );
        }

        out.push(((offset + trim_l) as u32, (offset + trim_r) as u32));

        let next_pos = hii.min(trim_r) + 1;
        lowlim = next_pos;
        i = next_pos;
        window_valid = advanced_to_next && next_pos == hii + 1;
    }
}

/// Compute exact Wootton & Federhen (1993) compositional log-probability `ln(P0)`
/// directly from residue counts `counts[0..20]` and subsegment length `sub_len`.
#[inline]
fn eval_lnp0_exact_u8(counts: &[u8; 21], sub_len: usize, lnfact: &[f64]) -> f64 {
    let mut sv = [0u8; ALPHASIZE];
    let mut k = 0usize;
    for &c in &counts[..ALPHASIZE] {
        if c > 0 {
            sv[k] = c;
            k += 1;
        }
    }
    for i in 1..k {
        let v = sv[i];
        let mut j = i;
        while j > 0 && sv[j - 1] < v {
            sv[j] = sv[j - 1];
            j -= 1;
        }
        sv[j] = v;
    }

    let mut lnperm = lnfact[sub_len];
    for &v in &sv[..k] {
        lnperm -= lnfact[v as usize];
    }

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

#[inline]
fn eval_lnp0_exact_u32(counts: &[u32; 21], sub_len: usize, lnfact: &[f64]) -> f64 {
    let mut sv = [0u32; ALPHASIZE];
    let mut k = 0usize;
    for &c in &counts[..ALPHASIZE] {
        if c > 0 {
            sv[k] = c;
            k += 1;
        }
    }
    for i in 1..k {
        let v = sv[i];
        let mut j = i;
        while j > 0 && sv[j - 1] < v {
            sv[j] = sv[j - 1];
            j -= 1;
        }
        sv[j] = v;
    }

    let mut lnperm = lnfact[sub_len];
    for &v in &sv[..k] {
        lnperm -= lnfact[v as usize];
    }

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

#[inline(always)]
fn trim_add_clean(
    a: usize,
    counts: &mut [u8; 21],
    mult: &mut [u8; 101],
    denom: &mut i32,
    delta: &[i32; 101],
) {
    unsafe {
        let old_c = *counts.get_unchecked(a) as usize;
        let new_c = old_c + 1;
        *counts.get_unchecked_mut(a) = new_c as u8;
        let mo = *mult.get_unchecked(old_c) as usize - 1;
        *mult.get_unchecked_mut(old_c) = mo as u8;
        let mn = *mult.get_unchecked(new_c) as usize;
        *mult.get_unchecked_mut(new_c) = (mn + 1) as u8;
        *denom += *delta.get_unchecked(old_c)
            - *delta.get_unchecked(mo)
            + *delta.get_unchecked(mn);
    }
}

#[inline(always)]
fn trim_rem_clean(
    a: usize,
    counts: &mut [u8; 21],
    mult: &mut [u8; 101],
    denom: &mut i32,
    delta: &[i32; 101],
) {
    unsafe {
        let old_c = *counts.get_unchecked(a) as usize;
        let new_c = old_c - 1;
        *counts.get_unchecked_mut(a) = new_c as u8;
        let mo = *mult.get_unchecked(old_c) as usize - 1;
        *mult.get_unchecked_mut(old_c) = mo as u8;
        let mn = *mult.get_unchecked(new_c) as usize;
        *mult.get_unchecked_mut(new_c) = (mn + 1) as u8;
        *denom += -*delta.get_unchecked(new_c)
            - *delta.get_unchecked(mo)
            + *delta.get_unchecked(mn);
    }
}

#[inline(always)]
fn trim_add_gen(
    a: usize,
    counts: &mut [u8; 21],
    mult: &mut [u8; 101],
    denom: &mut i32,
    delta: &[i32; 101],
) {
    let old_c = counts[a] as usize;
    counts[a] = (old_c + 1) as u8;
    if a < ALPHASIZE {
        let new_c = old_c + 1;
        let mo = mult[old_c] as usize - 1;
        mult[old_c] = mo as u8;
        let mn = mult[new_c] as usize;
        mult[new_c] = (mn + 1) as u8;
        *denom += delta[old_c] - delta[mo] + delta[mn];
    }
}

#[inline(always)]
fn trim_rem_gen(
    a: usize,
    counts: &mut [u8; 21],
    mult: &mut [u8; 101],
    denom: &mut i32,
    delta: &[i32; 101],
) {
    let old_c = counts[a] as usize;
    counts[a] = (old_c - 1) as u8;
    if a < ALPHASIZE {
        let new_c = old_c - 1;
        let mo = mult[old_c] as usize - 1;
        mult[old_c] = mo as u8;
        let mn = mult[new_c] as usize;
        mult[new_c] = (mn + 1) as u8;
        *denom += -delta[new_c] - delta[mo] + delta[mn];
    }
}

/// Trim `[raw_left ..= raw_right]` by minimizing Wootton & Federhen (1993) compositional
/// probability `ln(P0) = lnperm(sv, len) + lnass(sv) - len * ln(20)`.
///
/// For `seg_len <= 100` (99.9%+ of all segments):
///   - Single-pass zigzag sweep across lengths (zero re-initialization of `counts`/`mult`).
///   - Compact `u8` counts/multiplicities and unified `i32` micro-unit denominator.
///   - Global `min_prob` pruning bound skips `best_counts` copies and `eval_lnp0_exact` on
///     ~85% of subsegment lengths while preserving exact tie-breaking (leftmost `start` wins).
fn trim_segment(
    sub: &[u8],
    raw_left: usize,
    raw_right: usize,
    has_bogus: bool,
    params: &SegParams,
    lnfact: &[f64],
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
        let delta = &params.delta_lnfact_micro;
        let base_tbl = &params.trim_base_f64;

        let mut counts = [0u8; 21];
        let mut mult = [0u8; 101];
        mult[0] = ALPHASIZE as u8;
        let mut denom: i32 = params.lnfact_micro[ALPHASIZE];

        if !has_bogus {
            for &a in seg {
                trim_add_clean(a as usize, &mut counts, &mut mult, &mut denom, delta);
            }
        } else {
            for &a in seg {
                trim_add_gen(a as usize, &mut counts, &mut mult, &mut denom, delta);
            }
        }

        let mut best_l = 0usize;
        let mut best_r = seg_len - 1;
        let mut min_prob = eval_lnp0_exact_u8(&counts, seg_len, lnfact);

        // Current window is `[cur_start .. cur_start + cur_len)` with `cur_start == 0`.
        let mut at_left = true;

        for l in (min_len..seg_len).rev() {
            // Shrink window by 1 from the far end to start length `l` at either `start = 0`
            // (if `at_left`) or `start = seg_len - l` (if `!at_left`).
            let max_start = seg_len - l;
            if at_left {
                let drop_a = seg[l] as usize;
                if !has_bogus {
                    trim_rem_clean(drop_a, &mut counts, &mut mult, &mut denom, delta);
                } else {
                    trim_rem_gen(drop_a, &mut counts, &mut mult, &mut denom, delta);
                }
            } else {
                // Currently at `[max_start - 1 .. seg_len)` of length `l + 1`; drop left end.
                let drop_a = seg[max_start - 1] as usize;
                if !has_bogus {
                    trim_rem_clean(drop_a, &mut counts, &mut mult, &mut denom, delta);
                } else {
                    trim_rem_gen(drop_a, &mut counts, &mut mult, &mut denom, delta);
                }
            }

            // Pruning threshold: any window of length `l` beating `min_prob` MUST have
            // `denom >= req_denom` (exact up to <= 2 micro-units FP slack).
            let req_f = (base_tbl[l] - min_prob) * 1_000_000.0;
            let req_denom: i32 = if req_f > (i32::MAX as f64 - 16.0) {
                i32::MAX - 1
            } else if req_f < (i32::MIN as f64 + 16.0) {
                i32::MIN
            } else {
                (req_f.floor() as i32) - 2
            };

            let mut best_denom = req_denom;
            let mut found = false;
            let mut best_counts = [0u8; 21];
            let mut best_p_tie = f64::INFINITY;
            let mut best_start = 0usize;

            if at_left {
                // Sweep RIGHT: start = 0 ..= max_start (leftmost wins ties -> strict `>` unless tie-check)
                if denom >= best_denom {
                    best_denom = denom;
                    best_counts = counts;
                    best_start = 0;
                    found = true;
                }
                if !has_bogus {
                    for start in 1..=max_start {
                        let out_a = unsafe { *seg.get_unchecked(start - 1) as usize };
                        let in_a = unsafe { *seg.get_unchecked(start + l - 1) as usize };
                        if out_a != in_a {
                            trim_rem_clean(out_a, &mut counts, &mut mult, &mut denom, delta);
                            trim_add_clean(in_a, &mut counts, &mut mult, &mut denom, delta);
                        }
                        if denom >= best_denom {
                            if !found || denom > best_denom {
                                best_denom = denom;
                                best_counts = counts;
                                best_p_tie = f64::INFINITY;
                                best_start = start;
                                found = true;
                            } else if counts != best_counts {
                                if best_p_tie == f64::INFINITY {
                                    best_p_tie = eval_lnp0_exact_u8(&best_counts, l, lnfact);
                                }
                                let p_cur = eval_lnp0_exact_u8(&counts, l, lnfact);
                                if p_cur < best_p_tie {
                                    best_p_tie = p_cur;
                                    best_counts = counts;
                                    best_start = start;
                                }
                            }
                        }
                    }
                } else {
                    for start in 1..=max_start {
                        let out_a = seg[start - 1] as usize;
                        let in_a = seg[start + l - 1] as usize;
                        if out_a != in_a {
                            trim_rem_gen(out_a, &mut counts, &mut mult, &mut denom, delta);
                            trim_add_gen(in_a, &mut counts, &mut mult, &mut denom, delta);
                        }
                        if denom >= best_denom {
                            if !found || denom > best_denom {
                                best_denom = denom;
                                best_counts = counts;
                                best_p_tie = f64::INFINITY;
                                best_start = start;
                                found = true;
                            } else if counts != best_counts {
                                if best_p_tie == f64::INFINITY {
                                    best_p_tie = eval_lnp0_exact_u8(&best_counts, l, lnfact);
                                }
                                let p_cur = eval_lnp0_exact_u8(&counts, l, lnfact);
                                if p_cur < best_p_tie {
                                    best_p_tie = p_cur;
                                    best_counts = counts;
                                    best_start = start;
                                }
                            }
                        }
                    }
                }
                at_left = false;
            } else {
                // Sweep LEFT: start = max_start down to 0 (leftmost wins ties -> `<=` on exact tie!)
                if denom >= best_denom {
                    best_denom = denom;
                    best_counts = counts;
                    best_start = max_start;
                    found = true;
                }
                if !has_bogus {
                    for start in (0..max_start).rev() {
                        let out_a = unsafe { *seg.get_unchecked(start + l) as usize };
                        let in_a = unsafe { *seg.get_unchecked(start) as usize };
                        if out_a != in_a {
                            trim_rem_clean(out_a, &mut counts, &mut mult, &mut denom, delta);
                            trim_add_clean(in_a, &mut counts, &mut mult, &mut denom, delta);
                        }
                        if denom >= best_denom {
                            if !found || denom > best_denom {
                                best_denom = denom;
                                best_counts = counts;
                                best_p_tie = f64::INFINITY;
                                best_start = start;
                                found = true;
                            } else if counts == best_counts {
                                // Identical counts => identical exact lnP0 => smaller `start` wins!
                                best_start = start;
                            } else {
                                if best_p_tie == f64::INFINITY {
                                    best_p_tie = eval_lnp0_exact_u8(&best_counts, l, lnfact);
                                }
                                let p_cur = eval_lnp0_exact_u8(&counts, l, lnfact);
                                if p_cur <= best_p_tie {
                                    best_p_tie = p_cur;
                                    best_counts = counts;
                                    best_start = start;
                                }
                            }
                        }
                    }
                } else {
                    for start in (0..max_start).rev() {
                        let out_a = seg[start + l] as usize;
                        let in_a = seg[start] as usize;
                        if out_a != in_a {
                            trim_rem_gen(out_a, &mut counts, &mut mult, &mut denom, delta);
                            trim_add_gen(in_a, &mut counts, &mut mult, &mut denom, delta);
                        }
                        if denom >= best_denom {
                            if !found || denom > best_denom {
                                best_denom = denom;
                                best_counts = counts;
                                best_p_tie = f64::INFINITY;
                                best_start = start;
                                found = true;
                            } else if counts == best_counts {
                                best_start = start;
                            } else {
                                if best_p_tie == f64::INFINITY {
                                    best_p_tie = eval_lnp0_exact_u8(&best_counts, l, lnfact);
                                }
                                let p_cur = eval_lnp0_exact_u8(&counts, l, lnfact);
                                if p_cur <= best_p_tie {
                                    best_p_tie = p_cur;
                                    best_counts = counts;
                                    best_start = start;
                                }
                            }
                        }
                    }
                }
                at_left = true;
            }

            if found {
                let p = if best_p_tie != f64::INFINITY {
                    best_p_tie
                } else {
                    eval_lnp0_exact_u8(&best_counts, l, lnfact)
                };
                if p < min_prob {
                    min_prob = p;
                    best_l = best_start;
                    best_r = best_start + l - 1;
                }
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
        let mut best_p_len = eval_lnp0_exact_u32(&counts, l, lnfact);
        let mut best_start_len = 0usize;
        for start in 1..=(seg_len - l) {
            let out_a = seg[start - 1] as usize;
            let in_a = seg[start + l - 1] as usize;
            if out_a != in_a {
                counts[out_a] -= 1;
                counts[in_a] += 1;
            }
            let p = eval_lnp0_exact_u32(&counts, l, lnfact);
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
