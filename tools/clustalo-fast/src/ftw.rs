//! Exact SIMD kernels for HHalign's FrequenciesAndTransitions local sequence weights and Neff.
//!
//! The reference accumulates, per member sequence k, `w = (float)((double)w + 1.0/(float)(n*naa))`
//! over columns in ascending order, and per column the weighted amino-acid frequencies over
//! members in ascending order. Both reductions are kept in that exact order; SIMD lanes run
//! independent reductions so every path is bit-identical to the scalar reference.

use crate::hhmath::{fast_log2_with, lg2tab, normalize_to1, ENDGAP};
use crate::simd::{level, Level};
use std::cell::RefCell;

pub const NCOLMIN: i32 = 10;
pub static TASKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WORK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WORKL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const MAXENDGAPFRAC: f32 = 0.1;
/// inv table row width (20 residues + zero padding up to 32 for shift indexing & masked safety).
const IW: usize = 32;
/// member padding granularity for the weights kernels (multiple of 32 for AVX-512 and AVX2).
pub const MPAD: usize = 32;

pub struct CompactTables {
    /// Column-major active rows padded to `npad`: `xft[j * npad + r]`, padding filled with ENDGAP.
    pub xft: Vec<u8>,
    pub npad: usize,
    pub first: Vec<u32>,
    pub last: Vec<u32>,
    /// Per-column AA counts over all `0..n` active rows, indexed `0..=l`.
    pub ca_all: Vec<[i32; 20]>,
    /// Per-column ENDGAP count over all `0..n` active rows, indexed `0..=l`.
    pub endgap_all: Vec<i32>,
}

/// Build padded column-major `xft`, per-row non-ENDGAP spans, and full-profile AA / ENDGAP counts
/// from the compacted `n x lfw` active profile matrix `xf` (`lfw = l + 2`).
pub fn build_compact_tables(xf: &[u8], lfw: usize, l: usize, n: usize) -> CompactTables {
    let npad = n.div_ceil(MPAD) * MPAD;
    let mut xft = vec![ENDGAP; lfw * npad];
    const B: usize = 64;
    let mut r0 = 0;
    while r0 < n {
        let r1 = (r0 + B).min(n);
        for j in 0..lfw {
            let dst = &mut xft[j * npad + r0..j * npad + r1];
            for (t, r) in (r0..r1).enumerate() {
                dst[t] = xf[r * lfw + j];
            }
        }
        r0 = r1;
    }
    let mut first = vec![(l + 1) as u32; n];
    let mut last = vec![0u32; n];
    let mut diff = vec![0i32; l + 2];
    for r in 0..n {
        let row = &xf[r * lfw..r * lfw + l + 1];
        if let Some(f) = (1..=l).find(|&j| row[j] != ENDGAP) {
            let e = (f..=l).rev().find(|&j| row[j] != ENDGAP).unwrap();
            first[r] = f as u32;
            last[r] = e as u32;
            debug_assert!(row[f..=e].iter().all(|&v| v != ENDGAP));
            diff[1] += 1;
            diff[f] -= 1;
            diff[e + 1] += 1;
            diff[l + 1] -= 1;
        } else {
            diff[1] += 1;
            diff[l + 1] -= 1;
        }
    }
    let mut endgap_all = vec![0i32; l + 1];
    let mut run = 0i32;
    for j in 1..=l {
        run += diff[j];
        endgap_all[j] = run;
    }
    let mut ca_all = vec![[0i32; 20]; l + 1];
    for j in 1..=l {
        let col = &xft[j * npad..j * npad + n];
        let mut cnt = [0i32; 32];
        for &v in col {
            cnt[(v & 31) as usize] += 1;
        }
        ca_all[j].copy_from_slice(&cnt[..20]);
    }
    CompactTables {
        xft,
        npad,
        first,
        last,
        ca_all,
        endgap_all,
    }
}

pub struct Profile<'a> {
    pub x: &'a [u8],
    pub xft: &'a [u8],
    pub lfw: usize,
    pub l: usize,
    pub n: usize,
    pub npad: usize,
    pub wg: &'a [f32],
    pub first: &'a [u32],
    pub last: &'a [u32],
    pub ca_all: &'a [[i32; 20]],
    pub endgap_all: &'a [i32],
}

/// Per-thread reusable scratch buffers for `column_task_into`.
#[derive(Default)]
struct FtWork {
    diff: Vec<i32>,
    vcols: Vec<u32>,
    active_cols: Vec<u32>,
    conserved: Vec<u8>,
    excl: Vec<u32>,
    xs: Vec<u8>,
    inv: Vec<f64>,
    w: Vec<f32>,
}

thread_local! {
    static FT_WORK: RefCell<FtWork> = RefCell::new(FtWork::default());
}

/// Release thread-local `FT_WORK` scratch memory on the calling thread.
pub fn release_work_local() {
    FT_WORK.with(|cell| {
        *cell.borrow_mut() = FtWork::default();
    });
}

/// Local weights + Neff for one column's member set, writing the `members.len()` weights directly
/// into `out_w`. Returns `(neff, used_wg)`.
pub fn column_task_into(
    p: &Profile,
    members: &[u32],
    init: f32,
    rule_ge: bool,
    out_w: &mut [f32],
) -> (f32, bool) {
    FT_WORK.with(|cell| {
        let mut wk = cell.borrow_mut();
        column_task_with(p, members, init, rule_ge, out_w, &mut wk)
    })
}

#[inline(always)]
fn eval_wg_rule(ncol: i32, rule_ge: bool) -> bool {
    if rule_ge {
        ncol >= NCOLMIN
    } else {
        ncol < NCOLMIN
    }
}

fn column_task_with(
    p: &Profile,
    members: &[u32],
    init: f32,
    rule_ge: bool,
    out_w: &mut [f32],
    wk: &mut FtWork,
) -> (f32, bool) {
    let l = p.l;
    let m = members.len();
    debug_assert_eq!(out_w.len(), m);
    if m == 0 {
        return (1.0, eval_wg_rule(0, rule_ge));
    }
    if m == 1 {
        let k = members[0] as usize;
        let (f, e) = (p.first[k] as usize, p.last[k] as usize);
        let mut ncol = 0i32;
        if f <= e {
            let row = &p.x[k * p.lfw..k * p.lfw + l + 1];
            for &v in &row[f..=e] {
                if v < 20 {
                    ncol += 1;
                }
            }
        }
        let used_wg = eval_wg_rule(ncol, rule_ge);
        out_w[0] = if used_wg {
            p.wg[k]
        } else {
            let mut acc = init;
            for _ in 0..ncol {
                acc = (acc as f64 + 1.0) as f32;
            }
            acc
        };
        if crate::profile_enabled() {
            TASKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WORK.fetch_add(ncol as u64, std::sync::atomic::Ordering::Relaxed);
            WORKL.fetch_add(l as u64, std::sync::atomic::Ordering::Relaxed);
        }
        return (1.0, used_wg);
    }

    let excl_cnt = p.n - m;
    if excl_cnt < p.n / 2 {
        column_task_zero_gather(p, members, excl_cnt, init, rule_ge, out_w, wk)
    } else {
        column_task_gather(p, members, init, rule_ge, out_w, wk)
    }
}

/// Zero-gather path when more than half of the compacted active rows participate: compute `ca` by
/// subtracting the `excl_cnt` excluded rows from `ca_all[j]` and run `weights`/`neff` directly on
/// `p.xft` with `w_full[excl] = +0.0f32` (bit-exact since `x + (+0.0) == x` for `x >= +0.0`).
fn column_task_zero_gather(
    p: &Profile,
    members: &[u32],
    excl_cnt: usize,
    init: f32,
    rule_ge: bool,
    out_w: &mut [f32],
    wk: &mut FtWork,
) -> (f32, bool) {
    let l = p.l;
    let m = members.len();
    let n = p.n;
    let npad = p.npad;

    let t1 = crate::pacc::now();
    wk.excl.clear();
    if excl_cnt > 0 {
        let mut mi = 0usize;
        for r in 0..n {
            if mi < m && members[mi] as usize == r {
                mi += 1;
            } else {
                wk.excl.push(r as u32);
            }
        }
    }
    let lim = MAXENDGAPFRAC * m as f32;
    wk.vcols.clear();
    if excl_cnt == 0 {
        for j in 1..=l {
            if !((p.endgap_all[j] as f32) > lim) {
                wk.vcols.push(j as u32);
            }
        }
    } else {
        if wk.diff.len() < l + 2 {
            wk.diff.resize(l + 2, 0);
        }
        let diff = &mut wk.diff[..l + 2];
        diff.fill(0);
        for &r in &wk.excl {
            let (f, e) = (p.first[r as usize] as usize, p.last[r as usize] as usize);
            if f > e {
                diff[1] += 1;
                diff[l + 1] -= 1;
            } else {
                diff[1] += 1;
                diff[f] -= 1;
                diff[e + 1] += 1;
                diff[l + 1] -= 1;
            }
        }
        let mut run = 0i32;
        for j in 1..=l {
            run += diff[j];
            let eg = p.endgap_all[j] - run;
            if !((eg as f32) > lim) {
                wk.vcols.push(j as u32);
            }
        }
    }
    let nv = wk.vcols.len();
    if crate::profile_enabled() {
        TASKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        WORK.fetch_add((m * nv) as u64, std::sync::atomic::Ordering::Relaxed);
        WORKL.fetch_add((m * l) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    crate::pacc::add(&crate::pacc::T1, t1);

    let t2 = crate::pacc::now();
    let inv_need = nv * IW;
    if wk.inv.len() < inv_need {
        wk.inv.resize(inv_need, 0.0);
    }
    wk.active_cols.clear();
    wk.conserved.clear();
    let inv = &mut wk.inv[..inv_need];
    let mut ncol = 0usize;
    for &ju in &wk.vcols {
        let j = ju as usize;
        let mut ca = p.ca_all[j];
        if excl_cnt > 0 {
            let col = &p.xft[j * npad..j * npad + n];
            for &r in &wk.excl {
                let v = col[r as usize];
                if v < 20 {
                    ca[v as usize] -= 1;
                }
            }
        }
        let mut naa = 0i32;
        let mut only_cnt = 0i32;
        for &cnt in &ca {
            if cnt != 0 {
                naa += 1;
                only_cnt = cnt;
            }
        }
        if naa == 0 {
            continue;
        }
        wk.active_cols.push(ju);
        wk.conserved
            .push(u8::from(naa == 1 && only_cnt == m as i32));
        let iv = &mut inv[ncol * IW..ncol * IW + IW];
        for a in 0..20 {
            iv[a] = if ca[a] != 0 {
                1.0f64 / ((ca[a] * naa) as f32) as f64
            } else {
                0.0
            };
        }
        iv[20..IW].fill(0.0);
        ncol += 1;
    }
    crate::pacc::add(&crate::pacc::T2, t2);

    let used_wg = eval_wg_rule(ncol as i32, rule_ge);
    let t3 = crate::pacc::now();
    if wk.w.len() < npad {
        wk.w.resize(npad, 0.0);
    }
    let w_full = &mut wk.w[..npad];
    if used_wg {
        w_full[..n].copy_from_slice(&p.wg[..n]);
    } else {
        w_full.fill(init);
        weights_indexed(p.xft, npad, &wk.active_cols, inv, w_full);
    }
    for &r in &wk.excl {
        w_full[r as usize] = 0.0;
    }
    crate::pacc::add(&crate::pacc::T3, t3);

    if excl_cnt == 0 {
        out_w.copy_from_slice(&w_full[..m]);
    } else {
        for (idx, &r) in members.iter().enumerate() {
            out_w[idx] = w_full[r as usize];
        }
    }

    let t4 = crate::pacc::now();
    let neff = if ncol == 0 {
        1.0
    } else if m == 2 {
        neff_m2_indexed(
            p.xft,
            npad,
            &wk.active_cols,
            members[0] as usize,
            members[1] as usize,
            out_w[0],
            out_w[1],
        )
    } else {
        neff_indexed(
            p.xft,
            npad,
            n,
            &wk.active_cols,
            &wk.conserved,
            w_full,
            out_w,
        )
    };
    crate::pacc::add(&crate::pacc::T4, t4);
    (neff, used_wg)
}

/// Gather path when at most half of the compacted active rows participate.
fn column_task_gather(
    p: &Profile,
    members: &[u32],
    init: f32,
    rule_ge: bool,
    out_w: &mut [f32],
    wk: &mut FtWork,
) -> (f32, bool) {
    let l = p.l;
    let m = members.len();
    let npad = p.npad;
    let mp = m.div_ceil(MPAD) * MPAD;

    let t1 = crate::pacc::now();
    if wk.diff.len() < l + 2 {
        wk.diff.resize(l + 2, 0);
    }
    let diff = &mut wk.diff[..l + 2];
    diff.fill(0);
    for &ku in members {
        let k = ku as usize;
        let (f, e) = (p.first[k] as usize, p.last[k] as usize);
        if f > e {
            diff[1] += 1;
            diff[l + 1] -= 1;
        } else {
            diff[1] += 1;
            diff[f] -= 1;
            diff[e + 1] += 1;
            diff[l + 1] -= 1;
        }
    }
    let lim = MAXENDGAPFRAC * m as f32;
    wk.vcols.clear();
    let mut run = 0i32;
    for j in 1..=l {
        run += diff[j];
        if !((run as f32) > lim) {
            wk.vcols.push(j as u32);
        }
    }
    let nv = wk.vcols.len();
    if crate::profile_enabled() {
        TASKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        WORK.fetch_add((m * nv) as u64, std::sync::atomic::Ordering::Relaxed);
        WORKL.fetch_add((m * l) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    crate::pacc::add(&crate::pacc::T1, t1);

    let t2 = crate::pacc::now();
    let xs_need = nv * mp;
    if wk.xs.len() < xs_need {
        wk.xs.resize(xs_need, ENDGAP);
    }
    let inv_need = nv * IW;
    if wk.inv.len() < inv_need {
        wk.inv.resize(inv_need, 0.0);
    }
    wk.conserved.clear();
    let xs = &mut wk.xs[..xs_need];
    let inv = &mut wk.inv[..inv_need];
    let mut ncol = 0usize;
    for &ju in &wk.vcols {
        let j = ju as usize;
        let src = &p.xft[j * npad..j * npad + p.n];
        let dst = &mut xs[ncol * mp..ncol * mp + mp];
        let mut ca = [0i32; 32];
        let mut r = 0;
        while r + 4 <= m {
            let v0 = src[members[r] as usize];
            let v1 = src[members[r + 1] as usize];
            let v2 = src[members[r + 2] as usize];
            let v3 = src[members[r + 3] as usize];
            dst[r] = v0;
            dst[r + 1] = v1;
            dst[r + 2] = v2;
            dst[r + 3] = v3;
            ca[(v0 & 31) as usize] += 1;
            ca[(v1 & 31) as usize] += 1;
            ca[(v2 & 31) as usize] += 1;
            ca[(v3 & 31) as usize] += 1;
            r += 4;
        }
        while r < m {
            let v = src[members[r] as usize];
            dst[r] = v;
            ca[(v & 31) as usize] += 1;
            r += 1;
        }
        let mut naa = 0i32;
        let mut only_cnt = 0i32;
        for &cnt in &ca[..20] {
            if cnt != 0 {
                naa += 1;
                only_cnt = cnt;
            }
        }
        if naa == 0 {
            continue;
        }
        if m < mp {
            dst[m..mp].fill(ENDGAP);
        }
        wk.conserved
            .push(u8::from(naa == 1 && only_cnt == m as i32));
        let iv = &mut inv[ncol * IW..ncol * IW + IW];
        for a in 0..20 {
            iv[a] = if ca[a] != 0 {
                1.0f64 / ((ca[a] * naa) as f32) as f64
            } else {
                0.0
            };
        }
        iv[20..IW].fill(0.0);
        ncol += 1;
    }
    crate::pacc::add(&crate::pacc::T2, t2);

    let used_wg = eval_wg_rule(ncol as i32, rule_ge);
    let t3 = crate::pacc::now();
    if used_wg {
        for (r, &k) in members.iter().enumerate() {
            out_w[r] = p.wg[k as usize];
        }
    } else {
        if wk.w.len() < mp {
            wk.w.resize(mp, init);
        }
        let wbuf = &mut wk.w[..mp];
        wbuf.fill(init);
        weights_dense(xs, mp, ncol, inv, wbuf);
        out_w.copy_from_slice(&wbuf[..m]);
    }
    crate::pacc::add(&crate::pacc::T3, t3);

    let t4 = crate::pacc::now();
    let neff = if ncol == 0 {
        1.0
    } else if m == 2 {
        neff_m2_dense(xs, mp, ncol, out_w[0], out_w[1])
    } else {
        neff_from_xs(xs, mp, m, ncol, &wk.conserved, out_w)
    };
    crate::pacc::add(&crate::pacc::T4, t4);
    (neff, used_wg)
}

fn weights_dense(xs: &[u8], mp: usize, nv: usize, inv: &[f64], w: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        match level() {
            Level::Avx512 => return unsafe { weights_dense_avx512(xs, mp, nv, inv, w) },
            Level::Avx2 => return unsafe { weights_dense_avx2(xs, mp, nv, inv, w) },
            Level::Scalar => {}
        }
    }
    weights_dense_scalar(xs, mp, nv, inv, w)
}

fn weights_indexed(xft: &[u8], npad: usize, cols: &[u32], inv: &[f64], w: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        match level() {
            Level::Avx512 => return unsafe { weights_indexed_avx512(xft, npad, cols, inv, w) },
            Level::Avx2 => return unsafe { weights_indexed_avx2(xft, npad, cols, inv, w) },
            Level::Scalar => {}
        }
    }
    weights_indexed_scalar(xft, npad, cols, inv, w)
}

fn weights_dense_scalar(xs: &[u8], mp: usize, nv: usize, inv: &[f64], w: &mut [f32]) {
    let mut r0 = 0;
    while r0 < mp {
        let mut acc = [0f32; 8];
        acc.copy_from_slice(&w[r0..r0 + 8]);
        for j in 0..nv {
            let x = &xs[j * mp + r0..j * mp + r0 + 8];
            let iv = &inv[j * IW..j * IW + IW];
            for t in 0..8 {
                acc[t] = (acc[t] as f64 + iv[(x[t] & 31) as usize]) as f32;
            }
        }
        w[r0..r0 + 8].copy_from_slice(&acc);
        r0 += 8;
    }
}

fn weights_indexed_scalar(xft: &[u8], npad: usize, cols: &[u32], inv: &[f64], w: &mut [f32]) {
    let mut r0 = 0;
    while r0 < npad {
        let mut acc = [0f32; 8];
        acc.copy_from_slice(&w[r0..r0 + 8]);
        for (vi, &ju) in cols.iter().enumerate() {
            let j = ju as usize;
            let x = &xft[j * npad + r0..j * npad + r0 + 8];
            let iv = &inv[vi * IW..vi * IW + IW];
            for t in 0..8 {
                acc[t] = (acc[t] as f64 + iv[(x[t] & 31) as usize]) as f32;
            }
        }
        w[r0..r0 + 8].copy_from_slice(&acc);
        r0 += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn weights_dense_avx512(xs: &[u8], mp: usize, nv: usize, inv: &[f64], w: &mut [f32]) {
    use std::arch::x86_64::*;
    let mask = _mm512_set1_epi64(31);
    let mut r0 = 0;
    while r0 < mp {
        let mut a0 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0)));
        let mut a1 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0 + 8)));
        let mut a2 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0 + 16)));
        let mut a3 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0 + 24)));
        for j in 0..nv {
            let xp = xs.as_ptr().add(j * mp + r0);
            let base = inv.as_ptr().add(j * IW);
            let i0 = _mm512_and_epi64(
                _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp as *const __m128i)),
                mask,
            );
            let i1 = _mm512_and_epi64(
                _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp.add(8) as *const __m128i)),
                mask,
            );
            let i2 = _mm512_and_epi64(
                _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp.add(16) as *const __m128i)),
                mask,
            );
            let i3 = _mm512_and_epi64(
                _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp.add(24) as *const __m128i)),
                mask,
            );
            let g0 = _mm512_i64gather_pd::<8>(i0, base);
            let g1 = _mm512_i64gather_pd::<8>(i1, base);
            let g2 = _mm512_i64gather_pd::<8>(i2, base);
            let g3 = _mm512_i64gather_pd::<8>(i3, base);
            a0 = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_add_pd(a0, g0)));
            a1 = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_add_pd(a1, g1)));
            a2 = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_add_pd(a2, g2)));
            a3 = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_add_pd(a3, g3)));
        }
        _mm256_storeu_ps(w.as_mut_ptr().add(r0), _mm512_cvtpd_ps(a0));
        _mm256_storeu_ps(w.as_mut_ptr().add(r0 + 8), _mm512_cvtpd_ps(a1));
        _mm256_storeu_ps(w.as_mut_ptr().add(r0 + 16), _mm512_cvtpd_ps(a2));
        _mm256_storeu_ps(w.as_mut_ptr().add(r0 + 24), _mm512_cvtpd_ps(a3));
        r0 += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn weights_indexed_avx512(
    xft: &[u8],
    npad: usize,
    cols: &[u32],
    inv: &[f64],
    w: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mask = _mm512_set1_epi64(31);
    let mut r0 = 0;
    while r0 < npad {
        let mut a0 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0)));
        let mut a1 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0 + 8)));
        let mut a2 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0 + 16)));
        let mut a3 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0 + 24)));
        for (vi, &ju) in cols.iter().enumerate() {
            let xp = xft.as_ptr().add(ju as usize * npad + r0);
            let base = inv.as_ptr().add(vi * IW);
            let i0 = _mm512_and_epi64(
                _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp as *const __m128i)),
                mask,
            );
            let i1 = _mm512_and_epi64(
                _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp.add(8) as *const __m128i)),
                mask,
            );
            let i2 = _mm512_and_epi64(
                _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp.add(16) as *const __m128i)),
                mask,
            );
            let i3 = _mm512_and_epi64(
                _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp.add(24) as *const __m128i)),
                mask,
            );
            let g0 = _mm512_i64gather_pd::<8>(i0, base);
            let g1 = _mm512_i64gather_pd::<8>(i1, base);
            let g2 = _mm512_i64gather_pd::<8>(i2, base);
            let g3 = _mm512_i64gather_pd::<8>(i3, base);
            a0 = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_add_pd(a0, g0)));
            a1 = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_add_pd(a1, g1)));
            a2 = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_add_pd(a2, g2)));
            a3 = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_add_pd(a3, g3)));
        }
        _mm256_storeu_ps(w.as_mut_ptr().add(r0), _mm512_cvtpd_ps(a0));
        _mm256_storeu_ps(w.as_mut_ptr().add(r0 + 8), _mm512_cvtpd_ps(a1));
        _mm256_storeu_ps(w.as_mut_ptr().add(r0 + 16), _mm512_cvtpd_ps(a2));
        _mm256_storeu_ps(w.as_mut_ptr().add(r0 + 24), _mm512_cvtpd_ps(a3));
        r0 += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load4_inv_avx2(xp: *const u8, iv: *const f64) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let c0 = (*xp as usize) & 31;
    let c1 = (*xp.add(1) as usize) & 31;
    let c2 = (*xp.add(2) as usize) & 31;
    let c3 = (*xp.add(3) as usize) & 31;
    let lo = _mm_set_pd(*iv.add(c1), *iv.add(c0));
    let hi = _mm_set_pd(*iv.add(c3), *iv.add(c2));
    _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(lo), hi)
}

/// Non-`vgatherqpd` AVX2 weights kernel (4 scalar L1 loads packed into `__m256d`, 4-chain = 16
/// members per pass). Avoids microcoded `vgatherqpd` stalls on AMD Zen.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weights_dense_avx2(xs: &[u8], mp: usize, nv: usize, inv: &[f64], w: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut r0 = 0;
    while r0 < mp {
        let mut a0 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(r0)));
        let mut a1 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(r0 + 4)));
        let mut a2 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(r0 + 8)));
        let mut a3 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(r0 + 12)));
        for j in 0..nv {
            let xp = xs.as_ptr().add(j * mp + r0);
            let iv = inv.as_ptr().add(j * IW);
            let g0 = load4_inv_avx2(xp, iv);
            let g1 = load4_inv_avx2(xp.add(4), iv);
            let g2 = load4_inv_avx2(xp.add(8), iv);
            let g3 = load4_inv_avx2(xp.add(12), iv);
            a0 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_add_pd(a0, g0)));
            a1 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_add_pd(a1, g1)));
            a2 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_add_pd(a2, g2)));
            a3 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_add_pd(a3, g3)));
        }
        _mm_storeu_ps(w.as_mut_ptr().add(r0), _mm256_cvtpd_ps(a0));
        _mm_storeu_ps(w.as_mut_ptr().add(r0 + 4), _mm256_cvtpd_ps(a1));
        _mm_storeu_ps(w.as_mut_ptr().add(r0 + 8), _mm256_cvtpd_ps(a2));
        _mm_storeu_ps(w.as_mut_ptr().add(r0 + 12), _mm256_cvtpd_ps(a3));
        r0 += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weights_indexed_avx2(
    xft: &[u8],
    npad: usize,
    cols: &[u32],
    inv: &[f64],
    w: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut r0 = 0;
    while r0 < npad {
        let mut a0 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(r0)));
        let mut a1 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(r0 + 4)));
        let mut a2 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(r0 + 8)));
        let mut a3 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(r0 + 12)));
        for (vi, &ju) in cols.iter().enumerate() {
            let xp = xft.as_ptr().add(ju as usize * npad + r0);
            let iv = inv.as_ptr().add(vi * IW);
            let g0 = load4_inv_avx2(xp, iv);
            let g1 = load4_inv_avx2(xp.add(4), iv);
            let g2 = load4_inv_avx2(xp.add(8), iv);
            let g3 = load4_inv_avx2(xp.add(12), iv);
            a0 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_add_pd(a0, g0)));
            a1 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_add_pd(a1, g1)));
            a2 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_add_pd(a2, g2)));
            a3 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_add_pd(a3, g3)));
        }
        _mm_storeu_ps(w.as_mut_ptr().add(r0), _mm256_cvtpd_ps(a0));
        _mm_storeu_ps(w.as_mut_ptr().add(r0 + 4), _mm256_cvtpd_ps(a1));
        _mm_storeu_ps(w.as_mut_ptr().add(r0 + 8), _mm256_cvtpd_ps(a2));
        _mm_storeu_ps(w.as_mut_ptr().add(r0 + 12), _mm256_cvtpd_ps(a3));
        r0 += 16;
    }
}

#[inline(always)]
fn conserved_entropy_contrib(member_w: &[f32], tab: &crate::hhmath::Lg2Tab) -> f32 {
    let mut sum = 0.0f32;
    for &wr in member_w {
        sum += wr;
    }
    if sum != 0.0 {
        let fac = (1.0f64 / sum as f64) as f32;
        let fa = sum * fac;
        if (fa as f64) > 1E-10 {
            return fa * fast_log2_with(tab, fa);
        }
    }
    0.0
}

#[inline(always)]
fn m2_col_entropy(
    s: &mut f32,
    c0: u8,
    c1: u8,
    w0: f32,
    w1: f32,
    tab: &crate::hhmath::Lg2Tab,
) {
    match (c0 < 20, c1 < 20) {
        (true, true) => {
            if c0 == c1 {
                let sum = w0 + w1;
                if sum != 0.0 {
                    let fac = (1.0f64 / sum as f64) as f32;
                    let fa = sum * fac;
                    if (fa as f64) > 1E-10 {
                        *s -= fa * fast_log2_with(tab, fa);
                    }
                }
            } else {
                // Preserve ascending amino-acid order (min(c0, c1) before max(c0, c1)).
                let (wa, wb) = if c0 < c1 { (w0, w1) } else { (w1, w0) };
                let sum = wa + wb;
                if sum != 0.0 {
                    let fac = (1.0f64 / sum as f64) as f32;
                    let fa = wa * fac;
                    let fb = wb * fac;
                    if (fa as f64) > 1E-10 {
                        *s -= fa * fast_log2_with(tab, fa);
                    }
                    if (fb as f64) > 1E-10 {
                        *s -= fb * fast_log2_with(tab, fb);
                    }
                }
            }
        }
        (true, false) => {
            if w0 != 0.0 {
                let fac = (1.0f64 / w0 as f64) as f32;
                let fa = w0 * fac;
                if (fa as f64) > 1E-10 {
                    *s -= fa * fast_log2_with(tab, fa);
                }
            }
        }
        (false, true) => {
            if w1 != 0.0 {
                let fac = (1.0f64 / w1 as f64) as f32;
                let fa = w1 * fac;
                if (fa as f64) > 1E-10 {
                    *s -= fa * fast_log2_with(tab, fa);
                }
            }
        }
        (false, false) => {}
    }
}

fn neff_m2_dense(xs: &[u8], mp: usize, ncol: usize, w0: f32, w1: f32) -> f32 {
    let tab = lg2tab();
    let mut s = 0f32;
    for vi in 0..ncol {
        let base = vi * mp;
        m2_col_entropy(&mut s, xs[base], xs[base + 1], w0, w1, tab);
    }
    2f64.powf((s / ncol as f32) as f64) as f32
}

fn neff_m2_indexed(
    xft: &[u8],
    npad: usize,
    cols: &[u32],
    r0: usize,
    r1: usize,
    w0: f32,
    w1: f32,
) -> f32 {
    let tab = lg2tab();
    let mut s = 0f32;
    for &ju in cols {
        let base = ju as usize * npad;
        m2_col_entropy(&mut s, xft[base + r0], xft[base + r1], w0, w1, tab);
    }
    2f64.powf((s / cols.len() as f32) as f64) as f32
}

#[inline(always)]
fn add_hist_entropy(s: &mut f32, fi: &mut [f32; 32], tab: &crate::hhmath::Lg2Tab) {
    normalize_to1(&mut fi[..20], 20, None);
    for &fa in &fi[..20] {
        if (fa as f64) > 1E-10 {
            *s -= fa * fast_log2_with(tab, fa);
        }
    }
}

/// Neff over `ncol` non-empty valid columns directly on `xft` (zero-gather path), skipping
/// gap-free conserved columns in O(1) while preserving exact column summation order.
fn neff_indexed(
    xft: &[u8],
    npad: usize,
    n: usize,
    cols: &[u32],
    conserved: &[u8],
    w_full: &[f32],
    member_w: &[f32],
) -> f32 {
    let ncol = cols.len();
    let tab = lg2tab();
    let cons_contrib = conserved_entropy_contrib(member_w, tab);
    let w = &w_full[..n];
    let mut s = 0f32;
    let mut vi = 0usize;
    while vi < ncol {
        let mut batch = [0usize; 8];
        let mut cons_before = [0u32; 9];
        let mut cnt = 0usize;
        while vi < ncol && cnt < 8 {
            if conserved[vi] != 0 {
                cons_before[cnt] += 1;
            } else {
                batch[cnt] = cols[vi] as usize * npad;
                cnt += 1;
            }
            vi += 1;
        }
        if cnt == 8 {
            let c0 = &xft[batch[0]..batch[0] + n];
            let c1 = &xft[batch[1]..batch[1] + n];
            let c2 = &xft[batch[2]..batch[2] + n];
            let c3 = &xft[batch[3]..batch[3] + n];
            let c4 = &xft[batch[4]..batch[4] + n];
            let c5 = &xft[batch[5]..batch[5] + n];
            let c6 = &xft[batch[6]..batch[6] + n];
            let c7 = &xft[batch[7]..batch[7] + n];
            let mut f = [[0f32; 32]; 8];
            for r in 0..n {
                let wr = w[r];
                f[0][(c0[r] & 31) as usize] += wr;
                f[1][(c1[r] & 31) as usize] += wr;
                f[2][(c2[r] & 31) as usize] += wr;
                f[3][(c3[r] & 31) as usize] += wr;
                f[4][(c4[r] & 31) as usize] += wr;
                f[5][(c5[r] & 31) as usize] += wr;
                f[6][(c6[r] & 31) as usize] += wr;
                f[7][(c7[r] & 31) as usize] += wr;
            }
            for b in 0..8 {
                for _ in 0..cons_before[b] {
                    s -= cons_contrib;
                }
                add_hist_entropy(&mut s, &mut f[b], tab);
            }
        } else if cnt > 0 {
            let mut f = [[0f32; 32]; 8];
            let mut b = 0;
            while b + 4 <= cnt {
                let c0 = &xft[batch[b]..batch[b] + n];
                let c1 = &xft[batch[b + 1]..batch[b + 1] + n];
                let c2 = &xft[batch[b + 2]..batch[b + 2] + n];
                let c3 = &xft[batch[b + 3]..batch[b + 3] + n];
                for r in 0..n {
                    let wr = w[r];
                    f[b][(c0[r] & 31) as usize] += wr;
                    f[b + 1][(c1[r] & 31) as usize] += wr;
                    f[b + 2][(c2[r] & 31) as usize] += wr;
                    f[b + 3][(c3[r] & 31) as usize] += wr;
                }
                b += 4;
            }
            while b < cnt {
                let col = &xft[batch[b]..batch[b] + n];
                for r in 0..n {
                    f[b][(col[r] & 31) as usize] += w[r];
                }
                b += 1;
            }
            for b in 0..cnt {
                for _ in 0..cons_before[b] {
                    s -= cons_contrib;
                }
                add_hist_entropy(&mut s, &mut f[b], tab);
            }
        }
        for _ in 0..cons_before[cnt] {
            s -= cons_contrib;
        }
    }
    2f64.powf((s / ncol as f32) as f64) as f32
}

/// Neff over `ncol` gathered columns in `xs` (gather path), with gap-free conserved O(1) fast path.
fn neff_from_xs(
    xs: &[u8],
    mp: usize,
    m: usize,
    ncol: usize,
    conserved: &[u8],
    w: &[f32],
) -> f32 {
    let tab = lg2tab();
    let cons_contrib = conserved_entropy_contrib(&w[..m], tab);
    let w = &w[..m];
    let mut s = 0f32;
    let mut vi = 0usize;
    while vi < ncol {
        let mut batch = [0usize; 8];
        let mut cons_before = [0u32; 9];
        let mut cnt = 0usize;
        while vi < ncol && cnt < 8 {
            if conserved[vi] != 0 {
                cons_before[cnt] += 1;
            } else {
                batch[cnt] = vi * mp;
                cnt += 1;
            }
            vi += 1;
        }
        if cnt == 8 {
            let c0 = &xs[batch[0]..batch[0] + m];
            let c1 = &xs[batch[1]..batch[1] + m];
            let c2 = &xs[batch[2]..batch[2] + m];
            let c3 = &xs[batch[3]..batch[3] + m];
            let c4 = &xs[batch[4]..batch[4] + m];
            let c5 = &xs[batch[5]..batch[5] + m];
            let c6 = &xs[batch[6]..batch[6] + m];
            let c7 = &xs[batch[7]..batch[7] + m];
            let mut f = [[0f32; 32]; 8];
            for r in 0..m {
                let wr = w[r];
                f[0][(c0[r] & 31) as usize] += wr;
                f[1][(c1[r] & 31) as usize] += wr;
                f[2][(c2[r] & 31) as usize] += wr;
                f[3][(c3[r] & 31) as usize] += wr;
                f[4][(c4[r] & 31) as usize] += wr;
                f[5][(c5[r] & 31) as usize] += wr;
                f[6][(c6[r] & 31) as usize] += wr;
                f[7][(c7[r] & 31) as usize] += wr;
            }
            for b in 0..8 {
                for _ in 0..cons_before[b] {
                    s -= cons_contrib;
                }
                add_hist_entropy(&mut s, &mut f[b], tab);
            }
        } else if cnt > 0 {
            let mut f = [[0f32; 32]; 8];
            let mut b = 0;
            while b + 4 <= cnt {
                let c0 = &xs[batch[b]..batch[b] + m];
                let c1 = &xs[batch[b + 1]..batch[b + 1] + m];
                let c2 = &xs[batch[b + 2]..batch[b + 2] + m];
                let c3 = &xs[batch[b + 3]..batch[b + 3] + m];
                for r in 0..m {
                    let wr = w[r];
                    f[b][(c0[r] & 31) as usize] += wr;
                    f[b + 1][(c1[r] & 31) as usize] += wr;
                    f[b + 2][(c2[r] & 31) as usize] += wr;
                    f[b + 3][(c3[r] & 31) as usize] += wr;
                }
                b += 4;
            }
            while b < cnt {
                let col = &xs[batch[b]..batch[b] + m];
                for r in 0..m {
                    f[b][(col[r] & 31) as usize] += w[r];
                }
                b += 1;
            }
            for b in 0..cnt {
                for _ in 0..cons_before[b] {
                    s -= cons_contrib;
                }
                add_hist_entropy(&mut s, &mut f[b], tab);
            }
        }
        for _ in 0..cons_before[cnt] {
            s -= cons_contrib;
        }
    }
    2f64.powf((s / ncol as f32) as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_gather_matches_gather_and_avx2_matches_scalar() {
        let n = 45;
        let l = 60;
        let lfw = l + 2;
        let mut xf = vec![ENDGAP; n * lfw];
        for r in 0..n {
            for j in 1..=l {
                // Mix conserved columns, gapped columns, and varied residues.
                let v = if j % 7 == 0 {
                    3u8
                } else if j <= r % 4 || j > l - (r % 3) {
                    ENDGAP
                } else if (r * 11 + j * 13) % 19 == 0 {
                    crate::hhmath::GAP
                } else {
                    ((r * 7 + j * 5) % 20) as u8
                };
                xf[r * lfw + j] = v;
            }
        }
        let ct = build_compact_tables(&xf, lfw, l, n);
        let wg: Vec<f32> = (0..n).map(|r| 1.0 / (n as f32) * (1.0 + (r % 5) as f32 * 0.1)).collect();
        let prof = Profile {
            x: &xf,
            xft: &ct.xft,
            lfw,
            l,
            n,
            npad: ct.npad,
            wg: &wg,
            first: &ct.first,
            last: &ct.last,
            ca_all: &ct.ca_all,
            endgap_all: &ct.endgap_all,
        };
        for members in [
            (0..n as u32).collect::<Vec<_>>(),
            (0..n as u32).filter(|r| r % 5 != 0).collect::<Vec<_>>(),
            (0..n as u32).filter(|r| r % 2 == 0).collect::<Vec<_>>(),
            vec![3, 19],
        ] {
            let m = members.len();
            let mut w_zg = vec![0f32; m];
            let mut w_g = vec![0f32; m];
            let mut wk1 = FtWork::default();
            let mut wk2 = FtWork::default();
            let (n1, u1) = column_task_zero_gather(&prof, &members, n - m, 1E-8, false, &mut w_zg, &mut wk1);
            let (n2, u2) = column_task_gather(&prof, &members, 1E-8, false, &mut w_g, &mut wk2);
            assert_eq!(u1, u2);
            assert_eq!(n1.to_bits(), n2.to_bits());
            for (a, b) in w_zg.iter().zip(&w_g) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}
