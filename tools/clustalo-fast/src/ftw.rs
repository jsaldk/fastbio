//! Exact SIMD kernels for HHalign's FrequenciesAndTransitions local sequence weights and Neff.
//!
//! The reference accumulates, per member sequence k, `w = (float)((double)w + 1.0/(float)(n*naa))`
//! over columns in ascending order, and per column the weighted amino-acid frequencies over
//! members in ascending order. Both reductions are kept in that exact order; SIMD lanes run
//! *independent* reductions (members for the weights, columns for the frequencies), so every
//! path is bit-identical to the scalar reference.

use crate::hhmath::{fast_log2, normalize_to1, ENDGAP};
use crate::simd::{level, Level};
use std::cell::RefCell;

pub const NCOLMIN: i32 = 10;
pub static TASKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WORK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WORKL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const MAXENDGAPFRAC: f32 = 0.1;
/// inv table row width (20 residues + zero padding so non-residue codes add 0.0)
const IW: usize = 24;
/// member padding granularity for the weights kernel
const MPAD: usize = 32;

/// Column-major copy of the profile codes: xt[j * n + k] = X[k][j], j in 0..lw.
pub fn transpose(x: &[u8], lw: usize, n: usize) -> Vec<u8> {
    let mut xt = vec![0u8; lw * n];
    const B: usize = 64;
    let mut k0 = 0;
    while k0 < n {
        let k1 = (k0 + B).min(n);
        for j in 0..lw {
            let dst = &mut xt[j * n + k0..j * n + k1];
            for (t, k) in (k0..k1).enumerate() {
                dst[t] = x[k * lw + j];
            }
        }
        k0 = k1;
    }
    xt
}

pub struct TaskOut {
    /// final weights of the members (after the NCOLMIN rule), in member order
    pub w: Vec<f32>,
    pub neff: f32,
    /// true if the NCOLMIN rule replaced the local weights by the global weights wg
    pub used_wg: bool,
}

pub struct Profile<'a> {
    pub x: &'a [u8],
    pub xt: &'a [u8],
    pub lw: usize,
    pub l: usize,
    pub n: usize,
    pub wg: &'a [f32],
    /// first / last column (1-based) of row k that is not a terminal gap (ENDGAP); a row without
    /// residues has first = l + 1, last = 0
    pub first: &'a [u32],
    pub last: &'a [u32],
}

/// first/last non-ENDGAP column per row (columns 1..=l).
pub fn row_spans(x: &[u8], lw: usize, l: usize, n: usize) -> (Vec<u32>, Vec<u32>) {
    let mut first = vec![(l + 1) as u32; n];
    let mut last = vec![0u32; n];
    for k in 0..n {
        let row = &x[k * lw..k * lw + l + 1];
        if let Some(f) = (1..=l).find(|&j| row[j] != ENDGAP) {
            first[k] = f as u32;
            last[k] = (f..=l).rev().find(|&j| row[j] != ENDGAP).unwrap() as u32;
            debug_assert!(row[f..=last[k] as usize].iter().all(|&v| v != ENDGAP));
        }
    }
    (first, last)
}

/// Per-thread reusable scratch buffers for `column_task`.
#[derive(Default)]
struct FtWork {
    diff: Vec<i32>,
    vcols: Vec<u32>,
    xs: Vec<u8>,
    inv: Vec<f64>,
    w: Vec<f32>,
}

thread_local! {
    static FT_WORK: RefCell<FtWork> = RefCell::new(FtWork::default());
}

/// Local weights + Neff for one column's member set.
/// `wg_rule(ncol)` decides whether the global weights replace the local ones.
pub fn column_task(
    p: &Profile,
    members: &[usize],
    init: f32,
    wg_rule: impl Fn(i32) -> bool,
) -> TaskOut {
    FT_WORK.with(|cell| {
        let mut wk = cell.borrow_mut();
        column_task_with(p, members, init, wg_rule, &mut wk)
    })
}

fn column_task_with(
    p: &Profile,
    members: &[usize],
    init: f32,
    wg_rule: impl Fn(i32) -> bool,
    wk: &mut FtWork,
) -> TaskOut {
    let l = p.l;
    let m = members.len();
    if m == 1 {
        let k = members[0];
        let (f, e) = (p.first[k] as usize, p.last[k] as usize);
        let mut ncol = 0i32;
        if f <= e {
            let row = &p.x[k * p.lw..k * p.lw + l + 1];
            for &v in &row[f..=e] {
                if v < 20 {
                    ncol += 1;
                }
            }
        }
        let used_wg = wg_rule(ncol);
        let w0 = if used_wg {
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
        return TaskOut {
            w: vec![w0],
            neff: 1.0,
            used_wg,
        };
    }
    let mp = m.div_ceil(MPAD) * MPAD;
    let t1 = crate::pacc::now();
    // ENDGAP count per column from the member spans (difference array)
    if wk.diff.len() < l + 2 {
        wk.diff.resize(l + 2, 0);
    }
    let diff = &mut wk.diff[..l + 2];
    diff.fill(0);
    for &k in members {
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
    // Gathered codes of the members on valid columns (column-major only: xs[vi * mp + r]),
    // plus inv tables; columns with naa == 0 contribute nothing to weights or Neff.
    let xs_need = nv * mp;
    if wk.xs.len() < xs_need {
        wk.xs.resize(xs_need, ENDGAP);
    }
    let inv_need = nv * IW;
    if wk.inv.len() < inv_need {
        wk.inv.resize(inv_need, 0.0);
    }
    let xs = &mut wk.xs[..xs_need];
    let inv = &mut wk.inv[..inv_need];
    let mut ncol = 0usize;
    for &j in &wk.vcols {
        let j = j as usize;
        let src = &p.xt[j * p.n..j * p.n + p.n];
        let dst = &mut xs[ncol * mp..ncol * mp + mp];
        let mut ca = [0i32; 32];
        if m == p.n {
            dst[..m].copy_from_slice(src);
            for &v in src {
                ca[(v & 31) as usize] += 1;
            }
        } else {
            let mut r = 0;
            while r + 4 <= m {
                let v0 = src[members[r]];
                let v1 = src[members[r + 1]];
                let v2 = src[members[r + 2]];
                let v3 = src[members[r + 3]];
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
                let v = src[members[r]];
                dst[r] = v;
                ca[(v & 31) as usize] += 1;
                r += 1;
            }
        }
        let mut naa = 0;
        for &cnt in &ca[..20] {
            if cnt != 0 {
                naa += 1;
            }
        }
        if naa == 0 {
            continue;
        }
        if m < mp {
            dst[m..mp].fill(ENDGAP);
        }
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
    let t3 = crate::pacc::now();
    if wk.w.len() < mp {
        wk.w.resize(mp, init);
    }
    let wbuf = &mut wk.w[..mp];
    wbuf.fill(init);
    weights(xs, mp, ncol, inv, wbuf);
    crate::pacc::add(&crate::pacc::T3, t3);
    let w_slice = &mut wbuf[..m];
    let used_wg = wg_rule(ncol as i32);
    if used_wg {
        for (r, &k) in members.iter().enumerate() {
            w_slice[r] = p.wg[k];
        }
    }
    let t4 = crate::pacc::now();
    let neff = neff_from_xs(xs, mp, m, ncol, w_slice);
    crate::pacc::add(&crate::pacc::T4, t4);
    TaskOut {
        w: w_slice.to_vec(),
        neff,
        used_wg,
    }
}

fn weights(xs: &[u8], mp: usize, nv: usize, inv: &[f64], w: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        match level() {
            Level::Avx512 => return unsafe { weights_avx512(xs, mp, nv, inv, w) },
            Level::Avx2 => return unsafe { weights_avx2(xs, mp, nv, inv, w) },
            Level::Scalar => {}
        }
    }
    weights_scalar(xs, mp, nv, inv, w)
}

fn weights_scalar(xs: &[u8], mp: usize, nv: usize, inv: &[f64], w: &mut [f32]) {
    let mut r0 = 0;
    while r0 < mp {
        let mut acc = [0f32; 8];
        acc.copy_from_slice(&w[r0..r0 + 8]);
        for j in 0..nv {
            let x = &xs[j * mp + r0..j * mp + r0 + 8];
            let iv = &inv[j * IW..j * IW + IW];
            for t in 0..8 {
                acc[t] = (acc[t] as f64 + iv[x[t] as usize]) as f32;
            }
        }
        w[r0..r0 + 8].copy_from_slice(&acc);
        r0 += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn weights_avx512(xs: &[u8], mp: usize, nv: usize, inv: &[f64], w: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut r0 = 0;
    while r0 < mp {
        // 32 members = 4 independent chains of 8 lanes
        let mut a0 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0)));
        let mut a1 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0 + 8)));
        let mut a2 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0 + 16)));
        let mut a3 = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(r0 + 24)));
        for j in 0..nv {
            let xp = xs.as_ptr().add(j * mp + r0);
            let base = inv.as_ptr().add(j * IW) as *const f64;
            let i0 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp as *const __m128i));
            let i1 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp.add(8) as *const __m128i));
            let i2 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp.add(16) as *const __m128i));
            let i3 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(xp.add(24) as *const __m128i));
            let g0 = _mm512_i64gather_pd::<8>(i0, base as *const f64);
            let g1 = _mm512_i64gather_pd::<8>(i1, base as *const f64);
            let g2 = _mm512_i64gather_pd::<8>(i2, base as *const f64);
            let g3 = _mm512_i64gather_pd::<8>(i3, base as *const f64);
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
unsafe fn weights_avx2(xs: &[u8], mp: usize, nv: usize, inv: &[f64], w: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut r0 = 0;
    while r0 < mp {
        let mut a = [_mm256_setzero_pd(); 8];
        for (t, v) in a.iter_mut().enumerate() {
            *v = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(r0 + 4 * t)));
        }
        for j in 0..nv {
            let xp = xs.as_ptr().add(j * mp + r0);
            let base = inv.as_ptr().add(j * IW);
            for (t, v) in a.iter_mut().enumerate() {
                let idx = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(
                    (xp.add(4 * t) as *const i32).read_unaligned(),
                ));
                let g = _mm256_i64gather_pd::<8>(base, idx);
                *v = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_add_pd(*v, g)));
            }
        }
        for (t, v) in a.iter().enumerate() {
            _mm_storeu_ps(w.as_mut_ptr().add(r0 + 4 * t), _mm256_cvtpd_ps(*v));
        }
        r0 += 32;
    }
}

/// Neff = 2^(-sum_j sum_a f_ja log2 f_ja / ncol) over the non-empty valid columns, with f_j the
/// normalised weighted residue counts of the members accumulated in ascending member order directly
/// from column-major `xs`. Processes up to 8 columns simultaneously for ILP while keeping each
/// column's summation order strictly ascending in `r`.
fn neff_from_xs(xs: &[u8], mp: usize, m: usize, ncol: usize, w: &[f32]) -> f32 {
    if ncol == 0 {
        return 1.0;
    }
    let w = &w[..m];
    let mut s = 0f32;
    let mut vi = 0usize;
    while vi + 8 <= ncol {
        let c0 = &xs[vi * mp..vi * mp + m];
        let c1 = &xs[(vi + 1) * mp..(vi + 1) * mp + m];
        let c2 = &xs[(vi + 2) * mp..(vi + 2) * mp + m];
        let c3 = &xs[(vi + 3) * mp..(vi + 3) * mp + m];
        let c4 = &xs[(vi + 4) * mp..(vi + 4) * mp + m];
        let c5 = &xs[(vi + 5) * mp..(vi + 5) * mp + m];
        let c6 = &xs[(vi + 6) * mp..(vi + 6) * mp + m];
        let c7 = &xs[(vi + 7) * mp..(vi + 7) * mp + m];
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
        for fi in &mut f {
            normalize_to1(&mut fi[..20], 20, None);
            for &fa in &fi[..20] {
                if (fa as f64) > 1E-10 {
                    s -= fa * fast_log2(fa);
                }
            }
        }
        vi += 8;
    }
    while vi + 4 <= ncol {
        let c0 = &xs[vi * mp..vi * mp + m];
        let c1 = &xs[(vi + 1) * mp..(vi + 1) * mp + m];
        let c2 = &xs[(vi + 2) * mp..(vi + 2) * mp + m];
        let c3 = &xs[(vi + 3) * mp..(vi + 3) * mp + m];
        let mut f = [[0f32; 32]; 4];
        for r in 0..m {
            let wr = w[r];
            f[0][(c0[r] & 31) as usize] += wr;
            f[1][(c1[r] & 31) as usize] += wr;
            f[2][(c2[r] & 31) as usize] += wr;
            f[3][(c3[r] & 31) as usize] += wr;
        }
        for fi in &mut f {
            normalize_to1(&mut fi[..20], 20, None);
            for &fa in &fi[..20] {
                if (fa as f64) > 1E-10 {
                    s -= fa * fast_log2(fa);
                }
            }
        }
        vi += 4;
    }
    while vi < ncol {
        let col = &xs[vi * mp..vi * mp + m];
        let mut f = [0f32; 32];
        for r in 0..m {
            f[(col[r] & 31) as usize] += w[r];
        }
        normalize_to1(&mut f[..20], 20, None);
        for &fa in &f[..20] {
            if (fa as f64) > 1E-10 {
                s -= fa * fast_log2(fa);
            }
        }
        vi += 1;
    }
    2f64.powf((s / ncol as f32) as f64) as f32
}
