//! Exact SIMD kernels for HHalign's FrequenciesAndTransitions local sequence weights and Neff.
//!
//! The reference accumulates, per member sequence k, `w = (float)((double)w + 1.0/(float)(n*naa))`
//! over columns in ascending order, and per column the weighted amino-acid frequencies over
//! members in ascending order. Both reductions are kept in that exact order; SIMD lanes run
//! *independent* reductions (members for the weights, columns for the frequencies), so every
//! path is bit-identical to the scalar reference.

use crate::hhmath::{fast_log2, normalize_to1, ANY, ENDGAP};
use crate::simd::{level, Level};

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

/// Local weights + Neff for one column's member set.
/// `wg_rule(ncol)` decides whether the global weights replace the local ones.
pub fn column_task(
    p: &Profile,
    members: &[usize],
    init: f32,
    wg_rule: impl Fn(i32) -> bool,
) -> TaskOut {
    let l = p.l;
    let m = members.len();
    let mp = m.div_ceil(MPAD) * MPAD;
    let t1 = std::time::Instant::now();
    // ENDGAP count per column from the member spans (difference array)
    let mut diff = vec![0i32; l + 2];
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
    let mut valid = vec![false; l + 1];
    let mut vcols: Vec<u32> = Vec::new();
    let mut run = 0i32;
    for j in 1..=l {
        run += diff[j];
        if !((run as f32) > lim) {
            valid[j] = true;
            vcols.push(j as u32);
        }
    }
    let nv = vcols.len();
    TASKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    WORK.fetch_add((m * nv) as u64, std::sync::atomic::Ordering::Relaxed);
    WORKL.fetch_add((m * l) as u64, std::sync::atomic::Ordering::Relaxed);
    crate::pacc::add(&crate::pacc::T1, t1);
    let t2 = std::time::Instant::now();
    // gathered codes of the members on valid columns: xs (column-major, for the per-member
    // weight chains) and xr (member-major, for the per-column frequency sums), plus counts
    let nvp = nv.div_ceil(16) * 16;
    let mut xs = vec![ENDGAP; nv * mp];
    let mut xr = vec![ENDGAP; m * nvp];
    let mut inv = vec![0f64; nv * IW];
    let mut ncol = 0;
    for (vi, &j) in vcols.iter().enumerate() {
        let j = j as usize;
        let src = &p.xt[j * p.n..j * p.n + p.n];
        let dst = &mut xs[vi * mp..vi * mp + m];
        let mut c = [[0i32; 24]; 4];
        let mut r = 0;
        while r + 4 <= m {
            for t in 0..4 {
                let v = src[members[r + t]];
                dst[r + t] = v;
                xr[(r + t) * nvp + vi] = v;
                c[t][v as usize] += 1;
            }
            r += 4;
        }
        while r < m {
            let v = src[members[r]];
            dst[r] = v;
            xr[r * nvp + vi] = v;
            c[0][v as usize] += 1;
            r += 1;
        }
        let mut naa = 0;
        let mut ca = [0i32; 20];
        for a in 0..20 {
            ca[a] = c[0][a] + c[1][a] + c[2][a] + c[3][a];
            if ca[a] != 0 {
                naa += 1;
            }
        }
        if naa == 0 {
            continue;
        }
        ncol += 1;
        for a in 0..20 {
            if ca[a] != 0 {
                inv[vi * IW + a] = 1.0f64 / ((ca[a] * naa) as f32) as f64;
            }
        }
    }
    crate::pacc::add(&crate::pacc::T2, t2);
    let t3 = std::time::Instant::now();
    let mut w = vec![init; mp];
    weights(&xs, mp, nv, &inv, &mut w);
    crate::pacc::add(&crate::pacc::T3, t3);
    w.truncate(m);
    let used_wg = wg_rule(ncol);
    if used_wg {
        for (r, &k) in members.iter().enumerate() {
            w[r] = p.wg[k];
        }
    }
    let t4 = std::time::Instant::now();
    let neff = neff(&xr, nvp, nv, &w, ncol);
    crate::pacc::add(&crate::pacc::T4, t4);
    let _ = &valid;
    TaskOut { w, neff, used_wg }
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

/// Neff = 2^(-sum_j sum_a f_ja log2 f_ja / ncol) over the valid columns, with f_j the normalised
/// weighted residue counts of the members (accumulated in member order).
/// xr[r * nvp + vi] holds the code of member r at valid column vi.
fn neff(xr: &[u8], nvp: usize, nv: usize, w: &[f32], ncol: i32) -> f32 {
    let mut fj = vec![0f32; nvp * 20];
    accumulate(xr, nvp, nv, w, &mut fj);
    let mut s = 0f32;
    for vi in 0..nv {
        let f = &mut fj[vi * 20..vi * 20 + 20];
        normalize_to1(f, 20, None);
        for a in 0..20 {
            if (f[a] as f64) > 1E-10 {
                s -= f[a] * fast_log2(f[a]);
            }
        }
    }
    if ncol > 0 {
        2f64.powf((s / ncol as f32) as f64) as f32
    } else {
        1.0
    }
}

/// fj[vi*20 + a] = sum over members r (in order) of w[r] where xr[r][vi] == a.
fn accumulate(xr: &[u8], nvp: usize, nv: usize, w: &[f32], fj: &mut [f32]) {
    let m = w.len();
    let mut v0 = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        match level() {
            Level::Avx512 => unsafe {
                while v0 < nv {
                    acc_block_avx512(xr, nvp, m, w, v0, fj);
                    v0 += 16;
                }
            },
            Level::Avx2 => unsafe {
                while v0 < nv {
                    acc_block_avx2(xr, nvp, m, w, v0, fj);
                    v0 += 8;
                }
            },
            Level::Scalar => {}
        }
    }
    // scalar: 4 interleaved columns for ILP (xr is padded to a multiple of 16 columns)
    while v0 < nv {
        let mut f = [[0f32; 20]; 4];
        for r in 0..m {
            let row = &xr[r * nvp + v0..r * nvp + v0 + 4];
            let wr = w[r];
            for t in 0..4 {
                let v = row[t];
                if v < ANY {
                    f[t][v as usize] += wr;
                }
            }
        }
        for t in 0..4 {
            fj[(v0 + t) * 20..(v0 + t) * 20 + 20].copy_from_slice(&f[t]);
        }
        v0 += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn acc_block_avx512(xr: &[u8], nvp: usize, m: usize, w: &[f32], v0: usize, fj: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut tmp = [[0f32; 16]; 20];
    // two passes of 10 residue codes keep accumulators + codes in registers
    for half in 0..2 {
        let mut acc = [_mm512_setzero_ps(); 10];
        let codes: [__m512i; 10] =
            std::array::from_fn(|a| _mm512_set1_epi32((half * 10 + a) as i32));
        for r in 0..m {
            let v = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                xr.as_ptr().add(r * nvp + v0) as *const __m128i
            ));
            let wv = _mm512_set1_ps(*w.get_unchecked(r));
            for a in 0..10 {
                let mk = _mm512_cmpeq_epi32_mask(v, codes[a]);
                acc[a] = _mm512_mask_add_ps(acc[a], mk, acc[a], wv);
            }
        }
        for a in 0..10 {
            _mm512_storeu_ps(tmp[half * 10 + a].as_mut_ptr(), acc[a]);
        }
    }
    for t in 0..16 {
        let f = &mut fj[(v0 + t) * 20..(v0 + t) * 20 + 20];
        for a in 0..20 {
            f[a] = tmp[a][t];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn acc_block_avx2(xr: &[u8], nvp: usize, m: usize, w: &[f32], v0: usize, fj: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut tmp = [[0f32; 8]; 20];
    for q in 0..4 {
        let mut acc = [_mm256_setzero_ps(); 5];
        let codes: [__m256i; 5] = std::array::from_fn(|a| _mm256_set1_epi32((q * 5 + a) as i32));
        for r in 0..m {
            let v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                xr.as_ptr().add(r * nvp + v0) as *const __m128i
            ));
            let wv = _mm256_set1_ps(*w.get_unchecked(r));
            for a in 0..5 {
                let mk = _mm256_castsi256_ps(_mm256_cmpeq_epi32(v, codes[a]));
                // masked-out lanes add +0.0, which leaves a non-negative accumulator unchanged
                acc[a] = _mm256_add_ps(acc[a], _mm256_and_ps(mk, wv));
            }
        }
        for a in 0..5 {
            _mm256_storeu_ps(tmp[q * 5 + a].as_mut_ptr(), acc[a]);
        }
    }
    for t in 0..8 {
        let f = &mut fj[(v0 + t) * 20..(v0 + t) * 20 + 20];
        for a in 0..20 {
            f[a] = tmp[a][t];
        }
    }
}
