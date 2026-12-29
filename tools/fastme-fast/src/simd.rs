//! Runtime-dispatched AVX-512 / AVX2 / scalar SIMD kernels for `fastme-fast`.
//!
//! All vector loads/stores strictly use unaligned intrinsics (`_mm256_loadu_pd`,
//! `_mm512_loadu_pd`, `_mm256_storeu_pd`, `_mm512_storeu_pd`).

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    Scalar,
    Avx2Fma,
    Avx512F,
}

/// Detect and cache the best available x86_64 SIMD level once per process.
#[inline]
pub fn detect_simd() -> SimdLevel {
    static LEVEL: OnceLock<SimdLevel> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") {
                return SimdLevel::Avx512F;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return SimdLevel::Avx2Fma;
            }
        }
        SimdLevel::Scalar
    })
}

/// Find minimum of `row[j] - r_scaled[j]` over `j in start_j..end_j` using a pre-detected
/// `SimdLevel`. Strict `<` keeps the smallest `j` on exact ties (deterministic).
#[inline]
pub fn nj_row_min_f64_with_level(
    level: SimdLevel,
    row: &[f64],
    r_scaled: &[f64],
    start_j: usize,
    end_j: usize,
) -> (f64, usize) {
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512F => {
            // SAFETY: avx512f checked once by detect_simd().
            return unsafe { nj_row_min_avx512(row, r_scaled, start_j, end_j) };
        }
        SimdLevel::Avx2Fma => {
            // SAFETY: avx2 checked once by detect_simd().
            return unsafe { nj_row_min_avx2(row, r_scaled, start_j, end_j) };
        }
        SimdLevel::Scalar => {}
    }
    let _ = level;
    nj_row_min_scalar(row, r_scaled, start_j, end_j)
}

#[inline]
pub fn nj_row_min_scalar(
    row: &[f64],
    r_scaled: &[f64],
    start_j: usize,
    end_j: usize,
) -> (f64, usize) {
    let mut best_val = f64::INFINITY;
    let mut best_j = start_j;
    for j in start_j..end_j {
        let v = row[j] - r_scaled[j];
        if v < best_val {
            best_val = v;
            best_j = j;
        }
    }
    (best_val, best_j)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn nj_row_min_avx2(
    row: &[f64],
    r_scaled: &[f64],
    start_j: usize,
    end_j: usize,
) -> (f64, usize) {
    use std::arch::x86_64::*;

    let mut best_val = f64::INFINITY;
    let mut best_j = start_j;
    let mut j = start_j;
    let rp = row.as_ptr();
    let sp = r_scaled.as_ptr();
    let mut vmin = _mm256_set1_pd(f64::INFINITY);

    while j + 8 <= end_j {
        let vd0 = _mm256_sub_pd(_mm256_loadu_pd(rp.add(j)), _mm256_loadu_pd(sp.add(j)));
        let vd1 = _mm256_sub_pd(
            _mm256_loadu_pd(rp.add(j + 4)),
            _mm256_loadu_pd(sp.add(j + 4)),
        );
        let m0 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(vd0, vmin));
        let m1 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(vd1, vmin));
        if (m0 | m1) != 0 {
            if m0 != 0 {
                let mut tmp = [0.0f64; 4];
                _mm256_storeu_pd(tmp.as_mut_ptr(), vd0);
                for (lane, &val) in tmp.iter().enumerate() {
                    if val < best_val {
                        best_val = val;
                        best_j = j + lane;
                    }
                }
            }
            if m1 != 0 {
                let mut tmp = [0.0f64; 4];
                _mm256_storeu_pd(tmp.as_mut_ptr(), vd1);
                for (lane, &val) in tmp.iter().enumerate() {
                    if val < best_val {
                        best_val = val;
                        best_j = j + 4 + lane;
                    }
                }
            }
            vmin = _mm256_set1_pd(best_val);
        }
        j += 8;
    }
    while j + 4 <= end_j {
        let vd = _mm256_sub_pd(_mm256_loadu_pd(rp.add(j)), _mm256_loadu_pd(sp.add(j)));
        let mask = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(vd, vmin));
        if mask != 0 {
            let mut tmp = [0.0f64; 4];
            _mm256_storeu_pd(tmp.as_mut_ptr(), vd);
            for (lane, &val) in tmp.iter().enumerate() {
                if val < best_val {
                    best_val = val;
                    best_j = j + lane;
                }
            }
            vmin = _mm256_set1_pd(best_val);
        }
        j += 4;
    }
    while j < end_j {
        let v = *rp.add(j) - *sp.add(j);
        if v < best_val {
            best_val = v;
            best_j = j;
        }
        j += 1;
    }
    (best_val, best_j)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn nj_row_min_avx512(
    row: &[f64],
    r_scaled: &[f64],
    start_j: usize,
    end_j: usize,
) -> (f64, usize) {
    use std::arch::x86_64::*;

    let mut best_val = f64::INFINITY;
    let mut best_j = start_j;
    let mut j = start_j;
    let rp = row.as_ptr();
    let sp = r_scaled.as_ptr();
    let mut vmin = _mm512_set1_pd(f64::INFINITY);

    while j + 16 <= end_j {
        let vd0 = _mm512_sub_pd(_mm512_loadu_pd(rp.add(j)), _mm512_loadu_pd(sp.add(j)));
        let vd1 = _mm512_sub_pd(
            _mm512_loadu_pd(rp.add(j + 8)),
            _mm512_loadu_pd(sp.add(j + 8)),
        );
        let m0 = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(vd0, vmin);
        let m1 = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(vd1, vmin);
        if (m0 | m1) != 0 {
            if m0 != 0 {
                let mut tmp = [0.0f64; 8];
                _mm512_storeu_pd(tmp.as_mut_ptr(), vd0);
                for (lane, &val) in tmp.iter().enumerate() {
                    if val < best_val {
                        best_val = val;
                        best_j = j + lane;
                    }
                }
            }
            if m1 != 0 {
                let mut tmp = [0.0f64; 8];
                _mm512_storeu_pd(tmp.as_mut_ptr(), vd1);
                for (lane, &val) in tmp.iter().enumerate() {
                    if val < best_val {
                        best_val = val;
                        best_j = j + 8 + lane;
                    }
                }
            }
            vmin = _mm512_set1_pd(best_val);
        }
        j += 16;
    }
    while j + 8 <= end_j {
        let vd = _mm512_sub_pd(_mm512_loadu_pd(rp.add(j)), _mm512_loadu_pd(sp.add(j)));
        let mask = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(vd, vmin);
        if mask != 0 {
            let mut tmp = [0.0f64; 8];
            _mm512_storeu_pd(tmp.as_mut_ptr(), vd);
            for (lane, &val) in tmp.iter().enumerate() {
                if val < best_val {
                    best_val = val;
                    best_j = j + lane;
                }
            }
            vmin = _mm512_set1_pd(best_val);
        }
        j += 8;
    }
    while j < end_j {
        let v = *rp.add(j) - *sp.add(j);
        if v < best_val {
            best_val = v;
            best_j = j;
        }
        j += 1;
    }
    (best_val, best_j)
}

/// Vectorized `dst[i] = 0.5 * (a[i] + b[i])` using pre-detected `SimdLevel`.
#[inline]
pub fn avg_half_f64_with_level(level: SimdLevel, a: &[f64], b: &[f64], dst: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512F => {
            // SAFETY: avx512f checked once by detect_simd().
            unsafe { avg_half_avx512(a, b, dst) };
            return;
        }
        SimdLevel::Avx2Fma => {
            // SAFETY: avx2 checked once by detect_simd().
            unsafe { avg_half_avx2(a, b, dst) };
            return;
        }
        SimdLevel::Scalar => {}
    }
    let _ = level;
    for i in 0..dst.len() {
        dst[i] = 0.5 * (a[i] + b[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avg_half_avx2(a: &[f64], b: &[f64], dst: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let half = _mm256_set1_pd(0.5);
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 8 <= n {
        let va0 = _mm256_loadu_pd(ap.add(i));
        let vb0 = _mm256_loadu_pd(bp.add(i));
        let va1 = _mm256_loadu_pd(ap.add(i + 4));
        let vb1 = _mm256_loadu_pd(bp.add(i + 4));
        _mm256_storeu_pd(dp.add(i), _mm256_mul_pd(_mm256_add_pd(va0, vb0), half));
        _mm256_storeu_pd(dp.add(i + 4), _mm256_mul_pd(_mm256_add_pd(va1, vb1), half));
        i += 8;
    }
    while i + 4 <= n {
        let va = _mm256_loadu_pd(ap.add(i));
        let vb = _mm256_loadu_pd(bp.add(i));
        _mm256_storeu_pd(dp.add(i), _mm256_mul_pd(_mm256_add_pd(va, vb), half));
        i += 4;
    }
    while i < n {
        *dp.add(i) = 0.5 * (*ap.add(i) + *bp.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avg_half_avx512(a: &[f64], b: &[f64], dst: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let half = _mm512_set1_pd(0.5);
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 16 <= n {
        let va0 = _mm512_loadu_pd(ap.add(i));
        let vb0 = _mm512_loadu_pd(bp.add(i));
        let va1 = _mm512_loadu_pd(ap.add(i + 8));
        let vb1 = _mm512_loadu_pd(bp.add(i + 8));
        _mm512_storeu_pd(dp.add(i), _mm512_mul_pd(_mm512_add_pd(va0, vb0), half));
        _mm512_storeu_pd(dp.add(i + 8), _mm512_mul_pd(_mm512_add_pd(va1, vb1), half));
        i += 16;
    }
    while i + 8 <= n {
        let va = _mm512_loadu_pd(ap.add(i));
        let vb = _mm512_loadu_pd(bp.add(i));
        _mm512_storeu_pd(dp.add(i), _mm512_mul_pd(_mm512_add_pd(va, vb), half));
        i += 8;
    }
    while i < n {
        *dp.add(i) = 0.5 * (*ap.add(i) + *bp.add(i));
        i += 1;
    }
}

/// Vectorized `dst[i] = wa * a[i] + wb * b[i]` using pre-detected `SimdLevel`.
#[inline]
pub fn weighted_avg_f64_with_level(
    level: SimdLevel,
    a: &[f64],
    b: &[f64],
    wa: f64,
    wb: f64,
    dst: &mut [f64],
) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512F => {
            // SAFETY: avx512f checked once by detect_simd().
            unsafe { weighted_avg_avx512(a, b, wa, wb, dst) };
            return;
        }
        SimdLevel::Avx2Fma => {
            // SAFETY: avx2+fma checked once by detect_simd().
            unsafe { weighted_avg_avx2(a, b, wa, wb, dst) };
            return;
        }
        SimdLevel::Scalar => {}
    }
    let _ = level;
    for i in 0..dst.len() {
        dst[i] = wa * a[i] + wb * b[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn weighted_avg_avx2(a: &[f64], b: &[f64], wa: f64, wb: f64, dst: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let vwa = _mm256_set1_pd(wa);
    let vwb = _mm256_set1_pd(wb);
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 4 <= n {
        let va = _mm256_loadu_pd(ap.add(i));
        let vb = _mm256_loadu_pd(bp.add(i));
        let vr = _mm256_fmadd_pd(va, vwa, _mm256_mul_pd(vb, vwb));
        _mm256_storeu_pd(dp.add(i), vr);
        i += 4;
    }
    while i < n {
        *dp.add(i) = wa * (*ap.add(i)) + wb * (*bp.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn weighted_avg_avx512(a: &[f64], b: &[f64], wa: f64, wb: f64, dst: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let vwa = _mm512_set1_pd(wa);
    let vwb = _mm512_set1_pd(wb);
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 8 <= n {
        let va = _mm512_loadu_pd(ap.add(i));
        let vb = _mm512_loadu_pd(bp.add(i));
        let vr = _mm512_fmadd_pd(va, vwa, _mm512_mul_pd(vb, vwb));
        _mm512_storeu_pd(dp.add(i), vr);
        i += 8;
    }
    while i < n {
        *dp.add(i) = wa * (*ap.add(i)) + wb * (*bp.add(i));
        i += 1;
    }
}

/// Evaluate `(ll, d1, d2)` across all `active_pairs` for protein ML Newton-Raphson,
/// keeping `e`, `de`, `d2e` in registers (no per-pair CPU feature dispatch!).
#[inline]
pub fn protein_nll_derivs_batch(
    level: SimdLevel,
    weights: &[[f64; 20]; 210],
    active_pairs: &[(u16, f64)],
    e: &[f64; 20],
    de: &[f64; 20],
    d2e: &[f64; 20],
) -> (f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Avx2Fma | SimdLevel::Avx512F) {
        // SAFETY: avx2+fma verified once by detect_simd().
        return unsafe { protein_nll_derivs_batch_avx2(weights, active_pairs, e, de, d2e) };
    }
    let _ = level;
    protein_nll_derivs_batch_scalar(weights, active_pairs, e, de, d2e)
}

#[inline]
fn protein_nll_derivs_batch_scalar(
    weights: &[[f64; 20]; 210],
    active_pairs: &[(u16, f64)],
    e: &[f64; 20],
    de: &[f64; 20],
    d2e: &[f64; 20],
) -> (f64, f64, f64) {
    let mut ll = 0.0;
    let mut d1 = 0.0;
    let mut d2 = 0.0;
    for &(pidx, cnt) in active_pairs {
        let w = &weights[pidx as usize];
        let mut p = 0.0;
        let mut dp = 0.0;
        let mut d2p = 0.0;
        for k in 0..20 {
            let wk = w[k];
            p += wk * e[k];
            dp += wk * de[k];
            d2p += wk * d2e[k];
        }
        if p <= 1e-300 {
            return (1e300, 0.0, 0.0);
        }
        let inv_p = 1.0 / p;
        let r = dp * inv_p;
        ll += cnt * p.ln();
        d1 += cnt * r;
        d2 += cnt * (d2p * inv_p - r * r);
    }
    (-ll, -d1, -d2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn protein_nll_derivs_batch_avx2(
    weights: &[[f64; 20]; 210],
    active_pairs: &[(u16, f64)],
    e: &[f64; 20],
    de: &[f64; 20],
    d2e: &[f64; 20],
) -> (f64, f64, f64) {
    use std::arch::x86_64::*;

    let ep = e.as_ptr();
    let dep = de.as_ptr();
    let d2ep = d2e.as_ptr();

    let e0 = _mm256_loadu_pd(ep);
    let e1 = _mm256_loadu_pd(ep.add(4));
    let e2 = _mm256_loadu_pd(ep.add(8));
    let e3 = _mm256_loadu_pd(ep.add(12));
    let e4 = _mm256_loadu_pd(ep.add(16));

    let de0 = _mm256_loadu_pd(dep);
    let de1 = _mm256_loadu_pd(dep.add(4));
    let de2 = _mm256_loadu_pd(dep.add(8));
    let de3 = _mm256_loadu_pd(dep.add(12));
    let de4 = _mm256_loadu_pd(dep.add(16));

    let dd0 = _mm256_loadu_pd(d2ep);
    let dd1 = _mm256_loadu_pd(d2ep.add(4));
    let dd2 = _mm256_loadu_pd(d2ep.add(8));
    let dd3 = _mm256_loadu_pd(d2ep.add(12));
    let dd4 = _mm256_loadu_pd(d2ep.add(16));

    let mut ll = 0.0;
    let mut d1 = 0.0;
    let mut d2 = 0.0;

    for &(pidx, cnt) in active_pairs {
        let wp = weights.get_unchecked(pidx as usize).as_ptr();
        let w0 = _mm256_loadu_pd(wp);
        let w1 = _mm256_loadu_pd(wp.add(4));
        let w2 = _mm256_loadu_pd(wp.add(8));
        let w3 = _mm256_loadu_pd(wp.add(12));
        let w4 = _mm256_loadu_pd(wp.add(16));

        let mut a0 = _mm256_mul_pd(w0, e0);
        let mut a1 = _mm256_mul_pd(w0, de0);
        let mut a2 = _mm256_mul_pd(w0, dd0);

        a0 = _mm256_fmadd_pd(w1, e1, a0);
        a1 = _mm256_fmadd_pd(w1, de1, a1);
        a2 = _mm256_fmadd_pd(w1, dd1, a2);

        a0 = _mm256_fmadd_pd(w2, e2, a0);
        a1 = _mm256_fmadd_pd(w2, de2, a1);
        a2 = _mm256_fmadd_pd(w2, dd2, a2);

        a0 = _mm256_fmadd_pd(w3, e3, a0);
        a1 = _mm256_fmadd_pd(w3, de3, a1);
        a2 = _mm256_fmadd_pd(w3, dd3, a2);

        a0 = _mm256_fmadd_pd(w4, e4, a0);
        a1 = _mm256_fmadd_pd(w4, de4, a1);
        a2 = _mm256_fmadd_pd(w4, dd4, a2);

        let p = hsum256(a0);
        if p <= 1e-300 {
            return (1e300, 0.0, 0.0);
        }

        let dp = hsum256(a1);
        let d2p = hsum256(a2);

        let inv_p = 1.0 / p;
        let r = dp * inv_p;
        ll += cnt * p.ln();
        d1 += cnt * r;
        d2 += cnt * (d2p * inv_p - r * r);
    }

    (-ll, -d1, -d2)
}

/// Evaluate `-ll` across all `active_pairs` keeping `e[0..20]` resident in 5 YMM registers.
#[inline]
pub fn protein_nll_only_batch(
    level: SimdLevel,
    weights: &[[f64; 20]; 210],
    active_pairs: &[(u16, f64)],
    e: &[f64; 20],
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Avx2Fma | SimdLevel::Avx512F) {
        // SAFETY: avx2+fma verified once by detect_simd().
        return unsafe { protein_nll_only_batch_avx2(weights, active_pairs, e) };
    }
    let _ = level;
    let mut ll = 0.0;
    for &(pidx, cnt) in active_pairs {
        let w = &weights[pidx as usize];
        let mut p = 0.0;
        for k in 0..20 {
            p += w[k] * e[k];
        }
        if p <= 1e-300 {
            return 1e300;
        }
        ll += cnt * p.ln();
    }
    -ll
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn protein_nll_only_batch_avx2(
    weights: &[[f64; 20]; 210],
    active_pairs: &[(u16, f64)],
    e: &[f64; 20],
) -> f64 {
    use std::arch::x86_64::*;

    let ep = e.as_ptr();
    let e0 = _mm256_loadu_pd(ep);
    let e1 = _mm256_loadu_pd(ep.add(4));
    let e2 = _mm256_loadu_pd(ep.add(8));
    let e3 = _mm256_loadu_pd(ep.add(12));
    let e4 = _mm256_loadu_pd(ep.add(16));

    let mut ll = 0.0;
    for &(pidx, cnt) in active_pairs {
        let wp = weights.get_unchecked(pidx as usize).as_ptr();
        let mut a0 = _mm256_mul_pd(_mm256_loadu_pd(wp), e0);
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(wp.add(4)), e1, a0);
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(wp.add(8)), e2, a0);
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(wp.add(12)), e3, a0);
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(wp.add(16)), e4, a0);
        let p = hsum256(a0);
        if p <= 1e-300 {
            return 1e300;
        }
        ll += cnt * p.ln();
    }
    -ll
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256(v: std::arch::x86_64::__m256d) -> f64 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_pd::<1>(v);
    let lo = _mm256_castpd256_pd128(v);
    let sum2 = _mm_add_pd(lo, hi);
    let shuf = _mm_unpackhi_pd(sum2, sum2);
    _mm_cvtsd_f64(_mm_add_sd(sum2, shuf))
}

/// Evaluate `(d1, d2)` derivatives only (skipping `p.ln()` when `f = -ll` is already known).
/// Produces bit-identical `d1` and `d2` to `protein_nll_derivs_batch`.
#[inline]
pub fn protein_derivs_only_batch(
    level: SimdLevel,
    weights: &[[f64; 20]; 210],
    active_pairs: &[(u16, f64)],
    e: &[f64; 20],
    de: &[f64; 20],
    d2e: &[f64; 20],
) -> Option<(f64, f64)> {
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Avx2Fma | SimdLevel::Avx512F) {
        // SAFETY: avx2+fma verified once by detect_simd().
        return unsafe { protein_derivs_only_batch_avx2(weights, active_pairs, e, de, d2e) };
    }
    let _ = level;
    let mut d1 = 0.0;
    let mut d2 = 0.0;
    for &(pidx, cnt) in active_pairs {
        let w = &weights[pidx as usize];
        let mut p = 0.0;
        let mut dp = 0.0;
        let mut d2p = 0.0;
        for k in 0..20 {
            let wk = w[k];
            p += wk * e[k];
            dp += wk * de[k];
            d2p += wk * d2e[k];
        }
        if p <= 1e-300 {
            return None;
        }
        let inv_p = 1.0 / p;
        let r = dp * inv_p;
        d1 += cnt * r;
        d2 += cnt * (d2p * inv_p - r * r);
    }
    Some((-d1, -d2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn protein_derivs_only_batch_avx2(
    weights: &[[f64; 20]; 210],
    active_pairs: &[(u16, f64)],
    e: &[f64; 20],
    de: &[f64; 20],
    d2e: &[f64; 20],
) -> Option<(f64, f64)> {
    use std::arch::x86_64::*;

    let ep = e.as_ptr();
    let dep = de.as_ptr();
    let d2ep = d2e.as_ptr();

    let e0 = _mm256_loadu_pd(ep);
    let e1 = _mm256_loadu_pd(ep.add(4));
    let e2 = _mm256_loadu_pd(ep.add(8));
    let e3 = _mm256_loadu_pd(ep.add(12));
    let e4 = _mm256_loadu_pd(ep.add(16));

    let de0 = _mm256_loadu_pd(dep);
    let de1 = _mm256_loadu_pd(dep.add(4));
    let de2 = _mm256_loadu_pd(dep.add(8));
    let de3 = _mm256_loadu_pd(dep.add(12));
    let de4 = _mm256_loadu_pd(dep.add(16));

    let dd0 = _mm256_loadu_pd(d2ep);
    let dd1 = _mm256_loadu_pd(d2ep.add(4));
    let dd2 = _mm256_loadu_pd(d2ep.add(8));
    let dd3 = _mm256_loadu_pd(d2ep.add(12));
    let dd4 = _mm256_loadu_pd(d2ep.add(16));

    let mut d1 = 0.0;
    let mut d2 = 0.0;

    for &(pidx, cnt) in active_pairs {
        let wp = weights.get_unchecked(pidx as usize).as_ptr();
        let w0 = _mm256_loadu_pd(wp);
        let w1 = _mm256_loadu_pd(wp.add(4));
        let w2 = _mm256_loadu_pd(wp.add(8));
        let w3 = _mm256_loadu_pd(wp.add(12));
        let w4 = _mm256_loadu_pd(wp.add(16));

        let mut a0 = _mm256_mul_pd(w0, e0);
        let mut a1 = _mm256_mul_pd(w0, de0);
        let mut a2 = _mm256_mul_pd(w0, dd0);

        a0 = _mm256_fmadd_pd(w1, e1, a0);
        a1 = _mm256_fmadd_pd(w1, de1, a1);
        a2 = _mm256_fmadd_pd(w1, dd1, a2);

        a0 = _mm256_fmadd_pd(w2, e2, a0);
        a1 = _mm256_fmadd_pd(w2, de2, a1);
        a2 = _mm256_fmadd_pd(w2, dd2, a2);

        a0 = _mm256_fmadd_pd(w3, e3, a0);
        a1 = _mm256_fmadd_pd(w3, de3, a1);
        a2 = _mm256_fmadd_pd(w3, dd3, a2);

        a0 = _mm256_fmadd_pd(w4, e4, a0);
        a1 = _mm256_fmadd_pd(w4, de4, a1);
        a2 = _mm256_fmadd_pd(w4, dd4, a2);

        let p = hsum256(a0);
        if p <= 1e-300 {
            return None;
        }
        let dp = hsum256(a1);
        let d2p = hsum256(a2);

        let inv_p = 1.0 / p;
        let r = dp * inv_p;
        d1 += cnt * r;
        d2 += cnt * (d2p * inv_p - r * r);
    }

    Some((-d1, -d2))
}

/// Evaluate `-d1` gradient only (skipping `p.ln()` and `d2` for convergence check).
/// Produces bit-identical `d1` to `protein_nll_derivs_batch`.
#[inline]
pub fn protein_grad_only_batch(
    level: SimdLevel,
    weights: &[[f64; 20]; 210],
    active_pairs: &[(u16, f64)],
    e: &[f64; 20],
    de: &[f64; 20],
) -> Option<f64> {
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Avx2Fma | SimdLevel::Avx512F) {
        // SAFETY: avx2+fma verified once by detect_simd().
        return unsafe { protein_grad_only_batch_avx2(weights, active_pairs, e, de) };
    }
    let _ = level;
    let mut d1 = 0.0;
    for &(pidx, cnt) in active_pairs {
        let w = &weights[pidx as usize];
        let mut p = 0.0;
        let mut dp = 0.0;
        for k in 0..20 {
            let wk = w[k];
            p += wk * e[k];
            dp += wk * de[k];
        }
        if p <= 1e-300 {
            return None;
        }
        d1 += cnt * (dp * (1.0 / p));
    }
    Some(-d1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn protein_grad_only_batch_avx2(
    weights: &[[f64; 20]; 210],
    active_pairs: &[(u16, f64)],
    e: &[f64; 20],
    de: &[f64; 20],
) -> Option<f64> {
    use std::arch::x86_64::*;

    let ep = e.as_ptr();
    let dep = de.as_ptr();

    let e0 = _mm256_loadu_pd(ep);
    let e1 = _mm256_loadu_pd(ep.add(4));
    let e2 = _mm256_loadu_pd(ep.add(8));
    let e3 = _mm256_loadu_pd(ep.add(12));
    let e4 = _mm256_loadu_pd(ep.add(16));

    let de0 = _mm256_loadu_pd(dep);
    let de1 = _mm256_loadu_pd(dep.add(4));
    let de2 = _mm256_loadu_pd(dep.add(8));
    let de3 = _mm256_loadu_pd(dep.add(12));
    let de4 = _mm256_loadu_pd(dep.add(16));

    let mut d1 = 0.0;

    for &(pidx, cnt) in active_pairs {
        let wp = weights.get_unchecked(pidx as usize).as_ptr();
        let w0 = _mm256_loadu_pd(wp);
        let w1 = _mm256_loadu_pd(wp.add(4));
        let w2 = _mm256_loadu_pd(wp.add(8));
        let w3 = _mm256_loadu_pd(wp.add(12));
        let w4 = _mm256_loadu_pd(wp.add(16));

        let mut a0 = _mm256_mul_pd(w0, e0);
        let mut a1 = _mm256_mul_pd(w0, de0);

        a0 = _mm256_fmadd_pd(w1, e1, a0);
        a1 = _mm256_fmadd_pd(w1, de1, a1);

        a0 = _mm256_fmadd_pd(w2, e2, a0);
        a1 = _mm256_fmadd_pd(w2, de2, a1);

        a0 = _mm256_fmadd_pd(w3, e3, a0);
        a1 = _mm256_fmadd_pd(w3, de3, a1);

        a0 = _mm256_fmadd_pd(w4, e4, a0);
        a1 = _mm256_fmadd_pd(w4, de4, a1);

        let p = hsum256(a0);
        if p <= 1e-300 {
            return None;
        }
        let dp = hsum256(a1);
        d1 += cnt * (dp * (1.0 / p));
    }

    Some(-d1)
}

/// Exact integer count of positions where `a[k] != b[k]` using AVX2 / scalar.
#[inline]
pub fn count_ne_u8_with_level(level: SimdLevel, a: &[u8], b: &[u8]) -> u32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Avx2Fma | SimdLevel::Avx512F) {
        // SAFETY: avx2 checked once by detect_simd().
        return unsafe { count_ne_u8_avx2(a, b) };
    }
    let _ = level;
    let mut diff = 0u32;
    for k in 0..a.len() {
        if a[k] != b[k] {
            diff += 1;
        }
    }
    diff
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_ne_u8_avx2(a: &[u8], b: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    let mut diff = 0u32;
    while i + 64 <= n {
        let va0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
        let vb0 = _mm256_loadu_si256(bp.add(i) as *const __m256i);
        let va1 = _mm256_loadu_si256(ap.add(i + 32) as *const __m256i);
        let vb1 = _mm256_loadu_si256(bp.add(i + 32) as *const __m256i);
        let m0 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va0, vb0)) as u32);
        let m1 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va1, vb1)) as u32);
        diff += m0.count_ones() + m1.count_ones();
        i += 64;
    }
    while i + 32 <= n {
        let va = _mm256_loadu_si256(ap.add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(bp.add(i) as *const __m256i);
        let m = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) as u32);
        diff += m.count_ones();
        i += 32;
    }
    while i < n {
        if *ap.add(i) != *bp.add(i) {
            diff += 1;
        }
        i += 1;
    }
    diff
}
