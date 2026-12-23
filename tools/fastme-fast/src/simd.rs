//! Runtime-dispatched AVX-512 / AVX2 / scalar SIMD kernels for `fastme-fast`.

/// Find minimum of `row[j] - r_scaled[j]` over `j in start_j..end_j`.
/// Strict `<` keeps the smallest `j` on exact ties (deterministic).
#[inline]
pub fn nj_row_min_f64(row: &[f64], r_scaled: &[f64], start_j: usize, end_j: usize) -> (f64, usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: avx512f checked at runtime.
            return unsafe { nj_row_min_avx512(row, r_scaled, start_j, end_j) };
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: avx2 checked at runtime.
            return unsafe { nj_row_min_avx2(row, r_scaled, start_j, end_j) };
        }
    }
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

    while j + 4 <= end_j {
        let vr = _mm256_loadu_pd(rp.add(j));
        let vs = _mm256_loadu_pd(sp.add(j));
        let vd = _mm256_sub_pd(vr, vs);
        let cmp = _mm256_cmp_pd::<_CMP_LT_OQ>(vd, vmin);
        let mask = _mm256_movemask_pd(cmp);
        if mask != 0 {
            let mut tmp = [0.0f64; 4];
            _mm256_storeu_pd(tmp.as_mut_ptr(), vd);
            for lane in 0..4 {
                if tmp[lane] < best_val {
                    best_val = tmp[lane];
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

    while j + 8 <= end_j {
        let vr = _mm512_loadu_pd(rp.add(j));
        let vs = _mm512_loadu_pd(sp.add(j));
        let vd = _mm512_sub_pd(vr, vs);
        let mask = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(vd, vmin);
        if mask != 0 {
            let mut tmp = [0.0f64; 8];
            _mm512_storeu_pd(tmp.as_mut_ptr(), vd);
            for lane in 0..8 {
                if tmp[lane] < best_val {
                    best_val = tmp[lane];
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

/// Vectorized `dst[i] = 0.5 * (a[i] + b[i])` for balanced subtree average matrix merges.
#[inline]
pub fn avg_half_f64(a: &[f64], b: &[f64], dst: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: avx512f checked at runtime.
            unsafe { avg_half_avx512(a, b, dst) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: avx2 checked at runtime.
            unsafe { avg_half_avx2(a, b, dst) };
            return;
        }
    }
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
    while i + 4 <= n {
        let va = _mm256_loadu_pd(ap.add(i));
        let vb = _mm256_loadu_pd(bp.add(i));
        let vr = _mm256_mul_pd(_mm256_add_pd(va, vb), half);
        _mm256_storeu_pd(dp.add(i), vr);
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
    while i + 8 <= n {
        let va = _mm512_loadu_pd(ap.add(i));
        let vb = _mm512_loadu_pd(bp.add(i));
        let vr = _mm512_mul_pd(_mm512_add_pd(va, vb), half);
        _mm512_storeu_pd(dp.add(i), vr);
        i += 8;
    }
    while i < n {
        *dp.add(i) = 0.5 * (*ap.add(i) + *bp.add(i));
        i += 1;
    }
}

/// Vectorized `dst[i] = wa * a[i] + wb * b[i]` for OLS subtree average matrix merges.
#[inline]
pub fn weighted_avg_f64(a: &[f64], b: &[f64], wa: f64, wb: f64, dst: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: avx512f checked at runtime.
            unsafe { weighted_avg_avx512(a, b, wa, wb, dst) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: avx2+fma checked at runtime.
            unsafe { weighted_avg_avx2(a, b, wa, wb, dst) };
            return;
        }
    }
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

/// Simultaneous 20-element dot products `(w.e, w.de, w.d2e)` for protein ML Newton-Raphson.
#[inline]
pub fn dot20_triple(
    w: &[f64; 20],
    e: &[f64; 20],
    de: &[f64; 20],
    d2e: &[f64; 20],
) -> (f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: avx2+fma verified at runtime.
            return unsafe { dot20_triple_avx2(w, e, de, d2e) };
        }
    }
    dot20_triple_scalar(w, e, de, d2e)
}

#[inline]
pub fn dot20_triple_scalar(
    w: &[f64; 20],
    e: &[f64; 20],
    de: &[f64; 20],
    d2e: &[f64; 20],
) -> (f64, f64, f64) {
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    for k in 0..20 {
        let wk = w[k];
        s0 += wk * e[k];
        s1 += wk * de[k];
        s2 += wk * d2e[k];
    }
    (s0, s1, s2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot20_triple_avx2(
    w: &[f64; 20],
    e: &[f64; 20],
    de: &[f64; 20],
    d2e: &[f64; 20],
) -> (f64, f64, f64) {
    use std::arch::x86_64::*;

    let wp = w.as_ptr();
    let ep = e.as_ptr();
    let dep = de.as_ptr();
    let d2ep = d2e.as_ptr();

    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut a2 = _mm256_setzero_pd();

    for offset in [0usize, 4, 8, 12, 16] {
        let vw = _mm256_loadu_pd(wp.add(offset));
        a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(ep.add(offset)), a0);
        a1 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(dep.add(offset)), a1);
        a2 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(d2ep.add(offset)), a2);
    }

    (hsum256(a0), hsum256(a1), hsum256(a2))
}

#[inline]
pub fn dot20_single(w: &[f64; 20], e: &[f64; 20]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: avx2+fma verified at runtime.
            return unsafe { dot20_single_avx2(w, e) };
        }
    }
    let mut s = 0.0;
    for k in 0..20 {
        s += w[k] * e[k];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot20_single_avx2(w: &[f64; 20], e: &[f64; 20]) -> f64 {
    use std::arch::x86_64::*;
    let wp = w.as_ptr();
    let ep = e.as_ptr();
    let mut a0 = _mm256_mul_pd(_mm256_loadu_pd(wp), _mm256_loadu_pd(ep));
    for offset in [4usize, 8, 12, 16] {
        a0 = _mm256_fmadd_pd(
            _mm256_loadu_pd(wp.add(offset)),
            _mm256_loadu_pd(ep.add(offset)),
            a0,
        );
    }
    hsum256(a0)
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
