#include "mcl_simd.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

static inline double hsum256_ps_f64(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m256d dlo = _mm256_cvtps_pd(lo);
    __m256d dhi = _mm256_cvtps_pd(hi);
    __m256d dsum = _mm256_add_pd(dlo, dhi);
    __m128d s2 = _mm_add_pd(_mm256_castpd256_pd128(dsum), _mm256_extractf128_pd(dsum, 1));
    __m128d s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
    return _mm_cvtsd_f64(s1);
}

static inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static inline __m256 fast_pow_avx2(__m256 x, __m256 p) {
    const __m256 min_x = _mm256_set1_ps(1.0e-35f);
    __m256 valid = _mm256_cmp_ps(x, min_x, _CMP_GT_OQ);
    __m256 xc = _mm256_max_ps(x, min_x);

    __m256i xi = _mm256_castps_si256(xc);
    __m256i u = _mm256_add_epi32(xi, _mm256_set1_epi32(0x004afb0d));
    __m256i ei = _mm256_sub_epi32(_mm256_srli_epi32(u, 23), _mm256_set1_epi32(127));
    __m256 e = _mm256_cvtepi32_ps(ei);
    __m256i mi = _mm256_add_epi32(
        _mm256_and_si256(u, _mm256_set1_epi32(0x007fffff)),
        _mm256_set1_epi32(0x3f3504f3));
    __m256 m = _mm256_castsi256_ps(mi);

    __m256 one = _mm256_set1_ps(1.0f);
    __m256 t = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    __m256 t2 = _mm256_mul_ps(t, t);
    __m256 poly = _mm256_set1_ps(1.0f / 9.0f);
    poly = _mm256_fmadd_ps(poly, t2, _mm256_set1_ps(1.0f / 7.0f));
    poly = _mm256_fmadd_ps(poly, t2, _mm256_set1_ps(1.0f / 5.0f));
    poly = _mm256_fmadd_ps(poly, t2, _mm256_set1_ps(1.0f / 3.0f));
    poly = _mm256_fmadd_ps(poly, t2, one);
    __m256 log2_m = _mm256_mul_ps(_mm256_mul_ps(t, _mm256_set1_ps(2.8853900817779268f)), poly);
    __m256 y = _mm256_mul_ps(p, _mm256_add_ps(e, log2_m));

    __m256 in_range = _mm256_cmp_ps(y, _mm256_set1_ps(-126.0f), _CMP_GT_OQ);
    __m256 yc = _mm256_max_ps(_mm256_min_ps(y, _mm256_set1_ps(126.0f)), _mm256_set1_ps(-126.0f));
    __m256 kf = _mm256_round_ps(yc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_sub_ps(yc, kf);
    __m256 z = _mm256_mul_ps(f, _mm256_set1_ps(0.6931471805599453f));

    __m256 ep = _mm256_set1_ps(1.0f / 720.0f);
    ep = _mm256_fmadd_ps(ep, z, _mm256_set1_ps(1.0f / 120.0f));
    ep = _mm256_fmadd_ps(ep, z, _mm256_set1_ps(1.0f / 24.0f));
    ep = _mm256_fmadd_ps(ep, z, _mm256_set1_ps(1.0f / 6.0f));
    ep = _mm256_fmadd_ps(ep, z, _mm256_set1_ps(0.5f));
    ep = _mm256_fmadd_ps(ep, z, one);
    ep = _mm256_fmadd_ps(ep, z, one);

    __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127));
    __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    __m256 res = _mm256_mul_ps(ep, scale);
    return _mm256_and_ps(res, _mm256_and_ps(valid, in_range));
}

size_t mcl_scatter_init_f32_avx2(
    float *acc,
    uint32_t *touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    float a)
{
    size_t nt = 0;
    size_t k = 0;
    for (; k + 4 <= len; k += 4) {
        if (k + 16 < len) {
            _mm_prefetch((const char *)&acc[rows[k + 12]], _MM_HINT_T0);
            _mm_prefetch((const char *)&acc[rows[k + 14]], _MM_HINT_T0);
        }
        uint32_t i0 = rows[k], i1 = rows[k + 1], i2 = rows[k + 2], i3 = rows[k + 3];
        float p0 = a * vals[k];
        float p1 = a * vals[k + 1];
        float p2 = a * vals[k + 2];
        float p3 = a * vals[k + 3];
        acc[i0] = p0; touched[nt] = i0; nt += (size_t)(p0 > 0.0f);
        acc[i1] = p1; touched[nt] = i1; nt += (size_t)(p1 > 0.0f);
        acc[i2] = p2; touched[nt] = i2; nt += (size_t)(p2 > 0.0f);
        acc[i3] = p3; touched[nt] = i3; nt += (size_t)(p3 > 0.0f);
    }
    for (; k < len; k++) {
        uint32_t idx = rows[k];
        float p = a * vals[k];
        acc[idx] = p;
        touched[nt] = idx;
        nt += (size_t)(p > 0.0f);
    }
    return nt;
}

void mcl_scatter_add_f32_avx2(
    float *acc,
    uint32_t *touched,
    size_t *n_touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    float a)
{
    size_t nt = *n_touched;
    size_t k = 0;
    for (; k + 4 <= len; k += 4) {
        if (k + 16 < len) {
            _mm_prefetch((const char *)&acc[rows[k + 12]], _MM_HINT_T0);
            _mm_prefetch((const char *)&acc[rows[k + 14]], _MM_HINT_T0);
        }
        uint32_t i0 = rows[k], i1 = rows[k + 1], i2 = rows[k + 2], i3 = rows[k + 3];
        float p0 = acc[i0], p1 = acc[i1], p2 = acc[i2], p3 = acc[i3];
        float n0 = p0 + a * vals[k];
        float n1 = p1 + a * vals[k + 1];
        float n2 = p2 + a * vals[k + 2];
        float n3 = p3 + a * vals[k + 3];
        acc[i0] = n0; touched[nt] = i0; nt += (size_t)(p0 == 0.0f && n0 > 0.0f);
        acc[i1] = n1; touched[nt] = i1; nt += (size_t)(p1 == 0.0f && n1 > 0.0f);
        acc[i2] = n2; touched[nt] = i2; nt += (size_t)(p2 == 0.0f && n2 > 0.0f);
        acc[i3] = n3; touched[nt] = i3; nt += (size_t)(p3 == 0.0f && n3 > 0.0f);
    }
    for (; k < len; k++) {
        uint32_t idx = rows[k];
        float prev = acc[idx];
        float next = prev + a * vals[k];
        acc[idx] = next;
        touched[nt] = idx;
        nt += (size_t)(prev == 0.0f && next > 0.0f);
    }
    *n_touched = nt;
}

/* 8-column grouped AVX2+FMA scatter kernel:
 * Computes 8 columns simultaneously with unaligned contiguous YMM FMAs
 * and single-cycle branchless _mm256_testz_ps first-touch tracking. */
void mcl_scatter_group8_f32_avx2(
    float * restrict acc8,
    uint32_t * restrict touched,
    size_t * restrict n_touched,
    const uint32_t * restrict rows,
    const float * restrict vals,
    size_t len,
    const float * restrict a8)
{
    __m256 va = _mm256_loadu_ps(a8);
    size_t nt = *n_touched;
    size_t k = 0;

    if (nt == 0) {
        for (; k + 4 <= len; k += 4) {
            if (k + 16 < len) {
                _mm_prefetch((const char *)(acc8 + ((size_t)rows[k + 12] << 3)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc8 + ((size_t)rows[k + 13] << 3)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc8 + ((size_t)rows[k + 14] << 3)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc8 + ((size_t)rows[k + 15] << 3)), _MM_HINT_T0);
            }
            uint32_t i0 = rows[k], i1 = rows[k + 1], i2 = rows[k + 2], i3 = rows[k + 3];
            _mm256_storeu_ps(acc8 + ((size_t)i0 << 3), _mm256_mul_ps(va, _mm256_broadcast_ss(vals + k)));
            _mm256_storeu_ps(acc8 + ((size_t)i1 << 3), _mm256_mul_ps(va, _mm256_broadcast_ss(vals + k + 1)));
            _mm256_storeu_ps(acc8 + ((size_t)i2 << 3), _mm256_mul_ps(va, _mm256_broadcast_ss(vals + k + 2)));
            _mm256_storeu_ps(acc8 + ((size_t)i3 << 3), _mm256_mul_ps(va, _mm256_broadcast_ss(vals + k + 3)));
            touched[k] = i0;
            touched[k + 1] = i1;
            touched[k + 2] = i2;
            touched[k + 3] = i3;
        }
        for (; k < len; k++) {
            uint32_t idx = rows[k];
            _mm256_storeu_ps(acc8 + ((size_t)idx << 3), _mm256_mul_ps(va, _mm256_broadcast_ss(vals + k)));
            touched[k] = idx;
        }
        *n_touched = len;
        return;
    }

    /* Rows within a CSC column are strictly distinct -> 4-way non-aliasing dual-FMA unroll. */
    for (; k + 4 <= len; k += 4) {
        if (k + 12 < len) {
            _mm_prefetch((const char *)(acc8 + ((size_t)rows[k + 8] << 3)), _MM_HINT_T0);
            _mm_prefetch((const char *)(acc8 + ((size_t)rows[k + 9] << 3)), _MM_HINT_T0);
            _mm_prefetch((const char *)(acc8 + ((size_t)rows[k + 10] << 3)), _MM_HINT_T0);
            _mm_prefetch((const char *)(acc8 + ((size_t)rows[k + 11] << 3)), _MM_HINT_T0);
        }
        uint32_t i0 = rows[k], i1 = rows[k + 1], i2 = rows[k + 2], i3 = rows[k + 3];
        float *d0 = acc8 + ((size_t)i0 << 3);
        float *d1 = acc8 + ((size_t)i1 << 3);
        float *d2 = acc8 + ((size_t)i2 << 3);
        float *d3 = acc8 + ((size_t)i3 << 3);

        __m256 c0 = _mm256_loadu_ps(d0);
        __m256 c1 = _mm256_loadu_ps(d1);
        __m256 c2 = _mm256_loadu_ps(d2);
        __m256 c3 = _mm256_loadu_ps(d3);

        __m256i ci0 = _mm256_castps_si256(c0);
        __m256i ci1 = _mm256_castps_si256(c1);
        __m256i ci2 = _mm256_castps_si256(c2);
        __m256i ci3 = _mm256_castps_si256(c3);

        int z0 = _mm256_testz_si256(ci0, ci0);
        int z1 = _mm256_testz_si256(ci1, ci1);
        int z2 = _mm256_testz_si256(ci2, ci2);
        int z3 = _mm256_testz_si256(ci3, ci3);

        __m256 b0 = _mm256_broadcast_ss(vals + k);
        __m256 b1 = _mm256_broadcast_ss(vals + k + 1);
        __m256 b2 = _mm256_broadcast_ss(vals + k + 2);
        __m256 b3 = _mm256_broadcast_ss(vals + k + 3);

        _mm256_storeu_ps(d0, _mm256_fmadd_ps(va, b0, c0));
        _mm256_storeu_ps(d1, _mm256_fmadd_ps(va, b1, c1));
        _mm256_storeu_ps(d2, _mm256_fmadd_ps(va, b2, c2));
        _mm256_storeu_ps(d3, _mm256_fmadd_ps(va, b3, c3));

        touched[nt] = i0; nt += (size_t)z0;
        touched[nt] = i1; nt += (size_t)z1;
        touched[nt] = i2; nt += (size_t)z2;
        touched[nt] = i3; nt += (size_t)z3;
    }
    for (; k < len; k++) {
        uint32_t idx = rows[k];
        float *dst = acc8 + ((size_t)idx << 3);
        __m256 cur = _mm256_loadu_ps(dst);
        __m256i ci = _mm256_castps_si256(cur);
        int z = _mm256_testz_si256(ci, ci);
        __m256 vb = _mm256_broadcast_ss(vals + k);
        _mm256_storeu_ps(dst, _mm256_fmadd_ps(va, vb, cur));
        touched[nt] = idx;
        nt += (size_t)z;
    }
    *n_touched = nt;
}

size_t mcl_extract_zero_partition_f32_avx2(
    float * restrict acc,
    const uint32_t * restrict touched,
    size_t m,
    float thresh,
    double pct_frac,
    uint32_t * restrict out_idx,
    float * restrict out_val,
    double * restrict out_kept_mass,
    size_t * restrict out_pruned_len)
{
    size_t front = 0;
    double mass = 0.0;
    size_t i = 0;
    for (; i + 4 <= m; i += 4) {
        if (i + 16 < m) {
            _mm_prefetch((const char *)&acc[touched[i + 12]], _MM_HINT_T0);
            _mm_prefetch((const char *)&acc[touched[i + 14]], _MM_HINT_T0);
        }
        uint32_t i0 = touched[i], i1 = touched[i + 1], i2 = touched[i + 2], i3 = touched[i + 3];
        float v0 = acc[i0], v1 = acc[i1], v2 = acc[i2], v3 = acc[i3];
        if (v0 >= thresh) { out_idx[front] = i0; out_val[front] = v0; front++; mass += (double)v0; }
        if (v1 >= thresh) { out_idx[front] = i1; out_val[front] = v1; front++; mass += (double)v1; }
        if (v2 >= thresh) { out_idx[front] = i2; out_val[front] = v2; front++; mass += (double)v2; }
        if (v3 >= thresh) { out_idx[front] = i3; out_val[front] = v3; front++; mass += (double)v3; }
    }
    for (; i < m; i++) {
        uint32_t idx = touched[i];
        float v = acc[idx];
        if (v >= thresh) {
            out_idx[front] = idx;
            out_val[front] = v;
            front++;
            mass += (double)v;
        }
    }
    *out_kept_mass = mass;
    if (mass >= pct_frac) {
        for (size_t j = 0; j < m; j++) {
            acc[touched[j]] = 0.0f;
        }
        *out_pruned_len = 0;
    } else {
        size_t pos = front;
        for (size_t j = 0; j < m; j++) {
            uint32_t idx = touched[j];
            float v = acc[idx];
            acc[idx] = 0.0f;
            if (v < thresh && v > 0.0f) {
                out_idx[pos] = idx;
                out_val[pos] = v;
                pos++;
            }
        }
        *out_pruned_len = pos - front;
    }
    return front;
}

void mcl_extract_zero_group8_f32_avx2(
    float * restrict acc8,
    const uint32_t * restrict touched,
    size_t m,
    float thresh,
    double pct_frac,
    size_t lane_cap,
    uint32_t * restrict kept_idx,
    float * restrict kept_val,
    size_t * restrict kept_cnt,
    double * restrict kept_mass,
    uint32_t * restrict pruned_idx,
    float * restrict pruned_val,
    size_t * restrict pruned_cnt)
{
    for (size_t l = 0; l < 8; l++) {
        kept_cnt[l] = 0;
        kept_mass[l] = 0.0;
        pruned_cnt[l] = 0;
    }

    __m256 vzero = _mm256_setzero_ps();
    __m256 vthresh = _mm256_set1_ps(thresh);
    float tmp[8] __attribute__((aligned(32)));

    /* Pass 1: extract only >= thresh entries without touching pruned buffers. */
    for (size_t t = 0; t < m; t++) {
        if (t + 8 < m) {
            _mm_prefetch((const char *)(acc8 + ((size_t)touched[t + 8] << 3)), _MM_HINT_T0);
        }
        uint32_t idx = touched[t];
        const float *src = acc8 + ((size_t)idx << 3);
        __m256 v = _mm256_loadu_ps(src);
        int m_ge = _mm256_movemask_ps(_mm256_cmp_ps(v, vthresh, _CMP_GE_OQ));
        if (m_ge) {
            _mm256_storeu_ps(tmp, v);
            while (m_ge) {
                int l = __builtin_ctz((unsigned int)m_ge);
                m_ge &= m_ge - 1;
                size_t p = (size_t)l * lane_cap + kept_cnt[l]++;
                float val = tmp[l];
                kept_idx[p] = idx;
                kept_val[p] = val;
                kept_mass[l] += (double)val;
            }
        }
    }

    int need_rec = 0;
    for (int l = 0; l < 8; l++) {
        if (kept_mass[l] < pct_frac) {
            need_rec |= (1 << l);
        }
    }

    /* Pass 2: fast vector zero when no lane needs recovery (common case); otherwise recover. */
    if (need_rec == 0) {
        size_t t = 0;
        for (; t + 4 <= m; t += 4) {
            if (t + 16 < m) {
                _mm_prefetch((const char *)(acc8 + ((size_t)touched[t + 12] << 3)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc8 + ((size_t)touched[t + 13] << 3)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc8 + ((size_t)touched[t + 14] << 3)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc8 + ((size_t)touched[t + 15] << 3)), _MM_HINT_T0);
            }
            _mm256_storeu_ps(acc8 + ((size_t)touched[t] << 3), vzero);
            _mm256_storeu_ps(acc8 + ((size_t)touched[t + 1] << 3), vzero);
            _mm256_storeu_ps(acc8 + ((size_t)touched[t + 2] << 3), vzero);
            _mm256_storeu_ps(acc8 + ((size_t)touched[t + 3] << 3), vzero);
        }
        for (; t < m; t++) {
            _mm256_storeu_ps(acc8 + ((size_t)touched[t] << 3), vzero);
        }
    } else {
        for (size_t t = 0; t < m; t++) {
            if (t + 8 < m) {
                _mm_prefetch((const char *)(acc8 + ((size_t)touched[t + 8] << 3)), _MM_HINT_T0);
            }
            uint32_t idx = touched[t];
            float *src = acc8 + ((size_t)idx << 3);
            __m256 v = _mm256_loadu_ps(src);
            _mm256_storeu_ps(src, vzero);
            int m_ge = _mm256_movemask_ps(_mm256_cmp_ps(v, vthresh, _CMP_GE_OQ));
            int m_nz = _mm256_movemask_ps(_mm256_cmp_ps(v, vzero, _CMP_GT_OQ));
            int m_lt = (m_nz & ~m_ge) & need_rec;
            if (m_lt) {
                _mm256_storeu_ps(tmp, v);
                while (m_lt) {
                    int l = __builtin_ctz((unsigned int)m_lt);
                    m_lt &= m_lt - 1;
                    size_t p = (size_t)l * lane_cap + pruned_cnt[l]++;
                    pruned_idx[p] = idx;
                    pruned_val[p] = tmp[l];
                }
            }
        }
    }
}

void mcl_inflate_norm_f32_avx2(
    float *vals,
    size_t n,
    float infl,
    double *out_sum_sq,
    float *out_max)
{
    if (n == 0) {
        *out_sum_sq = 0.0;
        *out_max = 0.0f;
        return;
    }

    double sum = 0.0;
    size_t i = 0;

    if (infl == 2.0f) {
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(vals + i);
            v = _mm256_mul_ps(v, v);
            _mm256_storeu_ps(vals + i, v);
            sum += hsum256_ps_f64(v);
        }
        for (; i < n; i++) {
            float v = vals[i] * vals[i];
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 3.0f) {
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(vals + i);
            v = _mm256_mul_ps(_mm256_mul_ps(v, v), v);
            _mm256_storeu_ps(vals + i, v);
            sum += hsum256_ps_f64(v);
        }
        for (; i < n; i++) {
            float v = vals[i];
            v = v * v * v;
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 4.0f) {
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(vals + i);
            __m256 t = _mm256_mul_ps(v, v);
            v = _mm256_mul_ps(t, t);
            _mm256_storeu_ps(vals + i, v);
            sum += hsum256_ps_f64(v);
        }
        for (; i < n; i++) {
            float t = vals[i] * vals[i];
            float v = t * t;
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 1.5f) {
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(vals + i);
            v = _mm256_mul_ps(v, _mm256_sqrt_ps(v));
            _mm256_storeu_ps(vals + i, v);
            sum += hsum256_ps_f64(v);
        }
        for (; i < n; i++) {
            float v = vals[i];
            v = v * sqrtf(v);
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 2.5f) {
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(vals + i);
            v = _mm256_mul_ps(_mm256_mul_ps(v, v), _mm256_sqrt_ps(v));
            _mm256_storeu_ps(vals + i, v);
            sum += hsum256_ps_f64(v);
        }
        for (; i < n; i++) {
            float v = vals[i];
            v = v * v * sqrtf(v);
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 1.0f) {
        for (; i + 8 <= n; i += 8) {
            sum += hsum256_ps_f64(_mm256_loadu_ps(vals + i));
        }
        for (; i < n; i++) sum += (double)vals[i];
    } else {
        __m256 vp = _mm256_set1_ps(infl);
        for (; i + 8 <= n; i += 8) {
            __m256 v = fast_pow_avx2(_mm256_loadu_ps(vals + i), vp);
            _mm256_storeu_ps(vals + i, v);
            sum += hsum256_ps_f64(v);
        }
        for (; i < n; i++) {
            float v = powf(vals[i], infl);
            vals[i] = v;
            sum += (double)v;
        }
    }

    if (sum <= 0.0) {
        float u = (float)(1.0 / (double)n);
        for (size_t j = 0; j < n; j++) vals[j] = u;
        *out_sum_sq = (double)n * (double)u * (double)u;
        *out_max = u;
        return;
    }

    float inv = (float)(1.0 / sum);
    __m256 vinv = _mm256_set1_ps(inv);
    __m256 vmax = _mm256_setzero_ps();
    double sum_sq = 0.0;
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(vals + j), vinv);
        _mm256_storeu_ps(vals + j, v);
        vmax = _mm256_max_ps(vmax, v);
        sum_sq += hsum256_ps_f64(_mm256_mul_ps(v, v));
    }
    float max_v = hmax256_ps(vmax);
    for (; j < n; j++) {
        float v = vals[j] * inv;
        vals[j] = v;
        sum_sq += (double)v * (double)v;
        if (v > max_v) max_v = v;
    }
    *out_sum_sq = sum_sq;
    *out_max = max_v;
}
