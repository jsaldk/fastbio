#include "mcl_simd.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

static inline double hsum512_ps_f64(__m512 v) {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm512_extractf32x8_ps(v, 1);
    __m512d dlo = _mm512_cvtps_pd(lo);
    __m512d dhi = _mm512_cvtps_pd(hi);
    return _mm512_reduce_add_pd(_mm512_add_pd(dlo, dhi));
}

static inline __m512 fast_pow_avx512(__m512 x, __m512 p) {
    const __m512 min_x = _mm512_set1_ps(1.0e-35f);
    __mmask16 valid = _mm512_cmp_ps_mask(x, min_x, _CMP_GT_OQ);
    __m512 xc = _mm512_max_ps(x, min_x);

    __m512i xi = _mm512_castps_si512(xc);
    __m512i u = _mm512_add_epi32(xi, _mm512_set1_epi32(0x004afb0d));
    __m512i ei = _mm512_sub_epi32(_mm512_srli_epi32(u, 23), _mm512_set1_epi32(127));
    __m512 e = _mm512_cvtepi32_ps(ei);
    __m512i mi = _mm512_add_epi32(
        _mm512_and_si512(u, _mm512_set1_epi32(0x007fffff)),
        _mm512_set1_epi32(0x3f3504f3));
    __m512 m = _mm512_castsi512_ps(mi);

    __m512 one = _mm512_set1_ps(1.0f);
    __m512 t = _mm512_div_ps(_mm512_sub_ps(m, one), _mm512_add_ps(m, one));
    __m512 t2 = _mm512_mul_ps(t, t);
    __m512 poly = _mm512_set1_ps(1.0f / 9.0f);
    poly = _mm512_fmadd_ps(poly, t2, _mm512_set1_ps(1.0f / 7.0f));
    poly = _mm512_fmadd_ps(poly, t2, _mm512_set1_ps(1.0f / 5.0f));
    poly = _mm512_fmadd_ps(poly, t2, _mm512_set1_ps(1.0f / 3.0f));
    poly = _mm512_fmadd_ps(poly, t2, one);
    __m512 log2_m = _mm512_mul_ps(_mm512_mul_ps(t, _mm512_set1_ps(2.8853900817779268f)), poly);
    __m512 y = _mm512_mul_ps(p, _mm512_add_ps(e, log2_m));

    __mmask16 in_range = _mm512_cmp_ps_mask(y, _mm512_set1_ps(-126.0f), _CMP_GT_OQ);
    __m512 yc = _mm512_max_ps(_mm512_min_ps(y, _mm512_set1_ps(126.0f)), _mm512_set1_ps(-126.0f));
    __m512 kf = _mm512_roundscale_ps(yc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 f = _mm512_sub_ps(yc, kf);
    __m512 z = _mm512_mul_ps(f, _mm512_set1_ps(0.6931471805599453f));

    __m512 ep = _mm512_set1_ps(1.0f / 720.0f);
    ep = _mm512_fmadd_ps(ep, z, _mm512_set1_ps(1.0f / 120.0f));
    ep = _mm512_fmadd_ps(ep, z, _mm512_set1_ps(1.0f / 24.0f));
    ep = _mm512_fmadd_ps(ep, z, _mm512_set1_ps(1.0f / 6.0f));
    ep = _mm512_fmadd_ps(ep, z, _mm512_set1_ps(0.5f));
    ep = _mm512_fmadd_ps(ep, z, one);
    ep = _mm512_fmadd_ps(ep, z, one);

    __m512i ki = _mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127));
    __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(ki, 23));
    __m512 res = _mm512_mul_ps(ep, scale);
    return _mm512_maskz_mov_ps(valid & in_range, res);
}

size_t mcl_scatter_init_f32_avx512(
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

void mcl_scatter_add_f32_avx512(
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

/* 16-column grouped AVX-512+FMA scatter kernel (unaligned ZMM loads/stores). */
void mcl_scatter_group16_f32_avx512(
    float * restrict acc16,
    uint32_t * restrict touched,
    size_t * restrict n_touched,
    const uint32_t * restrict rows,
    const float * restrict vals,
    size_t len,
    const float * restrict a16)
{
    __m512 va = _mm512_loadu_ps(a16);
    size_t nt = *n_touched;
    size_t k = 0;

    if (nt == 0) {
        for (; k + 4 <= len; k += 4) {
            if (k + 16 < len) {
                _mm_prefetch((const char *)(acc16 + ((size_t)rows[k + 12] << 4)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc16 + ((size_t)rows[k + 13] << 4)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc16 + ((size_t)rows[k + 14] << 4)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc16 + ((size_t)rows[k + 15] << 4)), _MM_HINT_T0);
            }
            uint32_t i0 = rows[k], i1 = rows[k + 1], i2 = rows[k + 2], i3 = rows[k + 3];
            _mm512_storeu_ps(acc16 + ((size_t)i0 << 4), _mm512_mul_ps(va, _mm512_set1_ps(vals[k])));
            _mm512_storeu_ps(acc16 + ((size_t)i1 << 4), _mm512_mul_ps(va, _mm512_set1_ps(vals[k + 1])));
            _mm512_storeu_ps(acc16 + ((size_t)i2 << 4), _mm512_mul_ps(va, _mm512_set1_ps(vals[k + 2])));
            _mm512_storeu_ps(acc16 + ((size_t)i3 << 4), _mm512_mul_ps(va, _mm512_set1_ps(vals[k + 3])));
            touched[k] = i0;
            touched[k + 1] = i1;
            touched[k + 2] = i2;
            touched[k + 3] = i3;
        }
        for (; k < len; k++) {
            uint32_t idx = rows[k];
            _mm512_storeu_ps(acc16 + ((size_t)idx << 4), _mm512_mul_ps(va, _mm512_set1_ps(vals[k])));
            touched[k] = idx;
        }
        *n_touched = len;
        return;
    }

    for (; k + 4 <= len; k += 4) {
        if (k + 12 < len) {
            _mm_prefetch((const char *)(acc16 + ((size_t)rows[k + 8] << 4)), _MM_HINT_T0);
            _mm_prefetch((const char *)(acc16 + ((size_t)rows[k + 9] << 4)), _MM_HINT_T0);
            _mm_prefetch((const char *)(acc16 + ((size_t)rows[k + 10] << 4)), _MM_HINT_T0);
            _mm_prefetch((const char *)(acc16 + ((size_t)rows[k + 11] << 4)), _MM_HINT_T0);
        }
        uint32_t i0 = rows[k], i1 = rows[k + 1], i2 = rows[k + 2], i3 = rows[k + 3];
        float *d0 = acc16 + ((size_t)i0 << 4);
        float *d1 = acc16 + ((size_t)i1 << 4);
        float *d2 = acc16 + ((size_t)i2 << 4);
        float *d3 = acc16 + ((size_t)i3 << 4);

        __m512 c0 = _mm512_loadu_ps(d0);
        __m512 c1 = _mm512_loadu_ps(d1);
        __m512 c2 = _mm512_loadu_ps(d2);
        __m512 c3 = _mm512_loadu_ps(d3);

        size_t z0 = (_mm512_test_epi32_mask(_mm512_castps_si512(c0), _mm512_castps_si512(c0)) == 0);
        size_t z1 = (_mm512_test_epi32_mask(_mm512_castps_si512(c1), _mm512_castps_si512(c1)) == 0);
        size_t z2 = (_mm512_test_epi32_mask(_mm512_castps_si512(c2), _mm512_castps_si512(c2)) == 0);
        size_t z3 = (_mm512_test_epi32_mask(_mm512_castps_si512(c3), _mm512_castps_si512(c3)) == 0);

        _mm512_storeu_ps(d0, _mm512_fmadd_ps(va, _mm512_set1_ps(vals[k]), c0));
        _mm512_storeu_ps(d1, _mm512_fmadd_ps(va, _mm512_set1_ps(vals[k + 1]), c1));
        _mm512_storeu_ps(d2, _mm512_fmadd_ps(va, _mm512_set1_ps(vals[k + 2]), c2));
        _mm512_storeu_ps(d3, _mm512_fmadd_ps(va, _mm512_set1_ps(vals[k + 3]), c3));

        touched[nt] = i0; nt += z0;
        touched[nt] = i1; nt += z1;
        touched[nt] = i2; nt += z2;
        touched[nt] = i3; nt += z3;
    }
    for (; k < len; k++) {
        uint32_t idx = rows[k];
        float *dst = acc16 + ((size_t)idx << 4);
        __m512 cur = _mm512_loadu_ps(dst);
        size_t z = (_mm512_test_epi32_mask(_mm512_castps_si512(cur), _mm512_castps_si512(cur)) == 0);
        _mm512_storeu_ps(dst, _mm512_fmadd_ps(va, _mm512_set1_ps(vals[k]), cur));
        touched[nt] = idx;
        nt += z;
    }
    *n_touched = nt;
}

size_t mcl_extract_zero_partition_f32_avx512(
    float *acc,
    const uint32_t *touched,
    size_t m,
    float thresh,
    double pct_frac,
    uint32_t *out_idx,
    float *out_val,
    double *out_kept_mass,
    size_t *out_pruned_len)
{
    return mcl_extract_zero_partition_f32_scalar(
        acc, touched, m, thresh, pct_frac, out_idx, out_val, out_kept_mass, out_pruned_len);
}

void mcl_extract_zero_group16_f32_avx512(
    float * restrict acc16,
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
    for (size_t l = 0; l < 16; l++) {
        kept_cnt[l] = 0;
        kept_mass[l] = 0.0;
        pruned_cnt[l] = 0;
    }

    __m512 vzero = _mm512_setzero_ps();
    __m512 vthresh = _mm512_set1_ps(thresh);
    float tmp[16] __attribute__((aligned(64)));

    for (size_t t = 0; t < m; t++) {
        if (t + 8 < m) {
            _mm_prefetch((const char *)(acc16 + ((size_t)touched[t + 8] << 4)), _MM_HINT_T0);
        }
        uint32_t idx = touched[t];
        const float *src = acc16 + ((size_t)idx << 4);
        __m512 v = _mm512_loadu_ps(src);
        unsigned int m_ge = (unsigned int)_mm512_cmp_ps_mask(v, vthresh, _CMP_GE_OQ);
        if (m_ge) {
            _mm512_storeu_ps(tmp, v);
            while (m_ge) {
                int l = __builtin_ctz(m_ge);
                m_ge &= m_ge - 1;
                size_t p = (size_t)l * lane_cap + kept_cnt[l]++;
                float val = tmp[l];
                kept_idx[p] = idx;
                kept_val[p] = val;
                kept_mass[l] += (double)val;
            }
        }
    }

    unsigned int need_rec = 0;
    for (int l = 0; l < 16; l++) {
        if (kept_mass[l] < pct_frac) {
            need_rec |= (1u << l);
        }
    }

    if (need_rec == 0) {
        size_t t = 0;
        for (; t + 4 <= m; t += 4) {
            if (t + 16 < m) {
                _mm_prefetch((const char *)(acc16 + ((size_t)touched[t + 12] << 4)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc16 + ((size_t)touched[t + 13] << 4)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc16 + ((size_t)touched[t + 14] << 4)), _MM_HINT_T0);
                _mm_prefetch((const char *)(acc16 + ((size_t)touched[t + 15] << 4)), _MM_HINT_T0);
            }
            _mm512_storeu_ps(acc16 + ((size_t)touched[t] << 4), vzero);
            _mm512_storeu_ps(acc16 + ((size_t)touched[t + 1] << 4), vzero);
            _mm512_storeu_ps(acc16 + ((size_t)touched[t + 2] << 4), vzero);
            _mm512_storeu_ps(acc16 + ((size_t)touched[t + 3] << 4), vzero);
        }
        for (; t < m; t++) {
            _mm512_storeu_ps(acc16 + ((size_t)touched[t] << 4), vzero);
        }
    } else {
        for (size_t t = 0; t < m; t++) {
            if (t + 8 < m) {
                _mm_prefetch((const char *)(acc16 + ((size_t)touched[t + 8] << 4)), _MM_HINT_T0);
            }
            uint32_t idx = touched[t];
            float *src = acc16 + ((size_t)idx << 4);
            __m512 v = _mm512_loadu_ps(src);
            _mm512_storeu_ps(src, vzero);
            unsigned int m_ge = (unsigned int)_mm512_cmp_ps_mask(v, vthresh, _CMP_GE_OQ);
            unsigned int m_nz = (unsigned int)_mm512_cmp_ps_mask(v, vzero, _CMP_GT_OQ);
            unsigned int m_lt = (m_nz & ~m_ge) & need_rec;
            if (m_lt) {
                _mm512_storeu_ps(tmp, v);
                while (m_lt) {
                    int l = __builtin_ctz(m_lt);
                    m_lt &= m_lt - 1;
                    size_t p = (size_t)l * lane_cap + pruned_cnt[l]++;
                    pruned_idx[p] = idx;
                    pruned_val[p] = tmp[l];
                }
            }
        }
    }
}

void mcl_inflate_norm_f32_avx512(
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
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_loadu_ps(vals + i);
            v = _mm512_mul_ps(v, v);
            _mm512_storeu_ps(vals + i, v);
            sum += hsum512_ps_f64(v);
        }
        for (; i < n; i++) {
            float v = vals[i] * vals[i];
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 3.0f) {
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_loadu_ps(vals + i);
            v = _mm512_mul_ps(_mm512_mul_ps(v, v), v);
            _mm512_storeu_ps(vals + i, v);
            sum += hsum512_ps_f64(v);
        }
        for (; i < n; i++) {
            float v = vals[i];
            v = v * v * v;
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 4.0f) {
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_loadu_ps(vals + i);
            __m512 t = _mm512_mul_ps(v, v);
            v = _mm512_mul_ps(t, t);
            _mm512_storeu_ps(vals + i, v);
            sum += hsum512_ps_f64(v);
        }
        for (; i < n; i++) {
            float t = vals[i] * vals[i];
            float v = t * t;
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 1.5f) {
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_loadu_ps(vals + i);
            v = _mm512_mul_ps(v, _mm512_sqrt_ps(v));
            _mm512_storeu_ps(vals + i, v);
            sum += hsum512_ps_f64(v);
        }
        for (; i < n; i++) {
            float v = vals[i];
            v = v * sqrtf(v);
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 2.5f) {
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_loadu_ps(vals + i);
            v = _mm512_mul_ps(_mm512_mul_ps(v, v), _mm512_sqrt_ps(v));
            _mm512_storeu_ps(vals + i, v);
            sum += hsum512_ps_f64(v);
        }
        for (; i < n; i++) {
            float v = vals[i];
            v = v * v * sqrtf(v);
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 1.0f) {
        for (; i + 16 <= n; i += 16) {
            sum += hsum512_ps_f64(_mm512_loadu_ps(vals + i));
        }
        for (; i < n; i++) sum += (double)vals[i];
    } else {
        __m512 vp = _mm512_set1_ps(infl);
        for (; i + 16 <= n; i += 16) {
            __m512 v = fast_pow_avx512(_mm512_loadu_ps(vals + i), vp);
            _mm512_storeu_ps(vals + i, v);
            sum += hsum512_ps_f64(v);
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
    __m512 vinv = _mm512_set1_ps(inv);
    __m512 vmax = _mm512_setzero_ps();
    double sum_sq = 0.0;
    size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(vals + j), vinv);
        _mm512_storeu_ps(vals + j, v);
        vmax = _mm512_max_ps(vmax, v);
        sum_sq += hsum512_ps_f64(_mm512_mul_ps(v, v));
    }
    float max_v = _mm512_reduce_max_ps(vmax);
    for (; j < n; j++) {
        float v = vals[j] * inv;
        vals[j] = v;
        sum_sq += (double)v * (double)v;
        if (v > max_v) max_v = v;
    }
    *out_sum_sq = sum_sq;
    *out_max = max_v;
}
