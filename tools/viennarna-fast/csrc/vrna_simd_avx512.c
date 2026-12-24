#if defined(__x86_64__) || defined(_M_X64)
#include "vrna_simd.h"
#include <immintrin.h>

int32_t vrna_min_add_i32_avx512(const int32_t *a, const int32_t *b, int len) {
    __m512i m0 = _mm512_set1_epi32(VRNA_INF);
    __m512i m1 = m0;
    int k = 0;
    for (; k + 32 <= len; k += 32) {
        __m512i s0 = _mm512_add_epi32(_mm512_loadu_si512((const void *)(a + k)),
                                      _mm512_loadu_si512((const void *)(b + k)));
        __m512i s1 = _mm512_add_epi32(_mm512_loadu_si512((const void *)(a + k + 16)),
                                      _mm512_loadu_si512((const void *)(b + k + 16)));
        m0 = _mm512_min_epi32(m0, s0);
        m1 = _mm512_min_epi32(m1, s1);
    }
    m0 = _mm512_min_epi32(m0, m1);
    for (; k + 16 <= len; k += 16) {
        __m512i s0 = _mm512_add_epi32(_mm512_loadu_si512((const void *)(a + k)),
                                      _mm512_loadu_si512((const void *)(b + k)));
        m0 = _mm512_min_epi32(m0, s0);
    }
    if (k < len) {
        __mmask16 mask = (uint16_t)((1u << (len - k)) - 1u);
        __m512i inf = _mm512_set1_epi32(VRNA_INF);
        __m512i va = _mm512_mask_loadu_epi32(inf, mask, a + k);
        __m512i vb = _mm512_maskz_loadu_epi32(mask, b + k);
        m0 = _mm512_mask_min_epi32(m0, mask, m0, _mm512_add_epi32(va, vb));
    }
    return _mm512_reduce_min_epi32(m0);
}

void vrna_min_add4_i32_avx512(const int32_t *a,
                              const int32_t *b0, const int32_t *b1,
                              const int32_t *b2, const int32_t *b3,
                              int len, int32_t out[4]) {
    __m512i m0 = _mm512_set1_epi32(VRNA_INF);
    __m512i m1 = m0, m2 = m0, m3 = m0;
    int k = 0;
    for (; k + 16 <= len; k += 16) {
        __m512i va = _mm512_loadu_si512((const void *)(a + k));
        m0 = _mm512_min_epi32(m0, _mm512_add_epi32(va, _mm512_loadu_si512((const void *)(b0 + k))));
        m1 = _mm512_min_epi32(m1, _mm512_add_epi32(va, _mm512_loadu_si512((const void *)(b1 + k))));
        m2 = _mm512_min_epi32(m2, _mm512_add_epi32(va, _mm512_loadu_si512((const void *)(b2 + k))));
        m3 = _mm512_min_epi32(m3, _mm512_add_epi32(va, _mm512_loadu_si512((const void *)(b3 + k))));
    }
    if (k < len) {
        __mmask16 mask = (uint16_t)((1u << (len - k)) - 1u);
        __m512i inf = _mm512_set1_epi32(VRNA_INF);
        __m512i va = _mm512_mask_loadu_epi32(inf, mask, a + k);
        m0 = _mm512_mask_min_epi32(m0, mask, m0, _mm512_add_epi32(va, _mm512_maskz_loadu_epi32(mask, b0 + k)));
        m1 = _mm512_mask_min_epi32(m1, mask, m1, _mm512_add_epi32(va, _mm512_maskz_loadu_epi32(mask, b1 + k)));
        m2 = _mm512_mask_min_epi32(m2, mask, m2, _mm512_add_epi32(va, _mm512_maskz_loadu_epi32(mask, b2 + k)));
        m3 = _mm512_mask_min_epi32(m3, mask, m3, _mm512_add_epi32(va, _mm512_maskz_loadu_epi32(mask, b3 + k)));
    }
    out[0] = _mm512_reduce_min_epi32(m0);
    out[1] = _mm512_reduce_min_epi32(m1);
    out[2] = _mm512_reduce_min_epi32(m2);
    out[3] = _mm512_reduce_min_epi32(m3);
}

int32_t vrna_int_generic_min_i32_avx512(const int32_t *c_mmi_base,
                                        int stride,
                                        const int32_t *size_ninio_rev,
                                        int i, int j) {
    int span = j - i;
    int max_u_sum = span - 6;
    if (max_u_sum > 30) max_u_sum = 30;
    if (max_u_sum < 6) return VRNA_INF;

    int u1_max = max_u_sum - 2;
    if (u1_max > 28) u1_max = 28;

    __m512i vbest = _mm512_set1_epi32(VRNA_INF);
    __m512i inf = vbest;

    for (int u1 = 2; u1 <= u1_max; ++u1) {
        int p = i + 1 + u1;
        int u2_min = (u1 == 2) ? 4 : (u1 == 3 ? 3 : 2);
        int u2_max = max_u_sum - u1;
        if (u2_max < u2_min) continue;
        int q_lo = j - 1 - u2_max;
        int count = u2_max - u2_min + 1;
        const int32_t *cp = c_mmi_base + (size_t)p * (size_t)stride + q_lo;
        const int32_t *sn = size_ninio_rev + u1 * 32 + (30 - u2_max);
        int t = 0;
        for (; t + 16 <= count; t += 16) {
            __m512i s = _mm512_add_epi32(_mm512_loadu_si512((const void *)(cp + t)),
                                         _mm512_loadu_si512((const void *)(sn + t)));
            vbest = _mm512_min_epi32(vbest, s);
        }
        if (t < count) {
            __mmask16 mask = (uint16_t)((1u << (count - t)) - 1u);
            __m512i vc = _mm512_mask_loadu_epi32(inf, mask, cp + t);
            __m512i vs = _mm512_maskz_loadu_epi32(mask, sn + t);
            vbest = _mm512_mask_min_epi32(vbest, mask, vbest, _mm512_add_epi32(vc, vs));
        }
    }
    return _mm512_reduce_min_epi32(vbest);
}

double vrna_dot_f64_avx512(const double *a, const double *b, int len) {
    __m512d acc = _mm512_setzero_pd();
    int k = 0;
    for (; k + 8 <= len; k += 8) {
        __m512d p = _mm512_mul_pd(_mm512_loadu_pd(a + k), _mm512_loadu_pd(b + k));
        acc = _mm512_add_pd(acc, p);
    }
    double tmp[8];
    _mm512_storeu_pd(tmp, acc);
    double tail = 0.0;
    for (; k < len; ++k) {
        tail = tail + (a[k] * b[k]);
    }
    double s04 = tmp[0] + tmp[4];
    double s15 = tmp[1] + tmp[5];
    double s26 = tmp[2] + tmp[6];
    double s37 = tmp[3] + tmp[7];
    double even = s04 + s26;
    double odd  = s15 + s37;
    return (even + odd) + tail;
}
#endif
