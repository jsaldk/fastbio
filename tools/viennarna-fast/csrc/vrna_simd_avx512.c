#if defined(__x86_64__) || defined(_M_X64)
#include "vrna_simd.h"
#include <immintrin.h>

static inline double hsum_acc512(__m512d acc, double tail) {
    double tmp[8];
    _mm512_storeu_pd(tmp, acc);
    double s04 = tmp[0] + tmp[4];
    double s15 = tmp[1] + tmp[5];
    double s26 = tmp[2] + tmp[6];
    double s37 = tmp[3] + tmp[7];
    double even = s04 + s26;
    double odd  = s15 + s37;
    return (even + odd) + tail;
}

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
    __m512i n0 = m0, n1 = m0, n2 = m0, n3 = m0;
    int k = 0;
    for (; k + 32 <= len; k += 32) {
        __m512i va0 = _mm512_loadu_si512((const void *)(a + k));
        __m512i va1 = _mm512_loadu_si512((const void *)(a + k + 16));
        m0 = _mm512_min_epi32(m0, _mm512_add_epi32(va0, _mm512_loadu_si512((const void *)(b0 + k))));
        m1 = _mm512_min_epi32(m1, _mm512_add_epi32(va0, _mm512_loadu_si512((const void *)(b1 + k))));
        m2 = _mm512_min_epi32(m2, _mm512_add_epi32(va0, _mm512_loadu_si512((const void *)(b2 + k))));
        m3 = _mm512_min_epi32(m3, _mm512_add_epi32(va0, _mm512_loadu_si512((const void *)(b3 + k))));
        n0 = _mm512_min_epi32(n0, _mm512_add_epi32(va1, _mm512_loadu_si512((const void *)(b0 + k + 16))));
        n1 = _mm512_min_epi32(n1, _mm512_add_epi32(va1, _mm512_loadu_si512((const void *)(b1 + k + 16))));
        n2 = _mm512_min_epi32(n2, _mm512_add_epi32(va1, _mm512_loadu_si512((const void *)(b2 + k + 16))));
        n3 = _mm512_min_epi32(n3, _mm512_add_epi32(va1, _mm512_loadu_si512((const void *)(b3 + k + 16))));
    }
    m0 = _mm512_min_epi32(m0, n0);
    m1 = _mm512_min_epi32(m1, n1);
    m2 = _mm512_min_epi32(m2, n2);
    m3 = _mm512_min_epi32(m3, n3);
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

    __m512i vbest0 = _mm512_set1_epi32(VRNA_INF);
    __m512i vbest1 = vbest0;
    __m512i inf = vbest0;

    const int32_t *row_base = c_mmi_base + (size_t)(i + 3) * (size_t)stride;
    const int32_t *sn_row = size_ninio_rev + 2 * 32;
    int q_hi = j - 1;
    int sn_base_off = 30 - max_u_sum;

    for (int u1 = 2; u1 <= u1_max; ++u1, row_base += stride, sn_row += 32) {
        int u2_min = (u1 == 2) ? 4 : (u1 == 3 ? 3 : 2);
        int u2_max = max_u_sum - u1;
        if (u2_max < u2_min) continue;
        int count = u2_max - u2_min + 1;
        const int32_t *cp = row_base + (q_hi - u2_max);
        const int32_t *sn = sn_row + (sn_base_off + u1);
        int t = 0;
        for (; t + 16 <= count; t += 16) {
            __m512i s = _mm512_add_epi32(_mm512_loadu_si512((const void *)(cp + t)),
                                         _mm512_loadu_si512((const void *)(sn + t)));
            vbest0 = _mm512_min_epi32(vbest0, s);
        }
        if (t < count) {
            __mmask16 mask = (uint16_t)((1u << (count - t)) - 1u);
            __m512i vc = _mm512_mask_loadu_epi32(inf, mask, cp + t);
            __m512i vs = _mm512_maskz_loadu_epi32(mask, sn + t);
            vbest1 = _mm512_mask_min_epi32(vbest1, mask, vbest1, _mm512_add_epi32(vc, vs));
        }
    }
    return _mm512_reduce_min_epi32(_mm512_min_epi32(vbest0, vbest1));
}

double vrna_dot_f64_avx512(const double *a, const double *b, int len) {
    __m512d acc = _mm512_setzero_pd();
    int k = 0;
    for (; k + 8 <= len; k += 8) {
        __m512d p = _mm512_mul_pd(_mm512_loadu_pd(a + k), _mm512_loadu_pd(b + k));
        acc = _mm512_add_pd(acc, p);
    }
    double tail = 0.0;
    for (; k < len; ++k) {
        tail = tail + (a[k] * b[k]);
    }
    return hsum_acc512(acc, tail);
}

void vrna_dot4_f64_avx512(const double *a,
                          const double *b0, const double *b1,
                          const double *b2, const double *b3,
                          int len, double out[4]) {
    __m512d a0 = _mm512_setzero_pd();
    __m512d a1 = _mm512_setzero_pd();
    __m512d a2 = _mm512_setzero_pd();
    __m512d a3 = _mm512_setzero_pd();
    int k = 0;
    for (; k + 8 <= len; k += 8) {
        __m512d va = _mm512_loadu_pd(a + k);
        a0 = _mm512_add_pd(a0, _mm512_mul_pd(va, _mm512_loadu_pd(b0 + k)));
        a1 = _mm512_add_pd(a1, _mm512_mul_pd(va, _mm512_loadu_pd(b1 + k)));
        a2 = _mm512_add_pd(a2, _mm512_mul_pd(va, _mm512_loadu_pd(b2 + k)));
        a3 = _mm512_add_pd(a3, _mm512_mul_pd(va, _mm512_loadu_pd(b3 + k)));
    }
    double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
    for (; k < len; ++k) {
        double av = a[k];
        t0 = t0 + (av * b0[k]);
        t1 = t1 + (av * b1[k]);
        t2 = t2 + (av * b2[k]);
        t3 = t3 + (av * b3[k]);
    }
    out[0] = hsum_acc512(a0, t0);
    out[1] = hsum_acc512(a1, t1);
    out[2] = hsum_acc512(a2, t2);
    out[3] = hsum_acc512(a3, t3);
}

double vrna_int_generic_dot_f64_avx512(const double *qb_mmi_base,
                                       int stride,
                                       const double *exp_size_ninio_rev,
                                       int i, int j, int max_u) {
    if (max_u < 6) return 0.0;
    int u1_max = max_u - 2;
    if (u1_max > 28) u1_max = 28;
    double gen_sum = 0.0;
    const double *row_base = qb_mmi_base + (size_t)(i + 3) * (size_t)stride;
    const double *sn_row = exp_size_ninio_rev + 2 * 32;
    int q_hi = j - 1;
    int sn_base_off = 30 - max_u;
    for (int u1 = 2; u1 <= u1_max; ++u1, row_base += stride, sn_row += 32) {
        int u2_min = (u1 == 2) ? 4 : (u1 == 3 ? 3 : 2);
        int u2_max = max_u - u1;
        if (u2_max < u2_min) continue;
        int count = u2_max - u2_min + 1;
        const double *a = row_base + (q_hi - u2_max);
        const double *b = sn_row + (sn_base_off + u1);
        __m512d acc = _mm512_setzero_pd();
        int k = 0;
        for (; k + 8 <= count; k += 8) {
            __m512d p = _mm512_mul_pd(_mm512_loadu_pd(a + k), _mm512_loadu_pd(b + k));
            acc = _mm512_add_pd(acc, p);
        }
        double tail = 0.0;
        for (; k < count; ++k) {
            tail = tail + (a[k] * b[k]);
        }
        gen_sum = gen_sum + hsum_acc512(acc, tail);
    }
    return gen_sum;
}
#endif
