#if defined(__x86_64__) || defined(_M_X64)
#include "vrna_simd.h"
#include <immintrin.h>

static inline int32_t hmin_epi32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i m  = _mm_min_epi32(lo, hi);
    __m128i sh = _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2));
    m = _mm_min_epi32(m, sh);
    sh = _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1));
    m = _mm_min_epi32(m, sh);
    return _mm_cvtsi128_si32(m);
}

static inline double hsum_acc256(__m256d acc0, __m256d acc1, double tail) {
    double tmp[8];
    _mm256_storeu_pd(tmp, acc0);
    _mm256_storeu_pd(tmp + 4, acc1);
    double s04 = tmp[0] + tmp[4];
    double s15 = tmp[1] + tmp[5];
    double s26 = tmp[2] + tmp[6];
    double s37 = tmp[3] + tmp[7];
    double even = s04 + s26;
    double odd  = s15 + s37;
    return (even + odd) + tail;
}

int32_t vrna_min_add_i32_avx2(const int32_t *a, const int32_t *b, int len) {
    __m256i m0 = _mm256_set1_epi32(VRNA_INF);
    __m256i m1 = m0;
    int k = 0;
    for (; k + 16 <= len; k += 16) {
        __m256i s0 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(a + k)),
                                      _mm256_loadu_si256((const __m256i *)(b + k)));
        __m256i s1 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(a + k + 8)),
                                      _mm256_loadu_si256((const __m256i *)(b + k + 8)));
        m0 = _mm256_min_epi32(m0, s0);
        m1 = _mm256_min_epi32(m1, s1);
    }
    m0 = _mm256_min_epi32(m0, m1);
    for (; k + 8 <= len; k += 8) {
        __m256i s0 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(a + k)),
                                      _mm256_loadu_si256((const __m256i *)(b + k)));
        m0 = _mm256_min_epi32(m0, s0);
    }
    int32_t best = hmin_epi32_256(m0);
    for (; k < len; ++k) {
        int32_t s = a[k] + b[k];
        if (s < best) best = s;
    }
    return best;
}

void vrna_min_add4_i32_avx2(const int32_t *a,
                            const int32_t *b0, const int32_t *b1,
                            const int32_t *b2, const int32_t *b3,
                            int len, int32_t out[4]) {
    __m256i m0 = _mm256_set1_epi32(VRNA_INF);
    __m256i m1 = m0, m2 = m0, m3 = m0;
    __m256i n0 = m0, n1 = m0, n2 = m0, n3 = m0;
    int k = 0;
    for (; k + 16 <= len; k += 16) {
        __m256i va0 = _mm256_loadu_si256((const __m256i *)(a + k));
        __m256i va1 = _mm256_loadu_si256((const __m256i *)(a + k + 8));
        m0 = _mm256_min_epi32(m0, _mm256_add_epi32(va0, _mm256_loadu_si256((const __m256i *)(b0 + k))));
        m1 = _mm256_min_epi32(m1, _mm256_add_epi32(va0, _mm256_loadu_si256((const __m256i *)(b1 + k))));
        m2 = _mm256_min_epi32(m2, _mm256_add_epi32(va0, _mm256_loadu_si256((const __m256i *)(b2 + k))));
        m3 = _mm256_min_epi32(m3, _mm256_add_epi32(va0, _mm256_loadu_si256((const __m256i *)(b3 + k))));
        n0 = _mm256_min_epi32(n0, _mm256_add_epi32(va1, _mm256_loadu_si256((const __m256i *)(b0 + k + 8))));
        n1 = _mm256_min_epi32(n1, _mm256_add_epi32(va1, _mm256_loadu_si256((const __m256i *)(b1 + k + 8))));
        n2 = _mm256_min_epi32(n2, _mm256_add_epi32(va1, _mm256_loadu_si256((const __m256i *)(b2 + k + 8))));
        n3 = _mm256_min_epi32(n3, _mm256_add_epi32(va1, _mm256_loadu_si256((const __m256i *)(b3 + k + 8))));
    }
    m0 = _mm256_min_epi32(m0, n0);
    m1 = _mm256_min_epi32(m1, n1);
    m2 = _mm256_min_epi32(m2, n2);
    m3 = _mm256_min_epi32(m3, n3);
    for (; k + 8 <= len; k += 8) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + k));
        m0 = _mm256_min_epi32(m0, _mm256_add_epi32(va, _mm256_loadu_si256((const __m256i *)(b0 + k))));
        m1 = _mm256_min_epi32(m1, _mm256_add_epi32(va, _mm256_loadu_si256((const __m256i *)(b1 + k))));
        m2 = _mm256_min_epi32(m2, _mm256_add_epi32(va, _mm256_loadu_si256((const __m256i *)(b2 + k))));
        m3 = _mm256_min_epi32(m3, _mm256_add_epi32(va, _mm256_loadu_si256((const __m256i *)(b3 + k))));
    }
    int32_t r0 = hmin_epi32_256(m0);
    int32_t r1 = hmin_epi32_256(m1);
    int32_t r2 = hmin_epi32_256(m2);
    int32_t r3 = hmin_epi32_256(m3);
    for (; k < len; ++k) {
        int32_t av = a[k];
        int32_t s0 = av + b0[k]; if (s0 < r0) r0 = s0;
        int32_t s1 = av + b1[k]; if (s1 < r1) r1 = s1;
        int32_t s2 = av + b2[k]; if (s2 < r2) r2 = s2;
        int32_t s3 = av + b3[k]; if (s3 < r3) r3 = s3;
    }
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}

int32_t vrna_int_generic_min_i32_avx2(const int32_t *c_mmi_base,
                                      int stride,
                                      const int32_t *size_ninio_rev,
                                      int i, int j) {
    int span = j - i;
    int max_u_sum = span - 6;
    if (max_u_sum > 30) max_u_sum = 30;
    if (max_u_sum < 6) return VRNA_INF;

    int u1_max = max_u_sum - 2;
    if (u1_max > 28) u1_max = 28;

    __m256i vbest0 = _mm256_set1_epi32(VRNA_INF);
    __m256i vbest1 = vbest0;
    int32_t sbest = VRNA_INF;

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
            __m256i s0 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(cp + t)),
                                          _mm256_loadu_si256((const __m256i *)(sn + t)));
            __m256i s1 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(cp + t + 8)),
                                          _mm256_loadu_si256((const __m256i *)(sn + t + 8)));
            vbest0 = _mm256_min_epi32(vbest0, s0);
            vbest1 = _mm256_min_epi32(vbest1, s1);
        }
        for (; t + 8 <= count; t += 8) {
            __m256i s0 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(cp + t)),
                                          _mm256_loadu_si256((const __m256i *)(sn + t)));
            vbest0 = _mm256_min_epi32(vbest0, s0);
        }
        for (; t < count; ++t) {
            int32_t v = cp[t] + sn[t];
            if (v < sbest) sbest = v;
        }
    }
    int32_t vb = hmin_epi32_256(_mm256_min_epi32(vbest0, vbest1));
    return vb < sbest ? vb : sbest;
}

double vrna_dot_f64_avx2(const double *a, const double *b, int len) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    int k = 0;
    for (; k + 8 <= len; k += 8) {
        __m256d p0 = _mm256_mul_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k));
        __m256d p1 = _mm256_mul_pd(_mm256_loadu_pd(a + k + 4), _mm256_loadu_pd(b + k + 4));
        acc0 = _mm256_add_pd(acc0, p0);
        acc1 = _mm256_add_pd(acc1, p1);
    }
    double tail = 0.0;
    for (; k < len; ++k) {
        tail = tail + (a[k] * b[k]);
    }
    return hsum_acc256(acc0, acc1, tail);
}

void vrna_dot4_f64_avx2(const double *a,
                        const double *b0, const double *b1,
                        const double *b2, const double *b3,
                        int len, double out[4]) {
    __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd();
    __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
    __m256d a20 = _mm256_setzero_pd(), a21 = _mm256_setzero_pd();
    __m256d a30 = _mm256_setzero_pd(), a31 = _mm256_setzero_pd();
    int k = 0;
    for (; k + 8 <= len; k += 8) {
        __m256d va0 = _mm256_loadu_pd(a + k);
        __m256d va1 = _mm256_loadu_pd(a + k + 4);
        a00 = _mm256_add_pd(a00, _mm256_mul_pd(va0, _mm256_loadu_pd(b0 + k)));
        a01 = _mm256_add_pd(a01, _mm256_mul_pd(va1, _mm256_loadu_pd(b0 + k + 4)));
        a10 = _mm256_add_pd(a10, _mm256_mul_pd(va0, _mm256_loadu_pd(b1 + k)));
        a11 = _mm256_add_pd(a11, _mm256_mul_pd(va1, _mm256_loadu_pd(b1 + k + 4)));
        a20 = _mm256_add_pd(a20, _mm256_mul_pd(va0, _mm256_loadu_pd(b2 + k)));
        a21 = _mm256_add_pd(a21, _mm256_mul_pd(va1, _mm256_loadu_pd(b2 + k + 4)));
        a30 = _mm256_add_pd(a30, _mm256_mul_pd(va0, _mm256_loadu_pd(b3 + k)));
        a31 = _mm256_add_pd(a31, _mm256_mul_pd(va1, _mm256_loadu_pd(b3 + k + 4)));
    }
    double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
    for (; k < len; ++k) {
        double av = a[k];
        t0 = t0 + (av * b0[k]);
        t1 = t1 + (av * b1[k]);
        t2 = t2 + (av * b2[k]);
        t3 = t3 + (av * b3[k]);
    }
    out[0] = hsum_acc256(a00, a01, t0);
    out[1] = hsum_acc256(a10, a11, t1);
    out[2] = hsum_acc256(a20, a21, t2);
    out[3] = hsum_acc256(a30, a31, t3);
}

double vrna_int_generic_dot_f64_avx2(const double *qb_mmi_base,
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
        __m256d acc0 = _mm256_setzero_pd();
        __m256d acc1 = _mm256_setzero_pd();
        int k = 0;
        for (; k + 8 <= count; k += 8) {
            __m256d p0 = _mm256_mul_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k));
            __m256d p1 = _mm256_mul_pd(_mm256_loadu_pd(a + k + 4), _mm256_loadu_pd(b + k + 4));
            acc0 = _mm256_add_pd(acc0, p0);
            acc1 = _mm256_add_pd(acc1, p1);
        }
        double tail = 0.0;
        for (; k < count; ++k) {
            tail = tail + (a[k] * b[k]);
        }
        gen_sum = gen_sum + hsum_acc256(acc0, acc1, tail);
    }
    return gen_sum;
}
#endif
