#include "gcta_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define GCTA_X86_64 1
#else
#define GCTA_X86_64 0
#endif

static int gcta_has_avx2(void) {
#if GCTA_X86_64 && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#else
    return 0;
#endif
}

static int gcta_has_avx512(void) {
#if GCTA_X86_64 && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512bw");
#else
    return 0;
#endif
}

int gcta_simd_detect(void) {
    if (gcta_has_avx512()) {
        return GCTA_SIMD_AVX512;
    }
    if (gcta_has_avx2()) {
        return GCTA_SIMD_AVX2;
    }
    return GCTA_SIMD_SCALAR;
}

int gcta_simd_resolve(int requested) {
    if (requested == GCTA_SIMD_SCALAR) {
        return GCTA_SIMD_SCALAR;
    }
    if (requested == GCTA_SIMD_AVX2) {
        return gcta_has_avx2() ? GCTA_SIMD_AVX2 : GCTA_SIMD_SCALAR;
    }
    if (requested == GCTA_SIMD_AVX512) {
        if (gcta_has_avx512()) {
            return GCTA_SIMD_AVX512;
        }
        return gcta_has_avx2() ? GCTA_SIMD_AVX2 : GCTA_SIMD_SCALAR;
    }
    return gcta_simd_detect();
}

const char *gcta_simd_name(int level) {
    switch (level) {
        case GCTA_SIMD_AVX512: return "avx512";
        case GCTA_SIMD_AVX2:   return "avx2";
        case GCTA_SIMD_SCALAR: return "scalar";
        default:               return "auto";
    }
}

/* ---- Scalar 8-lane IEEE-754 kernel (no FMA contraction) ---- */
static inline double dot_8lane_scalar(const double *a, const double *b, size_t k) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
    for (size_t m = 0; m < k; m += 8) {
        s0 += a[m + 0] * b[m + 0];
        s1 += a[m + 1] * b[m + 1];
        s2 += a[m + 2] * b[m + 2];
        s3 += a[m + 3] * b[m + 3];
        s4 += a[m + 4] * b[m + 4];
        s5 += a[m + 5] * b[m + 5];
        s6 += a[m + 6] * b[m + 6];
        s7 += a[m + 7] * b[m + 7];
    }
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

static void syrk_block_scalar(
    const double *w, size_t ldw, size_t k,
    size_t i0, size_t i1, size_t j0, size_t j1,
    double *c, size_t ldc
) {
    for (size_t i = i0; i < i1; ++i) {
        const double *wi = w + i * ldw;
        size_t j_end = (i + 1 < j1) ? (i + 1) : j1;
        double *ci = c + i * ldc;
        for (size_t j = j0; j < j_end; ++j) {
            const double *wj = w + j * ldw;
            ci[j] += dot_8lane_scalar(wi, wj, k);
        }
    }
}

static void gemm_nt_scalar(
    const double *a, size_t lda,
    const double *b, size_t ldb,
    size_t m_rows, size_t n_cols, size_t k,
    double *c, size_t ldc
) {
    for (size_t i = 0; i < m_rows; ++i) {
        const double *ai = a + i * lda;
        double *ci = c + i * ldc;
        for (size_t j = 0; j < n_cols; ++j) {
            ci[j] = dot_8lane_scalar(ai, b + j * ldb, k);
        }
    }
}

#if GCTA_X86_64
/* ---- AVX2 8-lane IEEE-754 kernel (mul + add, matches scalar bit-for-bit) ---- */
__attribute__((target("avx2")))
static inline double hsum_2x4_avx2(__m256d acc0, __m256d acc1) {
    double tmp0[4], tmp1[4];
    _mm256_storeu_pd(tmp0, acc0);
    _mm256_storeu_pd(tmp1, acc1);
    return ((tmp0[0] + tmp0[1]) + (tmp0[2] + tmp0[3])) +
           ((tmp1[0] + tmp1[1]) + (tmp1[2] + tmp1[3]));
}

__attribute__((target("avx2")))
static double dot_8lane_avx2(const double *a, const double *b, size_t k) {
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    for (size_t m = 0; m < k; m += 8) {
        __m256d a0 = _mm256_loadu_pd(a + m);
        __m256d b0 = _mm256_loadu_pd(b + m);
        __m256d a1 = _mm256_loadu_pd(a + m + 4);
        __m256d b1 = _mm256_loadu_pd(b + m + 4);
        s0 = _mm256_add_pd(s0, _mm256_mul_pd(a0, b0));
        s1 = _mm256_add_pd(s1, _mm256_mul_pd(a1, b1));
    }
    return hsum_2x4_avx2(s0, s1);
}

__attribute__((target("avx2")))
static void syrk_block_avx2(
    const double *w, size_t ldw, size_t k,
    size_t i0, size_t i1, size_t j0, size_t j1,
    double *c, size_t ldc
) {
    size_t i = i0;
    /* 2x2 register-blocked micro-kernel for interior lower triangle */
    for (; i + 1 < i1; i += 2) {
        const double *wi0 = w + (i + 0) * ldw;
        const double *wi1 = w + (i + 1) * ldw;
        double *ci0 = c + (i + 0) * ldc;
        double *ci1 = c + (i + 1) * ldc;
        size_t j_end_full = (i + 1 < j1) ? (i + 1) : j1;
        size_t j = j0;
        for (; j + 1 < j_end_full; j += 2) {
            const double *wj0 = w + (j + 0) * ldw;
            const double *wj1 = w + (j + 1) * ldw;
            __m256d c00_0 = _mm256_setzero_pd(), c00_1 = _mm256_setzero_pd();
            __m256d c01_0 = _mm256_setzero_pd(), c01_1 = _mm256_setzero_pd();
            __m256d c10_0 = _mm256_setzero_pd(), c10_1 = _mm256_setzero_pd();
            __m256d c11_0 = _mm256_setzero_pd(), c11_1 = _mm256_setzero_pd();
            for (size_t m = 0; m < k; m += 8) {
                __m256d a0_0 = _mm256_loadu_pd(wi0 + m);
                __m256d a0_1 = _mm256_loadu_pd(wi0 + m + 4);
                __m256d a1_0 = _mm256_loadu_pd(wi1 + m);
                __m256d a1_1 = _mm256_loadu_pd(wi1 + m + 4);
                __m256d b0_0 = _mm256_loadu_pd(wj0 + m);
                __m256d b0_1 = _mm256_loadu_pd(wj0 + m + 4);
                __m256d b1_0 = _mm256_loadu_pd(wj1 + m);
                __m256d b1_1 = _mm256_loadu_pd(wj1 + m + 4);
                c00_0 = _mm256_add_pd(c00_0, _mm256_mul_pd(a0_0, b0_0));
                c00_1 = _mm256_add_pd(c00_1, _mm256_mul_pd(a0_1, b0_1));
                c01_0 = _mm256_add_pd(c01_0, _mm256_mul_pd(a0_0, b1_0));
                c01_1 = _mm256_add_pd(c01_1, _mm256_mul_pd(a0_1, b1_1));
                c10_0 = _mm256_add_pd(c10_0, _mm256_mul_pd(a1_0, b0_0));
                c10_1 = _mm256_add_pd(c10_1, _mm256_mul_pd(a1_1, b0_1));
                c11_0 = _mm256_add_pd(c11_0, _mm256_mul_pd(a1_0, b1_0));
                c11_1 = _mm256_add_pd(c11_1, _mm256_mul_pd(a1_1, b1_1));
            }
            ci0[j + 0] += hsum_2x4_avx2(c00_0, c00_1);
            ci0[j + 1] += hsum_2x4_avx2(c01_0, c01_1);
            ci1[j + 0] += hsum_2x4_avx2(c10_0, c10_1);
            ci1[j + 1] += hsum_2x4_avx2(c11_0, c11_1);
        }
        /* Tail j for row i and row i+1 */
        for (size_t jj = j; jj < ((i + 1 < j1) ? (i + 1) : j1); ++jj) {
            ci0[jj] += dot_8lane_avx2(wi0, w + jj * ldw, k);
        }
        for (size_t jj = j; jj < ((i + 2 < j1) ? (i + 2) : j1); ++jj) {
            ci1[jj] += dot_8lane_avx2(wi1, w + jj * ldw, k);
        }
    }
    /* Tail row i */
    for (; i < i1; ++i) {
        const double *wi = w + i * ldw;
        size_t j_end = (i + 1 < j1) ? (i + 1) : j1;
        double *ci = c + i * ldc;
        for (size_t j = j0; j < j_end; ++j) {
            ci[j] += dot_8lane_avx2(wi, w + j * ldw, k);
        }
    }
}

__attribute__((target("avx2")))
static void gemm_nt_avx2(
    const double *a, size_t lda,
    const double *b, size_t ldb,
    size_t m_rows, size_t n_cols, size_t k,
    double *c, size_t ldc
) {
    size_t i = 0;
    for (; i + 1 < m_rows; i += 2) {
        const double *ai0 = a + (i + 0) * lda;
        const double *ai1 = a + (i + 1) * lda;
        double *ci0 = c + (i + 0) * ldc;
        double *ci1 = c + (i + 1) * ldc;
        size_t j = 0;
        for (; j + 1 < n_cols; j += 2) {
            const double *bj0 = b + (j + 0) * ldb;
            const double *bj1 = b + (j + 1) * ldb;
            __m256d c00_0 = _mm256_setzero_pd(), c00_1 = _mm256_setzero_pd();
            __m256d c01_0 = _mm256_setzero_pd(), c01_1 = _mm256_setzero_pd();
            __m256d c10_0 = _mm256_setzero_pd(), c10_1 = _mm256_setzero_pd();
            __m256d c11_0 = _mm256_setzero_pd(), c11_1 = _mm256_setzero_pd();
            for (size_t m = 0; m < k; m += 8) {
                __m256d a0_0 = _mm256_loadu_pd(ai0 + m);
                __m256d a0_1 = _mm256_loadu_pd(ai0 + m + 4);
                __m256d a1_0 = _mm256_loadu_pd(ai1 + m);
                __m256d a1_1 = _mm256_loadu_pd(ai1 + m + 4);
                __m256d b0_0 = _mm256_loadu_pd(bj0 + m);
                __m256d b0_1 = _mm256_loadu_pd(bj0 + m + 4);
                __m256d b1_0 = _mm256_loadu_pd(bj1 + m);
                __m256d b1_1 = _mm256_loadu_pd(bj1 + m + 4);
                c00_0 = _mm256_add_pd(c00_0, _mm256_mul_pd(a0_0, b0_0));
                c00_1 = _mm256_add_pd(c00_1, _mm256_mul_pd(a0_1, b0_1));
                c01_0 = _mm256_add_pd(c01_0, _mm256_mul_pd(a0_0, b1_0));
                c01_1 = _mm256_add_pd(c01_1, _mm256_mul_pd(a0_1, b1_1));
                c10_0 = _mm256_add_pd(c10_0, _mm256_mul_pd(a1_0, b0_0));
                c10_1 = _mm256_add_pd(c10_1, _mm256_mul_pd(a1_1, b0_1));
                c11_0 = _mm256_add_pd(c11_0, _mm256_mul_pd(a1_0, b1_0));
                c11_1 = _mm256_add_pd(c11_1, _mm256_mul_pd(a1_1, b1_1));
            }
            ci0[j + 0] = hsum_2x4_avx2(c00_0, c00_1);
            ci0[j + 1] = hsum_2x4_avx2(c01_0, c01_1);
            ci1[j + 0] = hsum_2x4_avx2(c10_0, c10_1);
            ci1[j + 1] = hsum_2x4_avx2(c11_0, c11_1);
        }
        for (; j < n_cols; ++j) {
            ci0[j] = dot_8lane_avx2(ai0, b + j * ldb, k);
            ci1[j] = dot_8lane_avx2(ai1, b + j * ldb, k);
        }
    }
    for (; i < m_rows; ++i) {
        const double *ai = a + i * lda;
        double *ci = c + i * ldc;
        for (size_t j = 0; j < n_cols; ++j) {
            ci[j] = dot_8lane_avx2(ai, b + j * ldb, k);
        }
    }
}

/* ---- AVX-512 8-lane IEEE-754 kernel (unaligned loads/stores ONLY) ---- */
__attribute__((target("avx512f,avx512dq,avx512bw")))
static inline double hsum_8_avx512(__m512d acc) {
    double tmp[8];
    _mm512_storeu_pd(tmp, acc);
    return ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) +
           ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
}

__attribute__((target("avx512f,avx512dq,avx512bw")))
static double dot_8lane_avx512(const double *a, const double *b, size_t k) {
    __m512d s = _mm512_setzero_pd();
    for (size_t m = 0; m < k; m += 8) {
        __m512d va = _mm512_loadu_pd(a + m);
        __m512d vb = _mm512_loadu_pd(b + m);
        s = _mm512_add_pd(s, _mm512_mul_pd(va, vb));
    }
    return hsum_8_avx512(s);
}

__attribute__((target("avx512f,avx512dq,avx512bw")))
static void syrk_block_avx512(
    const double *w, size_t ldw, size_t k,
    size_t i0, size_t i1, size_t j0, size_t j1,
    double *c, size_t ldc
) {
    size_t i = i0;
    /* 4x2 register-blocked micro-kernel for interior lower triangle */
    for (; i + 3 < i1; i += 4) {
        const double *wi0 = w + (i + 0) * ldw;
        const double *wi1 = w + (i + 1) * ldw;
        const double *wi2 = w + (i + 2) * ldw;
        const double *wi3 = w + (i + 3) * ldw;
        double *ci0 = c + (i + 0) * ldc;
        double *ci1 = c + (i + 1) * ldc;
        double *ci2 = c + (i + 2) * ldc;
        double *ci3 = c + (i + 3) * ldc;
        size_t j_end_full = (i + 1 < j1) ? (i + 1) : j1;
        size_t j = j0;
        for (; j + 1 < j_end_full; j += 2) {
            const double *wj0 = w + (j + 0) * ldw;
            const double *wj1 = w + (j + 1) * ldw;
            __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
            __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
            __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
            __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
            for (size_t m = 0; m < k; m += 8) {
                __m512d a0 = _mm512_loadu_pd(wi0 + m);
                __m512d a1 = _mm512_loadu_pd(wi1 + m);
                __m512d a2 = _mm512_loadu_pd(wi2 + m);
                __m512d a3 = _mm512_loadu_pd(wi3 + m);
                __m512d b0 = _mm512_loadu_pd(wj0 + m);
                __m512d b1 = _mm512_loadu_pd(wj1 + m);
                c00 = _mm512_add_pd(c00, _mm512_mul_pd(a0, b0));
                c01 = _mm512_add_pd(c01, _mm512_mul_pd(a0, b1));
                c10 = _mm512_add_pd(c10, _mm512_mul_pd(a1, b0));
                c11 = _mm512_add_pd(c11, _mm512_mul_pd(a1, b1));
                c20 = _mm512_add_pd(c20, _mm512_mul_pd(a2, b0));
                c21 = _mm512_add_pd(c21, _mm512_mul_pd(a2, b1));
                c30 = _mm512_add_pd(c30, _mm512_mul_pd(a3, b0));
                c31 = _mm512_add_pd(c31, _mm512_mul_pd(a3, b1));
            }
            ci0[j + 0] += hsum_8_avx512(c00);
            ci0[j + 1] += hsum_8_avx512(c01);
            ci1[j + 0] += hsum_8_avx512(c10);
            ci1[j + 1] += hsum_8_avx512(c11);
            ci2[j + 0] += hsum_8_avx512(c20);
            ci2[j + 1] += hsum_8_avx512(c21);
            ci3[j + 0] += hsum_8_avx512(c30);
            ci3[j + 1] += hsum_8_avx512(c31);
        }
        for (size_t r = 0; r < 4; ++r) {
            size_t rr = i + r;
            const double *wir = w + rr * ldw;
            double *cir = c + rr * ldc;
            size_t je = (rr + 1 < j1) ? (rr + 1) : j1;
            for (size_t jj = j; jj < je; ++jj) {
                cir[jj] += dot_8lane_avx512(wir, w + jj * ldw, k);
            }
        }
    }
    for (; i < i1; ++i) {
        const double *wi = w + i * ldw;
        size_t j_end = (i + 1 < j1) ? (i + 1) : j1;
        double *ci = c + i * ldc;
        for (size_t j = j0; j < j_end; ++j) {
            ci[j] += dot_8lane_avx512(wi, w + j * ldw, k);
        }
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw")))
static void gemm_nt_avx512(
    const double *a, size_t lda,
    const double *b, size_t ldb,
    size_t m_rows, size_t n_cols, size_t k,
    double *c, size_t ldc
) {
    size_t i = 0;
    for (; i + 3 < m_rows; i += 4) {
        const double *ai0 = a + (i + 0) * lda;
        const double *ai1 = a + (i + 1) * lda;
        const double *ai2 = a + (i + 2) * lda;
        const double *ai3 = a + (i + 3) * lda;
        double *ci0 = c + (i + 0) * ldc;
        double *ci1 = c + (i + 1) * ldc;
        double *ci2 = c + (i + 2) * ldc;
        double *ci3 = c + (i + 3) * ldc;
        size_t j = 0;
        for (; j + 1 < n_cols; j += 2) {
            const double *bj0 = b + (j + 0) * ldb;
            const double *bj1 = b + (j + 1) * ldb;
            __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
            __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
            __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
            __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
            for (size_t m = 0; m < k; m += 8) {
                __m512d a0 = _mm512_loadu_pd(ai0 + m);
                __m512d a1 = _mm512_loadu_pd(ai1 + m);
                __m512d a2 = _mm512_loadu_pd(ai2 + m);
                __m512d a3 = _mm512_loadu_pd(ai3 + m);
                __m512d b0 = _mm512_loadu_pd(bj0 + m);
                __m512d b1 = _mm512_loadu_pd(bj1 + m);
                c00 = _mm512_add_pd(c00, _mm512_mul_pd(a0, b0));
                c01 = _mm512_add_pd(c01, _mm512_mul_pd(a0, b1));
                c10 = _mm512_add_pd(c10, _mm512_mul_pd(a1, b0));
                c11 = _mm512_add_pd(c11, _mm512_mul_pd(a1, b1));
                c20 = _mm512_add_pd(c20, _mm512_mul_pd(a2, b0));
                c21 = _mm512_add_pd(c21, _mm512_mul_pd(a2, b1));
                c30 = _mm512_add_pd(c30, _mm512_mul_pd(a3, b0));
                c31 = _mm512_add_pd(c31, _mm512_mul_pd(a3, b1));
            }
            ci0[j + 0] = hsum_8_avx512(c00);
            ci0[j + 1] = hsum_8_avx512(c01);
            ci1[j + 0] = hsum_8_avx512(c10);
            ci1[j + 1] = hsum_8_avx512(c11);
            ci2[j + 0] = hsum_8_avx512(c20);
            ci2[j + 1] = hsum_8_avx512(c21);
            ci3[j + 0] = hsum_8_avx512(c30);
            ci3[j + 1] = hsum_8_avx512(c31);
        }
        for (; j < n_cols; ++j) {
            const double *bj = b + j * ldb;
            ci0[j] = dot_8lane_avx512(ai0, bj, k);
            ci1[j] = dot_8lane_avx512(ai1, bj, k);
            ci2[j] = dot_8lane_avx512(ai2, bj, k);
            ci3[j] = dot_8lane_avx512(ai3, bj, k);
        }
    }
    for (; i < m_rows; ++i) {
        const double *ai = a + i * lda;
        double *ci = c + i * ldc;
        for (size_t j = 0; j < n_cols; ++j) {
            ci[j] = dot_8lane_avx512(ai, b + j * ldb, k);
        }
    }
}
#endif /* GCTA_X86_64 */

double gcta_dot_f64_8lane(const double *a, const double *b, size_t k, int simd_level) {
    int level = gcta_simd_resolve(simd_level);
#if GCTA_X86_64
    if (level == GCTA_SIMD_AVX512) {
        return dot_8lane_avx512(a, b, k);
    }
    if (level == GCTA_SIMD_AVX2) {
        return dot_8lane_avx2(a, b, k);
    }
#else
    (void)level;
#endif
    return dot_8lane_scalar(a, b, k);
}

void gcta_syrk_block_f64(
    const double *w, size_t ldw, size_t k,
    size_t i0, size_t i1, size_t j0, size_t j1,
    double *c, size_t ldc, int simd_level
) {
    int level = gcta_simd_resolve(simd_level);
#if GCTA_X86_64
    if (level == GCTA_SIMD_AVX512) {
        syrk_block_avx512(w, ldw, k, i0, i1, j0, j1, c, ldc);
        return;
    }
    if (level == GCTA_SIMD_AVX2) {
        syrk_block_avx2(w, ldw, k, i0, i1, j0, j1, c, ldc);
        return;
    }
#else
    (void)level;
#endif
    syrk_block_scalar(w, ldw, k, i0, i1, j0, j1, c, ldc);
}

void gcta_gemm_nt_f64(
    const double *a, size_t lda,
    const double *b, size_t ldb,
    size_t m_rows, size_t n_cols, size_t k,
    double *c, size_t ldc, int simd_level
) {
    int level = gcta_simd_resolve(simd_level);
#if GCTA_X86_64
    if (level == GCTA_SIMD_AVX512) {
        gemm_nt_avx512(a, lda, b, ldb, m_rows, n_cols, k, c, ldc);
        return;
    }
    if (level == GCTA_SIMD_AVX2) {
        gemm_nt_avx2(a, lda, b, ldb, m_rows, n_cols, k, c, ldc);
        return;
    }
#else
    (void)level;
#endif
    gemm_nt_scalar(a, lda, b, ldb, m_rows, n_cols, k, c, ldc);
}
