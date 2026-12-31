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
static inline void kernel_4x3_8lane_avx2(
    const double *a0, const double *a1, const double *a2, const double *a3,
    const double *b0, const double *b1, const double *b2,
    size_t k,
    double out[4][3]
) {
    if (k <= 256) {
        /* Single L1-resident two-pass (zero stack traffic for GRM BK=256) */
        __m256d e00 = _mm256_setzero_pd(), e01 = _mm256_setzero_pd(), e02 = _mm256_setzero_pd();
        __m256d e10 = _mm256_setzero_pd(), e11 = _mm256_setzero_pd(), e12 = _mm256_setzero_pd();
        __m256d e20 = _mm256_setzero_pd(), e21 = _mm256_setzero_pd(), e22 = _mm256_setzero_pd();
        __m256d e30 = _mm256_setzero_pd(), e31 = _mm256_setzero_pd(), e32 = _mm256_setzero_pd();
        for (size_t m = 0; m < k; m += 8) {
            __m256d vb0 = _mm256_loadu_pd(b0 + m);
            __m256d vb1 = _mm256_loadu_pd(b1 + m);
            __m256d vb2 = _mm256_loadu_pd(b2 + m);
            __m256d va;
            va = _mm256_loadu_pd(a0 + m);
            e00 = _mm256_add_pd(e00, _mm256_mul_pd(va, vb0));
            e01 = _mm256_add_pd(e01, _mm256_mul_pd(va, vb1));
            e02 = _mm256_add_pd(e02, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a1 + m);
            e10 = _mm256_add_pd(e10, _mm256_mul_pd(va, vb0));
            e11 = _mm256_add_pd(e11, _mm256_mul_pd(va, vb1));
            e12 = _mm256_add_pd(e12, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a2 + m);
            e20 = _mm256_add_pd(e20, _mm256_mul_pd(va, vb0));
            e21 = _mm256_add_pd(e21, _mm256_mul_pd(va, vb1));
            e22 = _mm256_add_pd(e22, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a3 + m);
            e30 = _mm256_add_pd(e30, _mm256_mul_pd(va, vb0));
            e31 = _mm256_add_pd(e31, _mm256_mul_pd(va, vb1));
            e32 = _mm256_add_pd(e32, _mm256_mul_pd(va, vb2));
        }
        double ev[4][3];
        {
            double t[4];
            #define HSUM4_TO(dst, v) do { _mm256_storeu_pd(t, v); (dst) = (t[0] + t[1]) + (t[2] + t[3]); } while (0)
            HSUM4_TO(ev[0][0], e00); HSUM4_TO(ev[0][1], e01); HSUM4_TO(ev[0][2], e02);
            HSUM4_TO(ev[1][0], e10); HSUM4_TO(ev[1][1], e11); HSUM4_TO(ev[1][2], e12);
            HSUM4_TO(ev[2][0], e20); HSUM4_TO(ev[2][1], e21); HSUM4_TO(ev[2][2], e22);
            HSUM4_TO(ev[3][0], e30); HSUM4_TO(ev[3][1], e31); HSUM4_TO(ev[3][2], e32);
        }
        __m256d o00 = _mm256_setzero_pd(), o01 = _mm256_setzero_pd(), o02 = _mm256_setzero_pd();
        __m256d o10 = _mm256_setzero_pd(), o11 = _mm256_setzero_pd(), o12 = _mm256_setzero_pd();
        __m256d o20 = _mm256_setzero_pd(), o21 = _mm256_setzero_pd(), o22 = _mm256_setzero_pd();
        __m256d o30 = _mm256_setzero_pd(), o31 = _mm256_setzero_pd(), o32 = _mm256_setzero_pd();
        for (size_t m = 4; m < k; m += 8) {
            __m256d vb0 = _mm256_loadu_pd(b0 + m);
            __m256d vb1 = _mm256_loadu_pd(b1 + m);
            __m256d vb2 = _mm256_loadu_pd(b2 + m);
            __m256d va;
            va = _mm256_loadu_pd(a0 + m);
            o00 = _mm256_add_pd(o00, _mm256_mul_pd(va, vb0));
            o01 = _mm256_add_pd(o01, _mm256_mul_pd(va, vb1));
            o02 = _mm256_add_pd(o02, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a1 + m);
            o10 = _mm256_add_pd(o10, _mm256_mul_pd(va, vb0));
            o11 = _mm256_add_pd(o11, _mm256_mul_pd(va, vb1));
            o12 = _mm256_add_pd(o12, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a2 + m);
            o20 = _mm256_add_pd(o20, _mm256_mul_pd(va, vb0));
            o21 = _mm256_add_pd(o21, _mm256_mul_pd(va, vb1));
            o22 = _mm256_add_pd(o22, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a3 + m);
            o30 = _mm256_add_pd(o30, _mm256_mul_pd(va, vb0));
            o31 = _mm256_add_pd(o31, _mm256_mul_pd(va, vb1));
            o32 = _mm256_add_pd(o32, _mm256_mul_pd(va, vb2));
        }
        {
            double t[4], od;
            #define FINISH_4X3(r, c, v) do { HSUM4_TO(od, v); out[r][c] = ev[r][c] + od; } while (0)
            FINISH_4X3(0, 0, o00); FINISH_4X3(0, 1, o01); FINISH_4X3(0, 2, o02);
            FINISH_4X3(1, 0, o10); FINISH_4X3(1, 1, o11); FINISH_4X3(1, 2, o12);
            FINISH_4X3(2, 0, o20); FINISH_4X3(2, 1, o21); FINISH_4X3(2, 2, o22);
            FINISH_4X3(3, 0, o30); FINISH_4X3(3, 1, o31); FINISH_4X3(3, 2, o32);
            #undef FINISH_4X3
            #undef HSUM4_TO
        }
        return;
    }

    /* K-blocked L1-resident two-pass (KB=256 keeps 7*256*8 = 14 KiB inside 32 KiB L1d across both passes;
       exact sequential IEEE-754 accumulation order across m = 0, 8, ..., k-8) */
    __m256d acc_e[12], acc_o[12];
    for (int idx = 0; idx < 12; ++idx) {
        acc_e[idx] = _mm256_setzero_pd();
        acc_o[idx] = _mm256_setzero_pd();
    }
    const size_t KB = 256;
    for (size_t m0 = 0; m0 < k; m0 += KB) {
        size_t m1 = (m0 + KB < k) ? (m0 + KB) : k;
        __m256d e00 = acc_e[0], e01 = acc_e[1], e02 = acc_e[2];
        __m256d e10 = acc_e[3], e11 = acc_e[4], e12 = acc_e[5];
        __m256d e20 = acc_e[6], e21 = acc_e[7], e22 = acc_e[8];
        __m256d e30 = acc_e[9], e31 = acc_e[10], e32 = acc_e[11];
        for (size_t m = m0; m < m1; m += 8) {
            __m256d vb0 = _mm256_loadu_pd(b0 + m);
            __m256d vb1 = _mm256_loadu_pd(b1 + m);
            __m256d vb2 = _mm256_loadu_pd(b2 + m);
            __m256d va;
            va = _mm256_loadu_pd(a0 + m);
            e00 = _mm256_add_pd(e00, _mm256_mul_pd(va, vb0));
            e01 = _mm256_add_pd(e01, _mm256_mul_pd(va, vb1));
            e02 = _mm256_add_pd(e02, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a1 + m);
            e10 = _mm256_add_pd(e10, _mm256_mul_pd(va, vb0));
            e11 = _mm256_add_pd(e11, _mm256_mul_pd(va, vb1));
            e12 = _mm256_add_pd(e12, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a2 + m);
            e20 = _mm256_add_pd(e20, _mm256_mul_pd(va, vb0));
            e21 = _mm256_add_pd(e21, _mm256_mul_pd(va, vb1));
            e22 = _mm256_add_pd(e22, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a3 + m);
            e30 = _mm256_add_pd(e30, _mm256_mul_pd(va, vb0));
            e31 = _mm256_add_pd(e31, _mm256_mul_pd(va, vb1));
            e32 = _mm256_add_pd(e32, _mm256_mul_pd(va, vb2));
        }
        acc_e[0] = e00; acc_e[1] = e01; acc_e[2] = e02;
        acc_e[3] = e10; acc_e[4] = e11; acc_e[5] = e12;
        acc_e[6] = e20; acc_e[7] = e21; acc_e[8] = e22;
        acc_e[9] = e30; acc_e[10] = e31; acc_e[11] = e32;

        __m256d o00 = acc_o[0], o01 = acc_o[1], o02 = acc_o[2];
        __m256d o10 = acc_o[3], o11 = acc_o[4], o12 = acc_o[5];
        __m256d o20 = acc_o[6], o21 = acc_o[7], o22 = acc_o[8];
        __m256d o30 = acc_o[9], o31 = acc_o[10], o32 = acc_o[11];
        for (size_t m = m0 + 4; m < m1; m += 8) {
            __m256d vb0 = _mm256_loadu_pd(b0 + m);
            __m256d vb1 = _mm256_loadu_pd(b1 + m);
            __m256d vb2 = _mm256_loadu_pd(b2 + m);
            __m256d va;
            va = _mm256_loadu_pd(a0 + m);
            o00 = _mm256_add_pd(o00, _mm256_mul_pd(va, vb0));
            o01 = _mm256_add_pd(o01, _mm256_mul_pd(va, vb1));
            o02 = _mm256_add_pd(o02, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a1 + m);
            o10 = _mm256_add_pd(o10, _mm256_mul_pd(va, vb0));
            o11 = _mm256_add_pd(o11, _mm256_mul_pd(va, vb1));
            o12 = _mm256_add_pd(o12, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a2 + m);
            o20 = _mm256_add_pd(o20, _mm256_mul_pd(va, vb0));
            o21 = _mm256_add_pd(o21, _mm256_mul_pd(va, vb1));
            o22 = _mm256_add_pd(o22, _mm256_mul_pd(va, vb2));
            va = _mm256_loadu_pd(a3 + m);
            o30 = _mm256_add_pd(o30, _mm256_mul_pd(va, vb0));
            o31 = _mm256_add_pd(o31, _mm256_mul_pd(va, vb1));
            o32 = _mm256_add_pd(o32, _mm256_mul_pd(va, vb2));
        }
        acc_o[0] = o00; acc_o[1] = o01; acc_o[2] = o02;
        acc_o[3] = o10; acc_o[4] = o11; acc_o[5] = o12;
        acc_o[6] = o20; acc_o[7] = o21; acc_o[8] = o22;
        acc_o[9] = o30; acc_o[10] = o31; acc_o[11] = o32;
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[r][c] = hsum_2x4_avx2(acc_e[r * 3 + c], acc_o[r * 3 + c]);
        }
    }
}

__attribute__((target("avx2")))
static void syrk_block_avx2(
    const double *w, size_t ldw, size_t k,
    size_t i0, size_t i1, size_t j0, size_t j1,
    double *c, size_t ldc
) {
    size_t i = i0;
    /* 4x3 register-blocked two-pass 8-lane micro-kernel for interior lower triangle */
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
        for (; j + 2 < j_end_full; j += 3) {
            double acc[4][3];
            kernel_4x3_8lane_avx2(
                wi0, wi1, wi2, wi3,
                w + (j + 0) * ldw, w + (j + 1) * ldw, w + (j + 2) * ldw,
                k, acc
            );
            ci0[j + 0] += acc[0][0]; ci0[j + 1] += acc[0][1]; ci0[j + 2] += acc[0][2];
            ci1[j + 0] += acc[1][0]; ci1[j + 1] += acc[1][1]; ci1[j + 2] += acc[1][2];
            ci2[j + 0] += acc[2][0]; ci2[j + 1] += acc[2][1]; ci2[j + 2] += acc[2][2];
            ci3[j + 0] += acc[3][0]; ci3[j + 1] += acc[3][1]; ci3[j + 2] += acc[3][2];
        }
        /* Tail j for rows i..i+3 */
        for (size_t r = 0; r < 4; ++r) {
            size_t rr = i + r;
            const double *wir = w + rr * ldw;
            double *cir = c + rr * ldc;
            size_t je = (rr + 1 < j1) ? (rr + 1) : j1;
            for (size_t jj = j; jj < je; ++jj) {
                cir[jj] += dot_8lane_avx2(wir, w + jj * ldw, k);
            }
        }
    }
    /* Tail rows i */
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
    /* 2D L2 cache tiling sized to keep active A+B panels within 512 KiB L2 */
    const size_t IB = (k > 512) ? 16 : 24;
    const size_t JB = (k > 512) ? 12 : 24;
    for (size_t j0 = 0; j0 < n_cols; j0 += JB) {
        size_t j1 = (j0 + JB < n_cols) ? (j0 + JB) : n_cols;
        for (size_t i0 = 0; i0 < m_rows; i0 += IB) {
            size_t i1 = (i0 + IB < m_rows) ? (i0 + IB) : m_rows;
            size_t i = i0;
            for (; i + 3 < i1; i += 4) {
                const double *ai0 = a + (i + 0) * lda;
                const double *ai1 = a + (i + 1) * lda;
                const double *ai2 = a + (i + 2) * lda;
                const double *ai3 = a + (i + 3) * lda;
                double *ci0 = c + (i + 0) * ldc;
                double *ci1 = c + (i + 1) * ldc;
                double *ci2 = c + (i + 2) * ldc;
                double *ci3 = c + (i + 3) * ldc;
                size_t j = j0;
                for (; j + 2 < j1; j += 3) {
                    double acc[4][3];
                    kernel_4x3_8lane_avx2(
                        ai0, ai1, ai2, ai3,
                        b + (j + 0) * ldb, b + (j + 1) * ldb, b + (j + 2) * ldb,
                        k, acc
                    );
                    ci0[j + 0] = acc[0][0]; ci0[j + 1] = acc[0][1]; ci0[j + 2] = acc[0][2];
                    ci1[j + 0] = acc[1][0]; ci1[j + 1] = acc[1][1]; ci1[j + 2] = acc[1][2];
                    ci2[j + 0] = acc[2][0]; ci2[j + 1] = acc[2][1]; ci2[j + 2] = acc[2][2];
                    ci3[j + 0] = acc[3][0]; ci3[j + 1] = acc[3][1]; ci3[j + 2] = acc[3][2];
                }
                for (; j < j1; ++j) {
                    const double *bj = b + j * ldb;
                    ci0[j] = dot_8lane_avx2(ai0, bj, k);
                    ci1[j] = dot_8lane_avx2(ai1, bj, k);
                    ci2[j] = dot_8lane_avx2(ai2, bj, k);
                    ci3[j] = dot_8lane_avx2(ai3, bj, k);
                }
            }
            for (; i < i1; ++i) {
                const double *ai = a + i * lda;
                double *ci = c + i * ldc;
                for (size_t j = j0; j < j1; ++j) {
                    ci[j] = dot_8lane_avx2(ai, b + j * ldb, k);
                }
            }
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
    const size_t JB = 16;
    for (size_t j0 = 0; j0 < n_cols; j0 += JB) {
        size_t j1 = (j0 + JB < n_cols) ? (j0 + JB) : n_cols;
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
            size_t j = j0;
            for (; j + 3 < j1; j += 4) {
                const double *bj0 = b + (j + 0) * ldb;
                const double *bj1 = b + (j + 1) * ldb;
                const double *bj2 = b + (j + 2) * ldb;
                const double *bj3 = b + (j + 3) * ldb;
                __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
                __m512d c02 = _mm512_setzero_pd(), c03 = _mm512_setzero_pd();
                __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
                __m512d c12 = _mm512_setzero_pd(), c13 = _mm512_setzero_pd();
                __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
                __m512d c22 = _mm512_setzero_pd(), c23 = _mm512_setzero_pd();
                __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
                __m512d c32 = _mm512_setzero_pd(), c33 = _mm512_setzero_pd();
                for (size_t m = 0; m < k; m += 8) {
                    __m512d a0 = _mm512_loadu_pd(ai0 + m);
                    __m512d a1 = _mm512_loadu_pd(ai1 + m);
                    __m512d a2 = _mm512_loadu_pd(ai2 + m);
                    __m512d a3 = _mm512_loadu_pd(ai3 + m);
                    __m512d b0 = _mm512_loadu_pd(bj0 + m);
                    __m512d b1 = _mm512_loadu_pd(bj1 + m);
                    __m512d b2 = _mm512_loadu_pd(bj2 + m);
                    __m512d b3 = _mm512_loadu_pd(bj3 + m);
                    c00 = _mm512_add_pd(c00, _mm512_mul_pd(a0, b0));
                    c01 = _mm512_add_pd(c01, _mm512_mul_pd(a0, b1));
                    c02 = _mm512_add_pd(c02, _mm512_mul_pd(a0, b2));
                    c03 = _mm512_add_pd(c03, _mm512_mul_pd(a0, b3));
                    c10 = _mm512_add_pd(c10, _mm512_mul_pd(a1, b0));
                    c11 = _mm512_add_pd(c11, _mm512_mul_pd(a1, b1));
                    c12 = _mm512_add_pd(c12, _mm512_mul_pd(a1, b2));
                    c13 = _mm512_add_pd(c13, _mm512_mul_pd(a1, b3));
                    c20 = _mm512_add_pd(c20, _mm512_mul_pd(a2, b0));
                    c21 = _mm512_add_pd(c21, _mm512_mul_pd(a2, b1));
                    c22 = _mm512_add_pd(c22, _mm512_mul_pd(a2, b2));
                    c23 = _mm512_add_pd(c23, _mm512_mul_pd(a2, b3));
                    c30 = _mm512_add_pd(c30, _mm512_mul_pd(a3, b0));
                    c31 = _mm512_add_pd(c31, _mm512_mul_pd(a3, b1));
                    c32 = _mm512_add_pd(c32, _mm512_mul_pd(a3, b2));
                    c33 = _mm512_add_pd(c33, _mm512_mul_pd(a3, b3));
                }
                ci0[j + 0] = hsum_8_avx512(c00);
                ci0[j + 1] = hsum_8_avx512(c01);
                ci0[j + 2] = hsum_8_avx512(c02);
                ci0[j + 3] = hsum_8_avx512(c03);
                ci1[j + 0] = hsum_8_avx512(c10);
                ci1[j + 1] = hsum_8_avx512(c11);
                ci1[j + 2] = hsum_8_avx512(c12);
                ci1[j + 3] = hsum_8_avx512(c13);
                ci2[j + 0] = hsum_8_avx512(c20);
                ci2[j + 1] = hsum_8_avx512(c21);
                ci2[j + 2] = hsum_8_avx512(c22);
                ci2[j + 3] = hsum_8_avx512(c23);
                ci3[j + 0] = hsum_8_avx512(c30);
                ci3[j + 1] = hsum_8_avx512(c31);
                ci3[j + 2] = hsum_8_avx512(c32);
                ci3[j + 3] = hsum_8_avx512(c33);
            }
            for (; j < j1; ++j) {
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
            for (size_t j = j0; j < j1; ++j) {
                ci[j] = dot_8lane_avx512(ai, b + j * ldb, k);
            }
        }
    }
}

/* ---- New AVX-512 kernels for eigensolver / Lanczos (unaligned ONLY) ---- */
__attribute__((target("avx512f,avx512dq,avx512bw")))
static void gemv_avx512(
    const double *a, size_t lda, const double *x,
    size_t m_rows, size_t k, double *y
) {
    size_t i = 0;
    for (; i + 3 < m_rows; i += 4) {
        const double *a0 = a + (i + 0) * lda;
        const double *a1 = a + (i + 1) * lda;
        const double *a2 = a + (i + 2) * lda;
        const double *a3 = a + (i + 3) * lda;
        __m512d s0 = _mm512_setzero_pd();
        __m512d s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd();
        __m512d s3 = _mm512_setzero_pd();
        for (size_t m = 0; m < k; m += 8) {
            __m512d vx = _mm512_loadu_pd(x + m);
            s0 = _mm512_add_pd(s0, _mm512_mul_pd(_mm512_loadu_pd(a0 + m), vx));
            s1 = _mm512_add_pd(s1, _mm512_mul_pd(_mm512_loadu_pd(a1 + m), vx));
            s2 = _mm512_add_pd(s2, _mm512_mul_pd(_mm512_loadu_pd(a2 + m), vx));
            s3 = _mm512_add_pd(s3, _mm512_mul_pd(_mm512_loadu_pd(a3 + m), vx));
        }
        y[i + 0] = hsum_8_avx512(s0);
        y[i + 1] = hsum_8_avx512(s1);
        y[i + 2] = hsum_8_avx512(s2);
        y[i + 3] = hsum_8_avx512(s3);
    }
    for (; i < m_rows; ++i) {
        y[i] = dot_8lane_avx512(a + i * lda, x, k);
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw")))
static double dot_len_avx512(const double *a, const double *b, size_t n) {
    size_t n8 = n & ~(size_t)7;
    __m512d s = _mm512_setzero_pd();
    for (size_t m = 0; m < n8; m += 8) {
        s = _mm512_add_pd(s, _mm512_mul_pd(_mm512_loadu_pd(a + m), _mm512_loadu_pd(b + m)));
    }
    double tmp[8];
    _mm512_storeu_pd(tmp, s);
    for (size_t m = n8; m < n; ++m) {
        tmp[m & 7] += a[m] * b[m];
    }
    return ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) +
           ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
}

__attribute__((target("avx512f,avx512dq,avx512bw")))
static void axpy_avx512(double alpha, const double *x, double *y, size_t n) {
    __m512d va = _mm512_set1_pd(alpha);
    size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        __m512d vy = _mm512_loadu_pd(y + k);
        __m512d vx = _mm512_loadu_pd(x + k);
        _mm512_storeu_pd(y + k, _mm512_add_pd(vy, _mm512_mul_pd(va, vx)));
    }
    for (; k < n; ++k) {
        y[k] += alpha * x[k];
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw")))
static void syr2_sym_rows_avx512(
    double *z, size_t ldz, const double *u, const double *e,
    size_t r0, size_t r1, size_t len
) {
    for (size_t i = r0; i < r1; ++i) {
        double *zi = z + i * ldz;
        double ui = u[i];
        double ei = e[i];
        __m512d vui = _mm512_set1_pd(ui);
        __m512d vei = _mm512_set1_pd(ei);
        size_t k = 0;
        for (; k + 8 <= len; k += 8) {
            __m512d vz = _mm512_loadu_pd(zi + k);
            __m512d ve = _mm512_loadu_pd(e + k);
            __m512d vu = _mm512_loadu_pd(u + k);
            __m512d t = _mm512_add_pd(_mm512_mul_pd(vui, ve), _mm512_mul_pd(vei, vu));
            _mm512_storeu_pd(zi + k, _mm512_sub_pd(vz, t));
        }
        for (; k < len; ++k) {
            zi[k] -= ui * e[k] + ei * u[k];
        }
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw")))
static void givens_pair_avx512(double *r0, double *r1, size_t n, double c, double s) {
    __m512d vc = _mm512_set1_pd(c);
    __m512d vs = _mm512_set1_pd(s);
    size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        __m512d vf = _mm512_loadu_pd(r0 + k);
        __m512d vt = _mm512_loadu_pd(r1 + k);
        __m512d n0 = _mm512_sub_pd(_mm512_mul_pd(vc, vf), _mm512_mul_pd(vs, vt));
        __m512d n1 = _mm512_add_pd(_mm512_mul_pd(vs, vf), _mm512_mul_pd(vc, vt));
        _mm512_storeu_pd(r0 + k, n0);
        _mm512_storeu_pd(r1 + k, n1);
    }
    for (; k < n; ++k) {
        double f = r0[k];
        double t = r1[k];
        r0[k] = c * f - s * t;
        r1[k] = s * f + c * t;
    }
}

/* ---- New AVX2 kernels for eigensolver / Lanczos ---- */
__attribute__((target("avx2")))
static void gemv_avx2(
    const double *a, size_t lda, const double *x,
    size_t m_rows, size_t k, double *y
) {
    size_t i = 0;
    for (; i + 3 < m_rows; i += 4) {
        const double *a0 = a + (i + 0) * lda;
        const double *a1 = a + (i + 1) * lda;
        const double *a2 = a + (i + 2) * lda;
        const double *a3 = a + (i + 3) * lda;
        __m256d s0_0 = _mm256_setzero_pd(), s0_1 = _mm256_setzero_pd();
        __m256d s1_0 = _mm256_setzero_pd(), s1_1 = _mm256_setzero_pd();
        __m256d s2_0 = _mm256_setzero_pd(), s2_1 = _mm256_setzero_pd();
        __m256d s3_0 = _mm256_setzero_pd(), s3_1 = _mm256_setzero_pd();
        for (size_t m = 0; m < k; m += 8) {
            __m256d x0 = _mm256_loadu_pd(x + m);
            __m256d x1 = _mm256_loadu_pd(x + m + 4);
            s0_0 = _mm256_add_pd(s0_0, _mm256_mul_pd(_mm256_loadu_pd(a0 + m), x0));
            s0_1 = _mm256_add_pd(s0_1, _mm256_mul_pd(_mm256_loadu_pd(a0 + m + 4), x1));
            s1_0 = _mm256_add_pd(s1_0, _mm256_mul_pd(_mm256_loadu_pd(a1 + m), x0));
            s1_1 = _mm256_add_pd(s1_1, _mm256_mul_pd(_mm256_loadu_pd(a1 + m + 4), x1));
            s2_0 = _mm256_add_pd(s2_0, _mm256_mul_pd(_mm256_loadu_pd(a2 + m), x0));
            s2_1 = _mm256_add_pd(s2_1, _mm256_mul_pd(_mm256_loadu_pd(a2 + m + 4), x1));
            s3_0 = _mm256_add_pd(s3_0, _mm256_mul_pd(_mm256_loadu_pd(a3 + m), x0));
            s3_1 = _mm256_add_pd(s3_1, _mm256_mul_pd(_mm256_loadu_pd(a3 + m + 4), x1));
        }
        y[i + 0] = hsum_2x4_avx2(s0_0, s0_1);
        y[i + 1] = hsum_2x4_avx2(s1_0, s1_1);
        y[i + 2] = hsum_2x4_avx2(s2_0, s2_1);
        y[i + 3] = hsum_2x4_avx2(s3_0, s3_1);
    }
    for (; i < m_rows; ++i) {
        y[i] = dot_8lane_avx2(a + i * lda, x, k);
    }
}

__attribute__((target("avx2")))
static double dot_len_avx2(const double *a, const double *b, size_t n) {
    size_t n8 = n & ~(size_t)7;
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    for (size_t m = 0; m < n8; m += 8) {
        s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_loadu_pd(a + m), _mm256_loadu_pd(b + m)));
        s1 = _mm256_add_pd(s1, _mm256_mul_pd(_mm256_loadu_pd(a + m + 4), _mm256_loadu_pd(b + m + 4)));
    }
    double tmp[8];
    _mm256_storeu_pd(tmp, s0);
    _mm256_storeu_pd(tmp + 4, s1);
    for (size_t m = n8; m < n; ++m) {
        tmp[m & 7] += a[m] * b[m];
    }
    return ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) +
           ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
}

__attribute__((target("avx2")))
static void axpy_avx2(double alpha, const double *x, double *y, size_t n) {
    __m256d va = _mm256_set1_pd(alpha);
    size_t k = 0;
    for (; k + 4 <= n; k += 4) {
        __m256d vy = _mm256_loadu_pd(y + k);
        __m256d vx = _mm256_loadu_pd(x + k);
        _mm256_storeu_pd(y + k, _mm256_add_pd(vy, _mm256_mul_pd(va, vx)));
    }
    for (; k < n; ++k) {
        y[k] += alpha * x[k];
    }
}

__attribute__((target("avx2")))
static void syr2_sym_rows_avx2(
    double *z, size_t ldz, const double *u, const double *e,
    size_t r0, size_t r1, size_t len
) {
    for (size_t i = r0; i < r1; ++i) {
        double *zi = z + i * ldz;
        double ui = u[i];
        double ei = e[i];
        __m256d vui = _mm256_set1_pd(ui);
        __m256d vei = _mm256_set1_pd(ei);
        size_t k = 0;
        for (; k + 4 <= len; k += 4) {
            __m256d vz = _mm256_loadu_pd(zi + k);
            __m256d ve = _mm256_loadu_pd(e + k);
            __m256d vu = _mm256_loadu_pd(u + k);
            __m256d t = _mm256_add_pd(_mm256_mul_pd(vui, ve), _mm256_mul_pd(vei, vu));
            _mm256_storeu_pd(zi + k, _mm256_sub_pd(vz, t));
        }
        for (; k < len; ++k) {
            zi[k] -= ui * e[k] + ei * u[k];
        }
    }
}

__attribute__((target("avx2")))
static void givens_pair_avx2(double *r0, double *r1, size_t n, double c, double s) {
    __m256d vc = _mm256_set1_pd(c);
    __m256d vs = _mm256_set1_pd(s);
    size_t k = 0;
    for (; k + 4 <= n; k += 4) {
        __m256d vf = _mm256_loadu_pd(r0 + k);
        __m256d vt = _mm256_loadu_pd(r1 + k);
        __m256d n0 = _mm256_sub_pd(_mm256_mul_pd(vc, vf), _mm256_mul_pd(vs, vt));
        __m256d n1 = _mm256_add_pd(_mm256_mul_pd(vs, vf), _mm256_mul_pd(vc, vt));
        _mm256_storeu_pd(r0 + k, n0);
        _mm256_storeu_pd(r1 + k, n1);
    }
    for (; k < n; ++k) {
        double f = r0[k];
        double t = r1[k];
        r0[k] = c * f - s * t;
        r1[k] = s * f + c * t;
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

/* ---- Scalar fallbacks for eigensolver / Lanczos kernels ---- */
static void gemv_scalar(
    const double *a, size_t lda, const double *x,
    size_t m_rows, size_t k, double *y
) {
    for (size_t i = 0; i < m_rows; ++i) {
        y[i] = dot_8lane_scalar(a + i * lda, x, k);
    }
}

static double dot_len_scalar(const double *a, const double *b, size_t n) {
    double s[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (size_t m = 0; m < n; ++m) {
        s[m & 7] += a[m] * b[m];
    }
    return ((s[0] + s[1]) + (s[2] + s[3])) +
           ((s[4] + s[5]) + (s[6] + s[7]));
}

static void axpy_scalar(double alpha, const double *x, double *y, size_t n) {
    for (size_t k = 0; k < n; ++k) {
        y[k] += alpha * x[k];
    }
}

static void syr2_sym_rows_scalar(
    double *z, size_t ldz, const double *u, const double *e,
    size_t r0, size_t r1, size_t len
) {
    for (size_t i = r0; i < r1; ++i) {
        double *zi = z + i * ldz;
        double ui = u[i];
        double ei = e[i];
        for (size_t k = 0; k < len; ++k) {
            zi[k] -= ui * e[k] + ei * u[k];
        }
    }
}

static void givens_pair_scalar(double *r0, double *r1, size_t n, double c, double s) {
    for (size_t k = 0; k < n; ++k) {
        double f = r0[k];
        double t = r1[k];
        r0[k] = c * f - s * t;
        r1[k] = s * f + c * t;
    }
}

void gcta_gemv_f64(
    const double *a, size_t lda, const double *x,
    size_t m_rows, size_t k, double *y, int simd_level
) {
    int level = gcta_simd_resolve(simd_level);
#if GCTA_X86_64
    if (level == GCTA_SIMD_AVX512) {
        gemv_avx512(a, lda, x, m_rows, k, y);
        return;
    }
    if (level == GCTA_SIMD_AVX2) {
        gemv_avx2(a, lda, x, m_rows, k, y);
        return;
    }
#else
    (void)level;
#endif
    gemv_scalar(a, lda, x, m_rows, k, y);
}

double gcta_dot_f64_len(const double *a, const double *b, size_t n, int simd_level) {
    int level = gcta_simd_resolve(simd_level);
#if GCTA_X86_64
    if (level == GCTA_SIMD_AVX512) {
        return dot_len_avx512(a, b, n);
    }
    if (level == GCTA_SIMD_AVX2) {
        return dot_len_avx2(a, b, n);
    }
#else
    (void)level;
#endif
    return dot_len_scalar(a, b, n);
}

void gcta_axpy_f64(double alpha, const double *x, double *y, size_t n, int simd_level) {
    int level = gcta_simd_resolve(simd_level);
#if GCTA_X86_64
    if (level == GCTA_SIMD_AVX512) {
        axpy_avx512(alpha, x, y, n);
        return;
    }
    if (level == GCTA_SIMD_AVX2) {
        axpy_avx2(alpha, x, y, n);
        return;
    }
#else
    (void)level;
#endif
    axpy_scalar(alpha, x, y, n);
}

void gcta_syr2_sym_rows_f64(
    double *z, size_t ldz, const double *u, const double *e,
    size_t r0, size_t r1, size_t len, int simd_level
) {
    int level = gcta_simd_resolve(simd_level);
#if GCTA_X86_64
    if (level == GCTA_SIMD_AVX512) {
        syr2_sym_rows_avx512(z, ldz, u, e, r0, r1, len);
        return;
    }
    if (level == GCTA_SIMD_AVX2) {
        syr2_sym_rows_avx2(z, ldz, u, e, r0, r1, len);
        return;
    }
#else
    (void)level;
#endif
    syr2_sym_rows_scalar(z, ldz, u, e, r0, r1, len);
}

void gcta_givens_pair_f64(
    double *r0, double *r1, size_t n, double c, double s, int simd_level
) {
    int level = gcta_simd_resolve(simd_level);
#if GCTA_X86_64
    if (level == GCTA_SIMD_AVX512) {
        givens_pair_avx512(r0, r1, n, c, s);
        return;
    }
    if (level == GCTA_SIMD_AVX2) {
        givens_pair_avx2(r0, r1, n, c, s);
        return;
    }
#else
    (void)level;
#endif
    givens_pair_scalar(r0, r1, n, c, s);
}
