/* Isolated AVX2+FMA lock-free kernels (runtime CPUID gated). */
#include "alphasurf_cpu_kernels.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

static inline double hsum256_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(lo, lo);
    return _mm_cvtsd_f64(_mm_add_sd(lo, sh));
}

/* ============================================================================
 * Lock-free Register-Blocked FP32 GEMM (4x16 microkernel, fused bias)
 * ============================================================================ */

void alphasurf_cpu_avx2_sgemm_nn_bias(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    const float *bias,
    float *C, int ldc
) {
    for (int m = 0; m < M; m++) {
        float *cr = C + (size_t)m * ldc;
        if (bias) memcpy(cr, bias, (size_t)N * sizeof(float));
        else memset(cr, 0, (size_t)N * sizeof(float));
    }
    const int K_BLK = 128;
    const int N_BLK = 128;
    for (int n_blk = 0; n_blk < N; n_blk += N_BLK) {
        int n_end = (n_blk + N_BLK < N) ? (n_blk + N_BLK) : N;
        for (int k_blk = 0; k_blk < K; k_blk += K_BLK) {
            int k_end = (k_blk + K_BLK < K) ? (k_blk + K_BLK) : K;
            int m = 0;
            for (; m + 3 < M; m += 4) {
                const float *a0 = A + (size_t)(m + 0) * lda;
                const float *a1 = A + (size_t)(m + 1) * lda;
                const float *a2 = A + (size_t)(m + 2) * lda;
                const float *a3 = A + (size_t)(m + 3) * lda;
                int n = n_blk;
                for (; n + 15 < n_end; n += 16) {
                    float *c0 = C + (size_t)(m + 0) * ldc + n;
                    float *c1 = C + (size_t)(m + 1) * ldc + n;
                    float *c2 = C + (size_t)(m + 2) * ldc + n;
                    float *c3 = C + (size_t)(m + 3) * ldc + n;
                    __m256 r00 = _mm256_loadu_ps(c0); __m256 r01 = _mm256_loadu_ps(c0 + 8);
                    __m256 r10 = _mm256_loadu_ps(c1); __m256 r11 = _mm256_loadu_ps(c1 + 8);
                    __m256 r20 = _mm256_loadu_ps(c2); __m256 r21 = _mm256_loadu_ps(c2 + 8);
                    __m256 r30 = _mm256_loadu_ps(c3); __m256 r31 = _mm256_loadu_ps(c3 + 8);
                    for (int k = k_blk; k < k_end; k++) {
                        const float *bk = B + (size_t)k * ldb + n;
                        __m256 b0 = _mm256_loadu_ps(bk);
                        __m256 b1 = _mm256_loadu_ps(bk + 8);
                        __m256 v0 = _mm256_set1_ps(a0[k]);
                        __m256 v1 = _mm256_set1_ps(a1[k]);
                        __m256 v2 = _mm256_set1_ps(a2[k]);
                        __m256 v3 = _mm256_set1_ps(a3[k]);
                        r00 = _mm256_fmadd_ps(v0, b0, r00); r01 = _mm256_fmadd_ps(v0, b1, r01);
                        r10 = _mm256_fmadd_ps(v1, b0, r10); r11 = _mm256_fmadd_ps(v1, b1, r11);
                        r20 = _mm256_fmadd_ps(v2, b0, r20); r21 = _mm256_fmadd_ps(v2, b1, r21);
                        r30 = _mm256_fmadd_ps(v3, b0, r30); r31 = _mm256_fmadd_ps(v3, b1, r31);
                    }
                    _mm256_storeu_ps(c0, r00); _mm256_storeu_ps(c0 + 8, r01);
                    _mm256_storeu_ps(c1, r10); _mm256_storeu_ps(c1 + 8, r11);
                    _mm256_storeu_ps(c2, r20); _mm256_storeu_ps(c2 + 8, r21);
                    _mm256_storeu_ps(c3, r30); _mm256_storeu_ps(c3 + 8, r31);
                }
                for (; n + 7 < n_end; n += 8) {
                    __m256 r0 = _mm256_loadu_ps(C + (size_t)(m + 0) * ldc + n);
                    __m256 r1 = _mm256_loadu_ps(C + (size_t)(m + 1) * ldc + n);
                    __m256 r2 = _mm256_loadu_ps(C + (size_t)(m + 2) * ldc + n);
                    __m256 r3 = _mm256_loadu_ps(C + (size_t)(m + 3) * ldc + n);
                    for (int k = k_blk; k < k_end; k++) {
                        __m256 b0 = _mm256_loadu_ps(B + (size_t)k * ldb + n);
                        r0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), b0, r0);
                        r1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), b0, r1);
                        r2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), b0, r2);
                        r3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), b0, r3);
                    }
                    _mm256_storeu_ps(C + (size_t)(m + 0) * ldc + n, r0);
                    _mm256_storeu_ps(C + (size_t)(m + 1) * ldc + n, r1);
                    _mm256_storeu_ps(C + (size_t)(m + 2) * ldc + n, r2);
                    _mm256_storeu_ps(C + (size_t)(m + 3) * ldc + n, r3);
                }
                for (; n < n_end; n++) {
                    for (int mr = 0; mr < 4; mr++) {
                        float acc = C[(size_t)(m + mr) * ldc + n];
                        const float *am = A + (size_t)(m + mr) * lda;
                        for (int k = k_blk; k < k_end; k++) acc += am[k] * B[(size_t)k * ldb + n];
                        C[(size_t)(m + mr) * ldc + n] = acc;
                    }
                }
            }
            for (; m < M; m++) {
                const float *am = A + (size_t)m * lda;
                int n = n_blk;
                for (; n + 7 < n_end; n += 8) {
                    __m256 r0 = _mm256_loadu_ps(C + (size_t)m * ldc + n);
                    for (int k = k_blk; k < k_end; k++) {
                        r0 = _mm256_fmadd_ps(_mm256_set1_ps(am[k]), _mm256_loadu_ps(B + (size_t)k * ldb + n), r0);
                    }
                    _mm256_storeu_ps(C + (size_t)m * ldc + n, r0);
                }
                for (; n < n_end; n++) {
                    float acc = C[(size_t)m * ldc + n];
                    for (int k = k_blk; k < k_end; k++) acc += am[k] * B[(size_t)k * ldb + n];
                    C[(size_t)m * ldc + n] = acc;
                }
            }
        }
    }
}

void alphasurf_cpu_avx2_sgemm_tn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    for (int m = 0; m < M; m++) memset(C + (size_t)m * ldc, 0, (size_t)N * sizeof(float));
    const int K_BLK = 256;
    for (int k_blk = 0; k_blk < K; k_blk += K_BLK) {
        int k_end = (k_blk + K_BLK < K) ? (k_blk + K_BLK) : K;
        int m = 0;
        for (; m + 3 < M; m += 4) {
            int n = 0;
            for (; n + 15 < N; n += 16) {
                float *c0 = C + (size_t)(m + 0) * ldc + n;
                float *c1 = C + (size_t)(m + 1) * ldc + n;
                float *c2 = C + (size_t)(m + 2) * ldc + n;
                float *c3 = C + (size_t)(m + 3) * ldc + n;
                __m256 r00 = _mm256_loadu_ps(c0); __m256 r01 = _mm256_loadu_ps(c0 + 8);
                __m256 r10 = _mm256_loadu_ps(c1); __m256 r11 = _mm256_loadu_ps(c1 + 8);
                __m256 r20 = _mm256_loadu_ps(c2); __m256 r21 = _mm256_loadu_ps(c2 + 8);
                __m256 r30 = _mm256_loadu_ps(c3); __m256 r31 = _mm256_loadu_ps(c3 + 8);
                for (int k = k_blk; k < k_end; k++) {
                    const float *ak = A + (size_t)k * lda + m;
                    const float *bk = B + (size_t)k * ldb + n;
                    __m256 b0 = _mm256_loadu_ps(bk);
                    __m256 b1 = _mm256_loadu_ps(bk + 8);
                    __m256 v0 = _mm256_set1_ps(ak[0]);
                    __m256 v1 = _mm256_set1_ps(ak[1]);
                    __m256 v2 = _mm256_set1_ps(ak[2]);
                    __m256 v3 = _mm256_set1_ps(ak[3]);
                    r00 = _mm256_fmadd_ps(v0, b0, r00); r01 = _mm256_fmadd_ps(v0, b1, r01);
                    r10 = _mm256_fmadd_ps(v1, b0, r10); r11 = _mm256_fmadd_ps(v1, b1, r11);
                    r20 = _mm256_fmadd_ps(v2, b0, r20); r21 = _mm256_fmadd_ps(v2, b1, r21);
                    r30 = _mm256_fmadd_ps(v3, b0, r30); r31 = _mm256_fmadd_ps(v3, b1, r31);
                }
                _mm256_storeu_ps(c0, r00); _mm256_storeu_ps(c0 + 8, r01);
                _mm256_storeu_ps(c1, r10); _mm256_storeu_ps(c1 + 8, r11);
                _mm256_storeu_ps(c2, r20); _mm256_storeu_ps(c2 + 8, r21);
                _mm256_storeu_ps(c3, r30); _mm256_storeu_ps(c3 + 8, r31);
            }
            for (; n < N; n++) {
                for (int mr = 0; mr < 4; mr++) {
                    float acc = C[(size_t)(m + mr) * ldc + n];
                    for (int k = k_blk; k < k_end; k++) acc += A[(size_t)k * lda + (m + mr)] * B[(size_t)k * ldb + n];
                    C[(size_t)(m + mr) * ldc + n] = acc;
                }
            }
        }
        for (; m < M; m++) {
            int n = 0;
            for (; n + 7 < N; n += 8) {
                __m256 r0 = _mm256_loadu_ps(C + (size_t)m * ldc + n);
                for (int k = k_blk; k < k_end; k++) {
                    r0 = _mm256_fmadd_ps(_mm256_set1_ps(A[(size_t)k * lda + m]), _mm256_loadu_ps(B + (size_t)k * ldb + n), r0);
                }
                _mm256_storeu_ps(C + (size_t)m * ldc + n, r0);
            }
            for (; n < N; n++) {
                float acc = C[(size_t)m * ldc + n];
                for (int k = k_blk; k < k_end; k++) acc += A[(size_t)k * lda + m] * B[(size_t)k * ldb + n];
                C[(size_t)m * ldc + n] = acc;
            }
        }
    }
}

void alphasurf_cpu_avx2_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    for (int m = 0; m < M; m++) {
        const float *ar = A + (size_t)m * lda;
        float *cr = C + (size_t)m * ldc;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const float *b0 = B + (size_t)(n + 0) * ldb;
            const float *b1 = B + (size_t)(n + 1) * ldb;
            const float *b2 = B + (size_t)(n + 2) * ldb;
            const float *b3 = B + (size_t)(n + 3) * ldb;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 av = _mm256_loadu_ps(ar + k);
                s0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b0 + k), s0);
                s1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b1 + k), s1);
                s2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b2 + k), s2);
                s3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b3 + k), s3);
            }
            float r0 = hsum256_ps(s0), r1 = hsum256_ps(s1), r2 = hsum256_ps(s2), r3 = hsum256_ps(s3);
            for (; k < K; k++) {
                float av = ar[k];
                r0 += av * b0[k]; r1 += av * b1[k]; r2 += av * b2[k]; r3 += av * b3[k];
            }
            cr[n + 0] = r0; cr[n + 1] = r1; cr[n + 2] = r2; cr[n + 3] = r3;
        }
        for (; n < N; n++) {
            const float *br = B + (size_t)n * ldb;
            __m256 s = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(ar + k), _mm256_loadu_ps(br + k), s);
            float r = hsum256_ps(s);
            for (; k < K; k++) r += ar[k] * br[k];
            cr[n] = r;
        }
    }
}

void alphasurf_cpu_avx2_dgemm_nn(
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc
) {
    for (int m = 0; m < M; m++) {
        double *cr = C + (size_t)m * ldc;
        if (beta == 0.0) memset(cr, 0, (size_t)N * sizeof(double));
        else if (beta != 1.0) { for (int n = 0; n < N; n++) cr[n] *= beta; }
    }
    const int N_BLK = 128;
    for (int n_blk = 0; n_blk < N; n_blk += N_BLK) {
        int n_end = (n_blk + N_BLK < N) ? (n_blk + N_BLK) : N;
        int m = 0;
        for (; m + 3 < M; m += 4) {
            const double *a0 = A + (size_t)(m + 0) * lda;
            const double *a1 = A + (size_t)(m + 1) * lda;
            const double *a2 = A + (size_t)(m + 2) * lda;
            const double *a3 = A + (size_t)(m + 3) * lda;
            int n = n_blk;
            for (; n + 7 < n_end; n += 8) {
                double *c0 = C + (size_t)(m + 0) * ldc + n;
                double *c1 = C + (size_t)(m + 1) * ldc + n;
                double *c2 = C + (size_t)(m + 2) * ldc + n;
                double *c3 = C + (size_t)(m + 3) * ldc + n;
                __m256d r00 = _mm256_loadu_pd(c0); __m256d r01 = _mm256_loadu_pd(c0 + 4);
                __m256d r10 = _mm256_loadu_pd(c1); __m256d r11 = _mm256_loadu_pd(c1 + 4);
                __m256d r20 = _mm256_loadu_pd(c2); __m256d r21 = _mm256_loadu_pd(c2 + 4);
                __m256d r30 = _mm256_loadu_pd(c3); __m256d r31 = _mm256_loadu_pd(c3 + 4);
                for (int k = 0; k < K; k++) {
                    const double *bk = B + (size_t)k * ldb + n;
                    __m256d b0 = _mm256_loadu_pd(bk);
                    __m256d b1 = _mm256_loadu_pd(bk + 4);
                    __m256d v0 = _mm256_set1_pd(alpha * a0[k]);
                    __m256d v1 = _mm256_set1_pd(alpha * a1[k]);
                    __m256d v2 = _mm256_set1_pd(alpha * a2[k]);
                    __m256d v3 = _mm256_set1_pd(alpha * a3[k]);
                    r00 = _mm256_fmadd_pd(v0, b0, r00); r01 = _mm256_fmadd_pd(v0, b1, r01);
                    r10 = _mm256_fmadd_pd(v1, b0, r10); r11 = _mm256_fmadd_pd(v1, b1, r11);
                    r20 = _mm256_fmadd_pd(v2, b0, r20); r21 = _mm256_fmadd_pd(v2, b1, r21);
                    r30 = _mm256_fmadd_pd(v3, b0, r30); r31 = _mm256_fmadd_pd(v3, b1, r31);
                }
                _mm256_storeu_pd(c0, r00); _mm256_storeu_pd(c0 + 4, r01);
                _mm256_storeu_pd(c1, r10); _mm256_storeu_pd(c1 + 4, r11);
                _mm256_storeu_pd(c2, r20); _mm256_storeu_pd(c2 + 4, r21);
                _mm256_storeu_pd(c3, r30); _mm256_storeu_pd(c3 + 4, r31);
            }
            for (; n < n_end; n++) {
                for (int mr = 0; mr < 4; mr++) {
                    double acc = C[(size_t)(m + mr) * ldc + n];
                    const double *am = A + (size_t)(m + mr) * lda;
                    for (int k = 0; k < K; k++) acc += alpha * am[k] * B[(size_t)k * ldb + n];
                    C[(size_t)(m + mr) * ldc + n] = acc;
                }
            }
        }
        for (; m < M; m++) {
            const double *am = A + (size_t)m * lda;
            int n = n_blk;
            for (; n + 3 < n_end; n += 4) {
                __m256d r0 = _mm256_loadu_pd(C + (size_t)m * ldc + n);
                for (int k = 0; k < K; k++) {
                    r0 = _mm256_fmadd_pd(_mm256_set1_pd(alpha * am[k]), _mm256_loadu_pd(B + (size_t)k * ldb + n), r0);
                }
                _mm256_storeu_pd(C + (size_t)m * ldc + n, r0);
            }
            for (; n < n_end; n++) {
                double acc = C[(size_t)m * ldc + n];
                for (int k = 0; k < K; k++) acc += alpha * am[k] * B[(size_t)k * ldb + n];
                C[(size_t)m * ldc + n] = acc;
            }
        }
    }
}

void alphasurf_cpu_avx2_dgemm_tn(
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc
) {
    for (int m = 0; m < M; m++) {
        double *cr = C + (size_t)m * ldc;
        if (beta == 0.0) memset(cr, 0, (size_t)N * sizeof(double));
        else if (beta != 1.0) { for (int n = 0; n < N; n++) cr[n] *= beta; }
    }
    for (int k = 0; k < K; k++) {
        const double *ak = A + (size_t)k * lda;
        const double *bk = B + (size_t)k * ldb;
        for (int m = 0; m < M; m++) {
            double aik = alpha * ak[m];
            if (aik == 0.0) continue;
            __m256d av = _mm256_set1_pd(aik);
            double *cr = C + (size_t)m * ldc;
            int n = 0;
            for (; n + 7 < N; n += 8) {
                __m256d c0 = _mm256_loadu_pd(cr + n);
                __m256d c1 = _mm256_loadu_pd(cr + n + 4);
                c0 = _mm256_fmadd_pd(av, _mm256_loadu_pd(bk + n), c0);
                c1 = _mm256_fmadd_pd(av, _mm256_loadu_pd(bk + n + 4), c1);
                _mm256_storeu_pd(cr + n, c0);
                _mm256_storeu_pd(cr + n + 4, c1);
            }
            for (; n + 3 < N; n += 4) {
                __m256d c0 = _mm256_loadu_pd(cr + n);
                c0 = _mm256_fmadd_pd(av, _mm256_loadu_pd(bk + n), c0);
                _mm256_storeu_pd(cr + n, c0);
            }
            for (; n < N; n++) cr[n] += aik * bk[n];
        }
    }
}

void alphasurf_cpu_avx2_dgemv_n(
    int M, int N,
    double alpha, const double *A, int lda,
    const double *x, double beta, double *y
) {
    int i = 0;
    for (; i + 3 < M; i += 4) {
        const double *a0 = A + (size_t)(i + 0) * lda;
        const double *a1 = A + (size_t)(i + 1) * lda;
        const double *a2 = A + (size_t)(i + 2) * lda;
        const double *a3 = A + (size_t)(i + 3) * lda;
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
        int j = 0;
        for (; j + 3 < N; j += 4) {
            __m256d xv = _mm256_loadu_pd(x + j);
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + j), xv, s0);
            s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + j), xv, s1);
            s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + j), xv, s2);
            s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + j), xv, s3);
        }
        double d0 = hsum256_pd(s0), d1 = hsum256_pd(s1), d2 = hsum256_pd(s2), d3 = hsum256_pd(s3);
        for (; j < N; j++) {
            double xv = x[j];
            d0 += a0[j] * xv; d1 += a1[j] * xv; d2 += a2[j] * xv; d3 += a3[j] * xv;
        }
        if (beta == 0.0) {
            y[i + 0] = alpha * d0; y[i + 1] = alpha * d1;
            y[i + 2] = alpha * d2; y[i + 3] = alpha * d3;
        } else {
            y[i + 0] = beta * y[i + 0] + alpha * d0; y[i + 1] = beta * y[i + 1] + alpha * d1;
            y[i + 2] = beta * y[i + 2] + alpha * d2; y[i + 3] = beta * y[i + 3] + alpha * d3;
        }
    }
    for (; i < M; i++) {
        const double *a0 = A + (size_t)i * lda;
        __m256d s0 = _mm256_setzero_pd();
        int j = 0;
        for (; j + 3 < N; j += 4) s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + j), _mm256_loadu_pd(x + j), s0);
        double d0 = hsum256_pd(s0);
        for (; j < N; j++) d0 += a0[j] * x[j];
        y[i] = (beta == 0.0) ? (alpha * d0) : (beta * y[i] + alpha * d0);
    }
}

void alphasurf_cpu_avx2_dgemv_t(
    int M, int N,
    double alpha, const double *A, int lda,
    const double *x, double beta, double *y
) {
    if (beta == 0.0) memset(y, 0, (size_t)N * sizeof(double));
    else if (beta != 1.0) {
        __m256d bv = _mm256_set1_pd(beta);
        int j = 0;
        for (; j + 3 < N; j += 4) _mm256_storeu_pd(y + j, _mm256_mul_pd(_mm256_loadu_pd(y + j), bv));
        for (; j < N; j++) y[j] *= beta;
    }
    int i = 0;
    for (; i + 3 < M; i += 4) {
        double c0 = alpha * x[i + 0], c1 = alpha * x[i + 1], c2 = alpha * x[i + 2], c3 = alpha * x[i + 3];
        __m256d v0 = _mm256_set1_pd(c0), v1 = _mm256_set1_pd(c1), v2 = _mm256_set1_pd(c2), v3 = _mm256_set1_pd(c3);
        const double *a0 = A + (size_t)(i + 0) * lda;
        const double *a1 = A + (size_t)(i + 1) * lda;
        const double *a2 = A + (size_t)(i + 2) * lda;
        const double *a3 = A + (size_t)(i + 3) * lda;
        int j = 0;
        for (; j + 3 < N; j += 4) {
            __m256d yv = _mm256_loadu_pd(y + j);
            yv = _mm256_fmadd_pd(v0, _mm256_loadu_pd(a0 + j), yv);
            yv = _mm256_fmadd_pd(v1, _mm256_loadu_pd(a1 + j), yv);
            yv = _mm256_fmadd_pd(v2, _mm256_loadu_pd(a2 + j), yv);
            yv = _mm256_fmadd_pd(v3, _mm256_loadu_pd(a3 + j), yv);
            _mm256_storeu_pd(y + j, yv);
        }
        for (; j < N; j++) y[j] += c0 * a0[j] + c1 * a1[j] + c2 * a2[j] + c3 * a3[j];
    }
    for (; i < M; i++) {
        double c0 = alpha * x[i];
        if (c0 == 0.0) continue;
        __m256d v0 = _mm256_set1_pd(c0);
        const double *a0 = A + (size_t)i * lda;
        int j = 0;
        for (; j + 3 < N; j += 4) {
            __m256d yv = _mm256_loadu_pd(y + j);
            yv = _mm256_fmadd_pd(v0, _mm256_loadu_pd(a0 + j), yv);
            _mm256_storeu_pd(y + j, yv);
        }
        for (; j < N; j++) y[j] += c0 * a0[j];
    }
}

void alphasurf_cpu_avx2_gelu_f32(float *x, size_t n) {
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.70710678118654752440f);
    const __m256 p_coef    = _mm256_set1_ps(0.3275911f);
    const __m256 a1        = _mm256_set1_ps(0.254829592f);
    const __m256 a2        = _mm256_set1_ps(-0.284496736f);
    const __m256 a3        = _mm256_set1_ps(1.421413741f);
    const __m256 a4        = _mm256_set1_ps(-1.453152027f);
    const __m256 a5        = _mm256_set1_ps(1.061405429f);
    const __m256 one       = _mm256_set1_ps(1.0f);
    const __m256 half      = _mm256_set1_ps(0.5f);
    const __m256 zero      = _mm256_setzero_ps();
    const __m256 neg20     = _mm256_set1_ps(-20.0f);
    const __m256 a_cap     = _mm256_set1_ps(5.5f);
    const __m256 log2e     = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi    = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo    = _mm256_set1_ps(1.428606765330187045e-6f);
    const __m256 c2        = _mm256_set1_ps(0.5f);
    const __m256 c3        = _mm256_set1_ps(0.1666666716337204f);
    const __m256 c4        = _mm256_set1_ps(0.0416666679084301f);
    const __m256 c5        = _mm256_set1_ps(0.008333333767950535f);
    const __m256 c6        = _mm256_set1_ps(0.0013888889225199819f);
    const __m256i bias127  = _mm256_set1_epi32(127);
    const __m256 abs_mask  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));

    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 zv = _mm256_mul_ps(xv, inv_sqrt2);
        __m256 av = _mm256_and_ps(zv, abs_mask);

        __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(p_coef, av, one));
        __m256 poly = _mm256_fmadd_ps(a5, t, a4);
        poly = _mm256_fmadd_ps(poly, t, a3);
        poly = _mm256_fmadd_ps(poly, t, a2);
        poly = _mm256_fmadd_ps(poly, t, a1);
        poly = _mm256_mul_ps(poly, t);

        __m256 u = _mm256_max_ps(_mm256_sub_ps(zero, _mm256_mul_ps(av, av)), neg20);
        __m256 kf = _mm256_round_ps(_mm256_mul_ps(u, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, u);
        r = _mm256_fnmadd_ps(kf, ln2_lo, r);
        __m256 er = _mm256_fmadd_ps(c6, r, c5);
        er = _mm256_fmadd_ps(er, r, c4);
        er = _mm256_fmadd_ps(er, r, c3);
        er = _mm256_fmadd_ps(er, r, c2);
        er = _mm256_fmadd_ps(er, r, one);
        er = _mm256_fmadd_ps(er, r, one);
        __m256i ki = _mm256_cvtps_epi32(kf);
        __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, bias127), 23));
        __m256 q = _mm256_mul_ps(poly, _mm256_mul_ps(er, pow2k));
        __m256 in_range = _mm256_cmp_ps(av, a_cap, _CMP_LT_OQ);
        q = _mm256_and_ps(q, in_range);

        __m256 hq = _mm256_mul_ps(half, q);
        __m256 pos_mask = _mm256_cmp_ps(xv, zero, _CMP_GE_OQ);
        __m256 factor = _mm256_blendv_ps(hq, _mm256_sub_ps(one, hq), pos_mask);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(xv, factor));
    }
    for (; i < n; i++) {
        double v = (double)x[i];
        x[i] = (float)(0.5 * v * (1.0 + erf(v * 0.70710678118654752440)));
    }
}

void alphasurf_cpu_avx2_layernorm_f32(
    int N, int D,
    const float *x, const float *delta,
    const float *weight, const float *bias,
    float *out
) {
    const double inv_d = 1.0 / (double)D;
    for (int r = 0; r < N; r++) {
        const float *xr = x + (size_t)r * D;
        const float *dr = delta ? (delta + (size_t)r * D) : NULL;
        float *orow = out + (size_t)r * D;
        __m256d sum_v = _mm256_setzero_pd();
        int d = 0;
        if (dr) {
            for (; d + 7 < D; d += 8) {
                __m256 xv = _mm256_add_ps(_mm256_loadu_ps(xr + d), _mm256_loadu_ps(dr + d));
                _mm256_storeu_ps(orow + d, xv);
                sum_v = _mm256_add_pd(sum_v, _mm256_cvtps_pd(_mm256_castps256_ps128(xv)));
                sum_v = _mm256_add_pd(sum_v, _mm256_cvtps_pd(_mm256_extractf128_ps(xv, 1)));
            }
        } else {
            for (; d + 7 < D; d += 8) {
                __m256 xv = _mm256_loadu_ps(xr + d);
                sum_v = _mm256_add_pd(sum_v, _mm256_cvtps_pd(_mm256_castps256_ps128(xv)));
                sum_v = _mm256_add_pd(sum_v, _mm256_cvtps_pd(_mm256_extractf128_ps(xv, 1)));
            }
        }
        double sum = hsum256_pd(sum_v);
        for (; d < D; d++) {
            double v = dr ? ((double)xr[d] + (double)dr[d]) : (double)xr[d];
            if (dr) orow[d] = (float)v;
            sum += v;
        }
        double mu = sum * inv_d;
        __m256d mu_v = _mm256_set1_pd(mu);
        __m256d var_v = _mm256_setzero_pd();
        const float *src = dr ? orow : xr;
        d = 0;
        for (; d + 7 < D; d += 8) {
            __m256 xv = _mm256_loadu_ps(src + d);
            __m256d lo = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(xv)), mu_v);
            __m256d hi = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(xv, 1)), mu_v);
            var_v = _mm256_fmadd_pd(lo, lo, var_v);
            var_v = _mm256_fmadd_pd(hi, hi, var_v);
        }
        double var = hsum256_pd(var_v);
        for (; d < D; d++) { double diff = (double)src[d] - mu; var += diff * diff; }
        float inv_std = (float)(1.0 / sqrt(var * inv_d + 1e-5));
        __m256 vmu = _mm256_set1_ps((float)mu);
        __m256 vis = _mm256_set1_ps(inv_std);
        d = 0;
        for (; d + 7 < D; d += 8) {
            __m256 norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(src + d), vmu), vis);
            _mm256_storeu_ps(orow + d, _mm256_fmadd_ps(norm, _mm256_loadu_ps(weight + d), _mm256_loadu_ps(bias + d)));
        }
        for (; d < D; d++) orow[d] = (float)(((double)src[d] - mu) * (double)inv_std) * weight[d] + bias[d];
    }
}

void alphasurf_cpu_avx2_edge_grad_concat_f32(
    int N, int D,
    const float *features, const float *diffused,
    const int32_t *grad_ptr, const int32_t *grad_nbr,
    const float *grad_inv_deg, float *cat_out
) {
    const int D3 = D * 3;
    const __m256 eps = _mm256_set1_ps(1e-8f);
    for (int v = 0; v < N; v++) {
        const float *fv = features + (size_t)v * D;
        const float *dv = diffused + (size_t)v * D;
        float *out_f = cat_out + (size_t)v * D3;
        float *out_d = out_f + D;
        float *out_g = out_d + D;
        memcpy(out_f, fv, (size_t)D * sizeof(float));
        memcpy(out_d, dv, (size_t)D * sizeof(float));
        int p0 = grad_ptr[v], p1 = grad_ptr[v + 1];
        if (p0 == p1) { memset(out_g, 0, (size_t)D * sizeof(float)); continue; }
        memset(out_g, 0, (size_t)D * sizeof(float));
        for (int p = p0; p < p1; p++) {
            const float *du = diffused + (size_t)grad_nbr[p] * D;
            int c = 0;
            for (; c + 7 < D; c += 8) {
                __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(dv + c), _mm256_loadu_ps(du + c));
                _mm256_storeu_ps(out_g + c, _mm256_fmadd_ps(diff, diff, _mm256_loadu_ps(out_g + c)));
            }
            for (; c < D; c++) { float diff = dv[c] - du[c]; out_g[c] += diff * diff; }
        }
        float inv_deg = grad_inv_deg[v];
        __m256 id = _mm256_set1_ps(inv_deg);
        int c = 0;
        for (; c + 7 < D; c += 8) {
            _mm256_storeu_ps(out_g + c, _mm256_sqrt_ps(_mm256_fmadd_ps(_mm256_loadu_ps(out_g + c), id, eps)));
        }
        for (; c < D; c++) out_g[c] = sqrtf(out_g[c] * inv_deg + 1e-8f);
    }
}
