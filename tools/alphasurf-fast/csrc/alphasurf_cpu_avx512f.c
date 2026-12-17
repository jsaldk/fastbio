/* Isolated AVX-512F+FMA lock-free kernels (runtime CPUID gated). */
#include "alphasurf_cpu_kernels.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

/* ============================================================================
 * Lock-free Register-Blocked FP32 GEMM (6x32 microkernel, fused bias)
 * C[M, N] = A[M, K] @ B[K, N] + (bias ? bias[N] : 0)
 * ============================================================================ */

void alphasurf_cpu_avx512f_sgemm_nn_bias(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    const float *bias,
    float *C, int ldc
) {
    /* Initialize C with bias (or zero) */
    for (int m = 0; m < M; m++) {
        float *cr = C + (size_t)m * ldc;
        if (bias) {
            memcpy(cr, bias, (size_t)N * sizeof(float));
        } else {
            memset(cr, 0, (size_t)N * sizeof(float));
        }
    }

    const int K_BLK = 128;
    const int N_BLK = 128;

    for (int n_blk = 0; n_blk < N; n_blk += N_BLK) {
        int n_end = (n_blk + N_BLK < N) ? (n_blk + N_BLK) : N;
        for (int k_blk = 0; k_blk < K; k_blk += K_BLK) {
            int k_end = (k_blk + K_BLK < K) ? (k_blk + K_BLK) : K;

            int m = 0;
            for (; m + 5 < M; m += 6) {
                const float *a0 = A + (size_t)(m + 0) * lda;
                const float *a1 = A + (size_t)(m + 1) * lda;
                const float *a2 = A + (size_t)(m + 2) * lda;
                const float *a3 = A + (size_t)(m + 3) * lda;
                const float *a4 = A + (size_t)(m + 4) * lda;
                const float *a5 = A + (size_t)(m + 5) * lda;

                int n = n_blk;
                for (; n + 31 < n_end; n += 32) {
                    float *c0 = C + (size_t)(m + 0) * ldc + n;
                    float *c1 = C + (size_t)(m + 1) * ldc + n;
                    float *c2 = C + (size_t)(m + 2) * ldc + n;
                    float *c3 = C + (size_t)(m + 3) * ldc + n;
                    float *c4 = C + (size_t)(m + 4) * ldc + n;
                    float *c5 = C + (size_t)(m + 5) * ldc + n;

                    __m512 r00 = _mm512_loadu_ps(c0);      __m512 r01 = _mm512_loadu_ps(c0 + 16);
                    __m512 r10 = _mm512_loadu_ps(c1);      __m512 r11 = _mm512_loadu_ps(c1 + 16);
                    __m512 r20 = _mm512_loadu_ps(c2);      __m512 r21 = _mm512_loadu_ps(c2 + 16);
                    __m512 r30 = _mm512_loadu_ps(c3);      __m512 r31 = _mm512_loadu_ps(c3 + 16);
                    __m512 r40 = _mm512_loadu_ps(c4);      __m512 r41 = _mm512_loadu_ps(c4 + 16);
                    __m512 r50 = _mm512_loadu_ps(c5);      __m512 r51 = _mm512_loadu_ps(c5 + 16);

                    for (int k = k_blk; k < k_end; k++) {
                        const float *bk = B + (size_t)k * ldb + n;
                        __m512 b0 = _mm512_loadu_ps(bk);
                        __m512 b1 = _mm512_loadu_ps(bk + 16);
                        __m512 v0 = _mm512_set1_ps(a0[k]);
                        __m512 v1 = _mm512_set1_ps(a1[k]);
                        __m512 v2 = _mm512_set1_ps(a2[k]);
                        __m512 v3 = _mm512_set1_ps(a3[k]);
                        __m512 v4 = _mm512_set1_ps(a4[k]);
                        __m512 v5 = _mm512_set1_ps(a5[k]);
                        r00 = _mm512_fmadd_ps(v0, b0, r00); r01 = _mm512_fmadd_ps(v0, b1, r01);
                        r10 = _mm512_fmadd_ps(v1, b0, r10); r11 = _mm512_fmadd_ps(v1, b1, r11);
                        r20 = _mm512_fmadd_ps(v2, b0, r20); r21 = _mm512_fmadd_ps(v2, b1, r21);
                        r30 = _mm512_fmadd_ps(v3, b0, r30); r31 = _mm512_fmadd_ps(v3, b1, r31);
                        r40 = _mm512_fmadd_ps(v4, b0, r40); r41 = _mm512_fmadd_ps(v4, b1, r41);
                        r50 = _mm512_fmadd_ps(v5, b0, r50); r51 = _mm512_fmadd_ps(v5, b1, r51);
                    }

                    _mm512_storeu_ps(c0, r00); _mm512_storeu_ps(c0 + 16, r01);
                    _mm512_storeu_ps(c1, r10); _mm512_storeu_ps(c1 + 16, r11);
                    _mm512_storeu_ps(c2, r20); _mm512_storeu_ps(c2 + 16, r21);
                    _mm512_storeu_ps(c3, r30); _mm512_storeu_ps(c3 + 16, r31);
                    _mm512_storeu_ps(c4, r40); _mm512_storeu_ps(c4 + 16, r41);
                    _mm512_storeu_ps(c5, r50); _mm512_storeu_ps(c5 + 16, r51);
                }
                for (; n + 15 < n_end; n += 16) {
                    __m512 r0 = _mm512_loadu_ps(C + (size_t)(m + 0) * ldc + n);
                    __m512 r1 = _mm512_loadu_ps(C + (size_t)(m + 1) * ldc + n);
                    __m512 r2 = _mm512_loadu_ps(C + (size_t)(m + 2) * ldc + n);
                    __m512 r3 = _mm512_loadu_ps(C + (size_t)(m + 3) * ldc + n);
                    __m512 r4 = _mm512_loadu_ps(C + (size_t)(m + 4) * ldc + n);
                    __m512 r5 = _mm512_loadu_ps(C + (size_t)(m + 5) * ldc + n);
                    for (int k = k_blk; k < k_end; k++) {
                        __m512 b0 = _mm512_loadu_ps(B + (size_t)k * ldb + n);
                        r0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]), b0, r0);
                        r1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[k]), b0, r1);
                        r2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[k]), b0, r2);
                        r3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[k]), b0, r3);
                        r4 = _mm512_fmadd_ps(_mm512_set1_ps(a4[k]), b0, r4);
                        r5 = _mm512_fmadd_ps(_mm512_set1_ps(a5[k]), b0, r5);
                    }
                    _mm512_storeu_ps(C + (size_t)(m + 0) * ldc + n, r0);
                    _mm512_storeu_ps(C + (size_t)(m + 1) * ldc + n, r1);
                    _mm512_storeu_ps(C + (size_t)(m + 2) * ldc + n, r2);
                    _mm512_storeu_ps(C + (size_t)(m + 3) * ldc + n, r3);
                    _mm512_storeu_ps(C + (size_t)(m + 4) * ldc + n, r4);
                    _mm512_storeu_ps(C + (size_t)(m + 5) * ldc + n, r5);
                }
                for (; n < n_end; n++) {
                    for (int mr = 0; mr < 6; mr++) {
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
                for (; n + 15 < n_end; n += 16) {
                    __m512 r0 = _mm512_loadu_ps(C + (size_t)m * ldc + n);
                    for (int k = k_blk; k < k_end; k++) {
                        r0 = _mm512_fmadd_ps(_mm512_set1_ps(am[k]), _mm512_loadu_ps(B + (size_t)k * ldb + n), r0);
                    }
                    _mm512_storeu_ps(C + (size_t)m * ldc + n, r0);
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

/* C[M, N] = A[K, M]^T @ B[K, N] (4x32 register-blocked, K-tiled) */
void alphasurf_cpu_avx512f_sgemm_tn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    for (int m = 0; m < M; m++) {
        memset(C + (size_t)m * ldc, 0, (size_t)N * sizeof(float));
    }
    const int K_BLK = 256;
    for (int k_blk = 0; k_blk < K; k_blk += K_BLK) {
        int k_end = (k_blk + K_BLK < K) ? (k_blk + K_BLK) : K;
        int m = 0;
        for (; m + 3 < M; m += 4) {
            int n = 0;
            for (; n + 31 < N; n += 32) {
                float *c0 = C + (size_t)(m + 0) * ldc + n;
                float *c1 = C + (size_t)(m + 1) * ldc + n;
                float *c2 = C + (size_t)(m + 2) * ldc + n;
                float *c3 = C + (size_t)(m + 3) * ldc + n;
                __m512 r00 = _mm512_loadu_ps(c0); __m512 r01 = _mm512_loadu_ps(c0 + 16);
                __m512 r10 = _mm512_loadu_ps(c1); __m512 r11 = _mm512_loadu_ps(c1 + 16);
                __m512 r20 = _mm512_loadu_ps(c2); __m512 r21 = _mm512_loadu_ps(c2 + 16);
                __m512 r30 = _mm512_loadu_ps(c3); __m512 r31 = _mm512_loadu_ps(c3 + 16);
                for (int k = k_blk; k < k_end; k++) {
                    const float *ak = A + (size_t)k * lda + m;
                    const float *bk = B + (size_t)k * ldb + n;
                    __m512 b0 = _mm512_loadu_ps(bk);
                    __m512 b1 = _mm512_loadu_ps(bk + 16);
                    __m512 v0 = _mm512_set1_ps(ak[0]);
                    __m512 v1 = _mm512_set1_ps(ak[1]);
                    __m512 v2 = _mm512_set1_ps(ak[2]);
                    __m512 v3 = _mm512_set1_ps(ak[3]);
                    r00 = _mm512_fmadd_ps(v0, b0, r00); r01 = _mm512_fmadd_ps(v0, b1, r01);
                    r10 = _mm512_fmadd_ps(v1, b0, r10); r11 = _mm512_fmadd_ps(v1, b1, r11);
                    r20 = _mm512_fmadd_ps(v2, b0, r20); r21 = _mm512_fmadd_ps(v2, b1, r21);
                    r30 = _mm512_fmadd_ps(v3, b0, r30); r31 = _mm512_fmadd_ps(v3, b1, r31);
                }
                _mm512_storeu_ps(c0, r00); _mm512_storeu_ps(c0 + 16, r01);
                _mm512_storeu_ps(c1, r10); _mm512_storeu_ps(c1 + 16, r11);
                _mm512_storeu_ps(c2, r20); _mm512_storeu_ps(c2 + 16, r21);
                _mm512_storeu_ps(c3, r30); _mm512_storeu_ps(c3 + 16, r31);
            }
            for (; n < N; n++) {
                for (int mr = 0; mr < 4; mr++) {
                    float acc = C[(size_t)(m + mr) * ldc + n];
                    for (int k = k_blk; k < k_end; k++) {
                        acc += A[(size_t)k * lda + (m + mr)] * B[(size_t)k * ldb + n];
                    }
                    C[(size_t)(m + mr) * ldc + n] = acc;
                }
            }
        }
        for (; m < M; m++) {
            int n = 0;
            for (; n + 15 < N; n += 16) {
                __m512 r0 = _mm512_loadu_ps(C + (size_t)m * ldc + n);
                for (int k = k_blk; k < k_end; k++) {
                    r0 = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)k * lda + m]), _mm512_loadu_ps(B + (size_t)k * ldb + n), r0);
                }
                _mm512_storeu_ps(C + (size_t)m * ldc + n, r0);
            }
            for (; n < N; n++) {
                float acc = C[(size_t)m * ldc + n];
                for (int k = k_blk; k < k_end; k++) acc += A[(size_t)k * lda + m] * B[(size_t)k * ldb + n];
                C[(size_t)m * ldc + n] = acc;
            }
        }
    }
}

void alphasurf_cpu_avx512f_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    int m = 0;
    for (; m + 3 < M; m += 4) {
        const float *a0 = A + (size_t)(m + 0) * lda;
        const float *a1 = A + (size_t)(m + 1) * lda;
        const float *a2 = A + (size_t)(m + 2) * lda;
        const float *a3 = A + (size_t)(m + 3) * lda;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const float *b0 = B + (size_t)(n + 0) * ldb;
            const float *b1 = B + (size_t)(n + 1) * ldb;
            const float *b2 = B + (size_t)(n + 2) * ldb;
            const float *b3 = B + (size_t)(n + 3) * ldb;
            __m512 s00 = _mm512_setzero_ps(), s01 = _mm512_setzero_ps(), s02 = _mm512_setzero_ps(), s03 = _mm512_setzero_ps();
            __m512 s10 = _mm512_setzero_ps(), s11 = _mm512_setzero_ps(), s12 = _mm512_setzero_ps(), s13 = _mm512_setzero_ps();
            __m512 s20 = _mm512_setzero_ps(), s21 = _mm512_setzero_ps(), s22 = _mm512_setzero_ps(), s23 = _mm512_setzero_ps();
            __m512 s30 = _mm512_setzero_ps(), s31 = _mm512_setzero_ps(), s32 = _mm512_setzero_ps(), s33 = _mm512_setzero_ps();
            int k = 0;
            for (; k + 15 < K; k += 16) {
                __m512 vb0 = _mm512_loadu_ps(b0 + k), vb1 = _mm512_loadu_ps(b1 + k);
                __m512 vb2 = _mm512_loadu_ps(b2 + k), vb3 = _mm512_loadu_ps(b3 + k);
                __m512 va0 = _mm512_loadu_ps(a0 + k);
                s00 = _mm512_fmadd_ps(va0, vb0, s00); s01 = _mm512_fmadd_ps(va0, vb1, s01);
                s02 = _mm512_fmadd_ps(va0, vb2, s02); s03 = _mm512_fmadd_ps(va0, vb3, s03);
                __m512 va1 = _mm512_loadu_ps(a1 + k);
                s10 = _mm512_fmadd_ps(va1, vb0, s10); s11 = _mm512_fmadd_ps(va1, vb1, s11);
                s12 = _mm512_fmadd_ps(va1, vb2, s12); s13 = _mm512_fmadd_ps(va1, vb3, s13);
                __m512 va2 = _mm512_loadu_ps(a2 + k);
                s20 = _mm512_fmadd_ps(va2, vb0, s20); s21 = _mm512_fmadd_ps(va2, vb1, s21);
                s22 = _mm512_fmadd_ps(va2, vb2, s22); s23 = _mm512_fmadd_ps(va2, vb3, s23);
                __m512 va3 = _mm512_loadu_ps(a3 + k);
                s30 = _mm512_fmadd_ps(va3, vb0, s30); s31 = _mm512_fmadd_ps(va3, vb1, s31);
                s32 = _mm512_fmadd_ps(va3, vb2, s32); s33 = _mm512_fmadd_ps(va3, vb3, s33);
            }
            float t00 = _mm512_reduce_add_ps(s00), t01 = _mm512_reduce_add_ps(s01), t02 = _mm512_reduce_add_ps(s02), t03 = _mm512_reduce_add_ps(s03);
            float t10 = _mm512_reduce_add_ps(s10), t11 = _mm512_reduce_add_ps(s11), t12 = _mm512_reduce_add_ps(s12), t13 = _mm512_reduce_add_ps(s13);
            float t20 = _mm512_reduce_add_ps(s20), t21 = _mm512_reduce_add_ps(s21), t22 = _mm512_reduce_add_ps(s22), t23 = _mm512_reduce_add_ps(s23);
            float t30 = _mm512_reduce_add_ps(s30), t31 = _mm512_reduce_add_ps(s31), t32 = _mm512_reduce_add_ps(s32), t33 = _mm512_reduce_add_ps(s33);
            for (; k < K; k++) {
                float u0 = a0[k], u1 = a1[k], u2 = a2[k], u3 = a3[k];
                float v0 = b0[k], v1 = b1[k], v2 = b2[k], v3 = b3[k];
                t00 += u0 * v0; t01 += u0 * v1; t02 += u0 * v2; t03 += u0 * v3;
                t10 += u1 * v0; t11 += u1 * v1; t12 += u1 * v2; t13 += u1 * v3;
                t20 += u2 * v0; t21 += u2 * v1; t22 += u2 * v2; t23 += u2 * v3;
                t30 += u3 * v0; t31 += u3 * v1; t32 += u3 * v2; t33 += u3 * v3;
            }
            C[(size_t)(m + 0) * ldc + n + 0] = t00; C[(size_t)(m + 0) * ldc + n + 1] = t01; C[(size_t)(m + 0) * ldc + n + 2] = t02; C[(size_t)(m + 0) * ldc + n + 3] = t03;
            C[(size_t)(m + 1) * ldc + n + 0] = t10; C[(size_t)(m + 1) * ldc + n + 1] = t11; C[(size_t)(m + 1) * ldc + n + 2] = t12; C[(size_t)(m + 1) * ldc + n + 3] = t13;
            C[(size_t)(m + 2) * ldc + n + 0] = t20; C[(size_t)(m + 2) * ldc + n + 1] = t21; C[(size_t)(m + 2) * ldc + n + 2] = t22; C[(size_t)(m + 2) * ldc + n + 3] = t23;
            C[(size_t)(m + 3) * ldc + n + 0] = t30; C[(size_t)(m + 3) * ldc + n + 1] = t31; C[(size_t)(m + 3) * ldc + n + 2] = t32; C[(size_t)(m + 3) * ldc + n + 3] = t33;
        }
        for (; n < N; n++) {
            const float *bn = B + (size_t)n * ldb;
            for (int mr = 0; mr < 4; mr++) {
                const float *am = A + (size_t)(m + mr) * lda;
                __m512 s = _mm512_setzero_ps();
                int k = 0;
                for (; k + 15 < K; k += 16) s = _mm512_fmadd_ps(_mm512_loadu_ps(am + k), _mm512_loadu_ps(bn + k), s);
                float r = _mm512_reduce_add_ps(s);
                for (; k < K; k++) r += am[k] * bn[k];
                C[(size_t)(m + mr) * ldc + n] = r;
            }
        }
    }
    for (; m < M; m++) {
        const float *am = A + (size_t)m * lda;
        for (int n = 0; n < N; n++) {
            const float *bn = B + (size_t)n * ldb;
            __m512 s = _mm512_setzero_ps();
            int k = 0;
            for (; k + 15 < K; k += 16) s = _mm512_fmadd_ps(_mm512_loadu_ps(am + k), _mm512_loadu_ps(bn + k), s);
            float r = _mm512_reduce_add_ps(s);
            for (; k < K; k++) r += am[k] * bn[k];
            C[(size_t)m * ldc + n] = r;
        }
    }
}

/* ============================================================================
 * Lock-free FP64 GEMM & 4-row Unrolled DGEMV (for Thick-Restart Lanczos)
 * ============================================================================ */

void alphasurf_cpu_avx512f_dgemm_nn(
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
    const int N_BLK = 256;
    for (int n_blk = 0; n_blk < N; n_blk += N_BLK) {
        int n_end = (n_blk + N_BLK < N) ? (n_blk + N_BLK) : N;
        int m = 0;
        for (; m + 3 < M; m += 4) {
            const double *a0 = A + (size_t)(m + 0) * lda;
            const double *a1 = A + (size_t)(m + 1) * lda;
            const double *a2 = A + (size_t)(m + 2) * lda;
            const double *a3 = A + (size_t)(m + 3) * lda;
            int n = n_blk;
            for (; n + 15 < n_end; n += 16) {
                double *c0 = C + (size_t)(m + 0) * ldc + n;
                double *c1 = C + (size_t)(m + 1) * ldc + n;
                double *c2 = C + (size_t)(m + 2) * ldc + n;
                double *c3 = C + (size_t)(m + 3) * ldc + n;
                __m512d r00 = _mm512_loadu_pd(c0); __m512d r01 = _mm512_loadu_pd(c0 + 8);
                __m512d r10 = _mm512_loadu_pd(c1); __m512d r11 = _mm512_loadu_pd(c1 + 8);
                __m512d r20 = _mm512_loadu_pd(c2); __m512d r21 = _mm512_loadu_pd(c2 + 8);
                __m512d r30 = _mm512_loadu_pd(c3); __m512d r31 = _mm512_loadu_pd(c3 + 8);
                for (int k = 0; k < K; k++) {
                    const double *bk = B + (size_t)k * ldb + n;
                    __m512d b0 = _mm512_loadu_pd(bk);
                    __m512d b1 = _mm512_loadu_pd(bk + 8);
                    __m512d v0 = _mm512_set1_pd(alpha * a0[k]);
                    __m512d v1 = _mm512_set1_pd(alpha * a1[k]);
                    __m512d v2 = _mm512_set1_pd(alpha * a2[k]);
                    __m512d v3 = _mm512_set1_pd(alpha * a3[k]);
                    r00 = _mm512_fmadd_pd(v0, b0, r00); r01 = _mm512_fmadd_pd(v0, b1, r01);
                    r10 = _mm512_fmadd_pd(v1, b0, r10); r11 = _mm512_fmadd_pd(v1, b1, r11);
                    r20 = _mm512_fmadd_pd(v2, b0, r20); r21 = _mm512_fmadd_pd(v2, b1, r21);
                    r30 = _mm512_fmadd_pd(v3, b0, r30); r31 = _mm512_fmadd_pd(v3, b1, r31);
                }
                _mm512_storeu_pd(c0, r00); _mm512_storeu_pd(c0 + 8, r01);
                _mm512_storeu_pd(c1, r10); _mm512_storeu_pd(c1 + 8, r11);
                _mm512_storeu_pd(c2, r20); _mm512_storeu_pd(c2 + 8, r21);
                _mm512_storeu_pd(c3, r30); _mm512_storeu_pd(c3 + 8, r31);
            }
            for (; n + 7 < n_end; n += 8) {
                __m512d r0 = _mm512_loadu_pd(C + (size_t)(m + 0) * ldc + n);
                __m512d r1 = _mm512_loadu_pd(C + (size_t)(m + 1) * ldc + n);
                __m512d r2 = _mm512_loadu_pd(C + (size_t)(m + 2) * ldc + n);
                __m512d r3 = _mm512_loadu_pd(C + (size_t)(m + 3) * ldc + n);
                for (int k = 0; k < K; k++) {
                    __m512d b0 = _mm512_loadu_pd(B + (size_t)k * ldb + n);
                    r0 = _mm512_fmadd_pd(_mm512_set1_pd(alpha * a0[k]), b0, r0);
                    r1 = _mm512_fmadd_pd(_mm512_set1_pd(alpha * a1[k]), b0, r1);
                    r2 = _mm512_fmadd_pd(_mm512_set1_pd(alpha * a2[k]), b0, r2);
                    r3 = _mm512_fmadd_pd(_mm512_set1_pd(alpha * a3[k]), b0, r3);
                }
                _mm512_storeu_pd(C + (size_t)(m + 0) * ldc + n, r0);
                _mm512_storeu_pd(C + (size_t)(m + 1) * ldc + n, r1);
                _mm512_storeu_pd(C + (size_t)(m + 2) * ldc + n, r2);
                _mm512_storeu_pd(C + (size_t)(m + 3) * ldc + n, r3);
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
            for (; n + 7 < n_end; n += 8) {
                __m512d r0 = _mm512_loadu_pd(C + (size_t)m * ldc + n);
                for (int k = 0; k < K; k++) {
                    r0 = _mm512_fmadd_pd(_mm512_set1_pd(alpha * am[k]), _mm512_loadu_pd(B + (size_t)k * ldb + n), r0);
                }
                _mm512_storeu_pd(C + (size_t)m * ldc + n, r0);
            }
            for (; n < n_end; n++) {
                double acc = C[(size_t)m * ldc + n];
                for (int k = 0; k < K; k++) acc += alpha * am[k] * B[(size_t)k * ldb + n];
                C[(size_t)m * ldc + n] = acc;
            }
        }
    }
}

void alphasurf_cpu_avx512f_dgemm_tn(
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
            __m512d av = _mm512_set1_pd(aik);
            double *cr = C + (size_t)m * ldc;
            int n = 0;
            for (; n + 7 < N; n += 8) {
                __m512d c0 = _mm512_loadu_pd(cr + n);
                c0 = _mm512_fmadd_pd(av, _mm512_loadu_pd(bk + n), c0);
                _mm512_storeu_pd(cr + n, c0);
            }
            for (; n < N; n++) cr[n] += aik * bk[n];
        }
    }
}

/* y[M] = beta * y[M] + alpha * A[M, N] @ x[N] (4-row unrolled) */
void alphasurf_cpu_avx512f_dgemv_n(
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
        __m512d s0 = _mm512_setzero_pd();
        __m512d s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd();
        __m512d s3 = _mm512_setzero_pd();
        int j = 0;
        for (; j + 7 < N; j += 8) {
            __m512d xv = _mm512_loadu_pd(x + j);
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a0 + j), xv, s0);
            s1 = _mm512_fmadd_pd(_mm512_loadu_pd(a1 + j), xv, s1);
            s2 = _mm512_fmadd_pd(_mm512_loadu_pd(a2 + j), xv, s2);
            s3 = _mm512_fmadd_pd(_mm512_loadu_pd(a3 + j), xv, s3);
        }
        double d0 = _mm512_reduce_add_pd(s0);
        double d1 = _mm512_reduce_add_pd(s1);
        double d2 = _mm512_reduce_add_pd(s2);
        double d3 = _mm512_reduce_add_pd(s3);
        for (; j < N; j++) {
            double xv = x[j];
            d0 += a0[j] * xv;
            d1 += a1[j] * xv;
            d2 += a2[j] * xv;
            d3 += a3[j] * xv;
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
        __m512d s0 = _mm512_setzero_pd();
        int j = 0;
        for (; j + 7 < N; j += 8) {
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a0 + j), _mm512_loadu_pd(x + j), s0);
        }
        double d0 = _mm512_reduce_add_pd(s0);
        for (; j < N; j++) d0 += a0[j] * x[j];
        y[i] = (beta == 0.0) ? (alpha * d0) : (beta * y[i] + alpha * d0);
    }
}

/* y[N] = beta * y[N] + alpha * A[M, N]^T @ x[M] (4-row unrolled AXPY) */
void alphasurf_cpu_avx512f_dgemv_t(
    int M, int N,
    double alpha, const double *A, int lda,
    const double *x, double beta, double *y
) {
    if (beta == 0.0) memset(y, 0, (size_t)N * sizeof(double));
    else if (beta != 1.0) {
        __m512d bv = _mm512_set1_pd(beta);
        int j = 0;
        for (; j + 7 < N; j += 8) _mm512_storeu_pd(y + j, _mm512_mul_pd(_mm512_loadu_pd(y + j), bv));
        for (; j < N; j++) y[j] *= beta;
    }

    int i = 0;
    for (; i + 3 < M; i += 4) {
        double c0 = alpha * x[i + 0];
        double c1 = alpha * x[i + 1];
        double c2 = alpha * x[i + 2];
        double c3 = alpha * x[i + 3];
        __m512d v0 = _mm512_set1_pd(c0);
        __m512d v1 = _mm512_set1_pd(c1);
        __m512d v2 = _mm512_set1_pd(c2);
        __m512d v3 = _mm512_set1_pd(c3);
        const double *a0 = A + (size_t)(i + 0) * lda;
        const double *a1 = A + (size_t)(i + 1) * lda;
        const double *a2 = A + (size_t)(i + 2) * lda;
        const double *a3 = A + (size_t)(i + 3) * lda;
        int j = 0;
        for (; j + 7 < N; j += 8) {
            __m512d yv = _mm512_loadu_pd(y + j);
            yv = _mm512_fmadd_pd(v0, _mm512_loadu_pd(a0 + j), yv);
            yv = _mm512_fmadd_pd(v1, _mm512_loadu_pd(a1 + j), yv);
            yv = _mm512_fmadd_pd(v2, _mm512_loadu_pd(a2 + j), yv);
            yv = _mm512_fmadd_pd(v3, _mm512_loadu_pd(a3 + j), yv);
            _mm512_storeu_pd(y + j, yv);
        }
        for (; j < N; j++) y[j] += c0 * a0[j] + c1 * a1[j] + c2 * a2[j] + c3 * a3[j];
    }
    for (; i < M; i++) {
        double c0 = alpha * x[i];
        if (c0 == 0.0) continue;
        __m512d v0 = _mm512_set1_pd(c0);
        const double *a0 = A + (size_t)i * lda;
        int j = 0;
        for (; j + 7 < N; j += 8) {
            __m512d yv = _mm512_loadu_pd(y + j);
            yv = _mm512_fmadd_pd(v0, _mm512_loadu_pd(a0 + j), yv);
            _mm512_storeu_pd(y + j, yv);
        }
        for (; j < N; j++) y[j] += c0 * a0[j];
    }
}

/* ============================================================================
 * Vectorized Exact erf-GELU, LayerNorm, and CSR edge_grad_concat (AVX-512F)
 * ============================================================================ */

void alphasurf_cpu_avx512f_gelu_f32(float *x, size_t n) {
    const __m512 inv_sqrt2 = _mm512_set1_ps(0.70710678118654752440f);
    const __m512 p_coef    = _mm512_set1_ps(0.3275911f);
    const __m512 a1        = _mm512_set1_ps(0.254829592f);
    const __m512 a2        = _mm512_set1_ps(-0.284496736f);
    const __m512 a3        = _mm512_set1_ps(1.421413741f);
    const __m512 a4        = _mm512_set1_ps(-1.453152027f);
    const __m512 a5        = _mm512_set1_ps(1.061405429f);
    const __m512 one       = _mm512_set1_ps(1.0f);
    const __m512 half      = _mm512_set1_ps(0.5f);
    const __m512 zero      = _mm512_setzero_ps();
    const __m512 neg20     = _mm512_set1_ps(-20.0f);
    const __m512 a_cap     = _mm512_set1_ps(5.5f);
    const __m512 log2e     = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi    = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo    = _mm512_set1_ps(1.428606765330187045e-6f);
    const __m512 c2        = _mm512_set1_ps(0.5f);
    const __m512 c3        = _mm512_set1_ps(0.1666666716337204f);
    const __m512 c4        = _mm512_set1_ps(0.0416666679084301f);
    const __m512 c5        = _mm512_set1_ps(0.008333333767950535f);
    const __m512 c6        = _mm512_set1_ps(0.0013888889225199819f);
    const __m512i bias127  = _mm512_set1_epi32(127);
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);

    size_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 xv = _mm512_loadu_ps(x + i);
        __m512 zv = _mm512_mul_ps(xv, inv_sqrt2);
        __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(zv), abs_mask));

        /* t = 1 / (1 + 0.3275911 * |z|) */
        __m512 t = _mm512_div_ps(one, _mm512_fmadd_ps(p_coef, av, one));
        /* P(t) = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5)))) */
        __m512 poly = _mm512_fmadd_ps(a5, t, a4);
        poly = _mm512_fmadd_ps(poly, t, a3);
        poly = _mm512_fmadd_ps(poly, t, a2);
        poly = _mm512_fmadd_ps(poly, t, a1);
        poly = _mm512_mul_ps(poly, t);

        /* exp(-a^2) via Cody-Waite range reduction + degree-6 polynomial */
        __m512 u = _mm512_max_ps(_mm512_sub_ps(zero, _mm512_mul_ps(av, av)), neg20);
        __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(u, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 r = _mm512_fnmadd_ps(kf, ln2_hi, u);
        r = _mm512_fnmadd_ps(kf, ln2_lo, r);
        __m512 er = _mm512_fmadd_ps(c6, r, c5);
        er = _mm512_fmadd_ps(er, r, c4);
        er = _mm512_fmadd_ps(er, r, c3);
        er = _mm512_fmadd_ps(er, r, c2);
        er = _mm512_fmadd_ps(er, r, one);
        er = _mm512_fmadd_ps(er, r, one);
        __m512i ki = _mm512_cvtps_epi32(kf);
        __m512 pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ki, bias127), 23));
        __m512 q = _mm512_mul_ps(poly, _mm512_mul_ps(er, pow2k));
        __mmask16 in_range = _mm512_cmp_ps_mask(av, a_cap, _CMP_LT_OQ);
        q = _mm512_maskz_mov_ps(in_range, q);

        /* Cancellation-free GELU: x >= 0 ? x*(1 - 0.5*q) : x*(0.5*q) */
        __m512 hq = _mm512_mul_ps(half, q);
        __mmask16 pos_mask = _mm512_cmp_ps_mask(xv, zero, _CMP_GE_OQ);
        __m512 factor = _mm512_mask_blend_ps(pos_mask, hq, _mm512_sub_ps(one, hq));
        _mm512_storeu_ps(x + i, _mm512_mul_ps(xv, factor));
    }
    for (; i < n; i++) {
        double v = (double)x[i];
        x[i] = (float)(0.5 * v * (1.0 + erf(v * 0.70710678118654752440)));
    }
}

void alphasurf_cpu_avx512f_layernorm_f32(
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

        __m512d sum_v = _mm512_setzero_pd();
        int d = 0;
        if (dr) {
            for (; d + 15 < D; d += 16) {
                __m512 xv = _mm512_add_ps(_mm512_loadu_ps(xr + d), _mm512_loadu_ps(dr + d));
                _mm512_storeu_ps(orow + d, xv);
                __m512d lo = _mm512_cvtps_pd(_mm256_loadu_ps(orow + d));
                __m512d hi = _mm512_cvtps_pd(_mm256_loadu_ps(orow + d + 8));
                sum_v = _mm512_add_pd(sum_v, _mm512_add_pd(lo, hi));
            }
        } else {
            for (; d + 15 < D; d += 16) {
                __m512d lo = _mm512_cvtps_pd(_mm256_loadu_ps(xr + d));
                __m512d hi = _mm512_cvtps_pd(_mm256_loadu_ps(xr + d + 8));
                sum_v = _mm512_add_pd(sum_v, _mm512_add_pd(lo, hi));
            }
        }
        double sum = _mm512_reduce_add_pd(sum_v);
        for (; d < D; d++) {
            double v = dr ? ((double)xr[d] + (double)dr[d]) : (double)xr[d];
            if (dr) orow[d] = (float)v;
            sum += v;
        }
        double mu = sum * inv_d;
        __m512d mu_v = _mm512_set1_pd(mu);
        __m512d var_v = _mm512_setzero_pd();
        const float *src = dr ? orow : xr;
        d = 0;
        for (; d + 15 < D; d += 16) {
            __m512d lo = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(src + d)), mu_v);
            __m512d hi = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(src + d + 8)), mu_v);
            var_v = _mm512_fmadd_pd(lo, lo, var_v);
            var_v = _mm512_fmadd_pd(hi, hi, var_v);
        }
        double var = _mm512_reduce_add_pd(var_v);
        for (; d < D; d++) {
            double diff = (double)src[d] - mu;
            var += diff * diff;
        }
        float inv_std = (float)(1.0 / sqrt(var * inv_d + 1e-5));
        float mu_f = (float)mu;
        __m512 vmu = _mm512_set1_ps(mu_f);
        __m512 vis = _mm512_set1_ps(inv_std);
        d = 0;
        for (; d + 15 < D; d += 16) {
            __m512 xv = _mm512_loadu_ps(src + d);
            __m512 norm = _mm512_mul_ps(_mm512_sub_ps(xv, vmu), vis);
            __m512 res = _mm512_fmadd_ps(norm, _mm512_loadu_ps(weight + d), _mm512_loadu_ps(bias + d));
            _mm512_storeu_ps(orow + d, res);
        }
        for (; d < D; d++) {
            orow[d] = (float)(((double)src[d] - mu) * (double)inv_std) * weight[d] + bias[d];
        }
    }
}

void alphasurf_cpu_avx512f_edge_grad_concat_f32(
    int N, int D,
    const float *features, const float *diffused,
    const int32_t *grad_ptr, const int32_t *grad_nbr,
    const float *grad_inv_deg, float *cat_out
) {
    const int D3 = D * 3;
    const __m512 eps = _mm512_set1_ps(1e-8f);
    if (D == 128) {
        /* Fast specialized register-resident path for D=128 (8 ZMM accumulators!) */
        for (int v = 0; v < N; v++) {
            const float *fv = features + (size_t)v * 128;
            const float *dv = diffused + (size_t)v * 128;
            float *out_f = cat_out + (size_t)v * 384;
            float *out_d = out_f + 128;
            float *out_g = out_d + 128;
            memcpy(out_f, fv, 128 * sizeof(float));
            memcpy(out_d, dv, 128 * sizeof(float));

            int p0 = grad_ptr[v], p1 = grad_ptr[v + 1];
            if (p0 == p1) {
                memset(out_g, 0, 128 * sizeof(float));
                continue;
            }
            __m512 d0 = _mm512_loadu_ps(dv + 0);   __m512 d1 = _mm512_loadu_ps(dv + 16);
            __m512 d2 = _mm512_loadu_ps(dv + 32);  __m512 d3 = _mm512_loadu_ps(dv + 48);
            __m512 d4 = _mm512_loadu_ps(dv + 64);  __m512 d5 = _mm512_loadu_ps(dv + 80);
            __m512 d6 = _mm512_loadu_ps(dv + 96);  __m512 d7 = _mm512_loadu_ps(dv + 112);

            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
            __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();

            for (int p = p0; p < p1; p++) {
                const float *du = diffused + (size_t)grad_nbr[p] * 128;
                __m512 t0 = _mm512_sub_ps(d0, _mm512_loadu_ps(du + 0));   a0 = _mm512_fmadd_ps(t0, t0, a0);
                __m512 t1 = _mm512_sub_ps(d1, _mm512_loadu_ps(du + 16));  a1 = _mm512_fmadd_ps(t1, t1, a1);
                __m512 t2 = _mm512_sub_ps(d2, _mm512_loadu_ps(du + 32));  a2 = _mm512_fmadd_ps(t2, t2, a2);
                __m512 t3 = _mm512_sub_ps(d3, _mm512_loadu_ps(du + 48));  a3 = _mm512_fmadd_ps(t3, t3, a3);
                __m512 t4 = _mm512_sub_ps(d4, _mm512_loadu_ps(du + 64));  a4 = _mm512_fmadd_ps(t4, t4, a4);
                __m512 t5 = _mm512_sub_ps(d5, _mm512_loadu_ps(du + 80));  a5 = _mm512_fmadd_ps(t5, t5, a5);
                __m512 t6 = _mm512_sub_ps(d6, _mm512_loadu_ps(du + 96));  a6 = _mm512_fmadd_ps(t6, t6, a6);
                __m512 t7 = _mm512_sub_ps(d7, _mm512_loadu_ps(du + 112)); a7 = _mm512_fmadd_ps(t7, t7, a7);
            }
            __m512 id = _mm512_set1_ps(grad_inv_deg[v]);
            _mm512_storeu_ps(out_g + 0,   _mm512_sqrt_ps(_mm512_fmadd_ps(a0, id, eps)));
            _mm512_storeu_ps(out_g + 16,  _mm512_sqrt_ps(_mm512_fmadd_ps(a1, id, eps)));
            _mm512_storeu_ps(out_g + 32,  _mm512_sqrt_ps(_mm512_fmadd_ps(a2, id, eps)));
            _mm512_storeu_ps(out_g + 48,  _mm512_sqrt_ps(_mm512_fmadd_ps(a3, id, eps)));
            _mm512_storeu_ps(out_g + 64,  _mm512_sqrt_ps(_mm512_fmadd_ps(a4, id, eps)));
            _mm512_storeu_ps(out_g + 80,  _mm512_sqrt_ps(_mm512_fmadd_ps(a5, id, eps)));
            _mm512_storeu_ps(out_g + 96,  _mm512_sqrt_ps(_mm512_fmadd_ps(a6, id, eps)));
            _mm512_storeu_ps(out_g + 112, _mm512_sqrt_ps(_mm512_fmadd_ps(a7, id, eps)));
        }
        return;
    }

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
            for (; c + 15 < D; c += 16) {
                __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(dv + c), _mm512_loadu_ps(du + c));
                __m512 acc = _mm512_fmadd_ps(diff, diff, _mm512_loadu_ps(out_g + c));
                _mm512_storeu_ps(out_g + c, acc);
            }
            for (; c < D; c++) { float diff = dv[c] - du[c]; out_g[c] += diff * diff; }
        }
        float inv_deg = grad_inv_deg[v];
        __m512 id = _mm512_set1_ps(inv_deg);
        int c = 0;
        for (; c + 15 < D; c += 16) {
            _mm512_storeu_ps(out_g + c, _mm512_sqrt_ps(_mm512_fmadd_ps(_mm512_loadu_ps(out_g + c), id, eps)));
        }
        for (; c < D; c++) out_g[c] = sqrtf(out_g[c] * inv_deg + 1e-8f);
    }
}
