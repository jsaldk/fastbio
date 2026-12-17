#include "catapro_cpu_kernels.h"

#include <immintrin.h>

static inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}

/* Cache-blocked 4x4 AVX2+FMA dot-product SGEMM: C[M, N] = A[M, K] @ B[N, K]^T */
void catapro_cpu_avx2_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    const int N_BLK = 64;
    for (int nb = 0; nb < N; nb += N_BLK) {
        int n_end = (nb + N_BLK < N) ? (nb + N_BLK) : N;
        int m = 0;
        for (; m + 4 <= M; m += 4) {
            const float *a0 = A + (size_t)(m + 0) * lda;
            const float *a1 = A + (size_t)(m + 1) * lda;
            const float *a2 = A + (size_t)(m + 2) * lda;
            const float *a3 = A + (size_t)(m + 3) * lda;
            int n = nb;
            for (; n + 4 <= n_end; n += 4) {
                const float *b0 = B + (size_t)(n + 0) * ldb;
                const float *b1 = B + (size_t)(n + 1) * ldb;
                const float *b2 = B + (size_t)(n + 2) * ldb;
                const float *b3 = B + (size_t)(n + 3) * ldb;

                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
                __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps(), c33 = _mm256_setzero_ps();

                int k = 0;
                for (; k + 8 <= K; k += 8) {
                    __m256 va0 = _mm256_loadu_ps(a0 + k);
                    __m256 va1 = _mm256_loadu_ps(a1 + k);
                    __m256 va2 = _mm256_loadu_ps(a2 + k);
                    __m256 va3 = _mm256_loadu_ps(a3 + k);

                    __m256 vb0 = _mm256_loadu_ps(b0 + k);
                    c00 = _mm256_fmadd_ps(va0, vb0, c00);
                    c10 = _mm256_fmadd_ps(va1, vb0, c10);
                    c20 = _mm256_fmadd_ps(va2, vb0, c20);
                    c30 = _mm256_fmadd_ps(va3, vb0, c30);

                    __m256 vb1 = _mm256_loadu_ps(b1 + k);
                    c01 = _mm256_fmadd_ps(va0, vb1, c01);
                    c11 = _mm256_fmadd_ps(va1, vb1, c11);
                    c21 = _mm256_fmadd_ps(va2, vb1, c21);
                    c31 = _mm256_fmadd_ps(va3, vb1, c31);

                    __m256 vb2 = _mm256_loadu_ps(b2 + k);
                    c02 = _mm256_fmadd_ps(va0, vb2, c02);
                    c12 = _mm256_fmadd_ps(va1, vb2, c12);
                    c22 = _mm256_fmadd_ps(va2, vb2, c22);
                    c32 = _mm256_fmadd_ps(va3, vb2, c32);

                    __m256 vb3 = _mm256_loadu_ps(b3 + k);
                    c03 = _mm256_fmadd_ps(va0, vb3, c03);
                    c13 = _mm256_fmadd_ps(va1, vb3, c13);
                    c23 = _mm256_fmadd_ps(va2, vb3, c23);
                    c33 = _mm256_fmadd_ps(va3, vb3, c33);
                }

                float s00 = hsum256_ps(c00), s01 = hsum256_ps(c01), s02 = hsum256_ps(c02), s03 = hsum256_ps(c03);
                float s10 = hsum256_ps(c10), s11 = hsum256_ps(c11), s12 = hsum256_ps(c12), s13 = hsum256_ps(c13);
                float s20 = hsum256_ps(c20), s21 = hsum256_ps(c21), s22 = hsum256_ps(c22), s23 = hsum256_ps(c23);
                float s30 = hsum256_ps(c30), s31 = hsum256_ps(c31), s32 = hsum256_ps(c32), s33 = hsum256_ps(c33);
                for (; k < K; ++k) {
                    s00 += a0[k] * b0[k]; s01 += a0[k] * b1[k]; s02 += a0[k] * b2[k]; s03 += a0[k] * b3[k];
                    s10 += a1[k] * b0[k]; s11 += a1[k] * b1[k]; s12 += a1[k] * b2[k]; s13 += a1[k] * b3[k];
                    s20 += a2[k] * b0[k]; s21 += a2[k] * b1[k]; s22 += a2[k] * b2[k]; s23 += a2[k] * b3[k];
                    s30 += a3[k] * b0[k]; s31 += a3[k] * b1[k]; s32 += a3[k] * b2[k]; s33 += a3[k] * b3[k];
                }
                C[(size_t)(m + 0) * ldc + n + 0] = s00; C[(size_t)(m + 0) * ldc + n + 1] = s01;
                C[(size_t)(m + 0) * ldc + n + 2] = s02; C[(size_t)(m + 0) * ldc + n + 3] = s03;
                C[(size_t)(m + 1) * ldc + n + 0] = s10; C[(size_t)(m + 1) * ldc + n + 1] = s11;
                C[(size_t)(m + 1) * ldc + n + 2] = s12; C[(size_t)(m + 1) * ldc + n + 3] = s13;
                C[(size_t)(m + 2) * ldc + n + 0] = s20; C[(size_t)(m + 2) * ldc + n + 1] = s21;
                C[(size_t)(m + 2) * ldc + n + 2] = s22; C[(size_t)(m + 2) * ldc + n + 3] = s23;
                C[(size_t)(m + 3) * ldc + n + 0] = s30; C[(size_t)(m + 3) * ldc + n + 1] = s31;
                C[(size_t)(m + 3) * ldc + n + 2] = s32; C[(size_t)(m + 3) * ldc + n + 3] = s33;
            }
            for (; n < n_end; ++n) {
                const float *bn = B + (size_t)n * ldb;
                __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                int k = 0;
                for (; k + 8 <= K; k += 8) {
                    __m256 vb = _mm256_loadu_ps(bn + k);
                    c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vb, c0);
                    c1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vb, c1);
                    c2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), vb, c2);
                    c3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), vb, c3);
                }
                float s0 = hsum256_ps(c0), s1 = hsum256_ps(c1), s2 = hsum256_ps(c2), s3 = hsum256_ps(c3);
                for (; k < K; ++k) {
                    s0 += a0[k] * bn[k]; s1 += a1[k] * bn[k]; s2 += a2[k] * bn[k]; s3 += a3[k] * bn[k];
                }
                C[(size_t)(m + 0) * ldc + n] = s0; C[(size_t)(m + 1) * ldc + n] = s1;
                C[(size_t)(m + 2) * ldc + n] = s2; C[(size_t)(m + 3) * ldc + n] = s3;
            }
        }
        for (; m < M; ++m) {
            const float *am = A + (size_t)m * lda;
            for (int n = nb; n < n_end; ++n) {
                const float *bn = B + (size_t)n * ldb;
                __m256 acc = _mm256_setzero_ps();
                int k = 0;
                for (; k + 8 <= K; k += 8) {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(am + k), _mm256_loadu_ps(bn + k), acc);
                }
                float s = hsum256_ps(acc);
                for (; k < K; ++k) s += am[k] * bn[k];
                C[(size_t)m * ldc + n] = s;
            }
        }
    }
}
