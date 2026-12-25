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

/* Register-resident 2x4 AVX2+FMA dot-product SGEMM (11 YMM live, zero spills)
 * with M/N/K cache blocking: C[M, N] = A[M, K] @ B[N, K]^T */
void catapro_cpu_avx2_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    const int N_BLK = 64;
    const int M_BLK = 32;
    for (int nb = 0; nb < N; nb += N_BLK) {
        int n_end = (nb + N_BLK < N) ? (nb + N_BLK) : N;
        for (int mb = 0; mb < M; mb += M_BLK) {
            int m_end = (mb + M_BLK < M) ? (mb + M_BLK) : M;
            int m = mb;
            for (; m + 2 <= m_end; m += 2) {
                const float *a0 = A + (size_t)(m + 0) * lda;
                const float *a1 = A + (size_t)(m + 1) * lda;
                float *c0_row = C + (size_t)(m + 0) * ldc;
                float *c1_row = C + (size_t)(m + 1) * ldc;
                int n = nb;
                for (; n + 4 <= n_end; n += 4) {
                    const float *b0 = B + (size_t)(n + 0) * ldb;
                    const float *b1 = B + (size_t)(n + 1) * ldb;
                    const float *b2 = B + (size_t)(n + 2) * ldb;
                    const float *b3 = B + (size_t)(n + 3) * ldb;

                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    __m256 c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();

                    int k = 0;
                    for (; k + 8 <= K; k += 8) {
                        __m256 va0 = _mm256_loadu_ps(a0 + k);
                        __m256 va1 = _mm256_loadu_ps(a1 + k);

                        __m256 vb = _mm256_loadu_ps(b0 + k);
                        c00 = _mm256_fmadd_ps(va0, vb, c00);
                        c10 = _mm256_fmadd_ps(va1, vb, c10);

                        vb = _mm256_loadu_ps(b1 + k);
                        c01 = _mm256_fmadd_ps(va0, vb, c01);
                        c11 = _mm256_fmadd_ps(va1, vb, c11);

                        vb = _mm256_loadu_ps(b2 + k);
                        c02 = _mm256_fmadd_ps(va0, vb, c02);
                        c12 = _mm256_fmadd_ps(va1, vb, c12);

                        vb = _mm256_loadu_ps(b3 + k);
                        c03 = _mm256_fmadd_ps(va0, vb, c03);
                        c13 = _mm256_fmadd_ps(va1, vb, c13);
                    }

                    float s00 = hsum256_ps(c00), s01 = hsum256_ps(c01);
                    float s02 = hsum256_ps(c02), s03 = hsum256_ps(c03);
                    float s10 = hsum256_ps(c10), s11 = hsum256_ps(c11);
                    float s12 = hsum256_ps(c12), s13 = hsum256_ps(c13);
                    for (; k < K; ++k) {
                        float v0 = a0[k], v1 = a1[k];
                        s00 += v0 * b0[k]; s01 += v0 * b1[k]; s02 += v0 * b2[k]; s03 += v0 * b3[k];
                        s10 += v1 * b0[k]; s11 += v1 * b1[k]; s12 += v1 * b2[k]; s13 += v1 * b3[k];
                    }
                    c0_row[n + 0] = s00; c0_row[n + 1] = s01; c0_row[n + 2] = s02; c0_row[n + 3] = s03;
                    c1_row[n + 0] = s10; c1_row[n + 1] = s11; c1_row[n + 2] = s12; c1_row[n + 3] = s13;
                }
                for (; n < n_end; ++n) {
                    const float *bn = B + (size_t)n * ldb;
                    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                    int k = 0;
                    for (; k + 8 <= K; k += 8) {
                        __m256 vb = _mm256_loadu_ps(bn + k);
                        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vb, c0);
                        c1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vb, c1);
                    }
                    float s0 = hsum256_ps(c0), s1 = hsum256_ps(c1);
                    for (; k < K; ++k) {
                        s0 += a0[k] * bn[k];
                        s1 += a1[k] * bn[k];
                    }
                    c0_row[n] = s0;
                    c1_row[n] = s1;
                }
            }
            for (; m < m_end; ++m) {
                const float *am = A + (size_t)m * lda;
                float *cm = C + (size_t)m * ldc;
                for (int n = nb; n < n_end; ++n) {
                    const float *bn = B + (size_t)n * ldb;
                    __m256 acc = _mm256_setzero_ps();
                    int k = 0;
                    for (; k + 8 <= K; k += 8) {
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(am + k), _mm256_loadu_ps(bn + k), acc);
                    }
                    float s = hsum256_ps(acc);
                    for (; k < K; ++k) s += am[k] * bn[k];
                    cm[n] = s;
                }
            }
        }
    }
}

/* Register-resident 4x2 (4 rows x 16 cols) AVX2+FMA outer-product SGEMM:
 * C[M, N] = A[M, K] @ B[K, N] (used directly for attention P @ V without transposing V). */
void catapro_cpu_avx2_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    int m = 0;
    for (; m + 4 <= M; m += 4) {
        const float *a0 = A + (size_t)(m + 0) * lda;
        const float *a1 = A + (size_t)(m + 1) * lda;
        const float *a2 = A + (size_t)(m + 2) * lda;
        const float *a3 = A + (size_t)(m + 3) * lda;
        float *c0_r = C + (size_t)(m + 0) * ldc;
        float *c1_r = C + (size_t)(m + 1) * ldc;
        float *c2_r = C + (size_t)(m + 2) * ldc;
        float *c3_r = C + (size_t)(m + 3) * ldc;
        int n = 0;
        for (; n + 16 <= N; n += 16) {
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const float *bk = B + (size_t)k * ldb + n;
                __m256 b0 = _mm256_loadu_ps(bk);
                __m256 b1 = _mm256_loadu_ps(bk + 8);
                __m256 va;
                va = _mm256_set1_ps(a0[k]);
                c00 = _mm256_fmadd_ps(va, b0, c00); c01 = _mm256_fmadd_ps(va, b1, c01);
                va = _mm256_set1_ps(a1[k]);
                c10 = _mm256_fmadd_ps(va, b0, c10); c11 = _mm256_fmadd_ps(va, b1, c11);
                va = _mm256_set1_ps(a2[k]);
                c20 = _mm256_fmadd_ps(va, b0, c20); c21 = _mm256_fmadd_ps(va, b1, c21);
                va = _mm256_set1_ps(a3[k]);
                c30 = _mm256_fmadd_ps(va, b0, c30); c31 = _mm256_fmadd_ps(va, b1, c31);
            }
            _mm256_storeu_ps(c0_r + n, c00); _mm256_storeu_ps(c0_r + n + 8, c01);
            _mm256_storeu_ps(c1_r + n, c10); _mm256_storeu_ps(c1_r + n + 8, c11);
            _mm256_storeu_ps(c2_r + n, c20); _mm256_storeu_ps(c2_r + n + 8, c21);
            _mm256_storeu_ps(c3_r + n, c30); _mm256_storeu_ps(c3_r + n + 8, c31);
        }
        for (; n < N; ++n) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < K; ++k) {
                float bv = B[(size_t)k * ldb + n];
                s0 += a0[k] * bv; s1 += a1[k] * bv; s2 += a2[k] * bv; s3 += a3[k] * bv;
            }
            c0_r[n] = s0; c1_r[n] = s1; c2_r[n] = s2; c3_r[n] = s3;
        }
    }
    for (; m < M; ++m) {
        const float *am = A + (size_t)m * lda;
        float *cm = C + (size_t)m * ldc;
        int n = 0;
        for (; n + 8 <= N; n += 8) {
            __m256 c0 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(am[k]), _mm256_loadu_ps(B + (size_t)k * ldb + n), c0);
            }
            _mm256_storeu_ps(cm + n, c0);
        }
        for (; n < N; ++n) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += am[k] * B[(size_t)k * ldb + n];
            cm[n] = s;
        }
    }
}

void catapro_cpu_avx2_f16_to_f32(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i *)(src + i));
        __m256 f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, f);
    }
    for (; i < n; ++i) {
        __m128i h = _mm_cvtsi32_si128((int)src[i]);
        dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(h));
    }
}

void catapro_cpu_avx2_relu_f32(float *x, size_t n) {
    const __m256 zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(x + i, _mm256_max_ps(v, zero));
    }
    for (; i < n; ++i) {
        if (x[i] < 0.0f) x[i] = 0.0f;
    }
}
