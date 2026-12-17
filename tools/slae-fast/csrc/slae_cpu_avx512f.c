#include "slae_cpu_kernels.h"

#include <immintrin.h>
#include <math.h>

static inline __m512 avx512f_expf(__m512 x) {
    const __m512 max_x = _mm512_set1_ps(88.3762626647949f);
    const __m512 min_x = _mm512_set1_ps(-88.3762626647949f);
    x = _mm512_min_ps(_mm512_max_ps(x, min_x), max_x);

    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);

    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    __m512 r2 = _mm512_mul_ps(r, r);
    __m512 y = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, _mm512_set1_ps(1.0f)));

    __m512i emm0 = _mm512_cvtps_epi32(fx);
    emm0 = _mm512_add_epi32(emm0, _mm512_set1_epi32(127));
    emm0 = _mm512_slli_epi32(emm0, 23);
    __m512 pow2n = _mm512_castsi512_ps(emm0);
    return _mm512_mul_ps(y, pow2n);
}

void slae_cpu_avx512f_silu_f32(float *x, size_t n) {
    size_t i = 0;
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        __m512 neg_v = _mm512_sub_ps(zero, v);
        __m512 denom = _mm512_add_ps(one, avx512f_expf(neg_v));
        _mm512_storeu_ps(x + i, _mm512_div_ps(v, denom));
    }
    for (; i < n; ++i) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

/* Cache-blocked 4x4 AVX-512F dot-product SGEMM (no AVX-512-BF16 required): C[M, N] = A[M, K] @ B[N, K]^T */
void slae_cpu_avx512f_sgemm_nt(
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

                __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
                __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
                __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
                __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();

                int k = 0;
                for (; k + 16 <= K; k += 16) {
                    __m512 va0 = _mm512_loadu_ps(a0 + k);
                    __m512 va1 = _mm512_loadu_ps(a1 + k);
                    __m512 va2 = _mm512_loadu_ps(a2 + k);
                    __m512 va3 = _mm512_loadu_ps(a3 + k);

                    __m512 vb0 = _mm512_loadu_ps(b0 + k);
                    c00 = _mm512_fmadd_ps(va0, vb0, c00);
                    c10 = _mm512_fmadd_ps(va1, vb0, c10);
                    c20 = _mm512_fmadd_ps(va2, vb0, c20);
                    c30 = _mm512_fmadd_ps(va3, vb0, c30);

                    __m512 vb1 = _mm512_loadu_ps(b1 + k);
                    c01 = _mm512_fmadd_ps(va0, vb1, c01);
                    c11 = _mm512_fmadd_ps(va1, vb1, c11);
                    c21 = _mm512_fmadd_ps(va2, vb1, c21);
                    c31 = _mm512_fmadd_ps(va3, vb1, c31);

                    __m512 vb2 = _mm512_loadu_ps(b2 + k);
                    c02 = _mm512_fmadd_ps(va0, vb2, c02);
                    c12 = _mm512_fmadd_ps(va1, vb2, c12);
                    c22 = _mm512_fmadd_ps(va2, vb2, c22);
                    c32 = _mm512_fmadd_ps(va3, vb2, c32);

                    __m512 vb3 = _mm512_loadu_ps(b3 + k);
                    c03 = _mm512_fmadd_ps(va0, vb3, c03);
                    c13 = _mm512_fmadd_ps(va1, vb3, c13);
                    c23 = _mm512_fmadd_ps(va2, vb3, c23);
                    c33 = _mm512_fmadd_ps(va3, vb3, c33);
                }

                float s00 = _mm512_reduce_add_ps(c00), s01 = _mm512_reduce_add_ps(c01), s02 = _mm512_reduce_add_ps(c02), s03 = _mm512_reduce_add_ps(c03);
                float s10 = _mm512_reduce_add_ps(c10), s11 = _mm512_reduce_add_ps(c11), s12 = _mm512_reduce_add_ps(c12), s13 = _mm512_reduce_add_ps(c13);
                float s20 = _mm512_reduce_add_ps(c20), s21 = _mm512_reduce_add_ps(c21), s22 = _mm512_reduce_add_ps(c22), s23 = _mm512_reduce_add_ps(c23);
                float s30 = _mm512_reduce_add_ps(c30), s31 = _mm512_reduce_add_ps(c31), s32 = _mm512_reduce_add_ps(c32), s33 = _mm512_reduce_add_ps(c33);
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
                __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
                int k = 0;
                for (; k + 16 <= K; k += 16) {
                    __m512 vb = _mm512_loadu_ps(bn + k);
                    c0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + k), vb, c0);
                    c1 = _mm512_fmadd_ps(_mm512_loadu_ps(a1 + k), vb, c1);
                    c2 = _mm512_fmadd_ps(_mm512_loadu_ps(a2 + k), vb, c2);
                    c3 = _mm512_fmadd_ps(_mm512_loadu_ps(a3 + k), vb, c3);
                }
                float s0 = _mm512_reduce_add_ps(c0), s1 = _mm512_reduce_add_ps(c1), s2 = _mm512_reduce_add_ps(c2), s3 = _mm512_reduce_add_ps(c3);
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
                __m512 acc = _mm512_setzero_ps();
                int k = 0;
                for (; k + 16 <= K; k += 16) {
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(am + k), _mm512_loadu_ps(bn + k), acc);
                }
                float s = _mm512_reduce_add_ps(acc);
                for (; k < K; ++k) s += am[k] * bn[k];
                C[(size_t)m * ldc + n] = s;
            }
        }
    }
}
