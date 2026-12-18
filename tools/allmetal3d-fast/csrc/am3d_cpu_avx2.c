#include "am3d_kernels.h"
#include <immintrin.h>

/* AVX2+FMA SGEMM: C[M, N] = (accumulate ? C : 0) + A[M, K] * B[K, N]
 * Row-major: A(m, k) = A[m*lda + k], B(k, n) = B[k*ldb + n], C(m, n) = C[m*ldc + n]
 * 4x16 register-blocked micro-kernel with K-blocking. */
void am3d_sgemm_avx2(
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    int accumulate
) {
    if (!accumulate) {
        for (int m = 0; m < M; ++m) {
            float* cm = C + (size_t)m * ldc;
            int n = 0;
            __m256 z = _mm256_setzero_ps();
            for (; n + 8 <= N; n += 8) _mm256_storeu_ps(cm + n, z);
            for (; n < N; ++n) cm[n] = 0.0f;
        }
    }

    const int KB = 256;
    for (int k0 = 0; k0 < K; k0 += KB) {
        int kend = k0 + KB;
        if (kend > K) kend = K;

        int m = 0;
        for (; m + 4 <= M; m += 4) {
            int n = 0;
            for (; n + 16 <= N; n += 16) {
                __m256 c00 = _mm256_loadu_ps(C + (size_t)(m + 0) * ldc + n);
                __m256 c01 = _mm256_loadu_ps(C + (size_t)(m + 0) * ldc + n + 8);
                __m256 c10 = _mm256_loadu_ps(C + (size_t)(m + 1) * ldc + n);
                __m256 c11 = _mm256_loadu_ps(C + (size_t)(m + 1) * ldc + n + 8);
                __m256 c20 = _mm256_loadu_ps(C + (size_t)(m + 2) * ldc + n);
                __m256 c21 = _mm256_loadu_ps(C + (size_t)(m + 2) * ldc + n + 8);
                __m256 c30 = _mm256_loadu_ps(C + (size_t)(m + 3) * ldc + n);
                __m256 c31 = _mm256_loadu_ps(C + (size_t)(m + 3) * ldc + n + 8);

                const float* a0 = A + (size_t)(m + 0) * lda;
                const float* a1 = A + (size_t)(m + 1) * lda;
                const float* a2 = A + (size_t)(m + 2) * lda;
                const float* a3 = A + (size_t)(m + 3) * lda;

                for (int k = k0; k < kend; ++k) {
                    const float* bk = B + (size_t)k * ldb + n;
                    __m256 b0 = _mm256_loadu_ps(bk);
                    __m256 b1 = _mm256_loadu_ps(bk + 8);

                    __m256 av0 = _mm256_broadcast_ss(a0 + k);
                    c00 = _mm256_fmadd_ps(av0, b0, c00);
                    c01 = _mm256_fmadd_ps(av0, b1, c01);

                    __m256 av1 = _mm256_broadcast_ss(a1 + k);
                    c10 = _mm256_fmadd_ps(av1, b0, c10);
                    c11 = _mm256_fmadd_ps(av1, b1, c11);

                    __m256 av2 = _mm256_broadcast_ss(a2 + k);
                    c20 = _mm256_fmadd_ps(av2, b0, c20);
                    c21 = _mm256_fmadd_ps(av2, b1, c21);

                    __m256 av3 = _mm256_broadcast_ss(a3 + k);
                    c30 = _mm256_fmadd_ps(av3, b0, c30);
                    c31 = _mm256_fmadd_ps(av3, b1, c31);
                }

                _mm256_storeu_ps(C + (size_t)(m + 0) * ldc + n, c00);
                _mm256_storeu_ps(C + (size_t)(m + 0) * ldc + n + 8, c01);
                _mm256_storeu_ps(C + (size_t)(m + 1) * ldc + n, c10);
                _mm256_storeu_ps(C + (size_t)(m + 1) * ldc + n + 8, c11);
                _mm256_storeu_ps(C + (size_t)(m + 2) * ldc + n, c20);
                _mm256_storeu_ps(C + (size_t)(m + 2) * ldc + n + 8, c21);
                _mm256_storeu_ps(C + (size_t)(m + 3) * ldc + n, c30);
                _mm256_storeu_ps(C + (size_t)(m + 3) * ldc + n + 8, c31);
            }
            for (; n < N; ++n) {
                float s0 = C[(size_t)(m + 0) * ldc + n];
                float s1 = C[(size_t)(m + 1) * ldc + n];
                float s2 = C[(size_t)(m + 2) * ldc + n];
                float s3 = C[(size_t)(m + 3) * ldc + n];
                for (int k = k0; k < kend; ++k) {
                    float bv = B[(size_t)k * ldb + n];
                    s0 += A[(size_t)(m + 0) * lda + k] * bv;
                    s1 += A[(size_t)(m + 1) * lda + k] * bv;
                    s2 += A[(size_t)(m + 2) * lda + k] * bv;
                    s3 += A[(size_t)(m + 3) * lda + k] * bv;
                }
                C[(size_t)(m + 0) * ldc + n] = s0;
                C[(size_t)(m + 1) * ldc + n] = s1;
                C[(size_t)(m + 2) * ldc + n] = s2;
                C[(size_t)(m + 3) * ldc + n] = s3;
            }
        }
        for (; m < M; ++m) {
            const float* am = A + (size_t)m * lda;
            float* cm = C + (size_t)m * ldc;
            int n = 0;
            for (; n + 8 <= N; n += 8) {
                __m256 c0 = _mm256_loadu_ps(cm + n);
                for (int k = k0; k < kend; ++k) {
                    __m256 av = _mm256_broadcast_ss(am + k);
                    __m256 bv = _mm256_loadu_ps(B + (size_t)k * ldb + n);
                    c0 = _mm256_fmadd_ps(av, bv, c0);
                }
                _mm256_storeu_ps(cm + n, c0);
            }
            for (; n < N; ++n) {
                float s = cm[n];
                for (int k = k0; k < kend; ++k) s += am[k] * B[(size_t)k * ldb + n];
                cm[n] = s;
            }
        }
    }
}

/* Complex GEMV over F=64*64*33 frequency bins:
 * W_hat layout: [F, 32, 40, 2] (re, im interleaved)
 * X_hat layout: [F, 40, 2]
 * Y_hat layout: [F, 32, 2]
 * Computes Y_hat[f, oc] = sum_{ic=0..39} W_hat[f, oc, ic] * X_hat[f, ic]. */
void am3d_cgemv_f_avx2(const float* W_hat, const float* X_hat, float* Y_hat, int F) {
    for (int f = 0; f < F; ++f) {
        const float* xf = X_hat + (size_t)f * 80;
        const float* wf = W_hat + (size_t)f * (32 * 80);
        float* yf = Y_hat + (size_t)f * 64;

        for (int oc = 0; oc < 32; ++oc) {
            const float* wrow = wf + (size_t)oc * 80;
            __m256 acc_re = _mm256_setzero_ps();
            __m256 acc_im = _mm256_setzero_ps();
            for (int i = 0; i < 80; i += 8) {
                /* [r0,i0,r1,i1,r2,i2,r3,i3] */
                __m256 w = _mm256_loadu_ps(wrow + i);
                __m256 x = _mm256_loadu_ps(xf + i);
                __m256 x_re = _mm256_moveldup_ps(x); /* [r0,r0,r1,r1,...] */
                __m256 x_im = _mm256_movehdup_ps(x); /* [i0,i0,i1,i1,...] */
                __m256 w_sw = _mm256_permute_ps(w, 0xB1); /* [i0,r0,i1,r1,...] */
                /* w * x_re = [wr*xr, wi*xr, ...] */
                /* w_sw * x_im = [wi*xi, wr*xi, ...] */
                /* addsub: even = wr*xr - wi*xi (re), odd = wi*xr + wr*xi (im) */
                __m256 p1 = _mm256_mul_ps(w, x_re);
                __m256 p2 = _mm256_mul_ps(w_sw, x_im);
                __m256 res = _mm256_addsub_ps(p1, p2);
                acc_re = _mm256_add_ps(acc_re, res);
            }
            /* Horizontal sum of even (re) and odd (im) lanes in acc_re */
            __m128 lo = _mm256_castps256_ps128(acc_re);
            __m128 hi = _mm256_extractf128_ps(acc_re, 1);
            __m128 sum4 = _mm_add_ps(lo, hi); /* [re0, im0, re1, im1] */
            __m128 shuf = _mm_movehl_ps(sum4, sum4); /* [re1, im1, ...] */
            __m128 sum2 = _mm_add_ps(sum4, shuf);
            yf[2 * oc + 0] = _mm_cvtss_f32(sum2);
            yf[2 * oc + 1] = _mm_cvtss_f32(_mm_shuffle_ps(sum2, sum2, 1));
            (void)acc_im;
        }
    }
}
