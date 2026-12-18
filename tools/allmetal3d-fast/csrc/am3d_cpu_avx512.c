#include "am3d_kernels.h"
#include <immintrin.h>

/* AVX-512F+FMA SGEMM: 6x32 register-blocked micro-kernel with K-blocking. */
void am3d_sgemm_avx512(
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
            __m512 z = _mm512_setzero_ps();
            for (; n + 16 <= N; n += 16) _mm512_storeu_ps(cm + n, z);
            for (; n < N; ++n) cm[n] = 0.0f;
        }
    }

    const int KB = 256;
    for (int k0 = 0; k0 < K; k0 += KB) {
        int kend = k0 + KB;
        if (kend > K) kend = K;

        int m = 0;
        for (; m + 6 <= M; m += 6) {
            int n = 0;
            for (; n + 32 <= N; n += 32) {
                __m512 c00 = _mm512_loadu_ps(C + (size_t)(m + 0) * ldc + n);
                __m512 c01 = _mm512_loadu_ps(C + (size_t)(m + 0) * ldc + n + 16);
                __m512 c10 = _mm512_loadu_ps(C + (size_t)(m + 1) * ldc + n);
                __m512 c11 = _mm512_loadu_ps(C + (size_t)(m + 1) * ldc + n + 16);
                __m512 c20 = _mm512_loadu_ps(C + (size_t)(m + 2) * ldc + n);
                __m512 c21 = _mm512_loadu_ps(C + (size_t)(m + 2) * ldc + n + 16);
                __m512 c30 = _mm512_loadu_ps(C + (size_t)(m + 3) * ldc + n);
                __m512 c31 = _mm512_loadu_ps(C + (size_t)(m + 3) * ldc + n + 16);
                __m512 c40 = _mm512_loadu_ps(C + (size_t)(m + 4) * ldc + n);
                __m512 c41 = _mm512_loadu_ps(C + (size_t)(m + 4) * ldc + n + 16);
                __m512 c50 = _mm512_loadu_ps(C + (size_t)(m + 5) * ldc + n);
                __m512 c51 = _mm512_loadu_ps(C + (size_t)(m + 5) * ldc + n + 16);

                const float* a0 = A + (size_t)(m + 0) * lda;
                const float* a1 = A + (size_t)(m + 1) * lda;
                const float* a2 = A + (size_t)(m + 2) * lda;
                const float* a3 = A + (size_t)(m + 3) * lda;
                const float* a4 = A + (size_t)(m + 4) * lda;
                const float* a5 = A + (size_t)(m + 5) * lda;

                for (int k = k0; k < kend; ++k) {
                    const float* bk = B + (size_t)k * ldb + n;
                    __m512 b0 = _mm512_loadu_ps(bk);
                    __m512 b1 = _mm512_loadu_ps(bk + 16);

                    __m512 av0 = _mm512_set1_ps(a0[k]);
                    c00 = _mm512_fmadd_ps(av0, b0, c00);
                    c01 = _mm512_fmadd_ps(av0, b1, c01);

                    __m512 av1 = _mm512_set1_ps(a1[k]);
                    c10 = _mm512_fmadd_ps(av1, b0, c10);
                    c11 = _mm512_fmadd_ps(av1, b1, c11);

                    __m512 av2 = _mm512_set1_ps(a2[k]);
                    c20 = _mm512_fmadd_ps(av2, b0, c20);
                    c21 = _mm512_fmadd_ps(av2, b1, c21);

                    __m512 av3 = _mm512_set1_ps(a3[k]);
                    c30 = _mm512_fmadd_ps(av3, b0, c30);
                    c31 = _mm512_fmadd_ps(av3, b1, c31);

                    __m512 av4 = _mm512_set1_ps(a4[k]);
                    c40 = _mm512_fmadd_ps(av4, b0, c40);
                    c41 = _mm512_fmadd_ps(av4, b1, c41);

                    __m512 av5 = _mm512_set1_ps(a5[k]);
                    c50 = _mm512_fmadd_ps(av5, b0, c50);
                    c51 = _mm512_fmadd_ps(av5, b1, c51);
                }

                _mm512_storeu_ps(C + (size_t)(m + 0) * ldc + n, c00);
                _mm512_storeu_ps(C + (size_t)(m + 0) * ldc + n + 16, c01);
                _mm512_storeu_ps(C + (size_t)(m + 1) * ldc + n, c10);
                _mm512_storeu_ps(C + (size_t)(m + 1) * ldc + n + 16, c11);
                _mm512_storeu_ps(C + (size_t)(m + 2) * ldc + n, c20);
                _mm512_storeu_ps(C + (size_t)(m + 2) * ldc + n + 16, c21);
                _mm512_storeu_ps(C + (size_t)(m + 3) * ldc + n, c30);
                _mm512_storeu_ps(C + (size_t)(m + 3) * ldc + n + 16, c31);
                _mm512_storeu_ps(C + (size_t)(m + 4) * ldc + n, c40);
                _mm512_storeu_ps(C + (size_t)(m + 4) * ldc + n + 16, c41);
                _mm512_storeu_ps(C + (size_t)(m + 5) * ldc + n, c50);
                _mm512_storeu_ps(C + (size_t)(m + 5) * ldc + n + 16, c51);
            }
            for (; n < N; ++n) {
                for (int r = 0; r < 6; ++r) {
                    float s = C[(size_t)(m + r) * ldc + n];
                    const float* ar = A + (size_t)(m + r) * lda;
                    for (int k = k0; k < kend; ++k) s += ar[k] * B[(size_t)k * ldb + n];
                    C[(size_t)(m + r) * ldc + n] = s;
                }
            }
        }
        for (; m < M; ++m) {
            const float* am = A + (size_t)m * lda;
            float* cm = C + (size_t)m * ldc;
            int n = 0;
            for (; n + 16 <= N; n += 16) {
                __m512 c0 = _mm512_loadu_ps(cm + n);
                for (int k = k0; k < kend; ++k) {
                    __m512 av = _mm512_set1_ps(am[k]);
                    __m512 bv = _mm512_loadu_ps(B + (size_t)k * ldb + n);
                    c0 = _mm512_fmadd_ps(av, bv, c0);
                }
                _mm512_storeu_ps(cm + n, c0);
            }
            for (; n < N; ++n) {
                float s = cm[n];
                for (int k = k0; k < kend; ++k) s += am[k] * B[(size_t)k * ldb + n];
                cm[n] = s;
            }
        }
    }
}

void am3d_cgemv_f_avx512(const float* W_hat, const float* X_hat, float* Y_hat, int F) {
    const __m512 sign_alt = _mm512_set_ps(
        1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f,
        1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f
    );
    for (int f = 0; f < F; ++f) {
        const float* xf = X_hat + (size_t)f * 80;
        const float* wf = W_hat + (size_t)f * (32 * 80);
        float* yf = Y_hat + (size_t)f * 64;

        for (int oc = 0; oc < 32; ++oc) {
            const float* wrow = wf + (size_t)oc * 80;
            __m512 acc = _mm512_setzero_ps();
            for (int i = 0; i < 80; i += 16) {
                __m512 w = _mm512_loadu_ps(wrow + i);
                __m512 x = _mm512_loadu_ps(xf + i);
                __m512 x_re = _mm512_moveldup_ps(x);
                __m512 x_im = _mm512_movehdup_ps(x);
                __m512 w_sw = _mm512_permute_ps(w, 0xB1);
                acc = _mm512_fmadd_ps(w, x_re, acc);
                acc = _mm512_fmadd_ps(_mm512_mul_ps(w_sw, sign_alt), x_im, acc);
            }
            /* Reduce 16 floats -> 2 floats (even=re, odd=im) using pure AVX-512F */
            float tmp[16];
            _mm512_storeu_ps(tmp, acc);
            float re = tmp[0] + tmp[2] + tmp[4] + tmp[6] + tmp[8] + tmp[10] + tmp[12] + tmp[14];
            float im = tmp[1] + tmp[3] + tmp[5] + tmp[7] + tmp[9] + tmp[11] + tmp[13] + tmp[15];
            yf[2 * oc + 0] = re;
            yf[2 * oc + 1] = im;
        }
    }
}
