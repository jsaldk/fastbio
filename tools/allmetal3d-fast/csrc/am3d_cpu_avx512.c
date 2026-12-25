#include "am3d_kernels.h"
#include <immintrin.h>
#include <string.h>

#define AM3D_AVX512_KB 256
#define AM3D_AVX512_NB 128

/* AVX-512F+FMA SGEMM: L2-tiled (n0=128, k0=256) with contiguous B-panel packing
 * to eliminate 4 KiB cache-set aliasing at ldb=1024, and an 8x32 register-blocked
 * micro-kernel with 2-way k unroll (exact MR=8 match for M=40,80,200,16).
 * Strictly unaligned _mm512_loadu_ps / _mm512_storeu_ps only. */
void am3d_sgemm_avx512_p(
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    int accumulate,
    float* packed_b
) {
    if (!accumulate) {
        const __m512 z = _mm512_setzero_ps();
        for (int m = 0; m < M; ++m) {
            float* cm = C + (size_t)m * ldc;
            int n = 0;
            for (; n + 16 <= N; n += 16) _mm512_storeu_ps(cm + n, z);
            for (; n < N; ++n) cm[n] = 0.0f;
        }
    }

    for (int n0 = 0; n0 < N; n0 += AM3D_AVX512_NB) {
        int nb = N - n0;
        if (nb > AM3D_AVX512_NB) nb = AM3D_AVX512_NB;

        for (int k0 = 0; k0 < K; k0 += AM3D_AVX512_KB) {
            int kb = K - k0;
            if (kb > AM3D_AVX512_KB) kb = AM3D_AVX512_KB;

            const int use_pack = (packed_b != NULL && ldb >= 256);
            const float* Bp = B + (size_t)k0 * ldb + n0;
            int ldbp = ldb;
            if (use_pack) {
                const size_t row_bytes = (size_t)nb * sizeof(float);
                for (int k = 0; k < kb; ++k) {
                    memcpy(packed_b + (size_t)k * AM3D_AVX512_NB, Bp + (size_t)k * ldb, row_bytes);
                }
                Bp = packed_b;
                ldbp = AM3D_AVX512_NB;
            }

            int m = 0;
            for (; m + 8 <= M; m += 8) {
                const float* a0 = A + (size_t)(m + 0) * lda + k0;
                const float* a1 = A + (size_t)(m + 1) * lda + k0;
                const float* a2 = A + (size_t)(m + 2) * lda + k0;
                const float* a3 = A + (size_t)(m + 3) * lda + k0;
                const float* a4 = A + (size_t)(m + 4) * lda + k0;
                const float* a5 = A + (size_t)(m + 5) * lda + k0;
                const float* a6 = A + (size_t)(m + 6) * lda + k0;
                const float* a7 = A + (size_t)(m + 7) * lda + k0;

                float* cm0 = C + (size_t)(m + 0) * ldc + n0;
                float* cm1 = C + (size_t)(m + 1) * ldc + n0;
                float* cm2 = C + (size_t)(m + 2) * ldc + n0;
                float* cm3 = C + (size_t)(m + 3) * ldc + n0;
                float* cm4 = C + (size_t)(m + 4) * ldc + n0;
                float* cm5 = C + (size_t)(m + 5) * ldc + n0;
                float* cm6 = C + (size_t)(m + 6) * ldc + n0;
                float* cm7 = C + (size_t)(m + 7) * ldc + n0;

                int n = 0;
                for (; n + 32 <= nb; n += 32) {
                    __m512 c00 = _mm512_loadu_ps(cm0 + n);
                    __m512 c01 = _mm512_loadu_ps(cm0 + n + 16);
                    __m512 c10 = _mm512_loadu_ps(cm1 + n);
                    __m512 c11 = _mm512_loadu_ps(cm1 + n + 16);
                    __m512 c20 = _mm512_loadu_ps(cm2 + n);
                    __m512 c21 = _mm512_loadu_ps(cm2 + n + 16);
                    __m512 c30 = _mm512_loadu_ps(cm3 + n);
                    __m512 c31 = _mm512_loadu_ps(cm3 + n + 16);
                    __m512 c40 = _mm512_loadu_ps(cm4 + n);
                    __m512 c41 = _mm512_loadu_ps(cm4 + n + 16);
                    __m512 c50 = _mm512_loadu_ps(cm5 + n);
                    __m512 c51 = _mm512_loadu_ps(cm5 + n + 16);
                    __m512 c60 = _mm512_loadu_ps(cm6 + n);
                    __m512 c61 = _mm512_loadu_ps(cm6 + n + 16);
                    __m512 c70 = _mm512_loadu_ps(cm7 + n);
                    __m512 c71 = _mm512_loadu_ps(cm7 + n + 16);

                    const float* bk = Bp + n;
                    int k = 0;
                    for (; k + 2 <= kb; k += 2) {
                        __m512 b0 = _mm512_loadu_ps(bk);
                        __m512 b1 = _mm512_loadu_ps(bk + 16);
                        __m512 av;
                        av = _mm512_set1_ps(a0[k]); c00 = _mm512_fmadd_ps(av, b0, c00); c01 = _mm512_fmadd_ps(av, b1, c01);
                        av = _mm512_set1_ps(a1[k]); c10 = _mm512_fmadd_ps(av, b0, c10); c11 = _mm512_fmadd_ps(av, b1, c11);
                        av = _mm512_set1_ps(a2[k]); c20 = _mm512_fmadd_ps(av, b0, c20); c21 = _mm512_fmadd_ps(av, b1, c21);
                        av = _mm512_set1_ps(a3[k]); c30 = _mm512_fmadd_ps(av, b0, c30); c31 = _mm512_fmadd_ps(av, b1, c31);
                        av = _mm512_set1_ps(a4[k]); c40 = _mm512_fmadd_ps(av, b0, c40); c41 = _mm512_fmadd_ps(av, b1, c41);
                        av = _mm512_set1_ps(a5[k]); c50 = _mm512_fmadd_ps(av, b0, c50); c51 = _mm512_fmadd_ps(av, b1, c51);
                        av = _mm512_set1_ps(a6[k]); c60 = _mm512_fmadd_ps(av, b0, c60); c61 = _mm512_fmadd_ps(av, b1, c61);
                        av = _mm512_set1_ps(a7[k]); c70 = _mm512_fmadd_ps(av, b0, c70); c71 = _mm512_fmadd_ps(av, b1, c71);
                        bk += ldbp;

                        b0 = _mm512_loadu_ps(bk);
                        b1 = _mm512_loadu_ps(bk + 16);
                        av = _mm512_set1_ps(a0[k + 1]); c00 = _mm512_fmadd_ps(av, b0, c00); c01 = _mm512_fmadd_ps(av, b1, c01);
                        av = _mm512_set1_ps(a1[k + 1]); c10 = _mm512_fmadd_ps(av, b0, c10); c11 = _mm512_fmadd_ps(av, b1, c11);
                        av = _mm512_set1_ps(a2[k + 1]); c20 = _mm512_fmadd_ps(av, b0, c20); c21 = _mm512_fmadd_ps(av, b1, c21);
                        av = _mm512_set1_ps(a3[k + 1]); c30 = _mm512_fmadd_ps(av, b0, c30); c31 = _mm512_fmadd_ps(av, b1, c31);
                        av = _mm512_set1_ps(a4[k + 1]); c40 = _mm512_fmadd_ps(av, b0, c40); c41 = _mm512_fmadd_ps(av, b1, c41);
                        av = _mm512_set1_ps(a5[k + 1]); c50 = _mm512_fmadd_ps(av, b0, c50); c51 = _mm512_fmadd_ps(av, b1, c51);
                        av = _mm512_set1_ps(a6[k + 1]); c60 = _mm512_fmadd_ps(av, b0, c60); c61 = _mm512_fmadd_ps(av, b1, c61);
                        av = _mm512_set1_ps(a7[k + 1]); c70 = _mm512_fmadd_ps(av, b0, c70); c71 = _mm512_fmadd_ps(av, b1, c71);
                        bk += ldbp;
                    }
                    for (; k < kb; ++k) {
                        __m512 b0 = _mm512_loadu_ps(bk);
                        __m512 b1 = _mm512_loadu_ps(bk + 16);
                        __m512 av;
                        av = _mm512_set1_ps(a0[k]); c00 = _mm512_fmadd_ps(av, b0, c00); c01 = _mm512_fmadd_ps(av, b1, c01);
                        av = _mm512_set1_ps(a1[k]); c10 = _mm512_fmadd_ps(av, b0, c10); c11 = _mm512_fmadd_ps(av, b1, c11);
                        av = _mm512_set1_ps(a2[k]); c20 = _mm512_fmadd_ps(av, b0, c20); c21 = _mm512_fmadd_ps(av, b1, c21);
                        av = _mm512_set1_ps(a3[k]); c30 = _mm512_fmadd_ps(av, b0, c30); c31 = _mm512_fmadd_ps(av, b1, c31);
                        av = _mm512_set1_ps(a4[k]); c40 = _mm512_fmadd_ps(av, b0, c40); c41 = _mm512_fmadd_ps(av, b1, c41);
                        av = _mm512_set1_ps(a5[k]); c50 = _mm512_fmadd_ps(av, b0, c50); c51 = _mm512_fmadd_ps(av, b1, c51);
                        av = _mm512_set1_ps(a6[k]); c60 = _mm512_fmadd_ps(av, b0, c60); c61 = _mm512_fmadd_ps(av, b1, c61);
                        av = _mm512_set1_ps(a7[k]); c70 = _mm512_fmadd_ps(av, b0, c70); c71 = _mm512_fmadd_ps(av, b1, c71);
                        bk += ldbp;
                    }

                    _mm512_storeu_ps(cm0 + n, c00); _mm512_storeu_ps(cm0 + n + 16, c01);
                    _mm512_storeu_ps(cm1 + n, c10); _mm512_storeu_ps(cm1 + n + 16, c11);
                    _mm512_storeu_ps(cm2 + n, c20); _mm512_storeu_ps(cm2 + n + 16, c21);
                    _mm512_storeu_ps(cm3 + n, c30); _mm512_storeu_ps(cm3 + n + 16, c31);
                    _mm512_storeu_ps(cm4 + n, c40); _mm512_storeu_ps(cm4 + n + 16, c41);
                    _mm512_storeu_ps(cm5 + n, c50); _mm512_storeu_ps(cm5 + n + 16, c51);
                    _mm512_storeu_ps(cm6 + n, c60); _mm512_storeu_ps(cm6 + n + 16, c61);
                    _mm512_storeu_ps(cm7 + n, c70); _mm512_storeu_ps(cm7 + n + 16, c71);
                }
                for (; n < nb; ++n) {
                    const float* bk = Bp + n;
                    float s0 = cm0[n], s1 = cm1[n], s2 = cm2[n], s3 = cm3[n];
                    float s4 = cm4[n], s5 = cm5[n], s6 = cm6[n], s7 = cm7[n];
                    for (int k = 0; k < kb; ++k) {
                        float bv = *bk;
                        s0 += a0[k] * bv; s1 += a1[k] * bv; s2 += a2[k] * bv; s3 += a3[k] * bv;
                        s4 += a4[k] * bv; s5 += a5[k] * bv; s6 += a6[k] * bv; s7 += a7[k] * bv;
                        bk += ldbp;
                    }
                    cm0[n] = s0; cm1[n] = s1; cm2[n] = s2; cm3[n] = s3;
                    cm4[n] = s4; cm5[n] = s5; cm6[n] = s6; cm7[n] = s7;
                }
            }
            for (; m < M; ++m) {
                const float* am = A + (size_t)m * lda + k0;
                float* cm = C + (size_t)m * ldc + n0;
                int n = 0;
                for (; n + 32 <= nb; n += 32) {
                    __m512 c0 = _mm512_loadu_ps(cm + n);
                    __m512 c1 = _mm512_loadu_ps(cm + n + 16);
                    const float* bk = Bp + n;
                    for (int k = 0; k < kb; ++k) {
                        __m512 av = _mm512_set1_ps(am[k]);
                        c0 = _mm512_fmadd_ps(av, _mm512_loadu_ps(bk), c0);
                        c1 = _mm512_fmadd_ps(av, _mm512_loadu_ps(bk + 16), c1);
                        bk += ldbp;
                    }
                    _mm512_storeu_ps(cm + n, c0);
                    _mm512_storeu_ps(cm + n + 16, c1);
                }
                for (; n + 16 <= nb; n += 16) {
                    __m512 c0 = _mm512_loadu_ps(cm + n);
                    const float* bk = Bp + n;
                    for (int k = 0; k < kb; ++k) {
                        c0 = _mm512_fmadd_ps(_mm512_set1_ps(am[k]), _mm512_loadu_ps(bk), c0);
                        bk += ldbp;
                    }
                    _mm512_storeu_ps(cm + n, c0);
                }
                for (; n < nb; ++n) {
                    float s = cm[n];
                    const float* bk = Bp + n;
                    for (int k = 0; k < kb; ++k) { s += am[k] * *bk; bk += ldbp; }
                    cm[n] = s;
                }
            }
        }
    }
}

void am3d_sgemm_avx512(
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    int accumulate
) {
    am3d_sgemm_avx512_p(M, N, K, A, lda, B, ldb, C, ldc, accumulate, NULL);
}

/* Complex GEMV over F=64*64*33 frequency bins:
 * Loads X_hat[f, 0..80] once per frequency bin into 5x2 ZMM registers with
 * sign_alt pre-applied to x_im, eliminating 32x redundant loads and 160 muls per f.
 * Strictly unaligned _mm512_loadu_ps / _mm512_storeu_ps only. */
void am3d_cgemv_f_avx512(const float* W_hat, const float* X_hat, float* Y_hat, int F) {
    const __m512 sign_alt = _mm512_set_ps(
        1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f,
        1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f
    );
    for (int f = 0; f < F; ++f) {
        const float* xf = X_hat + (size_t)f * 80;
        const float* wf = W_hat + (size_t)f * (32 * 80);
        float* yf = Y_hat + (size_t)f * 64;

        __m512 x_re[5], x_ims[5];
        for (int g = 0; g < 5; ++g) {
            __m512 x = _mm512_loadu_ps(xf + g * 16);
            x_re[g] = _mm512_moveldup_ps(x);
            x_ims[g] = _mm512_mul_ps(_mm512_movehdup_ps(x), sign_alt);
        }

        for (int oc = 0; oc < 32; oc += 2) {
            const float* wrow0 = wf + (size_t)oc * 80;
            const float* wrow1 = wrow0 + 80;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (int g = 0; g < 5; ++g) {
                __m512 w0 = _mm512_loadu_ps(wrow0 + g * 16);
                __m512 w1 = _mm512_loadu_ps(wrow1 + g * 16);
                acc0 = _mm512_fmadd_ps(w0, x_re[g], acc0);
                acc0 = _mm512_fmadd_ps(_mm512_permute_ps(w0, 0xB1), x_ims[g], acc0);
                acc1 = _mm512_fmadd_ps(w1, x_re[g], acc1);
                acc1 = _mm512_fmadd_ps(_mm512_permute_ps(w1, 0xB1), x_ims[g], acc1);
            }
            float tmp0[16], tmp1[16];
            _mm512_storeu_ps(tmp0, acc0);
            _mm512_storeu_ps(tmp1, acc1);
            yf[2 * oc + 0] = tmp0[0] + tmp0[2] + tmp0[4] + tmp0[6] + tmp0[8] + tmp0[10] + tmp0[12] + tmp0[14];
            yf[2 * oc + 1] = tmp0[1] + tmp0[3] + tmp0[5] + tmp0[7] + tmp0[9] + tmp0[11] + tmp0[13] + tmp0[15];
            yf[2 * (oc + 1) + 0] = tmp1[0] + tmp1[2] + tmp1[4] + tmp1[6] + tmp1[8] + tmp1[10] + tmp1[12] + tmp1[14];
            yf[2 * (oc + 1) + 1] = tmp1[1] + tmp1[3] + tmp1[5] + tmp1[7] + tmp1[9] + tmp1[11] + tmp1[13] + tmp1[15];
        }
    }
}
