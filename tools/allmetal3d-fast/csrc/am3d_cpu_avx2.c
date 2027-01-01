#include "am3d_kernels.h"
#include <immintrin.h>
#include <string.h>

#define AM3D_AVX2_KB 128
#define AM3D_AVX2_NB 128

/* AVX2+FMA SGEMM: C[M, N] = (accumulate ? C : 0) + A[M, K] * B[K, N]
 * L2-tiled (n0=128, k0=128 -> 64 KiB packed B panel) with contiguous B-panel
 * packing to eliminate 4 KiB cache-set aliasing at ldb=1024, and a 6x16
 * register-blocked micro-kernel (12 YMM accumulators, 2 B, 1 A = 15 YMM)
 * with 4x16/2x16/1x16 tails. */
static inline void am3d_avx2_gemm_panel(
    int M, int nb, int kb,
    const float* A, int lda, int k0,
    const float* Bp, int ldbp,
    float* C, int ldc, int n0
) {
    int m = 0;
    for (; m + 6 <= M; m += 6) {
        const float* a0 = A + (size_t)(m + 0) * lda + k0;
        const float* a1 = A + (size_t)(m + 1) * lda + k0;
        const float* a2 = A + (size_t)(m + 2) * lda + k0;
        const float* a3 = A + (size_t)(m + 3) * lda + k0;
        const float* a4 = A + (size_t)(m + 4) * lda + k0;
        const float* a5 = A + (size_t)(m + 5) * lda + k0;
        float* cm0 = C + (size_t)(m + 0) * ldc + n0;
        float* cm1 = C + (size_t)(m + 1) * ldc + n0;
        float* cm2 = C + (size_t)(m + 2) * ldc + n0;
        float* cm3 = C + (size_t)(m + 3) * ldc + n0;
        float* cm4 = C + (size_t)(m + 4) * ldc + n0;
        float* cm5 = C + (size_t)(m + 5) * ldc + n0;

        int n = 0;
        for (; n + 16 <= nb; n += 16) {
            __m256 c00 = _mm256_loadu_ps(cm0 + n);
            __m256 c01 = _mm256_loadu_ps(cm0 + n + 8);
            __m256 c10 = _mm256_loadu_ps(cm1 + n);
            __m256 c11 = _mm256_loadu_ps(cm1 + n + 8);
            __m256 c20 = _mm256_loadu_ps(cm2 + n);
            __m256 c21 = _mm256_loadu_ps(cm2 + n + 8);
            __m256 c30 = _mm256_loadu_ps(cm3 + n);
            __m256 c31 = _mm256_loadu_ps(cm3 + n + 8);
            __m256 c40 = _mm256_loadu_ps(cm4 + n);
            __m256 c41 = _mm256_loadu_ps(cm4 + n + 8);
            __m256 c50 = _mm256_loadu_ps(cm5 + n);
            __m256 c51 = _mm256_loadu_ps(cm5 + n + 8);

            const float* bk = Bp + n;
            for (int k = 0; k < kb; ++k) {
                __m256 b0 = _mm256_loadu_ps(bk);
                __m256 b1 = _mm256_loadu_ps(bk + 8);
                __m256 av;
                av = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
                av = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
                av = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
                av = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
                av = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
                av = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
                bk += ldbp;
            }

            _mm256_storeu_ps(cm0 + n, c00); _mm256_storeu_ps(cm0 + n + 8, c01);
            _mm256_storeu_ps(cm1 + n, c10); _mm256_storeu_ps(cm1 + n + 8, c11);
            _mm256_storeu_ps(cm2 + n, c20); _mm256_storeu_ps(cm2 + n + 8, c21);
            _mm256_storeu_ps(cm3 + n, c30); _mm256_storeu_ps(cm3 + n + 8, c31);
            _mm256_storeu_ps(cm4 + n, c40); _mm256_storeu_ps(cm4 + n + 8, c41);
            _mm256_storeu_ps(cm5 + n, c50); _mm256_storeu_ps(cm5 + n + 8, c51);
        }
        for (; n < nb; ++n) {
            const float* bk = Bp + n;
            float s0 = cm0[n], s1 = cm1[n], s2 = cm2[n];
            float s3 = cm3[n], s4 = cm4[n], s5 = cm5[n];
            for (int k = 0; k < kb; ++k) {
                float bv = *bk;
                s0 += a0[k] * bv; s1 += a1[k] * bv; s2 += a2[k] * bv;
                s3 += a3[k] * bv; s4 += a4[k] * bv; s5 += a5[k] * bv;
                bk += ldbp;
            }
            cm0[n] = s0; cm1[n] = s1; cm2[n] = s2;
            cm3[n] = s3; cm4[n] = s4; cm5[n] = s5;
        }
    }
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + (size_t)(m + 0) * lda + k0;
        const float* a1 = A + (size_t)(m + 1) * lda + k0;
        const float* a2 = A + (size_t)(m + 2) * lda + k0;
        const float* a3 = A + (size_t)(m + 3) * lda + k0;
        float* cm0 = C + (size_t)(m + 0) * ldc + n0;
        float* cm1 = C + (size_t)(m + 1) * ldc + n0;
        float* cm2 = C + (size_t)(m + 2) * ldc + n0;
        float* cm3 = C + (size_t)(m + 3) * ldc + n0;

        int n = 0;
        for (; n + 16 <= nb; n += 16) {
            __m256 c00 = _mm256_loadu_ps(cm0 + n);
            __m256 c01 = _mm256_loadu_ps(cm0 + n + 8);
            __m256 c10 = _mm256_loadu_ps(cm1 + n);
            __m256 c11 = _mm256_loadu_ps(cm1 + n + 8);
            __m256 c20 = _mm256_loadu_ps(cm2 + n);
            __m256 c21 = _mm256_loadu_ps(cm2 + n + 8);
            __m256 c30 = _mm256_loadu_ps(cm3 + n);
            __m256 c31 = _mm256_loadu_ps(cm3 + n + 8);

            const float* bk = Bp + n;
            for (int k = 0; k < kb; ++k) {
                __m256 b0 = _mm256_loadu_ps(bk);
                __m256 b1 = _mm256_loadu_ps(bk + 8);
                __m256 av;
                av = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
                av = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
                av = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
                av = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
                bk += ldbp;
            }

            _mm256_storeu_ps(cm0 + n, c00); _mm256_storeu_ps(cm0 + n + 8, c01);
            _mm256_storeu_ps(cm1 + n, c10); _mm256_storeu_ps(cm1 + n + 8, c11);
            _mm256_storeu_ps(cm2 + n, c20); _mm256_storeu_ps(cm2 + n + 8, c21);
            _mm256_storeu_ps(cm3 + n, c30); _mm256_storeu_ps(cm3 + n + 8, c31);
        }
        for (; n < nb; ++n) {
            float s0 = cm0[n], s1 = cm1[n], s2 = cm2[n], s3 = cm3[n];
            const float* bk = Bp + n;
            for (int k = 0; k < kb; ++k) {
                float bv = *bk;
                s0 += a0[k] * bv; s1 += a1[k] * bv; s2 += a2[k] * bv; s3 += a3[k] * bv;
                bk += ldbp;
            }
            cm0[n] = s0; cm1[n] = s1; cm2[n] = s2; cm3[n] = s3;
        }
    }
    for (; m + 2 <= M; m += 2) {
        const float* a0 = A + (size_t)(m + 0) * lda + k0;
        const float* a1 = A + (size_t)(m + 1) * lda + k0;
        float* cm0 = C + (size_t)(m + 0) * ldc + n0;
        float* cm1 = C + (size_t)(m + 1) * ldc + n0;

        int n = 0;
        for (; n + 16 <= nb; n += 16) {
            __m256 c00 = _mm256_loadu_ps(cm0 + n);
            __m256 c01 = _mm256_loadu_ps(cm0 + n + 8);
            __m256 c10 = _mm256_loadu_ps(cm1 + n);
            __m256 c11 = _mm256_loadu_ps(cm1 + n + 8);

            const float* bk = Bp + n;
            for (int k = 0; k < kb; ++k) {
                __m256 b0 = _mm256_loadu_ps(bk);
                __m256 b1 = _mm256_loadu_ps(bk + 8);
                __m256 av;
                av = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
                av = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
                bk += ldbp;
            }

            _mm256_storeu_ps(cm0 + n, c00); _mm256_storeu_ps(cm0 + n + 8, c01);
            _mm256_storeu_ps(cm1 + n, c10); _mm256_storeu_ps(cm1 + n + 8, c11);
        }
        for (; n < nb; ++n) {
            float s0 = cm0[n], s1 = cm1[n];
            const float* bk = Bp + n;
            for (int k = 0; k < kb; ++k) {
                float bv = *bk;
                s0 += a0[k] * bv; s1 += a1[k] * bv;
                bk += ldbp;
            }
            cm0[n] = s0; cm1[n] = s1;
        }
    }
    for (; m < M; ++m) {
        const float* am = A + (size_t)m * lda + k0;
        float* cm = C + (size_t)m * ldc + n0;
        int n = 0;
        for (; n + 16 <= nb; n += 16) {
            __m256 c0 = _mm256_loadu_ps(cm + n);
            __m256 c1 = _mm256_loadu_ps(cm + n + 8);
            const float* bk = Bp + n;
            for (int k = 0; k < kb; ++k) {
                __m256 av = _mm256_broadcast_ss(am + k);
                c0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk), c0);
                c1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 8), c1);
                bk += ldbp;
            }
            _mm256_storeu_ps(cm + n, c0);
            _mm256_storeu_ps(cm + n + 8, c1);
        }
        for (; n + 8 <= nb; n += 8) {
            __m256 c0 = _mm256_loadu_ps(cm + n);
            const float* bk = Bp + n;
            for (int k = 0; k < kb; ++k) {
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(am + k), _mm256_loadu_ps(bk), c0);
                bk += ldbp;
            }
            _mm256_storeu_ps(cm + n, c0);
        }
        for (; n < nb; ++n) {
            float s = cm[n];
            const float* bk = Bp + n;
            for (int k = 0; k < kb; ++k) { s += am[k] * *bk; bk += ldbp; }
            cm[n] = s;
        }
    }
}

void am3d_sgemm_avx2_p(
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    int accumulate,
    float* packed_b
) {
    if (!accumulate) {
        const __m256 z = _mm256_setzero_ps();
        for (int m = 0; m < M; ++m) {
            float* cm = C + (size_t)m * ldc;
            int n = 0;
            for (; n + 8 <= N; n += 8) _mm256_storeu_ps(cm + n, z);
            for (; n < N; ++n) cm[n] = 0.0f;
        }
    }

    for (int n0 = 0; n0 < N; n0 += AM3D_AVX2_NB) {
        int nb = N - n0;
        if (nb > AM3D_AVX2_NB) nb = AM3D_AVX2_NB;

        for (int k0 = 0; k0 < K; k0 += AM3D_AVX2_KB) {
            int kb = K - k0;
            if (kb > AM3D_AVX2_KB) kb = AM3D_AVX2_KB;

            const int use_pack = (packed_b != NULL && ldb >= 256);
            const float* Bp = B + (size_t)k0 * ldb + n0;
            int ldbp = ldb;
            if (use_pack) {
                const size_t row_bytes = (size_t)nb * sizeof(float);
                for (int k = 0; k < kb; ++k) {
                    memcpy(packed_b + (size_t)k * AM3D_AVX2_NB, Bp + (size_t)k * ldb, row_bytes);
                }
                Bp = packed_b;
                ldbp = AM3D_AVX2_NB;
            }
            am3d_avx2_gemm_panel(M, nb, kb, A, lda, k0, Bp, ldbp, C, ldc, n0);
        }
    }
}

/* Pack each (n0, k0) tile of B ONCE into L2-hot packed_b and reuse it across all n_kd outputs.
 * Bit-exact to calling am3d_sgemm_avx2_p n_kd times with the same B, with 6x fewer B reads. */
void am3d_sgemm_avx2_multi_kd(
    int M, int N, int K,
    int n_kd,
    const float* const* As, int lda,
    const float* B, int ldb,
    float* const* Cs, int ldc,
    const int* accs,
    float* packed_b
) {
    const __m256 z = _mm256_setzero_ps();
    for (int j = 0; j < n_kd; ++j) {
        if (!accs[j]) {
            float* C = Cs[j];
            for (int m = 0; m < M; ++m) {
                float* cm = C + (size_t)m * ldc;
                int n = 0;
                for (; n + 8 <= N; n += 8) _mm256_storeu_ps(cm + n, z);
                for (; n < N; ++n) cm[n] = 0.0f;
            }
        }
    }

    for (int n0 = 0; n0 < N; n0 += AM3D_AVX2_NB) {
        int nb = N - n0;
        if (nb > AM3D_AVX2_NB) nb = AM3D_AVX2_NB;

        for (int k0 = 0; k0 < K; k0 += AM3D_AVX2_KB) {
            int kb = K - k0;
            if (kb > AM3D_AVX2_KB) kb = AM3D_AVX2_KB;

            const int use_pack = (packed_b != NULL && ldb >= 256);
            const float* Bp = B + (size_t)k0 * ldb + n0;
            int ldbp = ldb;
            if (use_pack) {
                const size_t row_bytes = (size_t)nb * sizeof(float);
                for (int k = 0; k < kb; ++k) {
                    memcpy(packed_b + (size_t)k * AM3D_AVX2_NB, Bp + (size_t)k * ldb, row_bytes);
                }
                Bp = packed_b;
                ldbp = AM3D_AVX2_NB;
            }
            for (int j = 0; j < n_kd; ++j) {
                am3d_avx2_gemm_panel(M, nb, kb, As[j], lda, k0, Bp, ldbp, Cs[j], ldc, n0);
            }
        }
    }
}

static const uint8_t AM3D_BITREV64_AVX2[64] = {
     0, 32, 16, 48,  8, 40, 24, 56,  4, 36, 20, 52, 12, 44, 28, 60,
     2, 34, 18, 50, 10, 42, 26, 58,  6, 38, 22, 54, 14, 46, 30, 62,
     1, 33, 17, 49,  9, 41, 25, 57,  5, 37, 21, 53, 13, 45, 29, 61,
     3, 35, 19, 51, 11, 43, 27, 59,  7, 39, 23, 55, 15, 47, 31, 63
};

/* Vectorized 8-wide 64-point radix-2 FFT/IFFT over de-interleaved [64][8] real/imag lanes. */
void am3d_fft64_x8_avx2(float re[64][8], float im[64][8], const float* tw_re, const float* tw_im, int dir) {
    for (int i = 0; i < 64; ++i) {
        int j = AM3D_BITREV64_AVX2[i];
        if (i < j) {
            __m256 tri = _mm256_loadu_ps(re[i]);
            __m256 trj = _mm256_loadu_ps(re[j]);
            _mm256_storeu_ps(re[i], trj);
            _mm256_storeu_ps(re[j], tri);
            __m256 tii = _mm256_loadu_ps(im[i]);
            __m256 tij = _mm256_loadu_ps(im[j]);
            _mm256_storeu_ps(im[i], tij);
            _mm256_storeu_ps(im[j], tii);
        }
    }
    const float sign = (dir > 0) ? 1.0f : -1.0f;
    for (int len = 2; len <= 64; len <<= 1) {
        int half = len >> 1;
        int step = 64 / len;
        for (int i = 0; i < 64; i += len) {
            for (int j = 0; j < half; ++j) {
                int tw_idx = j * step;
                __m256 wr = _mm256_set1_ps(tw_re[tw_idx]);
                __m256 wi = _mm256_set1_ps(tw_im[tw_idx] * sign);
                int u = i + j;
                int v = u + half;
                __m256 ru = _mm256_loadu_ps(re[u]);
                __m256 iu = _mm256_loadu_ps(im[u]);
                __m256 rv = _mm256_loadu_ps(re[v]);
                __m256 iv = _mm256_loadu_ps(im[v]);
                __m256 vr = _mm256_fmsub_ps(rv, wr, _mm256_mul_ps(iv, wi));
                __m256 vi = _mm256_fmadd_ps(rv, wi, _mm256_mul_ps(iv, wr));
                _mm256_storeu_ps(re[v], _mm256_sub_ps(ru, vr));
                _mm256_storeu_ps(im[v], _mm256_sub_ps(iu, vi));
                _mm256_storeu_ps(re[u], _mm256_add_ps(ru, vr));
                _mm256_storeu_ps(im[u], _mm256_add_ps(iu, vi));
            }
        }
    }
}

void am3d_sgemm_avx2(
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    int accumulate
) {
    am3d_sgemm_avx2_p(M, N, K, A, lda, B, ldb, C, ldc, accumulate, NULL);
}

/* Complex GEMV over F=64*64*33 frequency bins:
 * Loads X_hat[f, 0..80] once per frequency bin into registers instead of
 * reloading 32 times per bin, and processes 2 output channels at a time. */
void am3d_cgemv_f_avx2(const float* W_hat, const float* X_hat, float* Y_hat, int F) {
    for (int f = 0; f < F; ++f) {
        const float* xf = X_hat + (size_t)f * 80;
        const float* wf = W_hat + (size_t)f * (32 * 80);
        float* yf = Y_hat + (size_t)f * 64;

        __m256 x_re[10], x_im[10];
        for (int g = 0; g < 10; ++g) {
            __m256 x = _mm256_loadu_ps(xf + g * 8);
            x_re[g] = _mm256_moveldup_ps(x);
            x_im[g] = _mm256_movehdup_ps(x);
        }

        for (int oc = 0; oc < 32; oc += 2) {
            const float* wrow0 = wf + (size_t)oc * 80;
            const float* wrow1 = wrow0 + 80;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (int g = 0; g < 10; ++g) {
                __m256 w0 = _mm256_loadu_ps(wrow0 + g * 8);
                __m256 w1 = _mm256_loadu_ps(wrow1 + g * 8);
                __m256 p0 = _mm256_addsub_ps(
                    _mm256_mul_ps(w0, x_re[g]),
                    _mm256_mul_ps(_mm256_permute_ps(w0, 0xB1), x_im[g])
                );
                __m256 p1 = _mm256_addsub_ps(
                    _mm256_mul_ps(w1, x_re[g]),
                    _mm256_mul_ps(_mm256_permute_ps(w1, 0xB1), x_im[g])
                );
                acc0 = _mm256_add_ps(acc0, p0);
                acc1 = _mm256_add_ps(acc1, p1);
            }
            __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
            s0 = _mm_add_ps(s0, _mm_movehl_ps(s0, s0));
            yf[2 * oc + 0] = _mm_cvtss_f32(s0);
            yf[2 * oc + 1] = _mm_cvtss_f32(_mm_shuffle_ps(s0, s0, 1));

            __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(acc1), _mm256_extractf128_ps(acc1, 1));
            s1 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
            yf[2 * (oc + 1) + 0] = _mm_cvtss_f32(s1);
            yf[2 * (oc + 1) + 1] = _mm_cvtss_f32(_mm_shuffle_ps(s1, s1, 1));
        }
    }
}
