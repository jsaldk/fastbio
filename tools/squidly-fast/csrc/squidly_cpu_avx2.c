#include "squidly_cpu_kernels.h"

#include <immintrin.h>

static inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

void squidly_cpu_avx2_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
) {
    for (int m = 0; m < M; ++m) {
        const float *am = A + (size_t)m * lda;
        float *cm = C + (size_t)m * ldc;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const float *b0 = B + (size_t)(n + 0) * ldb;
            const float *b1 = B + (size_t)(n + 1) * ldb;
            const float *b2 = B + (size_t)(n + 2) * ldb;
            const float *b3 = B + (size_t)(n + 3) * ldb;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 av = _mm256_loadu_ps(am + k);
                acc0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b0 + k), acc0);
                acc1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b1 + k), acc1);
                acc2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b2 + k), acc2);
                acc3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b3 + k), acc3);
            }
            float s0 = hsum256_ps(acc0);
            float s1 = hsum256_ps(acc1);
            float s2 = hsum256_ps(acc2);
            float s3 = hsum256_ps(acc3);
            for (; k < K; ++k) {
                float a = am[k];
                s0 += a * b0[k];
                s1 += a * b1[k];
                s2 += a * b2[k];
                s3 += a * b3[k];
            }
            if (beta == 0.0f) {
                cm[n + 0] = s0;
                cm[n + 1] = s1;
                cm[n + 2] = s2;
                cm[n + 3] = s3;
            } else {
                cm[n + 0] = beta * cm[n + 0] + s0;
                cm[n + 1] = beta * cm[n + 1] + s1;
                cm[n + 2] = beta * cm[n + 2] + s2;
                cm[n + 3] = beta * cm[n + 3] + s3;
            }
        }
        for (; n < N; ++n) {
            const float *bn = B + (size_t)n * ldb;
            __m256 acc = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(am + k), _mm256_loadu_ps(bn + k), acc);
            }
            float s = hsum256_ps(acc);
            for (; k < K; ++k) s += am[k] * bn[k];
            cm[n] = (beta == 0.0f) ? s : (beta * cm[n] + s);
        }
    }
}

/* Fused AVX2+FMA matvec: out[r] = xg[r] + bias[r] + dot(W[r, 0..K], h[0..K]) for r in 0..R */
void squidly_cpu_avx2_matvec_add(
    int R, int K,
    const float *W,
    const float *h,
    const float *xg,
    const float *bias,
    float *out
) {
    int r = 0;
    for (; r + 3 < R; r += 4) {
        const float *w0 = W + (size_t)(r + 0) * K;
        const float *w1 = W + (size_t)(r + 1) * K;
        const float *w2 = W + (size_t)(r + 2) * K;
        const float *w3 = W + (size_t)(r + 3) * K;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int k = 0;
        for (; k + 7 < K; k += 8) {
            __m256 hv = _mm256_loadu_ps(h + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), hv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), hv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), hv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), hv, a3);
        }
        float s0 = hsum256_ps(a0);
        float s1 = hsum256_ps(a1);
        float s2 = hsum256_ps(a2);
        float s3 = hsum256_ps(a3);
        for (; k < K; ++k) {
            float hv = h[k];
            s0 += w0[k] * hv;
            s1 += w1[k] * hv;
            s2 += w2[k] * hv;
            s3 += w3[k] * hv;
        }
        out[r + 0] = xg[r + 0] + bias[r + 0] + s0;
        out[r + 1] = xg[r + 1] + bias[r + 1] + s1;
        out[r + 2] = xg[r + 2] + bias[r + 2] + s2;
        out[r + 3] = xg[r + 3] + bias[r + 3] + s3;
    }
    for (; r < R; ++r) {
        const float *wr = W + (size_t)r * K;
        __m256 a = _mm256_setzero_ps();
        int k = 0;
        for (; k + 7 < K; k += 8) {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(h + k), a);
        }
        float s = hsum256_ps(a);
        for (; k < K; ++k) s += wr[k] * h[k];
        out[r] = xg[r] + bias[r] + s;
    }
}
