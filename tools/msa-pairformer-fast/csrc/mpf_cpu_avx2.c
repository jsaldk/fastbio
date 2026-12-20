#include "mpf_cpu_kernels.h"

#include <immintrin.h>
#include <stddef.h>

static inline float hsum256(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    __m128 s1 = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s1);
    return _mm_cvtss_f32(_mm_add_ss(s1, sh));
}

void mpf_cpu_avx2_sgemm_nt(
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
            __m256 v0 = _mm256_setzero_ps();
            __m256 v1 = _mm256_setzero_ps();
            __m256 v2 = _mm256_setzero_ps();
            __m256 v3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 va = _mm256_loadu_ps(am + k);
                v0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0 + k), v0);
                v1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1 + k), v1);
                v2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2 + k), v2);
                v3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3 + k), v3);
            }
            float s0 = hsum256(v0);
            float s1 = hsum256(v1);
            float s2 = hsum256(v2);
            float s3 = hsum256(v3);
            for (; k < K; ++k) {
                float a = am[k];
                s0 += a * b0[k];
                s1 += a * b1[k];
                s2 += a * b2[k];
                s3 += a * b3[k];
            }
            if (beta == 0.0f) {
                cm[n + 0] = s0; cm[n + 1] = s1; cm[n + 2] = s2; cm[n + 3] = s3;
            } else {
                cm[n + 0] = beta * cm[n + 0] + s0;
                cm[n + 1] = beta * cm[n + 1] + s1;
                cm[n + 2] = beta * cm[n + 2] + s2;
                cm[n + 3] = beta * cm[n + 3] + s3;
            }
        }
        for (; n < N; ++n) {
            const float *bn = B + (size_t)n * ldb;
            __m256 v0 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                v0 = _mm256_fmadd_ps(_mm256_loadu_ps(am + k), _mm256_loadu_ps(bn + k), v0);
            }
            float s = hsum256(v0);
            for (; k < K; ++k) s += am[k] * bn[k];
            cm[n] = (beta == 0.0f) ? s : (beta * cm[n] + s);
        }
    }
}

void mpf_cpu_avx2_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
) {
    for (int m = 0; m < M; ++m) {
        float *cm = C + (size_t)m * ldc;
        if (beta == 0.0f) {
            for (int n = 0; n < N; ++n) cm[n] = 0.0f;
        } else if (beta != 1.0f) {
            for (int n = 0; n < N; ++n) cm[n] *= beta;
        }
        const float *am = A + (size_t)m * lda;
        for (int k = 0; k < K; ++k) {
            __m256 va = _mm256_set1_ps(am[k]);
            const float *bk = B + (size_t)k * ldb;
            int n = 0;
            for (; n + 7 < N; n += 8) {
                __m256 vc = _mm256_loadu_ps(cm + n);
                vc = _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + n), vc);
                _mm256_storeu_ps(cm + n, vc);
            }
            for (; n < N; ++n) cm[n] += am[k] * bk[n];
        }
    }
}

void mpf_cpu_avx2_sgemm_tn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
) {
    for (int m = 0; m < M; ++m) {
        float *cm = C + (size_t)m * ldc;
        if (beta == 0.0f) {
            for (int n = 0; n < N; ++n) cm[n] = 0.0f;
        } else if (beta != 1.0f) {
            for (int n = 0; n < N; ++n) cm[n] *= beta;
        }
    }
    for (int k = 0; k < K; ++k) {
        const float *ak = A + (size_t)k * lda;
        const float *bk = B + (size_t)k * ldb;
        for (int m = 0; m < M; ++m) {
            __m256 va = _mm256_set1_ps(ak[m]);
            float *cm = C + (size_t)m * ldc;
            int n = 0;
            for (; n + 7 < N; n += 8) {
                __m256 vc = _mm256_loadu_ps(cm + n);
                vc = _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + n), vc);
                _mm256_storeu_ps(cm + n, vc);
            }
            for (; n < N; ++n) cm[n] += ak[m] * bk[n];
        }
    }
}
