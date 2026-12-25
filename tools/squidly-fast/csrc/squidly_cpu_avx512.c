#include "squidly_cpu_kernels.h"

#include <immintrin.h>

static inline float f16_to_f32_scalar_avx512(uint16_t h) {
    __m256i vi = _mm256_zextsi128_si256(_mm_cvtsi32_si128((int)h));
    __m512 vf = _mm512_cvtph_ps(vi);
    return _mm512_cvtss_f32(vf);
}

void squidly_cpu_avx512_sgemm_nt(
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
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            int k = 0;
            for (; k + 15 < K; k += 16) {
                __m512 av = _mm512_loadu_ps(am + k);
                acc0 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b0 + k), acc0);
                acc1 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b1 + k), acc1);
                acc2 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b2 + k), acc2);
                acc3 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b3 + k), acc3);
            }
            float s0 = _mm512_reduce_add_ps(acc0);
            float s1 = _mm512_reduce_add_ps(acc1);
            float s2 = _mm512_reduce_add_ps(acc2);
            float s3 = _mm512_reduce_add_ps(acc3);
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
            __m512 acc = _mm512_setzero_ps();
            int k = 0;
            for (; k + 15 < K; k += 16) {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(am + k), _mm512_loadu_ps(bn + k), acc);
            }
            float s = _mm512_reduce_add_ps(acc);
            for (; k < K; ++k) s += am[k] * bn[k];
            cm[n] = (beta == 0.0f) ? s : (beta * cm[n] + s);
        }
    }
}

void squidly_cpu_avx512_matvec_add(
    int R, int K,
    const float *W,
    const float *h,
    const float *xg,
    const float *bias,
    float *out
) {
    int r = 0;
    for (; r + 7 < R; r += 8) {
        const float *w0 = W + (size_t)(r + 0) * K;
        const float *w1 = W + (size_t)(r + 1) * K;
        const float *w2 = W + (size_t)(r + 2) * K;
        const float *w3 = W + (size_t)(r + 3) * K;
        const float *w4 = W + (size_t)(r + 4) * K;
        const float *w5 = W + (size_t)(r + 5) * K;
        const float *w6 = W + (size_t)(r + 6) * K;
        const float *w7 = W + (size_t)(r + 7) * K;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        __m512 a4 = _mm512_setzero_ps();
        __m512 a5 = _mm512_setzero_ps();
        __m512 a6 = _mm512_setzero_ps();
        __m512 a7 = _mm512_setzero_ps();
        int k = 0;
        for (; k + 15 < K; k += 16) {
            __m512 hv = _mm512_loadu_ps(h + k);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + k), hv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + k), hv, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + k), hv, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + k), hv, a3);
            a4 = _mm512_fmadd_ps(_mm512_loadu_ps(w4 + k), hv, a4);
            a5 = _mm512_fmadd_ps(_mm512_loadu_ps(w5 + k), hv, a5);
            a6 = _mm512_fmadd_ps(_mm512_loadu_ps(w6 + k), hv, a6);
            a7 = _mm512_fmadd_ps(_mm512_loadu_ps(w7 + k), hv, a7);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        float s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2);
        float s3 = _mm512_reduce_add_ps(a3);
        float s4 = _mm512_reduce_add_ps(a4);
        float s5 = _mm512_reduce_add_ps(a5);
        float s6 = _mm512_reduce_add_ps(a6);
        float s7 = _mm512_reduce_add_ps(a7);
        for (; k < K; ++k) {
            float hv = h[k];
            s0 += w0[k] * hv;
            s1 += w1[k] * hv;
            s2 += w2[k] * hv;
            s3 += w3[k] * hv;
            s4 += w4[k] * hv;
            s5 += w5[k] * hv;
            s6 += w6[k] * hv;
            s7 += w7[k] * hv;
        }
        out[r + 0] = xg[r + 0] + bias[r + 0] + s0;
        out[r + 1] = xg[r + 1] + bias[r + 1] + s1;
        out[r + 2] = xg[r + 2] + bias[r + 2] + s2;
        out[r + 3] = xg[r + 3] + bias[r + 3] + s3;
        out[r + 4] = xg[r + 4] + bias[r + 4] + s4;
        out[r + 5] = xg[r + 5] + bias[r + 5] + s5;
        out[r + 6] = xg[r + 6] + bias[r + 6] + s6;
        out[r + 7] = xg[r + 7] + bias[r + 7] + s7;
    }
    for (; r < R; ++r) {
        const float *wr = W + (size_t)r * K;
        __m512 a = _mm512_setzero_ps();
        int k = 0;
        for (; k + 15 < K; k += 16) {
            a = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k), _mm512_loadu_ps(h + k), a);
        }
        float s = _mm512_reduce_add_ps(a);
        for (; k < K; ++k) s += wr[k] * h[k];
        out[r] = xg[r] + bias[r] + s;
    }
}

void squidly_cpu_avx512_f16_to_f32(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m256i h16 = _mm256_loadu_si256((const __m256i *)(src + i));
        __m512 f16 = _mm512_cvtph_ps(h16);
        _mm512_storeu_ps(dst + i, f16);
    }
    for (; i < n; ++i) {
        dst[i] = f16_to_f32_scalar_avx512(src[i]);
    }
}

void squidly_cpu_avx512_gemm_f16_nt_rows(
    int M, int n_start, int n_end, int K,
    const float *A, int lda,
    const uint16_t *B_f16, int ldb,
    float *C, int ldc,
    const float *bias
) {
    for (int n = n_start; n < n_end; ++n) {
        const uint16_t *br = B_f16 + (size_t)n * ldb;
        float bv = bias ? bias[n] : 0.0f;
        int m = 0;
        for (; m + 3 < M; m += 4) {
            const float *a0 = A + (size_t)(m + 0) * lda;
            const float *a1 = A + (size_t)(m + 1) * lda;
            const float *a2 = A + (size_t)(m + 2) * lda;
            const float *a3 = A + (size_t)(m + 3) * lda;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            int k = 0;
            for (; k + 15 < K; k += 16) {
                __m512 w = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(br + k)));
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + k), w, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a1 + k), w, acc1);
                acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a2 + k), w, acc2);
                acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a3 + k), w, acc3);
            }
            float s0 = _mm512_reduce_add_ps(acc0);
            float s1 = _mm512_reduce_add_ps(acc1);
            float s2 = _mm512_reduce_add_ps(acc2);
            float s3 = _mm512_reduce_add_ps(acc3);
            for (; k < K; ++k) {
                float w = f16_to_f32_scalar_avx512(br[k]);
                s0 += a0[k] * w;
                s1 += a1[k] * w;
                s2 += a2[k] * w;
                s3 += a3[k] * w;
            }
            C[(size_t)(m + 0) * ldc + n] = bv + s0;
            C[(size_t)(m + 1) * ldc + n] = bv + s1;
            C[(size_t)(m + 2) * ldc + n] = bv + s2;
            C[(size_t)(m + 3) * ldc + n] = bv + s3;
        }
        for (; m < M; ++m) {
            const float *am = A + (size_t)m * lda;
            __m512 acc = _mm512_setzero_ps();
            int k = 0;
            for (; k + 15 < K; k += 16) {
                __m512 w = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(br + k)));
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(am + k), w, acc);
            }
            float s = _mm512_reduce_add_ps(acc);
            for (; k < K; ++k) {
                s += am[k] * f16_to_f32_scalar_avx512(br[k]);
            }
            C[(size_t)m * ldc + n] = bv + s;
        }
    }
}

float squidly_cpu_avx512_dot_f32(int K, const float *a, const float *b) {
    __m512 acc = _mm512_setzero_ps();
    int k = 0;
    for (; k + 15 < K; k += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; k < K; ++k) s += a[k] * b[k];
    return s;
}

void squidly_cpu_avx512_axpy_f32(int K, float alpha, const float *x, float *y) {
    __m512 av = _mm512_set1_ps(alpha);
    int k = 0;
    for (; k + 15 < K; k += 16) {
        __m512 yv = _mm512_loadu_ps(y + k);
        yv = _mm512_fmadd_ps(av, _mm512_loadu_ps(x + k), yv);
        _mm512_storeu_ps(y + k, yv);
    }
    for (; k < K; ++k) y[k] += alpha * x[k];
}
