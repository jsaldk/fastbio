#define _GNU_SOURCE
#include "squidly_cpu_kernels.h"

#include <dlfcn.h>
#include <math.h>
#include <string.h>

#define SQ_CBLAS_ROW_MAJOR 101
#define SQ_CBLAS_NO_TRANS  111
#define SQ_CBLAS_TRANS     112

typedef void (*cblas_sgemm_fn)(
    int order, int transa, int transb,
    int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc
);
typedef void (*openblas_set_threads_fn)(int num_threads);

static int g_inited = 0;
static int g_has_avx2 = 0;
static cblas_sgemm_fn g_sgemm = NULL;

int squidly_cpu_init(void) {
    if (g_inited) {
        return g_sgemm != NULL ? 1 : 0;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        g_has_avx2 = 1;
    }
#endif
    void *hdl = dlopen("libopenblas.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!hdl) {
        hdl = dlopen("libopenblas.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (hdl) {
        cblas_sgemm_fn sym = (cblas_sgemm_fn)dlsym(hdl, "cblas_sgemm");
        if (sym) {
            openblas_set_threads_fn set_t = (openblas_set_threads_fn)dlsym(hdl, "openblas_set_num_threads");
            if (set_t) {
                set_t(1);
            }
            g_sgemm = sym;
        }
    }
    g_inited = 1;
    return g_sgemm != NULL ? 1 : 0;
}

static void fallback_sgemm_nt(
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
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < K; ++k) {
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
            float s = 0.0f;
            for (int k = 0; k < K; ++k) {
                s += am[k] * bn[k];
            }
            cm[n] = (beta == 0.0f) ? s : (beta * cm[n] + s);
        }
    }
}

void squidly_cpu_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    squidly_cpu_sgemm_nt_accum(M, N, K, A, lda, B, ldb, 0.0f, C, ldc);
}

void squidly_cpu_sgemm_nt_accum(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
) {
    if (!g_inited) squidly_cpu_init();
    if (g_sgemm) {
        g_sgemm(
            SQ_CBLAS_ROW_MAJOR, SQ_CBLAS_NO_TRANS, SQ_CBLAS_TRANS,
            M, N, K,
            1.0f, A, lda, B, ldb,
            beta, C, ldc
        );
        return;
    }
    if (g_has_avx2) {
        squidly_cpu_avx2_sgemm_nt(M, N, K, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    fallback_sgemm_nt(M, N, K, A, lda, B, ldb, beta, C, ldc);
}

void squidly_cpu_matvec_add(
    int R, int K,
    const float *W,
    const float *h,
    const float *xg,
    const float *bias,
    float *out
) {
    if (!g_inited) squidly_cpu_init();
    if (g_has_avx2) {
        squidly_cpu_avx2_matvec_add(R, K, W, h, xg, bias, out);
        return;
    }
    for (int r = 0; r < R; ++r) {
        const float *wr = W + (size_t)r * K;
        float acc = xg[r] + bias[r];
        for (int k = 0; k < K; ++k) acc += wr[k] * h[k];
        out[r] = acc;
    }
}

void squidly_cpu_f16_to_f32(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint16_t h = src[i];
        uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
        uint32_t exp = (h >> 10) & 0x1fu;
        uint32_t mant = h & 0x03ffu;
        uint32_t u;
        if (exp == 0) {
            if (mant == 0) {
                u = sign;
            } else {
                exp = 1;
                while ((mant & 0x0400u) == 0) {
                    mant <<= 1;
                    exp--;
                }
                mant &= 0x03ffu;
                u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            u = sign | 0x7f800000u | (mant << 13);
        } else {
            u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
        float f;
        memcpy(&f, &u, sizeof(f));
        dst[i] = f;
    }
}

void squidly_cpu_gelu_erf_inplace(float *x, size_t n) {
    const float inv_sqrt2 = 0.7071067811865475f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
}
