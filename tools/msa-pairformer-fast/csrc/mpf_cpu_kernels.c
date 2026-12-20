#define _GNU_SOURCE
#include "mpf_cpu_kernels.h"

#include <dlfcn.h>
#include <stddef.h>

#define MPF_CBLAS_ROW_MAJOR 101
#define MPF_CBLAS_NO_TRANS  111
#define MPF_CBLAS_TRANS     112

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

int mpf_cpu_init(void) {
    if (g_inited) {
        return g_sgemm != NULL ? 1 : 0;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        g_has_avx2 = 1;
    }
#endif
    const char *candidates[] = {
        "libopenblas.so.0",
        "libopenblas.so",
        "/usr/lib/x86_64-linux-gnu/libopenblas.so.0",
        "/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so.0",
        NULL
    };
    for (int i = 0; candidates[i] != NULL; ++i) {
        void *hdl = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (!hdl) continue;
        cblas_sgemm_fn sym = (cblas_sgemm_fn)dlsym(hdl, "cblas_sgemm");
        if (sym) {
            openblas_set_threads_fn set_t = (openblas_set_threads_fn)dlsym(hdl, "openblas_set_num_threads");
            if (set_t) set_t(1);
            g_sgemm = sym;
            break;
        }
    }
    g_inited = 1;
    return g_sgemm != NULL ? 1 : 0;
}

int mpf_cpu_has_avx2(void) {
    if (!g_inited) mpf_cpu_init();
    return g_has_avx2;
}

int mpf_cpu_has_openblas(void) {
    if (!g_inited) mpf_cpu_init();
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
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += am[k] * bn[k];
            cm[n] = (beta == 0.0f) ? s : (beta * cm[n] + s);
        }
    }
}

static void fallback_sgemm_nn(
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
            float a = am[k];
            const float *bk = B + (size_t)k * ldb;
            for (int n = 0; n < N; ++n) cm[n] += a * bk[n];
        }
    }
}

static void fallback_sgemm_tn(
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
            float a = ak[m];
            float *cm = C + (size_t)m * ldc;
            for (int n = 0; n < N; ++n) cm[n] += a * bk[n];
        }
    }
}

void mpf_cpu_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
) {
    if (!g_inited) mpf_cpu_init();
    if (g_sgemm) {
        g_sgemm(MPF_CBLAS_ROW_MAJOR, MPF_CBLAS_NO_TRANS, MPF_CBLAS_TRANS,
                M, N, K, 1.0f, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    if (g_has_avx2) {
        mpf_cpu_avx2_sgemm_nt(M, N, K, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    fallback_sgemm_nt(M, N, K, A, lda, B, ldb, beta, C, ldc);
}

void mpf_cpu_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
) {
    if (!g_inited) mpf_cpu_init();
    if (g_sgemm) {
        g_sgemm(MPF_CBLAS_ROW_MAJOR, MPF_CBLAS_NO_TRANS, MPF_CBLAS_NO_TRANS,
                M, N, K, 1.0f, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    if (g_has_avx2) {
        mpf_cpu_avx2_sgemm_nn(M, N, K, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    fallback_sgemm_nn(M, N, K, A, lda, B, ldb, beta, C, ldc);
}

void mpf_cpu_sgemm_tn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
) {
    if (!g_inited) mpf_cpu_init();
    if (g_sgemm) {
        g_sgemm(MPF_CBLAS_ROW_MAJOR, MPF_CBLAS_TRANS, MPF_CBLAS_NO_TRANS,
                M, N, K, 1.0f, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    if (g_has_avx2) {
        mpf_cpu_avx2_sgemm_tn(M, N, K, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    fallback_sgemm_tn(M, N, K, A, lda, B, ldb, beta, C, ldc);
}
