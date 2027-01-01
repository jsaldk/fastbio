#define _GNU_SOURCE
#include "squidly_cpu_kernels.h"

#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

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

static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static int g_inited = 0;
static int g_has_avx2 = 0;
static int g_has_f16c = 0;
static int g_has_avx512f = 0;
static int g_isa_override = -1;
static cblas_sgemm_fn g_sgemm = NULL;

static void init_cpu_caps_once(void) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        g_has_avx2 = 1;
    }
    if (__builtin_cpu_supports("f16c")) {
        g_has_f16c = 1;
    }
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("fma")) {
        g_has_avx512f = 1;
    }
#endif
    const char *env_isa = getenv("SQUIDLY_ISA");
    if (env_isa && env_isa[0] != '\0') {
        if (strcasecmp(env_isa, "scalar") == 0) {
            __atomic_store_n(&g_isa_override, 0, __ATOMIC_RELEASE);
        } else if (strcasecmp(env_isa, "avx2") == 0) {
            __atomic_store_n(&g_isa_override, 1, __ATOMIC_RELEASE);
        } else if (strcasecmp(env_isa, "avx512") == 0 || strcasecmp(env_isa, "avx512f") == 0) {
            __atomic_store_n(&g_isa_override, 2, __ATOMIC_RELEASE);
        }
    }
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
    __atomic_store_n(&g_inited, 1, __ATOMIC_RELEASE);
}

static inline void ensure_init(void) {
    if (!__atomic_load_n(&g_inited, __ATOMIC_ACQUIRE)) {
        pthread_once(&g_init_once, init_cpu_caps_once);
    }
}

int squidly_cpu_init(void) {
    ensure_init();
    return g_sgemm != NULL ? 1 : 0;
}

int squidly_cpu_openblas_active(void) {
    ensure_init();
    int ov = __atomic_load_n(&g_isa_override, __ATOMIC_ACQUIRE);
    return (ov < 0 && g_sgemm != NULL) ? 1 : 0;
}

void squidly_cpu_set_isa_override(int mode) {
    ensure_init();
    __atomic_store_n(&g_isa_override, mode, __ATOMIC_RELEASE);
}

int squidly_cpu_isa_level(void) {
    ensure_init();
    int ov = __atomic_load_n(&g_isa_override, __ATOMIC_ACQUIRE);
    if (ov == 0) return 0;
    if (ov == 1) return g_has_avx2 ? 1 : 0;
    if (ov == 2) return g_has_avx512f ? 2 : (g_has_avx2 ? 1 : 0);
    if (g_has_avx512f) return 2;
    if (g_has_avx2) return 1;
    return 0;
}

static inline float f16_to_f32_scalar(uint16_t h) {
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
    return f;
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
    ensure_init();
    int ov = __atomic_load_n(&g_isa_override, __ATOMIC_ACQUIRE);
    if (ov < 0 && g_sgemm) {
        g_sgemm(
            SQ_CBLAS_ROW_MAJOR, SQ_CBLAS_NO_TRANS, SQ_CBLAS_TRANS,
            M, N, K,
            1.0f, A, lda, B, ldb,
            beta, C, ldc
        );
        return;
    }
    int lvl = squidly_cpu_isa_level();
    if (lvl == 2) {
        squidly_cpu_avx512_sgemm_nt(M, N, K, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    if (lvl == 1) {
        squidly_cpu_avx2_sgemm_nt(M, N, K, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    fallback_sgemm_nt(M, N, K, A, lda, B, ldb, beta, C, ldc);
}

void squidly_cpu_gemm_f16_nt_rows(
    int M, int n_start, int n_end, int K,
    const float *A, int lda,
    const uint16_t *B_f16, int ldb,
    float *C, int ldc,
    const float *bias
) {
    ensure_init();
    int lvl = squidly_cpu_isa_level();
    if (lvl == 2) {
        squidly_cpu_avx512_gemm_f16_nt_rows(M, n_start, n_end, K, A, lda, B_f16, ldb, C, ldc, bias);
        return;
    }
    if (lvl == 1 && g_has_f16c) {
        squidly_cpu_avx2_gemm_f16_nt_rows(M, n_start, n_end, K, A, lda, B_f16, ldb, C, ldc, bias);
        return;
    }
    for (int n = n_start; n < n_end; ++n) {
        const uint16_t *br = B_f16 + (size_t)n * ldb;
        float bv = bias ? bias[n] : 0.0f;
        int m = 0;
        for (; m + 3 < M; m += 4) {
            const float *a0 = A + (size_t)(m + 0) * lda;
            const float *a1 = A + (size_t)(m + 1) * lda;
            const float *a2 = A + (size_t)(m + 2) * lda;
            const float *a3 = A + (size_t)(m + 3) * lda;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = f16_to_f32_scalar(br[k]);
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
            float s = 0.0f;
            for (int k = 0; k < K; ++k) {
                s += am[k] * f16_to_f32_scalar(br[k]);
            }
            C[(size_t)m * ldc + n] = bv + s;
        }
    }
}

void squidly_cpu_matvec_add(
    int R, int K,
    const float *W,
    const float *h,
    const float *xg,
    const float *bias,
    float *out
) {
    ensure_init();
    int lvl = squidly_cpu_isa_level();
    if (lvl == 2) {
        squidly_cpu_avx512_matvec_add(R, K, W, h, xg, bias, out);
        return;
    }
    if (lvl == 1) {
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

float squidly_cpu_dot_f32(int K, const float *a, const float *b) {
    ensure_init();
    int lvl = squidly_cpu_isa_level();
    if (lvl == 2) return squidly_cpu_avx512_dot_f32(K, a, b);
    if (lvl == 1) return squidly_cpu_avx2_dot_f32(K, a, b);
    float s = 0.0f;
    for (int k = 0; k < K; ++k) s += a[k] * b[k];
    return s;
}

void squidly_cpu_axpy_f32(int K, float alpha, const float *x, float *y) {
    ensure_init();
    int lvl = squidly_cpu_isa_level();
    if (lvl == 2) {
        squidly_cpu_avx512_axpy_f32(K, alpha, x, y);
        return;
    }
    if (lvl == 1) {
        squidly_cpu_avx2_axpy_f32(K, alpha, x, y);
        return;
    }
    for (int k = 0; k < K; ++k) y[k] += alpha * x[k];
}

void squidly_cpu_f16_to_f32(const uint16_t *src, float *dst, size_t n) {
    ensure_init();
    int lvl = squidly_cpu_isa_level();
    if (lvl == 2) {
        squidly_cpu_avx512_f16_to_f32(src, dst, n);
        return;
    }
    if (lvl == 1 && g_has_f16c) {
        squidly_cpu_avx2_f16_to_f32(src, dst, n);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        dst[i] = f16_to_f32_scalar(src[i]);
    }
}

void squidly_cpu_gelu_erf_inplace(float *x, size_t n) {
    const float inv_sqrt2 = 0.7071067811865475f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
}
