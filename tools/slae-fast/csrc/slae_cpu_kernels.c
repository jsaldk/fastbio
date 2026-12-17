#define _GNU_SOURCE
#include "slae_cpu_kernels.h"

#include <dlfcn.h>
#include <math.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef ARCH_REQ_XCOMP_PERM
#define ARCH_REQ_XCOMP_PERM 0x1023
#endif
#ifndef XFEATURE_XTILEDATA
#define XFEATURE_XTILEDATA 18
#endif

/* CBLAS enum constants (standard across OpenBLAS/MKL/BLIS) */
#define SLAE_CBLAS_ROW_MAJOR 101
#define SLAE_CBLAS_NO_TRANS  111
#define SLAE_CBLAS_TRANS     112

typedef void (*fn_cblas_sgemm_t)(
    int order, int transa, int transb,
    int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc
);
typedef void (*fn_openblas_set_num_threads_t)(int num_threads);

static uint32_t g_cpu_caps = 0;
static int g_cpu_inited = 0;
static fn_cblas_sgemm_t g_cblas_sgemm = NULL;

static inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t rounding_bias = 0x00007fffu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding_bias) >> 16);
}

uint32_t slae_cpu_init(void) {
    if (g_cpu_inited) {
        return g_cpu_caps;
    }
    uint32_t caps = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        caps |= SLAE_CPU_AVX2;
    }
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
        caps |= SLAE_CPU_AVX512F;
    }
    if (__builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512f")) {
        caps |= SLAE_CPU_AVX512_BF16;
    }
    if (__builtin_cpu_supports("amx-bf16") && __builtin_cpu_supports("amx-tile") &&
        __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512f")) {
        long rc = syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
        if (rc == 0) {
            caps |= SLAE_CPU_AMX_BF16;
        }
    }
#endif

    /* Dynamically load OpenBLAS if available on this node (zero hard shared-lib dependency). */
    void *hdl = dlopen("libopenblas.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!hdl) {
        hdl = dlopen("libopenblas.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (hdl) {
        fn_cblas_sgemm_t sym = (fn_cblas_sgemm_t)dlsym(hdl, "cblas_sgemm");
        if (sym) {
            fn_openblas_set_num_threads_t set_thr =
                (fn_openblas_set_num_threads_t)dlsym(hdl, "openblas_set_num_threads");
            if (set_thr) {
                set_thr(1);
            }
            g_cblas_sgemm = sym;
            caps |= SLAE_CPU_OPENBLAS;
        }
    }

    g_cpu_caps = caps;
    g_cpu_inited = 1;
    return caps;
}

static void scalar_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    for (int m = 0; m < M; ++m) {
        const float *am = A + (size_t)m * lda;
        float *cm = C + (size_t)m * ldc;
        for (int n = 0; n < N; ++n) {
            const float *bn = B + (size_t)n * ldb;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += am[k] * bn[k];
            }
            cm[n] = acc;
        }
    }
}

void slae_cpu_sgemm_nt_simd(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    if (!g_cpu_inited) slae_cpu_init();
    if (g_cpu_caps & SLAE_CPU_AVX512F) {
        slae_cpu_avx512f_sgemm_nt(M, N, K, A, lda, B, ldb, C, ldc);
    } else if (g_cpu_caps & SLAE_CPU_AVX2) {
        slae_cpu_avx2_sgemm_nt(M, N, K, A, lda, B, ldb, C, ldc);
    } else {
        scalar_sgemm_nt(M, N, K, A, lda, B, ldb, C, ldc);
    }
}

void slae_cpu_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    if (!g_cpu_inited) slae_cpu_init();
    if (g_cblas_sgemm) {
        g_cblas_sgemm(
            SLAE_CBLAS_ROW_MAJOR, SLAE_CBLAS_NO_TRANS, SLAE_CBLAS_TRANS,
            M, N, K,
            1.0f, A, lda, B, ldb,
            0.0f, C, ldc
        );
        return;
    }
    slae_cpu_sgemm_nt_simd(M, N, K, A, lda, B, ldb, C, ldc);
}

void slae_cpu_silu_f32(float *x, size_t n) {
    if (!g_cpu_inited) slae_cpu_init();
    if (g_cpu_caps & SLAE_CPU_AVX512F) {
        slae_cpu_avx512f_silu_f32(x, n);
    } else if (g_cpu_caps & SLAE_CPU_AVX2) {
        slae_cpu_avx2_silu_f32(x, n);
    } else {
        for (size_t i = 0; i < n; ++i) {
            float v = x[i];
            x[i] = v / (1.0f + expf(-v));
        }
    }
}

void slae_cpu_f32_to_bf16(const float *src, uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = f32_to_bf16_rne(src[i]);
    }
}

void slae_cpu_amx_pack_b_bf16(const float *W_nk, uint16_t *B_packed, int N, int K) {
    int n_blocks = N / 16;
    int k_blocks = K / 32;
    size_t idx = 0;
    for (int nb = 0; nb < n_blocks; ++nb) {
        int n0 = nb * 16;
        for (int kb = 0; kb < k_blocks; ++kb) {
            int k0 = kb * 32;
            for (int kk = 0; kk < 16; ++kk) {
                int k_even = k0 + 2 * kk;
                int k_odd = k_even + 1;
                for (int nn = 0; nn < 16; ++nn) {
                    const float *row = W_nk + (size_t)(n0 + nn) * K;
                    B_packed[idx++] = f32_to_bf16_rne(row[k_even]);
                    B_packed[idx++] = f32_to_bf16_rne(row[k_odd]);
                }
            }
        }
    }
}
