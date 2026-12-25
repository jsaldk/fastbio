#define _GNU_SOURCE
#include "catapro_cpu_kernels.h"

#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef ARCH_REQ_XCOMP_PERM
#define ARCH_REQ_XCOMP_PERM 0x1023
#endif
#ifndef XFEATURE_XTILEDATA
#define XFEATURE_XTILEDATA 18
#endif

#define CP_CBLAS_ROW_MAJOR 101
#define CP_CBLAS_NO_TRANS  111
#define CP_CBLAS_TRANS     112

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
static pthread_once_t g_cpu_once = PTHREAD_ONCE_INIT;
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

static inline float f16_bits_to_f32(uint16_t h) {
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
    float out;
    memcpy(&out, &u, sizeof(out));
    return out;
}

static void catapro_cpu_init_once(void) {
    uint32_t caps = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        caps |= CATAPRO_CPU_AVX2;
    }
    if (__builtin_cpu_supports("f16c")) {
        caps |= CATAPRO_CPU_F16C;
    }
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
        caps |= CATAPRO_CPU_AVX512F;
    }
    if (__builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512f")) {
        caps |= CATAPRO_CPU_AVX512_BF16;
    }
    if (__builtin_cpu_supports("amx-bf16") && __builtin_cpu_supports("amx-tile") &&
        __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512f")) {
        long rc = syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
        if (rc == 0) {
            caps |= CATAPRO_CPU_AMX_BF16;
        }
    }
#endif

    /* Dynamically load OpenBLAS if present (zero hard link dependency in ldd). */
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
            caps |= CATAPRO_CPU_OPENBLAS;
        }
    }

    __atomic_store_n(&g_cpu_caps, caps, __ATOMIC_RELEASE);
    __atomic_store_n(&g_cpu_inited, 1, __ATOMIC_RELEASE);
}

uint32_t catapro_cpu_init(void) {
    if (!__atomic_load_n(&g_cpu_inited, __ATOMIC_ACQUIRE)) {
        pthread_once(&g_cpu_once, catapro_cpu_init_once);
    }
    return __atomic_load_n(&g_cpu_caps, __ATOMIC_ACQUIRE);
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

static void scalar_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    for (int m = 0; m < M; ++m) {
        const float *am = A + (size_t)m * lda;
        float *cm = C + (size_t)m * ldc;
        for (int n = 0; n < N; ++n) cm[n] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float av = am[k];
            const float *bk = B + (size_t)k * ldb;
            for (int n = 0; n < N; ++n) {
                cm[n] += av * bk[n];
            }
        }
    }
}

void catapro_cpu_sgemm_nt_simd(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    uint32_t caps = catapro_cpu_init();
    if (caps & CATAPRO_CPU_AVX512F) {
        catapro_cpu_avx512f_sgemm_nt(M, N, K, A, lda, B, ldb, C, ldc);
    } else if (caps & CATAPRO_CPU_AVX2) {
        catapro_cpu_avx2_sgemm_nt(M, N, K, A, lda, B, ldb, C, ldc);
    } else {
        scalar_sgemm_nt(M, N, K, A, lda, B, ldb, C, ldc);
    }
}

void catapro_cpu_sgemm_nn_simd(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    uint32_t caps = catapro_cpu_init();
    if (caps & CATAPRO_CPU_AVX512F) {
        catapro_cpu_avx512f_sgemm_nn(M, N, K, A, lda, B, ldb, C, ldc);
    } else if (caps & CATAPRO_CPU_AVX2) {
        catapro_cpu_avx2_sgemm_nn(M, N, K, A, lda, B, ldb, C, ldc);
    } else {
        scalar_sgemm_nn(M, N, K, A, lda, B, ldb, C, ldc);
    }
}

void catapro_cpu_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    catapro_cpu_init();
    if (g_cblas_sgemm) {
        g_cblas_sgemm(
            CP_CBLAS_ROW_MAJOR, CP_CBLAS_NO_TRANS, CP_CBLAS_TRANS,
            M, N, K,
            1.0f, A, lda, B, ldb,
            0.0f, C, ldc
        );
        return;
    }
    catapro_cpu_sgemm_nt_simd(M, N, K, A, lda, B, ldb, C, ldc);
}

void catapro_cpu_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    catapro_cpu_init();
    if (g_cblas_sgemm) {
        g_cblas_sgemm(
            CP_CBLAS_ROW_MAJOR, CP_CBLAS_NO_TRANS, CP_CBLAS_NO_TRANS,
            M, N, K,
            1.0f, A, lda, B, ldb,
            0.0f, C, ldc
        );
        return;
    }
    catapro_cpu_sgemm_nn_simd(M, N, K, A, lda, B, ldb, C, ldc);
}

void catapro_cpu_rmsnorm_f32(
    int M, int D, float eps,
    const float *x, const float *w,
    float *out
) {
    float inv_d = 1.0f / (float)D;
    for (int m = 0; m < M; ++m) {
        const float *xm = x + (size_t)m * D;
        float *om = out + (size_t)m * D;
        float ss = 0.0f;
        for (int j = 0; j < D; ++j) {
            float v = xm[j];
            ss += v * v;
        }
        float inv_rms = 1.0f / sqrtf(ss * inv_d + eps);
        for (int j = 0; j < D; ++j) {
            om[j] = xm[j] * inv_rms * w[j];
        }
    }
}

void catapro_cpu_f32_to_bf16(const float *src, uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = f32_to_bf16_rne(src[i]);
    }
}

void catapro_cpu_f16_to_f32(const uint16_t *src, float *dst, size_t n) {
    uint32_t caps = catapro_cpu_init();
    if (caps & CATAPRO_CPU_AVX512F) {
        catapro_cpu_avx512f_f16_to_f32(src, dst, n);
        return;
    }
    if ((caps & CATAPRO_CPU_AVX2) && (caps & CATAPRO_CPU_F16C)) {
        catapro_cpu_avx2_f16_to_f32(src, dst, n);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        dst[i] = f16_bits_to_f32(src[i]);
    }
}

void catapro_cpu_amx_pack_b_f32(const float *W_nk, uint16_t *B_packed, int N, int K) {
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

void catapro_cpu_amx_pack_b_f16(const uint16_t *W_nk, uint16_t *B_packed, int N, int K) {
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
                    const uint16_t *row = W_nk + (size_t)(n0 + nn) * K;
                    B_packed[idx++] = f32_to_bf16_rne(f16_bits_to_f32(row[k_even]));
                    B_packed[idx++] = f32_to_bf16_rne(f16_bits_to_f32(row[k_odd]));
                }
            }
        }
    }
}

void catapro_cpu_gated_gelu_f32(int M, int d_ff, const float *in_2d, float *out) {
    const float c0 = 0.7978845608028654f; /* sqrt(2 / pi) */
    const float c1 = 0.044715f;
    for (int m = 0; m < M; ++m) {
        const float *a = in_2d + (size_t)m * (2 * d_ff);
        const float *b = a + d_ff;
        float *o = out + (size_t)m * d_ff;
        for (int j = 0; j < d_ff; ++j) {
            float x = a[j];
            float inner = c0 * (x + c1 * x * x * x);
            float g = 0.5f * x * (1.0f + tanhf(inner));
            o[j] = g * b[j];
        }
    }
}

void catapro_cpu_relu_f32(float *x, size_t n) {
    uint32_t caps = catapro_cpu_init();
    if (caps & CATAPRO_CPU_AVX512F) {
        catapro_cpu_avx512f_relu_f32(x, n);
        return;
    }
    if (caps & CATAPRO_CPU_AVX2) {
        catapro_cpu_avx2_relu_f32(x, n);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        if (x[i] < 0.0f) x[i] = 0.0f;
    }
}
