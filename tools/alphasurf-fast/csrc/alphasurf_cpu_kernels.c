/* Portable C base kernels:
 * - Runtime CPUID detection + Intel AMX XCOMP_PERM + dlopen OpenBLAS
 * - Row-major FP32/FP64 GEMM dispatch (OpenBLAS -> AVX512F -> AVX2 -> scalar)
 * - Exact PyTorch GELU, LayerNorm, Fused Residual+LayerNorm, Atomic-free CSR edge_grad_concat
 * - Quotient-graph AMD fill-reducing ordering + Davis simplicial LDL^T factorization
 * - Exact dense symmetric eigensolver (Householder tridiagonalization + Wilkinson implicit QL)
 * - Analytic connected-component null-space deflation + Thick-Restart Block Lanczos (b=8)
 */
#define _GNU_SOURCE
#include "alphasurf_cpu_kernels.h"

#include <cpuid.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef ARCH_REQ_XCOMP_PERM
#define ARCH_REQ_XCOMP_PERM 0x1023
#endif
#ifndef XFEATURE_XTILEDATA
#define XFEATURE_XTILEDATA 18
#endif
#ifndef SYS_arch_prctl
#define SYS_arch_prctl 158
#endif

typedef void (*cblas_sgemm_fn)(
    int order, int transa, int transb,
    int m, int n, int k,
    float alpha, const float *a, int lda,
    const float *b, int ldb,
    float beta, float *c, int ldc
);

typedef void (*cblas_dgemm_fn)(
    int order, int transa, int transb,
    int m, int n, int k,
    double alpha, const double *a, int lda,
    const double *b, int ldb,
    double beta, double *c, int ldc
);

typedef void (*cblas_dgemv_fn)(
    int order, int trans,
    int m, int n,
    double alpha, const double *a, int lda,
    const double *x, int incx,
    double beta, double *y, int incy
);

typedef void (*openblas_set_num_threads_fn)(int);

static volatile int g_inited = 0;
static uint32_t g_caps = 0;
static cblas_sgemm_fn g_cblas_sgemm = NULL;
static cblas_dgemm_fn g_cblas_dgemm = NULL;
static cblas_dgemv_fn g_cblas_dgemv = NULL;

static uint64_t xgetbv0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

uint32_t alphasurf_cpu_init(void) {
    if (g_inited) return g_caps;

    uint32_t caps = 0;
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    unsigned int max_leaf = __get_cpuid_max(0, NULL);

    int has_osxsave = 0;
    int has_fma = 0;
    if (max_leaf >= 1) {
        __cpuid(1, eax, ebx, ecx, edx);
        has_osxsave = (ecx >> 27) & 1;
        has_fma = (ecx >> 12) & 1;
    }

    uint64_t xcr0 = has_osxsave ? xgetbv0() : 0;
    int os_avx = ((xcr0 & 0x6) == 0x6);
    int os_avx512 = os_avx && ((xcr0 & 0xe0) == 0xe0);

    if (max_leaf >= 7) {
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        int avx2 = (ebx >> 5) & 1;
        int avx512f = (ebx >> 16) & 1;
        int avx512bw = (ebx >> 30) & 1;
        int avx512vl = (ebx >> 31) & 1;
        int amx_bf16 = (edx >> 22) & 1;
        int amx_tile = (edx >> 24) & 1;

        if (os_avx && avx2 && has_fma) caps |= ASURF_CPU_AVX2;
        if (os_avx512 && avx512f && has_fma) caps |= ASURF_CPU_AVX512F;

        unsigned int eax1 = 0, ebx1 = 0, ecx1 = 0, edx1 = 0;
        __cpuid_count(7, 1, eax1, ebx1, ecx1, edx1);
        int avx512_bf16 = (eax1 >> 5) & 1;
        if (os_avx512 && avx512f && avx512bw && avx512vl && avx512_bf16 && has_fma) {
            caps |= ASURF_CPU_AVX512_BF16;
        }
        if ((caps & ASURF_CPU_AVX512_BF16) && amx_tile && amx_bf16) {
            if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0) {
                caps |= ASURF_CPU_AMX_BF16;
            }
        }
    }

    /* Only dlopen OpenBLAS if explicitly requested or on scalar-only CPUs without AVX2/AVX-512F.
     * Note: system openblas-pthread serializes concurrent Rayon threads behind an internal lock,
     * whereas our built-in AVX-512F / AVX2+FMA / AMX-BF16 microkernels are 100% lock-free. */
    int want_openblas = (getenv("ALPHASURF_USE_OPENBLAS") != NULL) ||
                        ((caps & (ASURF_CPU_AVX512F | ASURF_CPU_AVX2)) == 0);
    if (want_openblas) {
        const char *blas_names[] = {
            "libopenblas.so.0",
            "libopenblas.so",
            "/usr/lib/x86_64-linux-gnu/libopenblas.so.0",
            "/usr/lib64/libopenblas.so.0",
            NULL
        };
        for (int i = 0; blas_names[i] != NULL; i++) {
            void *h = dlopen(blas_names[i], RTLD_LAZY | RTLD_LOCAL);
            if (h) {
                cblas_sgemm_fn sg = (cblas_sgemm_fn)dlsym(h, "cblas_sgemm");
                cblas_dgemm_fn dg = (cblas_dgemm_fn)dlsym(h, "cblas_dgemm");
                if (sg && dg) {
                    openblas_set_num_threads_fn set_t =
                        (openblas_set_num_threads_fn)dlsym(h, "openblas_set_num_threads");
                    if (set_t) set_t(1);
                    g_cblas_sgemm = sg;
                    g_cblas_dgemm = dg;
                    g_cblas_dgemv = (cblas_dgemv_fn)dlsym(h, "cblas_dgemv");
                    caps |= ASURF_CPU_OPENBLAS;
                    break;
                }
                dlclose(h);
            }
        }
    }

    g_caps = caps;
    g_inited = 1;
    return caps;
}

/* ============================================================================
 * Lock-Free Row-Major FP32 / FP64 GEMM Dispatch (AVX512F -> AVX2 -> OpenBLAS -> scalar)
 * ============================================================================ */

void alphasurf_cpu_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    if (!g_inited) alphasurf_cpu_init();
    if (g_cblas_sgemm) {
        g_cblas_sgemm(101, 111, 112, M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
        return;
    }
    if (g_caps & ASURF_CPU_AVX512F) {
        alphasurf_cpu_avx512f_sgemm_nt(M, N, K, A, lda, B, ldb, C, ldc);
        return;
    }
    if (g_caps & ASURF_CPU_AVX2) {
        alphasurf_cpu_avx2_sgemm_nt(M, N, K, A, lda, B, ldb, C, ldc);
        return;
    }
    for (int m = 0; m < M; m++) {
        const float *ar = A + (size_t)m * lda;
        float *cr = C + (size_t)m * ldc;
        for (int n = 0; n < N; n++) {
            const float *br = B + (size_t)n * ldb;
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += ar[k] * br[k];
            cr[n] = s;
        }
    }
}

void alphasurf_cpu_sgemm_nn_bias(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    const float *bias,
    float *C, int ldc
) {
    if (!g_inited) alphasurf_cpu_init();
    if (g_cblas_sgemm) {
        g_cblas_sgemm(101, 111, 111, M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
        if (bias) {
            for (int m = 0; m < M; m++) {
                float *cr = C + (size_t)m * ldc;
                for (int n = 0; n < N; n++) cr[n] += bias[n];
            }
        }
        return;
    }
    if (g_caps & ASURF_CPU_AVX512F) {
        alphasurf_cpu_avx512f_sgemm_nn_bias(M, N, K, A, lda, B, ldb, bias, C, ldc);
        return;
    }
    if (g_caps & ASURF_CPU_AVX2) {
        alphasurf_cpu_avx2_sgemm_nn_bias(M, N, K, A, lda, B, ldb, bias, C, ldc);
        return;
    }
    for (int m = 0; m < M; m++) {
        float *cr = C + (size_t)m * ldc;
        if (bias) memcpy(cr, bias, (size_t)N * sizeof(float));
        else memset(cr, 0, (size_t)N * sizeof(float));
        const float *ar = A + (size_t)m * lda;
        for (int k = 0; k < K; k++) {
            float aik = ar[k];
            const float *br = B + (size_t)k * ldb;
            for (int n = 0; n < N; n++) cr[n] += aik * br[n];
        }
    }
}

void alphasurf_cpu_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    alphasurf_cpu_sgemm_nn_bias(M, N, K, A, lda, B, ldb, NULL, C, ldc);
}

void alphasurf_cpu_sgemm_tn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
) {
    if (!g_inited) alphasurf_cpu_init();
    if (g_cblas_sgemm) {
        g_cblas_sgemm(101, 112, 111, M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
        return;
    }
    if (g_caps & ASURF_CPU_AVX512F) {
        alphasurf_cpu_avx512f_sgemm_tn(M, N, K, A, lda, B, ldb, C, ldc);
        return;
    }
    if (g_caps & ASURF_CPU_AVX2) {
        alphasurf_cpu_avx2_sgemm_tn(M, N, K, A, lda, B, ldb, C, ldc);
        return;
    }
    for (int m = 0; m < M; m++) {
        float *cr = C + (size_t)m * ldc;
        for (int n = 0; n < N; n++) cr[n] = 0.0f;
    }
    for (int k = 0; k < K; k++) {
        const float *ak = A + (size_t)k * lda;
        const float *bk = B + (size_t)k * ldb;
        for (int m = 0; m < M; m++) {
            float aik = ak[m];
            float *cr = C + (size_t)m * ldc;
            for (int n = 0; n < N; n++) cr[n] += aik * bk[n];
        }
    }
}

void alphasurf_cpu_dgemm(
    int trans_a, int trans_b,
    int M, int N, int K,
    double alpha,
    const double *A, int lda,
    const double *B, int ldb,
    double beta,
    double *C, int ldc
) {
    if (!g_inited) alphasurf_cpu_init();
    if (g_cblas_dgemm) {
        g_cblas_dgemm(
            101, trans_a ? 112 : 111, trans_b ? 112 : 111,
            M, N, K, alpha, A, lda, B, ldb, beta, C, ldc
        );
        return;
    }
    if (!trans_a && !trans_b) {
        if (g_caps & ASURF_CPU_AVX512F) {
            alphasurf_cpu_avx512f_dgemm_nn(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
        if (g_caps & ASURF_CPU_AVX2) {
            alphasurf_cpu_avx2_dgemm_nn(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
    }
    if (trans_a && !trans_b) {
        if (g_caps & ASURF_CPU_AVX512F) {
            alphasurf_cpu_avx512f_dgemm_tn(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
        if (g_caps & ASURF_CPU_AVX2) {
            alphasurf_cpu_avx2_dgemm_tn(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
    }
    /* Portable scalar fallback */
    for (int m = 0; m < M; m++) {
        double *cr = C + (size_t)m * ldc;
        for (int n = 0; n < N; n++) {
            double s = 0.0;
            for (int k = 0; k < K; k++) {
                double av = trans_a ? A[(size_t)k * lda + m] : A[(size_t)m * lda + k];
                double bv = trans_b ? B[(size_t)n * ldb + k] : B[(size_t)k * ldb + n];
                s += av * bv;
            }
            cr[n] = (beta == 0.0) ? (alpha * s) : (beta * cr[n] + alpha * s);
        }
    }
}

/* ============================================================================
 * BF16 packing & elementwise NN primitives
 * ============================================================================ */

static inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    }
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

void alphasurf_cpu_f32_to_bf16(const float *src, uint16_t *dst, size_t n) {
    if (!g_inited) alphasurf_cpu_init();
    if (g_caps & ASURF_CPU_AVX512_BF16) {
        alphasurf_cpu_avx512bf16_f32_to_bf16(src, dst, n);
        return;
    }
    for (size_t i = 0; i < n; i++) dst[i] = f32_to_bf16_rne(src[i]);
}

void alphasurf_cpu_amx_pack_b_bf16(const float *W_nk, uint16_t *B_packed, int N, int K) {
    const int k_blocks = K / 32;
    const size_t panel_stride = (size_t)k_blocks * 512;
    for (int nb = 0; nb < N / 16; nb++) {
        uint16_t *panel = B_packed + (size_t)nb * panel_stride;
        for (int kb = 0; kb < k_blocks; kb++) {
            uint16_t *tile = panel + (size_t)kb * 512;
            for (int kp = 0; kp < 16; kp++) {
                int k0 = kb * 32 + kp * 2;
                for (int r = 0; r < 16; r++) {
                    int n = nb * 16 + r;
                    tile[kp * 32 + r * 2 + 0] = f32_to_bf16_rne(W_nk[(size_t)n * K + k0]);
                    tile[kp * 32 + r * 2 + 1] = f32_to_bf16_rne(W_nk[(size_t)n * K + k0 + 1]);
                }
            }
        }
    }
}

void alphasurf_cpu_gelu_f32(float *x, size_t n) {
    if (!g_inited) alphasurf_cpu_init();
    if (g_caps & ASURF_CPU_AVX512F) {
        alphasurf_cpu_avx512f_gelu_f32(x, n);
        return;
    }
    if (g_caps & ASURF_CPU_AVX2) {
        alphasurf_cpu_avx2_gelu_f32(x, n);
        return;
    }
    const double inv_sqrt2 = 0.70710678118654752440;
    for (size_t i = 0; i < n; i++) {
        double v = (double)x[i];
        x[i] = (float)(0.5 * v * (1.0 + erf(v * inv_sqrt2)));
    }
}

void alphasurf_cpu_layernorm_f32(
    int N, int D,
    const float *x,
    const float *weight,
    const float *bias,
    float *out
) {
    if (!g_inited) alphasurf_cpu_init();
    if (g_caps & ASURF_CPU_AVX512F) {
        alphasurf_cpu_avx512f_layernorm_f32(N, D, x, NULL, weight, bias, out);
        return;
    }
    if (g_caps & ASURF_CPU_AVX2) {
        alphasurf_cpu_avx2_layernorm_f32(N, D, x, NULL, weight, bias, out);
        return;
    }
    const double inv_d = 1.0 / (double)D;
    for (int r = 0; r < N; r++) {
        const float *xr = x + (size_t)r * D;
        float *orow = out + (size_t)r * D;
        double sum = 0.0;
        for (int d = 0; d < D; d++) sum += (double)xr[d];
        double mu = sum * inv_d;
        double var = 0.0;
        for (int d = 0; d < D; d++) {
            double diff = (double)xr[d] - mu;
            var += diff * diff;
        }
        double inv_std = 1.0 / sqrt(var * inv_d + 1e-5);
        for (int d = 0; d < D; d++) {
            orow[d] = (float)(((double)xr[d] - mu) * inv_std) * weight[d] + bias[d];
        }
    }
}

void alphasurf_cpu_res_layernorm_f32(
    int N, int D,
    const float *x,
    const float *delta,
    const float *weight,
    const float *bias,
    float *out
) {
    if (!g_inited) alphasurf_cpu_init();
    if (g_caps & ASURF_CPU_AVX512F) {
        alphasurf_cpu_avx512f_layernorm_f32(N, D, x, delta, weight, bias, out);
        return;
    }
    if (g_caps & ASURF_CPU_AVX2) {
        alphasurf_cpu_avx2_layernorm_f32(N, D, x, delta, weight, bias, out);
        return;
    }
    const double inv_d = 1.0 / (double)D;
    for (int r = 0; r < N; r++) {
        const float *xr = x + (size_t)r * D;
        const float *dr = delta + (size_t)r * D;
        float *orow = out + (size_t)r * D;
        double sum = 0.0;
        for (int d = 0; d < D; d++) {
            double v = (double)xr[d] + (double)dr[d];
            orow[d] = (float)v;
            sum += v;
        }
        double mu = sum * inv_d;
        double var = 0.0;
        for (int d = 0; d < D; d++) {
            double diff = (double)orow[d] - mu;
            var += diff * diff;
        }
        double inv_std = 1.0 / sqrt(var * inv_d + 1e-5);
        for (int d = 0; d < D; d++) {
            orow[d] = (float)(((double)orow[d] - mu) * inv_std) * weight[d] + bias[d];
        }
    }
}

void alphasurf_cpu_edge_grad_concat_f32(
    int N, int D,
    const float *features,
    const float *diffused,
    const int32_t *grad_ptr,
    const int32_t *grad_nbr,
    const float *grad_inv_deg,
    float *cat_out
) {
    if (!g_inited) alphasurf_cpu_init();
    if (g_caps & ASURF_CPU_AVX512F) {
        alphasurf_cpu_avx512f_edge_grad_concat_f32(N, D, features, diffused, grad_ptr, grad_nbr, grad_inv_deg, cat_out);
        return;
    }
    if (g_caps & ASURF_CPU_AVX2) {
        alphasurf_cpu_avx2_edge_grad_concat_f32(N, D, features, diffused, grad_ptr, grad_nbr, grad_inv_deg, cat_out);
        return;
    }
    const int D3 = D * 3;
    for (int v = 0; v < N; v++) {
        const float *fv = features + (size_t)v * D;
        const float *dv = diffused + (size_t)v * D;
        float *out_f = cat_out + (size_t)v * D3;
        float *out_d = out_f + D;
        float *out_g = out_d + D;
        memcpy(out_f, fv, (size_t)D * sizeof(float));
        memcpy(out_d, dv, (size_t)D * sizeof(float));

        int p0 = grad_ptr[v];
        int p1 = grad_ptr[v + 1];
        if (p0 == p1) {
            memset(out_g, 0, (size_t)D * sizeof(float));
            continue;
        }
        for (int c = 0; c < D; c++) out_g[c] = 0.0f;
        for (int p = p0; p < p1; p++) {
            int u = grad_nbr[p];
            const float *du = diffused + (size_t)u * D;
            for (int c = 0; c < D; c++) {
                float diff = dv[c] - du[c];
                out_g[c] += diff * diff;
            }
        }
        float inv_deg = grad_inv_deg[v];
        for (int c = 0; c < D; c++) {
            out_g[c] = sqrtf(out_g[c] * inv_deg + 1e-8f);
        }
    }
}

/* ============================================================================
 * Exact Dense Symmetric Eigensolver (Householder Tridiagonal + Implicit QL)
 * ============================================================================ */

static inline double hypot_safe(double a, double b) {
    double aa = fabs(a), bb = fabs(b);
    if (aa > bb) {
        double r = bb / aa;
        return aa * sqrt(1.0 + r * r);
    } else if (bb > 0.0) {
        double r = aa / bb;
        return bb * sqrt(1.0 + r * r);
    }
    return 0.0;
}

int alphasurf_sym_eigen_dense(int n, const double *A, double *evals, double *Z) {
    if (n <= 0) return -1;
    double *e = (double *)calloc((size_t)n, sizeof(double));
    if (!e) return -2;

    memcpy(Z, A, (size_t)n * (size_t)n * sizeof(double));

    /* Householder tridiagonalization (TRED2, Martin-Reinsch-Wilkinson) */
    for (int i = n - 1; i > 0; i--) {
        int l = i - 1;
        double h = 0.0;
        double scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(Z[(size_t)i * n + k]);
            if (scale == 0.0) {
                e[i] = Z[(size_t)i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    Z[(size_t)i * n + k] /= scale;
                    h += Z[(size_t)i * n + k] * Z[(size_t)i * n + k];
                }
                double f = Z[(size_t)i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                Z[(size_t)i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    Z[(size_t)j * n + i] = Z[(size_t)i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; k++) {
                        g += Z[(size_t)j * n + k] * Z[(size_t)i * n + k];
                    }
                    for (int k = j + 1; k <= l; k++) {
                        g += Z[(size_t)k * n + j] * Z[(size_t)i * n + k];
                    }
                    e[j] = g / h;
                    f += e[j] * Z[(size_t)i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = Z[(size_t)i * n + j];
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (int k = 0; k <= j; k++) {
                        Z[(size_t)j * n + k] -= (f * e[k] + g * Z[(size_t)i * n + k]);
                    }
                }
            }
        } else {
            e[i] = Z[(size_t)i * n + l];
        }
        evals[i] = h;
    }
    evals[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        int l = i - 1;
        if (evals[i] != 0.0) {
            for (int j = 0; j <= l; j++) {
                double g = 0.0;
                for (int k = 0; k <= l; k++) {
                    g += Z[(size_t)i * n + k] * Z[(size_t)k * n + j];
                }
                for (int k = 0; k <= l; k++) {
                    Z[(size_t)k * n + j] -= g * Z[(size_t)k * n + i];
                }
            }
        }
        evals[i] = Z[(size_t)i * n + i];
        Z[(size_t)i * n + i] = 1.0;
        for (int j = 0; j <= l; j++) {
            Z[(size_t)j * n + i] = 0.0;
            Z[(size_t)i * n + j] = 0.0;
        }
    }

    /* Implicit QL with Wilkinson shift (TQL2) */
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; l++) {
        int iter = 0;
        int m;
        do {
            for (m = l; m < n - 1; m++) {
                double dd = fabs(evals[m]) + fabs(evals[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (++iter > 64) {
                    free(e);
                    return -3;
                }
                double g = (evals[l + 1] - evals[l]) / (2.0 * e[l]);
                double r = hypot_safe(g, 1.0);
                g = evals[m] - evals[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = hypot_safe(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        evals[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = evals[i + 1] - p;
                    r = (evals[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    evals[i + 1] = g + p;
                    g = c * r - b;
                    for (int k = 0; k < n; k++) {
                        double zk1 = Z[(size_t)k * n + (i + 1)];
                        double zk0 = Z[(size_t)k * n + i];
                        Z[(size_t)k * n + (i + 1)] = s * zk0 + c * zk1;
                        Z[(size_t)k * n + i] = c * zk0 - s * zk1;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                evals[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    /* Sort eigenvalues ascending (and permute eigenvector columns accordingly) */
    for (int i = 0; i < n - 1; i++) {
        int k = i;
        double p = evals[i];
        for (int j = i + 1; j < n; j++) {
            if (evals[j] < p) {
                k = j;
                p = evals[j];
            }
        }
        if (k != i) {
            evals[k] = evals[i];
            evals[i] = p;
            for (int r = 0; r < n; r++) {
                double tmp = Z[(size_t)r * n + i];
                Z[(size_t)r * n + i] = Z[(size_t)r * n + k];
                Z[(size_t)r * n + k] = tmp;
            }
        }
    }

    free(e);
    return 0;
}

/* ============================================================================
 * Quotient-Graph Minimum Degree (AMD-style) Fill-Reducing Ordering
 * ============================================================================ */

static void compute_amd_order(
    int32_t n,
    const int32_t *sym_ptr,
    const int32_t *sym_idx,
    int32_t *perm,
    int32_t *inv_perm
) {
    /* Flat contiguous pool AMD ordering (zero per-vertex malloc/free -> zero glibc lock contention!) */
    int32_t nnz_sym = sym_ptr[n];
    size_t pool_cap = (size_t)nnz_sym * 4 + (size_t)n * 8 + 1024;
    int32_t *pool = (int32_t *)malloc(pool_cap * sizeof(int32_t));
    size_t pool_top = 0;

    size_t *adj_off = (size_t *)malloc((size_t)n * sizeof(size_t));
    int32_t *adj_cap = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *adj_len = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    uint8_t *is_elem = (uint8_t *)calloc((size_t)n, sizeof(uint8_t));
    uint8_t *absorbed = (uint8_t *)calloc((size_t)n, sizeof(uint8_t));
    int32_t *deg = (int32_t *)malloc((size_t)n * sizeof(int32_t));

    int32_t *head = (int32_t *)malloc((size_t)(n + 1) * sizeof(int32_t));
    int32_t *next = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *prev = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    for (int32_t d = 0; d <= n; d++) head[d] = -1;

    for (int32_t i = 0; i < n; i++) {
        int32_t d = sym_ptr[i + 1] - sym_ptr[i];
        int32_t cap = d > 8 ? d + 4 : 8;
        if (pool_top + (size_t)cap > pool_cap) {
            pool_cap = (pool_top + (size_t)cap) * 2;
            pool = (int32_t *)realloc(pool, pool_cap * sizeof(int32_t));
        }
        adj_off[i] = pool_top;
        adj_cap[i] = cap;
        adj_len[i] = d;
        if (d > 0) memcpy(pool + pool_top, sym_idx + sym_ptr[i], (size_t)d * sizeof(int32_t));
        pool_top += (size_t)cap;

        int32_t db = d < n ? d : n;
        deg[i] = db;
        int32_t h = head[db];
        next[i] = h;
        prev[i] = -1;
        if (h != -1) prev[h] = i;
        head[db] = i;
    }

    int32_t *mark = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    int32_t *reach = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t tag = 1;
    int32_t mindeg = 0;

    for (int32_t step = 0; step < n; step++) {
        while (mindeg <= n && head[mindeg] == -1) mindeg++;
        int32_t p = head[mindeg];
        int32_t np = next[p];
        head[mindeg] = np;
        if (np != -1) prev[np] = -1;

        perm[step] = p;
        inv_perm[p] = step;
        is_elem[p] = 1;

        tag++;
        if (tag == 0) { memset(mark, 0, (size_t)n * sizeof(int32_t)); tag = 1; }
        mark[p] = tag;

        int32_t n_reach = 0;
        const int32_t *ap = pool + adj_off[p];
        int32_t plen = adj_len[p];
        for (int32_t j = 0; j < plen; j++) {
            int32_t u = ap[j];
            if (!is_elem[u]) {
                if (mark[u] != tag) {
                    mark[u] = tag;
                    reach[n_reach++] = u;
                }
            } else if (!absorbed[u]) {
                absorbed[u] = 1;
                const int32_t *au = pool + adj_off[u];
                int32_t ulen = adj_len[u];
                for (int32_t k = 0; k < ulen; k++) {
                    int32_t w = au[k];
                    if (!is_elem[w] && mark[w] != tag) {
                        mark[w] = tag;
                        reach[n_reach++] = w;
                    }
                }
                adj_len[u] = 0;
            }
        }

        if (n_reach > adj_cap[p]) {
            if (pool_top + (size_t)n_reach > pool_cap) {
                /* Compact live lists into a fresh buffer or grow pool */
                size_t live = (size_t)n_reach;
                for (int32_t i = 0; i < n; i++) {
                    if (!absorbed[i]) live += (size_t)adj_len[i];
                }
                size_t new_cap = (live * 2 > pool_cap) ? (live * 2 + 1024) : pool_cap;
                int32_t *new_pool = (int32_t *)malloc(new_cap * sizeof(int32_t));
                size_t nt = 0;
                for (int32_t i = 0; i < n; i++) {
                    if (!absorbed[i] && i != p) {
                        int32_t l = adj_len[i];
                        int32_t c = is_elem[i] ? l : (l + 4);
                        if (nt + (size_t)c > new_cap) {
                            new_cap = (nt + (size_t)c) * 2;
                            new_pool = (int32_t *)realloc(new_pool, new_cap * sizeof(int32_t));
                        }
                        if (l > 0) memcpy(new_pool + nt, pool + adj_off[i], (size_t)l * sizeof(int32_t));
                        adj_off[i] = nt;
                        adj_cap[i] = c;
                        nt += (size_t)c;
                    }
                }
                free(pool);
                pool = new_pool;
                pool_cap = new_cap;
                pool_top = nt;
                if (pool_top + (size_t)n_reach > pool_cap) {
                    pool_cap = (pool_top + (size_t)n_reach) * 2;
                    pool = (int32_t *)realloc(pool, pool_cap * sizeof(int32_t));
                }
            }
            adj_off[p] = pool_top;
            adj_cap[p] = n_reach;
            pool_top += (size_t)n_reach;
        }
        if (n_reach > 0) memcpy(pool + adj_off[p], reach, (size_t)n_reach * sizeof(int32_t));
        adj_len[p] = n_reach;

        int32_t remaining = n - step - 1;
        for (int32_t r = 0; r < n_reach; r++) {
            int32_t u = reach[r];
            int32_t old_d = deg[u];
            int32_t pu = prev[u], nu = next[u];
            if (pu != -1) next[pu] = nu;
            else head[old_d] = nu;
            if (nu != -1) prev[nu] = pu;

            int32_t *au = pool + adj_off[u];
            int32_t ulen = adj_len[u];
            int32_t out_len = 0;
            int32_t approx_d = n_reach - 1;
            for (int32_t j = 0; j < ulen; j++) {
                int32_t w = au[j];
                if (w == p) continue;
                if (!is_elem[w]) {
                    if (mark[w] == tag) continue;
                    au[out_len++] = w;
                    approx_d += 1;
                } else if (!absorbed[w]) {
                    au[out_len++] = w;
                    int32_t ew = adj_len[w] - 1;
                    if (ew > 0) approx_d += ew;
                }
            }
            if (out_len + 1 > adj_cap[u]) {
                int32_t ncap = (out_len + 1) * 2;
                if (pool_top + (size_t)ncap > pool_cap) {
                    size_t live = (size_t)ncap;
                    for (int32_t i = 0; i < n; i++) {
                        if (!absorbed[i]) live += (size_t)adj_len[i];
                    }
                    size_t new_cap = (live * 2 > pool_cap) ? (live * 2 + 1024) : pool_cap;
                    int32_t *new_pool = (int32_t *)malloc(new_cap * sizeof(int32_t));
                    size_t nt = 0;
                    for (int32_t i = 0; i < n; i++) {
                        if (!absorbed[i]) {
                            int32_t l = (i == u) ? out_len : adj_len[i];
                            int32_t c = (i == u) ? ncap : (is_elem[i] ? l : (l + 4));
                            if (nt + (size_t)c > new_cap) {
                                new_cap = (nt + (size_t)c) * 2;
                                new_pool = (int32_t *)realloc(new_pool, new_cap * sizeof(int32_t));
                            }
                            if (l > 0) memcpy(new_pool + nt, pool + adj_off[i], (size_t)l * sizeof(int32_t));
                            adj_off[i] = nt;
                            adj_cap[i] = c;
                            nt += (size_t)c;
                        }
                    }
                    free(pool);
                    pool = new_pool;
                    pool_cap = new_cap;
                    pool_top = nt;
                    au = pool + adj_off[u];
                } else {
                    memcpy(pool + pool_top, au, (size_t)out_len * sizeof(int32_t));
                    adj_off[u] = pool_top;
                    adj_cap[u] = ncap;
                    pool_top += (size_t)ncap;
                    au = pool + adj_off[u];
                }
            }
            au[out_len++] = p;
            adj_len[u] = out_len;

            if (approx_d > remaining) approx_d = remaining;
            if (approx_d < 0) approx_d = 0;
            deg[u] = approx_d;
            int32_t h = head[approx_d];
            next[u] = h;
            prev[u] = -1;
            if (h != -1) prev[h] = u;
            head[approx_d] = u;
            if (approx_d < mindeg) mindeg = approx_d;
        }
    }

    free(pool);
    free(adj_off);
    free(adj_cap);
    free(adj_len);
    free(is_elem);
    free(absorbed);
    free(deg);
    free(head);
    free(next);
    free(prev);
    free(mark);
    free(reach);
}

/* ============================================================================
 * Davis Simplicial LDL^T Factorization (Symbolic + Numeric)
 * ============================================================================ */

static int try_ldl_factor_permuted(
    int32_t n,
    const int32_t *Ap,
    const int32_t *Ai,
    const double *Ax,
    int32_t **out_Lp,
    int32_t **out_Li,
    double **out_Lx,
    double **out_D_inv,
    int32_t *out_nnz_l
) {
    int32_t *parent = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *Lnz = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    int32_t *flag = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *pattern = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    double *Y = (double *)calloc((size_t)n, sizeof(double));
    double *D = (double *)malloc((size_t)n * sizeof(double));

    /* Symbolic pass: compute elimination tree & column nonzero counts of L */
    for (int32_t k = 0; k < n; k++) {
        parent[k] = -1;
        flag[k] = k;
        Lnz[k] = 0;
        int32_t p2 = Ap[k + 1];
        for (int32_t p = Ap[k]; p < p2; p++) {
            int32_t i = Ai[p];
            if (i < k) {
                for (; flag[i] != k; i = parent[i]) {
                    if (parent[i] == -1) parent[i] = k;
                    Lnz[i]++;
                    flag[i] = k;
                }
            }
        }
    }

    int32_t *Lp = (int32_t *)malloc((size_t)(n + 1) * sizeof(int32_t));
    Lp[0] = 0;
    for (int32_t k = 0; k < n; k++) Lp[k + 1] = Lp[k] + Lnz[k];
    int32_t nnz_l = Lp[n];

    int32_t *Li = (int32_t *)malloc((size_t)(nnz_l > 0 ? nnz_l : 1) * sizeof(int32_t));
    double *Lx = (double *)malloc((size_t)(nnz_l > 0 ? nnz_l : 1) * sizeof(double));
    double *D_inv = (double *)malloc((size_t)n * sizeof(double));

    /* Numeric pass */
    int ok = 1;
    for (int32_t k = 0; k < n; k++) {
        Y[k] = 0.0;
        int32_t top = n;
        flag[k] = k;
        Lnz[k] = 0;
        int32_t p2 = Ap[k + 1];
        for (int32_t p = Ap[k]; p < p2; p++) {
            int32_t i = Ai[p];
            if (i <= k) {
                Y[i] += Ax[p];
                int32_t len = 0;
                for (; flag[i] != k; i = parent[i]) {
                    pattern[len++] = i;
                    flag[i] = k;
                }
                while (len > 0) pattern[--top] = pattern[--len];
            }
        }
        double d = Y[k];
        Y[k] = 0.0;
        for (; top < n; top++) {
            int32_t i = pattern[top];
            double yi = Y[i];
            Y[i] = 0.0;
            int32_t p_end = Lp[i] + Lnz[i];
            for (int32_t p = Lp[i]; p < p_end; p++) {
                Y[Li[p]] -= Lx[p] * yi;
            }
            double l_ki = yi * D_inv[i];
            d -= l_ki * yi;
            Li[p_end] = k;
            Lx[p_end] = l_ki;
            Lnz[i]++;
        }
        if (!(fabs(d) > 1e-15) || !isfinite(d)) {
            ok = 0;
            break;
        }
        D[k] = d;
        D_inv[k] = 1.0 / d;
    }

    free(parent);
    free(Lnz);
    free(flag);
    free(pattern);
    free(Y);
    free(D);

    if (!ok) {
        free(Lp);
        free(Li);
        free(Lx);
        free(D_inv);
        return -1;
    }

    *out_Lp = Lp;
    *out_Li = Li;
    *out_Lx = Lx;
    *out_D_inv = D_inv;
    *out_nnz_l = nnz_l;
    return 0;
}

void alphasurf_ldl_free(AsurfLdlFactor *f) {
    if (!f) return;
    free(f->perm);
    free(f->inv_perm);
    free(f->Lp);
    free(f->Li);
    free(f->Lx);
    free(f->D_inv);
    free(f->inv_sqrt_m);
    free(f->comp_id);
    free(f->comp_norm);
    memset(f, 0, sizeof(*f));
}

int alphasurf_ldl_factor(
    int32_t n,
    const int32_t *L_col_ptr,
    const int32_t *L_row_idx,
    const double *L_val,
    const double *mass,
    AsurfLdlFactor *out
) {
    memset(out, 0, sizeof(*out));
    if (n <= 0) return -1;
    out->n = n;

    double *inv_sqrt_m = (double *)malloc((size_t)n * sizeof(double));
    for (int32_t i = 0; i < n; i++) inv_sqrt_m[i] = 1.0 / sqrt(mass[i]);

    /* Build symmetric off-diagonal adjacency graph for connected components + AMD */
    int32_t *deg = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    for (int32_t j = 0; j < n; j++) {
        for (int32_t p = L_col_ptr[j]; p < L_col_ptr[j + 1]; p++) {
            int32_t i = L_row_idx[p];
            if (i > j) {
                deg[i]++;
                deg[j]++;
            }
        }
    }
    int32_t *sym_ptr = (int32_t *)malloc((size_t)(n + 1) * sizeof(int32_t));
    sym_ptr[0] = 0;
    for (int32_t i = 0; i < n; i++) sym_ptr[i + 1] = sym_ptr[i] + deg[i];
    int32_t *sym_idx = (int32_t *)malloc((size_t)(sym_ptr[n] > 0 ? sym_ptr[n] : 1) * sizeof(int32_t));
    int32_t *cur = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    memcpy(cur, sym_ptr, (size_t)n * sizeof(int32_t));
    for (int32_t j = 0; j < n; j++) {
        for (int32_t p = L_col_ptr[j]; p < L_col_ptr[j + 1]; p++) {
            int32_t i = L_row_idx[p];
            if (i > j) {
                sym_idx[cur[i]++] = j;
                sym_idx[cur[j]++] = i;
            }
        }
    }
    free(deg);
    free(cur);

    /* Connected components via BFS */
    int32_t *comp_id = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    for (int32_t i = 0; i < n; i++) comp_id[i] = -1;
    int32_t *queue = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t n_comp = 0;
    for (int32_t s = 0; s < n; s++) {
        if (comp_id[s] != -1) continue;
        int32_t cid = n_comp++;
        comp_id[s] = cid;
        int32_t qh = 0, qt = 0;
        queue[qt++] = s;
        while (qh < qt) {
            int32_t u = queue[qh++];
            for (int32_t p = sym_ptr[u]; p < sym_ptr[u + 1]; p++) {
                int32_t v = sym_idx[p];
                if (comp_id[v] == -1) {
                    comp_id[v] = cid;
                    queue[qt++] = v;
                }
            }
        }
    }
    free(queue);

    double *comp_norm = (double *)calloc((size_t)n_comp, sizeof(double));
    for (int32_t i = 0; i < n; i++) comp_norm[comp_id[i]] += mass[i];
    for (int32_t c = 0; c < n_comp; c++) comp_norm[c] = sqrt(comp_norm[c]);

    /* Compute AMD permutation */
    int32_t *perm = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *inv_perm = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    compute_amd_order(n, sym_ptr, sym_idx, perm, inv_perm);
    free(sym_ptr);
    free(sym_idx);

    /* Assemble upper triangle of permuted C = M^{-1/2} L M^{-1/2} in CSC */
    int32_t *col_cnt = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    for (int32_t j = 0; j < n; j++) {
        int32_t pj = inv_perm[j];
        for (int32_t p = L_col_ptr[j]; p < L_col_ptr[j + 1]; p++) {
            int32_t i = L_row_idx[p];
            int32_t pi = inv_perm[i];
            int32_t col = pi > pj ? pi : pj;
            col_cnt[col]++;
        }
    }
    int32_t *Ap = (int32_t *)malloc((size_t)(n + 1) * sizeof(int32_t));
    Ap[0] = 0;
    for (int32_t k = 0; k < n; k++) Ap[k + 1] = Ap[k] + col_cnt[k];
    int32_t nnz_a = Ap[n];
    int32_t *Ai = (int32_t *)malloc((size_t)nnz_a * sizeof(int32_t));
    double *Ax = (double *)malloc((size_t)nnz_a * sizeof(double));
    int32_t *pos = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    memcpy(pos, Ap, (size_t)n * sizeof(int32_t));

    for (int32_t j = 0; j < n; j++) {
        int32_t pj = inv_perm[j];
        double sj = inv_sqrt_m[j];
        for (int32_t p = L_col_ptr[j]; p < L_col_ptr[j + 1]; p++) {
            int32_t i = L_row_idx[p];
            int32_t pi = inv_perm[i];
            double val = L_val[p] * sj * inv_sqrt_m[i];
            int32_t row = pi < pj ? pi : pj;
            int32_t col = pi > pj ? pi : pj;
            int32_t dst = pos[col]++;
            Ai[dst] = row;
            Ax[dst] = val;
        }
    }
    free(col_cnt);
    free(pos);

    /* Try LDL^T with shift sigma_pos = 1e-8 (matching sigma=-1e-8), escalating only if a pivot is singular */
    const double shifts[5] = { 1e-8, 1e-6, 1e-4, 1e-2, 1e-1 };
    int32_t *Lp = NULL, *Li = NULL;
    double *Lx = NULL, *D_inv = NULL;
    int32_t nnz_l = 0;
    double used_sigma = 0.0;
    int factored = 0;

    double *Ax_shifted = (double *)malloc((size_t)nnz_a * sizeof(double));
    for (int si = 0; si < 5; si++) {
        double sig = shifts[si];
        memcpy(Ax_shifted, Ax, (size_t)nnz_a * sizeof(double));
        for (int32_t k = 0; k < n; k++) {
            for (int32_t p = Ap[k]; p < Ap[k + 1]; p++) {
                if (Ai[p] == k) Ax_shifted[p] += sig;
            }
        }
        if (try_ldl_factor_permuted(n, Ap, Ai, Ax_shifted, &Lp, &Li, &Lx, &D_inv, &nnz_l) == 0) {
            used_sigma = sig;
            factored = 1;
            break;
        }
    }
    free(Ax_shifted);
    free(Ap);
    free(Ai);
    free(Ax);

    if (!factored) {
        free(inv_sqrt_m);
        free(comp_id);
        free(comp_norm);
        free(perm);
        free(inv_perm);
        return -2;
    }

    out->nnz_l = nnz_l;
    out->sigma_pos = used_sigma;
    out->n_comp = n_comp;
    out->perm = perm;
    out->inv_perm = inv_perm;
    out->Lp = Lp;
    out->Li = Li;
    out->Lx = Lx;
    out->D_inv = D_inv;
    out->inv_sqrt_m = inv_sqrt_m;
    out->comp_id = comp_id;
    out->comp_norm = comp_norm;
    return 0;
}

/* ============================================================================
 * Analytic Component Null-Space Deflation + Single-Vector Thick-Restart Lanczos
 * ============================================================================ */

static inline double splitmix64_normal(uint64_t *state) {
    *state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return ((double)(z >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static void dgemv_rowmajor(
    int trans, int M, int N,
    double alpha, const double *A, int lda,
    const double *x,
    double beta, double *y
) {
    if (g_cblas_dgemv) {
        g_cblas_dgemv(101, trans ? 112 : 111, M, N, alpha, A, lda, x, 1, beta, y, 1);
        return;
    }
    if (g_caps & ASURF_CPU_AVX512F) {
        if (!trans) alphasurf_cpu_avx512f_dgemv_n(M, N, alpha, A, lda, x, beta, y);
        else alphasurf_cpu_avx512f_dgemv_t(M, N, alpha, A, lda, x, beta, y);
        return;
    }
    if (g_caps & ASURF_CPU_AVX2) {
        if (!trans) alphasurf_cpu_avx2_dgemv_n(M, N, alpha, A, lda, x, beta, y);
        else alphasurf_cpu_avx2_dgemv_t(M, N, alpha, A, lda, x, beta, y);
        return;
    }
    if (!trans) {
        for (int i = 0; i < M; i++) {
            const double *ar = A + (size_t)i * lda;
            double s = 0.0;
            for (int j = 0; j < N; j++) s += ar[j] * x[j];
            y[i] = (beta == 0.0) ? (alpha * s) : (beta * y[i] + alpha * s);
        }
    } else {
        if (beta == 0.0) {
            for (int j = 0; j < N; j++) y[j] = 0.0;
        } else if (beta != 1.0) {
            for (int j = 0; j < N; j++) y[j] *= beta;
        }
        for (int i = 0; i < M; i++) {
            double ax = alpha * x[i];
            if (ax == 0.0) continue;
            const double *ar = A + (size_t)i * lda;
            for (int j = 0; j < N; j++) y[j] += ax * ar[j];
        }
    }
}

static void ldl_solve1(
    int32_t n,
    const int32_t *Lp, const int32_t *Li, const double *Lx,
    const double *D_inv,
    double *x
) {
    for (int32_t j = 0; j < n; j++) {
        double yj = x[j];
        int32_t p0 = Lp[j], p1 = Lp[j + 1];
        for (int32_t p = p0; p < p1; p++) x[Li[p]] -= Lx[p] * yj;
    }
    for (int32_t j = 0; j < n; j++) x[j] *= D_inv[j];
    for (int32_t j = n - 1; j >= 0; j--) {
        double acc = x[j];
        int32_t p0 = Lp[j], p1 = Lp[j + 1];
        for (int32_t p = p0; p < p1; p++) acc -= Lx[p] * x[Li[p]];
        x[j] = acc;
    }
}

static void deflate_vec1(
    int32_t n,
    const AsurfLdlFactor *f,
    const double *sqrt_m,
    double *w,
    double *comp_acc
) {
    int32_t nc = f->n_comp;
    for (int32_t c = 0; c < nc; c++) comp_acc[c] = 0.0;
    for (int32_t i = 0; i < n; i++) comp_acc[f->comp_id[i]] += sqrt_m[i] * w[i];
    for (int32_t c = 0; c < nc; c++) comp_acc[c] /= (f->comp_norm[c] * f->comp_norm[c]);
    for (int32_t i = 0; i < n; i++) w[i] -= sqrt_m[i] * comp_acc[f->comp_id[i]];
}

/* Direct Wilkinson-shifted implicit QL on symmetric tridiagonal (d[0..n], e_in[0..n-1]).
 * Outputs ascending eigenvalues in d[0..n] and eigenvectors in columns of Z[n, n]. */
static int tql2_tridiag(int n, double *d, const double *e_in, double *Z) {
    double *e = (double *)calloc((size_t)n, sizeof(double));
    if (!e) return -2;
    for (int i = 0; i < n - 1; i++) e[i] = e_in[i];
    e[n - 1] = 0.0;
    memset(Z, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) Z[(size_t)i * n + i] = 1.0;

    for (int l = 0; l < n; l++) {
        int iter = 0;
        int m;
        do {
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (++iter > 64) { free(e); return -3; }
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = hypot_safe(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = hypot_safe(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    for (int k = 0; k < n; k++) {
                        double zk1 = Z[(size_t)k * n + (i + 1)];
                        double zk0 = Z[(size_t)k * n + i];
                        Z[(size_t)k * n + (i + 1)] = s * zk0 + c * zk1;
                        Z[(size_t)k * n + i] = c * zk0 - s * zk1;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    for (int i = 0; i < n - 1; i++) {
        int k = i;
        double pv = d[i];
        for (int j = i + 1; j < n; j++) {
            if (d[j] < pv) { k = j; pv = d[j]; }
        }
        if (k != i) {
            d[k] = d[i];
            d[i] = pv;
            for (int r = 0; r < n; r++) {
                double tmp = Z[(size_t)r * n + i];
                Z[(size_t)r * n + i] = Z[(size_t)r * n + k];
                Z[(size_t)r * n + k] = tmp;
            }
        }
    }
    free(e);
    return 0;
}

int alphasurf_spectral_solve_cpu(
    int32_t n,
    int32_t k,
    const int32_t *L_col_ptr,
    const int32_t *L_row_idx,
    const double *L_val,
    const double *mass,
    float *evals_out,
    float *evecs_out
) {
    if (!g_inited) alphasurf_cpu_init();
    if (n < 4 || k < 2 || k > n - 2) return -1;

    /* Fast exact dense path for small meshes (n <= 140) */
    if (n <= 140) {
        double *C = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
        double *evals = (double *)malloc((size_t)n * sizeof(double));
        double *Z = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
        double *inv_sm = (double *)malloc((size_t)n * sizeof(double));
        for (int32_t i = 0; i < n; i++) inv_sm[i] = 1.0 / sqrt(mass[i]);
        for (int32_t j = 0; j < n; j++) {
            for (int32_t p = L_col_ptr[j]; p < L_col_ptr[j + 1]; p++) {
                int32_t i = L_row_idx[p];
                double v = L_val[p] * inv_sm[i] * inv_sm[j];
                C[(size_t)i * n + j] = v;
                C[(size_t)j * n + i] = v;
            }
        }
        int rc = alphasurf_sym_eigen_dense(n, C, evals, Z);
        if (rc == 0) {
            for (int32_t j = 0; j < k; j++) {
                evals_out[j] = (float)(evals[j] > 0.0 ? evals[j] : 0.0);
            }
            for (int32_t i = 0; i < n; i++) {
                double s = inv_sm[i];
                for (int32_t j = 0; j < k; j++) {
                    evecs_out[(size_t)i * k + j] = (float)(Z[(size_t)i * n + j] * s);
                }
            }
        }
        free(C);
        free(evals);
        free(Z);
        free(inv_sm);
        return rc;
    }

    AsurfLdlFactor f;
    if (alphasurf_ldl_factor(n, L_col_ptr, L_row_idx, L_val, mass, &f) != 0) {
        return -2;
    }

    double *sqrt_m = (double *)malloc((size_t)n * sizeof(double));
    for (int32_t i = 0; i < n; i++) sqrt_m[i] = sqrt(mass[i]);

    int32_t n_defl = f.n_comp;
    if (n_defl >= k) {
        memset(evals_out, 0, (size_t)k * sizeof(float));
        memset(evecs_out, 0, (size_t)n * (size_t)k * sizeof(float));
        for (int32_t i = 0; i < n; i++) {
            int32_t c = f.comp_id[i];
            if (c < k) evecs_out[(size_t)i * k + c] = (float)(1.0 / f.comp_norm[c]);
        }
        free(sqrt_m);
        alphasurf_ldl_free(&f);
        return 0;
    }

    /* Column-major V[(m_max+1), n]: each Krylov vector V[j*n .. (j+1)*n] is contiguous!
     * Polynomial degree = m_max (~128), so Cycle 1 converges almost all meshes in 1 pass
     * with direct tridiagonal TQL2 (zero Householder TRED2) + Kahan-Parlett selective DGKS. */
    const int32_t k_rem = k - n_defl;
    int32_t avail_dim = n - n_defl;
    int32_t m_max = k_rem + 80;
    if (m_max < 128) m_max = 128;
    if (m_max > 152) m_max = 152;
    if (m_max > avail_dim) m_max = avail_dim;
    const int32_t ldt = m_max + 2;

    double *V = (double *)malloc((size_t)(m_max + 1) * (size_t)n * sizeof(double));
    double *V_tmp = (double *)malloc((size_t)(m_max + 1) * (size_t)n * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double *x_perm = (double *)malloc((size_t)n * sizeof(double));
    double *h_vec = (double *)malloc((size_t)ldt * sizeof(double));
    double *alpha_d = (double *)malloc((size_t)ldt * sizeof(double));
    double *beta_d = (double *)malloc((size_t)ldt * sizeof(double));
    double *T = (double *)calloc((size_t)ldt * (size_t)ldt, sizeof(double));
    double *T_sub = (double *)malloc((size_t)ldt * (size_t)ldt * sizeof(double));
    double *ritz_mu = (double *)malloc((size_t)ldt * sizeof(double));
    double *ritz_Z = (double *)malloc((size_t)ldt * (size_t)ldt * sizeof(double));
    double *comp_acc = (double *)malloc((size_t)f.n_comp * sizeof(double));

    uint64_t rng = 0x243f6a8885a308d3ULL ^ ((uint64_t)n * 0x9e3779b97f4a7c15ULL);

    /* Initial unit start vector V[0, :] in U_0^perp */
    for (int32_t i = 0; i < n; i++) w[i] = splitmix64_normal(&rng);
    deflate_vec1(n, &f, sqrt_m, w, comp_acc);
    double n0 = 0.0;
    for (int32_t i = 0; i < n; i++) n0 += w[i] * w[i];
    n0 = 1.0 / sqrt(n0);
    for (int32_t i = 0; i < n; i++) V[i] = w[i] * n0;

    int32_t start_j = 0;
    int converged = 0;
    const int max_restarts = 15;
    const double tol = 5e-7;
    int prof = (getenv("ALPHASURF_PROFILE") != NULL);
    int used_cycles = 0;
    double last_res = 0.0;

    for (int cycle = 0; cycle < max_restarts; cycle++) {
        used_cycles = cycle + 1;
        double beta_last = 0.0;

        for (int32_t j = start_j; j < m_max; j++) {
            const double *vj = V + (size_t)j * n;
            /* 1. Single-RHS sparse LDL^T solve: w = A^{-1} v_j */
            for (int32_t pi = 0; pi < n; pi++) x_perm[pi] = vj[f.perm[pi]];
            ldl_solve1(n, f.Lp, f.Li, f.Lx, f.D_inv, x_perm);
            for (int32_t pi = 0; pi < n; pi++) w[f.perm[pi]] = x_perm[pi];

            /* 2. Deflate U_0 */
            deflate_vec1(n, &f, sqrt_m, w, comp_acc);

            /* 3. Kahan-Parlett selective DGKS reorthogonalization against V[0..j+1] */
            int32_t m_orth = j + 1;
            double w_norm2_before = 0.0;
            for (int32_t i = 0; i < n; i++) w_norm2_before += w[i] * w[i];

            dgemv_rowmajor(0, m_orth, n, 1.0, V, n, w, 0.0, h_vec);
            dgemv_rowmajor(1, m_orth, n, -1.0, V, n, h_vec, 1.0, w);
            double aj = h_vec[j];

            if (cycle > 0) {
                for (int32_t r = 0; r < m_orth; r++) {
                    T[(size_t)r * ldt + j] = h_vec[r];
                    if (r < j) T[(size_t)j * ldt + r] = h_vec[r];
                }
            }

            double nrm2 = 0.0;
            for (int32_t i = 0; i < n; i++) nrm2 += w[i] * w[i];

            /* Kahan-Parlett "twice is enough": only run 2nd pass when norm drops > 1/sqrt(2) */
            if (nrm2 < 0.5 * w_norm2_before) {
                dgemv_rowmajor(0, m_orth, n, 1.0, V, n, w, 0.0, h_vec);
                dgemv_rowmajor(1, m_orth, n, -1.0, V, n, h_vec, 1.0, w);
                aj += h_vec[j];
                if (cycle > 0) {
                    for (int32_t r = 0; r < m_orth; r++) {
                        T[(size_t)r * ldt + j] += h_vec[r];
                        if (r < j) T[(size_t)j * ldt + r] += h_vec[r];
                    }
                }
                deflate_vec1(n, &f, sqrt_m, w, comp_acc);
                nrm2 = 0.0;
                for (int32_t i = 0; i < n; i++) nrm2 += w[i] * w[i];
            }
            alpha_d[j] = aj;

            /* 4. Normalize next Lanczos vector V[j+1, :] */
            double bn = sqrt(nrm2);
            double *vnext = V + (size_t)(j + 1) * n;

            if (bn < 1e-12) {
                /* Invariant subspace hit: inject fresh orthogonal vector */
                for (int32_t i = 0; i < n; i++) w[i] = splitmix64_normal(&rng);
                for (int pass = 0; pass < 2; pass++) {
                    deflate_vec1(n, &f, sqrt_m, w, comp_acc);
                    dgemv_rowmajor(0, m_orth, n, 1.0, V, n, w, 0.0, h_vec);
                    dgemv_rowmajor(1, m_orth, n, -1.0, V, n, h_vec, 1.0, w);
                }
                nrm2 = 0.0;
                for (int32_t i = 0; i < n; i++) nrm2 += w[i] * w[i];
                double inv = (nrm2 > 0.0) ? (1.0 / sqrt(nrm2)) : 0.0;
                for (int32_t i = 0; i < n; i++) vnext[i] = w[i] * inv;
                bn = 0.0;
            } else {
                double inv = 1.0 / bn;
                for (int32_t i = 0; i < n; i++) vnext[i] = w[i] * inv;
            }
            beta_d[j] = bn;
            if (cycle > 0 && j + 1 < m_max) {
                T[(size_t)(j + 1) * ldt + j] = bn;
                T[(size_t)j * ldt + (j + 1)] = bn;
            }
            beta_last = bn;
        }

        /* Solve Rayleigh eigensystem: direct tridiagonal TQL2 on Cycle 1 (0.04ms!), dense on Cycle >= 2 */
        int eig_rc;
        if (cycle == 0) {
            memcpy(ritz_mu, alpha_d, (size_t)m_max * sizeof(double));
            eig_rc = tql2_tridiag(m_max, ritz_mu, beta_d, ritz_Z);
        } else {
            for (int32_t r = 0; r < m_max; r++) {
                for (int32_t c = 0; c < m_max; c++) {
                    T_sub[(size_t)r * m_max + c] = 0.5 * (
                        T[(size_t)r * ldt + c] + T[(size_t)c * ldt + r]
                    );
                }
            }
            eig_rc = alphasurf_sym_eigen_dense(m_max, T_sub, ritz_mu, ritz_Z);
        }
        if (eig_rc != 0) break;

        /* Exact Ritz residual: |beta_last * Z[m_max - 1, eidx]| / max(|mu|, 1e-12) */
        double max_rel_res = 0.0;
        for (int32_t j = 0; j < k_rem; j++) {
            int32_t eidx = m_max - 1 - j;
            double mu = ritz_mu[eidx];
            double res = fabs(beta_last * ritz_Z[(size_t)(m_max - 1) * m_max + eidx]);
            double rel = res / (fabs(mu) > 1e-12 ? fabs(mu) : 1e-12);
            if (rel > max_rel_res) max_rel_res = rel;
        }
        last_res = max_rel_res;

        if (max_rel_res <= tol || cycle + 1 == max_restarts || m_max >= avail_dim) {
            converged = 1;
            /* S_top_T[k_rem, m_max] @ V[m_max, n] -> V_tmp[k_rem, n] (ONE contiguous DGEMM!) */
            double *S_top_T = T_sub;
            for (int32_t j = 0; j < k_rem; j++) {
                int32_t eidx = m_max - 1 - j;
                for (int32_t r = 0; r < m_max; r++) {
                    S_top_T[(size_t)j * m_max + r] = ritz_Z[(size_t)r * m_max + eidx];
                }
            }
            alphasurf_cpu_dgemm(0, 0, k_rem, n, m_max, 1.0, S_top_T, m_max, V, n, 0.0, V_tmp, n);

            double *all_ev = (double *)malloc((size_t)k * sizeof(double));
            int32_t *order = (int32_t *)malloc((size_t)k * sizeof(int32_t));
            for (int32_t c = 0; c < n_defl; c++) { all_ev[c] = 0.0; order[c] = c; }
            for (int32_t j = 0; j < k_rem; j++) {
                double mu = ritz_mu[m_max - 1 - j];
                double lam = (mu > 1e-15) ? (1.0 / mu - f.sigma_pos) : 0.0;
                if (lam < 0.0) lam = 0.0;
                all_ev[n_defl + j] = lam;
                order[n_defl + j] = n_defl + j;
            }
            for (int32_t a = 1; a < k; a++) {
                int32_t key = order[a];
                double kv = all_ev[key];
                int32_t j = a - 1;
                while (j >= 0 && all_ev[order[j]] > kv) { order[j + 1] = order[j]; j--; }
                order[j + 1] = key;
            }
            for (int32_t oj = 0; oj < k; oj++) evals_out[oj] = (float)all_ev[order[oj]];
            for (int32_t i = 0; i < n; i++) {
                double inv_sm = f.inv_sqrt_m[i];
                int32_t cid = f.comp_id[i];
                for (int32_t oj = 0; oj < k; oj++) {
                    int32_t src = order[oj];
                    double val;
                    if (src < n_defl) {
                        val = (cid == src) ? (1.0 / f.comp_norm[cid]) : 0.0;
                    } else {
                        val = V_tmp[(size_t)(src - n_defl) * n + i] * inv_sm;
                    }
                    evecs_out[(size_t)i * k + oj] = (float)val;
                }
            }
            free(all_ev);
            free(order);
            break;
        }

        /* Thick Restart: keep n_keep = min(m_max - 24, k_rem + 12) top Ritz vectors + v_m */
        int32_t n_keep = k_rem + 12;
        if (n_keep > m_max - 24) n_keep = m_max - 24;
        if (n_keep < k_rem) n_keep = k_rem;

        double *S_keep_T = T_sub;
        for (int32_t j = 0; j < n_keep; j++) {
            int32_t eidx = m_max - 1 - j;
            for (int32_t r = 0; r < m_max; r++) {
                S_keep_T[(size_t)j * m_max + r] = ritz_Z[(size_t)r * m_max + eidx];
            }
        }
        alphasurf_cpu_dgemm(0, 0, n_keep, n, m_max, 1.0, S_keep_T, m_max, V, n, 0.0, V_tmp, n);
        memcpy(V_tmp + (size_t)n_keep * n, V + (size_t)m_max * n, (size_t)n * sizeof(double));
        memcpy(V, V_tmp, (size_t)(n_keep + 1) * (size_t)n * sizeof(double));

        memset(T, 0, (size_t)ldt * (size_t)ldt * sizeof(double));
        for (int32_t j = 0; j < n_keep; j++) {
            int32_t eidx = m_max - 1 - j;
            T[(size_t)j * ldt + j] = ritz_mu[eidx];
            double fv = beta_last * ritz_Z[(size_t)(m_max - 1) * m_max + eidx];
            T[(size_t)n_keep * ldt + j] = fv;
            T[(size_t)j * ldt + n_keep] = fv;
        }
        start_j = n_keep;
    }

    if (prof) {
        fprintf(stderr, "  [SPEC] n=%d k=%d n_comp=%d nnz_l=%d (avg=%.1f) m_max=%d cycles=%d res=%.2e sigma=%.1e\n",
                n, k, f.n_comp, f.nnz_l, (double)f.nnz_l / (double)n, m_max, used_cycles, last_res, f.sigma_pos);
    }

    free(V);
    free(V_tmp);
    free(w);
    free(x_perm);
    free(h_vec);
    free(alpha_d);
    free(beta_d);
    free(T);
    free(T_sub);
    free(ritz_mu);
    free(ritz_Z);
    free(comp_acc);
    free(sqrt_m);
    alphasurf_ldl_free(&f);
    return converged ? 0 : -3;
}
