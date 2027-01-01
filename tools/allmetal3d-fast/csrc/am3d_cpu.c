#include "am3d_kernels.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define AM3D_F (64 * 64 * 33)
#define AM3D_PACKED_B_FLOATS (256 * 128)

/* =========================================================================
 * Thread-Safe Runtime CPUID SIMD Dispatch (with optional AM3D_FORCE_SIMD)
 * ========================================================================= */
static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static int g_simd_level = 0; /* 0=scalar, 1=avx2, 2=avx512 */
static float g_tw_re[64];
static float g_tw_im[64];

static void am3d_global_init(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    int hw_level = 0;
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
        hw_level = 2;
    } else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        hw_level = 1;
    }
    const char* force = getenv("AM3D_FORCE_SIMD");
    if (force && force[0] != '\0') {
        if (strcmp(force, "scalar") == 0) g_simd_level = 0;
        else if (strcmp(force, "avx2") == 0 && hw_level >= 1) g_simd_level = 1;
        else if (strcmp(force, "avx512") == 0 && hw_level >= 2) g_simd_level = 2;
        else g_simd_level = hw_level;
    } else {
        g_simd_level = hw_level;
    }
#else
    g_simd_level = 0;
#endif

    for (int k = 0; k < 64; ++k) {
        double ang = -2.0 * M_PI * (double)k / 64.0;
        g_tw_re[k] = (float)cos(ang);
        g_tw_im[k] = (float)sin(ang);
    }
}

static inline void ensure_init(void) {
    pthread_once(&g_init_once, am3d_global_init);
}

int am3d_cpu_simd_level(void) {
    ensure_init();
    return g_simd_level;
}

static void sgemm_scalar(
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    int accumulate
) {
    if (!accumulate) {
        for (int m = 0; m < M; ++m)
            memset(C + (size_t)m * ldc, 0, (size_t)N * sizeof(float));
    }
    for (int m = 0; m < M; ++m) {
        const float* am = A + (size_t)m * lda;
        float* cm = C + (size_t)m * ldc;
        for (int k = 0; k < K; ++k) {
            float av = am[k];
            const float* bk = B + (size_t)k * ldb;
            for (int n = 0; n < N; ++n) cm[n] += av * bk[n];
        }
    }
}

static void sgemm_dispatch_p(
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    int accumulate,
    float* packed_b
) {
    ensure_init();
#if defined(__x86_64__) || defined(_M_X64)
    if (g_simd_level == 2) {
        am3d_sgemm_avx512_p(M, N, K, A, lda, B, ldb, C, ldc, accumulate, packed_b);
        return;
    }
    if (g_simd_level == 1) {
        am3d_sgemm_avx2_p(M, N, K, A, lda, B, ldb, C, ldc, accumulate, packed_b);
        return;
    }
#endif
    (void)packed_b;
    sgemm_scalar(M, N, K, A, lda, B, ldb, C, ldc, accumulate);
}

static void cgemv_f_scalar(const float* W_hat, const float* X_hat, float* Y_hat, int F) {
    for (int f = 0; f < F; ++f) {
        const float* xf = X_hat + (size_t)f * 80;
        const float* wf = W_hat + (size_t)f * (32 * 80);
        float* yf = Y_hat + (size_t)f * 64;
        for (int oc = 0; oc < 32; ++oc) {
            const float* wrow = wf + (size_t)oc * 80;
            float re = 0.0f, im = 0.0f;
            for (int ic = 0; ic < 40; ++ic) {
                float wr = wrow[2 * ic + 0], wi = wrow[2 * ic + 1];
                float xr = xf[2 * ic + 0],   xi = xf[2 * ic + 1];
                re += wr * xr - wi * xi;
                im += wr * xi + wi * xr;
            }
            yf[2 * oc + 0] = re;
            yf[2 * oc + 1] = im;
        }
    }
}

static void cgemv_f_dispatch(const float* W_hat, const float* X_hat, float* Y_hat, int F) {
    ensure_init();
#if defined(__x86_64__) || defined(_M_X64)
    if (g_simd_level == 2) {
        am3d_cgemv_f_avx512(W_hat, X_hat, Y_hat, F);
        return;
    }
    if (g_simd_level == 1) {
        am3d_cgemv_f_avx2(W_hat, X_hat, Y_hat, F);
        return;
    }
#endif
    cgemv_f_scalar(W_hat, X_hat, Y_hat, F);
}

/* =========================================================================
 * Self-Contained 64-Point Radix-2 FFT + Pruned 64^3 3D R2C / C2R FFT
 * ========================================================================= */
static const uint8_t BITREV64[64] = {
     0, 32, 16, 48,  8, 40, 24, 56,  4, 36, 20, 52, 12, 44, 28, 60,
     2, 34, 18, 50, 10, 42, 26, 58,  6, 38, 22, 54, 14, 46, 30, 62,
     1, 33, 17, 49,  9, 41, 25, 57,  5, 37, 21, 53, 13, 45, 29, 61,
     3, 35, 19, 51, 11, 43, 27, 59,  7, 39, 23, 55, 15, 47, 31, 63
};

static inline void fft64_1d(float* re, float* im, int dir) {
    for (int i = 0; i < 64; ++i) {
        int j = BITREV64[i];
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const float sign = (dir > 0) ? 1.0f : -1.0f;
    for (int len = 2; len <= 64; len <<= 1) {
        int half = len >> 1;
        int step = 64 / len;
        for (int i = 0; i < 64; i += len) {
            for (int j = 0; j < half; ++j) {
                int tw_idx = j * step;
                float wr = g_tw_re[tw_idx];
                float wi = g_tw_im[tw_idx] * sign;
                int u = i + j;
                int v = u + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] = re[u] + vr;
                im[u] = im[u] + vi;
            }
        }
    }
}

/* Pruned 3D R2C FFT using caller-owned tmp1[32*32*33*2] and tmp2[32*64*33*2].
 * Uses 8-wide AVX2 batched 64-pt FFT across contiguous lanes when AVX2 is active. */
static void fft3d_r2c_32_to_64_s(
    const float* vol32,
    float* spec_out,
    float* tmp1,
    float* tmp2
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (g_simd_level >= 1) {
        float re8[64][8], im8[64][8];
        float re[64], im[64];

        /* Pass 1: along w (32 -> 33 complex), batching 8 rows of h at once */
        for (int d = 0; d < 32; ++d) {
            for (int h0 = 0; h0 < 32; h0 += 8) {
                for (int w = 0; w < 32; ++w) {
                    for (int lane = 0; lane < 8; ++lane) {
                        re8[w][lane] = vol32[((size_t)d * 32 + (h0 + lane)) * 32 + w];
                    }
                }
                memset(&re8[32][0], 0, 32 * 8 * sizeof(float));
                memset(&im8[0][0], 0, 64 * 8 * sizeof(float));
                am3d_fft64_x8_avx2(re8, im8, g_tw_re, g_tw_im, +1);
                for (int lane = 0; lane < 8; ++lane) {
                    float* dst = tmp1 + ((size_t)d * 32 + (h0 + lane)) * 33 * 2;
                    for (int w = 0; w < 33; ++w) {
                        dst[2 * w + 0] = re8[w][lane];
                        dst[2 * w + 1] = im8[w][lane];
                    }
                }
            }
        }

        /* Pass 2: along h (32 -> 64), batching 8 adjacent w columns at once (0..32), plus w=32 */
        for (int d = 0; d < 32; ++d) {
            for (int w0 = 0; w0 < 32; w0 += 8) {
                for (int h = 0; h < 32; ++h) {
                    const float* src = tmp1 + (((size_t)d * 32 + h) * 33 + w0) * 2;
                    for (int lane = 0; lane < 8; ++lane) {
                        re8[h][lane] = src[2 * lane + 0];
                        im8[h][lane] = src[2 * lane + 1];
                    }
                }
                memset(&re8[32][0], 0, 32 * 8 * sizeof(float));
                memset(&im8[32][0], 0, 32 * 8 * sizeof(float));
                am3d_fft64_x8_avx2(re8, im8, g_tw_re, g_tw_im, +1);
                for (int h = 0; h < 64; ++h) {
                    float* dst = tmp2 + (((size_t)d * 64 + h) * 33 + w0) * 2;
                    for (int lane = 0; lane < 8; ++lane) {
                        dst[2 * lane + 0] = re8[h][lane];
                        dst[2 * lane + 1] = im8[h][lane];
                    }
                }
            }
            {
                const int w = 32;
                for (int h = 0; h < 32; ++h) {
                    const float* src = tmp1 + (((size_t)d * 32 + h) * 33 + w) * 2;
                    re[h] = src[0]; im[h] = src[1];
                }
                memset(re + 32, 0, 32 * sizeof(float));
                memset(im + 32, 0, 32 * sizeof(float));
                fft64_1d(re, im, +1);
                for (int h = 0; h < 64; ++h) {
                    float* dst = tmp2 + (((size_t)d * 64 + h) * 33 + w) * 2;
                    dst[0] = re[h]; dst[1] = im[h];
                }
            }
        }

        /* Pass 3: along d (32 -> 64), batching 8 adjacent w columns at once (0..32), plus w=32 */
        for (int h = 0; h < 64; ++h) {
            for (int w0 = 0; w0 < 32; w0 += 8) {
                for (int d = 0; d < 32; ++d) {
                    const float* src = tmp2 + (((size_t)d * 64 + h) * 33 + w0) * 2;
                    for (int lane = 0; lane < 8; ++lane) {
                        re8[d][lane] = src[2 * lane + 0];
                        im8[d][lane] = src[2 * lane + 1];
                    }
                }
                memset(&re8[32][0], 0, 32 * 8 * sizeof(float));
                memset(&im8[32][0], 0, 32 * 8 * sizeof(float));
                am3d_fft64_x8_avx2(re8, im8, g_tw_re, g_tw_im, +1);
                for (int d = 0; d < 64; ++d) {
                    float* dst = spec_out + (((size_t)d * 64 + h) * 33 + w0) * 2;
                    for (int lane = 0; lane < 8; ++lane) {
                        dst[2 * lane + 0] = re8[d][lane];
                        dst[2 * lane + 1] = im8[d][lane];
                    }
                }
            }
            {
                const int w = 32;
                for (int d = 0; d < 32; ++d) {
                    const float* src = tmp2 + (((size_t)d * 64 + h) * 33 + w) * 2;
                    re[d] = src[0]; im[d] = src[1];
                }
                memset(re + 32, 0, 32 * sizeof(float));
                memset(im + 32, 0, 32 * sizeof(float));
                fft64_1d(re, im, +1);
                for (int d = 0; d < 64; ++d) {
                    float* dst = spec_out + (((size_t)d * 64 + h) * 33 + w) * 2;
                    dst[0] = re[d]; dst[1] = im[d];
                }
            }
        }
        return;
    }
#endif

    float re[64], im[64];

    for (int d = 0; d < 32; ++d) {
        for (int h = 0; h < 32; ++h) {
            const float* row = vol32 + ((size_t)d * 32 + h) * 32;
            memcpy(re, row, 32 * sizeof(float));
            memset(re + 32, 0, 32 * sizeof(float));
            memset(im, 0, 64 * sizeof(float));
            fft64_1d(re, im, +1);
            float* dst = tmp1 + ((size_t)d * 32 + h) * 33 * 2;
            for (int w = 0; w < 33; ++w) {
                dst[2 * w + 0] = re[w];
                dst[2 * w + 1] = im[w];
            }
        }
    }

    for (int d = 0; d < 32; ++d) {
        for (int w = 0; w < 33; ++w) {
            for (int h = 0; h < 32; ++h) {
                const float* src = tmp1 + (((size_t)d * 32 + h) * 33 + w) * 2;
                re[h] = src[0]; im[h] = src[1];
            }
            memset(re + 32, 0, 32 * sizeof(float));
            memset(im + 32, 0, 32 * sizeof(float));
            fft64_1d(re, im, +1);
            for (int h = 0; h < 64; ++h) {
                float* dst = tmp2 + (((size_t)d * 64 + h) * 33 + w) * 2;
                dst[0] = re[h]; dst[1] = im[h];
            }
        }
    }

    for (int h = 0; h < 64; ++h) {
        for (int w = 0; w < 33; ++w) {
            for (int d = 0; d < 32; ++d) {
                const float* src = tmp2 + (((size_t)d * 64 + h) * 33 + w) * 2;
                re[d] = src[0]; im[d] = src[1];
            }
            memset(re + 32, 0, 32 * sizeof(float));
            memset(im + 32, 0, 32 * sizeof(float));
            fft64_1d(re, im, +1);
            for (int d = 0; d < 64; ++d) {
                float* dst = spec_out + (((size_t)d * 64 + h) * 33 + w) * 2;
                dst[0] = re[d]; dst[1] = im[d];
            }
        }
    }
}

/* Pruned 3D C2R IFFT using caller-owned tmp1[32*64*33*2] and tmp2[32*32*33*2]. */
static void ifft3d_c2r_64_to_32_crop_relu_s(
    const float* spec_in,
    float* vol_out,
    float bias,
    float* tmp1,
    float* tmp2
) {
    const float inv_n = 1.0f / (64.0f * 64.0f * 64.0f);
#if defined(__x86_64__) || defined(_M_X64)
    if (g_simd_level >= 1) {
        float re8[64][8], im8[64][8];
        float re[64], im[64];

        /* Pass 1: along d (64 -> crop 16..48), batching 8 adjacent w columns */
        for (int h = 0; h < 64; ++h) {
            for (int w0 = 0; w0 < 32; w0 += 8) {
                for (int d = 0; d < 64; ++d) {
                    const float* src = spec_in + (((size_t)d * 64 + h) * 33 + w0) * 2;
                    for (int lane = 0; lane < 8; ++lane) {
                        re8[d][lane] = src[2 * lane + 0];
                        im8[d][lane] = src[2 * lane + 1];
                    }
                }
                am3d_fft64_x8_avx2(re8, im8, g_tw_re, g_tw_im, -1);
                for (int d = 0; d < 32; ++d) {
                    float* dst = tmp1 + (((size_t)d * 64 + h) * 33 + w0) * 2;
                    for (int lane = 0; lane < 8; ++lane) {
                        dst[2 * lane + 0] = re8[d + 16][lane];
                        dst[2 * lane + 1] = im8[d + 16][lane];
                    }
                }
            }
            {
                const int w = 32;
                for (int d = 0; d < 64; ++d) {
                    const float* src = spec_in + (((size_t)d * 64 + h) * 33 + w) * 2;
                    re[d] = src[0]; im[d] = src[1];
                }
                fft64_1d(re, im, -1);
                for (int d = 0; d < 32; ++d) {
                    float* dst = tmp1 + (((size_t)d * 64 + h) * 33 + w) * 2;
                    dst[0] = re[d + 16]; dst[1] = im[d + 16];
                }
            }
        }

        /* Pass 2: along h (64 -> crop 16..48), batching 8 adjacent w columns */
        for (int d = 0; d < 32; ++d) {
            for (int w0 = 0; w0 < 32; w0 += 8) {
                for (int h = 0; h < 64; ++h) {
                    const float* src = tmp1 + (((size_t)d * 64 + h) * 33 + w0) * 2;
                    for (int lane = 0; lane < 8; ++lane) {
                        re8[h][lane] = src[2 * lane + 0];
                        im8[h][lane] = src[2 * lane + 1];
                    }
                }
                am3d_fft64_x8_avx2(re8, im8, g_tw_re, g_tw_im, -1);
                for (int h = 0; h < 32; ++h) {
                    float* dst = tmp2 + (((size_t)d * 32 + h) * 33 + w0) * 2;
                    for (int lane = 0; lane < 8; ++lane) {
                        dst[2 * lane + 0] = re8[h + 16][lane];
                        dst[2 * lane + 1] = im8[h + 16][lane];
                    }
                }
            }
            {
                const int w = 32;
                for (int h = 0; h < 64; ++h) {
                    const float* src = tmp1 + (((size_t)d * 64 + h) * 33 + w) * 2;
                    re[h] = src[0]; im[h] = src[1];
                }
                fft64_1d(re, im, -1);
                for (int h = 0; h < 32; ++h) {
                    float* dst = tmp2 + (((size_t)d * 32 + h) * 33 + w) * 2;
                    dst[0] = re[h + 16]; dst[1] = im[h + 16];
                }
            }
        }

        /* Pass 3: along w (Hermitian 33 -> 64 -> crop 16..48 + bias + ReLU), batching 8 rows of h */
        for (int d = 0; d < 32; ++d) {
            for (int h0 = 0; h0 < 32; h0 += 8) {
                for (int lane = 0; lane < 8; ++lane) {
                    const float* src = tmp2 + ((size_t)d * 32 + (h0 + lane)) * 33 * 2;
                    for (int w = 0; w < 33; ++w) {
                        re8[w][lane] = src[2 * w + 0];
                        im8[w][lane] = src[2 * w + 1];
                    }
                    for (int w = 33; w < 64; ++w) {
                        re8[w][lane] =  src[2 * (64 - w) + 0];
                        im8[w][lane] = -src[2 * (64 - w) + 1];
                    }
                }
                am3d_fft64_x8_avx2(re8, im8, g_tw_re, g_tw_im, -1);
                for (int lane = 0; lane < 8; ++lane) {
                    float* dst = vol_out + ((size_t)d * 32 + (h0 + lane)) * 32;
                    for (int w = 0; w < 32; ++w) {
                        float v = re8[w + 16][lane] * inv_n + bias;
                        dst[w] = (v > 0.0f) ? v : 0.0f;
                    }
                }
            }
        }
        return;
    }
#endif

    float re[64], im[64];

    for (int h = 0; h < 64; ++h) {
        for (int w = 0; w < 33; ++w) {
            for (int d = 0; d < 64; ++d) {
                const float* src = spec_in + (((size_t)d * 64 + h) * 33 + w) * 2;
                re[d] = src[0]; im[d] = src[1];
            }
            fft64_1d(re, im, -1);
            for (int d = 0; d < 32; ++d) {
                float* dst = tmp1 + (((size_t)d * 64 + h) * 33 + w) * 2;
                dst[0] = re[d + 16]; dst[1] = im[d + 16];
            }
        }
    }

    for (int d = 0; d < 32; ++d) {
        for (int w = 0; w < 33; ++w) {
            for (int h = 0; h < 64; ++h) {
                const float* src = tmp1 + (((size_t)d * 64 + h) * 33 + w) * 2;
                re[h] = src[0]; im[h] = src[1];
            }
            fft64_1d(re, im, -1);
            for (int h = 0; h < 32; ++h) {
                float* dst = tmp2 + (((size_t)d * 32 + h) * 33 + w) * 2;
                dst[0] = re[h + 16]; dst[1] = im[h + 16];
            }
        }
    }

    for (int d = 0; d < 32; ++d) {
        for (int h = 0; h < 32; ++h) {
            const float* src = tmp2 + ((size_t)d * 32 + h) * 33 * 2;
            for (int w = 0; w < 33; ++w) {
                re[w] = src[2 * w + 0];
                im[w] = src[2 * w + 1];
            }
            for (int w = 33; w < 64; ++w) {
                re[w] =  src[2 * (64 - w) + 0];
                im[w] = -src[2 * (64 - w) + 1];
            }
            fft64_1d(re, im, -1);
            float* dst = vol_out + ((size_t)d * 32 + h) * 32;
            for (int w = 0; w < 32; ++w) {
                float v = re[w + 16] * inv_n + bias;
                dst[w] = (v > 0.0f) ? v : 0.0f;
            }
        }
    }
}

/* =========================================================================
 * Reusable Per-Thread Scratch Workspace (zero malloc/free per box or FFT)
 * ========================================================================= */
typedef struct {
    float* bufA;        /* 200 * 32768 = 25.0 MiB */
    float* bufB;        /* 200 * 32768 = 25.0 MiB */
    float* tmp_big1;    /* max(out_d_major=200*32768, x_hat=AM3D_F*80) = 41.25 MiB */
    float* tmp_big2;    /* max(col_buf=200*36*1024, y_hat=AM3D_F*64)   = 33.0 MiB */
    float* spec;        /* AM3D_F * 2 = 1.03 MiB */
    float* fft_tmp1;    /* 32 * 64 * 33 * 2 = 0.52 MiB */
    float* fft_tmp2;    /* 32 * 64 * 33 * 2 = 0.52 MiB */
    float* packed_b;    /* 256 * 128 = 0.125 MiB */
} Am3dCpuScratch;

void* am3d_cpu_scratch_create(void) {
    ensure_init();
    Am3dCpuScratch* s = (Am3dCpuScratch*)calloc(1, sizeof(Am3dCpuScratch));
    if (!s) return NULL;
    s->bufA     = (float*)malloc((size_t)200 * 32768 * sizeof(float));
    s->bufB     = (float*)malloc((size_t)200 * 32768 * sizeof(float));
    size_t sz1 = (size_t)AM3D_F * 40 * 2;
    if (sz1 < (size_t)200 * 32768) sz1 = (size_t)200 * 32768;
    size_t sz2 = (size_t)AM3D_F * 32 * 2;
    if (sz2 < (size_t)200 * 36 * 1024) sz2 = (size_t)200 * 36 * 1024;
    s->tmp_big1 = (float*)malloc(sz1 * sizeof(float));
    s->tmp_big2 = (float*)malloc(sz2 * sizeof(float));
    s->spec     = (float*)malloc((size_t)AM3D_F * 2 * sizeof(float));
    s->fft_tmp1 = (float*)malloc((size_t)32 * 64 * 33 * 2 * sizeof(float));
    s->fft_tmp2 = (float*)malloc((size_t)32 * 64 * 33 * 2 * sizeof(float));
    s->packed_b = (float*)malloc((size_t)AM3D_PACKED_B_FLOATS * sizeof(float));
    if (!s->bufA || !s->bufB || !s->tmp_big1 || !s->tmp_big2 ||
        !s->spec || !s->fft_tmp1 || !s->fft_tmp2 || !s->packed_b) {
        am3d_cpu_scratch_destroy(s);
        return NULL;
    }
    return s;
}

void am3d_cpu_scratch_destroy(void* sp) {
    if (!sp) return;
    Am3dCpuScratch* s = (Am3dCpuScratch*)sp;
    free(s->bufA);
    free(s->bufB);
    free(s->tmp_big1);
    free(s->tmp_big2);
    free(s->spec);
    free(s->fft_tmp1);
    free(s->fft_tmp2);
    free(s->packed_b);
    free(s);
}

/* =========================================================================
 * LocationModel CPU Context (precomputed conv5 W_hat + repacked conv1..4,6..7)
 * ========================================================================= */
typedef struct {
    float* w1_kd; float b1[40];
    float* w2_kd; float b2[80];
    float* w3_kd; float b3[200];
    float* w4_kd; float b4[40];
    float* w5_hat; float b5[32]; /* [F, 32, 40, 2] */
    float* w6_kd; float b6[16];
    float* w7_kd; float b7[1];
} Am3dCpuLocCtx;

static float* repack_k6_kd(const float* w, int c_out, int c_in) {
    size_t plane = (size_t)c_out * c_in * 36;
    float* dst = (float*)malloc(6 * plane * sizeof(float));
    for (int kd = 0; kd < 6; ++kd) {
        float* d_kd = dst + (size_t)kd * plane;
        for (int oc = 0; oc < c_out; ++oc) {
            float* d_row = d_kd + (size_t)oc * (c_in * 36);
            for (int ic = 0; ic < c_in; ++ic) {
                const float* src = w + ((((size_t)oc * c_in + ic) * 6 + kd) * 6) * 6;
                memcpy(d_row + (size_t)ic * 36, src, 36 * sizeof(float));
            }
        }
    }
    return dst;
}

typedef struct {
    const float* conv5_w;
    float* w5_hat;
    int oc_start;
    int oc_end;
} W5PrecompArg;

static void* precomp_w5_worker(void* argp) {
    W5PrecompArg* a = (W5PrecompArg*)argp;
    float* flipped = (float*)malloc(32 * 32 * 32 * sizeof(float));
    /* Batch 8 input channels at a time to reduce TLB/cache scatter into 1.38 GiB w5_hat by 8x */
    float* specs8  = (float*)malloc((size_t)8 * AM3D_F * 2 * sizeof(float));
    float* tmp1    = (float*)malloc((size_t)32 * 64 * 33 * 2 * sizeof(float));
    float* tmp2    = (float*)malloc((size_t)32 * 64 * 33 * 2 * sizeof(float));

    for (int oc = a->oc_start; oc < a->oc_end; ++oc) {
        for (int ic0 = 0; ic0 < 40; ic0 += 8) {
            for (int j = 0; j < 8; ++j) {
                int ic = ic0 + j;
                const float* src = a->conv5_w + ((size_t)oc * 40 + ic) * 32768;
                for (int d = 0; d < 32; ++d) {
                    for (int h = 0; h < 32; ++h) {
                        const float* srow = src + ((size_t)(31 - d) * 32 + (31 - h)) * 32;
                        float* drow = flipped + ((size_t)d * 32 + h) * 32;
                        for (int w = 0; w < 32; ++w) drow[w] = srow[31 - w];
                    }
                }
                fft3d_r2c_32_to_64_s(flipped, specs8 + (size_t)j * AM3D_F * 2, tmp1, tmp2);
            }
            for (int f = 0; f < AM3D_F; ++f) {
                float* dst = a->w5_hat + (((size_t)f * 32 + oc) * 40 + ic0) * 2;
                for (int j = 0; j < 8; ++j) {
                    const float* s = specs8 + ((size_t)j * AM3D_F + f) * 2;
                    dst[2 * j + 0] = s[0];
                    dst[2 * j + 1] = s[1];
                }
            }
        }
    }
    free(flipped);
    free(specs8);
    free(tmp1);
    free(tmp2);
    return NULL;
}

void* am3d_cpu_loc_create(const Am3dLocationWeights* w, int num_threads) {
    ensure_init();

    Am3dCpuLocCtx* ctx = (Am3dCpuLocCtx*)calloc(1, sizeof(Am3dCpuLocCtx));
    ctx->w1_kd = repack_k6_kd(w->conv1_w, 40, 8);   memcpy(ctx->b1, w->conv1_b, 40 * sizeof(float));
    ctx->w2_kd = repack_k6_kd(w->conv2_w, 80, 40);  memcpy(ctx->b2, w->conv2_b, 80 * sizeof(float));
    ctx->w3_kd = repack_k6_kd(w->conv3_w, 200, 80); memcpy(ctx->b3, w->conv3_b, 200 * sizeof(float));
    ctx->w4_kd = repack_k6_kd(w->conv4_w, 40, 200); memcpy(ctx->b4, w->conv4_b, 40 * sizeof(float));
    ctx->w6_kd = repack_k6_kd(w->conv6_w, 16, 32);  memcpy(ctx->b6, w->conv6_b, 16 * sizeof(float));
    ctx->w7_kd = repack_k6_kd(w->conv7_w, 1, 16);   memcpy(ctx->b7, w->conv7_b, 1 * sizeof(float));
    memcpy(ctx->b5, w->conv5_b, 32 * sizeof(float));

    ctx->w5_hat = (float*)malloc((size_t)AM3D_F * 32 * 40 * 2 * sizeof(float));

    if (num_threads < 1) num_threads = 1;
    if (num_threads > 16) num_threads = 16;

    if (num_threads == 1) {
        W5PrecompArg a = { w->conv5_w, ctx->w5_hat, 0, 32 };
        precomp_w5_worker(&a);
    } else {
        pthread_t threads[16];
        W5PrecompArg args[16];
        int base = 32 / num_threads;
        int rem = 32 % num_threads;
        int cur = 0;
        for (int t = 0; t < num_threads; ++t) {
            int cnt = base + (t < rem ? 1 : 0);
            args[t].conv5_w = w->conv5_w;
            args[t].w5_hat = ctx->w5_hat;
            args[t].oc_start = cur;
            args[t].oc_end = cur + cnt;
            cur += cnt;
            pthread_create(&threads[t], NULL, precomp_w5_worker, &args[t]);
        }
        for (int t = 0; t < num_threads; ++t) pthread_join(threads[t], NULL);
    }
    return ctx;
}

void am3d_cpu_loc_destroy(void* ctxp) {
    if (!ctxp) return;
    Am3dCpuLocCtx* ctx = (Am3dCpuLocCtx*)ctxp;
    free(ctx->w1_kd);
    free(ctx->w2_kd);
    free(ctx->w3_kd);
    free(ctx->w4_kd);
    free(ctx->w5_hat);
    free(ctx->w6_kd);
    free(ctx->w7_kd);
    free(ctx);
}

/* Conv3d k=6 padding="same" (pad_left=2, pad_right=3) on 32x32x32 volume.
 * Input-slice-outer loop: builds 2D im2col(in[:, id, :, :]) ONCE per input slice
 * instead of 6 times, using branch-free memcpy rows, and writes into D-major
 * out_d_major[32, c_out, 1024] before transposing with bias + activation. */
static void conv3d_same_k6_32_s(
    const float* in, int c_in,
    const float* w_kd, const float* bias, int c_out,
    float* out, float* col_buf, float* out_d_major, float* packed_b,
    int act
) {
    const int K2d = c_in * 36;
    const size_t w_plane = (size_t)c_out * K2d;
    const size_t d_stride = (size_t)c_out * 1024;
    uint8_t d_touched[32];
    memset(d_touched, 0, sizeof(d_touched));

    for (int id = 0; id < 32; ++id) {
        /* Build 2D im2col ONCE for input slice id: col_buf[c_in * 36, 1024] */
        for (int ic = 0; ic < c_in; ++ic) {
            const float* in_sl = in + ((size_t)ic * 32 + id) * 1024;
            for (int kh = 0; kh < 6; ++kh) {
                const int h_shift = kh - 2;
                for (int kw = 0; kw < 6; ++kw) {
                    const int w_shift = kw - 2;
                    float* col_row = col_buf + ((size_t)(ic * 36 + kh * 6 + kw)) * 1024;
                    const int pad_l = (w_shift < 0) ? -w_shift : 0;
                    const int pad_r = (w_shift > 0) ?  w_shift : 0;
                    const int copy_n = 32 - pad_l - pad_r;
                    const int src_off = (w_shift > 0) ? w_shift : 0;

                    for (int h = 0; h < 32; ++h) {
                        const int ih = h + h_shift;
                        float* cr = col_row + h * 32;
                        if (ih < 0 || ih >= 32) {
                            memset(cr, 0, 32 * sizeof(float));
                        } else {
                            const float* ir = in_sl + ih * 32;
                            if (pad_l > 0) memset(cr, 0, (size_t)pad_l * sizeof(float));
                            memcpy(cr + pad_l, ir + src_off, (size_t)copy_n * sizeof(float));
                            if (pad_r > 0) memset(cr + pad_l + copy_n, 0, (size_t)pad_r * sizeof(float));
                        }
                    }
                }
            }
        }

        /* Apply this input slice to every valid output slice d = id + 2 - kd */
#if defined(__x86_64__) || defined(_M_X64)
        if (g_simd_level == 1) {
            const float* As[6];
            float* Cs[6];
            int accs[6];
            int ds[6];
            int n_kd = 0;
            for (int kd = 0; kd < 6; ++kd) {
                const int d = id + 2 - kd;
                if (d < 0 || d >= 32) continue;
                As[n_kd] = w_kd + (size_t)kd * w_plane;
                Cs[n_kd] = out_d_major + (size_t)d * d_stride;
                accs[n_kd] = d_touched[d];
                ds[n_kd] = d;
                ++n_kd;
            }
            if (n_kd > 0) {
                am3d_sgemm_avx2_multi_kd(c_out, 1024, K2d, n_kd, As, K2d, col_buf, 1024, Cs, 1024, accs, packed_b);
                for (int j = 0; j < n_kd; ++j) d_touched[ds[j]] = 1;
            }
        } else
#endif
        for (int kd = 0; kd < 6; ++kd) {
            const int d = id + 2 - kd;
            if (d < 0 || d >= 32) continue;
            sgemm_dispatch_p(
                c_out, 1024, K2d,
                w_kd + (size_t)kd * w_plane, K2d,
                col_buf, 1024,
                out_d_major + (size_t)d * d_stride, 1024,
                d_touched[d],
                packed_b
            );
            d_touched[d] = 1;
        }
    }

    /* Transpose out_d_major[d, oc, 1024] -> out[oc, d, 1024] with bias + activation */
    for (int d = 0; d < 32; ++d) {
        const float* d_base = out_d_major + (size_t)d * d_stride;
        const int touched = d_touched[d];
        for (int oc = 0; oc < c_out; ++oc) {
            const float* src = d_base + (size_t)oc * 1024;
            float* dst = out + ((size_t)oc * 32 + d) * 1024;
            const float b = bias[oc];
            if (!touched) {
                float v = b;
                if (act == 1) v = (v > 0.0f) ? v : 0.0f;
                else if (act == 2) v = 1.0f / (1.0f + expf(-v));
                for (int i = 0; i < 1024; ++i) dst[i] = v;
            } else if (act == 1) {
                for (int i = 0; i < 1024; ++i) {
                    float v = src[i] + b;
                    dst[i] = (v > 0.0f) ? v : 0.0f;
                }
            } else if (act == 2) {
                for (int i = 0; i < 1024; ++i) {
                    float v = src[i] + b;
                    dst[i] = 1.0f / (1.0f + expf(-v));
                }
            } else {
                for (int i = 0; i < 1024; ++i) dst[i] = src[i] + b;
            }
        }
    }
}

void am3d_cpu_loc_forward_box_scratch(
    const void* ctxp,
    void* scratchp,
    const float* input_box,
    float* output_box
) {
    const Am3dCpuLocCtx* ctx = (const Am3dCpuLocCtx*)ctxp;
    Am3dCpuScratch* s = (Am3dCpuScratch*)scratchp;

    float* bufA = s->bufA;
    float* bufB = s->bufB;
    float* out_d_major = s->tmp_big1;
    float* col_buf = s->tmp_big2;
    float* packed_b = s->packed_b;

    conv3d_same_k6_32_s(input_box, 8, ctx->w1_kd, ctx->b1, 40, bufA, col_buf, out_d_major, packed_b, 1);
    conv3d_same_k6_32_s(bufA, 40, ctx->w2_kd, ctx->b2, 80, bufB, col_buf, out_d_major, packed_b, 1);
    conv3d_same_k6_32_s(bufB, 80, ctx->w3_kd, ctx->b3, 200, bufA, col_buf, out_d_major, packed_b, 1);
    conv3d_same_k6_32_s(bufA, 200, ctx->w4_kd, ctx->b4, 40, bufB, col_buf, out_d_major, packed_b, 1);

    /* conv5: 40 -> 32 via pruned 64^3 3D FFT (aliases tmp_big1/tmp_big2) */
    float* x_hat = s->tmp_big1;
    float* y_hat = s->tmp_big2;
    float* spec  = s->spec;

    for (int ic = 0; ic < 40; ++ic) {
        fft3d_r2c_32_to_64_s(bufB + (size_t)ic * 32768, spec, s->fft_tmp1, s->fft_tmp2);
        for (int f = 0; f < AM3D_F; ++f) {
            x_hat[((size_t)f * 40 + ic) * 2 + 0] = spec[2 * f + 0];
            x_hat[((size_t)f * 40 + ic) * 2 + 1] = spec[2 * f + 1];
        }
    }

    cgemv_f_dispatch(ctx->w5_hat, x_hat, y_hat, AM3D_F);

    for (int oc = 0; oc < 32; ++oc) {
        for (int f = 0; f < AM3D_F; ++f) {
            spec[2 * f + 0] = y_hat[((size_t)f * 32 + oc) * 2 + 0];
            spec[2 * f + 1] = y_hat[((size_t)f * 32 + oc) * 2 + 1];
        }
        ifft3d_c2r_64_to_32_crop_relu_s(spec, bufA + (size_t)oc * 32768, ctx->b5[oc], s->fft_tmp1, s->fft_tmp2);
    }

    conv3d_same_k6_32_s(bufA, 32, ctx->w6_kd, ctx->b6, 16, bufB, col_buf, out_d_major, packed_b, 1);
    conv3d_same_k6_32_s(bufB, 16, ctx->w7_kd, ctx->b7, 1, output_box, col_buf, out_d_major, packed_b, 2);
}

void am3d_cpu_loc_forward_box(const void* ctxp, const float* input_box, float* output_box) {
    void* s = am3d_cpu_scratch_create();
    if (!s) return;
    am3d_cpu_loc_forward_box_scratch(ctxp, s, input_box, output_box);
    am3d_cpu_scratch_destroy(s);
}

/* =========================================================================
 * IdentityModel CPU Forward (exact valid k=4 Conv3d + MaxPool3d(2) + LeakyReLU(0.2) + MLP)
 * ========================================================================= */
/* Slice-by-slice valid k=4 Conv3d: builds 2D 4x4 im2col [c_in*16, So*So] per input slice
 * instead of materializing [c_in*64, So^3] (cuts conv2 col from 270 MiB to 2.6 MiB -> L3-hot!). */
static void conv3d_valid_k4(
    const float* in, int c_in, int S,
    const float* w, const float* bias, int c_out,
    float* out, float* col2d, float* out_d_major, float* w_kd, float* packed_b, int apply_lrelu
) {
    const int So = S - 3;
    const int N2d = So * So;
    const int K2d = c_in * 16;
    const size_t w_plane = (size_t)c_out * K2d;
    const size_t d_stride = (size_t)c_out * N2d;

    /* Repack w[oc, ic, kd, 4, 4] -> w_kd[kd, oc, ic, 16] (<= 384 KiB) */
    for (int kd = 0; kd < 4; ++kd) {
        float* d_kd = w_kd + (size_t)kd * w_plane;
        for (int oc = 0; oc < c_out; ++oc) {
            float* d_row = d_kd + (size_t)oc * K2d;
            for (int ic = 0; ic < c_in; ++ic) {
                const float* src = w + ((((size_t)oc * c_in + ic) * 4 + kd) * 4) * 4;
                memcpy(d_row + (size_t)ic * 16, src, 16 * sizeof(float));
            }
        }
    }

    uint8_t d_touched[32];
    memset(d_touched, 0, sizeof(d_touched));

    for (int id = 0; id < S; ++id) {
        /* Build 2D 4x4 im2col ONCE for input slice id: col2d[c_in * 16, So * So] */
        for (int ic = 0; ic < c_in; ++ic) {
            const float* in_sl = in + ((size_t)ic * S + id) * S * S;
            for (int kh = 0; kh < 4; ++kh) {
                for (int kw = 0; kw < 4; ++kw) {
                    float* col_row = col2d + (size_t)(ic * 16 + kh * 4 + kw) * N2d;
                    for (int h = 0; h < So; ++h) {
                        memcpy(col_row + (size_t)h * So, in_sl + (size_t)(h + kh) * S + kw, (size_t)So * sizeof(float));
                    }
                }
            }
        }

        for (int kd = 0; kd < 4; ++kd) {
            const int d = id - kd;
            if (d < 0 || d >= So) continue;
            sgemm_dispatch_p(
                c_out, N2d, K2d,
                w_kd + (size_t)kd * w_plane, K2d,
                col2d, N2d,
                out_d_major + (size_t)d * d_stride, N2d,
                d_touched[d],
                packed_b
            );
            d_touched[d] = 1;
        }
    }

    for (int d = 0; d < So; ++d) {
        const float* d_base = out_d_major + (size_t)d * d_stride;
        for (int oc = 0; oc < c_out; ++oc) {
            const float* src = d_base + (size_t)oc * N2d;
            float* dst = out + ((size_t)oc * So + d) * N2d;
            const float b = bias[oc];
            if (apply_lrelu) {
                for (int i = 0; i < N2d; ++i) {
                    float v = src[i] + b;
                    dst[i] = (v >= 0.0f) ? v : (0.2f * v);
                }
            } else {
                for (int i = 0; i < N2d; ++i) dst[i] = src[i] + b;
            }
        }
    }
}

static void maxpool3d_2_lrelu(const float* in, int C, int S, float* out) {
    int So = S / 2;
    for (int c = 0; c < C; ++c) {
        const float* ic = in + (size_t)c * S * S * S;
        float* oc = out + (size_t)c * So * So * So;
        for (int d = 0; d < So; ++d) {
            for (int h = 0; h < So; ++h) {
                for (int w = 0; w < So; ++w) {
                    float m = -1e30f;
                    for (int dd = 0; dd < 2; ++dd) {
                        for (int hh = 0; hh < 2; ++hh) {
                            const float* p = ic + ((size_t)(2 * d + dd) * S + (2 * h + hh)) * S + 2 * w;
                            if (p[0] > m) m = p[0];
                            if (p[1] > m) m = p[1];
                        }
                    }
                    oc[((size_t)d * So + h) * So + w] = (m >= 0.0f) ? m : (0.2f * m);
                }
            }
        }
    }
}

static void linear_layer(const float* in, int in_dim, const float* w, const float* b, float* out, int out_dim, int lrelu) {
    for (int o = 0; o < out_dim; ++o) {
        const float* wr = w + (size_t)o * in_dim;
        float s = b[o];
        for (int i = 0; i < in_dim; ++i) s += wr[i] * in[i];
        out[o] = (lrelu && s < 0.0f) ? (0.2f * s) : s;
    }
}

static void softmax_inplace(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }
    for (int i = 0; i < n; ++i) x[i] /= sum;
}

void am3d_cpu_id_forward_site(
    const Am3dIdentityWeights* w,
    const float* input_box,
    float prob,
    float* out_id6,
    float* out_geo7
) {
    ensure_init();
    float* b1 = (float*)malloc((size_t)60  * 29 * 29 * 29 * sizeof(float));
    float* b2 = (float*)malloc((size_t)100 * 26 * 26 * 26 * sizeof(float));
    float* b3 = (float*)malloc((size_t)100 * 13 * 13 * 13 * sizeof(float));
    float* b4 = (float*)malloc((size_t)80  * 10 * 10 * 10 * sizeof(float));
    float* b5 = (float*)malloc((size_t)30  *  7 *  7 *  7 * sizeof(float));
    float* b6 = (float*)malloc((size_t)20  *  4 *  4 *  4 * sizeof(float));
    /* Slice-by-slice 2D im2col: max is conv2 (60*16 * 26*26 = 2.6 MiB) vs 270 MiB previously! */
    float* col2d = (float*)malloc((size_t)100 * 16 * 29 * 29 * sizeof(float));
    float* out_dm = (float*)malloc((size_t)100 * 26 * 26 * 26 * sizeof(float));
    float* w_kd = (float*)malloc((size_t)100 * 80 * 64 * sizeof(float));
    float* packed_b = (float*)malloc((size_t)AM3D_PACKED_B_FLOATS * sizeof(float));

    conv3d_valid_k4(input_box, 8, 32, w->conv1_w, w->conv1_b, 60, b1, col2d, out_dm, w_kd, packed_b, 1);
    conv3d_valid_k4(b1, 60, 29, w->conv2_w, w->conv2_b, 100, b2, col2d, out_dm, w_kd, packed_b, 0);
    maxpool3d_2_lrelu(b2, 100, 26, b3);
    conv3d_valid_k4(b3, 100, 13, w->conv4_w, w->conv4_b, 80, b4, col2d, out_dm, w_kd, packed_b, 1);
    conv3d_valid_k4(b4, 80, 10, w->conv5_w, w->conv5_b, 30, b5, col2d, out_dm, w_kd, packed_b, 1);
    conv3d_valid_k4(b5, 30, 7, w->conv6_w, w->conv6_b, 20, b6, col2d, out_dm, w_kd, packed_b, 1);

    float fp[1281];
    memcpy(fp, b6, 1280 * sizeof(float));
    fp[1280] = prob;

    float h1[250], h2[100];
    linear_layer(fp, 1281, w->fc1_id_w, w->fc1_id_b, h1, 250, 1);
    linear_layer(h1, 250,  w->fc2_id_w, w->fc2_id_b, h2, 100, 1);
    linear_layer(h2, 100,  w->fc3_id_w, w->fc3_id_b, out_id6, 6, 0);
    softmax_inplace(out_id6, 6);

    linear_layer(fp, 1281, w->fc1_geo_w, w->fc1_geo_b, h1, 250, 1);
    linear_layer(h1, 250,  w->fc2_geo_w, w->fc2_geo_b, h2, 100, 1);
    linear_layer(h2, 100,  w->fc3_geo_w, w->fc3_geo_b, out_geo7, 7, 0);
    softmax_inplace(out_geo7, 7);

    free(b1); free(b2); free(b3); free(b4); free(b5); free(b6);
    free(col2d); free(out_dm); free(w_kd); free(packed_b);
}
