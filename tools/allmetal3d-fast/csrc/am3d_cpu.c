#include "am3d_kernels.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * Runtime CPUID SIMD Dispatch
 * ========================================================================= */
static int g_simd_level = -1; /* 0=scalar, 1=avx2, 2=avx512 */

static void init_simd_level(void) {
    if (g_simd_level >= 0) return;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
        g_simd_level = 2;
    } else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        g_simd_level = 1;
    } else {
        g_simd_level = 0;
    }
#else
    g_simd_level = 0;
#endif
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

static void sgemm_dispatch(
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    int accumulate
) {
    init_simd_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (g_simd_level == 2) {
        am3d_sgemm_avx512(M, N, K, A, lda, B, ldb, C, ldc, accumulate);
        return;
    }
    if (g_simd_level == 1) {
        am3d_sgemm_avx2(M, N, K, A, lda, B, ldb, C, ldc, accumulate);
        return;
    }
#endif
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
    init_simd_level();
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

static float g_tw_re[64];
static float g_tw_im[64];
static int g_tw_init = 0;

static void init_twiddles64(void) {
    if (g_tw_init) return;
    for (int k = 0; k < 64; ++k) {
        double ang = -2.0 * M_PI * (double)k / 64.0;
        g_tw_re[k] = (float)cos(ang);
        g_tw_im[k] = (float)sin(ang);
    }
    g_tw_init = 1;
}

/* In-place 64-point radix-2 FFT. dir = +1 (forward, exp(-i2pi*k/N)), -1 (inverse, exp(+i2pi*k/N)) */
static inline void fft64_1d(float* re, float* im, int dir) {
    /* Bit-reversal */
    for (int i = 0; i < 64; ++i) {
        int j = BITREV64[i];
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    float sign = (dir > 0) ? 1.0f : -1.0f;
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

/* Pruned 3D R2C FFT: input vol[32][32][32] real -> output spec[64][64][33][2] complex (re, im) */
static void fft3d_r2c_32_to_64(const float* vol32, float* spec_out) {
    /* Stage 1: W axis (only d in 0..31, h in 0..31 are nonzero) -> tmp1[32][32][33][2] */
    float* tmp1 = (float*)malloc((size_t)32 * 32 * 33 * 2 * sizeof(float));
    float re[64], im[64];

    for (int d = 0; d < 32; ++d) {
        for (int h = 0; h < 32; ++h) {
            const float* row = vol32 + ((size_t)d * 32 + h) * 32;
            for (int w = 0; w < 32; ++w) { re[w] = row[w]; im[w] = 0.0f; }
            for (int w = 32; w < 64; ++w) { re[w] = 0.0f; im[w] = 0.0f; }
            fft64_1d(re, im, +1);
            float* dst = tmp1 + ((size_t)d * 32 + h) * 33 * 2;
            for (int w = 0; w < 33; ++w) {
                dst[2 * w + 0] = re[w];
                dst[2 * w + 1] = im[w];
            }
        }
    }

    /* Stage 2: H axis (only d in 0..31 are nonzero) -> tmp2[32][64][33][2] */
    float* tmp2 = (float*)malloc((size_t)32 * 64 * 33 * 2 * sizeof(float));
    for (int d = 0; d < 32; ++d) {
        for (int w = 0; w < 33; ++w) {
            for (int h = 0; h < 32; ++h) {
                const float* src = tmp1 + (((size_t)d * 32 + h) * 33 + w) * 2;
                re[h] = src[0]; im[h] = src[1];
            }
            for (int h = 32; h < 64; ++h) { re[h] = 0.0f; im[h] = 0.0f; }
            fft64_1d(re, im, +1);
            for (int h = 0; h < 64; ++h) {
                float* dst = tmp2 + (((size_t)d * 64 + h) * 33 + w) * 2;
                dst[0] = re[h]; dst[1] = im[h];
            }
        }
    }
    free(tmp1);

    /* Stage 3: D axis (all h in 0..63, w in 0..32) -> spec_out[64][64][33][2] */
    for (int h = 0; h < 64; ++h) {
        for (int w = 0; w < 33; ++w) {
            for (int d = 0; d < 32; ++d) {
                const float* src = tmp2 + (((size_t)d * 64 + h) * 33 + w) * 2;
                re[d] = src[0]; im[d] = src[1];
            }
            for (int d = 32; d < 64; ++d) { re[d] = 0.0f; im[d] = 0.0f; }
            fft64_1d(re, im, +1);
            for (int d = 0; d < 64; ++d) {
                float* dst = spec_out + (((size_t)d * 64 + h) * 33 + w) * 2;
                dst[0] = re[d]; dst[1] = im[d];
            }
        }
    }
    free(tmp2);
}

/* Pruned 3D C2R IFFT: input spec[64][64][33][2] -> cropped vol_out[32][32][32] at [16..48]^3,
 * plus bias and ReLU. */
static void ifft3d_c2r_64_to_32_crop_relu(const float* spec_in, float* vol_out, float bias) {
    const float inv_n = 1.0f / (64.0f * 64.0f * 64.0f);
    float re[64], im[64];

    /* Stage 1: D axis -> keep d in 16..47 -> tmp1[32][64][33][2] */
    float* tmp1 = (float*)malloc((size_t)32 * 64 * 33 * 2 * sizeof(float));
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

    /* Stage 2: H axis (d in 0..31) -> keep h in 16..47 -> tmp2[32][32][33][2] */
    float* tmp2 = (float*)malloc((size_t)32 * 32 * 33 * 2 * sizeof(float));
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
    free(tmp1);

    /* Stage 3: W axis (Hermitian symmetry) -> keep w in 16..47, scale, +bias, ReLU */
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
    free(tmp2);
}

/* =========================================================================
 * LocationModel CPU Context (precomputed conv5 W_hat + repacked conv1..4,6..7)
 * ========================================================================= */
#define AM3D_F (64 * 64 * 33)

typedef struct {
    /* Repacked weights for kd-sliced conv3d: [6][C_out][C_in * 36] */
    float* w1_kd; float b1[40];
    float* w2_kd; float b2[80];
    float* w3_kd; float b3[200];
    float* w4_kd; float b4[40];
    float* w5_hat; float b5[32]; /* [F, 32, 40, 2] */
    float* w6_kd; float b6[16];
    float* w7_kd; float b7[1];
} Am3dCpuLocCtx;

/* Repack weight [C_out, C_in, 6, 6, 6] -> [6][C_out][C_in * 36] */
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
    float* spec = (float*)malloc((size_t)AM3D_F * 2 * sizeof(float));

    for (int oc = a->oc_start; oc < a->oc_end; ++oc) {
        for (int ic = 0; ic < 40; ++ic) {
            const float* src = a->conv5_w + ((size_t)oc * 40 + ic) * 32768;
            for (int d = 0; d < 32; ++d) {
                for (int h = 0; h < 32; ++h) {
                    const float* srow = src + ((size_t)(31 - d) * 32 + (31 - h)) * 32;
                    float* drow = flipped + ((size_t)d * 32 + h) * 32;
                    for (int w = 0; w < 32; ++w) drow[w] = srow[31 - w];
                }
            }
            fft3d_r2c_32_to_64(flipped, spec);
            for (int f = 0; f < AM3D_F; ++f) {
                float* dst = a->w5_hat + (((size_t)f * 32 + oc) * 40 + ic) * 2;
                dst[0] = spec[2 * f + 0];
                dst[1] = spec[2 * f + 1];
            }
        }
    }
    free(flipped);
    free(spec);
    return NULL;
}

void* am3d_cpu_loc_create(const Am3dLocationWeights* w, int num_threads) {
    init_simd_level();
    init_twiddles64();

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
    if (num_threads > 32) num_threads = 32;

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
 * act: 0=none, 1=relu, 2=sigmoid.
 * Processes 1 D-slice at a time (N=1024) using kd-loop (6 calls to 2D im2col + SGEMM). */
static void conv3d_same_k6_32(
    const float* in, int c_in,
    const float* w_kd, const float* bias, int c_out,
    float* out, float* col_buf, float* out_slice,
    int act
) {
    const int K2d = c_in * 36;
    const size_t w_plane = (size_t)c_out * K2d;

    for (int d = 0; d < 32; ++d) {
        int accum = 0;
        for (int kd = 0; kd < 6; ++kd) {
            int id = d + kd - 2;
            if (id < 0 || id >= 32) continue;

            /* 2D im2col for input slice id: col_buf[c_in * 36, 1024] */
            for (int ic = 0; ic < c_in; ++ic) {
                const float* in_sl = in + ((size_t)ic * 32 + id) * 1024;
                for (int kh = 0; kh < 6; ++kh) {
                    for (int kw = 0; kw < 6; ++kw) {
                        float* col_row = col_buf + ((size_t)(ic * 36 + kh * 6 + kw)) * 1024;
                        for (int h = 0; h < 32; ++h) {
                            int ih = h + kh - 2;
                            float* cr = col_row + h * 32;
                            if (ih < 0 || ih >= 32) {
                                memset(cr, 0, 32 * sizeof(float));
                            } else {
                                const float* ir = in_sl + ih * 32;
                                int shift = kw - 2;
                                for (int w = 0; w < 32; ++w) {
                                    int iw = w + shift;
                                    cr[w] = (iw >= 0 && iw < 32) ? ir[iw] : 0.0f;
                                }
                            }
                        }
                    }
                }
            }

            sgemm_dispatch(
                c_out, 1024, K2d,
                w_kd + (size_t)kd * w_plane, K2d,
                col_buf, 1024,
                out_slice, 1024,
                accum
            );
            accum = 1;
        }

        /* Write out_slice[c_out, 1024] -> out[oc, d, 32, 32] with bias + activation */
        for (int oc = 0; oc < c_out; ++oc) {
            const float* src = out_slice + (size_t)oc * 1024;
            float* dst = out + ((size_t)oc * 32 + d) * 1024;
            float b = bias[oc];
            if (!accum) {
                for (int i = 0; i < 1024; ++i) {
                    float v = b;
                    if (act == 1) v = (v > 0.0f) ? v : 0.0f;
                    else if (act == 2) v = 1.0f / (1.0f + expf(-v));
                    dst[i] = v;
                }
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

void am3d_cpu_loc_forward_box(const void* ctxp, const float* input_box, float* output_box) {
    const Am3dCpuLocCtx* ctx = (const Am3dCpuLocCtx*)ctxp;

    /* Ping-pong feature buffers: max channels = 200 (200 * 32768 * 4 = 25 MiB) */
    float* bufA = (float*)malloc((size_t)200 * 32768 * sizeof(float));
    float* bufB = (float*)malloc((size_t)200 * 32768 * sizeof(float));
    /* Max col_buf: conv4 has c_in=200 -> 200 * 36 * 1024 * 4 = 28.1 MiB */
    float* col_buf = (float*)malloc((size_t)200 * 36 * 1024 * sizeof(float));
    float* out_slice = (float*)malloc((size_t)200 * 1024 * sizeof(float));

    /* conv1: 8 -> 40 */
    conv3d_same_k6_32(input_box, 8, ctx->w1_kd, ctx->b1, 40, bufA, col_buf, out_slice, 1);
    /* conv2: 40 -> 80 */
    conv3d_same_k6_32(bufA, 40, ctx->w2_kd, ctx->b2, 80, bufB, col_buf, out_slice, 1);
    /* conv3: 80 -> 200 */
    conv3d_same_k6_32(bufB, 80, ctx->w3_kd, ctx->b3, 200, bufA, col_buf, out_slice, 1);
    /* conv4: 200 -> 40 */
    conv3d_same_k6_32(bufA, 200, ctx->w4_kd, ctx->b4, 40, bufB, col_buf, out_slice, 1);

    /* conv5: 40 -> 32 via pruned 64^3 3D FFT */
    float* x_hat = (float*)malloc((size_t)AM3D_F * 40 * 2 * sizeof(float));
    float* y_hat = (float*)malloc((size_t)AM3D_F * 32 * 2 * sizeof(float));
    float* spec  = (float*)malloc((size_t)AM3D_F * 2 * sizeof(float));

    for (int ic = 0; ic < 40; ++ic) {
        fft3d_r2c_32_to_64(bufB + (size_t)ic * 32768, spec);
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
        ifft3d_c2r_64_to_32_crop_relu(spec, bufA + (size_t)oc * 32768, ctx->b5[oc]);
    }
    free(x_hat);
    free(y_hat);
    free(spec);

    /* conv6: 32 -> 16 */
    conv3d_same_k6_32(bufA, 32, ctx->w6_kd, ctx->b6, 16, bufB, col_buf, out_slice, 1);
    /* conv7: 16 -> 1 + sigmoid */
    conv3d_same_k6_32(bufB, 16, ctx->w7_kd, ctx->b7, 1, output_box, col_buf, out_slice, 2);

    free(bufA);
    free(bufB);
    free(col_buf);
    free(out_slice);
}

/* =========================================================================
 * IdentityModel CPU Forward (exact valid k=4 Conv3d + MaxPool3d(2) + LeakyReLU(0.2) + MLP)
 * ========================================================================= */
static void conv3d_valid_k4(
    const float* in, int c_in, int S,
    const float* w, const float* bias, int c_out,
    float* out, int apply_lrelu
) {
    int So = S - 3;
    int N = So * So * So;
    int K = c_in * 64;
    float* col = (float*)malloc((size_t)K * N * sizeof(float));

    int idx = 0;
    for (int d = 0; d < So; ++d) {
        for (int h = 0; h < So; ++h) {
            for (int x = 0; x < So; ++x) {
                for (int ic = 0; ic < c_in; ++ic) {
                    const float* base_c = in + (size_t)ic * S * S * S;
                    int k_idx = ic * 64;
                    for (int kd = 0; kd < 4; ++kd) {
                        const float* base_d = base_c + (size_t)(d + kd) * S * S;
                        for (int kh = 0; kh < 4; ++kh) {
                            const float* base_h = base_d + (size_t)(h + kh) * S + x;
                            col[(size_t)(k_idx + 0) * N + idx] = base_h[0];
                            col[(size_t)(k_idx + 1) * N + idx] = base_h[1];
                            col[(size_t)(k_idx + 2) * N + idx] = base_h[2];
                            col[(size_t)(k_idx + 3) * N + idx] = base_h[3];
                            k_idx += 4;
                        }
                    }
                }
                ++idx;
            }
        }
    }

    sgemm_dispatch(c_out, N, K, w, K, col, N, out, N, 0);
    free(col);

    for (int oc = 0; oc < c_out; ++oc) {
        float* row = out + (size_t)oc * N;
        float b = bias[oc];
        if (apply_lrelu) {
            for (int i = 0; i < N; ++i) {
                float v = row[i] + b;
                row[i] = (v >= 0.0f) ? v : (0.2f * v);
            }
        } else {
            for (int i = 0; i < N; ++i) row[i] += b;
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
    /* 32 -> 29 -> 26 -> pool 13 -> 10 -> 7 -> 4 */
    float* b1 = (float*)malloc((size_t)60  * 29 * 29 * 29 * sizeof(float));
    float* b2 = (float*)malloc((size_t)100 * 26 * 26 * 26 * sizeof(float));
    float* b3 = (float*)malloc((size_t)100 * 13 * 13 * 13 * sizeof(float));
    float* b4 = (float*)malloc((size_t)80  * 10 * 10 * 10 * sizeof(float));
    float* b5 = (float*)malloc((size_t)30  *  7 *  7 *  7 * sizeof(float));
    float* b6 = (float*)malloc((size_t)20  *  4 *  4 *  4 * sizeof(float));

    conv3d_valid_k4(input_box, 8, 32, w->conv1_w, w->conv1_b, 60, b1, 1);
    /* ConvID2 has max_pool3d BEFORE LeakyReLU! */
    conv3d_valid_k4(b1, 60, 29, w->conv2_w, w->conv2_b, 100, b2, 0);
    maxpool3d_2_lrelu(b2, 100, 26, b3);
    conv3d_valid_k4(b3, 100, 13, w->conv4_w, w->conv4_b, 80, b4, 1);
    conv3d_valid_k4(b4, 80, 10, w->conv5_w, w->conv5_b, 30, b5, 1);
    conv3d_valid_k4(b5, 30, 7, w->conv6_w, w->conv6_b, 20, b6, 1);

    float fp[1281];
    memcpy(fp, b6, 1280 * sizeof(float));
    fp[1280] = prob;

    float h1[250], h2[100];
    /* Identity head */
    linear_layer(fp, 1281, w->fc1_id_w, w->fc1_id_b, h1, 250, 1);
    linear_layer(h1, 250,  w->fc2_id_w, w->fc2_id_b, h2, 100, 1);
    linear_layer(h2, 100,  w->fc3_id_w, w->fc3_id_b, out_id6, 6, 0);
    softmax_inplace(out_id6, 6);

    /* Geometry head */
    linear_layer(fp, 1281, w->fc1_geo_w, w->fc1_geo_b, h1, 250, 1);
    linear_layer(h1, 250,  w->fc2_geo_w, w->fc2_geo_b, h2, 100, 1);
    linear_layer(h2, 100,  w->fc3_geo_w, w->fc3_geo_b, out_geo7, 7, 0);
    softmax_inplace(out_geo7, 7);

    free(b1); free(b2); free(b3); free(b4); free(b5); free(b6);
}
