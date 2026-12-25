#pragma STDC FP_CONTRACT OFF
#include "simd_kernels.h"
#include <math.h>
#include <string.h>

static inline float relu_f32(float x) {
    return x < 0.0f ? 0.0f : x;
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void stage1_layer1_range_scalar(
    const float *x_tile,
    const float *w1,
    const float *b1,
    float *h1_tile,
    int k_start,
    int k_end
) {
    for (int k = k_start; k < k_end; ++k) {
        int off = (k * 41) / 45;
        const float *wk = w1 + (size_t)k * PSIPRED_S1_CONV_K;
        const float *xk = x_tile + (size_t)off * PSIPRED_TILE_B;
        float acc[PSIPRED_TILE_B];
        float bk = b1[k];
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            acc[b] = bk;
        }
        for (int j = 0; j < PSIPRED_S1_CONV_K; ++j) {
            float w = wk[j];
            const float *xj = xk + (size_t)j * PSIPRED_TILE_B;
            for (int b = 0; b < PSIPRED_TILE_B; ++b) {
                acc[b] = acc[b] + xj[b] * w;
            }
        }
        float *dst = h1_tile + (size_t)k * PSIPRED_TILE_B;
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            dst[b] = relu_f32(acc[b]);
        }
    }
}

void psipred_stage1_tile_scalar(
    float *x_tile,
    const float *w1,
    const float *b1,
    const float *w2,
    const float *b2,
    const float *w3,
    const float *b3,
    float *h1_tile,
    float *h2_tile,
    float *out_tile
) {
    stage1_layer1_range_scalar(x_tile, w1, b1, h1_tile, 0, PSIPRED_S1_SPLIT_K);
    memcpy(
        x_tile + (size_t)PSIPRED_S1_NUM_IN * PSIPRED_TILE_B,
        h1_tile,
        (size_t)(PSIPRED_S1_EXT_IN - PSIPRED_S1_NUM_IN) * PSIPRED_TILE_B * sizeof(float)
    );
    stage1_layer1_range_scalar(x_tile, w1, b1, h1_tile, PSIPRED_S1_SPLIT_K, PSIPRED_S1_NUM_CONV);

    for (int h = 0; h < PSIPRED_S1_NUM_HID; ++h) {
        const float *wh = w2 + (size_t)h * PSIPRED_S1_NUM_CONV;
        float acc[PSIPRED_TILE_B];
        float bh = b2[h];
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            acc[b] = bh;
        }
        for (int k = 0; k < PSIPRED_S1_NUM_CONV; ++k) {
            float w = wh[k];
            const float *hk = h1_tile + (size_t)k * PSIPRED_TILE_B;
            for (int b = 0; b < PSIPRED_TILE_B; ++b) {
                acc[b] = acc[b] + hk[b] * w;
            }
        }
        float *dst = h2_tile + (size_t)h * PSIPRED_TILE_B;
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            dst[b] = relu_f32(acc[b]);
        }
    }

    for (int o = 0; o < PSIPRED_S1_NUM_OUT; ++o) {
        const float *wo = w3 + (size_t)o * PSIPRED_S1_NUM_HID;
        float acc[PSIPRED_TILE_B];
        float bo = b3[o];
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            acc[b] = bo;
        }
        for (int h = 0; h < PSIPRED_S1_NUM_HID; ++h) {
            float w = wo[h];
            const float *hh = h2_tile + (size_t)h * PSIPRED_TILE_B;
            for (int b = 0; b < PSIPRED_TILE_B; ++b) {
                acc[b] = acc[b] + hh[b] * w;
            }
        }
        float *dst = out_tile + (size_t)o * PSIPRED_TILE_B;
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            dst[b] = sigmoid_f32(acc[b]);
        }
    }
}

void psipred_stage1_batch_scalar(
    int n_tiles,
    float *x_tiles,
    const float *w1,
    const float *b1,
    const float *w2,
    const float *b2,
    const float *w3,
    const float *b3,
    float *h1_tiles,
    float *h2_tile,
    float *out_tiles
) {
    const size_t x_stride = (size_t)PSIPRED_S1_EXT_IN * PSIPRED_TILE_B;
    const size_t h1_stride = (size_t)PSIPRED_S1_NUM_CONV * PSIPRED_TILE_B;
    const size_t out_stride = (size_t)PSIPRED_S1_NUM_OUT * PSIPRED_TILE_B;
    for (int t = 0; t < n_tiles; ++t) {
        psipred_stage1_tile_scalar(
            x_tiles + (size_t)t * x_stride,
            w1, b1, w2, b2, w3, b3,
            h1_tiles + (size_t)t * h1_stride,
            h2_tile,
            out_tiles + (size_t)t * out_stride
        );
    }
}

void psipred_stage2_tile_scalar(
    const float *x_tile,
    const float *w1,
    const float *b1,
    const float *w2,
    const float *b2,
    float *h_tile,
    float *out_tile
) {
    for (int h = 0; h < PSIPRED_S2_NUM_HID; ++h) {
        const float *wh = w1 + (size_t)h * PSIPRED_S2_NUM_IN;
        float acc[PSIPRED_TILE_B];
        float bh = b1[h];
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            acc[b] = bh;
        }
        for (int j = 0; j < PSIPRED_S2_NUM_IN; ++j) {
            float w = wh[j];
            const float *xj = x_tile + (size_t)j * PSIPRED_TILE_B;
            for (int b = 0; b < PSIPRED_TILE_B; ++b) {
                acc[b] = acc[b] + xj[b] * w;
            }
        }
        float *dst = h_tile + (size_t)h * PSIPRED_TILE_B;
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            dst[b] = relu_f32(acc[b]);
        }
    }

    for (int o = 0; o < PSIPRED_S2_NUM_OUT; ++o) {
        const float *wo = w2 + (size_t)o * PSIPRED_S2_NUM_HID;
        float acc[PSIPRED_TILE_B];
        float bo = b2[o];
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            acc[b] = bo;
        }
        for (int h = 0; h < PSIPRED_S2_NUM_HID; ++h) {
            float w = wo[h];
            const float *hh = h_tile + (size_t)h * PSIPRED_TILE_B;
            for (int b = 0; b < PSIPRED_TILE_B; ++b) {
                acc[b] = acc[b] + hh[b] * w;
            }
        }
        float *dst = out_tile + (size_t)o * PSIPRED_TILE_B;
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            dst[b] = sigmoid_f32(acc[b]);
        }
    }
}
