#pragma STDC FP_CONTRACT OFF
#include "simd_kernels.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void stage1_layer1_range_avx512(
    const float *x_tile,
    const float *w1,
    const float *b1,
    float *h1_tile,
    int k_start,
    int k_end
) {
    const __m512 zero = _mm512_setzero_ps();
    int k = k_start;
    for (; k + 3 < k_end; k += 4) {
        const float *w0 = w1 + (size_t)(k + 0) * PSIPRED_S1_CONV_K;
        const float *w1p = w1 + (size_t)(k + 1) * PSIPRED_S1_CONV_K;
        const float *w2p = w1 + (size_t)(k + 2) * PSIPRED_S1_CONV_K;
        const float *w3p = w1 + (size_t)(k + 3) * PSIPRED_S1_CONV_K;

        const float *x0 = x_tile + (size_t)(((k + 0) * 41) / 45) * PSIPRED_TILE_B;
        const float *x1 = x_tile + (size_t)(((k + 1) * 41) / 45) * PSIPRED_TILE_B;
        const float *x2 = x_tile + (size_t)(((k + 2) * 41) / 45) * PSIPRED_TILE_B;
        const float *x3 = x_tile + (size_t)(((k + 3) * 41) / 45) * PSIPRED_TILE_B;

        __m512 a0 = _mm512_set1_ps(b1[k + 0]);
        __m512 a1 = _mm512_set1_ps(b1[k + 1]);
        __m512 a2 = _mm512_set1_ps(b1[k + 2]);
        __m512 a3 = _mm512_set1_ps(b1[k + 3]);

        for (int j = 0; j < PSIPRED_S1_CONV_K; ++j) {
            size_t jo = (size_t)j * PSIPRED_TILE_B;
            __m512 vx0 = _mm512_loadu_ps(x0 + jo);
            __m512 vx1 = _mm512_loadu_ps(x1 + jo);
            __m512 vx2 = _mm512_loadu_ps(x2 + jo);
            __m512 vx3 = _mm512_loadu_ps(x3 + jo);
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(vx0, _mm512_set1_ps(w0[j])));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(vx1, _mm512_set1_ps(w1p[j])));
            a2 = _mm512_add_ps(a2, _mm512_mul_ps(vx2, _mm512_set1_ps(w2p[j])));
            a3 = _mm512_add_ps(a3, _mm512_mul_ps(vx3, _mm512_set1_ps(w3p[j])));
        }

        _mm512_storeu_ps(h1_tile + (size_t)(k + 0) * PSIPRED_TILE_B, _mm512_max_ps(a0, zero));
        _mm512_storeu_ps(h1_tile + (size_t)(k + 1) * PSIPRED_TILE_B, _mm512_max_ps(a1, zero));
        _mm512_storeu_ps(h1_tile + (size_t)(k + 2) * PSIPRED_TILE_B, _mm512_max_ps(a2, zero));
        _mm512_storeu_ps(h1_tile + (size_t)(k + 3) * PSIPRED_TILE_B, _mm512_max_ps(a3, zero));
    }

    for (; k < k_end; ++k) {
        const float *wk = w1 + (size_t)k * PSIPRED_S1_CONV_K;
        const float *xk = x_tile + (size_t)((k * 41) / 45) * PSIPRED_TILE_B;
        __m512 a = _mm512_set1_ps(b1[k]);
        for (int j = 0; j < PSIPRED_S1_CONV_K; ++j) {
            size_t jo = (size_t)j * PSIPRED_TILE_B;
            a = _mm512_add_ps(a, _mm512_mul_ps(_mm512_loadu_ps(xk + jo), _mm512_set1_ps(wk[j])));
        }
        _mm512_storeu_ps(h1_tile + (size_t)k * PSIPRED_TILE_B, _mm512_max_ps(a, zero));
    }
}

void psipred_stage1_tile_avx512(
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
    const __m512 zero = _mm512_setzero_ps();

    stage1_layer1_range_avx512(x_tile, w1, b1, h1_tile, 0, PSIPRED_S1_SPLIT_K);
    memcpy(
        x_tile + (size_t)PSIPRED_S1_NUM_IN * PSIPRED_TILE_B,
        h1_tile,
        (size_t)(PSIPRED_S1_EXT_IN - PSIPRED_S1_NUM_IN) * PSIPRED_TILE_B * sizeof(float)
    );
    stage1_layer1_range_avx512(x_tile, w1, b1, h1_tile, PSIPRED_S1_SPLIT_K, PSIPRED_S1_NUM_CONV);

    for (int h = 0; h < PSIPRED_S1_NUM_HID; h += 4) {
        const float *w0 = w2 + (size_t)(h + 0) * PSIPRED_S1_NUM_CONV;
        const float *w1p = w2 + (size_t)(h + 1) * PSIPRED_S1_NUM_CONV;
        const float *w2p = w2 + (size_t)(h + 2) * PSIPRED_S1_NUM_CONV;
        const float *w3p = w2 + (size_t)(h + 3) * PSIPRED_S1_NUM_CONV;

        __m512 a0 = _mm512_set1_ps(b2[h + 0]);
        __m512 a1 = _mm512_set1_ps(b2[h + 1]);
        __m512 a2 = _mm512_set1_ps(b2[h + 2]);
        __m512 a3 = _mm512_set1_ps(b2[h + 3]);

        for (int k = 0; k < PSIPRED_S1_NUM_CONV; ++k) {
            __m512 x = _mm512_loadu_ps(h1_tile + (size_t)k * PSIPRED_TILE_B);
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(x, _mm512_set1_ps(w0[k])));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(x, _mm512_set1_ps(w1p[k])));
            a2 = _mm512_add_ps(a2, _mm512_mul_ps(x, _mm512_set1_ps(w2p[k])));
            a3 = _mm512_add_ps(a3, _mm512_mul_ps(x, _mm512_set1_ps(w3p[k])));
        }

        _mm512_storeu_ps(h2_tile + (size_t)(h + 0) * PSIPRED_TILE_B, _mm512_max_ps(a0, zero));
        _mm512_storeu_ps(h2_tile + (size_t)(h + 1) * PSIPRED_TILE_B, _mm512_max_ps(a1, zero));
        _mm512_storeu_ps(h2_tile + (size_t)(h + 2) * PSIPRED_TILE_B, _mm512_max_ps(a2, zero));
        _mm512_storeu_ps(h2_tile + (size_t)(h + 3) * PSIPRED_TILE_B, _mm512_max_ps(a3, zero));
    }

    for (int o = 0; o < PSIPRED_S1_NUM_OUT; ++o) {
        const float *wo = w3 + (size_t)o * PSIPRED_S1_NUM_HID;
        __m512 a = _mm512_set1_ps(b3[o]);
        for (int h = 0; h < PSIPRED_S1_NUM_HID; ++h) {
            __m512 x = _mm512_loadu_ps(h2_tile + (size_t)h * PSIPRED_TILE_B);
            a = _mm512_add_ps(a, _mm512_mul_ps(x, _mm512_set1_ps(wo[h])));
        }
        float tmp[PSIPRED_TILE_B];
        _mm512_storeu_ps(tmp, a);
        float *dst = out_tile + (size_t)o * PSIPRED_TILE_B;
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            dst[b] = sigmoid_f32(tmp[b]);
        }
    }
}

void psipred_stage2_tile_avx512(
    const float *x_tile,
    const float *w1,
    const float *b1,
    const float *w2,
    const float *b2,
    float *h_tile,
    float *out_tile
) {
    const __m512 zero = _mm512_setzero_ps();
    int h = 0;
    for (; h + 3 < PSIPRED_S2_NUM_HID; h += 4) {
        const float *w0 = w1 + (size_t)(h + 0) * PSIPRED_S2_NUM_IN;
        const float *w1p = w1 + (size_t)(h + 1) * PSIPRED_S2_NUM_IN;
        const float *w2p = w1 + (size_t)(h + 2) * PSIPRED_S2_NUM_IN;
        const float *w3p = w1 + (size_t)(h + 3) * PSIPRED_S2_NUM_IN;

        __m512 a0 = _mm512_set1_ps(b1[h + 0]);
        __m512 a1 = _mm512_set1_ps(b1[h + 1]);
        __m512 a2 = _mm512_set1_ps(b1[h + 2]);
        __m512 a3 = _mm512_set1_ps(b1[h + 3]);

        for (int j = 0; j < PSIPRED_S2_NUM_IN; ++j) {
            __m512 x = _mm512_loadu_ps(x_tile + (size_t)j * PSIPRED_TILE_B);
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(x, _mm512_set1_ps(w0[j])));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(x, _mm512_set1_ps(w1p[j])));
            a2 = _mm512_add_ps(a2, _mm512_mul_ps(x, _mm512_set1_ps(w2p[j])));
            a3 = _mm512_add_ps(a3, _mm512_mul_ps(x, _mm512_set1_ps(w3p[j])));
        }
        _mm512_storeu_ps(h_tile + (size_t)(h + 0) * PSIPRED_TILE_B, _mm512_max_ps(a0, zero));
        _mm512_storeu_ps(h_tile + (size_t)(h + 1) * PSIPRED_TILE_B, _mm512_max_ps(a1, zero));
        _mm512_storeu_ps(h_tile + (size_t)(h + 2) * PSIPRED_TILE_B, _mm512_max_ps(a2, zero));
        _mm512_storeu_ps(h_tile + (size_t)(h + 3) * PSIPRED_TILE_B, _mm512_max_ps(a3, zero));
    }
    for (; h < PSIPRED_S2_NUM_HID; ++h) {
        const float *wh = w1 + (size_t)h * PSIPRED_S2_NUM_IN;
        __m512 a = _mm512_set1_ps(b1[h]);
        for (int j = 0; j < PSIPRED_S2_NUM_IN; ++j) {
            __m512 x = _mm512_loadu_ps(x_tile + (size_t)j * PSIPRED_TILE_B);
            a = _mm512_add_ps(a, _mm512_mul_ps(x, _mm512_set1_ps(wh[j])));
        }
        _mm512_storeu_ps(h_tile + (size_t)h * PSIPRED_TILE_B, _mm512_max_ps(a, zero));
    }
    for (int o = 0; o < PSIPRED_S2_NUM_OUT; ++o) {
        const float *wo = w2 + (size_t)o * PSIPRED_S2_NUM_HID;
        __m512 a = _mm512_set1_ps(b2[o]);
        for (int hh = 0; hh < PSIPRED_S2_NUM_HID; ++hh) {
            __m512 x = _mm512_loadu_ps(h_tile + (size_t)hh * PSIPRED_TILE_B);
            a = _mm512_add_ps(a, _mm512_mul_ps(x, _mm512_set1_ps(wo[hh])));
        }
        float tmp[PSIPRED_TILE_B];
        _mm512_storeu_ps(tmp, a);
        float *dst = out_tile + (size_t)o * PSIPRED_TILE_B;
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            dst[b] = sigmoid_f32(tmp[b]);
        }
    }
}
