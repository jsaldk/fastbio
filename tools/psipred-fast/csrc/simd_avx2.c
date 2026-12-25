#pragma STDC FP_CONTRACT OFF
#include "simd_kernels.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void stage1_layer1_range_avx2(
    const float *x_tile,
    const float *w1,
    const float *b1,
    float *h1_tile,
    int k_start,
    int k_end
) {
    const __m256 zero = _mm256_setzero_ps();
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

        __m256 a0l = _mm256_set1_ps(b1[k + 0]);
        __m256 a0h = a0l;
        __m256 a1l = _mm256_set1_ps(b1[k + 1]);
        __m256 a1h = a1l;
        __m256 a2l = _mm256_set1_ps(b1[k + 2]);
        __m256 a2h = a2l;
        __m256 a3l = _mm256_set1_ps(b1[k + 3]);
        __m256 a3h = a3l;

        for (int j = 0; j < PSIPRED_S1_CONV_K; ++j) {
            size_t jo = (size_t)j * PSIPRED_TILE_B;
            __m256 vw0 = _mm256_set1_ps(w0[j]);
            __m256 vw1 = _mm256_set1_ps(w1p[j]);
            __m256 vw2 = _mm256_set1_ps(w2p[j]);
            __m256 vw3 = _mm256_set1_ps(w3p[j]);

            __m256 vx0l = _mm256_loadu_ps(x0 + jo);
            __m256 vx0h = _mm256_loadu_ps(x0 + jo + 8);
            a0l = _mm256_add_ps(a0l, _mm256_mul_ps(vx0l, vw0));
            a0h = _mm256_add_ps(a0h, _mm256_mul_ps(vx0h, vw0));

            __m256 vx1l = _mm256_loadu_ps(x1 + jo);
            __m256 vx1h = _mm256_loadu_ps(x1 + jo + 8);
            a1l = _mm256_add_ps(a1l, _mm256_mul_ps(vx1l, vw1));
            a1h = _mm256_add_ps(a1h, _mm256_mul_ps(vx1h, vw1));

            __m256 vx2l = _mm256_loadu_ps(x2 + jo);
            __m256 vx2h = _mm256_loadu_ps(x2 + jo + 8);
            a2l = _mm256_add_ps(a2l, _mm256_mul_ps(vx2l, vw2));
            a2h = _mm256_add_ps(a2h, _mm256_mul_ps(vx2h, vw2));

            __m256 vx3l = _mm256_loadu_ps(x3 + jo);
            __m256 vx3h = _mm256_loadu_ps(x3 + jo + 8);
            a3l = _mm256_add_ps(a3l, _mm256_mul_ps(vx3l, vw3));
            a3h = _mm256_add_ps(a3h, _mm256_mul_ps(vx3h, vw3));
        }

        float *d0 = h1_tile + (size_t)(k + 0) * PSIPRED_TILE_B;
        float *d1 = h1_tile + (size_t)(k + 1) * PSIPRED_TILE_B;
        float *d2 = h1_tile + (size_t)(k + 2) * PSIPRED_TILE_B;
        float *d3 = h1_tile + (size_t)(k + 3) * PSIPRED_TILE_B;
        _mm256_storeu_ps(d0, _mm256_max_ps(a0l, zero));
        _mm256_storeu_ps(d0 + 8, _mm256_max_ps(a0h, zero));
        _mm256_storeu_ps(d1, _mm256_max_ps(a1l, zero));
        _mm256_storeu_ps(d1 + 8, _mm256_max_ps(a1h, zero));
        _mm256_storeu_ps(d2, _mm256_max_ps(a2l, zero));
        _mm256_storeu_ps(d2 + 8, _mm256_max_ps(a2h, zero));
        _mm256_storeu_ps(d3, _mm256_max_ps(a3l, zero));
        _mm256_storeu_ps(d3 + 8, _mm256_max_ps(a3h, zero));
    }

    for (; k < k_end; ++k) {
        const float *wk = w1 + (size_t)k * PSIPRED_S1_CONV_K;
        const float *xk = x_tile + (size_t)((k * 41) / 45) * PSIPRED_TILE_B;
        __m256 al = _mm256_set1_ps(b1[k]);
        __m256 ah = al;
        for (int j = 0; j < PSIPRED_S1_CONV_K; ++j) {
            size_t jo = (size_t)j * PSIPRED_TILE_B;
            __m256 vw = _mm256_set1_ps(wk[j]);
            al = _mm256_add_ps(al, _mm256_mul_ps(_mm256_loadu_ps(xk + jo), vw));
            ah = _mm256_add_ps(ah, _mm256_mul_ps(_mm256_loadu_ps(xk + jo + 8), vw));
        }
        float *dst = h1_tile + (size_t)k * PSIPRED_TILE_B;
        _mm256_storeu_ps(dst, _mm256_max_ps(al, zero));
        _mm256_storeu_ps(dst + 8, _mm256_max_ps(ah, zero));
    }
}

void psipred_stage1_tile_avx2(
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
    const __m256 zero = _mm256_setzero_ps();

    stage1_layer1_range_avx2(x_tile, w1, b1, h1_tile, 0, PSIPRED_S1_SPLIT_K);
    memcpy(
        x_tile + (size_t)PSIPRED_S1_NUM_IN * PSIPRED_TILE_B,
        h1_tile,
        (size_t)(PSIPRED_S1_EXT_IN - PSIPRED_S1_NUM_IN) * PSIPRED_TILE_B * sizeof(float)
    );
    stage1_layer1_range_avx2(x_tile, w1, b1, h1_tile, PSIPRED_S1_SPLIT_K, PSIPRED_S1_NUM_CONV);

    for (int h = 0; h < PSIPRED_S1_NUM_HID; h += 4) {
        const float *w0 = w2 + (size_t)(h + 0) * PSIPRED_S1_NUM_CONV;
        const float *w1p = w2 + (size_t)(h + 1) * PSIPRED_S1_NUM_CONV;
        const float *w2p = w2 + (size_t)(h + 2) * PSIPRED_S1_NUM_CONV;
        const float *w3p = w2 + (size_t)(h + 3) * PSIPRED_S1_NUM_CONV;

        __m256 a0l = _mm256_set1_ps(b2[h + 0]), a0h = a0l;
        __m256 a1l = _mm256_set1_ps(b2[h + 1]), a1h = a1l;
        __m256 a2l = _mm256_set1_ps(b2[h + 2]), a2h = a2l;
        __m256 a3l = _mm256_set1_ps(b2[h + 3]), a3h = a3l;

        for (int k = 0; k < PSIPRED_S1_NUM_CONV; ++k) {
            const float *hk = h1_tile + (size_t)k * PSIPRED_TILE_B;
            __m256 xl = _mm256_loadu_ps(hk);
            __m256 xh = _mm256_loadu_ps(hk + 8);
            __m256 vw0 = _mm256_set1_ps(w0[k]);
            __m256 vw1 = _mm256_set1_ps(w1p[k]);
            __m256 vw2 = _mm256_set1_ps(w2p[k]);
            __m256 vw3 = _mm256_set1_ps(w3p[k]);
            a0l = _mm256_add_ps(a0l, _mm256_mul_ps(xl, vw0));
            a0h = _mm256_add_ps(a0h, _mm256_mul_ps(xh, vw0));
            a1l = _mm256_add_ps(a1l, _mm256_mul_ps(xl, vw1));
            a1h = _mm256_add_ps(a1h, _mm256_mul_ps(xh, vw1));
            a2l = _mm256_add_ps(a2l, _mm256_mul_ps(xl, vw2));
            a2h = _mm256_add_ps(a2h, _mm256_mul_ps(xh, vw2));
            a3l = _mm256_add_ps(a3l, _mm256_mul_ps(xl, vw3));
            a3h = _mm256_add_ps(a3h, _mm256_mul_ps(xh, vw3));
        }

        _mm256_storeu_ps(h2_tile + (size_t)(h + 0) * PSIPRED_TILE_B, _mm256_max_ps(a0l, zero));
        _mm256_storeu_ps(h2_tile + (size_t)(h + 0) * PSIPRED_TILE_B + 8, _mm256_max_ps(a0h, zero));
        _mm256_storeu_ps(h2_tile + (size_t)(h + 1) * PSIPRED_TILE_B, _mm256_max_ps(a1l, zero));
        _mm256_storeu_ps(h2_tile + (size_t)(h + 1) * PSIPRED_TILE_B + 8, _mm256_max_ps(a1h, zero));
        _mm256_storeu_ps(h2_tile + (size_t)(h + 2) * PSIPRED_TILE_B, _mm256_max_ps(a2l, zero));
        _mm256_storeu_ps(h2_tile + (size_t)(h + 2) * PSIPRED_TILE_B + 8, _mm256_max_ps(a2h, zero));
        _mm256_storeu_ps(h2_tile + (size_t)(h + 3) * PSIPRED_TILE_B, _mm256_max_ps(a3l, zero));
        _mm256_storeu_ps(h2_tile + (size_t)(h + 3) * PSIPRED_TILE_B + 8, _mm256_max_ps(a3h, zero));
    }

    for (int o = 0; o < PSIPRED_S1_NUM_OUT; ++o) {
        const float *wo = w3 + (size_t)o * PSIPRED_S1_NUM_HID;
        __m256 al = _mm256_set1_ps(b3[o]);
        __m256 ah = al;
        for (int h = 0; h < PSIPRED_S1_NUM_HID; ++h) {
            const float *hh = h2_tile + (size_t)h * PSIPRED_TILE_B;
            __m256 vw = _mm256_set1_ps(wo[h]);
            al = _mm256_add_ps(al, _mm256_mul_ps(_mm256_loadu_ps(hh), vw));
            ah = _mm256_add_ps(ah, _mm256_mul_ps(_mm256_loadu_ps(hh + 8), vw));
        }
        float tmp[PSIPRED_TILE_B];
        _mm256_storeu_ps(tmp, al);
        _mm256_storeu_ps(tmp + 8, ah);
        float *dst = out_tile + (size_t)o * PSIPRED_TILE_B;
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            dst[b] = sigmoid_f32(tmp[b]);
        }
    }
}

static void stage1_l1_2t_2k_avx2(
    const float *xa,
    const float *xb,
    const float *w1,
    const float *b1,
    float *ha,
    float *hb,
    int k_start,
    int k_end
) {
    const __m256 zero = _mm256_setzero_ps();
    int k = k_start;
    for (; k + 1 < k_end; k += 2) {
        const float *w0 = w1 + (size_t)(k + 0) * PSIPRED_S1_CONV_K;
        const float *w1p = w1 + (size_t)(k + 1) * PSIPRED_S1_CONV_K;
        size_t o0 = (size_t)((k * 41) / 45) * PSIPRED_TILE_B;
        size_t o1 = (size_t)(((k + 1) * 41) / 45) * PSIPRED_TILE_B;
        const float *xa0 = xa + o0, *xa1 = xa + o1;
        const float *xb0 = xb + o0, *xb1 = xb + o1;
        __m256 a0l = _mm256_set1_ps(b1[k]), a0h = a0l;
        __m256 a1l = _mm256_set1_ps(b1[k + 1]), a1h = a1l;
        __m256 c0l = a0l, c0h = a0l, c1l = a1l, c1h = a1l;
        for (int j = 0; j < PSIPRED_S1_CONV_K; ++j) {
            size_t jo = (size_t)j * PSIPRED_TILE_B;
            __m256 vw0 = _mm256_set1_ps(w0[j]);
            __m256 vw1 = _mm256_set1_ps(w1p[j]);
            a0l = _mm256_add_ps(a0l, _mm256_mul_ps(_mm256_loadu_ps(xa0 + jo), vw0));
            a0h = _mm256_add_ps(a0h, _mm256_mul_ps(_mm256_loadu_ps(xa0 + jo + 8), vw0));
            c0l = _mm256_add_ps(c0l, _mm256_mul_ps(_mm256_loadu_ps(xb0 + jo), vw0));
            c0h = _mm256_add_ps(c0h, _mm256_mul_ps(_mm256_loadu_ps(xb0 + jo + 8), vw0));
            a1l = _mm256_add_ps(a1l, _mm256_mul_ps(_mm256_loadu_ps(xa1 + jo), vw1));
            a1h = _mm256_add_ps(a1h, _mm256_mul_ps(_mm256_loadu_ps(xa1 + jo + 8), vw1));
            c1l = _mm256_add_ps(c1l, _mm256_mul_ps(_mm256_loadu_ps(xb1 + jo), vw1));
            c1h = _mm256_add_ps(c1h, _mm256_mul_ps(_mm256_loadu_ps(xb1 + jo + 8), vw1));
        }
        _mm256_storeu_ps(ha + (size_t)k * PSIPRED_TILE_B, _mm256_max_ps(a0l, zero));
        _mm256_storeu_ps(ha + (size_t)k * PSIPRED_TILE_B + 8, _mm256_max_ps(a0h, zero));
        _mm256_storeu_ps(ha + (size_t)(k + 1) * PSIPRED_TILE_B, _mm256_max_ps(a1l, zero));
        _mm256_storeu_ps(ha + (size_t)(k + 1) * PSIPRED_TILE_B + 8, _mm256_max_ps(a1h, zero));
        _mm256_storeu_ps(hb + (size_t)k * PSIPRED_TILE_B, _mm256_max_ps(c0l, zero));
        _mm256_storeu_ps(hb + (size_t)k * PSIPRED_TILE_B + 8, _mm256_max_ps(c0h, zero));
        _mm256_storeu_ps(hb + (size_t)(k + 1) * PSIPRED_TILE_B, _mm256_max_ps(c1l, zero));
        _mm256_storeu_ps(hb + (size_t)(k + 1) * PSIPRED_TILE_B + 8, _mm256_max_ps(c1h, zero));
    }
    for (; k < k_end; ++k) {
        const float *wk = w1 + (size_t)k * PSIPRED_S1_CONV_K;
        size_t o0 = (size_t)((k * 41) / 45) * PSIPRED_TILE_B;
        const float *xa0 = xa + o0, *xb0 = xb + o0;
        __m256 al = _mm256_set1_ps(b1[k]), ah = al;
        __m256 cl = al, ch = al;
        for (int j = 0; j < PSIPRED_S1_CONV_K; ++j) {
            size_t jo = (size_t)j * PSIPRED_TILE_B;
            __m256 vw = _mm256_set1_ps(wk[j]);
            al = _mm256_add_ps(al, _mm256_mul_ps(_mm256_loadu_ps(xa0 + jo), vw));
            ah = _mm256_add_ps(ah, _mm256_mul_ps(_mm256_loadu_ps(xa0 + jo + 8), vw));
            cl = _mm256_add_ps(cl, _mm256_mul_ps(_mm256_loadu_ps(xb0 + jo), vw));
            ch = _mm256_add_ps(ch, _mm256_mul_ps(_mm256_loadu_ps(xb0 + jo + 8), vw));
        }
        _mm256_storeu_ps(ha + (size_t)k * PSIPRED_TILE_B, _mm256_max_ps(al, zero));
        _mm256_storeu_ps(ha + (size_t)k * PSIPRED_TILE_B + 8, _mm256_max_ps(ah, zero));
        _mm256_storeu_ps(hb + (size_t)k * PSIPRED_TILE_B, _mm256_max_ps(cl, zero));
        _mm256_storeu_ps(hb + (size_t)k * PSIPRED_TILE_B + 8, _mm256_max_ps(ch, zero));
    }
}

void psipred_stage1_batch_avx2(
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
    if (n_tiles <= 0) {
        return;
    }
    const __m256 zero = _mm256_setzero_ps();
    const size_t x_stride = (size_t)PSIPRED_S1_EXT_IN * PSIPRED_TILE_B;
    const size_t h1_stride = (size_t)PSIPRED_S1_NUM_CONV * PSIPRED_TILE_B;
    const size_t out_stride = (size_t)PSIPRED_S1_NUM_OUT * PSIPRED_TILE_B;
    const size_t fb_bytes = (size_t)(PSIPRED_S1_EXT_IN - PSIPRED_S1_NUM_IN) * PSIPRED_TILE_B * sizeof(float);

    int t = 0;
    for (; t + 1 < n_tiles; t += 2) {
        float *xa = x_tiles + (size_t)t * x_stride;
        float *xb = x_tiles + (size_t)(t + 1) * x_stride;
        float *ha = h1_tiles + (size_t)t * h1_stride;
        float *hb = h1_tiles + (size_t)(t + 1) * h1_stride;

        stage1_l1_2t_2k_avx2(xa, xb, w1, b1, ha, hb, 0, PSIPRED_S1_SPLIT_K);
        memcpy(xa + (size_t)PSIPRED_S1_NUM_IN * PSIPRED_TILE_B, ha, fb_bytes);
        memcpy(xb + (size_t)PSIPRED_S1_NUM_IN * PSIPRED_TILE_B, hb, fb_bytes);
        stage1_l1_2t_2k_avx2(xa, xb, w1, b1, ha, hb, PSIPRED_S1_SPLIT_K, PSIPRED_S1_NUM_CONV);

        for (int pair = 0; pair < 2; ++pair) {
            const float *h1 = pair == 0 ? ha : hb;
            float *out = out_tiles + (size_t)(t + pair) * out_stride;

            for (int h = 0; h < PSIPRED_S1_NUM_HID; h += 4) {
                const float *w0 = w2 + (size_t)(h + 0) * PSIPRED_S1_NUM_CONV;
                const float *w1p = w2 + (size_t)(h + 1) * PSIPRED_S1_NUM_CONV;
                const float *w2p = w2 + (size_t)(h + 2) * PSIPRED_S1_NUM_CONV;
                const float *w3p = w2 + (size_t)(h + 3) * PSIPRED_S1_NUM_CONV;

                __m256 a0l = _mm256_set1_ps(b2[h + 0]), a0h = a0l;
                __m256 a1l = _mm256_set1_ps(b2[h + 1]), a1h = a1l;
                __m256 a2l = _mm256_set1_ps(b2[h + 2]), a2h = a2l;
                __m256 a3l = _mm256_set1_ps(b2[h + 3]), a3h = a3l;

                for (int k = 0; k < PSIPRED_S1_NUM_CONV; ++k) {
                    const float *hk = h1 + (size_t)k * PSIPRED_TILE_B;
                    __m256 xl = _mm256_loadu_ps(hk);
                    __m256 xh = _mm256_loadu_ps(hk + 8);
                    __m256 vw0 = _mm256_set1_ps(w0[k]);
                    __m256 vw1 = _mm256_set1_ps(w1p[k]);
                    __m256 vw2 = _mm256_set1_ps(w2p[k]);
                    __m256 vw3 = _mm256_set1_ps(w3p[k]);
                    a0l = _mm256_add_ps(a0l, _mm256_mul_ps(xl, vw0));
                    a0h = _mm256_add_ps(a0h, _mm256_mul_ps(xh, vw0));
                    a1l = _mm256_add_ps(a1l, _mm256_mul_ps(xl, vw1));
                    a1h = _mm256_add_ps(a1h, _mm256_mul_ps(xh, vw1));
                    a2l = _mm256_add_ps(a2l, _mm256_mul_ps(xl, vw2));
                    a2h = _mm256_add_ps(a2h, _mm256_mul_ps(xh, vw2));
                    a3l = _mm256_add_ps(a3l, _mm256_mul_ps(xl, vw3));
                    a3h = _mm256_add_ps(a3h, _mm256_mul_ps(xh, vw3));
                }

                _mm256_storeu_ps(h2_tile + (size_t)(h + 0) * PSIPRED_TILE_B, _mm256_max_ps(a0l, zero));
                _mm256_storeu_ps(h2_tile + (size_t)(h + 0) * PSIPRED_TILE_B + 8, _mm256_max_ps(a0h, zero));
                _mm256_storeu_ps(h2_tile + (size_t)(h + 1) * PSIPRED_TILE_B, _mm256_max_ps(a1l, zero));
                _mm256_storeu_ps(h2_tile + (size_t)(h + 1) * PSIPRED_TILE_B + 8, _mm256_max_ps(a1h, zero));
                _mm256_storeu_ps(h2_tile + (size_t)(h + 2) * PSIPRED_TILE_B, _mm256_max_ps(a2l, zero));
                _mm256_storeu_ps(h2_tile + (size_t)(h + 2) * PSIPRED_TILE_B + 8, _mm256_max_ps(a2h, zero));
                _mm256_storeu_ps(h2_tile + (size_t)(h + 3) * PSIPRED_TILE_B, _mm256_max_ps(a3l, zero));
                _mm256_storeu_ps(h2_tile + (size_t)(h + 3) * PSIPRED_TILE_B + 8, _mm256_max_ps(a3h, zero));
            }

            for (int o = 0; o < PSIPRED_S1_NUM_OUT; ++o) {
                const float *wo = w3 + (size_t)o * PSIPRED_S1_NUM_HID;
                __m256 al = _mm256_set1_ps(b3[o]);
                __m256 ah = al;
                for (int h = 0; h < PSIPRED_S1_NUM_HID; ++h) {
                    const float *hh = h2_tile + (size_t)h * PSIPRED_TILE_B;
                    __m256 vw = _mm256_set1_ps(wo[h]);
                    al = _mm256_add_ps(al, _mm256_mul_ps(_mm256_loadu_ps(hh), vw));
                    ah = _mm256_add_ps(ah, _mm256_mul_ps(_mm256_loadu_ps(hh + 8), vw));
                }
                float tmp[PSIPRED_TILE_B];
                _mm256_storeu_ps(tmp, al);
                _mm256_storeu_ps(tmp + 8, ah);
                float *dst = out + (size_t)o * PSIPRED_TILE_B;
                for (int b = 0; b < PSIPRED_TILE_B; ++b) {
                    dst[b] = sigmoid_f32(tmp[b]);
                }
            }
        }
    }

    for (; t < n_tiles; ++t) {
        psipred_stage1_tile_avx2(
            x_tiles + (size_t)t * x_stride,
            w1, b1, w2, b2, w3, b3,
            h1_tiles + (size_t)t * h1_stride,
            h2_tile,
            out_tiles + (size_t)t * out_stride
        );
    }
}

void psipred_stage2_tile_avx2(
    const float *x_tile,
    const float *w1,
    const float *b1,
    const float *w2,
    const float *b2,
    float *h_tile,
    float *out_tile
) {
    const __m256 zero = _mm256_setzero_ps();
    int h = 0;
    for (; h + 3 < PSIPRED_S2_NUM_HID; h += 4) {
        const float *w0 = w1 + (size_t)(h + 0) * PSIPRED_S2_NUM_IN;
        const float *w1p = w1 + (size_t)(h + 1) * PSIPRED_S2_NUM_IN;
        const float *w2p = w1 + (size_t)(h + 2) * PSIPRED_S2_NUM_IN;
        const float *w3p = w1 + (size_t)(h + 3) * PSIPRED_S2_NUM_IN;
        __m256 a0l = _mm256_set1_ps(b1[h + 0]), a0h = a0l;
        __m256 a1l = _mm256_set1_ps(b1[h + 1]), a1h = a1l;
        __m256 a2l = _mm256_set1_ps(b1[h + 2]), a2h = a2l;
        __m256 a3l = _mm256_set1_ps(b1[h + 3]), a3h = a3l;
        for (int j = 0; j < PSIPRED_S2_NUM_IN; ++j) {
            const float *xj = x_tile + (size_t)j * PSIPRED_TILE_B;
            __m256 xl = _mm256_loadu_ps(xj);
            __m256 xh = _mm256_loadu_ps(xj + 8);
            a0l = _mm256_add_ps(a0l, _mm256_mul_ps(xl, _mm256_set1_ps(w0[j])));
            a0h = _mm256_add_ps(a0h, _mm256_mul_ps(xh, _mm256_set1_ps(w0[j])));
            a1l = _mm256_add_ps(a1l, _mm256_mul_ps(xl, _mm256_set1_ps(w1p[j])));
            a1h = _mm256_add_ps(a1h, _mm256_mul_ps(xh, _mm256_set1_ps(w1p[j])));
            a2l = _mm256_add_ps(a2l, _mm256_mul_ps(xl, _mm256_set1_ps(w2p[j])));
            a2h = _mm256_add_ps(a2h, _mm256_mul_ps(xh, _mm256_set1_ps(w2p[j])));
            a3l = _mm256_add_ps(a3l, _mm256_mul_ps(xl, _mm256_set1_ps(w3p[j])));
            a3h = _mm256_add_ps(a3h, _mm256_mul_ps(xh, _mm256_set1_ps(w3p[j])));
        }
        _mm256_storeu_ps(h_tile + (size_t)(h + 0) * PSIPRED_TILE_B, _mm256_max_ps(a0l, zero));
        _mm256_storeu_ps(h_tile + (size_t)(h + 0) * PSIPRED_TILE_B + 8, _mm256_max_ps(a0h, zero));
        _mm256_storeu_ps(h_tile + (size_t)(h + 1) * PSIPRED_TILE_B, _mm256_max_ps(a1l, zero));
        _mm256_storeu_ps(h_tile + (size_t)(h + 1) * PSIPRED_TILE_B + 8, _mm256_max_ps(a1h, zero));
        _mm256_storeu_ps(h_tile + (size_t)(h + 2) * PSIPRED_TILE_B, _mm256_max_ps(a2l, zero));
        _mm256_storeu_ps(h_tile + (size_t)(h + 2) * PSIPRED_TILE_B + 8, _mm256_max_ps(a2h, zero));
        _mm256_storeu_ps(h_tile + (size_t)(h + 3) * PSIPRED_TILE_B, _mm256_max_ps(a3l, zero));
        _mm256_storeu_ps(h_tile + (size_t)(h + 3) * PSIPRED_TILE_B + 8, _mm256_max_ps(a3h, zero));
    }
    for (; h < PSIPRED_S2_NUM_HID; ++h) {
        const float *wh = w1 + (size_t)h * PSIPRED_S2_NUM_IN;
        __m256 al = _mm256_set1_ps(b1[h]), ah = al;
        for (int j = 0; j < PSIPRED_S2_NUM_IN; ++j) {
            const float *xj = x_tile + (size_t)j * PSIPRED_TILE_B;
            __m256 vw = _mm256_set1_ps(wh[j]);
            al = _mm256_add_ps(al, _mm256_mul_ps(_mm256_loadu_ps(xj), vw));
            ah = _mm256_add_ps(ah, _mm256_mul_ps(_mm256_loadu_ps(xj + 8), vw));
        }
        _mm256_storeu_ps(h_tile + (size_t)h * PSIPRED_TILE_B, _mm256_max_ps(al, zero));
        _mm256_storeu_ps(h_tile + (size_t)h * PSIPRED_TILE_B + 8, _mm256_max_ps(ah, zero));
    }
    for (int o = 0; o < PSIPRED_S2_NUM_OUT; ++o) {
        const float *wo = w2 + (size_t)o * PSIPRED_S2_NUM_HID;
        __m256 al = _mm256_set1_ps(b2[o]), ah = al;
        for (int hh = 0; hh < PSIPRED_S2_NUM_HID; ++hh) {
            const float *hp = h_tile + (size_t)hh * PSIPRED_TILE_B;
            __m256 vw = _mm256_set1_ps(wo[hh]);
            al = _mm256_add_ps(al, _mm256_mul_ps(_mm256_loadu_ps(hp), vw));
            ah = _mm256_add_ps(ah, _mm256_mul_ps(_mm256_loadu_ps(hp + 8), vw));
        }
        float tmp[PSIPRED_TILE_B];
        _mm256_storeu_ps(tmp, al);
        _mm256_storeu_ps(tmp + 8, ah);
        float *dst = out_tile + (size_t)o * PSIPRED_TILE_B;
        for (int b = 0; b < PSIPRED_TILE_B; ++b) {
            dst[b] = sigmoid_f32(tmp[b]);
        }
    }
}
