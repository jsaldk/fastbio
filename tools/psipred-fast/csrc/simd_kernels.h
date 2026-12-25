#ifndef PSIPRED_SIMD_KERNELS_H
#define PSIPRED_SIMD_KERNELS_H

#include <stdint.h>

#define PSIPRED_TILE_B      16
#define PSIPRED_S1_NUM_IN   1435
#define PSIPRED_S1_EXT_IN   1475
#define PSIPRED_S1_CONV_K   369
#define PSIPRED_S1_NUM_CONV 1215
#define PSIPRED_S1_SPLIT_K  1172
#define PSIPRED_S1_NUM_HID  40
#define PSIPRED_S1_NUM_OUT  3

#define PSIPRED_S2_NUM_IN   64
#define PSIPRED_S2_NUM_HID  25
#define PSIPRED_S2_NUM_OUT  3

#define PSIPRED_SIMD_SCALAR 0
#define PSIPRED_SIMD_AVX2   1
#define PSIPRED_SIMD_AVX512 2

#define PSIPRED_MAX_BATCH_TILES 2

int psipred_simd_detect(void);

void psipred_stage1_tile(
    int simd_mode,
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
);

void psipred_stage1_batch(
    int simd_mode,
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
);

void psipred_stage2_tile(
    int simd_mode,
    const float *x_tile,
    const float *w1,
    const float *b1,
    const float *w2,
    const float *b2,
    float *h_tile,
    float *out_tile
);

/* Backend implementations */
void psipred_stage1_tile_scalar(
    float *x_tile, const float *w1, const float *b1,
    const float *w2, const float *b2, const float *w3, const float *b3,
    float *h1_tile, float *h2_tile, float *out_tile);

void psipred_stage2_tile_scalar(
    const float *x_tile, const float *w1, const float *b1,
    const float *w2, const float *b2, float *h_tile, float *out_tile);

void psipred_stage1_batch_scalar(
    int n_tiles, float *x_tiles, const float *w1, const float *b1,
    const float *w2, const float *b2, const float *w3, const float *b3,
    float *h1_tiles, float *h2_tile, float *out_tiles);

#if defined(__x86_64__)
void psipred_stage1_tile_avx2(
    float *x_tile, const float *w1, const float *b1,
    const float *w2, const float *b2, const float *w3, const float *b3,
    float *h1_tile, float *h2_tile, float *out_tile);

void psipred_stage1_batch_avx2(
    int n_tiles, float *x_tiles, const float *w1, const float *b1,
    const float *w2, const float *b2, const float *w3, const float *b3,
    float *h1_tiles, float *h2_tile, float *out_tiles);

void psipred_stage2_tile_avx2(
    const float *x_tile, const float *w1, const float *b1,
    const float *w2, const float *b2, float *h_tile, float *out_tile);

void psipred_stage1_tile_avx512(
    float *x_tile, const float *w1, const float *b1,
    const float *w2, const float *b2, const float *w3, const float *b3,
    float *h1_tile, float *h2_tile, float *out_tile);

void psipred_stage1_batch_avx512(
    int n_tiles, float *x_tiles, const float *w1, const float *b1,
    const float *w2, const float *b2, const float *w3, const float *b3,
    float *h1_tiles, float *h2_tile, float *out_tiles);

void psipred_stage2_tile_avx512(
    const float *x_tile, const float *w1, const float *b1,
    const float *w2, const float *b2, float *h_tile, float *out_tile);
#endif

#endif /* PSIPRED_SIMD_KERNELS_H */
