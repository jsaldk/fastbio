#ifndef DIALIGNT_DIAG_SIMD_H
#define DIALIGNT_DIAG_SIMD_H

#include <stdint.h>
#include <stddef.h>

#define DIALIGNT_SIMD_AUTO   0
#define DIALIGNT_SIMD_SCALAR 1
#define DIALIGNT_SIMD_AVX2   2
#define DIALIGNT_SIMD_AVX512 3

#define DIALIGNT_CORR_LUT_LEN 2305
#define DIALIGNT_CORR_MIN_Y   (-524288) /* -8.0 in Q16.16 */
#define DIALIGNT_CORR_MAX_Y   (655360)  /* +10.0 in Q16.16 */

typedef struct {
    uint16_t pos_a;
    uint16_t pos_b;
    uint16_t len;
    uint16_t raw_score;
    int32_t  weight_q16;
} DiagRawFrag;

typedef struct {
    const uint8_t *score_mat;       /* 1024 bytes: [a*32 + b] */
    const int32_t *neg_ln_p;        /* (max_frag_len + 1) * score_stride */
    const int32_t *corr_lut;        /* 2305 entries */
    const int32_t *min_score_len;   /* max_frag_len + 1 entries */
    int32_t min_len;
    int32_t max_frag_len;
    int32_t score_stride;
    int32_t max_single_score;
    int32_t log_f_q16;
    int32_t r_thresh_q16;
    int32_t low_win_max;
    int32_t min_win_sum;
    int32_t is_dna_id;
} DiagPairConfig;

/* Exact Q16.16 integer weight formula shared by scalar, AVX2, AVX-512, and CUDA. */
static inline int32_t diag_weight_q16(
    int32_t neg_ln_p_q16,
    int32_t log_f_q16,
    const int32_t *corr_lut)
{
    int32_t y = neg_ln_p_q16 - log_f_q16;
    if (y <= DIALIGNT_CORR_MIN_Y) return 0;
    if (y >= DIALIGNT_CORR_MAX_Y) return y;
    int32_t shifted = y - DIALIGNT_CORR_MIN_Y;
    int32_t idx = shifted >> 9;
    int32_t frac = shifted & 511;
    int32_t v0 = corr_lut[idx];
    int32_t v1 = corr_lut[idx + 1];
    return v0 + (((v1 - v0) * frac) >> 9);
}

int32_t dialignt_simd_detect(void);
int32_t dialignt_simd_resolve(int32_t requested);

/* Scan all diagonals of (seq_a, seq_b), writing Pareto-non-dominated fragments
 * into out_buf[0..out_cap]. Returns total fragment count (if > out_cap, caller
 * reallocates and retries with larger capacity).
 * Scratch buffer `scratch_i32` must hold at least `5 * (max(la, lb) + 64)` i32s,
 * and `scratch_u8` must hold at least `max(la, lb) + 64` bytes. */
size_t dialignt_scan_pair_dispatch(
    int32_t simd_mode,
    const uint8_t *seq_a,
    size_t la,
    const uint8_t *seq_b,
    size_t lb,
    const DiagPairConfig *cfg,
    uint8_t *scratch_u8,
    int32_t *scratch_i32,
    DiagRawFrag *out_buf,
    size_t out_cap);

size_t dialignt_scan_pair_scalar(
    const uint8_t *seq_a, size_t la,
    const uint8_t *seq_b, size_t lb,
    const DiagPairConfig *cfg,
    uint8_t *scratch_u8,
    int32_t *scratch_i32,
    DiagRawFrag *out_buf,
    size_t out_cap);

#if defined(__x86_64__) || defined(_M_X64)
size_t dialignt_scan_pair_avx2(
    const uint8_t *seq_a, size_t la,
    const uint8_t *seq_b, size_t lb,
    const DiagPairConfig *cfg,
    uint8_t *scratch_u8,
    int32_t *scratch_i32,
    DiagRawFrag *out_buf,
    size_t out_cap);

size_t dialignt_scan_pair_avx512(
    const uint8_t *seq_a, size_t la,
    const uint8_t *seq_b, size_t lb,
    const DiagPairConfig *cfg,
    uint8_t *scratch_u8,
    int32_t *scratch_i32,
    DiagRawFrag *out_buf,
    size_t out_cap);
#endif

#endif /* DIALIGNT_DIAG_SIMD_H */
