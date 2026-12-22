#ifndef BT2_SIMD_H
#define BT2_SIMD_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SIMD level identifiers */
#define BT2_SIMD_SCALAR 0
#define BT2_SIMD_AVX2   1
#define BT2_SIMD_AVX512 2

/* Band width fixed for dpad <= 15 (31 active diagonals inside 32 SIMD lanes). */
#define BT2_BAND_LANES 32
#define BT2_NEG_INF    ((int16_t)-16000)

/* Traceback byte flags per cell (for exact Gotoh affine-gap traceback):
 * bits 0..1: H origin (0 = stop/local-zero, 1 = diag M, 2 = vertical E [ins in read], 3 = horiz F [del from ref])
 * bit  2:    E came from E_prev (1) vs H_prev (0)
 * bit  3:    F came from F_prev (1) vs H_prev (0)
 */
#define BT2_TB_STOP  0x00
#define BT2_TB_DIAG  0x01
#define BT2_TB_E     0x02
#define BT2_TB_F     0x03
#define BT2_TB_E_EXT 0x04
#define BT2_TB_F_EXT 0x08

typedef struct {
    int32_t score;
    int32_t end_row;  /* 0-based inclusive last read row */
    int32_t end_diag; /* 0-based diagonal lane in [0, band_w) */
} bt2_dp_result_t;

/* Query active SIMD level (respects BT2_FAST_SIMD=scalar|avx2|avx512 env override). */
int bt2_simd_level(void);
const char *bt2_simd_level_name(void);

/* Fast ungapped end-to-end scoring over read[0..len] vs ref[0..len].
 * Bases are encoded 0=A, 1=C, 2=G, 3=T, 4=N.
 * qual_pen[i] is the positive mismatch penalty for read[i].
 * If ma == 0 and score drops below min_score, may early-exit returning < min_score.
 */
int32_t bt2_ungapped_score(
    const uint8_t *read,
    const uint8_t *qual_pen,
    const uint8_t *ref,
    int32_t len,
    int32_t ma,
    int32_t np,
    int32_t min_score,
    int32_t *out_mm,
    int32_t *out_n
);

/* Fast 16-byte needle scan inside a reference window haystack[0..hay_len].
 * Writes matching start offsets into out_pos (up to max_hits) and returns hit count.
 */
int32_t bt2_find_16mer_window(
    const uint8_t *haystack,
    int32_t hay_len,
    const uint8_t *needle16,
    int32_t *out_pos,
    int32_t max_hits
);

/* Banded Gotoh affine-gap DP for band_w <= 32 (dpad <= 15).
 * ref_win must have length >= read_len + band_w - 1, padded with sentinel 5 (out-of-bounds)
 * if desired; valid_d_lo..valid_d_hi gives inclusive valid starting diagonal range at row 0.
 * If tb != NULL, must have size >= read_len * 32 bytes; stores exact traceback flags.
 * is_local: 0 = end-to-end, 1 = local.
 */
bt2_dp_result_t bt2_banded_dp32(
    const uint8_t *read,
    const uint8_t *qual_pen,
    int32_t read_len,
    const uint8_t *ref_win,
    int32_t ref_win_len,
    int32_t band_w,
    int32_t valid_d_lo,
    int32_t valid_d_hi,
    int32_t ma,
    int32_t np,
    int32_t rdg_open,
    int32_t rdg_ext,
    int32_t rfg_open,
    int32_t rfg_ext,
    int32_t gbar,
    int32_t is_local,
    uint8_t *tb
);

/* Explicit ISA entry points (used by dispatcher and parity unit tests). */
int32_t bt2_ungapped_score_scalar(
    const uint8_t *read, const uint8_t *qual_pen, const uint8_t *ref,
    int32_t len, int32_t ma, int32_t np, int32_t min_score,
    int32_t *out_mm, int32_t *out_n);
int32_t bt2_find_16mer_window_scalar(
    const uint8_t *haystack, int32_t hay_len, const uint8_t *needle16,
    int32_t *out_pos, int32_t max_hits);
bt2_dp_result_t bt2_banded_dp32_scalar(
    const uint8_t *read, const uint8_t *qual_pen, int32_t read_len,
    const uint8_t *ref_win, int32_t ref_win_len, int32_t band_w,
    int32_t valid_d_lo, int32_t valid_d_hi,
    int32_t ma, int32_t np, int32_t rdg_open, int32_t rdg_ext,
    int32_t rfg_open, int32_t rfg_ext, int32_t gbar, int32_t is_local,
    uint8_t *tb);

#if defined(__x86_64__)
int32_t bt2_ungapped_score_avx2(
    const uint8_t *read, const uint8_t *qual_pen, const uint8_t *ref,
    int32_t len, int32_t ma, int32_t np, int32_t min_score,
    int32_t *out_mm, int32_t *out_n);
int32_t bt2_find_16mer_window_avx2(
    const uint8_t *haystack, int32_t hay_len, const uint8_t *needle16,
    int32_t *out_pos, int32_t max_hits);
bt2_dp_result_t bt2_banded_dp32_avx2(
    const uint8_t *read, const uint8_t *qual_pen, int32_t read_len,
    const uint8_t *ref_win, int32_t ref_win_len, int32_t band_w,
    int32_t valid_d_lo, int32_t valid_d_hi,
    int32_t ma, int32_t np, int32_t rdg_open, int32_t rdg_ext,
    int32_t rfg_open, int32_t rfg_ext, int32_t gbar, int32_t is_local,
    uint8_t *tb);

int32_t bt2_ungapped_score_avx512(
    const uint8_t *read, const uint8_t *qual_pen, const uint8_t *ref,
    int32_t len, int32_t ma, int32_t np, int32_t min_score,
    int32_t *out_mm, int32_t *out_n);
int32_t bt2_find_16mer_window_avx512(
    const uint8_t *haystack, int32_t hay_len, const uint8_t *needle16,
    int32_t *out_pos, int32_t max_hits);
bt2_dp_result_t bt2_banded_dp32_avx512(
    const uint8_t *read, const uint8_t *qual_pen, int32_t read_len,
    const uint8_t *ref_win, int32_t ref_win_len, int32_t band_w,
    int32_t valid_d_lo, int32_t valid_d_hi,
    int32_t ma, int32_t np, int32_t rdg_open, int32_t rdg_ext,
    int32_t rfg_open, int32_t rfg_ext, int32_t gbar, int32_t is_local,
    uint8_t *tb);
#endif

#ifdef __cplusplus
}
#endif

#endif /* BT2_SIMD_H */
