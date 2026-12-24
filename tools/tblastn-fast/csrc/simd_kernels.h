#ifndef TBLASTN_SIMD_KERNELS_H
#define TBLASTN_SIMD_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TBLASTN_ALPHA_SIZE 26
#define TBLASTN_SENTINEL   25
#define TBLASTN_A10_INVAL  10

typedef struct {
    uint32_t q_pos;
    uint32_t s_pos;
    uint32_t q_start;
    uint32_t q_end;
    uint32_t s_start;
    uint32_t s_end;
    int32_t  score;
    uint32_t _pad;
} SimdRawHit;

/* Runtime CPUID dispatch: 0 = scalar, 1 = AVX2, 2 = AVX-512 */
int tblastn_simd_active_isa(void);
const char *tblastn_simd_isa_name(void);

/* Translate one frame from 0..4 (A,C,G,T,N) nucleotide array to compact AA 0..24. */
void tblastn_simd_translate_frame(
    const uint8_t *nt,
    uint32_t       nt_len,
    int8_t         frame,
    const uint8_t *gcode_64,
    uint8_t       *out_aa
);

/* Vectorized conversion from compact AA (0..25) to 10-letter reduced alphabet (0..10). */
void tblastn_simd_convert_a10(
    const uint8_t *src_aa,
    uint32_t       len,
    uint8_t       *dst_a10
);

/* Scan subject range [pos_begin .. pos_end) against one weight-6 A10 spaced seed table.
   Returns total hits found (if > max_hits, caller grows out_hits and retries). */
uint32_t tblastn_simd_scan_spaced_seed(
    const uint8_t  *subj_concat,
    const uint8_t  *subj_a10,
    uint32_t        pos_begin,
    uint32_t        pos_end,
    const uint8_t   mask[6],
    const uint8_t  *q_concat,
    const uint32_t *q_pos_to_unit,
    const int32_t  *q_unit_cutoffs,
    const uint32_t *seed_bitset,
    const uint32_t *seed_offsets,
    const uint32_t *seed_entries,
    const int8_t   *matrix_26x26,
    int32_t         seed_score_min,
    int32_t         x_drop_ungap,
    SimdRawHit     *out_hits,
    uint32_t        max_hits
);

/* Exact integer affine-gap X-drop half-extension (dir = +1 forward, -1 reverse). */
int32_t tblastn_simd_gapped_half_score(
    const uint8_t *q_base,
    int32_t        q_len,
    const uint8_t *s_base,
    int32_t        s_len,
    int32_t        dir,
    const int8_t  *matrix_26x26,
    int32_t        gap_open,
    int32_t        gap_extend,
    int32_t        x_drop_gap,
    int32_t       *scratch_h,
    int32_t       *scratch_e,
    int32_t        scratch_cap
);

/* ISA-specific entrypoints */
void tblastn_scalar_translate_frame(const uint8_t *nt, uint32_t nt_len, int8_t frame, const uint8_t *gcode_64, uint8_t *out_aa);
void tblastn_avx2_translate_frame(const uint8_t *nt, uint32_t nt_len, int8_t frame, const uint8_t *gcode_64, uint8_t *out_aa);
void tblastn_avx512_translate_frame(const uint8_t *nt, uint32_t nt_len, int8_t frame, const uint8_t *gcode_64, uint8_t *out_aa);

void tblastn_scalar_convert_a10(const uint8_t *src_aa, uint32_t len, uint8_t *dst_a10);
void tblastn_avx2_convert_a10(const uint8_t *src_aa, uint32_t len, uint8_t *dst_a10);
void tblastn_avx512_convert_a10(const uint8_t *src_aa, uint32_t len, uint8_t *dst_a10);

uint32_t tblastn_scalar_scan_spaced_seed(
    const uint8_t *subj_concat, const uint8_t *subj_a10, uint32_t pos_begin, uint32_t pos_end,
    const uint8_t mask[6], const uint8_t *q_concat, const uint32_t *q_pos_to_unit,
    const int32_t *q_unit_cutoffs, const uint32_t *seed_bitset, const uint32_t *seed_offsets,
    const uint32_t *seed_entries, const int8_t *matrix_26x26, int32_t seed_score_min,
    int32_t x_drop_ungap, SimdRawHit *out_hits, uint32_t max_hits);

uint32_t tblastn_avx2_scan_spaced_seed(
    const uint8_t *subj_concat, const uint8_t *subj_a10, uint32_t pos_begin, uint32_t pos_end,
    const uint8_t mask[6], const uint8_t *q_concat, const uint32_t *q_pos_to_unit,
    const int32_t *q_unit_cutoffs, const uint32_t *seed_bitset, const uint32_t *seed_offsets,
    const uint32_t *seed_entries, const int8_t *matrix_26x26, int32_t seed_score_min,
    int32_t x_drop_ungap, SimdRawHit *out_hits, uint32_t max_hits);

uint32_t tblastn_avx512_scan_spaced_seed(
    const uint8_t *subj_concat, const uint8_t *subj_a10, uint32_t pos_begin, uint32_t pos_end,
    const uint8_t mask[6], const uint8_t *q_concat, const uint32_t *q_pos_to_unit,
    const int32_t *q_unit_cutoffs, const uint32_t *seed_bitset, const uint32_t *seed_offsets,
    const uint32_t *seed_entries, const int8_t *matrix_26x26, int32_t seed_score_min,
    int32_t x_drop_ungap, SimdRawHit *out_hits, uint32_t max_hits);

int32_t tblastn_scalar_gapped_half_score(
    const uint8_t *q_base, int32_t q_len, const uint8_t *s_base, int32_t s_len, int32_t dir,
    const int8_t *matrix_26x26, int32_t gap_open, int32_t gap_extend, int32_t x_drop_gap,
    int32_t *scratch_h, int32_t *scratch_e, int32_t scratch_cap);

#ifdef __cplusplus
}
#endif

#endif
