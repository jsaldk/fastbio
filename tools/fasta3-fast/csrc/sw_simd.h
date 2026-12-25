#ifndef FASTA3_FAST_SW_SIMD_H
#define FASTA3_FAST_SW_SIMD_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SIMD backend IDs */
#define FASTA3_SIMD_SCALAR 0
#define FASTA3_SIMD_AVX2   1
#define FASTA3_SIMD_AVX512 2

/* Query CPU capabilities at runtime. */
int fasta3_detect_simd(void);

/* Exact scalar Smith-Waterman (affine gap: k>=1 costs gap_first + (k-1)*gap_ext).
 * scratch must have at least 2 * qlen int32_t elements. */
int32_t fasta3_sw_scalar(
    const uint8_t *q, int32_t qlen,
    const uint8_t *t, int32_t tlen,
    const int8_t *mat, int32_t alpha_size,
    int32_t gap_first, int32_t gap_ext,
    int32_t *scratch);

/* Exact banded Smith-Waterman around diagonal d_center = t_pos - q_pos with half-width band_half.
 * Columns j in [max(0, i + d_center - band_half), min(tlen-1, i + d_center + band_half)].
 * Uses scalar int32 DP (fast because band width is typically 16..32). */
int32_t fasta3_sw_banded_scalar(
    const uint8_t *q, int32_t qlen,
    const uint8_t *t, int32_t tlen,
    const int8_t *mat, int32_t alpha_size,
    int32_t gap_first, int32_t gap_ext,
    int32_t d_center, int32_t band_half,
    int32_t *scratch);

/* Precomputed striped query profile for Farrar SIMD SW.
 * Supports u8 (bias-shifted) and i16 striped profiles for AVX2 (32/16 lanes)
 * or AVX-512 (64/32 lanes), plus fallback pointer to raw query + matrix. */
typedef struct {
    int32_t qlen;
    int32_t alpha_size;
    int32_t gap_first;
    int32_t gap_ext;
    int32_t bias;         /* -min_score (>= 0) */
    int32_t max_score;    /* max entry in scoring matrix (>= 0) */
    int32_t u8_limit;     /* safe u8 threshold: 255 - (max_score + bias) */
    int32_t i16_limit;    /* safe i16 threshold: 32767 - max_score */
    int32_t seg_len_u8;
    int32_t seg_len_i16;
    int32_t lanes_u8;
    int32_t lanes_i16;
    int32_t simd_mode;
    uint8_t *prof_u8;     /* 64-byte aligned, size alpha_size * seg_len_u8 * lanes_u8 */
    int16_t *prof_i16;    /* 64-byte aligned, size alpha_size * seg_len_i16 * lanes_i16 */
    const uint8_t *q_raw; /* borrowed pointer to raw query */
    const int8_t *mat;    /* borrowed pointer to alpha_size*alpha_size matrix */
} Fasta3SwProfile;

/* Build striped profile (allocated internally; free with fasta3_sw_profile_free). */
Fasta3SwProfile *fasta3_sw_profile_create(
    const uint8_t *q, int32_t qlen,
    const int8_t *mat, int32_t alpha_size,
    int32_t gap_first, int32_t gap_ext,
    int32_t simd_mode);

void fasta3_sw_profile_free(Fasta3SwProfile *p);

/* Minimum 64-byte aligned workspace size in bytes required for scoring with `p`. */
size_t fasta3_sw_profile_ws_bytes(const Fasta3SwProfile *p);

/* Reusable 64-byte aligned workspace allocation helpers. */
void *fasta3_sw_ws_alloc(size_t bytes);
void fasta3_sw_ws_free(void *ws);

/* Score a batch of targets against one query profile using a caller-owned workspace
 * (must be 64-byte aligned and at least `fasta3_sw_profile_ws_bytes(p)` bytes). */
void fasta3_sw_score_batch_ws(
    const Fasta3SwProfile *p,
    const uint8_t *t_concat,
    const uint64_t *t_offsets,
    const uint32_t *t_lens,
    size_t n_targets,
    int32_t *out_scores,
    void *ws);

/* Score a batch of targets against one query profile.
 * t_concat: concatenated target bytes
 * t_offsets: length n_targets (byte offset of each target in t_concat)
 * t_lens: length n_targets
 * out_scores: length n_targets (exact Smith-Waterman scores) */
void fasta3_sw_score_batch(
    const Fasta3SwProfile *p,
    const uint8_t *t_concat,
    const uint64_t *t_offsets,
    const uint32_t *t_lens,
    size_t n_targets,
    int32_t *out_scores);

/* Arch-specific striped implementations */
#if defined(__x86_64__) || defined(_M_X64)
int32_t fasta3_sw_avx2_u8(
    const Fasta3SwProfile *p, const uint8_t *t, int32_t tlen, void *ws);
int32_t fasta3_sw_avx2_i16(
    const Fasta3SwProfile *p, const uint8_t *t, int32_t tlen, void *ws);
int32_t fasta3_sw_avx512_u8(
    const Fasta3SwProfile *p, const uint8_t *t, int32_t tlen, void *ws);
int32_t fasta3_sw_avx512_i16(
    const Fasta3SwProfile *p, const uint8_t *t, int32_t tlen, void *ws);
#endif

#ifdef __cplusplus
}
#endif

#endif
