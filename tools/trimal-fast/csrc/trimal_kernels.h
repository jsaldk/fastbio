#ifndef TRIMAL_KERNELS_H
#define TRIMAL_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIMAL_SIMD_SCALAR 0
#define TRIMAL_SIMD_AVX2   1
#define TRIMAL_SIMD_AVX512 2

int trimal_simd_level(void);
const char *trimal_simd_name(int level);

/* Pairwise identity & distance-weight computation for sequence row `row_i`
 * against all `j` in `[row_i + 1, n_seqs)`.
 * `enc` is `n_seqs * stride` bytes (`stride` multiple of 64, zero-padded).
 * Valid residue bytes are non-zero; gaps and indeterminates are zero.
 * Writes `ident_out[j] = hit / dst` and `weight_out[j] = 100.0f - ident * 100.0f`.
 */
void trimal_identity_row(
    const uint8_t *enc,
    size_t n_seqs,
    size_t stride,
    size_t row_i,
    float *ident_out,
    float *weight_out);

/* Accumulate selected rows of symmetric `n_seqs x n_seqs` f32 weight matrix
 * into `acc_out[0..n_seqs]` (f64 precision). Caller zeroes `acc_out`. */
void trimal_accum_rows_f64(
    const float *w_mat,
    size_t n_seqs,
    const uint32_t *row_ids,
    size_t n_rows,
    double *acc_out);

/* Accumulate selected rows of `w_mat` (row stride `row_stride`, processing
 * `col_len` floats per row starting at `w_mat`) into `acc_out[0..col_len]`.
 * When `overwrite != 0`, initializes `acc_out` from the first batch instead of
 * requiring a pre-zeroed buffer. */
void trimal_accum_rows_f32(
    const float *w_mat,
    size_t row_stride,
    size_t col_len,
    const uint32_t *row_ids,
    size_t n_rows,
    float *acc_out,
    int overwrite);

#if defined(__x86_64__) || defined(_M_X64)
void trimal_identity_row_avx2(
    const uint8_t *enc, size_t n_seqs, size_t stride, size_t row_i,
    float *ident_out, float *weight_out);
void trimal_accum_rows_f64_avx2(
    const float *w_mat, size_t n_seqs, const uint32_t *row_ids, size_t n_rows,
    double *acc_out);
void trimal_accum_rows_f32_avx2(
    const float *w_mat, size_t row_stride, size_t col_len, const uint32_t *row_ids, size_t n_rows,
    float *acc_out, int overwrite);

void trimal_identity_row_avx512(
    const uint8_t *enc, size_t n_seqs, size_t stride, size_t row_i,
    float *ident_out, float *weight_out);
void trimal_accum_rows_f64_avx512(
    const float *w_mat, size_t n_seqs, const uint32_t *row_ids, size_t n_rows,
    double *acc_out);
void trimal_accum_rows_f32_avx512(
    const float *w_mat, size_t row_stride, size_t col_len, const uint32_t *row_ids, size_t n_rows,
    float *acc_out, int overwrite);
#endif

#ifdef __cplusplus
}
#endif

#endif
