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

/* Occupancy-sorted dense prefix + CSR sparse tail encoding of an alignment.
 * `dense` is `n_seqs * dense_stride` bytes (`dense_stride` multiple of 64, zero-padded).
 * Valid residue bytes are non-zero; gaps and indeterminates are zero.
 * `nz[i]` is the exact count of non-zero residues in sequence `i` across all columns.
 * When `sparse_offsets != NULL`, entries for sequence `i` live at
 * `sparse_entries[sparse_offsets[i] .. sparse_offsets[i + 1]]` as `(tail_col << 8) | byte`
 * in strictly ascending `tail_col` order, with 64-bit bloom mask `sparse_sigs[i]`.
 */
typedef struct {
    const uint8_t  *dense;
    size_t          dense_stride;
    const uint32_t *nz;
    const uint32_t *sparse_offsets;
    const uint32_t *sparse_entries;
    const uint64_t *sparse_sigs;
} TrimalEncoded;

static inline void trimal_sparse_merge(
    const uint32_t *ea, size_t na,
    const uint32_t *eb, size_t nb,
    uint64_t *hit_io,
    uint64_t *both_nz_io)
{
    size_t pa = 0;
    size_t pb = 0;
    uint64_t hit = *hit_io;
    uint64_t bnz = *both_nz_io;
    while (pa < na && pb < nb) {
        uint32_t va = ea[pa];
        uint32_t vb = eb[pb];
        uint32_t ca = va >> 8;
        uint32_t cb = vb >> 8;
        if (ca == cb) {
            bnz++;
            hit += (uint64_t)(va == vb);
            pa++;
            pb++;
        } else if (ca < cb) {
            pa++;
        } else {
            pb++;
        }
    }
    *hit_io = hit;
    *both_nz_io = bnz;
}

/* Pairwise identity & distance-weight computation for sequence `row_i`
 * against every target `j` in `[j_begin, j_end)`.
 * Writes `ident_out[j - j_begin] = hit / dst` when `ident_out != NULL`, and
 * `weight_out[j - j_begin] = 100.0f - ident * 100.0f` when `weight_out != NULL`.
 * Uses `dst = nz[row_i] + nz[j] - both_nz` (exact match to `stride - both_zero`).
 */
void trimal_identity_range(
    const TrimalEncoded *enc,
    size_t row_i,
    size_t j_begin,
    size_t j_end,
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
void trimal_identity_range_avx2(
    const TrimalEncoded *enc, size_t row_i, size_t j_begin, size_t j_end,
    float *ident_out, float *weight_out);
void trimal_accum_rows_f64_avx2(
    const float *w_mat, size_t n_seqs, const uint32_t *row_ids, size_t n_rows,
    double *acc_out);
void trimal_accum_rows_f32_avx2(
    const float *w_mat, size_t row_stride, size_t col_len, const uint32_t *row_ids, size_t n_rows,
    float *acc_out, int overwrite);

void trimal_identity_range_avx512(
    const TrimalEncoded *enc, size_t row_i, size_t j_begin, size_t j_end,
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
