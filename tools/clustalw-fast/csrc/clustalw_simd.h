#ifndef CLUSTALW_SIMD_H
#define CLUSTALW_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CW_SIMD_SCALAR 0
#define CW_SIMD_AVX2   1
#define CW_SIMD_AVX512 2

/* Runtime ISA detection (respects CLUSTALW_SIMD=scalar|avx2|avx512). */
int32_t cw_simd_level(void);

/* Lane count for the active SIMD level (1, 8, or 16). */
int32_t cw_simd_lanes(void);

/* Scalar single-pair forward pass (arbitrary i32 matrix). */
void cw_pw_forward_scalar_i32(
    const uint8_t *seq1,
    int32_t n,
    const uint8_t *seq2,
    int32_t m,
    const int32_t *mat_i32,
    int32_t gap_open,
    int32_t gap_extend,
    int32_t *hh_buf,
    int32_t *dd_buf,
    int32_t *out_max_score,
    int32_t *out_se1,
    int32_t *out_se2);

/* Batched forward pass dispatched to active SIMD level (K = cw_simd_lanes()). */
void cw_pw_forward_batch_i16(
    const uint8_t *seq1,
    int32_t n,
    const uint8_t *seq2_packed,
    const int32_t *m_lens,
    int32_t max_m,
    const int16_t *mat_i16,
    const int32_t *gap_open,
    int32_t gap_extend,
    int32_t *hh_buf,
    int32_t *dd_buf,
    int32_t *out_max_score,
    int32_t *out_se1,
    int32_t *out_se2);

/* Batched exact ClustalW 2.1 reversePass (K = cw_simd_lanes()). */
void cw_pw_reverse_batch_i16(
    const uint8_t *seq1,
    const int32_t *se1,
    int32_t max_se1,
    const uint8_t *seq2_rev_packed,
    const int32_t *se2,
    int32_t max_se2,
    const int16_t *mat_i16,
    const int32_t *gap_open,
    int32_t gap_extend,
    const int32_t *max_score,
    int32_t *hh_buf,
    int32_t *dd_buf,
    int32_t *out_sb1,
    int32_t *out_sb2);

/* Batched exact Myers-Miller `diff` midpoint finder (K = cw_simd_lanes()).
 * For each lane k in 0..K-1 with subproblem (M_k >= 2, N_k >= 1):
 * - seq1_fwd_packed[(i) * K + k] = seq1_k[A_k + i] for i = 1..midi_k
 * - seq1_rev_packed[(ri) * K + k] = seq1_k[A_k + M_k - ri] for ri = 0..(M_k - midi_k - 1)
 * - seq2_fwd_packed[(j) * K + k] = seq2_k[B_k + j] for j = 1..N_k
 * - seq2_rev_packed[(rj) * K + k] = seq2_k[B_k + N_k - rj] for rj = 0..(N_k - 1)
 * Returns exact (out_midj[k], out_type[k]) matching FullPairwiseAlign::diff.
 */
void cw_pw_diff_mid_batch_i32(
    const uint8_t *seq1_fwd_packed,
    const uint8_t *seq1_rev_packed,
    const uint8_t *seq2_fwd_packed,
    const uint8_t *seq2_rev_packed,
    const int32_t *midi_vec,
    const int32_t *rev_rows_vec,
    const int32_t *n_vec,
    int32_t max_midi,
    int32_t max_rev_rows,
    int32_t max_n,
    const int32_t *tb_vec,
    const int32_t *te_vec,
    const int32_t *go_vec,
    int32_t ge,
    const int32_t *mat_i32,
    int32_t *hh_buf,
    int32_t *dd_buf,
    int32_t *rr_buf,
    int32_t *ss_buf,
    int32_t *out_midj,
    int32_t *out_type);

/* Exact profile-profile score matrix:
 * out[i * n + j] = (sum_{k=0..31} p1[i*32+k] * p2[j*32+k]) / 10
 */
void cw_prf_score_matrix_i16(
    const int16_t *p1,
    int32_t m,
    const int16_t *p2,
    int32_t n,
    int32_t *out);

/* Exact non-FMA Neighbor-Joining Q-matrix row block scan.
 * Evaluates total = ((fnseqs2 * row[k]) + two_sumd) - rsum[k] - djq for k in 0..len
 * and writes the minimum value and earliest achieving index k (or -1 if none finite). */
void cw_nj_scan_block_f64(
    const double *row,
    const double *rsum,
    int32_t len,
    double fnseqs2,
    double two_sumd,
    double djq,
    double *out_min,
    int32_t *out_idx);

/* Internal ISA-specific entry points */
void cw_nj_scan_block_scalar_f64(
    const double *row, const double *rsum, int32_t len,
    double fnseqs2, double two_sumd, double djq,
    double *out_min, int32_t *out_idx);
void cw_pw_forward_batch_scalar_i16(
    const uint8_t *seq1, int32_t n, const uint8_t *seq2_packed,
    const int32_t *m_lens, int32_t max_m, const int16_t *mat_i16,
    const int32_t *gap_open, int32_t gap_extend,
    int32_t *hh_buf, int32_t *dd_buf,
    int32_t *out_max_score, int32_t *out_se1, int32_t *out_se2);

void cw_pw_reverse_batch_scalar_i16(
    const uint8_t *seq1, const int32_t *se1, int32_t max_se1,
    const uint8_t *seq2_rev_packed, const int32_t *se2, int32_t max_se2,
    const int16_t *mat_i16, const int32_t *gap_open, int32_t gap_extend,
    const int32_t *max_score, int32_t *hh_buf, int32_t *dd_buf,
    int32_t *out_sb1, int32_t *out_sb2);

void cw_pw_diff_mid_batch_scalar_i32(
    const uint8_t *seq1_fwd_packed, const uint8_t *seq1_rev_packed,
    const uint8_t *seq2_fwd_packed, const uint8_t *seq2_rev_packed,
    const int32_t *midi_vec, const int32_t *rev_rows_vec, const int32_t *n_vec,
    int32_t max_midi, int32_t max_rev_rows, int32_t max_n,
    const int32_t *tb_vec, const int32_t *te_vec, const int32_t *go_vec,
    int32_t ge, const int32_t *mat_i32,
    int32_t *hh_buf, int32_t *dd_buf, int32_t *rr_buf, int32_t *ss_buf,
    int32_t *out_midj, int32_t *out_type);

void cw_prf_score_matrix_scalar_i16(
    const int16_t *p1, int32_t m, const int16_t *p2, int32_t n, int32_t *out);

#ifdef CW_HAVE_X86_SIMD
void cw_pw_forward_batch_avx2_i16(
    const uint8_t *seq1, int32_t n, const uint8_t *seq2_packed,
    const int32_t *m_lens, int32_t max_m, const int16_t *mat_i16,
    const int32_t *gap_open, int32_t gap_extend,
    int32_t *hh_buf, int32_t *dd_buf,
    int32_t *out_max_score, int32_t *out_se1, int32_t *out_se2);

void cw_pw_reverse_batch_avx2_i16(
    const uint8_t *seq1, const int32_t *se1, int32_t max_se1,
    const uint8_t *seq2_rev_packed, const int32_t *se2, int32_t max_se2,
    const int16_t *mat_i16, const int32_t *gap_open, int32_t gap_extend,
    const int32_t *max_score, int32_t *hh_buf, int32_t *dd_buf,
    int32_t *out_sb1, int32_t *out_sb2);

void cw_pw_diff_mid_batch_avx2_i32(
    const uint8_t *seq1_fwd_packed, const uint8_t *seq1_rev_packed,
    const uint8_t *seq2_fwd_packed, const uint8_t *seq2_rev_packed,
    const int32_t *midi_vec, const int32_t *rev_rows_vec, const int32_t *n_vec,
    int32_t max_midi, int32_t max_rev_rows, int32_t max_n,
    const int32_t *tb_vec, const int32_t *te_vec, const int32_t *go_vec,
    int32_t ge, const int32_t *mat_i32,
    int32_t *hh_buf, int32_t *dd_buf, int32_t *rr_buf, int32_t *ss_buf,
    int32_t *out_midj, int32_t *out_type);

void cw_prf_score_matrix_avx2_i16(
    const int16_t *p1, int32_t m, const int16_t *p2, int32_t n, int32_t *out);

void cw_pw_forward_batch_avx512_i16(
    const uint8_t *seq1, int32_t n, const uint8_t *seq2_packed,
    const int32_t *m_lens, int32_t max_m, const int16_t *mat_i16,
    const int32_t *gap_open, int32_t gap_extend,
    int32_t *hh_buf, int32_t *dd_buf,
    int32_t *out_max_score, int32_t *out_se1, int32_t *out_se2);

void cw_pw_reverse_batch_avx512_i16(
    const uint8_t *seq1, const int32_t *se1, int32_t max_se1,
    const uint8_t *seq2_rev_packed, const int32_t *se2, int32_t max_se2,
    const int16_t *mat_i16, const int32_t *gap_open, int32_t gap_extend,
    const int32_t *max_score, int32_t *hh_buf, int32_t *dd_buf,
    int32_t *out_sb1, int32_t *out_sb2);

void cw_pw_diff_mid_batch_avx512_i32(
    const uint8_t *seq1_fwd_packed, const uint8_t *seq1_rev_packed,
    const uint8_t *seq2_fwd_packed, const uint8_t *seq2_rev_packed,
    const int32_t *midi_vec, const int32_t *rev_rows_vec, const int32_t *n_vec,
    int32_t max_midi, int32_t max_rev_rows, int32_t max_n,
    const int32_t *tb_vec, const int32_t *te_vec, const int32_t *go_vec,
    int32_t ge, const int32_t *mat_i32,
    int32_t *hh_buf, int32_t *dd_buf, int32_t *rr_buf, int32_t *ss_buf,
    int32_t *out_midj, int32_t *out_type);

void cw_prf_score_matrix_avx512_i16(
    const int16_t *p1, int32_t m, const int16_t *p2, int32_t n, int32_t *out);

void cw_nj_scan_block_avx2_f64(
    const double *row, const double *rsum, int32_t len,
    double fnseqs2, double two_sumd, double djq,
    double *out_min, int32_t *out_idx);

void cw_nj_scan_block_avx512_f64(
    const double *row, const double *rsum, int32_t len,
    double fnseqs2, double two_sumd, double djq,
    double *out_min, int32_t *out_idx);
#endif

#ifdef __cplusplus
}
#endif

#endif
