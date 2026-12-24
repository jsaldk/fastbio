#ifndef HMMBUILD_KERN_H
#define HMMBUILD_KERN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SIMD backend IDs matching CLI --simd */
#define HMM_SIMD_AUTO   0
#define HMM_SIMD_SCALAR 1
#define HMM_SIMD_AVX2   2
#define HMM_SIMD_AVX512 3

/* Return the detected CPU capability (SCALAR, AVX2, or AVX512). */
int hmm_cpu_simd_level(void);

/* Resolve AUTO against detected CPU capability. */
int hmm_resolve_simd(int requested);

/* Human-readable SIMD name. */
const char *hmm_simd_name(int level);

/* Accumulate per-sequence Henikoff weights from one column of pre-encoded
 * residue codes (0..k_alpha-1, or >= k_alpha for gap/ambiguous) using
 * caller-supplied score_lut[k_alpha+1]. Deterministic across SIMD widths.
 */
void hmm_henikoff_col_accum(
    const uint8_t *col,
    const float *score_lut,
    float *weights,
    int32_t nseq,
    int32_t k_alpha,
    int32_t simd_level
);

/* Count symbol occurrences in a column (codes 0..k_alpha-1; >= k_alpha counted
 * in counts[k_alpha]).
 */
void hmm_col_count(
    const uint8_t *col,
    uint32_t *counts,
    int32_t nseq,
    int32_t k_alpha,
    int32_t simd_level
);

/* Single-row Plan 7 Viterbi forward update for match (M) and insert (I) states
 * across nodes k = 1..M. Uses only previous row values (no horizontal deps),
 * so AVX-512/AVX2/scalar produce bit-exact identical f32 results.
 *
 * All costs are negative log probabilities (smaller = better), OR scores are
 * log-odds scores (larger = better) -- here we maximize log-odds scores:
 *   M_curr[k] = emit_m[k] + max(M_prev[k-1] + t_mm[k-1],
 *                               I_prev[k-1] + t_im[k-1],
 *                               D_prev[k-1] + t_dm[k-1],
 *                               entry_bias)
 *   I_curr[k] = emit_i[k] + max(M_prev[k] + t_mi[k],
 *                               I_prev[k] + t_ii[k])
 * Writes tb_m[k] in {0=from M, 1=from I, 2=from D, 3=entry} and tb_i[k] in
 * {0=from M, 1=from I}.
 * Arrays M_prev/I_prev/D_prev/M_curr/I_curr have length m_len + 1.
 */
void hmm_viterbi_mi_row(
    int32_t m_len,
    const float *m_prev,
    const float *i_prev,
    const float *d_prev,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *m_curr,
    float *i_curr,
    uint8_t *tb_m,
    uint8_t *tb_i,
    int32_t simd_level
);

typedef struct {
    float score;
    int32_t best_i;
    int32_t best_k;
} HmmViterbiResult;

/* Full-sequence Plan 7 local Viterbi DP using caller-owned reusable scratch
 * buffers: dp_buf has length >= 6 * (m_len + 1) floats, tb has length >=
 * (seq_len + 1) * (m_len + 1) bytes. Packs M(bits 0..1), I(bit 2), D(bit 3)
 * directly into tb without intermediate row arrays or per-row FFI calls.
 * Bit-exact across scalar, AVX2, and AVX-512 (unaligned loads/stores only).
 */
HmmViterbiResult hmm_viterbi_dp(
    int32_t m_len,
    int32_t seq_len,
    const uint8_t *encoded_seq,
    int32_t k_alpha,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *dp_buf,
    uint8_t *tb,
    int32_t simd_level
);

/* 8-sequence lockstep Plan 7 local Viterbi DP using AVX2 (1 sequence per lane).
 * Vectorizes M, I, and D states simultaneously in one pass with zero serial
 * D-state bottleneck and zero branch mispredicts.
 * - encoded_batch: [max_len][8] row-major residue codes (padded with k_alpha)
 * - emit_m_ka / emit_i_ka: [m_len+1][em_stride] node-major emission log-odds
 * - dp_buf: length >= 6 * (m_len + 1) * 8 floats
 * - tb_batch: length >= (max_len + 1) * (m_len + 1) * 8 bytes
 * - out_scores / out_best_i / out_best_k: arrays of length 8
 */
void hmm_viterbi_dp_batch8(
    int32_t m_len,
    int32_t max_len,
    const int32_t seq_lens[8],
    const uint8_t *encoded_batch,
    int32_t em_stride,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    const float *emit_m_ka,
    const float *emit_i_ka,
    float entry_bias,
    float *dp_buf,
    uint8_t *tb_batch,
    float out_scores[8],
    int32_t out_best_i[8],
    int32_t out_best_k[8],
    int32_t simd_level
);

#ifdef __cplusplus
}
#endif

#endif /* HMMBUILD_KERN_H */
