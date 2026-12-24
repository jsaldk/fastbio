#ifndef MB2_SIMD_H
#define MB2_SIMD_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Mb2GraphParams {
    uint32_t n_contigs;
    uint32_t n_samples;
    uint32_t max_edges;
    uint32_t min_score_u32;
    float min_p_tnf_user;
    float min_p_tnf_prefilter;
    float min_cv;
    float w_abd;
} Mb2GraphParams;

/* Fast canonical 136 4-mer counting for a sequence slice. */
void mb2_count_tnf_seq(
    const uint8_t* seq,
    size_t len,
    const uint8_t* canon_lut,
    uint32_t* counts136
);

/* Compute rows [row_start, row_end) of the top-max_edges k-NN graph + best_tnf_u16[i].
 * Output buffers are row-indexed relative to row_start:
 *   out_nbr[(i - row_start) * max_edges ..]
 *   out_score[(i - row_start) * max_edges ..]
 *   out_ptnf[(i - row_start) * max_edges ..]
 *   out_deg[i - row_start]
 *   out_best_tnf[i - row_start]
 */
void mb2_knn_rows_scalar(
    const int16_t* tnf_q14,
    const float* inv_len,
    const float* abd_mean,
    const float* abd_var,
    const Mb2GraphParams* p,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t* out_nbr,
    uint32_t* out_score,
    uint16_t* out_ptnf,
    uint32_t* out_deg,
    uint16_t* out_best_tnf
);

void mb2_knn_rows_avx2(
    const int16_t* tnf_q14,
    const float* inv_len,
    const float* abd_mean,
    const float* abd_var,
    const Mb2GraphParams* p,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t* out_nbr,
    uint32_t* out_score,
    uint16_t* out_ptnf,
    uint32_t* out_deg,
    uint16_t* out_best_tnf
);

void mb2_knn_rows_avx512(
    const int16_t* tnf_q14,
    const float* inv_len,
    const float* abd_mean,
    const float* abd_var,
    const Mb2GraphParams* p,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t* out_nbr,
    uint32_t* out_score,
    uint16_t* out_ptnf,
    uint32_t* out_deg,
    uint16_t* out_best_tnf
);

/* Score a single pair exactly (used for unit tests and recruitment). */
void mb2_score_pair_ref(
    const int16_t* tnf_a,
    const int16_t* tnf_b,
    float inv_len_a,
    float inv_len_b,
    const float* mean_a,
    const float* var_a,
    const float* mean_b,
    const float* var_b,
    uint32_t n_samples,
    float min_cv,
    float w_abd,
    float* out_p_tnf,
    float* out_p_abd,
    uint32_t* out_score_u32
);

#ifdef __cplusplus
}
#endif

#endif /* MB2_SIMD_H */
