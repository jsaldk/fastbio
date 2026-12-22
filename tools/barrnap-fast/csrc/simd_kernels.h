#ifndef BARRNAP_SIMD_KERNELS_H
#define BARRNAP_SIMD_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact 1-step signed-int8 diagonal SSV scan.
 * seq_pad has length >= num_diags + M + 64.
 * lut1 has length M * 16 bytes (16-byte aligned), where for each state k:
 *   lut1[k*16 + 0..3] = signed delta for A, C, G, T (bias_b - sbv)
 *   lut1[k*16 + 4]    = 0 (N / degenerate)
 *   lut1[k*16 + 5]    = -128 (out-of-bounds sentinel; resets dp to -128)
 * Appends hitting diagonal indices (relative to d_offset) to hit_diags up to max_hits.
 * Returns total number of hits found (may exceed max_hits if truncated).
 */
int32_t barrnap_ssv1_scalar(
    const uint8_t *seq_pad,
    int32_t d_start,
    int32_t d_end,
    const int8_t *lut1,
    int32_t m_len,
    int8_t thr_s,
    int32_t *hit_diags,
    int32_t max_hits
);

/* Exact-upper-bound 2-step dinucleotide signed-int8 diagonal SSV scan.
 * seq_di has length >= d_end + m_len + 64, encoding (b[p]<<2)|b[p+1] in 0..15.
 * lut2 has length (m_len/2) * 16 bytes (16-byte aligned), where for each pair j:
 *   lut2[j*16 + ab] = clamp(delta(2j, a) + delta(2j+1, b), -128, 127).
 * Caller guarantees no ambiguous/sentinel bases exist in [d_start .. d_end + m_len).
 */
int32_t barrnap_ssv2_scalar(
    const uint8_t *seq_di,
    int32_t d_start,
    int32_t d_end,
    const int8_t *lut2,
    int32_t n_pairs,
    int8_t thr_s,
    int32_t *hit_diags,
    int32_t max_hits
);

/* Exact striped i16 local Viterbi filter on a target window seq[0..len-1] (0..4).
 * Uses Farrar striping with vector width Q (Q = ceil(M/16) for AVX2, or scalar).
 * Returns max Viterbi score in i16 units (or INT32_MAX on overflow).
 */
int32_t barrnap_viterbi_scalar(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const int16_t *msc,      /* [5 * M] match emission scores */
    const int16_t *isc,      /* [5 * M] insert emission scores */
    const int16_t *tsc_mm,   /* [M] M[k-1]->M[k] */
    const int16_t *tsc_im,   /* [M] I[k-1]->M[k] */
    const int16_t *tsc_dm,   /* [M] D[k-1]->M[k] */
    const int16_t *tsc_bm,   /* [M] B->M[k] */
    const int16_t *tsc_mi,   /* [M] M[k]->I[k] */
    const int16_t *tsc_ii,   /* [M] I[k]->I[k] */
    const int16_t *tsc_md,   /* [M] M[k-1]->D[k] */
    const int16_t *tsc_dd,   /* [M] D[k-1]->D[k] */
    int16_t x_nb,
    int16_t x_nn,
    int16_t x_ec,
    int16_t x_ej,
    int16_t x_jj,
    int16_t x_jb,
    int16_t x_cc,
    int16_t x_ct,
    int16_t base_w,
    int16_t *scratch         /* 3 * M elements */
);

#if defined(__x86_64__) || defined(_M_X64)
int32_t barrnap_ssv1_avx2(
    const uint8_t *seq_pad,
    int32_t d_start,
    int32_t d_end,
    const int8_t *lut1,
    int32_t m_len,
    int8_t thr_s,
    int32_t *hit_diags,
    int32_t max_hits
);

int32_t barrnap_ssv2_avx2(
    const uint8_t *seq_di,
    int32_t d_start,
    int32_t d_end,
    const int8_t *lut2,
    int32_t n_pairs,
    int8_t thr_s,
    int32_t *hit_diags,
    int32_t max_hits
);

int32_t barrnap_ssv1_avx512(
    const uint8_t *seq_pad,
    int32_t d_start,
    int32_t d_end,
    const int8_t *lut1,
    int32_t m_len,
    int8_t thr_s,
    int32_t *hit_diags,
    int32_t max_hits
);

int32_t barrnap_ssv2_avx512(
    const uint8_t *seq_di,
    int32_t d_start,
    int32_t d_end,
    const int8_t *lut2,
    int32_t n_pairs,
    int8_t thr_s,
    int32_t *hit_diags,
    int32_t max_hits
);

/* Fast AVX2 striped 16-bit local Viterbi filter (16 lanes per YMM).
 * Q = (M + 15) / 16. All striped arrays have Q * 16 int16_t elements, 32-byte aligned.
 */
int32_t barrnap_viterbi_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t q_len,
    const int16_t *rw_msc,   /* [5 * Q * 16] */
    const int16_t *rw_isc,   /* [5 * Q * 16] */
    const int16_t *tw,       /* [8 * Q * 16]: mm, im, dm, bm, mi, ii, md, dd */
    int16_t x_nb,
    int16_t x_nn,
    int16_t x_ec,
    int16_t x_ej,
    int16_t x_jj,
    int16_t x_jb,
    int16_t x_cc,
    int16_t x_ct,
    int16_t base_w,
    int16_t *scratch         /* 3 * Q * 16 elements, 32-byte aligned */
);
#endif

/* Fast scaled f32 Forward + Backward for multihit envelope segmentation (low-memory).
 * Computes fwd_nats and fills pp_b[0..=len], pp_e[0..=len], pp_model[0..=len], pp_j[0..=len].
 * Enables FTZ+DAZ on x86_64 to prevent subnormal microcode stalls.
 */
double barrnap_fb_seg_scalar(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_ej,
    float t_jj,
    float t_jb,
    float t_cc,
    float t_ct,
    float *pp_b,
    float *pp_e,
    float *pp_model,
    float *pp_j
);

/* Fast scaled f32 Forward + Backward for isolated envelope rescoring.
 * Writes exact posteriors into out_pp_m[(len+1)*m], out_pp_i[(len+1)*m], out_pp_n[len+1], out_pp_c[len+1].
 * Returns fwd_nats (or -1e30 on failure).
 */
double barrnap_fb_env_scalar(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_cc,
    float t_ct,
    float *out_pp_m,
    float *out_pp_i,
    float *out_pp_n,
    float *out_pp_c,
    int32_t *out_row_lo,
    int32_t *out_row_hi
);

#if defined(__x86_64__) || defined(_M_X64)
double barrnap_fb_seg_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_ej,
    float t_jj,
    float t_jb,
    float t_cc,
    float t_ct,
    float *pp_b,
    float *pp_e,
    float *pp_model,
    float *pp_j
);

double barrnap_fb_env_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_cc,
    float t_ct,
    float *out_pp_m,
    float *out_pp_i,
    float *out_pp_n,
    float *out_pp_c,
    int32_t *out_row_lo,
    int32_t *out_row_hi
);
#endif

/* Fast C11 Optimal Expected Accuracy (OEA) DP + traceback.
 * Writes 0-based ali_start/ali_end and 1-based hmm_from/hmm_to.
 * Returns 1 if an alignment was found, 0 otherwise.
 */
int32_t barrnap_oea_scalar(
    int32_t seq_len,
    int32_t m_len,
    const float *pp_m,
    const float *pp_i,
    const float *pp_n,
    const float *pp_c,
    const int32_t *row_lo,
    const int32_t *row_hi,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    uint8_t *bp_scratch,
    int32_t *out_ali_start,
    int32_t *out_ali_end,
    int32_t *out_hmm_from,
    int32_t *out_hmm_to
);

/* Low-memory unihit Forward-only score (for exact unbiased raw score in ~1ms, zero L*M RAM). */
double barrnap_fwd_unihit_scalar(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_cc,
    float t_ct
);

#if defined(__x86_64__) || defined(_M_X64)
double barrnap_fwd_unihit_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_cc,
    float t_ct
);
#endif

/* Reusable per-worker scratch workspace for compact ragged-band Forward+Backward+OEA.
 * Eliminates repeated mmap/page-fault/munmap TLB shootdowns across threads.
 */
typedef struct BarrnapEnvBuf {
    float    *pp_m;
    float    *pp_i;
    uint8_t  *bp;
    size_t    cap_cells;

    float    *pp_n;
    float    *pp_c;
    float    *buf_sp;    /* 4 * (L + 1) */
    int32_t  *row_lo;
    int32_t  *row_hi;
    size_t   *row_off;
    uint32_t *e_best_k;
    uint8_t  *c_from_e;
    size_t    cap_L;

    float    *buf_dp;    /* 6 * M + 16 */
    float    *oea_dp;    /* 6 * M + 16 */
    size_t    cap_M;
} BarrnapEnvBuf;

void barrnap_env_buf_free(BarrnapEnvBuf *buf);
int  barrnap_env_buf_ensure_lm(BarrnapEnvBuf *buf, size_t L, size_t M);
int  barrnap_env_buf_ensure_cells(BarrnapEnvBuf *buf, size_t need_cells);

int32_t barrnap_oea_ragged_scalar(
    int32_t seq_len,
    int32_t m_len,
    BarrnapEnvBuf *buf,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    int32_t *out_ali_start,
    int32_t *out_ali_end,
    int32_t *out_hmm_from,
    int32_t *out_hmm_to
);

/* Fused compact ragged-band Forward+Backward+OEA using reusable per-worker BarrnapEnvBuf. */
double barrnap_env_fb_oea_scalar(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_cc,
    float t_ct,
    BarrnapEnvBuf *buf,
    int32_t *out_ali_start,
    int32_t *out_ali_end,
    int32_t *out_hmm_from,
    int32_t *out_hmm_to,
    int32_t *out_env_start,
    int32_t *out_env_end
);

#if defined(__x86_64__) || defined(_M_X64)
double barrnap_env_fb_oea_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_cc,
    float t_ct,
    BarrnapEnvBuf *buf,
    int32_t *out_ali_start,
    int32_t *out_ali_end,
    int32_t *out_hmm_from,
    int32_t *out_hmm_to,
    int32_t *out_env_start,
    int32_t *out_env_end
);
#endif

#ifdef __cplusplus
}
#endif

#endif /* BARRNAP_SIMD_KERNELS_H */
