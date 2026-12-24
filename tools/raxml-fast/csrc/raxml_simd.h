#ifndef RAXML_SIMD_H
#define RAXML_SIMD_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bit-exact IEEE-754 log/exp shared across Rust, C11 SIMD, and CUDA */
double raxml_exact_log_c(double x);
double raxml_exact_exp_c(double x);

/* ---- DNA (S = 4) CLV kernels ---- */
void raxml_clv_tt_dna4_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale);
void raxml_clv_tt_dna4_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale);
void raxml_clv_tt_dna4_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale);

void raxml_clv_ti_dna4_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);
void raxml_clv_ti_dna4_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);
void raxml_clv_ti_dna4_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);

void raxml_clv_ii_dna4_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);
void raxml_clv_ii_dna4_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);
void raxml_clv_ii_dna4_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);

/* ---- AA (S = 20) CLV kernels ---- */
void raxml_clv_tt_aa20_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale);
void raxml_clv_tt_aa20_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale);
void raxml_clv_tt_aa20_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale);

void raxml_clv_ti_aa20_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);
void raxml_clv_ti_aa20_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);
void raxml_clv_ti_aa20_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);

void raxml_clv_ii_aa20_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);
void raxml_clv_ii_aa20_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);
void raxml_clv_ii_aa20_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale);

/* ---- Spectral projection Z[r*S + m][p] = (W^T A)_m * (W^T B)_m ---- */
void raxml_spec_ti_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *w_tip,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale);
void raxml_spec_ti_avx2(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *w_tip,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale);
void raxml_spec_ti_avx512(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *w_tip,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale);

void raxml_spec_ii_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale);
void raxml_spec_ii_avx2(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale);
void raxml_spec_ii_avx512(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale);

/* ---- Spectral branch eval: given Z[r*S + m][p] and scale[p], compute chunked (lnL, dL, d2L) ----
 * e0[r*S + m] = exp(lambda_m * rate_r * t)
 * e1[r*S + m] = (lambda_m * rate_r) * e0
 * e2[r*S + m] = (lambda_m * rate_r)^2 * e0
 * invar_pi[p] = pi[invar_state[p]] if invariant else 0.0
 * Writes 1 value per 64-pattern chunk into chunk_lnl/dl/d2l[chunk_idx].
 */
void raxml_spec_eval_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *z_buf, const int32_t *sc_tot,
    const double *weights, const double *invar_pi, double pinv,
    const double *e0, const double *e1, const double *e2,
    int32_t compute_derivs,
    double *chunk_lnl, double *chunk_dl, double *chunk_d2l);
void raxml_spec_eval_avx2(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *z_buf, const int32_t *sc_tot,
    const double *weights, const double *invar_pi, double pinv,
    const double *e0, const double *e1, const double *e2,
    int32_t compute_derivs,
    double *chunk_lnl, double *chunk_dl, double *chunk_d2l);
void raxml_spec_eval_avx512(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *z_buf, const int32_t *sc_tot,
    const double *weights, const double *invar_pi, double pinv,
    const double *e0, const double *e1, const double *e2,
    int32_t compute_derivs,
    double *chunk_lnl, double *chunk_dl, double *chunk_d2l);

/* ---- Fused Zero-Z Q_S SPR Screening kernels (bit-exact across CPU scalar/AVX2/AVX512 & CUDA) ----
 * Step 1: Build Q_S[(r*S + s)*stride + p] = pi[s] * (P_S * clv_S)[r][s][p] (or pi[s] * tbl_S[tip_S[p]][r*S+s])
 * Step 2: Screen candidate edge (a, b) with p_half / tbl_half -> chunk_lnl[c_idx] with ZERO mid_clv / Z writes!
 */
void raxml_build_qs_tip_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_s, const double *tbl_s, const double *pi,
    double *out_qs, int32_t *out_sc_s);

void raxml_build_qs_inn_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_s, const int32_t *sc_s, const double *ps, const double *pi,
    double *out_qs, int32_t *out_sc_s);
void raxml_build_qs_inn_avx2(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_s, const int32_t *sc_s, const double *ps, const double *pi,
    double *out_qs, int32_t *out_sc_s);
void raxml_build_qs_inn_avx512(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_s, const int32_t *sc_s, const double *ps, const double *pi,
    double *out_qs, int32_t *out_sc_s);

void raxml_spr_screen_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    int32_t is_tip_a, const uint8_t *tip_a, const double *clv_a, const int32_t *sc_a,
    int32_t is_tip_b, const uint8_t *tip_b, const double *clv_b, const int32_t *sc_b,
    const double *p_half, const double *tbl_half,
    const double *qs_buf, const int32_t *sc_s,
    const double *weights, const double *invar_pi, double pinv,
    double *chunk_lnl);
void raxml_spr_screen_avx2(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    int32_t is_tip_a, const uint8_t *tip_a, const double *clv_a, const int32_t *sc_a,
    int32_t is_tip_b, const uint8_t *tip_b, const double *clv_b, const int32_t *sc_b,
    const double *p_half, const double *tbl_half,
    const double *qs_buf, const int32_t *sc_s,
    const double *weights, const double *invar_pi, double pinv,
    double *chunk_lnl);
void raxml_spr_screen_avx512(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    int32_t is_tip_a, const uint8_t *tip_a, const double *clv_a, const int32_t *sc_a,
    int32_t is_tip_b, const uint8_t *tip_b, const double *clv_b, const int32_t *sc_b,
    const double *p_half, const double *tbl_half,
    const double *qs_buf, const int32_t *sc_s,
    const double *weights, const double *invar_pi, double pinv,
    double *chunk_lnl);

#ifdef __cplusplus
}
#endif

#endif /* RAXML_SIMD_H */
