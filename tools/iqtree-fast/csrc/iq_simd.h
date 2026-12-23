#ifndef IQ_SIMD_H
#define IQ_SIMD_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Power-of-2 underflow scaling constants (exact in IEEE-754 double, zero mantissa loss)
#define IQ_SCALE_THRESH 8.636168555094445e-78   /* 2^-256 */
#define IQ_SCALE_UP     1.157920892373162e+77   /* 2^+256 */
#define IQ_SCALE_LN     177.4456782233459992108 /* 256 * ln(2) */

void iq_prune_scalar(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt_l, const double *clv_l, const int32_t *exp_l,
    const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *pt_r, const double *clv_r, const int32_t *exp_r,
    const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *clv_out, int32_t *exp_out
);

void iq_prune_avx2(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt_l, const double *clv_l, const int32_t *exp_l,
    const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *pt_r, const double *clv_r, const int32_t *exp_r,
    const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *clv_out, int32_t *exp_out
);

void iq_prune_avx512(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt_l, const double *clv_l, const int32_t *exp_l,
    const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *pt_r, const double *clv_r, const int32_t *exp_r,
    const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *clv_out, int32_t *exp_out
);

void iq_branch_eval_scalar(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt0, const double *pt1, const double *pt2,
    const double *pi, const double *cat_w, double p_inv,
    const double *invar_lh,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
);

void iq_branch_eval_avx2(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt0, const double *pt1, const double *pt2,
    const double *pi, const double *cat_w, double p_inv,
    const double *invar_lh,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
);

void iq_branch_eval_avx512(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt0, const double *pt1, const double *pt2,
    const double *pi, const double *cat_w, double p_inv,
    const double *invar_lh,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
);

/*
 * Eigen-space branch precomputation:
 *   pi_u[i * M + l]   = pi[i] * U[i][l]
 *   uinv_t[j * M + l] = U_inv[l][j]
 * Produces eigen_c[(s * K + c) * M + l] = (sum_i clv_l[i] * pi_u[i][l]) * (sum_j clv_r[j] * uinv_t[j][l])
 * and edge_exp[s] = exp_l[s] + exp_r[s].
 */
void iq_branch_prep_scalar(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pi_u, const double *uinv_t,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *eigen_c, int32_t *edge_exp
);

void iq_branch_prep_avx2(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pi_u, const double *uinv_t,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *eigen_c, int32_t *edge_exp
);

void iq_branch_prep_avx512(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pi_u, const double *uinv_t,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *eigen_c, int32_t *edge_exp
);

/*
 * Fast O(K*M) per-site eigen-space branch likelihood + 1st/2nd derivatives:
 *   e0[c * M + l] = cat_w[c] * exp(eval[l] * r_c * t)
 *   e1[c * M + l] = e0[c * M + l] * (eval[l] * r_c)
 *   e2[c * M + l] = e1[c * M + l] * (eval[l] * r_c)
 */
void iq_branch_eval_eigen_scalar(
    int32_t km, int32_t s_start, int32_t s_end,
    const double *eigen_c, const int32_t *edge_exp,
    const double *e0, const double *e1, const double *e2,
    double p_inv, const double *invar_lh,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
);

void iq_branch_eval_eigen_avx2(
    int32_t km, int32_t s_start, int32_t s_end,
    const double *eigen_c, const int32_t *edge_exp,
    const double *e0, const double *e1, const double *e2,
    double p_inv, const double *invar_lh,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
);

void iq_branch_eval_eigen_avx512(
    int32_t km, int32_t s_start, int32_t s_end,
    const double *eigen_c, const int32_t *edge_exp,
    const double *e0, const double *e1, const double *e2,
    double p_inv, const double *invar_lh,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
);

#ifdef __cplusplus
}
#endif

#endif /* IQ_SIMD_H */
