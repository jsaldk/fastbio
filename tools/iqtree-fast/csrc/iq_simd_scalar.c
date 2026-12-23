#include "iq_simd.h"
#include <math.h>
#include <string.h>

static inline void child_vec_scalar(
    int32_t m, const double *pt_c,
    const double *clv_c_s, uint8_t tip_st, uint32_t tip_mk, uint32_t full_mask,
    double *out
) {
    if (clv_c_s != NULL) {
        for (int32_t i = 0; i < m; ++i) out[i] = 0.0;
        for (int32_t j = 0; j < m; ++j) {
            double cj = clv_c_s[j];
            const double *col = pt_c + (size_t)j * (size_t)m;
            for (int32_t i = 0; i < m; ++i) {
                out[i] = fma(cj, col[i], out[i]);
            }
        }
    } else if (tip_st < (uint8_t)m) {
        const double *col = pt_c + (size_t)tip_st * (size_t)m;
        for (int32_t i = 0; i < m; ++i) out[i] = col[i];
    } else if ((tip_mk & full_mask) == full_mask) {
        for (int32_t i = 0; i < m; ++i) out[i] = 1.0;
    } else {
        for (int32_t i = 0; i < m; ++i) out[i] = 0.0;
        uint32_t mk = tip_mk & full_mask;
        for (int32_t j = 0; j < m; ++j) {
            if ((mk >> j) & 1u) {
                const double *col = pt_c + (size_t)j * (size_t)m;
                for (int32_t i = 0; i < m; ++i) out[i] += col[i];
            }
        }
    }
}

void iq_prune_scalar(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt_l, const double *clv_l, const int32_t *exp_l,
    const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *pt_r, const double *clv_r, const int32_t *exp_r,
    const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *clv_out, int32_t *exp_out
) {
    const uint32_t full_mask = (m == 32) ? 0xFFFFFFFFu : ((1u << m) - 1u);
    const size_t stride_c = (size_t)s_total * (size_t)m;
    const size_t mat_stride = (size_t)m * (size_t)m;
    double vl[24], vr[24];

    for (int32_t s = s_start; s < s_end; ++s) {
        double max_v = 0.0;
        uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
        uint32_t mkl = tip_mk_l ? tip_mk_l[s] : full_mask;
        uint8_t str = tip_st_r ? tip_st_r[s] : 255;
        uint32_t mkr = tip_mk_r ? tip_mk_r[s] : full_mask;

        for (int32_t c = 0; c < k; ++c) {
            const double *cl = clv_l ? (clv_l + (size_t)c * stride_c + (size_t)s * (size_t)m) : NULL;
            const double *cr = clv_r ? (clv_r + (size_t)c * stride_c + (size_t)s * (size_t)m) : NULL;
            child_vec_scalar(m, pt_l + (size_t)c * mat_stride, cl, stl, mkl, full_mask, vl);
            child_vec_scalar(m, pt_r + (size_t)c * mat_stride, cr, str, mkr, full_mask, vr);
            double *dst = clv_out + (size_t)c * stride_c + (size_t)s * (size_t)m;
            for (int32_t i = 0; i < m; ++i) {
                double v = vl[i] * vr[i];
                dst[i] = v;
                if (v > max_v) max_v = v;
            }
        }
        int32_t e = (exp_l ? exp_l[s] : 0) + (exp_r ? exp_r[s] : 0);
        while (max_v > 0.0 && max_v < IQ_SCALE_THRESH) {
            for (int32_t c = 0; c < k; ++c) {
                double *dst = clv_out + (size_t)c * stride_c + (size_t)s * (size_t)m;
                for (int32_t i = 0; i < m; ++i) dst[i] *= IQ_SCALE_UP;
            }
            max_v *= IQ_SCALE_UP;
            e += 1;
        }
        exp_out[s] = e;
    }
}

void iq_branch_eval_scalar(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt0, const double *pt1, const double *pt2,
    const double *pi, const double *cat_w, double p_inv,
    const double *invar_lh,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
) {
    const uint32_t full_mask = (m == 32) ? 0xFFFFFFFFu : ((1u << m) - 1u);
    const size_t stride_c = (size_t)s_total * (size_t)m;
    const size_t mat_stride = (size_t)m * (size_t)m;
    double v0[24], v1[24], v2[24];

    for (int32_t s = s_start; s < s_end; ++s) {
        uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
        uint32_t mkl = tip_mk_l ? tip_mk_l[s] : full_mask;
        uint8_t str = tip_st_r ? tip_st_r[s] : 255;
        uint32_t mkr = tip_mk_r ? tip_mk_r[s] : full_mask;

        double l_var = 0.0, d1_var = 0.0, d2_var = 0.0;
        for (int32_t c = 0; c < k; ++c) {
            const double *cr = clv_r ? (clv_r + (size_t)c * stride_c + (size_t)s * (size_t)m) : NULL;
            child_vec_scalar(m, pt0 + (size_t)c * mat_stride, cr, str, mkr, full_mask, v0);
            if (compute_derivs) {
                if (cr != NULL || str < (uint8_t)m || (mkr & full_mask) != full_mask) {
                    child_vec_scalar(m, pt1 + (size_t)c * mat_stride, cr, str, mkr, full_mask, v1);
                    child_vec_scalar(m, pt2 + (size_t)c * mat_stride, cr, str, mkr, full_mask, v2);
                } else {
                    for (int32_t i = 0; i < m; ++i) { v1[i] = 0.0; v2[i] = 0.0; }
                }
            }
            double lc = 0.0, d1c = 0.0, d2c = 0.0;
            if (clv_l != NULL) {
                const double *cl = clv_l + (size_t)c * stride_c + (size_t)s * (size_t)m;
                for (int32_t i = 0; i < m; ++i) {
                    double w = pi[i] * cl[i];
                    lc = fma(w, v0[i], lc);
                    if (compute_derivs) {
                        d1c = fma(w, v1[i], d1c);
                        d2c = fma(w, v2[i], d2c);
                    }
                }
            } else if (stl < (uint8_t)m) {
                double w = pi[stl];
                lc = w * v0[stl];
                if (compute_derivs) {
                    d1c = w * v1[stl];
                    d2c = w * v2[stl];
                }
            } else {
                uint32_t mk = mkl & full_mask;
                for (int32_t i = 0; i < m; ++i) {
                    if ((mk >> i) & 1u) {
                        double w = pi[i];
                        lc = fma(w, v0[i], lc);
                        if (compute_derivs) {
                            d1c = fma(w, v1[i], d1c);
                            d2c = fma(w, v2[i], d2c);
                        }
                    }
                }
            }
            double cw = cat_w[c];
            l_var = fma(cw, lc, l_var);
            if (compute_derivs) {
                d1_var = fma(cw, d1c, d1_var);
                d2_var = fma(cw, d2c, d2_var);
            }
        }

        int32_t e = (exp_l ? exp_l[s] : 0) + (exp_r ? exp_r[s] : 0);
        double inv_term = (p_inv > 0.0 && invar_lh != NULL) ? (p_inv * invar_lh[s]) : 0.0;
        if (inv_term > 0.0) {
            double scale_down = (e == 0) ? 1.0 : ldexp(1.0, -256 * e);
            double lv_real = l_var * scale_down;
            double total = inv_term + lv_real;
            if (total < 1e-300) total = 1e-300;
            out_site_lnl[s] = log(total);
            if (compute_derivs) {
                double d1r = (d1_var * scale_down) / total;
                double d2r = (d2_var * scale_down) / total - d1r * d1r;
                out_site_d1[s] = d1r;
                out_site_d2[s] = d2r;
            }
        } else {
            double lv = (l_var > 1e-300) ? l_var : 1e-300;
            out_site_lnl[s] = log(lv) - (double)e * IQ_SCALE_LN;
            if (compute_derivs) {
                double inv_lv = 1.0 / lv;
                double d1r = d1_var * inv_lv;
                double d2r = d2_var * inv_lv - d1r * d1r;
                out_site_d1[s] = d1r;
                out_site_d2[s] = d2r;
            }
        }
    }
}

void iq_branch_prep_scalar(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pi_u, const double *uinv_t,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *eigen_c, int32_t *edge_exp
) {
    const uint32_t full_mask = (m == 32) ? 0xFFFFFFFFu : ((1u << m) - 1u);
    const size_t stride_c = (size_t)s_total * (size_t)m;
    const size_t km = (size_t)k * (size_t)m;
    double vl[24], vr[24];

    for (int32_t s = s_start; s < s_end; ++s) {
        uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
        uint32_t mkl = tip_mk_l ? tip_mk_l[s] : full_mask;
        uint8_t str = tip_st_r ? tip_st_r[s] : 255;
        uint32_t mkr = tip_mk_r ? tip_mk_r[s] : full_mask;
        edge_exp[s] = (exp_l ? exp_l[s] : 0) + (exp_r ? exp_r[s] : 0);

        for (int32_t c = 0; c < k; ++c) {
            const double *cl = clv_l ? (clv_l + (size_t)c * stride_c + (size_t)s * (size_t)m) : NULL;
            const double *cr = clv_r ? (clv_r + (size_t)c * stride_c + (size_t)s * (size_t)m) : NULL;
            // Left projection: sum_i clv_l[i] * pi_u[i * m + l]
            if (cl != NULL) {
                for (int32_t l = 0; l < m; ++l) vl[l] = 0.0;
                for (int32_t i = 0; i < m; ++i) {
                    double ci = cl[i];
                    const double *row = pi_u + (size_t)i * (size_t)m;
                    for (int32_t l = 0; l < m; ++l) vl[l] = fma(ci, row[l], vl[l]);
                }
            } else if (stl < (uint8_t)m) {
                const double *row = pi_u + (size_t)stl * (size_t)m;
                for (int32_t l = 0; l < m; ++l) vl[l] = row[l];
            } else {
                for (int32_t l = 0; l < m; ++l) vl[l] = 0.0;
                uint32_t mk = mkl & full_mask;
                for (int32_t i = 0; i < m; ++i) {
                    if ((mk >> i) & 1u) {
                        const double *row = pi_u + (size_t)i * (size_t)m;
                        for (int32_t l = 0; l < m; ++l) vl[l] += row[l];
                    }
                }
            }

            // Right projection: sum_j clv_r[j] * uinv_t[j * m + l]
            if (cr != NULL) {
                for (int32_t l = 0; l < m; ++l) vr[l] = 0.0;
                for (int32_t j = 0; j < m; ++j) {
                    double cj = cr[j];
                    const double *row = uinv_t + (size_t)j * (size_t)m;
                    for (int32_t l = 0; l < m; ++l) vr[l] = fma(cj, row[l], vr[l]);
                }
            } else if (str < (uint8_t)m) {
                const double *row = uinv_t + (size_t)str * (size_t)m;
                for (int32_t l = 0; l < m; ++l) vr[l] = row[l];
            } else {
                for (int32_t l = 0; l < m; ++l) vr[l] = 0.0;
                uint32_t mk = mkr & full_mask;
                for (int32_t j = 0; j < m; ++j) {
                    if ((mk >> j) & 1u) {
                        const double *row = uinv_t + (size_t)j * (size_t)m;
                        for (int32_t l = 0; l < m; ++l) vr[l] += row[l];
                    }
                }
            }

            double *dst = eigen_c + (size_t)s * km + (size_t)c * (size_t)m;
            for (int32_t l = 0; l < m; ++l) dst[l] = vl[l] * vr[l];
        }
    }
}

void iq_branch_eval_eigen_scalar(
    int32_t km, int32_t s_start, int32_t s_end,
    const double *eigen_c, const int32_t *edge_exp,
    const double *e0, const double *e1, const double *e2,
    double p_inv, const double *invar_lh,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
) {
    for (int32_t s = s_start; s < s_end; ++s) {
        const double *ec = eigen_c + (size_t)s * (size_t)km;
        double l_var = 0.0, d1_var = 0.0, d2_var = 0.0;
        if (compute_derivs) {
            for (int32_t i = 0; i < km; ++i) {
                double c = ec[i];
                l_var = fma(c, e0[i], l_var);
                d1_var = fma(c, e1[i], d1_var);
                d2_var = fma(c, e2[i], d2_var);
            }
        } else {
            for (int32_t i = 0; i < km; ++i) {
                l_var = fma(ec[i], e0[i], l_var);
            }
        }
        int32_t e = edge_exp[s];
        double inv_term = (p_inv > 0.0 && invar_lh != NULL) ? (p_inv * invar_lh[s]) : 0.0;
        if (inv_term > 0.0) {
            double scale_down = (e == 0) ? 1.0 : ldexp(1.0, -256 * e);
            double total = inv_term + l_var * scale_down;
            if (total < 1e-300) total = 1e-300;
            out_site_lnl[s] = log(total);
            if (compute_derivs) {
                double d1r = (d1_var * scale_down) / total;
                out_site_d1[s] = d1r;
                out_site_d2[s] = (d2_var * scale_down) / total - d1r * d1r;
            }
        } else {
            double lv = (l_var > 1e-300) ? l_var : 1e-300;
            out_site_lnl[s] = log(lv) - (double)e * IQ_SCALE_LN;
            if (compute_derivs) {
                double inv_lv = 1.0 / lv;
                double d1r = d1_var * inv_lv;
                out_site_d1[s] = d1r;
                out_site_d2[s] = d2_var * inv_lv - d1r * d1r;
            }
        }
    }
}
