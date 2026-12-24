#include "raxml_simd.h"
#include "raxml_simd_common.h"

double raxml_exact_log_c(double x) {
    return raxml_exact_log_inline(x);
}

double raxml_exact_exp_c(double x) {
    return raxml_exact_exp_inline(x);
}

/* ---- DNA4 Scalar CLV ---- */
void raxml_clv_tt_dna4_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 4;
    for (int32_t p = p_start; p < p_end; p++) {
        const double *tl = tbl_l + ((int32_t)tip_l[p]) * rs;
        const double *tr = tbl_r + ((int32_t)tip_r[p]) * rs;
        double vmax = 0.0;
        for (int32_t k = 0; k < rs; k++) {
            double v = tl[k] * tr[k];
            out_clv[k * stride + p] = v;
            if (v > vmax) vmax = v;
        }
        if (vmax < RAXML_SCALE_THRESH && vmax > 0.0) {
            for (int32_t k = 0; k < rs; k++) {
                out_clv[k * stride + p] = out_clv[k * stride + p] * RAXML_SCALE_UP;
            }
            out_scale[p] = 1;
        } else {
            out_scale[p] = 0;
        }
    }
}

void raxml_clv_ti_dna4_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 4;
    for (int32_t p = p_start; p < p_end; p++) {
        const double *tl = tbl_l + ((int32_t)tip_l[p]) * rs;
        double vmax = 0.0;
        for (int32_t r = 0; r < R; r++) {
            const double *pm = pr + r * 16;
            const double b0 = clv_r[(r * 4 + 0) * stride + p];
            const double b1 = clv_r[(r * 4 + 1) * stride + p];
            const double b2 = clv_r[(r * 4 + 2) * stride + p];
            const double b3 = clv_r[(r * 4 + 3) * stride + p];
            for (int32_t s = 0; s < 4; s++) {
                const double *row = pm + s * 4;
                double acc = ((row[0] * b0) + (row[1] * b1)) + ((row[2] * b2) + (row[3] * b3));
                double v = tl[r * 4 + s] * acc;
                out_clv[(r * 4 + s) * stride + p] = v;
                if (v > vmax) vmax = v;
            }
        }
        int32_t sc = sc_r[p];
        if (vmax < RAXML_SCALE_THRESH && vmax > 0.0) {
            for (int32_t k = 0; k < rs; k++) {
                out_clv[k * stride + p] = out_clv[k * stride + p] * RAXML_SCALE_UP;
            }
            sc += 1;
        }
        out_scale[p] = sc;
    }
}

void raxml_clv_ii_dna4_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 4;
    for (int32_t p = p_start; p < p_end; p++) {
        double vmax = 0.0;
        for (int32_t r = 0; r < R; r++) {
            const double *pml = pl + r * 16;
            const double *pmr = pr + r * 16;
            const double a0 = clv_l[(r * 4 + 0) * stride + p];
            const double a1 = clv_l[(r * 4 + 1) * stride + p];
            const double a2 = clv_l[(r * 4 + 2) * stride + p];
            const double a3 = clv_l[(r * 4 + 3) * stride + p];
            const double b0 = clv_r[(r * 4 + 0) * stride + p];
            const double b1 = clv_r[(r * 4 + 1) * stride + p];
            const double b2 = clv_r[(r * 4 + 2) * stride + p];
            const double b3 = clv_r[(r * 4 + 3) * stride + p];
            for (int32_t s = 0; s < 4; s++) {
                const double *rl = pml + s * 4;
                const double *rr = pmr + s * 4;
                double lv = ((rl[0] * a0) + (rl[1] * a1)) + ((rl[2] * a2) + (rl[3] * a3));
                double rv = ((rr[0] * b0) + (rr[1] * b1)) + ((rr[2] * b2) + (rr[3] * b3));
                double v = lv * rv;
                out_clv[(r * 4 + s) * stride + p] = v;
                if (v > vmax) vmax = v;
            }
        }
        int32_t sc = sc_l[p] + sc_r[p];
        if (vmax < RAXML_SCALE_THRESH && vmax > 0.0) {
            for (int32_t k = 0; k < rs; k++) {
                out_clv[k * stride + p] = out_clv[k * stride + p] * RAXML_SCALE_UP;
            }
            sc += 1;
        }
        out_scale[p] = sc;
    }
}

/* ---- AA20 Scalar CLV ---- */
void raxml_clv_tt_aa20_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 20;
    for (int32_t p = p_start; p < p_end; p++) {
        const double *tl = tbl_l + ((int32_t)tip_l[p]) * rs;
        const double *tr = tbl_r + ((int32_t)tip_r[p]) * rs;
        double vmax = 0.0;
        for (int32_t k = 0; k < rs; k++) {
            double v = tl[k] * tr[k];
            out_clv[k * stride + p] = v;
            if (v > vmax) vmax = v;
        }
        if (vmax < RAXML_SCALE_THRESH && vmax > 0.0) {
            for (int32_t k = 0; k < rs; k++) {
                out_clv[k * stride + p] = out_clv[k * stride + p] * RAXML_SCALE_UP;
            }
            out_scale[p] = 1;
        } else {
            out_scale[p] = 0;
        }
    }
}

void raxml_clv_ti_aa20_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 20;
    for (int32_t p = p_start; p < p_end; p++) {
        const double *tl = tbl_l + ((int32_t)tip_l[p]) * rs;
        double vmax = 0.0;
        for (int32_t r = 0; r < R; r++) {
            const double *pm = pr + r * 400;
            double bv[20];
            for (int32_t j = 0; j < 20; j++) {
                bv[j] = clv_r[(r * 20 + j) * stride + p];
            }
            for (int32_t s = 0; s < 20; s++) {
                const double *row = pm + s * 20;
                double acc = 0.0;
                for (int32_t j = 0; j < 20; j++) {
                    acc = acc + (row[j] * bv[j]);
                }
                double v = tl[r * 20 + s] * acc;
                out_clv[(r * 20 + s) * stride + p] = v;
                if (v > vmax) vmax = v;
            }
        }
        int32_t sc = sc_r[p];
        if (vmax < RAXML_SCALE_THRESH && vmax > 0.0) {
            for (int32_t k = 0; k < rs; k++) {
                out_clv[k * stride + p] = out_clv[k * stride + p] * RAXML_SCALE_UP;
            }
            sc += 1;
        }
        out_scale[p] = sc;
    }
}

void raxml_clv_ii_aa20_scalar(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 20;
    for (int32_t p = p_start; p < p_end; p++) {
        double vmax = 0.0;
        for (int32_t r = 0; r < R; r++) {
            const double *pml = pl + r * 400;
            const double *pmr = pr + r * 400;
            double av[20], bv[20];
            for (int32_t j = 0; j < 20; j++) {
                av[j] = clv_l[(r * 20 + j) * stride + p];
                bv[j] = clv_r[(r * 20 + j) * stride + p];
            }
            for (int32_t s = 0; s < 20; s++) {
                const double *rl = pml + s * 20;
                const double *rr = pmr + s * 20;
                double lv = 0.0, rv = 0.0;
                for (int32_t j = 0; j < 20; j++) {
                    lv = lv + (rl[j] * av[j]);
                    rv = rv + (rr[j] * bv[j]);
                }
                double v = lv * rv;
                out_clv[(r * 20 + s) * stride + p] = v;
                if (v > vmax) vmax = v;
            }
        }
        int32_t sc = sc_l[p] + sc_r[p];
        if (vmax < RAXML_SCALE_THRESH && vmax > 0.0) {
            for (int32_t k = 0; k < rs; k++) {
                out_clv[k * stride + p] = out_clv[k * stride + p] * RAXML_SCALE_UP;
            }
            sc += 1;
        }
        out_scale[p] = sc;
    }
}

/* ---- Spectral projection & eval (Scalar) ---- */
/* w_mat is stored row-major [m * S + j] = W^T[m, j] = sqrt(pi_j) * V[j, m] */
void raxml_spec_ti_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *w_tip,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale)
{
    for (int32_t p = p_start; p < p_end; p++) {
        const double *xl = w_tip + ((int32_t)tip_l[p]) * S;
        out_scale[p] = sc_r[p];
        for (int32_t r = 0; r < R; r++) {
            double bv[20];
            for (int32_t j = 0; j < S; j++) {
                bv[j] = clv_r[(r * S + j) * stride + p];
            }
            for (int32_t m = 0; m < S; m++) {
                const double *wm = w_mat + m * S;
                double yr = 0.0;
                for (int32_t j = 0; j < S; j++) {
                    yr = yr + (wm[j] * bv[j]);
                }
                out_z[(r * S + m) * stride + p] = xl[m] * yr;
            }
        }
    }
}

void raxml_spec_ii_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale)
{
    for (int32_t p = p_start; p < p_end; p++) {
        out_scale[p] = sc_l[p] + sc_r[p];
        for (int32_t r = 0; r < R; r++) {
            double av[20], bv[20];
            for (int32_t j = 0; j < S; j++) {
                av[j] = clv_l[(r * S + j) * stride + p];
                bv[j] = clv_r[(r * S + j) * stride + p];
            }
            for (int32_t m = 0; m < S; m++) {
                const double *wm = w_mat + m * S;
                double xl = 0.0, yr = 0.0;
                for (int32_t j = 0; j < S; j++) {
                    xl = xl + (wm[j] * av[j]);
                    yr = yr + (wm[j] * bv[j]);
                }
                out_z[(r * S + m) * stride + p] = xl * yr;
            }
        }
    }
}

void raxml_spec_eval_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *z_buf, const int32_t *sc_tot,
    const double *weights, const double *invar_pi, double pinv,
    const double *e0, const double *e1, const double *e2,
    int32_t compute_derivs,
    double *chunk_lnl, double *chunk_dl, double *chunk_d2l)
{
    const double inv_r = 1.0 / (double)R;
    for (int32_t c_start = p_start; c_start < p_end; c_start += RAXML_CHUNK) {
        int32_t c_idx = c_start / RAXML_CHUNK;
        int32_t c_end = c_start + RAXML_CHUNK;
        if (c_end > p_end) c_end = p_end;
        double a_lnl[64], a_dl[64], a_d2l[64];
        for (int32_t i = 0; i < 64; i++) {
            a_lnl[i] = 0.0;
            a_dl[i] = 0.0;
            a_d2l[i] = 0.0;
        }
        for (int32_t p = c_start; p < c_end; p++) {
            if (weights[p] == 0.0) continue;
            double l_sum = 0.0, dl_sum = 0.0, d2l_sum = 0.0;
            if (compute_derivs) {
                for (int32_t r = 0; r < R; r++) {
                    double lr = 0.0, d1r = 0.0, d2r = 0.0;
                    const double *er0 = e0 + r * S;
                    const double *er1 = e1 + r * S;
                    const double *er2 = e2 + r * S;
                    for (int32_t m = 0; m < S; m++) {
                        double z = z_buf[(r * S + m) * stride + p];
                        lr  = lr  + (z * er0[m]);
                        d1r = d1r + (z * er1[m]);
                        d2r = d2r + (z * er2[m]);
                    }
                    l_sum   = l_sum   + lr;
                    dl_sum  = dl_sum  + d1r;
                    d2l_sum = d2l_sum + d2r;
                }
            } else {
                for (int32_t r = 0; r < R; r++) {
                    double lr = 0.0;
                    const double *er0 = e0 + r * S;
                    for (int32_t m = 0; m < S; m++) {
                        double z = z_buf[(r * S + m) * stride + p];
                        lr = lr + (z * er0[m]);
                    }
                    l_sum = l_sum + lr;
                }
            }
            int32_t lane = p - c_start;
            raxml_site_combine(
                l_sum * inv_r, dl_sum * inv_r, d2l_sum * inv_r,
                sc_tot[p], weights[p], invar_pi ? invar_pi[p] : 0.0, pinv,
                compute_derivs,
                &a_lnl[lane], &a_dl[lane], &a_d2l[lane]);
        }
        chunk_lnl[c_idx] = raxml_reduce64_tree(a_lnl);
        if (compute_derivs) {
            chunk_dl[c_idx] = raxml_reduce64_tree(a_dl);
            chunk_d2l[c_idx] = raxml_reduce64_tree(a_d2l);
        }
    }
}

void raxml_build_qs_tip_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_s, const double *tbl_s, const double *pi,
    double *out_qs, int32_t *out_sc_s)
{
    const int32_t rs = R * S;
    for (int32_t p = p_start; p < p_end; p++) {
        const double *ts = tbl_s + ((int32_t)tip_s[p]) * rs;
        out_sc_s[p] = 0;
        for (int32_t r = 0; r < R; r++) {
            for (int32_t s = 0; s < S; s++) {
                out_qs[(r * S + s) * stride + p] = pi[s] * ts[r * S + s];
            }
        }
    }
}

void raxml_build_qs_inn_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_s, const int32_t *sc_s, const double *ps, const double *pi,
    double *out_qs, int32_t *out_sc_s)
{
    const int32_t ss = S * S;
    for (int32_t p = p_start; p < p_end; p++) {
        out_sc_s[p] = sc_s[p];
        for (int32_t r = 0; r < R; r++) {
            const double *pm = ps + r * ss;
            double sv[20];
            for (int32_t j = 0; j < S; j++) sv[j] = clv_s[(r * S + j) * stride + p];
            for (int32_t s = 0; s < S; s++) {
                const double *row = pm + s * S;
                double acc = 0.0;
                if (S == 4) {
                    acc = ((row[0] * sv[0]) + (row[1] * sv[1])) + ((row[2] * sv[2]) + (row[3] * sv[3]));
                } else {
                    for (int32_t j = 0; j < S; j++) acc = acc + (row[j] * sv[j]);
                }
                out_qs[(r * S + s) * stride + p] = pi[s] * acc;
            }
        }
    }
}

void raxml_spr_screen_scalar(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    int32_t is_tip_a, const uint8_t *tip_a, const double *clv_a, const int32_t *sc_a,
    int32_t is_tip_b, const uint8_t *tip_b, const double *clv_b, const int32_t *sc_b,
    const double *p_half, const double *tbl_half,
    const double *qs_buf, const int32_t *sc_s,
    const double *weights, const double *invar_pi, double pinv,
    double *chunk_lnl)
{
    const int32_t rs = R * S;
    const int32_t ss = S * S;
    const double inv_r = 1.0 / (double)R;
    for (int32_t c_start = p_start; c_start < p_end; c_start += RAXML_CHUNK) {
        int32_t c_idx = c_start / RAXML_CHUNK;
        int32_t c_end = c_start + RAXML_CHUNK;
        if (c_end > p_end) c_end = p_end;
        double a_lnl[64];
        for (int32_t i = 0; i < 64; i++) a_lnl[i] = 0.0;

        for (int32_t p = c_start; p < c_end; p++) {
            double w = weights[p];
            if (w == 0.0) continue;
            int32_t sc = sc_s[p] + (is_tip_a ? 0 : sc_a[p]) + (is_tip_b ? 0 : sc_b[p]);
            double l_sum = 0.0;
            const double *ta = is_tip_a ? (tbl_half + ((int32_t)tip_a[p]) * rs) : NULL;
            const double *tb = is_tip_b ? (tbl_half + ((int32_t)tip_b[p]) * rs) : NULL;

            for (int32_t r = 0; r < R; r++) {
                const double *pm = p_half + r * ss;
                double av[20], bv[20];
                if (!is_tip_a) {
                    for (int32_t j = 0; j < S; j++) av[j] = clv_a[(r * S + j) * stride + p];
                }
                if (!is_tip_b) {
                    for (int32_t j = 0; j < S; j++) bv[j] = clv_b[(r * S + j) * stride + p];
                }
                double lr = 0.0;
                for (int32_t s = 0; s < S; s++) {
                    double lv, rv;
                    if (is_tip_a) {
                        lv = ta[r * S + s];
                    } else {
                        const double *row = pm + s * S;
                        if (S == 4) {
                            lv = ((row[0] * av[0]) + (row[1] * av[1])) + ((row[2] * av[2]) + (row[3] * av[3]));
                        } else {
                            lv = 0.0;
                            for (int32_t j = 0; j < S; j++) lv = lv + (row[j] * av[j]);
                        }
                    }
                    if (is_tip_b) {
                        rv = tb[r * S + s];
                    } else {
                        const double *row = pm + s * S;
                        if (S == 4) {
                            rv = ((row[0] * bv[0]) + (row[1] * bv[1])) + ((row[2] * bv[2]) + (row[3] * bv[3]));
                        } else {
                            rv = 0.0;
                            for (int32_t j = 0; j < S; j++) rv = rv + (row[j] * bv[j]);
                        }
                    }
                    double mid_v = lv * rv;
                    lr = lr + (qs_buf[(r * S + s) * stride + p] * mid_v);
                }
                l_sum = l_sum + lr;
            }
            double o_dl = 0.0, o_d2l = 0.0;
            raxml_site_combine(
                l_sum * inv_r, 0.0, 0.0,
                sc, w, invar_pi ? invar_pi[p] : 0.0, pinv,
                0, &a_lnl[p - c_start], &o_dl, &o_d2l);
        }
        chunk_lnl[c_idx] = raxml_reduce64_tree(a_lnl);
    }
}
