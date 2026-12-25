#include "iq_simd.h"
#include <immintrin.h>
#include <math.h>

static inline void child_vec_avx2_4(
    const double *pt_c, const double *clv_c_s, uint8_t tip_st, uint32_t tip_mk,
    __m256d *out
) {
    if (clv_c_s != NULL) {
        __m256d acc = _mm256_mul_pd(_mm256_set1_pd(clv_c_s[0]), _mm256_loadu_pd(pt_c));
        acc = _mm256_fmadd_pd(_mm256_set1_pd(clv_c_s[1]), _mm256_loadu_pd(pt_c + 4), acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(clv_c_s[2]), _mm256_loadu_pd(pt_c + 8), acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(clv_c_s[3]), _mm256_loadu_pd(pt_c + 12), acc);
        *out = acc;
    } else if (tip_st < 4u) {
        *out = _mm256_loadu_pd(pt_c + (size_t)tip_st * 4u);
    } else if ((tip_mk & 0xFu) == 0xFu) {
        *out = _mm256_set1_pd(1.0);
    } else {
        __m256d acc = _mm256_setzero_pd();
        for (int32_t j = 0; j < 4; ++j) {
            if ((tip_mk >> j) & 1u) {
                acc = _mm256_add_pd(acc, _mm256_loadu_pd(pt_c + (size_t)j * 4u));
            }
        }
        *out = acc;
    }
}

static inline void child_vec_avx2_20(
    const double *pt_c, const double *clv_c_s, uint8_t tip_st, uint32_t tip_mk,
    __m256d out[5]
) {
    if (clv_c_s != NULL) {
        __m256d c0 = _mm256_set1_pd(clv_c_s[0]);
        __m256d a0 = _mm256_mul_pd(c0, _mm256_loadu_pd(pt_c + 0));
        __m256d a1 = _mm256_mul_pd(c0, _mm256_loadu_pd(pt_c + 4));
        __m256d a2 = _mm256_mul_pd(c0, _mm256_loadu_pd(pt_c + 8));
        __m256d a3 = _mm256_mul_pd(c0, _mm256_loadu_pd(pt_c + 12));
        __m256d a4 = _mm256_mul_pd(c0, _mm256_loadu_pd(pt_c + 16));
        for (int32_t j = 1; j < 20; ++j) {
            __m256d cj = _mm256_set1_pd(clv_c_s[j]);
            const double *col = pt_c + (size_t)j * 20u;
            a0 = _mm256_fmadd_pd(cj, _mm256_loadu_pd(col + 0), a0);
            a1 = _mm256_fmadd_pd(cj, _mm256_loadu_pd(col + 4), a1);
            a2 = _mm256_fmadd_pd(cj, _mm256_loadu_pd(col + 8), a2);
            a3 = _mm256_fmadd_pd(cj, _mm256_loadu_pd(col + 12), a3);
            a4 = _mm256_fmadd_pd(cj, _mm256_loadu_pd(col + 16), a4);
        }
        out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3; out[4] = a4;
    } else if (tip_st < 20u) {
        const double *col = pt_c + (size_t)tip_st * 20u;
        out[0] = _mm256_loadu_pd(col + 0);
        out[1] = _mm256_loadu_pd(col + 4);
        out[2] = _mm256_loadu_pd(col + 8);
        out[3] = _mm256_loadu_pd(col + 12);
        out[4] = _mm256_loadu_pd(col + 16);
    } else if ((tip_mk & 0xFFFFFu) == 0xFFFFFu) {
        __m256d one = _mm256_set1_pd(1.0);
        out[0] = one; out[1] = one; out[2] = one; out[3] = one; out[4] = one;
    } else {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd(),
                a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd(),
                a4 = _mm256_setzero_pd();
        uint32_t mk = tip_mk & 0xFFFFFu;
        for (int32_t j = 0; j < 20; ++j) {
            if ((mk >> j) & 1u) {
                const double *col = pt_c + (size_t)j * 20u;
                a0 = _mm256_add_pd(a0, _mm256_loadu_pd(col + 0));
                a1 = _mm256_add_pd(a1, _mm256_loadu_pd(col + 4));
                a2 = _mm256_add_pd(a2, _mm256_loadu_pd(col + 8));
                a3 = _mm256_add_pd(a3, _mm256_loadu_pd(col + 12));
                a4 = _mm256_add_pd(a4, _mm256_loadu_pd(col + 16));
            }
        }
        out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3; out[4] = a4;
    }
}

static inline double hmax_avx2(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d m = _mm_max_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(m, m);
    return _mm_cvtsd_f64(_mm_max_sd(m, sh));
}

static inline double hsum_avx2(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, sh));
}

void iq_prune_avx2(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt_l, const double *clv_l, const int32_t *exp_l,
    const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *pt_r, const double *clv_r, const int32_t *exp_r,
    const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *clv_out, int32_t *exp_out
) {
    if (m != 4 && m != 20) {
        iq_prune_scalar(m, k, s_total, s_start, s_end, pt_l, clv_l, exp_l, tip_st_l, tip_mk_l,
                        pt_r, clv_r, exp_r, tip_st_r, tip_mk_r, clv_out, exp_out);
        return;
    }
    const size_t stride_c = (size_t)s_total * (size_t)m;
    const size_t mat_stride = (size_t)m * (size_t)m;
    const __m256d scale_up = _mm256_set1_pd(IQ_SCALE_UP);

    if (m == 4) {
        for (int32_t s = s_start; s < s_end; ++s) {
            uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
            uint32_t mkl = tip_mk_l ? tip_mk_l[s] : 0xFu;
            uint8_t str = tip_st_r ? tip_st_r[s] : 255;
            uint32_t mkr = tip_mk_r ? tip_mk_r[s] : 0xFu;
            __m256d vmax = _mm256_setzero_pd();
            for (int32_t c = 0; c < k; ++c) {
                const double *cl = clv_l ? (clv_l + (size_t)c * stride_c + (size_t)s * 4u) : NULL;
                const double *cr = clv_r ? (clv_r + (size_t)c * stride_c + (size_t)s * 4u) : NULL;
                __m256d vl, vr;
                child_vec_avx2_4(pt_l + (size_t)c * mat_stride, cl, stl, mkl, &vl);
                child_vec_avx2_4(pt_r + (size_t)c * mat_stride, cr, str, mkr, &vr);
                __m256d prod = _mm256_mul_pd(vl, vr);
                _mm256_storeu_pd(clv_out + (size_t)c * stride_c + (size_t)s * 4u, prod);
                vmax = _mm256_max_pd(vmax, prod);
            }
            double max_v = hmax_avx2(vmax);
            int32_t e = (exp_l ? exp_l[s] : 0) + (exp_r ? exp_r[s] : 0);
            while (max_v > 0.0 && max_v < IQ_SCALE_THRESH) {
                for (int32_t c = 0; c < k; ++c) {
                    double *dst = clv_out + (size_t)c * stride_c + (size_t)s * 4u;
                    _mm256_storeu_pd(dst, _mm256_mul_pd(_mm256_loadu_pd(dst), scale_up));
                }
                max_v *= IQ_SCALE_UP;
                e += 1;
            }
            exp_out[s] = e;
        }
    } else {
        for (int32_t s0 = s_start; s0 < s_end; s0 += 64) {
            int32_t s1 = s0 + 64;
            if (s1 > s_end) s1 = s_end;
            int32_t n = s1 - s0;
            double site_max[64];
            for (int32_t i = 0; i < n; ++i) site_max[i] = 0.0;
            for (int32_t c = 0; c < k; ++c) {
                const double *ptl_c = pt_l + (size_t)c * mat_stride;
                const double *ptr_c = pt_r + (size_t)c * mat_stride;
                const double *cl_base = clv_l ? (clv_l + (size_t)c * stride_c) : NULL;
                const double *cr_base = clv_r ? (clv_r + (size_t)c * stride_c) : NULL;
                double *out_base = clv_out + (size_t)c * stride_c;
                if (cl_base != NULL && cr_base != NULL) {
                    for (int32_t s = s0; s < s1; ++s) {
                        const double *cl = cl_base + (size_t)s * 20u;
                        const double *cr = cr_base + (size_t)s * 20u;
                        __m256d vl[5], vr[5];
                        child_vec_avx2_20(ptl_c, cl, 255, 0xFFFFFu, vl);
                        child_vec_avx2_20(ptr_c, cr, 255, 0xFFFFFu, vr);
                        double *dst = out_base + (size_t)s * 20u;
                        __m256d vmax = _mm256_setzero_pd();
                        for (int b = 0; b < 5; ++b) {
                            __m256d p = _mm256_mul_pd(vl[b], vr[b]);
                            _mm256_storeu_pd(dst + b * 4, p);
                            vmax = _mm256_max_pd(vmax, p);
                        }
                        double mv = hmax_avx2(vmax);
                        if (mv > site_max[s - s0]) site_max[s - s0] = mv;
                    }
                } else {
                    for (int32_t s = s0; s < s1; ++s) {
                        uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
                        uint32_t mkl = tip_mk_l ? tip_mk_l[s] : 0xFFFFFu;
                        uint8_t str = tip_st_r ? tip_st_r[s] : 255;
                        uint32_t mkr = tip_mk_r ? tip_mk_r[s] : 0xFFFFFu;
                        const double *cl = cl_base ? (cl_base + (size_t)s * 20u) : NULL;
                        const double *cr = cr_base ? (cr_base + (size_t)s * 20u) : NULL;
                        __m256d vl[5], vr[5];
                        child_vec_avx2_20(ptl_c, cl, stl, mkl, vl);
                        child_vec_avx2_20(ptr_c, cr, str, mkr, vr);
                        double *dst = out_base + (size_t)s * 20u;
                        __m256d vmax = _mm256_setzero_pd();
                        for (int b = 0; b < 5; ++b) {
                            __m256d p = _mm256_mul_pd(vl[b], vr[b]);
                            _mm256_storeu_pd(dst + b * 4, p);
                            vmax = _mm256_max_pd(vmax, p);
                        }
                        double mv = hmax_avx2(vmax);
                        if (mv > site_max[s - s0]) site_max[s - s0] = mv;
                    }
                }
            }
            for (int32_t s = s0; s < s1; ++s) {
                double max_v = site_max[s - s0];
                int32_t e = (exp_l ? exp_l[s] : 0) + (exp_r ? exp_r[s] : 0);
                while (max_v > 0.0 && max_v < IQ_SCALE_THRESH) {
                    for (int32_t c = 0; c < k; ++c) {
                        double *dst = clv_out + (size_t)c * stride_c + (size_t)s * 20u;
                        for (int b = 0; b < 5; ++b) {
                            _mm256_storeu_pd(dst + b * 4, _mm256_mul_pd(_mm256_loadu_pd(dst + b * 4), scale_up));
                        }
                    }
                    max_v *= IQ_SCALE_UP;
                    e += 1;
                }
                exp_out[s] = e;
            }
        }
    }
}

void iq_branch_eval_avx2(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt0, const double *pt1, const double *pt2,
    const double *pi, const double *cat_w, double p_inv,
    const double *invar_lh,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
) {
    if (m != 4 && m != 20) {
        iq_branch_eval_scalar(m, k, s_total, s_start, s_end, pt0, pt1, pt2, pi, cat_w, p_inv,
                              invar_lh, clv_l, exp_l, tip_st_l, tip_mk_l,
                              clv_r, exp_r, tip_st_r, tip_mk_r, compute_derivs,
                              out_site_lnl, out_site_d1, out_site_d2);
        return;
    }
    const size_t stride_c = (size_t)s_total * (size_t)m;
    const size_t mat_stride = (size_t)m * (size_t)m;

    if (m == 4) {
        __m256d vpi = _mm256_loadu_pd(pi);
        for (int32_t s = s_start; s < s_end; ++s) {
            uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
            uint32_t mkl = tip_mk_l ? tip_mk_l[s] : 0xFu;
            uint8_t str = tip_st_r ? tip_st_r[s] : 255;
            uint32_t mkr = tip_mk_r ? tip_mk_r[s] : 0xFu;
            double l_var = 0.0, d1_var = 0.0, d2_var = 0.0;
            for (int32_t c = 0; c < k; ++c) {
                const double *cr = clv_r ? (clv_r + (size_t)c * stride_c + (size_t)s * 4u) : NULL;
                __m256d v0, v1 = _mm256_setzero_pd(), v2 = _mm256_setzero_pd();
                child_vec_avx2_4(pt0 + (size_t)c * mat_stride, cr, str, mkr, &v0);
                if (compute_derivs && (cr != NULL || str < 4u || (mkr & 0xFu) != 0xFu)) {
                    child_vec_avx2_4(pt1 + (size_t)c * mat_stride, cr, str, mkr, &v1);
                    child_vec_avx2_4(pt2 + (size_t)c * mat_stride, cr, str, mkr, &v2);
                }
                __m256d w;
                if (clv_l != NULL) {
                    w = _mm256_mul_pd(vpi, _mm256_loadu_pd(clv_l + (size_t)c * stride_c + (size_t)s * 4u));
                } else if (stl < 4u) {
                    double tmp[4] = {0.0, 0.0, 0.0, 0.0};
                    tmp[stl] = pi[stl];
                    w = _mm256_loadu_pd(tmp);
                } else {
                    double tmp[4];
                    for (int i = 0; i < 4; ++i) tmp[i] = ((mkl >> i) & 1u) ? pi[i] : 0.0;
                    w = _mm256_loadu_pd(tmp);
                }
                double cw = cat_w[c];
                l_var = fma(cw, hsum_avx2(_mm256_mul_pd(w, v0)), l_var);
                if (compute_derivs) {
                    d1_var = fma(cw, hsum_avx2(_mm256_mul_pd(w, v1)), d1_var);
                    d2_var = fma(cw, hsum_avx2(_mm256_mul_pd(w, v2)), d2_var);
                }
            }
            int32_t e = (exp_l ? exp_l[s] : 0) + (exp_r ? exp_r[s] : 0);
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
    } else {
        __m256d vpi[5];
        for (int b = 0; b < 5; ++b) vpi[b] = _mm256_loadu_pd(pi + b * 4);
        for (int32_t s = s_start; s < s_end; ++s) {
            uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
            uint32_t mkl = tip_mk_l ? tip_mk_l[s] : 0xFFFFFu;
            uint8_t str = tip_st_r ? tip_st_r[s] : 255;
            uint32_t mkr = tip_mk_r ? tip_mk_r[s] : 0xFFFFFu;
            double l_var = 0.0, d1_var = 0.0, d2_var = 0.0;
            for (int32_t c = 0; c < k; ++c) {
                const double *cr = clv_r ? (clv_r + (size_t)c * stride_c + (size_t)s * 20u) : NULL;
                __m256d v0[5], v1[5], v2[5];
                child_vec_avx2_20(pt0 + (size_t)c * mat_stride, cr, str, mkr, v0);
                int has_d = compute_derivs && (cr != NULL || str < 20u || (mkr & 0xFFFFFu) != 0xFFFFFu);
                if (has_d) {
                    child_vec_avx2_20(pt1 + (size_t)c * mat_stride, cr, str, mkr, v1);
                    child_vec_avx2_20(pt2 + (size_t)c * mat_stride, cr, str, mkr, v2);
                }
                double lc = 0.0, d1c = 0.0, d2c = 0.0;
                if (clv_l != NULL) {
                    const double *cl = clv_l + (size_t)c * stride_c + (size_t)s * 20u;
                    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(), s2 = _mm256_setzero_pd();
                    for (int b = 0; b < 5; ++b) {
                        __m256d w = _mm256_mul_pd(vpi[b], _mm256_loadu_pd(cl + b * 4));
                        s0 = _mm256_fmadd_pd(w, v0[b], s0);
                        if (has_d) {
                            s1 = _mm256_fmadd_pd(w, v1[b], s1);
                            s2 = _mm256_fmadd_pd(w, v2[b], s2);
                        }
                    }
                    lc = hsum_avx2(s0);
                    if (has_d) { d1c = hsum_avx2(s1); d2c = hsum_avx2(s2); }
                } else if (stl < 20u) {
                    double tmp0[20], tmp1[20], tmp2[20];
                    for (int b = 0; b < 5; ++b) _mm256_storeu_pd(tmp0 + b * 4, v0[b]);
                    double w = pi[stl];
                    lc = w * tmp0[stl];
                    if (has_d) {
                        for (int b = 0; b < 5; ++b) {
                            _mm256_storeu_pd(tmp1 + b * 4, v1[b]);
                            _mm256_storeu_pd(tmp2 + b * 4, v2[b]);
                        }
                        d1c = w * tmp1[stl];
                        d2c = w * tmp2[stl];
                    }
                } else {
                    double tmp0[20], tmp1[20], tmp2[20];
                    for (int b = 0; b < 5; ++b) _mm256_storeu_pd(tmp0 + b * 4, v0[b]);
                    if (has_d) {
                        for (int b = 0; b < 5; ++b) {
                            _mm256_storeu_pd(tmp1 + b * 4, v1[b]);
                            _mm256_storeu_pd(tmp2 + b * 4, v2[b]);
                        }
                    }
                    uint32_t mk = mkl & 0xFFFFFu;
                    for (int i = 0; i < 20; ++i) {
                        if ((mk >> i) & 1u) {
                            double w = pi[i];
                            lc = fma(w, tmp0[i], lc);
                            if (has_d) {
                                d1c = fma(w, tmp1[i], d1c);
                                d2c = fma(w, tmp2[i], d2c);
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
}

void iq_branch_prep_avx2(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pi_u, const double *uinv_t,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *eigen_c, int32_t *edge_exp
) {
    if (m != 4 && m != 20) {
        iq_branch_prep_scalar(m, k, s_total, s_start, s_end, pi_u, uinv_t,
                              clv_l, exp_l, tip_st_l, tip_mk_l, clv_r, exp_r, tip_st_r, tip_mk_r,
                              eigen_c, edge_exp);
        return;
    }
    const size_t stride_c = (size_t)s_total * (size_t)m;
    const size_t km = (size_t)k * (size_t)m;
    if (m == 4) {
        for (int32_t s = s_start; s < s_end; ++s) {
            uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
            uint32_t mkl = tip_mk_l ? tip_mk_l[s] : 0xFu;
            uint8_t str = tip_st_r ? tip_st_r[s] : 255;
            uint32_t mkr = tip_mk_r ? tip_mk_r[s] : 0xFu;
            edge_exp[s] = (exp_l ? exp_l[s] : 0) + (exp_r ? exp_r[s] : 0);
            for (int32_t c = 0; c < k; ++c) {
                const double *cl = clv_l ? (clv_l + (size_t)c * stride_c + (size_t)s * 4u) : NULL;
                const double *cr = clv_r ? (clv_r + (size_t)c * stride_c + (size_t)s * 4u) : NULL;
                __m256d vl, vr;
                if (cl != NULL) {
                    vl = _mm256_mul_pd(_mm256_set1_pd(cl[0]), _mm256_loadu_pd(pi_u));
                    vl = _mm256_fmadd_pd(_mm256_set1_pd(cl[1]), _mm256_loadu_pd(pi_u + 4), vl);
                    vl = _mm256_fmadd_pd(_mm256_set1_pd(cl[2]), _mm256_loadu_pd(pi_u + 8), vl);
                    vl = _mm256_fmadd_pd(_mm256_set1_pd(cl[3]), _mm256_loadu_pd(pi_u + 12), vl);
                } else if (stl < 4u) {
                    vl = _mm256_loadu_pd(pi_u + (size_t)stl * 4u);
                } else {
                    vl = _mm256_setzero_pd();
                    for (int i = 0; i < 4; ++i)
                        if ((mkl >> i) & 1u) vl = _mm256_add_pd(vl, _mm256_loadu_pd(pi_u + (size_t)i * 4u));
                }
                if (cr != NULL) {
                    vr = _mm256_mul_pd(_mm256_set1_pd(cr[0]), _mm256_loadu_pd(uinv_t));
                    vr = _mm256_fmadd_pd(_mm256_set1_pd(cr[1]), _mm256_loadu_pd(uinv_t + 4), vr);
                    vr = _mm256_fmadd_pd(_mm256_set1_pd(cr[2]), _mm256_loadu_pd(uinv_t + 8), vr);
                    vr = _mm256_fmadd_pd(_mm256_set1_pd(cr[3]), _mm256_loadu_pd(uinv_t + 12), vr);
                } else if (str < 4u) {
                    vr = _mm256_loadu_pd(uinv_t + (size_t)str * 4u);
                } else {
                    vr = _mm256_setzero_pd();
                    for (int j = 0; j < 4; ++j)
                        if ((mkr >> j) & 1u) vr = _mm256_add_pd(vr, _mm256_loadu_pd(uinv_t + (size_t)j * 4u));
                }
                _mm256_storeu_pd(eigen_c + (size_t)s * km + (size_t)c * 4u, _mm256_mul_pd(vl, vr));
            }
        }
    } else {
        for (int32_t s = s_start; s < s_end; ++s) {
            edge_exp[s] = (exp_l ? exp_l[s] : 0) + (exp_r ? exp_r[s] : 0);
        }
        for (int32_t s0 = s_start; s0 < s_end; s0 += 64) {
            int32_t s1 = s0 + 64;
            if (s1 > s_end) s1 = s_end;
            for (int32_t c = 0; c < k; ++c) {
                const double *cl_base = clv_l ? (clv_l + (size_t)c * stride_c) : NULL;
                const double *cr_base = clv_r ? (clv_r + (size_t)c * stride_c) : NULL;
                size_t ec_off = (size_t)c * 20u;
                if (cl_base != NULL && cr_base != NULL) {
                    for (int32_t s = s0; s < s1; ++s) {
                        const double *cl = cl_base + (size_t)s * 20u;
                        const double *cr = cr_base + (size_t)s * 20u;
                        __m256d vl[5], vr[5];
                        __m256d c0l = _mm256_set1_pd(cl[0]);
                        __m256d c0r = _mm256_set1_pd(cr[0]);
                        for (int b = 0; b < 5; ++b) {
                            vl[b] = _mm256_mul_pd(c0l, _mm256_loadu_pd(pi_u + b * 4));
                            vr[b] = _mm256_mul_pd(c0r, _mm256_loadu_pd(uinv_t + b * 4));
                        }
                        for (int i = 1; i < 20; ++i) {
                            __m256d cil = _mm256_set1_pd(cl[i]);
                            __m256d cir = _mm256_set1_pd(cr[i]);
                            const double *rl = pi_u + (size_t)i * 20u;
                            const double *rr = uinv_t + (size_t)i * 20u;
                            for (int b = 0; b < 5; ++b) {
                                vl[b] = _mm256_fmadd_pd(cil, _mm256_loadu_pd(rl + b * 4), vl[b]);
                                vr[b] = _mm256_fmadd_pd(cir, _mm256_loadu_pd(rr + b * 4), vr[b]);
                            }
                        }
                        double *dst = eigen_c + (size_t)s * km + ec_off;
                        for (int b = 0; b < 5; ++b) _mm256_storeu_pd(dst + b * 4, _mm256_mul_pd(vl[b], vr[b]));
                    }
                } else for (int32_t s = s0; s < s1; ++s) {
                    uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
                    uint32_t mkl = tip_mk_l ? tip_mk_l[s] : 0xFFFFFu;
                    uint8_t str = tip_st_r ? tip_st_r[s] : 255;
                    uint32_t mkr = tip_mk_r ? tip_mk_r[s] : 0xFFFFFu;
                    const double *cl = cl_base ? (cl_base + (size_t)s * 20u) : NULL;
                    const double *cr = cr_base ? (cr_base + (size_t)s * 20u) : NULL;
                    __m256d vl[5], vr[5];
                    if (cl != NULL) {
                        __m256d c0 = _mm256_set1_pd(cl[0]);
                        for (int b = 0; b < 5; ++b) vl[b] = _mm256_mul_pd(c0, _mm256_loadu_pd(pi_u + b * 4));
                        for (int i = 1; i < 20; ++i) {
                            __m256d ci = _mm256_set1_pd(cl[i]);
                            const double *row = pi_u + (size_t)i * 20u;
                            for (int b = 0; b < 5; ++b) vl[b] = _mm256_fmadd_pd(ci, _mm256_loadu_pd(row + b * 4), vl[b]);
                        }
                    } else if (stl < 20u) {
                        const double *row = pi_u + (size_t)stl * 20u;
                        for (int b = 0; b < 5; ++b) vl[b] = _mm256_loadu_pd(row + b * 4);
                    } else {
                        for (int b = 0; b < 5; ++b) vl[b] = _mm256_setzero_pd();
                        uint32_t mk = mkl & 0xFFFFFu;
                        for (int i = 0; i < 20; ++i)
                            if ((mk >> i) & 1u) {
                                const double *row = pi_u + (size_t)i * 20u;
                                for (int b = 0; b < 5; ++b) vl[b] = _mm256_add_pd(vl[b], _mm256_loadu_pd(row + b * 4));
                            }
                    }
                    if (cr != NULL) {
                        __m256d c0 = _mm256_set1_pd(cr[0]);
                        for (int b = 0; b < 5; ++b) vr[b] = _mm256_mul_pd(c0, _mm256_loadu_pd(uinv_t + b * 4));
                        for (int j = 1; j < 20; ++j) {
                            __m256d cj = _mm256_set1_pd(cr[j]);
                            const double *row = uinv_t + (size_t)j * 20u;
                            for (int b = 0; b < 5; ++b) vr[b] = _mm256_fmadd_pd(cj, _mm256_loadu_pd(row + b * 4), vr[b]);
                        }
                    } else if (str < 20u) {
                        const double *row = uinv_t + (size_t)str * 20u;
                        for (int b = 0; b < 5; ++b) vr[b] = _mm256_loadu_pd(row + b * 4);
                    } else {
                        for (int b = 0; b < 5; ++b) vr[b] = _mm256_setzero_pd();
                        uint32_t mk = mkr & 0xFFFFFu;
                        for (int j = 0; j < 20; ++j)
                            if ((mk >> j) & 1u) {
                                const double *row = uinv_t + (size_t)j * 20u;
                                for (int b = 0; b < 5; ++b) vr[b] = _mm256_add_pd(vr[b], _mm256_loadu_pd(row + b * 4));
                            }
                    }
                    double *dst = eigen_c + (size_t)s * km + ec_off;
                    for (int b = 0; b < 5; ++b) _mm256_storeu_pd(dst + b * 4, _mm256_mul_pd(vl[b], vr[b]));
                }
            }
        }
    }
}

void iq_branch_eval_eigen_avx2(
    int32_t km, int32_t s_start, int32_t s_end,
    const double *eigen_c, const int32_t *edge_exp,
    const double *e0, const double *e1, const double *e2,
    double p_inv, const double *invar_lh,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
) {
    int32_t km4 = km & ~3;
    for (int32_t s = s_start; s < s_end; ++s) {
        const double *ec = eigen_c + (size_t)s * (size_t)km;
        __m256d a0 = _mm256_setzero_pd();
        __m256d a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd();
        if (compute_derivs) {
            for (int32_t i = 0; i < km4; i += 4) {
                __m256d vc = _mm256_loadu_pd(ec + i);
                a0 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(e0 + i), a0);
                a1 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(e1 + i), a1);
                a2 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(e2 + i), a2);
            }
        } else {
            for (int32_t i = 0; i < km4; i += 4) {
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(ec + i), _mm256_loadu_pd(e0 + i), a0);
            }
        }
        double l_var = hsum_avx2(a0);
        double d1_var = compute_derivs ? hsum_avx2(a1) : 0.0;
        double d2_var = compute_derivs ? hsum_avx2(a2) : 0.0;
        for (int32_t i = km4; i < km; ++i) {
            l_var = fma(ec[i], e0[i], l_var);
            if (compute_derivs) {
                d1_var = fma(ec[i], e1[i], d1_var);
                d2_var = fma(ec[i], e2[i], d2_var);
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
