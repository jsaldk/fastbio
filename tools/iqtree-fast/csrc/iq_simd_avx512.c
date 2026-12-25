#include "iq_simd.h"
#include <immintrin.h>
#include <math.h>

static inline void child_vec_avx512_20(
    const double *pt_c, const double *clv_c_s, uint8_t tip_st, uint32_t tip_mk,
    __m512d *out0, __m512d *out1, __m256d *out2
) {
    if (clv_c_s != NULL) {
        __m512d c0_512 = _mm512_set1_pd(clv_c_s[0]);
        __m256d c0_256 = _mm256_set1_pd(clv_c_s[0]);
        __m512d a0 = _mm512_mul_pd(c0_512, _mm512_loadu_pd(pt_c + 0));
        __m512d a1 = _mm512_mul_pd(c0_512, _mm512_loadu_pd(pt_c + 8));
        __m256d a2 = _mm256_mul_pd(c0_256, _mm256_loadu_pd(pt_c + 16));
        for (int32_t j = 1; j < 20; ++j) {
            __m512d cj5 = _mm512_set1_pd(clv_c_s[j]);
            __m256d cj2 = _mm256_set1_pd(clv_c_s[j]);
            const double *col = pt_c + (size_t)j * 20u;
            a0 = _mm512_fmadd_pd(cj5, _mm512_loadu_pd(col + 0), a0);
            a1 = _mm512_fmadd_pd(cj5, _mm512_loadu_pd(col + 8), a1);
            a2 = _mm256_fmadd_pd(cj2, _mm256_loadu_pd(col + 16), a2);
        }
        *out0 = a0; *out1 = a1; *out2 = a2;
    } else if (tip_st < 20u) {
        const double *col = pt_c + (size_t)tip_st * 20u;
        *out0 = _mm512_loadu_pd(col + 0);
        *out1 = _mm512_loadu_pd(col + 8);
        *out2 = _mm256_loadu_pd(col + 16);
    } else if ((tip_mk & 0xFFFFFu) == 0xFFFFFu) {
        *out0 = _mm512_set1_pd(1.0);
        *out1 = _mm512_set1_pd(1.0);
        *out2 = _mm256_set1_pd(1.0);
    } else {
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        __m256d a2 = _mm256_setzero_pd();
        uint32_t mk = tip_mk & 0xFFFFFu;
        for (int32_t j = 0; j < 20; ++j) {
            if ((mk >> j) & 1u) {
                const double *col = pt_c + (size_t)j * 20u;
                a0 = _mm512_add_pd(a0, _mm512_loadu_pd(col + 0));
                a1 = _mm512_add_pd(a1, _mm512_loadu_pd(col + 8));
                a2 = _mm256_add_pd(a2, _mm256_loadu_pd(col + 16));
            }
        }
        *out0 = a0; *out1 = a1; *out2 = a2;
    }
}

static inline double hmax_256(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d m = _mm_max_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(m, m);
    return _mm_cvtsd_f64(_mm_max_sd(m, sh));
}

static inline double hsum_256(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, sh));
}

void iq_prune_avx512(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt_l, const double *clv_l, const int32_t *exp_l,
    const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *pt_r, const double *clv_r, const int32_t *exp_r,
    const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *clv_out, int32_t *exp_out
) {
    if (m != 20) {
        iq_prune_avx2(m, k, s_total, s_start, s_end, pt_l, clv_l, exp_l, tip_st_l, tip_mk_l,
                      pt_r, clv_r, exp_r, tip_st_r, tip_mk_r, clv_out, exp_out);
        return;
    }
    const size_t stride_c = (size_t)s_total * 20u;
    const size_t mat_stride = 400u;
    const __m512d su5 = _mm512_set1_pd(IQ_SCALE_UP);
    const __m256d su2 = _mm256_set1_pd(IQ_SCALE_UP);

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
                    __m512d vl0, vl1, vr0, vr1;
                    __m256d vl2, vr2;
                    child_vec_avx512_20(ptl_c, cl, 255, 0xFFFFFu, &vl0, &vl1, &vl2);
                    child_vec_avx512_20(ptr_c, cr, 255, 0xFFFFFu, &vr0, &vr1, &vr2);
                    __m512d p0 = _mm512_mul_pd(vl0, vr0);
                    __m512d p1 = _mm512_mul_pd(vl1, vr1);
                    __m256d p2 = _mm256_mul_pd(vl2, vr2);
                    double *dst = out_base + (size_t)s * 20u;
                    _mm512_storeu_pd(dst + 0, p0);
                    _mm512_storeu_pd(dst + 8, p1);
                    _mm256_storeu_pd(dst + 16, p2);
                    double mv = _mm512_reduce_max_pd(_mm512_max_pd(p0, p1));
                    double mv2 = hmax_256(p2);
                    if (mv2 > mv) mv = mv2;
                    if (mv > site_max[s - s0]) site_max[s - s0] = mv;
                }
            } else for (int32_t s = s0; s < s1; ++s) {
                uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
                uint32_t mkl = tip_mk_l ? tip_mk_l[s] : 0xFFFFFu;
                uint8_t str = tip_st_r ? tip_st_r[s] : 255;
                uint32_t mkr = tip_mk_r ? tip_mk_r[s] : 0xFFFFFu;
                const double *cl = cl_base ? (cl_base + (size_t)s * 20u) : NULL;
                const double *cr = cr_base ? (cr_base + (size_t)s * 20u) : NULL;
                __m512d vl0, vl1, vr0, vr1;
                __m256d vl2, vr2;
                child_vec_avx512_20(ptl_c, cl, stl, mkl, &vl0, &vl1, &vl2);
                child_vec_avx512_20(ptr_c, cr, str, mkr, &vr0, &vr1, &vr2);
                __m512d p0 = _mm512_mul_pd(vl0, vr0);
                __m512d p1 = _mm512_mul_pd(vl1, vr1);
                __m256d p2 = _mm256_mul_pd(vl2, vr2);
                double *dst = out_base + (size_t)s * 20u;
                _mm512_storeu_pd(dst + 0, p0);
                _mm512_storeu_pd(dst + 8, p1);
                _mm256_storeu_pd(dst + 16, p2);
                double mv = _mm512_reduce_max_pd(_mm512_max_pd(p0, p1));
                double mv2 = hmax_256(p2);
                if (mv2 > mv) mv = mv2;
                if (mv > site_max[s - s0]) site_max[s - s0] = mv;
            }
        }
        for (int32_t s = s0; s < s1; ++s) {
            double max_v = site_max[s - s0];
            int32_t e = (exp_l ? exp_l[s] : 0) + (exp_r ? exp_r[s] : 0);
            while (max_v > 0.0 && max_v < IQ_SCALE_THRESH) {
                for (int32_t c = 0; c < k; ++c) {
                    double *dst = clv_out + (size_t)c * stride_c + (size_t)s * 20u;
                    _mm512_storeu_pd(dst + 0, _mm512_mul_pd(_mm512_loadu_pd(dst + 0), su5));
                    _mm512_storeu_pd(dst + 8, _mm512_mul_pd(_mm512_loadu_pd(dst + 8), su5));
                    _mm256_storeu_pd(dst + 16, _mm256_mul_pd(_mm256_loadu_pd(dst + 16), su2));
                }
                max_v *= IQ_SCALE_UP;
                e += 1;
            }
            exp_out[s] = e;
        }
    }
}

void iq_branch_eval_avx512(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pt0, const double *pt1, const double *pt2,
    const double *pi, const double *cat_w, double p_inv,
    const double *invar_lh,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
) {
    if (m != 20) {
        iq_branch_eval_avx2(m, k, s_total, s_start, s_end, pt0, pt1, pt2, pi, cat_w, p_inv,
                            invar_lh, clv_l, exp_l, tip_st_l, tip_mk_l,
                            clv_r, exp_r, tip_st_r, tip_mk_r, compute_derivs,
                            out_site_lnl, out_site_d1, out_site_d2);
        return;
    }
    const size_t stride_c = (size_t)s_total * 20u;
    const size_t mat_stride = 400u;
    __m512d vpi0 = _mm512_loadu_pd(pi + 0);
    __m512d vpi1 = _mm512_loadu_pd(pi + 8);
    __m256d vpi2 = _mm256_loadu_pd(pi + 16);

    for (int32_t s = s_start; s < s_end; ++s) {
        uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
        uint32_t mkl = tip_mk_l ? tip_mk_l[s] : 0xFFFFFu;
        uint8_t str = tip_st_r ? tip_st_r[s] : 255;
        uint32_t mkr = tip_mk_r ? tip_mk_r[s] : 0xFFFFFu;
        double l_var = 0.0, d1_var = 0.0, d2_var = 0.0;
        for (int32_t c = 0; c < k; ++c) {
            const double *cr = clv_r ? (clv_r + (size_t)c * stride_c + (size_t)s * 20u) : NULL;
            __m512d v0a, v0b, v1a, v1b, v2a, v2b;
            __m256d v0c, v1c, v2c;
            child_vec_avx512_20(pt0 + (size_t)c * mat_stride, cr, str, mkr, &v0a, &v0b, &v0c);
            int has_d = compute_derivs && (cr != NULL || str < 20u || (mkr & 0xFFFFFu) != 0xFFFFFu);
            if (has_d) {
                child_vec_avx512_20(pt1 + (size_t)c * mat_stride, cr, str, mkr, &v1a, &v1b, &v1c);
                child_vec_avx512_20(pt2 + (size_t)c * mat_stride, cr, str, mkr, &v2a, &v2b, &v2c);
            }
            double lc = 0.0, d1c = 0.0, d2c = 0.0;
            if (clv_l != NULL) {
                const double *cl = clv_l + (size_t)c * stride_c + (size_t)s * 20u;
                __m512d w0 = _mm512_mul_pd(vpi0, _mm512_loadu_pd(cl + 0));
                __m512d w1 = _mm512_mul_pd(vpi1, _mm512_loadu_pd(cl + 8));
                __m256d w2 = _mm256_mul_pd(vpi2, _mm256_loadu_pd(cl + 16));
                lc = _mm512_reduce_add_pd(_mm512_fmadd_pd(w1, v0b, _mm512_mul_pd(w0, v0a))) +
                     hsum_256(_mm256_mul_pd(w2, v0c));
                if (has_d) {
                    d1c = _mm512_reduce_add_pd(_mm512_fmadd_pd(w1, v1b, _mm512_mul_pd(w0, v1a))) +
                          hsum_256(_mm256_mul_pd(w2, v1c));
                    d2c = _mm512_reduce_add_pd(_mm512_fmadd_pd(w1, v2b, _mm512_mul_pd(w0, v2a))) +
                          hsum_256(_mm256_mul_pd(w2, v2c));
                }
            } else {
                double tmp0[20], tmp1[20], tmp2[20];
                _mm512_storeu_pd(tmp0 + 0, v0a);
                _mm512_storeu_pd(tmp0 + 8, v0b);
                _mm256_storeu_pd(tmp0 + 16, v0c);
                if (has_d) {
                    _mm512_storeu_pd(tmp1 + 0, v1a);
                    _mm512_storeu_pd(tmp1 + 8, v1b);
                    _mm256_storeu_pd(tmp1 + 16, v1c);
                    _mm512_storeu_pd(tmp2 + 0, v2a);
                    _mm512_storeu_pd(tmp2 + 8, v2b);
                    _mm256_storeu_pd(tmp2 + 16, v2c);
                }
                if (stl < 20u) {
                    double w = pi[stl];
                    lc = w * tmp0[stl];
                    if (has_d) { d1c = w * tmp1[stl]; d2c = w * tmp2[stl]; }
                } else {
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

void iq_branch_prep_avx512(
    int32_t m, int32_t k, int32_t s_total, int32_t s_start, int32_t s_end,
    const double *pi_u, const double *uinv_t,
    const double *clv_l, const int32_t *exp_l, const uint8_t *tip_st_l, const uint32_t *tip_mk_l,
    const double *clv_r, const int32_t *exp_r, const uint8_t *tip_st_r, const uint32_t *tip_mk_r,
    double *eigen_c, int32_t *edge_exp
) {
    if (m != 20) {
        iq_branch_prep_avx2(m, k, s_total, s_start, s_end, pi_u, uinv_t,
                            clv_l, exp_l, tip_st_l, tip_mk_l, clv_r, exp_r, tip_st_r, tip_mk_r,
                            eigen_c, edge_exp);
        return;
    }
    const size_t stride_c = (size_t)s_total * 20u;
    const size_t km = (size_t)k * 20u;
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
                    __m512d c0l_5 = _mm512_set1_pd(cl[0]);
                    __m256d c0l_2 = _mm256_set1_pd(cl[0]);
                    __m512d c0r_5 = _mm512_set1_pd(cr[0]);
                    __m256d c0r_2 = _mm256_set1_pd(cr[0]);
                    __m512d vl0 = _mm512_mul_pd(c0l_5, _mm512_loadu_pd(pi_u + 0));
                    __m512d vl1 = _mm512_mul_pd(c0l_5, _mm512_loadu_pd(pi_u + 8));
                    __m256d vl2 = _mm256_mul_pd(c0l_2, _mm256_loadu_pd(pi_u + 16));
                    __m512d vr0 = _mm512_mul_pd(c0r_5, _mm512_loadu_pd(uinv_t + 0));
                    __m512d vr1 = _mm512_mul_pd(c0r_5, _mm512_loadu_pd(uinv_t + 8));
                    __m256d vr2 = _mm256_mul_pd(c0r_2, _mm256_loadu_pd(uinv_t + 16));
                    for (int i = 1; i < 20; ++i) {
                        __m512d cil5 = _mm512_set1_pd(cl[i]);
                        __m256d cil2 = _mm256_set1_pd(cl[i]);
                        __m512d cir5 = _mm512_set1_pd(cr[i]);
                        __m256d cir2 = _mm256_set1_pd(cr[i]);
                        const double *rl = pi_u + (size_t)i * 20u;
                        const double *rr = uinv_t + (size_t)i * 20u;
                        vl0 = _mm512_fmadd_pd(cil5, _mm512_loadu_pd(rl + 0), vl0);
                        vl1 = _mm512_fmadd_pd(cil5, _mm512_loadu_pd(rl + 8), vl1);
                        vl2 = _mm256_fmadd_pd(cil2, _mm256_loadu_pd(rl + 16), vl2);
                        vr0 = _mm512_fmadd_pd(cir5, _mm512_loadu_pd(rr + 0), vr0);
                        vr1 = _mm512_fmadd_pd(cir5, _mm512_loadu_pd(rr + 8), vr1);
                        vr2 = _mm256_fmadd_pd(cir2, _mm256_loadu_pd(rr + 16), vr2);
                    }
                    double *dst = eigen_c + (size_t)s * km + ec_off;
                    _mm512_storeu_pd(dst + 0, _mm512_mul_pd(vl0, vr0));
                    _mm512_storeu_pd(dst + 8, _mm512_mul_pd(vl1, vr1));
                    _mm256_storeu_pd(dst + 16, _mm256_mul_pd(vl2, vr2));
                }
            } else for (int32_t s = s0; s < s1; ++s) {
                uint8_t stl = tip_st_l ? tip_st_l[s] : 255;
                uint32_t mkl = tip_mk_l ? tip_mk_l[s] : 0xFFFFFu;
                uint8_t str = tip_st_r ? tip_st_r[s] : 255;
                uint32_t mkr = tip_mk_r ? tip_mk_r[s] : 0xFFFFFu;
                const double *cl = cl_base ? (cl_base + (size_t)s * 20u) : NULL;
                const double *cr = cr_base ? (cr_base + (size_t)s * 20u) : NULL;
                __m512d vl0, vl1, vr0, vr1;
                __m256d vl2, vr2;
                if (cl != NULL) {
                    __m512d c0_5 = _mm512_set1_pd(cl[0]);
                    __m256d c0_2 = _mm256_set1_pd(cl[0]);
                    vl0 = _mm512_mul_pd(c0_5, _mm512_loadu_pd(pi_u + 0));
                    vl1 = _mm512_mul_pd(c0_5, _mm512_loadu_pd(pi_u + 8));
                    vl2 = _mm256_mul_pd(c0_2, _mm256_loadu_pd(pi_u + 16));
                    for (int i = 1; i < 20; ++i) {
                        __m512d ci5 = _mm512_set1_pd(cl[i]);
                        __m256d ci2 = _mm256_set1_pd(cl[i]);
                        const double *row = pi_u + (size_t)i * 20u;
                        vl0 = _mm512_fmadd_pd(ci5, _mm512_loadu_pd(row + 0), vl0);
                        vl1 = _mm512_fmadd_pd(ci5, _mm512_loadu_pd(row + 8), vl1);
                        vl2 = _mm256_fmadd_pd(ci2, _mm256_loadu_pd(row + 16), vl2);
                    }
                } else if (stl < 20u) {
                    const double *row = pi_u + (size_t)stl * 20u;
                    vl0 = _mm512_loadu_pd(row + 0);
                    vl1 = _mm512_loadu_pd(row + 8);
                    vl2 = _mm256_loadu_pd(row + 16);
                } else {
                    vl0 = _mm512_setzero_pd(); vl1 = _mm512_setzero_pd(); vl2 = _mm256_setzero_pd();
                    uint32_t mk = mkl & 0xFFFFFu;
                    for (int i = 0; i < 20; ++i)
                        if ((mk >> i) & 1u) {
                            const double *row = pi_u + (size_t)i * 20u;
                            vl0 = _mm512_add_pd(vl0, _mm512_loadu_pd(row + 0));
                            vl1 = _mm512_add_pd(vl1, _mm512_loadu_pd(row + 8));
                            vl2 = _mm256_add_pd(vl2, _mm256_loadu_pd(row + 16));
                        }
                }
                if (cr != NULL) {
                    __m512d c0_5 = _mm512_set1_pd(cr[0]);
                    __m256d c0_2 = _mm256_set1_pd(cr[0]);
                    vr0 = _mm512_mul_pd(c0_5, _mm512_loadu_pd(uinv_t + 0));
                    vr1 = _mm512_mul_pd(c0_5, _mm512_loadu_pd(uinv_t + 8));
                    vr2 = _mm256_mul_pd(c0_2, _mm256_loadu_pd(uinv_t + 16));
                    for (int j = 1; j < 20; ++j) {
                        __m512d cj5 = _mm512_set1_pd(cr[j]);
                        __m256d cj2 = _mm256_set1_pd(cr[j]);
                        const double *row = uinv_t + (size_t)j * 20u;
                        vr0 = _mm512_fmadd_pd(cj5, _mm512_loadu_pd(row + 0), vr0);
                        vr1 = _mm512_fmadd_pd(cj5, _mm512_loadu_pd(row + 8), vr1);
                        vr2 = _mm256_fmadd_pd(cj2, _mm256_loadu_pd(row + 16), vr2);
                    }
                } else if (str < 20u) {
                    const double *row = uinv_t + (size_t)str * 20u;
                    vr0 = _mm512_loadu_pd(row + 0);
                    vr1 = _mm512_loadu_pd(row + 8);
                    vr2 = _mm256_loadu_pd(row + 16);
                } else {
                    vr0 = _mm512_setzero_pd(); vr1 = _mm512_setzero_pd(); vr2 = _mm256_setzero_pd();
                    uint32_t mk = mkr & 0xFFFFFu;
                    for (int j = 0; j < 20; ++j)
                        if ((mk >> j) & 1u) {
                            const double *row = uinv_t + (size_t)j * 20u;
                            vr0 = _mm512_add_pd(vr0, _mm512_loadu_pd(row + 0));
                            vr1 = _mm512_add_pd(vr1, _mm512_loadu_pd(row + 8));
                            vr2 = _mm256_add_pd(vr2, _mm256_loadu_pd(row + 16));
                        }
                }
                double *dst = eigen_c + (size_t)s * km + ec_off;
                _mm512_storeu_pd(dst + 0, _mm512_mul_pd(vl0, vr0));
                _mm512_storeu_pd(dst + 8, _mm512_mul_pd(vl1, vr1));
                _mm256_storeu_pd(dst + 16, _mm256_mul_pd(vl2, vr2));
            }
        }
    }
}

void iq_branch_eval_eigen_avx512(
    int32_t km, int32_t s_start, int32_t s_end,
    const double *eigen_c, const int32_t *edge_exp,
    const double *e0, const double *e1, const double *e2,
    double p_inv, const double *invar_lh,
    int32_t compute_derivs,
    double *out_site_lnl, double *out_site_d1, double *out_site_d2
) {
    int32_t km8 = km & ~7;
    for (int32_t s = s_start; s < s_end; ++s) {
        const double *ec = eigen_c + (size_t)s * (size_t)km;
        __m512d a0 = _mm512_setzero_pd();
        __m512d a1 = _mm512_setzero_pd();
        __m512d a2 = _mm512_setzero_pd();
        if (compute_derivs) {
            for (int32_t i = 0; i < km8; i += 8) {
                __m512d vc = _mm512_loadu_pd(ec + i);
                a0 = _mm512_fmadd_pd(vc, _mm512_loadu_pd(e0 + i), a0);
                a1 = _mm512_fmadd_pd(vc, _mm512_loadu_pd(e1 + i), a1);
                a2 = _mm512_fmadd_pd(vc, _mm512_loadu_pd(e2 + i), a2);
            }
        } else {
            for (int32_t i = 0; i < km8; i += 8) {
                a0 = _mm512_fmadd_pd(_mm512_loadu_pd(ec + i), _mm512_loadu_pd(e0 + i), a0);
            }
        }
        double l_var = _mm512_reduce_add_pd(a0);
        double d1_var = compute_derivs ? _mm512_reduce_add_pd(a1) : 0.0;
        double d2_var = compute_derivs ? _mm512_reduce_add_pd(a2) : 0.0;
        for (int32_t i = km8; i < km; ++i) {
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
