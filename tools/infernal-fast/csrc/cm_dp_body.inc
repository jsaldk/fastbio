/*
 * Shared whole-envelope banded CM CYK / Inside DP kernel template.
 * Included by cm_scalar.c, cm_avx2.c, and cm_avx512.c after defining:
 *   CM_RELAX_CYK(dst, src, add_val, n)
 *   CM_RELAX_INSIDE(dst, src, add_val, n)
 *   CM_ADD_CONST(dst, add_val, n)
 *   CM_DP_FN
 */

static inline float CM_LOG2_SUM_EXP_S(float a, float b) {
    if (a < -1.0e20f) return b;
    if (b < -1.0e20f) return a;
    float hi = (a >= b) ? a : b;
    float diff = fabsf(a - b);
    if (diff >= 24.0f) return hi;
    float nx = -diff;
    float kf = floorf(nx);
    float f = nx - kf;
    float p = 0.0018775767f;
    p = fmaf(p, f, 0.0089893397f);
    p = fmaf(p, f, 0.055826318f);
    p = fmaf(p, f, 0.24015362f);
    p = fmaf(p, f, 0.69315308f);
    p = fmaf(p, f, 1.0f);
    int32_t ki = ((int32_t)kf + 127) << 23;
    float pow2k;
    memcpy(&pow2k, &ki, sizeof(float));
    float t = p * pow2k;
    float z = t / (2.0f + t);
    float z2 = z * z;
    float lp = 1.0f / 7.0f;
    lp = fmaf(lp, z2, 1.0f / 5.0f);
    lp = fmaf(lp, z2, 1.0f / 3.0f);
    lp = fmaf(lp, z2, 1.0f);
    return hi + 2.8853900817779268f * z * lp;
}

#define CM_ST_D   0
#define CM_ST_MP  1
#define CM_ST_ML  2
#define CM_ST_MR  3
#define CM_ST_IL  4
#define CM_ST_IR  5
#define CM_ST_S   6
#define CM_ST_E   7
#define CM_ST_B   8
#define CM_NEG_INF (-1.0e30f)

static void cm_dp_cyk_impl(
    const ifast_cm_dp_model_t* cm,
    const ifast_cm_bands_t* bands,
    const uint8_t* seq,
    int32_t env_len,
    int32_t glocal,
    float* alpha
) {
    const int32_t M = cm->m;
    const float root_scale = cm->root_scale;
    const float el_self = cm->el_selfsc;
    const ifast_row_band_t* __restrict__ rows = bands->rows;

    for (int32_t v = M - 1; v >= 0; --v) {
        const int32_t jmin = bands->jmin[v];
        const int32_t jmax = bands->jmax[v];
        if (jmin > jmax) continue;

        const uint8_t st = cm->sttype[v];
        const uint32_t v_base = bands->state_row_base[v];

        if (st == CM_ST_E) {
            for (int32_t j = jmin; j <= jmax; ++j) {
                ifast_row_band_t rb = rows[v_base + (uint32_t)(j - jmin)];
                if (rb.dlo <= rb.dhi) {
                    alpha[rb.off] = 0.0f;
                }
            }
            continue;
        }

        if (st == CM_ST_B) {
            const int32_t l_st = cm->cfirst[v];
            const int32_t r_st = cm->cnum[v];
            const int32_t l_jmin = bands->jmin[l_st];
            const int32_t l_jmax = bands->jmax[l_st];
            const int32_t r_jmin = bands->jmin[r_st];
            const int32_t r_jmax = bands->jmax[r_st];
            if (l_jmin > l_jmax || r_jmin > r_jmax) continue;
            const uint32_t l_base = bands->state_row_base[l_st];
            const uint32_t r_base = bands->state_row_base[r_st];

            int32_t j0 = (jmin > r_jmin) ? jmin : r_jmin;
            int32_t j1 = (jmax < r_jmax) ? jmax : r_jmax;

            for (int32_t j = j0; j <= j1; ++j) {
                ifast_row_band_t dst = rows[v_base + (uint32_t)(j - jmin)];
                if (dst.dlo > dst.dhi) continue;
                ifast_row_band_t r_row = rows[r_base + (uint32_t)(j - r_jmin)];
                if (r_row.dlo > r_row.dhi) continue;

                const int32_t dlo = (int32_t)dst.dlo;
                const int32_t dhi = (int32_t)dst.dhi;
                const int32_t r_dlo = (int32_t)r_row.dlo;
                const int32_t r_dhi = (int32_t)r_row.dhi;

                int32_t k_min = r_dlo;
                if (j - l_jmax > k_min) k_min = j - l_jmax;
                int32_t k_max = r_dhi;
                if (j - l_jmin < k_max) k_max = j - l_jmin;
                if (dhi < k_max) k_max = dhi;
                if (k_min > k_max) continue;

                float* dst_base = alpha + dst.off;
                const float* r_ptr = alpha + r_row.off;
                for (int32_t k = k_min; k <= k_max; ++k) {
                    float r_val = r_ptr[k - r_dlo];
                    if (r_val <= CM_NEG_INF * 0.5f) continue;
                    int32_t jl = j - k;
                    ifast_row_band_t l_row = rows[l_base + (uint32_t)(jl - l_jmin)];
                    if (l_row.dlo > l_row.dhi) continue;
                    int32_t l_dlo = (int32_t)l_row.dlo;
                    int32_t l_dhi = (int32_t)l_row.dhi;
                    int32_t d_start = (dlo > k + l_dlo) ? dlo : (k + l_dlo);
                    int32_t d_end = dhi;
                    if (j < d_end) d_end = j;
                    if (k + l_dhi < d_end) d_end = k + l_dhi;
                    if (d_start > d_end) continue;
                    size_t count = (size_t)(d_end - d_start + 1);
                    CM_RELAX_CYK(
                        dst_base + (d_start - dlo),
                        alpha + l_row.off + (d_start - k - l_dlo),
                        r_val,
                        count
                    );
                }
            }
            continue;
        }

        const int32_t cf = cm->cfirst[v];
        const int32_t cn = (cm->cnum[v] > 0) ? cm->cnum[v] : 0;
        int32_t j_shift = 0, d_shift = 0;
        if (st == CM_ST_MP) { j_shift = 1; d_shift = 2; }
        else if (st == CM_ST_MR || st == CM_ST_IR) { j_shift = 1; d_shift = 1; }
        else if (st == CM_ST_ML || st == CM_ST_IL) { j_shift = 0; d_shift = 1; }

        const int has_self_loop = (st == CM_ST_IL || st == CM_ST_IR);
        const float* tsc_v = cm->tsc + (size_t)v * 6u;
        const float self_tsc = has_self_loop ? tsc_v[0] : CM_NEG_INF;
        const float endsc_v = cm->endsc[v];
        const int use_local_end = (!glocal && endsc_v > CM_NEG_INF * 0.5f);
        float extra_t_shift = 0.0f;
        if (v == 0) {
            extra_t_shift = root_scale;
        } else if (use_local_end) {
            float pe = exp2f(endsc_v);
            extra_t_shift = (pe < 0.999f) ? log2f(1.0f - pe) : 0.0f;
        }
        const int32_t start_x = has_self_loop ? 1 : 0;
        const float* esc_s_v = cm->esc_singlet + (size_t)v * 5u;
        const float* esc_pr_v = cm->esc_pair_r + (size_t)v * 25u;

        int32_t n_act = 0;
        float act_tsc[6];
        int32_t act_jmin[6];
        int32_t act_jmax[6];
        uint32_t act_base[6];
        for (int32_t x = start_x; x < cn && n_act < 6; ++x) {
            int32_t y = cf + x;
            float tsc = tsc_v[x] + extra_t_shift;
            if (tsc <= CM_NEG_INF * 0.5f || y >= M) continue;
            int32_t y_jm = bands->jmin[y];
            int32_t y_jx = bands->jmax[y];
            if (y_jm > y_jx) continue;
            act_tsc[n_act] = tsc;
            act_jmin[n_act] = y_jm;
            act_jmax[n_act] = y_jx;
            act_base[n_act] = bands->state_row_base[y];
            n_act++;
        }

        int32_t j0 = (jmin > j_shift) ? jmin : j_shift;
        for (int32_t j = j0; j <= jmax; ++j) {
            ifast_row_band_t dst = bands->rows[v_base + (uint32_t)(j - jmin)];
            if (dst.dlo > dst.dhi) continue;
            const int32_t dlo = (int32_t)dst.dlo;
            int32_t dhi = (int32_t)dst.dhi;
            if (j < dhi) dhi = j;
            const int32_t min_d = (dlo > d_shift) ? dlo : d_shift;
            if (min_d > dhi) continue;

            float* dst_base = alpha + dst.off;
            const int32_t j_child = j - j_shift;

            if (use_local_end) {
                float cur_el = endsc_v + el_self * (float)(min_d - d_shift);
                for (int32_t d = min_d; d <= dhi; ++d) {
                    dst_base[d - dlo] = cur_el;
                    cur_el += el_self;
                }
            }

            for (int32_t ax = 0; ax < n_act; ++ax) {
                if (j_child < act_jmin[ax] || j_child > act_jmax[ax]) continue;
                ifast_row_band_t y_row = bands->rows[act_base[ax] + (uint32_t)(j_child - act_jmin[ax])];
                if (y_row.dlo > y_row.dhi) continue;
                int32_t y_dlo = (int32_t)y_row.dlo;
                int32_t y_dhi = (int32_t)y_row.dhi;
                int32_t d_start = (min_d > y_dlo + d_shift) ? min_d : (y_dlo + d_shift);
                int32_t d_end = (dhi < y_dhi + d_shift) ? dhi : (y_dhi + d_shift);
                if (d_start > d_end) continue;
                size_t count = (size_t)(d_end - d_start + 1);
                CM_RELAX_CYK(
                    dst_base + (d_start - dlo),
                    alpha + y_row.off + (d_start - d_shift - y_dlo),
                    act_tsc[ax],
                    count
                );
            }

            if (st == CM_ST_IR && self_tsc > CM_NEG_INF * 0.5f && j > jmin) {
                ifast_row_band_t prev_row = bands->rows[v_base + (uint32_t)(j - 1 - jmin)];
                if (prev_row.dlo <= prev_row.dhi) {
                    int32_t p_dlo = (int32_t)prev_row.dlo;
                    int32_t p_dhi = (int32_t)prev_row.dhi;
                    int32_t d_start = (min_d > p_dlo + 1) ? min_d : (p_dlo + 1);
                    int32_t d_end = (dhi < p_dhi + 1) ? dhi : (p_dhi + 1);
                    if (d_start <= d_end) {
                        CM_RELAX_CYK(
                            dst_base + (d_start - dlo),
                            alpha + prev_row.off + (d_start - 1 - p_dlo),
                            self_tsc,
                            (size_t)(d_end - d_start + 1)
                        );
                    }
                }
            }

            if (st == CM_ST_MP) {
                uint8_t sym_r = seq[j - 1];
                if (sym_r > 4) sym_r = 4;
                const float* ep = esc_pr_v + (size_t)sym_r * 5u;
                float* dp = dst_base + (min_d - dlo);
                const uint8_t* sp = seq + (j - min_d);
                int32_t cnt = dhi - min_d + 1;
                for (int32_t k = 0; k < cnt; ++k) {
                    uint8_t sym_l = sp[-k];
                    if (sym_l > 4) sym_l = 4;
                    dp[k] += ep[sym_l];
                }
            } else if (st == CM_ST_ML) {
                float* dp = dst_base + (min_d - dlo);
                const uint8_t* sp = seq + (j - min_d);
                int32_t cnt = dhi - min_d + 1;
                for (int32_t k = 0; k < cnt; ++k) {
                    uint8_t sym_l = sp[-k];
                    if (sym_l > 4) sym_l = 4;
                    dp[k] += esc_s_v[sym_l];
                }
            } else if (st == CM_ST_MR || st == CM_ST_IR) {
                uint8_t sym_r = seq[j - 1];
                if (sym_r > 4) sym_r = 4;
                float esc = esc_s_v[sym_r];
                CM_ADD_CONST(dst_base + (min_d - dlo), esc, (size_t)(dhi - min_d + 1));
            } else if (st == CM_ST_IL) {
                for (int32_t d = min_d; d <= dhi; ++d) {
                    int32_t idx = d - dlo;
                    float val = dst_base[idx];
                    if (d > dlo && self_tsc > CM_NEG_INF * 0.5f) {
                        float prev = dst_base[idx - 1] + self_tsc;
                        if (prev > val) val = prev;
                    }
                    uint8_t sym_l = seq[j - d];
                    if (sym_l > 4) sym_l = 4;
                    dst_base[idx] = val + esc_s_v[sym_l];
                }
            }

            if (v == 0 && !glocal) {
                const int32_t n_beg = cm->n_begin;
                const int32_t* beg_v = cm->begin_v;
                const float* beg_sc = cm->begin_sc;
                for (int32_t bi = 0; bi < n_beg; ++bi) {
                    int32_t vb = beg_v[bi];
                    if (j < bands->jmin[vb] || j > bands->jmax[vb]) continue;
                    ifast_row_band_t y_row = bands->rows[bands->state_row_base[vb] + (uint32_t)(j - bands->jmin[vb])];
                    if (y_row.dlo > y_row.dhi) continue;
                    int32_t y_dlo = (int32_t)y_row.dlo;
                    int32_t y_dhi = (int32_t)y_row.dhi;
                    int32_t d_start = (min_d > y_dlo) ? min_d : y_dlo;
                    int32_t d_end = (dhi < y_dhi) ? dhi : y_dhi;
                    if (d_start > d_end) continue;
                    CM_RELAX_CYK(
                        dst_base + (d_start - dlo),
                        alpha + y_row.off + (d_start - y_dlo),
                        beg_sc[bi],
                        (size_t)(d_end - d_start + 1)
                    );
                }
            }
        }
    }
    (void)env_len;
}

static void cm_dp_inside_impl(
    const ifast_cm_dp_model_t* cm,
    const ifast_cm_bands_t* bands,
    const uint8_t* seq,
    int32_t env_len,
    int32_t glocal,
    float* alpha
) {
    const int32_t M = cm->m;
    const float root_scale = cm->root_scale;
    const float el_self = cm->el_selfsc;
    const ifast_row_band_t* __restrict__ rows = bands->rows;

    for (int32_t v = M - 1; v >= 0; --v) {
        const int32_t jmin = bands->jmin[v];
        const int32_t jmax = bands->jmax[v];
        if (jmin > jmax) continue;

        const uint8_t st = cm->sttype[v];
        const uint32_t v_base = bands->state_row_base[v];

        if (st == CM_ST_E) {
            for (int32_t j = jmin; j <= jmax; ++j) {
                ifast_row_band_t rb = rows[v_base + (uint32_t)(j - jmin)];
                if (rb.dlo <= rb.dhi) {
                    alpha[rb.off] = 0.0f;
                }
            }
            continue;
        }

        if (st == CM_ST_B) {
            const int32_t l_st = cm->cfirst[v];
            const int32_t r_st = cm->cnum[v];
            const int32_t l_jmin = bands->jmin[l_st];
            const int32_t l_jmax = bands->jmax[l_st];
            const int32_t r_jmin = bands->jmin[r_st];
            const int32_t r_jmax = bands->jmax[r_st];
            if (l_jmin > l_jmax || r_jmin > r_jmax) continue;
            const uint32_t l_base = bands->state_row_base[l_st];
            const uint32_t r_base = bands->state_row_base[r_st];

            int32_t j0 = (jmin > r_jmin) ? jmin : r_jmin;
            int32_t j1 = (jmax < r_jmax) ? jmax : r_jmax;

            for (int32_t j = j0; j <= j1; ++j) {
                ifast_row_band_t dst = rows[v_base + (uint32_t)(j - jmin)];
                if (dst.dlo > dst.dhi) continue;
                ifast_row_band_t r_row = rows[r_base + (uint32_t)(j - r_jmin)];
                if (r_row.dlo > r_row.dhi) continue;

                const int32_t dlo = (int32_t)dst.dlo;
                const int32_t dhi = (int32_t)dst.dhi;
                const int32_t r_dlo = (int32_t)r_row.dlo;
                const int32_t r_dhi = (int32_t)r_row.dhi;

                int32_t k_min = r_dlo;
                if (j - l_jmax > k_min) k_min = j - l_jmax;
                int32_t k_max = r_dhi;
                if (j - l_jmin < k_max) k_max = j - l_jmin;
                if (dhi < k_max) k_max = dhi;
                if (k_min > k_max) continue;

                float* dst_base = alpha + dst.off;
                const float* r_ptr = alpha + r_row.off;
                for (int32_t k = k_min; k <= k_max; ++k) {
                    float r_val = r_ptr[k - r_dlo];
                    if (r_val <= CM_NEG_INF * 0.5f) continue;
                    int32_t jl = j - k;
                    ifast_row_band_t l_row = rows[l_base + (uint32_t)(jl - l_jmin)];
                    if (l_row.dlo > l_row.dhi) continue;
                    int32_t l_dlo = (int32_t)l_row.dlo;
                    int32_t l_dhi = (int32_t)l_row.dhi;
                    int32_t d_start = (dlo > k + l_dlo) ? dlo : (k + l_dlo);
                    int32_t d_end = dhi;
                    if (j < d_end) d_end = j;
                    if (k + l_dhi < d_end) d_end = k + l_dhi;
                    if (d_start > d_end) continue;
                    size_t count = (size_t)(d_end - d_start + 1);
                    CM_RELAX_INSIDE(
                        dst_base + (d_start - dlo),
                        alpha + l_row.off + (d_start - k - l_dlo),
                        r_val,
                        count
                    );
                }
            }
            continue;
        }

        const int32_t cf = cm->cfirst[v];
        const int32_t cn = (cm->cnum[v] > 0) ? cm->cnum[v] : 0;
        int32_t j_shift = 0, d_shift = 0;
        if (st == CM_ST_MP) { j_shift = 1; d_shift = 2; }
        else if (st == CM_ST_MR || st == CM_ST_IR) { j_shift = 1; d_shift = 1; }
        else if (st == CM_ST_ML || st == CM_ST_IL) { j_shift = 0; d_shift = 1; }

        const int has_self_loop = (st == CM_ST_IL || st == CM_ST_IR);
        const float* tsc_v = cm->tsc + (size_t)v * 6u;
        const float self_tsc = has_self_loop ? tsc_v[0] : CM_NEG_INF;
        const float endsc_v = cm->endsc[v];
        const int use_local_end = (!glocal && endsc_v > CM_NEG_INF * 0.5f);
        float extra_t_shift = 0.0f;
        if (v == 0) {
            extra_t_shift = root_scale;
        } else if (use_local_end) {
            float pe = exp2f(endsc_v);
            extra_t_shift = (pe < 0.999f) ? log2f(1.0f - pe) : 0.0f;
        }
        const int32_t start_x = has_self_loop ? 1 : 0;
        const float* esc_s_v = cm->esc_singlet + (size_t)v * 5u;
        const float* esc_pr_v = cm->esc_pair_r + (size_t)v * 25u;

        int32_t n_act = 0;
        float act_tsc[6];
        int32_t act_jmin[6];
        int32_t act_jmax[6];
        uint32_t act_base[6];
        for (int32_t x = start_x; x < cn && n_act < 6; ++x) {
            int32_t y = cf + x;
            float tsc = tsc_v[x] + extra_t_shift;
            if (tsc <= CM_NEG_INF * 0.5f || y >= M) continue;
            int32_t y_jm = bands->jmin[y];
            int32_t y_jx = bands->jmax[y];
            if (y_jm > y_jx) continue;
            act_tsc[n_act] = tsc;
            act_jmin[n_act] = y_jm;
            act_jmax[n_act] = y_jx;
            act_base[n_act] = bands->state_row_base[y];
            n_act++;
        }

        int32_t j0 = (jmin > j_shift) ? jmin : j_shift;
        for (int32_t j = j0; j <= jmax; ++j) {
            ifast_row_band_t dst = bands->rows[v_base + (uint32_t)(j - jmin)];
            if (dst.dlo > dst.dhi) continue;
            const int32_t dlo = (int32_t)dst.dlo;
            int32_t dhi = (int32_t)dst.dhi;
            if (j < dhi) dhi = j;
            const int32_t min_d = (dlo > d_shift) ? dlo : d_shift;
            if (min_d > dhi) continue;

            float* dst_base = alpha + dst.off;
            const int32_t j_child = j - j_shift;

            if (use_local_end) {
                float cur_el = endsc_v + el_self * (float)(min_d - d_shift);
                for (int32_t d = min_d; d <= dhi; ++d) {
                    dst_base[d - dlo] = cur_el;
                    cur_el += el_self;
                }
            }

            for (int32_t ax = 0; ax < n_act; ++ax) {
                if (j_child < act_jmin[ax] || j_child > act_jmax[ax]) continue;
                ifast_row_band_t y_row = bands->rows[act_base[ax] + (uint32_t)(j_child - act_jmin[ax])];
                if (y_row.dlo > y_row.dhi) continue;
                int32_t y_dlo = (int32_t)y_row.dlo;
                int32_t y_dhi = (int32_t)y_row.dhi;
                int32_t d_start = (min_d > y_dlo + d_shift) ? min_d : (y_dlo + d_shift);
                int32_t d_end = (dhi < y_dhi + d_shift) ? dhi : (y_dhi + d_shift);
                if (d_start > d_end) continue;
                CM_RELAX_INSIDE(
                    dst_base + (d_start - dlo),
                    alpha + y_row.off + (d_start - d_shift - y_dlo),
                    act_tsc[ax],
                    (size_t)(d_end - d_start + 1)
                );
            }

            if (st == CM_ST_IR && self_tsc > CM_NEG_INF * 0.5f && j > jmin) {
                ifast_row_band_t prev_row = bands->rows[v_base + (uint32_t)(j - 1 - jmin)];
                if (prev_row.dlo <= prev_row.dhi) {
                    int32_t p_dlo = (int32_t)prev_row.dlo;
                    int32_t p_dhi = (int32_t)prev_row.dhi;
                    int32_t d_start = (min_d > p_dlo + 1) ? min_d : (p_dlo + 1);
                    int32_t d_end = (dhi < p_dhi + 1) ? dhi : (p_dhi + 1);
                    if (d_start <= d_end) {
                        CM_RELAX_INSIDE(
                            dst_base + (d_start - dlo),
                            alpha + prev_row.off + (d_start - 1 - p_dlo),
                            self_tsc,
                            (size_t)(d_end - d_start + 1)
                        );
                    }
                }
            }

            if (st == CM_ST_MP) {
                uint8_t sym_r = seq[j - 1];
                if (sym_r > 4) sym_r = 4;
                const float* ep = esc_pr_v + (size_t)sym_r * 5u;
                float* dp = dst_base + (min_d - dlo);
                const uint8_t* sp = seq + (j - min_d);
                int32_t cnt = dhi - min_d + 1;
                for (int32_t k = 0; k < cnt; ++k) {
                    uint8_t sym_l = sp[-k];
                    if (sym_l > 4) sym_l = 4;
                    dp[k] += ep[sym_l];
                }
            } else if (st == CM_ST_ML) {
                float* dp = dst_base + (min_d - dlo);
                const uint8_t* sp = seq + (j - min_d);
                int32_t cnt = dhi - min_d + 1;
                for (int32_t k = 0; k < cnt; ++k) {
                    uint8_t sym_l = sp[-k];
                    if (sym_l > 4) sym_l = 4;
                    dp[k] += esc_s_v[sym_l];
                }
            } else if (st == CM_ST_MR || st == CM_ST_IR) {
                uint8_t sym_r = seq[j - 1];
                if (sym_r > 4) sym_r = 4;
                float esc = esc_s_v[sym_r];
                CM_ADD_CONST(dst_base + (min_d - dlo), esc, (size_t)(dhi - min_d + 1));
            } else if (st == CM_ST_IL) {
                for (int32_t d = min_d; d <= dhi; ++d) {
                    int32_t idx = d - dlo;
                    float val = dst_base[idx];
                    if (d > dlo && self_tsc > CM_NEG_INF * 0.5f) {
                        float prev = dst_base[idx - 1] + self_tsc;
                        val = CM_LOG2_SUM_EXP_S(val, prev);
                    }
                    uint8_t sym_l = seq[j - d];
                    if (sym_l > 4) sym_l = 4;
                    dst_base[idx] = val + esc_s_v[sym_l];
                }
            }

            if (v == 0 && !glocal) {
                const int32_t n_beg = cm->n_begin;
                const int32_t* beg_v = cm->begin_v;
                const float* beg_sc = cm->begin_sc;
                for (int32_t bi = 0; bi < n_beg; ++bi) {
                    int32_t vb = beg_v[bi];
                    if (j < bands->jmin[vb] || j > bands->jmax[vb]) continue;
                    ifast_row_band_t y_row = bands->rows[bands->state_row_base[vb] + (uint32_t)(j - bands->jmin[vb])];
                    if (y_row.dlo > y_row.dhi) continue;
                    int32_t y_dlo = (int32_t)y_row.dlo;
                    int32_t y_dhi = (int32_t)y_row.dhi;
                    int32_t d_start = (min_d > y_dlo) ? min_d : y_dlo;
                    int32_t d_end = (dhi < y_dhi) ? dhi : y_dhi;
                    if (d_start > d_end) continue;
                    CM_RELAX_INSIDE(
                        dst_base + (d_start - dlo),
                        alpha + y_row.off + (d_start - y_dlo),
                        beg_sc[bi],
                        (size_t)(d_end - d_start + 1)
                    );
                }
            }
        }
    }
    (void)env_len;
}

float CM_DP_FN(
    const ifast_cm_dp_model_t* cm,
    const ifast_cm_bands_t* bands,
    const uint8_t* seq,
    int32_t env_len,
    int32_t glocal,
    int32_t is_inside,
    float* alpha,
    int32_t* out_best_i,
    int32_t* out_best_j
) {
    if (is_inside) {
        cm_dp_inside_impl(cm, bands, seq, env_len, glocal, alpha);
    } else {
        cm_dp_cyk_impl(cm, bands, seq, env_len, glocal, alpha);
    }

    float best_sc = CM_NEG_INF;
    int32_t best_i = 1;
    int32_t best_j = 1;
    int32_t jmin0 = (bands->jmin[0] > 1) ? bands->jmin[0] : 1;
    int32_t jmax0 = (bands->jmax[0] < env_len) ? bands->jmax[0] : env_len;
    uint32_t base0 = bands->state_row_base[0];
    int32_t jm0_raw = bands->jmin[0];

    for (int32_t j = jmin0; j <= jmax0; ++j) {
        ifast_row_band_t rb = bands->rows[base0 + (uint32_t)(j - jm0_raw)];
        if (rb.dlo > rb.dhi) continue;
        int32_t dlo0 = (int32_t)rb.dlo;
        int32_t d_s = (dlo0 > 1) ? dlo0 : 1;
        int32_t d_e = (int32_t)rb.dhi;
        if (j < d_e) d_e = j;
        const float* rp = alpha + rb.off;
        for (int32_t d = d_s; d <= d_e; ++d) {
            float sc = rp[d - dlo0];
            if (sc > best_sc) {
                best_sc = sc;
                best_j = j;
                best_i = j - d + 1;
            }
        }
    }
    if (out_best_i) *out_best_i = best_i;
    if (out_best_j) *out_best_j = best_j;
    return best_sc;
}
