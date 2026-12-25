#include "raxml_simd.h"
#include "raxml_simd_common.h"
#include <immintrin.h>

static inline void raxml_rescale_lanes8(
    int32_t rs, int32_t p, int32_t stride, __mmask8 mask,
    double *out_clv, int32_t *out_scale)
{
    for (int lane = 0; lane < 8; lane++) {
        if (mask & (1u << lane)) {
            for (int32_t k = 0; k < rs; k++) {
                out_clv[k * stride + p + lane] = out_clv[k * stride + p + lane] * RAXML_SCALE_UP;
            }
            out_scale[p + lane] += 1;
        }
    }
}

void raxml_clv_tt_dna4_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 4;
    const __m512d vthresh = _mm512_set1_pd(RAXML_SCALE_THRESH);
    const __m512d vzero = _mm512_setzero_pd();
    int32_t p = p_start;
    for (; p + 8 <= p_end; p += 8) {
        const double *tl[8], *tr[8];
        for (int i = 0; i < 8; i++) {
            tl[i] = tbl_l + ((int32_t)tip_l[p + i]) * rs;
            tr[i] = tbl_r + ((int32_t)tip_r[p + i]) * rs;
        }
        __m512d vmax = vzero;
        for (int32_t k = 0; k < rs; k++) {
            __m512d vl = _mm512_set_pd(tl[7][k], tl[6][k], tl[5][k], tl[4][k], tl[3][k], tl[2][k], tl[1][k], tl[0][k]);
            __m512d vr = _mm512_set_pd(tr[7][k], tr[6][k], tr[5][k], tr[4][k], tr[3][k], tr[2][k], tr[1][k], tr[0][k]);
            __m512d v = _mm512_mul_pd(vl, vr);
            _mm512_storeu_pd(out_clv + k * stride + p, v);
            vmax = _mm512_max_pd(vmax, v);
        }
        for (int i = 0; i < 8; i++) out_scale[p + i] = 0;
        __mmask8 mask = _mm512_cmp_pd_mask(vmax, vthresh, _CMP_LT_OQ) & _mm512_cmp_pd_mask(vmax, vzero, _CMP_GT_OQ);
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes8(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_tt_dna4_avx2(R, p, p_end, stride, tip_l, tip_r, tbl_l, tbl_r, out_clv, out_scale);
    }
}

void raxml_clv_ti_dna4_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 4;
    const __m512d vthresh = _mm512_set1_pd(RAXML_SCALE_THRESH);
    const __m512d vzero = _mm512_setzero_pd();
    int32_t p = p_start;
    for (; p + 8 <= p_end; p += 8) {
        const double *tl[8];
        for (int i = 0; i < 8; i++) tl[i] = tbl_l + ((int32_t)tip_l[p + i]) * rs;
        __m512d vmax = vzero;
        for (int32_t r = 0; r < R; r++) {
            const double *pm = pr + r * 16;
            __m512d b0 = _mm512_loadu_pd(clv_r + (r * 4 + 0) * stride + p);
            __m512d b1 = _mm512_loadu_pd(clv_r + (r * 4 + 1) * stride + p);
            __m512d b2 = _mm512_loadu_pd(clv_r + (r * 4 + 2) * stride + p);
            __m512d b3 = _mm512_loadu_pd(clv_r + (r * 4 + 3) * stride + p);
            for (int32_t s = 0; s < 4; s++) {
                const double *row = pm + s * 4;
                __m512d acc = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(row[0]), b0), _mm512_mul_pd(_mm512_set1_pd(row[1]), b1)),
                    _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(row[2]), b2), _mm512_mul_pd(_mm512_set1_pd(row[3]), b3)));
                int32_t k = r * 4 + s;
                __m512d vl = _mm512_set_pd(tl[7][k], tl[6][k], tl[5][k], tl[4][k], tl[3][k], tl[2][k], tl[1][k], tl[0][k]);
                __m512d v = _mm512_mul_pd(vl, acc);
                _mm512_storeu_pd(out_clv + k * stride + p, v);
                vmax = _mm512_max_pd(vmax, v);
            }
        }
        for (int i = 0; i < 8; i++) out_scale[p + i] = sc_r[p + i];
        __mmask8 mask = _mm512_cmp_pd_mask(vmax, vthresh, _CMP_LT_OQ) & _mm512_cmp_pd_mask(vmax, vzero, _CMP_GT_OQ);
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes8(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_ti_dna4_avx2(R, p, p_end, stride, tip_l, tbl_l, clv_r, sc_r, pr, out_clv, out_scale);
    }
}

void raxml_clv_ii_dna4_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 4;
    const __m512d vthresh = _mm512_set1_pd(RAXML_SCALE_THRESH);
    const __m512d vzero = _mm512_setzero_pd();
    int32_t p = p_start;
    for (; p + 8 <= p_end; p += 8) {
        __m512d vmax = vzero;
        for (int32_t r = 0; r < R; r++) {
            const double *pml = pl + r * 16;
            const double *pmr = pr + r * 16;
            __m512d a0 = _mm512_loadu_pd(clv_l + (r * 4 + 0) * stride + p);
            __m512d a1 = _mm512_loadu_pd(clv_l + (r * 4 + 1) * stride + p);
            __m512d a2 = _mm512_loadu_pd(clv_l + (r * 4 + 2) * stride + p);
            __m512d a3 = _mm512_loadu_pd(clv_l + (r * 4 + 3) * stride + p);
            __m512d b0 = _mm512_loadu_pd(clv_r + (r * 4 + 0) * stride + p);
            __m512d b1 = _mm512_loadu_pd(clv_r + (r * 4 + 1) * stride + p);
            __m512d b2 = _mm512_loadu_pd(clv_r + (r * 4 + 2) * stride + p);
            __m512d b3 = _mm512_loadu_pd(clv_r + (r * 4 + 3) * stride + p);
            for (int32_t s = 0; s < 4; s++) {
                const double *rl = pml + s * 4;
                const double *rr = pmr + s * 4;
                __m512d lv = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(rl[0]), a0), _mm512_mul_pd(_mm512_set1_pd(rl[1]), a1)),
                    _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(rl[2]), a2), _mm512_mul_pd(_mm512_set1_pd(rl[3]), a3)));
                __m512d rv = _mm512_add_pd(
                    _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(rr[0]), b0), _mm512_mul_pd(_mm512_set1_pd(rr[1]), b1)),
                    _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(rr[2]), b2), _mm512_mul_pd(_mm512_set1_pd(rr[3]), b3)));
                __m512d v = _mm512_mul_pd(lv, rv);
                _mm512_storeu_pd(out_clv + (r * 4 + s) * stride + p, v);
                vmax = _mm512_max_pd(vmax, v);
            }
        }
        for (int i = 0; i < 8; i++) out_scale[p + i] = sc_l[p + i] + sc_r[p + i];
        __mmask8 mask = _mm512_cmp_pd_mask(vmax, vthresh, _CMP_LT_OQ) & _mm512_cmp_pd_mask(vmax, vzero, _CMP_GT_OQ);
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes8(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_ii_dna4_avx2(R, p, p_end, stride, clv_l, sc_l, pl, clv_r, sc_r, pr, out_clv, out_scale);
    }
}

void raxml_clv_tt_aa20_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 20;
    const __m512d vthresh = _mm512_set1_pd(RAXML_SCALE_THRESH);
    const __m512d vzero = _mm512_setzero_pd();
    int32_t p = p_start;
    for (; p + 8 <= p_end; p += 8) {
        const double *tl[8], *tr[8];
        for (int i = 0; i < 8; i++) {
            tl[i] = tbl_l + ((int32_t)tip_l[p + i]) * rs;
            tr[i] = tbl_r + ((int32_t)tip_r[p + i]) * rs;
        }
        __m512d vmax = vzero;
        for (int32_t k = 0; k < rs; k++) {
            __m512d vl = _mm512_set_pd(tl[7][k], tl[6][k], tl[5][k], tl[4][k], tl[3][k], tl[2][k], tl[1][k], tl[0][k]);
            __m512d vr = _mm512_set_pd(tr[7][k], tr[6][k], tr[5][k], tr[4][k], tr[3][k], tr[2][k], tr[1][k], tr[0][k]);
            __m512d v = _mm512_mul_pd(vl, vr);
            _mm512_storeu_pd(out_clv + k * stride + p, v);
            vmax = _mm512_max_pd(vmax, v);
        }
        for (int i = 0; i < 8; i++) out_scale[p + i] = 0;
        __mmask8 mask = _mm512_cmp_pd_mask(vmax, vthresh, _CMP_LT_OQ) & _mm512_cmp_pd_mask(vmax, vzero, _CMP_GT_OQ);
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes8(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_tt_aa20_avx2(R, p, p_end, stride, tip_l, tip_r, tbl_l, tbl_r, out_clv, out_scale);
    }
}

void raxml_clv_ti_aa20_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 20;
    const __m512d vthresh = _mm512_set1_pd(RAXML_SCALE_THRESH);
    const __m512d vzero = _mm512_setzero_pd();
    int32_t p = p_start;
    for (; p + 8 <= p_end; p += 8) {
        const double *tl[8];
        for (int i = 0; i < 8; i++) tl[i] = tbl_l + ((int32_t)tip_l[p + i]) * rs;
        __m512d vmax = vzero;
        for (int32_t r = 0; r < R; r++) {
            const double *pm = pr + r * 400;
            __m512d bv[20];
            for (int32_t j = 0; j < 20; j++) {
                bv[j] = _mm512_loadu_pd(clv_r + (r * 20 + j) * stride + p);
            }
            for (int32_t s = 0; s < 20; s += 4) {
                const double *r0 = pm + (s + 0) * 20;
                const double *r1 = pm + (s + 1) * 20;
                const double *r2 = pm + (s + 2) * 20;
                const double *r3 = pm + (s + 3) * 20;
                __m512d a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
                for (int32_t j = 0; j < 20; j++) {
                    __m512d b = bv[j];
                    a0 = _mm512_add_pd(a0, _mm512_mul_pd(_mm512_set1_pd(r0[j]), b));
                    a1 = _mm512_add_pd(a1, _mm512_mul_pd(_mm512_set1_pd(r1[j]), b));
                    a2 = _mm512_add_pd(a2, _mm512_mul_pd(_mm512_set1_pd(r2[j]), b));
                    a3 = _mm512_add_pd(a3, _mm512_mul_pd(_mm512_set1_pd(r3[j]), b));
                }
                for (int32_t q = 0; q < 4; q++) {
                    int32_t k = r * 20 + s + q;
                    __m512d aq = (q == 0) ? a0 : (q == 1) ? a1 : (q == 2) ? a2 : a3;
                    __m512d vl = _mm512_set_pd(tl[7][k], tl[6][k], tl[5][k], tl[4][k], tl[3][k], tl[2][k], tl[1][k], tl[0][k]);
                    __m512d v = _mm512_mul_pd(vl, aq);
                    _mm512_storeu_pd(out_clv + k * stride + p, v);
                    vmax = _mm512_max_pd(vmax, v);
                }
            }
        }
        for (int i = 0; i < 8; i++) out_scale[p + i] = sc_r[p + i];
        __mmask8 mask = _mm512_cmp_pd_mask(vmax, vthresh, _CMP_LT_OQ) & _mm512_cmp_pd_mask(vmax, vzero, _CMP_GT_OQ);
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes8(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_ti_aa20_avx2(R, p, p_end, stride, tip_l, tbl_l, clv_r, sc_r, pr, out_clv, out_scale);
    }
}

void raxml_clv_ii_aa20_avx512(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 20;
    const __m512d vthresh = _mm512_set1_pd(RAXML_SCALE_THRESH);
    const __m512d vzero = _mm512_setzero_pd();
    int32_t p = p_start;
    for (; p + 8 <= p_end; p += 8) {
        __m512d vmax = vzero;
        for (int32_t r = 0; r < R; r++) {
            const double *pml = pl + r * 400;
            const double *pmr = pr + r * 400;
            __m512d av[20], bv[20];
            for (int32_t j = 0; j < 20; j++) {
                av[j] = _mm512_loadu_pd(clv_l + (r * 20 + j) * stride + p);
                bv[j] = _mm512_loadu_pd(clv_r + (r * 20 + j) * stride + p);
            }
            for (int32_t s = 0; s < 20; s += 4) {
                const double *rl0 = pml + (s + 0) * 20;
                const double *rl1 = pml + (s + 1) * 20;
                const double *rl2 = pml + (s + 2) * 20;
                const double *rl3 = pml + (s + 3) * 20;
                const double *rr0 = pmr + (s + 0) * 20;
                const double *rr1 = pmr + (s + 1) * 20;
                const double *rr2 = pmr + (s + 2) * 20;
                const double *rr3 = pmr + (s + 3) * 20;
                __m512d lv0 = vzero, lv1 = vzero, lv2 = vzero, lv3 = vzero;
                __m512d rv0 = vzero, rv1 = vzero, rv2 = vzero, rv3 = vzero;
                for (int32_t j = 0; j < 20; j++) {
                    __m512d a = av[j];
                    __m512d b = bv[j];
                    lv0 = _mm512_add_pd(lv0, _mm512_mul_pd(_mm512_set1_pd(rl0[j]), a));
                    lv1 = _mm512_add_pd(lv1, _mm512_mul_pd(_mm512_set1_pd(rl1[j]), a));
                    lv2 = _mm512_add_pd(lv2, _mm512_mul_pd(_mm512_set1_pd(rl2[j]), a));
                    lv3 = _mm512_add_pd(lv3, _mm512_mul_pd(_mm512_set1_pd(rl3[j]), a));
                    rv0 = _mm512_add_pd(rv0, _mm512_mul_pd(_mm512_set1_pd(rr0[j]), b));
                    rv1 = _mm512_add_pd(rv1, _mm512_mul_pd(_mm512_set1_pd(rr1[j]), b));
                    rv2 = _mm512_add_pd(rv2, _mm512_mul_pd(_mm512_set1_pd(rr2[j]), b));
                    rv3 = _mm512_add_pd(rv3, _mm512_mul_pd(_mm512_set1_pd(rr3[j]), b));
                }
                int32_t k0 = r * 20 + s;
                __m512d v0 = _mm512_mul_pd(lv0, rv0);
                __m512d v1 = _mm512_mul_pd(lv1, rv1);
                __m512d v2 = _mm512_mul_pd(lv2, rv2);
                __m512d v3 = _mm512_mul_pd(lv3, rv3);
                _mm512_storeu_pd(out_clv + (k0 + 0) * stride + p, v0);
                _mm512_storeu_pd(out_clv + (k0 + 1) * stride + p, v1);
                _mm512_storeu_pd(out_clv + (k0 + 2) * stride + p, v2);
                _mm512_storeu_pd(out_clv + (k0 + 3) * stride + p, v3);
                vmax = _mm512_max_pd(vmax, _mm512_max_pd(_mm512_max_pd(v0, v1), _mm512_max_pd(v2, v3)));
            }
        }
        for (int i = 0; i < 8; i++) out_scale[p + i] = sc_l[p + i] + sc_r[p + i];
        __mmask8 mask = _mm512_cmp_pd_mask(vmax, vthresh, _CMP_LT_OQ) & _mm512_cmp_pd_mask(vmax, vzero, _CMP_GT_OQ);
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes8(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_ii_aa20_avx2(R, p, p_end, stride, clv_l, sc_l, pl, clv_r, sc_r, pr, out_clv, out_scale);
    }
}

void raxml_spec_ti_avx512(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *w_tip,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale)
{
    const __m512d vzero = _mm512_setzero_pd();
    int32_t p = p_start;
    for (; p + 8 <= p_end; p += 8) {
        const double *xl[8];
        for (int i = 0; i < 8; i++) {
            xl[i] = w_tip + ((int32_t)tip_l[p + i]) * S;
            out_scale[p + i] = sc_r[p + i];
        }
        for (int32_t r = 0; r < R; r++) {
            __m512d bv[20];
            for (int32_t j = 0; j < S; j++) {
                bv[j] = _mm512_loadu_pd(clv_r + (r * S + j) * stride + p);
            }
            for (int32_t m = 0; m < S; m += 4) {
                const double *w0 = w_mat + (m + 0) * S;
                const double *w1 = w_mat + (m + 1) * S;
                const double *w2 = w_mat + (m + 2) * S;
                const double *w3 = w_mat + (m + 3) * S;
                __m512d y0 = vzero, y1 = vzero, y2 = vzero, y3 = vzero;
                for (int32_t j = 0; j < S; j++) {
                    __m512d b = bv[j];
                    y0 = _mm512_add_pd(y0, _mm512_mul_pd(_mm512_set1_pd(w0[j]), b));
                    y1 = _mm512_add_pd(y1, _mm512_mul_pd(_mm512_set1_pd(w1[j]), b));
                    y2 = _mm512_add_pd(y2, _mm512_mul_pd(_mm512_set1_pd(w2[j]), b));
                    y3 = _mm512_add_pd(y3, _mm512_mul_pd(_mm512_set1_pd(w3[j]), b));
                }
                for (int32_t q = 0; q < 4; q++) {
                    __m512d yq = (q == 0) ? y0 : (q == 1) ? y1 : (q == 2) ? y2 : y3;
                    int32_t mq = m + q;
                    __m512d xq = _mm512_set_pd(xl[7][mq], xl[6][mq], xl[5][mq], xl[4][mq], xl[3][mq], xl[2][mq], xl[1][mq], xl[0][mq]);
                    _mm512_storeu_pd(out_z + (r * S + mq) * stride + p, _mm512_mul_pd(xq, yq));
                }
            }
        }
    }
    if (p < p_end) {
        raxml_spec_ti_avx2(S, R, p, p_end, stride, tip_l, w_tip, clv_r, sc_r, w_mat, out_z, out_scale);
    }
}

void raxml_spec_ii_avx512(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale)
{
    const __m512d vzero = _mm512_setzero_pd();
    int32_t p = p_start;
    for (; p + 8 <= p_end; p += 8) {
        for (int i = 0; i < 8; i++) out_scale[p + i] = sc_l[p + i] + sc_r[p + i];
        for (int32_t r = 0; r < R; r++) {
            __m512d av[20], bv[20];
            for (int32_t j = 0; j < S; j++) {
                av[j] = _mm512_loadu_pd(clv_l + (r * S + j) * stride + p);
                bv[j] = _mm512_loadu_pd(clv_r + (r * S + j) * stride + p);
            }
            for (int32_t m = 0; m < S; m += 4) {
                const double *w0 = w_mat + (m + 0) * S;
                const double *w1 = w_mat + (m + 1) * S;
                const double *w2 = w_mat + (m + 2) * S;
                const double *w3 = w_mat + (m + 3) * S;
                __m512d x0 = vzero, x1 = vzero, x2 = vzero, x3 = vzero;
                __m512d y0 = vzero, y1 = vzero, y2 = vzero, y3 = vzero;
                for (int32_t j = 0; j < S; j++) {
                    __m512d a = av[j];
                    __m512d b = bv[j];
                    __m512d mw0 = _mm512_set1_pd(w0[j]);
                    __m512d mw1 = _mm512_set1_pd(w1[j]);
                    __m512d mw2 = _mm512_set1_pd(w2[j]);
                    __m512d mw3 = _mm512_set1_pd(w3[j]);
                    x0 = _mm512_add_pd(x0, _mm512_mul_pd(mw0, a));
                    x1 = _mm512_add_pd(x1, _mm512_mul_pd(mw1, a));
                    x2 = _mm512_add_pd(x2, _mm512_mul_pd(mw2, a));
                    x3 = _mm512_add_pd(x3, _mm512_mul_pd(mw3, a));
                    y0 = _mm512_add_pd(y0, _mm512_mul_pd(mw0, b));
                    y1 = _mm512_add_pd(y1, _mm512_mul_pd(mw1, b));
                    y2 = _mm512_add_pd(y2, _mm512_mul_pd(mw2, b));
                    y3 = _mm512_add_pd(y3, _mm512_mul_pd(mw3, b));
                }
                _mm512_storeu_pd(out_z + (r * S + m + 0) * stride + p, _mm512_mul_pd(x0, y0));
                _mm512_storeu_pd(out_z + (r * S + m + 1) * stride + p, _mm512_mul_pd(x1, y1));
                _mm512_storeu_pd(out_z + (r * S + m + 2) * stride + p, _mm512_mul_pd(x2, y2));
                _mm512_storeu_pd(out_z + (r * S + m + 3) * stride + p, _mm512_mul_pd(x3, y3));
            }
        }
    }
    if (p < p_end) {
        raxml_spec_ii_avx2(S, R, p, p_end, stride, clv_l, sc_l, clv_r, sc_r, w_mat, out_z, out_scale);
    }
}

void raxml_spec_eval_avx512(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *z_buf, const int32_t *sc_tot,
    const double *weights, const double *invar_pi, double pinv,
    const double *e0, const double *e1, const double *e2,
    int32_t compute_derivs,
    double *chunk_lnl, double *chunk_dl, double *chunk_d2l)
{
    const double inv_r = 1.0 / (double)R;
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d vinvr = _mm512_set1_pd(inv_r);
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
        int32_t p = c_start;
        for (; p + 8 <= c_end; p += 8) {
            __m512d vl = vzero, vd1 = vzero, vd2 = vzero;
            if (compute_derivs) {
                for (int32_t r = 0; r < R; r++) {
                    __m512d lr = vzero, d1r = vzero, d2r = vzero;
                    const double *er0 = e0 + r * S;
                    const double *er1 = e1 + r * S;
                    const double *er2 = e2 + r * S;
                    for (int32_t m = 0; m < S; m++) {
                        __m512d z = _mm512_loadu_pd(z_buf + (r * S + m) * stride + p);
                        lr  = _mm512_add_pd(lr,  _mm512_mul_pd(z, _mm512_set1_pd(er0[m])));
                        d1r = _mm512_add_pd(d1r, _mm512_mul_pd(z, _mm512_set1_pd(er1[m])));
                        d2r = _mm512_add_pd(d2r, _mm512_mul_pd(z, _mm512_set1_pd(er2[m])));
                    }
                    vl  = _mm512_add_pd(vl,  lr);
                    vd1 = _mm512_add_pd(vd1, d1r);
                    vd2 = _mm512_add_pd(vd2, d2r);
                }
            } else {
                for (int32_t r = 0; r < R; r++) {
                    __m512d lr = vzero;
                    const double *er0 = e0 + r * S;
                    for (int32_t m = 0; m < S; m++) {
                        __m512d z = _mm512_loadu_pd(z_buf + (r * S + m) * stride + p);
                        lr = _mm512_add_pd(lr, _mm512_mul_pd(z, _mm512_set1_pd(er0[m])));
                    }
                    vl = _mm512_add_pd(vl, lr);
                }
            }
            double sl[8];
            double sd1[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            double sd2[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            _mm512_storeu_pd(sl, _mm512_mul_pd(vl, vinvr));
            if (compute_derivs) {
                _mm512_storeu_pd(sd1, _mm512_mul_pd(vd1, vinvr));
                _mm512_storeu_pd(sd2, _mm512_mul_pd(vd2, vinvr));
            }
            for (int32_t lane = 0; lane < 8; lane++) {
                int32_t pp = p + lane;
                raxml_site_combine(
                    sl[lane], sd1[lane], sd2[lane],
                    sc_tot[pp], weights[pp], invar_pi ? invar_pi[pp] : 0.0, pinv,
                    compute_derivs,
                    &a_lnl[pp - c_start], &a_dl[pp - c_start], &a_d2l[pp - c_start]);
            }
        }
        for (; p < c_end; p++) {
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
            raxml_site_combine(
                l_sum * inv_r, dl_sum * inv_r, d2l_sum * inv_r,
                sc_tot[p], weights[p], invar_pi ? invar_pi[p] : 0.0, pinv,
                compute_derivs,
                &a_lnl[p - c_start], &a_dl[p - c_start], &a_d2l[p - c_start]);
        }
        chunk_lnl[c_idx] = raxml_reduce64_tree(a_lnl);
        if (compute_derivs) {
            chunk_dl[c_idx] = raxml_reduce64_tree(a_dl);
            chunk_d2l[c_idx] = raxml_reduce64_tree(a_d2l);
        }
    }
}

void raxml_build_qs_inn_avx512(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_s, const int32_t *sc_s, const double *ps, const double *pi,
    double *out_qs, int32_t *out_sc_s)
{
    const __m512d vzero = _mm512_setzero_pd();
    const int32_t ss = S * S;
    int32_t p = p_start;
    for (; p + 8 <= p_end; p += 8) {
        for (int i = 0; i < 8; i++) out_sc_s[p + i] = sc_s[p + i];
        for (int32_t r = 0; r < R; r++) {
            const double *pm = ps + r * ss;
            __m512d sv[20];
            for (int32_t j = 0; j < S; j++) sv[j] = _mm512_loadu_pd(clv_s + (r * S + j) * stride + p);
            if (S == 4) {
                for (int32_t s = 0; s < 4; s++) {
                    const double *row = pm + s * 4;
                    __m512d acc = _mm512_add_pd(
                        _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(row[0]), sv[0]), _mm512_mul_pd(_mm512_set1_pd(row[1]), sv[1])),
                        _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(row[2]), sv[2]), _mm512_mul_pd(_mm512_set1_pd(row[3]), sv[3])));
                    _mm512_storeu_pd(out_qs + (r * 4 + s) * stride + p, _mm512_mul_pd(_mm512_set1_pd(pi[s]), acc));
                }
            } else {
                for (int32_t s = 0; s < 20; s += 4) {
                    const double *r0 = pm + (s + 0) * 20;
                    const double *r1 = pm + (s + 1) * 20;
                    const double *r2 = pm + (s + 2) * 20;
                    const double *r3 = pm + (s + 3) * 20;
                    __m512d a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
                    for (int32_t j = 0; j < 20; j++) {
                        __m512d v = sv[j];
                        a0 = _mm512_add_pd(a0, _mm512_mul_pd(_mm512_set1_pd(r0[j]), v));
                        a1 = _mm512_add_pd(a1, _mm512_mul_pd(_mm512_set1_pd(r1[j]), v));
                        a2 = _mm512_add_pd(a2, _mm512_mul_pd(_mm512_set1_pd(r2[j]), v));
                        a3 = _mm512_add_pd(a3, _mm512_mul_pd(_mm512_set1_pd(r3[j]), v));
                    }
                    _mm512_storeu_pd(out_qs + (r * 20 + s + 0) * stride + p, _mm512_mul_pd(_mm512_set1_pd(pi[s + 0]), a0));
                    _mm512_storeu_pd(out_qs + (r * 20 + s + 1) * stride + p, _mm512_mul_pd(_mm512_set1_pd(pi[s + 1]), a1));
                    _mm512_storeu_pd(out_qs + (r * 20 + s + 2) * stride + p, _mm512_mul_pd(_mm512_set1_pd(pi[s + 2]), a2));
                    _mm512_storeu_pd(out_qs + (r * 20 + s + 3) * stride + p, _mm512_mul_pd(_mm512_set1_pd(pi[s + 3]), a3));
                }
            }
        }
    }
    if (p < p_end) {
        raxml_build_qs_inn_avx2(S, R, p, p_end, stride, clv_s, sc_s, ps, pi, out_qs, out_sc_s);
    }
}

void raxml_spr_screen_avx512(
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
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d vinvr = _mm512_set1_pd(inv_r);

    for (int32_t c_start = p_start; c_start < p_end; c_start += RAXML_CHUNK) {
        int32_t c_idx = c_start / RAXML_CHUNK;
        int32_t c_end = c_start + RAXML_CHUNK;
        if (c_end > p_end) c_end = p_end;
        double a_lnl[64];
        for (int32_t i = 0; i < 64; i++) a_lnl[i] = 0.0;

        int32_t p = c_start;
        for (; p + 8 <= c_end; p += 8) {
            int any_w = 0;
            for (int i = 0; i < 8; i++) if (weights[p + i] != 0.0) { any_w = 1; break; }
            if (!any_w) continue;
            const double *ta[8], *tb[8];
            if (is_tip_a) for (int i = 0; i < 8; i++) ta[i] = tbl_half + ((int32_t)tip_a[p + i]) * rs;
            if (is_tip_b) for (int i = 0; i < 8; i++) tb[i] = tbl_half + ((int32_t)tip_b[p + i]) * rs;

            __m512d vlsum = vzero;
            for (int32_t r = 0; r < R; r++) {
                const double *pm = p_half + r * ss;
                __m512d av[20], bv[20];
                if (!is_tip_a) for (int32_t j = 0; j < S; j++) av[j] = _mm512_loadu_pd(clv_a + (r * S + j) * stride + p);
                if (!is_tip_b) for (int32_t j = 0; j < S; j++) bv[j] = _mm512_loadu_pd(clv_b + (r * S + j) * stride + p);
                __m512d vlr = vzero;
                if (S == 4) {
                    for (int32_t s = 0; s < 4; s++) {
                        int32_t k = r * 4 + s;
                        __m512d lv, rv;
                        if (is_tip_a) {
                            lv = _mm512_set_pd(ta[7][k], ta[6][k], ta[5][k], ta[4][k], ta[3][k], ta[2][k], ta[1][k], ta[0][k]);
                        } else {
                            const double *row = pm + s * 4;
                            lv = _mm512_add_pd(
                                _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(row[0]), av[0]), _mm512_mul_pd(_mm512_set1_pd(row[1]), av[1])),
                                _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(row[2]), av[2]), _mm512_mul_pd(_mm512_set1_pd(row[3]), av[3])));
                        }
                        if (is_tip_b) {
                            rv = _mm512_set_pd(tb[7][k], tb[6][k], tb[5][k], tb[4][k], tb[3][k], tb[2][k], tb[1][k], tb[0][k]);
                        } else {
                            const double *row = pm + s * 4;
                            rv = _mm512_add_pd(
                                _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(row[0]), bv[0]), _mm512_mul_pd(_mm512_set1_pd(row[1]), bv[1])),
                                _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(row[2]), bv[2]), _mm512_mul_pd(_mm512_set1_pd(row[3]), bv[3])));
                        }
                        vlr = _mm512_add_pd(vlr, _mm512_mul_pd(_mm512_loadu_pd(qs_buf + k * stride + p), _mm512_mul_pd(lv, rv)));
                    }
                } else {
                    for (int32_t s = 0; s < 20; s += 4) {
                        const double *r0 = pm + (s + 0) * 20;
                        const double *r1 = pm + (s + 1) * 20;
                        const double *r2 = pm + (s + 2) * 20;
                        const double *r3 = pm + (s + 3) * 20;
                        __m512d lv0, lv1, lv2, lv3, rv0, rv1, rv2, rv3;
                        int32_t k0 = r * 20 + s;
                        if (is_tip_a) {
                            lv0 = _mm512_set_pd(ta[7][k0+0], ta[6][k0+0], ta[5][k0+0], ta[4][k0+0], ta[3][k0+0], ta[2][k0+0], ta[1][k0+0], ta[0][k0+0]);
                            lv1 = _mm512_set_pd(ta[7][k0+1], ta[6][k0+1], ta[5][k0+1], ta[4][k0+1], ta[3][k0+1], ta[2][k0+1], ta[1][k0+1], ta[0][k0+1]);
                            lv2 = _mm512_set_pd(ta[7][k0+2], ta[6][k0+2], ta[5][k0+2], ta[4][k0+2], ta[3][k0+2], ta[2][k0+2], ta[1][k0+2], ta[0][k0+2]);
                            lv3 = _mm512_set_pd(ta[7][k0+3], ta[6][k0+3], ta[5][k0+3], ta[4][k0+3], ta[3][k0+3], ta[2][k0+3], ta[1][k0+3], ta[0][k0+3]);
                        } else {
                            lv0 = vzero; lv1 = vzero; lv2 = vzero; lv3 = vzero;
                            for (int32_t j = 0; j < 20; j++) {
                                __m512d a = av[j];
                                lv0 = _mm512_add_pd(lv0, _mm512_mul_pd(_mm512_set1_pd(r0[j]), a));
                                lv1 = _mm512_add_pd(lv1, _mm512_mul_pd(_mm512_set1_pd(r1[j]), a));
                                lv2 = _mm512_add_pd(lv2, _mm512_mul_pd(_mm512_set1_pd(r2[j]), a));
                                lv3 = _mm512_add_pd(lv3, _mm512_mul_pd(_mm512_set1_pd(r3[j]), a));
                            }
                        }
                        if (is_tip_b) {
                            rv0 = _mm512_set_pd(tb[7][k0+0], tb[6][k0+0], tb[5][k0+0], tb[4][k0+0], tb[3][k0+0], tb[2][k0+0], tb[1][k0+0], tb[0][k0+0]);
                            rv1 = _mm512_set_pd(tb[7][k0+1], tb[6][k0+1], tb[5][k0+1], tb[4][k0+1], tb[3][k0+1], tb[2][k0+1], tb[1][k0+1], tb[0][k0+1]);
                            rv2 = _mm512_set_pd(tb[7][k0+2], tb[6][k0+2], tb[5][k0+2], tb[4][k0+2], tb[3][k0+2], tb[2][k0+2], tb[1][k0+2], tb[0][k0+2]);
                            rv3 = _mm512_set_pd(tb[7][k0+3], tb[6][k0+3], tb[5][k0+3], tb[4][k0+3], tb[3][k0+3], tb[2][k0+3], tb[1][k0+3], tb[0][k0+3]);
                        } else {
                            rv0 = vzero; rv1 = vzero; rv2 = vzero; rv3 = vzero;
                            for (int32_t j = 0; j < 20; j++) {
                                __m512d b = bv[j];
                                rv0 = _mm512_add_pd(rv0, _mm512_mul_pd(_mm512_set1_pd(r0[j]), b));
                                rv1 = _mm512_add_pd(rv1, _mm512_mul_pd(_mm512_set1_pd(r1[j]), b));
                                rv2 = _mm512_add_pd(rv2, _mm512_mul_pd(_mm512_set1_pd(r2[j]), b));
                                rv3 = _mm512_add_pd(rv3, _mm512_mul_pd(_mm512_set1_pd(r3[j]), b));
                            }
                        }
                        vlr = _mm512_add_pd(vlr, _mm512_mul_pd(_mm512_loadu_pd(qs_buf + (k0+0) * stride + p), _mm512_mul_pd(lv0, rv0)));
                        vlr = _mm512_add_pd(vlr, _mm512_mul_pd(_mm512_loadu_pd(qs_buf + (k0+1) * stride + p), _mm512_mul_pd(lv1, rv1)));
                        vlr = _mm512_add_pd(vlr, _mm512_mul_pd(_mm512_loadu_pd(qs_buf + (k0+2) * stride + p), _mm512_mul_pd(lv2, rv2)));
                        vlr = _mm512_add_pd(vlr, _mm512_mul_pd(_mm512_loadu_pd(qs_buf + (k0+3) * stride + p), _mm512_mul_pd(lv3, rv3)));
                    }
                }
                vlsum = _mm512_add_pd(vlsum, vlr);
            }
            double sl[8];
            _mm512_storeu_pd(sl, _mm512_mul_pd(vlsum, vinvr));
            for (int32_t lane = 0; lane < 8; lane++) {
                int32_t pp = p + lane;
                double w = weights[pp];
                if (w == 0.0) continue;
                int32_t sc = sc_s[pp] + (is_tip_a ? 0 : sc_a[pp]) + (is_tip_b ? 0 : sc_b[pp]);
                double o_dl = 0.0, o_d2l = 0.0;
                raxml_site_combine(sl[lane], 0.0, 0.0, sc, w, invar_pi ? invar_pi[pp] : 0.0, pinv, 0, &a_lnl[pp - c_start], &o_dl, &o_d2l);
            }
        }
        if (p < c_end) {
            double tmp_c = 0.0;
            /* Handle tail lanes identically via scalar */
            for (; p < c_end; p++) {
                double w = weights[p];
                if (w == 0.0) continue;
                int32_t sc = sc_s[p] + (is_tip_a ? 0 : sc_a[p]) + (is_tip_b ? 0 : sc_b[p]);
                double l_sum = 0.0;
                const double *ta = is_tip_a ? (tbl_half + ((int32_t)tip_a[p]) * rs) : NULL;
                const double *tb = is_tip_b ? (tbl_half + ((int32_t)tip_b[p]) * rs) : NULL;
                for (int32_t r = 0; r < R; r++) {
                    const double *pm = p_half + r * ss;
                    double av[20], bv[20];
                    if (!is_tip_a) for (int32_t j = 0; j < S; j++) av[j] = clv_a[(r * S + j) * stride + p];
                    if (!is_tip_b) for (int32_t j = 0; j < S; j++) bv[j] = clv_b[(r * S + j) * stride + p];
                    double lr = 0.0;
                    for (int32_t s = 0; s < S; s++) {
                        double lv, rv;
                        if (is_tip_a) lv = ta[r * S + s];
                        else {
                            const double *row = pm + s * S;
                            if (S == 4) lv = ((row[0] * av[0]) + (row[1] * av[1])) + ((row[2] * av[2]) + (row[3] * av[3]));
                            else { lv = 0.0; for (int32_t j = 0; j < S; j++) lv = lv + (row[j] * av[j]); }
                        }
                        if (is_tip_b) rv = tb[r * S + s];
                        else {
                            const double *row = pm + s * S;
                            if (S == 4) rv = ((row[0] * bv[0]) + (row[1] * bv[1])) + ((row[2] * bv[2]) + (row[3] * bv[3]));
                            else { rv = 0.0; for (int32_t j = 0; j < S; j++) rv = rv + (row[j] * bv[j]); }
                        }
                        lr = lr + (qs_buf[(r * S + s) * stride + p] * (lv * rv));
                    }
                    l_sum = l_sum + lr;
                }
                double o_dl = 0.0, o_d2l = 0.0;
                raxml_site_combine(l_sum * inv_r, 0.0, 0.0, sc, w, invar_pi ? invar_pi[p] : 0.0, pinv, 0, &a_lnl[p - c_start], &o_dl, &o_d2l);
            }
            (void)tmp_c;
        }
        chunk_lnl[c_idx] = raxml_reduce64_tree(a_lnl);
    }
}
