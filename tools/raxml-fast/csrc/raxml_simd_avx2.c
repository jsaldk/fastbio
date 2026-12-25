#include "raxml_simd.h"
#include "raxml_simd_common.h"
#include <immintrin.h>

static inline void raxml_rescale_lanes4(
    int32_t rs, int32_t p, int32_t stride, int mask,
    double *out_clv, int32_t *out_scale)
{
    for (int lane = 0; lane < 4; lane++) {
        if (mask & (1 << lane)) {
            for (int32_t k = 0; k < rs; k++) {
                out_clv[k * stride + p + lane] = out_clv[k * stride + p + lane] * RAXML_SCALE_UP;
            }
            out_scale[p + lane] += 1;
        }
    }
}

void raxml_clv_tt_dna4_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 4;
    const __m256d vthresh = _mm256_set1_pd(RAXML_SCALE_THRESH);
    const __m256d vzero = _mm256_setzero_pd();
    int32_t p = p_start;
    for (; p + 4 <= p_end; p += 4) {
        const double *tl0 = tbl_l + ((int32_t)tip_l[p + 0]) * rs;
        const double *tl1 = tbl_l + ((int32_t)tip_l[p + 1]) * rs;
        const double *tl2 = tbl_l + ((int32_t)tip_l[p + 2]) * rs;
        const double *tl3 = tbl_l + ((int32_t)tip_l[p + 3]) * rs;
        const double *tr0 = tbl_r + ((int32_t)tip_r[p + 0]) * rs;
        const double *tr1 = tbl_r + ((int32_t)tip_r[p + 1]) * rs;
        const double *tr2 = tbl_r + ((int32_t)tip_r[p + 2]) * rs;
        const double *tr3 = tbl_r + ((int32_t)tip_r[p + 3]) * rs;
        __m256d vmax = vzero;
        for (int32_t k = 0; k < rs; k++) {
            __m256d vl = _mm256_set_pd(tl3[k], tl2[k], tl1[k], tl0[k]);
            __m256d vr = _mm256_set_pd(tr3[k], tr2[k], tr1[k], tr0[k]);
            __m256d v = _mm256_mul_pd(vl, vr);
            _mm256_storeu_pd(out_clv + k * stride + p, v);
            vmax = _mm256_max_pd(vmax, v);
        }
        out_scale[p + 0] = 0;
        out_scale[p + 1] = 0;
        out_scale[p + 2] = 0;
        out_scale[p + 3] = 0;
        int mask = _mm256_movemask_pd(_mm256_and_pd(
            _mm256_cmp_pd(vmax, vthresh, _CMP_LT_OQ),
            _mm256_cmp_pd(vmax, vzero, _CMP_GT_OQ)));
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes4(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_tt_dna4_scalar(R, p, p_end, stride, tip_l, tip_r, tbl_l, tbl_r, out_clv, out_scale);
    }
}

void raxml_clv_ti_dna4_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 4;
    const __m256d vthresh = _mm256_set1_pd(RAXML_SCALE_THRESH);
    const __m256d vzero = _mm256_setzero_pd();
    int32_t p = p_start;
    for (; p + 4 <= p_end; p += 4) {
        const double *tl0 = tbl_l + ((int32_t)tip_l[p + 0]) * rs;
        const double *tl1 = tbl_l + ((int32_t)tip_l[p + 1]) * rs;
        const double *tl2 = tbl_l + ((int32_t)tip_l[p + 2]) * rs;
        const double *tl3 = tbl_l + ((int32_t)tip_l[p + 3]) * rs;
        __m256d vmax = vzero;
        for (int32_t r = 0; r < R; r++) {
            const double *pm = pr + r * 16;
            __m256d b0 = _mm256_loadu_pd(clv_r + (r * 4 + 0) * stride + p);
            __m256d b1 = _mm256_loadu_pd(clv_r + (r * 4 + 1) * stride + p);
            __m256d b2 = _mm256_loadu_pd(clv_r + (r * 4 + 2) * stride + p);
            __m256d b3 = _mm256_loadu_pd(clv_r + (r * 4 + 3) * stride + p);
            for (int32_t s = 0; s < 4; s++) {
                const double *row = pm + s * 4;
                __m256d t01 = _mm256_add_pd(
                    _mm256_mul_pd(_mm256_set1_pd(row[0]), b0),
                    _mm256_mul_pd(_mm256_set1_pd(row[1]), b1));
                __m256d t23 = _mm256_add_pd(
                    _mm256_mul_pd(_mm256_set1_pd(row[2]), b2),
                    _mm256_mul_pd(_mm256_set1_pd(row[3]), b3));
                __m256d acc = _mm256_add_pd(t01, t23);
                int32_t k = r * 4 + s;
                __m256d vl = _mm256_set_pd(tl3[k], tl2[k], tl1[k], tl0[k]);
                __m256d v = _mm256_mul_pd(vl, acc);
                _mm256_storeu_pd(out_clv + k * stride + p, v);
                vmax = _mm256_max_pd(vmax, v);
            }
        }
        out_scale[p + 0] = sc_r[p + 0];
        out_scale[p + 1] = sc_r[p + 1];
        out_scale[p + 2] = sc_r[p + 2];
        out_scale[p + 3] = sc_r[p + 3];
        int mask = _mm256_movemask_pd(_mm256_and_pd(
            _mm256_cmp_pd(vmax, vthresh, _CMP_LT_OQ),
            _mm256_cmp_pd(vmax, vzero, _CMP_GT_OQ)));
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes4(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_ti_dna4_scalar(R, p, p_end, stride, tip_l, tbl_l, clv_r, sc_r, pr, out_clv, out_scale);
    }
}

void raxml_clv_ii_dna4_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 4;
    const __m256d vthresh = _mm256_set1_pd(RAXML_SCALE_THRESH);
    const __m256d vzero = _mm256_setzero_pd();
    int32_t p = p_start;
    for (; p + 4 <= p_end; p += 4) {
        __m256d vmax = vzero;
        for (int32_t r = 0; r < R; r++) {
            const double *pml = pl + r * 16;
            const double *pmr = pr + r * 16;
            __m256d a0 = _mm256_loadu_pd(clv_l + (r * 4 + 0) * stride + p);
            __m256d a1 = _mm256_loadu_pd(clv_l + (r * 4 + 1) * stride + p);
            __m256d a2 = _mm256_loadu_pd(clv_l + (r * 4 + 2) * stride + p);
            __m256d a3 = _mm256_loadu_pd(clv_l + (r * 4 + 3) * stride + p);
            __m256d b0 = _mm256_loadu_pd(clv_r + (r * 4 + 0) * stride + p);
            __m256d b1 = _mm256_loadu_pd(clv_r + (r * 4 + 1) * stride + p);
            __m256d b2 = _mm256_loadu_pd(clv_r + (r * 4 + 2) * stride + p);
            __m256d b3 = _mm256_loadu_pd(clv_r + (r * 4 + 3) * stride + p);
            for (int32_t s = 0; s < 4; s++) {
                const double *rl = pml + s * 4;
                const double *rr = pmr + s * 4;
                __m256d lv = _mm256_add_pd(
                    _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(rl[0]), a0), _mm256_mul_pd(_mm256_set1_pd(rl[1]), a1)),
                    _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(rl[2]), a2), _mm256_mul_pd(_mm256_set1_pd(rl[3]), a3)));
                __m256d rv = _mm256_add_pd(
                    _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(rr[0]), b0), _mm256_mul_pd(_mm256_set1_pd(rr[1]), b1)),
                    _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(rr[2]), b2), _mm256_mul_pd(_mm256_set1_pd(rr[3]), b3)));
                __m256d v = _mm256_mul_pd(lv, rv);
                _mm256_storeu_pd(out_clv + (r * 4 + s) * stride + p, v);
                vmax = _mm256_max_pd(vmax, v);
            }
        }
        out_scale[p + 0] = sc_l[p + 0] + sc_r[p + 0];
        out_scale[p + 1] = sc_l[p + 1] + sc_r[p + 1];
        out_scale[p + 2] = sc_l[p + 2] + sc_r[p + 2];
        out_scale[p + 3] = sc_l[p + 3] + sc_r[p + 3];
        int mask = _mm256_movemask_pd(_mm256_and_pd(
            _mm256_cmp_pd(vmax, vthresh, _CMP_LT_OQ),
            _mm256_cmp_pd(vmax, vzero, _CMP_GT_OQ)));
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes4(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_ii_dna4_scalar(R, p, p_end, stride, clv_l, sc_l, pl, clv_r, sc_r, pr, out_clv, out_scale);
    }
}

/* ---- AA20 AVX2 CLV ---- */
void raxml_clv_tt_aa20_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const uint8_t *tip_r,
    const double *tbl_l, const double *tbl_r,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 20;
    const __m256d vthresh = _mm256_set1_pd(RAXML_SCALE_THRESH);
    const __m256d vzero = _mm256_setzero_pd();
    int32_t p = p_start;
    for (; p + 4 <= p_end; p += 4) {
        const double *tl0 = tbl_l + ((int32_t)tip_l[p + 0]) * rs;
        const double *tl1 = tbl_l + ((int32_t)tip_l[p + 1]) * rs;
        const double *tl2 = tbl_l + ((int32_t)tip_l[p + 2]) * rs;
        const double *tl3 = tbl_l + ((int32_t)tip_l[p + 3]) * rs;
        const double *tr0 = tbl_r + ((int32_t)tip_r[p + 0]) * rs;
        const double *tr1 = tbl_r + ((int32_t)tip_r[p + 1]) * rs;
        const double *tr2 = tbl_r + ((int32_t)tip_r[p + 2]) * rs;
        const double *tr3 = tbl_r + ((int32_t)tip_r[p + 3]) * rs;
        __m256d vmax = vzero;
        for (int32_t k = 0; k < rs; k++) {
            __m256d vl = _mm256_set_pd(tl3[k], tl2[k], tl1[k], tl0[k]);
            __m256d vr = _mm256_set_pd(tr3[k], tr2[k], tr1[k], tr0[k]);
            __m256d v = _mm256_mul_pd(vl, vr);
            _mm256_storeu_pd(out_clv + k * stride + p, v);
            vmax = _mm256_max_pd(vmax, v);
        }
        out_scale[p + 0] = 0;
        out_scale[p + 1] = 0;
        out_scale[p + 2] = 0;
        out_scale[p + 3] = 0;
        int mask = _mm256_movemask_pd(_mm256_and_pd(
            _mm256_cmp_pd(vmax, vthresh, _CMP_LT_OQ),
            _mm256_cmp_pd(vmax, vzero, _CMP_GT_OQ)));
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes4(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_tt_aa20_scalar(R, p, p_end, stride, tip_l, tip_r, tbl_l, tbl_r, out_clv, out_scale);
    }
}

void raxml_clv_ti_aa20_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *tbl_l,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 20;
    const __m256d vthresh = _mm256_set1_pd(RAXML_SCALE_THRESH);
    const __m256d vzero = _mm256_setzero_pd();
    int32_t p = p_start;
    for (; p + 4 <= p_end; p += 4) {
        const double *tl0 = tbl_l + ((int32_t)tip_l[p + 0]) * rs;
        const double *tl1 = tbl_l + ((int32_t)tip_l[p + 1]) * rs;
        const double *tl2 = tbl_l + ((int32_t)tip_l[p + 2]) * rs;
        const double *tl3 = tbl_l + ((int32_t)tip_l[p + 3]) * rs;
        __m256d vmax = vzero;
        for (int32_t r = 0; r < R; r++) {
            const double *pm = pr + r * 400;
            __m256d bv[20];
            for (int32_t j = 0; j < 20; j++) {
                bv[j] = _mm256_loadu_pd(clv_r + (r * 20 + j) * stride + p);
            }
            for (int32_t s = 0; s < 20; s += 4) {
                const double *r0 = pm + (s + 0) * 20;
                const double *r1 = pm + (s + 1) * 20;
                const double *r2 = pm + (s + 2) * 20;
                const double *r3 = pm + (s + 3) * 20;
                __m256d a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
                for (int32_t j = 0; j < 20; j++) {
                    __m256d b = bv[j];
                    a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_set1_pd(r0[j]), b));
                    a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_set1_pd(r1[j]), b));
                    a2 = _mm256_add_pd(a2, _mm256_mul_pd(_mm256_set1_pd(r2[j]), b));
                    a3 = _mm256_add_pd(a3, _mm256_mul_pd(_mm256_set1_pd(r3[j]), b));
                }
                int32_t k0 = r * 20 + s;
                __m256d v0 = _mm256_mul_pd(_mm256_set_pd(tl3[k0+0], tl2[k0+0], tl1[k0+0], tl0[k0+0]), a0);
                __m256d v1 = _mm256_mul_pd(_mm256_set_pd(tl3[k0+1], tl2[k0+1], tl1[k0+1], tl0[k0+1]), a1);
                __m256d v2 = _mm256_mul_pd(_mm256_set_pd(tl3[k0+2], tl2[k0+2], tl1[k0+2], tl0[k0+2]), a2);
                __m256d v3 = _mm256_mul_pd(_mm256_set_pd(tl3[k0+3], tl2[k0+3], tl1[k0+3], tl0[k0+3]), a3);
                _mm256_storeu_pd(out_clv + (k0 + 0) * stride + p, v0);
                _mm256_storeu_pd(out_clv + (k0 + 1) * stride + p, v1);
                _mm256_storeu_pd(out_clv + (k0 + 2) * stride + p, v2);
                _mm256_storeu_pd(out_clv + (k0 + 3) * stride + p, v3);
                vmax = _mm256_max_pd(vmax, _mm256_max_pd(_mm256_max_pd(v0, v1), _mm256_max_pd(v2, v3)));
            }
        }
        out_scale[p + 0] = sc_r[p + 0];
        out_scale[p + 1] = sc_r[p + 1];
        out_scale[p + 2] = sc_r[p + 2];
        out_scale[p + 3] = sc_r[p + 3];
        int mask = _mm256_movemask_pd(_mm256_and_pd(
            _mm256_cmp_pd(vmax, vthresh, _CMP_LT_OQ),
            _mm256_cmp_pd(vmax, vzero, _CMP_GT_OQ)));
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes4(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_ti_aa20_scalar(R, p, p_end, stride, tip_l, tbl_l, clv_r, sc_r, pr, out_clv, out_scale);
    }
}

void raxml_clv_ii_aa20_avx2(
    int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l, const double *pl,
    const double *clv_r, const int32_t *sc_r, const double *pr,
    double *out_clv, int32_t *out_scale)
{
    const int32_t rs = R * 20;
    const __m256d vthresh = _mm256_set1_pd(RAXML_SCALE_THRESH);
    const __m256d vzero = _mm256_setzero_pd();
    int32_t p = p_start;
    for (; p + 4 <= p_end; p += 4) {
        __m256d vmax = vzero;
        for (int32_t r = 0; r < R; r++) {
            const double *pml = pl + r * 400;
            const double *pmr = pr + r * 400;
            __m256d av[20], bv[20];
            for (int32_t j = 0; j < 20; j++) {
                av[j] = _mm256_loadu_pd(clv_l + (r * 20 + j) * stride + p);
                bv[j] = _mm256_loadu_pd(clv_r + (r * 20 + j) * stride + p);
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
                __m256d lv0 = vzero, lv1 = vzero, lv2 = vzero, lv3 = vzero;
                __m256d rv0 = vzero, rv1 = vzero, rv2 = vzero, rv3 = vzero;
                for (int32_t j = 0; j < 20; j++) {
                    __m256d a = av[j];
                    __m256d b = bv[j];
                    lv0 = _mm256_add_pd(lv0, _mm256_mul_pd(_mm256_set1_pd(rl0[j]), a));
                    lv1 = _mm256_add_pd(lv1, _mm256_mul_pd(_mm256_set1_pd(rl1[j]), a));
                    lv2 = _mm256_add_pd(lv2, _mm256_mul_pd(_mm256_set1_pd(rl2[j]), a));
                    lv3 = _mm256_add_pd(lv3, _mm256_mul_pd(_mm256_set1_pd(rl3[j]), a));
                    rv0 = _mm256_add_pd(rv0, _mm256_mul_pd(_mm256_set1_pd(rr0[j]), b));
                    rv1 = _mm256_add_pd(rv1, _mm256_mul_pd(_mm256_set1_pd(rr1[j]), b));
                    rv2 = _mm256_add_pd(rv2, _mm256_mul_pd(_mm256_set1_pd(rr2[j]), b));
                    rv3 = _mm256_add_pd(rv3, _mm256_mul_pd(_mm256_set1_pd(rr3[j]), b));
                }
                int32_t k0 = r * 20 + s;
                __m256d v0 = _mm256_mul_pd(lv0, rv0);
                __m256d v1 = _mm256_mul_pd(lv1, rv1);
                __m256d v2 = _mm256_mul_pd(lv2, rv2);
                __m256d v3 = _mm256_mul_pd(lv3, rv3);
                _mm256_storeu_pd(out_clv + (k0 + 0) * stride + p, v0);
                _mm256_storeu_pd(out_clv + (k0 + 1) * stride + p, v1);
                _mm256_storeu_pd(out_clv + (k0 + 2) * stride + p, v2);
                _mm256_storeu_pd(out_clv + (k0 + 3) * stride + p, v3);
                vmax = _mm256_max_pd(vmax, _mm256_max_pd(_mm256_max_pd(v0, v1), _mm256_max_pd(v2, v3)));
            }
        }
        out_scale[p + 0] = sc_l[p + 0] + sc_r[p + 0];
        out_scale[p + 1] = sc_l[p + 1] + sc_r[p + 1];
        out_scale[p + 2] = sc_l[p + 2] + sc_r[p + 2];
        out_scale[p + 3] = sc_l[p + 3] + sc_r[p + 3];
        int mask = _mm256_movemask_pd(_mm256_and_pd(
            _mm256_cmp_pd(vmax, vthresh, _CMP_LT_OQ),
            _mm256_cmp_pd(vmax, vzero, _CMP_GT_OQ)));
        if (__builtin_expect(mask != 0, 0)) {
            raxml_rescale_lanes4(rs, p, stride, mask, out_clv, out_scale);
        }
    }
    if (p < p_end) {
        raxml_clv_ii_aa20_scalar(R, p, p_end, stride, clv_l, sc_l, pl, clv_r, sc_r, pr, out_clv, out_scale);
    }
}

/* ---- Spectral projection & eval (AVX2) ---- */
void raxml_spec_ti_avx2(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const uint8_t *tip_l, const double *w_tip,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale)
{
    const __m256d vzero = _mm256_setzero_pd();
    int32_t p = p_start;
    for (; p + 4 <= p_end; p += 4) {
        const double *xl0 = w_tip + ((int32_t)tip_l[p + 0]) * S;
        const double *xl1 = w_tip + ((int32_t)tip_l[p + 1]) * S;
        const double *xl2 = w_tip + ((int32_t)tip_l[p + 2]) * S;
        const double *xl3 = w_tip + ((int32_t)tip_l[p + 3]) * S;
        out_scale[p + 0] = sc_r[p + 0];
        out_scale[p + 1] = sc_r[p + 1];
        out_scale[p + 2] = sc_r[p + 2];
        out_scale[p + 3] = sc_r[p + 3];
        for (int32_t r = 0; r < R; r++) {
            __m256d bv[20];
            for (int32_t j = 0; j < S; j++) {
                bv[j] = _mm256_loadu_pd(clv_r + (r * S + j) * stride + p);
            }
            for (int32_t m = 0; m < S; m += 4) {
                const double *w0 = w_mat + (m + 0) * S;
                const double *w1 = w_mat + (m + 1) * S;
                const double *w2 = w_mat + (m + 2) * S;
                const double *w3 = w_mat + (m + 3) * S;
                __m256d y0 = vzero, y1 = vzero, y2 = vzero, y3 = vzero;
                for (int32_t j = 0; j < S; j++) {
                    __m256d b = bv[j];
                    y0 = _mm256_add_pd(y0, _mm256_mul_pd(_mm256_set1_pd(w0[j]), b));
                    y1 = _mm256_add_pd(y1, _mm256_mul_pd(_mm256_set1_pd(w1[j]), b));
                    y2 = _mm256_add_pd(y2, _mm256_mul_pd(_mm256_set1_pd(w2[j]), b));
                    y3 = _mm256_add_pd(y3, _mm256_mul_pd(_mm256_set1_pd(w3[j]), b));
                }
                __m256d x0 = _mm256_set_pd(xl3[m+0], xl2[m+0], xl1[m+0], xl0[m+0]);
                __m256d x1 = _mm256_set_pd(xl3[m+1], xl2[m+1], xl1[m+1], xl0[m+1]);
                __m256d x2 = _mm256_set_pd(xl3[m+2], xl2[m+2], xl1[m+2], xl0[m+2]);
                __m256d x3 = _mm256_set_pd(xl3[m+3], xl2[m+3], xl1[m+3], xl0[m+3]);
                _mm256_storeu_pd(out_z + (r * S + m + 0) * stride + p, _mm256_mul_pd(x0, y0));
                _mm256_storeu_pd(out_z + (r * S + m + 1) * stride + p, _mm256_mul_pd(x1, y1));
                _mm256_storeu_pd(out_z + (r * S + m + 2) * stride + p, _mm256_mul_pd(x2, y2));
                _mm256_storeu_pd(out_z + (r * S + m + 3) * stride + p, _mm256_mul_pd(x3, y3));
            }
        }
    }
    if (p < p_end) {
        raxml_spec_ti_scalar(S, R, p, p_end, stride, tip_l, w_tip, clv_r, sc_r, w_mat, out_z, out_scale);
    }
}

void raxml_spec_ii_avx2(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_l, const int32_t *sc_l,
    const double *clv_r, const int32_t *sc_r, const double *w_mat,
    double *out_z, int32_t *out_scale)
{
    const __m256d vzero = _mm256_setzero_pd();
    int32_t p = p_start;
    for (; p + 4 <= p_end; p += 4) {
        out_scale[p + 0] = sc_l[p + 0] + sc_r[p + 0];
        out_scale[p + 1] = sc_l[p + 1] + sc_r[p + 1];
        out_scale[p + 2] = sc_l[p + 2] + sc_r[p + 2];
        out_scale[p + 3] = sc_l[p + 3] + sc_r[p + 3];
        for (int32_t r = 0; r < R; r++) {
            __m256d av[20], bv[20];
            for (int32_t j = 0; j < S; j++) {
                av[j] = _mm256_loadu_pd(clv_l + (r * S + j) * stride + p);
                bv[j] = _mm256_loadu_pd(clv_r + (r * S + j) * stride + p);
            }
            for (int32_t m = 0; m < S; m += 4) {
                const double *w0 = w_mat + (m + 0) * S;
                const double *w1 = w_mat + (m + 1) * S;
                const double *w2 = w_mat + (m + 2) * S;
                const double *w3 = w_mat + (m + 3) * S;
                __m256d x0 = vzero, x1 = vzero, x2 = vzero, x3 = vzero;
                __m256d y0 = vzero, y1 = vzero, y2 = vzero, y3 = vzero;
                for (int32_t j = 0; j < S; j++) {
                    __m256d a = av[j];
                    __m256d b = bv[j];
                    __m256d mw0 = _mm256_set1_pd(w0[j]);
                    __m256d mw1 = _mm256_set1_pd(w1[j]);
                    __m256d mw2 = _mm256_set1_pd(w2[j]);
                    __m256d mw3 = _mm256_set1_pd(w3[j]);
                    x0 = _mm256_add_pd(x0, _mm256_mul_pd(mw0, a));
                    x1 = _mm256_add_pd(x1, _mm256_mul_pd(mw1, a));
                    x2 = _mm256_add_pd(x2, _mm256_mul_pd(mw2, a));
                    x3 = _mm256_add_pd(x3, _mm256_mul_pd(mw3, a));
                    y0 = _mm256_add_pd(y0, _mm256_mul_pd(mw0, b));
                    y1 = _mm256_add_pd(y1, _mm256_mul_pd(mw1, b));
                    y2 = _mm256_add_pd(y2, _mm256_mul_pd(mw2, b));
                    y3 = _mm256_add_pd(y3, _mm256_mul_pd(mw3, b));
                }
                _mm256_storeu_pd(out_z + (r * S + m + 0) * stride + p, _mm256_mul_pd(x0, y0));
                _mm256_storeu_pd(out_z + (r * S + m + 1) * stride + p, _mm256_mul_pd(x1, y1));
                _mm256_storeu_pd(out_z + (r * S + m + 2) * stride + p, _mm256_mul_pd(x2, y2));
                _mm256_storeu_pd(out_z + (r * S + m + 3) * stride + p, _mm256_mul_pd(x3, y3));
            }
        }
    }
    if (p < p_end) {
        raxml_spec_ii_scalar(S, R, p, p_end, stride, clv_l, sc_l, clv_r, sc_r, w_mat, out_z, out_scale);
    }
}

void raxml_spec_eval_avx2(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *z_buf, const int32_t *sc_tot,
    const double *weights, const double *invar_pi, double pinv,
    const double *e0, const double *e1, const double *e2,
    int32_t compute_derivs,
    double *chunk_lnl, double *chunk_dl, double *chunk_d2l)
{
    const double inv_r = 1.0 / (double)R;
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vinvr = _mm256_set1_pd(inv_r);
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
        for (; p + 4 <= c_end; p += 4) {
            __m256d vl = vzero, vd1 = vzero, vd2 = vzero;
            if (compute_derivs) {
                for (int32_t r = 0; r < R; r++) {
                    __m256d lr = vzero, d1r = vzero, d2r = vzero;
                    const double *er0 = e0 + r * S;
                    const double *er1 = e1 + r * S;
                    const double *er2 = e2 + r * S;
                    for (int32_t m = 0; m < S; m++) {
                        __m256d z = _mm256_loadu_pd(z_buf + (r * S + m) * stride + p);
                        lr  = _mm256_add_pd(lr,  _mm256_mul_pd(z, _mm256_set1_pd(er0[m])));
                        d1r = _mm256_add_pd(d1r, _mm256_mul_pd(z, _mm256_set1_pd(er1[m])));
                        d2r = _mm256_add_pd(d2r, _mm256_mul_pd(z, _mm256_set1_pd(er2[m])));
                    }
                    vl  = _mm256_add_pd(vl,  lr);
                    vd1 = _mm256_add_pd(vd1, d1r);
                    vd2 = _mm256_add_pd(vd2, d2r);
                }
            } else {
                for (int32_t r = 0; r < R; r++) {
                    __m256d lr = vzero;
                    const double *er0 = e0 + r * S;
                    for (int32_t m = 0; m < S; m++) {
                        __m256d z = _mm256_loadu_pd(z_buf + (r * S + m) * stride + p);
                        lr = _mm256_add_pd(lr, _mm256_mul_pd(z, _mm256_set1_pd(er0[m])));
                    }
                    vl = _mm256_add_pd(vl, lr);
                }
            }
            double sl[4];
            double sd1[4] = {0.0, 0.0, 0.0, 0.0};
            double sd2[4] = {0.0, 0.0, 0.0, 0.0};
            _mm256_storeu_pd(sl, _mm256_mul_pd(vl, vinvr));
            if (compute_derivs) {
                _mm256_storeu_pd(sd1, _mm256_mul_pd(vd1, vinvr));
                _mm256_storeu_pd(sd2, _mm256_mul_pd(vd2, vinvr));
            }
            for (int32_t lane = 0; lane < 4; lane++) {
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

void raxml_build_qs_inn_avx2(
    int32_t S, int32_t R, int32_t p_start, int32_t p_end, int32_t stride,
    const double *clv_s, const int32_t *sc_s, const double *ps, const double *pi,
    double *out_qs, int32_t *out_sc_s)
{
    const __m256d vzero = _mm256_setzero_pd();
    const int32_t ss = S * S;
    int32_t p = p_start;
    for (; p + 4 <= p_end; p += 4) {
        out_sc_s[p + 0] = sc_s[p + 0];
        out_sc_s[p + 1] = sc_s[p + 1];
        out_sc_s[p + 2] = sc_s[p + 2];
        out_sc_s[p + 3] = sc_s[p + 3];
        for (int32_t r = 0; r < R; r++) {
            const double *pm = ps + r * ss;
            __m256d sv[20];
            for (int32_t j = 0; j < S; j++) sv[j] = _mm256_loadu_pd(clv_s + (r * S + j) * stride + p);
            if (S == 4) {
                for (int32_t s = 0; s < 4; s++) {
                    const double *row = pm + s * 4;
                    __m256d acc = _mm256_add_pd(
                        _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(row[0]), sv[0]), _mm256_mul_pd(_mm256_set1_pd(row[1]), sv[1])),
                        _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(row[2]), sv[2]), _mm256_mul_pd(_mm256_set1_pd(row[3]), sv[3])));
                    _mm256_storeu_pd(out_qs + (r * 4 + s) * stride + p, _mm256_mul_pd(_mm256_set1_pd(pi[s]), acc));
                }
            } else {
                for (int32_t s = 0; s < 20; s += 4) {
                    const double *r0 = pm + (s + 0) * 20;
                    const double *r1 = pm + (s + 1) * 20;
                    const double *r2 = pm + (s + 2) * 20;
                    const double *r3 = pm + (s + 3) * 20;
                    __m256d a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
                    for (int32_t j = 0; j < 20; j++) {
                        __m256d v = sv[j];
                        a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_set1_pd(r0[j]), v));
                        a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_set1_pd(r1[j]), v));
                        a2 = _mm256_add_pd(a2, _mm256_mul_pd(_mm256_set1_pd(r2[j]), v));
                        a3 = _mm256_add_pd(a3, _mm256_mul_pd(_mm256_set1_pd(r3[j]), v));
                    }
                    _mm256_storeu_pd(out_qs + (r * 20 + s + 0) * stride + p, _mm256_mul_pd(_mm256_set1_pd(pi[s + 0]), a0));
                    _mm256_storeu_pd(out_qs + (r * 20 + s + 1) * stride + p, _mm256_mul_pd(_mm256_set1_pd(pi[s + 1]), a1));
                    _mm256_storeu_pd(out_qs + (r * 20 + s + 2) * stride + p, _mm256_mul_pd(_mm256_set1_pd(pi[s + 2]), a2));
                    _mm256_storeu_pd(out_qs + (r * 20 + s + 3) * stride + p, _mm256_mul_pd(_mm256_set1_pd(pi[s + 3]), a3));
                }
            }
        }
    }
    if (p < p_end) {
        raxml_build_qs_inn_scalar(S, R, p, p_end, stride, clv_s, sc_s, ps, pi, out_qs, out_sc_s);
    }
}

void raxml_spr_screen_avx2(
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
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vinvr = _mm256_set1_pd(inv_r);

    for (int32_t c_start = p_start; c_start < p_end; c_start += RAXML_CHUNK) {
        int32_t c_idx = c_start / RAXML_CHUNK;
        int32_t c_end = c_start + RAXML_CHUNK;
        if (c_end > p_end) c_end = p_end;
        double a_lnl[64];
        for (int32_t i = 0; i < 64; i++) a_lnl[i] = 0.0;

        int32_t p = c_start;
        for (; p + 4 <= c_end; p += 4) {
            if (weights[p] == 0.0 && weights[p + 1] == 0.0 && weights[p + 2] == 0.0 && weights[p + 3] == 0.0) {
                continue;
            }
            const double *ta0 = is_tip_a ? (tbl_half + ((int32_t)tip_a[p + 0]) * rs) : NULL;
            const double *ta1 = is_tip_a ? (tbl_half + ((int32_t)tip_a[p + 1]) * rs) : NULL;
            const double *ta2 = is_tip_a ? (tbl_half + ((int32_t)tip_a[p + 2]) * rs) : NULL;
            const double *ta3 = is_tip_a ? (tbl_half + ((int32_t)tip_a[p + 3]) * rs) : NULL;
            const double *tb0 = is_tip_b ? (tbl_half + ((int32_t)tip_b[p + 0]) * rs) : NULL;
            const double *tb1 = is_tip_b ? (tbl_half + ((int32_t)tip_b[p + 1]) * rs) : NULL;
            const double *tb2 = is_tip_b ? (tbl_half + ((int32_t)tip_b[p + 2]) * rs) : NULL;
            const double *tb3 = is_tip_b ? (tbl_half + ((int32_t)tip_b[p + 3]) * rs) : NULL;

            __m256d vlsum = vzero;
            for (int32_t r = 0; r < R; r++) {
                const double *pm = p_half + r * ss;
                __m256d av[20], bv[20];
                if (!is_tip_a) {
                    for (int32_t j = 0; j < S; j++) av[j] = _mm256_loadu_pd(clv_a + (r * S + j) * stride + p);
                }
                if (!is_tip_b) {
                    for (int32_t j = 0; j < S; j++) bv[j] = _mm256_loadu_pd(clv_b + (r * S + j) * stride + p);
                }
                __m256d vlr = vzero;
                if (S == 4) {
                    for (int32_t s = 0; s < 4; s++) {
                        int32_t k = r * 4 + s;
                        __m256d lv, rv;
                        if (is_tip_a) {
                            lv = _mm256_set_pd(ta3[k], ta2[k], ta1[k], ta0[k]);
                        } else {
                            const double *row = pm + s * 4;
                            lv = _mm256_add_pd(
                                _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(row[0]), av[0]), _mm256_mul_pd(_mm256_set1_pd(row[1]), av[1])),
                                _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(row[2]), av[2]), _mm256_mul_pd(_mm256_set1_pd(row[3]), av[3])));
                        }
                        if (is_tip_b) {
                            rv = _mm256_set_pd(tb3[k], tb2[k], tb1[k], tb0[k]);
                        } else {
                            const double *row = pm + s * 4;
                            rv = _mm256_add_pd(
                                _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(row[0]), bv[0]), _mm256_mul_pd(_mm256_set1_pd(row[1]), bv[1])),
                                _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(row[2]), bv[2]), _mm256_mul_pd(_mm256_set1_pd(row[3]), bv[3])));
                        }
                        __m256d qs = _mm256_loadu_pd(qs_buf + k * stride + p);
                        vlr = _mm256_add_pd(vlr, _mm256_mul_pd(qs, _mm256_mul_pd(lv, rv)));
                    }
                } else {
                    for (int32_t s = 0; s < 20; s += 4) {
                        const double *r0 = pm + (s + 0) * 20;
                        const double *r1 = pm + (s + 1) * 20;
                        const double *r2 = pm + (s + 2) * 20;
                        const double *r3 = pm + (s + 3) * 20;
                        __m256d lv0, lv1, lv2, lv3, rv0, rv1, rv2, rv3;
                        int32_t k0 = r * 20 + s;
                        if (is_tip_a) {
                            lv0 = _mm256_set_pd(ta3[k0+0], ta2[k0+0], ta1[k0+0], ta0[k0+0]);
                            lv1 = _mm256_set_pd(ta3[k0+1], ta2[k0+1], ta1[k0+1], ta0[k0+1]);
                            lv2 = _mm256_set_pd(ta3[k0+2], ta2[k0+2], ta1[k0+2], ta0[k0+2]);
                            lv3 = _mm256_set_pd(ta3[k0+3], ta2[k0+3], ta1[k0+3], ta0[k0+3]);
                        } else {
                            lv0 = vzero; lv1 = vzero; lv2 = vzero; lv3 = vzero;
                            for (int32_t j = 0; j < 20; j++) {
                                __m256d a = av[j];
                                lv0 = _mm256_add_pd(lv0, _mm256_mul_pd(_mm256_set1_pd(r0[j]), a));
                                lv1 = _mm256_add_pd(lv1, _mm256_mul_pd(_mm256_set1_pd(r1[j]), a));
                                lv2 = _mm256_add_pd(lv2, _mm256_mul_pd(_mm256_set1_pd(r2[j]), a));
                                lv3 = _mm256_add_pd(lv3, _mm256_mul_pd(_mm256_set1_pd(r3[j]), a));
                            }
                        }
                        if (is_tip_b) {
                            rv0 = _mm256_set_pd(tb3[k0+0], tb2[k0+0], tb1[k0+0], tb0[k0+0]);
                            rv1 = _mm256_set_pd(tb3[k0+1], tb2[k0+1], tb1[k0+1], tb0[k0+1]);
                            rv2 = _mm256_set_pd(tb3[k0+2], tb2[k0+2], tb1[k0+2], tb0[k0+2]);
                            rv3 = _mm256_set_pd(tb3[k0+3], tb2[k0+3], tb1[k0+3], tb0[k0+3]);
                        } else {
                            rv0 = vzero; rv1 = vzero; rv2 = vzero; rv3 = vzero;
                            for (int32_t j = 0; j < 20; j++) {
                                __m256d b = bv[j];
                                rv0 = _mm256_add_pd(rv0, _mm256_mul_pd(_mm256_set1_pd(r0[j]), b));
                                rv1 = _mm256_add_pd(rv1, _mm256_mul_pd(_mm256_set1_pd(r1[j]), b));
                                rv2 = _mm256_add_pd(rv2, _mm256_mul_pd(_mm256_set1_pd(r2[j]), b));
                                rv3 = _mm256_add_pd(rv3, _mm256_mul_pd(_mm256_set1_pd(r3[j]), b));
                            }
                        }
                        vlr = _mm256_add_pd(vlr, _mm256_mul_pd(_mm256_loadu_pd(qs_buf + (k0+0) * stride + p), _mm256_mul_pd(lv0, rv0)));
                        vlr = _mm256_add_pd(vlr, _mm256_mul_pd(_mm256_loadu_pd(qs_buf + (k0+1) * stride + p), _mm256_mul_pd(lv1, rv1)));
                        vlr = _mm256_add_pd(vlr, _mm256_mul_pd(_mm256_loadu_pd(qs_buf + (k0+2) * stride + p), _mm256_mul_pd(lv2, rv2)));
                        vlr = _mm256_add_pd(vlr, _mm256_mul_pd(_mm256_loadu_pd(qs_buf + (k0+3) * stride + p), _mm256_mul_pd(lv3, rv3)));
                    }
                }
                vlsum = _mm256_add_pd(vlsum, vlr);
            }
            double sl[4];
            _mm256_storeu_pd(sl, _mm256_mul_pd(vlsum, vinvr));
            for (int32_t lane = 0; lane < 4; lane++) {
                int32_t pp = p + lane;
                double w = weights[pp];
                if (w == 0.0) continue;
                int32_t sc = sc_s[pp] + (is_tip_a ? 0 : sc_a[pp]) + (is_tip_b ? 0 : sc_b[pp]);
                double o_dl = 0.0, o_d2l = 0.0;
                raxml_site_combine(sl[lane], 0.0, 0.0, sc, w, invar_pi ? invar_pi[pp] : 0.0, pinv, 0, &a_lnl[pp - c_start], &o_dl, &o_d2l);
            }
        }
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
        chunk_lnl[c_idx] = raxml_reduce64_tree(a_lnl);
    }
}
