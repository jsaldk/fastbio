#include "hb_core.h"
#include <immintrin.h>
#include <stdlib.h>

static inline int hb_simd_push(HbHitVec *v, const HbHit *h) {
    if (__builtin_expect(v->len >= v->cap, 0)) {
        int64_t ncap = (v->cap < 1024) ? 1024 : (v->cap * 2);
        HbHit *nd = (HbHit *)realloc(v->data, (size_t)ncap * sizeof(HbHit));
        if (!nd) return -1;
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->len++] = *h;
    return 0;
}

#if HB_ISA == 3
#define HB_SIMD_FN hb_eval_cells_avx512
#elif HB_ISA == 2
#define HB_SIMD_FN hb_eval_cells_avx2
#else
#error "HB_ISA must be 2 (AVX2) or 3 (AVX-512)"
#endif

static inline int hb_emit_pair_fast(
    const HbGridView *g, const HbParamsPre *pp,
    int32_t oi, int32_t oj, uint8_t fi,
    double xi_d, double yi_d, double zi_d,
    HbHitVec *out_vec
) {
    int32_t lo, hi;
    if (oi < oj) {
        lo = oi;
        hi = oj;
    } else if (oi > oj) {
        lo = oj;
        hi = oi;
    } else {
        return 0;
    }
    if (!pp->nb_mode) {
        uint8_t fj = g->flags[oj];
        int can_ij = ((fi & HB_FLAG_DONOR) && (fj & HB_FLAG_ACCEPTOR));
        int can_ji = ((fj & HB_FLAG_DONOR) && (fi & HB_FLAG_ACCEPTOR));
        if (!can_ij && !can_ji) return 0;
    }
    double dx = xi_d - g->x[oj];
    double dy = yi_d - g->y[oj];
    double dz = zi_d - g->z[oj];
    double da2 = dx * dx + dy * dy + dz * dz;
    if (da2 > pp->d_max_pad2) return 0;
    if (hb_is_excluded(g->excl_idx, g->excl_off[lo], g->excl_off[lo + 1], hi)) return 0;
    double da = sqrt(da2);
    if (da > pp->d_max) return 0;
    if (pp->nb_mode) {
        HbHit h;
        hb_eval_nb_pair(lo, hi, da, g->x, g->y, g->z, g->flags,
                        g->hx, g->hy, g->hz, g->aa0, g->aa1, &h);
        return hb_simd_push(out_vec, &h);
    }
    HbHit tmp[2];
    int nh = 0;
    if (hb_eval_hbond_dir_pre(lo, hi, da, g->x, g->y, g->z, g->flags,
                              g->hx, g->hy, g->hz, g->aa0, g->aa1, pp, &tmp[nh])) {
        ++nh;
    }
    if (hb_eval_hbond_dir_pre(hi, lo, da, g->x, g->y, g->z, g->flags,
                              g->hx, g->hy, g->hz, g->aa0, g->aa1, pp, &tmp[nh])) {
        ++nh;
    }
    for (int k = 0; k < nh; ++k) {
        if (hb_simd_push(out_vec, &tmp[k]) != 0) return -1;
    }
    return 0;
}

static inline int hb_scan_range(
    const HbGridView *g, const HbParamsPre *pp,
    int32_t oi, uint8_t fi,
    double xi_d, double yi_d, double zi_d,
    float xi, float yi, float zi,
    int32_t j_start, int32_t j_end, float cut2,
    HbHitVec *out_vec
) {
    const float *sxf = g->sxf;
    const float *syf = g->syf;
    const float *szf = g->szf;
    const int32_t *orig = g->orig_idx;
    int32_t sj = j_start;

#if HB_ISA == 3
    __m512 vxi = _mm512_set1_ps(xi);
    __m512 vyi = _mm512_set1_ps(yi);
    __m512 vzi = _mm512_set1_ps(zi);
    __m512 vcut = _mm512_set1_ps(cut2);
    for (; sj + 16 <= j_end; sj += 16) {
        __m512 dx = _mm512_sub_ps(_mm512_loadu_ps(sxf + sj), vxi);
        __m512 dy = _mm512_sub_ps(_mm512_loadu_ps(syf + sj), vyi);
        __m512 dz = _mm512_sub_ps(_mm512_loadu_ps(szf + sj), vzi);
        __m512 d2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx),
                                                _mm512_mul_ps(dy, dy)),
                                  _mm512_mul_ps(dz, dz));
        __mmask16 mask = _mm512_cmp_ps_mask(d2, vcut, _CMP_LE_OQ);
        while (mask) {
            int lane = __builtin_ctz((unsigned)mask);
            mask &= (mask - 1);
            if (hb_emit_pair_fast(g, pp, oi, orig[sj + lane], fi, xi_d, yi_d, zi_d, out_vec) != 0) return -1;
        }
    }
#endif

    {
        __m256 vxi8 = _mm256_set1_ps(xi);
        __m256 vyi8 = _mm256_set1_ps(yi);
        __m256 vzi8 = _mm256_set1_ps(zi);
        __m256 vcut8 = _mm256_set1_ps(cut2);
        for (; sj + 8 <= j_end; sj += 8) {
            __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(sxf + sj), vxi8);
            __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(syf + sj), vyi8);
            __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(szf + sj), vzi8);
            __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx),
                                                    _mm256_mul_ps(dy, dy)),
                                      _mm256_mul_ps(dz, dz));
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(d2, vcut8, _CMP_LE_OQ));
            while (mask) {
                int lane = __builtin_ctz((unsigned)mask);
                mask &= (mask - 1);
                if (hb_emit_pair_fast(g, pp, oi, orig[sj + lane], fi, xi_d, yi_d, zi_d, out_vec) != 0) return -1;
            }
        }
    }

    for (; sj < j_end; ++sj) {
        float dx = sxf[sj] - xi;
        float dy = syf[sj] - yi;
        float dz = szf[sj] - zi;
        if (dx * dx + dy * dy + dz * dz <= cut2) {
            if (hb_emit_pair_fast(g, pp, oi, orig[sj], fi, xi_d, yi_d, zi_d, out_vec) != 0) return -1;
        }
    }
    return 0;
}

int32_t HB_SIMD_FN(
    const HbGridView *g,
    const HbParams   *p,
    int32_t           cell_lo,
    int32_t           cell_hi,
    HbHitVec         *out_vec
) {
    float cut_pad = (float)(p->d_max + 1e-3);
    float cut2 = cut_pad * cut_pad;
    const HbParamsPre pp = hb_precompute_params(p);
    const float *sxf = g->sxf;
    const float *syf = g->syf;
    const float *szf = g->szf;
    const int32_t *orig = g->orig_idx;

    for (int32_t c = cell_lo; c < cell_hi; ++c) {
        int32_t a0 = g->cell_start[c];
        int32_t a1 = g->cell_end[c];
        int32_t nn = g->cell_nnbr[c];
        const int32_t *nbrs = g->cell_nbrs + (int64_t)c * 14;

        for (int32_t si = a0; si < a1; ++si) {
            int32_t oi = orig[si];
            if (hb_scan_range(g, &pp, oi, g->flags[oi],
                              g->x[oi], g->y[oi], g->z[oi],
                              sxf[si], syf[si], szf[si],
                              si + 1, a1, cut2, out_vec) != 0) return -1;
        }
        for (int32_t ni = 0; ni < nn; ++ni) {
            int32_t nc = nbrs[ni];
            int32_t b0 = g->cell_start[nc];
            int32_t b1 = g->cell_end[nc];
            for (int32_t si = a0; si < a1; ++si) {
                int32_t oi = orig[si];
                if (hb_scan_range(g, &pp, oi, g->flags[oi],
                                  g->x[oi], g->y[oi], g->z[oi],
                                  sxf[si], syf[si], szf[si],
                                  b0, b1, cut2, out_vec) != 0) return -1;
            }
        }
    }
    return 0;
}
