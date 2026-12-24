#include "hb_core.h"
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
static int hb_cpu_has_avx2(void) {
    return __builtin_cpu_supports("avx2") ? 1 : 0;
}
static int hb_cpu_has_avx512(void) {
    return (__builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vl") &&
            __builtin_cpu_supports("avx512dq")) ? 1 : 0;
}
#else
static int hb_cpu_has_avx2(void) { return 0; }
static int hb_cpu_has_avx512(void) { return 0; }
#endif

int32_t hb_detect_simd(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
#endif
    if (hb_cpu_has_avx512()) return HB_SIMD_AVX512;
    if (hb_cpu_has_avx2())   return HB_SIMD_AVX2;
    return HB_SIMD_SCALAR;
}

int32_t hb_resolve_simd(int32_t requested) {
    int32_t best = hb_detect_simd();
    if (requested == HB_SIMD_SCALAR) return HB_SIMD_SCALAR;
    if (requested == HB_SIMD_AVX2)   return (best >= HB_SIMD_AVX2) ? HB_SIMD_AVX2 : HB_SIMD_SCALAR;
    if (requested == HB_SIMD_AVX512) return (best >= HB_SIMD_AVX512) ? HB_SIMD_AVX512 : best;
    return best;
}

static int hb_hitvec_push(HbHitVec *v, const HbHit *h) {
    if (v->len >= v->cap) {
        int64_t ncap = (v->cap < 256) ? 256 : (v->cap * 2);
        HbHit *nd = (HbHit *)realloc(v->data, (size_t)ncap * sizeof(HbHit));
        if (!nd) return -1;
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->len++] = *h;
    return 0;
}

void hb_hitvec_free(HbHitVec *v) {
    if (v && v->data) {
        free(v->data);
        v->data = NULL;
        v->len = 0;
        v->cap = 0;
    }
}

static int32_t hb_eval_cells_scalar(
    const HbGridView *g,
    const HbParams   *p,
    int32_t           cell_lo,
    int32_t           cell_hi,
    HbHitVec         *out_vec
) {
    float cut_pad = (float)(p->d_max + 1e-3);
    float cut2 = cut_pad * cut_pad;
    const float *sxf = g->sxf;
    const float *syf = g->syf;
    const float *szf = g->szf;
    const int32_t *orig = g->orig_idx;

    for (int32_t c = cell_lo; c < cell_hi; ++c) {
        int32_t a0 = g->cell_start[c];
        int32_t a1 = g->cell_end[c];
        int32_t nn = g->cell_nnbr[c];
        const int32_t *nbrs = g->cell_nbrs + (int64_t)c * 14;

        /* Self-cell pairs (si < sj) */
        for (int32_t si = a0; si < a1; ++si) {
            float xi = sxf[si], yi = syf[si], zi = szf[si];
            int32_t oi = orig[si];
            for (int32_t sj = si + 1; sj < a1; ++sj) {
                float dx = sxf[sj] - xi;
                float dy = syf[sj] - yi;
                float dz = szf[sj] - zi;
                if (dx * dx + dy * dy + dz * dz <= cut2) {
                    HbHit tmp[2];
                    int nh = hb_eval_candidate_pair(
                        oi, orig[sj],
                        g->x, g->y, g->z, g->flags,
                        g->hx, g->hy, g->hz,
                        g->aa0, g->aa1,
                        g->excl_off, g->excl_idx, p, tmp);
                    for (int k = 0; k < nh; ++k) {
                        if (hb_hitvec_push(out_vec, &tmp[k]) != 0) return -1;
                    }
                }
            }
        }

        /* Forward half-shell neighbor cells */
        for (int32_t ni = 0; ni < nn; ++ni) {
            int32_t nc = nbrs[ni];
            int32_t b0 = g->cell_start[nc];
            int32_t b1 = g->cell_end[nc];
            for (int32_t si = a0; si < a1; ++si) {
                float xi = sxf[si], yi = syf[si], zi = szf[si];
                int32_t oi = orig[si];
                for (int32_t sj = b0; sj < b1; ++sj) {
                    float dx = sxf[sj] - xi;
                    float dy = syf[sj] - yi;
                    float dz = szf[sj] - zi;
                    if (dx * dx + dy * dy + dz * dz <= cut2) {
                        HbHit tmp[2];
                        int nh = hb_eval_candidate_pair(
                            oi, orig[sj],
                            g->x, g->y, g->z, g->flags,
                            g->hx, g->hy, g->hz,
                            g->aa0, g->aa1,
                            g->excl_off, g->excl_idx, p, tmp);
                        for (int k = 0; k < nh; ++k) {
                            if (hb_hitvec_push(out_vec, &tmp[k]) != 0) return -1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

int32_t hb_eval_cells(
    const HbGridView *g,
    const HbParams   *p,
    int32_t           cell_lo,
    int32_t           cell_hi,
    int32_t           simd_mode,
    HbHitVec         *out_vec
) {
    int32_t isa = hb_resolve_simd(simd_mode);
    if (isa == HB_SIMD_AVX512) {
        return hb_eval_cells_avx512(g, p, cell_lo, cell_hi, out_vec);
    }
    if (isa == HB_SIMD_AVX2) {
        return hb_eval_cells_avx2(g, p, cell_lo, cell_hi, out_vec);
    }
    return hb_eval_cells_scalar(g, p, cell_lo, cell_hi, out_vec);
}
