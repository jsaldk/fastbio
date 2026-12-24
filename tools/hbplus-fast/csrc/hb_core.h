#ifndef HB_CORE_H
#define HB_CORE_H

#include <stdint.h>
#include "hb_geom.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HB_SIMD_AUTO   0
#define HB_SIMD_SCALAR 1
#define HB_SIMD_AVX2   2
#define HB_SIMD_AVX512 3

typedef struct {
    int32_t        n_atoms;
    int32_t        n_cells;
    const double  *x;
    const double  *y;
    const double  *z;
    const uint8_t *flags;
    const double  *hx;
    const double  *hy;
    const double  *hz;
    const int32_t *aa0;
    const int32_t *aa1;
    const int32_t *excl_off;
    const int32_t *excl_idx;
    /* Sorted cell-list SoA (contiguous per cell for SIMD/GPU coalescing) */
    const float   *sxf;
    const float   *syf;
    const float   *szf;
    const int32_t *orig_idx;
    const int32_t *cell_start;
    const int32_t *cell_end;
    const int32_t *cell_nbrs;  /* n_cells * 14 */
    const int32_t *cell_nnbr;  /* n_cells */
} HbGridView;

typedef struct {
    HbHit  *data;
    int64_t len;
    int64_t cap;
} HbHitVec;

int32_t hb_detect_simd(void);
int32_t hb_resolve_simd(int32_t requested);

/* Evaluate cells [cell_lo, cell_hi) using requested SIMD level.
 * Grows out_vec via realloc as needed; returns 0 on success, -1 on OOM. */
int32_t hb_eval_cells(
    const HbGridView *g,
    const HbParams   *p,
    int32_t           cell_lo,
    int32_t           cell_hi,
    int32_t           simd_mode,
    HbHitVec         *out_vec
);

void hb_hitvec_free(HbHitVec *v);

/* Internal ISA-specific entrypoints compiled in hb_simd.c */
int32_t hb_eval_cells_avx2(
    const HbGridView *g, const HbParams *p,
    int32_t cell_lo, int32_t cell_hi, HbHitVec *out_vec
);
int32_t hb_eval_cells_avx512(
    const HbGridView *g, const HbParams *p,
    int32_t cell_lo, int32_t cell_hi, HbHitVec *out_vec
);

#ifdef __cplusplus
}
#endif

#endif /* HB_CORE_H */
