#ifndef HB_CUDA_H
#define HB_CUDA_H

#include <stdint.h>
#include "hb_geom.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t        n_structs;
    int32_t        total_atoms;
    int32_t        total_grid_atoms;
    int32_t        total_cells;
    int32_t        total_excl;
    const double  *x;
    const double  *y;
    const double  *z;
    const uint8_t *flags;
    const double  *hx;        /* total_atoms * 3 */
    const double  *hy;        /* total_atoms * 3 */
    const double  *hz;        /* total_atoms * 3 */
    const int32_t *aa0;
    const int32_t *aa1;
    const int32_t *excl_off;  /* total_atoms + 1 (global indices into excl_idx) */
    const int32_t *excl_idx;  /* global atom indices */
    const float   *sxf;       /* total_grid_atoms */
    const float   *syf;       /* total_grid_atoms */
    const float   *szf;       /* total_grid_atoms */
    const int32_t *orig_idx;  /* total_grid_atoms -> global atom index */
    const int32_t *cell_start;/* total_cells (global sorted indices) */
    const int32_t *cell_end;  /* total_cells */
    const int32_t *cell_nbrs; /* total_cells * 14 (global cell indices) */
    const int32_t *cell_nnbr; /* total_cells */
    const int32_t *cell_sid;  /* total_cells -> struct_id */
    HbParams       params;
} HbCudaBatch;

typedef struct {
    int32_t struct_id;
    int32_t d_idx;
    int32_t a_idx;
    int32_t _pad;
    double  da;
    double  dha;
    double  ha;
    double  haaa;
    double  daaa;
} HbCudaHit;

/* Exported C ABI loaded via dlopen */
int32_t hbc_probe(char *desc_buf, int32_t desc_cap);
int32_t hbc_run_batch(
    const HbCudaBatch *batch,
    HbCudaHit        **out_hits,
    int64_t           *out_count,
    char              *err_buf,
    int32_t            err_cap
);
void hbc_free_hits(HbCudaHit *ptr);

#ifdef __cplusplus
}
#endif

#endif /* HB_CUDA_H */
