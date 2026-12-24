#ifndef MSMS_CUDA_H
#define MSMS_CUDA_H

#include "msms_geom.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t n_atoms;
    int32_t n_nbr_idx;
    const double  *ax;
    const double  *ay;
    const double  *az;
    const double  *ar;
    const double  *ar_exp;
    const int32_t *nbr_off;
    const int32_t *nbr_idx;

    double rp;

    int32_t n_probes;
    int32_t n_probe_cells;
    int32_t n_probe_idx;
    const MsmsProbeGeom *probes;
    const int32_t *probe_cell_off;
    const int32_t *probe_cell_idx;
    double p_ox, p_oy, p_oz, p_inv_cell;
    int32_t p_nx, p_ny, p_nz;

    int32_t n_arcs;
    int32_t n_arc_cells;
    int32_t n_arc_idx;
    const MsmsArcGeom *arcs;
    const int32_t *arc_cell_off;
    const int32_t *arc_cell_idx;
    double a_ox, a_oy, a_oz, a_inv_cell;
    int32_t a_nx, a_ny, a_nz;

    int32_t n_ea_cells;
    int32_t n_ea_idx;
    const int32_t *ea_cell_off;
    const int32_t *ea_cell_idx;
    double e_ox, e_oy, e_oz, e_inv_cell;
    int32_t e_nx, e_ny, e_nz;
} MsmsCudaSdfArgs;

__attribute__((visibility("default")))
int32_t msms_cuda_probe(char *desc_buf, int32_t desc_cap);

__attribute__((visibility("default")))
int32_t msms_cuda_eval_pairs(
    int32_t n_atoms,
    int32_t n_pairs,
    int32_t n_nbr_idx,
    const int32_t *pair_i,
    const int32_t *pair_j,
    const double  *ax,
    const double  *ay,
    const double  *az,
    const double  *ar_exp,
    const int32_t *nbr_off,
    const int32_t *nbr_idx,
    MsmsExposedArc **out_arcs,
    int32_t *out_count,
    char *err_buf,
    int32_t err_cap
);

__attribute__((visibility("default")))
void msms_cuda_free_arcs(MsmsExposedArc *ptr);

__attribute__((visibility("default")))
int32_t msms_cuda_eval_sdf(
    const MsmsCudaSdfArgs *args,
    int32_t n_pts,
    const double *qx,
    const double *qy,
    const double *qz,
    double *out_phi,
    char *err_buf,
    int32_t err_cap
);

__attribute__((visibility("default")))
int32_t msms_cuda_project_vertices(
    const MsmsCudaSdfArgs *args,
    int32_t n_verts,
    const double *v0x,
    const double *v0y,
    const double *v0z,
    double max_disp,
    double *out_vx,
    double *out_vy,
    double *out_vz,
    double *out_nx,
    double *out_ny,
    double *out_nz,
    int32_t *out_type,
    int32_t *out_atom,
    char *err_buf,
    int32_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* MSMS_CUDA_H */
