#ifndef MSMS_CORE_H
#define MSMS_CORE_H

#include "msms_geom.h"
#include <stdint.h>

#define MSMS_SIMD_AUTO   0
#define MSMS_SIMD_SCALAR 1
#define MSMS_SIMD_AVX2   2
#define MSMS_SIMD_AVX512 3

typedef struct {
    int32_t n_atoms;
    const double  *ax;
    const double  *ay;
    const double  *az;
    const double  *ar;
    const double  *ar_exp;
    const int32_t *nbr_off;
    const int32_t *nbr_idx;

    double rp;

    const MsmsProbeGeom *probes;
    const int32_t *probe_cell_off;
    const int32_t *probe_cell_idx;
    double p_ox, p_oy, p_oz, p_inv_cell;
    int32_t p_nx, p_ny, p_nz;

    const MsmsArcGeom *arcs;
    const int32_t *arc_cell_off;
    const int32_t *arc_cell_idx;
    double a_ox, a_oy, a_oz, a_inv_cell;
    int32_t a_nx, a_ny, a_nz;

    const int32_t *ea_cell_off;
    const int32_t *ea_cell_idx;
    double e_ox, e_oy, e_oz, e_inv_cell;
    int32_t e_nx, e_ny, e_nz;
} MsmsSdfContext;

typedef struct {
    int32_t n_atoms;
    const double  *ax;
    const double  *ay;
    const double  *az;
    const double  *ar;
    const double  *ar_exp;
    const double  *atom_xyzt; /* packed [x, y, z, r_exp*r_exp - 1e-9] per atom (32B, 1 cache line) */
    const int32_t *nbr_off;
    const int32_t *nbr_idx;

    double rp;
    double max_rexp_pad2;

    /* Cell-ordered SoA probes (no probe_cell_idx indirection). */
    const double  *p_px;
    const double  *p_py;
    const double  *p_pz;
    const int32_t *p_a0;
    const int32_t *p_a1;
    const int32_t *p_a2;
    const int32_t *probe_cell_off;
    double p_ox, p_oy, p_oz, p_inv_cell;
    int32_t p_nx, p_ny, p_nz;

    /* SoA toric arcs indexed by arc_cell_idx. */
    const double  *a_mx;
    const double  *a_my;
    const double  *a_mz;
    const double  *a_ax;
    const double  *a_ay;
    const double  *a_az;
    const double  *a_e1x;
    const double  *a_e1y;
    const double  *a_e1z;
    const double  *a_e2x;
    const double  *a_e2y;
    const double  *a_e2z;
    const double  *a_rho;
    const double  *a_theta0;
    const double  *a_theta1;
    const float   *a_bsph; /* packed [cx, cy, cz, r] per arc (16B, 1 cache line) */
    const int32_t *a_atom_i;
    const int32_t *a_atom_j;
    const int32_t *arc_cell_off;
    const int32_t *arc_cell_idx;
    double a_ox, a_oy, a_oz, a_inv_cell;
    int32_t a_nx, a_ny, a_nz;

    /* Cell-ordered SoA exposed atoms (no ea_cell_idx indirection). */
    const double  *ea_x;
    const double  *ea_y;
    const double  *ea_z;
    const double  *ea_rexp;
    const double  *ea_rexp2;
    const int32_t *ea_orig;
    const int32_t *ea_cell_off;
    double e_ox, e_oy, e_oz, e_inv_cell;
    int32_t e_nx, e_ny, e_nz;
} MsmsSdfSoaContext;

/* Runtime CPUID detection & SIMD mode resolution. */
int32_t msms_detect_simd(void);
int32_t msms_resolve_simd(int32_t requested);

/* Vectorized neighbor count / fill for atoms in [atom_lo, atom_hi). */
void msms_find_neighbors_range(
    const double  *ax, const double *ay, const double *az, const double *ar_exp,
    const uint8_t *buried,
    const int32_t *cell_off, const int32_t *cell_idx,
    double ox, double oy, double oz, double inv_cell,
    int32_t nx, int32_t ny, int32_t nz,
    int32_t atom_lo, int32_t atom_hi,
    int32_t simd_mode,
    int32_t *out_counts,     /* len = atom_hi - atom_lo */
    int32_t *out_nbrs,       /* NULL in count pass; filled in write pass */
    const int32_t *write_off /* offsets into out_nbrs when out_nbrs != NULL */
);

/* Single-pass cell-ordered SoA neighbor finder for unburied atoms.
 * Writes neighbor indices sequentially into out_nbrs (up to out_cap) and sets
 * out_counts[i - atom_lo]. Returns total neighbors found in [atom_lo, atom_hi). */
int32_t msms_find_neighbors_soa_range(
    const double  *ax, const double *ay, const double *az, const double *ar_exp,
    const uint8_t *buried,
    const double  *ux, const double *uy, const double *uz, const double *ur_exp,
    const int32_t *uorig,
    const int32_t *cell_off,
    double ox, double oy, double oz, double inv_cell,
    int32_t nx, int32_t ny, int32_t nz,
    int32_t atom_lo, int32_t atom_hi,
    int32_t simd_mode,
    int32_t *out_counts,
    int32_t *out_nbrs,
    int32_t  out_cap
);

/* Compute exposed arcs for candidate overlapping pairs [pair_lo, pair_hi).
 * Appends exposed arcs tightly into caller-provided buffer (if cap sufficient)
 * or counts them when out_arcs == NULL. Returns total exposed arcs in range. */
int32_t msms_eval_pairs_compact(
    const int32_t *pair_i,
    const int32_t *pair_j,
    int32_t        pair_lo,
    int32_t        pair_hi,
    const double  *ax,
    const double  *ay,
    const double  *az,
    const double  *ar_exp,
    const double  *atom_xyzr, /* packed [x, y, z, r_exp] per atom */
    const int32_t *nbr_off,
    const int32_t *nbr_idx,
    int32_t        simd_mode,
    MsmsExposedArc *out_arcs,
    int32_t         out_cap
);

/* Compute exposed arcs for candidate overlapping pairs [pair_lo, pair_hi).
 * out_arcs has capacity (pair_hi - pair_lo) * MSMS_MAX_ARCS_PER_PAIR;
 * out_counts[k] receives number of exposed arcs for pair pair_lo + k. */
void msms_eval_pairs_range(
    const int32_t *pair_i,
    const int32_t *pair_j,
    int32_t        pair_lo,
    int32_t        pair_hi,
    const double  *ax,
    const double  *ay,
    const double  *az,
    const double  *ar_exp,
    const int32_t *nbr_off,
    const int32_t *nbr_idx,
    int32_t        simd_mode,
    int32_t       *out_counts,
    MsmsExposedArc *out_arcs
);

/* Evaluate exact rolling-probe SDF at narrow-band voxel coordinates [lo, hi). */
void msms_eval_sdf_range(
    const MsmsSdfContext *ctx,
    const double *qx,
    const double *qy,
    const double *qz,
    int32_t       lo,
    int32_t       hi,
    int32_t       simd_mode,
    double       *out_phi
);

/* Project surface-net vertices onto exact analytical SES (phi = 0) and compute
 * exact outward unit normals, vertex type, and closest atom index. */
void msms_project_vertices_range(
    const MsmsSdfContext *ctx,
    const double *v0x,
    const double *v0y,
    const double *v0z,
    double        max_disp,
    int32_t       lo,
    int32_t       hi,
    int32_t       simd_mode,
    double       *out_vx,
    double       *out_vy,
    double       *out_vz,
    double       *out_nx,
    double       *out_ny,
    double       *out_nz,
    int32_t      *out_type,
    int32_t      *out_atom
);

/* Evaluate exact rolling-probe SDF at narrow-band voxel coordinates [lo, hi) using SoA grids. */
void msms_eval_sdf_soa_range(
    const MsmsSdfSoaContext *ctx,
    const double *qx,
    const double *qy,
    const double *qz,
    int32_t       lo,
    int32_t       hi,
    int32_t       simd_mode,
    double       *out_phi
);

/* Project surface-net vertices onto exact analytical SES (phi = 0) using SoA grids. */
void msms_project_vertices_soa_range(
    const MsmsSdfSoaContext *ctx,
    const double *v0x,
    const double *v0y,
    const double *v0z,
    double        max_disp,
    int32_t       lo,
    int32_t       hi,
    int32_t       simd_mode,
    double       *out_vx,
    double       *out_vy,
    double       *out_vz,
    double       *out_nx,
    double       *out_ny,
    double       *out_nz,
    int32_t      *out_type,
    int32_t      *out_atom
);

/* SIMD-specialized entry points compiled in msms_simd.c */
void msms_find_neighbors_avx2(
    const double *ax, const double *ay, const double *az, const double *ar_exp,
    const uint8_t *buried, const int32_t *cell_off, const int32_t *cell_idx,
    double ox, double oy, double oz, double inv_cell,
    int32_t nx, int32_t ny, int32_t nz,
    int32_t atom_lo, int32_t atom_hi,
    int32_t *out_counts, int32_t *out_nbrs, const int32_t *write_off);

void msms_find_neighbors_avx512(
    const double *ax, const double *ay, const double *az, const double *ar_exp,
    const uint8_t *buried, const int32_t *cell_off, const int32_t *cell_idx,
    double ox, double oy, double oz, double inv_cell,
    int32_t nx, int32_t ny, int32_t nz,
    int32_t atom_lo, int32_t atom_hi,
    int32_t *out_counts, int32_t *out_nbrs, const int32_t *write_off);

int32_t msms_find_neighbors_soa_avx2(
    const double *ax, const double *ay, const double *az, const double *ar_exp,
    const uint8_t *buried,
    const double *ux, const double *uy, const double *uz, const double *ur_exp,
    const int32_t *uorig, const int32_t *cell_off,
    double ox, double oy, double oz, double inv_cell,
    int32_t nx, int32_t ny, int32_t nz,
    int32_t atom_lo, int32_t atom_hi,
    int32_t *out_counts, int32_t *out_nbrs, int32_t out_cap);

int32_t msms_find_neighbors_soa_avx512(
    const double *ax, const double *ay, const double *az, const double *ar_exp,
    const uint8_t *buried,
    const double *ux, const double *uy, const double *uz, const double *ur_exp,
    const int32_t *uorig, const int32_t *cell_off,
    double ox, double oy, double oz, double inv_cell,
    int32_t nx, int32_t ny, int32_t nz,
    int32_t atom_lo, int32_t atom_hi,
    int32_t *out_counts, int32_t *out_nbrs, int32_t out_cap);

void msms_eval_sdf_avx2(
    const MsmsSdfContext *ctx, const double *qx, const double *qy, const double *qz,
    int32_t lo, int32_t hi, double *out_phi);

void msms_eval_sdf_avx512(
    const MsmsSdfContext *ctx, const double *qx, const double *qy, const double *qz,
    int32_t lo, int32_t hi, double *out_phi);

void msms_eval_sdf_soa_avx2(
    const MsmsSdfSoaContext *ctx, const double *qx, const double *qy, const double *qz,
    int32_t lo, int32_t hi, double *out_phi);

void msms_eval_sdf_soa_avx512(
    const MsmsSdfSoaContext *ctx, const double *qx, const double *qy, const double *qz,
    int32_t lo, int32_t hi, double *out_phi);

void msms_project_vertices_soa_avx2(
    const MsmsSdfSoaContext *ctx,
    const double *v0x, const double *v0y, const double *v0z,
    double max_disp, int32_t lo, int32_t hi,
    double *out_vx, double *out_vy, double *out_vz,
    double *out_nx, double *out_ny, double *out_nz,
    int32_t *out_type, int32_t *out_atom);

void msms_project_vertices_soa_avx512(
    const MsmsSdfSoaContext *ctx,
    const double *v0x, const double *v0y, const double *v0z,
    double max_disp, int32_t lo, int32_t hi,
    double *out_vx, double *out_vy, double *out_vz,
    double *out_nx, double *out_ny, double *out_nz,
    int32_t *out_type, int32_t *out_atom);

int32_t msms_eval_pairs_compact_avx2(
    const int32_t *pair_i, const int32_t *pair_j,
    int32_t pair_lo, int32_t pair_hi,
    const double *ax, const double *ay, const double *az, const double *ar_exp,
    const double *atom_xyzr,
    const int32_t *nbr_off, const int32_t *nbr_idx,
    MsmsExposedArc *out_arcs, int32_t out_cap);

int32_t msms_eval_pairs_compact_avx512(
    const int32_t *pair_i, const int32_t *pair_j,
    int32_t pair_lo, int32_t pair_hi,
    const double *ax, const double *ay, const double *az, const double *ar_exp,
    const double *atom_xyzr,
    const int32_t *nbr_off, const int32_t *nbr_idx,
    MsmsExposedArc *out_arcs, int32_t out_cap);

#endif /* MSMS_CORE_H */
