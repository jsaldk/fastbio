#ifndef ENZYMM_CUDA_H
#define ENZYMM_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ENZYMM_MAX_TPL_RES   8
#define ENZYMM_MAX_TPL_ATOMS 24

/* Compact L2-resident Stage-1 geometric template descriptor (240 bytes). */
typedef struct {
    uint8_t  dim;
    uint8_t  eff_size;
    uint16_t pad0;
    uint32_t upper_pair_base;
    uint16_t res_spec_id[ENZYMM_MAX_TPL_RES];
    uint16_t res_chain[ENZYMM_MAX_TPL_RES];
    float    lo2_intra[ENZYMM_MAX_TPL_RES][3];
    float    hi2_intra[ENZYMM_MAX_TPL_RES][3];
} GpuGeomTpl;

/* Stage-2 exact FP64 template coordinates & thresholds (only touched for surviving candidates!). */
typedef struct {
    uint8_t  dim;
    uint8_t  pad[7];
    double   rmsd_threshold;
    double   distance_cutoff;
    double   max_dynamic_distance;
    double   coords[ENZYMM_MAX_TPL_ATOMS][3];
    double   dist_weight[ENZYMM_MAX_TPL_ATOMS];
} GpuScoreTpl;

/* HOT 16-byte struct (single coalesced 128-bit float4 load per lane!): rejects ~97% of candidates! */
typedef struct __attribute__((aligned(16))) {
    float   x0;
    float   y0;
    float   z0;
    int32_t res_seq;
} GpuTripHot;

/* COLD 48-byte struct: ONLY loaded for the ~3% of triplets passing (0,0) distance & res_seq check! */
typedef struct {
    float    x1, y1, z1;
    float    x2, y2, z2;
    float    d01, d02, d12;
    uint32_t a0, a1, a2;
    uint16_t chain_id;
    uint16_t pad;
} GpuTripCold;

/* 32-byte aligned exact FP64 atom coordinates + original molecule atom index. */
typedef struct {
    double   x;
    double   y;
    double   z;
    uint32_t orig_idx;
    uint32_t pad;
} GpuAtomCoord;

/* Pre-chunked cooperative warp work item */
typedef struct {
    uint32_t mol_idx;
    uint32_t tpl_idx;
    uint32_t i0_beg;
    uint32_t i0_end;
    uint8_t  ro[ENZYMM_MAX_TPL_RES];
} GpuWorkItem;

typedef struct {
    uint32_t mol_idx;
    uint32_t tpl_idx;
    double   rmsd;
    uint32_t atom_orig_idx[ENZYMM_MAX_TPL_ATOMS];
} GpuHitOut;

typedef struct {
    uint32_t mol_idx;
    uint32_t tpl_idx;
} GpuOverflowPair;

/* Lifecycle */
void *enzymm_cuda_create(
    int device_id,
    int n_templates,
    int n_specs,
    const GpuGeomTpl *geom_tpls,
    const GpuScoreTpl *score_tpls,
    int n_upper_pairs,
    const float *lo2_upper_9,
    const float *hi2_upper_9,
    const float *dmax00_upper,
    char *err_buf,
    size_t err_buf_len
);

void enzymm_cuda_destroy(void *handle);

const char *enzymm_cuda_device_name(const void *handle);
size_t enzymm_cuda_vram_bytes(const void *handle);

int enzymm_cuda_search_batch(
    void *handle,
    int n_mols,
    const uint32_t *spec_off,
    int n_triplets,
    const GpuTripHot *hot_trips,
    const GpuTripCold *cold_trips,
    int n_atoms,
    const GpuAtomCoord *atoms,
    int n_work_dim24,
    const GpuWorkItem *work_dim24,
    int n_work_dim58,
    const GpuWorkItem *work_dim58,
    int ignore_chain_mode,
    int max_cands_cap,
    int max_hits_cap,
    GpuHitOut *hits_out,
    int *n_hits_out,
    int *n_cands_total_out,
    int max_overflow_cap,
    GpuOverflowPair *overflow_out,
    int *n_overflow_out
);

#ifdef __cplusplus
}
#endif

#endif /* ENZYMM_CUDA_H */
