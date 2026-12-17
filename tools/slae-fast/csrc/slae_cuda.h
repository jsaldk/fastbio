#ifndef SLAE_CUDA_H
#define SLAE_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SLAE_PREC_BF16 0
#define SLAE_PREC_FP32 1
#define SLAE_PREC_TF32 2
#define SLAE_PREC_FP8  3
#define SLAE_PREC_FP16 4

typedef struct {
    float r_max;
    float poly_p;
    float bessel_prefactor;
    float per_layer_cutoffs[3];
    float res_old[2];
    float res_new[2];
    float bessel_weights[8];
    float rb_mean[8];
    float rb_inv_std[8];
    float w3j1_diag[3];

    /* 21 FP32 weight pointers in fixed ABI order (same as SlaeWeights) */
    const float *tensors[21];
} SlaeCudaWeightsDesc;

typedef struct SlaeCudaEngine SlaeCudaEngine;

SlaeCudaEngine *slae_cuda_create(
    int device_id,
    int precision,
    const SlaeCudaWeightsDesc *weights,
    char *err_buf,
    size_t err_cap
);

void slae_cuda_destroy(SlaeCudaEngine *eng);

const char *slae_cuda_device_name(const SlaeCudaEngine *eng);
int slae_cuda_resolved_precision(const SlaeCudaEngine *eng);
int slae_cuda_max_tile_edges(const SlaeCudaEngine *eng);
int slae_cuda_max_tile_atoms(const SlaeCudaEngine *eng);
size_t slae_cuda_vram_bytes(const SlaeCudaEngine *eng);

/* Submit an atom tile on slot 0 or 1 (async H2D + compute + D2H into pinned output).
 * Returns 0 on success, non-zero on CUDA error. */
int slae_cuda_submit_tile(
    SlaeCudaEngine *eng,
    int slot,
    int n_atoms,
    int n_edges,
    const float *pos_xyz,       /* [n_atoms * 3] */
    const uint8_t *atom_type,   /* [n_atoms] */
    const uint32_t *row_ptr,    /* [n_atoms + 1] (0-based within tile) */
    const uint32_t *col_idx,    /* [n_edges] (index into pos_xyz / atom_type, may include neighbor atoms in pos_xyz) */
    const uint32_t *edge_center,/* [n_edges] (0..n_atoms-1) */
    const float *node_norm,     /* [n_atoms] */
    int n_pos_total             /* total atoms in pos_xyz / atom_type (>= n_atoms; includes external neighbors) */
);

/* Wait for slot to finish and copy n_atoms * 128 floats into atom_emb_out. */
int slae_cuda_finish_tile(
    SlaeCudaEngine *eng,
    int slot,
    int n_atoms,
    float *atom_emb_out
);

/* Isolated cuBLASLt GEMM unit test hook: C[M, N] = A[M, K] @ B[N, K]^T */
int slae_cuda_test_gemm(
    int device_id,
    int precision,
    int M, int N, int K,
    const float *A_mk,
    const float *B_nk,
    float *C_mn
);

#ifdef __cplusplus
}
#endif

#endif
