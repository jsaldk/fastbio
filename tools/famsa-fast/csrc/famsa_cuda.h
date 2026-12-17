#ifndef FAMSA_CUDA_H
#define FAMSA_CUDA_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FamsaCudaCtx FamsaCudaCtx;

// Initialize CUDA context on gpu_id; writes device name and compute capability.
// Returns NULL on failure (no GPU / driver mismatch / OOM).
FamsaCudaCtx* famsa_cuda_init(
    int gpu_id,
    char* name_buf,
    size_t name_buf_len,
    int* out_cc_major,
    int* out_cc_minor);

void famsa_cuda_destroy(FamsaCudaCtx* ctx);

// Distance mode constants
#define FAMSA_DIST_INDEL_DIV_LCS    0
#define FAMSA_DIST_INDEL075_DIV_LCS 1
#define FAMSA_DIST_PID              2

// Exact GPU Boruvka MST for N unique sequences (sorted descending by length).
// seqs_flat: concatenated raw symbols (0..24), offsets[0..N-1], lens[0..N-1].
// Outputs N-1 MST edges into out_u[0..N-2], out_v[0..N-2], out_dist[0..N-2].
// Returns 0 on success, non-zero on error.
int famsa_cuda_boruvka_mst(
    FamsaCudaCtx* ctx,
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    int dist_mode,
    uint32_t* out_u,
    uint32_t* out_v,
    double* out_dist);

// GPU 2D-tiled pairwise distance / PID matrix computation.
// If square == 0: computes strict lower triangle of size N*(N-1)/2 where entry (i, j) for i > j is at i*(i-1)/2 + j.
// If square == 1: computes full N*N matrix (row-major, diagonal = 0.0 for dist or 1.0 for PID).
// Returns 0 on success, non-zero on error.
int famsa_cuda_dist_matrix_f32(
    FamsaCudaCtx* ctx,
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    int dist_mode,
    int square,
    float* out_matrix);

// GPU batched K queries vs N targets LCS lengths (for medoidtree seed assignment / sampling).
// query_ids[0..n_queries-1] index into the N sequences.
// Writes out_lcs[q * n_seqs + j] (uint32_t).
int famsa_cuda_lcs_queries_vs_all(
    FamsaCudaCtx* ctx,
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    const uint32_t* query_ids,
    uint32_t n_queries,
    uint32_t* out_lcs);

#ifdef __cplusplus
}
#endif

#endif // FAMSA_CUDA_H
