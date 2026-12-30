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
// Uses precomputed pow075 LUTs, FP32 pre-filter with exact FP64 tie-breaking,
// and 2D multi-query register-tiled PTX LOP3 bit-parallel LCS.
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

// Thread-safe MST entry point writing per-call backend ("cuda_prim", "cuda_boruvka", or "none")
// and fallback/error reason directly into caller-owned buffers (no mutable state on ctx).
int famsa_cuda_mst_ex(
    FamsaCudaCtx* ctx,
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    int dist_mode,
    uint32_t* out_u,
    uint32_t* out_v,
    double* out_dist,
    char* out_backend,
    size_t out_backend_cap,
    char* out_reason,
    size_t out_reason_cap);

// GPU 2D-tiled pairwise distance / PID matrix computation.
int famsa_cuda_dist_matrix_f32(
    FamsaCudaCtx* ctx,
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    int dist_mode,
    int square,
    float* out_matrix);

// GPU batched K queries vs N targets LCS lengths (for medoidtree).
int famsa_cuda_lcs_queries_vs_all(
    FamsaCudaCtx* ctx,
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    const uint32_t* query_ids,
    uint32_t n_queries,
    uint32_t* out_lcs);

// Descriptor for a single profile-profile alignment task in a GPU wave batch.
typedef struct FamsaDpTaskDesc {
    uint32_t w1;
    uint32_t w2;
    uint32_t card1;
    uint32_t card2;
    uint64_t c1_off;     // offset in int32_t[32] columns inside batch c1_buf
    uint64_t s1_off;     // offset in int64_t[32] columns inside batch s1_buf
    uint64_t c2_off;     // offset in int32_t[32] columns inside batch c2_buf
    uint64_t s2_off;     // offset in int64_t[32] columns inside batch s2_buf
    uint64_t path_off;   // offset in uint8_t inside out_paths (capacity >= w1 + w2)
} FamsaDpTaskDesc;

// GPU wave-batched & wide-profile anti-diagonal affine-gap DP with device-side traceback.
// Reuses persistent scratch slab inside FamsaCudaCtx (zero per-wave cudaMalloc).
// Writes forward paths (DIR_D=0, DIR_H=1, DIR_V=2) into out_paths[path_off .. path_off + out_path_lens[k]]
// and optimal scores into out_scores[k]. Returns 0 on success.
int famsa_cuda_align_wave_batch(
    FamsaCudaCtx* ctx,
    uint32_t n_tasks,
    const FamsaDpTaskDesc* tasks,
    const int32_t* c1_buf, uint64_t c1_cols_total,
    const int64_t* s1_buf, uint64_t s1_cols_total,
    const int32_t* c2_buf, uint64_t c2_cols_total,
    const int64_t* s2_buf, uint64_t s2_cols_total,
    int64_t gap_open,
    int64_t gap_ext,
    int64_t gap_term_open,
    int64_t gap_term_ext,
    uint8_t* out_paths,
    uint64_t out_paths_cap,
    uint32_t* out_path_lens,
    int64_t* out_scores);

#ifdef __cplusplus
}
#endif

#endif // FAMSA_CUDA_H
