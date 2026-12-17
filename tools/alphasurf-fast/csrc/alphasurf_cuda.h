#ifndef ALPHASURF_CUDA_H
#define ALPHASURF_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ASURF_CUDA_PREC_BF16 0
#define ASURF_CUDA_PREC_FP32 1
#define ASURF_CUDA_PREC_TF32 2
#define ASURF_CUDA_PREC_FP16 3

typedef struct {
    int32_t dim;          /* 128 */
    int32_t depth;        /* 6 */
    int32_t stem_in_dim;  /* 14 */
    int32_t output_dim;   /* 512 */
    int32_t max_modes;    /* 64 */
    const float *stem_0_w; /* [dim, stem_in_dim] */
    const float *stem_0_b; /* [dim] */
    const float *stem_2_w; /* [dim, dim] */
    const float *stem_2_b; /* [dim] */
    /* Per-block arrays of length `depth` */
    const float *const *block_time;       /* each [dim] */
    const float *const *block_update_0_w; /* each [2*dim, 3*dim] */
    const float *const *block_update_0_b; /* each [2*dim] */
    const float *const *block_update_2_w; /* each [dim, 2*dim] */
    const float *const *block_update_2_b; /* each [dim] */
    const float *const *block_norm_w;     /* each [dim] */
    const float *const *block_norm_b;     /* each [dim] */
    const float *out_norm_w;              /* [dim] */
    const float *out_norm_b;              /* [dim] */
    const float *out_w;                   /* [output_dim, dim] */
    const float *out_b;                   /* [output_dim] */
} AsurfCudaWeightsDesc;

/* Packed batch of structures for GPU batched spectral solve + neural encoder.
 * For structures with `use_gpu_spectral[s] == 1`, GPU computes evals & evecs via
 * batched FP64 Shift-Invert Block Lanczos directly from the sparse LDL^T factors;
 * for `use_gpu_spectral[s] == 0` (e.g. tiny meshes n <= 140), precomputed
 * `host_evals` and `host_evecs` are uploaded instead. */
typedef struct {
    int32_t batch_size;
    int32_t total_vertices;
    int32_t total_grad_edges;
    int32_t total_ldl_nnz;
    int32_t total_comps;

    /* Per-structure metadata [batch_size] / [batch_size + 1] */
    const int32_t *struct_v_off;     /* [B + 1] vertex offsets */
    const int32_t *struct_k;         /* [B] number of eigenmodes (<= 64) */
    const int32_t *struct_use_gpu_sp;/* [B] 1 = GPU Lanczos, 0 = use host_evals/evecs */
    const int32_t *struct_lp_off;    /* [B + 1] offset into packed Lp (n_s + 1 per struct) */
    const int32_t *struct_li_off;    /* [B + 1] offset into packed Li/Lx */
    const int32_t *struct_comp_off;  /* [B + 1] offset into packed comp_norm */
    const double  *struct_sigma_pos; /* [B] positive shift used in LDL^T */

    /* Packed per-vertex inputs */
    const float   *encoder_inputs;   /* [total_vertices, 14] */
    const float   *mass_f32;         /* [total_vertices] */
    const int32_t *grad_ptr;         /* [total_vertices + 1] global CSR ptrs */
    const int32_t *grad_nbr;         /* [total_grad_edges] global vertex indices */
    const float   *grad_inv_deg;     /* [total_vertices] */

    /* Packed sparse LDL^T factors for GPU spectral solve */
    const int32_t *ldl_lp;           /* [sum(n_s + 1)] local per-struct Lp */
    const int32_t *ldl_li;           /* [total_ldl_nnz] local row indices */
    const double  *ldl_lx;           /* [total_ldl_nnz] values */
    const double  *ldl_d_inv;        /* [total_vertices] */
    const int32_t *ldl_perm;         /* [total_vertices] */
    const double  *ldl_inv_sqrt_m;   /* [total_vertices] */
    const int32_t *ldl_comp_id;      /* [total_vertices] */
    const double  *ldl_comp_norm;    /* [total_comps] */

    /* Precomputed host spectral bases (only read where struct_use_gpu_sp[s] == 0) */
    const float   *host_evals;       /* [B, 64] */
    const float   *host_evecs;       /* [total_vertices, 64] */

    /* Output buffers (host) */
    float *out_vertex_emb;           /* [total_vertices, 512] (optional, NULL to skip D2H) */
    float *out_pooled_emb;           /* [B, 2048] (optional, NULL to skip) */
} AsurfCudaBatchDesc;

void *alphasurf_cuda_create(
    int device_id,
    int precision,
    const AsurfCudaWeightsDesc *weights,
    char *err_buf,
    size_t err_buf_len
);

void alphasurf_cuda_destroy(void *handle);
const char *alphasurf_cuda_device_name(const void *handle);
int alphasurf_cuda_sm_version(const void *handle);
int alphasurf_cuda_effective_precision(const void *handle);
size_t alphasurf_cuda_vram_bytes(const void *handle);

/* Run batched GPU spectral eigensolve (where requested) + fused neural encoder + GPU pooling.
 * Returns 0 on success, non-zero on error. */
int alphasurf_cuda_run_batch(
    void *handle,
    const AsurfCudaBatchDesc *batch,
    char *err_buf,
    size_t err_buf_len
);

#ifdef __cplusplus
}
#endif

#endif
