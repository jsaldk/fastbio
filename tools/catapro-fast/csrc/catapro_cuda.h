#ifndef CATAPRO_CUDA_H
#define CATAPRO_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CATAPRO_PREC_FP16 0
#define CATAPRO_PREC_BF16 1
#define CATAPRO_PREC_TF32 2
#define CATAPRO_PREC_FP32 3

/* Weight descriptor passed from Rust mmap to CUDA engine creation */
typedef struct {
    int vocab_size;
    int d_model;
    int d_kv;
    int num_heads;
    int d_ff;
    int num_layers;
    int num_buckets;
    int max_distance;
    int ffn_type;     /* 0 = ReLU (ProtT5), 1 = Gated-GELU (MolT5) */
    int weight_dtype; /* 0 = FP32, 1 = FP16 */
    float rms_eps;

    const void *embed_tokens;         /* [vocab_size, d_model] in weight_dtype */
    const float *rel_attn_bias;       /* [num_heads, num_buckets] in FP32 */
    const float *final_ln;            /* [d_model] in FP32 */

    /* Per-layer pointer arrays of length num_layers */
    const float *const *attn_ln;      /* each [d_model] FP32 */
    const void *const *qkv;           /* each [3*H*D, d_model] in weight_dtype */
    const void *const *o_proj;        /* each [d_model, H*D] in weight_dtype */
    const float *const *ffn_ln;       /* each [d_model] FP32 */
    const void *const *wi;            /* each [d_ff or 2*d_ff, d_model] in weight_dtype */
    const void *const *wo;            /* each [d_model, d_ff] in weight_dtype */
} CataproT5WeightsDesc;

typedef struct CataproT5CudaEngine CataproT5CudaEngine;

/* Probe CUDA device count & primary device name without allocating an engine. */
int catapro_cuda_probe(int device_id, char *name_buf, size_t name_cap, int *sm_out);

/* Create a CUDA T5 encoder engine (ProtT5-XL or MolT5-base). */
CataproT5CudaEngine *catapro_t5_cuda_create(
    int device_id,
    int precision,
    int max_tokens,
    const CataproT5WeightsDesc *weights,
    char *err_buf,
    size_t err_cap
);

void catapro_t5_cuda_destroy(CataproT5CudaEngine *eng);
const char *catapro_t5_cuda_device_name(const CataproT5CudaEngine *eng);
int catapro_t5_cuda_resolved_precision(const CataproT5CudaEngine *eng);
int catapro_t5_cuda_max_tokens(const CataproT5CudaEngine *eng);
int catapro_t5_cuda_max_seqs(const CataproT5CudaEngine *eng);
size_t catapro_t5_cuda_vram_bytes(const CataproT5CudaEngine *eng);

/* Run one VarLen micro-batch of n_seqs sequences (total_tokens <= max_tokens, n_seqs <= max_seqs).
 *   token_ids: [total_tokens] int32
 *   cu_seqlens: [n_seqs + 1] int32, cu_seqlens[0] = 0, cu_seqlens[n_seqs] = total_tokens
 *   mean_out: if non-NULL, [n_seqs * d_model] FP32 mean over tokens [cu[i]..cu[i+1]-1] (drops final EOS)
 *   per_tok_out: if non-NULL, [total_tokens * d_model] FP32 full per-token final hidden states
 * Returns 0 on success, non-zero on CUDA error.
 */
int catapro_t5_cuda_encode_varlen(
    CataproT5CudaEngine *eng,
    int n_seqs,
    int total_tokens,
    const int32_t *token_ids,
    const int32_t *cu_seqlens,
    float *mean_out,
    float *per_tok_out
);

#ifdef __cplusplus
}
#endif

#endif /* CATAPRO_CUDA_H */
