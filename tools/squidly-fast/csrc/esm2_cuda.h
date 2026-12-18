#ifndef ESM2_CUDA_H
#define ESM2_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ESM2_PREC_FP16 0
#define ESM2_PREC_BF16 1
#define ESM2_PREC_TF32 2
#define ESM2_PREC_FP32 3

typedef struct {
    int vocab_size;
    int d_model;
    int num_heads;
    int head_dim;
    int d_ff;
    int num_layers;
    int weight_dtype;  /* 0 = FP32, 1 = FP16 */
    int token_dropout; /* 1 = ESM2 token dropout scaling (0.88), 0 = disabled */
    float ln_eps;

    const float *embed_tokens;       /* [vocab_size, d_model] FP32 */
    const float *final_ln_w;         /* [d_model] FP32 */
    const float *final_ln_b;         /* [d_model] FP32 */

    /* Per-layer pointer arrays of length num_layers */
    const float *const *attn_ln_w;   /* [d_model] FP32 */
    const float *const *attn_ln_b;   /* [d_model] FP32 */
    const void  *const *qkv_w;       /* [3 * d_model, d_model] in weight_dtype */
    const float *const *qkv_b;       /* [3 * d_model] FP32 */
    const void  *const *o_w;         /* [d_model, d_model] in weight_dtype */
    const float *const *o_b;         /* [d_model] FP32 */
    const float *const *ffn_ln_w;    /* [d_model] FP32 */
    const float *const *ffn_ln_b;    /* [d_model] FP32 */
    const void  *const *fc1_w;       /* [d_ff, d_model] in weight_dtype */
    const float *const *fc1_b;       /* [d_ff] FP32 */
    const void  *const *fc2_w;       /* [d_model, d_ff] in weight_dtype */
    const float *const *fc2_b;       /* [d_model] FP32 */
} Esm2WeightsDesc;

typedef struct Esm2CudaEngine Esm2CudaEngine;

int esm2_cuda_probe(int device_id, char *name_buf, size_t name_cap, int *sm_out);

Esm2CudaEngine *esm2_cuda_create(
    int device_id,
    int precision,
    int max_tokens,
    const Esm2WeightsDesc *weights,
    char *err_buf,
    size_t err_cap
);

void esm2_cuda_destroy(Esm2CudaEngine *eng);
const char *esm2_cuda_device_name(const Esm2CudaEngine *eng);
int esm2_cuda_resolved_precision(const Esm2CudaEngine *eng);
int esm2_cuda_max_tokens(const Esm2CudaEngine *eng);
int esm2_cuda_max_seqs(const Esm2CudaEngine *eng);
size_t esm2_cuda_vram_bytes(const Esm2CudaEngine *eng);

/* Run one VarLen micro-batch of n_seqs sequences (total_tokens <= max_tokens).
 *   token_ids:  [total_tokens] int32 (with <cls> and <eos> included)
 *   cu_seqlens: [n_seqs + 1] int32
 *   per_tok_out: [total_tokens * d_model] FP32 post-emb_layer_norm_after hidden states
 */
int esm2_cuda_encode_varlen(
    Esm2CudaEngine *eng,
    int n_seqs,
    int total_tokens,
    const int32_t *token_ids,
    const int32_t *cu_seqlens,
    float *per_tok_out
);

#ifdef __cplusplus
}
#endif

#endif /* ESM2_CUDA_H */
