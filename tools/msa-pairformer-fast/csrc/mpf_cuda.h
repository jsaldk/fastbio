#ifndef MPF_CUDA_H
#define MPF_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MPF_PREC_BF16 0
#define MPF_PREC_FP32 1

typedef struct {
    const uint16_t *msa_ln_w;      /* [464] bf16 */
    const uint16_t *msa_ln_b;      /* [464] bf16 */
    const uint16_t *msa_vg_w;      /* [512, 464] bf16 */
    const uint16_t *pair_ln_w;     /* [256] bf16 */
    const uint16_t *pair_ln_b;     /* [256] bf16 */
    const uint16_t *pair_attn_w;   /* [8, 256] bf16 */
    const uint16_t *to_out_w;      /* [464, 256] bf16 */
} MpfPwaWeights;

typedef struct {
    const uint16_t *norm_w;        /* [dim] bf16 */
    const uint16_t *norm_b;        /* [dim] bf16 */
    const uint16_t *w0;            /* [dim_inner*2, dim] bf16 */
    const uint16_t *w2;            /* [dim, dim_inner] bf16 */
} MpfTransWeights;

typedef struct {
    const uint16_t *norm_w;        /* [464] bf16 */
    const uint16_t *norm_b;        /* [464] bf16 */
    const uint16_t *left_w;        /* [16, 464] bf16 */
    const uint16_t *right_w;       /* [16, 464] bf16 */
    const uint16_t *to_pair_w;     /* [512, 256] bf16 */
    const uint16_t *to_pair_b;     /* [512] bf16 */
    const uint16_t *q_proj_w;      /* [256, 464] bf16 */
    const uint16_t *k_proj_w;      /* [256, 464] bf16 */
    const uint16_t *q_norm_w;      /* [128] bf16 */
    const uint16_t *q_norm_b;      /* [128] bf16 */
    const uint16_t *k_norm_w;      /* [128] bf16 */
    const uint16_t *k_norm_b;      /* [128] bf16 */
    const uint16_t *lambda_q1;     /* [128] bf16 */
    const uint16_t *lambda_k1;     /* [128] bf16 */
    const uint16_t *lambda_q2;     /* [128] bf16 */
    const uint16_t *lambda_k2;     /* [128] bf16 */
    float lambda_init_bf16;        /* bf16(0.8 - 0.6 * exp(-0.3 * l)) cast to f32 */
} MpfOpmWeights;

typedef struct {
    const uint16_t *norm_w;        /* [256] bf16 */
    const uint16_t *norm_b;        /* [256] bf16 */
    const uint16_t *lr_proj_w;     /* [1024, 256] bf16 */
    const uint16_t *out_gate_w;    /* [256, 256] bf16 */
    const uint16_t *out_norm_w;    /* [256] bf16 */
    const uint16_t *out_norm_b;    /* [256] bf16 */
    const uint16_t *to_out_w;      /* [256, 256] bf16 */
} MpfTriMultWeights;

typedef struct {
    MpfPwaWeights pwa;
    MpfTransWeights msa_trans;
    MpfOpmWeights opm;
    MpfTriMultWeights tri_out;
    MpfTriMultWeights tri_in;
    MpfTransWeights pair_trans;
} MpfLayerWeights;

typedef struct {
    const float *norm_w;           /* [256] f32 */
    const float *norm_b;           /* [256] f32 */
    const float *weight;           /* [256] f32 */
    float bias;                    /* f32 */
} MpfContactWeights;

typedef struct {
    int depth;
    int dim_msa;
    int dim_pair;
    int dim_logits;
    int dim_msa_in;
    int dim_opm;
    int dim_qk;
    int heads;
    int head_dim;
    int contact_layer;
    int confind_layer;

    const uint16_t *rpe_w;         /* [256, 139] bf16 */
    const uint16_t *token_bond_w;  /* [256, 1] bf16 */
    const uint16_t *msa_init_w;    /* [464, 28] bf16 */

    const MpfLayerWeights *layers; /* [depth] */
    MpfPwaWeights final_pwa;
    MpfTransWeights final_trans;

    const uint16_t *lm_init_ln_w;  /* [464] bf16 */
    const uint16_t *lm_init_ln_b;  /* [464] bf16 */
    const uint16_t *lm_dense_w;    /* [928, 464] bf16 */
    const uint16_t *lm_dense_b;    /* [928] bf16 */
    const uint16_t *lm_pre_ln_w;   /* [464] bf16 */
    const uint16_t *lm_pre_ln_b;   /* [464] bf16 */
    const uint16_t *lm_w;          /* [26, 464] bf16 */
    const uint16_t *lm_b;          /* [26] bf16 */

    MpfContactWeights cb_head;
    MpfContactWeights confind_head;
} MpfWeightsDesc;

typedef struct MpfCudaEngine MpfCudaEngine;

int mpf_cuda_probe(int device_id, char *name_buf, size_t name_cap, int *sm_out, size_t *free_mem, size_t *total_mem);

MpfCudaEngine *mpf_cuda_create(
    int device_id,
    int precision,
    int max_batch,
    int num_seqs,
    int seq_len,
    const MpfWeightsDesc *weights,
    char *err_buf,
    size_t err_cap
);

void mpf_cuda_destroy(MpfCudaEngine *eng);
const char *mpf_cuda_device_name(const MpfCudaEngine *eng);
int mpf_cuda_resolved_precision(const MpfCudaEngine *eng);
int mpf_cuda_max_batch(const MpfCudaEngine *eng);
size_t mpf_cuda_vram_weights_bytes(const MpfCudaEngine *eng);
size_t mpf_cuda_vram_slab_bytes(const MpfCudaEngine *eng);
size_t mpf_cuda_estimate_slab_bytes(int precision, int batch, int num_seqs, int seq_len);

/* Upload base tokenized MSA [num_seqs, seq_len] int32 once to device. */
int mpf_cuda_upload_tokens(MpfCudaEngine *eng, const int32_t *tokens, int num_seqs, int seq_len);

/* Forward pass for batch of B masked positions (pass mask_pos[b] = -1 for unmasked).
 *   logits_out:    [B, seq_len, 26] f32 (optional if null)
 *   cb_out:        [B, seq_len, seq_len] f32 (optional if null)
 *   confind_out:   [B, seq_len, seq_len] f32 (optional if null)
 */
int mpf_cuda_forward_batch(
    MpfCudaEngine *eng,
    int batch_size,
    const int32_t *mask_positions,
    int want_contacts,
    float *logits_out,
    float *cb_out,
    float *confind_out
);

/* Extended forward pass that optionally exports the final query MSA representation
 * (after final_msa_transition, right before LMHead.init_ln):
 *   query_emb_out: [B, seq_len, 464] f32 (optional if null)
 */
int mpf_cuda_forward_batch_ex(
    MpfCudaEngine *eng,
    int batch_size,
    const int32_t *mask_positions,
    int want_contacts,
    float *logits_out,
    float *cb_out,
    float *confind_out,
    float *query_emb_out
);

/* Fast DMS helper: runs B masked positions and returns ONLY the logits at each masked position:
 *   masked_logits_out: [B, 26] f32
 */
int mpf_cuda_score_batch(
    MpfCudaEngine *eng,
    int batch_size,
    const int32_t *mask_positions,
    float *masked_logits_out
);

#ifdef __cplusplus
}
#endif

#endif /* MPF_CUDA_H */
