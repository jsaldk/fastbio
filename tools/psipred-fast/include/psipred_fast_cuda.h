#ifndef PSIPRED_FAST_CUDA_H
#define PSIPRED_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Stage-1 network dimensions (PSIPRED v4.0) */
#define PSIPRED_S1_FEAT_DIM   41
#define PSIPRED_S1_WIN_HALF   17
#define PSIPRED_S1_WIN_LEN    35
#define PSIPRED_S1_NUM_IN     1435
#define PSIPRED_S1_CONV_W     9
#define PSIPRED_S1_CONV_D     45
#define PSIPRED_S1_CONV_K     369
#define PSIPRED_S1_NUM_CONV   1215
#define PSIPRED_S1_NUM_HID    40
#define PSIPRED_S1_NUM_OUT    3
#define PSIPRED_S1_SPLIT_K    1172

/* Stage-2 network dimensions (PSIPRED v4.0) */
#define PSIPRED_S2_WIN_HALF   7
#define PSIPRED_S2_WIN_LEN    15
#define PSIPRED_S2_NUM_IN     64
#define PSIPRED_S2_NUM_HID    25
#define PSIPRED_S2_NUM_OUT    3

/* Probe GPU availability and populate device name. Returns 0 on success. */
int psipred_cuda_probe(int *out_device_count, char *out_name, int name_cap);

/* Create GPU context and upload Stage-1 ensemble weights (n_models sets)
 * and optional Stage-2 weights (pass NULL for p2_w1 if Stage-2 not needed).
 * Returns 0 on success and sets *out_handle. */
int psipred_cuda_create(
    int n_models,
    const float *s1_w1_all,  /* [n_models][1215][369] */
    const float *s1_b1_all,  /* [n_models][1215] */
    const float *s1_w2_all,  /* [n_models][40][1215] */
    const float *s1_b2_all,  /* [n_models][40] */
    const float *s1_w3_all,  /* [n_models][3][40] */
    const float *s1_b3_all,  /* [n_models][3] */
    const float *s2_w1,      /* optional [25][64] */
    const float *s2_b1,      /* optional [25] */
    const float *s2_w2,      /* optional [3][25] */
    const float *s2_b2,      /* optional [3] */
    void **out_handle
);

/* Destroy GPU context and free all device allocations. */
void psipred_cuda_destroy(void *handle);

/* Run Stage-1 ensemble inference on a batch of n_res residues.
 * feat_slab: padded per-sequence feature rows [n_feat_rows * 41].
 * res_feat_row: [n_res] starting row index in feat_slab for each residue's 35-pos window.
 * out_probs: [n_res * 3] confidence-weighted ensemble averages [C, H, E].
 * Returns 0 on success. */
int psipred_cuda_stage1_batch(
    void *handle,
    const float *feat_slab,
    uint32_t n_feat_rows,
    const uint32_t *res_feat_row,
    uint32_t n_res,
    float *out_probs
);

/* Run one Stage-2 iteration on a batch of n_res residues across n_seqs sequences.
 * in_probs: [n_res * 3] current [C, H, E] scores.
 * seq_offsets: [n_seqs + 1] prefix-sum residue offsets.
 * out_probs: [n_res * 3] filtered [C, H, E] scores.
 * Returns 0 on success. */
int psipred_cuda_stage2_iter(
    void *handle,
    const float *in_probs,
    const uint32_t *seq_offsets,
    uint32_t n_seqs,
    uint32_t n_res,
    float *out_probs
);

/* Query peak device memory allocated by this handle in bytes. */
uint64_t psipred_cuda_peak_vram_bytes(void *handle);

#ifdef __cplusplus
}
#endif

#endif /* PSIPRED_FAST_CUDA_H */
