#ifndef FASTA3_FAST_CUDA_H
#define FASTA3_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FASTA3_CUDA_ABI_VERSION 1

typedef struct {
    uint32_t target_idx;
    int32_t d_center;
    int32_t band_half;
    int32_t _pad;
} Fasta3CudaBandedTask;

int32_t fasta3_cuda_abi_version(void);
int32_t fasta3_cuda_device_count(void);
int32_t fasta3_cuda_device_info(
    int32_t dev_id,
    char *name_buf,
    int32_t name_buf_len,
    int32_t *cc_major,
    int32_t *cc_minor,
    uint64_t *vram_bytes);

void *fasta3_cuda_create(int32_t dev_id);
void fasta3_cuda_destroy(void *ctx);

/* Upload alpha_size x alpha_size scoring matrix (alpha_size <= 32). */
int32_t fasta3_cuda_set_matrix(void *ctx, const int8_t *mat, int32_t alpha_size);

/* Upload concatenated target sequences once per database. */
int32_t fasta3_cuda_upload_targets(
    void *ctx,
    const uint8_t *t_concat,
    uint64_t t_concat_len,
    const uint64_t *t_offsets,
    const uint32_t *t_lens,
    uint32_t n_targets);

/* Score a batch of queries against all uploaded targets (exact affine-gap SW).
 * out_scores has length n_queries * n_targets in row-major order [q * n_targets + t]. */
int32_t fasta3_cuda_score_queries(
    void *ctx,
    const uint8_t *q_concat,
    uint64_t q_concat_len,
    const uint64_t *q_offsets,
    const uint32_t *q_lens,
    uint32_t n_queries,
    int32_t gap_first,
    int32_t gap_ext,
    int32_t *out_scores);

/* Score a batch of banded SW tasks for a single query against selected targets. */
int32_t fasta3_cuda_score_banded(
    void *ctx,
    const uint8_t *q,
    uint32_t qlen,
    const Fasta3CudaBandedTask *tasks,
    uint32_t n_tasks,
    int32_t gap_first,
    int32_t gap_ext,
    int32_t *out_scores);

#ifdef __cplusplus
}
#endif

#endif
