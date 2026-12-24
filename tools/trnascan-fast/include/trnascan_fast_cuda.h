#ifndef TRNASCAN_FAST_CUDA_H
#define TRNASCAN_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRNASCAN_CUDA_ABI_VERSION 1

typedef struct trnascan_cuda_ctx trnascan_cuda_ctx_t;

int32_t trnascan_cuda_abi_version(void);
int32_t trnascan_cuda_device_count(void);
int32_t trnascan_cuda_device_info(
    int32_t device_id,
    char *name_buf,
    int32_t name_buf_len,
    int32_t *cc_major,
    int32_t *cc_minor,
    uint64_t *vram_bytes);

trnascan_cuda_ctx_t *trnascan_cuda_create(int32_t device_id);
void trnascan_cuda_destroy(trnascan_cuda_ctx_t *ctx);

/*
 * Stage 1 GPU candidate block scanner.
 * Produces bit-exact block flags identical to trnascan_stage1_scan_blocks():
 *   bit 0 (0x01): forward-strand (+) B-box + T-stem + A-box anchor in block
 *   bit 1 (0x02): reverse-strand (-) B-box + T-stem + A-box anchor in block
 * Each block covers 64 bp of encoded sequence (0=A, 1=C, 2=G, 3=T, 4=N).
 */
int32_t trnascan_cuda_scan_blocks(
    trnascan_cuda_ctx_t *ctx,
    const uint8_t *enc_seq,
    uint64_t seq_len,
    uint64_t n_blocks,
    uint32_t max_ba_dist,
    int32_t b_prefilter,
    int32_t t_arm_thresh,
    int32_t t_arm_strong,
    int32_t a_thresh,
    uint8_t *out_flags);

#ifdef __cplusplus
}
#endif

#endif /* TRNASCAN_FAST_CUDA_H */
