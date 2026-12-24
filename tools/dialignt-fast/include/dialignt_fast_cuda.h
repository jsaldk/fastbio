#ifndef DIALIGNT_FAST_CUDA_H
#define DIALIGNT_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DIALIGNT_CUDA_ABI_VERSION 1

typedef struct {
    uint16_t pos_a;
    uint16_t pos_b;
    uint16_t len;
    uint16_t raw_score;
    int32_t  weight_q16;
} DialigntRawFrag;

typedef struct {
    uint32_t seq_i;
    uint32_t seq_j;
    int32_t  log_f_q16;
    uint32_t _pad;
} DialigntPairJob;

typedef struct {
    int32_t min_len;
    int32_t max_frag_len;
    int32_t score_stride;
    int32_t max_single_score;
    int32_t r_thresh_q16;
    int32_t low_win_max;
    int32_t min_win_sum;
    int32_t is_dna_id;
} DialigntScanParams;

int32_t dialignt_cuda_abi_version(void);
int32_t dialignt_cuda_device_count(void);
int32_t dialignt_cuda_device_info(
    int32_t device_id,
    char *name_out,
    int32_t name_cap,
    int32_t *cc_major,
    int32_t *cc_minor,
    uint64_t *vram_bytes);

void *dialignt_cuda_create(int32_t device_id);
void  dialignt_cuda_destroy(void *ctx);

int32_t dialignt_cuda_upload_tables(
    void *ctx,
    const uint8_t *score_mat_1024,
    const int32_t *neg_ln_p,
    int32_t neg_ln_p_len,
    const int32_t *corr_lut,
    int32_t corr_lut_len);

int32_t dialignt_cuda_upload_seqs(
    void *ctx,
    const uint8_t *seq_concat,
    uint64_t total_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t n_seqs);

int32_t dialignt_cuda_scan_pairs(
    void *ctx,
    const DialigntPairJob *jobs,
    uint32_t n_jobs,
    const DialigntScanParams *params,
    uint32_t max_frags_per_pair,
    DialigntRawFrag *out_frags,
    uint32_t *out_counts,
    uint8_t *out_overflow);

#ifdef __cplusplus
}
#endif

#endif /* DIALIGNT_FAST_CUDA_H */
