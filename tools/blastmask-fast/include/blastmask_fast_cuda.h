#ifndef BLASTMASK_FAST_CUDA_H
#define BLASTMASK_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BLASTMASK_CUDA_OK           0
#define BLASTMASK_CUDA_ERR_NO_DEV   1
#define BLASTMASK_CUDA_ERR_OVERFLOW 2
#define BLASTMASK_CUDA_ERR_RUNTIME  3

int blastmask_cuda_probe(
    int *dev_count,
    char *name_buf,
    size_t name_cap,
    int *cc_major,
    int *cc_minor
);

const char *blastmask_cuda_flavor(void);

int blastmask_cuda_seg_batch(
    const uint8_t *flat_ascii,
    size_t flat_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t num_seqs,
    uint32_t window,
    double locut,
    double hicut,
    uint32_t *out_sid,
    uint32_t *out_from,
    uint32_t *out_to,
    uint32_t max_hits,
    uint32_t *hit_count
);

int blastmask_cuda_dust_batch(
    const uint8_t *flat_ascii,
    size_t flat_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t num_seqs,
    uint32_t window,
    uint32_t level,
    uint32_t *out_sid,
    uint32_t *out_from,
    uint32_t *out_to,
    uint32_t max_hits,
    uint32_t *hit_count
);

void blastmask_cuda_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif
