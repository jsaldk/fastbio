#ifndef TBLASTX_FAST_CUDA_H
#define TBLASTX_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TBLASTX_CUDA_ABI_VERSION 2
#define TBLASTX_Q_BLOCK_MAX 4096
#define TBLASTX_DIAG_SIZE 8192
#define TBLASTX_WORD_TABLE_SIZE 8000

typedef struct {
    uint32_t q_start;      /* global index in q_concat */
    uint32_t q_end;        /* exclusive global index in q_concat */
    uint32_t s_frame_idx;  /* logical subject-frame index in current batch */
    uint32_t s_start;      /* 0-based aa start in subject frame */
    uint32_t s_end;        /* 0-based exclusive aa end in subject frame */
    int32_t  score;        /* exact raw ungapped alignment score */
} TblastxRawHsp;

typedef struct {
    uint32_t q_base;       /* starting offset in q_concat */
    uint32_t q_len;        /* <= TBLASTX_Q_BLOCK_MAX */
    uint32_t off_base;     /* offset in flat block_offsets */
    uint32_t ent_base;     /* offset in flat block_entries */
    uint32_t bitset_base;  /* offset in flat block_bitsets */
    uint32_t _pad;
} TblastxQueryBlockMeta;

typedef struct {
    uint32_t s_off;        /* starting offset of full frame in s_concat */
    uint32_t s_len;        /* full frame length in aa */
    uint32_t s_frame_idx;  /* logical subject-frame index for output HSPs */
    uint32_t scan_start;   /* inclusive word start for this tile */
    uint32_t scan_end;     /* exclusive word end for this tile */
    uint32_t _pad;
} TblastxSubjTileMeta;

int tblastx_cuda_abi_version(void);
int tblastx_cuda_device_count(void);
int tblastx_cuda_device_info(int dev_id, char *name_buf, int name_cap,
                             int *cc_major, int *cc_minor, uint64_t *vram_bytes);

void *tblastx_cuda_create(int dev_id);
void  tblastx_cuda_destroy(void *ctx);

int tblastx_cuda_set_matrix(void *ctx, const int8_t *mat26x26);

int tblastx_cuda_upload_queries(
    void *ctx,
    const uint8_t *q_concat,
    uint32_t q_concat_len,
    const TblastxQueryBlockMeta *blocks,
    uint32_t num_blocks,
    const uint32_t *all_offsets,
    uint32_t total_offsets,
    const uint16_t *all_entries,
    uint32_t total_entries,
    const uint32_t *all_bitsets,
    uint32_t total_bitset_words,
    uint32_t word_size,
    uint32_t table_size,
    uint32_t bitset_words
);

int tblastx_cuda_scan_batch(
    void *ctx,
    const uint8_t *s_concat,
    uint32_t s_concat_len,
    const TblastxSubjTileMeta *s_tiles,
    uint32_t num_s_tiles,
    int32_t window_size,
    int32_t xdrop_raw,
    int32_t min_score,
    TblastxRawHsp *out_hsps,
    uint32_t max_hsps,
    uint32_t *out_count,
    uint32_t *out_overflow
);

#ifdef __cplusplus
}
#endif

#endif /* TBLASTX_FAST_CUDA_H */
