#ifndef TBLASTN_FAST_CUDA_H
#define TBLASTN_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TBLASTN_CUDA_ABI_VERSION 3
#define TBLASTN_CUDA_MAX_SEEDS   8

typedef struct {
    uint32_t q_pos;
    uint32_t s_pos;
    uint32_t q_start;
    uint32_t q_end;
    uint32_t s_start;
    uint32_t s_end;
    int32_t  score;
    uint32_t _pad;
} TblastnRawHit;

typedef struct {
    uint32_t q_off;
    uint32_t q_len;
    uint32_t s_off;
    uint32_t s_len;
    uint32_t seed_q;
    uint32_t seed_s;
    int32_t  cutoff;
    uint32_t _pad;
} TblastnGapTask;

typedef struct TblastnCudaCtx TblastnCudaCtx;

int tblastn_cuda_abi_version(void);
int tblastn_cuda_device_count(void);
int tblastn_cuda_device_info(int device_id, char *name_buf, int name_len,
                             int *cc_major, int *cc_minor, uint64_t *vram_bytes);

TblastnCudaCtx *tblastn_cuda_create(int device_id);
void tblastn_cuda_destroy(TblastnCudaCtx *ctx);

int tblastn_cuda_set_matrix(TblastnCudaCtx *ctx, const int8_t *matrix_26x26);

/* Upload flat query pool once per run. */
int tblastn_cuda_upload_queries(
    TblastnCudaCtx *ctx,
    const uint8_t  *q_concat,
    uint32_t        q_concat_len,
    const uint32_t *q_pos_to_unit,
    const int32_t  *q_unit_cutoffs,
    uint32_t        num_q_units
);

/* Upload one weight-6 A10 spaced-seed CSR table + 125 KB presence bitset once per run. */
int tblastn_cuda_upload_seed(
    TblastnCudaCtx *ctx,
    uint32_t        seed_idx,
    const uint8_t   mask[6],
    const uint32_t *bitset,
    uint32_t        bitset_words,
    const uint32_t *offsets,
    uint32_t        offsets_len,
    const uint32_t *entries,
    uint32_t        entries_len
);

/* Translate NT chunk on GPU directly into GPU subject buffer + GPU A10 buffer,
   and copy translated AA back to host out_aa_concat for Stage 3 traceback. */
int tblastn_cuda_translate_subjects(
    TblastnCudaCtx *ctx,
    const uint8_t  *nt_concat,
    uint32_t        nt_total_len,
    const uint32_t *nt_offsets,
    const uint32_t *nt_lens,
    uint32_t        num_nt_seqs,
    const int8_t   *frames,
    uint32_t        num_frames,
    const uint8_t  *gcode_64,
    uint8_t        *out_aa_concat,
    const uint32_t *out_aa_offsets,
    uint32_t        out_aa_total_len
);

/* Upload protein subject chunk to GPU and convert to A10 on GPU. */
int tblastn_cuda_upload_subjects(
    TblastnCudaCtx *ctx,
    const uint8_t  *subj_concat,
    uint32_t        subj_concat_len
);

/* Stage 1: Scan all uploaded spaced seeds [0..num_seeds) against the current GPU subject chunk.
   Accumulates all hits into a single output array with one D2H copy. */
int tblastn_cuda_scan_all_seeds(
    TblastnCudaCtx *ctx,
    uint32_t        num_seeds,
    int32_t         seed_score_min,
    int32_t         x_drop_ungap,
    TblastnRawHit  *out_hits,
    uint32_t        max_hits,
    uint32_t       *out_num_hits
);

/* Stage 2: 2-tier GPU exact affine-gap X-drop score filter (Tier-1 SMEM ring-64 + Tier-2 global ring-2048). */
int tblastn_cuda_gapped_score_batch(
    TblastnCudaCtx       *ctx,
    const TblastnGapTask *tasks,
    uint32_t              num_tasks,
    int32_t               gap_open,
    int32_t               gap_extend,
    int32_t               x_drop_gap,
    int32_t              *out_scores
);

#ifdef __cplusplus
}
#endif

#endif
