#ifndef DELTABLAST_FAST_CUDA_H
#define DELTABLAST_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DELTABLAST_CUDA_ABI_VERSION 1
#define DELTABLAST_PSSM_STRIDE      32

typedef struct {
    uint32_t subj_oid;
    uint32_t q_start;
    uint32_t q_end;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t seed_q;
    uint32_t seed_s;
    int32_t  score;
} DeltaCudaRawHit;

typedef struct {
    uint32_t subj_oid;
    uint32_t s_off;
    uint32_t s_len;
    uint32_t seed_q;
    uint32_t seed_s;
    int32_t  cutoff;
    uint32_t _pad0;
    uint32_t _pad1;
} DeltaCudaGapTask;

int  delta_cuda_abi_version(void);
int  delta_cuda_device_count(void);
int  delta_cuda_device_info(
    int       device_id,
    char     *name_buf,
    int       name_buf_len,
    int      *cc_major,
    int      *cc_minor,
    uint64_t *vram_bytes
);

void *delta_cuda_create(int device_id);
void  delta_cuda_destroy(void *ctx);

/* Upload entire target database ONCE to persistent VRAM across all queries & iterations.
   subj_concat has SENTINEL (25) before and after each sequence; subj_offsets[i] is start
   of sequence i in subj_concat, subj_lens[i] is length of sequence i. */
int delta_cuda_upload_db(
    void           *ctx,
    const uint8_t  *subj_concat,
    uint64_t        concat_len,
    const uint32_t *subj_offsets,
    const uint32_t *subj_lens,
    uint32_t        num_seqs
);

/* Upload current query PSSM (q_len * 32 int8 bytes), per-position seed validity mask (q_len bytes),
   and W=3 neighborhood lookup table (250 u32 pv, 8001 u32 offsets, n_entries u32 entries). */
int delta_cuda_upload_pssm(
    void           *ctx,
    const int8_t   *pssm_32,
    const uint8_t  *q_valid,
    uint32_t        q_len,
    const uint32_t *pv_250,
    const uint32_t *offsets_8001,
    const uint32_t *entries,
    uint32_t        n_entries
);

/* Run exact stateless two-hit (or one-hit if window_size == 0) PSSM W=3 scan +
   position-specific ungapped X-drop across all target sequences in VRAM.
   Returns 0 on success; *out_count is total hits found (if > max_hits, caller grows & retries). */
int delta_cuda_scan_pssm(
    void      *ctx,
    int32_t    threshold,
    int32_t    window_size,
    int32_t    x_drop_ungap,
    int32_t    ungapped_cutoff,
    DeltaCudaRawHit *out_hits,
    uint32_t   max_hits,
    uint32_t  *out_count
);

/* Run exact position-specific affine-gap X-drop scoring for a batch of candidate seeds
   directly against the persistent VRAM target DB and currently uploaded PSSM. */
int delta_cuda_gapped_score_batch(
    void             *ctx,
    const DeltaCudaGapTask *tasks,
    uint32_t          num_tasks,
    int32_t           gap_open,
    int32_t           gap_extend,
    int32_t           x_drop_gap,
    int32_t          *out_scores
);

#ifdef __cplusplus
}
#endif

#endif
