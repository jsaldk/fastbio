#ifndef DIAMOND_FAST_CUDA_H
#define DIAMOND_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DF_CUDA_ABI_VERSION 4

typedef struct {
    uint8_t  offsets[16];
    uint32_t weight;
    uint32_t span;
    uint64_t bloom_off;
    uint32_t bloom_mask;
    uint32_t bucket_mask;
    uint64_t bucket_off;
    uint64_t entry_off;
    uint32_t num_entries;
    uint32_t pad;
} DfCudaShapeDesc;

typedef struct {
    uint32_t qid;
    uint32_t tid;
    int32_t  diag;
    int32_t  d_lo;
    int32_t  d_hi;
    int32_t  score;
} DfCudaUngappedHit;

typedef struct {
    uint32_t qid;
    uint32_t tid;
    int32_t  center_diag;
    int32_t  band_half;
} DfCudaSwTask;

typedef struct {
    int32_t score;
    int32_t q_end;
    int32_t t_end;
    int32_t pad;
} DfCudaSwResult;

typedef struct {
    uint32_t qid;
    uint32_t tid;
    int32_t  center_diag;
    int32_t  band_half;
    int32_t  q_end_hint;
    int32_t  pad;
} DfCudaTbTask;

typedef struct {
    int32_t  raw_score;
    uint32_t qstart;
    uint32_t qend;
    uint32_t sstart;
    uint32_t send;
    uint32_t aln_len;
    uint32_t nident;
    uint32_t mismatch;
    uint32_t gapopen;
    uint32_t gaps;
    uint32_t positive;
    uint32_t valid;
} DfCudaAlnStats;

int         df_cuda_abi_version(void);
const char* df_cuda_last_error(void);
int         df_cuda_open(int device, char* name_buf, int name_cap, int* sm_out, size_t* total_mem_out);
void        df_cuda_close(void);
size_t      df_cuda_peak_bytes(void);

int df_cuda_upload_targets(
    const uint8_t*  t_seqs,
    size_t          t_seqs_len,
    const uint64_t* t_offsets,
    const uint32_t* t_lengths,
    uint32_t        num_targets);

int df_cuda_upload_queries(
    const uint8_t*         q_seqs,
    const uint8_t*         q_red,
    const int8_t*          q_bias,
    size_t                 q_seqs_len,
    const uint64_t*        q_offsets,
    const uint32_t*        q_lengths,
    uint32_t               num_queries,
    const DfCudaShapeDesc* shapes,
    uint32_t               num_shapes,
    const uint64_t*        bloom_words,
    size_t                 bloom_len,
    const uint32_t*        bucket_starts,
    size_t                 bstarts_len,
    const uint64_t*        entry_keys,
    const uint64_t*        entry_vals,
    size_t                 entries_len,
    const int8_t*          mat32);

/* Returns 0 on success, 1 on capacity overflow (sets *out_count = needed), -1 on CUDA error. */
int df_cuda_seed_ungapped(
    uint32_t           t_lo,
    uint32_t           t_hi,
    int32_t            xdrop_ungap,
    int32_t            ungapped_cutoff,
    DfCudaUngappedHit* out_hits,
    uint32_t           cap,
    uint32_t*          out_count);

int df_cuda_banded_sw(
    const DfCudaSwTask* tasks,
    uint32_t            num_tasks,
    int32_t             gap_open,
    int32_t             gap_extend,
    DfCudaSwResult*     out);

int df_cuda_banded_tb_stats(
    const DfCudaTbTask* tasks,
    uint32_t            num_tasks,
    int32_t             gap_open,
    int32_t             gap_extend,
    DfCudaAlnStats*     out);

#ifdef __cplusplus
}
#endif

#endif /* DIAMOND_FAST_CUDA_H */
