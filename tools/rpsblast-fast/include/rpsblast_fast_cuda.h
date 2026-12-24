#ifndef RPSBLAST_FAST_CUDA_H
#define RPSBLAST_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RPS_CUDA_API_VERSION 3
#define RPS_CUDA_AA_SIZE     28
#define RPS_CUDA_LUT_SIZE    32768
#define RPS_CUDA_DIAG_RING   4096

typedef struct {
    uint32_t query_idx;
    uint32_t prof_id;
    int32_t  q_start;
    int32_t  q_end;
    int32_t  s_start;
    int32_t  s_end;
    int32_t  ungapped_score;
    int32_t  gapped_score;
} RpsCudaHit;

typedef struct RpsCudaDbHandle RpsCudaDbHandle;

int32_t rps_cuda_probe(int32_t *out_device_count, char *out_name, int32_t name_cap);

int32_t rps_cuda_db_upload(
    const int32_t *pssm,
    uint32_t total_cols,
    const uint32_t *prof_offsets,
    uint32_t num_profs,
    const uint32_t *col_to_prof,
    uint32_t num_chunks,
    const uint32_t *chunk_col_starts,
    const uint32_t *chunk_col_ends,
    const uint32_t *chunk_lut_offsets,
    const uint16_t *chunk_lut_hits_u16,
    uint32_t total_lut_hits,
    RpsCudaDbHandle **out_handle
);

void rps_cuda_db_free(RpsCudaDbHandle *handle);

/* Execute Kernel 1 (warp-cooperative two-hit seeding + ungapped PSSM X-drop) AND
 * Kernel 2 (parallel preliminary affine-gap PSSM X-drop filtering when run_gapped_filter != 0).
 * Streams only surviving hits back to host for exact traceback & formatting.
 */
int32_t rps_cuda_search_batch(
    RpsCudaDbHandle *handle,
    const uint8_t *qseqs,
    uint32_t total_qbytes,
    const uint32_t *q_offsets,
    const uint32_t *q_lens,
    const int32_t *q_ungap_cutoffs,
    const int32_t *q_gap_cutoffs,
    uint32_t num_queries,
    int32_t window_size,
    int32_t xdrop_ungap,
    int32_t run_gapped_filter,
    int32_t gap_open,
    int32_t gap_extend,
    int32_t xdrop_gap,
    RpsCudaHit *out_hits,
    uint32_t max_hits,
    uint32_t *out_total_found
);

#ifdef __cplusplus
}
#endif

#endif /* RPSBLAST_FAST_CUDA_H */
