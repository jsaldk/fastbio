#ifndef STAR_FAST_CUDA_H
#define STAR_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STAR_CUDA_ABI_VERSION 1
#define STAR_CUDA_MAX_FAST_HITS 16

typedef struct {
    uint32_t g_pos;       /* 0-based position in concatenated forward genome */
    int32_t  score;       /* local ungapped alignment score */
    uint16_t q_start;     /* 0-based read start of local ungapped block */
    uint16_t q_end;       /* 0-based read end (exclusive) */
    uint16_t matches;     /* exact matching bases */
    uint16_t mismatches;  /* mismatching bases (excluding N) */
    uint8_t  strand;      /* 0 = forward, 1 = reverse complement */
    uint8_t  exact_full;  /* 1 if full-length exact match */
    uint16_t _pad;
} StarCudaFastHit;

typedef struct {
    uint32_t sa_lo;       /* SA range start */
    uint32_t sa_hi;       /* SA range end (exclusive) */
    uint16_t q_pos;       /* 0-based query start */
    uint16_t mmp_len;     /* maximal mappable prefix length */
    uint8_t  strand;      /* 0 = fwd, 1 = rc */
    uint8_t  _pad0;
    uint16_t _pad1;
} StarCudaSeed;

typedef struct {
    uint32_t q_off;       /* offset in packed batch read buffer */
    uint32_t g_off;       /* offset in concatenated genome */
    uint16_t q_len;       /* query segment length */
    uint16_t g_len;       /* reference segment length */
    int32_t  band;        /* half-band width for banded SW */
    int32_t  del_open;
    int32_t  del_base;
    int32_t  ins_open;
    int32_t  ins_base;
} StarCudaSwTask;

typedef struct {
    int32_t  best_score;
    uint16_t best_q_end;
    uint16_t best_g_end;
} StarCudaSwResult;

int32_t star_cuda_abi_version(void);
int32_t star_cuda_device_count(void);
int32_t star_cuda_device_info(
    int32_t device_id,
    char   *name_buf,
    int32_t name_buf_len,
    int32_t *cc_major,
    int32_t *cc_minor,
    uint64_t *vram_bytes
);

void *star_cuda_create(int32_t device_id);
void  star_cuda_destroy(void *ctx);

/* Upload forward encoded genome (0=A,1=C,2=G,3=T,4=N,5=sentinel), SA, and SAindex */
int32_t star_cuda_upload_index(
    void           *ctx,
    const uint8_t  *genome,
    uint64_t        genome_len,
    const uint32_t *sa,
    uint64_t        sa_len,
    const uint32_t *sa_index,
    uint64_t        sa_index_len,
    uint32_t        k_bases
);

/* Batch MMP seed + ungapped fast-path extension on GPU.
 * Each read i in [0, n_reads) has forward bases at reads_fwd[offsets[i]..offsets[i]+lens[i]]
 * and RC bases at reads_rc[offsets[i]..offsets[i]+lens[i]].
 * Writes up to max_seeds_per_read seeds per read into out_seeds[i * max_seeds_per_read + ...]
 * and seed count into out_seed_counts[i].
 * Also attempts full-read ungapped fast-path check for top exact/near-exact loci into out_fast_hits.
 */
int32_t star_cuda_seed_batch(
    void            *ctx,
    const uint8_t   *reads_fwd,
    const uint8_t   *reads_rc,
    uint64_t         total_bases,
    const uint32_t  *read_offsets,
    const uint16_t  *read_lens,
    uint32_t         n_reads,
    uint32_t         seed_split_min,
    uint32_t         seed_multimap_nmax,
    uint32_t         seed_search_start_lmax,
    uint32_t         max_seeds_per_read,
    StarCudaSeed    *out_seeds,
    uint16_t        *out_seed_counts
);

/* Batch banded affine-gap Smith-Waterman extension scoring on GPU */
int32_t star_cuda_banded_sw_batch(
    void                  *ctx,
    const uint8_t         *read_buf,
    uint64_t               read_buf_len,
    const StarCudaSwTask  *tasks,
    uint32_t               n_tasks,
    StarCudaSwResult      *out_results
);

#ifdef __cplusplus
}
#endif

#endif /* STAR_FAST_CUDA_H */
