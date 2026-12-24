#ifndef BOWTIE1_FAST_CUDA_H
#define BOWTIE1_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BWT1_CUDA_OK           0
#define BWT1_CUDA_ERR_INIT     1
#define BWT1_CUDA_ERR_ALLOC    2
#define BWT1_CUDA_ERR_LAUNCH   3
#define BWT1_CUDA_ERR_ARG      4

/* Exact mirror of Rust #[repr(C, align(64))] FmBlock */
typedef struct __attribute__((aligned(64))) {
    uint32_t occ[4];
    uint64_t b0[2];
    uint64_t b1[2];
    uint64_t valid[2];
} Bwt1CudaFmBlock;

typedef struct {
    uint32_t joined_off;
    uint32_t ref_idx;
    uint32_t ref_off;
} Bwt1CudaRStart;

typedef struct {
    uint32_t ref_idx;
    uint32_t ref_off;
    uint32_t joined_off;
    uint8_t  is_rc;
    uint8_t  seed_mms;
    uint8_t  total_mms;
    uint8_t  _pad;
    uint16_t qual_sum;
    uint16_t _pad2;
} Bwt1CudaHit;

typedef struct {
    Bwt1CudaHit h1;
    Bwt1CudaHit h2;
} Bwt1CudaPairHit;

typedef struct {
    uint32_t mode_v;        /* 1 = -v mode, 0 = -n Maq seed mode */
    uint32_t max_mm;        /* 0..3 */
    uint32_t seed_len;      /* for -n mode */
    uint32_t maq_err;       /* for -n mode */
    uint32_t nofw;
    uint32_t norc;
    uint32_t report_k;
    uint32_t report_all;
    uint32_t has_m_cap;     /* 1 if -m or -M set */
    uint32_t best;
    uint32_t strata;
    uint32_t maxbts;
    uint32_t minins;
    uint32_t maxins;
    uint32_t orient;        /* 0 = FR, 1 = RF, 2 = FF */
    uint32_t hit_stride;    /* max hits stored per read/pair in output buffer */
} Bwt1CudaAlignCfg;

int         bwt1_cuda_probe(int *out_count, char *name_buf, size_t name_cap, int *cc_major, int *cc_minor);
const char *bwt1_cuda_flavor(void);

int bwt1_cuda_upload_index(
    uint32_t len,
    uint32_t bwt_len,
    /* Forward FM half */
    uint32_t fwd_off_rate,
    const uint32_t *fwd_fchr,
    const Bwt1CudaFmBlock *fwd_blocks, size_t fwd_nblocks,
    const uint32_t *fwd_sa, size_t fwd_nsa,
    uint32_t fwd_fast_k, const uint32_t *fwd_fast_lo, const uint32_t *fwd_fast_hi,
    /* Reverse FM half */
    uint32_t rev_off_rate,
    const uint32_t *rev_fchr,
    const Bwt1CudaFmBlock *rev_blocks, size_t rev_nblocks,
    const uint32_t *rev_sa, size_t rev_nsa,
    uint32_t rev_fast_k, const uint32_t *rev_fast_lo, const uint32_t *rev_fast_hi,
    /* Reference & fragments */
    const uint8_t *ref_packed, size_t ref_packed_bytes,
    const Bwt1CudaRStart *rstarts, const uint32_t *frag_lens, uint32_t n_frag,
    const uint32_t *plen, uint32_t n_pat);

int bwt1_cuda_align_se_batch(
    const uint8_t *seqs, size_t seqs_bytes,
    const uint8_t *quals,
    const uint32_t *offsets,
    const uint32_t *lengths,
    uint32_t n_reads,
    const Bwt1CudaAlignCfg *cfg,
    Bwt1CudaHit *out_hits,
    int32_t *out_counts);

int bwt1_cuda_align_pe_batch(
    const uint8_t *seqs1, size_t seqs1_bytes,
    const uint8_t *quals1,
    const uint32_t *offsets1,
    const uint32_t *lengths1,
    const uint8_t *seqs2, size_t seqs2_bytes,
    const uint8_t *quals2,
    const uint32_t *offsets2,
    const uint32_t *lengths2,
    uint32_t n_pairs,
    const Bwt1CudaAlignCfg *cfg,
    Bwt1CudaPairHit *out_pairs,
    int32_t *out_counts);

void bwt1_cuda_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif /* BOWTIE1_FAST_CUDA_H */
