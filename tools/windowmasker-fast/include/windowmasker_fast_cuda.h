#ifndef WINDOWMASKER_FAST_CUDA_H
#define WINDOWMASKER_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WM_CUDA_OK           0
#define WM_CUDA_ERR_NO_DEV   1
#define WM_CUDA_ERR_OVERFLOW 2
#define WM_CUDA_ERR_RUNTIME  3
#define WM_CUDA_ERR_UNSUPP   4

typedef struct WmCudaComp {
    uint32_t seq_id;
    uint32_t ext_start;
    uint32_t ext_end;
    uint32_t trig_start; /* UINT32_MAX if component has no trigger window */
    uint32_t trig_end;
} WmCudaComp;

int wm_cuda_probe(
    int *dev_count,
    char *name_buf,
    size_t name_cap,
    int *cc_major,
    int *cc_minor
);

const char *wm_cuda_flavor(void);

/*
 * Pass 1 (-mk_counts) on GPU for 1 <= unit_len <= 13 (4^L <= 67,108,864).
 * Computes exact canonical n-mer frequencies, 501-bin ecode histogram,
 * percentile thresholds (t_low, t_extend, t_threshold, t_high), and
 * sorted (code, clamped_count) entries >= store_low.
 */
int wm_cuda_mk_counts(
    const uint8_t *flat_ascii,
    size_t total_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t n_seqs,
    uint32_t unit_len,
    uint32_t user_t_low,   /* 0 = use computed t_low */
    uint32_t user_t_high,  /* 0 = use computed t_high */
    uint64_t *out_hist_501,
    uint64_t *out_ecodes,
    uint32_t *out_t_low,
    uint32_t *out_t_extend,
    uint32_t *out_t_thres,
    uint32_t *out_t_high,
    uint32_t *out_codes,
    uint32_t *out_counts,
    uint32_t out_cap,
    uint32_t *out_n_entries
);

/*
 * Pass 2 (-ustat) on GPU for 1 <= unit_len <= 13 and win_len <= 128.
 * Emits per-tile associative-monoid components sorted by (seq_id, ext_start)
 * ready for exact O(N_comp) boundary merge on host.
 */
int wm_cuda_mask_batch(
    const uint8_t *flat_ascii,
    size_t total_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t n_seqs,
    uint32_t unit_len,
    uint32_t win_len,
    uint32_t ext_sum,
    uint32_t thr_sum,
    const uint16_t *scores_table,
    size_t table_size,
    WmCudaComp *out_comps,
    uint32_t out_cap,
    uint32_t *out_n_comps
);

/*
 * Optional exact SDUST (-dust true) on GPU.
 * Emits unmerged base intervals (sid, from, to) for host linker=1 + WM union merge.
 */
int wm_cuda_dust_batch(
    const uint8_t *flat_ascii,
    size_t total_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t n_seqs,
    uint32_t window,
    uint32_t level,
    uint32_t *out_sid,
    uint32_t *out_from,
    uint32_t *out_to,
    uint32_t out_cap,
    uint32_t *out_hit_count
);

void wm_cuda_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif
