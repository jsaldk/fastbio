#ifndef MINCED_FAST_CUDA_H
#define MINCED_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
#define MINCED_CUDA_OK          0
#define MINCED_CUDA_ERR_INIT    1
#define MINCED_CUDA_ERR_OVERFLOW 2
#define MINCED_CUDA_ERR_PARAM   3
#define MINCED_CUDA_ERR_LAUNCH  4
#define MINCED_CUDA_ERR_OOM     5

/* Query CUDA availability and active device info. Returns MINCED_CUDA_OK on success. */
int minced_cuda_probe(
    int *device_count,
    char *name_buf,
    size_t name_cap,
    int *cc_major,
    int *cc_minor
);

/* Return flavor string: "cuda13" or "cuda12". */
const char *minced_cuda_flavor(void);

/*
 * Scan a flattened batch of uppercase/mixed-case DNA contigs on GPU for exact k-mer
 * repeat-pair seed positions `i` (i % step == 0) that have >= 1 exact k-mer match
 * at `j` in [i + d_min, min(i + d_max, contig_len - k)].
 *
 * Output hits (out_contig_ids[h], out_positions[h]) are unordered; caller sorts by
 * (contig_id, pos) for 100% deterministic CPU/GPU parity.
 *
 * Returns MINCED_CUDA_OK on success, or MINCED_CUDA_ERR_OVERFLOW if total hits
 * exceeded max_hits (in which case *out_hit_count holds the required capacity).
 */
int minced_cuda_scan_batch(
    const uint8_t *flat_seq,
    size_t total_len,
    const uint64_t *contig_offsets,
    const uint32_t *contig_lens,
    uint32_t num_contigs,
    uint32_t k,
    uint32_t step,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t *out_contig_ids,
    uint32_t *out_positions,
    uint32_t max_hits,
    uint32_t *out_hit_count
);

/* Release cached device buffers. */
void minced_cuda_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif /* MINCED_FAST_CUDA_H */
