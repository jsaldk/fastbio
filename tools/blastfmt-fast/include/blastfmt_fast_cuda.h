#ifndef BLASTFMT_FAST_CUDA_H
#define BLASTFMT_FAST_CUDA_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t from;
    uint32_t to;
} BfMaskInterval;

/*
 * Returns 0 on success, non-zero on error.
 * Queries the number of visible CUDA devices.
 */
int bf_cuda_device_count(int *out_count);

/*
 * Returns a human-readable device name and compute capability.
 */
int bf_cuda_device_info(int device_id, char *name_buf, size_t name_cap, int *cc_major, int *cc_minor);

/*
 * Scans a contiguous byte slice of a single sequence (already stripped of whitespace/newlines)
 * or raw FASTA body chunk for ASCII lowercase ('a'..'z') runs.
 * Writes inclusive [from, to] intervals (relative to seq_offset) into out_intervals (up to out_cap).
 * Sets *out_count to the total number of intervals found. If *out_count > out_cap, returns 2.
 * Returns 0 on success.
 */
int bf_cuda_scan_lower_runs(
    int device_id,
    const uint8_t *data,
    size_t len,
    BfMaskInterval *out_intervals,
    size_t out_cap,
    size_t *out_count,
    uint64_t *out_total_non_nl
);

/*
 * Scans a raw multi-sequence FASTA buffer (with '>' headers and '\r'/'\n' line breaks)
 * on the GPU: strips newlines in parallel per sequence chunk, detects ASCII lowercase
 * ('a'..'z') runs, compacts exact inclusive [from, to] intervals per sequence.
 * seq_body_starts[i]..seq_body_ends[i] are byte offsets into raw_data for sequence i.
 * Returns 0 on success.
 */
int bf_cuda_scan_fasta_batch(
    int device_id,
    const uint8_t *raw_data,
    size_t raw_len,
    const uint64_t *seq_body_starts,
    const uint64_t *seq_body_ends,
    size_t n_seqs,
    BfMaskInterval *out_intervals,
    size_t out_cap,
    uint64_t *out_seq_offsets,
    size_t *out_total_intervals
);

#ifdef __cplusplus
}
#endif

#endif /* BLASTFMT_FAST_CUDA_H */
