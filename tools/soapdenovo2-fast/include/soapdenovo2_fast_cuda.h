#ifndef SOAPDENOVO2_FAST_CUDA_H
#define SOAPDENOVO2_FAST_CUDA_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t edge;
    uint32_t count;
    uint32_t _pad;
} Sd2EdgeCount;

/* Returns 0 on success, non-zero on error. */
int sd2_cuda_device_count(int *out_count);

/* Returns device name and compute capability. */
int sd2_cuda_device_info(int device_id, char *name_buf, size_t name_cap, int *cc_major, int *cc_minor);

/*
 * Extracts all valid canonical (k+1)-mers (for odd k in 13..=31) from a packed
 * batch of ASCII DNA reads, sorts them on the GPU with exact radix sort, and
 * run-length encodes them into sorted (canonical_edge, count) pairs with
 * count >= min_count.
 *
 * read_bytes: concatenated ASCII DNA sequences (no newlines)
 * read_offsets: length n_reads + 1 prefix offsets into read_bytes
 * out_edges: caller-allocated output buffer of capacity out_cap
 * out_len: receives total number of unique edges written
 *
 * Returns 0 on success, 2 if out_cap is too small (with *out_len set to required),
 * or negative on CUDA/invalid-argument error.
 */
int sd2_cuda_extract_and_count_k31(
    int device_id,
    const uint8_t *read_bytes,
    size_t total_bytes,
    const uint64_t *read_offsets,
    size_t n_reads,
    int k,
    uint32_t min_count,
    Sd2EdgeCount *out_edges,
    size_t out_cap,
    size_t *out_len
);

#ifdef __cplusplus
}
#endif

#endif /* SOAPDENOVO2_FAST_CUDA_H */
