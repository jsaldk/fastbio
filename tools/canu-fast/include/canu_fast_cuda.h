#ifndef CANU_FAST_CUDA_H
#define CANU_FAST_CUDA_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CfCandPair {
    uint32_t a;
    uint32_t b;
    uint32_t shared;
    uint32_t strand_flag; /* 0 = unknown, computed in seed chain */
} CfCandPair;

typedef struct CfChainResult {
    int32_t best_diag;
    uint32_t best_count;
    uint32_t a_bgn;
    uint32_t a_end;
    uint32_t b_bgn;
    uint32_t b_end;
} CfChainResult;

/* Returns 1 if a CUDA device is usable, 0 otherwise. */
int cf_cuda_probe(void);

/* Returns CUDA device name into buf (nul-terminated). */
int cf_cuda_device_name(char *buf, size_t cap);

/* Returns GPU memory usage in MiB after the last call (or current). */
int cf_cuda_mem_info(size_t *used_mib, size_t *total_mib);

/*
 * All-vs-all bottom-S sorted uint64 MinHash sketch overlap discovery.
 * sketches: num_reads * sketch_len uint64_t values (each row sorted ascending,
 *           padded with UINT64_MAX if shorter).
 * lens:     num_reads actual sketch lengths (<= sketch_len).
 * min_shared: emit pair (a, b) with a < b if shared hashes >= min_shared.
 * out_pairs: caller-allocated array of capacity max_pairs.
 * out_count: total pairs written (clamped to max_pairs; *out_overflow = 1 if truncated).
 * Returns 0 on success, non-zero on CUDA error.
 */
int cf_cuda_minhash_all_pairs(
    const uint64_t *sketches,
    const uint32_t *lens,
    uint32_t num_reads,
    uint32_t sketch_len,
    uint32_t min_shared,
    CfCandPair *out_pairs,
    uint32_t max_pairs,
    uint32_t *out_count,
    int32_t *out_overflow);

/*
 * Batched pairwise diagonal clustering / banded seed-chaining score on GPU.
 * Each pair i has seeds in [seed_offsets[i], seed_offsets[i+1]).
 * seed_a, seed_b: read positions of matching minimizers.
 * bin_shift: diagonal bin shift (e.g. 6 => 64 bp bins).
 * Returns 0 on success, non-zero on CUDA error.
 */
int cf_cuda_batch_diag_chain(
    const uint32_t *seed_a,
    const uint32_t *seed_b,
    const uint32_t *seed_offsets,
    uint32_t num_pairs,
    uint32_t bin_shift,
    CfChainResult *out_results);

#ifdef __cplusplus
}
#endif

#endif /* CANU_FAST_CUDA_H */
