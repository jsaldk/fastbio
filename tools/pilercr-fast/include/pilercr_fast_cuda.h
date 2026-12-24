#ifndef PILERCR_FAST_CUDA_H
#define PILERCR_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PILERCR_CUDA_ABI_VERSION 1

#if defined(__GNUC__) || defined(__clang__)
#define PILERCR_CUDA_EXPORT __attribute__((visibility("default")))
#else
#define PILERCR_CUDA_EXPORT
#endif

PILERCR_CUDA_EXPORT int pilercr_cuda_abi_version(void);
PILERCR_CUDA_EXPORT int pilercr_cuda_device_count(void);
PILERCR_CUDA_EXPORT int pilercr_cuda_device_info(
    int device_id,
    char *name_buf,
    int name_cap,
    int *cc_major,
    int *cc_minor,
    uint64_t *vram_bytes);

PILERCR_CUDA_EXPORT void *pilercr_cuda_create(int device_id);
PILERCR_CUDA_EXPORT void pilercr_cuda_destroy(void *ctx);

/*
 * Scan packed 1-byte-per-base sequence buffer (0..3 = A,C,G,T; >=0x80 = N/sep)
 * padded at the end by >= d_max + 320 bytes of 0xFF.
 * Writes 0 or 1 to out_block_flags[0..n_blocks) for 256-bp blocks.
 * Produces bit-identical results to CPU scalar/AVX2/AVX-512 scanners.
 */
PILERCR_CUDA_EXPORT int pilercr_cuda_scan_blocks(
    void *ctx,
    const uint8_t *seq,
    uint64_t seq_len,
    uint64_t padded_len,
    uint64_t n_blocks,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches,
    uint8_t *out_block_flags);

#ifdef __cplusplus
}
#endif

#endif /* PILERCR_FAST_CUDA_H */
