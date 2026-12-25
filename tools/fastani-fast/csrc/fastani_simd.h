#ifndef FASTANI_SIMD_H
#define FASTANI_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 0 = scalar, 1 = AVX2, 2 = AVX-512 (F+BW+VL+DQ) */
uint32_t fastani_simd_level(void);

/*
 * Uppercase ACGT bases into fwd_upper[0..len], write reverse-complement into
 * rc_upper[0..len], and mark non-ACGT bases as 1 in is_bad[0..len] (0 otherwise).
 * Returns total count of non-ACGT bases.
 */
size_t fastani_prep_seq(
    const uint8_t *src,
    size_t len,
    uint8_t *fwd_upper,
    uint8_t *rc_upper,
    uint8_t *is_bad);

/*
 * Compute min(MurmurHash3_x64_128(fwd[i..i+k], 42).h1_u32,
 *             MurmurHash3_x64_128(rc[len-k-i..len-i], 42).h1_u32)
 * for all i in [0, len - k] on a pure ACGT uppercase slice (len >= k, 1 <= k <= 16).
 */
void fastani_hash_kmers(
    const uint8_t *fwd_upper,
    const uint8_t *rc_upper,
    size_t len,
    uint32_t k,
    uint32_t *out_hashes);

/*
 * Monotonic deque winnowing over n_hashes with window size w (rightmost tie-break).
 * Emits deduplicated minimizers into out_hash and out_pos (with base_pos added).
 * Returns number of minimizers emitted.
 */
size_t fastani_winnow_u32(
    const uint32_t *hashes,
    size_t n_hashes,
    uint32_t w,
    uint32_t base_pos,
    uint32_t *out_hash,
    uint32_t *out_pos);

/*
 * Monotonic deque winnowing emitting only minimizer hashes (no position output).
 */
size_t fastani_winnow_hashes_only_u32(
    const uint32_t *hashes,
    size_t n_hashes,
    uint32_t w,
    uint32_t *out_hash);

/* Internal per-ISA implementations */
size_t fastani_prep_seq_scalar(
    const uint8_t *src, size_t len,
    uint8_t *fwd_upper, uint8_t *rc_upper, uint8_t *is_bad);
void fastani_hash_kmers_scalar(
    const uint8_t *fwd_upper, const uint8_t *rc_upper,
    size_t len, uint32_t k, uint32_t *out_hashes);

#if defined(__x86_64__)
size_t fastani_prep_seq_avx2(
    const uint8_t *src, size_t len,
    uint8_t *fwd_upper, uint8_t *rc_upper, uint8_t *is_bad);
void fastani_hash_kmers_avx2(
    const uint8_t *fwd_upper, const uint8_t *rc_upper,
    size_t len, uint32_t k, uint32_t *out_hashes);

size_t fastani_prep_seq_avx512(
    const uint8_t *src, size_t len,
    uint8_t *fwd_upper, uint8_t *rc_upper, uint8_t *is_bad);
void fastani_hash_kmers_avx512(
    const uint8_t *fwd_upper, const uint8_t *rc_upper,
    size_t len, uint32_t k, uint32_t *out_hashes);
#endif

#ifdef __cplusplus
}
#endif

#endif /* FASTANI_SIMD_H */
