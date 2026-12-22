#ifndef MASH_SIMD_H
#define MASH_SIMD_H

#include <stddef.h>
#include <stdint.h>

/* Runtime SIMD level: 0 = scalar, 1 = AVX2, 2 = AVX-512 */
int mash_simd_level(void);

/*
 * Fast DNA normalize + reverse complement of a sequence buffer.
 * Writes uppercased bytes into `fwd` (non-ACGT mapped to 0) and
 * complemented reversed bytes into `rev` (rev[i] = comp(fwd[len - 1 - i])).
 * Returns 1 if all bytes in `src` were valid ACGT (case-insensitive), 0 otherwise.
 */
int mash_dna_prep_fwd_rev(const uint8_t *src, size_t len, uint8_t *fwd, uint8_t *rev);

/*
 * Hash all canonical DNA k-mers in a clean ACGT run (`fwd` length `run_len`,
 * `rev` is the aligned reversed-complement slice corresponding to `fwd`,
 * i.e. rev[0..run_len] is reverse complement of fwd[0..run_len], so for
 * k-mer at offset `i`, forward is `fwd + i` and revcomp is `rev + (run_len - k - i)`).
 *
 * Writes hashes strictly less than `*threshold` into `out_hashes` (capacity `out_cap`).
 * Returns number of hashes written.
 * `use64`: 1 for 64-bit hashes (h1), 0 for 32-bit hashes (h1 & 0xFFFFFFFF).
 * Note: hashes equal to threshold are NOT emitted when `strict_lt` is 1.
 */
size_t mash_hash_dna_canon_run(
    const uint8_t *fwd,
    const uint8_t *rev,
    size_t run_len,
    uint32_t k,
    uint32_t seed,
    int use64,
    uint64_t threshold,
    uint64_t *out_hashes,
    size_t out_cap
);

/*
 * Hash all non-canonical k-mers in a clean valid run `buf` of length `run_len`.
 * Emits hashes <= threshold (or < threshold if threshold < UINT64_MAX) into `out_hashes`.
 */
size_t mash_hash_noncanon_run(
    const uint8_t *buf,
    size_t run_len,
    uint32_t k,
    uint32_t seed,
    int use64,
    uint64_t threshold,
    uint64_t *out_hashes,
    size_t out_cap
);

/*
 * Compute Mash Jaccard intersection counts for two sorted ascending uint64_t arrays.
 * Matches Mash v2.1's exact MinHash union-bounded intersection:
 * iterates through the smallest `max_size` elements of `a U b`, counting:
 *   *out_common = elements present in both `a` and `b` among the smallest `max_size` of union
 *   *out_denom  = number of union elements inspected (<= max_size)
 */
void mash_intersect_sorted_u64(
    const uint64_t *a, size_t len_a,
    const uint64_t *b, size_t len_b,
    size_t max_size,
    uint32_t *out_common,
    uint32_t *out_denom
);

/* Fast direct 4-way scalar ILP MurmurHash3_x64_128 */
size_t mash_hash_dna_canon_run_ilp4(
    const uint8_t *fwd, const uint8_t *rev, size_t run_len,
    uint32_t k, uint32_t seed, int use64, uint64_t threshold,
    uint64_t *out_hashes, size_t out_cap);

size_t mash_hash_noncanon_run_ilp4(
    const uint8_t *buf, size_t run_len,
    uint32_t k, uint32_t seed, int use64, uint64_t threshold,
    uint64_t *out_hashes, size_t out_cap);

/* Scalar fallbacks */
int mash_dna_prep_fwd_rev_scalar(const uint8_t *src, size_t len, uint8_t *fwd, uint8_t *rev);
size_t mash_hash_dna_canon_run_scalar(
    const uint8_t *fwd, const uint8_t *rev, size_t run_len,
    uint32_t k, uint32_t seed, int use64, uint64_t threshold,
    uint64_t *out_hashes, size_t out_cap);
size_t mash_hash_noncanon_run_scalar(
    const uint8_t *buf, size_t run_len,
    uint32_t k, uint32_t seed, int use64, uint64_t threshold,
    uint64_t *out_hashes, size_t out_cap);
void mash_intersect_sorted_u64_scalar(
    const uint64_t *a, size_t len_a, const uint64_t *b, size_t len_b,
    size_t max_size, uint32_t *out_common, uint32_t *out_denom);

#if defined(__x86_64__) || defined(_M_X64)
/* AVX2 implementations */
int mash_dna_prep_fwd_rev_avx2(const uint8_t *src, size_t len, uint8_t *fwd, uint8_t *rev);
size_t mash_hash_dna_canon_run_avx2(
    const uint8_t *fwd, const uint8_t *rev, size_t run_len,
    uint32_t k, uint32_t seed, int use64, uint64_t threshold,
    uint64_t *out_hashes, size_t out_cap);
size_t mash_hash_noncanon_run_avx2(
    const uint8_t *buf, size_t run_len,
    uint32_t k, uint32_t seed, int use64, uint64_t threshold,
    uint64_t *out_hashes, size_t out_cap);
void mash_intersect_sorted_u64_avx2(
    const uint64_t *a, size_t len_a, const uint64_t *b, size_t len_b,
    size_t max_size, uint32_t *out_common, uint32_t *out_denom);

/* AVX-512 implementations */
int mash_dna_prep_fwd_rev_avx512(const uint8_t *src, size_t len, uint8_t *fwd, uint8_t *rev);
size_t mash_hash_dna_canon_run_avx512(
    const uint8_t *fwd, const uint8_t *rev, size_t run_len,
    uint32_t k, uint32_t seed, int use64, uint64_t threshold,
    uint64_t *out_hashes, size_t out_cap);
size_t mash_hash_noncanon_run_avx512(
    const uint8_t *buf, size_t run_len,
    uint32_t k, uint32_t seed, int use64, uint64_t threshold,
    uint64_t *out_hashes, size_t out_cap);
void mash_intersect_sorted_u64_avx512(
    const uint64_t *a, size_t len_a, const uint64_t *b, size_t len_b,
    size_t max_size, uint32_t *out_common, uint32_t *out_denom);
#endif

#endif /* MASH_SIMD_H */
