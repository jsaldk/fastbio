#ifndef GMAP_SIMD_H
#define GMAP_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GMAP_SIMD_AUTO = 0,
    GMAP_SIMD_SCALAR = 1,
    GMAP_SIMD_AVX2 = 2,
    GMAP_SIMD_AVX512 = 3,
} gmap_simd_tier_t;

int gmap_simd_init(int requested_tier);
int gmap_simd_active_tier(void);
const char *gmap_simd_tier_name(int tier);

/* Exact mismatch count between canonical uppercase query and ref slices.
 * A position mismatches if q[i] != r[i] || q[i] == 'N' || r[i] == 'N'. */
uint32_t gmap_count_mismatches(const uint8_t *q, const uint8_t *r, size_t len);

/* Same as above, early-exiting when mismatches > max_mm (returns >= max_mm + 1). */
uint32_t gmap_count_mismatches_capped(
    const uint8_t *q, const uint8_t *r, size_t len, uint32_t max_mm);

/* Compute prefix match-score cumulative array:
 * pref[i] = number of matches in q[0..i] vs left_ref[0..i] (pref[0] = 0).
 * pref must have length len + 1. */
void gmap_prefix_matches(
    const uint8_t *q, const uint8_t *left_ref, size_t len, uint32_t *pref);

/* Compute suffix match-score array:
 * suff[i] = number of matches in q[i..len] vs right_ref[i..len] (suff[len] = 0).
 * suff must have length len + 1. */
void gmap_suffix_matches(
    const uint8_t *q, const uint8_t *right_ref, size_t len, uint32_t *suff);

/* Batch score candidate genomic offsets for one query against a flat ASCII genome.
 * out_mm[i] = gmap_count_mismatches_capped(q, genome + offsets[i], q_len, max_mm). */
void gmap_batch_match_score(
    const uint8_t *q,
    size_t q_len,
    const uint8_t *genome,
    size_t genome_len,
    const uint32_t *offsets,
    size_t n_offsets,
    uint32_t max_mm,
    uint32_t *out_mm);

/* Tier-specific symbols. */
uint32_t gmap_count_mismatches_scalar(const uint8_t *q, const uint8_t *r, size_t len);
uint32_t gmap_count_mismatches_capped_scalar(const uint8_t *q, const uint8_t *r, size_t len, uint32_t max_mm);
void gmap_prefix_matches_scalar(const uint8_t *q, const uint8_t *left_ref, size_t len, uint32_t *pref);
void gmap_suffix_matches_scalar(const uint8_t *q, const uint8_t *right_ref, size_t len, uint32_t *suff);

#if defined(__x86_64__) || defined(_M_X64)
uint32_t gmap_count_mismatches_avx2(const uint8_t *q, const uint8_t *r, size_t len);
uint32_t gmap_count_mismatches_capped_avx2(const uint8_t *q, const uint8_t *r, size_t len, uint32_t max_mm);
void gmap_prefix_matches_avx2(const uint8_t *q, const uint8_t *left_ref, size_t len, uint32_t *pref);
void gmap_suffix_matches_avx2(const uint8_t *q, const uint8_t *right_ref, size_t len, uint32_t *suff);

uint32_t gmap_count_mismatches_avx512(const uint8_t *q, const uint8_t *r, size_t len);
uint32_t gmap_count_mismatches_capped_avx512(const uint8_t *q, const uint8_t *r, size_t len, uint32_t max_mm);
void gmap_prefix_matches_avx512(const uint8_t *q, const uint8_t *left_ref, size_t len, uint32_t *pref);
void gmap_suffix_matches_avx512(const uint8_t *q, const uint8_t *right_ref, size_t len, uint32_t *suff);
#endif

#ifdef __cplusplus
}
#endif

#endif
