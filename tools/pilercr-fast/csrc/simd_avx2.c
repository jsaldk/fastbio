#include "simd_kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

static inline uint32_t cmp32_valid_eq(__m256i va, const uint8_t *bp) {
    __m256i vb = _mm256_loadu_si256((const __m256i *)bp);
    __m256i eq = _mm256_cmpeq_epi8(va, vb);
    __m256i valid_eq = _mm256_andnot_si256(va, eq);
    return (uint32_t)_mm256_movemask_epi8(valid_eq);
}

static inline uint32_t cmp16_valid_eq(__m128i va, const uint8_t *bp) {
    __m128i vb = _mm_loadu_si128((const __m128i *)bp);
    __m128i eq = _mm_cmpeq_epi8(va, vb);
    __m128i valid_eq = _mm_andnot_si128(va, eq);
    return (uint32_t)_mm_movemask_epi8(valid_eq);
}

void pilercr_scan_blocks_avx2(
    const uint8_t *seq,
    uint64_t seq_len,
    uint64_t block_start_idx,
    uint64_t block_count,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches,
    uint8_t *out_block_flags
) {
    for (uint64_t bi = 0ULL; bi < block_count; ++bi) {
        uint64_t base = (block_start_idx + bi) * 256ULL;
        const uint8_t *a = seq + base;
        __m256i va0 = _mm256_loadu_si256((const __m256i *)(a + 0));
        __m256i va1 = _mm256_loadu_si256((const __m256i *)(a + 32));
        __m256i va2 = _mm256_loadu_si256((const __m256i *)(a + 64));
        __m256i va3 = _mm256_loadu_si256((const __m256i *)(a + 96));
        __m256i va4 = _mm256_loadu_si256((const __m256i *)(a + 128));
        __m256i va5 = _mm256_loadu_si256((const __m256i *)(a + 160));
        __m256i va6 = _mm256_loadu_si256((const __m256i *)(a + 192));
        __m256i va7 = _mm256_loadu_si256((const __m256i *)(a + 224));
        __m128i vat = _mm_loadu_si128((const __m128i *)(a + 256));

        uint8_t found = 0u;
        for (uint32_t d = d_min; d <= d_max; ++d) {
            const uint8_t *b = a + d;
            uint64_t m0 = (uint64_t)cmp32_valid_eq(va0, b + 0) |
                          ((uint64_t)cmp32_valid_eq(va1, b + 32) << 32);
            uint64_t m1 = (uint64_t)cmp32_valid_eq(va2, b + 64) |
                          ((uint64_t)cmp32_valid_eq(va3, b + 96) << 32);
            uint64_t m2 = (uint64_t)cmp32_valid_eq(va4, b + 128) |
                          ((uint64_t)cmp32_valid_eq(va5, b + 160) << 32);
            uint64_t m3 = (uint64_t)cmp32_valid_eq(va6, b + 192) |
                          ((uint64_t)cmp32_valid_eq(va7, b + 224) << 32);
            uint64_t mt = (uint64_t)cmp16_valid_eq(vat, b + 256);

            if (pilercr_check_masks_256(
                    seq, seq_len, base, d, seed_k, verify_len, verify_min_matches,
                    m0, m1, m2, m3, mt)) {
                found = 1u;
                break;
            }
        }
        out_block_flags[bi] = found;
    }
}

size_t pilercr_find_lag_seeds_avx2(
    const uint8_t *region,
    size_t limit,
    uint32_t d,
    uint32_t seed_k,
    uint32_t *out_pos,
    size_t out_cap
) {
    if (limit < (size_t)seed_k || out_cap == 0u) return 0u;
    size_t max_start = limit - (size_t)seed_k + 1u;
    size_t cnt = 0u;
    const uint8_t *b = region + d;

    size_t p = 0u;
    while (p + 80u <= limit) {
        __m256i va0 = _mm256_loadu_si256((const __m256i *)(region + p));
        __m256i va1 = _mm256_loadu_si256((const __m256i *)(region + p + 32u));
        __m128i vat = _mm_loadu_si128((const __m128i *)(region + p + 64u));
        uint64_t m0 = (uint64_t)cmp32_valid_eq(va0, b + p) |
                      ((uint64_t)cmp32_valid_eq(va1, b + p + 32u) << 32);
        uint64_t mt = (uint64_t)cmp16_valid_eq(vat, b + p + 64u);
        uint64_t r = pilercr_run_mask64(m0, mt, seed_k);
        while (r != 0ULL) {
            uint32_t bit = (uint32_t)__builtin_ctzll(r);
            r &= (r - 1ULL);
            size_t pos = p + (size_t)bit;
            if (pos < max_start && !pilercr_is_trivial_seed(region, (uint64_t)pos, seed_k)) {
                out_pos[cnt++] = (uint32_t)pos;
                if (cnt == out_cap) return cnt;
            }
        }
        p += 64u;
    }

    /* Exact scalar tail for remaining starting positions p .. max_start-1 */
    for (; p < max_start; ++p) {
        int ok = 1;
        for (uint32_t k = 0u; k < seed_k; ++k) {
            uint8_t x = region[p + (size_t)k];
            if (x >= 4u || x != b[p + (size_t)k]) {
                ok = 0;
                break;
            }
        }
        if (ok && !pilercr_is_trivial_seed(region, (uint64_t)p, seed_k)) {
            out_pos[cnt++] = (uint32_t)p;
            if (cnt == out_cap) return cnt;
        }
    }
    return cnt;
}
#endif
