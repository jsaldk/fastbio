#include "simd_kernels.h"

void pilercr_scan_blocks_scalar(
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
        uint8_t found = 0u;
        const uint8_t *a = seq + base;
        for (uint32_t d = d_min; d <= d_max; ++d) {
            const uint8_t *b = a + d;
            uint64_t m0 = 0ULL, m1 = 0ULL, m2 = 0ULL, m3 = 0ULL, mt = 0ULL;
            for (uint32_t i = 0u; i < 64u; ++i) {
                uint8_t x = a[i];
                if (x < 4u && x == b[i]) m0 |= (1ULL << i);
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                uint8_t x = a[64u + i];
                if (x < 4u && x == b[64u + i]) m1 |= (1ULL << i);
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                uint8_t x = a[128u + i];
                if (x < 4u && x == b[128u + i]) m2 |= (1ULL << i);
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                uint8_t x = a[192u + i];
                if (x < 4u && x == b[192u + i]) m3 |= (1ULL << i);
            }
            for (uint32_t i = 0u; i < 16u; ++i) {
                uint8_t x = a[256u + i];
                if (x < 4u && x == b[256u + i]) mt |= (1ULL << i);
            }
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

size_t pilercr_find_lag_seeds_scalar(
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
    uint32_t run = 0u;
    const uint8_t *b = region + d;
    for (size_t p = 0u; p < limit; ++p) {
        uint8_t x = region[p];
        if (x < 4u && x == b[p]) {
            run += 1u;
            if (run >= seed_k) {
                size_t pos = p + 1u - (size_t)seed_k;
                if (pos < max_start && !pilercr_is_trivial_seed(region, (uint64_t)pos, seed_k)) {
                    out_pos[cnt++] = (uint32_t)pos;
                    if (cnt == out_cap) return cnt;
                }
            }
        } else {
            run = 0u;
        }
    }
    return cnt;
}
