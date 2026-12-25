#ifndef PILERCR_SIMD_KERNELS_H
#define PILERCR_SIMD_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#define PILERCR_SIMD_SCALAR 0
#define PILERCR_SIMD_AVX2   1
#define PILERCR_SIMD_AVX512 2

int pilercr_simd_level(void);
const char *pilercr_simd_name(void);

void pilercr_scan_blocks(
    const uint8_t *seq,
    uint64_t seq_len,
    uint64_t block_start_idx,
    uint64_t block_count,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches,
    uint8_t *out_block_flags);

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
    uint8_t *out_block_flags);

#if defined(__x86_64__) || defined(_M_X64)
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
    uint8_t *out_block_flags);

void pilercr_scan_blocks_avx512(
    const uint8_t *seq,
    uint64_t seq_len,
    uint64_t block_start_idx,
    uint64_t block_count,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches,
    uint8_t *out_block_flags);
#endif

size_t pilercr_find_lag_seeds(
    const uint8_t *region,
    size_t limit,
    uint32_t d,
    uint32_t seed_k,
    uint32_t *out_pos,
    size_t out_cap);

size_t pilercr_find_lag_seeds_scalar(
    const uint8_t *region,
    size_t limit,
    uint32_t d,
    uint32_t seed_k,
    uint32_t *out_pos,
    size_t out_cap);

#if defined(__x86_64__) || defined(_M_X64)
size_t pilercr_find_lag_seeds_avx2(
    const uint8_t *region,
    size_t limit,
    uint32_t d,
    uint32_t seed_k,
    uint32_t *out_pos,
    size_t out_cap);

size_t pilercr_find_lag_seeds_avx512(
    const uint8_t *region,
    size_t limit,
    uint32_t d,
    uint32_t seed_k,
    uint32_t *out_pos,
    size_t out_cap);
#endif

static inline int pilercr_is_trivial_seed(const uint8_t *seq, uint64_t pos, uint32_t seed_k) {
    uint8_t b0 = seq[pos];
    uint8_t b1 = seq[pos + 1u];
    int p1 = 1;
    int p2 = 1;
    for (uint32_t i = 1u; i < seed_k; ++i) {
        uint8_t bi = seq[pos + (uint64_t)i];
        if (bi != b0) p1 = 0;
        if (bi != ((i & 1u) ? b1 : b0)) p2 = 0;
    }
    return p1 | p2;
}

static inline uint64_t pilercr_run_mask64(uint64_t lo, uint64_t hi, uint32_t seed_k) {
    if (seed_k == 8u) {
        uint64_t r_lo = lo & ((lo >> 1) | (hi << 63));
        uint64_t r_hi = hi & (hi >> 1);
        r_lo = r_lo & ((r_lo >> 2) | (r_hi << 62));
        r_hi = r_hi & (r_hi >> 2);
        return r_lo & ((r_lo >> 4) | (r_hi << 60));
    }
    uint64_t r = lo;
    for (uint32_t s = 1u; s < seed_k; ++s) {
        r &= (lo >> s) | (hi << (64u - s));
    }
    return r;
}

static inline int pilercr_verify_seed_hit(
    const uint8_t *seq,
    uint64_t seq_len,
    uint64_t pos,
    uint32_t d,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches
) {
    /* Reject period-1 (AAAA...) and period-2 (ATATAT...) seeds. */
    if (pilercr_is_trivial_seed(seq, pos, seed_k)) {
        return 0;
    }
    if (verify_len <= seed_k || verify_min_matches <= seed_k) {
        return 1;
    }
    uint32_t rem = verify_len - seed_k;
    if (rem > 32u) rem = 32u;
    uint32_t need = verify_min_matches - seed_k;

    uint32_t lp0[33], lp1[33], lp2[33];
    uint32_t max_l = (pos < (uint64_t)rem) ? (uint32_t)pos : rem;
    lp0[0] = 0u;
    lp1[0] = 0u;
    lp2[0] = 0u;
    for (uint32_t i = 1u; i <= max_l; ++i) {
        uint64_t q = pos - (uint64_t)i;
        uint8_t a = seq[q];
        uint32_t v = (uint32_t)(a < 4u);
        lp0[i] = lp0[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d] == a));
        lp1[i] = lp1[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d - 1ULL] == a));
        lp2[i] = lp2[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d + 1ULL] == a));
    }

    uint32_t rp0[33], rp1[33], rp2[33];
    uint64_t rstart = pos + (uint64_t)seed_k;
    uint64_t avail_r = (rstart < seq_len) ? (seq_len - rstart) : 0ULL;
    uint32_t max_r = (avail_r < (uint64_t)rem) ? (uint32_t)avail_r : rem;
    rp0[0] = 0u;
    rp1[0] = 0u;
    rp2[0] = 0u;
    for (uint32_t i = 1u; i <= max_r; ++i) {
        uint64_t q = rstart + (uint64_t)(i - 1u);
        uint8_t a = seq[q];
        uint32_t v = (uint32_t)(a < 4u);
        rp0[i] = rp0[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d] == a));
        rp1[i] = rp1[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d - 1ULL] == a));
        rp2[i] = rp2[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d + 1ULL] == a));
    }

    for (uint32_t l = 0u; l <= max_l; ++l) {
        uint32_t r = rem - l;
        if (r > max_r) continue;
        /* Allow ungapped (dl=0,dr=0) or at most a single-sided 1-bp indel (dl=0 or dr=0). */
        uint32_t br_max = rp0[r];
        if (rp1[r] > br_max) br_max = rp1[r];
        if (rp2[r] > br_max) br_max = rp2[r];
        if (lp0[l] + br_max >= need) return 1;
        uint32_t bl_max = lp0[l];
        if (lp1[l] > bl_max) bl_max = lp1[l];
        if (lp2[l] > bl_max) bl_max = lp2[l];
        if (bl_max + rp0[r] >= need) return 1;
    }
    return 0;
}

static inline int pilercr_check_masks_256(
    const uint8_t *seq,
    uint64_t seq_len,
    uint64_t base,
    uint32_t d,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches,
    uint64_t m0,
    uint64_t m1,
    uint64_t m2,
    uint64_t m3,
    uint64_t m_tail
) {
    uint64_t r0 = pilercr_run_mask64(m0, m1, seed_k);
    uint64_t r1 = pilercr_run_mask64(m1, m2, seed_k);
    uint64_t r2 = pilercr_run_mask64(m2, m3, seed_k);
    uint64_t r3 = pilercr_run_mask64(m3, m_tail, seed_k);
    if ((r0 | r1 | r2 | r3) == 0ULL) {
        return 0;
    }
    uint64_t rs[4] = { r0, r1, r2, r3 };
    for (uint32_t w = 0u; w < 4u; ++w) {
        uint64_t r = rs[w];
        while (r != 0ULL) {
            uint32_t bit = (uint32_t)__builtin_ctzll(r);
            r &= (r - 1ULL);
            uint64_t pos = base + (uint64_t)w * 64ULL + (uint64_t)bit;
            if (pos < seq_len &&
                pilercr_verify_seed_hit(seq, seq_len, pos, d, seed_k, verify_len, verify_min_matches)) {
                return 1;
            }
        }
    }
    return 0;
}

#endif /* PILERCR_SIMD_KERNELS_H */
