#include "simd_kernels.h"

#include <stdlib.h>
#include <string.h>

static int detect_hw_simd(void) {
#if defined(__x86_64__) || defined(_M_X64)
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        return PILERCR_SIMD_AVX512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return PILERCR_SIMD_AVX2;
    }
#endif
    return PILERCR_SIMD_SCALAR;
}

int pilercr_simd_level(void) {
    int hw = detect_hw_simd();
    const char *env = getenv("PILERCR_FAST_SIMD");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) {
            return PILERCR_SIMD_SCALAR;
        }
        if (strcmp(env, "avx2") == 0) {
            return (hw >= PILERCR_SIMD_AVX2) ? PILERCR_SIMD_AVX2 : hw;
        }
        if (strcmp(env, "avx512") == 0) {
            return (hw >= PILERCR_SIMD_AVX512) ? PILERCR_SIMD_AVX512 : hw;
        }
    }
    return hw;
}

const char *pilercr_simd_name(void) {
    int lvl = pilercr_simd_level();
    if (lvl == PILERCR_SIMD_AVX512) return "avx512";
    if (lvl == PILERCR_SIMD_AVX2) return "avx2";
    return "scalar";
}

/*
 * Exact lossless rolling k-mer seed scanner for seed_k in [6, 8].
 * Scans positions q in [slice_start, scan_end) once, maintaining the exact
 * 2*seed_k-bit k-mer code and a direct-mapped last-position + ring prev chain
 * for lags d in [d_min, d_max]. Produces the exact same block_flags[] as the
 * brute-force lag scanner while avoiding 100+ redundant lag passes per block.
 */
static void pilercr_scan_blocks_kmer(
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
    if (block_count == 0ULL) return;
    memset(out_block_flags, 0, (size_t)block_count);

    const uint32_t tbl_size = 1u << (2u * seed_k);
    const uint32_t kmer_mask = tbl_size - 1u;
    uint32_t ring_size = 256u;
    while (ring_size <= d_max + 2u) ring_size <<= 1u;
    const uint32_t ring_mask = ring_size - 1u;

    /* Use stack-free calloc once per worker slice (<= 256 KiB for seed_k=8). */
    uint32_t *head = (uint32_t *)calloc((size_t)tbl_size, sizeof(uint32_t));
    uint32_t *prev = (uint32_t *)calloc((size_t)ring_size, sizeof(uint32_t));
    if (head == NULL || prev == NULL) {
        free(head);
        free(prev);
        pilercr_scan_blocks_scalar(
            seq, seq_len, block_start_idx, block_count,
            d_min, d_max, seed_k, verify_len, verify_min_matches, out_block_flags);
        return;
    }

    const uint64_t slice_start = block_start_idx * 256ULL;
    const uint64_t slice_end = (block_start_idx + block_count) * 256ULL;
    uint64_t scan_end = slice_end + (uint64_t)d_max + (uint64_t)seed_k;
    if (scan_end > seq_len) scan_end = seq_len;

    if (scan_end <= slice_start + (uint64_t)seed_k) {
        free(head);
        free(prev);
        return;
    }

    /* Store positions relative to slice_start as (rel + 1) so 0 means empty. */
    uint32_t code = 0u;
    uint32_t valid_run = 0u;
    const uint64_t km1 = (uint64_t)(seed_k - 1u);
    const uint64_t slice_len = slice_end - slice_start;
    const uint64_t max_rel_pos = (seq_len > slice_start) ? (seq_len - slice_start) : 0ULL;

    for (uint64_t q = slice_start; q < scan_end; ++q) {
        uint8_t b = seq[q];
        if (b < 4u) {
            code = ((code << 2) | (uint32_t)b) & kmer_mask;
            valid_run += 1u;
            if (valid_run >= seed_k) {
                uint64_t pos2_rel = (q - km1) - slice_start;
                uint32_t tag = (uint32_t)(pos2_rel + 1ULL);
                uint32_t h = code;
                uint32_t p_tag = head[h];

                /* Only need to probe once pos2_rel >= d_min. */
                if (pos2_rel >= (uint64_t)d_min) {
                    while (p_tag != 0u) {
                        uint64_t pos1_rel = (uint64_t)(p_tag - 1u);
                        uint64_t d = pos2_rel - pos1_rel;
                        if (d > (uint64_t)d_max) {
                            break;
                        }
                        if (d >= (uint64_t)d_min && pos1_rel < slice_len && pos1_rel < max_rel_pos) {
                            uint64_t bi = pos1_rel >> 8;
                            if (out_block_flags[bi] == 0u) {
                                uint64_t pos1 = slice_start + pos1_rel;
                                if (pilercr_verify_seed_hit(
                                        seq, seq_len, pos1, (uint32_t)d,
                                        seed_k, verify_len, verify_min_matches)) {
                                    out_block_flags[bi] = 1u;
                                }
                            }
                        }
                        p_tag = prev[pos1_rel & ring_mask];
                    }
                }

                prev[pos2_rel & ring_mask] = head[h];
                head[h] = tag;
            }
        } else {
            valid_run = 0u;
        }
    }

    free(head);
    free(prev);
}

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
    uint8_t *out_block_flags
) {
    const char *env = getenv("PILERCR_FAST_SIMD");
    int forced = (env != NULL && env[0] != '\0');
    /* Default fast path: exact lossless rolling k-mer scanner for seed_k in [6, 8]. */
    if (!forced && seed_k >= 6u && seed_k <= 8u && d_max <= 1024u &&
        block_count * 256ULL + (uint64_t)d_max + (uint64_t)seed_k < 0xFFFFFF00ULL) {
        pilercr_scan_blocks_kmer(
            seq, seq_len, block_start_idx, block_count,
            d_min, d_max, seed_k, verify_len, verify_min_matches, out_block_flags);
        return;
    }

    int lvl = pilercr_simd_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (lvl == PILERCR_SIMD_AVX512) {
        pilercr_scan_blocks_avx512(
            seq, seq_len, block_start_idx, block_count,
            d_min, d_max, seed_k, verify_len, verify_min_matches, out_block_flags);
        return;
    }
    if (lvl == PILERCR_SIMD_AVX2) {
        pilercr_scan_blocks_avx2(
            seq, seq_len, block_start_idx, block_count,
            d_min, d_max, seed_k, verify_len, verify_min_matches, out_block_flags);
        return;
    }
#else
    (void)lvl;
#endif
    pilercr_scan_blocks_scalar(
        seq, seq_len, block_start_idx, block_count,
        d_min, d_max, seed_k, verify_len, verify_min_matches, out_block_flags);
}

size_t pilercr_find_lag_seeds(
    const uint8_t *region,
    size_t limit,
    uint32_t d,
    uint32_t seed_k,
    uint32_t *out_pos,
    size_t out_cap
) {
    int lvl = pilercr_simd_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (lvl == PILERCR_SIMD_AVX512) {
        return pilercr_find_lag_seeds_avx512(region, limit, d, seed_k, out_pos, out_cap);
    }
    if (lvl == PILERCR_SIMD_AVX2) {
        return pilercr_find_lag_seeds_avx2(region, limit, d, seed_k, out_pos, out_cap);
    }
#else
    (void)lvl;
#endif
    return pilercr_find_lag_seeds_scalar(region, limit, d, seed_k, out_pos, out_cap);
}
