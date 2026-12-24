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
