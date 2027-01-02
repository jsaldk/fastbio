#include "mash_simd.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

static atomic_int g_simd_level = -1;

int mash_simd_level(void) {
    int lvl = atomic_load_explicit(&g_simd_level, memory_order_relaxed);
    if (lvl >= 0) return lvl;

    int hw = 0;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512dq")) {
        hw = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        hw = 1;
    }
#endif
    lvl = hw;
    const char *env = getenv("MASH_SIMD");
    if (env && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0 || strcmp(env, "0") == 0) {
            lvl = 0;
        } else if ((strcmp(env, "avx2") == 0 || strcmp(env, "1") == 0) && hw >= 1) {
            lvl = 1;
        } else if ((strcmp(env, "avx512") == 0 || strcmp(env, "2") == 0) && hw >= 2) {
            lvl = 2;
        }
    }
    atomic_store_explicit(&g_simd_level, lvl, memory_order_relaxed);
    return lvl;
}

int mash_dna_prep_fwd_rev(const uint8_t *src, size_t len, uint8_t *fwd, uint8_t *rev) {
    int lvl = mash_simd_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (lvl >= 2) return mash_dna_prep_fwd_rev_avx512(src, len, fwd, rev);
    if (lvl >= 1) return mash_dna_prep_fwd_rev_avx2(src, len, fwd, rev);
#endif
    return mash_dna_prep_fwd_rev_scalar(src, len, fwd, rev);
}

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
) {
    int lvl = mash_simd_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (lvl >= 2) {
        return mash_hash_dna_canon_run_avx512(
            fwd, rev, run_len, k, seed, use64, threshold, out_hashes, out_cap);
    }
    if (lvl >= 1) {
        return mash_hash_dna_canon_run_avx2(
            fwd, rev, run_len, k, seed, use64, threshold, out_hashes, out_cap);
    }
#endif
    return mash_hash_dna_canon_run_scalar(
        fwd, rev, run_len, k, seed, use64, threshold, out_hashes, out_cap);
}

size_t mash_hash_noncanon_run(
    const uint8_t *buf,
    size_t run_len,
    uint32_t k,
    uint32_t seed,
    int use64,
    uint64_t threshold,
    uint64_t *out_hashes,
    size_t out_cap
) {
    int lvl = mash_simd_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (lvl >= 2) {
        return mash_hash_noncanon_run_avx512(
            buf, run_len, k, seed, use64, threshold, out_hashes, out_cap);
    }
    if (lvl >= 1) {
        return mash_hash_noncanon_run_avx2(
            buf, run_len, k, seed, use64, threshold, out_hashes, out_cap);
    }
#endif
    return mash_hash_noncanon_run_scalar(
        buf, run_len, k, seed, use64, threshold, out_hashes, out_cap);
}

void mash_intersect_sorted_u64(
    const uint64_t *a, size_t len_a,
    const uint64_t *b, size_t len_b,
    size_t max_size,
    uint32_t *out_common,
    uint32_t *out_denom
) {
    int lvl = mash_simd_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (lvl >= 2) {
        mash_intersect_sorted_u64_avx512(a, len_a, b, len_b, max_size, out_common, out_denom);
        return;
    }
    if (lvl >= 1) {
        mash_intersect_sorted_u64_avx2(a, len_a, b, len_b, max_size, out_common, out_denom);
        return;
    }
#endif
    mash_intersect_sorted_u64_scalar(a, len_a, b, len_b, max_size, out_common, out_denom);
}
