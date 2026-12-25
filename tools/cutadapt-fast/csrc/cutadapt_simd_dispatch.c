#include "cutadapt_simd.h"
#include <stdatomic.h>

static atomic_int g_simd_level = -1;

static int ca_hw_simd_level(void) {
    int hw = 0;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        hw = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        hw = 1;
    }
#endif
    return hw;
}

void ca_set_simd_mode(int mode) {
    int hw = ca_hw_simd_level();
    int lvl = (mode < 0 || mode > hw) ? hw : mode;
    atomic_store_explicit(&g_simd_level, lvl, memory_order_relaxed);
}

int ca_simd_level(void) {
    int lvl = atomic_load_explicit(&g_simd_level, memory_order_relaxed);
    if (lvl >= 0) return lvl;
    lvl = ca_hw_simd_level();
    atomic_store_explicit(&g_simd_level, lvl, memory_order_relaxed);
    return lvl;
}

const char *ca_simd_name(void) {
    switch (ca_simd_level()) {
        case 2: return "avx512";
        case 1: return "avx2";
        default: return "scalar";
    }
}

ptrdiff_t ca_find_exact_casei(const uint8_t *haystack, size_t hlen,
                              const uint8_t *needle, size_t nlen) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = ca_simd_level();
    if (lvl == 2) return ca_find_exact_casei_avx512(haystack, hlen, needle, nlen);
    if (lvl == 1) return ca_find_exact_casei_avx2(haystack, hlen, needle, nlen);
#endif
    return ca_find_exact_casei_scalar(haystack, hlen, needle, nlen);
}

int ca_prefilter_seeds_casei(const uint8_t *haystack, size_t hlen,
                             const uint8_t *seeds_buf,
                             const uint32_t *seed_offsets,
                             const uint32_t *seed_lens,
                             uint32_t num_seeds) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = ca_simd_level();
    if (lvl == 2) {
        return ca_prefilter_seeds_casei_avx512(haystack, hlen, seeds_buf, seed_offsets, seed_lens, num_seeds);
    }
    if (lvl == 1) {
        return ca_prefilter_seeds_casei_avx2(haystack, hlen, seeds_buf, seed_offsets, seed_lens, num_seeds);
    }
#endif
    return ca_prefilter_seeds_casei_scalar(haystack, hlen, seeds_buf, seed_offsets, seed_lens, num_seeds);
}

ptrdiff_t ca_scan_full_seeds_casei(
    const uint8_t *haystack, size_t hlen,
    const uint8_t *exact_needle, size_t exact_len,
    const uint8_t *seeds_buf,
    const uint32_t *seed_offsets,
    const uint32_t *seed_lens,
    const uint32_t *seed_adapt_pos,
    uint32_t num_seeds,
    uint32_t max_err,
    size_t *out_win_start,
    size_t *out_win_end) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = ca_simd_level();
    if (lvl == 2) {
        return ca_scan_full_seeds_casei_avx512(
            haystack, hlen, exact_needle, exact_len,
            seeds_buf, seed_offsets, seed_lens, seed_adapt_pos,
            num_seeds, max_err, out_win_start, out_win_end);
    }
    if (lvl == 1) {
        return ca_scan_full_seeds_casei_avx2(
            haystack, hlen, exact_needle, exact_len,
            seeds_buf, seed_offsets, seed_lens, seed_adapt_pos,
            num_seeds, max_err, out_win_start, out_win_end);
    }
#endif
    return ca_scan_full_seeds_casei_scalar(
        haystack, hlen, exact_needle, exact_len,
        seeds_buf, seed_offsets, seed_lens, seed_adapt_pos,
        num_seeds, max_err, out_win_start, out_win_end);
}

size_t ca_find_exact_3p_overhang(const uint8_t *read, size_t n,
                                 const uint8_t *adapt, size_t m,
                                 size_t min_ov, size_t max_ov) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = ca_simd_level();
    if (lvl == 2) return ca_find_exact_3p_overhang_avx512(read, n, adapt, m, min_ov, max_ov);
    if (lvl == 1) return ca_find_exact_3p_overhang_avx2(read, n, adapt, m, min_ov, max_ov);
#endif
    return ca_find_exact_3p_overhang_scalar(read, n, adapt, m, min_ov, max_ov);
}

size_t ca_find_exact_5p_overhang(const uint8_t *read, size_t n,
                                 const uint8_t *adapt, size_t m,
                                 size_t min_ov, size_t max_ov) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = ca_simd_level();
    if (lvl == 2) return ca_find_exact_5p_overhang_avx512(read, n, adapt, m, min_ov, max_ov);
    if (lvl == 1) return ca_find_exact_5p_overhang_avx2(read, n, adapt, m, min_ov, max_ov);
#endif
    return ca_find_exact_5p_overhang_scalar(read, n, adapt, m, min_ov, max_ov);
}

size_t ca_count_n(const uint8_t *seq, size_t len) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = ca_simd_level();
    if (lvl == 2) return ca_count_n_avx512(seq, len);
    if (lvl == 1) return ca_count_n_avx2(seq, len);
#endif
    return ca_count_n_scalar(seq, len);
}

void ca_revcomp(const uint8_t *src, uint8_t *dst, size_t len) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = ca_simd_level();
    if (lvl == 2) {
        ca_revcomp_avx512(src, dst, len);
        return;
    }
    if (lvl == 1) {
        ca_revcomp_avx2(src, dst, len);
        return;
    }
#endif
    ca_revcomp_scalar(src, dst, len);
}
