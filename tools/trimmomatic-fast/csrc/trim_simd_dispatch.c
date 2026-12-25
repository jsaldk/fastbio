#include "trim_simd.h"
#include <stdatomic.h>

static atomic_int g_simd_level = -1;

int tm_simd_level(void) {
    int lvl = atomic_load_explicit(&g_simd_level, memory_order_relaxed);
    if (lvl >= 0) return lvl;
    lvl = 0;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        lvl = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        lvl = 1;
    }
#endif
    atomic_store_explicit(&g_simd_level, lvl, memory_order_relaxed);
    return lvl;
}

const char *tm_simd_name(void) {
    switch (tm_simd_level()) {
        case 2: return "avx512";
        case 1: return "avx2";
        default: return "scalar";
    }
}

void tm_pack_external(const uint8_t *seq, size_t len, uint64_t *out) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) { tm_pack_external_avx512(seq, len, out); return; }
    if (lvl == 1) { tm_pack_external_avx2(seq, len, out); return; }
#endif
    tm_pack_external_scalar(seq, len, out);
}

void tm_pack_palindrome(const uint8_t *prefix, size_t plen,
                        const uint8_t *seq, size_t slen,
                        int reverse, uint64_t *out) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) { tm_pack_palindrome_avx512(prefix, plen, seq, slen, reverse, out); return; }
    if (lvl == 1) { tm_pack_palindrome_avx2(prefix, plen, seq, slen, reverse, out); return; }
#endif
    tm_pack_palindrome_scalar(prefix, plen, seq, slen, reverse, out);
}

size_t tm_scan_seeds_masked(const uint64_t *read_pack, size_t read_len, size_t max_i,
                            const uint64_t *adapt_pack, size_t num_seeds,
                            uint64_t fixed_mask, int stride, int max_bits,
                            int32_t *out_offsets, size_t out_cap) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) {
        return tm_scan_seeds_masked_avx512(read_pack, read_len, max_i, adapt_pack,
                                           num_seeds, fixed_mask, stride, max_bits,
                                           out_offsets, out_cap);
    }
    if (lvl == 1) {
        return tm_scan_seeds_masked_avx2(read_pack, read_len, max_i, adapt_pack,
                                         num_seeds, fixed_mask, stride, max_bits,
                                         out_offsets, out_cap);
    }
#endif
    return tm_scan_seeds_masked_scalar(read_pack, read_len, max_i, adapt_pack,
                                       num_seeds, fixed_mask, stride, max_bits,
                                       out_offsets, out_cap);
}

int64_t tm_scan_pigeonhole_3x5(const uint8_t *seq, size_t read_len, size_t max_i,
                               const uint64_t *lut0, const uint64_t *lut1, const uint64_t *lut2,
                               const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                               const uint32_t *seed_adapter_idx, size_t num_seeds,
                               int seed_max_miss,
                               TmSeedHit *out_hits, size_t out_cap) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) {
        return tm_scan_pigeonhole_3x5_avx512(seq, read_len, max_i, lut0, lut1, lut2,
                                             seed_ascii16, seed_j_off, seed_adapter_idx,
                                             num_seeds, seed_max_miss, out_hits, out_cap);
    }
    if (lvl == 1) {
        return tm_scan_pigeonhole_3x5_avx2(seq, read_len, max_i, lut0, lut1, lut2,
                                           seed_ascii16, seed_j_off, seed_adapter_idx,
                                           num_seeds, seed_max_miss, out_hits, out_cap);
    }
#endif
    return tm_scan_pigeonhole_3x5_scalar(seq, read_len, max_i, lut0, lut1, lut2,
                                         seed_ascii16, seed_j_off, seed_adapter_idx,
                                         num_seeds, seed_max_miss, out_hits, out_cap);
}

int64_t tm_scan_pigeonhole_3x5_packed(const uint8_t *seq, size_t read_len, size_t max_i,
                                      const uint64_t *lut_packed,
                                      const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                      const uint32_t *seed_adapter_idx, size_t num_seeds,
                                      int seed_max_miss,
                                      TmSeedHit *out_hits, size_t out_cap) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) {
        return tm_scan_pigeonhole_3x5_packed_avx512(seq, read_len, max_i, lut_packed,
                                                    seed_ascii16, seed_j_off, seed_adapter_idx,
                                                    num_seeds, seed_max_miss, out_hits, out_cap);
    }
    if (lvl == 1) {
        return tm_scan_pigeonhole_3x5_packed_avx2(seq, read_len, max_i, lut_packed,
                                                  seed_ascii16, seed_j_off, seed_adapter_idx,
                                                  num_seeds, seed_max_miss, out_hits, out_cap);
    }
#endif
    return tm_scan_pigeonhole_3x5_packed_scalar(seq, read_len, max_i, lut_packed,
                                                seed_ascii16, seed_j_off, seed_adapter_idx,
                                                num_seeds, seed_max_miss, out_hits, out_cap);
}

int32_t tm_find_palindrome_hit(const uint64_t *pack1, size_t len1,
                               const uint64_t *pack2, size_t len2,
                               size_t prefix_len,
                               int32_t start_count, int32_t max_count,
                               int max_bits) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) {
        return tm_find_palindrome_hit_avx512(pack1, len1, pack2, len2, prefix_len,
                                             start_count, max_count, max_bits);
    }
    if (lvl == 1) {
        return tm_find_palindrome_hit_avx2(pack1, len1, pack2, len2, prefix_len,
                                           start_count, max_count, max_bits);
    }
#endif
    return tm_find_palindrome_hit_scalar(pack1, len1, pack2, len2, prefix_len,
                                         start_count, max_count, max_bits);
}

int32_t tm_find_palindrome_hit_ascii(const uint8_t *p1, size_t plen1,
                                     const uint8_t *s1, size_t slen1,
                                     const uint8_t *p2, size_t plen2,
                                     const uint8_t *s2, size_t slen2,
                                     int32_t start_count, int32_t max_count,
                                     int seed_max_miss) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) {
        return tm_find_palindrome_hit_ascii_avx512(p1, plen1, s1, slen1, p2, plen2, s2, slen2,
                                                   start_count, max_count, seed_max_miss);
    }
    if (lvl == 1) {
        return tm_find_palindrome_hit_ascii_avx2(p1, plen1, s1, slen1, p2, plen2, s2, slen2,
                                                 start_count, max_count, seed_max_miss);
    }
#endif
    return tm_find_palindrome_hit_ascii_scalar(p1, plen1, s1, slen1, p2, plen2, s2, slen2,
                                               start_count, max_count, seed_max_miss);
}

size_t tm_leading(const uint8_t *seq, const uint8_t *qual, size_t len,
                  int phred_offset, int min_qual) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) return tm_leading_avx512(seq, qual, len, phred_offset, min_qual);
    if (lvl == 1) return tm_leading_avx2(seq, qual, len, phred_offset, min_qual);
#endif
    return tm_leading_scalar(seq, qual, len, phred_offset, min_qual);
}

size_t tm_trailing(const uint8_t *seq, const uint8_t *qual, size_t len,
                   int phred_offset, int min_qual) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) return tm_trailing_avx512(seq, qual, len, phred_offset, min_qual);
    if (lvl == 1) return tm_trailing_avx2(seq, qual, len, phred_offset, min_qual);
#endif
    return tm_trailing_scalar(seq, qual, len, phred_offset, min_qual);
}

int64_t tm_avgqual_sum(const uint8_t *seq, const uint8_t *qual, size_t len,
                       int phred_offset) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) return tm_avgqual_sum_avx512(seq, qual, len, phred_offset);
    if (lvl == 1) return tm_avgqual_sum_avx2(seq, qual, len, phred_offset);
#endif
    return tm_avgqual_sum_scalar(seq, qual, len, phred_offset);
}

void tm_compute_eff_qual_i16(const uint8_t *seq, const uint8_t *qual, size_t len,
                             int phred_offset, int16_t *out) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) { tm_compute_eff_qual_i16_avx512(seq, qual, len, phred_offset, out); return; }
    if (lvl == 1) { tm_compute_eff_qual_i16_avx2(seq, qual, len, phred_offset, out); return; }
#endif
    tm_compute_eff_qual_i16_scalar(seq, qual, len, phred_offset, out);
}

size_t tm_sliding_window(const uint8_t *seq, const uint8_t *qual, size_t len,
                         int phred_offset, int win_len, float req_qual) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) return tm_sliding_window_avx512(seq, qual, len, phred_offset, win_len, req_qual);
    if (lvl == 1) return tm_sliding_window_avx2(seq, qual, len, phred_offset, win_len, req_qual);
#endif
    return tm_sliding_window_scalar(seq, qual, len, phred_offset, win_len, req_qual);
}

void tm_phred_shift(const uint8_t *src, uint8_t *dst, size_t len, int delta) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tm_simd_level();
    if (lvl == 2) { tm_phred_shift_avx512(src, dst, len, delta); return; }
    if (lvl == 1) { tm_phred_shift_avx2(src, dst, len, delta); return; }
#endif
    tm_phred_shift_scalar(src, dst, len, delta);
}
