#include "fastp_simd.h"
#include <stdatomic.h>

static atomic_int g_fp_simd_level = -1;
static atomic_int g_fp_simd_max = -1;

int fp_simd_max_supported(void) {
    int max_lvl = atomic_load_explicit(&g_fp_simd_max, memory_order_relaxed);
    if (max_lvl >= 0) return max_lvl;
    max_lvl = 0;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        max_lvl = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        max_lvl = 1;
    }
#endif
    atomic_store_explicit(&g_fp_simd_max, max_lvl, memory_order_relaxed);
    return max_lvl;
}

int fp_simd_set_mode(int mode) {
    int max_lvl = fp_simd_max_supported();
    int lvl = (mode < 0 || mode > max_lvl) ? max_lvl : mode;
    atomic_store_explicit(&g_fp_simd_level, lvl, memory_order_relaxed);
    return lvl;
}

int fp_simd_level(void) {
    int lvl = atomic_load_explicit(&g_fp_simd_level, memory_order_relaxed);
    if (lvl >= 0) return lvl;
    lvl = fp_simd_max_supported();
    atomic_store_explicit(&g_fp_simd_level, lvl, memory_order_relaxed);
    return lvl;
}

const char *fp_simd_name(void) {
    switch (fp_simd_level()) {
        case 2: return "avx512";
        case 1: return "avx2";
        default: return "scalar";
    }
}

void fp_scan_read_metrics(const uint8_t *seq, const uint8_t *qual, size_t len,
                          uint8_t qual_cutoff, int need_complexity,
                          FpReadMetrics *out) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = fp_simd_level();
    if (lvl == 2) {
        fp_scan_read_metrics_avx512(seq, qual, len, qual_cutoff, need_complexity, out);
        return;
    }
    if (lvl == 1) {
        fp_scan_read_metrics_avx2(seq, qual, len, qual_cutoff, need_complexity, out);
        return;
    }
#endif
    fp_scan_read_metrics_scalar(seq, qual, len, qual_cutoff, need_complexity, out);
}

void fp_phred64_to_33(uint8_t *qual, size_t len) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = fp_simd_level();
    if (lvl == 2) {
        fp_phred64_to_33_avx512(qual, len);
        return;
    }
    if (lvl == 1) {
        fp_phred64_to_33_avx2(qual, len);
        return;
    }
#endif
    fp_phred64_to_33_scalar(qual, len);
}

uint8_t fp_min_qual(const uint8_t *qual, size_t len) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = fp_simd_level();
    if (lvl == 2) return fp_min_qual_avx512(qual, len);
    if (lvl == 1) return fp_min_qual_avx2(qual, len);
#endif
    return fp_min_qual_scalar(qual, len);
}

void fp_revcomp(const uint8_t *src, uint8_t *dst, size_t len) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = fp_simd_level();
    if (lvl == 2) {
        fp_revcomp_avx512(src, dst, len);
        return;
    }
    if (lvl == 1) {
        fp_revcomp_avx2(src, dst, len);
        return;
    }
#endif
    fp_revcomp_scalar(src, dst, len);
}

int fp_overlap_pe(const uint8_t *r1, size_t len1,
                  const uint8_t *rc2, size_t len2,
                  int overlap_require, int diff_limit, int diff_percent_limit,
                  int *out_offset, int *out_overlap_len, int *out_diff) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = fp_simd_level();
    if (lvl == 2) {
        return fp_overlap_pe_avx512(r1, len1, rc2, len2,
                                    overlap_require, diff_limit, diff_percent_limit,
                                    out_offset, out_overlap_len, out_diff);
    }
    if (lvl == 1) {
        return fp_overlap_pe_avx2(r1, len1, rc2, len2,
                                  overlap_require, diff_limit, diff_percent_limit,
                                  out_offset, out_overlap_len, out_diff);
    }
#endif
    return fp_overlap_pe_scalar(r1, len1, rc2, len2,
                                overlap_require, diff_limit, diff_percent_limit,
                                out_offset, out_overlap_len, out_diff);
}

ptrdiff_t fp_find_adapter_se(const uint8_t *seq, size_t rlen,
                             const uint8_t *adap, size_t alen,
                             int allow_one_mm_for_each, int max_mm) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = fp_simd_level();
    if (lvl == 2) {
        return fp_find_adapter_se_avx512(seq, rlen, adap, alen, allow_one_mm_for_each, max_mm);
    }
    if (lvl == 1) {
        return fp_find_adapter_se_avx2(seq, rlen, adap, alen, allow_one_mm_for_each, max_mm);
    }
#endif
    return fp_find_adapter_se_scalar(seq, rlen, adap, alen, allow_one_mm_for_each, max_mm);
}
