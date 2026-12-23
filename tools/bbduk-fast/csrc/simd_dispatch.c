#include "simd_kernels.h"

#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

static atomic_int g_simd_level = -1;

static int detect_simd_level(void) {
    int cur = atomic_load_explicit(&g_simd_level, memory_order_acquire);
    if (cur >= 0) return cur;

    int level = 0;
#ifdef BBDUK_ARCH_X86_64
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        level = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        level = 1;
    }
#endif

    const char *env = getenv("BBDUK_SIMD");
    if (env != NULL) {
        if (strcmp(env, "scalar") == 0) {
            level = 0;
        } else if (strcmp(env, "avx2") == 0 && level >= 1) {
            level = 1;
        } else if (strcmp(env, "avx512") == 0 && level >= 2) {
            level = 2;
        }
    }

    atomic_store_explicit(&g_simd_level, level, memory_order_release);
    return level;
}

int bbduk_simd_level(void) {
    return detect_simd_level();
}

const char *bbduk_simd_name(void) {
    int lvl = detect_simd_level();
    if (lvl == 2) return "avx512";
    if (lvl == 1) return "avx2";
    return "scalar";
}

void bbduk_validate_and_clamp(
    uint8_t *bases,
    uint8_t *quals,
    size_t len,
    uint8_t qin_offset,
    uint8_t change_quality,
    uint8_t min_q,
    uint8_t max_q,
    uint8_t to_upper
) {
#ifdef BBDUK_ARCH_X86_64
    int lvl = detect_simd_level();
    if (lvl == 2) {
        bbduk_validate_and_clamp_avx512(bases, quals, len, qin_offset, change_quality, min_q, max_q, to_upper);
        return;
    }
    if (lvl == 1) {
        bbduk_validate_and_clamp_avx2(bases, quals, len, qin_offset, change_quality, min_q, max_q, to_upper);
        return;
    }
#endif
    bbduk_validate_and_clamp_scalar(bases, quals, len, qin_offset, change_quality, min_q, max_q, to_upper);
}

uint64_t bbduk_mott_trim(
    const uint8_t *bases,
    const uint8_t *quals,
    size_t len,
    const float *prob_error,
    float avg_error_rate,
    float nprob,
    uint8_t fast_min_q
) {
#ifdef BBDUK_ARCH_X86_64
    int lvl = detect_simd_level();
    if (lvl == 2) {
        return bbduk_mott_trim_avx512(bases, quals, len, prob_error, avg_error_rate, nprob, fast_min_q);
    }
    if (lvl == 1) {
        return bbduk_mott_trim_avx2(bases, quals, len, prob_error, avg_error_rate, nprob, fast_min_q);
    }
#endif
    return bbduk_mott_trim_scalar(bases, quals, len, prob_error, avg_error_rate, nprob, fast_min_q);
}

void bbduk_revcomp_copy(const uint8_t *src, uint8_t *dst, size_t len) {
#ifdef BBDUK_ARCH_X86_64
    int lvl = detect_simd_level();
    if (lvl == 2) {
        bbduk_revcomp_copy_avx512(src, dst, len);
        return;
    }
    if (lvl == 1) {
        bbduk_revcomp_copy_avx2(src, dst, len);
        return;
    }
#endif
    bbduk_revcomp_copy_scalar(src, dst, len);
}

void bbduk_count_overlap(
    const uint8_t *a,
    const uint8_t *b,
    size_t len,
    uint32_t *out_good,
    uint32_t *out_bad
) {
#ifdef BBDUK_ARCH_X86_64
    int lvl = detect_simd_level();
    if (lvl == 2) {
        bbduk_count_overlap_avx512(a, b, len, out_good, out_bad);
        return;
    }
    if (lvl == 1) {
        bbduk_count_overlap_avx2(a, b, len, out_good, out_bad);
        return;
    }
#endif
    bbduk_count_overlap_scalar(a, b, len, out_good, out_bad);
}

int32_t bbduk_mate_by_overlap_ratio(
    const uint8_t *a,
    size_t alen,
    const uint8_t *b_rc,
    size_t blen,
    const BbdukOverlapParams *params,
    const float *sum_095,
    size_t sum_095_len
) {
#ifdef BBDUK_ARCH_X86_64
    int lvl = detect_simd_level();
    if (lvl == 2) {
        return bbduk_mate_by_overlap_ratio_avx512(a, alen, b_rc, blen, params, sum_095, sum_095_len);
    }
    if (lvl == 1) {
        return bbduk_mate_by_overlap_ratio_avx2(a, alen, b_rc, blen, params, sum_095, sum_095_len);
    }
#endif
    return bbduk_mate_by_overlap_ratio_scalar(a, alen, b_rc, blen, params, sum_095, sum_095_len);
}

void bbduk_quals_to_ascii(
    const uint8_t *quals,
    uint8_t *dst,
    size_t len,
    uint8_t qout_offset
) {
#ifdef BBDUK_ARCH_X86_64
    int lvl = detect_simd_level();
    if (lvl == 2) {
        bbduk_quals_to_ascii_avx512(quals, dst, len, qout_offset);
        return;
    }
    if (lvl == 1) {
        bbduk_quals_to_ascii_avx2(quals, dst, len, qout_offset);
        return;
    }
#endif
    bbduk_quals_to_ascii_scalar(quals, dst, len, qout_offset);
}

uint32_t bbduk_count_ns(const uint8_t *bases, size_t len) {
#ifdef BBDUK_ARCH_X86_64
    int lvl = detect_simd_level();
    if (lvl == 2) {
        return bbduk_count_ns_avx512(bases, len);
    }
    if (lvl == 1) {
        return bbduk_count_ns_avx2(bases, len);
    }
#endif
    return bbduk_count_ns_scalar(bases, len);
}

uint8_t bbduk_min_qual(const uint8_t *quals, size_t len) {
#ifdef BBDUK_ARCH_X86_64
    int lvl = detect_simd_level();
    if (lvl == 2) {
        return bbduk_min_qual_avx512(quals, len);
    }
    if (lvl == 1) {
        return bbduk_min_qual_avx2(quals, len);
    }
#endif
    return bbduk_min_qual_scalar(quals, len);
}

BbdukKtrimScanResult bbduk_ktrim_scan(
    const uint8_t *bases,
    size_t start,
    size_t stop,
    uint8_t early_exit_first,
    const BbdukKmerTableView *tbl
) {
#ifdef BBDUK_ARCH_X86_64
    int lvl = detect_simd_level();
    if (lvl == 2) {
        return bbduk_ktrim_scan_avx512(bases, start, stop, early_exit_first, tbl);
    }
    if (lvl == 1) {
        return bbduk_ktrim_scan_avx2(bases, start, stop, early_exit_first, tbl);
    }
#endif
    return bbduk_ktrim_scan_scalar(bases, start, stop, early_exit_first, tbl);
}

BbdukKfilterScanResult bbduk_kfilter_scan(
    const uint8_t *bases,
    size_t start,
    size_t stop,
    uint32_t max_bad_kmers,
    const BbdukKmerTableView *tbl
) {
#ifdef BBDUK_ARCH_X86_64
    int lvl = detect_simd_level();
    if (lvl == 2) {
        return bbduk_kfilter_scan_avx512(bases, start, stop, max_bad_kmers, tbl);
    }
    if (lvl == 1) {
        return bbduk_kfilter_scan_avx2(bases, start, stop, max_bad_kmers, tbl);
    }
#endif
    return bbduk_kfilter_scan_scalar(bases, start, stop, max_bad_kmers, tbl);
}
