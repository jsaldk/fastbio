#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>

static int g_simd_level = -1;

static int detect_simd_level(void) {
    const char *env = getenv("BBMERGE_SIMD");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) {
            return 0;
        }
#ifdef BBMERGE_ARCH_X86_64
        if (strcmp(env, "avx2") == 0) {
            if (__builtin_cpu_supports("avx2")) {
                return 1;
            }
            return 0;
        }
        if (strcmp(env, "avx512") == 0) {
            if (__builtin_cpu_supports("avx512f") &&
                __builtin_cpu_supports("avx512bw") &&
                __builtin_cpu_supports("avx512vl")) {
                return 2;
            }
            if (__builtin_cpu_supports("avx2")) {
                return 1;
            }
            return 0;
        }
#endif
    }
#ifdef BBMERGE_ARCH_X86_64
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        return 2;
    }
    if (__builtin_cpu_supports("avx2")) {
        return 1;
    }
#endif
    return 0;
}

static inline int get_level(void) {
    int lvl = g_simd_level;
    if (__builtin_expect(lvl < 0, 0)) {
        lvl = detect_simd_level();
        g_simd_level = lvl;
    }
    return lvl;
}

int bbmerge_simd_level(void) {
    return get_level();
}

const char *bbmerge_simd_name(void) {
    switch (get_level()) {
        case 2: return "avx512";
        case 1: return "avx2";
        default: return "scalar";
    }
}

int bbmerge_sanitize_r1(const uint8_t *seq_in, const uint8_t *qual_in,
                        uint8_t *seq_out, uint8_t *qual_out, size_t len) {
    int lvl = get_level();
#ifdef BBMERGE_ARCH_X86_64
    if (lvl == 2) {
        return bbmerge_sanitize_r1_avx512(seq_in, qual_in, seq_out, qual_out, len);
    }
    if (lvl == 1) {
        return bbmerge_sanitize_r1_avx2(seq_in, qual_in, seq_out, qual_out, len);
    }
#else
    (void)lvl;
#endif
    return bbmerge_sanitize_r1_scalar(seq_in, qual_in, seq_out, qual_out, len);
}

int bbmerge_revcomp_sanitize_r2(const uint8_t *seq_in, const uint8_t *qual_in,
                                uint8_t *seq_out, uint8_t *qual_out, size_t len) {
    int lvl = get_level();
#ifdef BBMERGE_ARCH_X86_64
    if (lvl == 2) {
        return bbmerge_revcomp_sanitize_r2_avx512(seq_in, qual_in, seq_out, qual_out, len);
    }
    if (lvl == 1) {
        return bbmerge_revcomp_sanitize_r2_avx2(seq_in, qual_in, seq_out, qual_out, len);
    }
#else
    (void)lvl;
#endif
    return bbmerge_revcomp_sanitize_r2_scalar(seq_in, qual_in, seq_out, qual_out, len);
}

void bbmerge_scan_overlaps_ratio(const uint8_t *s1, size_t len1,
                                 const uint8_t *s2_rc, size_t len2,
                                 int32_t min_insert, int32_t max_insert,
                                 int32_t min_overlap0,
                                 float max_ratio, float ratio_margin,
                                 float ratio_offset, float bad_weight,
                                 int know_no_n,
                                 BbmergeOverlapResult *out) {
    int lvl = get_level();
#ifdef BBMERGE_ARCH_X86_64
    if (lvl == 2) {
        bbmerge_scan_overlaps_ratio_avx512(s1, len1, s2_rc, len2,
                                           min_insert, max_insert, min_overlap0,
                                           max_ratio, ratio_margin, ratio_offset, bad_weight,
                                           know_no_n, out);
        return;
    }
    if (lvl == 1) {
        bbmerge_scan_overlaps_ratio_avx2(s1, len1, s2_rc, len2,
                                         min_insert, max_insert, min_overlap0,
                                         max_ratio, ratio_margin, ratio_offset, bad_weight,
                                         know_no_n, out);
        return;
    }
#else
    (void)lvl;
    (void)know_no_n;
#endif
    bbmerge_scan_overlaps_ratio_scalar(s1, len1, s2_rc, len2,
                                       min_insert, max_insert, min_overlap0,
                                       max_ratio, ratio_margin, ratio_offset, bad_weight, out);
}

void bbmerge_scan_overlaps_flat(const uint8_t *s1, size_t len1,
                                const uint8_t *s2_rc, size_t len2,
                                int32_t min_insert, int32_t max_insert,
                                int32_t min_overlap0,
                                int32_t max_bad_cap,
                                int know_no_n,
                                BbmergeOverlapResult *out) {
    int lvl = get_level();
#ifdef BBMERGE_ARCH_X86_64
    if (lvl == 2) {
        bbmerge_scan_overlaps_flat_avx512(s1, len1, s2_rc, len2,
                                          min_insert, max_insert, min_overlap0,
                                          max_bad_cap, know_no_n, out);
        return;
    }
    if (lvl == 1) {
        bbmerge_scan_overlaps_flat_avx2(s1, len1, s2_rc, len2,
                                        min_insert, max_insert, min_overlap0,
                                        max_bad_cap, know_no_n, out);
        return;
    }
#else
    (void)lvl;
    (void)know_no_n;
#endif
    bbmerge_scan_overlaps_flat_scalar(s1, len1, s2_rc, len2,
                                      min_insert, max_insert, min_overlap0,
                                      max_bad_cap, out);
}

void bbmerge_consensus_merge(const uint8_t *s1, const uint8_t *q1, size_t len1,
                             const uint8_t *s2_rc, const uint8_t *q2_rev, size_t len2,
                             int32_t insert_size, uint8_t maxq,
                             uint8_t *out_seq, uint8_t *out_qual) {
    int lvl = get_level();
#ifdef BBMERGE_ARCH_X86_64
    if (lvl == 2) {
        bbmerge_consensus_merge_avx512(s1, q1, len1, s2_rc, q2_rev, len2,
                                       insert_size, maxq, out_seq, out_qual);
        return;
    }
    if (lvl == 1) {
        bbmerge_consensus_merge_avx2(s1, q1, len1, s2_rc, q2_rev, len2,
                                     insert_size, maxq, out_seq, out_qual);
        return;
    }
#else
    (void)lvl;
#endif
    bbmerge_consensus_merge_scalar(s1, q1, len1, s2_rc, q2_rev, len2,
                                   insert_size, maxq, out_seq, out_qual);
}

int bbmerge_has_low_qual(const uint8_t *qual, size_t len, uint8_t thresh) {
    int lvl = get_level();
#ifdef BBMERGE_ARCH_X86_64
    if (lvl == 2) {
        return bbmerge_has_low_qual_avx512(qual, len, thresh);
    }
    if (lvl == 1) {
        return bbmerge_has_low_qual_avx2(qual, len, thresh);
    }
#else
    (void)lvl;
#endif
    return bbmerge_has_low_qual_scalar(qual, len, thresh);
}
