#include "bed_simd.h"

static int g_backend_override = -1;

static int detect_hw_backend(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
        cached = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        cached = 1;
    } else {
        cached = 0;
    }
#else
    cached = 0;
#endif
    return cached;
}

static inline int detect_backend(void) {
    if (g_backend_override >= 0) return g_backend_override;
    return detect_hw_backend();
}

int bed_simd_set_backend(int id) {
    if (id == -1) {
        g_backend_override = -1;
        return 0;
    }
    int hw = detect_hw_backend();
    if (id < 0 || id > hw) {
        return -1;
    }
    g_backend_override = id;
    return 0;
}

int bed_simd_backend_id(void) {
    return detect_backend();
}

const char *bed_simd_backend_name(void) {
    switch (detect_backend()) {
        case 2: return "avx512";
        case 1: return "avx2";
        default: return "scalar";
    }
}

size_t bed_simd_find_byte(const uint8_t *buf, size_t len, uint8_t target) {
#if defined(__x86_64__)
    int b = detect_backend();
    if (b == 2) return bed_simd_find_byte_avx512(buf, len, target);
    if (b == 1) return bed_simd_find_byte_avx2(buf, len, target);
#endif
    return bed_simd_find_byte_base(buf, len, target);
}

int64_t bed_simd_parse_bed_chunk(
    const uint8_t *buf,
    size_t len,
    RawBedRec *out,
    size_t max_recs,
    size_t *bytes_consumed,
    int skip_headers
) {
#if defined(__x86_64__)
    int b = detect_backend();
    if (b == 2) return bed_simd_parse_bed_chunk_avx512(buf, len, out, max_recs, bytes_consumed, skip_headers);
    if (b == 1) return bed_simd_parse_bed_chunk_avx2(buf, len, out, max_recs, bytes_consumed, skip_headers);
#endif
    return bed_simd_parse_bed_chunk_base(buf, len, out, max_recs, bytes_consumed, skip_headers);
}

uint64_t bed_simd_count_gt_u64(const uint64_t *ends, size_t n, uint64_t q_start) {
#if defined(__x86_64__)
    int b = detect_backend();
    if (b == 2) return bed_simd_count_gt_u64_avx512(ends, n, q_start);
    if (b == 1) return bed_simd_count_gt_u64_avx2(ends, n, q_start);
#endif
    return bed_simd_count_gt_u64_base(ends, n, q_start);
}

void bed_simd_prefix_max_u64(const uint64_t *in, uint64_t *out, size_t n) {
#if defined(__x86_64__)
    int b = detect_backend();
    if (b == 2) { bed_simd_prefix_max_u64_avx512(in, out, n); return; }
    if (b == 1) { bed_simd_prefix_max_u64_avx2(in, out, n); return; }
#endif
    bed_simd_prefix_max_u64_base(in, out, n);
}

void bed_simd_revcomp(const uint8_t *src, uint8_t *dst, size_t len, int is_rna) {
#if defined(__x86_64__)
    int b = detect_backend();
    if (b == 2) { bed_simd_revcomp_avx512(src, dst, len, is_rna); return; }
    if (b == 1) { bed_simd_revcomp_avx2(src, dst, len, is_rna); return; }
#endif
    bed_simd_revcomp_base(src, dst, len, is_rna);
}
