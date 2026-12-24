#include "sd2_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
static int sd2_cpu_has_avx2(void) {
    return __builtin_cpu_supports("avx2");
}

static int sd2_cpu_has_avx512(void) {
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl");
}
#else
static int sd2_cpu_has_avx2(void) { return 0; }
static int sd2_cpu_has_avx512(void) { return 0; }
#endif

static int g_simd_mode = -1;

int sd2_simd_detect(void) {
#if defined(__x86_64__) || defined(_M_X64)
    if (sd2_cpu_has_avx512()) return SD2_SIMD_AVX512;
    if (sd2_cpu_has_avx2()) return SD2_SIMD_AVX2;
#endif
    return SD2_SIMD_SCALAR;
}

int sd2_simd_set_mode(int mode) {
    if (mode < 0) {
        g_simd_mode = sd2_simd_detect();
        return 0;
    }
    if (mode == SD2_SIMD_SCALAR) {
        g_simd_mode = SD2_SIMD_SCALAR;
        return 0;
    }
    if (mode == SD2_SIMD_AVX2) {
#if defined(__x86_64__) || defined(_M_X64)
        if (!sd2_cpu_has_avx2()) return -1;
        g_simd_mode = SD2_SIMD_AVX2;
        return 0;
#else
        return -1;
#endif
    }
    if (mode == SD2_SIMD_AVX512) {
#if defined(__x86_64__) || defined(_M_X64)
        if (!sd2_cpu_has_avx512()) return -1;
        g_simd_mode = SD2_SIMD_AVX512;
        return 0;
#else
        return -1;
#endif
    }
    return -1;
}

int sd2_simd_get_mode(void) {
    if (g_simd_mode < 0) {
        g_simd_mode = sd2_simd_detect();
    }
    return g_simd_mode;
}

const char *sd2_simd_mode_name(int mode) {
    switch (mode) {
        case SD2_SIMD_AVX512: return "avx512";
        case SD2_SIMD_AVX2:   return "avx2";
        default:              return "scalar";
    }
}

void sd2_encode_dna_2bit(const uint8_t *src, uint8_t *dst, size_t n) {
    int mode = sd2_simd_get_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (mode == SD2_SIMD_AVX512) {
        sd2_encode_dna_2bit_avx512(src, dst, n);
        return;
    }
    if (mode == SD2_SIMD_AVX2) {
        sd2_encode_dna_2bit_avx2(src, dst, n);
        return;
    }
#endif
    (void)mode;
    sd2_encode_dna_2bit_scalar(src, dst, n);
}

size_t sd2_extract_canon_edges_u64(
    const uint8_t *seq,
    size_t len,
    int k,
    uint8_t *scratch_2bit,
    uint64_t *out_edges
) {
    int edge_len = k + 1;
    if (edge_len <= 0 || edge_len > 32 || len < (size_t)edge_len) {
        return 0;
    }
    sd2_encode_dna_2bit(seq, scratch_2bit, len);

    uint64_t mask = (edge_len == 32) ? ~UINT64_C(0) : ((UINT64_C(1) << (2 * edge_len)) - 1);
    int rc_shift = 2 * (edge_len - 1);

    uint64_t fwd = 0;
    uint64_t rev = 0;
    int run = 0;
    size_t written = 0;

    for (size_t i = 0; i < len; ++i) {
        uint8_t b = scratch_2bit[i];
        if (b > 3) {
            fwd = 0;
            rev = 0;
            run = 0;
            continue;
        }
        fwd = ((fwd << 2) | (uint64_t)b) & mask;
        rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_shift);
        if (run < edge_len) {
            ++run;
        }
        if (run == edge_len) {
            out_edges[written++] = (fwd < rev) ? fwd : rev;
        }
    }
    return written;
}
