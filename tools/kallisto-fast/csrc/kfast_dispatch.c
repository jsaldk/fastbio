#include "kfast_simd.h"
#include <stdlib.h>
#include <string.h>

static int g_simd_level = -1;

static int detect_simd_level(void) {
    const char *env = getenv("KALLISTO_FAST_SIMD");
    if (env != NULL) {
        if (strcmp(env, "scalar") == 0) return 0;
#if defined(__x86_64__) || defined(_M_X64)
        if (strcmp(env, "avx2") == 0) {
            if (__builtin_cpu_supports("avx2")) return 1;
            return 0;
        }
        if (strcmp(env, "avx512") == 0) {
            if (__builtin_cpu_supports("avx512f") &&
                __builtin_cpu_supports("avx512bw") &&
                __builtin_cpu_supports("avx512vl")) {
                return 2;
            }
            if (__builtin_cpu_supports("avx2")) return 1;
            return 0;
        }
#endif
    }
#if defined(__x86_64__) || defined(_M_X64)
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

int kfast_simd_level(void) {
    int lvl = g_simd_level;
    if (lvl < 0) {
        lvl = detect_simd_level();
        g_simd_level = lvl;
    }
    return lvl;
}

const char *kfast_simd_name(void) {
    int lvl = kfast_simd_level();
    if (lvl == 2) return "AVX-512";
    if (lvl == 1) return "AVX2";
    return "scalar";
}

size_t kfast_encode_2bit(const uint8_t *seq, uint8_t *out, size_t len) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = kfast_simd_level();
    if (lvl == 2) return kfast_encode_2bit_avx512(seq, out, len);
    if (lvl == 1) return kfast_encode_2bit_avx2(seq, out, len);
#endif
    return kfast_encode_2bit_scalar(seq, out, len);
}

size_t kfast_extract_kmers(const uint8_t *enc, size_t len, uint32_t k,
                           uint64_t *out_canon, uint8_t *out_sense) {
    return kfast_extract_kmers_scalar(enc, len, k, out_canon, out_sense);
}

void kfast_probe_batch(const KfastSlot *table, uint64_t cap,
                       const uint64_t *kmers, size_t n,
                       uint32_t *out_contig, uint32_t *out_pos_sense) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = kfast_simd_level();
    if (lvl == 2) {
        kfast_probe_batch_avx512(table, cap, kmers, n, out_contig, out_pos_sense);
        return;
    }
    if (lvl == 1) {
        kfast_probe_batch_avx2(table, cap, kmers, n, out_contig, out_pos_sense);
        return;
    }
#endif
    kfast_probe_batch_scalar(table, cap, kmers, n, out_contig, out_pos_sense);
}

size_t kfast_intersect_u32(const uint32_t *a, size_t na,
                           const uint32_t *b, size_t nb,
                           uint32_t *out) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = kfast_simd_level();
    if (lvl == 2) return kfast_intersect_u32_avx512(a, na, b, nb, out);
    if (lvl == 1) return kfast_intersect_u32_avx2(a, na, b, nb, out);
#endif
    return kfast_intersect_u32_scalar(a, na, b, nb, out);
}
