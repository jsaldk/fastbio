#include "seq_simd.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

static atomic_int g_simd_level = -1;

static int detect_simd_level(void) {
    int level = 0;
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        level = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        level = 1;
    }
#endif
    const char *env = getenv("SEQKIT_SIMD");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) {
            level = 0;
        } else if (strcmp(env, "avx2") == 0 && level >= 1) {
            level = 1;
        } else if (strcmp(env, "avx512") == 0 && level >= 2) {
            level = 2;
        }
    }
    return level;
}

int sk_simd_level(void) {
    int lvl = atomic_load_explicit(&g_simd_level, memory_order_relaxed);
    if (lvl < 0) {
        lvl = detect_simd_level();
        atomic_store_explicit(&g_simd_level, lvl, memory_order_relaxed);
    }
    return lvl;
}

const char *sk_simd_name(void) {
    int lvl = sk_simd_level();
    if (lvl == 2) return "avx512";
    if (lvl == 1) return "avx2";
    return "scalar";
}

void sk_count_gc_gap_default(const uint8_t *seq, size_t len,
                             uint64_t *gc_out, uint64_t *gap_out) {
#if defined(__x86_64__)
    int lvl = sk_simd_level();
    if (lvl == 2) {
        sk_count_gc_gap_default_avx512(seq, len, gc_out, gap_out);
        return;
    }
    if (lvl == 1) {
        sk_count_gc_gap_default_avx2(seq, len, gc_out, gap_out);
        return;
    }
#endif
    sk_count_gc_gap_default_scalar(seq, len, gc_out, gap_out);
}

void sk_count_g_c(const uint8_t *seq, size_t len,
                  uint64_t *g_out, uint64_t *c_out) {
#if defined(__x86_64__)
    int lvl = sk_simd_level();
    if (lvl == 2) {
        sk_count_g_c_avx512(seq, len, g_out, c_out);
        return;
    }
    if (lvl == 1) {
        sk_count_g_c_avx2(seq, len, g_out, c_out);
        return;
    }
#endif
    sk_count_g_c_scalar(seq, len, g_out, c_out);
}

void sk_reverse_inplace(uint8_t *buf, size_t len) {
#if defined(__x86_64__)
    int lvl = sk_simd_level();
    if (lvl == 2) {
        sk_reverse_inplace_avx512(buf, len);
        return;
    }
    if (lvl == 1) {
        sk_reverse_inplace_avx2(buf, len);
        return;
    }
#endif
    sk_reverse_inplace_scalar(buf, len);
}

void sk_complement_inplace(uint8_t *buf, size_t len, int is_rna) {
#if defined(__x86_64__)
    int lvl = sk_simd_level();
    if (lvl == 2) {
        sk_complement_inplace_avx512(buf, len, is_rna);
        return;
    }
    if (lvl == 1) {
        sk_complement_inplace_avx2(buf, len, is_rna);
        return;
    }
#endif
    sk_complement_inplace_scalar(buf, len, is_rna);
}

void sk_revcomp_inplace(uint8_t *buf, size_t len, int is_rna) {
#if defined(__x86_64__)
    int lvl = sk_simd_level();
    if (lvl == 2) {
        sk_revcomp_inplace_avx512(buf, len, is_rna);
        return;
    }
    if (lvl == 1) {
        sk_revcomp_inplace_avx2(buf, len, is_rna);
        return;
    }
#endif
    sk_revcomp_inplace_scalar(buf, len, is_rna);
}

void sk_to_upper_inplace(uint8_t *buf, size_t len) {
#if defined(__x86_64__)
    int lvl = sk_simd_level();
    if (lvl == 2) {
        sk_to_upper_inplace_avx512(buf, len);
        return;
    }
    if (lvl == 1) {
        sk_to_upper_inplace_avx2(buf, len);
        return;
    }
#endif
    sk_to_upper_inplace_scalar(buf, len);
}

void sk_to_lower_inplace(uint8_t *buf, size_t len) {
#if defined(__x86_64__)
    int lvl = sk_simd_level();
    if (lvl == 2) {
        sk_to_lower_inplace_avx512(buf, len);
        return;
    }
    if (lvl == 1) {
        sk_to_lower_inplace_avx2(buf, len);
        return;
    }
#endif
    sk_to_lower_inplace_scalar(buf, len);
}

void sk_dna_to_rna_inplace(uint8_t *buf, size_t len) {
#if defined(__x86_64__)
    int lvl = sk_simd_level();
    if (lvl == 2) {
        sk_dna_to_rna_inplace_avx512(buf, len);
        return;
    }
    if (lvl == 1) {
        sk_dna_to_rna_inplace_avx2(buf, len);
        return;
    }
#endif
    sk_dna_to_rna_inplace_scalar(buf, len);
}

void sk_rna_to_dna_inplace(uint8_t *buf, size_t len) {
#if defined(__x86_64__)
    int lvl = sk_simd_level();
    if (lvl == 2) {
        sk_rna_to_dna_inplace_avx512(buf, len);
        return;
    }
    if (lvl == 1) {
        sk_rna_to_dna_inplace_avx2(buf, len);
        return;
    }
#endif
    sk_rna_to_dna_inplace_scalar(buf, len);
}
