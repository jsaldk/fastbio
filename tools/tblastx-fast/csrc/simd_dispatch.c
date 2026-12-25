#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>

static int g_simd_override = -1;
static int g_simd_detected = -1;
static int g_simd_active_cached = -1;

#if defined(__x86_64__) || defined(_M_X64)
static void cpuid_ex(uint32_t leaf, uint32_t subleaf,
                     uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    __asm__ __volatile__(
        "cpuid"
        : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d)
        : "a"(leaf), "c"(subleaf)
    );
}

static uint64_t xgetbv0(void) {
    uint32_t lo, hi;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

int tblastx_simd_detect(void) {
    if (g_simd_detected >= 0) return g_simd_detected;

    uint32_t eax, ebx, ecx, edx;
    cpuid_ex(0, 0, &eax, &ebx, &ecx, &edx);
    uint32_t max_leaf = eax;
    if (max_leaf < 7) {
        g_simd_detected = TBLASTX_SIMD_SCALAR;
        return g_simd_detected;
    }

    cpuid_ex(1, 0, &eax, &ebx, &ecx, &edx);
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx     = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        g_simd_detected = TBLASTX_SIMD_SCALAR;
        return g_simd_detected;
    }

    uint64_t xcr0 = xgetbv0();
    int os_avx    = (xcr0 & 0x6u) == 0x6u;
    int os_avx512 = (xcr0 & 0xE6u) == 0xE6u;

    cpuid_ex(7, 0, &eax, &ebx, &ecx, &edx);
    int has_avx2     = (ebx & (1u << 5)) != 0;
    int has_avx512f  = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;

    if (os_avx512 && has_avx512f && has_avx512bw && has_avx512vl) {
        g_simd_detected = TBLASTX_SIMD_AVX512;
    } else if (os_avx && has_avx2) {
        g_simd_detected = TBLASTX_SIMD_AVX2;
    } else {
        g_simd_detected = TBLASTX_SIMD_SCALAR;
    }
    return g_simd_detected;
}
#else
int tblastx_simd_detect(void) {
    g_simd_detected = TBLASTX_SIMD_SCALAR;
    return g_simd_detected;
}
#endif

void tblastx_simd_set_override(int level) {
    int ov;
    if (level < 0) {
        ov = -1;
    } else {
        int hw = tblastx_simd_detect();
        ov = (level <= hw) ? level : hw;
    }
    __atomic_store_n(&g_simd_override, ov, __ATOMIC_RELEASE);
    __atomic_store_n(&g_simd_active_cached, -1, __ATOMIC_RELEASE);
}

int tblastx_simd_active(void) {
    int cached = __atomic_load_n(&g_simd_active_cached, __ATOMIC_ACQUIRE);
    if (__builtin_expect(cached >= 0, 1)) return cached;

    int ov = __atomic_load_n(&g_simd_override, __ATOMIC_ACQUIRE);
    int res;
    if (ov >= 0) {
        res = ov;
    } else {
        int hw = tblastx_simd_detect();
        res = hw;
        const char *env = getenv("TBLASTX_FAST_SIMD");
        if (env && env[0]) {
            if (strcmp(env, "scalar") == 0) res = TBLASTX_SIMD_SCALAR;
            else if (strcmp(env, "avx2") == 0) res = hw >= TBLASTX_SIMD_AVX2 ? TBLASTX_SIMD_AVX2 : hw;
            else if (strcmp(env, "avx512") == 0) res = hw >= TBLASTX_SIMD_AVX512 ? TBLASTX_SIMD_AVX512 : hw;
        }
    }
    __atomic_store_n(&g_simd_active_cached, res, __ATOMIC_RELEASE);
    return res;
}

const char *tblastx_simd_name(int level) {
    switch (level) {
        case TBLASTX_SIMD_AVX512: return "avx512";
        case TBLASTX_SIMD_AVX2:   return "avx2";
        default:                  return "scalar";
    }
}

size_t tblastx_translate_frame(
    const uint8_t *nt, size_t nt_len, int32_t frame,
    const uint8_t *codon_table64, uint8_t *rc_scratch, uint8_t *out_aa) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tblastx_simd_active();
    if (lvl == TBLASTX_SIMD_AVX512) {
        return tblastx_translate_frame_avx512(nt, nt_len, frame, codon_table64, rc_scratch, out_aa);
    }
    if (lvl == TBLASTX_SIMD_AVX2) {
        return tblastx_translate_frame_avx2(nt, nt_len, frame, codon_table64, rc_scratch, out_aa);
    }
#endif
    return tblastx_translate_frame_scalar(nt, nt_len, frame, codon_table64, rc_scratch, out_aa);
}

size_t tblastx_encode_words(
    const uint8_t *s_seq, size_t s_len, uint32_t word_size, uint16_t *out_words) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tblastx_simd_active();
    if (lvl == TBLASTX_SIMD_AVX512) {
        return tblastx_encode_words_avx512(s_seq, s_len, word_size, out_words);
    }
    if (lvl == TBLASTX_SIMD_AVX2) {
        return tblastx_encode_words_avx2(s_seq, s_len, word_size, out_words);
    }
#endif
    return tblastx_encode_words_scalar(s_seq, s_len, word_size, out_words);
}

uint32_t tblastx_scan_superblock(
    const uint8_t *q_concat, uint32_t q_concat_len, uint32_t q_base,
    const uint32_t *offsets, const uint16_t *entries, const uint32_t *bitset,
    const uint8_t *s_seq, uint32_t s_len, const uint16_t *s_words, uint32_t n_words,
    uint32_t s_frame_idx, uint32_t word_size, int32_t window_size,
    int32_t xdrop_raw, int32_t min_score, const int8_t *mat26x26,
    uint32_t *diag_buf, uint32_t *io_diag_base, TblastxSimdHsp *out_hsps, uint32_t max_hsps) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = tblastx_simd_active();
    if (lvl == TBLASTX_SIMD_AVX512) {
        return tblastx_scan_superblock_avx512(
            q_concat, q_concat_len, q_base, offsets, entries, bitset,
            s_seq, s_len, s_words, n_words, s_frame_idx, word_size,
            window_size, xdrop_raw, min_score, mat26x26, diag_buf, io_diag_base, out_hsps, max_hsps);
    }
    if (lvl == TBLASTX_SIMD_AVX2) {
        return tblastx_scan_superblock_avx2(
            q_concat, q_concat_len, q_base, offsets, entries, bitset,
            s_seq, s_len, s_words, n_words, s_frame_idx, word_size,
            window_size, xdrop_raw, min_score, mat26x26, diag_buf, io_diag_base, out_hsps, max_hsps);
    }
#endif
    return tblastx_scan_superblock_scalar(
        q_concat, q_concat_len, q_base, offsets, entries, bitset,
        s_seq, s_len, s_words, n_words, s_frame_idx, word_size,
        window_size, xdrop_raw, min_score, mat26x26, diag_buf, io_diag_base, out_hsps, max_hsps);
}
