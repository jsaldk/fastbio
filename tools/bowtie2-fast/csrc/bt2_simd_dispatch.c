#include "bt2_simd.h"
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__)
#include <cpuid.h>

static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static int detect_hw_simd(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return BT2_SIMD_SCALAR;
    }
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx     = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return BT2_SIMD_SCALAR;
    }
    uint64_t xcr0 = read_xcr0();
    int ymm_enabled = (xcr0 & 0x6u) == 0x6u;
    if (!ymm_enabled) {
        return BT2_SIMD_SCALAR;
    }

    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf < 7) {
        return BT2_SIMD_SCALAR;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx2   = (ebx & (1u << 5)) != 0;
    int has_bmi2   = (ebx & (1u << 8)) != 0;
    int has_avx512f  = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;
    int zmm_enabled  = (xcr0 & 0xE6u) == 0xE6u;

    if (has_avx512f && has_avx512bw && has_avx512vl && has_bmi2 && zmm_enabled) {
        return BT2_SIMD_AVX512;
    }
    if (has_avx2 && has_bmi2) {
        return BT2_SIMD_AVX2;
    }
    return BT2_SIMD_SCALAR;
}
#else
static int detect_hw_simd(void) {
    return BT2_SIMD_SCALAR;
}
#endif

static int g_cached_level = -1;

int bt2_simd_level(void) {
    int lvl = __atomic_load_n(&g_cached_level, __ATOMIC_RELAXED);
    if (lvl >= 0) {
        return lvl;
    }
    int hw = detect_hw_simd();
    const char *env = getenv("BT2_FAST_SIMD");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) {
            lvl = BT2_SIMD_SCALAR;
        } else if (strcmp(env, "avx2") == 0 && hw >= BT2_SIMD_AVX2) {
            lvl = BT2_SIMD_AVX2;
        } else if (strcmp(env, "avx512") == 0 && hw >= BT2_SIMD_AVX512) {
            lvl = BT2_SIMD_AVX512;
        } else {
            lvl = hw;
        }
    } else {
        lvl = hw;
    }
    __atomic_store_n(&g_cached_level, lvl, __ATOMIC_RELAXED);
    return lvl;
}

const char *bt2_simd_level_name(void) {
    switch (bt2_simd_level()) {
        case BT2_SIMD_AVX512: return "avx512bw";
        case BT2_SIMD_AVX2:   return "avx2";
        default:              return "scalar";
    }
}

int32_t bt2_ungapped_score(
    const uint8_t *read, const uint8_t *qual_pen, const uint8_t *ref,
    int32_t len, int32_t ma, int32_t np, int32_t min_score,
    int32_t *out_mm, int32_t *out_n
) {
#if defined(__x86_64__)
    int lvl = bt2_simd_level();
    if (lvl == BT2_SIMD_AVX512) {
        return bt2_ungapped_score_avx512(read, qual_pen, ref, len, ma, np, min_score, out_mm, out_n);
    }
    if (lvl == BT2_SIMD_AVX2) {
        return bt2_ungapped_score_avx2(read, qual_pen, ref, len, ma, np, min_score, out_mm, out_n);
    }
#endif
    return bt2_ungapped_score_scalar(read, qual_pen, ref, len, ma, np, min_score, out_mm, out_n);
}

int32_t bt2_find_16mer_window(
    const uint8_t *haystack, int32_t hay_len, const uint8_t *needle16,
    int32_t *out_pos, int32_t max_hits
) {
#if defined(__x86_64__)
    int lvl = bt2_simd_level();
    if (lvl == BT2_SIMD_AVX512) {
        return bt2_find_16mer_window_avx512(haystack, hay_len, needle16, out_pos, max_hits);
    }
    if (lvl == BT2_SIMD_AVX2) {
        return bt2_find_16mer_window_avx2(haystack, hay_len, needle16, out_pos, max_hits);
    }
#endif
    return bt2_find_16mer_window_scalar(haystack, hay_len, needle16, out_pos, max_hits);
}

bt2_dp_result_t bt2_banded_dp32(
    const uint8_t *read, const uint8_t *qual_pen, int32_t read_len,
    const uint8_t *ref_win, int32_t ref_win_len, int32_t band_w,
    int32_t valid_d_lo, int32_t valid_d_hi,
    int32_t ma, int32_t np, int32_t rdg_open, int32_t rdg_ext,
    int32_t rfg_open, int32_t rfg_ext, int32_t gbar, int32_t is_local,
    uint8_t *tb
) {
#if defined(__x86_64__)
    int lvl = bt2_simd_level();
    if (lvl == BT2_SIMD_AVX512) {
        return bt2_banded_dp32_avx512(
            read, qual_pen, read_len, ref_win, ref_win_len, band_w,
            valid_d_lo, valid_d_hi, ma, np, rdg_open, rdg_ext,
            rfg_open, rfg_ext, gbar, is_local, tb);
    }
    if (lvl == BT2_SIMD_AVX2) {
        return bt2_banded_dp32_avx2(
            read, qual_pen, read_len, ref_win, ref_win_len, band_w,
            valid_d_lo, valid_d_hi, ma, np, rdg_open, rdg_ext,
            rfg_open, rfg_ext, gbar, is_local, tb);
    }
#endif
    return bt2_banded_dp32_scalar(
        read, qual_pen, read_len, ref_win, ref_win_len, band_w,
        valid_d_lo, valid_d_hi, ma, np, rdg_open, rdg_ext,
        rfg_open, rfg_ext, gbar, is_local, tb);
}
