#include "minced_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static int g_forced_level = MINCED_SIMD_AUTO;
static int g_detected_level = -1;

static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static int detect_cpu_simd(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return MINCED_SIMD_SCALAR;
    }
    /* OSXSAVE (bit 27) and AVX (bit 28) in ECX */
    if ((ecx & (1u << 27)) == 0 || (ecx & (1u << 28)) == 0) {
        return MINCED_SIMD_SCALAR;
    }
    uint64_t xcr0 = read_xcr0();
    if ((xcr0 & 0x6u) != 0x6u) {
        return MINCED_SIMD_SCALAR;
    }
    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf < 7) {
        return MINCED_SIMD_SCALAR;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx2 = (ebx & (1u << 5)) != 0;
    int has_avx512f = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;
    int os_avx512 = (xcr0 & 0xE6u) == 0xE6u;
    if (has_avx512f && has_avx512bw && has_avx512vl && os_avx512) {
        return MINCED_SIMD_AVX512;
    }
    if (has_avx2) {
        return MINCED_SIMD_AVX2;
    }
    return MINCED_SIMD_SCALAR;
}
#else
static int g_forced_level = MINCED_SIMD_AUTO;
static int g_detected_level = MINCED_SIMD_SCALAR;
static int detect_cpu_simd(void) { return MINCED_SIMD_SCALAR; }
#endif

int minced_simd_active_level(void) {
    if (g_detected_level < 0) {
        g_detected_level = detect_cpu_simd();
    }
    if (g_forced_level == MINCED_SIMD_AUTO) {
        return g_detected_level;
    }
    if (g_forced_level > g_detected_level) {
        return g_detected_level;
    }
    return g_forced_level;
}

void minced_simd_set_level(int level) {
    if (level < MINCED_SIMD_AUTO || level > MINCED_SIMD_AVX512) {
        g_forced_level = MINCED_SIMD_AUTO;
    } else {
        g_forced_level = level;
    }
}

size_t minced_simd_scan_chunk(
    const uint8_t *seq,
    size_t seq_len,
    size_t start_pos,
    size_t end_pos_excl,
    uint32_t k,
    uint32_t step,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t *out_pos,
    size_t out_cap
) {
    int lvl = minced_simd_active_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (lvl == MINCED_SIMD_AVX512) {
        return minced_simd_scan_chunk_avx512(
            seq, seq_len, start_pos, end_pos_excl, k, step, d_min, d_max, out_pos, out_cap);
    }
    if (lvl == MINCED_SIMD_AVX2) {
        return minced_simd_scan_chunk_avx2(
            seq, seq_len, start_pos, end_pos_excl, k, step, d_min, d_max, out_pos, out_cap);
    }
#else
    (void)lvl;
#endif
    return minced_simd_scan_chunk_scalar(
        seq, seq_len, start_pos, end_pos_excl, k, step, d_min, d_max, out_pos, out_cap);
}
