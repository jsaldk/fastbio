#include "bf_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <stdint.h>

static uint64_t xgetbv0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

int bf_simd_detect(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid_max(0, NULL)) {
        return BF_SIMD_SCALAR;
    }
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return BF_SIMD_SCALAR;
    }
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return BF_SIMD_SCALAR;
    }
    uint64_t xcr0 = xgetbv0();
    int os_ymm = (xcr0 & 0x6u) == 0x6u;
    int os_zmm = (xcr0 & 0xe6u) == 0xe6u;
    if (!os_ymm) {
        return BF_SIMD_SCALAR;
    }
    unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
    if (__get_cpuid_count(7, 0, &eax7, &ebx7, &ecx7, &edx7)) {
        int has_avx512f = (ebx7 & (1u << 16)) != 0;
        int has_avx512bw = (ebx7 & (1u << 30)) != 0;
        int has_avx512vl = (ebx7 & (1u << 31)) != 0;
        if (os_zmm && has_avx512f && has_avx512bw && has_avx512vl) {
            return BF_SIMD_AVX512;
        }
        int has_avx2 = (ebx7 & (1u << 5)) != 0;
        if (has_avx2) {
            return BF_SIMD_AVX2;
        }
    }
    return BF_SIMD_SCALAR;
}
#else
int bf_simd_detect(void) {
    return BF_SIMD_SCALAR;
}
#endif

const char *bf_simd_name(int mode) {
    switch (mode) {
        case BF_SIMD_AVX512: return "avx512";
        case BF_SIMD_AVX2:   return "avx2";
        case BF_SIMD_SCALAR: return "scalar";
        default:             return "auto";
    }
}

static int g_cached_cap = -1;

static int resolve_mode(int mode) {
    int cap = __atomic_load_n(&g_cached_cap, __ATOMIC_RELAXED);
    if (cap < 0) {
        cap = bf_simd_detect();
        __atomic_store_n(&g_cached_cap, cap, __ATOMIC_RELAXED);
    }
    if (mode == BF_SIMD_AUTO) {
        return cap;
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (mode == BF_SIMD_AVX512 && cap < BF_SIMD_AVX512) return cap;
    if (mode == BF_SIMD_AVX2 && cap < BF_SIMD_AVX2) return cap;
    return mode;
#else
    (void)mode;
    return BF_SIMD_SCALAR;
#endif
}

int bf_scan_lower_dispatch(
    int mode,
    const uint8_t *data, size_t len,
    uint32_t *pos, uint8_t *in_run, uint32_t *run_start,
    BfInterval *out, size_t cap, size_t *out_len
) {
    int m = resolve_mode(mode);
#if defined(__x86_64__) || defined(_M_X64)
    if (m == BF_SIMD_AVX512) {
        return bf_scan_lower_avx512(data, len, pos, in_run, run_start, out, cap, out_len);
    }
    if (m == BF_SIMD_AVX2) {
        return bf_scan_lower_avx2(data, len, pos, in_run, run_start, out, cap, out_len);
    }
#else
    (void)m;
#endif
    return bf_scan_lower_scalar(data, len, pos, in_run, run_start, out, cap, out_len);
}

size_t bf_find_byte_dispatch(int mode, const uint8_t *data, size_t len, uint8_t needle) {
    int m = resolve_mode(mode);
#if defined(__x86_64__) || defined(_M_X64)
    if (m == BF_SIMD_AVX512) {
        return bf_find_byte_avx512(data, len, needle);
    }
    if (m == BF_SIMD_AVX2) {
        return bf_find_byte_avx2(data, len, needle);
    }
#else
    (void)m;
#endif
    return bf_find_byte_scalar(data, len, needle);
}
