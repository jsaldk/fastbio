#include "abyss_simd.h"
#include <stdatomic.h>

static _Atomic int g_simd_mode = ABYSS_SIMD_AUTO;
static _Atomic int g_detected = 0;

#if defined(__x86_64__) || defined(_M_X64)
static inline void cpuid(uint32_t leaf, uint32_t sub,
                         uint32_t *eax, uint32_t *ebx,
                         uint32_t *ecx, uint32_t *edx) {
    __asm__ __volatile__("cpuid"
                         : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                         : "a"(leaf), "c"(sub));
}

static inline uint64_t xgetbv(uint32_t idx) {
    uint32_t lo, hi;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(idx));
    return ((uint64_t)hi << 32) | lo;
}

int abyss_simd_detect(void) {
    int cached = atomic_load_explicit(&g_detected, memory_order_relaxed);
    if (cached != 0) return cached;

    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cpuid(0, 0, &eax, &ebx, &ecx, &edx);
    uint32_t max_leaf = eax;
    int res = ABYSS_SIMD_SCALAR;

    if (max_leaf >= 7) {
        cpuid(1, 0, &eax, &ebx, &ecx, &edx);
        int osxsave = (ecx >> 27) & 1;
        int avx = (ecx >> 28) & 1;
        if (osxsave && avx) {
            uint64_t xcr0 = xgetbv(0);
            int ymm_ok = (xcr0 & 0x6u) == 0x6u;
            int zmm_ok = (xcr0 & 0xE6u) == 0xE6u;
            cpuid(7, 0, &eax, &ebx, &ecx, &edx);
            int avx2 = (ebx >> 5) & 1;
            int f = (ebx >> 16) & 1;
            int dq = (ebx >> 17) & 1;
            int bw = (ebx >> 30) & 1;
            int vl = (ebx >> 31) & 1;
            if (zmm_ok && f && dq && bw && vl) {
                res = ABYSS_SIMD_AVX512;
            } else if (ymm_ok && avx2) {
                res = ABYSS_SIMD_AVX2;
            }
        }
    }

    atomic_store_explicit(&g_detected, res, memory_order_relaxed);
    return res;
}
#else
int abyss_simd_detect(void) {
    return ABYSS_SIMD_SCALAR;
}
#endif

void abyss_simd_set_mode(int mode) {
    if (mode == ABYSS_SIMD_AVX512 || mode == ABYSS_SIMD_AVX2 ||
        mode == ABYSS_SIMD_SCALAR || mode == ABYSS_SIMD_AUTO) {
        int cap = abyss_simd_detect();
        if (mode == ABYSS_SIMD_AVX512 && cap < ABYSS_SIMD_AVX512) mode = cap;
        if (mode == ABYSS_SIMD_AVX2 && cap < ABYSS_SIMD_AVX2) mode = cap;
        atomic_store_explicit(&g_simd_mode, mode, memory_order_relaxed);
    }
}

int abyss_simd_get_mode(void) {
    int m = atomic_load_explicit(&g_simd_mode, memory_order_relaxed);
    if (m == ABYSS_SIMD_AUTO) {
        return abyss_simd_detect();
    }
    return m;
}

const char *abyss_simd_name(int mode) {
    if (mode == ABYSS_SIMD_AUTO) mode = abyss_simd_detect();
    switch (mode) {
        case ABYSS_SIMD_AVX512: return "avx512";
        case ABYSS_SIMD_AVX2:   return "avx2";
        default:                return "scalar";
    }
}

void abyss_encode_2bit(const uint8_t *src, uint8_t *dst, size_t len) {
    int m = abyss_simd_get_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (m == ABYSS_SIMD_AVX512) {
        abyss_encode_2bit_avx512(src, dst, len);
        return;
    }
    if (m == ABYSS_SIMD_AVX2) {
        abyss_encode_2bit_avx2(src, dst, len);
        return;
    }
#endif
    (void)m;
    abyss_encode_2bit_scalar(src, dst, len);
}

void abyss_revcomp_2bit(const uint8_t *src, uint8_t *dst, size_t len) {
    int m = abyss_simd_get_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (m == ABYSS_SIMD_AVX512) {
        abyss_revcomp_2bit_avx512(src, dst, len);
        return;
    }
    if (m == ABYSS_SIMD_AVX2) {
        abyss_revcomp_2bit_avx2(src, dst, len);
        return;
    }
#endif
    (void)m;
    abyss_revcomp_2bit_scalar(src, dst, len);
}
