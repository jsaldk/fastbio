#include "sga_simd.h"
#include <stdatomic.h>

static _Atomic int g_simd_mode = SGA_SIMD_AUTO;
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

int sga_simd_detect(void) {
    int cached = atomic_load_explicit(&g_detected, memory_order_relaxed);
    if (cached != 0) return cached;

    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cpuid(0, 0, &eax, &ebx, &ecx, &edx);
    uint32_t max_leaf = eax;
    int res = SGA_SIMD_SCALAR;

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
                res = SGA_SIMD_AVX512;
            } else if (ymm_ok && avx2) {
                res = SGA_SIMD_AVX2;
            }
        }
    }

    atomic_store_explicit(&g_detected, res, memory_order_relaxed);
    return res;
}
#else
int sga_simd_detect(void) {
    return SGA_SIMD_SCALAR;
}
#endif

void sga_simd_set_mode(int mode) {
    if (mode == SGA_SIMD_AVX512 || mode == SGA_SIMD_AVX2 ||
        mode == SGA_SIMD_SCALAR || mode == SGA_SIMD_AUTO) {
        int cap = sga_simd_detect();
        if (mode == SGA_SIMD_AVX512 && cap < SGA_SIMD_AVX512) mode = cap;
        if (mode == SGA_SIMD_AVX2 && cap < SGA_SIMD_AVX2) mode = cap;
        atomic_store_explicit(&g_simd_mode, mode, memory_order_relaxed);
    }
}

int sga_simd_get_mode(void) {
    int m = atomic_load_explicit(&g_simd_mode, memory_order_relaxed);
    if (m == SGA_SIMD_AUTO) return sga_simd_detect();
    return m;
}

const char *sga_simd_name(int mode) {
    if (mode == SGA_SIMD_AUTO) mode = sga_simd_detect();
    switch (mode) {
        case SGA_SIMD_AVX512: return "avx512";
        case SGA_SIMD_AVX2:   return "avx2";
        default:              return "scalar";
    }
}

void sga_encode_2bit(const uint8_t *src, uint8_t *dst, size_t len) {
    int m = sga_simd_get_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (m == SGA_SIMD_AVX512) { sga_encode_2bit_avx512(src, dst, len); return; }
    if (m == SGA_SIMD_AVX2)   { sga_encode_2bit_avx2(src, dst, len); return; }
#endif
    (void)m;
    sga_encode_2bit_scalar(src, dst, len);
}

void sga_revcomp_2bit(const uint8_t *src, uint8_t *dst, size_t len) {
    int m = sga_simd_get_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (m == SGA_SIMD_AVX512) { sga_revcomp_2bit_avx512(src, dst, len); return; }
    if (m == SGA_SIMD_AVX2)   { sga_revcomp_2bit_avx2(src, dst, len); return; }
#endif
    (void)m;
    sga_revcomp_2bit_scalar(src, dst, len);
}

int sga_prefix_eq(const uint8_t *a, const uint8_t *b, size_t len) {
    int m = sga_simd_get_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (m == SGA_SIMD_AVX512) return sga_prefix_eq_avx512(a, b, len);
    if (m == SGA_SIMD_AVX2)   return sga_prefix_eq_avx2(a, b, len);
#endif
    (void)m;
    return sga_prefix_eq_scalar(a, b, len);
}

size_t sga_count_mismatches(const uint8_t *a, const uint8_t *b, size_t len) {
    int m = sga_simd_get_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (m == SGA_SIMD_AVX512) return sga_count_mismatches_avx512(a, b, len);
    if (m == SGA_SIMD_AVX2)   return sga_count_mismatches_avx2(a, b, len);
#endif
    (void)m;
    return sga_count_mismatches_scalar(a, b, len);
}

size_t sga_mismatches_at_most(const uint8_t *a, const uint8_t *b, size_t len, size_t max_mm) {
    int m = sga_simd_get_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (m == SGA_SIMD_AVX512) return sga_mismatches_at_most_avx512(a, b, len, max_mm);
    if (m == SGA_SIMD_AVX2)   return sga_mismatches_at_most_avx2(a, b, len, max_mm);
#endif
    (void)m;
    return sga_mismatches_at_most_scalar(a, b, len, max_mm);
}

size_t sga_count_low_qual(const uint8_t *qual, size_t len, uint8_t cutoff_ascii) {
    int m = sga_simd_get_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (m == SGA_SIMD_AVX512) return sga_count_low_qual_avx512(qual, len, cutoff_ascii);
    if (m == SGA_SIMD_AVX2)   return sga_count_low_qual_avx2(qual, len, cutoff_ascii);
#endif
    (void)m;
    return sga_count_low_qual_scalar(qual, len, cutoff_ascii);
}
