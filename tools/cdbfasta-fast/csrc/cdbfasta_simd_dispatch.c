#include "cdbfasta_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static uint64_t xgetbv0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | (uint64_t)eax;
}

static uint32_t g_caps_cached = 0;
static int g_caps_init = 0;

uint32_t cdbfasta_simd_caps(void) {
    if (__atomic_load_n(&g_caps_init, __ATOMIC_ACQUIRE)) {
        return __atomic_load_n(&g_caps_cached, __ATOMIC_RELAXED);
    }
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7) {
        __atomic_store_n(&g_caps_cached, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_caps_init, 1, __ATOMIC_RELEASE);
        return 0;
    }
    __get_cpuid(1, &eax, &ebx, &ecx, &edx);
    int osxsave = (ecx & (1u << 27)) != 0;
    int avx = (ecx & (1u << 28)) != 0;
    if (!osxsave || !avx) {
        __atomic_store_n(&g_caps_cached, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_caps_init, 1, __ATOMIC_RELEASE);
        return 0;
    }
    uint64_t xcr0 = xgetbv0();
    if ((xcr0 & 0x6ull) != 0x6ull) {
        __atomic_store_n(&g_caps_cached, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_caps_init, 1, __ATOMIC_RELEASE);
        return 0;
    }
    uint32_t caps = 0;
    __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
    if (ebx & (1u << 5)) {
        caps |= CDBFASTA_CAP_AVX2;
    }
    if ((xcr0 & 0xe6ull) == 0xe6ull) {
        uint32_t need = (1u << 16) | (1u << 30) | (1u << 31); /* AVX512F | BW | VL */
        if ((ebx & need) == need) {
            caps |= CDBFASTA_CAP_AVX512;
        }
    }
    __atomic_store_n(&g_caps_cached, caps, __ATOMIC_RELAXED);
    __atomic_store_n(&g_caps_init, 1, __ATOMIC_RELEASE);
    return caps;
}
#else
uint32_t cdbfasta_simd_caps(void) {
    return 0;
}
#endif

static int resolve_mode(int simd_mode) {
    uint32_t caps = cdbfasta_simd_caps();
    if (simd_mode == CDBFASTA_SIMD_SCALAR) {
        return CDBFASTA_SIMD_SCALAR;
    }
    if (simd_mode == CDBFASTA_SIMD_AVX512 && (caps & CDBFASTA_CAP_AVX512)) {
        return CDBFASTA_SIMD_AVX512;
    }
    if (simd_mode == CDBFASTA_SIMD_AVX2 && (caps & CDBFASTA_CAP_AVX2)) {
        return CDBFASTA_SIMD_AVX2;
    }
    if (simd_mode == CDBFASTA_SIMD_AUTO) {
        if (caps & CDBFASTA_CAP_AVX512) {
            return CDBFASTA_SIMD_AVX512;
        }
        if (caps & CDBFASTA_CAP_AVX2) {
            return CDBFASTA_SIMD_AVX2;
        }
    }
    return CDBFASTA_SIMD_SCALAR;
}

size_t cdbfasta_scan_fasta_starts(
    const uint8_t *buf,
    size_t len,
    uint8_t delim,
    int check_zero,
    uint64_t base_off,
    uint64_t *out,
    size_t cap,
    int simd_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int m = resolve_mode(simd_mode);
    if (m == CDBFASTA_SIMD_AVX512) {
        return cdbfasta_scan_fasta_starts_avx512(buf, len, delim, check_zero, base_off, out, cap);
    }
    if (m == CDBFASTA_SIMD_AVX2) {
        return cdbfasta_scan_fasta_starts_avx2(buf, len, delim, check_zero, base_off, out, cap);
    }
#else
    (void)simd_mode;
#endif
    return cdbfasta_scan_fasta_starts_scalar(buf, len, delim, check_zero, base_off, out, cap);
}

size_t cdbfasta_scan_newlines(
    const uint8_t *buf,
    size_t len,
    uint64_t base_off,
    uint64_t *out,
    size_t cap,
    int simd_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int m = resolve_mode(simd_mode);
    if (m == CDBFASTA_SIMD_AVX512) {
        return cdbfasta_scan_newlines_avx512(buf, len, base_off, out, cap);
    }
    if (m == CDBFASTA_SIMD_AVX2) {
        return cdbfasta_scan_newlines_avx2(buf, len, base_off, out, cap);
    }
#else
    (void)simd_mode;
#endif
    return cdbfasta_scan_newlines_scalar(buf, len, base_off, out, cap);
}

size_t cdbfasta_find_byte(
    const uint8_t *buf,
    size_t len,
    uint8_t needle,
    int simd_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int m = resolve_mode(simd_mode);
    if (m == CDBFASTA_SIMD_AVX512) {
        return cdbfasta_find_byte_avx512(buf, len, needle);
    }
    if (m == CDBFASTA_SIMD_AVX2) {
        return cdbfasta_find_byte_avx2(buf, len, needle);
    }
#else
    (void)simd_mode;
#endif
    return cdbfasta_find_byte_scalar(buf, len, needle);
}

void cdbfasta_ascii_tolower(
    const uint8_t *src,
    uint8_t *dst,
    size_t len,
    int simd_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int m = resolve_mode(simd_mode);
    if (m == CDBFASTA_SIMD_AVX512) {
        cdbfasta_ascii_tolower_avx512(src, dst, len);
        return;
    }
    if (m == CDBFASTA_SIMD_AVX2) {
        cdbfasta_ascii_tolower_avx2(src, dst, len);
        return;
    }
#else
    (void)simd_mode;
#endif
    cdbfasta_ascii_tolower_scalar(src, dst, len);
}
