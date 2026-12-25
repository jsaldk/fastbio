#include "makeblastdb_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static uint64_t xgetbv0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | (uint64_t)eax;
}

static uint32_t g_mbdb_caps_cache = 0;

uint32_t mbdb_simd_caps(void) {
    uint32_t cached = __atomic_load_n(&g_mbdb_caps_cache, __ATOMIC_RELAXED);
    if (cached != 0) {
        return cached & ~0x80000000u;
    }
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    uint32_t caps = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) && eax >= 7) {
        __get_cpuid(1, &eax, &ebx, &ecx, &edx);
        int osxsave = (ecx & (1u << 27)) != 0;
        int avx = (ecx & (1u << 28)) != 0;
        if (osxsave && avx) {
            uint64_t xcr0 = xgetbv0();
            if ((xcr0 & 0x6ull) == 0x6ull) {
                __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
                if (ebx & (1u << 5)) {
                    caps |= MBDB_CAP_AVX2;
                }
                if ((xcr0 & 0xe6ull) == 0xe6ull) {
                    uint32_t need = (1u << 16) | (1u << 30) | (1u << 31); /* AVX512F | BW | VL */
                    if ((ebx & need) == need) {
                        caps |= MBDB_CAP_AVX512;
                    }
                }
            }
        }
    }
    __atomic_store_n(&g_mbdb_caps_cache, caps | 0x80000000u, __ATOMIC_RELAXED);
    return caps;
}
#else
uint32_t mbdb_simd_caps(void) {
    return 0;
}
#endif

static int resolve_mode(int simd_mode) {
    uint32_t caps = mbdb_simd_caps();
    if (simd_mode == MBDB_SIMD_SCALAR) {
        return MBDB_SIMD_SCALAR;
    }
    if (simd_mode == MBDB_SIMD_AVX512 && (caps & MBDB_CAP_AVX512)) {
        return MBDB_SIMD_AVX512;
    }
    if (simd_mode == MBDB_SIMD_AVX2 && (caps & MBDB_CAP_AVX2)) {
        return MBDB_SIMD_AVX2;
    }
    if (simd_mode == MBDB_SIMD_AUTO) {
        if (caps & MBDB_CAP_AVX512) {
            return MBDB_SIMD_AVX512;
        }
        if (caps & MBDB_CAP_AVX2) {
            return MBDB_SIMD_AVX2;
        }
    }
    return MBDB_SIMD_SCALAR;
}

size_t mbdb_scan_fasta_starts(
    const uint8_t *buf, size_t len, int check_zero,
    uint64_t base_off, uint64_t *out, size_t cap, int simd_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int m = resolve_mode(simd_mode);
    if (m == MBDB_SIMD_AVX512) {
        return mbdb_scan_fasta_starts_avx512(buf, len, check_zero, base_off, out, cap);
    }
    if (m == MBDB_SIMD_AVX2) {
        return mbdb_scan_fasta_starts_avx2(buf, len, check_zero, base_off, out, cap);
    }
#else
    (void)simd_mode;
#endif
    return mbdb_scan_fasta_starts_scalar(buf, len, check_zero, base_off, out, cap);
}

size_t mbdb_encode_prot_strip(
    const uint8_t *src, size_t len, uint8_t *dst,
    uint8_t *invalid_char_out, int simd_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int m = resolve_mode(simd_mode);
    if (m == MBDB_SIMD_AVX512) {
        return mbdb_encode_prot_strip_avx512(src, len, dst, invalid_char_out);
    }
    if (m == MBDB_SIMD_AVX2) {
        return mbdb_encode_prot_strip_avx2(src, len, dst, invalid_char_out);
    }
#else
    (void)simd_mode;
#endif
    return mbdb_encode_prot_strip_scalar(src, len, dst, invalid_char_out);
}

int mbdb_pack_nucl_pure_acgt(
    const uint8_t *src, size_t len, uint8_t *dst_2na,
    size_t *out_nbases, uint8_t *invalid_char_out, int simd_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int m = resolve_mode(simd_mode);
    if (m == MBDB_SIMD_AVX512) {
        return mbdb_pack_nucl_pure_acgt_avx512(src, len, dst_2na, out_nbases, invalid_char_out);
    }
    if (m == MBDB_SIMD_AVX2) {
        return mbdb_pack_nucl_pure_acgt_avx2(src, len, dst_2na, out_nbases, invalid_char_out);
    }
#else
    (void)simd_mode;
#endif
    return mbdb_pack_nucl_pure_acgt_scalar(src, len, dst_2na, out_nbases, invalid_char_out);
}

size_t mbdb_encode_nucl_4na_strip(
    const uint8_t *src, size_t len, uint8_t *dst,
    uint8_t *invalid_char_out, int simd_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int m = resolve_mode(simd_mode);
    if (m == MBDB_SIMD_AVX512) {
        return mbdb_encode_nucl_4na_strip_avx512(src, len, dst, invalid_char_out);
    }
    if (m == MBDB_SIMD_AVX2) {
        return mbdb_encode_nucl_4na_strip_avx2(src, len, dst, invalid_char_out);
    }
#else
    (void)simd_mode;
#endif
    return mbdb_encode_nucl_4na_strip_scalar(src, len, dst, invalid_char_out);
}

void mbdb_decode_prot_ncbistdaa(
    const uint8_t *src, size_t len, uint8_t *dst, int simd_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int m = resolve_mode(simd_mode);
    if (m == MBDB_SIMD_AVX512) {
        mbdb_decode_prot_ncbistdaa_avx512(src, len, dst);
        return;
    }
    if (m == MBDB_SIMD_AVX2) {
        mbdb_decode_prot_ncbistdaa_avx2(src, len, dst);
        return;
    }
#else
    (void)simd_mode;
#endif
    mbdb_decode_prot_ncbistdaa_scalar(src, len, dst);
}

void mbdb_decode_nucl_2na(
    const uint8_t *src_2na, size_t n_bases, uint8_t *dst, int simd_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int m = resolve_mode(simd_mode);
    if (m == MBDB_SIMD_AVX512) {
        mbdb_decode_nucl_2na_avx512(src_2na, n_bases, dst);
        return;
    }
    if (m == MBDB_SIMD_AVX2) {
        mbdb_decode_nucl_2na_avx2(src_2na, n_bases, dst);
        return;
    }
#else
    (void)simd_mode;
#endif
    mbdb_decode_nucl_2na_scalar(src_2na, n_bases, dst);
}

void mbdb_revcomp_iupac(
    const uint8_t *src, uint8_t *dst, size_t len, int simd_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int m = resolve_mode(simd_mode);
    if (m == MBDB_SIMD_AVX512) {
        mbdb_revcomp_iupac_avx512(src, dst, len);
        return;
    }
    if (m == MBDB_SIMD_AVX2) {
        mbdb_revcomp_iupac_avx2(src, dst, len);
        return;
    }
#else
    (void)simd_mode;
#endif
    mbdb_revcomp_iupac_scalar(src, dst, len);
}
