#include "bwt1_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

static int g_simd_level = -1;

int bwt1_simd_detect(void) {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid_max(0, NULL)) {
        return BWT1_SIMD_SCALAR;
    }
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    int osxsave = (ecx & (1u << 27)) != 0;
    int avx = (ecx & (1u << 28)) != 0;
    if (!osxsave || !avx) {
        return BWT1_SIMD_SCALAR;
    }
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    int ymm_ok = (xcr0_lo & 0x6u) == 0x6u;
    int zmm_ok = (xcr0_lo & 0xE6u) == 0xE6u;
    if (!ymm_ok) {
        return BWT1_SIMD_SCALAR;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx2 = (ebx & (1u << 5)) != 0;
    int has_avx512f  = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;
    if (zmm_ok && has_avx512f && has_avx512bw && has_avx512vl) {
        return BWT1_SIMD_AVX512;
    }
    if (has_avx2) {
        return BWT1_SIMD_AVX2;
    }
#endif
    return BWT1_SIMD_SCALAR;
}

static inline int current_level(void) {
    int lvl = g_simd_level;
    if (lvl < 0) {
        lvl = bwt1_simd_detect();
        g_simd_level = lvl;
    }
    return lvl;
}

void bwt1_simd_set_level(int level) {
    int max_lvl = bwt1_simd_detect();
    if (level < 0) {
        g_simd_level = max_lvl;
    } else if (level > max_lvl) {
        g_simd_level = max_lvl;
    } else {
        g_simd_level = level;
    }
}

int bwt1_simd_get_level(void) {
    return current_level();
}

uint32_t bwt1_simd_encode_dna(const uint8_t *src, uint8_t *dst, size_t len) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = current_level();
    if (lvl >= BWT1_SIMD_AVX512) return bwt1_encode_dna_avx512(src, dst, len);
    if (lvl >= BWT1_SIMD_AVX2)   return bwt1_encode_dna_avx2(src, dst, len);
#endif
    return bwt1_encode_dna_scalar(src, dst, len);
}

void bwt1_simd_revcomp_codes(const uint8_t *src, uint8_t *dst, size_t len) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = current_level();
    if (lvl >= BWT1_SIMD_AVX512) { bwt1_revcomp_codes_avx512(src, dst, len); return; }
    if (lvl >= BWT1_SIMD_AVX2)   { bwt1_revcomp_codes_avx2(src, dst, len); return; }
#endif
    bwt1_revcomp_codes_scalar(src, dst, len);
}

void bwt1_simd_unpack_ref(const uint8_t *packed, uint32_t start_off, uint32_t len, uint8_t *dst) {
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = current_level();
    if (lvl >= BWT1_SIMD_AVX512) { bwt1_unpack_ref_avx512(packed, start_off, len, dst); return; }
    if (lvl >= BWT1_SIMD_AVX2)   { bwt1_unpack_ref_avx2(packed, start_off, len, dst); return; }
#endif
    bwt1_unpack_ref_scalar(packed, start_off, len, dst);
}

void bwt1_simd_verify_unpacked(
    const uint8_t *read_codes,
    const uint8_t *read_quals,
    const uint8_t *ref_codes,
    uint32_t len,
    uint32_t seed_start,
    uint32_t seed_end,
    uint32_t *out_seed_mms,
    uint32_t *out_total_mms,
    uint32_t *out_qual_sum)
{
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = current_level();
    if (lvl >= BWT1_SIMD_AVX512) {
        bwt1_verify_unpacked_avx512(read_codes, read_quals, ref_codes, len, seed_start, seed_end,
                                    out_seed_mms, out_total_mms, out_qual_sum);
        return;
    }
    if (lvl >= BWT1_SIMD_AVX2) {
        bwt1_verify_unpacked_avx2(read_codes, read_quals, ref_codes, len, seed_start, seed_end,
                                  out_seed_mms, out_total_mms, out_qual_sum);
        return;
    }
#endif
    bwt1_verify_unpacked_scalar(read_codes, read_quals, ref_codes, len, seed_start, seed_end,
                                out_seed_mms, out_total_mms, out_qual_sum);
}
