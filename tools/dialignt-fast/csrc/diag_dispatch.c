#include "diag_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

int32_t dialignt_simd_detect(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return DIALIGNT_SIMD_SCALAR;
    }
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return DIALIGNT_SIMD_SCALAR;
    }
    uint64_t xcr0 = read_xcr0();
    int ymm_enabled = (xcr0 & 0x6u) == 0x6u;
    if (!ymm_enabled) {
        return DIALIGNT_SIMD_SCALAR;
    }
    unsigned int max_leaf = __get_cpuid_max(0, 0);
    if (max_leaf < 7) {
        return DIALIGNT_SIMD_SCALAR;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx2 = (ebx & (1u << 5)) != 0;
    int zmm_enabled = (xcr0 & 0xE6u) == 0xE6u;
    int has_avx512f = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;
    if (zmm_enabled && has_avx512f && has_avx512bw && has_avx512vl) {
        return DIALIGNT_SIMD_AVX512;
    }
    if (has_avx2) {
        return DIALIGNT_SIMD_AVX2;
    }
    return DIALIGNT_SIMD_SCALAR;
}
#else
int32_t dialignt_simd_detect(void) {
    return DIALIGNT_SIMD_SCALAR;
}
#endif

int32_t dialignt_simd_resolve(int32_t requested) {
    int32_t avail = dialignt_simd_detect();
    if (requested == DIALIGNT_SIMD_AUTO) {
        return avail;
    }
    if (requested == DIALIGNT_SIMD_SCALAR) {
        return DIALIGNT_SIMD_SCALAR;
    }
    if (requested == DIALIGNT_SIMD_AVX2) {
        return (avail >= DIALIGNT_SIMD_AVX2) ? DIALIGNT_SIMD_AVX2 : DIALIGNT_SIMD_SCALAR;
    }
    if (requested == DIALIGNT_SIMD_AVX512) {
        if (avail >= DIALIGNT_SIMD_AVX512) return DIALIGNT_SIMD_AVX512;
        if (avail >= DIALIGNT_SIMD_AVX2) return DIALIGNT_SIMD_AVX2;
        return DIALIGNT_SIMD_SCALAR;
    }
    return avail;
}

size_t dialignt_scan_pair_dispatch(
    int32_t simd_mode,
    const uint8_t *seq_a,
    size_t la,
    const uint8_t *seq_b,
    size_t lb,
    const DiagPairConfig *cfg,
    uint8_t *scratch_u8,
    int32_t *scratch_i32,
    DiagRawFrag *out_buf,
    size_t out_cap)
{
    int32_t mode = dialignt_simd_resolve(simd_mode);
#if defined(__x86_64__) || defined(_M_X64)
    if (mode == DIALIGNT_SIMD_AVX512) {
        return dialignt_scan_pair_avx512(seq_a, la, seq_b, lb, cfg, scratch_u8, scratch_i32, out_buf, out_cap);
    }
    if (mode == DIALIGNT_SIMD_AVX2) {
        return dialignt_scan_pair_avx2(seq_a, la, seq_b, lb, cfg, scratch_u8, scratch_i32, out_buf, out_cap);
    }
#endif
    (void)mode;
    return dialignt_scan_pair_scalar(seq_a, la, seq_b, lb, cfg, scratch_u8, scratch_i32, out_buf, out_cap);
}
