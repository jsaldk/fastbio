#include "cf_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static uint64_t cf_xgetbv0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

int cf_cpu_has_avx2(void) {
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_max(0, NULL) < 7) return 0;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    if ((ecx & (1u << 27)) == 0 || (ecx & (1u << 28)) == 0) return 0;
    if ((cf_xgetbv0() & 0x6u) != 0x6u) return 0;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & (1u << 5)) != 0; /* AVX2 */
}

int cf_cpu_has_avx512(void) {
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_max(0, NULL) < 7) return 0;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    if ((ecx & (1u << 27)) == 0 || (ecx & (1u << 28)) == 0) return 0;
    if ((cf_xgetbv0() & 0xE6u) != 0xE6u) return 0; /* XMM+YMM+OPMASK+ZMM */
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    /* AVX512F | AVX512BW | AVX512VL */
    const unsigned int need = (1u << 16) | (1u << 30) | (1u << 31);
    return (ebx & need) == need;
}

const CfSimdOps *cf_simd_select(int requested) {
    if (requested == 1) return cf_simd_ops_scalar();
    if (requested == 2) return cf_cpu_has_avx2() ? cf_simd_ops_avx2() : cf_simd_ops_scalar();
    if (requested == 3) {
        if (cf_cpu_has_avx512()) return cf_simd_ops_avx512();
        if (cf_cpu_has_avx2()) return cf_simd_ops_avx2();
        return cf_simd_ops_scalar();
    }
    if (cf_cpu_has_avx512()) return cf_simd_ops_avx512();
    if (cf_cpu_has_avx2()) return cf_simd_ops_avx2();
    return cf_simd_ops_scalar();
}
#else
int cf_cpu_has_avx2(void) { return 0; }
int cf_cpu_has_avx512(void) { return 0; }
const CfSimdOps *cf_simd_select(int requested) {
    (void)requested;
    return cf_simd_ops_scalar();
}
#endif

const char *cf_simd_backend_name(int requested) {
    return cf_simd_select(requested)->name;
}

void cf_simd_encode_acgt(int requested, const uint8_t *src, uint8_t *dst, size_t len) {
    cf_simd_select(requested)->encode_acgt(src, dst, len);
}

uint32_t cf_simd_sorted_u64_intersect(int requested, const uint64_t *a, size_t na, const uint64_t *b, size_t nb) {
    return cf_simd_select(requested)->sorted_u64_intersect(a, na, b, nb);
}

size_t cf_simd_count_matches_u8(int requested, const uint8_t *a, const uint8_t *b, size_t len) {
    return cf_simd_select(requested)->count_matches_u8(a, b, len);
}

uint32_t cf_simd_revcomp_2bit(int requested, const uint8_t *src, uint8_t *dst, size_t len) {
    return cf_simd_select(requested)->revcomp_2bit(src, dst, len);
}
