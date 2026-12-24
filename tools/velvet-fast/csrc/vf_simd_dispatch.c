#include "vf_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <stdint.h>

static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | (uint64_t)eax;
}

static int cpu_has_avx2(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    if ((ecx & (1u << 27)) == 0) return 0; /* OSXSAVE */
    if ((ecx & (1u << 28)) == 0) return 0; /* AVX */
    if ((read_xcr0() & 0x6u) != 0x6u) return 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    return (ebx & (1u << 5)) != 0; /* AVX2 */
}

static int cpu_has_avx512(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    if ((ecx & (1u << 27)) == 0) return 0; /* OSXSAVE */
    if ((ecx & (1u << 28)) == 0) return 0; /* AVX */
    if ((read_xcr0() & 0xE6u) != 0xE6u) return 0; /* XMM+YMM+opmask+ZMM */
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    int f  = (ebx & (1u << 16)) != 0;
    int bw = (ebx & (1u << 30)) != 0;
    int vl = (ebx & (1u << 31)) != 0;
    return f && bw && vl;
}
#endif

int vf_simd_resolve(int requested) {
#if defined(__x86_64__) || defined(_M_X64)
    if (requested == VF_SIMD_SCALAR) return VF_SIMD_SCALAR;
    if (requested == VF_SIMD_AVX2)   return cpu_has_avx2() ? VF_SIMD_AVX2 : VF_SIMD_SCALAR;
    if (requested == VF_SIMD_AVX512) return cpu_has_avx512() ? VF_SIMD_AVX512 : (cpu_has_avx2() ? VF_SIMD_AVX2 : VF_SIMD_SCALAR);
    if (cpu_has_avx512()) return VF_SIMD_AVX512;
    if (cpu_has_avx2())   return VF_SIMD_AVX2;
    return VF_SIMD_SCALAR;
#else
    (void)requested;
    return VF_SIMD_SCALAR;
#endif
}

const char *vf_simd_name(int mode) {
    switch (mode) {
        case VF_SIMD_AVX512: return "avx512";
        case VF_SIMD_AVX2:   return "avx2";
        default:             return "scalar";
    }
}

size_t vf_encode_dna_dispatch(const uint8_t *src, uint8_t *dst, size_t len, int mode) {
#if defined(__x86_64__) || defined(_M_X64)
    if (mode == VF_SIMD_AVX512) return vf_encode_dna_avx512(src, dst, len);
    if (mode == VF_SIMD_AVX2)   return vf_encode_dna_avx2(src, dst, len);
#else
    (void)mode;
#endif
    return vf_encode_dna_scalar(src, dst, len);
}
