#include "jellyfish_simd.h"

#include <stdatomic.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | (uint64_t)eax;
}
#endif

static atomic_int g_simd_mode = -1;

int jf_simd_detect(void) {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return 0;
    }
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return 0;
    }
    uint64_t xcr0 = read_xcr0();
    if ((xcr0 & 0x6ULL) != 0x6ULL) {
        return 0;
    }

    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf < 7) {
        return 0;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx2 = (ebx & (1u << 5)) != 0;
    int has_avx512f = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;
    int os_avx512 = (xcr0 & 0xE6ULL) == 0xE6ULL;

    if (os_avx512 && has_avx512f && has_avx512bw && has_avx512vl) {
        return 2;
    }
    if (has_avx2) {
        return 1;
    }
    return 0;
#else
    return 0;
#endif
}

int jf_simd_set_mode(int mode) {
    int hw = jf_simd_detect();
    if (mode < 0) {
        atomic_store_explicit(&g_simd_mode, hw, memory_order_relaxed);
        return hw;
    }
    if (mode > hw) {
        return -1;
    }
    atomic_store_explicit(&g_simd_mode, mode, memory_order_relaxed);
    return mode;
}

int jf_simd_active_mode(void) {
    int m = atomic_load_explicit(&g_simd_mode, memory_order_relaxed);
    if (m < 0) {
        m = jf_simd_detect();
        atomic_store_explicit(&g_simd_mode, m, memory_order_relaxed);
    }
    return m;
}

size_t jf_extract_kmers(const uint8_t *seq,
                        const uint8_t *qual,
                        size_t len,
                        uint8_t min_qual,
                        int k,
                        int canonical,
                        JfKmerState *state,
                        uint64_t *out_kmers) {
    if (len == 0 || k < 1 || k > 31) {
        return 0;
    }
    int mode = jf_simd_active_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (mode == 2) {
        return jf_extract_kmers_avx512(seq, qual, len, min_qual, k, canonical, state, out_kmers);
    }
    if (mode == 1) {
        return jf_extract_kmers_avx2(seq, qual, len, min_qual, k, canonical, state, out_kmers);
    }
#else
    (void)mode;
#endif
    return jf_extract_kmers_scalar(seq, qual, len, min_qual, k, canonical, state, out_kmers);
}
