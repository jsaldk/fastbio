#include "fastani_simd.h"

#if defined(__x86_64__)
#include <cpuid.h>
#include <stdatomic.h>

static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t detect_x86_simd(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7) {
        return 0;
    }
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return 0;
    }
    /* Check OSXSAVE (ecx bit 27) and AVX (ecx bit 28) */
    if (((ecx >> 27) & 1u) == 0 || ((ecx >> 28) & 1u) == 0) {
        return 0;
    }
    uint64_t xcr0 = read_xcr0();
    /* XMM (bit 1) and YMM (bit 2) must be enabled by OS */
    if ((xcr0 & 0x6ULL) != 0x6ULL) {
        return 0;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    uint32_t has_avx2 = (ebx >> 5) & 1u;
    if (!has_avx2) {
        return 0;
    }
    /* Check AVX-512F (16), DQ (17), BW (30), VL (31) + ZMM OS state (bits 5,6,7) */
    uint32_t avx512_mask = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    if ((ebx & avx512_mask) == avx512_mask && (xcr0 & 0xE6ULL) == 0xE6ULL) {
        return 2;
    }
    return 1;
}

static atomic_int g_simd_level = -1;

uint32_t fastani_simd_level(void) {
    int lvl = atomic_load_explicit(&g_simd_level, memory_order_relaxed);
    if (lvl < 0) {
        lvl = (int)detect_x86_simd();
        atomic_store_explicit(&g_simd_level, lvl, memory_order_relaxed);
    }
    return (uint32_t)lvl;
}

size_t fastani_prep_seq(
    const uint8_t *src, size_t len,
    uint8_t *fwd_upper, uint8_t *rc_upper, uint8_t *is_bad) {
    uint32_t lvl = fastani_simd_level();
    if (lvl >= 2) {
        return fastani_prep_seq_avx512(src, len, fwd_upper, rc_upper, is_bad);
    }
    if (lvl >= 1) {
        return fastani_prep_seq_avx2(src, len, fwd_upper, rc_upper, is_bad);
    }
    return fastani_prep_seq_scalar(src, len, fwd_upper, rc_upper, is_bad);
}

void fastani_hash_kmers(
    const uint8_t *fwd_upper, const uint8_t *rc_upper,
    size_t len, uint32_t k, uint32_t *out_hashes) {
    uint32_t lvl = fastani_simd_level();
    if (lvl >= 2) {
        fastani_hash_kmers_avx512(fwd_upper, rc_upper, len, k, out_hashes);
        return;
    }
    if (lvl >= 1) {
        fastani_hash_kmers_avx2(fwd_upper, rc_upper, len, k, out_hashes);
        return;
    }
    fastani_hash_kmers_scalar(fwd_upper, rc_upper, len, k, out_hashes);
}

#else

uint32_t fastani_simd_level(void) {
    return 0;
}

size_t fastani_prep_seq(
    const uint8_t *src, size_t len,
    uint8_t *fwd_upper, uint8_t *rc_upper, uint8_t *is_bad) {
    return fastani_prep_seq_scalar(src, len, fwd_upper, rc_upper, is_bad);
}

void fastani_hash_kmers(
    const uint8_t *fwd_upper, const uint8_t *rc_upper,
    size_t len, uint32_t k, uint32_t *out_hashes) {
    fastani_hash_kmers_scalar(fwd_upper, rc_upper, len, k, out_hashes);
}

#endif
