#include "simd_kernels.h"

#if defined(__x86_64__)
#include <cpuid.h>

static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | (uint64_t)eax;
}
#endif

static int g_simd_level_cache = -1;

static int psipred_simd_detect_uncached(void) {
#if defined(__x86_64__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return PSIPRED_SIMD_SCALAR;
    }
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return PSIPRED_SIMD_SCALAR;
    }
    uint64_t xcr0 = read_xcr0();
    int os_avx = ((xcr0 & 0x6u) == 0x6u);
    int os_avx512 = ((xcr0 & 0xE6u) == 0xE6u);
    if (!os_avx) {
        return PSIPRED_SIMD_SCALAR;
    }
    unsigned int max_leaf = __get_cpuid_max(0, 0);
    if (max_leaf < 7) {
        return PSIPRED_SIMD_SCALAR;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx2 = (ebx & (1u << 5)) != 0;
    int has_avx512f = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;
    if (os_avx512 && has_avx512f && has_avx512bw && has_avx512vl) {
        return PSIPRED_SIMD_AVX512;
    }
    if (has_avx2) {
        return PSIPRED_SIMD_AVX2;
    }
#endif
    return PSIPRED_SIMD_SCALAR;
}

int psipred_simd_detect(void) {
    int cached = __atomic_load_n(&g_simd_level_cache, __ATOMIC_RELAXED);
    if (cached >= 0) {
        return cached;
    }
    int level = psipred_simd_detect_uncached();
    __atomic_store_n(&g_simd_level_cache, level, __ATOMIC_RELAXED);
    return level;
}

void psipred_stage1_tile(
    int simd_mode,
    float *x_tile,
    const float *w1,
    const float *b1,
    const float *w2,
    const float *b2,
    const float *w3,
    const float *b3,
    float *h1_tile,
    float *h2_tile,
    float *out_tile
) {
#if defined(__x86_64__)
    if (simd_mode == PSIPRED_SIMD_AVX512) {
        psipred_stage1_tile_avx512(x_tile, w1, b1, w2, b2, w3, b3, h1_tile, h2_tile, out_tile);
        return;
    }
    if (simd_mode == PSIPRED_SIMD_AVX2) {
        psipred_stage1_tile_avx2(x_tile, w1, b1, w2, b2, w3, b3, h1_tile, h2_tile, out_tile);
        return;
    }
#else
    (void)simd_mode;
#endif
    psipred_stage1_tile_scalar(x_tile, w1, b1, w2, b2, w3, b3, h1_tile, h2_tile, out_tile);
}

void psipred_stage1_batch(
    int simd_mode,
    int n_tiles,
    float *x_tiles,
    const float *w1,
    const float *b1,
    const float *w2,
    const float *b2,
    const float *w3,
    const float *b3,
    float *h1_tiles,
    float *h2_tile,
    float *out_tiles
) {
#if defined(__x86_64__)
    if (simd_mode == PSIPRED_SIMD_AVX512) {
        psipred_stage1_batch_avx512(
            n_tiles, x_tiles, w1, b1, w2, b2, w3, b3, h1_tiles, h2_tile, out_tiles);
        return;
    }
    if (simd_mode == PSIPRED_SIMD_AVX2) {
        psipred_stage1_batch_avx2(
            n_tiles, x_tiles, w1, b1, w2, b2, w3, b3, h1_tiles, h2_tile, out_tiles);
        return;
    }
#else
    (void)simd_mode;
#endif
    psipred_stage1_batch_scalar(
        n_tiles, x_tiles, w1, b1, w2, b2, w3, b3, h1_tiles, h2_tile, out_tiles);
}

void psipred_stage2_tile(
    int simd_mode,
    const float *x_tile,
    const float *w1,
    const float *b1,
    const float *w2,
    const float *b2,
    float *h_tile,
    float *out_tile
) {
#if defined(__x86_64__)
    if (simd_mode == PSIPRED_SIMD_AVX512) {
        psipred_stage2_tile_avx512(x_tile, w1, b1, w2, b2, h_tile, out_tile);
        return;
    }
    if (simd_mode == PSIPRED_SIMD_AVX2) {
        psipred_stage2_tile_avx2(x_tile, w1, b1, w2, b2, h_tile, out_tile);
        return;
    }
#else
    (void)simd_mode;
#endif
    psipred_stage2_tile_scalar(x_tile, w1, b1, w2, b2, h_tile, out_tile);
}
