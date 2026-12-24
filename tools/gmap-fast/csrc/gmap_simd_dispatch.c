#include "gmap_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static int cpu_has_avx2(void) {
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    if ((ecx & (1u << 27)) == 0 || (ecx & (1u << 28)) == 0) return 0;
    uint64_t xcr0 = read_xcr0();
    if ((xcr0 & 0x6u) != 0x6u) return 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    return (ebx & (1u << 5)) != 0;
}

static int cpu_has_avx512(void) {
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    if ((ecx & (1u << 27)) == 0 || (ecx & (1u << 28)) == 0) return 0;
    uint64_t xcr0 = read_xcr0();
    if ((xcr0 & 0xE6u) != 0xE6u) return 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    int f = (ebx & (1u << 16)) != 0;
    int bw = (ebx & (1u << 30)) != 0;
    int vl = (ebx & (1u << 31)) != 0;
    return f && bw && vl;
}
#endif

static int g_active_tier = GMAP_SIMD_SCALAR;
static int g_initialized = 0;

static uint32_t (*g_count_mm)(const uint8_t *, const uint8_t *, size_t) =
    gmap_count_mismatches_scalar;
static uint32_t (*g_count_mm_cap)(const uint8_t *, const uint8_t *, size_t, uint32_t) =
    gmap_count_mismatches_capped_scalar;
static void (*g_prefix_m)(const uint8_t *, const uint8_t *, size_t, uint32_t *) =
    gmap_prefix_matches_scalar;
static void (*g_suffix_m)(const uint8_t *, const uint8_t *, size_t, uint32_t *) =
    gmap_suffix_matches_scalar;

int gmap_simd_init(int requested_tier) {
    int chosen = GMAP_SIMD_SCALAR;

#if defined(__x86_64__) || defined(_M_X64)
    int has_avx512 = cpu_has_avx512();
    int has_avx2 = cpu_has_avx2();

    if (requested_tier == GMAP_SIMD_AUTO) {
        if (has_avx512) chosen = GMAP_SIMD_AVX512;
        else if (has_avx2) chosen = GMAP_SIMD_AVX2;
        else chosen = GMAP_SIMD_SCALAR;
    } else if (requested_tier == GMAP_SIMD_AVX512) {
        chosen = has_avx512 ? GMAP_SIMD_AVX512 : (has_avx2 ? GMAP_SIMD_AVX2 : GMAP_SIMD_SCALAR);
    } else if (requested_tier == GMAP_SIMD_AVX2) {
        chosen = has_avx2 ? GMAP_SIMD_AVX2 : GMAP_SIMD_SCALAR;
    } else {
        chosen = GMAP_SIMD_SCALAR;
    }

    if (chosen == GMAP_SIMD_AVX512) {
        g_count_mm = gmap_count_mismatches_avx512;
        g_count_mm_cap = gmap_count_mismatches_capped_avx512;
        g_prefix_m = gmap_prefix_matches_avx512;
        g_suffix_m = gmap_suffix_matches_avx512;
    } else if (chosen == GMAP_SIMD_AVX2) {
        g_count_mm = gmap_count_mismatches_avx2;
        g_count_mm_cap = gmap_count_mismatches_capped_avx2;
        g_prefix_m = gmap_prefix_matches_avx2;
        g_suffix_m = gmap_suffix_matches_avx2;
    } else {
        g_count_mm = gmap_count_mismatches_scalar;
        g_count_mm_cap = gmap_count_mismatches_capped_scalar;
        g_prefix_m = gmap_prefix_matches_scalar;
        g_suffix_m = gmap_suffix_matches_scalar;
    }
#else
    (void)requested_tier;
    chosen = GMAP_SIMD_SCALAR;
#endif

    g_active_tier = chosen;
    g_initialized = 1;
    return chosen;
}

int gmap_simd_active_tier(void) {
    if (!g_initialized) gmap_simd_init(GMAP_SIMD_AUTO);
    return g_active_tier;
}

const char *gmap_simd_tier_name(int tier) {
    switch (tier) {
        case GMAP_SIMD_AVX512: return "avx512";
        case GMAP_SIMD_AVX2: return "avx2";
        case GMAP_SIMD_SCALAR: return "scalar";
        default: return "auto";
    }
}

uint32_t gmap_count_mismatches(const uint8_t *q, const uint8_t *r, size_t len) {
    if (!g_initialized) gmap_simd_init(GMAP_SIMD_AUTO);
    return g_count_mm(q, r, len);
}

uint32_t gmap_count_mismatches_capped(
    const uint8_t *q, const uint8_t *r, size_t len, uint32_t max_mm) {
    if (!g_initialized) gmap_simd_init(GMAP_SIMD_AUTO);
    return g_count_mm_cap(q, r, len, max_mm);
}

void gmap_prefix_matches(
    const uint8_t *q, const uint8_t *left_ref, size_t len, uint32_t *pref) {
    if (!g_initialized) gmap_simd_init(GMAP_SIMD_AUTO);
    g_prefix_m(q, left_ref, len, pref);
}

void gmap_suffix_matches(
    const uint8_t *q, const uint8_t *right_ref, size_t len, uint32_t *suff) {
    if (!g_initialized) gmap_simd_init(GMAP_SIMD_AUTO);
    g_suffix_m(q, right_ref, len, suff);
}

void gmap_batch_match_score(
    const uint8_t *q,
    size_t q_len,
    const uint8_t *genome,
    size_t genome_len,
    const uint32_t *offsets,
    size_t n_offsets,
    uint32_t max_mm,
    uint32_t *out_mm) {
    if (!g_initialized) gmap_simd_init(GMAP_SIMD_AUTO);
    for (size_t i = 0; i < n_offsets; i++) {
        size_t off = (size_t)offsets[i];
        if (off + q_len > genome_len) {
            out_mm[i] = max_mm + 1u;
        } else {
            out_mm[i] = g_count_mm_cap(q, genome + off, q_len, max_mm);
        }
    }
}
