#include "gatk_pairhmm_simd.h"

int gatk_phmm_has_avx2(void) {
#if defined(__x86_64__) || defined(_M_X64)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return 0;
#endif
}

int gatk_phmm_has_avx512(void) {
#if defined(__x86_64__) || defined(_M_X64)
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl");
#else
    return 0;
#endif
}

int gatk_phmm_detect_simd(void) {
    if (gatk_phmm_has_avx512()) {
        return GATK_PHMM_SIMD_AVX512;
    }
    if (gatk_phmm_has_avx2()) {
        return GATK_PHMM_SIMD_AVX2;
    }
    return GATK_PHMM_SIMD_SCALAR;
}

const char *gatk_phmm_simd_name(int mode) {
    switch (mode) {
        case GATK_PHMM_SIMD_AVX512: return "avx512";
        case GATK_PHMM_SIMD_AVX2:   return "avx2";
        default:                    return "scalar";
    }
}

void gatk_phmm_dispatch_batch(
    int mode,
    const gatk_phmm_read_t *read,
    const uint8_t *const *haps,
    const size_t *hap_lens,
    size_t num_haps,
    float *out_raw,
    uint8_t *out_fallback,
    float *scratch_f32,
    uint8_t *scratch_hap
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (mode == GATK_PHMM_SIMD_AVX512 && gatk_phmm_has_avx512()) {
        gatk_phmm_avx512_batch(
            read, haps, hap_lens, num_haps, out_raw, out_fallback, scratch_f32, scratch_hap
        );
        return;
    }
    if (mode == GATK_PHMM_SIMD_AVX2 && gatk_phmm_has_avx2()) {
        gatk_phmm_avx2_batch(
            read, haps, hap_lens, num_haps, out_raw, out_fallback, scratch_f32, scratch_hap
        );
        return;
    }
#else
    (void)mode;
    (void)scratch_f32;
    (void)scratch_hap;
#endif
    gatk_phmm_scalar_batch(read, haps, hap_lens, num_haps, out_raw, out_fallback);
}
