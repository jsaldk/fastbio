#ifndef GATK_PAIRHMM_SIMD_H
#define GATK_PAIRHMM_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GATK_PHMM_SIMD_SCALAR 0
#define GATK_PHMM_SIMD_AVX2   1
#define GATK_PHMM_SIMD_AVX512 2

#define GATK_PHMM_INITIAL_CONSTANT_F32 1.329227995784916e36f
#define GATK_PHMM_MIN_ACCEPTED_F32     1.0e-28f
#define GATK_PHMM_MAX_ACCEPTED_F32     1.0e37f

typedef struct {
    const uint8_t *bases;
    const float *match_emit;
    const float *mismatch_emit;
    const float *m2m;
    const float *m2i;
    const float *m2d;
    const float *i2m;
    const float *i2i;
    const float *d2m;
    const float *d2d;
    size_t len;
} gatk_phmm_read_t;

int gatk_phmm_detect_simd(void);
int gatk_phmm_has_avx2(void);
int gatk_phmm_has_avx512(void);
const char *gatk_phmm_simd_name(int mode);

void gatk_phmm_scalar_batch(
    const gatk_phmm_read_t *read,
    const uint8_t *const *haps,
    const size_t *hap_lens,
    size_t num_haps,
    float *out_raw,
    uint8_t *out_fallback
);

void gatk_phmm_avx2_batch(
    const gatk_phmm_read_t *read,
    const uint8_t *const *haps,
    const size_t *hap_lens,
    size_t num_haps,
    float *out_raw,
    uint8_t *out_fallback,
    float *scratch_f32,
    uint8_t *scratch_hap
);

void gatk_phmm_avx512_batch(
    const gatk_phmm_read_t *read,
    const uint8_t *const *haps,
    const size_t *hap_lens,
    size_t num_haps,
    float *out_raw,
    uint8_t *out_fallback,
    float *scratch_f32,
    uint8_t *scratch_hap
);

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
);

#ifdef __cplusplus
}
#endif

#endif
