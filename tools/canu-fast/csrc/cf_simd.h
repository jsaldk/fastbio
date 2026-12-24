#ifndef CF_SIMD_H
#define CF_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CfSimdLevel {
    CF_SIMD_SCALAR = 0,
    CF_SIMD_AVX2   = 1,
    CF_SIMD_AVX512 = 2
} CfSimdLevel;

typedef struct CfSimdOps {
    CfSimdLevel level;
    const char *name;
    void (*encode_acgt)(const uint8_t *src, uint8_t *dst, size_t len);
    uint32_t (*sorted_u64_intersect)(const uint64_t *a, size_t na, const uint64_t *b, size_t nb);
    size_t (*count_matches_u8)(const uint8_t *a, const uint8_t *b, size_t len);
    uint32_t (*revcomp_2bit)(const uint8_t *src, uint8_t *dst, size_t len);
} CfSimdOps;

const CfSimdOps *cf_simd_ops_scalar(void);
const CfSimdOps *cf_simd_ops_avx2(void);
const CfSimdOps *cf_simd_ops_avx512(void);

int cf_cpu_has_avx2(void);
int cf_cpu_has_avx512(void);

/* Select backend: 0=auto, 1=scalar, 2=avx2, 3=avx512. Falls back safely if unsupported. */
const CfSimdOps *cf_simd_select(int requested);

/* Convenience C entry points dispatched via selected backend */
const char *cf_simd_backend_name(int requested);
void cf_simd_encode_acgt(int requested, const uint8_t *src, uint8_t *dst, size_t len);
uint32_t cf_simd_sorted_u64_intersect(int requested, const uint64_t *a, size_t na, const uint64_t *b, size_t nb);
size_t cf_simd_count_matches_u8(int requested, const uint8_t *a, const uint8_t *b, size_t len);
uint32_t cf_simd_revcomp_2bit(int requested, const uint8_t *src, uint8_t *dst, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* CF_SIMD_H */
