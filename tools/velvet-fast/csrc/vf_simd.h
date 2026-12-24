#ifndef VF_SIMD_H
#define VF_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SIMD backend IDs */
#define VF_SIMD_AUTO   0
#define VF_SIMD_SCALAR 1
#define VF_SIMD_AVX2   2
#define VF_SIMD_AVX512 3

int vf_simd_resolve(int requested);
const char *vf_simd_name(int mode);

/* Encodes ASCII DNA bytes (A/C/G/T case-insensitive -> 0/1/2/3, other -> 4).
 * Returns number of valid bases (0..3). */
size_t vf_encode_dna_dispatch(const uint8_t *src, uint8_t *dst, size_t len, int mode);

size_t vf_encode_dna_scalar(const uint8_t *src, uint8_t *dst, size_t len);
#if defined(__x86_64__) || defined(_M_X64)
size_t vf_encode_dna_avx2(const uint8_t *src, uint8_t *dst, size_t len);
size_t vf_encode_dna_avx512(const uint8_t *src, uint8_t *dst, size_t len);
#endif

#ifdef __cplusplus
}
#endif

#endif
