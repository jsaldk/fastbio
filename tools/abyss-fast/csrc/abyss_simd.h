#ifndef ABYSS_SIMD_H
#define ABYSS_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ABYSS_SIMD_AUTO   0
#define ABYSS_SIMD_SCALAR 1
#define ABYSS_SIMD_AVX2   2
#define ABYSS_SIMD_AVX512 3

/* Encode ASCII DNA bytes into {A:0, C:1, G:2, T/U:3, other:4}. */
void abyss_encode_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void abyss_encode_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void abyss_encode_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len);

/* Reverse-complement encoded bytes {0..3 -> 3-x, 4 -> 4}. */
void abyss_revcomp_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void abyss_revcomp_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void abyss_revcomp_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len);

/* Runtime dispatch controls. */
int  abyss_simd_detect(void);
void abyss_simd_set_mode(int mode);
int  abyss_simd_get_mode(void);
const char *abyss_simd_name(int mode);

void abyss_encode_2bit(const uint8_t *src, uint8_t *dst, size_t len);
void abyss_revcomp_2bit(const uint8_t *src, uint8_t *dst, size_t len);

/* Deterministic 64-bit mixing hash for canonical k-mer words. */
uint64_t abyss_hash_kmer_u64(uint64_t x);

#ifdef __cplusplus
}
#endif

#endif
