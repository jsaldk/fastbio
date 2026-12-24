#ifndef IDBA_SIMD_H
#define IDBA_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IDBA_SIMD_AUTO   0
#define IDBA_SIMD_SCALAR 1
#define IDBA_SIMD_AVX2   2
#define IDBA_SIMD_AVX512 3

/* Encode ASCII DNA bytes into {A:0, C:1, G:2, T/U:3, other:4}. */
void idba_encode_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void idba_encode_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void idba_encode_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len);

/* Reverse-complement encoded bytes {0..3 -> 3-x, 4 -> 4}. */
void idba_revcomp_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void idba_revcomp_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void idba_revcomp_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len);

/* Runtime dispatch controls. */
int  idba_simd_detect(void);
void idba_simd_set_mode(int mode);
int  idba_simd_get_mode(void);
const char *idba_simd_name(int mode);

void idba_encode_2bit(const uint8_t *src, uint8_t *dst, size_t len);
void idba_revcomp_2bit(const uint8_t *src, uint8_t *dst, size_t len);

/* Deterministic 64-bit mixing hash for canonical k-mer words. */
uint64_t idba_hash_kmer_u64(uint64_t x);
uint64_t idba_hash_kmer_words(const uint64_t *words, size_t nwords);

#ifdef __cplusplus
}
#endif

#endif
