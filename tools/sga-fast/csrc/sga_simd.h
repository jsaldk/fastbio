#ifndef SGA_SIMD_H
#define SGA_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SGA_SIMD_AUTO   0
#define SGA_SIMD_SCALAR 1
#define SGA_SIMD_AVX2   2
#define SGA_SIMD_AVX512 3

int sga_simd_detect(void);
void sga_simd_set_mode(int mode);
int sga_simd_get_mode(void);
const char *sga_simd_name(int mode);

void sga_encode_2bit(const uint8_t *src, uint8_t *dst, size_t len);
void sga_revcomp_2bit(const uint8_t *src, uint8_t *dst, size_t len);
int sga_prefix_eq(const uint8_t *a, const uint8_t *b, size_t len);
size_t sga_count_mismatches(const uint8_t *a, const uint8_t *b, size_t len);
size_t sga_mismatches_at_most(const uint8_t *a, const uint8_t *b, size_t len, size_t max_mm);
size_t sga_count_low_qual(const uint8_t *qual, size_t len, uint8_t cutoff_ascii);

void sga_encode_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void sga_revcomp_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t len);
int sga_prefix_eq_scalar(const uint8_t *a, const uint8_t *b, size_t len);
size_t sga_count_mismatches_scalar(const uint8_t *a, const uint8_t *b, size_t len);
size_t sga_mismatches_at_most_scalar(const uint8_t *a, const uint8_t *b, size_t len, size_t max_mm);
size_t sga_count_low_qual_scalar(const uint8_t *qual, size_t len, uint8_t cutoff_ascii);

#if defined(__x86_64__) || defined(_M_X64)
void sga_encode_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void sga_revcomp_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t len);
int sga_prefix_eq_avx2(const uint8_t *a, const uint8_t *b, size_t len);
size_t sga_count_mismatches_avx2(const uint8_t *a, const uint8_t *b, size_t len);
size_t sga_mismatches_at_most_avx2(const uint8_t *a, const uint8_t *b, size_t len, size_t max_mm);
size_t sga_count_low_qual_avx2(const uint8_t *qual, size_t len, uint8_t cutoff_ascii);

void sga_encode_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len);
void sga_revcomp_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len);
int sga_prefix_eq_avx512(const uint8_t *a, const uint8_t *b, size_t len);
size_t sga_count_mismatches_avx512(const uint8_t *a, const uint8_t *b, size_t len);
size_t sga_mismatches_at_most_avx512(const uint8_t *a, const uint8_t *b, size_t len, size_t max_mm);
size_t sga_count_low_qual_avx512(const uint8_t *qual, size_t len, uint8_t cutoff_ascii);
#endif

#ifdef __cplusplus
}
#endif

#endif
