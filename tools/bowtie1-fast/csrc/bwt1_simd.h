#ifndef BWT1_SIMD_H
#define BWT1_SIMD_H

#include <stddef.h>
#include <stdint.h>

#define BWT1_SIMD_SCALAR 0
#define BWT1_SIMD_AVX2   1
#define BWT1_SIMD_AVX512 2

/* Runtime CPUID / override selection */
int  bwt1_simd_detect(void);
void bwt1_simd_set_level(int level);
int  bwt1_simd_get_level(void);

/* Dispatched kernels */
uint32_t bwt1_simd_encode_dna(const uint8_t *src, uint8_t *dst, size_t len);
void     bwt1_simd_revcomp_codes(const uint8_t *src, uint8_t *dst, size_t len);
void     bwt1_simd_unpack_ref(const uint8_t *packed, uint32_t start_off, uint32_t len, uint8_t *dst);
void     bwt1_simd_verify_unpacked(
    const uint8_t *read_codes,
    const uint8_t *read_quals,
    const uint8_t *ref_codes,
    uint32_t len,
    uint32_t seed_start,
    uint32_t seed_end,
    uint32_t *out_seed_mms,
    uint32_t *out_total_mms,
    uint32_t *out_qual_sum);

/* Per-ISA entry points */
uint32_t bwt1_encode_dna_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void     bwt1_revcomp_codes_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void     bwt1_unpack_ref_scalar(const uint8_t *packed, uint32_t start_off, uint32_t len, uint8_t *dst);
void     bwt1_verify_unpacked_scalar(
    const uint8_t *read_codes, const uint8_t *read_quals, const uint8_t *ref_codes,
    uint32_t len, uint32_t seed_start, uint32_t seed_end,
    uint32_t *out_seed_mms, uint32_t *out_total_mms, uint32_t *out_qual_sum);

#if defined(__x86_64__) || defined(_M_X64)
uint32_t bwt1_encode_dna_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void     bwt1_revcomp_codes_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void     bwt1_unpack_ref_avx2(const uint8_t *packed, uint32_t start_off, uint32_t len, uint8_t *dst);
void     bwt1_verify_unpacked_avx2(
    const uint8_t *read_codes, const uint8_t *read_quals, const uint8_t *ref_codes,
    uint32_t len, uint32_t seed_start, uint32_t seed_end,
    uint32_t *out_seed_mms, uint32_t *out_total_mms, uint32_t *out_qual_sum);

uint32_t bwt1_encode_dna_avx512(const uint8_t *src, uint8_t *dst, size_t len);
void     bwt1_revcomp_codes_avx512(const uint8_t *src, uint8_t *dst, size_t len);
void     bwt1_unpack_ref_avx512(const uint8_t *packed, uint32_t start_off, uint32_t len, uint8_t *dst);
void     bwt1_verify_unpacked_avx512(
    const uint8_t *read_codes, const uint8_t *read_quals, const uint8_t *ref_codes,
    uint32_t len, uint32_t seed_start, uint32_t seed_end,
    uint32_t *out_seed_mms, uint32_t *out_total_mms, uint32_t *out_qual_sum);
#endif

#endif /* BWT1_SIMD_H */
