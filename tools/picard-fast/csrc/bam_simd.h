#ifndef BAM_SIMD_H
#define BAM_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const char *bam_simd_backend_name(void);
void bam_decode_seq(const uint8_t *packed, size_t l_seq, uint8_t *out);
void bam_decode_seq_revcomp(const uint8_t *packed, size_t l_seq, uint8_t *out);
void bam_encode_seq(const uint8_t *ascii, size_t l_seq, uint8_t *packed);
void bam_qual_to_ascii(const uint8_t *qual, size_t l_seq, uint8_t *out);
void bam_qual_to_ascii_rev(const uint8_t *qual, size_t l_seq, uint8_t *out);
void bam_ascii_to_qual(const uint8_t *ascii, size_t l_seq, uint8_t *out);
uint32_t bam_sum_qual_ge15(const uint8_t *qual, size_t l_seq);

void bam_decode_seq_scalar(const uint8_t *packed, size_t l_seq, uint8_t *out);
void bam_decode_seq_revcomp_scalar(const uint8_t *packed, size_t l_seq, uint8_t *out);
void bam_encode_seq_scalar(const uint8_t *ascii, size_t l_seq, uint8_t *packed);
void bam_qual_to_ascii_scalar(const uint8_t *qual, size_t l_seq, uint8_t *out);
void bam_qual_to_ascii_rev_scalar(const uint8_t *qual, size_t l_seq, uint8_t *out);
void bam_ascii_to_qual_scalar(const uint8_t *ascii, size_t l_seq, uint8_t *out);
uint32_t bam_sum_qual_ge15_scalar(const uint8_t *qual, size_t l_seq);

#if defined(__x86_64__)
void bam_decode_seq_avx2(const uint8_t *packed, size_t l_seq, uint8_t *out);
void bam_decode_seq_revcomp_avx2(const uint8_t *packed, size_t l_seq, uint8_t *out);
void bam_qual_to_ascii_avx2(const uint8_t *qual, size_t l_seq, uint8_t *out);
void bam_qual_to_ascii_rev_avx2(const uint8_t *qual, size_t l_seq, uint8_t *out);
void bam_ascii_to_qual_avx2(const uint8_t *ascii, size_t l_seq, uint8_t *out);
uint32_t bam_sum_qual_ge15_avx2(const uint8_t *qual, size_t l_seq);

void bam_decode_seq_avx512(const uint8_t *packed, size_t l_seq, uint8_t *out);
void bam_decode_seq_revcomp_avx512(const uint8_t *packed, size_t l_seq, uint8_t *out);
void bam_qual_to_ascii_avx512(const uint8_t *qual, size_t l_seq, uint8_t *out);
void bam_qual_to_ascii_rev_avx512(const uint8_t *qual, size_t l_seq, uint8_t *out);
void bam_ascii_to_qual_avx512(const uint8_t *ascii, size_t l_seq, uint8_t *out);
uint32_t bam_sum_qual_ge15_avx512(const uint8_t *qual, size_t l_seq);
#endif

#ifdef __cplusplus
}
#endif

#endif
