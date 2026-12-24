#ifndef GFFREAD_SIMD_H
#define GFFREAD_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GFF_SIMD_SCALAR 0
#define GFF_SIMD_AVX2   1
#define GFF_SIMD_AVX512 2

int gff_simd_detect(void);
int gff_simd_resolve(int requested);

size_t gff_find_newline_scalar(const uint8_t *buf, size_t len);
size_t gff_find_newline_avx2(const uint8_t *buf, size_t len);
size_t gff_find_newline_avx512(const uint8_t *buf, size_t len);
size_t gff_find_newline(const uint8_t *buf, size_t len, int level);

void gff_dna_upper_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void gff_dna_upper_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void gff_dna_upper_copy_avx512(const uint8_t *src, uint8_t *dst, size_t len);
void gff_dna_upper_copy(const uint8_t *src, uint8_t *dst, size_t len, int level);

void gff_dna_revcomp_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void gff_dna_revcomp_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void gff_dna_revcomp_copy_avx512(const uint8_t *src, uint8_t *dst, size_t len);
void gff_dna_revcomp_copy(const uint8_t *src, uint8_t *dst, size_t len, int level);

size_t gff_translate_codons_scalar(const uint8_t *dna, size_t dna_len, uint8_t *prot);
size_t gff_translate_codons_avx2(const uint8_t *dna, size_t dna_len, uint8_t *prot);
size_t gff_translate_codons_avx512(const uint8_t *dna, size_t dna_len, uint8_t *prot);
size_t gff_translate_codons(const uint8_t *dna, size_t dna_len, uint8_t *prot, int level);

size_t gff_find_stop_scalar(const uint8_t *prot, size_t len);
size_t gff_find_stop_avx2(const uint8_t *prot, size_t len);
size_t gff_find_stop_avx512(const uint8_t *prot, size_t len);
size_t gff_find_stop(const uint8_t *prot, size_t len, int level);

size_t gff_split_tabs_scalar(const uint8_t *line, size_t len, size_t *out_starts, size_t *out_lens, size_t max_fields);
size_t gff_split_tabs_avx2(const uint8_t *line, size_t len, size_t *out_starts, size_t *out_lens, size_t max_fields);
size_t gff_split_tabs_avx512(const uint8_t *line, size_t len, size_t *out_starts, size_t *out_lens, size_t max_fields);
size_t gff_split_tabs(const uint8_t *line, size_t len, size_t *out_starts, size_t *out_lens, size_t max_fields, int level);

extern const uint8_t gff_comp_lut[256];
extern const uint8_t gff_codon_lut[64];
extern const uint8_t gff_nt4_lut[256];

#ifdef __cplusplus
}
#endif

#endif
