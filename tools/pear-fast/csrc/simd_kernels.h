#ifndef PEAR_SIMD_KERNELS_H
#define PEAR_SIMD_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PEAR_SIMD_AUTO   0
#define PEAR_SIMD_SCALAR 1
#define PEAR_SIMD_AVX2   2
#define PEAR_SIMD_AVX512 3

#define PEAR_LUT_DIM 96

/* Encoded bases: A=0, C=1, G=2, T=3, N=0x80 */
typedef struct {
    int32_t best_pos1;
    int32_t best_pos2;
    int32_t best_ovl;
    int32_t assembled;
} PearAlignResult;

typedef struct {
    const int32_t *score_match_lut;    /* 96*96 */
    const int32_t *score_mismatch_lut; /* 96*96 */
    const int32_t *oes_match_lut;      /* 96*96 */
    const int32_t *oes_mismatch_lut;   /* 96*96 */
    int32_t score_n_val;
    int32_t oes_n_val;
    const int64_t *oes_crit_scaled;
    int32_t crit_len;
    int32_t min_overlap;
    int32_t min_asm_len;
    int32_t max_asm_len;    /* 0 = unlimited */
    int32_t score_method;   /* 1=OES, 2=AS, 3=NoQ */
    int32_t test_method;    /* 1=min_overlap, 2=observed_overlap */
    int32_t p_test_enabled; /* 1 if p < 1.0 */
} PearAlignConfig;

/* Initialize and query SIMD dispatch backend (returns 1=scalar, 2=avx2, 3=avx512) */
int32_t pear_simd_init(int32_t requested_mode);
int32_t pear_simd_active_mode(void);

/* Count A, C, G, T, N bases in raw ASCII FASTQ sequence buffer */
void pear_simd_count_bases(const uint8_t *seq, size_t len, uint64_t counts[5]);

/* Overlap match + N-column counter over encoded bases (A=0,C=1,G=2,T=3,N=0x80) */
void pear_simd_count_match_n_scalar(const uint8_t *a, const uint8_t *b, size_t len,
                                    uint32_t *out_matches, uint32_t *out_n);
void pear_simd_count_match_n_avx2(const uint8_t *a, const uint8_t *b, size_t len,
                                  uint32_t *out_matches, uint32_t *out_n);
void pear_simd_count_match_n_avx512(const uint8_t *a, const uint8_t *b, size_t len,
                                    uint32_t *out_matches, uint32_t *out_n);

void pear_simd_count_bases_scalar(const uint8_t *seq, size_t len, uint64_t counts[5]);
void pear_simd_count_bases_avx2(const uint8_t *seq, size_t len, uint64_t counts[5]);
void pear_simd_count_bases_avx512(const uint8_t *seq, size_t len, uint64_t counts[5]);

void pear_simd_align_pair_scalar(const uint8_t *r1_seq, const uint8_t *r1_qual, uint32_t n,
                                 const uint8_t *r2_seq, const uint8_t *r2_qual, uint32_t m,
                                 const PearAlignConfig *cfg, PearAlignResult *out);
void pear_simd_align_pair_avx2(const uint8_t *r1_seq, const uint8_t *r1_qual, uint32_t n,
                               const uint8_t *r2_seq, const uint8_t *r2_qual, uint32_t m,
                               const PearAlignConfig *cfg, PearAlignResult *out);
void pear_simd_align_pair_avx512(const uint8_t *r1_seq, const uint8_t *r1_qual, uint32_t n,
                                 const uint8_t *r2_seq, const uint8_t *r2_qual, uint32_t m,
                                 const PearAlignConfig *cfg, PearAlignResult *out);

/* Align a single read pair (R1 and already reverse-complemented R2_rc, encoded 0..3/0x80, qual 0..95) */
void pear_simd_align_pair(const uint8_t *r1_seq, const uint8_t *r1_qual, uint32_t n,
                          const uint8_t *r2_seq, const uint8_t *r2_qual, uint32_t m,
                          const PearAlignConfig *cfg,
                          PearAlignResult *out);

#ifdef __cplusplus
}
#endif

#endif /* PEAR_SIMD_KERNELS_H */
