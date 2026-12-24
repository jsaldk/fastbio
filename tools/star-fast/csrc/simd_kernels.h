#ifndef STAR_SIMD_KERNELS_H
#define STAR_SIMD_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int star_simd_active_isa(void);
const char *star_simd_isa_name(void);

uint32_t star_simd_lcp_len(const uint8_t *a, const uint8_t *b, uint32_t max_len);

int32_t star_simd_ungapped_score(
    const uint8_t *q,
    const uint8_t *r,
    uint32_t len,
    uint32_t *out_matches,
    uint32_t *out_mismatches,
    uint32_t *out_n_count
);

int32_t star_simd_best_local_ext(
    const uint8_t *q,
    const uint8_t *r,
    uint32_t len,
    int32_t dir,
    uint32_t *out_ext_len,
    uint32_t *out_matches,
    uint32_t *out_mismatches
);

void star_simd_revcomp_enc(const uint8_t *src, uint32_t len, uint8_t *dst);

int32_t star_simd_banded_sw(
    const uint8_t *q,
    uint32_t q_len,
    const uint8_t *r,
    uint32_t r_len,
    int32_t band,
    int32_t del_open,
    int32_t del_base,
    int32_t ins_open,
    int32_t ins_base,
    uint16_t *out_q_end,
    uint16_t *out_r_end
);

/* Scalar backend */
uint32_t star_scalar_lcp_len(const uint8_t *a, const uint8_t *b, uint32_t max_len);
int32_t  star_scalar_ungapped_score(const uint8_t *q, const uint8_t *r, uint32_t len,
                                    uint32_t *out_matches, uint32_t *out_mismatches, uint32_t *out_n_count);
int32_t  star_scalar_best_local_ext(const uint8_t *q, const uint8_t *r, uint32_t len, int32_t dir,
                                    uint32_t *out_ext_len, uint32_t *out_matches, uint32_t *out_mismatches);
void     star_scalar_revcomp_enc(const uint8_t *src, uint32_t len, uint8_t *dst);
int32_t  star_scalar_banded_sw(const uint8_t *q, uint32_t q_len, const uint8_t *r, uint32_t r_len,
                               int32_t band, int32_t del_open, int32_t del_base,
                               int32_t ins_open, int32_t ins_base,
                               uint16_t *out_q_end, uint16_t *out_r_end);

/* AVX2 backend */
#if defined(__x86_64__) || defined(_M_X64)
uint32_t star_avx2_lcp_len(const uint8_t *a, const uint8_t *b, uint32_t max_len);
int32_t  star_avx2_ungapped_score(const uint8_t *q, const uint8_t *r, uint32_t len,
                                  uint32_t *out_matches, uint32_t *out_mismatches, uint32_t *out_n_count);
int32_t  star_avx2_best_local_ext(const uint8_t *q, const uint8_t *r, uint32_t len, int32_t dir,
                                  uint32_t *out_ext_len, uint32_t *out_matches, uint32_t *out_mismatches);
void     star_avx2_revcomp_enc(const uint8_t *src, uint32_t len, uint8_t *dst);
int32_t  star_avx2_banded_sw(const uint8_t *q, uint32_t q_len, const uint8_t *r, uint32_t r_len,
                             int32_t band, int32_t del_open, int32_t del_base,
                             int32_t ins_open, int32_t ins_base,
                             uint16_t *out_q_end, uint16_t *out_r_end);

/* AVX-512 backend */
uint32_t star_avx512_lcp_len(const uint8_t *a, const uint8_t *b, uint32_t max_len);
int32_t  star_avx512_ungapped_score(const uint8_t *q, const uint8_t *r, uint32_t len,
                                    uint32_t *out_matches, uint32_t *out_mismatches, uint32_t *out_n_count);
int32_t  star_avx512_best_local_ext(const uint8_t *q, const uint8_t *r, uint32_t len, int32_t dir,
                                    uint32_t *out_ext_len, uint32_t *out_matches, uint32_t *out_mismatches);
void     star_avx512_revcomp_enc(const uint8_t *src, uint32_t len, uint8_t *dst);
int32_t  star_avx512_banded_sw(const uint8_t *q, uint32_t q_len, const uint8_t *r, uint32_t r_len,
                               int32_t band, int32_t del_open, int32_t del_base,
                               int32_t ins_open, int32_t ins_base,
                               uint16_t *out_q_end, uint16_t *out_r_end);
#endif

#ifdef __cplusplus
}
#endif

#endif /* STAR_SIMD_KERNELS_H */
