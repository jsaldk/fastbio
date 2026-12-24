#ifndef WM_SIMD_H
#define WM_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WM_SIMD_SCALAR 0
#define WM_SIMD_AVX2   1
#define WM_SIMD_AVX512 2

int wm_simd_detect(void);

int wm_encode_dna_strict(const uint8_t *src, uint8_t *dst, size_t len, int level);
int wm_encode_dna_dust(const uint8_t *src, uint8_t *dst, size_t len, int level);
void wm_pack_triplets(const uint8_t *dna, uint8_t *tri, size_t len, int level);
void wm_normalize_upper(const uint8_t *src, uint8_t *dst, size_t len, int level);
void wm_extract_canon_batch(
    const uint8_t *dna,
    size_t len,
    uint32_t unit_len,
    uint32_t *out_canon,
    int level
);
void wm_classify_prefix_windows(
    const uint32_t *prefix,
    size_t n_win,
    uint32_t k_units,
    uint32_t ext_sum,
    uint32_t thr_sum,
    uint16_t *out_ext_bits,
    uint16_t *out_trig_bits,
    int level
);

/* Scalar fallbacks */
int wm_encode_dna_strict_scalar(const uint8_t *src, uint8_t *dst, size_t len);
int wm_encode_dna_dust_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void wm_pack_triplets_scalar(const uint8_t *dna, uint8_t *tri, size_t len);
void wm_normalize_upper_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void wm_extract_canon_batch_scalar(
    const uint8_t *dna,
    size_t len,
    uint32_t unit_len,
    uint32_t *out_canon
);
void wm_classify_prefix_windows_scalar(
    const uint32_t *prefix,
    size_t n_win,
    uint32_t k_units,
    uint32_t ext_sum,
    uint32_t thr_sum,
    uint16_t *out_ext_bits,
    uint16_t *out_trig_bits
);

#if defined(__x86_64__) || defined(_M_X64)
int wm_encode_dna_strict_avx2(const uint8_t *src, uint8_t *dst, size_t len);
int wm_encode_dna_dust_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void wm_pack_triplets_avx2(const uint8_t *dna, uint8_t *tri, size_t len);
void wm_normalize_upper_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void wm_extract_canon_batch_avx2(
    const uint8_t *dna,
    size_t len,
    uint32_t unit_len,
    uint32_t *out_canon
);
void wm_classify_prefix_windows_avx2(
    const uint32_t *prefix,
    size_t n_win,
    uint32_t k_units,
    uint32_t ext_sum,
    uint32_t thr_sum,
    uint16_t *out_ext_bits,
    uint16_t *out_trig_bits
);

int wm_encode_dna_strict_avx512(const uint8_t *src, uint8_t *dst, size_t len);
int wm_encode_dna_dust_avx512(const uint8_t *src, uint8_t *dst, size_t len);
void wm_pack_triplets_avx512(const uint8_t *dna, uint8_t *tri, size_t len);
void wm_normalize_upper_avx512(const uint8_t *src, uint8_t *dst, size_t len);
void wm_extract_canon_batch_avx512(
    const uint8_t *dna,
    size_t len,
    uint32_t unit_len,
    uint32_t *out_canon
);
void wm_classify_prefix_windows_avx512(
    const uint32_t *prefix,
    size_t n_win,
    uint32_t k_units,
    uint32_t ext_sum,
    uint32_t thr_sum,
    uint16_t *out_ext_bits,
    uint16_t *out_trig_bits
);
#endif

#ifdef __cplusplus
}
#endif

#endif
