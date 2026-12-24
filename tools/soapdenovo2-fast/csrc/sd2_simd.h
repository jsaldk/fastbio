#ifndef SD2_SIMD_H
#define SD2_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SD2_SIMD_SCALAR 0
#define SD2_SIMD_AVX2   1
#define SD2_SIMD_AVX512 2

int sd2_simd_detect(void);
int sd2_simd_set_mode(int mode);
int sd2_simd_get_mode(void);
const char *sd2_simd_mode_name(int mode);

/*
 * Encodes ASCII DNA bytes into 2-bit values:
 *   A/a -> 0, C/c -> 1, G/g -> 2, T/t/U/u -> 3, any other -> 255.
 */
void sd2_encode_dna_2bit(const uint8_t *src, uint8_t *dst, size_t n);

/*
 * Extracts all valid canonical (k+1)-mers (for 13 <= k <= 31, odd) from a
 * single ASCII DNA read into out_edges. Uses caller-provided scratch buffer
 * (at least len bytes) for SIMD 2-bit encoding. Returns number of edges written.
 */
size_t sd2_extract_canon_edges_u64(
    const uint8_t *seq,
    size_t len,
    int k,
    uint8_t *scratch_2bit,
    uint64_t *out_edges
);

void sd2_encode_dna_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t n);
void sd2_encode_dna_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t n);
void sd2_encode_dna_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* SD2_SIMD_H */
