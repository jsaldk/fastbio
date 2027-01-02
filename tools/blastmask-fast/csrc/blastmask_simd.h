#ifndef BLASTMASK_SIMD_H
#define BLASTMASK_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BLASTMASK_SIMD_SCALAR 0
#define BLASTMASK_SIMD_AVX2   1
#define BLASTMASK_SIMD_AVX512 2

/* Detect highest supported SIMD level on current CPU. */
int blastmask_simd_detect(void);

/*
 * Encode ASCII protein sequence to [0..19] (standard 20 AAs, case-insensitive)
 * and 20 for any non-standard/ambiguous character.
 * Returns 1 if any byte mapped to 20 (bogus/ambiguous), else 0.
 */
int blastmask_encode_aa(const uint8_t *src, uint8_t *dst, size_t len, int level);
int blastmask_encode_aa_scalar(const uint8_t *src, uint8_t *dst, size_t len);
int blastmask_encode_aa_avx2(const uint8_t *src, uint8_t *dst, size_t len);
int blastmask_encode_aa_avx512(const uint8_t *src, uint8_t *dst, size_t len);

/*
 * Encode ASCII DNA sequence to:
 *   0=A, 1=C, 2=G, 3=T/U, 0=other IUPAC (RYSWKMBDHV), 4=N or gap ('-').
 * Returns 1 if any byte mapped to 4 (N/gap), else 0.
 */
int blastmask_encode_dna(const uint8_t *src, uint8_t *dst, size_t len, int level);
int blastmask_encode_dna_scalar(const uint8_t *src, uint8_t *dst, size_t len);
int blastmask_encode_dna_avx2(const uint8_t *src, uint8_t *dst, size_t len);
int blastmask_encode_dna_avx512(const uint8_t *src, uint8_t *dst, size_t len);

/*
 * Pack 2-bit DNA codes (values in 0..3) into 6-bit triplet codes [0..63]:
 *   tri[i] = (dna[i] << 4) | (dna[i+1] << 2) | dna[i+2]
 * for i in [0, len - 2).
 */
void blastmask_pack_triplets(const uint8_t *dna, uint8_t *tri, size_t len, int level);
void blastmask_pack_triplets_scalar(const uint8_t *dna, uint8_t *tri, size_t len);
void blastmask_pack_triplets_avx2(const uint8_t *dna, uint8_t *tri, size_t len);
void blastmask_pack_triplets_avx512(const uint8_t *dna, uint8_t *tri, size_t len);

/*
 * Uppercase ASCII bytes into dst with optional substitutions:
 *   mode 0 (protein): '*' and '-' become 'X'; other letters uppercased.
 *   mode 1 (dna):     'U'/'u' -> 'T', '-' -> 'N'; other letters uppercased.
 */
void blastmask_normalize_upper(const uint8_t *src, uint8_t *dst, size_t len, int mode, int level);
void blastmask_normalize_upper_scalar(const uint8_t *src, uint8_t *dst, size_t len, int mode);
void blastmask_normalize_upper_avx2(const uint8_t *src, uint8_t *dst, size_t len, int mode);
void blastmask_normalize_upper_avx512(const uint8_t *src, uint8_t *dst, size_t len, int mode);

/*
 * Fast-path scan of encoded AA sequence for the first window of length `window`
 * that could trigger SEG (entropy <= locut + 1e-9, bogus <= 2).
 * Returns the first candidate window index, or `len - window + 1` if guaranteed zero masks.
 */
size_t blastmask_seg_has_trigger(
    const uint8_t *aa,
    size_t len,
    uint32_t window,
    const double *delta_clog2c,
    const double *thresh_lo,
    int level
);
size_t blastmask_seg_has_trigger_scalar(
    const uint8_t *aa,
    size_t len,
    uint32_t window,
    const double *delta_clog2c,
    const double *thresh_lo
);

/*
 * Find offset of first '\n' byte in src[0..len). Returns len if not found.
 */
size_t blastmask_find_newline(const uint8_t *src, size_t len, int level);
size_t blastmask_find_newline_scalar(const uint8_t *src, size_t len);
size_t blastmask_find_newline_avx2(const uint8_t *src, size_t len);
size_t blastmask_find_newline_avx512(const uint8_t *src, size_t len);

/*
 * Scan H[0..n) for first index >= start with (H[i] >= 0.0 && H[i] <= locut).
 * Returns n if none found.
 */
size_t blastmask_find_next_trigger(
    const double *h,
    size_t n,
    size_t start,
    double locut,
    int level
);
size_t blastmask_find_next_trigger_scalar(const double *h, size_t n, size_t start, double locut);
size_t blastmask_find_next_trigger_avx2(const double *h, size_t n, size_t start, double locut);
size_t blastmask_find_next_trigger_avx512(const double *h, size_t n, size_t start, double locut);

#ifdef __cplusplus
}
#endif

#endif
