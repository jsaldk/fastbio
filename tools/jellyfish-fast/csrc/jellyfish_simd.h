#ifndef JELLYFISH_SIMD_H
#define JELLYFISH_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct JfKmerState {
    uint64_t fwd;
    uint64_t rev;
    uint32_t run;
    uint32_t pad;
} JfKmerState;

/* Detect highest supported SIMD ISA on this CPU:
 *   0 = scalar
 *   1 = AVX2
 *   2 = AVX-512BW
 */
int jf_simd_detect(void);

/* Set active SIMD mode (-1 = auto, 0 = scalar, 1 = avx2, 2 = avx512).
 * Returns active mode (0, 1, or 2), or -1 if requested mode is unsupported.
 */
int jf_simd_set_mode(int mode);

/* Query active SIMD mode (0 = scalar, 1 = avx2, 2 = avx512). */
int jf_simd_active_mode(void);

/* Extract all valid k-mers from a contiguous ASCII DNA slice `seq[0..len]`.
 * If `qual != NULL` and `min_qual > 0`, bases with `qual[i] < min_qual` break k-mers.
 * Writes extracted 2-bit k-mers into `out_kmers` (caller must provide space for >= `len` u64s).
 * Updates `*state` so long sequences can be streamed across multiple calls.
 * Returns number of k-mers written to `out_kmers`.
 */
size_t jf_extract_kmers(const uint8_t *seq,
                        const uint8_t *qual,
                        size_t len,
                        uint8_t min_qual,
                        int k,
                        int canonical,
                        JfKmerState *state,
                        uint64_t *out_kmers);

/* Direct per-ISA implementations (internal). */
size_t jf_extract_kmers_scalar(const uint8_t *seq,
                               const uint8_t *qual,
                               size_t len,
                               uint8_t min_qual,
                               int k,
                               int canonical,
                               JfKmerState *state,
                               uint64_t *out_kmers);

#if defined(__x86_64__) || defined(_M_X64)
size_t jf_extract_kmers_avx2(const uint8_t *seq,
                             const uint8_t *qual,
                             size_t len,
                             uint8_t min_qual,
                             int k,
                             int canonical,
                             JfKmerState *state,
                             uint64_t *out_kmers);

size_t jf_extract_kmers_avx512(const uint8_t *seq,
                               const uint8_t *qual,
                               size_t len,
                               uint8_t min_qual,
                               int k,
                               int canonical,
                               JfKmerState *state,
                               uint64_t *out_kmers);
#endif

#ifdef __cplusplus
}
#endif

#endif /* JELLYFISH_SIMD_H */
