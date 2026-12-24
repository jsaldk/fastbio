#ifndef KMC_SIMD_H
#define KMC_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t fwd;
    uint64_t rev;
    uint32_t run;
    uint32_t pad;
} KmcKmerState;

/* 0 = scalar, 1 = avx2, 2 = avx512 */
int kmc_simd_detect(void);
/* mode: -1 = auto, 0 = scalar, 1 = avx2, 2 = avx512. Returns active mode or -1 if unsupported. */
int kmc_simd_set_mode(int mode);
int kmc_simd_active_mode(void);

size_t kmc_extract_kmers(const uint8_t *seq,
                         size_t len,
                         int k,
                         int canonical,
                         KmcKmerState *state,
                         uint64_t *out_kmers);

size_t kmc_extract_kmers_scalar(const uint8_t *seq,
                                size_t len,
                                int k,
                                int canonical,
                                KmcKmerState *state,
                                uint64_t *out_kmers);

#if defined(__x86_64__) || defined(_M_X64)
size_t kmc_extract_kmers_avx2(const uint8_t *seq,
                              size_t len,
                              int k,
                              int canonical,
                              KmcKmerState *state,
                              uint64_t *out_kmers);

size_t kmc_extract_kmers_avx512(const uint8_t *seq,
                                size_t len,
                                int k,
                                int canonical,
                                KmcKmerState *state,
                                uint64_t *out_kmers);
#endif

#ifdef __cplusplus
}
#endif

#endif /* KMC_SIMD_H */
