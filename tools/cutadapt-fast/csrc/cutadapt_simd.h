#ifndef CUTADAPT_SIMD_H
#define CUTADAPT_SIMD_H

#include <stddef.h>
#include <stdint.h>

/* Runtime SIMD level: 0 = scalar, 1 = AVX2, 2 = AVX-512BW */
int ca_simd_level(void);
/* Override SIMD level: -1 = auto, 0 = scalar, 1 = avx2, 2 = avx512 (clamped to HW max). */
void ca_set_simd_mode(int mode);
const char *ca_simd_name(void);

/* Case-insensitive exact substring search (needle must be uppercase ASCII A-Z).
 * Returns leftmost match index >= 0, or -1 if not found. */
ptrdiff_t ca_find_exact_casei(const uint8_t *haystack, size_t hlen,
                              const uint8_t *needle, size_t nlen);

/* Multi-seed case-insensitive exact prefilter.
 * Returns 1 if ANY seed appears verbatim (case-insensitively) in haystack, else 0. */
int ca_prefilter_seeds_casei(const uint8_t *haystack, size_t hlen,
                             const uint8_t *seeds_buf,
                             const uint32_t *seed_offsets,
                             const uint32_t *seed_lens,
                             uint32_t num_seeds);

/* Fused single-pass exact + windowed multi-seed scanner (up to 4 seeds).
 * Seed 0 must start at adapter offset 0 when exact_needle != NULL.
 * Returns:
 *   >= 0 : leftmost exact full match index of exact_needle in haystack
 *   -1   : no seed matched anywhere (guaranteed no full alignment with <= max_err)
 *   -2   : >= 1 seed matched; [*out_win_start, *out_win_end] bounds all possible alignments. */
ptrdiff_t ca_scan_full_seeds_casei(
    const uint8_t *haystack, size_t hlen,
    const uint8_t *exact_needle, size_t exact_len,
    const uint8_t *seeds_buf,
    const uint32_t *seed_offsets,
    const uint32_t *seed_lens,
    const uint32_t *seed_adapt_pos,
    uint32_t num_seeds,
    uint32_t max_err,
    size_t *out_win_start,
    size_t *out_win_end);

/* Fast SIMD exact 0-error 3' suffix overhang check.
 * Checks if read[n-L..n] == adapt[0..L] (case-insensitive) for L in [min_ov, max_ov].
 * Returns longest matching L >= min_ov, or 0 if none. */
size_t ca_find_exact_3p_overhang(const uint8_t *read, size_t n,
                                 const uint8_t *adapt, size_t m,
                                 size_t min_ov, size_t max_ov);

/* Fast SIMD exact 0-error 5' prefix overhang check.
 * Checks if read[0..L] == adapt[m-L..m] (case-insensitive) for L in [min_ov, max_ov].
 * Returns longest matching L >= min_ov, or 0 if none. */
size_t ca_find_exact_5p_overhang(const uint8_t *read, size_t n,
                                 const uint8_t *adapt, size_t m,
                                 size_t min_ov, size_t max_ov);

/* Count 'N' and 'n' characters in sequence. */
size_t ca_count_n(const uint8_t *seq, size_t len);

/* Reverse complement ASCII DNA sequence into dst (dst may NOT alias src). */
void ca_revcomp(const uint8_t *src, uint8_t *dst, size_t len);

/* 64-bit Myers bit-parallel semi-global existence check (m <= 64). */
int ca_myers_exists_64(const uint64_t *peq, uint32_t m,
                       const uint8_t *read, size_t n,
                       uint32_t min_overlap,
                       const uint32_t *max_err_by_len,
                       uint32_t flags);

/* Quality trimming (BWA/Cutadapt running-sum algorithm). */
size_t ca_qual_trim_3p(const uint8_t *qual, size_t len, int cutoff, int base);
size_t ca_qual_trim_5p(const uint8_t *qual, size_t len, int cutoff, int base);
size_t ca_nextseq_trim_3p(const uint8_t *seq, const uint8_t *qual,
                          size_t len, int cutoff, int base);

/* Internal per-ISA entry points */
ptrdiff_t ca_find_exact_casei_scalar(const uint8_t *haystack, size_t hlen,
                                     const uint8_t *needle, size_t nlen);
int ca_prefilter_seeds_casei_scalar(const uint8_t *haystack, size_t hlen,
                                    const uint8_t *seeds_buf,
                                    const uint32_t *seed_offsets,
                                    const uint32_t *seed_lens,
                                    uint32_t num_seeds);
ptrdiff_t ca_scan_full_seeds_casei_scalar(
    const uint8_t *haystack, size_t hlen,
    const uint8_t *exact_needle, size_t exact_len,
    const uint8_t *seeds_buf,
    const uint32_t *seed_offsets,
    const uint32_t *seed_lens,
    const uint32_t *seed_adapt_pos,
    uint32_t num_seeds,
    uint32_t max_err,
    size_t *out_win_start,
    size_t *out_win_end);
size_t ca_find_exact_3p_overhang_scalar(const uint8_t *read, size_t n,
                                        const uint8_t *adapt, size_t m,
                                        size_t min_ov, size_t max_ov);
size_t ca_find_exact_5p_overhang_scalar(const uint8_t *read, size_t n,
                                        const uint8_t *adapt, size_t m,
                                        size_t min_ov, size_t max_ov);
size_t ca_count_n_scalar(const uint8_t *seq, size_t len);
void ca_revcomp_scalar(const uint8_t *src, uint8_t *dst, size_t len);

#if defined(__x86_64__) || defined(_M_X64)
ptrdiff_t ca_find_exact_casei_avx2(const uint8_t *haystack, size_t hlen,
                                   const uint8_t *needle, size_t nlen);
int ca_prefilter_seeds_casei_avx2(const uint8_t *haystack, size_t hlen,
                                  const uint8_t *seeds_buf,
                                  const uint32_t *seed_offsets,
                                  const uint32_t *seed_lens,
                                  uint32_t num_seeds);
ptrdiff_t ca_scan_full_seeds_casei_avx2(
    const uint8_t *haystack, size_t hlen,
    const uint8_t *exact_needle, size_t exact_len,
    const uint8_t *seeds_buf,
    const uint32_t *seed_offsets,
    const uint32_t *seed_lens,
    const uint32_t *seed_adapt_pos,
    uint32_t num_seeds,
    uint32_t max_err,
    size_t *out_win_start,
    size_t *out_win_end);
size_t ca_find_exact_3p_overhang_avx2(const uint8_t *read, size_t n,
                                      const uint8_t *adapt, size_t m,
                                      size_t min_ov, size_t max_ov);
size_t ca_find_exact_5p_overhang_avx2(const uint8_t *read, size_t n,
                                      const uint8_t *adapt, size_t m,
                                      size_t min_ov, size_t max_ov);
size_t ca_count_n_avx2(const uint8_t *seq, size_t len);
void ca_revcomp_avx2(const uint8_t *src, uint8_t *dst, size_t len);

ptrdiff_t ca_find_exact_casei_avx512(const uint8_t *haystack, size_t hlen,
                                     const uint8_t *needle, size_t nlen);
int ca_prefilter_seeds_casei_avx512(const uint8_t *haystack, size_t hlen,
                                    const uint8_t *seeds_buf,
                                    const uint32_t *seed_offsets,
                                    const uint32_t *seed_lens,
                                    uint32_t num_seeds);
ptrdiff_t ca_scan_full_seeds_casei_avx512(
    const uint8_t *haystack, size_t hlen,
    const uint8_t *exact_needle, size_t exact_len,
    const uint8_t *seeds_buf,
    const uint32_t *seed_offsets,
    const uint32_t *seed_lens,
    const uint32_t *seed_adapt_pos,
    uint32_t num_seeds,
    uint32_t max_err,
    size_t *out_win_start,
    size_t *out_win_end);
size_t ca_find_exact_3p_overhang_avx512(const uint8_t *read, size_t n,
                                        const uint8_t *adapt, size_t m,
                                        size_t min_ov, size_t max_ov);
size_t ca_find_exact_5p_overhang_avx512(const uint8_t *read, size_t n,
                                        const uint8_t *adapt, size_t m,
                                        size_t min_ov, size_t max_ov);
size_t ca_count_n_avx512(const uint8_t *seq, size_t len);
void ca_revcomp_avx512(const uint8_t *src, uint8_t *dst, size_t len);
#endif

#endif /* CUTADAPT_SIMD_H */
