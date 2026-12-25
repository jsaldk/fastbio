#ifndef TRIMMOMATIC_SIMD_H
#define TRIMMOMATIC_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Runtime dispatch: 0 = scalar, 1 = AVX2, 2 = AVX-512BW+VL */
int tm_simd_level(void);
const char *tm_simd_name(void);

/* 4-bit base packing for ILLUMINACLIP (exact Trimmomatic v0.32 encoding) */
void tm_pack_external(const uint8_t *seq, size_t len, uint64_t *out);
void tm_pack_palindrome(const uint8_t *prefix, size_t plen,
                        const uint8_t *seq, size_t slen,
                        int reverse, uint64_t *out);

/* ILLUMINACLIP simple mode seed scanner (handles Short, Medium, Long) */
size_t tm_scan_seeds_masked(const uint64_t *read_pack, size_t read_len, size_t max_i,
                            const uint64_t *adapt_pack, size_t num_seeds,
                            uint64_t fixed_mask, int stride, int max_bits,
                            int32_t *out_offsets, size_t out_cap);

typedef struct {
    int32_t offset;
    uint32_t adapter_idx;
} TmSeedHit;

/* Fast exact 3x5-mer L1 Pigeonhole scanner for clean ACGT reads (seed_max_miss <= 2, <= 64 seeds).
 * Returns hit count (>= 0), or -1 if read contains any non-ACGT byte (caller falls back to 4-bit popcnt). */
int64_t tm_scan_pigeonhole_3x5(const uint8_t *seq, size_t read_len, size_t max_i,
                               const uint64_t *lut0, const uint64_t *lut1, const uint64_t *lut2,
                               const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                               const uint32_t *seed_adapter_idx, size_t num_seeds,
                               int seed_max_miss,
                               TmSeedHit *out_hits, size_t out_cap);

/* Packed single-table 3x5-mer scanner for <= 21 seeds (8 KB L1 footprint, 1 lookup/base).
 * Each entry packs lut0 in bits 0..20, lut1 in bits 21..41, lut2 in bits 42..62,
 * indexed by b0|(b1<<2)|(b2<<4)|(b3<<6)|(b4<<8) where b = (ascii >> 1) & 3. */
int64_t tm_scan_pigeonhole_3x5_packed(const uint8_t *seq, size_t read_len, size_t max_i,
                                      const uint64_t *lut_packed,
                                      const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                      const uint32_t *seed_adapter_idx, size_t num_seeds,
                                      int seed_max_miss,
                                      TmSeedHit *out_hits, size_t out_cap);

/* ILLUMINACLIP palindrome mode seed scanner: returns smallest count in [start_count, max_count) or -1 */
int32_t tm_find_palindrome_hit(const uint64_t *pack1, size_t len1,
                               const uint64_t *pack2, size_t len2,
                               size_t prefix_len,
                               int32_t start_count, int32_t max_count,
                               int max_bits);

/* Fast ASCII palindrome scanner for clean ACGT pairs (total len <= 1024).
 * Returns smallest count in [start_count, max_count), -1 if no hit,
 * or -2 if any byte is non-ACGT or total len > 1024 (caller falls back to 4-bit popcnt). */
int32_t tm_find_palindrome_hit_ascii(const uint8_t *p1, size_t plen1,
                                     const uint8_t *s1, size_t slen1,
                                     const uint8_t *p2, size_t plen2,
                                     const uint8_t *s2, size_t slen2,
                                     int32_t start_count, int32_t max_count,
                                     int seed_max_miss);

/* Quality trimmers (exact Trimmomatic v0.32 N-base zeroing semantics) */
size_t tm_leading(const uint8_t *seq, const uint8_t *qual, size_t len,
                  int phred_offset, int min_qual);
size_t tm_trailing(const uint8_t *seq, const uint8_t *qual, size_t len,
                   int phred_offset, int min_qual);
int64_t tm_avgqual_sum(const uint8_t *seq, const uint8_t *qual, size_t len,
                       int phred_offset);
void tm_compute_eff_qual_i16(const uint8_t *seq, const uint8_t *qual, size_t len,
                             int phred_offset, int16_t *out);
size_t tm_sliding_window(const uint8_t *seq, const uint8_t *qual, size_t len,
                         int phred_offset, int win_len, float req_qual);
void tm_phred_shift(const uint8_t *src, uint8_t *dst, size_t len, int delta);

/* Scalar implementations */
void tm_pack_external_scalar(const uint8_t *seq, size_t len, uint64_t *out);
void tm_pack_palindrome_scalar(const uint8_t *prefix, size_t plen,
                               const uint8_t *seq, size_t slen,
                               int reverse, uint64_t *out);
size_t tm_scan_seeds_masked_scalar(const uint64_t *read_pack, size_t read_len, size_t max_i,
                                   const uint64_t *adapt_pack, size_t num_seeds,
                                   uint64_t fixed_mask, int stride, int max_bits,
                                   int32_t *out_offsets, size_t out_cap);
int64_t tm_scan_pigeonhole_3x5_scalar(const uint8_t *seq, size_t read_len, size_t max_i,
                                      const uint64_t *lut0, const uint64_t *lut1, const uint64_t *lut2,
                                      const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                      const uint32_t *seed_adapter_idx, size_t num_seeds,
                                      int seed_max_miss,
                                      TmSeedHit *out_hits, size_t out_cap);
int64_t tm_scan_pigeonhole_3x5_packed_scalar(const uint8_t *seq, size_t read_len, size_t max_i,
                                             const uint64_t *lut_packed,
                                             const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                             const uint32_t *seed_adapter_idx, size_t num_seeds,
                                             int seed_max_miss,
                                             TmSeedHit *out_hits, size_t out_cap);
int32_t tm_find_palindrome_hit_scalar(const uint64_t *pack1, size_t len1,
                                      const uint64_t *pack2, size_t len2,
                                      size_t prefix_len,
                                      int32_t start_count, int32_t max_count,
                                      int max_bits);
int32_t tm_find_palindrome_hit_ascii_scalar(const uint8_t *p1, size_t plen1,
                                            const uint8_t *s1, size_t slen1,
                                            const uint8_t *p2, size_t plen2,
                                            const uint8_t *s2, size_t slen2,
                                            int32_t start_count, int32_t max_count,
                                            int seed_max_miss);
size_t tm_leading_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                         int phred_offset, int min_qual);
size_t tm_trailing_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                          int phred_offset, int min_qual);
int64_t tm_avgqual_sum_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                              int phred_offset);
void tm_compute_eff_qual_i16_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                                    int phred_offset, int16_t *out);
size_t tm_sliding_window_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                                int phred_offset, int win_len, float req_qual);
void tm_phred_shift_scalar(const uint8_t *src, uint8_t *dst, size_t len, int delta);

#if defined(__x86_64__) || defined(_M_X64)
/* AVX2 implementations */
void tm_pack_external_avx2(const uint8_t *seq, size_t len, uint64_t *out);
void tm_pack_palindrome_avx2(const uint8_t *prefix, size_t plen,
                             const uint8_t *seq, size_t slen,
                             int reverse, uint64_t *out);
size_t tm_scan_seeds_masked_avx2(const uint64_t *read_pack, size_t read_len, size_t max_i,
                                 const uint64_t *adapt_pack, size_t num_seeds,
                                 uint64_t fixed_mask, int stride, int max_bits,
                                 int32_t *out_offsets, size_t out_cap);
int64_t tm_scan_pigeonhole_3x5_avx2(const uint8_t *seq, size_t read_len, size_t max_i,
                                    const uint64_t *lut0, const uint64_t *lut1, const uint64_t *lut2,
                                    const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                    const uint32_t *seed_adapter_idx, size_t num_seeds,
                                    int seed_max_miss,
                                    TmSeedHit *out_hits, size_t out_cap);
int64_t tm_scan_pigeonhole_3x5_packed_avx2(const uint8_t *seq, size_t read_len, size_t max_i,
                                           const uint64_t *lut_packed,
                                           const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                           const uint32_t *seed_adapter_idx, size_t num_seeds,
                                           int seed_max_miss,
                                           TmSeedHit *out_hits, size_t out_cap);
int32_t tm_find_palindrome_hit_avx2(const uint64_t *pack1, size_t len1,
                                    const uint64_t *pack2, size_t len2,
                                    size_t prefix_len,
                                    int32_t start_count, int32_t max_count,
                                    int max_bits);
int32_t tm_find_palindrome_hit_ascii_avx2(const uint8_t *p1, size_t plen1,
                                          const uint8_t *s1, size_t slen1,
                                          const uint8_t *p2, size_t plen2,
                                          const uint8_t *s2, size_t slen2,
                                          int32_t start_count, int32_t max_count,
                                          int seed_max_miss);
size_t tm_leading_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                       int phred_offset, int min_qual);
size_t tm_trailing_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                        int phred_offset, int min_qual);
int64_t tm_avgqual_sum_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                            int phred_offset);
void tm_compute_eff_qual_i16_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                                  int phred_offset, int16_t *out);
size_t tm_sliding_window_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                              int phred_offset, int win_len, float req_qual);
void tm_phred_shift_avx2(const uint8_t *src, uint8_t *dst, size_t len, int delta);

/* AVX-512 implementations */
void tm_pack_external_avx512(const uint8_t *seq, size_t len, uint64_t *out);
void tm_pack_palindrome_avx512(const uint8_t *prefix, size_t plen,
                               const uint8_t *seq, size_t slen,
                               int reverse, uint64_t *out);
size_t tm_scan_seeds_masked_avx512(const uint64_t *read_pack, size_t read_len, size_t max_i,
                                   const uint64_t *adapt_pack, size_t num_seeds,
                                   uint64_t fixed_mask, int stride, int max_bits,
                                   int32_t *out_offsets, size_t out_cap);
int64_t tm_scan_pigeonhole_3x5_avx512(const uint8_t *seq, size_t read_len, size_t max_i,
                                      const uint64_t *lut0, const uint64_t *lut1, const uint64_t *lut2,
                                      const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                      const uint32_t *seed_adapter_idx, size_t num_seeds,
                                      int seed_max_miss,
                                      TmSeedHit *out_hits, size_t out_cap);
int64_t tm_scan_pigeonhole_3x5_packed_avx512(const uint8_t *seq, size_t read_len, size_t max_i,
                                             const uint64_t *lut_packed,
                                             const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                             const uint32_t *seed_adapter_idx, size_t num_seeds,
                                             int seed_max_miss,
                                             TmSeedHit *out_hits, size_t out_cap);
int32_t tm_find_palindrome_hit_avx512(const uint64_t *pack1, size_t len1,
                                      const uint64_t *pack2, size_t len2,
                                      size_t prefix_len,
                                      int32_t start_count, int32_t max_count,
                                      int max_bits);
int32_t tm_find_palindrome_hit_ascii_avx512(const uint8_t *p1, size_t plen1,
                                            const uint8_t *s1, size_t slen1,
                                            const uint8_t *p2, size_t plen2,
                                            const uint8_t *s2, size_t slen2,
                                            int32_t start_count, int32_t max_count,
                                            int seed_max_miss);
size_t tm_leading_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                         int phred_offset, int min_qual);
size_t tm_trailing_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                          int phred_offset, int min_qual);
int64_t tm_avgqual_sum_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                              int phred_offset);
void tm_compute_eff_qual_i16_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                                    int phred_offset, int16_t *out);
size_t tm_sliding_window_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                                int phred_offset, int win_len, float req_qual);
void tm_phred_shift_avx512(const uint8_t *src, uint8_t *dst, size_t len, int delta);
#endif

#ifdef __cplusplus
}
#endif

#endif /* TRIMMOMATIC_SIMD_H */
