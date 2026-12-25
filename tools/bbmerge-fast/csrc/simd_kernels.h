#ifndef BBMERGE_SIMD_KERNELS_H
#define BBMERGE_SIMD_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t best_insert;
    int32_t best_bad;
    int32_t best_good;
    int32_t best_n;
    float best_ratio;
    float second_ratio;
    int32_t second_bad;
    int32_t second_good;
    int32_t second_insert;
} BbmergeOverlapResult;

/* Dispatch metadata: 0 = scalar, 1 = avx2, 2 = avx512 */
int bbmerge_simd_level(void);
const char *bbmerge_simd_name(void);

/* Public dispatched kernels (sanitize functions return non-zero if any 'N' was written) */
int bbmerge_sanitize_r1(const uint8_t *seq_in, const uint8_t *qual_in,
                        uint8_t *seq_out, uint8_t *qual_out, size_t len);

int bbmerge_revcomp_sanitize_r2(const uint8_t *seq_in, const uint8_t *qual_in,
                                uint8_t *seq_out, uint8_t *qual_out, size_t len);

void bbmerge_scan_overlaps_ratio(const uint8_t *s1, size_t len1,
                                 const uint8_t *s2_rc, size_t len2,
                                 int32_t min_insert, int32_t max_insert,
                                 int32_t min_overlap0,
                                 float max_ratio, float ratio_margin,
                                 float ratio_offset, float bad_weight,
                                 int know_no_n,
                                 BbmergeOverlapResult *out);

void bbmerge_scan_overlaps_flat(const uint8_t *s1, size_t len1,
                                const uint8_t *s2_rc, size_t len2,
                                int32_t min_insert, int32_t max_insert,
                                int32_t min_overlap0,
                                int32_t max_bad_cap,
                                int know_no_n,
                                BbmergeOverlapResult *out);

void bbmerge_consensus_merge(const uint8_t *s1, const uint8_t *q1, size_t len1,
                             const uint8_t *s2_rc, const uint8_t *q2_rev, size_t len2,
                             int32_t insert_size, uint8_t maxq,
                             uint8_t *out_seq, uint8_t *out_qual);

int bbmerge_has_low_qual(const uint8_t *qual, size_t len, uint8_t thresh);

/* Scalar backend */
int bbmerge_sanitize_r1_scalar(const uint8_t *seq_in, const uint8_t *qual_in,
                               uint8_t *seq_out, uint8_t *qual_out, size_t len);
int bbmerge_revcomp_sanitize_r2_scalar(const uint8_t *seq_in, const uint8_t *qual_in,
                                       uint8_t *seq_out, uint8_t *qual_out, size_t len);
void bbmerge_scan_overlaps_ratio_scalar(const uint8_t *s1, size_t len1,
                                        const uint8_t *s2_rc, size_t len2,
                                        int32_t min_insert, int32_t max_insert,
                                        int32_t min_overlap0,
                                        float max_ratio, float ratio_margin,
                                        float ratio_offset, float bad_weight,
                                        BbmergeOverlapResult *out);
void bbmerge_scan_overlaps_flat_scalar(const uint8_t *s1, size_t len1,
                                       const uint8_t *s2_rc, size_t len2,
                                       int32_t min_insert, int32_t max_insert,
                                       int32_t min_overlap0,
                                       int32_t max_bad_cap,
                                       BbmergeOverlapResult *out);
void bbmerge_consensus_merge_scalar(const uint8_t *s1, const uint8_t *q1, size_t len1,
                                    const uint8_t *s2_rc, const uint8_t *q2_rev, size_t len2,
                                    int32_t insert_size, uint8_t maxq,
                                    uint8_t *out_seq, uint8_t *out_qual);
int bbmerge_has_low_qual_scalar(const uint8_t *qual, size_t len, uint8_t thresh);

#ifdef BBMERGE_ARCH_X86_64
/* AVX2 backend */
int bbmerge_sanitize_r1_avx2(const uint8_t *seq_in, const uint8_t *qual_in,
                             uint8_t *seq_out, uint8_t *qual_out, size_t len);
int bbmerge_revcomp_sanitize_r2_avx2(const uint8_t *seq_in, const uint8_t *qual_in,
                                     uint8_t *seq_out, uint8_t *qual_out, size_t len);
void bbmerge_scan_overlaps_ratio_avx2(const uint8_t *s1, size_t len1,
                                      const uint8_t *s2_rc, size_t len2,
                                      int32_t min_insert, int32_t max_insert,
                                      int32_t min_overlap0,
                                      float max_ratio, float ratio_margin,
                                      float ratio_offset, float bad_weight,
                                      int know_no_n,
                                      BbmergeOverlapResult *out);
void bbmerge_scan_overlaps_flat_avx2(const uint8_t *s1, size_t len1,
                                     const uint8_t *s2_rc, size_t len2,
                                     int32_t min_insert, int32_t max_insert,
                                     int32_t min_overlap0,
                                     int32_t max_bad_cap,
                                     int know_no_n,
                                     BbmergeOverlapResult *out);
void bbmerge_consensus_merge_avx2(const uint8_t *s1, const uint8_t *q1, size_t len1,
                                  const uint8_t *s2_rc, const uint8_t *q2_rev, size_t len2,
                                  int32_t insert_size, uint8_t maxq,
                                  uint8_t *out_seq, uint8_t *out_qual);
int bbmerge_has_low_qual_avx2(const uint8_t *qual, size_t len, uint8_t thresh);

/* AVX-512 backend */
int bbmerge_sanitize_r1_avx512(const uint8_t *seq_in, const uint8_t *qual_in,
                               uint8_t *seq_out, uint8_t *qual_out, size_t len);
int bbmerge_revcomp_sanitize_r2_avx512(const uint8_t *seq_in, const uint8_t *qual_in,
                                       uint8_t *seq_out, uint8_t *qual_out, size_t len);
void bbmerge_scan_overlaps_ratio_avx512(const uint8_t *s1, size_t len1,
                                        const uint8_t *s2_rc, size_t len2,
                                        int32_t min_insert, int32_t max_insert,
                                        int32_t min_overlap0,
                                        float max_ratio, float ratio_margin,
                                        float ratio_offset, float bad_weight,
                                        int know_no_n,
                                        BbmergeOverlapResult *out);
void bbmerge_scan_overlaps_flat_avx512(const uint8_t *s1, size_t len1,
                                       const uint8_t *s2_rc, size_t len2,
                                       int32_t min_insert, int32_t max_insert,
                                       int32_t min_overlap0,
                                       int32_t max_bad_cap,
                                       int know_no_n,
                                       BbmergeOverlapResult *out);
void bbmerge_consensus_merge_avx512(const uint8_t *s1, const uint8_t *q1, size_t len1,
                                    const uint8_t *s2_rc, const uint8_t *q2_rev, size_t len2,
                                    int32_t insert_size, uint8_t maxq,
                                    uint8_t *out_seq, uint8_t *out_qual);
int bbmerge_has_low_qual_avx512(const uint8_t *qual, size_t len, uint8_t thresh);
#endif

#ifdef __cplusplus
}
#endif

#endif
