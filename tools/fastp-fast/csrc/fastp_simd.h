#ifndef FASTP_SIMD_H
#define FASTP_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t q20_bases;
    uint32_t q30_bases;
    uint32_t gc_bases;
    uint32_t n_bases;
    uint32_t low_qual_bases;
    uint32_t qual_sum;
    uint32_t complexity_diffs;
} FpReadMetrics;

/* Runtime SIMD level: 0 = scalar, 1 = avx2, 2 = avx512; mode -1 = auto */
int fp_simd_max_supported(void);
int fp_simd_set_mode(int mode);
int fp_simd_level(void);
const char *fp_simd_name(void);

/* Public dispatched entry points */
void fp_scan_read_metrics(const uint8_t *seq, const uint8_t *qual, size_t len,
                          uint8_t qual_cutoff, int need_complexity,
                          FpReadMetrics *out);
void fp_phred64_to_33(uint8_t *qual, size_t len);
uint8_t fp_min_qual(const uint8_t *qual, size_t len);
void fp_revcomp(const uint8_t *src, uint8_t *dst, size_t len);
int fp_overlap_pe(const uint8_t *r1, size_t len1,
                  const uint8_t *rc2, size_t len2,
                  int overlap_require, int diff_limit, int diff_percent_limit,
                  int *out_offset, int *out_overlap_len, int *out_diff);
ptrdiff_t fp_find_adapter_se(const uint8_t *seq, size_t rlen,
                             const uint8_t *adap, size_t alen,
                             int allow_one_mm_for_each, int max_mm);

/* Fast branchless per-cycle base/qual + 5-mer accumulator (u32 L1-resident slots) */
void fp_accum_cycle_kmer(const uint8_t *seq, const uint8_t *qual, size_t len,
                         uint32_t *cycle_base, uint32_t *cycle_qual,
                         uint32_t *kmer_count);

/* Scalar implementations */
void fp_scan_read_metrics_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                                 uint8_t qual_cutoff, int need_complexity,
                                 FpReadMetrics *out);
void fp_phred64_to_33_scalar(uint8_t *qual, size_t len);
uint8_t fp_min_qual_scalar(const uint8_t *qual, size_t len);
void fp_revcomp_scalar(const uint8_t *src, uint8_t *dst, size_t len);
int fp_overlap_pe_scalar(const uint8_t *r1, size_t len1,
                         const uint8_t *rc2, size_t len2,
                         int overlap_require, int diff_limit, int diff_percent_limit,
                         int *out_offset, int *out_overlap_len, int *out_diff);
ptrdiff_t fp_find_adapter_se_scalar(const uint8_t *seq, size_t rlen,
                                    const uint8_t *adap, size_t alen,
                                    int allow_one_mm_for_each, int max_mm);

#if defined(__x86_64__) || defined(_M_X64)
/* AVX2 implementations */
void fp_scan_read_metrics_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                               uint8_t qual_cutoff, int need_complexity,
                               FpReadMetrics *out);
void fp_phred64_to_33_avx2(uint8_t *qual, size_t len);
uint8_t fp_min_qual_avx2(const uint8_t *qual, size_t len);
void fp_revcomp_avx2(const uint8_t *src, uint8_t *dst, size_t len);
int fp_overlap_pe_avx2(const uint8_t *r1, size_t len1,
                       const uint8_t *rc2, size_t len2,
                       int overlap_require, int diff_limit, int diff_percent_limit,
                       int *out_offset, int *out_overlap_len, int *out_diff);
ptrdiff_t fp_find_adapter_se_avx2(const uint8_t *seq, size_t rlen,
                                  const uint8_t *adap, size_t alen,
                                  int allow_one_mm_for_each, int max_mm);

/* AVX-512BW+VL implementations */
void fp_scan_read_metrics_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                                 uint8_t qual_cutoff, int need_complexity,
                                 FpReadMetrics *out);
void fp_phred64_to_33_avx512(uint8_t *qual, size_t len);
uint8_t fp_min_qual_avx512(const uint8_t *qual, size_t len);
void fp_revcomp_avx512(const uint8_t *src, uint8_t *dst, size_t len);
int fp_overlap_pe_avx512(const uint8_t *r1, size_t len1,
                         const uint8_t *rc2, size_t len2,
                         int overlap_require, int diff_limit, int diff_percent_limit,
                         int *out_offset, int *out_overlap_len, int *out_diff);
ptrdiff_t fp_find_adapter_se_avx512(const uint8_t *seq, size_t rlen,
                                    const uint8_t *adap, size_t alen,
                                    int allow_one_mm_for_each, int max_mm);
#endif

#ifdef __cplusplus
}
#endif

#endif /* FASTP_SIMD_H */
