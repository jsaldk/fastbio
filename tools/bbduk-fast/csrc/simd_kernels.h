#ifndef BBDUK_SIMD_KERNELS_H
#define BBDUK_SIMD_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const uint64_t *bloom;
    uint64_t bloom_mask;
    const uint64_t *keys;
    const uint32_t *vals;
    uint64_t table_mask;
    uint64_t mask;
    uint64_t middle_mask;
    uint64_t kmask;
    uint32_t k;
    uint32_t shift2;
    uint32_t minlen;
    uint32_t minlen2;
    uint32_t qskip;
    uint8_t rcomp;
    uint8_t forbid_ns;
    uint8_t speed;
} BbdukKmerTableView;

typedef struct {
    uint32_t found;
    uint32_t first_id;
    int32_t min_loc;
    int32_t max_loc;
} BbdukKtrimScanResult;

typedef struct {
    uint32_t found;
    uint32_t trigger_id;
} BbdukKfilterScanResult;

typedef struct {
    uint32_t min_overlap0;
    uint32_t min_overlap;
    uint32_t min_insert0;
    uint32_t min_insert;
    float max_ratio;
    float min_second_ratio;
    float margin;
    float offset;
} BbdukOverlapParams;

/* Runtime SIMD level: 0 = scalar, 1 = AVX2, 2 = AVX-512 */
int bbduk_simd_level(void);
const char *bbduk_simd_name(void);

/* Dispatched entry points */
void bbduk_validate_and_clamp(
    uint8_t *bases,
    uint8_t *quals,
    size_t len,
    uint8_t qin_offset,
    uint8_t change_quality,
    uint8_t min_q,
    uint8_t max_q,
    uint8_t to_upper
);

uint64_t bbduk_mott_trim(
    const uint8_t *bases,
    const uint8_t *quals,
    size_t len,
    const float *prob_error,
    float avg_error_rate,
    float nprob,
    uint8_t fast_min_q
);

void bbduk_revcomp_copy(const uint8_t *src, uint8_t *dst, size_t len);

void bbduk_count_overlap(
    const uint8_t *a,
    const uint8_t *b,
    size_t len,
    uint32_t *out_good,
    uint32_t *out_bad
);

int32_t bbduk_mate_by_overlap_ratio(
    const uint8_t *a,
    size_t alen,
    const uint8_t *b_rc,
    size_t blen,
    const BbdukOverlapParams *params,
    const float *sum_095,
    size_t sum_095_len
);

void bbduk_quals_to_ascii(
    const uint8_t *quals,
    uint8_t *dst,
    size_t len,
    uint8_t qout_offset
);

uint32_t bbduk_count_ns(const uint8_t *bases, size_t len);

uint8_t bbduk_min_qual(const uint8_t *quals, size_t len);

BbdukKtrimScanResult bbduk_ktrim_scan(
    const uint8_t *bases,
    size_t start,
    size_t stop,
    uint8_t early_exit_first,
    const BbdukKmerTableView *tbl
);

BbdukKfilterScanResult bbduk_kfilter_scan(
    const uint8_t *bases,
    size_t start,
    size_t stop,
    uint32_t max_bad_kmers,
    const BbdukKmerTableView *tbl
);

/* Scalar implementations */
void bbduk_validate_and_clamp_scalar(uint8_t *bases, uint8_t *quals, size_t len, uint8_t qin_offset, uint8_t change_quality, uint8_t min_q, uint8_t max_q, uint8_t to_upper);
uint64_t bbduk_mott_trim_scalar(const uint8_t *bases, const uint8_t *quals, size_t len, const float *prob_error, float avg_error_rate, float nprob, uint8_t fast_min_q);
void bbduk_revcomp_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void bbduk_count_overlap_scalar(const uint8_t *a, const uint8_t *b, size_t len, uint32_t *out_good, uint32_t *out_bad);
int32_t bbduk_mate_by_overlap_ratio_scalar(const uint8_t *a, size_t alen, const uint8_t *b_rc, size_t blen, const BbdukOverlapParams *params, const float *sum_095, size_t sum_095_len);
void bbduk_quals_to_ascii_scalar(const uint8_t *quals, uint8_t *dst, size_t len, uint8_t qout_offset);
uint32_t bbduk_count_ns_scalar(const uint8_t *bases, size_t len);
uint8_t bbduk_min_qual_scalar(const uint8_t *quals, size_t len);
BbdukKtrimScanResult bbduk_ktrim_scan_scalar(const uint8_t *bases, size_t start, size_t stop, uint8_t early_exit_first, const BbdukKmerTableView *tbl);
BbdukKfilterScanResult bbduk_kfilter_scan_scalar(const uint8_t *bases, size_t start, size_t stop, uint32_t max_bad_kmers, const BbdukKmerTableView *tbl);

#ifdef BBDUK_ARCH_X86_64
/* AVX2 implementations */
void bbduk_validate_and_clamp_avx2(uint8_t *bases, uint8_t *quals, size_t len, uint8_t qin_offset, uint8_t change_quality, uint8_t min_q, uint8_t max_q, uint8_t to_upper);
uint64_t bbduk_mott_trim_avx2(const uint8_t *bases, const uint8_t *quals, size_t len, const float *prob_error, float avg_error_rate, float nprob, uint8_t fast_min_q);
void bbduk_revcomp_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void bbduk_count_overlap_avx2(const uint8_t *a, const uint8_t *b, size_t len, uint32_t *out_good, uint32_t *out_bad);
int32_t bbduk_mate_by_overlap_ratio_avx2(const uint8_t *a, size_t alen, const uint8_t *b_rc, size_t blen, const BbdukOverlapParams *params, const float *sum_095, size_t sum_095_len);
void bbduk_quals_to_ascii_avx2(const uint8_t *quals, uint8_t *dst, size_t len, uint8_t qout_offset);
uint32_t bbduk_count_ns_avx2(const uint8_t *bases, size_t len);
uint8_t bbduk_min_qual_avx2(const uint8_t *quals, size_t len);
BbdukKtrimScanResult bbduk_ktrim_scan_avx2(const uint8_t *bases, size_t start, size_t stop, uint8_t early_exit_first, const BbdukKmerTableView *tbl);
BbdukKfilterScanResult bbduk_kfilter_scan_avx2(const uint8_t *bases, size_t start, size_t stop, uint32_t max_bad_kmers, const BbdukKmerTableView *tbl);

/* AVX-512 implementations */
void bbduk_validate_and_clamp_avx512(uint8_t *bases, uint8_t *quals, size_t len, uint8_t qin_offset, uint8_t change_quality, uint8_t min_q, uint8_t max_q, uint8_t to_upper);
uint64_t bbduk_mott_trim_avx512(const uint8_t *bases, const uint8_t *quals, size_t len, const float *prob_error, float avg_error_rate, float nprob, uint8_t fast_min_q);
void bbduk_revcomp_copy_avx512(const uint8_t *src, uint8_t *dst, size_t len);
void bbduk_count_overlap_avx512(const uint8_t *a, const uint8_t *b, size_t len, uint32_t *out_good, uint32_t *out_bad);
int32_t bbduk_mate_by_overlap_ratio_avx512(const uint8_t *a, size_t alen, const uint8_t *b_rc, size_t blen, const BbdukOverlapParams *params, const float *sum_095, size_t sum_095_len);
void bbduk_quals_to_ascii_avx512(const uint8_t *quals, uint8_t *dst, size_t len, uint8_t qout_offset);
uint32_t bbduk_count_ns_avx512(const uint8_t *bases, size_t len);
uint8_t bbduk_min_qual_avx512(const uint8_t *quals, size_t len);
BbdukKtrimScanResult bbduk_ktrim_scan_avx512(const uint8_t *bases, size_t start, size_t stop, uint8_t early_exit_first, const BbdukKmerTableView *tbl);
BbdukKfilterScanResult bbduk_kfilter_scan_avx512(const uint8_t *bases, size_t start, size_t stop, uint32_t max_bad_kmers, const BbdukKmerTableView *tbl);
#endif

#ifdef __cplusplus
}
#endif

#endif /* BBDUK_SIMD_KERNELS_H */
