#ifndef SEQTK_SIMD_H
#define SEQTK_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Active SIMD tier: 0 = scalar, 1 = AVX2, 2 = AVX-512BW+VL */
int seqtk_simd_level(void);
const char *seqtk_simd_name(void);

/* Reverse-complement copy & in-place (exact seqtk 1.1 comp_tab semantics) */
void seqtk_revcomp_copy(const uint8_t *src, uint8_t *dst, size_t len);
void seqtk_revcomp_inplace(uint8_t *seq, size_t len);

/* Byte-reverse copy & in-place (for FASTQ quality strings) */
void seqtk_reverse_copy(const uint8_t *src, uint8_t *dst, size_t len);
void seqtk_reverse_inplace(uint8_t *buf, size_t len);

/* Composition counts: cnt[0..11] = {#A,#C,#G,#T,#2,#3,#4,#CpG,#tv,#ts,#CpG-ts}.
 * prev_b = byte before seq[0] (or 0 if at sequence start, lb = -1).
 * next_b = byte after seq[len-1] (or 0 if at sequence end).
 * Adds into cnt[0..11] (caller initializes cnt to zero). */
void seqtk_comp_counts(const uint8_t *seq, size_t len, uint8_t prev_b,
                       uint8_t next_b, int upper_only, int64_t cnt[11]);

/* Quality masking: if (int8_t)qual[i] < qual_thres || (int8_t)qual[i] > max_q,
 * replace seq[i] with mask_chr (if non-zero) or tolower(seq[i]). */
void seqtk_qual_mask(uint8_t *seq, const uint8_t *qual, size_t len,
                     int qual_thres, int max_q, uint8_t mask_chr);

/* Uppercase conversion (in-place and copy) */
void seqtk_to_upper(uint8_t *seq, size_t len);
void seqtk_to_upper_copy(const uint8_t *src, uint8_t *dst, size_t len);

/* Returns 1 if any byte in seq is NOT in {A,C,G,T,a,c,g,t}, else 0 */
int seqtk_has_ambig(const uint8_t *seq, size_t len);

/* Subtract delta from every quality byte (seq -V) */
void seqtk_shift_qual(uint8_t *qual, size_t len, int8_t delta);

/* Returns 1 if every byte in qual satisfies (int8_t)qual[i] >= (int8_t)thresh */
int seqtk_all_qual_ge(const uint8_t *qual, size_t len, int8_t thresh);

/* Accumulate one FASTQ read into L1-resident uint16_t per-position histograms.
 * b_pos has size >= len * 5, q_pos has size >= len * 94. */
void seqtk_fqchk_accum_u16(const uint8_t *seq, const uint8_t *qual, size_t len,
                           uint16_t *b_pos, uint16_t *q_pos);

/* Scanners returning first matching index >= start, or len if none */
size_t seqtk_find_next_n15(const uint8_t *seq, size_t len, size_t start);
size_t seqtk_find_next_het(const uint8_t *seq, size_t len, size_t start);
size_t seqtk_find_next_gc_hit(const uint8_t *seq, size_t len, size_t start,
                              int is_at);

/* Tight GC/AT high-content region scanner (100% exact seqtk 1.1 parity).
 * Writes (start, end, hits) triples into out_triples (capacity max_out * 3),
 * returns number of regions written, sets *out_total to total regions found. */
typedef struct {
    int32_t start;
    int32_t end;
    int32_t hits;
} seqtk_gc_reg_t;

size_t seqtk_gc_scan(const uint8_t *seq, size_t len, int is_at, double q,
                     int min_l, double xdropoff, seqtk_gc_reg_t *out,
                     size_t max_out);

/* Exact glibc printf float formatters for 100% parity on fqchk & hety */
size_t seqtk_fmt_fqchk_hdr(char *buf, size_t cap, int min_len, int max_len,
                           double avg_len, int n_diff_q);
size_t seqtk_fmt_fqchk_row(char *buf, size_t cap, int pos, int64_t sum,
                           const int64_t b[5], double avg_q, double err_q,
                           int qthres, const int64_t q[94],
                           const int64_t allq[94], int64_t sum_low);
size_t seqtk_fmt_hety_row(char *buf, size_t cap, const char *name,
                          size_t name_len, int beg, int end, double rate,
                          int total, int hets);

/* Shared lookup tables */
extern const uint8_t seqtk_nt16_table[256];
extern const uint8_t seqtk_nt6_table[256];
extern const uint8_t seqtk_nt16to4_table[16];
extern const uint8_t seqtk_bitcnt_table[16];
extern const uint8_t seqtk_comp_tab[256];

/* Scalar implementations */
void seqtk_revcomp_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void seqtk_revcomp_inplace_scalar(uint8_t *seq, size_t len);
void seqtk_reverse_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len);
void seqtk_reverse_inplace_scalar(uint8_t *buf, size_t len);
void seqtk_comp_counts_scalar(const uint8_t *seq, size_t len, uint8_t prev_b,
                              uint8_t next_b, int upper_only, int64_t cnt[11]);
void seqtk_qual_mask_scalar(uint8_t *seq, const uint8_t *qual, size_t len,
                            int qual_thres, int max_q, uint8_t mask_chr);
void seqtk_to_upper_scalar(uint8_t *seq, size_t len);
void seqtk_to_upper_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len);
int seqtk_has_ambig_scalar(const uint8_t *seq, size_t len);
void seqtk_shift_qual_scalar(uint8_t *qual, size_t len, int8_t delta);
int seqtk_all_qual_ge_scalar(const uint8_t *qual, size_t len, int8_t thresh);
void seqtk_fqchk_accum_u16_scalar(const uint8_t *seq, const uint8_t *qual,
                                  size_t len, uint16_t *b_pos, uint16_t *q_pos);
size_t seqtk_find_next_n15_scalar(const uint8_t *seq, size_t len, size_t start);
size_t seqtk_find_next_het_scalar(const uint8_t *seq, size_t len, size_t start);
size_t seqtk_find_next_gc_hit_scalar(const uint8_t *seq, size_t len,
                                     size_t start, int is_at);

#if defined(__x86_64__)
/* AVX2 implementations */
void seqtk_revcomp_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void seqtk_revcomp_inplace_avx2(uint8_t *seq, size_t len);
void seqtk_reverse_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len);
void seqtk_reverse_inplace_avx2(uint8_t *buf, size_t len);
void seqtk_comp_counts_avx2(const uint8_t *seq, size_t len, uint8_t prev_b,
                            uint8_t next_b, int upper_only, int64_t cnt[11]);
void seqtk_qual_mask_avx2(uint8_t *seq, const uint8_t *qual, size_t len,
                          int qual_thres, int max_q, uint8_t mask_chr);
void seqtk_to_upper_avx2(uint8_t *seq, size_t len);
void seqtk_to_upper_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len);
int seqtk_has_ambig_avx2(const uint8_t *seq, size_t len);
void seqtk_shift_qual_avx2(uint8_t *qual, size_t len, int8_t delta);
int seqtk_all_qual_ge_avx2(const uint8_t *qual, size_t len, int8_t thresh);
void seqtk_fqchk_accum_u16_avx2(const uint8_t *seq, const uint8_t *qual,
                                size_t len, uint16_t *b_pos, uint16_t *q_pos);
size_t seqtk_find_next_n15_avx2(const uint8_t *seq, size_t len, size_t start);
size_t seqtk_find_next_het_avx2(const uint8_t *seq, size_t len, size_t start);
size_t seqtk_find_next_gc_hit_avx2(const uint8_t *seq, size_t len,
                                   size_t start, int is_at);

/* AVX-512BW+VL implementations */
void seqtk_revcomp_copy_avx512(const uint8_t *src, uint8_t *dst, size_t len);
void seqtk_revcomp_inplace_avx512(uint8_t *seq, size_t len);
void seqtk_reverse_copy_avx512(const uint8_t *src, uint8_t *dst, size_t len);
void seqtk_reverse_inplace_avx512(uint8_t *buf, size_t len);
void seqtk_comp_counts_avx512(const uint8_t *seq, size_t len, uint8_t prev_b,
                              uint8_t next_b, int upper_only, int64_t cnt[11]);
void seqtk_qual_mask_avx512(uint8_t *seq, const uint8_t *qual, size_t len,
                            int qual_thres, int max_q, uint8_t mask_chr);
void seqtk_to_upper_avx512(uint8_t *seq, size_t len);
void seqtk_to_upper_copy_avx512(const uint8_t *src, uint8_t *dst, size_t len);
int seqtk_has_ambig_avx512(const uint8_t *seq, size_t len);
void seqtk_shift_qual_avx512(uint8_t *qual, size_t len, int8_t delta);
int seqtk_all_qual_ge_avx512(const uint8_t *qual, size_t len, int8_t thresh);
void seqtk_fqchk_accum_u16_avx512(const uint8_t *seq, const uint8_t *qual,
                                  size_t len, uint16_t *b_pos, uint16_t *q_pos);
size_t seqtk_find_next_n15_avx512(const uint8_t *seq, size_t len, size_t start);
size_t seqtk_find_next_het_avx512(const uint8_t *seq, size_t len, size_t start);
size_t seqtk_find_next_gc_hit_avx512(const uint8_t *seq, size_t len,
                                     size_t start, int is_at);
#endif

#ifdef __cplusplus
}
#endif

#endif /* SEQTK_SIMD_H */
