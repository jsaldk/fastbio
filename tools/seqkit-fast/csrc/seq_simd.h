#ifndef SEQKIT_FAST_SIMD_H
#define SEQKIT_FAST_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ISA levels: 0 = scalar, 1 = avx2, 2 = avx512 */
int sk_simd_level(void);
const char *sk_simd_name(void);

/* Count G/g, C/c, and default gap chars ('-', ' ', '.') */
void sk_count_gc_gap_default(const uint8_t *seq, size_t len,
                             uint64_t *gc_out, uint64_t *gap_out);

/* Count G/g and C/c separately (for GC content & GC skew) */
void sk_count_g_c(const uint8_t *seq, size_t len,
                  uint64_t *g_out, uint64_t *c_out);

/* Accumulate 256-bin byte histogram of quality scores (4-way unrolled) */
void sk_qual_hist_256(const uint8_t *qual, size_t len, uint64_t hist[256]);

/* In-place byte reversal */
void sk_reverse_inplace(uint8_t *buf, size_t len);

/* In-place IUPAC DNA (is_rna=0) or RNA (is_rna=1) complement */
void sk_complement_inplace(uint8_t *buf, size_t len, int is_rna);

/* In-place single-pass IUPAC reverse complement */
void sk_revcomp_inplace(uint8_t *buf, size_t len, int is_rna);

/* In-place ASCII case conversion */
void sk_to_upper_inplace(uint8_t *buf, size_t len);
void sk_to_lower_inplace(uint8_t *buf, size_t len);

/* In-place T<->U conversion */
void sk_dna_to_rna_inplace(uint8_t *buf, size_t len);
void sk_rna_to_dna_inplace(uint8_t *buf, size_t len);

/* Single-pass Unix-LF FASTA stats streaming accumulator (no '\r' in slice) */
typedef struct {
    uint64_t num_seqs;
    uint64_t sum_len;
    uint64_t min_len;
    uint64_t max_len;
    uint64_t cur_len;
    uint32_t in_header;
    uint32_t prev_is_nl;
    uint32_t have_record;
    uint32_t _pad;
} SkFastaStatsState;

int sk_fasta_stats_scan(const uint8_t *data, size_t len, SkFastaStatsState *st);
int sk_fasta_stats_scan_scalar(const uint8_t *data, size_t len, SkFastaStatsState *st);

/* Single-pass Unix-LF FASTA fx2tab streaming formatter (no '\r' in slice) */
typedef struct {
    uint32_t in_header;
    uint32_t prev_is_nl;
    uint32_t have_record;
    uint32_t no_qual;
} SkFastaFx2TabState;

int sk_fasta_fx2tab_stream(const uint8_t *data, size_t len,
                           SkFastaFx2TabState *st,
                           uint8_t *out, size_t out_cap,
                           size_t *in_consumed, size_t *out_written);
int sk_fasta_fx2tab_stream_scalar(const uint8_t *data, size_t len,
                                  SkFastaFx2TabState *st,
                                  uint8_t *out, size_t out_cap,
                                  size_t *in_consumed, size_t *out_written);

/* Scalar reference implementations */
void sk_count_gc_gap_default_scalar(const uint8_t *seq, size_t len,
                                    uint64_t *gc_out, uint64_t *gap_out);
void sk_count_g_c_scalar(const uint8_t *seq, size_t len,
                         uint64_t *g_out, uint64_t *c_out);
void sk_reverse_inplace_scalar(uint8_t *buf, size_t len);
void sk_complement_inplace_scalar(uint8_t *buf, size_t len, int is_rna);
void sk_revcomp_inplace_scalar(uint8_t *buf, size_t len, int is_rna);
void sk_to_upper_inplace_scalar(uint8_t *buf, size_t len);
void sk_to_lower_inplace_scalar(uint8_t *buf, size_t len);
void sk_dna_to_rna_inplace_scalar(uint8_t *buf, size_t len);
void sk_rna_to_dna_inplace_scalar(uint8_t *buf, size_t len);

#if defined(__x86_64__)
/* AVX2 implementations */
void sk_count_gc_gap_default_avx2(const uint8_t *seq, size_t len,
                                  uint64_t *gc_out, uint64_t *gap_out);
void sk_count_g_c_avx2(const uint8_t *seq, size_t len,
                       uint64_t *g_out, uint64_t *c_out);
void sk_reverse_inplace_avx2(uint8_t *buf, size_t len);
void sk_complement_inplace_avx2(uint8_t *buf, size_t len, int is_rna);
void sk_revcomp_inplace_avx2(uint8_t *buf, size_t len, int is_rna);
void sk_to_upper_inplace_avx2(uint8_t *buf, size_t len);
void sk_to_lower_inplace_avx2(uint8_t *buf, size_t len);
void sk_dna_to_rna_inplace_avx2(uint8_t *buf, size_t len);
void sk_rna_to_dna_inplace_avx2(uint8_t *buf, size_t len);
int sk_fasta_stats_scan_avx2(const uint8_t *data, size_t len, SkFastaStatsState *st);
int sk_fasta_fx2tab_stream_avx2(const uint8_t *data, size_t len,
                                SkFastaFx2TabState *st,
                                uint8_t *out, size_t out_cap,
                                size_t *in_consumed, size_t *out_written);

/* AVX-512BW implementations */
void sk_count_gc_gap_default_avx512(const uint8_t *seq, size_t len,
                                    uint64_t *gc_out, uint64_t *gap_out);
void sk_count_g_c_avx512(const uint8_t *seq, size_t len,
                         uint64_t *g_out, uint64_t *c_out);
void sk_reverse_inplace_avx512(uint8_t *buf, size_t len);
void sk_complement_inplace_avx512(uint8_t *buf, size_t len, int is_rna);
void sk_revcomp_inplace_avx512(uint8_t *buf, size_t len, int is_rna);
void sk_to_upper_inplace_avx512(uint8_t *buf, size_t len);
void sk_to_lower_inplace_avx512(uint8_t *buf, size_t len);
void sk_dna_to_rna_inplace_avx512(uint8_t *buf, size_t len);
void sk_rna_to_dna_inplace_avx512(uint8_t *buf, size_t len);
#endif

#ifdef __cplusplus
}
#endif

#endif
