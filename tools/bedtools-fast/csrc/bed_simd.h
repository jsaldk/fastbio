#ifndef BED_SIMD_H
#define BED_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t start;
    uint64_t end;
    uint64_t line_off;
    uint32_t line_len;
    uint32_t chrom_off_rel;
    uint16_t chrom_len;
    uint8_t strand;
    uint8_t ncols;
} RawBedRec;

/* Returns SIMD backend ID: 0 = scalar, 1 = avx2, 2 = avx512 */
int bed_simd_backend_id(void);
const char *bed_simd_backend_name(void);
/* Override SIMD backend: -1 = auto, 0 = scalar, 1 = avx2, 2 = avx512.
 * Returns 0 on success, -1 if requested backend is unsupported on this CPU. */
int bed_simd_set_backend(int id);

/* Find next byte equal to target in buf[0..len]; returns len if not found. */
size_t bed_simd_find_byte(const uint8_t *buf, size_t len, uint8_t target);

/* Parse BED records from buf[0..len] into out[0..max_recs].
 * Stops before header lines only by skipping them if skip_headers != 0.
 * Returns number of parsed records, or -1 if a non-BED / malformed line is hit.
 * Writes bytes consumed into *bytes_consumed. */
int64_t bed_simd_parse_bed_chunk(
    const uint8_t *buf,
    size_t len,
    RawBedRec *out,
    size_t max_recs,
    size_t *bytes_consumed,
    int skip_headers
);

/* Count intervals i in [0..n) where ends[i] > q_start (for normal q_start < q_end). */
uint64_t bed_simd_count_gt_u64(const uint64_t *ends, size_t n, uint64_t q_start);

/* Compute prefix max: out[i] = max(in[0..=i]). */
void bed_simd_prefix_max_u64(const uint64_t *in, uint64_t *out, size_t n);

/* Reverse complement DNA/RNA sequence from src[0..len] into dst[0..len]. */
void bed_simd_revcomp(const uint8_t *src, uint8_t *dst, size_t len, int is_rna);

/* Backend-specific symbols */
size_t bed_simd_find_byte_base(const uint8_t *buf, size_t len, uint8_t target);
int64_t bed_simd_parse_bed_chunk_base(const uint8_t *buf, size_t len, RawBedRec *out, size_t max_recs, size_t *bytes_consumed, int skip_headers);
uint64_t bed_simd_count_gt_u64_base(const uint64_t *ends, size_t n, uint64_t q_start);
void bed_simd_prefix_max_u64_base(const uint64_t *in, uint64_t *out, size_t n);
void bed_simd_revcomp_base(const uint8_t *src, uint8_t *dst, size_t len, int is_rna);

#if defined(__x86_64__)
size_t bed_simd_find_byte_avx2(const uint8_t *buf, size_t len, uint8_t target);
int64_t bed_simd_parse_bed_chunk_avx2(const uint8_t *buf, size_t len, RawBedRec *out, size_t max_recs, size_t *bytes_consumed, int skip_headers);
uint64_t bed_simd_count_gt_u64_avx2(const uint64_t *ends, size_t n, uint64_t q_start);
void bed_simd_prefix_max_u64_avx2(const uint64_t *in, uint64_t *out, size_t n);
void bed_simd_revcomp_avx2(const uint8_t *src, uint8_t *dst, size_t len, int is_rna);

size_t bed_simd_find_byte_avx512(const uint8_t *buf, size_t len, uint8_t target);
int64_t bed_simd_parse_bed_chunk_avx512(const uint8_t *buf, size_t len, RawBedRec *out, size_t max_recs, size_t *bytes_consumed, int skip_headers);
uint64_t bed_simd_count_gt_u64_avx512(const uint64_t *ends, size_t n, uint64_t q_start);
void bed_simd_prefix_max_u64_avx512(const uint64_t *in, uint64_t *out, size_t n);
void bed_simd_revcomp_avx512(const uint8_t *src, uint8_t *dst, size_t len, int is_rna);
#endif

#ifdef __cplusplus
}
#endif

#endif
