#ifndef MAKEBLASTDB_SIMD_H
#define MAKEBLASTDB_SIMD_H

#include <stddef.h>
#include <stdint.h>

#define MBDB_SIMD_AUTO   0
#define MBDB_SIMD_SCALAR 1
#define MBDB_SIMD_AVX2   2
#define MBDB_SIMD_AVX512 3

#define MBDB_CAP_AVX2    (1u << 0)
#define MBDB_CAP_AVX512  (1u << 1)

/* Runtime CPUID + XGETBV capability query. */
uint32_t mbdb_simd_caps(void);

/* Scan FASTA buffer for record start offsets (0 if check_zero && buf[0]=='>', plus i+1 where buf[i]=='\n' && buf[i+1]=='>'). */
size_t mbdb_scan_fasta_starts(
    const uint8_t *buf,
    size_t len,
    int check_zero,
    uint64_t base_off,
    uint64_t *out,
    size_t cap,
    int simd_mode);

/* Strip whitespace and encode ASCII protein FASTA sequence to NCBISTDAA (0..27).
 * Caller MUST provide dst with capacity >= len + 64 bytes.
 * Returns number of encoded residues written to dst, or SIZE_MAX on invalid character.
 * If invalid_char_out != NULL and an invalid char is encountered, stores that byte. */
size_t mbdb_encode_prot_strip(
    const uint8_t *src,
    size_t len,
    uint8_t *dst,
    uint8_t *invalid_char_out,
    int simd_mode);

/* Fast-path pure ACGTU (no ambiguity) nucleotide FASTA strip + 2-bit pack.
 * Caller MUST provide dst_2na with capacity >= (len / 4) + 64 bytes.
 * Returns 1 if pure ACGTU (writes total base count to *out_nbases and packed bytes + trailing remainder byte),
 * returns 0 if any ambiguous base (N/R/Y/...) is present (caller falls back to general 4NA+amb packer),
 * returns -1 on invalid character. */
int mbdb_pack_nucl_pure_acgt(
    const uint8_t *src,
    size_t len,
    uint8_t *dst_2na,
    size_t *out_nbases,
    uint8_t *invalid_char_out,
    int simd_mode);

/* Strip whitespace and encode ASCII nucleotide FASTA sequence to NCBI4NA (0..15; U/u->T=8).
 * Caller MUST provide dst with capacity >= len + 64 bytes.
 * Returns number of bases written, or SIZE_MAX on invalid character. */
size_t mbdb_encode_nucl_4na_strip(
    const uint8_t *src,
    size_t len,
    uint8_t *dst,
    uint8_t *invalid_char_out,
    int simd_mode);

/* Decode NCBISTDAA bytes (0..27) to ASCII protein characters.
 * Caller MUST provide dst with capacity >= len + 64 bytes. */
void mbdb_decode_prot_ncbistdaa(
    const uint8_t *src,
    size_t len,
    uint8_t *dst,
    int simd_mode);

/* Decode 2-bit packed BLAST4 nucleotide sequence (n_bases bases) to ASCII 'A','C','G','T'.
 * Caller MUST provide dst with capacity >= n_bases + 64 bytes. */
void mbdb_decode_nucl_2na(
    const uint8_t *src_2na,
    size_t n_bases,
    uint8_t *dst,
    int simd_mode);

/* Reverse-complement IUPAC ASCII nucleotide sequence (src and dst must not alias). */
void mbdb_revcomp_iupac(
    const uint8_t *src,
    uint8_t *dst,
    size_t len,
    int simd_mode);

/* Internal backend entry points */
size_t mbdb_scan_fasta_starts_scalar(const uint8_t *buf, size_t len, int check_zero, uint64_t base_off, uint64_t *out, size_t cap);
size_t mbdb_encode_prot_strip_scalar(const uint8_t *src, size_t len, uint8_t *dst, uint8_t *invalid_char_out);
int    mbdb_pack_nucl_pure_acgt_scalar(const uint8_t *src, size_t len, uint8_t *dst_2na, size_t *out_nbases, uint8_t *invalid_char_out);
size_t mbdb_encode_nucl_4na_strip_scalar(const uint8_t *src, size_t len, uint8_t *dst, uint8_t *invalid_char_out);
void   mbdb_decode_prot_ncbistdaa_scalar(const uint8_t *src, size_t len, uint8_t *dst);
void   mbdb_decode_nucl_2na_scalar(const uint8_t *src_2na, size_t n_bases, uint8_t *dst);
void   mbdb_revcomp_iupac_scalar(const uint8_t *src, uint8_t *dst, size_t len);

#if defined(__x86_64__) || defined(_M_X64)
size_t mbdb_scan_fasta_starts_avx2(const uint8_t *buf, size_t len, int check_zero, uint64_t base_off, uint64_t *out, size_t cap);
size_t mbdb_encode_prot_strip_avx2(const uint8_t *src, size_t len, uint8_t *dst, uint8_t *invalid_char_out);
int    mbdb_pack_nucl_pure_acgt_avx2(const uint8_t *src, size_t len, uint8_t *dst_2na, size_t *out_nbases, uint8_t *invalid_char_out);
size_t mbdb_encode_nucl_4na_strip_avx2(const uint8_t *src, size_t len, uint8_t *dst, uint8_t *invalid_char_out);
void   mbdb_decode_prot_ncbistdaa_avx2(const uint8_t *src, size_t len, uint8_t *dst);
void   mbdb_decode_nucl_2na_avx2(const uint8_t *src_2na, size_t n_bases, uint8_t *dst);
void   mbdb_revcomp_iupac_avx2(const uint8_t *src, uint8_t *dst, size_t len);

size_t mbdb_scan_fasta_starts_avx512(const uint8_t *buf, size_t len, int check_zero, uint64_t base_off, uint64_t *out, size_t cap);
size_t mbdb_encode_prot_strip_avx512(const uint8_t *src, size_t len, uint8_t *dst, uint8_t *invalid_char_out);
int    mbdb_pack_nucl_pure_acgt_avx512(const uint8_t *src, size_t len, uint8_t *dst_2na, size_t *out_nbases, uint8_t *invalid_char_out);
size_t mbdb_encode_nucl_4na_strip_avx512(const uint8_t *src, size_t len, uint8_t *dst, uint8_t *invalid_char_out);
void   mbdb_decode_prot_ncbistdaa_avx512(const uint8_t *src, size_t len, uint8_t *dst);
void   mbdb_decode_nucl_2na_avx512(const uint8_t *src_2na, size_t n_bases, uint8_t *dst);
void   mbdb_revcomp_iupac_avx512(const uint8_t *src, uint8_t *dst, size_t len);
#endif

#endif /* MAKEBLASTDB_SIMD_H */
