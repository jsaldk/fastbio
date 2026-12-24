#ifndef CDBFASTA_SIMD_H
#define CDBFASTA_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CDBFASTA_SIMD_AUTO   0
#define CDBFASTA_SIMD_SCALAR 1
#define CDBFASTA_SIMD_AVX2   2
#define CDBFASTA_SIMD_AVX512 3

#define CDBFASTA_CAP_AVX2    (1u << 0)
#define CDBFASTA_CAP_AVX512  (1u << 1)

uint32_t cdbfasta_simd_caps(void);

size_t cdbfasta_scan_fasta_starts(
    const uint8_t *buf,
    size_t len,
    uint8_t delim,
    int check_zero,
    uint64_t base_off,
    uint64_t *out,
    size_t cap,
    int simd_mode);

size_t cdbfasta_scan_newlines(
    const uint8_t *buf,
    size_t len,
    uint64_t base_off,
    uint64_t *out,
    size_t cap,
    int simd_mode);

size_t cdbfasta_find_byte(
    const uint8_t *buf,
    size_t len,
    uint8_t needle,
    int simd_mode);

void cdbfasta_ascii_tolower(
    const uint8_t *src,
    uint8_t *dst,
    size_t len,
    int simd_mode);

void cdbfasta_djb_hash_batch(
    const uint8_t *buf,
    const uint64_t *offs,
    const uint32_t *lens,
    size_t n,
    int to_lower,
    uint32_t *out_hashes);

/* Internal per-ISA implementations */
size_t cdbfasta_scan_fasta_starts_scalar(
    const uint8_t *buf, size_t len, uint8_t delim, int check_zero,
    uint64_t base_off, uint64_t *out, size_t cap);
size_t cdbfasta_scan_newlines_scalar(
    const uint8_t *buf, size_t len, uint64_t base_off, uint64_t *out, size_t cap);
size_t cdbfasta_find_byte_scalar(const uint8_t *buf, size_t len, uint8_t needle);
void cdbfasta_ascii_tolower_scalar(const uint8_t *src, uint8_t *dst, size_t len);

#if defined(__x86_64__) || defined(_M_X64)
size_t cdbfasta_scan_fasta_starts_avx2(
    const uint8_t *buf, size_t len, uint8_t delim, int check_zero,
    uint64_t base_off, uint64_t *out, size_t cap);
size_t cdbfasta_scan_newlines_avx2(
    const uint8_t *buf, size_t len, uint64_t base_off, uint64_t *out, size_t cap);
size_t cdbfasta_find_byte_avx2(const uint8_t *buf, size_t len, uint8_t needle);
void cdbfasta_ascii_tolower_avx2(const uint8_t *src, uint8_t *dst, size_t len);

size_t cdbfasta_scan_fasta_starts_avx512(
    const uint8_t *buf, size_t len, uint8_t delim, int check_zero,
    uint64_t base_off, uint64_t *out, size_t cap);
size_t cdbfasta_scan_newlines_avx512(
    const uint8_t *buf, size_t len, uint64_t base_off, uint64_t *out, size_t cap);
size_t cdbfasta_find_byte_avx512(const uint8_t *buf, size_t len, uint8_t needle);
void cdbfasta_ascii_tolower_avx512(const uint8_t *src, uint8_t *dst, size_t len);
#endif

#ifdef __cplusplus
}
#endif

#endif
