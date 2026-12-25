#ifndef FASTQC_SIMD_H
#define FASTQC_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns active SIMD ISA name: "avx512", "avx2", or "scalar". */
const char *fastqc_simd_isa_name(void);

/*
 * Accumulate per-position A/C/G/T/N counts into uint8_t buffers (caller flushes
 * every <=255 reads via fastqc_flush_u8_to_u64) and return the count of G+C
 * bases within seq[0..gc_trunc_len].
 * All ASCII lowercase a/c/g/t/n are treated identically to uppercase A/C/G/T/N.
 */
uint32_t fastqc_accum_seq_u8(
    const uint8_t *seq,
    size_t len,
    size_t gc_trunc_len,
    uint8_t *acc_a,
    uint8_t *acc_c,
    uint8_t *acc_g,
    uint8_t *acc_t,
    uint8_t *acc_n
);

/* Add len bytes from src into uint64_t dst and zero src. */
void fastqc_flush_u8_to_u64(
    uint8_t *src,
    uint64_t *dst,
    size_t len
);

/*
 * Scan quality string of length len:
 * - updates qual_hist_qpos[(q & 0x7F) * stride + pos] += 1 for each pos in 0..len
 * - writes min byte, max byte, and sum of bytes into out_min, out_max, out_sum
 */
void fastqc_scan_qual(
    const uint8_t *qual,
    size_t len,
    uint16_t *qual_hist_qpos,
    size_t stride,
    uint8_t *out_min,
    uint8_t *out_max,
    uint64_t *out_sum
);

/*
 * Fused SIMD scan for the 3 default 12-bp FastQC adapters:
 *   0: AGATCGGAAGAG
 *   1: ATGGAATTCTCG
 *   2: CTGTCTCTTATA
 * Writes the first 0-based match position (or -1 if absent) into out_pos[3].
 * Case-insensitive for ASCII letters.
 */
void fastqc_scan_default_adapters(
    const uint8_t *seq,
    size_t len,
    int32_t out_pos[3]
);

/*
 * General SIMD scan for an arbitrary uppercase adapter sequence of length
 * adapter_len >= 1. Returns first 0-based match position or -1 if absent.
 */
int32_t fastqc_find_adapter(
    const uint8_t *seq,
    size_t len,
    const uint8_t *adapter,
    size_t adapter_len
);

/* Internal ISA implementations */
uint32_t fastqc_accum_seq_u8_scalar(
    const uint8_t *seq, size_t len, size_t gc_trunc_len,
    uint8_t *acc_a, uint8_t *acc_c, uint8_t *acc_g, uint8_t *acc_t, uint8_t *acc_n
);
void fastqc_flush_u8_to_u64_scalar(uint8_t *src, uint64_t *dst, size_t len);
void fastqc_scan_qual_scalar(
    const uint8_t *qual, size_t len, uint16_t *qual_hist_qpos, size_t stride,
    uint8_t *out_min, uint8_t *out_max, uint64_t *out_sum
);
void fastqc_scan_default_adapters_scalar(const uint8_t *seq, size_t len, int32_t out_pos[3]);
int32_t fastqc_find_adapter_scalar(const uint8_t *seq, size_t len, const uint8_t *adapter, size_t adapter_len);

#if defined(__x86_64__) || defined(_M_X64)
uint32_t fastqc_accum_seq_u8_avx2(
    const uint8_t *seq, size_t len, size_t gc_trunc_len,
    uint8_t *acc_a, uint8_t *acc_c, uint8_t *acc_g, uint8_t *acc_t, uint8_t *acc_n
);
void fastqc_flush_u8_to_u64_avx2(uint8_t *src, uint64_t *dst, size_t len);
void fastqc_scan_qual_avx2(
    const uint8_t *qual, size_t len, uint16_t *qual_hist_qpos, size_t stride,
    uint8_t *out_min, uint8_t *out_max, uint64_t *out_sum
);
void fastqc_scan_default_adapters_avx2(const uint8_t *seq, size_t len, int32_t out_pos[3]);
int32_t fastqc_find_adapter_avx2(const uint8_t *seq, size_t len, const uint8_t *adapter, size_t adapter_len);

uint32_t fastqc_accum_seq_u8_avx512(
    const uint8_t *seq, size_t len, size_t gc_trunc_len,
    uint8_t *acc_a, uint8_t *acc_c, uint8_t *acc_g, uint8_t *acc_t, uint8_t *acc_n
);
void fastqc_flush_u8_to_u64_avx512(uint8_t *src, uint64_t *dst, size_t len);
void fastqc_scan_qual_avx512(
    const uint8_t *qual, size_t len, uint16_t *qual_hist_qpos, size_t stride,
    uint8_t *out_min, uint8_t *out_max, uint64_t *out_sum
);
void fastqc_scan_default_adapters_avx512(const uint8_t *seq, size_t len, int32_t out_pos[3]);
int32_t fastqc_find_adapter_avx512(const uint8_t *seq, size_t len, const uint8_t *adapter, size_t adapter_len);
#endif

#ifdef __cplusplus
}
#endif

#endif /* FASTQC_SIMD_H */
