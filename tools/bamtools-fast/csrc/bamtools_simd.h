#ifndef BAMTOOLS_SIMD_H
#define BAMTOOLS_SIMD_H

#include <stddef.h>
#include <stdint.h>

#define BT_SIMD_SCALAR 0
#define BT_SIMD_AVX2   1
#define BT_SIMD_AVX512 2

int bt_simd_detect(void);

void bt_simd_stats_batch(
    const uint16_t *flags,
    const uint8_t *mapqs,
    size_t n,
    uint64_t out[16],
    int level
);

void bt_simd_filter_batch(
    const uint16_t *flags,
    const uint8_t *mapqs,
    size_t n,
    uint16_t req_bits,
    uint16_t exc_bits,
    uint8_t min_mapq,
    uint8_t max_mapq,
    uint8_t exact_mode,
    uint16_t exact_flag,
    uint8_t *out_mask,
    int level
);

void bt_simd_decode_seq(
    const uint8_t *packed,
    size_t len,
    uint8_t *out,
    int level
);

void bt_simd_encode_qual(
    const uint8_t *qual,
    size_t len,
    uint8_t *out,
    int level
);

uint32_t bt_crc32(uint32_t crc, const uint8_t *buf, size_t len);

#endif
