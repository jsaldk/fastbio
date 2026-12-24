#include "bwt1_simd.h"

uint32_t bwt1_encode_dna_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    uint32_t ambig = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = src[i] & 0xDFu;
        uint8_t v = 4;
        if (c == 'A') v = 0;
        else if (c == 'C') v = 1;
        else if (c == 'G') v = 2;
        else if (c == 'T') v = 3;
        else ambig++;
        dst[i] = v;
    }
    return ambig;
}

void bwt1_revcomp_codes_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = src[len - 1 - i];
        dst[i] = (c < 4u) ? (uint8_t)(c ^ 3u) : 4u;
    }
}

void bwt1_unpack_ref_scalar(const uint8_t *packed, uint32_t start_off, uint32_t len, uint8_t *dst) {
    uint32_t pos = start_off;
    uint32_t i = 0;
    while (i < len && (pos & 3u) != 0u) {
        uint8_t b = packed[pos >> 2];
        dst[i++] = (uint8_t)((b >> ((pos & 3u) << 1)) & 3u);
        pos++;
    }
    uint32_t byte_idx = pos >> 2;
    while (i + 4u <= len) {
        uint8_t b = packed[byte_idx++];
        dst[i]     = (uint8_t)(b & 3u);
        dst[i + 1] = (uint8_t)((b >> 2) & 3u);
        dst[i + 2] = (uint8_t)((b >> 4) & 3u);
        dst[i + 3] = (uint8_t)((b >> 6) & 3u);
        i += 4u;
    }
    pos = byte_idx << 2;
    while (i < len) {
        uint8_t b = packed[pos >> 2];
        dst[i++] = (uint8_t)((b >> ((pos & 3u) << 1)) & 3u);
        pos++;
    }
}

void bwt1_verify_unpacked_scalar(
    const uint8_t *read_codes,
    const uint8_t *read_quals,
    const uint8_t *ref_codes,
    uint32_t len,
    uint32_t seed_start,
    uint32_t seed_end,
    uint32_t *out_seed_mms,
    uint32_t *out_total_mms,
    uint32_t *out_qual_sum)
{
    uint32_t seed_mms = 0;
    uint32_t total_mms = 0;
    uint32_t qual_sum = 0;
    for (uint32_t i = 0; i < len; ++i) {
        uint8_t rc = read_codes[i];
        if (rc != ref_codes[i]) {
            total_mms++;
            qual_sum += (uint32_t)read_quals[i];
            if (i >= seed_start && i < seed_end) {
                seed_mms++;
            }
        }
    }
    *out_seed_mms = seed_mms;
    *out_total_mms = total_mms;
    *out_qual_sum = qual_sum;
}
