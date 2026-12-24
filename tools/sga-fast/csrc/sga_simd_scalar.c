#include "sga_simd.h"
#include <string.h>

static inline uint8_t enc_base(uint8_t c) {
    uint8_t u = c & 0xDFu;
    if (u == 'A') return 0;
    if (u == 'C') return 1;
    if (u == 'G') return 2;
    if (u == 'T' || u == 'U') return 3;
    return 4;
}

void sga_encode_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; i++) {
        dst[i] = enc_base(src[i]);
    }
}

void sga_revcomp_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; i++) {
        uint8_t b = src[len - 1 - i];
        dst[i] = (b < 4) ? (uint8_t)(3u - b) : 4u;
    }
}

int sga_prefix_eq_scalar(const uint8_t *a, const uint8_t *b, size_t len) {
    if (len == 0) return 1;
    return memcmp(a, b, len) == 0;
}

size_t sga_count_mismatches_scalar(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t mm = 0;
    for (size_t i = 0; i < len; i++) {
        mm += (a[i] != b[i]);
    }
    return mm;
}

size_t sga_mismatches_at_most_scalar(const uint8_t *a, const uint8_t *b, size_t len, size_t max_mm) {
    size_t mm = 0;
    for (size_t i = 0; i < len; i++) {
        if (a[i] != b[i]) {
            mm++;
            if (mm > max_mm) return mm;
        }
    }
    return mm;
}

size_t sga_count_low_qual_scalar(const uint8_t *qual, size_t len, uint8_t cutoff_ascii) {
    size_t cnt = 0;
    for (size_t i = 0; i < len; i++) {
        cnt += (qual[i] <= cutoff_ascii);
    }
    return cnt;
}
