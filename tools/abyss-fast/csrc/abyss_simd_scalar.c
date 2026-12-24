#include "abyss_simd.h"

static inline uint8_t enc_byte(uint8_t c) {
    uint8_t u = (uint8_t)(c & 0xDFu);
    if (u == 'A') return 0u;
    if (u == 'C') return 1u;
    if (u == 'G') return 2u;
    if (u == 'T' || u == 'U') return 3u;
    return 4u;
}

void abyss_encode_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        dst[i] = enc_byte(src[i]);
    }
}

void abyss_revcomp_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = src[len - 1 - i];
        dst[i] = (b < 4u) ? (uint8_t)(3u - b) : 4u;
    }
}

uint64_t abyss_hash_kmer_u64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
