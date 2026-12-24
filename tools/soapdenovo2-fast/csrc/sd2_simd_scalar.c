#include "sd2_simd.h"

void sd2_encode_dna_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t c = src[i] | 0x20u;
        uint8_t v = 255u;
        if (c == 'a') v = 0u;
        else if (c == 'c') v = 1u;
        else if (c == 'g') v = 2u;
        else if (c == 't' || c == 'u') v = 3u;
        dst[i] = v;
    }
}
