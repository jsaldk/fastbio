#include "vf_simd.h"

size_t vf_encode_dna_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t valid = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = src[i] & 0xDFu;
        uint8_t code = 4;
        if (c == 'A') { code = 0; valid++; }
        else if (c == 'C') { code = 1; valid++; }
        else if (c == 'G') { code = 2; valid++; }
        else if (c == 'T') { code = 3; valid++; }
        dst[i] = code;
    }
    return valid;
}
