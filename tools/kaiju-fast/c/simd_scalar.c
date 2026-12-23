/* Copyright (c) 2026 jsaldk
 * Licensed under GPL-3.0-or-later */

#include "simd_kernels.h"
#include <string.h>

static inline uint64_t kaiju_eq_mask64(const uint8_t *half, uint8_t c) {
    const uint64_t pat = (uint64_t)c * 0x0101010101010101ULL;
    uint64_t mask = 0ULL;
    for (int w = 0; w < 8; ++w) {
        uint64_t v;
        memcpy(&v, half + (size_t)w * 8U, 8U);
        const uint64_t x = v ^ pat;
        const uint64_t eq = (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
        const uint64_t bits = ((eq >> 7) * 0x0102040810204080ULL) >> 56;
        mask |= (bits << (w * 8));
    }
    return mask;
}

#define KAIJU_PREFIX kaiju_scalar
#include "simd_fmi_impl.h"
#undef KAIJU_PREFIX

void kaiju_scalar_dna_to_2bit_pair(const uint8_t *dna, size_t len, uint8_t *fwd, uint8_t *rc) {
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = dna[i] | 0x20U;
        if (b == 'a') {
            fwd[i] = 0U;
            rc[i]  = 3U;
        } else if (b == 'c') {
            fwd[i] = 1U;
            rc[i]  = 2U;
        } else if (b == 'g') {
            fwd[i] = 2U;
            rc[i]  = 1U;
        } else if (b == 't' || b == 'u') {
            fwd[i] = 3U;
            rc[i]  = 0U;
        } else {
            fwd[i] = 0xFFU;
            rc[i]  = 0xFFU;
        }
    }
}
