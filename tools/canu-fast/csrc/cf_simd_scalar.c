#include "cf_simd.h"

static inline uint8_t cf_base_code(uint8_t c) {
    uint8_t u = c & 0xDFu; /* fast ASCII uppercase for letters */
    if (u == 'A') return 0u;
    if (u == 'C') return 1u;
    if (u == 'G') return 2u;
    if (u == 'T' || u == 'U') return 3u;
    return 4u;
}

static void encode_acgt_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        dst[i] = cf_base_code(src[i]);
    }
}

static uint32_t sorted_u64_intersect_scalar(
    const uint64_t *a, size_t na,
    const uint64_t *b, size_t nb
) {
    size_t i = 0, j = 0;
    uint32_t count = 0;
    while (i < na && j < nb) {
        uint64_t va = a[i];
        uint64_t vb = b[j];
        if (va == vb) {
            ++count;
            ++i;
            ++j;
        } else if (va < vb) {
            ++i;
        } else {
            ++j;
        }
    }
    return count;
}

static size_t count_matches_u8_scalar(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t m = 0;
    for (size_t i = 0; i < len; ++i) {
        m += (a[i] == b[i]) ? 1u : 0u;
    }
    return m;
}

static uint32_t revcomp_2bit_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = src[len - 1u - i];
        dst[i] = (c < 4u) ? (uint8_t)(3u - c) : 4u;
    }
    return (uint32_t)len;
}

static const CfSimdOps SCALAR_OPS = {
    CF_SIMD_SCALAR,
    "scalar",
    encode_acgt_scalar,
    sorted_u64_intersect_scalar,
    count_matches_u8_scalar,
    revcomp_2bit_scalar,
};

const CfSimdOps *cf_simd_ops_scalar(void) {
    return &SCALAR_OPS;
}
