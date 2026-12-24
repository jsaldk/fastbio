#include "wm_simd.h"

int wm_encode_dna_strict_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    int any_bad = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = src[i] | 0x20u;
        uint8_t v;
        if (c == 'a')      v = 0u;
        else if (c == 'c') v = 1u;
        else if (c == 'g') v = 2u;
        else if (c == 't') v = 3u;
        else { v = 4u; any_bad = 1; }
        dst[i] = v;
    }
    return any_bad;
}

int wm_encode_dna_dust_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    int any_n = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t raw = src[i];
        uint8_t c = raw | 0x20u;
        uint8_t v;
        if (c == 'c')                     v = 1u;
        else if (c == 'g')                v = 2u;
        else if (c == 't' || c == 'u')    v = 3u;
        else if (c == 'n' || raw == '-') { v = 4u; any_n = 1; }
        else                              v = 0u;
        dst[i] = v;
    }
    return any_n;
}

void wm_pack_triplets_scalar(const uint8_t *dna, uint8_t *tri, size_t len) {
    if (len < 3) return;
    size_t n = len - 2;
    for (size_t i = 0; i < n; ++i) {
        tri[i] = (uint8_t)((dna[i] << 4) | (dna[i + 1] << 2) | dna[i + 2]);
    }
}

void wm_normalize_upper_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = src[i];
        if (c >= 'a' && c <= 'z') c = (uint8_t)(c - 32u);
        if (c == 'U') c = 'T';
        dst[i] = c;
    }
}

void wm_extract_canon_batch_scalar(
    const uint8_t *dna,
    size_t len,
    uint32_t unit_len,
    uint32_t *out_canon
) {
    if (len < (size_t)unit_len || unit_len == 0 || unit_len > 16) return;
    uint32_t mask = (unit_len == 16u) ? 0xFFFFFFFFu : ((1u << (2u * unit_len)) - 1u);
    uint32_t shift = 2u * (unit_len - 1u);
    uint32_t u = 0u;
    uint32_t rc = 0u;
    for (uint32_t i = 0; i < unit_len - 1u; ++i) {
        uint32_t b = (uint32_t)dna[i];
        u = ((u << 2) | b) & mask;
        rc = (rc >> 2) | ((b ^ 3u) << shift);
    }
    size_t n_out = len - (size_t)unit_len + 1u;
    for (size_t i = 0; i < n_out; ++i) {
        uint32_t b = (uint32_t)dna[i + unit_len - 1u];
        u = ((u << 2) | b) & mask;
        rc = (rc >> 2) | ((b ^ 3u) << shift);
        out_canon[i] = (u < rc) ? u : rc;
    }
}

void wm_classify_prefix_windows_scalar(
    const uint32_t *prefix,
    size_t n_win,
    uint32_t k_units,
    uint32_t ext_sum,
    uint32_t thr_sum,
    uint16_t *out_ext_bits,
    uint16_t *out_trig_bits
) {
    size_t n_groups = (n_win + 15u) >> 4;
    for (size_t g = 0; g < n_groups; ++g) {
        size_t base = g << 4;
        size_t lim = n_win - base;
        if (lim > 16u) lim = 16u;
        uint16_t eb = 0u;
        uint16_t tb = 0u;
        for (size_t j = 0; j < lim; ++j) {
            uint32_t s = prefix[base + j + k_units] - prefix[base + j];
            if (s >= thr_sum) {
                tb |= (uint16_t)(1u << j);
                eb |= (uint16_t)(1u << j);
            } else if (s >= ext_sum) {
                eb |= (uint16_t)(1u << j);
            }
        }
        out_ext_bits[g] = eb;
        out_trig_bits[g] = tb;
    }
}
