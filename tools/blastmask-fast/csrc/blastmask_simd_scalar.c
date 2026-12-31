#include "blastmask_simd.h"
#include <string.h>

/* Standard 20 AA alphabet (0..19), 20 = non-standard/bogus. */
static const uint8_t AA_TABLE[256] = {
    [0 ... 255] = 20,
    ['A'] = 0,  ['a'] = 0,
    ['C'] = 1,  ['c'] = 1,
    ['D'] = 2,  ['d'] = 2,
    ['E'] = 3,  ['e'] = 3,
    ['F'] = 4,  ['f'] = 4,
    ['G'] = 5,  ['g'] = 5,
    ['H'] = 6,  ['h'] = 6,
    ['I'] = 7,  ['i'] = 7,
    ['K'] = 8,  ['k'] = 8,
    ['L'] = 9,  ['l'] = 9,
    ['M'] = 10, ['m'] = 10,
    ['N'] = 11, ['n'] = 11,
    ['P'] = 12, ['p'] = 12,
    ['Q'] = 13, ['q'] = 13,
    ['R'] = 14, ['r'] = 14,
    ['S'] = 15, ['s'] = 15,
    ['T'] = 16, ['t'] = 16,
    ['V'] = 17, ['v'] = 17,
    ['W'] = 18, ['w'] = 18,
    ['Y'] = 19, ['y'] = 19,
};

/*
 * DNA encoding:
 *   A=0, C=1, G=2, T/U=3, N/'-'=4, other IUPAC (RYSWKMBDHV) = 0.
 */
static const uint8_t DNA_TABLE[256] = {
    [0 ... 255] = 0,
    ['A'] = 0, ['a'] = 0,
    ['C'] = 1, ['c'] = 1,
    ['G'] = 2, ['g'] = 2,
    ['T'] = 3, ['t'] = 3,
    ['U'] = 3, ['u'] = 3,
    ['N'] = 4, ['n'] = 4,
    ['-'] = 4,
};

int blastmask_encode_aa_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    uint8_t any_bogus = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t v = AA_TABLE[src[i]];
        dst[i] = v;
        any_bogus |= (uint8_t)(v == 20);
    }
    return (int)any_bogus;
}

int blastmask_encode_dna_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    uint8_t any_n = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t v = DNA_TABLE[src[i]];
        dst[i] = v;
        any_n |= (uint8_t)(v == 4);
    }
    return (int)any_n;
}

void blastmask_pack_triplets_scalar(const uint8_t *dna, uint8_t *tri, size_t len) {
    if (len < 3) return;
    size_t n = len - 2;
    for (size_t i = 0; i < n; i++) {
        tri[i] = (uint8_t)((dna[i] << 4) | (dna[i + 1] << 2) | dna[i + 2]);
    }
}

void blastmask_normalize_upper_scalar(const uint8_t *src, uint8_t *dst, size_t len, int mode) {
    if (mode == 0) {
        for (size_t i = 0; i < len; i++) {
            uint8_t b = src[i];
            if (b >= 'a' && b <= 'z') b = (uint8_t)(b - 32);
            if (b == '*' || b == '-') b = 'X';
            dst[i] = b;
        }
    } else {
        for (size_t i = 0; i < len; i++) {
            uint8_t b = src[i];
            if (b >= 'a' && b <= 'z') b = (uint8_t)(b - 32);
            if (b == 'U') b = 'T';
            else if (b == '-') b = 'N';
            dst[i] = b;
        }
    }
}

size_t blastmask_seg_has_trigger_scalar(
    const uint8_t *aa,
    size_t len,
    uint32_t window,
    const double *delta_clog2c,
    const double *thresh_lo
) {
    if (window == 0 || len < (size_t)window) return 0;
    size_t n_win = len - (size_t)window + 1;
    uint32_t counts[21];
    for (int k = 0; k < 21; k++) counts[k] = 0;

    double sum_cl = 0.0;
    for (size_t i = 0; i < (size_t)window; i++) {
        uint8_t a = aa[i];
        uint32_t c = counts[a];
        counts[a] = c + 1;
        if (a < 20) {
            sum_cl += delta_clog2c[c];
        }
    }

    uint32_t bogus = counts[20];
    if (bogus <= 2u && window > bogus) {
        uint32_t valid = window - bogus;
        if (sum_cl >= thresh_lo[valid]) {
            return 0;
        }
    }

    for (size_t i = 1; i < n_win; i++) {
        uint8_t out_a = aa[i - 1];
        uint8_t in_a = aa[i + (size_t)window - 1];
        if (out_a != in_a) {
            uint32_t co = counts[out_a];
            counts[out_a] = co - 1;
            if (out_a < 20) {
                sum_cl -= delta_clog2c[co - 1];
            }
            uint32_t ci = counts[in_a];
            counts[in_a] = ci + 1;
            if (in_a < 20) {
                sum_cl += delta_clog2c[ci];
            }
        }
        bogus = counts[20];
        if (bogus <= 2u && window > bogus) {
            uint32_t valid = window - bogus;
            if (sum_cl >= thresh_lo[valid]) {
                return i;
            }
        }
    }
    return n_win;
}

size_t blastmask_find_newline_scalar(const uint8_t *src, size_t len) {
    const uint8_t *p = (const uint8_t *)memchr(src, '\n', len);
    return p ? (size_t)(p - src) : len;
}

size_t blastmask_find_next_trigger_scalar(const double *h, size_t n, size_t start, double locut) {
    for (size_t i = start; i < n; i++) {
        double v = h[i];
        if (v >= 0.0 && v <= locut) {
            return i;
        }
    }
    return n;
}
