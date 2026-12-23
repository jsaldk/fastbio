#include "bam_simd.h"

static const uint8_t SEQ_LUT[16] = {
    '=', 'A', 'C', 'M', 'G', 'R', 'S', 'V',
    'T', 'W', 'Y', 'H', 'K', 'D', 'B', 'N'
};

static const uint8_t COMP_LUT[16] = {
    '=', 'T', 'G', 'K', 'C', 'Y', 'S', 'B',
    'A', 'W', 'R', 'D', 'M', 'H', 'V', 'N'
};

static const uint8_t ASCII_TO_NT4[256] = {
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15, 0,15,15,
    15, 1,14, 2,13,15,15, 4,11,15,15,12,15, 3,15,15,
    15,15, 5, 6, 8,15, 7, 9,15,10,15,15,15,15,15,15,
    15, 1,14, 2,13,15,15, 4,11,15,15,12,15, 3,15,15,
    15,15, 5, 6, 8,15, 7, 9,15,10,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15
};

void bam_decode_seq_scalar(const uint8_t *packed, size_t l_seq, uint8_t *out) {
    size_t pairs = l_seq >> 1;
    for (size_t i = 0; i < pairs; i++) {
        uint8_t b = packed[i];
        out[2 * i]     = SEQ_LUT[b >> 4];
        out[2 * i + 1] = SEQ_LUT[b & 0x0F];
    }
    if (l_seq & 1) {
        out[l_seq - 1] = SEQ_LUT[packed[pairs] >> 4];
    }
}

void bam_decode_seq_revcomp_scalar(const uint8_t *packed, size_t l_seq, uint8_t *out) {
    for (size_t i = 0; i < l_seq; i++) {
        size_t src = l_seq - 1 - i;
        uint8_t b = packed[src >> 1];
        uint8_t nib = (src & 1) ? (b & 0x0F) : (b >> 4);
        out[i] = COMP_LUT[nib];
    }
}

void bam_encode_seq_scalar(const uint8_t *ascii, size_t l_seq, uint8_t *packed) {
    size_t pairs = l_seq >> 1;
    for (size_t i = 0; i < pairs; i++) {
        uint8_t hi = ASCII_TO_NT4[ascii[2 * i]];
        uint8_t lo = ASCII_TO_NT4[ascii[2 * i + 1]];
        packed[i] = (uint8_t)((hi << 4) | lo);
    }
    if (l_seq & 1) {
        packed[pairs] = (uint8_t)(ASCII_TO_NT4[ascii[l_seq - 1]] << 4);
    }
}

void bam_qual_to_ascii_scalar(const uint8_t *qual, size_t l_seq, uint8_t *out) {
    for (size_t i = 0; i < l_seq; i++) {
        out[i] = (uint8_t)(qual[i] + 33);
    }
}

void bam_qual_to_ascii_rev_scalar(const uint8_t *qual, size_t l_seq, uint8_t *out) {
    for (size_t i = 0; i < l_seq; i++) {
        out[i] = (uint8_t)(qual[l_seq - 1 - i] + 33);
    }
}

void bam_ascii_to_qual_scalar(const uint8_t *ascii, size_t l_seq, uint8_t *out) {
    for (size_t i = 0; i < l_seq; i++) {
        out[i] = (uint8_t)(ascii[i] - 33);
    }
}

uint32_t bam_sum_qual_ge15_scalar(const uint8_t *qual, size_t l_seq) {
    if (l_seq == 0 || qual[0] == 0xFF) return 0;
    uint32_t sum = 0;
    for (size_t i = 0; i < l_seq; i++) {
        uint8_t q = qual[i];
        if (q >= 15) sum += q;
    }
    return sum;
}
