#if defined(__x86_64__)
#include "bam_simd.h"
#include <immintrin.h>

static const uint8_t SEQ_LUT_32[32] __attribute__((aligned(32))) = {
    '=', 'A', 'C', 'M', 'G', 'R', 'S', 'V',
    'T', 'W', 'Y', 'H', 'K', 'D', 'B', 'N',
    '=', 'A', 'C', 'M', 'G', 'R', 'S', 'V',
    'T', 'W', 'Y', 'H', 'K', 'D', 'B', 'N'
};

static const uint8_t COMP_LUT_32[32] __attribute__((aligned(32))) = {
    '=', 'T', 'G', 'K', 'C', 'Y', 'S', 'B',
    'A', 'W', 'R', 'D', 'M', 'H', 'V', 'N',
    '=', 'T', 'G', 'K', 'C', 'Y', 'S', 'B',
    'A', 'W', 'R', 'D', 'M', 'H', 'V', 'N'
};

static const uint8_t REV_SHUF_32[32] __attribute__((aligned(32))) = {
    15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
    15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
};

static inline void decode_with_lut_avx2(
    const uint8_t *packed, size_t l_seq, uint8_t *out, const uint8_t *lut32
) {
    const __m256i lut = _mm256_load_si256((const __m256i *)lut32);
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    size_t i = 0;
    size_t pairs = l_seq >> 1;
    while (i + 16 <= pairs) {
        __m128i p = _mm_loadu_si128((const __m128i *)(packed + i));
        __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), mask0f);
        __m128i lo = _mm_and_si128(p, mask0f);
        __m128i inter_lo = _mm_unpacklo_epi8(hi, lo);
        __m128i inter_hi = _mm_unpackhi_epi8(hi, lo);
        __m256i idx = _mm256_inserti128_si256(_mm256_castsi128_si256(inter_lo), inter_hi, 1);
        __m256i res = _mm256_shuffle_epi8(lut, idx);
        _mm256_storeu_si256((__m256i *)(out + 2 * i), res);
        i += 16;
    }
    for (; i < pairs; i++) {
        uint8_t b = packed[i];
        out[2 * i]     = lut32[b >> 4];
        out[2 * i + 1] = lut32[b & 0x0F];
    }
    if (l_seq & 1) {
        out[l_seq - 1] = lut32[packed[pairs] >> 4];
    }
}

static inline void reverse_inplace_avx2(uint8_t *buf, size_t n) {
    const __m256i shuf = _mm256_load_si256((const __m256i *)REV_SHUF_32);
    size_t lo = 0;
    size_t hi = n;
    while (lo + 64 <= hi) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(buf + lo));
        __m256i b = _mm256_loadu_si256((const __m256i *)(buf + hi - 32));
        a = _mm256_shuffle_epi8(a, shuf);
        a = _mm256_permute2x128_si256(a, a, 0x01);
        b = _mm256_shuffle_epi8(b, shuf);
        b = _mm256_permute2x128_si256(b, b, 0x01);
        _mm256_storeu_si256((__m256i *)(buf + hi - 32), a);
        _mm256_storeu_si256((__m256i *)(buf + lo), b);
        lo += 32;
        hi -= 32;
    }
    while (lo + 1 < hi) {
        uint8_t t = buf[lo];
        buf[lo] = buf[hi - 1];
        buf[hi - 1] = t;
        lo++;
        hi--;
    }
}

void bam_decode_seq_avx2(const uint8_t *packed, size_t l_seq, uint8_t *out) {
    decode_with_lut_avx2(packed, l_seq, out, SEQ_LUT_32);
}

void bam_decode_seq_revcomp_avx2(const uint8_t *packed, size_t l_seq, uint8_t *out) {
    decode_with_lut_avx2(packed, l_seq, out, COMP_LUT_32);
    reverse_inplace_avx2(out, l_seq);
}

void bam_qual_to_ascii_avx2(const uint8_t *qual, size_t l_seq, uint8_t *out) {
    const __m256i v33 = _mm256_set1_epi8(33);
    size_t i = 0;
    while (i + 32 <= l_seq) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(qual + i));
        _mm256_storeu_si256((__m256i *)(out + i), _mm256_add_epi8(v, v33));
        i += 32;
    }
    for (; i < l_seq; i++) {
        out[i] = (uint8_t)(qual[i] + 33);
    }
}

void bam_qual_to_ascii_rev_avx2(const uint8_t *qual, size_t l_seq, uint8_t *out) {
    const __m256i v33 = _mm256_set1_epi8(33);
    const __m256i shuf = _mm256_load_si256((const __m256i *)REV_SHUF_32);
    size_t i = 0;
    while (i + 32 <= l_seq) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(qual + l_seq - i - 32));
        v = _mm256_add_epi8(v, v33);
        v = _mm256_shuffle_epi8(v, shuf);
        v = _mm256_permute2x128_si256(v, v, 0x01);
        _mm256_storeu_si256((__m256i *)(out + i), v);
        i += 32;
    }
    for (; i < l_seq; i++) {
        out[i] = (uint8_t)(qual[l_seq - 1 - i] + 33);
    }
}

void bam_ascii_to_qual_avx2(const uint8_t *ascii, size_t l_seq, uint8_t *out) {
    const __m256i v33 = _mm256_set1_epi8(33);
    size_t i = 0;
    while (i + 32 <= l_seq) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(ascii + i));
        _mm256_storeu_si256((__m256i *)(out + i), _mm256_sub_epi8(v, v33));
        i += 32;
    }
    for (; i < l_seq; i++) {
        out[i] = (uint8_t)(ascii[i] - 33);
    }
}

uint32_t bam_sum_qual_ge15_avx2(const uint8_t *qual, size_t l_seq) {
    if (l_seq == 0 || qual[0] == 0xFF) return 0;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i thresh = _mm256_set1_epi8(14);
    __m256i acc = zero;
    size_t i = 0;
    while (i + 32 <= l_seq) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(qual + i));
        /* Unsigned >= 15 <=> max_epu8(v, 15) == v; or for qual <= 127: cmpgt_epi8(v, 14).
           Use unsigned safe comparison: max_epu8(v, 14) == 14 means v <= 14. */
        __m256i m = _mm256_cmpeq_epi8(_mm256_max_epu8(v, thresh), thresh);
        __m256i kept = _mm256_andnot_si256(m, v);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(kept, zero));
        i += 32;
    }
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, acc);
    uint32_t sum = (uint32_t)(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
    for (; i < l_seq; i++) {
        uint8_t q = qual[i];
        if (q >= 15) sum += q;
    }
    return sum;
}
#endif
