#if defined(__x86_64__)
#include "bam_simd.h"
#include <immintrin.h>

static const uint8_t SEQ_LUT_64[64] __attribute__((aligned(64))) = {
    '=', 'A', 'C', 'M', 'G', 'R', 'S', 'V', 'T', 'W', 'Y', 'H', 'K', 'D', 'B', 'N',
    '=', 'A', 'C', 'M', 'G', 'R', 'S', 'V', 'T', 'W', 'Y', 'H', 'K', 'D', 'B', 'N',
    '=', 'A', 'C', 'M', 'G', 'R', 'S', 'V', 'T', 'W', 'Y', 'H', 'K', 'D', 'B', 'N',
    '=', 'A', 'C', 'M', 'G', 'R', 'S', 'V', 'T', 'W', 'Y', 'H', 'K', 'D', 'B', 'N'
};

static const uint8_t COMP_LUT_64[64] __attribute__((aligned(64))) = {
    '=', 'T', 'G', 'K', 'C', 'Y', 'S', 'B', 'A', 'W', 'R', 'D', 'M', 'H', 'V', 'N',
    '=', 'T', 'G', 'K', 'C', 'Y', 'S', 'B', 'A', 'W', 'R', 'D', 'M', 'H', 'V', 'N',
    '=', 'T', 'G', 'K', 'C', 'Y', 'S', 'B', 'A', 'W', 'R', 'D', 'M', 'H', 'V', 'N',
    '=', 'T', 'G', 'K', 'C', 'Y', 'S', 'B', 'A', 'W', 'R', 'D', 'M', 'H', 'V', 'N'
};

static const uint8_t REV_SHUF_64[64] __attribute__((aligned(64))) = {
    15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
    15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
    15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
    15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
};

static inline __m512i reverse_vec64(__m512i v, __m512i shuf) {
    v = _mm512_shuffle_epi8(v, shuf);
    return _mm512_shuffle_i64x2(v, v, 0x1B);
}

static inline void decode_with_lut_avx512(
    const uint8_t *packed, size_t l_seq, uint8_t *out, const uint8_t *lut64
) {
    const __m512i lut = _mm512_load_si512((const void *)lut64);
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    size_t i = 0;
    size_t pairs = l_seq >> 1;
    while (i + 32 <= pairs) {
        __m128i p0 = _mm_loadu_si128((const __m128i *)(packed + i));
        __m128i p1 = _mm_loadu_si128((const __m128i *)(packed + i + 16));
        __m128i hi0 = _mm_and_si128(_mm_srli_epi16(p0, 4), mask0f);
        __m128i lo0 = _mm_and_si128(p0, mask0f);
        __m128i hi1 = _mm_and_si128(_mm_srli_epi16(p1, 4), mask0f);
        __m128i lo1 = _mm_and_si128(p1, mask0f);

        __m256i v0 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(hi0, lo0)),
            _mm_unpackhi_epi8(hi0, lo0), 1);
        __m256i v1 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(hi1, lo1)),
            _mm_unpackhi_epi8(hi1, lo1), 1);
        __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1);
        __m512i res = _mm512_shuffle_epi8(lut, idx);
        _mm512_storeu_si512((void *)(out + 2 * i), res);
        i += 32;
    }
    if (i + 16 <= pairs) {
        const __m256i lut256 = _mm256_load_si256((const __m256i *)lut64);
        __m128i p = _mm_loadu_si128((const __m128i *)(packed + i));
        __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), mask0f);
        __m128i lo = _mm_and_si128(p, mask0f);
        __m256i idx = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(hi, lo)),
            _mm_unpackhi_epi8(hi, lo), 1);
        _mm256_storeu_si256((__m256i *)(out + 2 * i), _mm256_shuffle_epi8(lut256, idx));
        i += 16;
    }
    for (; i < pairs; i++) {
        uint8_t b = packed[i];
        out[2 * i]     = lut64[b >> 4];
        out[2 * i + 1] = lut64[b & 0x0F];
    }
    if (l_seq & 1) {
        out[l_seq - 1] = lut64[packed[pairs] >> 4];
    }
}

static inline void reverse_inplace_avx512(uint8_t *buf, size_t n) {
    const __m512i shuf = _mm512_load_si512((const void *)REV_SHUF_64);
    size_t lo = 0;
    size_t hi = n;
    while (lo + 128 <= hi) {
        __m512i a = _mm512_loadu_si512((const void *)(buf + lo));
        __m512i b = _mm512_loadu_si512((const void *)(buf + hi - 64));
        a = reverse_vec64(a, shuf);
        b = reverse_vec64(b, shuf);
        _mm512_storeu_si512((void *)(buf + hi - 64), a);
        _mm512_storeu_si512((void *)(buf + lo), b);
        lo += 64;
        hi -= 64;
    }
    while (lo + 1 < hi) {
        uint8_t t = buf[lo];
        buf[lo] = buf[hi - 1];
        buf[hi - 1] = t;
        lo++;
        hi--;
    }
}

void bam_decode_seq_avx512(const uint8_t *packed, size_t l_seq, uint8_t *out) {
    decode_with_lut_avx512(packed, l_seq, out, SEQ_LUT_64);
}

void bam_decode_seq_revcomp_avx512(const uint8_t *packed, size_t l_seq, uint8_t *out) {
    decode_with_lut_avx512(packed, l_seq, out, COMP_LUT_64);
    reverse_inplace_avx512(out, l_seq);
}

void bam_qual_to_ascii_avx512(const uint8_t *qual, size_t l_seq, uint8_t *out) {
    const __m512i v33 = _mm512_set1_epi8(33);
    size_t i = 0;
    while (i + 64 <= l_seq) {
        __m512i v = _mm512_loadu_si512((const void *)(qual + i));
        _mm512_storeu_si512((void *)(out + i), _mm512_add_epi8(v, v33));
        i += 64;
    }
    for (; i < l_seq; i++) {
        out[i] = (uint8_t)(qual[i] + 33);
    }
}

void bam_qual_to_ascii_rev_avx512(const uint8_t *qual, size_t l_seq, uint8_t *out) {
    const __m512i v33 = _mm512_set1_epi8(33);
    const __m512i shuf = _mm512_load_si512((const void *)REV_SHUF_64);
    size_t i = 0;
    while (i + 64 <= l_seq) {
        __m512i v = _mm512_loadu_si512((const void *)(qual + l_seq - i - 64));
        v = _mm512_add_epi8(v, v33);
        v = reverse_vec64(v, shuf);
        _mm512_storeu_si512((void *)(out + i), v);
        i += 64;
    }
    for (; i < l_seq; i++) {
        out[i] = (uint8_t)(qual[l_seq - 1 - i] + 33);
    }
}

void bam_ascii_to_qual_avx512(const uint8_t *ascii, size_t l_seq, uint8_t *out) {
    const __m512i v33 = _mm512_set1_epi8(33);
    size_t i = 0;
    while (i + 64 <= l_seq) {
        __m512i v = _mm512_loadu_si512((const void *)(ascii + i));
        _mm512_storeu_si512((void *)(out + i), _mm512_sub_epi8(v, v33));
        i += 64;
    }
    for (; i < l_seq; i++) {
        out[i] = (uint8_t)(ascii[i] - 33);
    }
}

uint32_t bam_sum_qual_ge15_avx512(const uint8_t *qual, size_t l_seq) {
    if (l_seq == 0 || qual[0] == 0xFF) return 0;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i thresh = _mm512_set1_epi8(15);
    __m512i acc = zero;
    size_t i = 0;
    while (i + 64 <= l_seq) {
        __m512i v = _mm512_loadu_si512((const void *)(qual + i));
        __mmask64 mask = _mm512_cmpge_epu8_mask(v, thresh);
        __m512i kept = _mm512_maskz_mov_epi8(mask, v);
        acc = _mm512_add_epi64(acc, _mm512_sad_epu8(kept, zero));
        i += 64;
    }
    uint64_t lanes[8];
    _mm512_storeu_si512((void *)lanes, acc);
    uint32_t sum = (uint32_t)(lanes[0] + lanes[1] + lanes[2] + lanes[3] +
                              lanes[4] + lanes[5] + lanes[6] + lanes[7]);
    for (; i < l_seq; i++) {
        uint8_t q = qual[i];
        if (q >= 15) sum += q;
    }
    return sum;
}
#endif
