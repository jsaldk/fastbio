#include "bwt1_simd.h"
#include <immintrin.h>

uint32_t bwt1_encode_dna_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    uint32_t ambig = 0;
    const __m256i v_mask = _mm256_set1_epi8((char)0xDF);
    const __m256i v_A    = _mm256_set1_epi8('A');
    const __m256i v_C    = _mm256_set1_epi8('C');
    const __m256i v_G    = _mm256_set1_epi8('G');
    const __m256i v_T    = _mm256_set1_epi8('T');
    const __m256i v_0    = _mm256_set1_epi8(0);
    const __m256i v_1    = _mm256_set1_epi8(1);
    const __m256i v_2    = _mm256_set1_epi8(2);
    const __m256i v_3    = _mm256_set1_epi8(3);
    const __m256i v_4    = _mm256_set1_epi8(4);

    for (; i + 32 <= len; i += 32) {
        __m256i raw = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i up  = _mm256_and_si256(raw, v_mask);
        __m256i mA  = _mm256_cmpeq_epi8(up, v_A);
        __m256i mC  = _mm256_cmpeq_epi8(up, v_C);
        __m256i mG  = _mm256_cmpeq_epi8(up, v_G);
        __m256i mT  = _mm256_cmpeq_epi8(up, v_T);

        __m256i res = v_4;
        res = _mm256_blendv_epi8(res, v_0, mA);
        res = _mm256_blendv_epi8(res, v_1, mC);
        res = _mm256_blendv_epi8(res, v_2, mG);
        res = _mm256_blendv_epi8(res, v_3, mT);
        _mm256_storeu_si256((__m256i *)(dst + i), res);

        __m256i valid = _mm256_or_si256(_mm256_or_si256(mA, mC), _mm256_or_si256(mG, mT));
        uint32_t vmask = (uint32_t)_mm256_movemask_epi8(valid);
        ambig += (uint32_t)__builtin_popcount(~vmask);
    }
    if (i < len) {
        ambig += bwt1_encode_dna_scalar(src + i, dst + i, len - i);
    }
    return ambig;
}

void bwt1_revcomp_codes_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i v_rev = _mm256_set_epi8(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m256i v_3 = _mm256_set1_epi8(3);
    const __m256i v_4 = _mm256_set1_epi8(4);

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        size_t s_off = len - i - 32;
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + s_off));
        __m256i shuf = _mm256_shuffle_epi8(v, v_rev);
        __m256i swapped = _mm256_permute2x128_si256(shuf, shuf, 0x01);
        __m256i comp = _mm256_xor_si256(swapped, v_3);
        __m256i is_ambig = _mm256_cmpgt_epi8(swapped, v_3);
        __m256i out = _mm256_blendv_epi8(comp, v_4, is_ambig);
        _mm256_storeu_si256((__m256i *)(dst + i), out);
    }
    for (; i < len; ++i) {
        uint8_t c = src[len - 1 - i];
        dst[i] = (c < 4u) ? (uint8_t)(c ^ 3u) : 4u;
    }
}

void bwt1_unpack_ref_avx2(const uint8_t *packed, uint32_t start_off, uint32_t len, uint8_t *dst) {
    uint32_t pos = start_off;
    uint32_t i = 0;
    while (i < len && (pos & 3u) != 0u) {
        uint8_t b = packed[pos >> 2];
        dst[i++] = (uint8_t)((b >> ((pos & 3u) << 1)) & 3u);
        pos++;
    }
    uint32_t byte_idx = pos >> 2;
    const __m256i v_mask3 = _mm256_set1_epi8(3);
    const __m256i v_rep4 = _mm256_set_epi8(
        7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4,
        3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    /* We unpack 8 bytes -> 32 bases per iteration */
    while (i + 32u <= len) {
        uint64_t w;
        __builtin_memcpy(&w, packed + byte_idx, 8);
        byte_idx += 8;
        __m128i lo = _mm_cvtsi64_si128((long long)w);
        __m256i dup = _mm256_broadcastsi128_si256(lo);
        __m256i b = _mm256_shuffle_epi8(dup, v_rep4);
        /* Lane 0 has bytes 0..3 repeated 4x; lane 1 has bytes 4..7 repeated 4x.
           Shift each 32-bit group of 4 identical bytes by 0, 2, 4, 6 bits:
           use 4 lanes via bit shifts on u32 then mask! */
        __m256i s0 = b;
        __m256i s1 = _mm256_srli_epi16(b, 2);
        __m256i s2 = _mm256_srli_epi16(b, 4);
        __m256i s3 = _mm256_srli_epi16(b, 6);
        __m256i m01 = _mm256_blend_epi16(s0, _mm256_and_si256(_mm256_slli_epi16(s1, 8), _mm256_set1_epi16((short)0xFF00)), 0xAA);
        /* Simpler and faster exact unpack of 8 bytes -> 32 bases using 4-byte SIMD lanes: */
        (void)m01;
        __m256i b0 = _mm256_and_si256(s0, _mm256_set1_epi32(0x00000003));
        __m256i b1 = _mm256_and_si256(s1, _mm256_set1_epi32(0x00000300));
        __m256i b2 = _mm256_and_si256(s2, _mm256_set1_epi32(0x00030000));
        __m256i b3 = _mm256_and_si256(s3, _mm256_set1_epi32(0x03000000));
        __m256i out = _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
        (void)v_mask3;
        _mm256_storeu_si256((__m256i *)(dst + i), out);
        i += 32u;
    }
    if (i < len) {
        bwt1_unpack_ref_scalar(packed, byte_idx << 2, len - i, dst + i);
    }
}

void bwt1_verify_unpacked_avx2(
    const uint8_t *read_codes,
    const uint8_t *read_quals,
    const uint8_t *ref_codes,
    uint32_t len,
    uint32_t seed_start,
    uint32_t seed_end,
    uint32_t *out_seed_mms,
    uint32_t *out_total_mms,
    uint32_t *out_qual_sum)
{
    uint32_t seed_mms = 0;
    uint32_t total_mms = 0;
    uint32_t qual_sum = 0;
    uint32_t i = 0;

    for (; i + 32u <= len; i += 32u) {
        __m256i vr = _mm256_loadu_si256((const __m256i *)(read_codes + i));
        __m256i vf = _mm256_loadu_si256((const __m256i *)(ref_codes + i));
        __m256i eq = _mm256_cmpeq_epi8(vr, vf);
        uint32_t neq_mask = ~(uint32_t)_mm256_movemask_epi8(eq);
        if (neq_mask != 0u) {
            total_mms += (uint32_t)__builtin_popcount(neq_mask);
            uint32_t m = neq_mask;
            while (m) {
                uint32_t bit = (uint32_t)__builtin_ctz(m);
                uint32_t pos = i + bit;
                qual_sum += (uint32_t)read_quals[pos];
                if (pos >= seed_start && pos < seed_end) {
                    seed_mms++;
                }
                m &= m - 1u;
            }
        }
    }
    for (; i < len; ++i) {
        if (read_codes[i] != ref_codes[i]) {
            total_mms++;
            qual_sum += (uint32_t)read_quals[i];
            if (i >= seed_start && i < seed_end) {
                seed_mms++;
            }
        }
    }
    *out_seed_mms = seed_mms;
    *out_total_mms = total_mms;
    *out_qual_sum = qual_sum;
}
