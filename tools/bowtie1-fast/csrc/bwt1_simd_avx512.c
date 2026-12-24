#include "bwt1_simd.h"
#include <immintrin.h>

/* Strictly unaligned AVX-512 loads/stores only (_mm512_loadu_* / _mm512_storeu_*),
   zero aligned ZMM memory ops. */

uint32_t bwt1_encode_dna_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    uint32_t ambig = 0;
    const __m512i v_mask = _mm512_set1_epi8((char)0xDF);
    const __m512i v_A    = _mm512_set1_epi8('A');
    const __m512i v_C    = _mm512_set1_epi8('C');
    const __m512i v_G    = _mm512_set1_epi8('G');
    const __m512i v_T    = _mm512_set1_epi8('T');
    const __m512i v_0    = _mm512_set1_epi8(0);
    const __m512i v_1    = _mm512_set1_epi8(1);
    const __m512i v_2    = _mm512_set1_epi8(2);
    const __m512i v_3    = _mm512_set1_epi8(3);
    const __m512i v_4    = _mm512_set1_epi8(4);

    for (; i + 64 <= len; i += 64) {
        __m512i raw = _mm512_loadu_si512((const void *)(src + i));
        __m512i up  = _mm512_and_si512(raw, v_mask);
        __mmask64 mA = _mm512_cmpeq_epi8_mask(up, v_A);
        __mmask64 mC = _mm512_cmpeq_epi8_mask(up, v_C);
        __mmask64 mG = _mm512_cmpeq_epi8_mask(up, v_G);
        __mmask64 mT = _mm512_cmpeq_epi8_mask(up, v_T);

        __m512i res = v_4;
        res = _mm512_mask_blend_epi8(mA, res, v_0);
        res = _mm512_mask_blend_epi8(mC, res, v_1);
        res = _mm512_mask_blend_epi8(mG, res, v_2);
        res = _mm512_mask_blend_epi8(mT, res, v_3);
        _mm512_storeu_si512((void *)(dst + i), res);

        uint64_t valid = (uint64_t)(mA | mC | mG | mT);
        ambig += (uint32_t)__builtin_popcountll(~valid);
    }
    if (i < len) {
        ambig += bwt1_encode_dna_avx2(src + i, dst + i, len - i);
    }
    return ambig;
}

void bwt1_revcomp_codes_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    /* Use 64-byte complement via AVX-512 masks + AVX2/scalar reverse to avoid static 64B index tables */
    size_t i = 0;
    const __m512i v_3 = _mm512_set1_epi8(3);
    const __m512i v_4 = _mm512_set1_epi8(4);

    /* Reverse 32B halves via AVX2 helper when len >= 64, or complement in-place then reverse */
    for (; i + 64 <= len; i += 64) {
        size_t s_off = len - i - 64;
        /* Load 64 bytes unaligned, complement via AVX-512, store to temp unaligned, reverse via AVX2 */
        __m512i v = _mm512_loadu_si512((const void *)(src + s_off));
        __mmask64 is_valid = _mm512_cmplt_epu8_mask(v, v_4);
        __m512i comp = _mm512_mask_blend_epi8(is_valid, v_4, _mm512_xor_si512(v, v_3));
        uint8_t tmp[64];
        _mm512_storeu_si512((void *)tmp, comp);
        const __m256i v_rev = _mm256_set_epi8(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m256i hi = _mm256_loadu_si256((const __m256i *)(tmp + 32));
        __m256i lo = _mm256_loadu_si256((const __m256i *)(tmp));
        hi = _mm256_permute2x128_si256(_mm256_shuffle_epi8(hi, v_rev), _mm256_shuffle_epi8(hi, v_rev), 0x01);
        lo = _mm256_permute2x128_si256(_mm256_shuffle_epi8(lo, v_rev), _mm256_shuffle_epi8(lo, v_rev), 0x01);
        _mm256_storeu_si256((__m256i *)(dst + i), hi);
        _mm256_storeu_si256((__m256i *)(dst + i + 32), lo);
    }
    if (i < len) {
        bwt1_revcomp_codes_avx2(src, dst + i, len - i);
    }
}

void bwt1_unpack_ref_avx512(const uint8_t *packed, uint32_t start_off, uint32_t len, uint8_t *dst) {
    uint32_t pos = start_off;
    uint32_t i = 0;
    while (i < len && (pos & 3u) != 0u) {
        uint8_t b = packed[pos >> 2];
        dst[i++] = (uint8_t)((b >> ((pos & 3u) << 1)) & 3u);
        pos++;
    }
    uint32_t byte_idx = pos >> 2;
    /* Unpack 16 bytes -> 64 bases per iteration using AVX-512 32-bit vector ops (zero aligned mem loads) */
    const __m512i m0 = _mm512_set1_epi32(0x00000003);
    const __m512i m1 = _mm512_set1_epi32(0x00000300);
    const __m512i m2 = _mm512_set1_epi32(0x00030000);
    const __m512i m3 = _mm512_set1_epi32(0x03000000);
    const __m512i mul_rep = _mm512_set1_epi32(0x01010101);
    while (i + 64u <= len) {
        __m128i raw16 = _mm_loadu_si128((const __m128i *)(packed + byte_idx));
        byte_idx += 16;
        /* Zero-extend 16 u8s -> 16 u32s, replicate each byte into all 4 lanes of its u32 */
        __m512i z32 = _mm512_cvtepu8_epi32(raw16);
        __m512i rep = _mm512_mullo_epi32(z32, mul_rep);
        __m512i b0 = _mm512_and_si512(rep, m0);
        __m512i b1 = _mm512_and_si512(_mm512_srli_epi32(rep, 2), m1);
        __m512i b2 = _mm512_and_si512(_mm512_srli_epi32(rep, 4), m2);
        __m512i b3 = _mm512_and_si512(_mm512_srli_epi32(rep, 6), m3);
        __m512i out = _mm512_or_si512(_mm512_or_si512(b0, b1), _mm512_or_si512(b2, b3));
        _mm512_storeu_si512((void *)(dst + i), out);
        i += 64u;
    }
    if (i < len) {
        bwt1_unpack_ref_avx2(packed, byte_idx << 2, len - i, dst + i);
    }
}

void bwt1_verify_unpacked_avx512(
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

    for (; i + 64u <= len; i += 64u) {
        __m512i vr = _mm512_loadu_si512((const void *)(read_codes + i));
        __m512i vf = _mm512_loadu_si512((const void *)(ref_codes + i));
        uint64_t neq_mask = (uint64_t)_mm512_cmpneq_epi8_mask(vr, vf);
        if (neq_mask != 0ull) {
            total_mms += (uint32_t)__builtin_popcountll(neq_mask);
            uint64_t m = neq_mask;
            while (m) {
                uint32_t bit = (uint32_t)__builtin_ctzll(m);
                uint32_t pos = i + bit;
                qual_sum += (uint32_t)read_quals[pos];
                if (pos >= seed_start && pos < seed_end) {
                    seed_mms++;
                }
                m &= m - 1ull;
            }
        }
    }
    if (i < len) {
        uint32_t sm = 0, tm = 0, qs = 0;
        uint32_t sub_ss = (seed_start > i) ? (seed_start - i) : 0u;
        uint32_t sub_se = (seed_end > i) ? (seed_end - i) : 0u;
        bwt1_verify_unpacked_avx2(
            read_codes + i, read_quals + i, ref_codes + i,
            len - i, sub_ss, sub_se, &sm, &tm, &qs);
        seed_mms += sm;
        total_mms += tm;
        qual_sum += qs;
    }
    *out_seed_mms = seed_mms;
    *out_total_mms = total_mms;
    *out_qual_sum = qual_sum;
}
