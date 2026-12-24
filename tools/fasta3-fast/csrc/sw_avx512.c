#include "sw_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <string.h>

static inline __m512i slli_si512_1(__m512i a) {
    __m512i zero = _mm512_setzero_si512();
    __m512i carry = _mm512_alignr_epi32(a, zero, 12);
    return _mm512_alignr_epi8(a, carry, 15);
}

static inline __m512i slli_si512_2(__m512i a) {
    __m512i zero = _mm512_setzero_si512();
    __m512i carry = _mm512_alignr_epi32(a, zero, 12);
    return _mm512_alignr_epi8(a, carry, 14);
}

static inline int32_t hmax_epu8_512(__m512i v) {
    __m256i lo256 = _mm512_castsi512_si256(v);
    __m256i hi256 = _mm512_extracti64x4_epi64(v, 1);
    __m256i m256 = _mm256_max_epu8(lo256, hi256);
    __m128i lo = _mm256_castsi256_si128(m256);
    __m128i hi = _mm256_extracti128_si256(m256, 1);
    __m128i m = _mm_max_epu8(lo, hi);
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    return (int32_t)(uint8_t)_mm_cvtsi128_si32(m);
}

static inline int32_t hmax_epi16_512(__m512i v) {
    __m256i lo256 = _mm512_castsi512_si256(v);
    __m256i hi256 = _mm512_extracti64x4_epi64(v, 1);
    __m256i m256 = _mm256_max_epi16(lo256, hi256);
    __m128i lo = _mm256_castsi256_si128(m256);
    __m128i hi = _mm256_extracti128_si256(m256, 1);
    __m128i m = _mm_max_epi16(lo, hi);
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    return (int32_t)(int16_t)_mm_cvtsi128_si32(m);
}

int32_t fasta3_sw_avx512_u8(
    const Fasta3SwProfile *p, const uint8_t *t, int32_t tlen, void *ws)
{
    const int32_t seg_len = p->seg_len_u8;
    const __m512i vZero = _mm512_setzero_si512();
    const __m512i vBias = _mm512_set1_epi8((char)(uint8_t)p->bias);
    const __m512i vGapFirst = _mm512_set1_epi8((char)(uint8_t)p->gap_first);
    const __m512i vGapExt = _mm512_set1_epi8((char)(uint8_t)p->gap_ext);
    const __m512i vLimit = _mm512_set1_epi8((char)(uint8_t)p->u8_limit);

    __m512i *pvHStore = (__m512i *)ws;
    __m512i *pvHLoad = pvHStore + seg_len;
    __m512i *pvE = pvHLoad + seg_len;

    memset(pvHStore, 0, (size_t)seg_len * sizeof(__m512i));
    memset(pvE, 0, (size_t)seg_len * sizeof(__m512i));

    __m512i vMaxScore = vZero;
    const __m512i *prof_base = (const __m512i *)p->prof_u8;

    for (int32_t j = 0; j < tlen; ++j) {
        const __m512i *vP = prof_base + (size_t)t[j] * (size_t)seg_len;
        __m512i vF = vZero;

        __m512i *tmp = pvHLoad;
        pvHLoad = pvHStore;
        pvHStore = tmp;

        __m512i vH = slli_si512_1(_mm512_load_si512(pvHLoad + seg_len - 1));

        for (int32_t i = 0; i < seg_len; ++i) {
            vH = _mm512_adds_epu8(vH, _mm512_load_si512(vP + i));
            vH = _mm512_subs_epu8(vH, vBias);

            __m512i vE = _mm512_load_si512(pvE + i);
            vH = _mm512_max_epu8(vH, vE);
            vH = _mm512_max_epu8(vH, vF);

            vMaxScore = _mm512_max_epu8(vMaxScore, vH);
            _mm512_store_si512(pvHStore + i, vH);

            __m512i vHOpen = _mm512_subs_epu8(vH, vGapFirst);
            vE = _mm512_max_epu8(_mm512_subs_epu8(vE, vGapExt), vHOpen);
            _mm512_store_si512(pvE + i, vE);

            vF = _mm512_max_epu8(_mm512_subs_epu8(vF, vGapExt), vHOpen);
            vH = _mm512_load_si512(pvHLoad + i);
        }

        vF = slli_si512_1(vF);
        int32_t k = 0;
        for (;;) {
            __m512i vHCur = _mm512_load_si512(pvHStore + k);
            __m512i vHSub = _mm512_subs_epu8(vHCur, vGapFirst);
            __mmask64 mask = _mm512_cmpgt_epu8_mask(vF, vHSub);
            if (mask == 0) {
                break;
            }
            vHCur = _mm512_max_epu8(vHCur, vF);
            _mm512_store_si512(pvHStore + k, vHCur);
            vMaxScore = _mm512_max_epu8(vMaxScore, vHCur);

            __m512i vE = _mm512_load_si512(pvE + k);
            vE = _mm512_max_epu8(vE, _mm512_subs_epu8(vHCur, vGapFirst));
            _mm512_store_si512(pvE + k, vE);

            vF = _mm512_subs_epu8(vF, vGapExt);
            if (++k >= seg_len) {
                vF = slli_si512_1(vF);
                k = 0;
            }
        }

        if (_mm512_cmpge_epu8_mask(vMaxScore, vLimit) != 0) {
            return -1;
        }
    }

    int32_t best = hmax_epu8_512(vMaxScore);
    if (best >= p->u8_limit) return -1;
    return best;
}

int32_t fasta3_sw_avx512_i16(
    const Fasta3SwProfile *p, const uint8_t *t, int32_t tlen, void *ws)
{
    const int32_t seg_len = p->seg_len_i16;
    const __m512i vZero = _mm512_setzero_si512();
    const __m512i vGapFirst = _mm512_set1_epi16((int16_t)p->gap_first);
    const __m512i vGapExt = _mm512_set1_epi16((int16_t)p->gap_ext);
    const __m512i vLimit = _mm512_set1_epi16((int16_t)p->i16_limit);

    __m512i *pvHStore = (__m512i *)ws;
    __m512i *pvHLoad = pvHStore + seg_len;
    __m512i *pvE = pvHLoad + seg_len;

    memset(pvHStore, 0, (size_t)seg_len * sizeof(__m512i));
    memset(pvE, 0, (size_t)seg_len * sizeof(__m512i));

    __m512i vMaxScore = vZero;
    const __m512i *prof_base = (const __m512i *)p->prof_i16;

    for (int32_t j = 0; j < tlen; ++j) {
        const __m512i *vP = prof_base + (size_t)t[j] * (size_t)seg_len;
        __m512i vF = vZero;

        __m512i *tmp = pvHLoad;
        pvHLoad = pvHStore;
        pvHStore = tmp;

        __m512i vH = slli_si512_2(_mm512_load_si512(pvHLoad + seg_len - 1));

        for (int32_t i = 0; i < seg_len; ++i) {
            vH = _mm512_adds_epi16(vH, _mm512_load_si512(vP + i));
            vH = _mm512_max_epi16(vH, vZero);

            __m512i vE = _mm512_load_si512(pvE + i);
            vH = _mm512_max_epi16(vH, vE);
            vH = _mm512_max_epi16(vH, vF);

            vMaxScore = _mm512_max_epi16(vMaxScore, vH);
            _mm512_store_si512(pvHStore + i, vH);

            __m512i vHOpen = _mm512_max_epi16(_mm512_subs_epi16(vH, vGapFirst), vZero);
            vE = _mm512_max_epi16(_mm512_max_epi16(_mm512_subs_epi16(vE, vGapExt), vZero), vHOpen);
            _mm512_store_si512(pvE + i, vE);

            vF = _mm512_max_epi16(_mm512_max_epi16(_mm512_subs_epi16(vF, vGapExt), vZero), vHOpen);
            vH = _mm512_load_si512(pvHLoad + i);
        }

        vF = slli_si512_2(vF);
        int32_t k = 0;
        for (;;) {
            __m512i vHCur = _mm512_load_si512(pvHStore + k);
            __m512i vHSub = _mm512_max_epi16(_mm512_subs_epi16(vHCur, vGapFirst), vZero);
            __mmask32 mask = _mm512_cmpgt_epi16_mask(vF, vHSub);
            if (mask == 0) {
                break;
            }
            vHCur = _mm512_max_epi16(vHCur, vF);
            _mm512_store_si512(pvHStore + k, vHCur);
            vMaxScore = _mm512_max_epi16(vMaxScore, vHCur);

            __m512i vE = _mm512_load_si512(pvE + k);
            __m512i vHOpen = _mm512_max_epi16(_mm512_subs_epi16(vHCur, vGapFirst), vZero);
            vE = _mm512_max_epi16(vE, vHOpen);
            _mm512_store_si512(pvE + k, vE);

            vF = _mm512_max_epi16(_mm512_subs_epi16(vF, vGapExt), vZero);
            if (++k >= seg_len) {
                vF = slli_si512_2(vF);
                k = 0;
            }
        }

        if (_mm512_cmpge_epi16_mask(vMaxScore, vLimit) != 0) {
            return -1;
        }
    }

    int32_t best = hmax_epi16_512(vMaxScore);
    if (best >= p->i16_limit) return -1;
    return best;
}
#endif
