#include "sw_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <string.h>

static inline __m256i slli_si256_1(__m256i a) {
    __m256i carry = _mm256_permute2x128_si256(a, a, 0x08);
    return _mm256_alignr_epi8(a, carry, 15);
}

static inline __m256i slli_si256_2(__m256i a) {
    __m256i carry = _mm256_permute2x128_si256(a, a, 0x08);
    return _mm256_alignr_epi8(a, carry, 14);
}

static inline int32_t hmax_epu8(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i m = _mm_max_epu8(lo, hi);
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    return (int32_t)(uint8_t)_mm_cvtsi128_si32(m);
}

static inline int32_t hmax_epi16(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i m = _mm_max_epi16(lo, hi);
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    return (int32_t)(int16_t)_mm_cvtsi128_si32(m);
}

int32_t fasta3_sw_avx2_u8(
    const Fasta3SwProfile *p, const uint8_t *t, int32_t tlen, void *ws)
{
    const int32_t seg_len = p->seg_len_u8;
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vBias = _mm256_set1_epi8((char)(uint8_t)p->bias);
    const __m256i vGapFirst = _mm256_set1_epi8((char)(uint8_t)p->gap_first);
    const __m256i vGapExt = _mm256_set1_epi8((char)(uint8_t)p->gap_ext);
    const __m256i vLimit = _mm256_set1_epi8((char)(uint8_t)p->u8_limit);

    __m256i *pvHStore = (__m256i *)ws;
    __m256i *pvHLoad = pvHStore + seg_len;
    __m256i *pvE = pvHLoad + seg_len;

    memset(pvHStore, 0, (size_t)seg_len * sizeof(__m256i));
    memset(pvE, 0, (size_t)seg_len * sizeof(__m256i));

    __m256i vMaxScore = vZero;
    const __m256i *prof_base = (const __m256i *)p->prof_u8;

    for (int32_t j = 0; j < tlen; ++j) {
        const __m256i *vP = prof_base + (size_t)t[j] * (size_t)seg_len;
        __m256i vF = vZero;

        /* Swap HLoad and HStore */
        __m256i *tmp = pvHLoad;
        pvHLoad = pvHStore;
        pvHStore = tmp;

        __m256i vH = slli_si256_1(_mm256_load_si256(pvHLoad + seg_len - 1));

        for (int32_t i = 0; i < seg_len; ++i) {
            vH = _mm256_adds_epu8(vH, _mm256_load_si256(vP + i));
            vH = _mm256_subs_epu8(vH, vBias);

            __m256i vE = _mm256_load_si256(pvE + i);
            vH = _mm256_max_epu8(vH, vE);
            vH = _mm256_max_epu8(vH, vF);

            vMaxScore = _mm256_max_epu8(vMaxScore, vH);
            _mm256_store_si256(pvHStore + i, vH);

            __m256i vHOpen = _mm256_subs_epu8(vH, vGapFirst);
            vE = _mm256_max_epu8(_mm256_subs_epu8(vE, vGapExt), vHOpen);
            _mm256_store_si256(pvE + i, vE);

            vF = _mm256_max_epu8(_mm256_subs_epu8(vF, vGapExt), vHOpen);
            vH = _mm256_load_si256(pvHLoad + i);
        }

        /* Lazy-F loop */
        vF = slli_si256_1(vF);
        int32_t k = 0;
        for (;;) {
            __m256i vHCur = _mm256_load_si256(pvHStore + k);
            __m256i vHSub = _mm256_subs_epu8(vHCur, vGapFirst);
            __m256i vDiff = _mm256_subs_epu8(vF, vHSub);
            if (_mm256_testz_si256(vDiff, vDiff)) {
                break;
            }
            vHCur = _mm256_max_epu8(vHCur, vF);
            _mm256_store_si256(pvHStore + k, vHCur);
            vMaxScore = _mm256_max_epu8(vMaxScore, vHCur);

            __m256i vE = _mm256_load_si256(pvE + k);
            vE = _mm256_max_epu8(vE, _mm256_subs_epu8(vHCur, vGapFirst));
            _mm256_store_si256(pvE + k, vE);

            vF = _mm256_subs_epu8(vF, vGapExt);
            if (++k >= seg_len) {
                vF = slli_si256_1(vF);
                k = 0;
            }
        }

        /* Early saturation check: if any lane >= u8_limit, fall back to i16 */
        __m256i vSat = _mm256_subs_epu8(vMaxScore, vLimit);
        if (!_mm256_testz_si256(vSat, vSat)) {
            return -1;
        }
    }

    int32_t best = hmax_epu8(vMaxScore);
    if (best >= p->u8_limit) return -1;
    return best;
}

int32_t fasta3_sw_avx2_i16(
    const Fasta3SwProfile *p, const uint8_t *t, int32_t tlen, void *ws)
{
    const int32_t seg_len = p->seg_len_i16;
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vGapFirst = _mm256_set1_epi16((int16_t)p->gap_first);
    const __m256i vGapExt = _mm256_set1_epi16((int16_t)p->gap_ext);
    const __m256i vLimit = _mm256_set1_epi16((int16_t)p->i16_limit);

    __m256i *pvHStore = (__m256i *)ws;
    __m256i *pvHLoad = pvHStore + seg_len;
    __m256i *pvE = pvHLoad + seg_len;

    memset(pvHStore, 0, (size_t)seg_len * sizeof(__m256i));
    memset(pvE, 0, (size_t)seg_len * sizeof(__m256i));

    __m256i vMaxScore = vZero;
    const __m256i *prof_base = (const __m256i *)p->prof_i16;

    for (int32_t j = 0; j < tlen; ++j) {
        const __m256i *vP = prof_base + (size_t)t[j] * (size_t)seg_len;
        __m256i vF = vZero;

        __m256i *tmp = pvHLoad;
        pvHLoad = pvHStore;
        pvHStore = tmp;

        __m256i vH = slli_si256_2(_mm256_load_si256(pvHLoad + seg_len - 1));

        for (int32_t i = 0; i < seg_len; ++i) {
            vH = _mm256_adds_epi16(vH, _mm256_load_si256(vP + i));
            vH = _mm256_max_epi16(vH, vZero);

            __m256i vE = _mm256_load_si256(pvE + i);
            vH = _mm256_max_epi16(vH, vE);
            vH = _mm256_max_epi16(vH, vF);

            vMaxScore = _mm256_max_epi16(vMaxScore, vH);
            _mm256_store_si256(pvHStore + i, vH);

            __m256i vHOpen = _mm256_max_epi16(_mm256_subs_epi16(vH, vGapFirst), vZero);
            vE = _mm256_max_epi16(_mm256_max_epi16(_mm256_subs_epi16(vE, vGapExt), vZero), vHOpen);
            _mm256_store_si256(pvE + i, vE);

            vF = _mm256_max_epi16(_mm256_max_epi16(_mm256_subs_epi16(vF, vGapExt), vZero), vHOpen);
            vH = _mm256_load_si256(pvHLoad + i);
        }

        vF = slli_si256_2(vF);
        int32_t k = 0;
        for (;;) {
            __m256i vHCur = _mm256_load_si256(pvHStore + k);
            __m256i vHSub = _mm256_max_epi16(_mm256_subs_epi16(vHCur, vGapFirst), vZero);
            __m256i vCmp = _mm256_cmpgt_epi16(vF, vHSub);
            if (_mm256_testz_si256(vCmp, vCmp)) {
                break;
            }
            vHCur = _mm256_max_epi16(vHCur, vF);
            _mm256_store_si256(pvHStore + k, vHCur);
            vMaxScore = _mm256_max_epi16(vMaxScore, vHCur);

            __m256i vE = _mm256_load_si256(pvE + k);
            __m256i vHOpen = _mm256_max_epi16(_mm256_subs_epi16(vHCur, vGapFirst), vZero);
            vE = _mm256_max_epi16(vE, vHOpen);
            _mm256_store_si256(pvE + k, vE);

            vF = _mm256_max_epi16(_mm256_subs_epi16(vF, vGapExt), vZero);
            if (++k >= seg_len) {
                vF = slli_si256_2(vF);
                k = 0;
            }
        }

        __m256i vSat = _mm256_cmpgt_epi16(vMaxScore, vLimit);
        if (!_mm256_testz_si256(vSat, vSat)) {
            return -1;
        }
    }

    int32_t best = hmax_epi16(vMaxScore);
    if (best >= p->i16_limit) return -1;
    return best;
}
#endif
