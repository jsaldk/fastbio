/* Striped Smith-Waterman passes, AVX2 (32 x u8 / 16 x i16 lanes).
 * Literal port of MMseqs2 18-8cc5c SmithWaterman::sw_sse2_byte / sw_sse2_word for
 * sequence-sequence alignment (SSW library, Farrar striping). Semantics are documented on
 * `sw_scalar` in src/align/sw.rs. */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int32_t score;
    int32_t db_end;
    int32_t q_end;
} mmsf_sw_end;

static inline __m256i shiftl_bytes1(__m256i x) {
    return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, x, 0x08), 15);
}
static inline __m256i shiftl_bytes2(__m256i x) {
    return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, x, 0x08), 14);
}
static inline __m256i shiftl_bytes4(__m256i x) {
    return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, x, 0x08), 12);
}
static inline __m256i shiftl_bytes8(__m256i x) {
    return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, x, 0x08), 8);
}
static inline __m256i shiftl_bytes16(__m256i x) {
    return _mm256_permute2x128_si256(x, x, 0x08);
}
static inline int hmax_u8(__m256i v) {
    __m128i m = _mm_max_epu8(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    return _mm_cvtsi128_si32(m) & 0xff;
}
static inline int hmax_i16(__m256i v) {
    __m128i m = _mm_max_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    return (int16_t)(_mm_cvtsi128_si32(m) & 0xffff);
}
static inline int eq_all(__m256i a, __m256i b) {
    return _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) == -1;
}

static inline int32_t find_end_q_u8(const __m256i *pv, int32_t seg, int max, int32_t qlen) {
    const __m256i vMax = _mm256_set1_epi8((char)max);
    int32_t end_q = qlen - 1;
    for (int32_t j = 0; j < seg; ++j) {
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256(pv + j), vMax));
        if (mask) {
            int lane = __builtin_ctz(mask);
            int32_t cand = j + lane * seg;
            if (cand < end_q) end_q = cand;
        }
    }
    return end_q;
}

static inline int32_t find_end_q_i16(const __m256i *pv, int32_t seg, int max, int32_t qlen) {
    const __m256i vMax = _mm256_set1_epi16((short)max);
    int32_t end_q = qlen - 1;
    for (int32_t j = 0; j < seg; ++j) {
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi16(_mm256_load_si256(pv + j), vMax));
        if (mask) {
            int lane = __builtin_ctz(mask) >> 1;
            int32_t cand = j + lane * seg;
            if (cand < end_q) end_q = cand;
        }
    }
    return end_q;
}

/* Byte pass. prof: [aa][seg][32] u8 (score + bias). ws: >= 4*seg*32 bytes, 32-byte aligned.
 * Returns score -1 on overflow (max + bias >= 255). terminate < 0: none. */
mmsf_sw_end mmsf_sw_byte_avx2(const uint8_t *db, int32_t db_len, int32_t rev, const uint8_t *prof, int32_t qlen,
                              int32_t gap_open, int32_t gap_extend, int32_t bias, int32_t terminate, uint8_t *ws) {
    const int32_t seg = (qlen + 31) / 32;
    __m256i *B0 = (__m256i *)ws;
    __m256i *B1 = B0 + seg;
    __m256i *B2 = B1 + seg;
    __m256i *pvE = B2 + seg;
    memset(B0, 0, (size_t)seg * 32);
    memset(pvE, 0, (size_t)seg * 32);
    __m256i *pvHLoad = B0;
    __m256i *pvHBest = B0;
    __m256i *pvHStore = B1;
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vGapO = _mm256_set1_epi8((char)gap_open);
    const __m256i vGapE = _mm256_set1_epi8((char)gap_extend);
    const __m256i vBias = _mm256_set1_epi8((char)bias);
    int32_t b1 = seg * gap_extend; if (b1 > 255) b1 = 255;
    int32_t b2 = b1 * 2; if (b2 > 255) b2 = 255;
    int32_t b4 = b2 * 2; if (b4 > 255) b4 = 255;
    int32_t b8 = b4 * 2; if (b8 > 255) b8 = 255;
    int32_t b16 = b8 * 2; if (b16 > 255) b16 = 255;
    const __m256i vBD1 = _mm256_set1_epi8((char)b1);
    const __m256i vBD2 = _mm256_set1_epi8((char)b2);
    const __m256i vBD4 = _mm256_set1_epi8((char)b4);
    const __m256i vBD8 = _mm256_set1_epi8((char)b8);
    const __m256i vBD16 = _mm256_set1_epi8((char)b16);
    __m256i vMaxScore = vZero, vMaxMark = vZero;
    int max = 0;
    int32_t end_db = -1;
    for (int32_t k = 0; k < db_len; k++) {
        const int32_t i = rev ? db_len - 1 - k : k;
        __m256i vF = vZero, vMaxColumn = vZero, e;
        __m256i vH = shiftl_bytes1(_mm256_load_si256(pvHLoad + seg - 1));
        const __m256i *vP = (const __m256i *)(prof + (size_t)db[i] * seg * 32);
        for (int32_t j = 0; j < seg; ++j) {
            vH = _mm256_adds_epu8(vH, _mm256_loadu_si256(vP + j));
            vH = _mm256_subs_epu8(vH, vBias);
            e = _mm256_load_si256(pvE + j);
            vH = _mm256_max_epu8(vH, e);
            vH = _mm256_max_epu8(vH, vF);
            vMaxColumn = _mm256_max_epu8(vMaxColumn, vH);
            _mm256_store_si256(pvHStore + j, vH);
            vH = _mm256_subs_epu8(vH, vGapO);
            e = _mm256_subs_epu8(e, vGapE);
            e = _mm256_max_epu8(e, vH);
            _mm256_store_si256(pvE + j, e);
            vF = _mm256_subs_epu8(vF, vGapE);
            vF = _mm256_max_epu8(vF, vH);
            vH = _mm256_load_si256(pvHLoad + j);
        }
        vF = shiftl_bytes1(vF);
        if (!_mm256_testz_si256(vF, vF)) {
            vF = _mm256_max_epu8(vF, _mm256_subs_epu8(shiftl_bytes1(vF), vBD1));
            vF = _mm256_max_epu8(vF, _mm256_subs_epu8(shiftl_bytes2(vF), vBD2));
            vF = _mm256_max_epu8(vF, _mm256_subs_epu8(shiftl_bytes4(vF), vBD4));
            vF = _mm256_max_epu8(vF, _mm256_subs_epu8(shiftl_bytes8(vF), vBD8));
            vF = _mm256_max_epu8(vF, _mm256_subs_epu8(shiftl_bytes16(vF), vBD16));
            for (int32_t j = 0; j < seg; ++j) {
                vH = _mm256_load_si256(pvHStore + j);
                __m256i vTemp = _mm256_subs_epu8(vF, _mm256_subs_epu8(vH, vGapO));
                if (_mm256_testz_si256(vTemp, vTemp)) break;
                vH = _mm256_max_epu8(vH, vF);
                _mm256_store_si256(pvHStore + j, vH);
                vF = _mm256_subs_epu8(vF, vGapE);
            }
        }
        vMaxScore = _mm256_max_epu8(vMaxScore, vMaxColumn);
        if (!eq_all(vMaxMark, vMaxScore)) {
            vMaxMark = vMaxScore;
            int temp = hmax_u8(vMaxScore);
            if (temp > max) {
                max = temp;
                if (max + bias >= 255) {
                    mmsf_sw_end r = {-1, -1, -1};
                    return r;
                }
                end_db = i;
                pvHBest = pvHStore;
            }
        }
        if (terminate >= 0 && max == terminate) break;
        pvHLoad = pvHStore;
        pvHStore = (B0 != pvHLoad && B0 != pvHBest) ? B0 : ((B1 != pvHLoad && B1 != pvHBest) ? B1 : B2);
    }
    int32_t end_q = (max == 0) ? (qlen - 1) : find_end_q_u8(pvHBest, seg, max, qlen);
    mmsf_sw_end r = {max, end_db, end_q};
    return r;
}

/* Word pass. prof: [aa][seg][16] i16. ws: >= 4*seg*32 bytes, 32-byte aligned. */
mmsf_sw_end mmsf_sw_word_avx2(const uint8_t *db, int32_t db_len, int32_t rev, const int16_t *prof, int32_t qlen,
                              int32_t gap_open, int32_t gap_extend, int32_t terminate, uint8_t *ws) {
    const int32_t seg = (qlen + 15) / 16;
    __m256i *B0 = (__m256i *)ws;
    __m256i *B1 = B0 + seg;
    __m256i *B2 = B1 + seg;
    __m256i *pvE = B2 + seg;
    memset(B0, 0, (size_t)seg * 32);
    memset(pvE, 0, (size_t)seg * 32);
    __m256i *pvHLoad = B0;
    __m256i *pvHBest = B0;
    __m256i *pvHStore = B1;
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vGapO = _mm256_set1_epi16((short)gap_open);
    const __m256i vGapE = _mm256_set1_epi16((short)gap_extend);
    int32_t w1 = seg * gap_extend; if (w1 > 32767) w1 = 32767;
    int32_t w2 = w1 * 2; if (w2 > 32767) w2 = 32767;
    int32_t w4 = w2 * 2; if (w4 > 32767) w4 = 32767;
    int32_t w8 = w4 * 2; if (w8 > 32767) w8 = 32767;
    const __m256i vWD1 = _mm256_set1_epi16((short)w1);
    const __m256i vWD2 = _mm256_set1_epi16((short)w2);
    const __m256i vWD4 = _mm256_set1_epi16((short)w4);
    const __m256i vWD8 = _mm256_set1_epi16((short)w8);
    __m256i vMaxScore = vZero, vMaxMark = vZero;
    int max = 0;
    int32_t end_ref = 0;
    for (int32_t kk = 0; kk < db_len; kk++) {
        const int32_t i = rev ? db_len - 1 - kk : kk;
        __m256i vF = vZero, vMaxColumn = vZero, e;
        __m256i vH = shiftl_bytes2(_mm256_load_si256(pvHLoad + seg - 1));
        const __m256i *vP = (const __m256i *)(prof + (size_t)db[i] * seg * 16);
        for (int32_t j = 0; j < seg; j++) {
            vH = _mm256_adds_epi16(vH, _mm256_loadu_si256(vP + j));
            e = _mm256_load_si256(pvE + j);
            vH = _mm256_max_epi16(vH, e);
            vH = _mm256_max_epi16(vH, vF);
            vMaxColumn = _mm256_max_epi16(vMaxColumn, vH);
            _mm256_store_si256(pvHStore + j, vH);
            vH = _mm256_subs_epu16(vH, vGapO);
            e = _mm256_subs_epu16(e, vGapE);
            e = _mm256_max_epi16(e, vH);
            _mm256_store_si256(pvE + j, e);
            vF = _mm256_subs_epu16(vF, vGapE);
            vF = _mm256_max_epi16(vF, vH);
            vH = _mm256_load_si256(pvHLoad + j);
        }
        vF = shiftl_bytes2(vF);
        if (!_mm256_testz_si256(vF, vF)) {
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes2(vF), vWD1));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes4(vF), vWD2));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes8(vF), vWD4));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes16(vF), vWD8));
            for (int32_t j = 0; j < seg; ++j) {
                vH = _mm256_load_si256(pvHStore + j);
                vH = _mm256_max_epi16(vH, vF);
                _mm256_store_si256(pvHStore + j, vH);
                vH = _mm256_subs_epu16(vH, vGapO);
                vF = _mm256_subs_epu16(vF, vGapE);
                __m256i gt = _mm256_cmpgt_epi16(vF, vH);
                if (_mm256_testz_si256(gt, gt)) break;
            }
        }
        vMaxScore = _mm256_max_epi16(vMaxScore, vMaxColumn);
        if (!eq_all(vMaxMark, vMaxScore)) {
            vMaxMark = vMaxScore;
            int temp = hmax_i16(vMaxScore);
            if (temp > max) {
                max = temp;
                end_ref = i;
                pvHBest = pvHStore;
            }
        }
        if (terminate >= 0 && max == terminate) break;
        pvHLoad = pvHStore;
        pvHStore = (B0 != pvHLoad && B0 != pvHBest) ? B0 : ((B1 != pvHLoad && B1 != pvHBest) ? B1 : B2);
    }
    int32_t end_read = (max == 0) ? (qlen - 1) : find_end_q_i16(pvHBest, seg, max, qlen);
    mmsf_sw_end r = {max, end_ref, end_read};
    return r;
}
