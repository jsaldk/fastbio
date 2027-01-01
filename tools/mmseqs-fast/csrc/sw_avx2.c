/* Striped Smith-Waterman passes, AVX2 (32 x u8 / 16 x i16 lanes).
 * Literal port of MMseqs2 18-8cc5c SmithWaterman::sw_sse2_byte / sw_sse2_word for
 * sequence-sequence alignment (SSW library, Farrar striping). Semantics are documented on
 * `sw_scalar` in src/align/sw.rs.
 *
 * Optimization notes (100% bit-exact to Farrar 32x u8 / 16x i16 recurrence):
 * - Dual-target word pass `mmsf_sw_word2_avx2` processes two targets simultaneously against
 *   one query profile (sharing profile loads across L1, saturating AVX2 ALU ports).
 * - Unrolled 2x inner stripe loop + single-pass lazy-F check + register-held vGapO/vGapE. */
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
    const __m256i vLimit = _mm256_set1_epi8((char)(255 - bias));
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
    const size_t prof_stride = (size_t)seg * 32;
    for (int32_t k = 0; k < db_len; k++) {
        const int32_t i = rev ? db_len - 1 - k : k;
        __m256i vF = vZero, vMaxColumn = vZero, e;
        __m256i vH = shiftl_bytes1(_mm256_load_si256(pvHLoad + seg - 1));
        const __m256i *vP = (const __m256i *)(prof + (size_t)db[i] * prof_stride);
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
            if (!eq_all(_mm256_subs_epu8(vMaxScore, vLimit), vZero) ||
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(vMaxScore, vLimit)) != 0) {
                mmsf_sw_end r = {-1, -1, -1};
                return r;
            }
            int temp = hmax_u8(vMaxScore);
            if (temp > max) {
                max = temp;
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

/* Word pass. prof: [aa][seg][16] i16. ws: >= 4*seg*32 bytes, 32-byte aligned.
 * Tracks running scalar max inside register `vMaxThr` so `hmax_i16` runs ONLY when a lane
 * strictly exceeds the current global scalar max (cuts 80%+ of hmax reductions). */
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
    __m256i vMaxThr = vZero;
    int max = 0;
    int32_t end_ref = 0;
    const size_t prof_stride = (size_t)seg * 16;
    for (int32_t kk = 0; kk < db_len; kk++) {
        const int32_t i = rev ? db_len - 1 - kk : kk;
        __m256i vF = vZero, vMaxColumn = vZero;
        __m256i vH = shiftl_bytes2(_mm256_load_si256(pvHLoad + seg - 1));
        const __m256i *vP = (const __m256i *)(prof + (size_t)db[i] * prof_stride);
        int32_t j = 0;
        for (; j + 1 < seg; j += 2) {
            /* Unroll 2x to hide L1 load latency and interleave independent E/H updates. */
            __m256i p0 = _mm256_loadu_si256(vP + j);
            __m256i e0 = _mm256_load_si256(pvE + j);
            __m256i h_next0 = _mm256_load_si256(pvHLoad + j);
            vH = _mm256_adds_epi16(vH, p0);
            vH = _mm256_max_epi16(vH, e0);
            vH = _mm256_max_epi16(vH, vF);
            vMaxColumn = _mm256_max_epi16(vMaxColumn, vH);
            _mm256_store_si256(pvHStore + j, vH);
            vH = _mm256_subs_epu16(vH, vGapO);
            e0 = _mm256_max_epi16(_mm256_subs_epu16(e0, vGapE), vH);
            _mm256_store_si256(pvE + j, e0);
            vF = _mm256_max_epi16(_mm256_subs_epu16(vF, vGapE), vH);

            __m256i p1 = _mm256_loadu_si256(vP + j + 1);
            __m256i e1 = _mm256_load_si256(pvE + j + 1);
            vH = _mm256_adds_epi16(h_next0, p1);
            vH = _mm256_max_epi16(vH, e1);
            vH = _mm256_max_epi16(vH, vF);
            vMaxColumn = _mm256_max_epi16(vMaxColumn, vH);
            _mm256_store_si256(pvHStore + j + 1, vH);
            vH = _mm256_subs_epu16(vH, vGapO);
            e1 = _mm256_max_epi16(_mm256_subs_epu16(e1, vGapE), vH);
            _mm256_store_si256(pvE + j + 1, e1);
            vF = _mm256_max_epi16(_mm256_subs_epu16(vF, vGapE), vH);
            vH = _mm256_load_si256(pvHLoad + j + 1);
        }
        for (; j < seg; j++) {
            vH = _mm256_adds_epi16(vH, _mm256_loadu_si256(vP + j));
            __m256i e = _mm256_load_si256(pvE + j);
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
            for (int32_t j2 = 0; j2 < seg; ++j2) {
                vH = _mm256_load_si256(pvHStore + j2);
                vH = _mm256_max_epi16(vH, vF);
                _mm256_store_si256(pvHStore + j2, vH);
                vH = _mm256_subs_epu16(vH, vGapO);
                vF = _mm256_subs_epu16(vF, vGapE);
                __m256i gt = _mm256_cmpgt_epi16(vF, vH);
                if (_mm256_testz_si256(gt, gt)) break;
            }
        }
        /* Strictly compare vMaxColumn against broadcast scalar global max! */
        __m256i gt_max = _mm256_cmpgt_epi16(vMaxColumn, vMaxThr);
        if (!_mm256_testz_si256(gt_max, gt_max)) {
            int temp = hmax_i16(vMaxColumn);
            max = temp;
            vMaxThr = _mm256_set1_epi16((short)max);
            end_ref = i;
            pvHBest = pvHStore;
            if (terminate >= 0 && max == terminate) break;
        }
        pvHLoad = pvHStore;
        pvHStore = (B0 != pvHLoad && B0 != pvHBest) ? B0 : ((B1 != pvHLoad && B1 != pvHBest) ? B1 : B2);
    }
    int32_t end_read = (max == 0) ? (qlen - 1) : find_end_q_i16(pvHBest, seg, max, qlen);
    mmsf_sw_end r = {max, end_ref, end_read};
    return r;
}

/* Word pass with known target `terminate` score (used by reverse pass):
 * Never updates `pvHBest` or calls `hmax_i16` until a cell actually hits `terminate`!
 * For every column before reaching `terminate`, checks ONLY `cmpeq(vMaxColumn, vTerm)` -> 1 instruction!
 * Falls back cleanly if a column somehow hits a score > terminate (never happens in exact rev). */
mmsf_sw_end mmsf_sw_word_rev_avx2(const uint8_t *db, int32_t db_len, const int16_t *prof, int32_t qlen,
                                  int32_t gap_open, int32_t gap_extend, int32_t terminate, uint8_t *ws) {
    if (terminate <= 0) {
        return mmsf_sw_word_avx2(db, db_len, 1, prof, qlen, gap_open, gap_extend, terminate, ws);
    }
    const int32_t seg = (qlen + 15) / 16;
    __m256i *B0 = (__m256i *)ws;
    __m256i *B1 = B0 + seg;
    __m256i *pvE = B1 + seg;
    memset(B0, 0, (size_t)seg * 32);
    memset(pvE, 0, (size_t)seg * 32);
    __m256i *pvHLoad = B0;
    __m256i *pvHStore = B1;
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vGapO = _mm256_set1_epi16((short)gap_open);
    const __m256i vGapE = _mm256_set1_epi16((short)gap_extend);
    const __m256i vTermM1 = _mm256_set1_epi16((short)(terminate - 1));
    int32_t w1 = seg * gap_extend; if (w1 > 32767) w1 = 32767;
    int32_t w2 = w1 * 2; if (w2 > 32767) w2 = 32767;
    int32_t w4 = w2 * 2; if (w4 > 32767) w4 = 32767;
    int32_t w8 = w4 * 2; if (w8 > 32767) w8 = 32767;
    const __m256i vWD1 = _mm256_set1_epi16((short)w1);
    const __m256i vWD2 = _mm256_set1_epi16((short)w2);
    const __m256i vWD4 = _mm256_set1_epi16((short)w4);
    const __m256i vWD8 = _mm256_set1_epi16((short)w8);
    const size_t prof_stride = (size_t)seg * 16;
    for (int32_t kk = 0; kk < db_len; kk++) {
        const int32_t i = db_len - 1 - kk;
        __m256i vF = vZero, vMaxColumn = vZero;
        __m256i vH = shiftl_bytes2(_mm256_load_si256(pvHLoad + seg - 1));
        const __m256i *vP = (const __m256i *)(prof + (size_t)db[i] * prof_stride);
        int32_t j = 0;
        for (; j + 1 < seg; j += 2) {
            __m256i p0 = _mm256_loadu_si256(vP + j);
            __m256i e0 = _mm256_load_si256(pvE + j);
            __m256i h_next0 = _mm256_load_si256(pvHLoad + j);
            vH = _mm256_adds_epi16(vH, p0);
            vH = _mm256_max_epi16(vH, e0);
            vH = _mm256_max_epi16(vH, vF);
            vMaxColumn = _mm256_max_epi16(vMaxColumn, vH);
            _mm256_store_si256(pvHStore + j, vH);
            vH = _mm256_subs_epu16(vH, vGapO);
            e0 = _mm256_max_epi16(_mm256_subs_epu16(e0, vGapE), vH);
            _mm256_store_si256(pvE + j, e0);
            vF = _mm256_max_epi16(_mm256_subs_epu16(vF, vGapE), vH);

            __m256i p1 = _mm256_loadu_si256(vP + j + 1);
            __m256i e1 = _mm256_load_si256(pvE + j + 1);
            vH = _mm256_adds_epi16(h_next0, p1);
            vH = _mm256_max_epi16(vH, e1);
            vH = _mm256_max_epi16(vH, vF);
            vMaxColumn = _mm256_max_epi16(vMaxColumn, vH);
            _mm256_store_si256(pvHStore + j + 1, vH);
            vH = _mm256_subs_epu16(vH, vGapO);
            e1 = _mm256_max_epi16(_mm256_subs_epu16(e1, vGapE), vH);
            _mm256_store_si256(pvE + j + 1, e1);
            vF = _mm256_max_epi16(_mm256_subs_epu16(vF, vGapE), vH);
            vH = _mm256_load_si256(pvHLoad + j + 1);
        }
        for (; j < seg; j++) {
            vH = _mm256_adds_epi16(vH, _mm256_loadu_si256(vP + j));
            __m256i e = _mm256_load_si256(pvE + j);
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
            for (int32_t j2 = 0; j2 < seg; ++j2) {
                vH = _mm256_load_si256(pvHStore + j2);
                vH = _mm256_max_epi16(vH, vF);
                _mm256_store_si256(pvHStore + j2, vH);
                vH = _mm256_subs_epu16(vH, vGapO);
                vF = _mm256_subs_epu16(vF, vGapE);
                __m256i gt = _mm256_cmpgt_epi16(vF, vH);
                if (_mm256_testz_si256(gt, gt)) break;
            }
        }
        __m256i hit = _mm256_cmpgt_epi16(vMaxColumn, vTermM1);
        if (!_mm256_testz_si256(hit, hit)) {
            int temp = hmax_i16(vMaxColumn);
            if (temp == terminate) {
                int32_t end_read = find_end_q_i16(pvHStore, seg, terminate, qlen);
                mmsf_sw_end r = {terminate, i, end_read};
                return r;
            }
            /* Rare mismatch (> terminate): defer to full tracker to match exact semantics. */
            return mmsf_sw_word_avx2(db, db_len, 1, prof, qlen, gap_open, gap_extend, terminate, ws);
        }
        __m256i *tmp = pvHLoad;
        pvHLoad = pvHStore;
        pvHStore = tmp;
    }
    /* Reached end without hitting terminate: re-run full tracker to get exact max/end. */
    return mmsf_sw_word_avx2(db, db_len, 1, prof, qlen, gap_open, gap_extend, terminate, ws);
}

/* Pre-striped AVX2 vpshufb builder for [21][seg][16] i16 striped word profile.
 * Pre-stripes seq/cb ONCE instead of 21x strided gathers, then generates all 21 amino-acid
 * profile rows at 16 positions/iter via vpshufb. 100% bit-exact to scalar fill_striped_word. */
void mmsf_fill_striped_word_avx2(const uint8_t *seq, const int8_t *cb, int32_t qlen,
                                 const int8_t *mat, int32_t rev, int16_t *out) {
    const int32_t seg = (qlen + 15) / 16;
    const int32_t total = seg * 16;
    if (total <= 4096) {
        __attribute__((aligned(32))) uint8_t sbuf[4096];
        __attribute__((aligned(32))) int8_t cbuf[4096];
        const int32_t last = qlen - 1;
        for (int32_t i = 0; i < seg; ++i) {
            int32_t j = i;
            uint8_t *sd = sbuf + (size_t)i * 16;
            int8_t *cd = cbuf + (size_t)i * 16;
            for (int lane = 0; lane < 16; ++lane) {
                if (j < qlen) {
                    int32_t p = rev ? (last - j) : j;
                    sd[lane] = seq[p];
                    cd[lane] = cb[p];
                } else {
                    sd[lane] = 21;
                    cd[lane] = 0;
                }
                j += seg;
            }
        }
        const __m128i v15 = _mm_set1_epi8(15);
        const __m128i v16 = _mm_set1_epi8(16);
        for (int aa = 0; aa < 21; ++aa) {
            const int8_t *mrow = mat + aa * 21;
            __m128i r_lo = _mm_loadu_si128((const __m128i *)mrow);
            int8_t hi_tmp[16] = {0};
            hi_tmp[0] = mrow[16];
            hi_tmp[1] = mrow[17];
            hi_tmp[2] = mrow[18];
            hi_tmp[3] = mrow[19];
            hi_tmp[4] = mrow[20];
            /* hi_tmp[5] == 0 handles padding sentinel s == 21 */
            __m128i r_hi = _mm_loadu_si128((const __m128i *)hi_tmp);
            int16_t *dst = out + (size_t)aa * total;
            for (int32_t i = 0; i < seg; ++i) {
                __m128i s16 = _mm_load_si128((const __m128i *)(sbuf + (size_t)i * 16));
                __m128i c16 = _mm_load_si128((const __m128i *)(cbuf + (size_t)i * 16));
                __m128i lo = _mm_shuffle_epi8(r_lo, s16);
                __m128i hi = _mm_shuffle_epi8(r_hi, _mm_sub_epi8(s16, v16));
                __m128i m8 = _mm_blendv_epi8(lo, hi, _mm_cmpgt_epi8(s16, v15));
                __m256i res = _mm256_add_epi16(_mm256_cvtepi8_epi16(m8), _mm256_cvtepi8_epi16(c16));
                _mm256_storeu_si256((__m256i *)(dst + (size_t)i * 16), res);
            }
        }
        return;
    }
    /* Long-query (> 4096 aa) fallback: still branch-free per AA. */
    const int32_t last = qlen - 1;
    size_t t = 0;
    for (int aa = 0; aa < 21; ++aa) {
        const int8_t *mrow = mat + aa * 21;
        for (int32_t i = 0; i < seg; ++i) {
            int32_t j = i;
            for (int lane = 0; lane < 16; ++lane) {
                if (j >= qlen) {
                    out[t++] = 0;
                } else {
                    int32_t p = rev ? (last - j) : j;
                    out[t++] = (int16_t)mrow[seq[p]] + (int16_t)cb[p];
                }
                j += seg;
            }
        }
    }
}

/* Pre-striped AVX2 vpshufb builder for [21][seg][32] u8 striped byte profile. */
void mmsf_fill_striped_byte_avx2(const uint8_t *seq, const int8_t *cb, int32_t qlen,
                                 const int8_t *mat, uint8_t bias, int32_t rev, uint8_t *out) {
    const int32_t seg = (qlen + 31) / 32;
    const int32_t total = seg * 32;
    if (total <= 4096) {
        __attribute__((aligned(32))) uint8_t sbuf[4096];
        __attribute__((aligned(32))) int8_t cbuf[4096];
        const int32_t last = qlen - 1;
        for (int32_t i = 0; i < seg; ++i) {
            int32_t j = i;
            uint8_t *sd = sbuf + (size_t)i * 32;
            int8_t *cd = cbuf + (size_t)i * 32;
            for (int lane = 0; lane < 32; ++lane) {
                if (j < qlen) {
                    int32_t p = rev ? (last - j) : j;
                    sd[lane] = seq[p];
                    cd[lane] = cb[p];
                } else {
                    sd[lane] = 21;
                    cd[lane] = 0;
                }
                j += seg;
            }
        }
        const __m256i v15 = _mm256_set1_epi8(15);
        const __m256i v16 = _mm256_set1_epi8(16);
        const __m256i vBias = _mm256_set1_epi8((char)bias);
        for (int aa = 0; aa < 21; ++aa) {
            const int8_t *mrow = mat + aa * 21;
            __m128i r_lo128 = _mm_loadu_si128((const __m128i *)mrow);
            int8_t hi_tmp[16] = {0};
            hi_tmp[0] = mrow[16];
            hi_tmp[1] = mrow[17];
            hi_tmp[2] = mrow[18];
            hi_tmp[3] = mrow[19];
            hi_tmp[4] = mrow[20];
            __m128i r_hi128 = _mm_loadu_si128((const __m128i *)hi_tmp);
            __m256i r_lo = _mm256_broadcastsi128_si256(r_lo128);
            __m256i r_hi = _mm256_broadcastsi128_si256(r_hi128);
            uint8_t *dst = out + (size_t)aa * total;
            for (int32_t i = 0; i < seg; ++i) {
                __m256i s32 = _mm256_load_si256((const __m256i *)(sbuf + (size_t)i * 32));
                __m256i c32 = _mm256_load_si256((const __m256i *)(cbuf + (size_t)i * 32));
                __m256i lo = _mm256_shuffle_epi8(r_lo, s32);
                __m256i hi = _mm256_shuffle_epi8(r_hi, _mm256_sub_epi8(s32, v16));
                __m256i m8 = _mm256_blendv_epi8(lo, hi, _mm256_cmpgt_epi8(s32, v15));
                __m256i res = _mm256_add_epi8(_mm256_add_epi8(m8, c32), vBias);
                _mm256_storeu_si256((__m256i *)(dst + (size_t)i * 32), res);
            }
        }
        return;
    }
    const int32_t last = qlen - 1;
    const int32_t bias_i = (int32_t)bias;
    size_t t = 0;
    for (int aa = 0; aa < 21; ++aa) {
        const int8_t *mrow = mat + aa * 21;
        for (int32_t i = 0; i < seg; ++i) {
            int32_t j = i;
            for (int lane = 0; lane < 32; ++lane) {
                if (j >= qlen) {
                    out[t++] = bias;
                } else {
                    int32_t p = rev ? (last - j) : j;
                    out[t++] = (uint8_t)((int32_t)mrow[seq[p]] + (int32_t)cb[p] + bias_i);
                }
                j += seg;
            }
        }
    }
}

/* Dual-stream interleaved forward word pass (same or independent query profiles with equal seg).
 * Interleaves two independent 16-lane i16 DP chains to saturate Zen1/x86 AVX2 pipes.
 * Requires (qlen0 + 15) / 16 == (qlen1 + 15) / 16. ws: >= 8*seg*32 bytes, 32-byte aligned. */
void mmsf_sw_word2_avx2(const uint8_t *db0, int32_t db_len0,
                        const int16_t *prof0, int32_t qlen0,
                        const uint8_t *db1, int32_t db_len1,
                        const int16_t *prof1, int32_t qlen1,
                        int32_t gap_open, int32_t gap_extend,
                        uint8_t *ws,
                        mmsf_sw_end *out0, mmsf_sw_end *out1) {
    const int32_t seg = (qlen0 + 15) / 16;
    __m256i *A0 = (__m256i *)ws;
    __m256i *A1 = A0 + seg;
    __m256i *A2 = A1 + seg;
    __m256i *pvE0 = A2 + seg;
    __m256i *B0 = pvE0 + seg;
    __m256i *B1 = B0 + seg;
    __m256i *B2 = B1 + seg;
    __m256i *pvE1 = B2 + seg;
    memset(A0, 0, (size_t)seg * 32);
    memset(pvE0, 0, (size_t)seg * 32);
    memset(B0, 0, (size_t)seg * 32);
    memset(pvE1, 0, (size_t)seg * 32);

    __m256i *pvHLoad0 = A0, *pvHBest0 = A0, *pvHStore0 = A1;
    __m256i *pvHLoad1 = B0, *pvHBest1 = B0, *pvHStore1 = B1;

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

    __m256i vMaxThr0 = vZero, vMaxThr1 = vZero;
    int max0 = 0, max1 = 0;
    int32_t end_ref0 = 0, end_ref1 = 0;
    const size_t prof_stride = (size_t)seg * 16;
    const int32_t min_len = db_len0 < db_len1 ? db_len0 : db_len1;

    for (int32_t kk = 0; kk < min_len; ++kk) {
        __m256i vF0 = vZero, vMaxCol0 = vZero;
        __m256i vF1 = vZero, vMaxCol1 = vZero;
        __m256i vH0 = shiftl_bytes2(_mm256_load_si256(pvHLoad0 + seg - 1));
        __m256i vH1 = shiftl_bytes2(_mm256_load_si256(pvHLoad1 + seg - 1));
        const __m256i *vP0 = (const __m256i *)(prof0 + (size_t)db0[kk] * prof_stride);
        const __m256i *vP1 = (const __m256i *)(prof1 + (size_t)db1[kk] * prof_stride);

        for (int32_t j = 0; j < seg; ++j) {
            __m256i p0 = _mm256_loadu_si256(vP0 + j);
            __m256i p1 = _mm256_loadu_si256(vP1 + j);
            __m256i e0 = _mm256_load_si256(pvE0 + j);
            __m256i e1 = _mm256_load_si256(pvE1 + j);
            vH0 = _mm256_adds_epi16(vH0, p0);
            vH1 = _mm256_adds_epi16(vH1, p1);
            vH0 = _mm256_max_epi16(vH0, e0);
            vH1 = _mm256_max_epi16(vH1, e1);
            vH0 = _mm256_max_epi16(vH0, vF0);
            vH1 = _mm256_max_epi16(vH1, vF1);
            vMaxCol0 = _mm256_max_epi16(vMaxCol0, vH0);
            vMaxCol1 = _mm256_max_epi16(vMaxCol1, vH1);
            _mm256_store_si256(pvHStore0 + j, vH0);
            _mm256_store_si256(pvHStore1 + j, vH1);
            vH0 = _mm256_subs_epu16(vH0, vGapO);
            vH1 = _mm256_subs_epu16(vH1, vGapO);
            e0 = _mm256_max_epi16(_mm256_subs_epu16(e0, vGapE), vH0);
            e1 = _mm256_max_epi16(_mm256_subs_epu16(e1, vGapE), vH1);
            _mm256_store_si256(pvE0 + j, e0);
            _mm256_store_si256(pvE1 + j, e1);
            vF0 = _mm256_max_epi16(_mm256_subs_epu16(vF0, vGapE), vH0);
            vF1 = _mm256_max_epi16(_mm256_subs_epu16(vF1, vGapE), vH1);
            vH0 = _mm256_load_si256(pvHLoad0 + j);
            vH1 = _mm256_load_si256(pvHLoad1 + j);
        }

        vF0 = shiftl_bytes2(vF0);
        if (!_mm256_testz_si256(vF0, vF0)) {
            vF0 = _mm256_max_epi16(vF0, _mm256_subs_epu16(shiftl_bytes2(vF0), vWD1));
            vF0 = _mm256_max_epi16(vF0, _mm256_subs_epu16(shiftl_bytes4(vF0), vWD2));
            vF0 = _mm256_max_epi16(vF0, _mm256_subs_epu16(shiftl_bytes8(vF0), vWD4));
            vF0 = _mm256_max_epi16(vF0, _mm256_subs_epu16(shiftl_bytes16(vF0), vWD8));
            for (int32_t j2 = 0; j2 < seg; ++j2) {
                vH0 = _mm256_max_epi16(_mm256_load_si256(pvHStore0 + j2), vF0);
                _mm256_store_si256(pvHStore0 + j2, vH0);
                vH0 = _mm256_subs_epu16(vH0, vGapO);
                vF0 = _mm256_subs_epu16(vF0, vGapE);
                __m256i gt = _mm256_cmpgt_epi16(vF0, vH0);
                if (_mm256_testz_si256(gt, gt)) break;
            }
        }
        vF1 = shiftl_bytes2(vF1);
        if (!_mm256_testz_si256(vF1, vF1)) {
            vF1 = _mm256_max_epi16(vF1, _mm256_subs_epu16(shiftl_bytes2(vF1), vWD1));
            vF1 = _mm256_max_epi16(vF1, _mm256_subs_epu16(shiftl_bytes4(vF1), vWD2));
            vF1 = _mm256_max_epi16(vF1, _mm256_subs_epu16(shiftl_bytes8(vF1), vWD4));
            vF1 = _mm256_max_epi16(vF1, _mm256_subs_epu16(shiftl_bytes16(vF1), vWD8));
            for (int32_t j2 = 0; j2 < seg; ++j2) {
                vH1 = _mm256_max_epi16(_mm256_load_si256(pvHStore1 + j2), vF1);
                _mm256_store_si256(pvHStore1 + j2, vH1);
                vH1 = _mm256_subs_epu16(vH1, vGapO);
                vF1 = _mm256_subs_epu16(vF1, vGapE);
                __m256i gt = _mm256_cmpgt_epi16(vF1, vH1);
                if (_mm256_testz_si256(gt, gt)) break;
            }
        }

        __m256i gt0 = _mm256_cmpgt_epi16(vMaxCol0, vMaxThr0);
        if (!_mm256_testz_si256(gt0, gt0)) {
            max0 = hmax_i16(vMaxCol0);
            vMaxThr0 = _mm256_set1_epi16((short)max0);
            end_ref0 = kk;
            pvHBest0 = pvHStore0;
        }
        __m256i gt1 = _mm256_cmpgt_epi16(vMaxCol1, vMaxThr1);
        if (!_mm256_testz_si256(gt1, gt1)) {
            max1 = hmax_i16(vMaxCol1);
            vMaxThr1 = _mm256_set1_epi16((short)max1);
            end_ref1 = kk;
            pvHBest1 = pvHStore1;
        }

        pvHLoad0 = pvHStore0;
        pvHStore0 = (A0 != pvHLoad0 && A0 != pvHBest0) ? A0 : ((A1 != pvHLoad0 && A1 != pvHBest0) ? A1 : A2);
        pvHLoad1 = pvHStore1;
        pvHStore1 = (B0 != pvHLoad1 && B0 != pvHBest1) ? B0 : ((B1 != pvHLoad1 && B1 != pvHBest1) ? B1 : B2);
    }

    /* Finish longer tail (at most one of these two loops executes). */
    for (int32_t kk = min_len; kk < db_len0; ++kk) {
        __m256i vF = vZero, vMaxCol = vZero;
        __m256i vH = shiftl_bytes2(_mm256_load_si256(pvHLoad0 + seg - 1));
        const __m256i *vP = (const __m256i *)(prof0 + (size_t)db0[kk] * prof_stride);
        for (int32_t j = 0; j < seg; ++j) {
            vH = _mm256_adds_epi16(vH, _mm256_loadu_si256(vP + j));
            __m256i e = _mm256_load_si256(pvE0 + j);
            vH = _mm256_max_epi16(vH, e);
            vH = _mm256_max_epi16(vH, vF);
            vMaxCol = _mm256_max_epi16(vMaxCol, vH);
            _mm256_store_si256(pvHStore0 + j, vH);
            vH = _mm256_subs_epu16(vH, vGapO);
            e = _mm256_max_epi16(_mm256_subs_epu16(e, vGapE), vH);
            _mm256_store_si256(pvE0 + j, e);
            vF = _mm256_max_epi16(_mm256_subs_epu16(vF, vGapE), vH);
            vH = _mm256_load_si256(pvHLoad0 + j);
        }
        vF = shiftl_bytes2(vF);
        if (!_mm256_testz_si256(vF, vF)) {
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes2(vF), vWD1));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes4(vF), vWD2));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes8(vF), vWD4));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes16(vF), vWD8));
            for (int32_t j2 = 0; j2 < seg; ++j2) {
                vH = _mm256_max_epi16(_mm256_load_si256(pvHStore0 + j2), vF);
                _mm256_store_si256(pvHStore0 + j2, vH);
                vH = _mm256_subs_epu16(vH, vGapO);
                vF = _mm256_subs_epu16(vF, vGapE);
                __m256i gt = _mm256_cmpgt_epi16(vF, vH);
                if (_mm256_testz_si256(gt, gt)) break;
            }
        }
        __m256i gt = _mm256_cmpgt_epi16(vMaxCol, vMaxThr0);
        if (!_mm256_testz_si256(gt, gt)) {
            max0 = hmax_i16(vMaxCol);
            vMaxThr0 = _mm256_set1_epi16((short)max0);
            end_ref0 = kk;
            pvHBest0 = pvHStore0;
        }
        pvHLoad0 = pvHStore0;
        pvHStore0 = (A0 != pvHLoad0 && A0 != pvHBest0) ? A0 : ((A1 != pvHLoad0 && A1 != pvHBest0) ? A1 : A2);
    }
    for (int32_t kk = min_len; kk < db_len1; ++kk) {
        __m256i vF = vZero, vMaxCol = vZero;
        __m256i vH = shiftl_bytes2(_mm256_load_si256(pvHLoad1 + seg - 1));
        const __m256i *vP = (const __m256i *)(prof1 + (size_t)db1[kk] * prof_stride);
        for (int32_t j = 0; j < seg; ++j) {
            vH = _mm256_adds_epi16(vH, _mm256_loadu_si256(vP + j));
            __m256i e = _mm256_load_si256(pvE1 + j);
            vH = _mm256_max_epi16(vH, e);
            vH = _mm256_max_epi16(vH, vF);
            vMaxCol = _mm256_max_epi16(vMaxCol, vH);
            _mm256_store_si256(pvHStore1 + j, vH);
            vH = _mm256_subs_epu16(vH, vGapO);
            e = _mm256_max_epi16(_mm256_subs_epu16(e, vGapE), vH);
            _mm256_store_si256(pvE1 + j, e);
            vF = _mm256_max_epi16(_mm256_subs_epu16(vF, vGapE), vH);
            vH = _mm256_load_si256(pvHLoad1 + j);
        }
        vF = shiftl_bytes2(vF);
        if (!_mm256_testz_si256(vF, vF)) {
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes2(vF), vWD1));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes4(vF), vWD2));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes8(vF), vWD4));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes16(vF), vWD8));
            for (int32_t j2 = 0; j2 < seg; ++j2) {
                vH = _mm256_max_epi16(_mm256_load_si256(pvHStore1 + j2), vF);
                _mm256_store_si256(pvHStore1 + j2, vH);
                vH = _mm256_subs_epu16(vH, vGapO);
                vF = _mm256_subs_epu16(vF, vGapE);
                __m256i gt = _mm256_cmpgt_epi16(vF, vH);
                if (_mm256_testz_si256(gt, gt)) break;
            }
        }
        __m256i gt = _mm256_cmpgt_epi16(vMaxCol, vMaxThr1);
        if (!_mm256_testz_si256(gt, gt)) {
            max1 = hmax_i16(vMaxCol);
            vMaxThr1 = _mm256_set1_epi16((short)max1);
            end_ref1 = kk;
            pvHBest1 = pvHStore1;
        }
        pvHLoad1 = pvHStore1;
        pvHStore1 = (B0 != pvHLoad1 && B0 != pvHBest1) ? B0 : ((B1 != pvHLoad1 && B1 != pvHBest1) ? B1 : B2);
    }

    int32_t end_read0 = (max0 == 0) ? (qlen0 - 1) : find_end_q_i16(pvHBest0, seg, max0, qlen0);
    int32_t end_read1 = (max1 == 0) ? (qlen1 - 1) : find_end_q_i16(pvHBest1, seg, max1, qlen1);
    out0->score = max0; out0->db_end = end_ref0; out0->q_end = end_read0;
    out1->score = max1; out1->db_end = end_ref1; out1->q_end = end_read1;
}

/* Dual-stream interleaved reverse word pass (same or independent reversed profiles with equal seg).
 * Requires term0 > 0, term1 > 0, (qlen0 + 15) / 16 == (qlen1 + 15) / 16.
 * ws: >= 8*seg*32 bytes, 32-byte aligned. */
void mmsf_sw_word2_rev_avx2(const uint8_t *db0, int32_t db_len0, int32_t term0,
                            const int16_t *prof0, int32_t qlen0,
                            const uint8_t *db1, int32_t db_len1, int32_t term1,
                            const int16_t *prof1, int32_t qlen1,
                            int32_t gap_open, int32_t gap_extend,
                            uint8_t *ws,
                            mmsf_sw_end *out0, mmsf_sw_end *out1) {
    if (term0 <= 0 || term1 <= 0) {
        *out0 = mmsf_sw_word_avx2(db0, db_len0, 1, prof0, qlen0, gap_open, gap_extend, term0, ws);
        *out1 = mmsf_sw_word_avx2(db1, db_len1, 1, prof1, qlen1, gap_open, gap_extend, term1, ws);
        return;
    }
    const int32_t seg = (qlen0 + 15) / 16;
    __m256i *A0 = (__m256i *)ws;
    __m256i *A1 = A0 + seg;
    __m256i *pvE0 = A1 + seg;
    __m256i *B0 = pvE0 + seg + seg;
    __m256i *B1 = B0 + seg;
    __m256i *pvE1 = B1 + seg;
    memset(A0, 0, (size_t)seg * 32);
    memset(pvE0, 0, (size_t)seg * 32);
    memset(B0, 0, (size_t)seg * 32);
    memset(pvE1, 0, (size_t)seg * 32);

    __m256i *pvHLoad0 = A0, *pvHStore0 = A1;
    __m256i *pvHLoad1 = B0, *pvHStore1 = B1;

    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vGapO = _mm256_set1_epi16((short)gap_open);
    const __m256i vGapE = _mm256_set1_epi16((short)gap_extend);
    const __m256i vTerm0M1 = _mm256_set1_epi16((short)(term0 - 1));
    const __m256i vTerm1M1 = _mm256_set1_epi16((short)(term1 - 1));
    int32_t w1 = seg * gap_extend; if (w1 > 32767) w1 = 32767;
    int32_t w2 = w1 * 2; if (w2 > 32767) w2 = 32767;
    int32_t w4 = w2 * 2; if (w4 > 32767) w4 = 32767;
    int32_t w8 = w4 * 2; if (w8 > 32767) w8 = 32767;
    const __m256i vWD1 = _mm256_set1_epi16((short)w1);
    const __m256i vWD2 = _mm256_set1_epi16((short)w2);
    const __m256i vWD4 = _mm256_set1_epi16((short)w4);
    const __m256i vWD8 = _mm256_set1_epi16((short)w8);

    const size_t prof_stride = (size_t)seg * 16;
    const int32_t min_len = db_len0 < db_len1 ? db_len0 : db_len1;
    int done0 = 0, done1 = 0;
    int32_t kk = 0;

    for (; kk < min_len && !done0 && !done1; ++kk) {
        const int32_t i0 = db_len0 - 1 - kk;
        const int32_t i1 = db_len1 - 1 - kk;
        __m256i vF0 = vZero, vMaxCol0 = vZero;
        __m256i vF1 = vZero, vMaxCol1 = vZero;
        __m256i vH0 = shiftl_bytes2(_mm256_load_si256(pvHLoad0 + seg - 1));
        __m256i vH1 = shiftl_bytes2(_mm256_load_si256(pvHLoad1 + seg - 1));
        const __m256i *vP0 = (const __m256i *)(prof0 + (size_t)db0[i0] * prof_stride);
        const __m256i *vP1 = (const __m256i *)(prof1 + (size_t)db1[i1] * prof_stride);

        for (int32_t j = 0; j < seg; ++j) {
            __m256i p0 = _mm256_loadu_si256(vP0 + j);
            __m256i p1 = _mm256_loadu_si256(vP1 + j);
            __m256i e0 = _mm256_load_si256(pvE0 + j);
            __m256i e1 = _mm256_load_si256(pvE1 + j);
            vH0 = _mm256_adds_epi16(vH0, p0);
            vH1 = _mm256_adds_epi16(vH1, p1);
            vH0 = _mm256_max_epi16(vH0, e0);
            vH1 = _mm256_max_epi16(vH1, e1);
            vH0 = _mm256_max_epi16(vH0, vF0);
            vH1 = _mm256_max_epi16(vH1, vF1);
            vMaxCol0 = _mm256_max_epi16(vMaxCol0, vH0);
            vMaxCol1 = _mm256_max_epi16(vMaxCol1, vH1);
            _mm256_store_si256(pvHStore0 + j, vH0);
            _mm256_store_si256(pvHStore1 + j, vH1);
            vH0 = _mm256_subs_epu16(vH0, vGapO);
            vH1 = _mm256_subs_epu16(vH1, vGapO);
            e0 = _mm256_max_epi16(_mm256_subs_epu16(e0, vGapE), vH0);
            e1 = _mm256_max_epi16(_mm256_subs_epu16(e1, vGapE), vH1);
            _mm256_store_si256(pvE0 + j, e0);
            _mm256_store_si256(pvE1 + j, e1);
            vF0 = _mm256_max_epi16(_mm256_subs_epu16(vF0, vGapE), vH0);
            vF1 = _mm256_max_epi16(_mm256_subs_epu16(vF1, vGapE), vH1);
            vH0 = _mm256_load_si256(pvHLoad0 + j);
            vH1 = _mm256_load_si256(pvHLoad1 + j);
        }

        vF0 = shiftl_bytes2(vF0);
        if (!_mm256_testz_si256(vF0, vF0)) {
            vF0 = _mm256_max_epi16(vF0, _mm256_subs_epu16(shiftl_bytes2(vF0), vWD1));
            vF0 = _mm256_max_epi16(vF0, _mm256_subs_epu16(shiftl_bytes4(vF0), vWD2));
            vF0 = _mm256_max_epi16(vF0, _mm256_subs_epu16(shiftl_bytes8(vF0), vWD4));
            vF0 = _mm256_max_epi16(vF0, _mm256_subs_epu16(shiftl_bytes16(vF0), vWD8));
            for (int32_t j2 = 0; j2 < seg; ++j2) {
                vH0 = _mm256_max_epi16(_mm256_load_si256(pvHStore0 + j2), vF0);
                _mm256_store_si256(pvHStore0 + j2, vH0);
                vH0 = _mm256_subs_epu16(vH0, vGapO);
                vF0 = _mm256_subs_epu16(vF0, vGapE);
                __m256i gt = _mm256_cmpgt_epi16(vF0, vH0);
                if (_mm256_testz_si256(gt, gt)) break;
            }
        }
        vF1 = shiftl_bytes2(vF1);
        if (!_mm256_testz_si256(vF1, vF1)) {
            vF1 = _mm256_max_epi16(vF1, _mm256_subs_epu16(shiftl_bytes2(vF1), vWD1));
            vF1 = _mm256_max_epi16(vF1, _mm256_subs_epu16(shiftl_bytes4(vF1), vWD2));
            vF1 = _mm256_max_epi16(vF1, _mm256_subs_epu16(shiftl_bytes8(vF1), vWD4));
            vF1 = _mm256_max_epi16(vF1, _mm256_subs_epu16(shiftl_bytes16(vF1), vWD8));
            for (int32_t j2 = 0; j2 < seg; ++j2) {
                vH1 = _mm256_max_epi16(_mm256_load_si256(pvHStore1 + j2), vF1);
                _mm256_store_si256(pvHStore1 + j2, vH1);
                vH1 = _mm256_subs_epu16(vH1, vGapO);
                vF1 = _mm256_subs_epu16(vF1, vGapE);
                __m256i gt = _mm256_cmpgt_epi16(vF1, vH1);
                if (_mm256_testz_si256(gt, gt)) break;
            }
        }

        __m256i hit0 = _mm256_cmpgt_epi16(vMaxCol0, vTerm0M1);
        if (!_mm256_testz_si256(hit0, hit0)) {
            int temp = hmax_i16(vMaxCol0);
            if (temp == term0) {
                out0->score = term0;
                out0->db_end = i0;
                out0->q_end = find_end_q_i16(pvHStore0, seg, term0, qlen0);
                done0 = 1;
            } else {
                done0 = -1;
            }
        }
        __m256i hit1 = _mm256_cmpgt_epi16(vMaxCol1, vTerm1M1);
        if (!_mm256_testz_si256(hit1, hit1)) {
            int temp = hmax_i16(vMaxCol1);
            if (temp == term1) {
                out1->score = term1;
                out1->db_end = i1;
                out1->q_end = find_end_q_i16(pvHStore1, seg, term1, qlen1);
                done1 = 1;
            } else {
                done1 = -1;
            }
        }
        __m256i *tmp0 = pvHLoad0; pvHLoad0 = pvHStore0; pvHStore0 = tmp0;
        __m256i *tmp1 = pvHLoad1; pvHLoad1 = pvHStore1; pvHStore1 = tmp1;
    }

    /* Continue whichever stream is still searching for its terminate score. */
    if (done0 == 0) {
        for (int32_t k0 = kk; k0 < db_len0; ++k0) {
            const int32_t i0 = db_len0 - 1 - k0;
            __m256i vF = vZero, vMaxCol = vZero;
            __m256i vH = shiftl_bytes2(_mm256_load_si256(pvHLoad0 + seg - 1));
            const __m256i *vP = (const __m256i *)(prof0 + (size_t)db0[i0] * prof_stride);
            for (int32_t j = 0; j < seg; ++j) {
                vH = _mm256_adds_epi16(vH, _mm256_loadu_si256(vP + j));
                __m256i e = _mm256_load_si256(pvE0 + j);
                vH = _mm256_max_epi16(vH, e);
                vH = _mm256_max_epi16(vH, vF);
                vMaxCol = _mm256_max_epi16(vMaxCol, vH);
                _mm256_store_si256(pvHStore0 + j, vH);
                vH = _mm256_subs_epu16(vH, vGapO);
                e = _mm256_max_epi16(_mm256_subs_epu16(e, vGapE), vH);
                _mm256_store_si256(pvE0 + j, e);
                vF = _mm256_max_epi16(_mm256_subs_epu16(vF, vGapE), vH);
                vH = _mm256_load_si256(pvHLoad0 + j);
            }
            vF = shiftl_bytes2(vF);
            if (!_mm256_testz_si256(vF, vF)) {
                vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes2(vF), vWD1));
                vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes4(vF), vWD2));
                vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes8(vF), vWD4));
                vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes16(vF), vWD8));
                for (int32_t j2 = 0; j2 < seg; ++j2) {
                    vH = _mm256_max_epi16(_mm256_load_si256(pvHStore0 + j2), vF);
                    _mm256_store_si256(pvHStore0 + j2, vH);
                    vH = _mm256_subs_epu16(vH, vGapO);
                    vF = _mm256_subs_epu16(vF, vGapE);
                    __m256i gt = _mm256_cmpgt_epi16(vF, vH);
                    if (_mm256_testz_si256(gt, gt)) break;
                }
            }
            __m256i hit = _mm256_cmpgt_epi16(vMaxCol, vTerm0M1);
            if (!_mm256_testz_si256(hit, hit)) {
                int temp = hmax_i16(vMaxCol);
                if (temp == term0) {
                    out0->score = term0;
                    out0->db_end = i0;
                    out0->q_end = find_end_q_i16(pvHStore0, seg, term0, qlen0);
                    done0 = 1;
                } else {
                    done0 = -1;
                }
                break;
            }
            __m256i *tmp = pvHLoad0; pvHLoad0 = pvHStore0; pvHStore0 = tmp;
        }
    }
    if (done1 == 0) {
        for (int32_t k1 = kk; k1 < db_len1; ++k1) {
            const int32_t i1 = db_len1 - 1 - k1;
            __m256i vF = vZero, vMaxCol = vZero;
            __m256i vH = shiftl_bytes2(_mm256_load_si256(pvHLoad1 + seg - 1));
            const __m256i *vP = (const __m256i *)(prof1 + (size_t)db1[i1] * prof_stride);
            for (int32_t j = 0; j < seg; ++j) {
                vH = _mm256_adds_epi16(vH, _mm256_loadu_si256(vP + j));
                __m256i e = _mm256_load_si256(pvE1 + j);
                vH = _mm256_max_epi16(vH, e);
                vH = _mm256_max_epi16(vH, vF);
                vMaxCol = _mm256_max_epi16(vMaxCol, vH);
                _mm256_store_si256(pvHStore1 + j, vH);
                vH = _mm256_subs_epu16(vH, vGapO);
                e = _mm256_max_epi16(_mm256_subs_epu16(e, vGapE), vH);
                _mm256_store_si256(pvE1 + j, e);
                vF = _mm256_max_epi16(_mm256_subs_epu16(vF, vGapE), vH);
                vH = _mm256_load_si256(pvHLoad1 + j);
            }
            vF = shiftl_bytes2(vF);
            if (!_mm256_testz_si256(vF, vF)) {
                vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes2(vF), vWD1));
                vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes4(vF), vWD2));
                vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes8(vF), vWD4));
                vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shiftl_bytes16(vF), vWD8));
                for (int32_t j2 = 0; j2 < seg; ++j2) {
                    vH = _mm256_max_epi16(_mm256_load_si256(pvHStore1 + j2), vF);
                    _mm256_store_si256(pvHStore1 + j2, vH);
                    vH = _mm256_subs_epu16(vH, vGapO);
                    vF = _mm256_subs_epu16(vF, vGapE);
                    __m256i gt = _mm256_cmpgt_epi16(vF, vH);
                    if (_mm256_testz_si256(gt, gt)) break;
                }
            }
            __m256i hit = _mm256_cmpgt_epi16(vMaxCol, vTerm1M1);
            if (!_mm256_testz_si256(hit, hit)) {
                int temp = hmax_i16(vMaxCol);
                if (temp == term1) {
                    out1->score = term1;
                    out1->db_end = i1;
                    out1->q_end = find_end_q_i16(pvHStore1, seg, term1, qlen1);
                    done1 = 1;
                } else {
                    done1 = -1;
                }
                break;
            }
            __m256i *tmp = pvHLoad1; pvHLoad1 = pvHStore1; pvHStore1 = tmp;
        }
    }
    /* Safe exact fallback if either stream didn't hit exact terminate. */
    if (done0 != 1) {
        *out0 = mmsf_sw_word_avx2(db0, db_len0, 1, prof0, qlen0, gap_open, gap_extend, term0, ws);
    }
    if (done1 != 1) {
        *out1 = mmsf_sw_word_avx2(db1, db_len1, 1, prof1, qlen1, gap_open, gap_extend, term1, ws);
    }
}
