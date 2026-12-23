/* AVX2 kernels for foldseek-fast:
 * 1. Striped 32 x u8 ungapped diagonal prefilter scorer (3Di alphabet).
 * 2. Striped 16 x i16 Gotoh Smith-Waterman supporting both 3Di-only and dual-alphabet (3Di + AA). */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define ALPH 21
#define VL_U8 32
#define VL_I16 16

typedef struct {
    int32_t score;
    int32_t db_end;
    int32_t q_end;
} fs_sw_end;

static inline uint8_t *align64(uint8_t *p) {
    return (uint8_t *)(((uintptr_t)p + 63) & ~(uintptr_t)63);
}

static inline __m256i shl_b1(__m256i x) {
    return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, x, 0x08), 15);
}
static inline __m256i shl_b2(__m256i x) {
    return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, x, 0x08), 14);
}
static inline __m256i shl_b4(__m256i x) {
    return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, x, 0x08), 12);
}
static inline __m256i shl_b8(__m256i x) {
    return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, x, 0x08), 8);
}
static inline __m256i shl_b16(__m256i x) {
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

/* ==================== Ungapped 3Di Prefilter (AVX2 32 x u8) ==================== */

void fs_ungapped_profile_avx2(const uint8_t *lin, int len, uint8_t bias, uint8_t *out) {
    int W = (len + VL_U8 - 1) / VL_U8;
    if (W < 1) W = 1;
    uint8_t *o = align64(out);
    for (int r = 0; r < ALPH; r++)
        for (int i = 0; i < W; i++)
            for (int k = 0; k < VL_U8; k++) {
                int pos = k * W + i;
                *o++ = pos < len ? lin[(size_t)r * len + pos] : bias;
            }
}

#define DEF_UNGAPPED_AVX2(WW)                                                              \
    static int u_w##WW(const __m256i *prof, __m256i vb, const uint8_t *t, int n) {         \
        __m256i H[WW];                                                                     \
        for (int i = 0; i < WW; i++) H[i] = _mm256_setzero_si256();                        \
        __m256i M = _mm256_setzero_si256();                                                \
        for (int j = 0; j < n; j++) {                                                      \
            const __m256i *p = prof + (size_t)t[j] * WW;                                   \
            __m256i S = shl_b1(H[WW - 1]);                                                 \
            for (int i = WW - 1; i > 0; i--) {                                             \
                __m256i x = _mm256_subs_epu8(_mm256_adds_epu8(H[i - 1], _mm256_load_si256(p + i)), vb); \
                H[i] = x;                                                                  \
                M = _mm256_max_epu8(M, x);                                                 \
            }                                                                              \
            __m256i x = _mm256_subs_epu8(_mm256_adds_epu8(S, _mm256_load_si256(p)), vb);   \
            H[0] = x;                                                                      \
            M = _mm256_max_epu8(M, x);                                                     \
        }                                                                                  \
        return hmax_u8(M);                                                                 \
    }
DEF_UNGAPPED_AVX2(1)
DEF_UNGAPPED_AVX2(2)
DEF_UNGAPPED_AVX2(3)
DEF_UNGAPPED_AVX2(4)
DEF_UNGAPPED_AVX2(5)
DEF_UNGAPPED_AVX2(6)
DEF_UNGAPPED_AVX2(7)
DEF_UNGAPPED_AVX2(8)
DEF_UNGAPPED_AVX2(9)
DEF_UNGAPPED_AVX2(10)
DEF_UNGAPPED_AVX2(11)
DEF_UNGAPPED_AVX2(12)

static int u_generic(const __m256i *prof, int W, __m256i vb, const uint8_t *t, int n, __m256i *a, __m256i *b) {
    __m256i M = _mm256_setzero_si256();
    __m256i *cur = a, *prev = b;
    memset(cur, 0, (size_t)W * sizeof(__m256i));
    memset(prev, 0, (size_t)W * sizeof(__m256i));
    for (int j = 0; j < n; j++) {
        const __m256i *p = prof + (size_t)t[j] * W;
        __m256i S = shl_b1(_mm256_load_si256(cur + W - 1));
        __m256i *tmp = prev; prev = cur; cur = tmp;
        for (int i = 0; i < W; i++) {
            S = _mm256_subs_epu8(_mm256_adds_epu8(S, _mm256_load_si256(p + i)), vb);
            _mm256_store_si256(cur + i, S);
            M = _mm256_max_epu8(M, S);
            S = _mm256_load_si256(prev + i);
        }
    }
    return hmax_u8(M);
}

int fs_ungapped_score_avx2(const uint8_t *prof_raw, int len, uint8_t bias, const uint8_t *t, int n, uint8_t *work) {
    int W = (len + VL_U8 - 1) / VL_U8;
    if (W < 1) W = 1;
    const __m256i *prof = (const __m256i *)align64((uint8_t *)prof_raw);
    __m256i vb = _mm256_set1_epi8((char)bias);
    switch (W) {
    case 1: return u_w1(prof, vb, t, n);
    case 2: return u_w2(prof, vb, t, n);
    case 3: return u_w3(prof, vb, t, n);
    case 4: return u_w4(prof, vb, t, n);
    case 5: return u_w5(prof, vb, t, n);
    case 6: return u_w6(prof, vb, t, n);
    case 7: return u_w7(prof, vb, t, n);
    case 8: return u_w8(prof, vb, t, n);
    case 9: return u_w9(prof, vb, t, n);
    case 10: return u_w10(prof, vb, t, n);
    case 11: return u_w11(prof, vb, t, n);
    case 12: return u_w12(prof, vb, t, n);
    default: {
        __m256i *a = (__m256i *)align64(work);
        return u_generic(prof, W, vb, t, n, a, a + W);
    }
    }
}

/* ==================== Dual-Alphabet 3Di+AA Gotoh SW (AVX2 16 x i16) ==================== */

static inline int32_t find_end_q_i16(const __m256i *pv, int32_t seg, int max, int32_t qlen) {
    const __m256i vMax = _mm256_set1_epi16((short)max);
    int32_t end_q = qlen - 1;
    for (int32_t j = 0; j < seg; ++j) {
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi16(_mm256_load_si256(pv + j), vMax));
        while (mask) {
            int lane = __builtin_ctz(mask) >> 1;
            int32_t cand = j + lane * seg;
            if (cand < qlen && cand < end_q) end_q = cand;
            mask &= ~(3u << (lane * 2));
        }
    }
    return end_q;
}

/* If prof_aa != NULL, scores prof_ss[db_ss[i]] + prof_aa[db_aa[i]] per cell (3Di+AA mode).
 * If prof_aa == NULL, scores prof_ss[db_ss[i]] only (3Di-only mode).
 * Returns score == -1 on i16 overflow (max >= 30000) so caller falls back to i32. */
fs_sw_end fs_sw_word_avx2(
    const uint8_t *db_ss,
    const uint8_t *db_aa,
    int32_t db_len,
    int32_t rev,
    const int16_t *prof_ss,
    const int16_t *prof_aa,
    int32_t qlen,
    int32_t gap_open,
    int32_t gap_extend,
    int32_t terminate,
    uint8_t *ws_raw
) {
    const int32_t seg = (qlen + VL_I16 - 1) / VL_I16;
    __m256i *B0 = (__m256i *)align64(ws_raw);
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
    int32_t end_ref = -1;
    const int dual = (prof_aa != NULL && db_aa != NULL);

    for (int32_t kk = 0; kk < db_len; kk++) {
        const int32_t i = rev ? db_len - 1 - kk : kk;
        __m256i vF = vZero, vMaxColumn = vZero;
        __m256i vH = shl_b2(_mm256_load_si256(pvHLoad + seg - 1));
        const __m256i *vPs = (const __m256i *)(prof_ss + (size_t)db_ss[i] * seg * VL_I16);
        const __m256i *vPa = dual ? (const __m256i *)(prof_aa + (size_t)db_aa[i] * seg * VL_I16) : NULL;

        for (int32_t j = 0; j < seg; j++) {
            __m256i sc = _mm256_loadu_si256(vPs + j);
            if (dual) sc = _mm256_adds_epi16(sc, _mm256_loadu_si256(vPa + j));
            vH = _mm256_adds_epi16(vH, sc);
            __m256i e = _mm256_load_si256(pvE + j);
            vH = _mm256_max_epi16(vH, e);
            vH = _mm256_max_epi16(vH, vF);
            vH = _mm256_max_epi16(vH, vZero);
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

        vF = shl_b2(vF);
        if (!_mm256_testz_si256(vF, vF)) {
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shl_b2(vF), vWD1));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shl_b4(vF), vWD2));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shl_b8(vF), vWD4));
            vF = _mm256_max_epi16(vF, _mm256_subs_epu16(shl_b16(vF), vWD8));
            for (int32_t j = 0; j < seg; ++j) {
                vH = _mm256_load_si256(pvHStore + j);
                vH = _mm256_max_epi16(vH, vF);
                _mm256_store_si256(pvHStore + j, vH);
                vMaxColumn = _mm256_max_epi16(vMaxColumn, vH);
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
                if (max >= 30000) {
                    fs_sw_end ov = {-1, -1, -1};
                    return ov;
                }
                end_ref = i;
                pvHBest = pvHStore;
            }
        }
        if (terminate >= 0 && max >= terminate) break;
        pvHLoad = pvHStore;
        pvHStore = (B0 != pvHLoad && B0 != pvHBest) ? B0 : ((B1 != pvHLoad && B1 != pvHBest) ? B1 : B2);
    }

    int32_t end_q = (max <= 0) ? (qlen - 1) : find_end_q_i16(pvHBest, seg, max, qlen);
    fs_sw_end r = {max, end_ref, end_q};
    return r;
}
