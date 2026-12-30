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

/* ==================== Exact Banded Affine Traceback Row (AVX2 8 x i32) ====================
 * Adapted from foldseek-golf (GPL-3.0-only, 23a15c17) prefix-max horizontal F recurrence:
 * F[k] = max_{t<=k}(cand[t]) - k*ge, preserving 100% bit-identical i32 H/E/F and dp bits. */

static inline __m256i shl1_i32_avx2(__m256i lo, __m256i x) {
    return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(lo, x, 0x21), 12);
}
static inline __m256i shl2_i32_avx2(__m256i lo, __m256i x) {
    return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(lo, x, 0x21), 8);
}
static inline __m256i shl4_i32_avx2(__m256i lo, __m256i x) {
    return _mm256_permute2x128_si256(lo, x, 0x21);
}

void fs_tb_row_avx2(
    int32_t j_lo,
    int32_t j_hi,
    int32_t u_start,
    int32_t go,
    int32_t ge,
    int32_t cb,
    const int16_t *rss,
    const int16_t *raa,
    int32_t dual,
    const uint8_t *tss,
    const uint8_t *taa,
    const int32_t *hp,
    int32_t *hc,
    int32_t *ec,
    uint8_t *dp_row
) {
    const int32_t TB_NEG_INF = -500000000;
    int32_t rss_cb[ALPH];
    for (int k = 0; k < ALPH; ++k) rss_cb[k] = (int32_t)rss[k] + cb;

    int32_t u = u_start;
    int32_t f_val = TB_NEG_INF;
    {
        int32_t sub = rss_cb[tss[j_lo]];
        if (dual) sub += (int32_t)raa[taa[j_lo]];
        int32_t diag = (j_lo == 0) ? TB_NEG_INF : (hp[u] + sub);
        int32_t open_e = hp[u + 1] - go;
        int32_t ext_e = ec[u + 1] - ge;
        int32_t e_val = (ext_e >= open_e) ? ext_e : open_e;
        uint8_t e_ext = (ext_e >= open_e) ? 1u : 0u;
        int32_t h_val;
        uint8_t h_src;
        if (diag >= e_val && diag >= f_val) { h_val = diag; h_src = 0u; }
        else if (e_val >= f_val)            { h_val = e_val; h_src = 1u; }
        else                                { h_val = f_val; h_src = 2u; }
        hc[u] = h_val;
        ec[u] = e_val;
        dp_row[u] = (uint8_t)(h_src | (e_ext << 2));
        u++;
    }

    int32_t h_left = hc[u - 1];
    int32_t j = j_lo + 1;

    if (go >= ge && j + 8 <= j_hi + 1) {
        const __m256i v_go   = _mm256_set1_epi32(go);
        const __m256i v_ge   = _mm256_set1_epi32(ge);
        const __m256i v_kge  = _mm256_setr_epi32(0, ge, 2*ge, 3*ge, 4*ge, 5*ge, 6*ge, 7*ge);
        const __m256i v_min  = _mm256_set1_epi32(-2147483647 - 1);
        const __m256i v_zero = _mm256_setzero_si256();
        const __m256i v_1    = _mm256_set1_epi32(1);
        const __m256i v_2    = _mm256_set1_epi32(2);
        const __m256i v_4    = _mm256_set1_epi32(4);
        const __m256i v_8    = _mm256_set1_epi32(8);
        const __m128i sh_b4  = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);

        for (; j + 8 <= j_hi + 1; j += 8, u += 8) {
            __m256i v_sub;
            if (dual) {
                v_sub = _mm256_setr_epi32(
                    rss_cb[tss[j + 0]] + (int32_t)raa[taa[j + 0]],
                    rss_cb[tss[j + 1]] + (int32_t)raa[taa[j + 1]],
                    rss_cb[tss[j + 2]] + (int32_t)raa[taa[j + 2]],
                    rss_cb[tss[j + 3]] + (int32_t)raa[taa[j + 3]],
                    rss_cb[tss[j + 4]] + (int32_t)raa[taa[j + 4]],
                    rss_cb[tss[j + 5]] + (int32_t)raa[taa[j + 5]],
                    rss_cb[tss[j + 6]] + (int32_t)raa[taa[j + 6]],
                    rss_cb[tss[j + 7]] + (int32_t)raa[taa[j + 7]]);
            } else {
                v_sub = _mm256_setr_epi32(
                    rss_cb[tss[j + 0]], rss_cb[tss[j + 1]], rss_cb[tss[j + 2]], rss_cb[tss[j + 3]],
                    rss_cb[tss[j + 4]], rss_cb[tss[j + 5]], rss_cb[tss[j + 6]], rss_cb[tss[j + 7]]);
            }

            __m256i v_hp0   = _mm256_loadu_si256((const __m256i *)(hp + u));
            __m256i v_hp1   = _mm256_loadu_si256((const __m256i *)(hp + u + 1));
            __m256i v_ec1   = _mm256_loadu_si256((const __m256i *)(ec + u + 1));
            __m256i v_diag  = _mm256_add_epi32(v_hp0, v_sub);
            __m256i v_opene = _mm256_sub_epi32(v_hp1, v_go);
            __m256i v_exte  = _mm256_sub_epi32(v_ec1, v_ge);
            __m256i v_e     = _mm256_max_epi32(v_opene, v_exte);
            __m256i v_eext  = _mm256_andnot_si256(_mm256_cmpgt_epi32(v_opene, v_exte), v_4);
            _mm256_storeu_si256((__m256i *)(ec + u), v_e);

            __m256i v_m0 = _mm256_max_epi32(v_diag, v_e);

            int32_t open_f0 = h_left - go;
            int32_t ext_f0  = f_val - ge;
            int32_t f0      = (ext_f0 >= open_f0) ? ext_f0 : open_f0;
            int32_t fext0   = (ext_f0 >= open_f0) ? 8 : 0;

            __m256i v_m0s  = shl1_i32_avx2(v_zero, v_m0);
            __m256i v_cand = _mm256_add_epi32(_mm256_sub_epi32(v_m0s, v_go), v_kge);
            v_cand = _mm256_blend_epi32(v_cand, _mm256_set1_epi32(f0), 0x01);

            __m256i p = _mm256_max_epi32(v_cand, shl1_i32_avx2(v_min, v_cand));
            p = _mm256_max_epi32(p, shl2_i32_avx2(v_min, p));
            p = _mm256_max_epi32(p, shl4_i32_avx2(v_min, p));

            __m256i v_f     = _mm256_sub_epi32(p, v_kge);
            __m256i v_prior = shl1_i32_avx2(v_min, p);
            __m256i v_fext  = _mm256_andnot_si256(_mm256_cmpgt_epi32(v_cand, v_prior), v_8);
            v_fext = _mm256_blend_epi32(v_fext, _mm256_set1_epi32(fext0), 0x01);

            __m256i v_h = _mm256_max_epi32(v_m0, v_f);
            _mm256_storeu_si256((__m256i *)(hc + u), v_h);

            __m256i v_ef   = _mm256_blendv_epi8(v_1, v_2, _mm256_cmpgt_epi32(v_f, v_e));
            __m256i v_hsrc = _mm256_and_si256(_mm256_cmpgt_epi32(v_h, v_diag), v_ef);
            __m256i v_code = _mm256_or_si256(_mm256_or_si256(v_hsrc, v_eext), v_fext);

            __m128i lo = _mm_shuffle_epi8(_mm256_castsi256_si128(v_code), sh_b4);
            __m128i hi = _mm_shuffle_epi8(_mm256_extracti128_si256(v_code, 1), sh_b4);
            uint64_t b8 = (uint64_t)(uint32_t)_mm_cvtsi128_si32(lo)
                        | ((uint64_t)(uint32_t)_mm_cvtsi128_si32(hi) << 32);
            memcpy(dp_row + u, &b8, 8);

            h_left = _mm_extract_epi32(_mm256_extracti128_si256(v_h, 1), 3);
            f_val  = _mm_extract_epi32(_mm256_extracti128_si256(v_f, 1), 3);
        }
    }

    for (; j <= j_hi; ++j, ++u) {
        int32_t sub = rss_cb[tss[j]];
        if (dual) sub += (int32_t)raa[taa[j]];
        int32_t diag = hp[u] + sub;
        int32_t open_e = hp[u + 1] - go;
        int32_t ext_e = ec[u + 1] - ge;
        int32_t e_val = (ext_e >= open_e) ? ext_e : open_e;
        uint8_t e_ext = (ext_e >= open_e) ? 1u : 0u;
        int32_t open_f = h_left - go;
        int32_t ext_f = f_val - ge;
        f_val = (ext_f >= open_f) ? ext_f : open_f;
        uint8_t f_ext = (ext_f >= open_f) ? 1u : 0u;
        int32_t h_val;
        uint8_t h_src;
        if (diag >= e_val && diag >= f_val) { h_val = diag; h_src = 0u; }
        else if (e_val >= f_val)            { h_val = e_val; h_src = 1u; }
        else                                { h_val = f_val; h_src = 2u; }
        hc[u] = h_val;
        ec[u] = e_val;
        dp_row[u] = (uint8_t)(h_src | (e_ext << 2) | (f_ext << 3));
        h_left = h_val;
    }
}
