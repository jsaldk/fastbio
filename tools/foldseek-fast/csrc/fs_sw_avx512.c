/* AVX-512BW/VL kernels for foldseek-fast:
 * 1. Striped 64 x u8 ungapped diagonal prefilter scorer (3Di alphabet).
 * 2. Striped 32 x i16 Gotoh Smith-Waterman supporting both 3Di-only and dual-alphabet (3Di + AA). */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define ALPH 21
#define VL_U8 64
#define VL_I16 32

typedef struct {
    int32_t score;
    int32_t db_end;
    int32_t q_end;
} fs_sw_end;

static inline uint8_t *align64(uint8_t *p) {
    return (uint8_t *)(((uintptr_t)p + 63) & ~(uintptr_t)63);
}

static inline __m512i shl_b1_512(__m512i a) {
    __m512i up16 = _mm512_alignr_epi64(a, _mm512_setzero_si512(), 6);
    return _mm512_alignr_epi8(a, up16, 15);
}

static inline int hmax_u8_512(__m512i v) {
    __m256i y = _mm256_max_epu8(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i m = _mm_max_epu8(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    return _mm_cvtsi128_si32(m) & 0xff;
}

static inline int hmax_i16_512(__m512i v) {
    __m256i y = _mm256_max_epi16(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i m = _mm_max_epi16(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    return (int16_t)(_mm_cvtsi128_si32(m) & 0xffff);
}

/* ==================== Ungapped 3Di Prefilter (AVX-512 64 x u8) ==================== */

void fs_ungapped_profile_avx512(const uint8_t *lin, int len, uint8_t bias, uint8_t *out) {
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

#define DEF_UNGAPPED_512(WW)                                                               \
    static int u512_w##WW(const uint8_t *prof, __m512i vb, const uint8_t *t, int n) {      \
        __m512i H[WW];                                                                     \
        for (int i = 0; i < WW; i++) H[i] = _mm512_setzero_si512();                        \
        __m512i M = _mm512_setzero_si512();                                                \
        for (int j = 0; j < n; j++) {                                                      \
            const uint8_t *p = prof + (size_t)t[j] * (WW * 64);                            \
            __m512i S = shl_b1_512(H[WW - 1]);                                             \
            for (int i = WW - 1; i > 0; i--) {                                             \
                __m512i x = _mm512_subs_epu8(_mm512_adds_epu8(H[i - 1], _mm512_loadu_si512(p + i * 64)), vb); \
                H[i] = x;                                                                  \
                M = _mm512_max_epu8(M, x);                                                 \
            }                                                                              \
            __m512i x = _mm512_subs_epu8(_mm512_adds_epu8(S, _mm512_loadu_si512(p)), vb);   \
            H[0] = x;                                                                      \
            M = _mm512_max_epu8(M, x);                                                     \
        }                                                                                  \
        return hmax_u8_512(M);                                                             \
    }
DEF_UNGAPPED_512(1)
DEF_UNGAPPED_512(2)
DEF_UNGAPPED_512(3)
DEF_UNGAPPED_512(4)
DEF_UNGAPPED_512(5)
DEF_UNGAPPED_512(6)
DEF_UNGAPPED_512(7)
DEF_UNGAPPED_512(8)
DEF_UNGAPPED_512(9)
DEF_UNGAPPED_512(10)
DEF_UNGAPPED_512(11)
DEF_UNGAPPED_512(12)
DEF_UNGAPPED_512(13)
DEF_UNGAPPED_512(14)
DEF_UNGAPPED_512(15)
DEF_UNGAPPED_512(16)

static int u512_generic(const uint8_t *prof, int W, __m512i vb, const uint8_t *t, int n, uint8_t *a, uint8_t *b) {
    __m512i M = _mm512_setzero_si512();
    uint8_t *cur = a, *prev = b;
    size_t stride = (size_t)W * 64;
    memset(cur, 0, stride);
    memset(prev, 0, stride);
    for (int j = 0; j < n; j++) {
        const uint8_t *p = prof + (size_t)t[j] * stride;
        __m512i S = shl_b1_512(_mm512_loadu_si512(cur + (size_t)(W - 1) * 64));
        uint8_t *tmp = prev; prev = cur; cur = tmp;
        for (int i = 0; i < W; i++) {
            size_t off = (size_t)i * 64;
            S = _mm512_subs_epu8(_mm512_adds_epu8(S, _mm512_loadu_si512(p + off)), vb);
            _mm512_storeu_si512(cur + off, S);
            M = _mm512_max_epu8(M, S);
            S = _mm512_loadu_si512(prev + off);
        }
    }
    return hmax_u8_512(M);
}

int fs_ungapped_score_avx512(const uint8_t *prof_raw, int len, uint8_t bias, const uint8_t *t, int n, uint8_t *work) {
    int W = (len + VL_U8 - 1) / VL_U8;
    if (W < 1) W = 1;
    const uint8_t *prof = align64((uint8_t *)prof_raw);
    __m512i vb = _mm512_set1_epi8((char)bias);
    switch (W) {
    case 1: return u512_w1(prof, vb, t, n);
    case 2: return u512_w2(prof, vb, t, n);
    case 3: return u512_w3(prof, vb, t, n);
    case 4: return u512_w4(prof, vb, t, n);
    case 5: return u512_w5(prof, vb, t, n);
    case 6: return u512_w6(prof, vb, t, n);
    case 7: return u512_w7(prof, vb, t, n);
    case 8: return u512_w8(prof, vb, t, n);
    case 9: return u512_w9(prof, vb, t, n);
    case 10: return u512_w10(prof, vb, t, n);
    case 11: return u512_w11(prof, vb, t, n);
    case 12: return u512_w12(prof, vb, t, n);
    case 13: return u512_w13(prof, vb, t, n);
    case 14: return u512_w14(prof, vb, t, n);
    case 15: return u512_w15(prof, vb, t, n);
    case 16: return u512_w16(prof, vb, t, n);
    default: {
        uint8_t *a = align64(work);
        return u512_generic(prof, W, vb, t, n, a, a + (size_t)W * 64);
    }
    }
}

/* ==================== Dual-Alphabet 3Di+AA Gotoh SW (AVX-512 32 x i16) ==================== */

static inline __m512i shl_i16_512(__m512i x, __m512i idx, __m512i zero) {
    return _mm512_permutex2var_epi16(x, idx, zero);
}

static inline int32_t find_end_q_i16_512(const uint8_t *pv, int32_t seg, int max, int32_t qlen) {
    const __m512i vMax = _mm512_set1_epi16((short)max);
    int32_t end_q = qlen - 1;
    for (int32_t j = 0; j < seg; ++j) {
        uint32_t mask = (uint32_t)_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(pv + (size_t)j * 64), vMax);
        while (mask) {
            int lane = __builtin_ctz(mask);
            int32_t cand = j + lane * seg;
            if (cand < qlen && cand < end_q) end_q = cand;
            mask &= mask - 1;
        }
    }
    return end_q;
}

fs_sw_end fs_sw_word_avx512(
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
    const size_t seg_bytes = (size_t)seg * 64;
    uint8_t *B0 = align64(ws_raw);
    uint8_t *B1 = B0 + seg_bytes;
    uint8_t *B2 = B1 + seg_bytes;
    uint8_t *pvE = B2 + seg_bytes;
    memset(B0, 0, seg_bytes);
    memset(pvE, 0, seg_bytes);
    uint8_t *pvHLoad = B0;
    uint8_t *pvHBest = B0;
    uint8_t *pvHStore = B1;

    static const int16_t IDX1[32]  = {32,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30};
    static const int16_t IDX2[32]  = {32,32,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29};
    static const int16_t IDX4[32]  = {32,32,32,32,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27};
    static const int16_t IDX8[32]  = {32,32,32,32,32,32,32,32,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23};
    static const int16_t IDX16[32] = {32,32,32,32,32,32,32,32,32,32,32,32,32,32,32,32,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};

    const __m512i vIdx1  = _mm512_loadu_si512((const void *)IDX1);
    const __m512i vIdx2  = _mm512_loadu_si512((const void *)IDX2);
    const __m512i vIdx4  = _mm512_loadu_si512((const void *)IDX4);
    const __m512i vIdx8  = _mm512_loadu_si512((const void *)IDX8);
    const __m512i vIdx16 = _mm512_loadu_si512((const void *)IDX16);

    const __m512i vZero = _mm512_setzero_si512();
    const __m512i vGapO = _mm512_set1_epi16((short)gap_open);
    const __m512i vGapE = _mm512_set1_epi16((short)gap_extend);
    int32_t w1 = seg * gap_extend; if (w1 > 32767) w1 = 32767;
    int32_t w2 = w1 * 2; if (w2 > 32767) w2 = 32767;
    int32_t w4 = w2 * 2; if (w4 > 32767) w4 = 32767;
    int32_t w8 = w4 * 2; if (w8 > 32767) w8 = 32767;
    int32_t w16 = w8 * 2; if (w16 > 32767) w16 = 32767;
    const __m512i vWD1  = _mm512_set1_epi16((short)w1);
    const __m512i vWD2  = _mm512_set1_epi16((short)w2);
    const __m512i vWD4  = _mm512_set1_epi16((short)w4);
    const __m512i vWD8  = _mm512_set1_epi16((short)w8);
    const __m512i vWD16 = _mm512_set1_epi16((short)w16);

    __m512i vMaxScore = vZero, vMaxMark = vZero;
    int max = 0;
    int32_t end_ref = -1;
    const int dual = (prof_aa != NULL && db_aa != NULL);

    for (int32_t kk = 0; kk < db_len; kk++) {
        const int32_t i = rev ? db_len - 1 - kk : kk;
        __m512i vF = vZero, vMaxColumn = vZero;
        __m512i vH = shl_i16_512(_mm512_loadu_si512(pvHLoad + (size_t)(seg - 1) * 64), vIdx1, vZero);
        const uint8_t *vPs = (const uint8_t *)(prof_ss + (size_t)db_ss[i] * seg * VL_I16);
        const uint8_t *vPa = dual ? (const uint8_t *)(prof_aa + (size_t)db_aa[i] * seg * VL_I16) : NULL;

        for (int32_t j = 0; j < seg; j++) {
            const size_t off = (size_t)j * 64;
            __m512i sc = _mm512_loadu_si512((const void *)(vPs + off));
            if (dual) sc = _mm512_adds_epi16(sc, _mm512_loadu_si512((const void *)(vPa + off)));
            vH = _mm512_adds_epi16(vH, sc);
            __m512i e = _mm512_loadu_si512(pvE + off);
            vH = _mm512_max_epi16(vH, e);
            vH = _mm512_max_epi16(vH, vF);
            vH = _mm512_max_epi16(vH, vZero);
            vMaxColumn = _mm512_max_epi16(vMaxColumn, vH);
            _mm512_storeu_si512(pvHStore + off, vH);
            vH = _mm512_subs_epu16(vH, vGapO);
            e = _mm512_subs_epu16(e, vGapE);
            e = _mm512_max_epi16(e, vH);
            _mm512_storeu_si512(pvE + off, e);
            vF = _mm512_subs_epu16(vF, vGapE);
            vF = _mm512_max_epi16(vF, vH);
            vH = _mm512_loadu_si512(pvHLoad + off);
        }

        vF = shl_i16_512(vF, vIdx1, vZero);
        if (_mm512_cmpneq_epi16_mask(vF, vZero)) {
            vF = _mm512_max_epi16(vF, _mm512_subs_epu16(shl_i16_512(vF, vIdx1, vZero), vWD1));
            vF = _mm512_max_epi16(vF, _mm512_subs_epu16(shl_i16_512(vF, vIdx2, vZero), vWD2));
            vF = _mm512_max_epi16(vF, _mm512_subs_epu16(shl_i16_512(vF, vIdx4, vZero), vWD4));
            vF = _mm512_max_epi16(vF, _mm512_subs_epu16(shl_i16_512(vF, vIdx8, vZero), vWD8));
            vF = _mm512_max_epi16(vF, _mm512_subs_epu16(shl_i16_512(vF, vIdx16, vZero), vWD16));
            for (int32_t j = 0; j < seg; ++j) {
                const size_t off = (size_t)j * 64;
                vH = _mm512_loadu_si512(pvHStore + off);
                vH = _mm512_max_epi16(vH, vF);
                _mm512_storeu_si512(pvHStore + off, vH);
                vMaxColumn = _mm512_max_epi16(vMaxColumn, vH);
                vH = _mm512_subs_epu16(vH, vGapO);
                vF = _mm512_subs_epu16(vF, vGapE);
                if (!_mm512_cmpgt_epi16_mask(vF, vH)) break;
            }
        }

        vMaxScore = _mm512_max_epi16(vMaxScore, vMaxColumn);
        if (_mm512_cmpneq_epi16_mask(vMaxMark, vMaxScore)) {
            vMaxMark = vMaxScore;
            int temp = hmax_i16_512(vMaxScore);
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

    int32_t end_q = (max <= 0) ? (qlen - 1) : find_end_q_i16_512(pvHBest, seg, max, qlen);
    fs_sw_end r = {max, end_ref, end_q};
    return r;
}

/* ==================== Exact Banded Affine Traceback Row (AVX-512 16 x i32) ====================
 * Adapted from foldseek-golf (GPL-3.0-only, 23a15c17) prefix-max horizontal F recurrence. */
void fs_tb_row_avx512(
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

    if (go >= ge && j + 16 <= j_hi + 1) {
        const __m512i v_go   = _mm512_set1_epi32(go);
        const __m512i v_ge   = _mm512_set1_epi32(ge);
        const __m512i v_kge  = _mm512_setr_epi32(
            0, ge, 2*ge, 3*ge, 4*ge, 5*ge, 6*ge, 7*ge,
            8*ge, 9*ge, 10*ge, 11*ge, 12*ge, 13*ge, 14*ge, 15*ge);
        const __m512i v_min  = _mm512_set1_epi32(-2147483647 - 1);
        const __m512i v_zero = _mm512_setzero_si512();
        const __m512i v_1    = _mm512_set1_epi32(1);
        const __m512i v_2    = _mm512_set1_epi32(2);
        const __m512i v_4    = _mm512_set1_epi32(4);
        const __m512i v_8    = _mm512_set1_epi32(8);

        for (; j + 16 <= j_hi + 1; j += 16, u += 16) {
            int32_t sb[16];
            if (dual) {
                for (int k = 0; k < 16; ++k) sb[k] = rss_cb[tss[j + k]] + (int32_t)raa[taa[j + k]];
            } else {
                for (int k = 0; k < 16; ++k) sb[k] = rss_cb[tss[j + k]];
            }
            __m512i v_sub   = _mm512_loadu_si512((const void *)sb);
            __m512i v_hp0   = _mm512_loadu_si512((const void *)(hp + u));
            __m512i v_hp1   = _mm512_loadu_si512((const void *)(hp + u + 1));
            __m512i v_ec1   = _mm512_loadu_si512((const void *)(ec + u + 1));
            __m512i v_diag  = _mm512_add_epi32(v_hp0, v_sub);
            __m512i v_opene = _mm512_sub_epi32(v_hp1, v_go);
            __m512i v_exte  = _mm512_sub_epi32(v_ec1, v_ge);
            __m512i v_e     = _mm512_max_epi32(v_opene, v_exte);
            __mmask16 m_eext = _mm512_cmpge_epi32_mask(v_exte, v_opene);
            _mm512_storeu_si512((void *)(ec + u), v_e);

            __m512i v_m0 = _mm512_max_epi32(v_diag, v_e);

            int32_t open_f0 = h_left - go;
            int32_t ext_f0  = f_val - ge;
            int32_t f0      = (ext_f0 >= open_f0) ? ext_f0 : open_f0;
            __mmask16 m_f0  = (ext_f0 >= open_f0) ? 1u : 0u;

            __m512i v_m0s  = _mm512_alignr_epi32(v_m0, v_zero, 15);
            __m512i v_cand = _mm512_add_epi32(_mm512_sub_epi32(v_m0s, v_go), v_kge);
            v_cand = _mm512_mask_blend_epi32(0x0001u, v_cand, _mm512_set1_epi32(f0));

            __m512i p = _mm512_max_epi32(v_cand, _mm512_alignr_epi32(v_cand, v_min, 15));
            p = _mm512_max_epi32(p, _mm512_alignr_epi32(p, v_min, 14));
            p = _mm512_max_epi32(p, _mm512_alignr_epi32(p, v_min, 12));
            p = _mm512_max_epi32(p, _mm512_alignr_epi32(p, v_min, 8));

            __m512i v_f     = _mm512_sub_epi32(p, v_kge);
            __m512i v_prior = _mm512_alignr_epi32(p, v_min, 15);
            __mmask16 m_fext = (_mm512_cmpge_epi32_mask(v_prior, v_cand) & 0xFFFEu) | m_f0;

            __m512i v_h = _mm512_max_epi32(v_m0, v_f);
            _mm512_storeu_si512((void *)(hc + u), v_h);

            __m512i v_ef   = _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(v_f, v_e), v_1, v_2);
            __m512i v_code = _mm512_maskz_mov_epi32(_mm512_cmpgt_epi32_mask(v_h, v_diag), v_ef);
            v_code = _mm512_or_si512(v_code, _mm512_maskz_mov_epi32(m_eext, v_4));
            v_code = _mm512_or_si512(v_code, _mm512_maskz_mov_epi32(m_fext, v_8));
            _mm_storeu_si128((__m128i *)(dp_row + u), _mm512_cvtepi32_epi8(v_code));

            h_left = hc[u + 15];
            int32_t f_tail[16];
            _mm512_storeu_si512((void *)f_tail, v_f);
            f_val = f_tail[15];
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
