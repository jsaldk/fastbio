/* Exact AVX-512 BW/VL row-SIMD banded Gotoh Smith-Waterman (32 x i16 lanes, packed 1-byte direction table).
 * Bit-for-bit identical tie-breaking and traceback to `banded_sw_ws` in src/align/sw.rs. */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define ALPH 21
#define NEG_INF ((int16_t)-16384)

static inline __m512i shiftl_i16_ninf_zmm(__m512i v, __m512i vNinf, int d) {
    /* Shift 32 x i16 lanes left by d, filling low d lanes with NEG_INF. */
    static const int16_t idx1[32] = {32,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30};
    static const int16_t idx2[32] = {32,32,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29};
    static const int16_t idx4[32] = {32,32,32,32,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27};
    static const int16_t idx8[32] = {32,32,32,32,32,32,32,32,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23};
    static const int16_t idx16[32] = {32,32,32,32,32,32,32,32,32,32,32,32,32,32,32,32,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    const int16_t *p = (d == 1) ? idx1 : (d == 2) ? idx2 : (d == 4) ? idx4 : (d == 8) ? idx8 : idx16;
    return _mm512_permutex2var_epi16(v, _mm512_loadu_si512(p), vNinf);
}

static inline int16_t hmax_i16_zmm(__m512i v) {
    __m256i m2 = _mm256_max_epi16(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i m = _mm_max_epi16(_mm256_castsi256_si128(m2), _mm256_extracti128_si256(m2, 1));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    return (int16_t)_mm_extract_epi16(m, 0);
}

int32_t mmsf_banded_fill_avx512(
    const uint8_t *db,
    int32_t db_len,
    const uint8_t *q,
    const int8_t *cb,
    int32_t q_len,
    const int8_t *mat,
    int32_t go,
    int32_t ge,
    int32_t w,
    int16_t *h_b,
    int16_t *e_b,
    int16_t *h_c,
    uint8_t *dir
) {
    const int32_t width = w * 2 + 3;
    const int64_t width_d = (int64_t)(w * 2 + 1);
    memset(h_b, 0, (size_t)(width + 32) * sizeof(int16_t));
    memset(e_b, 0, (size_t)(width + 32) * sizeof(int16_t));
    memset(h_c, 0, (size_t)(width + 32) * sizeof(int16_t));

    const __m512i vZero = _mm512_setzero_si512();
    const __m512i vGo = _mm512_set1_epi16((int16_t)go);
    const __m512i vGe = _mm512_set1_epi16((int16_t)ge);
    const __m512i vGe2 = _mm512_set1_epi16((int16_t)(ge * 2));
    const __m512i vGe4 = _mm512_set1_epi16((int16_t)(ge * 4));
    const __m512i vGe8 = _mm512_set1_epi16((int16_t)(ge * 8));
    const __m512i vGe16 = _mm512_set1_epi16((int16_t)(ge * 16));
    const __m512i vNinf = _mm512_set1_epi16(NEG_INF);
    const __m512i vOne = _mm512_set1_epi16(1);
    const __m512i vTwo = _mm512_set1_epi16(2);
    const __m512i vThree = _mm512_set1_epi16(3);
    const __m512i vFour = _mm512_set1_epi16(4);
    const __m512i vFive = _mm512_set1_epi16(5);
    const __m512i vBit3 = _mm512_set1_epi16(8);
    const __m512i vBit4 = _mm512_set1_epi16(16);
    static const int16_t idx_shl1_arr[32] = {32,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30};
    const __m512i idx_shl1 = _mm512_loadu_si512(idx_shl1_arr);
    const __m256i vFifteen = _mm256_set1_epi8(15);
    const __m256i vSixteen = _mm256_set1_epi8(16);

    int32_t max_score = 0;

    for (int32_t i = 0; i < q_len; i++) {
        const int32_t x_cur = (i > w) ? (i - w) : 0;
        const int32_t beg = x_cur;
        int32_t end = i + w;
        if (end >= db_len) end = db_len - 1;
        const int32_t len_row = end - beg + 1;
        const int32_t edge = (end + 1 < width - 1) ? (end + 1) : (width - 1);

        h_b[0] = 0;
        e_b[0] = 0;
        h_b[edge] = 0;
        e_b[edge] = 0;
        h_c[0] = 0;

        const int8_t *mrow = mat + (size_t)q[i] * ALPH;
        const int16_t cbi = (int16_t)cb[i];
        uint8_t *drow = dir + width_d * (int64_t)i;
        const uint8_t *db_row = db + beg;
        const int32_t shift = (i <= w) ? 0 : 1;

        int16_t f_prev = 0;
        int16_t h_prev = 0;
        int32_t k = 0;

        if (len_row >= 32) {
            __m128i lo128 = _mm_loadu_si128((const __m128i *)mrow);
            uint8_t hi_pad[16] = {0};
            memcpy(hi_pad, mrow + 16, 5);
            __m128i hi128 = _mm_loadu_si128((const __m128i *)hi_pad);
            __m256i lut_lo = _mm256_broadcastsi128_si256(lo128);
            __m256i lut_hi = _mm256_broadcastsi128_si256(hi128);
            __m512i vCbi = _mm512_set1_epi16(cbi);
            __m512i vRowMax = vZero;

            const int32_t vec_end = len_row & ~31;
            for (; k < vec_end; k += 32) {
                __m256i vdb = _mm256_loadu_si256((const __m256i *)(db_row + k));
                __m256i s0 = _mm256_shuffle_epi8(lut_lo, vdb);
                __m256i s1 = _mm256_shuffle_epi8(lut_hi, _mm256_sub_epi8(vdb, vSixteen));
                __mmask32 hi_m = _mm256_cmpgt_epi8_mask(vdb, vFifteen);
                __m256i sub8 = _mm256_mask_mov_epi8(s0, hi_m, s1);
                __m512i vSub = _mm512_add_epi16(_mm512_cvtepi8_epi16(sub8), vCbi);

                __m512i vE;
                __mmask32 mDirE;
                if (i == 0) {
                    vE = _mm512_sub_epi16(vZero, vGe);
                    mDirE = 0;
                } else {
                    __m512i vT1e = _mm512_sub_epi16(_mm512_loadu_si512(h_b + k + 1 + shift), vGo);
                    __m512i vT2e = _mm512_sub_epi16(_mm512_loadu_si512(e_b + k + 1 + shift), vGe);
                    mDirE = _mm512_cmpgt_epi16_mask(vT1e, vT2e);
                    vE = _mm512_max_epi16(vT1e, vT2e);
                }
                _mm512_storeu_si512(e_b + k + 1, vE);

                __m512i vM = _mm512_add_epi16(_mm512_loadu_si512(h_b + k + shift), vSub);
                __m512i vE1 = _mm512_max_epi16(vE, vZero);
                __m512i vH0 = _mm512_max_epi16(vM, vE1);

                __m512i vH0_go = _mm512_sub_epi16(vH0, vGo);
                int16_t t1_0 = (int16_t)(h_prev - (int16_t)go);
                int16_t t2_0 = (int16_t)(f_prev - (int16_t)ge);
                int16_t f0_seed = (t1_0 > t2_0) ? t1_0 : t2_0;

                __m512i vT1f = _mm512_permutex2var_epi16(vH0_go, idx_shl1, _mm512_set1_epi16(t1_0));
                __m512i vF = _mm512_permutex2var_epi16(vH0_go, idx_shl1, _mm512_set1_epi16(f0_seed));
                vF = _mm512_max_epi16(vF, _mm512_subs_epi16(shiftl_i16_ninf_zmm(vF, vNinf, 1), vGe));
                vF = _mm512_max_epi16(vF, _mm512_subs_epi16(shiftl_i16_ninf_zmm(vF, vNinf, 2), vGe2));
                vF = _mm512_max_epi16(vF, _mm512_subs_epi16(shiftl_i16_ninf_zmm(vF, vNinf, 4), vGe4));
                vF = _mm512_max_epi16(vF, _mm512_subs_epi16(shiftl_i16_ninf_zmm(vF, vNinf, 8), vGe8));
                vF = _mm512_max_epi16(vF, _mm512_subs_epi16(shiftl_i16_ninf_zmm(vF, vNinf, 16), vGe16));

                __m512i vT2f = _mm512_permutex2var_epi16(_mm512_subs_epi16(vF, vGe), idx_shl1, _mm512_set1_epi16(t2_0));
                __mmask32 mDirF = _mm512_cmpgt_epi16_mask(vT1f, vT2f);

                __m512i vF1 = _mm512_max_epi16(vF, vZero);
                __m512i vT1h = _mm512_max_epi16(vE1, vF1);
                __m512i vH = _mm512_max_epi16(vT1h, vM);
                _mm512_storeu_si512(h_c + k + 1, vH);
                vRowMax = _mm512_max_epi16(vRowMax, vH);

                __m512i vDirE = _mm512_mask_mov_epi16(vTwo, mDirE, vThree);
                __m512i vDirF = _mm512_mask_mov_epi16(vFour, mDirF, vFive);
                __mmask32 mEgtF = _mm512_cmpgt_epi16_mask(vE1, vF1);
                __m512i vGapDir = _mm512_mask_mov_epi16(vDirF, mEgtF, vDirE);
                __mmask32 mGapWins = _mm512_cmpgt_epi16_mask(vT1h, vM);
                __m512i vDirH = _mm512_mask_mov_epi16(vOne, mGapWins, vGapDir);
                __m512i vPack16 = _mm512_or_si512(
                    vDirH,
                    _mm512_or_si512(_mm512_maskz_mov_epi16(mDirE, vBit3), _mm512_maskz_mov_epi16(mDirF, vBit4))
                );
                _mm256_storeu_si256((__m256i *)(drow + k), _mm512_cvtepi16_epi8(vPack16));

                h_prev = h_c[k + 32];
                __m128i f_top = _mm512_extracti32x4_epi32(vF, 3);
                f_prev = (int16_t)_mm_extract_epi16(f_top, 7);
            }
            int32_t rm = (int32_t)hmax_i16_zmm(vRowMax);
            if (rm > max_score) max_score = rm;
        }

        for (; k < len_row; k++) {
            int16_t e_val;
            uint8_t de_bit;
            if (i == 0) {
                e_val = (int16_t)(-ge);
                de_bit = 0;
            } else {
                int16_t t1 = (int16_t)(h_b[k + 1 + shift] - go);
                int16_t t2 = (int16_t)(e_b[k + 1 + shift] - ge);
                de_bit = (uint8_t)(t1 > t2);
                e_val = de_bit ? t1 : t2;
            }
            e_b[k + 1] = e_val;

            int16_t t1f = (int16_t)(h_prev - go);
            int16_t t2f = (int16_t)(f_prev - ge);
            uint8_t df_bit = (uint8_t)(t1f > t2f);
            f_prev = df_bit ? t1f : t2f;

            int16_t e1 = e_val > 0 ? e_val : 0;
            int16_t f1 = f_prev > 0 ? f_prev : 0;
            int16_t t1h = e1 > f1 ? e1 : f1;
            int16_t t2h = (int16_t)(h_b[k + shift] + (int16_t)mrow[db_row[k]] + cbi);
            int16_t hv = t1h > t2h ? t1h : t2h;
            h_c[k + 1] = hv;
            h_prev = hv;
            if ((int32_t)hv > max_score) max_score = (int32_t)hv;

            uint8_t dh = (t1h <= t2h) ? 1u : (e1 > f1 ? (uint8_t)(2u + de_bit) : (uint8_t)(4u + df_bit));
            drow[k] = (uint8_t)(dh | (de_bit << 3) | (df_bit << 4));
        }

        int16_t *tmp = h_b;
        h_b = h_c;
        h_c = tmp;
    }

    return max_score;
}
