/* Exact AVX2 row-SIMD banded Gotoh Smith-Waterman (16 x i16 lanes, packed 1-byte direction table).
 * Bit-for-bit identical tie-breaking and traceback to `banded_sw_ws` in src/align/sw.rs.
 * Packed direction byte per cell:
 *   bits 0..2: dir_h (1=diag, 2=I_ext, 3=I_open, 4=D_ext, 5=D_open)
 *   bit 3:     dir_e == 3 (else 2)
 *   bit 4:     dir_f == 5 (else 4)
 */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define ALPH 21
#define NEG_INF ((int16_t)-16384)

static inline __m256i shiftl1_i16_with_lane0(__m256i v, int16_t lane0) {
    __m128i lo_ins = _mm_insert_epi16(_mm_setzero_si128(), lane0, 7);
    __m256i prev = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_ins), _mm256_castsi256_si128(v), 1);
    return _mm256_alignr_epi8(v, prev, 14);
}

static inline __m256i shiftl_i16_ninf_1(__m256i v, __m256i vNinf) {
    __m256i prev = _mm256_permute2x128_si256(v, vNinf, 0x02);
    return _mm256_alignr_epi8(v, prev, 14);
}
static inline __m256i shiftl_i16_ninf_2(__m256i v, __m256i vNinf) {
    __m256i prev = _mm256_permute2x128_si256(v, vNinf, 0x02);
    return _mm256_alignr_epi8(v, prev, 12);
}
static inline __m256i shiftl_i16_ninf_4(__m256i v, __m256i vNinf) {
    __m256i prev = _mm256_permute2x128_si256(v, vNinf, 0x02);
    return _mm256_alignr_epi8(v, prev, 8);
}
static inline __m256i shiftl_i16_ninf_8(__m256i v, __m256i vNinf) {
    return _mm256_permute2x128_si256(v, vNinf, 0x02);
}

static inline int16_t hmax_i16(__m256i v) {
    __m128i m = _mm_max_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    return (int16_t)_mm_extract_epi16(m, 0);
}

/* Fill packed direction table `dir` (size `width_d * qlen`, where `width_d = 2*w + 1`)
 * and return the maximum DP score reached in the band.
 * `h_b`, `e_b`, `h_c` must each hold at least `width + 32` int16_t elements (width = 2*w + 3).
 * Caller guarantees `target_score < 30000` so i16 cannot overflow. */
int32_t mmsf_banded_fill_avx2(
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
    memset(h_b, 0, (size_t)(width + 16) * sizeof(int16_t));
    memset(e_b, 0, (size_t)(width + 16) * sizeof(int16_t));
    memset(h_c, 0, (size_t)(width + 16) * sizeof(int16_t));

    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vGo = _mm256_set1_epi16((int16_t)go);
    const __m256i vGe = _mm256_set1_epi16((int16_t)ge);
    const __m256i vGe2 = _mm256_set1_epi16((int16_t)(ge * 2));
    const __m256i vGe4 = _mm256_set1_epi16((int16_t)(ge * 4));
    const __m256i vGe8 = _mm256_set1_epi16((int16_t)(ge * 8));
    const __m256i vNinf = _mm256_set1_epi16(NEG_INF);
    const __m256i vOne = _mm256_set1_epi16(1);
    const __m256i vTwo = _mm256_set1_epi16(2);
    const __m256i vFour = _mm256_set1_epi16(4);
    const __m256i vBit3 = _mm256_set1_epi16(8);
    const __m256i vBit4 = _mm256_set1_epi16(16);
    const __m128i vFifteen = _mm_set1_epi8(15);
    const __m128i vSixteen = _mm_set1_epi8(16);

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

        if (len_row >= 16) {
            /* Load 21-byte substitution row into two 128-bit pshufb tables (0..15 and 16..20). */
            __m128i lut_lo = _mm_loadu_si128((const __m128i *)mrow);
            uint8_t hi_pad[16] = {0};
            memcpy(hi_pad, mrow + 16, 5);
            __m128i lut_hi = _mm_loadu_si128((const __m128i *)hi_pad);
            __m256i vCbi = _mm256_set1_epi16(cbi);
            __m256i vRowMax = vZero;

            const int32_t vec_end = len_row & ~15;
            for (; k < vec_end; k += 16) {
                /* 16 BLOSUM62 lookups via dual pshufb */
                __m128i vdb = _mm_loadu_si128((const __m128i *)(db_row + k));
                __m128i s0 = _mm_shuffle_epi8(lut_lo, vdb);
                __m128i s1 = _mm_shuffle_epi8(lut_hi, _mm_sub_epi8(vdb, vSixteen));
                __m128i hi_m = _mm_cmpgt_epi8(vdb, vFifteen);
                __m128i sub8 = _mm_blendv_epi8(s0, s1, hi_m);
                __m256i vSub = _mm256_add_epi16(_mm256_cvtepi8_epi16(sub8), vCbi);

                /* E recurrence */
                __m256i vE, vDirE_gt;
                if (i == 0) {
                    /* t1 = -go, t2 = -ge; go >= ge => t1 > t2 is false */
                    vE = _mm256_sub_epi16(vZero, vGe);
                    vDirE_gt = vZero;
                } else {
                    __m256i vT1e = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(h_b + k + 1 + shift)), vGo);
                    __m256i vT2e = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(e_b + k + 1 + shift)), vGe);
                    vDirE_gt = _mm256_cmpgt_epi16(vT1e, vT2e);
                    vE = _mm256_max_epi16(vT1e, vT2e);
                }
                _mm256_storeu_si256((__m256i *)(e_b + k + 1), vE);

                /* Diagonal M and H0 = max(M, max(E, 0)) */
                __m256i vM = _mm256_add_epi16(_mm256_loadu_si256((const __m256i *)(h_b + k + shift)), vSub);
                __m256i vE1 = _mm256_max_epi16(vE, vZero);
                __m256i vH0 = _mm256_max_epi16(vM, vE1);

                /* Horizontal F recurrence via exact 4-step signed prefix-max */
                __m256i vH0_go = _mm256_sub_epi16(vH0, vGo);
                int16_t t1_0 = (int16_t)(h_prev - (int16_t)go);
                int16_t t2_0 = (int16_t)(f_prev - (int16_t)ge);
                int16_t f0_seed = (t1_0 > t2_0) ? t1_0 : t2_0;

                __m256i vT1f = shiftl1_i16_with_lane0(vH0_go, t1_0);
                __m256i vF = shiftl1_i16_with_lane0(vH0_go, f0_seed);
                vF = _mm256_max_epi16(vF, _mm256_subs_epi16(shiftl_i16_ninf_1(vF, vNinf), vGe));
                vF = _mm256_max_epi16(vF, _mm256_subs_epi16(shiftl_i16_ninf_2(vF, vNinf), vGe2));
                vF = _mm256_max_epi16(vF, _mm256_subs_epi16(shiftl_i16_ninf_4(vF, vNinf), vGe4));
                vF = _mm256_max_epi16(vF, _mm256_subs_epi16(shiftl_i16_ninf_8(vF, vNinf), vGe8));

                __m256i vT2f = shiftl1_i16_with_lane0(_mm256_subs_epi16(vF, vGe), t2_0);
                __m256i vDirF_gt = _mm256_cmpgt_epi16(vT1f, vT2f);

                __m256i vF1 = _mm256_max_epi16(vF, vZero);
                __m256i vT1h = _mm256_max_epi16(vE1, vF1);
                __m256i vH = _mm256_max_epi16(vT1h, vM);
                _mm256_storeu_si256((__m256i *)(h_c + k + 1), vH);
                vRowMax = _mm256_max_epi16(vRowMax, vH);

                /* Pack directions into 1 byte per cell:
                 * dir_e = 2 + (vDirE_gt & 1), dir_f = 4 + (vDirF_gt & 1)
                 * dir_h = (vT1h > vM) ? ((vE1 > vF1) ? dir_e : dir_f) : 1
                 * packed = dir_h | (vDirE_gt & 8) | (vDirF_gt & 16)
                 */
                __m256i vDirE = _mm256_add_epi16(vTwo, _mm256_and_si256(vDirE_gt, vOne));
                __m256i vDirF = _mm256_add_epi16(vFour, _mm256_and_si256(vDirF_gt, vOne));
                __m256i vEgtF = _mm256_cmpgt_epi16(vE1, vF1);
                __m256i vGapDir = _mm256_blendv_epi8(vDirF, vDirE, vEgtF);
                __m256i vGapWins = _mm256_cmpgt_epi16(vT1h, vM);
                __m256i vDirH = _mm256_blendv_epi8(vOne, vGapDir, vGapWins);
                __m256i vPack16 = _mm256_or_si256(
                    vDirH,
                    _mm256_or_si256(_mm256_and_si256(vDirE_gt, vBit3), _mm256_and_si256(vDirF_gt, vBit4))
                );
                __m128i p_lo = _mm256_castsi256_si128(vPack16);
                __m128i p_hi = _mm256_extracti128_si256(vPack16, 1);
                _mm_storeu_si128((__m128i *)(drow + k), _mm_packus_epi16(p_lo, p_hi));

                h_prev = (int16_t)_mm_extract_epi16(_mm256_extracti128_si256(vH, 1), 7);
                f_prev = (int16_t)_mm_extract_epi16(_mm256_extracti128_si256(vF, 1), 7);
            }
            int32_t rm = (int32_t)hmax_i16(vRowMax);
            if (rm > max_score) max_score = rm;
        }

        /* Exact scalar tail (and fast path for small bands len_row < 16) */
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

        /* Swap h_b and h_c pointers (zero memcpy per row!) */
        int16_t *tmp = h_b;
        h_b = h_c;
        h_c = tmp;
    }

    return max_score;
}
