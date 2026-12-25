#include "simd_kernels.h"
#include <immintrin.h>
#include <string.h>

#define AA_X_CODE 20

void tblastn_avx2_translate_frame(
    const uint8_t *nt,
    uint32_t       nt_len,
    int8_t         frame,
    const uint8_t *gcode_64,
    uint8_t       *out_aa
) {
    uint32_t phase = (uint32_t)(frame > 0 ? frame - 1 : (-frame) - 1);
    if (nt_len < phase + 3) return;
    uint32_t n_codons = (nt_len - phase) / 3;
    uint32_t i = 0;

    if (frame > 0) {
        const uint8_t *p = nt + phase;
        const __m128i v_three = _mm_set1_epi8(3);
        for (; i + 8 <= n_codons; i += 8, p += 24) {
            __m128i b_lo = _mm_loadu_si128((const __m128i *)p);
            __m128i b_hi = _mm_loadl_epi64((const __m128i *)(p + 16));
            __m128i bad_lo = _mm_cmpgt_epi8(b_lo, v_three);
            __m128i bad_hi = _mm_cmpgt_epi8(b_hi, v_three);
            if (_mm_movemask_epi8(bad_lo) == 0 && (_mm_movemask_epi8(bad_hi) & 0xFF) == 0) {
                out_aa[i + 0] = gcode_64[(p[0]  << 4) | (p[1]  << 2) | p[2]];
                out_aa[i + 1] = gcode_64[(p[3]  << 4) | (p[4]  << 2) | p[5]];
                out_aa[i + 2] = gcode_64[(p[6]  << 4) | (p[7]  << 2) | p[8]];
                out_aa[i + 3] = gcode_64[(p[9]  << 4) | (p[10] << 2) | p[11]];
                out_aa[i + 4] = gcode_64[(p[12] << 4) | (p[13] << 2) | p[14]];
                out_aa[i + 5] = gcode_64[(p[15] << 4) | (p[16] << 2) | p[17]];
                out_aa[i + 6] = gcode_64[(p[18] << 4) | (p[19] << 2) | p[20]];
                out_aa[i + 7] = gcode_64[(p[21] << 4) | (p[22] << 2) | p[23]];
            } else {
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint8_t *q = p + 3 * k;
                    uint8_t b0 = q[0], b1 = q[1], b2 = q[2];
                    out_aa[i + k] = ((b0 | b1 | b2) < 4)
                        ? gcode_64[(b0 << 4) | (b1 << 2) | b2]
                        : AA_X_CODE;
                }
            }
        }
        for (; i < n_codons; ++i, p += 3) {
            uint8_t b0 = p[0], b1 = p[1], b2 = p[2];
            out_aa[i] = ((b0 | b1 | b2) < 4)
                ? gcode_64[(b0 << 4) | (b1 << 2) | b2]
                : AA_X_CODE;
        }
    } else {
        const uint8_t *p = nt + (nt_len - 1 - phase);
        const __m128i v_three = _mm_set1_epi8(3);
        for (; i + 8 <= n_codons; i += 8, p -= 24) {
            const uint8_t *base = p - 23;
            __m128i b_lo = _mm_loadu_si128((const __m128i *)base);
            __m128i b_hi = _mm_loadl_epi64((const __m128i *)(base + 16));
            __m128i bad_lo = _mm_cmpgt_epi8(b_lo, v_three);
            __m128i bad_hi = _mm_cmpgt_epi8(b_hi, v_three);
            if (_mm_movemask_epi8(bad_lo) == 0 && (_mm_movemask_epi8(bad_hi) & 0xFF) == 0) {
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint8_t *q = p - 3 * k;
                    uint32_t idx = ((uint32_t)(3 - q[0]) << 4) |
                                   ((uint32_t)(3 - q[-1]) << 2) |
                                   (uint32_t)(3 - q[-2]);
                    out_aa[i + k] = gcode_64[idx];
                }
            } else {
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint8_t *q = p - 3 * k;
                    uint8_t b0 = q[0], b1 = q[-1], b2 = q[-2];
                    if ((b0 | b1 | b2) < 4) {
                        uint32_t idx = ((uint32_t)(3 - b0) << 4) |
                                       ((uint32_t)(3 - b1) << 2) |
                                       (uint32_t)(3 - b2);
                        out_aa[i + k] = gcode_64[idx];
                    } else {
                        out_aa[i + k] = AA_X_CODE;
                    }
                }
            }
        }
        for (; i < n_codons; ++i, p -= 3) {
            uint8_t b0 = p[0], b1 = p[-1], b2 = p[-2];
            if ((b0 | b1 | b2) < 4) {
                uint32_t idx = ((uint32_t)(3 - b0) << 4) |
                               ((uint32_t)(3 - b1) << 2) |
                               (uint32_t)(3 - b2);
                out_aa[i] = gcode_64[idx];
            } else {
                out_aa[i] = AA_X_CODE;
            }
        }
    }
}

void tblastn_avx2_convert_a10(const uint8_t *src_aa, uint32_t len, uint8_t *dst_a10) {
    /* Two 16-byte shuffle tables covering indices 0..15 and 16..31 */
    const __m256i lut_lo = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 7, 7, 2, 1, 7, 2, 4, 5, 6, 6, 7, 6, 3, 8, 9));
    const __m256i lut_hi = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        9, 3, 3, 6, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10));
    const __m256i v_15 = _mm256_set1_epi8(15);
    const __m256i v_16 = _mm256_set1_epi8(16);

    uint32_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(src_aa + i));
        __m256i is_hi = _mm256_cmpgt_epi8(x, v_15);
        __m256i r_lo = _mm256_shuffle_epi8(lut_lo, x);
        __m256i r_hi = _mm256_shuffle_epi8(lut_hi, _mm256_sub_epi8(x, v_16));
        __m256i res = _mm256_blendv_epi8(r_lo, r_hi, is_hi);
        _mm256_storeu_si256((__m256i *)(dst_a10 + i), res);
    }
    if (i < len) {
        tblastn_scalar_convert_a10(src_aa + i, len - i, dst_a10 + i);
    }
}

static inline void avx2_pack_matrix_32(const int8_t * restrict matrix_26x26, int8_t m32[TBLASTN_ALPHA_SIZE * 32]) {
    for (int r = 0; r < TBLASTN_ALPHA_SIZE; ++r) {
        memcpy(m32 + (r << 5), matrix_26x26 + r * TBLASTN_ALPHA_SIZE, TBLASTN_ALPHA_SIZE);
    }
}

static inline void avx2_ungapped_extend_spaced(
    const uint8_t * restrict q_concat,
    uint32_t                 q_pos,
    const uint8_t * restrict s_concat,
    uint32_t                 s_pos,
    const int8_t  * restrict m32,
    int32_t                  x_drop,
    int32_t       * restrict out_score,
    uint32_t      * restrict out_q_start,
    uint32_t      * restrict out_q_end,
    uint32_t      * restrict out_s_start,
    uint32_t      * restrict out_s_end
) {
    int32_t score = (int32_t)m32[((int)q_concat[q_pos] << 5) + (int)s_concat[s_pos]];
    int32_t best = score;
    int32_t best_left = 0;

    {
        int32_t cur = score;
        int32_t k = 1;
        for (;;) {
            uint8_t qa = q_concat[(int32_t)q_pos - k];
            uint8_t sa = s_concat[(int32_t)s_pos - k];
            if (qa == TBLASTN_SENTINEL || sa == TBLASTN_SENTINEL) break;
            cur += (int32_t)m32[((int)qa << 5) + (int)sa];
            if (cur > best) {
                best = cur;
                best_left = k;
            } else if (best - cur > x_drop) {
                break;
            }
            ++k;
        }
    }

    int32_t best_right = 1;
    {
        int32_t cur = best;
        int32_t r = 1;
        for (;;) {
            uint8_t qa = q_concat[q_pos + (uint32_t)r];
            uint8_t sa = s_concat[s_pos + (uint32_t)r];
            if (qa == TBLASTN_SENTINEL || sa == TBLASTN_SENTINEL) break;
            cur += (int32_t)m32[((int)qa << 5) + (int)sa];
            if (cur > best) {
                best = cur;
                best_right = r + 1;
            } else if (best - cur > x_drop) {
                break;
            }
            ++r;
        }
    }

    *out_score   = best;
    *out_q_start = q_pos - (uint32_t)best_left;
    *out_q_end   = q_pos + (uint32_t)best_right;
    *out_s_start = s_pos - (uint32_t)best_left;
    *out_s_end   = s_pos + (uint32_t)best_right;
}

uint32_t tblastn_avx2_scan_spaced_seed(
    const uint8_t  * restrict subj_concat,
    const uint8_t  * restrict subj_a10,
    uint32_t                  pos_begin,
    uint32_t                  pos_end,
    const uint8_t             mask[6],
    const uint8_t  * restrict q_concat,
    const uint32_t * restrict q_pos_to_unit,
    const int32_t  * restrict q_unit_cutoffs,
    const uint32_t * restrict seed_bitset,
    const uint32_t * restrict seed_offsets,
    const uint32_t * restrict seed_entries,
    const int8_t   * restrict matrix_26x26,
    int32_t                   seed_score_min,
    int32_t                   x_drop_ungap,
    SimdRawHit     * restrict out_hits,
    uint32_t                  max_hits
) {
    uint32_t m0 = mask[0], m1 = mask[1], m2 = mask[2];
    uint32_t m3 = mask[3], m4 = mask[4], m5 = mask[5];
    uint32_t hit_count = 0;

    int8_t m32[TBLASTN_ALPHA_SIZE * 32];
    avx2_pack_matrix_32(matrix_26x26, m32);

    const __m256i v_9     = _mm256_set1_epi32(9);
    const __m256i v_10    = _mm256_set1_epi32(10);
    const __m256i v_100   = _mm256_set1_epi32(100);
    const __m256i v_10000 = _mm256_set1_epi32(10000);
    const __m256i v_31    = _mm256_set1_epi32(31);
    const __m256i v_one   = _mm256_set1_epi32(1);
    const __m256i v_zero  = _mm256_setzero_si256();
    int32_t kbuf[8];

    uint32_t s_pos = pos_begin;
    for (; s_pos + 8 <= pos_end; s_pos += 8) {
        __m256i a0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(subj_a10 + s_pos + m0)));
        __m256i a1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(subj_a10 + s_pos + m1)));
        __m256i a2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(subj_a10 + s_pos + m2)));
        __m256i a3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(subj_a10 + s_pos + m3)));
        __m256i a4 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(subj_a10 + s_pos + m4)));
        __m256i a5 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(subj_a10 + s_pos + m5)));

        __m256i bad = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpgt_epi32(a0, v_9), _mm256_cmpgt_epi32(a1, v_9)),
            _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpgt_epi32(a2, v_9), _mm256_cmpgt_epi32(a3, v_9)),
                _mm256_or_si256(_mm256_cmpgt_epi32(a4, v_9), _mm256_cmpgt_epi32(a5, v_9))));

        __m256i valid = _mm256_andnot_si256(bad, _mm256_set1_epi32(-1));
        if (_mm256_testz_si256(valid, valid)) continue;

        /* Balanced tree multiply to cut serial latency vs 5x chained mullo by 10 */
        __m256i p01 = _mm256_add_epi32(_mm256_mullo_epi32(a0, v_10), a1);
        __m256i p23 = _mm256_add_epi32(_mm256_mullo_epi32(a2, v_10), a3);
        __m256i p45 = _mm256_add_epi32(_mm256_mullo_epi32(a4, v_10), a5);
        __m256i k = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(p01, v_10000), _mm256_mullo_epi32(p23, v_100)),
            p45);
        __m256i k_safe = _mm256_and_si256(k, valid);
        __m256i word_idx = _mm256_srli_epi32(k_safe, 5);
        __m256i bit_pos  = _mm256_and_si256(k_safe, v_31);
        __m256i words = _mm256_mask_i32gather_epi32(
            v_zero, (const int *)seed_bitset, word_idx, valid, 4);
        __m256i hits = _mm256_and_si256(_mm256_srlv_epi32(words, bit_pos), v_one);
        uint32_t hit_mask = (uint32_t)_mm256_movemask_ps(
            _mm256_castsi256_ps(_mm256_cmpeq_epi32(hits, v_one)));
        if (hit_mask == 0u) continue;

        _mm256_storeu_si256((__m256i *)kbuf, k_safe);

        while (hit_mask != 0u) {
            uint32_t lane = (uint32_t)__builtin_ctz(hit_mask);
            hit_mask &= hit_mask - 1u;
            uint32_t ku = (uint32_t)kbuf[lane];

            uint32_t sp = s_pos + lane;
            uint32_t beg = seed_offsets[ku];
            uint32_t end = seed_offsets[ku + 1u];
            const int8_t *r0 = m32 + ((int)subj_concat[sp + m0] << 5);
            const int8_t *r1 = m32 + ((int)subj_concat[sp + m1] << 5);
            const int8_t *r2 = m32 + ((int)subj_concat[sp + m2] << 5);
            const int8_t *r3 = m32 + ((int)subj_concat[sp + m3] << 5);
            const int8_t *r4 = m32 + ((int)subj_concat[sp + m4] << 5);
            const int8_t *r5 = m32 + ((int)subj_concat[sp + m5] << 5);

            for (uint32_t idx = beg; idx < end; ++idx) {
                uint32_t q_pos = seed_entries[idx];
                int32_t s6 = (int32_t)r0[q_concat[q_pos + m0]]
                           + (int32_t)r1[q_concat[q_pos + m1]]
                           + (int32_t)r2[q_concat[q_pos + m2]]
                           + (int32_t)r3[q_concat[q_pos + m3]]
                           + (int32_t)r4[q_concat[q_pos + m4]]
                           + (int32_t)r5[q_concat[q_pos + m5]];
                if (s6 < seed_score_min) continue;

                int32_t u_score;
                uint32_t qs, qe, ss, se;
                avx2_ungapped_extend_spaced(
                    q_concat, q_pos, subj_concat, sp,
                    m32, x_drop_ungap,
                    &u_score, &qs, &qe, &ss, &se);
                uint32_t qu = q_pos_to_unit[q_pos];
                if (u_score >= q_unit_cutoffs[qu]) {
                    if (hit_count < max_hits) {
                        SimdRawHit h;
                        h.q_pos   = q_pos;
                        h.s_pos   = sp;
                        h.q_start = qs;
                        h.q_end   = qe;
                        h.s_start = ss;
                        h.s_end   = se;
                        h.score   = u_score;
                        h._pad    = 0;
                        out_hits[hit_count] = h;
                    }
                    ++hit_count;
                }
            }
        }
    }

    if (s_pos < pos_end) {
        uint32_t rem_cap = (hit_count < max_hits) ? (max_hits - hit_count) : 0;
        hit_count += tblastn_scalar_scan_spaced_seed(
            subj_concat, subj_a10, s_pos, pos_end, mask,
            q_concat, q_pos_to_unit, q_unit_cutoffs,
            seed_bitset, seed_offsets, seed_entries,
            matrix_26x26, seed_score_min, x_drop_ungap,
            out_hits + (hit_count < max_hits ? hit_count : max_hits), rem_cap);
    }
    return hit_count;
}
