#include "simd_kernels.h"
#include <immintrin.h>
#include <string.h>

#define AA_X 20u

/* STRICT AVX-512 ALIGNMENT DISCIPLINE:
 * All vector loads/stores use unaligned intrinsics (_mm512_loadu_*, _mm512_storeu_*,
 * _mm256_loadu_*, _mm256_storeu_*) and ZERO aligned zmm loads/stores.
 */

size_t tblastx_translate_frame_avx512(
    const uint8_t *nt,
    size_t nt_len,
    int32_t frame,
    const uint8_t *codon_table64,
    uint8_t *rc_scratch,
    uint8_t *out_aa) {
    size_t phase = (size_t)((frame > 0 ? frame : -frame) - 1);
    if (nt_len < phase + 3) return 0;
    size_t n_codons = (nt_len - phase) / 3;

    const uint8_t *src = nt + phase;
    if (frame < 0) {
        static const uint8_t k_rev16[64] = {
            15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
            15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
            15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
            15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
        };
        static const int32_t k_lane_rev[16] = {
            12,13,14,15, 8,9,10,11, 4,5,6,7, 0,1,2,3
        };
        static const uint8_t k_comp[64] = {
            3,2,1,0,4,4,4,4,4,4,4,4,4,4,4,4,
            3,2,1,0,4,4,4,4,4,4,4,4,4,4,4,4,
            3,2,1,0,4,4,4,4,4,4,4,4,4,4,4,4,
            3,2,1,0,4,4,4,4,4,4,4,4,4,4,4,4
        };
        const void *p_rev16 = k_rev16;
        const void *p_lane = k_lane_rev;
        const void *p_comp = k_comp;
        __asm__("" : "+r"(p_rev16), "+r"(p_lane), "+r"(p_comp));
        const __m512i v_rev16 = _mm512_loadu_si512(p_rev16);
        const __m512i v_lane_rev = _mm512_loadu_si512(p_lane);
        const __m512i v_comp = _mm512_loadu_si512(p_comp);
        size_t i = 0;
        for (; i + 64 <= nt_len; i += 64) {
            __m512i v = _mm512_loadu_si512((const void *)(nt + nt_len - i - 64));
            __m512i rev = _mm512_shuffle_epi8(v, v_rev16);
            __m512i swp = _mm512_permutexvar_epi32(v_lane_rev, rev);
            __m512i cmp = _mm512_shuffle_epi8(v_comp, swp);
            _mm512_storeu_si512((void *)(rc_scratch + i), cmp);
        }
        for (; i < nt_len; ++i) {
            uint8_t b = nt[nt_len - 1 - i];
            rc_scratch[i] = b < 4u ? (uint8_t)(3u - b) : 4u;
        }
        src = rc_scratch + phase;
    }

    size_t i = 0;
    const uint8_t *p = src;
    for (; i + 4 <= n_codons; i += 4) {
        uint8_t a0 = p[0], a1 = p[1], a2 = p[2];
        uint8_t b0 = p[3], b1 = p[4], b2 = p[5];
        uint8_t c0 = p[6], c1 = p[7], c2 = p[8];
        uint8_t d0 = p[9], d1 = p[10], d2 = p[11];
        out_aa[i]     = ((a0 | a1 | a2) < 4u) ? codon_table64[((uint32_t)a0 << 4) | ((uint32_t)a1 << 2) | a2] : AA_X;
        out_aa[i + 1] = ((b0 | b1 | b2) < 4u) ? codon_table64[((uint32_t)b0 << 4) | ((uint32_t)b1 << 2) | b2] : AA_X;
        out_aa[i + 2] = ((c0 | c1 | c2) < 4u) ? codon_table64[((uint32_t)c0 << 4) | ((uint32_t)c1 << 2) | c2] : AA_X;
        out_aa[i + 3] = ((d0 | d1 | d2) < 4u) ? codon_table64[((uint32_t)d0 << 4) | ((uint32_t)d1 << 2) | d2] : AA_X;
        p += 12;
    }
    for (; i < n_codons; ++i) {
        uint8_t b0 = p[0], b1 = p[1], b2 = p[2];
        out_aa[i] = ((b0 | b1 | b2) < 4u) ? codon_table64[((uint32_t)b0 << 4) | ((uint32_t)b1 << 2) | b2] : AA_X;
        p += 3;
    }
    return n_codons;
}

size_t tblastx_encode_words_avx512(
    const uint8_t *s_seq,
    size_t s_len,
    uint32_t word_size,
    uint16_t *out_words) {
    if (s_len < word_size) return 0;
    size_t n = s_len - word_size + 1;
    if (word_size == 3) {
        const __m512i v20 = _mm512_set1_epi16(20);
        const __m512i v400 = _mm512_set1_epi16(400);
        const __m512i v_inv = _mm512_set1_epi16((int16_t)0xFFFF);
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            __m512i a = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(s_seq + i)));
            __m512i b = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(s_seq + i + 1)));
            __m512i c = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(s_seq + i + 2)));
            __mmask32 bad = _mm512_cmpge_epu16_mask(a, v20)
                          | _mm512_cmpge_epu16_mask(b, v20)
                          | _mm512_cmpge_epu16_mask(c, v20);
            __m512i code = _mm512_add_epi16(
                _mm512_add_epi16(_mm512_mullo_epi16(a, v400), _mm512_mullo_epi16(b, v20)), c);
            __m512i res = _mm512_mask_mov_epi16(code, bad, v_inv);
            _mm512_storeu_si512((void *)(out_words + i), res);
        }
        for (; i < n; ++i) {
            uint8_t a = s_seq[i], b = s_seq[i + 1], c = s_seq[i + 2];
            out_words[i] = (a < 20u && b < 20u && c < 20u)
                ? (uint16_t)((uint32_t)a * 400u + (uint32_t)b * 20u + (uint32_t)c)
                : 0xFFFFu;
        }
        return n;
    }
    if (word_size == 2) {
        const __m512i v20 = _mm512_set1_epi16(20);
        const __m512i v_inv = _mm512_set1_epi16((int16_t)0xFFFF);
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            __m512i a = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(s_seq + i)));
            __m512i b = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(s_seq + i + 1)));
            __mmask32 bad = _mm512_cmpge_epu16_mask(a, v20) | _mm512_cmpge_epu16_mask(b, v20);
            __m512i code = _mm512_add_epi16(_mm512_mullo_epi16(a, v20), b);
            __m512i res = _mm512_mask_mov_epi16(code, bad, v_inv);
            _mm512_storeu_si512((void *)(out_words + i), res);
        }
        for (; i < n; ++i) {
            uint8_t a = s_seq[i], b = s_seq[i + 1];
            out_words[i] = (a < 20u && b < 20u)
                ? (uint16_t)((uint32_t)a * 20u + (uint32_t)b)
                : 0xFFFFu;
        }
        return n;
    }
    return tblastx_encode_words_scalar(s_seq, s_len, word_size, out_words);
}

static inline int extend_ungapped_avx512(
    const uint8_t * __restrict__ q_concat, int32_t q_concat_len,
    const uint8_t * __restrict__ s_seq, int32_t s_len,
    int32_t q_pos, int32_t s_pos, int32_t word_size, int32_t prev_s_hit,
    int32_t xdrop_raw, int32_t min_score, const int8_t * __restrict__ mat,
    uint32_t s_frame_idx, int32_t *out_ext_end_s,
    TblastxSimdHsp *out_hsps, uint32_t max_hsps, uint32_t *out_count) {
    int32_t w_run = 0, w_best = -1000000, anchor_off = word_size;
    for (int32_t k = 0; k < word_size; ++k) {
        int32_t sc = (int32_t)mat[(uint32_t)q_concat[q_pos + k] * 26u + (uint32_t)s_seq[s_pos + k]];
        w_run += sc;
        if (w_run > w_best) {
            w_best = w_run;
            anchor_off = k + 1;
        }
    }
    int32_t q_anchor = q_pos + anchor_off;
    int32_t s_anchor = s_pos + anchor_off;

    int32_t score = 0, best_left = 0;
    int32_t best_q_start = q_anchor, best_s_start = s_anchor;
    int32_t q = q_anchor - 1, s = s_anchor - 1, s_left_reached = s_anchor;
    while (q >= 0 && s >= 0) {
        int32_t sc = (int32_t)mat[(uint32_t)q_concat[q] * 26u + (uint32_t)s_seq[s]];
        if (sc == -128) break;
        s_left_reached = s;
        score += sc;
        if (score > best_left) {
            best_left = score;
            best_q_start = q;
            best_s_start = s;
        } else if (best_left - score >= xdrop_raw) {
            break;
        }
        --q;
        --s;
    }

    if (prev_s_hit >= 0 && s_left_reached > prev_s_hit + word_size - 1) {
        return 0;
    }

    int32_t best_total = best_left;
    int32_t best_q_end = q_anchor, best_s_end = s_anchor;
    score = best_left;
    q = q_anchor;
    s = s_anchor;
    int32_t s_right_reached = s_anchor;
    while (q < q_concat_len && s < s_len) {
        int32_t sc = (int32_t)mat[(uint32_t)q_concat[q] * 26u + (uint32_t)s_seq[s]];
        if (sc == -128) break;
        s_right_reached = s + 1;
        score += sc;
        if (score > best_total) {
            best_total = score;
            best_q_end = q + 1;
            best_s_end = s + 1;
        } else if (best_total - score >= xdrop_raw) {
            break;
        }
        ++q;
        ++s;
    }

    *out_ext_end_s = (s_right_reached > s_pos) ? (s_right_reached - 1) : s_pos;
    if (best_total >= min_score && best_q_end > best_q_start) {
        uint32_t idx = *out_count;
        *out_count = idx + 1u;
        if (idx < max_hsps) {
            out_hsps[idx].q_start = (uint32_t)best_q_start;
            out_hsps[idx].q_end = (uint32_t)best_q_end;
            out_hsps[idx].s_frame_idx = s_frame_idx;
            out_hsps[idx].s_start = (uint32_t)best_s_start;
            out_hsps[idx].s_end = (uint32_t)best_s_end;
            out_hsps[idx].score = best_total;
        }
    }
    return 1;
}

uint32_t tblastx_scan_superblock_avx512(
    const uint8_t * __restrict__ q_concat, uint32_t q_concat_len, uint32_t q_base,
    const uint32_t * __restrict__ offsets, const uint16_t * __restrict__ entries,
    const uint32_t * __restrict__ bitset,
    const uint8_t * __restrict__ s_seq, uint32_t s_len,
    const uint16_t * __restrict__ s_words, uint32_t n_words,
    uint32_t s_frame_idx, uint32_t word_size, int32_t window_size,
    int32_t xdrop_raw, int32_t min_score, const int8_t * __restrict__ mat26x26,
    uint32_t * __restrict__ diag_buf, uint32_t * __restrict__ io_diag_base,
    TblastxSimdHsp * __restrict__ out_hsps, uint32_t max_hsps) {
    if (window_size <= 0) {
        return tblastx_scan_superblock_scalar(
            q_concat, q_concat_len, q_base, offsets, entries, bitset,
            s_seq, s_len, s_words, n_words, s_frame_idx, word_size,
            window_size, xdrop_raw, min_score, mat26x26, diag_buf, io_diag_base, out_hsps, max_hsps);
    }

    const uint32_t win_u = (uint32_t)window_size;
    const uint32_t pad = win_u + 16u;
    uint32_t base = *io_diag_base;
    if (base == 0u || (uint64_t)base + (uint64_t)s_len + (uint64_t)pad >= 0x3FFF0000ull) {
        memset(diag_buf, 0, TBLASTX_CPU_DIAG_SIZE * sizeof(uint32_t));
        base = pad;
    }

    (void)bitset;
    uint32_t count = 0;
    const uint32_t wsize_u = word_size;

    for (uint32_t s_pos = 0; s_pos < n_words; ++s_pos) {
        uint16_t w = s_words[s_pos];
        if (w == 0xFFFFu) continue;
        uint32_t off_s = offsets[w];
        uint32_t off_e = offsets[w + 1u];
        if (off_s == off_e) continue;

        uint32_t bs = s_pos + base;
        uint32_t bs_sh = bs << 1;
        uint32_t thresh = (bs - win_u) << 1;

        uint32_t k = off_s;
        uint32_t pf_limit = (off_e > 12u) ? (off_e - 12u) : 0u;
        for (; k < pf_limit; ++k) {
            uint32_t dp = (s_pos - (uint32_t)entries[k + 12u]) & TBLASTX_CPU_DIAG_MASK;
            __builtin_prefetch(&diag_buf[dp], 1, 3);
            uint32_t q_local = (uint32_t)entries[k];
            uint32_t d = (s_pos - q_local) & TBLASTX_CPU_DIAG_MASK;
            uint32_t prev = diag_buf[d];
            if (__builtin_expect(prev < thresh, 1)) {
                diag_buf[d] = bs_sh;
                continue;
            }
            uint32_t prev_pos = prev >> 1;
            if ((prev & 1u) == 0u) {
                uint32_t dist = bs - prev_pos;
                if (dist >= wsize_u) {
                    int32_t ext_end_s = (int32_t)s_pos;
                    int32_t prev_s = (int32_t)(prev_pos - base);
                    int connected = extend_ungapped_avx512(
                        q_concat, (int32_t)q_concat_len,
                        s_seq, (int32_t)s_len,
                        (int32_t)(q_base + q_local), (int32_t)s_pos,
                        (int32_t)word_size, prev_s, xdrop_raw, min_score,
                        mat26x26, s_frame_idx, &ext_end_s,
                        out_hsps, max_hsps, &count);
                    if (connected) {
                        diag_buf[d] = (((uint32_t)ext_end_s + base) << 1) | 1u;
                    } else {
                        diag_buf[d] = bs_sh;
                    }
                }
            } else if (bs > prev_pos) {
                diag_buf[d] = bs_sh;
            }
        }
        for (; k < off_e; ++k) {
            uint32_t q_local = (uint32_t)entries[k];
            uint32_t d = (s_pos - q_local) & TBLASTX_CPU_DIAG_MASK;
            uint32_t prev = diag_buf[d];
            if (__builtin_expect(prev < thresh, 1)) {
                diag_buf[d] = bs_sh;
                continue;
            }
            uint32_t prev_pos = prev >> 1;
            if ((prev & 1u) == 0u) {
                uint32_t dist = bs - prev_pos;
                if (dist >= wsize_u) {
                    int32_t ext_end_s = (int32_t)s_pos;
                    int32_t prev_s = (int32_t)(prev_pos - base);
                    int connected = extend_ungapped_avx512(
                        q_concat, (int32_t)q_concat_len,
                        s_seq, (int32_t)s_len,
                        (int32_t)(q_base + q_local), (int32_t)s_pos,
                        (int32_t)word_size, prev_s, xdrop_raw, min_score,
                        mat26x26, s_frame_idx, &ext_end_s,
                        out_hsps, max_hsps, &count);
                    if (connected) {
                        diag_buf[d] = (((uint32_t)ext_end_s + base) << 1) | 1u;
                    } else {
                        diag_buf[d] = bs_sh;
                    }
                }
            } else if (bs > prev_pos) {
                diag_buf[d] = bs_sh;
            }
        }
    }

    *io_diag_base = base + s_len + pad;
    return count;
}
