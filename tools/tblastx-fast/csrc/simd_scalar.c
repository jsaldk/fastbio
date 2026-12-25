#include "simd_kernels.h"
#include <string.h>

#define AA_X 20u

size_t tblastx_translate_frame_scalar(
    const uint8_t *nt,
    size_t nt_len,
    int32_t frame,
    const uint8_t *codon_table64,
    uint8_t *rc_scratch,
    uint8_t *out_aa) {
    (void)rc_scratch;
    size_t phase = (size_t)((frame > 0 ? frame : -frame) - 1);
    if (nt_len < phase + 3) return 0;
    size_t n_codons = (nt_len - phase) / 3;
    if (frame > 0) {
        const uint8_t *p = nt + phase;
        for (size_t i = 0; i < n_codons; ++i) {
            uint8_t b0 = p[0], b1 = p[1], b2 = p[2];
            if ((b0 | b1 | b2) < 4u) {
                out_aa[i] = codon_table64[((uint32_t)b0 << 4) | ((uint32_t)b1 << 2) | (uint32_t)b2];
            } else {
                out_aa[i] = AA_X;
            }
            p += 3;
        }
    } else {
        const uint8_t *p = nt + (nt_len - 1 - phase);
        for (size_t i = 0; i < n_codons; ++i) {
            uint8_t b0 = p[0], b1 = p[-1], b2 = p[-2];
            if ((b0 | b1 | b2) < 4u) {
                uint32_t idx = ((uint32_t)(3u - b0) << 4) |
                               ((uint32_t)(3u - b1) << 2) |
                               (uint32_t)(3u - b2);
                out_aa[i] = codon_table64[idx];
            } else {
                out_aa[i] = AA_X;
            }
            p -= 3;
        }
    }
    return n_codons;
}

size_t tblastx_encode_words_scalar(
    const uint8_t *s_seq,
    size_t s_len,
    uint32_t word_size,
    uint16_t *out_words) {
    if (s_len < word_size) return 0;
    size_t n = s_len - word_size + 1;
    if (word_size == 3) {
        for (size_t i = 0; i < n; ++i) {
            uint8_t a = s_seq[i], b = s_seq[i + 1], c = s_seq[i + 2];
            if (a < 20u && b < 20u && c < 20u) {
                out_words[i] = (uint16_t)((uint32_t)a * 400u + (uint32_t)b * 20u + (uint32_t)c);
            } else {
                out_words[i] = 0xFFFFu;
            }
        }
    } else if (word_size == 2) {
        for (size_t i = 0; i < n; ++i) {
            uint8_t a = s_seq[i], b = s_seq[i + 1];
            if (a < 20u && b < 20u) {
                out_words[i] = (uint16_t)((uint32_t)a * 20u + (uint32_t)b);
            } else {
                out_words[i] = 0xFFFFu;
            }
        }
    } else {
        for (size_t i = 0; i < n; ++i) out_words[i] = 0xFFFFu;
    }
    return n;
}

static inline int extend_ungapped_common(
    const uint8_t * __restrict__ q_concat,
    int32_t q_concat_len,
    const uint8_t * __restrict__ s_seq,
    int32_t s_len,
    int32_t q_pos,
    int32_t s_pos,
    int32_t word_size,
    int32_t prev_s_hit,
    int32_t xdrop_raw,
    int32_t min_score,
    const int8_t * __restrict__ mat,
    uint32_t s_frame_idx,
    int32_t *out_ext_end_s,
    TblastxSimdHsp *out_hsps,
    uint32_t max_hsps,
    uint32_t *out_count) {
    int32_t w_run = 0;
    int32_t w_best = -1000000;
    int32_t anchor_off = word_size;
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

    int32_t score = 0;
    int32_t best_left = 0;
    int32_t best_q_start = q_anchor;
    int32_t best_s_start = s_anchor;
    int32_t q = q_anchor - 1;
    int32_t s = s_anchor - 1;
    int32_t s_left_reached = s_anchor;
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
    int32_t best_q_end = q_anchor;
    int32_t best_s_end = s_anchor;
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

    int32_t ext_end_s = (s_right_reached > s_pos) ? (s_right_reached - 1) : s_pos;
    *out_ext_end_s = ext_end_s;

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

uint32_t tblastx_scan_superblock_scalar(
    const uint8_t * __restrict__ q_concat,
    uint32_t q_concat_len,
    uint32_t q_base,
    const uint32_t * __restrict__ offsets,
    const uint16_t * __restrict__ entries,
    const uint32_t * __restrict__ bitset,
    const uint8_t * __restrict__ s_seq,
    uint32_t s_len,
    const uint16_t * __restrict__ s_words,
    uint32_t n_words,
    uint32_t s_frame_idx,
    uint32_t word_size,
    int32_t window_size,
    int32_t xdrop_raw,
    int32_t min_score,
    const int8_t * __restrict__ mat26x26,
    uint32_t * __restrict__ diag_buf,
    uint32_t * __restrict__ io_diag_base,
    TblastxSimdHsp * __restrict__ out_hsps,
    uint32_t max_hsps) {
    const uint32_t win_u = (uint32_t)(window_size > 0 ? window_size : 0);
    const uint32_t pad = win_u + 16u;
    uint32_t base = *io_diag_base;
    if (base == 0u || (uint64_t)base + (uint64_t)s_len + (uint64_t)pad >= 0x3FFF0000ull) {
        memset(diag_buf, 0, TBLASTX_CPU_DIAG_SIZE * sizeof(uint32_t));
        base = pad;
    }

    uint32_t count = 0;
    const uint32_t wsize_u = word_size;

    if (window_size > 0) {
        for (uint32_t s_pos = 0; s_pos < n_words; ++s_pos) {
            uint16_t w = s_words[s_pos];
            if (w == 0xFFFFu) continue;
            uint32_t off_s = offsets[w];
            uint32_t off_e = offsets[w + 1u];
            if (off_s == off_e) continue;
            uint32_t bs = s_pos + base;
            uint32_t bs_sh = bs << 1;
            uint32_t thresh = (bs - win_u) << 1;

            for (uint32_t k = off_s; k < off_e; ++k) {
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
                        int connected = extend_ungapped_common(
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
    } else {
        (void)bitset;
        for (uint32_t s_pos = 0; s_pos < n_words; ++s_pos) {
            uint16_t w = s_words[s_pos];
            if (w == 0xFFFFu) continue;
            if (((bitset[w >> 5] >> (w & 31u)) & 1u) == 0u) continue;
            uint32_t off_s = offsets[w];
            uint32_t off_e = offsets[w + 1u];
            uint32_t bs = s_pos + base;
            for (uint32_t k = off_s; k < off_e; ++k) {
                uint32_t q_local = (uint32_t)entries[k];
                uint32_t d = (s_pos - q_local) & TBLASTX_CPU_DIAG_MASK;
                uint32_t prev = diag_buf[d];
                if ((prev & 1u) && bs <= (prev >> 1)) continue;
                int32_t ext_end_s = (int32_t)s_pos;
                extend_ungapped_common(
                    q_concat, (int32_t)q_concat_len,
                    s_seq, (int32_t)s_len,
                    (int32_t)(q_base + q_local), (int32_t)s_pos,
                    (int32_t)word_size, -1, xdrop_raw, min_score,
                    mat26x26, s_frame_idx, &ext_end_s,
                    out_hsps, max_hsps, &count);
                diag_buf[d] = (((uint32_t)ext_end_s + base) << 1) | 1u;
            }
        }
    }

    *io_diag_base = base + s_len + pad;
    return count;
}
