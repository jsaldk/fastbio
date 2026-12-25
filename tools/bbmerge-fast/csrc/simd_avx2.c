#include "simd_kernels.h"
#include <immintrin.h>
#include <math.h>

static inline uint8_t norm_base_tail(uint8_t c) {
    switch (c) {
        case 'A': case 'a': return 'A';
        case 'C': case 'c': return 'C';
        case 'G': case 'g': return 'G';
        case 'T': case 't': case 'U': case 'u': return 'T';
        default: return 'N';
    }
}

static inline uint8_t comp_base_tail(uint8_t c) {
    switch (c) {
        case 'A': case 'a': return 'T';
        case 'C': case 'c': return 'G';
        case 'G': case 'g': return 'C';
        case 'T': case 't': case 'U': case 'u': return 'A';
        default: return 'N';
    }
}

static inline uint8_t clamp_q_tail(uint8_t raw_ascii, uint8_t base) {
    if (base == 'N') return 0;
    int q = (int)raw_ascii - 33;
    if (q < 2) return 2;
    if (q > 41) return 41;
    return (uint8_t)q;
}

int bbmerge_sanitize_r1_avx2(const uint8_t *seq_in, const uint8_t *qual_in,
                             uint8_t *seq_out, uint8_t *qual_out, size_t len) {
    const __m256i v_case = _mm256_set1_epi8((char)0xDF);
    const __m256i v_A = _mm256_set1_epi8('A');
    const __m256i v_C = _mm256_set1_epi8('C');
    const __m256i v_G = _mm256_set1_epi8('G');
    const __m256i v_T = _mm256_set1_epi8('T');
    const __m256i v_U = _mm256_set1_epi8('U');
    const __m256i v_N = _mm256_set1_epi8('N');
    const __m256i v_33 = _mm256_set1_epi8(33);
    const __m256i v_2 = _mm256_set1_epi8(2);
    const __m256i v_41 = _mm256_set1_epi8(41);

    int has_n = 0;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i s = _mm256_loadu_si256((const __m256i *)(seq_in + i));
        __m256i up = _mm256_and_si256(s, v_case);
        __m256i is_u = _mm256_cmpeq_epi8(up, v_U);
        up = _mm256_blendv_epi8(up, v_T, is_u);

        __m256i valid = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(up, v_A), _mm256_cmpeq_epi8(up, v_C)),
            _mm256_or_si256(_mm256_cmpeq_epi8(up, v_G), _mm256_cmpeq_epi8(up, v_T)));
        has_n |= (_mm256_movemask_epi8(valid) != -1);
        __m256i b = _mm256_blendv_epi8(v_N, up, valid);
        _mm256_storeu_si256((__m256i *)(seq_out + i), b);

        __m256i qr = _mm256_loadu_si256((const __m256i *)(qual_in + i));
        __m256i q = _mm256_subs_epu8(qr, v_33);
        q = _mm256_max_epu8(q, v_2);
        q = _mm256_min_epu8(q, v_41);
        q = _mm256_and_si256(q, valid);
        _mm256_storeu_si256((__m256i *)(qual_out + i), q);
    }
    for (; i < len; ++i) {
        uint8_t b = norm_base_tail(seq_in[i]);
        has_n |= (b == 'N');
        seq_out[i] = b;
        qual_out[i] = clamp_q_tail(qual_in[i], b);
    }
    return has_n;
}

int bbmerge_revcomp_sanitize_r2_avx2(const uint8_t *seq_in, const uint8_t *qual_in,
                                     uint8_t *seq_out, uint8_t *qual_out, size_t len) {
    const __m256i v_rev = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    const __m256i v_case = _mm256_set1_epi8((char)0xDF);
    const __m256i v_A = _mm256_set1_epi8('A');
    const __m256i v_C = _mm256_set1_epi8('C');
    const __m256i v_G = _mm256_set1_epi8('G');
    const __m256i v_T = _mm256_set1_epi8('T');
    const __m256i v_U = _mm256_set1_epi8('U');
    const __m256i v_N = _mm256_set1_epi8('N');
    const __m256i v_33 = _mm256_set1_epi8(33);
    const __m256i v_2 = _mm256_set1_epi8(2);
    const __m256i v_41 = _mm256_set1_epi8(41);

    int has_n = 0;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        size_t src = len - i - 32;
        __m256i s = _mm256_loadu_si256((const __m256i *)(seq_in + src));
        s = _mm256_shuffle_epi8(s, v_rev);
        s = _mm256_permute2x128_si256(s, s, 0x01);

        __m256i up = _mm256_and_si256(s, v_case);
        __m256i is_a = _mm256_cmpeq_epi8(up, v_A);
        __m256i is_c = _mm256_cmpeq_epi8(up, v_C);
        __m256i is_g = _mm256_cmpeq_epi8(up, v_G);
        __m256i is_t = _mm256_or_si256(_mm256_cmpeq_epi8(up, v_T), _mm256_cmpeq_epi8(up, v_U));
        __m256i valid = _mm256_or_si256(_mm256_or_si256(is_a, is_c), _mm256_or_si256(is_g, is_t));
        has_n |= (_mm256_movemask_epi8(valid) != -1);

        __m256i comp = v_N;
        comp = _mm256_blendv_epi8(comp, v_T, is_a);
        comp = _mm256_blendv_epi8(comp, v_G, is_c);
        comp = _mm256_blendv_epi8(comp, v_C, is_g);
        comp = _mm256_blendv_epi8(comp, v_A, is_t);
        _mm256_storeu_si256((__m256i *)(seq_out + i), comp);

        __m256i qr = _mm256_loadu_si256((const __m256i *)(qual_in + src));
        qr = _mm256_shuffle_epi8(qr, v_rev);
        qr = _mm256_permute2x128_si256(qr, qr, 0x01);
        __m256i q = _mm256_subs_epu8(qr, v_33);
        q = _mm256_max_epu8(q, v_2);
        q = _mm256_min_epu8(q, v_41);
        q = _mm256_and_si256(q, valid);
        _mm256_storeu_si256((__m256i *)(qual_out + i), q);
    }
    for (; i < len; ++i) {
        size_t j = len - 1 - i;
        uint8_t b = comp_base_tail(seq_in[j]);
        has_n |= (b == 'N');
        seq_out[i] = b;
        qual_out[i] = clamp_q_tail(qual_in[j], b);
    }
    return has_n;
}

static inline int has_any_n_avx2(const uint8_t *s, size_t len) {
    const __m256i v_N = _mm256_set1_epi8('N');
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(s + i));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_N)) != 0) return 1;
    }
    for (; i < len; ++i) {
        if (s[i] == 'N') return 1;
    }
    return 0;
}

static inline int32_t count_bad_tail_avx2(const uint8_t *a, const uint8_t *b,
                                          int32_t ov, int32_t max_bad_allow,
                                          int32_t bad, int32_t i) {
    for (; i + 32 <= ov; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        uint32_t eq_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb));
        bad += __builtin_popcount(~eq_mask);
        if (bad > max_bad_allow) return -1;
    }
    if (i + 16 <= ov) {
        __m128i va = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(b + i));
        uint32_t eq_mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb));
        bad += __builtin_popcount((~eq_mask) & 0xFFFFu);
        if (bad > max_bad_allow) return -1;
        i += 16;
    }
    for (; i < ov; ++i) {
        if (a[i] != b[i]) {
            ++bad;
            if (bad > max_bad_allow) return -1;
        }
    }
    return bad;
}

static inline int32_t count_bad_early_avx2(const uint8_t *a, const uint8_t *b,
                                           int32_t ov, int32_t max_bad_allow) {
    return count_bad_tail_avx2(a, b, ov, max_bad_allow, 0, 0);
}

void bbmerge_scan_overlaps_ratio_avx2(const uint8_t *s1, size_t len1,
                                      const uint8_t *s2_rc, size_t len2,
                                      int32_t min_insert, int32_t max_insert,
                                      int32_t min_overlap0,
                                      float max_ratio, float ratio_margin,
                                      float ratio_offset, float bad_weight,
                                      int know_no_n,
                                      BbmergeOverlapResult *out) {
    int any_n = know_no_n ? 0 : (has_any_n_avx2(s1, len1) || has_any_n_avx2(s2_rc, len2));
    if (any_n) {
        bbmerge_scan_overlaps_ratio_scalar(s1, len1, s2_rc, len2,
                                           min_insert, max_insert, min_overlap0,
                                           max_ratio, ratio_margin, ratio_offset, bad_weight, out);
        return;
    }

    int32_t l1 = (int32_t)len1;
    int32_t l2 = (int32_t)len2;
    float best_ratio = 1e9f;
    float second_ratio = 1e9f;
    int32_t best_insert = -1;
    int32_t second_insert = -1;
    int32_t best_bad = 0;
    int32_t best_good = 0;
    int32_t second_bad = 0;
    int32_t second_good = 0;

    float inv_bw = 1.0f / bad_weight;

    /* Pass 1a: ins > l2 (b == s2_rc is anchored; hoist vb0 across all shifts) */
    int32_t split = (max_insert > l2) ? ((min_insert > l2 + 1) ? min_insert : (l2 + 1)) : (max_insert + 1);
    if (max_insert >= split && l2 >= 32) {
        __m256i vb0 = _mm256_loadu_si256((const __m256i *)s2_rc);
        for (int32_t ins = max_insert; ins >= split; --ins) {
            int32_t frag_start = ins - l2;
            int32_t frag_end = (ins < l1) ? ins : l1;
            int32_t ov = frag_end - frag_start;
            if (ov < min_overlap0) continue;

            float cur_cap = (second_ratio < max_ratio) ? second_ratio : max_ratio;
            float thresh = (cur_cap * (float)ov - ratio_offset) * inv_bw + 1e-4f;
            int32_t max_bad_allow = (thresh < 0.0f) ? -1 : ((int32_t)thresh);
            if (max_bad_allow < 0) continue;

            const uint8_t *a = s1 + frag_start;
            int32_t bad;
            if (ov >= 32) {
                __m256i va0 = _mm256_loadu_si256((const __m256i *)a);
                uint32_t eq_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va0, vb0));
                int32_t b0 = __builtin_popcount(~eq_mask);
                if (b0 > max_bad_allow) continue;
                bad = count_bad_tail_avx2(a, s2_rc, ov, max_bad_allow, b0, 32);
            } else {
                bad = count_bad_early_avx2(a, s2_rc, ov, max_bad_allow);
            }
            if (bad < 0) continue;

            float ratio = ((float)bad * bad_weight + ratio_offset) / (float)ov;
            if (ratio > max_ratio) continue;
            int32_t good = ov - bad;
            if (ratio < best_ratio) {
                second_ratio = best_ratio;
                second_bad = best_bad;
                second_good = best_good;
                second_insert = best_insert;

                best_ratio = ratio;
                best_bad = bad;
                best_good = good;
                best_insert = ins;
            } else if (ratio < second_ratio) {
                second_ratio = ratio;
                second_bad = bad;
                second_good = good;
                second_insert = ins;
            }
        }
    } else if (max_insert >= split) {
        for (int32_t ins = max_insert; ins >= split; --ins) {
            int32_t frag_start = ins - l2;
            int32_t frag_end = (ins < l1) ? ins : l1;
            int32_t ov = frag_end - frag_start;
            if (ov < min_overlap0) continue;

            float cur_cap = (second_ratio < max_ratio) ? second_ratio : max_ratio;
            float thresh = (cur_cap * (float)ov - ratio_offset) * inv_bw + 1e-4f;
            int32_t max_bad_allow = (thresh < 0.0f) ? -1 : ((int32_t)thresh);
            if (max_bad_allow < 0) continue;

            const uint8_t *a = s1 + frag_start;
            int32_t bad = count_bad_early_avx2(a, s2_rc, ov, max_bad_allow);
            if (bad < 0) continue;

            float ratio = ((float)bad * bad_weight + ratio_offset) / (float)ov;
            if (ratio > max_ratio) continue;
            int32_t good = ov - bad;
            if (ratio < best_ratio) {
                second_ratio = best_ratio;
                second_bad = best_bad;
                second_good = best_good;
                second_insert = best_insert;

                best_ratio = ratio;
                best_bad = bad;
                best_good = good;
                best_insert = ins;
            } else if (ratio < second_ratio) {
                second_ratio = ratio;
                second_bad = bad;
                second_good = good;
                second_insert = ins;
            }
        }
    }

    /* Pass 1b: ins <= l2 (a == s1 is anchored; hoist va0 across all shifts) */
    int32_t hi2 = (max_insert < l2) ? max_insert : l2;
    if (hi2 >= min_insert && l1 >= 32) {
        __m256i va0 = _mm256_loadu_si256((const __m256i *)s1);
        for (int32_t ins = hi2; ins >= min_insert; --ins) {
            int32_t frag_end = (ins < l1) ? ins : l1;
            int32_t ov = frag_end;
            if (ov < min_overlap0) continue;

            float cur_cap = (second_ratio < max_ratio) ? second_ratio : max_ratio;
            float thresh = (cur_cap * (float)ov - ratio_offset) * inv_bw + 1e-4f;
            int32_t max_bad_allow = (thresh < 0.0f) ? -1 : ((int32_t)thresh);
            if (max_bad_allow < 0) continue;

            const uint8_t *b = s2_rc + (l2 - ins);
            int32_t bad;
            if (ov >= 32) {
                __m256i vb0 = _mm256_loadu_si256((const __m256i *)b);
                uint32_t eq_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va0, vb0));
                int32_t b0 = __builtin_popcount(~eq_mask);
                if (b0 > max_bad_allow) continue;
                bad = count_bad_tail_avx2(s1, b, ov, max_bad_allow, b0, 32);
            } else {
                bad = count_bad_early_avx2(s1, b, ov, max_bad_allow);
            }
            if (bad < 0) continue;

            float ratio = ((float)bad * bad_weight + ratio_offset) / (float)ov;
            if (ratio > max_ratio) continue;
            int32_t good = ov - bad;
            if (ratio < best_ratio) {
                second_ratio = best_ratio;
                second_bad = best_bad;
                second_good = best_good;
                second_insert = best_insert;

                best_ratio = ratio;
                best_bad = bad;
                best_good = good;
                best_insert = ins;
            } else if (ratio < second_ratio) {
                second_ratio = ratio;
                second_bad = bad;
                second_good = good;
                second_insert = ins;
            }
        }
    } else if (hi2 >= min_insert) {
        for (int32_t ins = hi2; ins >= min_insert; --ins) {
            int32_t frag_end = (ins < l1) ? ins : l1;
            int32_t ov = frag_end;
            if (ov < min_overlap0) continue;

            float cur_cap = (second_ratio < max_ratio) ? second_ratio : max_ratio;
            float thresh = (cur_cap * (float)ov - ratio_offset) * inv_bw + 1e-4f;
            int32_t max_bad_allow = (thresh < 0.0f) ? -1 : ((int32_t)thresh);
            if (max_bad_allow < 0) continue;

            const uint8_t *b = s2_rc + (l2 - ins);
            int32_t bad = count_bad_early_avx2(s1, b, ov, max_bad_allow);
            if (bad < 0) continue;

            float ratio = ((float)bad * bad_weight + ratio_offset) / (float)ov;
            if (ratio > max_ratio) continue;
            int32_t good = ov - bad;
            if (ratio < best_ratio) {
                second_ratio = best_ratio;
                second_bad = best_bad;
                second_good = best_good;
                second_insert = best_insert;

                best_ratio = ratio;
                best_bad = bad;
                best_good = good;
                best_insert = ins;
            } else if (ratio < second_ratio) {
                second_ratio = ratio;
                second_bad = bad;
                second_good = good;
                second_insert = ins;
            }
        }
    }

    /* Pass 2: skipped for >95% of reads (all non-overlaps and all clean overlaps >=31bp) */
    if (best_insert >= 0 && second_insert < 0) {
        float margin_cap = best_ratio * ratio_margin;
        if (margin_cap > max_ratio) {
            if (margin_cap > 0.99f) margin_cap = 0.99f;
            for (int32_t ins = max_insert; ins >= min_insert; --ins) {
                if (ins == best_insert) continue;
                int32_t frag_start = (ins > l2) ? (ins - l2) : 0;
                int32_t frag_end = (ins < l1) ? ins : l1;
                int32_t ov = frag_end - frag_start;
                if (ov < min_overlap0) continue;

                float thresh = (margin_cap * (float)ov - ratio_offset) * inv_bw + 1e-4f;
                int32_t max_bad_allow = (thresh < 0.0f) ? -1 : ((int32_t)thresh);
                if (max_bad_allow < 0) continue;

                const uint8_t *a = s1 + frag_start;
                const uint8_t *b = s2_rc + (frag_start + l2 - ins);
                int32_t bad = count_bad_early_avx2(a, b, ov, max_bad_allow);
                if (bad < 0) continue;

                float ratio = ((float)bad * bad_weight + ratio_offset) / (float)ov;
                if (ratio < margin_cap) {
                    second_ratio = ratio;
                    second_bad = bad;
                    second_good = ov - bad;
                    second_insert = ins;
                    break;
                }
            }
        }
    }

    out->best_insert = best_insert;
    out->best_bad = best_bad;
    out->best_good = best_good;
    out->best_n = 0;
    out->best_ratio = best_ratio;
    out->second_ratio = second_ratio;
    out->second_bad = second_bad;
    out->second_good = second_good;
    out->second_insert = second_insert;
}

void bbmerge_scan_overlaps_flat_avx2(const uint8_t *s1, size_t len1,
                                     const uint8_t *s2_rc, size_t len2,
                                     int32_t min_insert, int32_t max_insert,
                                     int32_t min_overlap0,
                                     int32_t max_bad_cap,
                                     int know_no_n,
                                     BbmergeOverlapResult *out) {
    int any_n = know_no_n ? 0 : (has_any_n_avx2(s1, len1) || has_any_n_avx2(s2_rc, len2));
    if (any_n) {
        bbmerge_scan_overlaps_flat_scalar(s1, len1, s2_rc, len2,
                                          min_insert, max_insert, min_overlap0,
                                          max_bad_cap, out);
        return;
    }

    int32_t l1 = (int32_t)len1;
    int32_t l2 = (int32_t)len2;
    int32_t best_bad = max_bad_cap + 1;
    int32_t second_bad = max_bad_cap + 1;
    int32_t best_insert = -1;
    int32_t second_insert = -1;
    int32_t best_good = 0;
    int32_t second_good = 0;

    for (int32_t ins = max_insert; ins >= min_insert; --ins) {
        int32_t frag_start = (ins > l2) ? (ins - l2) : 0;
        int32_t frag_end = (ins < l1) ? ins : l1;
        int32_t ov = frag_end - frag_start;
        if (ov < min_overlap0) continue;

        const uint8_t *a = s1 + frag_start;
        const uint8_t *b = s2_rc + (frag_start + l2 - ins);
        int32_t limit = (second_bad <= max_bad_cap) ? second_bad : max_bad_cap;

        int32_t bad = 0;
        int32_t i = 0;
        int aborted = 0;
        for (; i + 32 <= ov; i += 32) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
            uint32_t eq_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb));
            bad += __builtin_popcount(~eq_mask);
            if (bad > limit) {
                aborted = 1;
                break;
            }
        }
        if (aborted) continue;
        for (; i < ov; ++i) {
            if (a[i] != b[i]) {
                ++bad;
                if (bad > limit) {
                    aborted = 1;
                    break;
                }
            }
        }
        if (aborted) continue;

        int32_t good = ov - bad;
        if (bad < best_bad || (bad == best_bad && good > best_good)) {
            second_bad = best_bad;
            second_good = best_good;
            second_insert = best_insert;

            best_bad = bad;
            best_good = good;
            best_insert = ins;
        } else if (bad < second_bad || (bad == second_bad && good > second_good)) {
            second_bad = bad;
            second_good = good;
            second_insert = ins;
        }
    }

    out->best_insert = best_insert;
    out->best_bad = best_bad;
    out->best_good = best_good;
    out->best_n = 0;
    out->best_ratio = (best_insert >= 0 && (best_good + best_bad) > 0)
                          ? ((float)best_bad / (float)(best_good + best_bad))
                          : 1e9f;
    out->second_ratio = (second_insert >= 0 && (second_good + second_bad) > 0)
                            ? ((float)second_bad / (float)(second_good + second_bad))
                            : 1e9f;
    out->second_bad = second_bad;
    out->second_good = second_good;
    out->second_insert = second_insert;
}

void bbmerge_consensus_merge_avx2(const uint8_t *s1, const uint8_t *q1, size_t len1,
                                  const uint8_t *s2_rc, const uint8_t *q2_rev, size_t len2,
                                  int32_t insert_size, uint8_t maxq,
                                  uint8_t *out_seq, uint8_t *out_qual) {
    int32_t l1 = (int32_t)len1;
    int32_t l2 = (int32_t)len2;
    int32_t frag_start = (insert_size > l2) ? (insert_size - l2) : 0;
    int32_t frag_end = (insert_size < l1) ? insert_size : l1;
    int32_t offset2 = l2 - insert_size;
    const __m256i v_33 = _mm256_set1_epi8(33);
    const __m256i v_N = _mm256_set1_epi8('N');
    const __m256i v_2 = _mm256_set1_epi8(2);
    const __m256i v_maxq = _mm256_set1_epi8((char)maxq);
    const __m256i v_mask3f = _mm256_set1_epi8(0x3F);

    int32_t p = 0;
    for (; p + 32 <= frag_start; p += 32) {
        _mm256_storeu_si256((__m256i *)(out_seq + p), _mm256_loadu_si256((const __m256i *)(s1 + p)));
        __m256i vq = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(q1 + p)), v_33);
        _mm256_storeu_si256((__m256i *)(out_qual + p), vq);
    }
    for (; p < frag_start; ++p) {
        out_seq[p] = s1[p];
        out_qual[p] = (uint8_t)(q1[p] + 33);
    }

    p = frag_start;
    for (; p + 32 <= frag_end; p += 32) {
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(s1 + p));
        __m256i b2 = _mm256_loadu_si256((const __m256i *)(s2_rc + p + offset2));
        __m256i c1 = _mm256_loadu_si256((const __m256i *)(q1 + p));
        __m256i c2 = _mm256_loadu_si256((const __m256i *)(q2_rev + p + offset2));

        __m256i eq = _mm256_cmpeq_epi8(b1, b2);
        __m256i n1 = _mm256_cmpeq_epi8(b1, v_N);
        __m256i n2 = _mm256_cmpeq_epi8(b2, v_N);

        /* Match path: q = clamp(max(c1,c2) + (min(c1,c2) >> 2), 2, maxq), 0 if N */
        __m256i hi = _mm256_max_epu8(c1, c2);
        __m256i lo = _mm256_min_epu8(c1, c2);
        __m256i lo_div4 = _mm256_and_si256(_mm256_srli_epi16(lo, 2), v_mask3f);
        __m256i mq = _mm256_adds_epu8(hi, lo_div4);
        mq = _mm256_max_epu8(mq, v_2);
        mq = _mm256_min_epu8(mq, v_maxq);
        mq = _mm256_andnot_si256(n1, mq);

        /* Mismatch path (ACGT vs ACGT): c1 > c2 -> (b1, c1-c2), c2 > c1 -> (b2, c2-c1), tie -> (N, 0) */
        __m256i c1_gt_c2 = _mm256_cmpgt_epi8(c1, c2);
        __m256i c2_gt_c1 = _mm256_cmpgt_epi8(c2, c1);
        __m256i mm_b = _mm256_blendv_epi8(v_N, b1, c1_gt_c2);
        mm_b = _mm256_blendv_epi8(mm_b, b2, c2_gt_c1);
        __m256i diff1 = _mm256_sub_epi8(c1, c2);
        __m256i diff2 = _mm256_sub_epi8(c2, c1);
        __m256i mm_q = _mm256_and_si256(diff1, c1_gt_c2);
        mm_q = _mm256_or_si256(mm_q, _mm256_and_si256(diff2, c2_gt_c1));

        /* Handle N vs ACGT in mismatch path */
        mm_b = _mm256_blendv_epi8(mm_b, b2, n1);
        mm_q = _mm256_blendv_epi8(mm_q, c2, n1);
        mm_b = _mm256_blendv_epi8(mm_b, b1, n2);
        mm_q = _mm256_blendv_epi8(mm_q, c1, n2);

        __m256i ob = _mm256_blendv_epi8(mm_b, b1, eq);
        __m256i oq = _mm256_blendv_epi8(mm_q, mq, eq);
        _mm256_storeu_si256((__m256i *)(out_seq + p), ob);
        _mm256_storeu_si256((__m256i *)(out_qual + p), _mm256_add_epi8(oq, v_33));
    }
    for (; p < frag_end; ++p) {
        uint8_t b1 = s1[p];
        uint8_t b2 = s2_rc[p + offset2];
        uint8_t c1 = q1[p];
        uint8_t c2 = q2_rev[p + offset2];
        uint8_t ob, oq;
        if (b1 == b2) {
            ob = b1;
            if (b1 == 'N') {
                oq = 0;
            } else {
                uint8_t hi = (c1 >= c2) ? c1 : c2;
                uint8_t lo = (c1 >= c2) ? c2 : c1;
                uint32_t q = (uint32_t)hi + ((uint32_t)lo >> 2);
                if (q > maxq) q = maxq;
                if (q < 2) q = 2;
                oq = (uint8_t)q;
            }
        } else if (b1 == 'N') {
            ob = b2; oq = c2;
        } else if (b2 == 'N') {
            ob = b1; oq = c1;
        } else if (c1 > c2) {
            ob = b1; oq = (uint8_t)(c1 - c2);
        } else if (c2 > c1) {
            ob = b2; oq = (uint8_t)(c2 - c1);
        } else {
            ob = 'N'; oq = 0;
        }
        out_seq[p] = ob;
        out_qual[p] = (uint8_t)(oq + 33);
    }

    p = frag_end;
    for (; p + 32 <= insert_size; p += 32) {
        _mm256_storeu_si256((__m256i *)(out_seq + p), _mm256_loadu_si256((const __m256i *)(s2_rc + p + offset2)));
        __m256i vq = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(q2_rev + p + offset2)), v_33);
        _mm256_storeu_si256((__m256i *)(out_qual + p), vq);
    }
    for (; p < insert_size; ++p) {
        out_seq[p] = s2_rc[p + offset2];
        out_qual[p] = (uint8_t)(q2_rev[p + offset2] + 33);
    }
}

int bbmerge_has_low_qual_avx2(const uint8_t *qual, size_t len, uint8_t thresh) {
    const __m256i vt = _mm256_set1_epi8((char)thresh);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(qual + i));
        /* Qualities are in [0, 41], so signed cmpgt works identically to unsigned */
        if (_mm256_movemask_epi8(_mm256_cmpgt_epi8(vt, v)) != 0) return 1;
    }
    for (; i < len; ++i) {
        if (qual[i] < thresh) return 1;
    }
    return 0;
}
