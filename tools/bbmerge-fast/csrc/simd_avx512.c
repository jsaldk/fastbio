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

int bbmerge_sanitize_r1_avx512(const uint8_t *seq_in, const uint8_t *qual_in,
                               uint8_t *seq_out, uint8_t *qual_out, size_t len) {
    const __m512i v_case = _mm512_set1_epi8((char)0xDF);
    const __m512i v_A = _mm512_set1_epi8('A');
    const __m512i v_C = _mm512_set1_epi8('C');
    const __m512i v_G = _mm512_set1_epi8('G');
    const __m512i v_T = _mm512_set1_epi8('T');
    const __m512i v_U = _mm512_set1_epi8('U');
    const __m512i v_N = _mm512_set1_epi8('N');
    const __m512i v_33 = _mm512_set1_epi8(33);
    const __m512i v_2 = _mm512_set1_epi8(2);
    const __m512i v_41 = _mm512_set1_epi8(41);

    int has_n = 0;
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i s = _mm512_loadu_si512((const void *)(seq_in + i));
        __m512i up = _mm512_and_si512(s, v_case);
        __mmask64 is_u = _mm512_cmpeq_epi8_mask(up, v_U);
        up = _mm512_mask_mov_epi8(up, is_u, v_T);

        __mmask64 valid = _mm512_cmpeq_epi8_mask(up, v_A) |
                          _mm512_cmpeq_epi8_mask(up, v_C) |
                          _mm512_cmpeq_epi8_mask(up, v_G) |
                          _mm512_cmpeq_epi8_mask(up, v_T);
        has_n |= (valid != UINT64_MAX);
        __m512i b = _mm512_mask_mov_epi8(v_N, valid, up);
        _mm512_storeu_si512((void *)(seq_out + i), b);

        __m512i qr = _mm512_loadu_si512((const void *)(qual_in + i));
        __m512i q = _mm512_subs_epu8(qr, v_33);
        q = _mm512_max_epu8(q, v_2);
        q = _mm512_min_epu8(q, v_41);
        q = _mm512_maskz_mov_epi8(valid, q);
        _mm512_storeu_si512((void *)(qual_out + i), q);
    }
    for (; i < len; ++i) {
        uint8_t b = norm_base_tail(seq_in[i]);
        has_n |= (b == 'N');
        seq_out[i] = b;
        qual_out[i] = clamp_q_tail(qual_in[i], b);
    }
    return has_n;
}

int bbmerge_revcomp_sanitize_r2_avx512(const uint8_t *seq_in, const uint8_t *qual_in,
                                       uint8_t *seq_out, uint8_t *qual_out, size_t len) {
    /* Use 32-byte lane reversal via AVX2-compatible path (fast & no VBMI needed) */
    return bbmerge_revcomp_sanitize_r2_avx2(seq_in, qual_in, seq_out, qual_out, len);
}

static inline int has_any_n_avx512(const uint8_t *s, size_t len) {
    const __m512i v_N = _mm512_set1_epi8('N');
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(s + i));
        if (_mm512_cmpeq_epi8_mask(v, v_N) != 0) return 1;
    }
    for (; i < len; ++i) {
        if (s[i] == 'N') return 1;
    }
    return 0;
}

static inline int32_t count_bad_tail_avx512(const uint8_t *a, const uint8_t *b,
                                            int32_t ov, int32_t max_bad_allow,
                                            int32_t bad, int32_t i) {
    for (; i + 64 <= ov; i += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __mmask64 neq = _mm512_cmpneq_epi8_mask(va, vb);
        bad += __builtin_popcountll((unsigned long long)neq);
        if (bad > max_bad_allow) return -1;
    }
    if (i < ov) {
        __mmask64 tail = (1ULL << (unsigned)(ov - i)) - 1ULL;
        __m512i va = _mm512_maskz_loadu_epi8(tail, (const void *)(a + i));
        __m512i vb = _mm512_maskz_loadu_epi8(tail, (const void *)(b + i));
        __mmask64 neq = _mm512_mask_cmpneq_epi8_mask(tail, va, vb);
        bad += __builtin_popcountll((unsigned long long)neq);
        if (bad > max_bad_allow) return -1;
    }
    return bad;
}

static inline int32_t count_bad_early_avx512(const uint8_t *a, const uint8_t *b,
                                             int32_t ov, int32_t max_bad_allow) {
    return count_bad_tail_avx512(a, b, ov, max_bad_allow, 0, 0);
}

void bbmerge_scan_overlaps_ratio_avx512(const uint8_t *s1, size_t len1,
                                        const uint8_t *s2_rc, size_t len2,
                                        int32_t min_insert, int32_t max_insert,
                                        int32_t min_overlap0,
                                        float max_ratio, float ratio_margin,
                                        float ratio_offset, float bad_weight,
                                        int know_no_n,
                                        BbmergeOverlapResult *out) {
    int any_n = know_no_n ? 0 : (has_any_n_avx512(s1, len1) || has_any_n_avx512(s2_rc, len2));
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
    if (max_insert >= split && l2 >= 64) {
        __m512i vb0 = _mm512_loadu_si512((const void *)s2_rc);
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
            if (ov >= 64) {
                __m512i va0 = _mm512_loadu_si512((const void *)a);
                __mmask64 neq = _mm512_cmpneq_epi8_mask(va0, vb0);
                int32_t b0 = __builtin_popcountll((unsigned long long)neq);
                if (b0 > max_bad_allow) continue;
                bad = count_bad_tail_avx512(a, s2_rc, ov, max_bad_allow, b0, 64);
            } else {
                bad = count_bad_early_avx512(a, s2_rc, ov, max_bad_allow);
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
            int32_t bad = count_bad_early_avx512(a, s2_rc, ov, max_bad_allow);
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
    if (hi2 >= min_insert && l1 >= 64) {
        __m512i va0 = _mm512_loadu_si512((const void *)s1);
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
            if (ov >= 64) {
                __m512i vb0 = _mm512_loadu_si512((const void *)b);
                __mmask64 neq = _mm512_cmpneq_epi8_mask(va0, vb0);
                int32_t b0 = __builtin_popcountll((unsigned long long)neq);
                if (b0 > max_bad_allow) continue;
                bad = count_bad_tail_avx512(s1, b, ov, max_bad_allow, b0, 64);
            } else {
                bad = count_bad_early_avx512(s1, b, ov, max_bad_allow);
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
            int32_t bad = count_bad_early_avx512(s1, b, ov, max_bad_allow);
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
                int32_t bad = count_bad_early_avx512(a, b, ov, max_bad_allow);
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

void bbmerge_scan_overlaps_flat_avx512(const uint8_t *s1, size_t len1,
                                       const uint8_t *s2_rc, size_t len2,
                                       int32_t min_insert, int32_t max_insert,
                                       int32_t min_overlap0,
                                       int32_t max_bad_cap,
                                       int know_no_n,
                                       BbmergeOverlapResult *out) {
    int any_n = know_no_n ? 0 : (has_any_n_avx512(s1, len1) || has_any_n_avx512(s2_rc, len2));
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
        for (; i + 64 <= ov; i += 64) {
            __m512i va = _mm512_loadu_si512((const void *)(a + i));
            __m512i vb = _mm512_loadu_si512((const void *)(b + i));
            __mmask64 neq = _mm512_cmpneq_epi8_mask(va, vb);
            bad += __builtin_popcountll((unsigned long long)neq);
            if (bad > limit) {
                aborted = 1;
                break;
            }
        }
        if (aborted) continue;
        if (i < ov) {
            __mmask64 tail = (1ULL << (unsigned)(ov - i)) - 1ULL;
            __m512i va = _mm512_maskz_loadu_epi8(tail, (const void *)(a + i));
            __m512i vb = _mm512_maskz_loadu_epi8(tail, (const void *)(b + i));
            __mmask64 neq = _mm512_mask_cmpneq_epi8_mask(tail, va, vb);
            bad += __builtin_popcountll((unsigned long long)neq);
            if (bad > limit) continue;
        }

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

void bbmerge_consensus_merge_avx512(const uint8_t *s1, const uint8_t *q1, size_t len1,
                                    const uint8_t *s2_rc, const uint8_t *q2_rev, size_t len2,
                                    int32_t insert_size, uint8_t maxq,
                                    uint8_t *out_seq, uint8_t *out_qual) {
    int32_t l1 = (int32_t)len1;
    int32_t l2 = (int32_t)len2;
    int32_t frag_start = (insert_size > l2) ? (insert_size - l2) : 0;
    int32_t frag_end = (insert_size < l1) ? insert_size : l1;
    int32_t offset2 = l2 - insert_size;
    const __m512i v_33 = _mm512_set1_epi8(33);
    const __m512i v_N = _mm512_set1_epi8('N');
    const __m512i v_2 = _mm512_set1_epi8(2);
    const __m512i v_maxq = _mm512_set1_epi8((char)maxq);
    const __m512i v_mask3f = _mm512_set1_epi8(0x3F);

    int32_t p = 0;
    for (; p + 64 <= frag_start; p += 64) {
        _mm512_storeu_si512((void *)(out_seq + p), _mm512_loadu_si512((const void *)(s1 + p)));
        _mm512_storeu_si512((void *)(out_qual + p),
                            _mm512_add_epi8(_mm512_loadu_si512((const void *)(q1 + p)), v_33));
    }
    for (; p < frag_start; ++p) {
        out_seq[p] = s1[p];
        out_qual[p] = (uint8_t)(q1[p] + 33);
    }

    p = frag_start;
    for (; p + 64 <= frag_end; p += 64) {
        __m512i b1 = _mm512_loadu_si512((const void *)(s1 + p));
        __m512i b2 = _mm512_loadu_si512((const void *)(s2_rc + p + offset2));
        __m512i c1 = _mm512_loadu_si512((const void *)(q1 + p));
        __m512i c2 = _mm512_loadu_si512((const void *)(q2_rev + p + offset2));

        __mmask64 eq = _mm512_cmpeq_epi8_mask(b1, b2);
        __mmask64 n1 = _mm512_cmpeq_epi8_mask(b1, v_N);
        __mmask64 n2 = _mm512_cmpeq_epi8_mask(b2, v_N);

        __m512i hi = _mm512_max_epu8(c1, c2);
        __m512i lo = _mm512_min_epu8(c1, c2);
        __m512i lo_div4 = _mm512_and_si512(_mm512_srli_epi16(lo, 2), v_mask3f);
        __m512i mq = _mm512_adds_epu8(hi, lo_div4);
        mq = _mm512_max_epu8(mq, v_2);
        mq = _mm512_min_epu8(mq, v_maxq);
        mq = _mm512_maskz_mov_epi8(~n1, mq);

        __mmask64 c1_gt_c2 = _mm512_cmpgt_epi8_mask(c1, c2);
        __mmask64 c2_gt_c1 = _mm512_cmpgt_epi8_mask(c2, c1);
        __m512i mm_b = _mm512_mask_mov_epi8(v_N, c1_gt_c2, b1);
        mm_b = _mm512_mask_mov_epi8(mm_b, c2_gt_c1, b2);
        __m512i mm_q = _mm512_maskz_sub_epi8(c1_gt_c2, c1, c2);
        mm_q = _mm512_mask_sub_epi8(mm_q, c2_gt_c1, c2, c1);

        mm_b = _mm512_mask_mov_epi8(mm_b, n1, b2);
        mm_q = _mm512_mask_mov_epi8(mm_q, n1, c2);
        mm_b = _mm512_mask_mov_epi8(mm_b, n2, b1);
        mm_q = _mm512_mask_mov_epi8(mm_q, n2, c1);

        __m512i ob = _mm512_mask_mov_epi8(mm_b, eq, b1);
        __m512i oq = _mm512_mask_mov_epi8(mm_q, eq, mq);
        _mm512_storeu_si512((void *)(out_seq + p), ob);
        _mm512_storeu_si512((void *)(out_qual + p), _mm512_add_epi8(oq, v_33));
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
    for (; p + 64 <= insert_size; p += 64) {
        _mm512_storeu_si512((void *)(out_seq + p),
                            _mm512_loadu_si512((const void *)(s2_rc + p + offset2)));
        _mm512_storeu_si512((void *)(out_qual + p),
                            _mm512_add_epi8(_mm512_loadu_si512((const void *)(q2_rev + p + offset2)), v_33));
    }
    for (; p < insert_size; ++p) {
        out_seq[p] = s2_rc[p + offset2];
        out_qual[p] = (uint8_t)(q2_rev[p + offset2] + 33);
    }
}

int bbmerge_has_low_qual_avx512(const uint8_t *qual, size_t len, uint8_t thresh) {
    const __m512i vt = _mm512_set1_epi8((char)thresh);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(qual + i));
        if (_mm512_cmpgt_epi8_mask(vt, v) != 0) return 1;
    }
    for (; i < len; ++i) {
        if (qual[i] < thresh) return 1;
    }
    return 0;
}
