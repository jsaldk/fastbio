#include "simd_kernels.h"
#include <math.h>

static inline uint8_t norm_base(uint8_t c) {
    switch (c) {
        case 'A': case 'a': return 'A';
        case 'C': case 'c': return 'C';
        case 'G': case 'g': return 'G';
        case 'T': case 't': case 'U': case 'u': return 'T';
        default: return 'N';
    }
}

static inline uint8_t comp_base(uint8_t c) {
    switch (c) {
        case 'A': case 'a': return 'T';
        case 'C': case 'c': return 'G';
        case 'G': case 'g': return 'C';
        case 'T': case 't': case 'U': case 'u': return 'A';
        default: return 'N';
    }
}

static inline uint8_t clamp_q(uint8_t raw_ascii, uint8_t base) {
    if (base == 'N') {
        return 0;
    }
    int q = (int)raw_ascii - 33;
    if (q < 2) return 2;
    if (q > 41) return 41;
    return (uint8_t)q;
}

int bbmerge_sanitize_r1_scalar(const uint8_t *seq_in, const uint8_t *qual_in,
                               uint8_t *seq_out, uint8_t *qual_out, size_t len) {
    int has_n = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = norm_base(seq_in[i]);
        has_n |= (b == 'N');
        seq_out[i] = b;
        qual_out[i] = clamp_q(qual_in[i], b);
    }
    return has_n;
}

int bbmerge_revcomp_sanitize_r2_scalar(const uint8_t *seq_in, const uint8_t *qual_in,
                                       uint8_t *seq_out, uint8_t *qual_out, size_t len) {
    int has_n = 0;
    for (size_t i = 0; i < len; ++i) {
        size_t j = len - 1 - i;
        uint8_t b = comp_base(seq_in[j]);
        has_n |= (b == 'N');
        seq_out[i] = b;
        qual_out[i] = clamp_q(qual_in[j], b);
    }
    return has_n;
}

void bbmerge_scan_overlaps_ratio_scalar(const uint8_t *s1, size_t len1,
                                        const uint8_t *s2_rc, size_t len2,
                                        int32_t min_insert, int32_t max_insert,
                                        int32_t min_overlap0,
                                        float max_ratio, float ratio_margin,
                                        float ratio_offset, float bad_weight,
                                        BbmergeOverlapResult *out) {
    int32_t l1 = (int32_t)len1;
    int32_t l2 = (int32_t)len2;
    float best_ratio = 1e9f;
    float second_ratio = 1e9f;
    int32_t best_insert = -1;
    int32_t second_insert = -1;
    int32_t best_bad = 0;
    int32_t best_good = 0;
    int32_t best_n = 0;
    int32_t second_bad = 0;
    int32_t second_good = 0;

    float inv_bw = 1.0f / bad_weight;

    /* Pass 1: tight cap = min(second_ratio, max_ratio) */
    for (int32_t ins = max_insert; ins >= min_insert; --ins) {
        int32_t frag_start = (ins > l2) ? (ins - l2) : 0;
        int32_t frag_end = (ins < l1) ? ins : l1;
        int32_t ov = frag_end - frag_start;
        if (ov < min_overlap0) continue;

        const uint8_t *a = s1 + frag_start;
        const uint8_t *b = s2_rc + (frag_start + l2 - ins);

        float cur_cap = (second_ratio < max_ratio) ? second_ratio : max_ratio;
        float thresh = (cur_cap * (float)ov - ratio_offset) * inv_bw + 1e-4f;
        int32_t max_bad_allow = (thresh < 0.0f) ? -1 : ((int32_t)thresh);
        if (max_bad_allow < 0) continue;

        int32_t bad = 0;
        int32_t good = 0;
        int32_t ncnt = 0;
        int32_t i = 0;
        for (; i < ov; ++i) {
            uint8_t ca = a[i];
            uint8_t cb = b[i];
            if (ca == 'N' || cb == 'N') {
                ++ncnt;
                if (ca != cb) {
                    ++bad;
                    if (bad > max_bad_allow) break;
                }
            } else if (ca == cb) {
                ++good;
            } else {
                ++bad;
                if (bad > max_bad_allow) break;
            }
        }
        if (i < ov) continue;

        int32_t eff_ov = good + bad;
        if (eff_ov < min_overlap0) continue;

        float ratio = ((float)bad * bad_weight + ratio_offset) / (float)eff_ov;
        if (ratio > max_ratio) continue;
        if (ratio < best_ratio) {
            second_ratio = best_ratio;
            second_bad = best_bad;
            second_good = best_good;
            second_insert = best_insert;

            best_ratio = ratio;
            best_bad = bad;
            best_good = good;
            best_n = ncnt;
            best_insert = ins;
        } else if (ratio < second_ratio) {
            second_ratio = ratio;
            second_bad = bad;
            second_good = good;
            second_insert = ins;
        }
    }

    /* Pass 2: ONLY if a valid best was found, no second <= max_ratio, and margin_cap > max_ratio */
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

                const uint8_t *a = s1 + frag_start;
                const uint8_t *b = s2_rc + (frag_start + l2 - ins);

                float thresh = (margin_cap * (float)ov - ratio_offset) * inv_bw + 1e-4f;
                int32_t max_bad_allow = (thresh < 0.0f) ? -1 : ((int32_t)thresh);
                if (max_bad_allow < 0) continue;

                int32_t bad = 0;
                int32_t good = 0;
                int32_t i = 0;
                for (; i < ov; ++i) {
                    uint8_t ca = a[i];
                    uint8_t cb = b[i];
                    if (ca == 'N' || cb == 'N') {
                        if (ca != cb) {
                            ++bad;
                            if (bad > max_bad_allow) break;
                        }
                    } else if (ca == cb) {
                        ++good;
                    } else {
                        ++bad;
                        if (bad > max_bad_allow) break;
                    }
                }
                if (i < ov) continue;

                int32_t eff_ov = good + bad;
                if (eff_ov < min_overlap0) continue;
                float ratio = ((float)bad * bad_weight + ratio_offset) / (float)eff_ov;
                if (ratio < margin_cap) {
                    second_ratio = ratio;
                    second_bad = bad;
                    second_good = good;
                    second_insert = ins;
                    break; /* Any single competitor < best*margin is already ambiguous */
                }
            }
        }
    }

    out->best_insert = best_insert;
    out->best_bad = best_bad;
    out->best_good = best_good;
    out->best_n = best_n;
    out->best_ratio = best_ratio;
    out->second_ratio = second_ratio;
    out->second_bad = second_bad;
    out->second_good = second_good;
    out->second_insert = second_insert;
}

void bbmerge_scan_overlaps_flat_scalar(const uint8_t *s1, size_t len1,
                                       const uint8_t *s2_rc, size_t len2,
                                       int32_t min_insert, int32_t max_insert,
                                       int32_t min_overlap0,
                                       int32_t max_bad_cap,
                                       BbmergeOverlapResult *out) {
    int32_t l1 = (int32_t)len1;
    int32_t l2 = (int32_t)len2;
    int32_t best_bad = max_bad_cap + 1;
    int32_t second_bad = max_bad_cap + 1;
    int32_t best_insert = -1;
    int32_t second_insert = -1;
    int32_t best_good = 0;
    int32_t best_n = 0;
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
        int32_t good = 0;
        int32_t ncnt = 0;
        int32_t i = 0;
        for (; i < ov; ++i) {
            uint8_t ca = a[i];
            uint8_t cb = b[i];
            if (ca == 'N' || cb == 'N') {
                ++ncnt;
            } else if (ca == cb) {
                ++good;
            } else {
                ++bad;
                if (bad > limit) break;
            }
        }
        if (i < ov) continue;

        if (good + bad < min_overlap0) continue;

        if (bad < best_bad || (bad == best_bad && good > best_good)) {
            second_bad = best_bad;
            second_good = best_good;
            second_insert = best_insert;

            best_bad = bad;
            best_good = good;
            best_n = ncnt;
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
    out->best_n = best_n;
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

void bbmerge_consensus_merge_scalar(const uint8_t *s1, const uint8_t *q1, size_t len1,
                                    const uint8_t *s2_rc, const uint8_t *q2_rev, size_t len2,
                                    int32_t insert_size, uint8_t maxq,
                                    uint8_t *out_seq, uint8_t *out_qual) {
    int32_t l1 = (int32_t)len1;
    int32_t l2 = (int32_t)len2;
    int32_t frag_start = (insert_size > l2) ? (insert_size - l2) : 0;
    int32_t frag_end = (insert_size < l1) ? insert_size : l1;

    /* Prefix from R1 only */
    for (int32_t p = 0; p < frag_start; ++p) {
        out_seq[p] = s1[p];
        out_qual[p] = (uint8_t)(q1[p] + 33);
    }

    /* Overlap consensus */
    int32_t offset2 = l2 - insert_size;
    for (int32_t p = frag_start; p < frag_end; ++p) {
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
            ob = b2;
            oq = c2;
        } else if (b2 == 'N') {
            ob = b1;
            oq = c1;
        } else if (c1 > c2) {
            ob = b1;
            oq = (uint8_t)(c1 - c2);
        } else if (c2 > c1) {
            ob = b2;
            oq = (uint8_t)(c2 - c1);
        } else {
            ob = 'N';
            oq = 0;
        }
        out_seq[p] = ob;
        out_qual[p] = (uint8_t)(oq + 33);
    }

    /* Suffix from R2_rc only */
    for (int32_t p = frag_end; p < insert_size; ++p) {
        out_seq[p] = s2_rc[p + offset2];
        out_qual[p] = (uint8_t)(q2_rev[p + offset2] + 33);
    }
}

int bbmerge_has_low_qual_scalar(const uint8_t *qual, size_t len, uint8_t thresh) {
    for (size_t i = 0; i < len; ++i) {
        if (qual[i] < thresh) return 1;
    }
    return 0;
}
