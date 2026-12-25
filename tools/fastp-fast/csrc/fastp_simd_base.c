#include "fastp_simd.h"

static const uint8_t FP_BASE_LUT[256] = {
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,0,4,2,4,4,4,3,4,4,4,4,4,4,4,4, 4,4,4,4,1,4,4,4,4,4,4,4,4,4,4,4,
    4,0,4,2,4,4,4,3,4,4,4,4,4,4,4,4, 4,4,4,4,1,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4
};

void fp_accum_cycle_kmer(const uint8_t * restrict seq, const uint8_t * restrict qual, size_t len,
                         uint32_t * restrict cycle_base, uint32_t * restrict cycle_qual,
                         uint32_t * restrict kmer_count) {
    uint32_t code = 0;
    uint32_t valid = 0;
    uint32_t * restrict cb = cycle_base;
    uint32_t * restrict cq = cycle_qual;
    for (size_t i = 0; i < len; i++, cb += 5, cq += 5) {
        uint32_t bi = FP_BASE_LUT[seq[i]];
        uint8_t qr = qual[i];
        uint32_t q = (qr >= 33u) ? (uint32_t)(qr - 33u) : 0u;
        cb[bi] += 1u;
        cq[4] += q;
        if (__builtin_expect(bi < 4u, 1)) {
            cq[bi] += q;
            code = ((code << 2) | bi) & 0x3FFu;
            valid++;
            if (__builtin_expect(valid >= 5u, 1)) {
                kmer_count[code] += 1u;
            }
        } else {
            valid = 0;
        }
    }
}

void fp_scan_read_metrics_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                                 uint8_t qual_cutoff, int need_complexity,
                                 FpReadMetrics *out) {
    uint32_t q20 = 0, q30 = 0, gc = 0, nb = 0, lowq = 0, qsum = 0, cdiff = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t b = seq[i] | 0x20u;
        uint8_t q = qual[i];
        if (b == 'g' || b == 'c') gc++;
        else if (b == 'n') nb++;
        if (q >= 53u) {
            q20++;
            if (q >= 63u) q30++;
        }
        if (q < qual_cutoff) lowq++;
        if (q >= 33u) qsum += (uint32_t)(q - 33u);
    }
    if (need_complexity && len > 1) {
        for (size_t i = 0; i + 1 < len; i++) {
            cdiff += (uint32_t)(seq[i] != seq[i + 1]);
        }
    }
    out->q20_bases = q20;
    out->q30_bases = q30;
    out->gc_bases = gc;
    out->n_bases = nb;
    out->low_qual_bases = lowq;
    out->qual_sum = qsum;
    out->complexity_diffs = cdiff;
}

void fp_phred64_to_33_scalar(uint8_t *qual, size_t len) {
    for (size_t i = 0; i < len; i++) {
        uint8_t q = qual[i];
        qual[i] = (q >= 64u) ? (uint8_t)(q - 31u) : 33u;
    }
}

uint8_t fp_min_qual_scalar(const uint8_t *qual, size_t len) {
    uint8_t m = 255u;
    for (size_t i = 0; i < len; i++) {
        if (qual[i] < m) m = qual[i];
    }
    return m;
}

static inline uint8_t comp_base(uint8_t b) {
    switch (b) {
        case 'A': return 'T';
        case 'T': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'a': return 't';
        case 't': return 'a';
        case 'c': return 'g';
        case 'g': return 'c';
        default:  return b;
    }
}

void fp_revcomp_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; i++) {
        dst[i] = comp_base(src[len - 1 - i]);
    }
}

int fp_overlap_pe_scalar(const uint8_t *r1, size_t len1,
                         const uint8_t *rc2, size_t len2,
                         int overlap_require, int diff_limit, int diff_percent_limit,
                         int *out_offset, int *out_overlap_len, int *out_diff) {
    int l1 = (int)len1;
    int l2 = (int)len2;

    /* Positive and zero offsets: r1[offset..] vs rc2[0..] */
    const int complete_compare_require = 50;
    for (int offset = 0; offset < l1 - overlap_require; offset++) {
        int ov = l1 - offset;
        if (ov > l2) ov = l2;
        if (ov <= overlap_require) break;
        int cur_limit = (ov * diff_percent_limit) / 100;
        if (diff_limit < cur_limit) cur_limit = diff_limit;

        int cmp_len = ov < complete_compare_require ? ov : complete_compare_require;
        int diff = 0;
        const uint8_t *p1 = r1 + offset;
        for (int i = 0; i < cmp_len; i++) {
            if (p1[i] != rc2[i]) {
                diff++;
                if (diff > cur_limit) break;
            }
        }
        if (diff <= cur_limit) {
            *out_offset = offset;
            *out_overlap_len = ov;
            *out_diff = diff;
            return 1;
        }
    }

    /* Negative offsets (read-through): r1[0..] vs rc2[-offset..] */
    for (int offset = -1; offset > -(l2 - overlap_require); offset--) {
        int ov = l2 + offset;
        if (ov > l1) ov = l1;
        if (ov <= overlap_require) break;
        int cur_limit = (ov * diff_percent_limit) / 100;
        if (diff_limit < cur_limit) cur_limit = diff_limit;

        int cmp_len = ov < complete_compare_require ? ov : complete_compare_require;
        int diff = 0;
        const uint8_t *p2 = rc2 - offset;
        for (int i = 0; i < cmp_len; i++) {
            if (r1[i] != p2[i]) {
                diff++;
                if (diff > cur_limit) break;
            }
        }
        if (diff <= cur_limit) {
            *out_offset = offset;
            *out_overlap_len = ov;
            *out_diff = diff;
            return 1;
        }
    }

    return 0;
}

ptrdiff_t fp_find_adapter_se_scalar(const uint8_t *seq, size_t rlen,
                                    const uint8_t *adap, size_t alen,
                                    int allow_one_mm_for_each, int max_mm) {
    if (alen == 0 || rlen <= 4) return -1;
    const size_t match_req = 4;
    size_t max_pos = rlen - match_req; /* exclusive: cmplen >= 5 */
    for (size_t pos = 0; pos < max_pos; pos++) {
        size_t cmplen = rlen - pos;
        if (cmplen > alen) cmplen = alen;
        int allowed = (allow_one_mm_for_each > 0) ? (int)(cmplen / (size_t)allow_one_mm_for_each) : 0;
        if (max_mm >= 0 && allowed > max_mm) allowed = max_mm;

        int mm = 0;
        const uint8_t *p = seq + pos;
        for (size_t i = 0; i < cmplen; i++) {
            if (p[i] != adap[i]) {
                mm++;
                if (mm > allowed) break;
            }
        }
        if (mm <= allowed) {
            return (ptrdiff_t)pos;
        }
    }
    return -1;
}
