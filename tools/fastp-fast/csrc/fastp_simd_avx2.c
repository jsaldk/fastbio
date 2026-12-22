#include "fastp_simd.h"
#include <immintrin.h>

static inline uint32_t hsum_epi64_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi64(lo, hi);
    __m128i s2 = _mm_add_epi64(s, _mm_srli_si128(s, 8));
    return (uint32_t)_mm_cvtsi128_si64(s2);
}

void fp_scan_read_metrics_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                               uint8_t qual_cutoff, int need_complexity,
                               FpReadMetrics *out) {
    uint32_t q20 = 0, q30 = 0, gc = 0, nb = 0, lowq = 0, qsum = 0, cdiff = 0;
    const __m256i v20 = _mm256_set1_epi8(0x20);
    const __m256i vg = _mm256_set1_epi8('g');
    const __m256i vc = _mm256_set1_epi8('c');
    const __m256i vn = _mm256_set1_epi8('n');
    const __m256i v53 = _mm256_set1_epi8(53);
    const __m256i v63 = _mm256_set1_epi8(63);
    const __m256i v33 = _mm256_set1_epi8(33);
    const __m256i vcut = _mm256_set1_epi8((char)qual_cutoff);
    const __m256i vzero = _mm256_setzero_si256();
    __m256i vqsum = _mm256_setzero_si256();

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i vs = _mm256_loadu_si256((const __m256i *)(seq + i));
        __m256i vq = _mm256_loadu_si256((const __m256i *)(qual + i));

        __m256i vsl = _mm256_or_si256(vs, v20);
        __m256i m_gc = _mm256_or_si256(_mm256_cmpeq_epi8(vsl, vg),
                                       _mm256_cmpeq_epi8(vsl, vc));
        __m256i m_n = _mm256_cmpeq_epi8(vsl, vn);
        gc += (uint32_t)__builtin_popcount((uint32_t)_mm256_movemask_epi8(m_gc));
        nb += (uint32_t)__builtin_popcount((uint32_t)_mm256_movemask_epi8(m_n));

        __m256i m_q20 = _mm256_cmpeq_epi8(_mm256_max_epu8(vq, v53), vq);
        __m256i m_q30 = _mm256_cmpeq_epi8(_mm256_max_epu8(vq, v63), vq);
        __m256i m_ge_cut = _mm256_cmpeq_epi8(_mm256_max_epu8(vq, vcut), vq);
        q20 += (uint32_t)__builtin_popcount((uint32_t)_mm256_movemask_epi8(m_q20));
        q30 += (uint32_t)__builtin_popcount((uint32_t)_mm256_movemask_epi8(m_q30));
        lowq += (uint32_t)__builtin_popcount(~(uint32_t)_mm256_movemask_epi8(m_ge_cut));

        __m256i vq_sub = _mm256_subs_epu8(vq, v33);
        vqsum = _mm256_add_epi64(vqsum, _mm256_sad_epu8(vq_sub, vzero));
    }
    qsum = hsum_epi64_avx2(vqsum);

    for (; i < len; i++) {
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
        size_t j = 0;
        size_t pairs = len - 1;
        for (; j + 32 <= pairs; j += 32) {
            __m256i a = _mm256_loadu_si256((const __m256i *)(seq + j));
            __m256i b = _mm256_loadu_si256((const __m256i *)(seq + j + 1));
            uint32_t eq = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b));
            cdiff += (uint32_t)__builtin_popcount(~eq);
        }
        for (; j < pairs; j++) {
            cdiff += (uint32_t)(seq[j] != seq[j + 1]);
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

void fp_phred64_to_33_avx2(uint8_t *qual, size_t len) {
    const __m256i v31 = _mm256_set1_epi8(31);
    const __m256i v33 = _mm256_set1_epi8(33);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i vq = _mm256_loadu_si256((const __m256i *)(qual + i));
        __m256i res = _mm256_max_epu8(_mm256_subs_epu8(vq, v31), v33);
        _mm256_storeu_si256((__m256i *)(qual + i), res);
    }
    for (; i < len; i++) {
        uint8_t q = qual[i];
        qual[i] = (q >= 64u) ? (uint8_t)(q - 31u) : 33u;
    }
}

uint8_t fp_min_qual_avx2(const uint8_t *qual, size_t len) {
    __m256i vmin = _mm256_set1_epi8((char)0xFF);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i vq = _mm256_loadu_si256((const __m256i *)(qual + i));
        vmin = _mm256_min_epu8(vmin, vq);
    }
    __m128i lo = _mm256_castsi256_si128(vmin);
    __m128i hi = _mm256_extracti128_si256(vmin, 1);
    __m128i m = _mm_min_epu8(lo, hi);
    m = _mm_min_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_min_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_min_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_min_epu8(m, _mm_srli_si128(m, 1));
    uint8_t res = (uint8_t)_mm_cvtsi128_si32(m);
    for (; i < len; i++) {
        if (qual[i] < res) res = qual[i];
    }
    return res;
}

void fp_revcomp_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i vrev = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
    );
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i v20 = _mm256_set1_epi8(0x20);
    const __m256i vzero = _mm256_setzero_si256();

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + len - 32 - i));
        /* Reverse 32 bytes: reverse each 16-byte lane then swap lanes */
        __m256i r = _mm256_shuffle_epi8(v, vrev);
        r = _mm256_permute2x128_si256(r, r, 0x01);

        /* Fast uppercase path (check if any byte has bit 0x20 set) */
        if (_mm256_testz_si256(r, v20)) {
            __m256i out = r;
            out = _mm256_blendv_epi8(out, vT, _mm256_cmpeq_epi8(r, vA));
            out = _mm256_blendv_epi8(out, vA, _mm256_cmpeq_epi8(r, vT));
            out = _mm256_blendv_epi8(out, vG, _mm256_cmpeq_epi8(r, vC));
            out = _mm256_blendv_epi8(out, vC, _mm256_cmpeq_epi8(r, vG));
            _mm256_storeu_si256((__m256i *)(dst + i), out);
        } else {
            __m256i lo_bit = _mm256_and_si256(r, v20);
            __m256i up = _mm256_andnot_si256(v20, r);
            __m256i mA = _mm256_cmpeq_epi8(up, vA);
            __m256i mT = _mm256_cmpeq_epi8(up, vT);
            __m256i mC = _mm256_cmpeq_epi8(up, vC);
            __m256i mG = _mm256_cmpeq_epi8(up, vG);
            __m256i comp = vzero;
            comp = _mm256_blendv_epi8(comp, vT, mA);
            comp = _mm256_blendv_epi8(comp, vA, mT);
            comp = _mm256_blendv_epi8(comp, vG, mC);
            comp = _mm256_blendv_epi8(comp, vC, mG);
            __m256i any = _mm256_or_si256(_mm256_or_si256(mA, mT), _mm256_or_si256(mC, mG));
            __m256i out = _mm256_blendv_epi8(r, _mm256_or_si256(comp, lo_bit), any);
            _mm256_storeu_si256((__m256i *)(dst + i), out);
        }
    }
    if (i < len) {
        fp_revcomp_scalar(src, dst + i, len - i);
    }
}

static inline int count_mismatch_early_avx2(const uint8_t *a, const uint8_t *b,
                                            int ov, int limit) {
    int diff = 0;
    int i = 0;
    for (; i + 32 <= ov; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        uint32_t eq = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb));
        diff += __builtin_popcount(~eq);
        if (diff > limit) return diff;
    }
    if (i + 16 <= ov) {
        __m128i va = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(b + i));
        uint32_t eq = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb));
        diff += __builtin_popcount((~eq) & 0xFFFFu);
        if (diff > limit) return diff;
        i += 16;
    }
    for (; i < ov; i++) {
        if (a[i] != b[i]) {
            diff++;
            if (diff > limit) return diff;
        }
    }
    return diff;
}

int fp_overlap_pe_avx2(const uint8_t *r1, size_t len1,
                       const uint8_t *rc2, size_t len2,
                       int overlap_require, int diff_limit, int diff_percent_limit,
                       int *out_offset, int *out_overlap_len, int *out_diff) {
    int l1 = (int)len1;
    int l2 = (int)len2;
    const int complete_compare_require = 50;

    if (l1 <= overlap_require || l2 <= overlap_require) return 0;

    const int max_pos_off = l1 - overlap_require;
    const int max_neg_off = l2 - overlap_require;
    const int const_limit_ok = (overlap_require >= 30 && ((overlap_require + 1) * diff_percent_limit) / 100 >= diff_limit);

    /* Positive and zero offsets: r1[offset..] vs rc2[0..] */
    if (l2 >= 32 && l1 >= 32 && overlap_require >= 30) {
        const __m256i v_rc2_0 = _mm256_loadu_si256((const __m256i *)rc2);
        int offset = 0;
        if (const_limit_ok) {
            /* 4-way unrolled fast path: zero divisions, zero branches when rejecting! */
            int vec_end = max_pos_off;
            if (l1 - 32 + 1 < vec_end) vec_end = l1 - 32 + 1;
            for (; offset + 4 <= vec_end; offset += 4) {
                __m256i a0 = _mm256_loadu_si256((const __m256i *)(r1 + offset));
                __m256i a1 = _mm256_loadu_si256((const __m256i *)(r1 + offset + 1));
                __m256i a2 = _mm256_loadu_si256((const __m256i *)(r1 + offset + 2));
                __m256i a3 = _mm256_loadu_si256((const __m256i *)(r1 + offset + 3));
                int d0 = __builtin_popcount(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(a0, v_rc2_0)));
                int d1 = __builtin_popcount(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(a1, v_rc2_0)));
                int d2 = __builtin_popcount(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(a2, v_rc2_0)));
                int d3 = __builtin_popcount(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(a3, v_rc2_0)));
                if (__builtin_expect((d0 <= diff_limit) | (d1 <= diff_limit) | (d2 <= diff_limit) | (d3 <= diff_limit), 0)) {
                    int ds[4] = {d0, d1, d2, d3};
                    for (int k = 0; k < 4; k++) {
                        if (ds[k] <= diff_limit) {
                            int off = offset + k;
                            int ov = l1 - off;
                            if (ov > l2) ov = l2;
                            if (ov <= overlap_require) break;
                            int cmp_len = ov < complete_compare_require ? ov : complete_compare_require;
                            int diff = ds[k];
                            if (cmp_len > 32) {
                                diff += count_mismatch_early_avx2(r1 + off + 32, rc2 + 32, cmp_len - 32, diff_limit - diff);
                            }
                            if (diff <= diff_limit) {
                                *out_offset = off;
                                *out_overlap_len = ov;
                                *out_diff = diff;
                                return 1;
                            }
                        }
                    }
                }
            }
        }
        for (; offset < max_pos_off; offset++) {
            int ov = l1 - offset;
            if (ov > l2) ov = l2;
            if (ov <= overlap_require) break;
            int cur_limit = const_limit_ok ? diff_limit : ((ov * diff_percent_limit) / 100);
            if (diff_limit < cur_limit) cur_limit = diff_limit;
            int cmp_len = ov < complete_compare_require ? ov : complete_compare_require;
            int diff;
            if (cmp_len >= 32) {
                __m256i va = _mm256_loadu_si256((const __m256i *)(r1 + offset));
                diff = __builtin_popcount(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, v_rc2_0)));
                if (diff > cur_limit) continue;
                if (cmp_len > 32) {
                    diff += count_mismatch_early_avx2(r1 + offset + 32, rc2 + 32, cmp_len - 32, cur_limit - diff);
                }
            } else {
                diff = count_mismatch_early_avx2(r1 + offset, rc2, cmp_len, cur_limit);
            }
            if (diff <= cur_limit) {
                *out_offset = offset;
                *out_overlap_len = ov;
                *out_diff = diff;
                return 1;
            }
        }

        /* Negative offsets: r1[0..] vs rc2[-offset..] */
        const __m256i v_r1_0 = _mm256_loadu_si256((const __m256i *)r1);
        int neg = 1;
        if (const_limit_ok) {
            int vec_end = max_neg_off;
            if (l2 - 32 + 1 < vec_end) vec_end = l2 - 32 + 1;
            for (; neg + 4 <= vec_end; neg += 4) {
                __m256i b0 = _mm256_loadu_si256((const __m256i *)(rc2 + neg));
                __m256i b1 = _mm256_loadu_si256((const __m256i *)(rc2 + neg + 1));
                __m256i b2 = _mm256_loadu_si256((const __m256i *)(rc2 + neg + 2));
                __m256i b3 = _mm256_loadu_si256((const __m256i *)(rc2 + neg + 3));
                int d0 = __builtin_popcount(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v_r1_0, b0)));
                int d1 = __builtin_popcount(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v_r1_0, b1)));
                int d2 = __builtin_popcount(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v_r1_0, b2)));
                int d3 = __builtin_popcount(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v_r1_0, b3)));
                if (__builtin_expect((d0 <= diff_limit) | (d1 <= diff_limit) | (d2 <= diff_limit) | (d3 <= diff_limit), 0)) {
                    int ds[4] = {d0, d1, d2, d3};
                    for (int k = 0; k < 4; k++) {
                        if (ds[k] <= diff_limit) {
                            int n = neg + k;
                            int ov = l2 - n;
                            if (ov > l1) ov = l1;
                            if (ov <= overlap_require) break;
                            int cmp_len = ov < complete_compare_require ? ov : complete_compare_require;
                            int diff = ds[k];
                            if (cmp_len > 32) {
                                diff += count_mismatch_early_avx2(r1 + 32, rc2 + n + 32, cmp_len - 32, diff_limit - diff);
                            }
                            if (diff <= diff_limit) {
                                *out_offset = -n;
                                *out_overlap_len = ov;
                                *out_diff = diff;
                                return 1;
                            }
                        }
                    }
                }
            }
        }
        for (; neg < max_neg_off; neg++) {
            int ov = l2 - neg;
            if (ov > l1) ov = l1;
            if (ov <= overlap_require) break;
            int cur_limit = const_limit_ok ? diff_limit : ((ov * diff_percent_limit) / 100);
            if (diff_limit < cur_limit) cur_limit = diff_limit;
            int cmp_len = ov < complete_compare_require ? ov : complete_compare_require;
            int diff;
            if (cmp_len >= 32) {
                __m256i vb = _mm256_loadu_si256((const __m256i *)(rc2 + neg));
                diff = __builtin_popcount(~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v_r1_0, vb)));
                if (diff > cur_limit) continue;
                if (cmp_len > 32) {
                    diff += count_mismatch_early_avx2(r1 + 32, rc2 + neg + 32, cmp_len - 32, cur_limit - diff);
                }
            } else {
                diff = count_mismatch_early_avx2(r1, rc2 + neg, cmp_len, cur_limit);
            }
            if (diff <= cur_limit) {
                *out_offset = -neg;
                *out_overlap_len = ov;
                *out_diff = diff;
                return 1;
            }
        }
        return 0;
    }

    return fp_overlap_pe_scalar(r1, len1, rc2, len2, overlap_require, diff_limit, diff_percent_limit,
                                out_offset, out_overlap_len, out_diff);
}

static inline uint32_t load_u32_unaligned(const uint8_t *p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

ptrdiff_t fp_find_adapter_se_avx2(const uint8_t *seq, size_t rlen,
                                  const uint8_t *adap, size_t alen,
                                  int allow_one_mm_for_each, int max_mm) {
    if (alen == 0 || rlen <= 4) return -1;
    const size_t max_pos = rlen - 4; /* exclusive: cmplen >= 5 */

    size_t k = alen < 12 ? alen : 12;
    if (k >= 8 && rlen >= k + 32) {
        int max_allowed = (allow_one_mm_for_each > 0) ? (int)(alen / (size_t)allow_one_mm_for_each) : 0;
        if (max_mm >= 0 && max_allowed > max_mm) max_allowed = max_mm;
        if ((int)k > max_allowed) {
            int min_matches = (int)k - max_allowed;
            __m256i vthresh = _mm256_set1_epi8((char)(min_matches - 1));
            __m256i vadap[12];
            for (size_t j = 0; j < k; j++) {
                vadap[j] = _mm256_set1_epi8((char)adap[j]);
            }

            /* Cover ALL positions p in [0, rlen - k] via 32-byte AVX2 chunks (overlapping final chunk!) */
            size_t vec_end_exclusive = rlen - k + 1; /* every p < vec_end_exclusive has p + k <= rlen */
            if (vec_end_exclusive > max_pos) vec_end_exclusive = max_pos;

            size_t pos = 0;
            while (pos < vec_end_exclusive) {
                size_t chunk_pos = pos;
                size_t skip_bits = 0;
                if (chunk_pos + 31 + k > rlen) {
                    /* Overlap backward so load [chunk_pos .. chunk_pos + 31 + k] stays in bounds */
                    chunk_pos = rlen - k - 31;
                    skip_bits = pos - chunk_pos;
                }
                __m256i sum = _mm256_setzero_si256();
                for (size_t j = 0; j < k; j++) {
                    __m256i vs = _mm256_loadu_si256((const __m256i *)(seq + chunk_pos + j));
                    __m256i eq = _mm256_cmpeq_epi8(vs, vadap[j]);
                    sum = _mm256_sub_epi8(sum, eq);
                }
                uint32_t cand = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(sum, vthresh));
                if (skip_bits > 0) {
                    cand &= (~0u << skip_bits);
                }
                while (cand) {
                    int bit = __builtin_ctz(cand);
                    cand &= cand - 1;
                    size_t p = chunk_pos + (size_t)bit;
                    if (p >= vec_end_exclusive) break;
                    size_t cmplen = rlen - p;
                    if (cmplen > alen) cmplen = alen;
                    int allowed = (allow_one_mm_for_each > 0) ? (int)(cmplen / (size_t)allow_one_mm_for_each) : 0;
                    if (max_mm >= 0 && allowed > max_mm) allowed = max_mm;
                    if (count_mismatch_early_avx2(seq + p, adap, (int)cmplen, allowed) <= allowed) {
                        return (ptrdiff_t)p;
                    }
                }
                if (chunk_pos + 32 >= vec_end_exclusive) {
                    pos = vec_end_exclusive;
                    break;
                }
                pos = chunk_pos + 32;
            }

            /* Ultra-fast Pigeonhole SWAR check for the last <= 7 tail positions (cmplen in [5..k-1])! */
            const uint32_t s0 = load_u32_unaligned(adap);
            const uint32_t s1 = load_u32_unaligned(adap + 4);
            for (; pos < max_pos; pos++) {
                size_t cmplen = rlen - pos;
                if (cmplen > alen) cmplen = alen;
                int allowed = (allow_one_mm_for_each > 0) ? (int)(cmplen / (size_t)allow_one_mm_for_each) : 0;
                if (max_mm >= 0 && allowed > max_mm) allowed = max_mm;
                if (allowed == 0) {
                    /* Exact prefix match required (cmplen 5..7) */
                    if (load_u32_unaligned(seq + pos) != s0) continue;
                    size_t j = 4;
                    while (j < cmplen && seq[pos + j] == adap[j]) j++;
                    if (j == cmplen) return (ptrdiff_t)pos;
                } else if (allowed == 1 && cmplen >= 8) {
                    /* Pigeonhole: at most 1 mismatch in first 8 bytes -> either s0 or s1 MUST match exact! */
                    if (load_u32_unaligned(seq + pos) != s0 &&
                        load_u32_unaligned(seq + pos + 4) != s1) {
                        continue;
                    }
                    int mm = 0;
                    for (size_t j = 0; j < cmplen; j++) {
                        if (seq[pos + j] != adap[j]) {
                            mm++;
                            if (mm > 1) break;
                        }
                    }
                    if (mm <= 1) return (ptrdiff_t)pos;
                } else {
                    int mm = 0;
                    for (size_t j = 0; j < cmplen; j++) {
                        if (seq[pos + j] != adap[j]) {
                            mm++;
                            if (mm > allowed) break;
                        }
                    }
                    if (mm <= allowed) return (ptrdiff_t)pos;
                }
            }
            return -1;
        }
    }

    return fp_find_adapter_se_scalar(seq, rlen, adap, alen, allow_one_mm_for_each, max_mm);
}
