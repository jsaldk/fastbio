#include "fastp_simd.h"
#include <immintrin.h>

static inline uint32_t hsum_epi64_avx512(__m512i v) {
    __m256i lo = _mm512_castsi512_si256(v);
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m256i s = _mm256_add_epi64(lo, hi);
    __m128i lo2 = _mm256_castsi256_si128(s);
    __m128i hi2 = _mm256_extracti128_si256(s, 1);
    __m128i s2 = _mm_add_epi64(lo2, hi2);
    s2 = _mm_add_epi64(s2, _mm_srli_si128(s2, 8));
    return (uint32_t)_mm_cvtsi128_si64(s2);
}

void fp_scan_read_metrics_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                                 uint8_t qual_cutoff, int need_complexity,
                                 FpReadMetrics *out) {
    uint32_t q20 = 0, q30 = 0, gc = 0, nb = 0, lowq = 0, qsum = 0, cdiff = 0;
    const __m512i v20 = _mm512_set1_epi8(0x20);
    const __m512i vg = _mm512_set1_epi8('g');
    const __m512i vc = _mm512_set1_epi8('c');
    const __m512i vn = _mm512_set1_epi8('n');
    const __m512i v53 = _mm512_set1_epi8(53);
    const __m512i v63 = _mm512_set1_epi8(63);
    const __m512i v33 = _mm512_set1_epi8(33);
    const __m512i vcut = _mm512_set1_epi8((char)qual_cutoff);
    const __m512i vzero = _mm512_setzero_si512();
    __m512i vqsum = _mm512_setzero_si512();

    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i vs = _mm512_loadu_si512((const void *)(seq + i));
        __m512i vq = _mm512_loadu_si512((const void *)(qual + i));

        __m512i vsl = _mm512_or_si512(vs, v20);
        __mmask64 m_gc = _mm512_cmpeq_epi8_mask(vsl, vg) | _mm512_cmpeq_epi8_mask(vsl, vc);
        __mmask64 m_n = _mm512_cmpeq_epi8_mask(vsl, vn);
        gc += (uint32_t)__builtin_popcountll((unsigned long long)m_gc);
        nb += (uint32_t)__builtin_popcountll((unsigned long long)m_n);

        __mmask64 m_q20 = _mm512_cmpge_epu8_mask(vq, v53);
        __mmask64 m_q30 = _mm512_cmpge_epu8_mask(vq, v63);
        __mmask64 m_lo = _mm512_cmplt_epu8_mask(vq, vcut);
        q20 += (uint32_t)__builtin_popcountll((unsigned long long)m_q20);
        q30 += (uint32_t)__builtin_popcountll((unsigned long long)m_q30);
        lowq += (uint32_t)__builtin_popcountll((unsigned long long)m_lo);

        __m512i vq_sub = _mm512_subs_epu8(vq, v33);
        vqsum = _mm512_add_epi64(vqsum, _mm512_sad_epu8(vq_sub, vzero));
    }
    qsum = hsum_epi64_avx512(vqsum);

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
        for (; j + 64 <= pairs; j += 64) {
            __m512i a = _mm512_loadu_si512((const void *)(seq + j));
            __m512i b = _mm512_loadu_si512((const void *)(seq + j + 1));
            __mmask64 neq = _mm512_cmpneq_epi8_mask(a, b);
            cdiff += (uint32_t)__builtin_popcountll((unsigned long long)neq);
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

void fp_phred64_to_33_avx512(uint8_t *qual, size_t len) {
    const __m512i v31 = _mm512_set1_epi8(31);
    const __m512i v33 = _mm512_set1_epi8(33);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i vq = _mm512_loadu_si512((const void *)(qual + i));
        __m512i res = _mm512_max_epu8(_mm512_subs_epu8(vq, v31), v33);
        _mm512_storeu_si512((void *)(qual + i), res);
    }
    for (; i < len; i++) {
        uint8_t q = qual[i];
        qual[i] = (q >= 64u) ? (uint8_t)(q - 31u) : 33u;
    }
}

uint8_t fp_min_qual_avx512(const uint8_t *qual, size_t len) {
    __m512i vmin = _mm512_set1_epi8((char)0xFF);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i vq = _mm512_loadu_si512((const void *)(qual + i));
        vmin = _mm512_min_epu8(vmin, vq);
    }
    __m256i lo256 = _mm512_castsi512_si256(vmin);
    __m256i hi256 = _mm512_extracti64x4_epi64(vmin, 1);
    __m256i m256 = _mm256_min_epu8(lo256, hi256);
    __m128i m = _mm_min_epu8(_mm256_castsi256_si128(m256), _mm256_extracti128_si256(m256, 1));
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

void fp_revcomp_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    /* Delegate to AVX2/scalar lane reverse + AVX-512 masked complement */
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vT = _mm512_set1_epi8('T');
    const __m512i vC = _mm512_set1_epi8('C');
    const __m512i vG = _mm512_set1_epi8('G');
    const __m512i v20 = _mm512_set1_epi8(0x20);
    const __m512i vrev16 = _mm512_setr_epi32(
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203,
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203,
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203,
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203
    );
    const __m512i vlane_rev = _mm512_setr_epi64(6, 7, 4, 5, 2, 3, 0, 1);

    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + len - 64 - i));
        __m512i r = _mm512_shuffle_epi8(v, vrev16);
        r = _mm512_permutexvar_epi64(vlane_rev, r);

        __m512i lo_bit = _mm512_and_si512(r, v20);
        __m512i up = _mm512_andnot_si512(v20, r);
        __mmask64 mA = _mm512_cmpeq_epi8_mask(up, vA);
        __mmask64 mT = _mm512_cmpeq_epi8_mask(up, vT);
        __mmask64 mC = _mm512_cmpeq_epi8_mask(up, vC);
        __mmask64 mG = _mm512_cmpeq_epi8_mask(up, vG);
        __m512i out = r;
        out = _mm512_mask_mov_epi8(out, mA, _mm512_or_si512(vT, lo_bit));
        out = _mm512_mask_mov_epi8(out, mT, _mm512_or_si512(vA, lo_bit));
        out = _mm512_mask_mov_epi8(out, mC, _mm512_or_si512(vG, lo_bit));
        out = _mm512_mask_mov_epi8(out, mG, _mm512_or_si512(vC, lo_bit));
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    if (i < len) {
        fp_revcomp_scalar(src, dst + i, len - i);
    }
}

static inline int count_mismatch_early_avx512(const uint8_t *a, const uint8_t *b,
                                              int ov, int limit) {
    int diff = 0;
    int i = 0;
    for (; i + 64 <= ov; i += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __mmask64 neq = _mm512_cmpneq_epi8_mask(va, vb);
        diff += __builtin_popcountll((unsigned long long)neq);
        if (diff > limit) return diff;
    }
    if (i < ov) {
        __mmask64 tail_mask = (1ULL << (ov - i)) - 1ULL;
        __m512i va = _mm512_maskz_loadu_epi8(tail_mask, a + i);
        __m512i vb = _mm512_maskz_loadu_epi8(tail_mask, b + i);
        __mmask64 neq = _mm512_mask_cmpneq_epi8_mask(tail_mask, va, vb);
        diff += __builtin_popcountll((unsigned long long)neq);
    }
    return diff;
}

int fp_overlap_pe_avx512(const uint8_t *r1, size_t len1,
                         const uint8_t *rc2, size_t len2,
                         int overlap_require, int diff_limit, int diff_percent_limit,
                         int *out_offset, int *out_overlap_len, int *out_diff) {
    int l1 = (int)len1;
    int l2 = (int)len2;
    const int complete_compare_require = 50;

    if (l1 <= overlap_require || l2 <= overlap_require) return 0;

    /* For cmp_len <= 50, a single masked 64-byte AVX-512 compare checks the ENTIRE overlap in 1 op! */
    const __mmask64 m50 = (1ULL << 50) - 1ULL;
    __m512i v_rc2_50 = (l2 >= 50) ? _mm512_maskz_loadu_epi8(m50, rc2) : _mm512_setzero_si512();

    for (int offset = 0; offset < l1 - overlap_require; offset++) {
        int ov = l1 - offset;
        if (ov > l2) ov = l2;
        if (ov <= overlap_require) break;
        int cur_limit = (ov * diff_percent_limit) / 100;
        if (diff_limit < cur_limit) cur_limit = diff_limit;

        int cmp_len = ov < complete_compare_require ? ov : complete_compare_require;
        int diff;
        if (cmp_len == 50) {
            __m512i va = _mm512_maskz_loadu_epi8(m50, r1 + offset);
            __mmask64 neq = _mm512_mask_cmpneq_epi8_mask(m50, va, v_rc2_50);
            diff = __builtin_popcountll((unsigned long long)neq);
        } else {
            diff = count_mismatch_early_avx512(r1 + offset, rc2, cmp_len, cur_limit);
        }
        if (diff <= cur_limit) {
            *out_offset = offset;
            *out_overlap_len = ov;
            *out_diff = diff;
            return 1;
        }
    }

    __m512i v_r1_50 = (l1 >= 50) ? _mm512_maskz_loadu_epi8(m50, r1) : _mm512_setzero_si512();

    for (int offset = -1; offset > -(l2 - overlap_require); offset--) {
        int ov = l2 + offset;
        if (ov > l1) ov = l1;
        if (ov <= overlap_require) break;
        int cur_limit = (ov * diff_percent_limit) / 100;
        if (diff_limit < cur_limit) cur_limit = diff_limit;

        int cmp_len = ov < complete_compare_require ? ov : complete_compare_require;
        int diff;
        if (cmp_len == 50) {
            __m512i vb = _mm512_maskz_loadu_epi8(m50, rc2 - offset);
            __mmask64 neq = _mm512_mask_cmpneq_epi8_mask(m50, v_r1_50, vb);
            diff = __builtin_popcountll((unsigned long long)neq);
        } else {
            diff = count_mismatch_early_avx512(r1, rc2 - offset, cmp_len, cur_limit);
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

static inline uint32_t load_u32_unaligned_512(const uint8_t *p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

ptrdiff_t fp_find_adapter_se_avx512(const uint8_t *seq, size_t rlen,
                                    const uint8_t *adap, size_t alen,
                                    int allow_one_mm_for_each, int max_mm) {
    if (alen == 0 || rlen <= 4) return -1;
    const size_t max_pos = rlen - 4;
    size_t k = alen < 12 ? alen : 12;
    if (k >= 8 && rlen >= k + 64) {
        int max_allowed = (allow_one_mm_for_each > 0) ? (int)(alen / (size_t)allow_one_mm_for_each) : 0;
        if (max_mm >= 0 && max_allowed > max_mm) max_allowed = max_mm;
        if ((int)k > max_allowed) {
            int min_matches = (int)k - max_allowed;
            __m512i vthresh = _mm512_set1_epi8((char)(min_matches - 1));
            __m512i vone = _mm512_set1_epi8(1);
            __m512i vadap[12];
            for (size_t j = 0; j < k; j++) {
                vadap[j] = _mm512_set1_epi8((char)adap[j]);
            }

            size_t vec_end_exclusive = rlen - k + 1;
            if (vec_end_exclusive > max_pos) vec_end_exclusive = max_pos;

            size_t pos = 0;
            while (pos < vec_end_exclusive) {
                size_t chunk_pos = pos;
                size_t skip_bits = 0;
                if (chunk_pos + 63 + k > rlen) {
                    chunk_pos = rlen - k - 63;
                    skip_bits = pos - chunk_pos;
                }
                __m512i sum = _mm512_setzero_si512();
                for (size_t j = 0; j < k; j++) {
                    __m512i vs = _mm512_loadu_si512((const void *)(seq + chunk_pos + j));
                    __mmask64 eq = _mm512_cmpeq_epi8_mask(vs, vadap[j]);
                    sum = _mm512_mask_add_epi8(sum, eq, sum, vone);
                }
                unsigned long long cand = (unsigned long long)_mm512_cmpgt_epi8_mask(sum, vthresh);
                if (skip_bits > 0) {
                    cand &= (~0ULL << skip_bits);
                }
                while (cand) {
                    int bit = __builtin_ctzll(cand);
                    cand &= cand - 1;
                    size_t p = chunk_pos + (size_t)bit;
                    if (p >= vec_end_exclusive) break;
                    size_t cmplen = rlen - p;
                    if (cmplen > alen) cmplen = alen;
                    int allowed = (allow_one_mm_for_each > 0) ? (int)(cmplen / (size_t)allow_one_mm_for_each) : 0;
                    if (max_mm >= 0 && allowed > max_mm) allowed = max_mm;
                    if (count_mismatch_early_avx512(seq + p, adap, (int)cmplen, allowed) <= allowed) {
                        return (ptrdiff_t)p;
                    }
                }
                if (chunk_pos + 64 >= vec_end_exclusive) {
                    pos = vec_end_exclusive;
                    break;
                }
                pos = chunk_pos + 64;
            }
            const uint32_t s0 = load_u32_unaligned_512(adap);
            const uint32_t s1 = load_u32_unaligned_512(adap + 4);
            for (; pos < max_pos; pos++) {
                size_t cmplen = rlen - pos;
                if (cmplen > alen) cmplen = alen;
                int allowed = (allow_one_mm_for_each > 0) ? (int)(cmplen / (size_t)allow_one_mm_for_each) : 0;
                if (max_mm >= 0 && allowed > max_mm) allowed = max_mm;
                if (allowed == 0) {
                    if (load_u32_unaligned_512(seq + pos) != s0) continue;
                    size_t j = 4;
                    while (j < cmplen && seq[pos + j] == adap[j]) j++;
                    if (j == cmplen) return (ptrdiff_t)pos;
                } else if (allowed == 1 && cmplen >= 8) {
                    if (load_u32_unaligned_512(seq + pos) != s0 &&
                        load_u32_unaligned_512(seq + pos + 4) != s1) {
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
                    if (count_mismatch_early_avx512(seq + pos, adap, (int)cmplen, allowed) <= allowed) {
                        return (ptrdiff_t)pos;
                    }
                }
            }
            return -1;
        }
    }

    return fp_find_adapter_se_scalar(seq, rlen, adap, alen, allow_one_mm_for_each, max_mm);
}
