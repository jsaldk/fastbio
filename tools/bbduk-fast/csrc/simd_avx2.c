#ifdef BBDUK_ARCH_X86_64

#include "simd_kernels.h"
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

static const uint8_t BASE_TO_NUM0_AVX2[256] = {
    ['A'] = 0, ['a'] = 0,
    ['C'] = 1, ['c'] = 1,
    ['G'] = 2, ['g'] = 2,
    ['T'] = 3, ['t'] = 3,
    ['U'] = 3, ['u'] = 3
};

static const uint8_t BASE_TO_COMP0_AVX2[256] = {
    ['A'] = 3, ['a'] = 3,
    ['C'] = 2, ['c'] = 2,
    ['G'] = 1, ['g'] = 1,
    ['T'] = 0, ['t'] = 0,
    ['U'] = 0, ['u'] = 0
};

static const uint8_t IS_DEFINED_AVX2[256] = {
    ['A'] = 1, ['a'] = 1,
    ['C'] = 1, ['c'] = 1,
    ['G'] = 1, ['g'] = 1,
    ['T'] = 1, ['t'] = 1,
    ['U'] = 1, ['u'] = 1
};

static inline uint64_t bbduk_mix64_avx2(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    return x ^ (x >> 27);
}

static inline uint32_t bbduk_table_lookup_avx2(const BbdukKmerTableView *tbl, uint64_t key, uint64_t h) {
    const uint64_t bmask = (1ULL << ((h >> 32) & 63U))
                         | (1ULL << ((h >> 38) & 63U))
                         | (1ULL << ((h >> 44) & 63U))
                         | (1ULL << ((h >> 50) & 63U));
    if ((tbl->bloom[h & tbl->bloom_mask] & bmask) != bmask) {
        return 0;
    }
    uint64_t idx = h & tbl->table_mask;
    for (;;) {
        uint64_t k = tbl->keys[idx];
        if (k == key) {
            return tbl->vals[idx];
        }
        if (k == UINT64_MAX) {
            return 0;
        }
        idx = (idx + 1ULL) & tbl->table_mask;
    }
}

/* Returns a 32-byte mask where 0xFF means the base is A/C/G/T/U (case-insensitive) */
static inline __m256i avx2_is_defined_mask(__m256i v) {
    /* Uppercase ASCII letters via clearing bit 5 (0x20) only works safely if we compare against uppercase after masking bit 5,
     * provided we verify bit 6 is set (i.e. >= 64, < 128). Even simpler: clear bit 5 and check exact equality with A,C,G,T,U
     * since no non-letter byte in 0..255 maps to A(65),C(67),G(71),T(84),U(85) when clearing bit 5!
     * Check: A=0x41 (0x61='a'), C=0x43 (0x63='c'), G=0x47 (0x67='g'), T=0x54 (0x74='t'), U=0x55 (0x75='u'). Exact bijection!
     */
    __m256i up = _mm256_and_si256(v, _mm256_set1_epi8((char)0xDF));
    __m256i mA = _mm256_cmpeq_epi8(up, _mm256_set1_epi8('A'));
    __m256i mC = _mm256_cmpeq_epi8(up, _mm256_set1_epi8('C'));
    __m256i mG = _mm256_cmpeq_epi8(up, _mm256_set1_epi8('G'));
    __m256i mT = _mm256_cmpeq_epi8(up, _mm256_set1_epi8('T'));
    __m256i mU = _mm256_cmpeq_epi8(up, _mm256_set1_epi8('U'));
    return _mm256_or_si256(
        _mm256_or_si256(_mm256_or_si256(mA, mC), _mm256_or_si256(mG, mT)),
        mU
    );
}

void bbduk_validate_and_clamp_avx2(
    uint8_t *bases,
    uint8_t *quals,
    size_t len,
    uint8_t qin_offset,
    uint8_t change_quality,
    uint8_t min_q,
    uint8_t max_q,
    uint8_t to_upper
) {
    size_t i = 0;
    if (to_upper) {
        const __m256i v_a_minus1 = _mm256_set1_epi8('a' - 1);
        const __m256i v_z_plus1 = _mm256_set1_epi8('z' + 1);
        const __m256i v_32 = _mm256_set1_epi8(32);
        for (; i + 32 <= len; i += 32) {
            __m256i b = _mm256_loadu_si256((const __m256i *)(bases + i));
            __m256i is_lo = _mm256_and_si256(_mm256_cmpgt_epi8(b, v_a_minus1), _mm256_cmpgt_epi8(v_z_plus1, b));
            b = _mm256_sub_epi8(b, _mm256_and_si256(is_lo, v_32));
            _mm256_storeu_si256((__m256i *)(bases + i), b);
        }
        for (; i < len; i++) {
            uint8_t b = bases[i];
            if (b >= 'a' && b <= 'z') bases[i] = (uint8_t)(b - 32);
        }
    }

    if (!quals) return;

    i = 0;
    const __m256i v_off = _mm256_set1_epi8((char)qin_offset);
    if (change_quality) {
        const __m256i v_min = _mm256_set1_epi8((char)min_q);
        const __m256i v_max = _mm256_set1_epi8((char)max_q);
        for (; i + 32 <= len; i += 32) {
            __m256i vb = _mm256_loadu_si256((const __m256i *)(bases + i));
            __m256i vq = _mm256_loadu_si256((const __m256i *)(quals + i));
            __m256i q = _mm256_subs_epu8(vq, v_off);
            q = _mm256_max_epu8(q, v_min);
            q = _mm256_min_epu8(q, v_max);
            __m256i def = avx2_is_defined_mask(vb);
            q = _mm256_and_si256(q, def);
            _mm256_storeu_si256((__m256i *)(quals + i), q);
        }
    } else {
        const __m256i v_93 = _mm256_set1_epi8(93);
        for (; i + 32 <= len; i += 32) {
            __m256i vq = _mm256_loadu_si256((const __m256i *)(quals + i));
            __m256i q = _mm256_subs_epu8(vq, v_off);
            q = _mm256_min_epu8(q, v_93);
            _mm256_storeu_si256((__m256i *)(quals + i), q);
        }
    }
    if (i < len) {
        bbduk_validate_and_clamp_scalar(bases + i, quals + i, len - i, qin_offset, change_quality, min_q, max_q, 0);
    }
}

uint64_t bbduk_mott_trim_avx2(
    const uint8_t *bases,
    const uint8_t *quals,
    size_t len,
    const float *prob_error,
    float avg_error_rate,
    float nprob,
    uint8_t fast_min_q
) {
    if (len == 0) return 0;
    if (fast_min_q > 0) {
        const __m256i v_min = _mm256_set1_epi8((char)fast_min_q);
        const __m256i v_N = _mm256_set1_epi8('N');
        size_t i = 0;
        int all_good = 1;
        for (; i + 32 <= len; i += 32) {
            __m256i vb = _mm256_loadu_si256((const __m256i *)(bases + i));
            __m256i vq = _mm256_loadu_si256((const __m256i *)(quals + i));
            /* Check q < fast_min_q via unsigned saturating sub: max(min_q - q, 0) != 0 */
            __m256i low_q = _mm256_cmpeq_epi8(_mm256_min_epu8(vq, v_min), v_min);
            /* low_q is 0xFF where vq >= fast_min_q */
            __m256i is_N = _mm256_cmpeq_epi8(vb, v_N);
            __m256i ok = _mm256_andnot_si256(is_N, low_q);
            if (_mm256_movemask_epi8(ok) != -1) {
                all_good = 0;
                break;
            }
        }
        if (all_good) {
            for (; i < len; i++) {
                if (quals[i] < fast_min_q || bases[i] == 'N') {
                    all_good = 0;
                    break;
                }
            }
        }
        if (all_good) return 0;
    }
    return bbduk_mott_trim_scalar(bases, quals, len, prob_error, avg_error_rate, nprob, 0);
}

void bbduk_revcomp_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    /* Fast AVX2 reverse + complement for standard ACGTN/acgtn reads.
     * Check if all bytes in a 32-byte block are standard A/C/G/T/N/a/c/g/t/n; if any IUPAC base appears, fallback for that lane.
     */
    const __m256i rev16 = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
    );
    /* Low nibble of A=1, C=3, G=7, T=4, U=5, N=14 (and lowercase share identical low nibble!).
     * Lookup delta to XOR:
     * A(0x41)->T(0x54): xor 0x15
     * T(0x54)->A(0x41): xor 0x15
     * C(0x43)->G(0x47): xor 0x04
     * G(0x47)->C(0x43): xor 0x04
     * N(0x4E)->N(0x4E): xor 0x00
     * U(0x55)->A(0x41): xor 0x14
     */
    const __m256i xor_lut = _mm256_setr_epi8(
        0, 0x15, 0, 0x04, 0x15, 0x14, 0, 0x04, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0x15, 0, 0x04, 0x15, 0x14, 0, 0x04, 0, 0, 0, 0, 0, 0, 0, 0
    );
    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    const __m256i v_N = _mm256_set1_epi8('N');

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        const uint8_t *s = src + len - i - 32;
        __m256i v = _mm256_loadu_si256((const __m256i *)s);
        __m256i up = _mm256_and_si256(v, _mm256_set1_epi8((char)0xDF));
        __m256i std_mask = _mm256_or_si256(avx2_is_defined_mask(v), _mm256_cmpeq_epi8(up, v_N));
        if (_mm256_movemask_epi8(std_mask) == -1) {
            __m256i rev = _mm256_shuffle_epi8(v, rev16);
            rev = _mm256_permute2x128_si256(rev, rev, 0x01);
            __m256i delta = _mm256_shuffle_epi8(xor_lut, _mm256_and_si256(rev, v_0f));
            __m256i out = _mm256_xor_si256(rev, delta);
            _mm256_storeu_si256((__m256i *)(dst + i), out);
        } else {
            bbduk_revcomp_copy_scalar(s, dst + i, 32);
        }
    }
    if (i < len) {
        bbduk_revcomp_copy_scalar(src, dst + i, len - i);
    }
}

void bbduk_count_overlap_avx2(
    const uint8_t *a,
    const uint8_t *b,
    size_t len,
    uint32_t *out_good,
    uint32_t *out_bad
) {
    const __m256i v_N = _mm256_set1_epi8('N');
    uint32_t good = 0;
    uint32_t bad = 0;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i eq = _mm256_cmpeq_epi8(va, vb);
        uint32_t eq_mask = (uint32_t)_mm256_movemask_epi8(eq);
        uint32_t neq_mask = ~eq_mask;
        __m256i is_n = _mm256_cmpeq_epi8(va, v_N);
        uint32_t good_mask = (uint32_t)_mm256_movemask_epi8(_mm256_andnot_si256(is_n, eq));
        good += (uint32_t)__builtin_popcount(good_mask);
        bad += (uint32_t)__builtin_popcount(neq_mask);
    }
    for (; i < len; i++) {
        uint8_t ca = a[i];
        uint8_t cb = b[i];
        if (ca == cb) {
            if (ca != 'N') good++;
        } else {
            bad++;
        }
    }
    *out_good = good;
    *out_bad = bad;
}

static inline float lookup_095_avx2(const float *sum_095, size_t sum_095_len, uint32_t idx) {
    if (idx < sum_095_len) return sum_095[idx];
    float acc = sum_095[sum_095_len - 1];
    for (size_t i = sum_095_len; i <= idx; i++) acc += 0.95f;
    return acc;
}

/* Early-exit AVX2 overlap counter: returns 1 if bad <= badlimit (setting good_out, bad_out), 0 if exceeded */
static inline int overlap_avx2_early(
    const uint8_t *a,
    const uint8_t *b,
    size_t len,
    float badlimit,
    const float *sum_095,
    size_t sum_095_len,
    uint32_t *good_out,
    uint32_t *bad_out
) {
    const __m256i v_N = _mm256_set1_epi8('N');
    /* Fast upper bound on integer mismatches before float lookup */
    uint32_t bad_fast_lim = (uint32_t)(badlimit * (1.0f / 0.95f)) + 2U;
    uint32_t good = 0;
    uint32_t bad = 0;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i eq = _mm256_cmpeq_epi8(va, vb);
        uint32_t eq_mask = (uint32_t)_mm256_movemask_epi8(eq);
        bad += (uint32_t)__builtin_popcount(~eq_mask);
        if (bad > bad_fast_lim || lookup_095_avx2(sum_095, sum_095_len, bad) > badlimit) {
            return 0;
        }
        __m256i is_n = _mm256_cmpeq_epi8(va, v_N);
        uint32_t good_mask = (uint32_t)_mm256_movemask_epi8(_mm256_andnot_si256(is_n, eq));
        good += (uint32_t)__builtin_popcount(good_mask);
    }
    for (; i < len; i++) {
        uint8_t ca = a[i];
        uint8_t cb = b[i];
        if (ca == cb) {
            if (ca != 'N') good++;
        } else {
            bad++;
            if (lookup_095_avx2(sum_095, sum_095_len, bad) > badlimit) return 0;
        }
    }
    *good_out = good;
    *bad_out = bad;
    return 1;
}

static float find_best_ratio_avx2(
    const uint8_t *a,
    size_t alen,
    const uint8_t *b_rc,
    size_t blen,
    uint32_t min_overlap0,
    uint32_t min_overlap,
    uint32_t min_insert,
    float max_ratio,
    float offset,
    const float *sum_095,
    size_t sum_095_len
) {
    float best_ratio = max_ratio + 0.0001f;
    float halfmax = max_ratio * 0.5f;
    if (alen + blen < min_overlap) return best_ratio;
    size_t largest = alen + blen - min_overlap;
    size_t smallest = min_insert;
    if (largest < smallest) return best_ratio;

    for (size_t insert = largest;; insert--) {
        size_t istart = (insert <= blen) ? 0 : (insert - blen);
        size_t jstart = (insert >= blen) ? 0 : (blen - insert);
        size_t o1 = alen - istart;
        size_t o2 = blen - jstart;
        size_t olen = o1 < o2 ? o1 : o2;
        if (insert < olen) olen = insert;
        float badlimit = best_ratio * (float)olen;
        uint32_t good_i = 0, bad_i = 0;
        if (overlap_avx2_early(a + istart, b_rc + jstart, olen, badlimit, sum_095, sum_095_len, &good_i, &bad_i)) {
            float bad = lookup_095_avx2(sum_095, sum_095_len, bad_i);
            float good = lookup_095_avx2(sum_095, sum_095_len, good_i);
            if (bad == 0.0f && good > (float)min_overlap0 && good < (float)min_overlap) {
                return 100.0f;
            }
            float ratio = (bad + offset) / (float)olen;
            if (ratio < best_ratio) {
                best_ratio = ratio;
                if (good >= (float)min_overlap && ratio < halfmax) return best_ratio;
            }
        }
        if (insert == smallest) break;
    }
    return best_ratio;
}

int32_t bbduk_mate_by_overlap_ratio_avx2(
    const uint8_t *a,
    size_t alen,
    const uint8_t *b_rc,
    size_t blen,
    const BbdukOverlapParams *p,
    const float *sum_095,
    size_t sum_095_len
) {
    size_t min_len = alen < blen ? alen : blen;
    if (min_len == 0) return -1;
    uint32_t min_overlap = p->min_overlap;
    if (p->min_overlap0 > min_overlap) min_overlap = p->min_overlap0;
    if (min_overlap < 4) min_overlap = 4;
    uint32_t min_overlap0 = p->min_overlap0;
    if (min_overlap0 < 4) min_overlap0 = 4;
    if (min_overlap0 > min_overlap) min_overlap0 = min_overlap;

    float x = find_best_ratio_avx2(a, alen, b_rc, blen, min_overlap0, min_overlap, p->min_insert, p->max_ratio, p->offset, sum_095, sum_095_len);
    if (x > p->max_ratio) return -1;
    float max_ratio = x < p->max_ratio ? x : p->max_ratio;
    float margin2 = (p->margin + p->offset) / (float)min_len;

    int32_t best_insert = -1;
    float best_ratio = 1.0f;
    int ambig = 0;
    float second_best_ratio = 1.0f;

    if (alen + blen < min_overlap0) return -1;
    size_t largest = alen + blen - min_overlap0;
    size_t smallest = p->min_insert0;
    if (largest < smallest) return -1;

    for (size_t insert = largest;; insert--) {
        size_t istart = (insert <= blen) ? 0 : (insert - blen);
        size_t jstart = (insert >= blen) ? 0 : (blen - insert);
        size_t o1 = alen - istart;
        size_t o2 = blen - jstart;
        size_t olen = o1 < o2 ? o1 : o2;
        if (insert < olen) olen = insert;
        float mr = best_ratio < max_ratio ? best_ratio : max_ratio;
        float badlimit = 1.2f * (mr * p->margin * (float)olen) + 1.0f;
        uint32_t good_i = 0, bad_i = 0;
        if (overlap_avx2_early(a + istart, b_rc + jstart, olen, badlimit, sum_095, sum_095_len, &good_i, &bad_i)) {
            float bad = lookup_095_avx2(sum_095, sum_095_len, bad_i);
            float good = lookup_095_avx2(sum_095, sum_095_len, good_i);
            if (bad == 0.0f && good > (float)min_overlap0 && good < (float)min_overlap) return -1;
            float ratio = (bad + p->offset) / (float)olen;
            if (ratio < best_ratio * p->margin) {
                ambig = (ratio * p->margin >= best_ratio || good < (float)min_overlap);
                if (ratio < best_ratio) {
                    second_best_ratio = best_ratio;
                    best_insert = (int32_t)insert;
                    best_ratio = ratio;
                } else if (ratio < second_best_ratio) {
                    second_best_ratio = ratio;
                }
                if ((ambig && best_ratio < margin2) || second_best_ratio < p->min_second_ratio) {
                    return -1;
                }
            }
        }
        if (insert == smallest) break;
    }
    if (second_best_ratio < p->min_second_ratio) ambig = 1;
    if (!ambig && best_ratio > max_ratio) best_insert = -1;
    if (best_insert < (int32_t)p->min_insert || ambig) return -1;
    return best_insert;
}

void bbduk_quals_to_ascii_avx2(
    const uint8_t *quals,
    uint8_t *dst,
    size_t len,
    uint8_t qout_offset
) {
    const __m256i v_off = _mm256_set1_epi8((char)qout_offset);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(quals + i));
        _mm256_storeu_si256((__m256i *)(dst + i), _mm256_add_epi8(v, v_off));
    }
    for (; i < len; i++) {
        dst[i] = (uint8_t)(quals[i] + qout_offset);
    }
}

uint32_t bbduk_count_ns_avx2(const uint8_t *bases, size_t len) {
    uint32_t n = 0;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i vb = _mm256_loadu_si256((const __m256i *)(bases + i));
        uint32_t def_mask = (uint32_t)_mm256_movemask_epi8(avx2_is_defined_mask(vb));
        n += (uint32_t)__builtin_popcount(~def_mask);
    }
    for (; i < len; i++) {
        if (!IS_DEFINED_AVX2[bases[i]]) n++;
    }
    return n;
}

uint8_t bbduk_min_qual_avx2(const uint8_t *quals, size_t len) {
    if (len == 0) return 127;
    __m256i vmin = _mm256_set1_epi8(127);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(quals + i));
        vmin = _mm256_min_epu8(vmin, v);
    }
    uint8_t tmp[32];
    _mm256_storeu_si256((__m256i *)tmp, vmin);
    uint8_t m = 127;
    for (int j = 0; j < 32; j++) {
        if (tmp[j] < m) m = tmp[j];
    }
    for (; i < len; i++) {
        if (quals[i] < m) m = quals[i];
    }
    return m;
}

/* Vectorized 32-base encoding into 2-bit codes using AVX2 vpshufb */
static inline uint32_t avx2_encode_block32(const uint8_t *src, uint8_t *out_code) {
    /* Low nibble: A=1->0, C=3->1, G=7->2, T=4->3, U=5->3 */
    const __m256i code_lut = _mm256_setr_epi8(
        0, 0, 0, 1, 3, 3, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 1, 3, 3, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0
    );
    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    __m256i v = _mm256_loadu_si256((const __m256i *)src);
    __m256i def = avx2_is_defined_mask(v);
    __m256i codes = _mm256_shuffle_epi8(code_lut, _mm256_and_si256(v, v_0f));
    codes = _mm256_and_si256(codes, def);
    _mm256_storeu_si256((__m256i *)out_code, codes);
    return (uint32_t)_mm256_movemask_epi8(def);
}

BbdukKtrimScanResult bbduk_ktrim_scan_avx2(
    const uint8_t *bases,
    size_t start,
    size_t stop,
    uint8_t early_exit_first,
    const BbdukKmerTableView *tbl
) {
    BbdukKtrimScanResult res;
    res.found = 0;
    res.first_id = 0;
    res.min_loc = 999999999;
    res.max_loc = -1;

    if (stop <= start) return res;

    const uint64_t mask = tbl->mask;
    const uint64_t middle_mask = tbl->middle_mask;
    const uint64_t kmask = tbl->kmask;
    const uint32_t shift2 = tbl->shift2;
    const uint32_t k = tbl->k;
    const uint32_t minlen = tbl->minlen;
    const uint32_t minlen2 = tbl->minlen2;
    const uint32_t qskip = tbl->qskip;
    const uint8_t rcomp = tbl->rcomp;
    const uint8_t forbid_ns = tbl->forbid_ns;
    const uint8_t speed = tbl->speed;

    uint64_t kmer = 0;
    uint64_t rkmer = 0;
    uint32_t len = 0;

    uint8_t codes[32];
    uint64_t b_keys[32];
    uint64_t b_hash[32];
    uint32_t b_pos[32];

    size_t i = start;
    while (i + 32 <= stop) {
        uint32_t def_mask = avx2_encode_block32(bases + i, codes);
        uint32_t b_cnt = 0;
        if (def_mask == 0xFFFFFFFFU && qskip <= 1 && speed == 0) {
            /* Hot branchless path: all 32 bases are defined A/C/G/T */
            for (uint32_t j = 0; j < 32; j++) {
                uint64_t x = codes[j];
                uint64_t x2 = 3ULL ^ x;
                kmer = ((kmer << 2) | x) & mask;
                rkmer = ((rkmer >> 2) | (x2 << shift2)) & mask;
                len++;
                size_t pos = i + j;
                if (len >= minlen2 && pos >= minlen) {
                    uint64_t val = (rcomp && rkmer > kmer) ? rkmer : kmer;
                    uint64_t key = (val & middle_mask) | kmask;
                    uint64_t h = bbduk_mix64_avx2(key);
                    __builtin_prefetch(&tbl->bloom[h & tbl->bloom_mask], 0, 1);
                    b_keys[b_cnt] = key;
                    b_hash[b_cnt] = h;
                    b_pos[b_cnt] = (uint32_t)pos;
                    b_cnt++;
                }
            }
        } else {
            for (uint32_t j = 0; j < 32; j++) {
                uint32_t is_def = (def_mask >> j) & 1U;
                uint64_t x = codes[j];
                uint64_t x2 = is_def ? (3ULL ^ x) : 0ULL;
                kmer = ((kmer << 2) | x) & mask;
                rkmer = ((rkmer >> 2) | (x2 << shift2)) & mask;
                if (forbid_ns && !is_def) {
                    len = 0;
                    rkmer = 0;
                } else {
                    len++;
                }
                size_t pos = i + j;
                if (len >= minlen2 && pos >= minlen) {
                    if (qskip > 1 && (pos % qskip != 0)) continue;
                    uint64_t val = (rcomp && rkmer > kmer) ? rkmer : kmer;
                    uint64_t key = (val & middle_mask) | kmask;
                    if (speed > 0 && ((key & 0x7fffffffffffffffULL) % 17ULL) < speed) continue;
                    uint64_t h = bbduk_mix64_avx2(key);
                    __builtin_prefetch(&tbl->bloom[h & tbl->bloom_mask], 0, 1);
                    b_keys[b_cnt] = key;
                    b_hash[b_cnt] = h;
                    b_pos[b_cnt] = (uint32_t)pos;
                    b_cnt++;
                }
            }
        }
        for (uint32_t j = 0; j < b_cnt; j++) {
            uint32_t id = bbduk_table_lookup_avx2(tbl, b_keys[j], b_hash[j]);
            if (id > 0) {
                if (res.first_id == 0) res.first_id = id;
                int32_t loc = (int32_t)b_pos[j] - (int32_t)k + 1;
                if (loc < res.min_loc) res.min_loc = loc;
                res.max_loc = (int32_t)b_pos[j];
                res.found++;
                if (early_exit_first) return res;
            }
        }
        i += 32;
    }

    uint32_t b_cnt = 0;
    for (; i < stop; i++) {
        uint8_t b = bases[i];
        uint64_t x = BASE_TO_NUM0_AVX2[b];
        uint64_t x2 = BASE_TO_COMP0_AVX2[b];
        kmer = ((kmer << 2) | x) & mask;
        rkmer = ((rkmer >> 2) | (x2 << shift2)) & mask;
        if (forbid_ns && !IS_DEFINED_AVX2[b]) {
            len = 0;
            rkmer = 0;
        } else {
            len++;
        }
        if (len >= minlen2 && i >= minlen) {
            if (qskip > 1 && (i % qskip != 0)) continue;
            uint64_t val = (rcomp && rkmer > kmer) ? rkmer : kmer;
            uint64_t key = (val & middle_mask) | kmask;
            if (speed > 0 && ((key & 0x7fffffffffffffffULL) % 17ULL) < speed) continue;
            uint64_t h = bbduk_mix64_avx2(key);
            __builtin_prefetch(&tbl->bloom[h & tbl->bloom_mask], 0, 1);
            b_keys[b_cnt] = key;
            b_hash[b_cnt] = h;
            b_pos[b_cnt] = (uint32_t)i;
            b_cnt++;
        }
    }
    for (uint32_t j = 0; j < b_cnt; j++) {
        uint32_t id = bbduk_table_lookup_avx2(tbl, b_keys[j], b_hash[j]);
        if (id > 0) {
            if (res.first_id == 0) res.first_id = id;
            int32_t loc = (int32_t)b_pos[j] - (int32_t)k + 1;
            if (loc < res.min_loc) res.min_loc = loc;
            res.max_loc = (int32_t)b_pos[j];
            res.found++;
            if (early_exit_first) return res;
        }
    }
    return res;
}

BbdukKfilterScanResult bbduk_kfilter_scan_avx2(
    const uint8_t *bases,
    size_t start,
    size_t stop,
    uint32_t max_bad_kmers,
    const BbdukKmerTableView *tbl
) {
    BbdukKfilterScanResult res;
    res.found = 0;
    res.trigger_id = 0;

    if (stop <= start) return res;

    const uint64_t mask = tbl->mask;
    const uint64_t middle_mask = tbl->middle_mask;
    const uint64_t kmask = tbl->kmask;
    const uint32_t shift2 = tbl->shift2;
    const uint32_t minlen = tbl->minlen;
    const uint32_t minlen2 = tbl->minlen2;
    const uint32_t qskip = tbl->qskip;
    const uint8_t rcomp = tbl->rcomp;
    const uint8_t forbid_ns = tbl->forbid_ns;
    const uint8_t speed = tbl->speed;

    uint64_t kmer = 0;
    uint64_t rkmer = 0;
    uint32_t len = 0;

    uint8_t codes[32];
    uint64_t b_keys[32];
    uint64_t b_hash[32];

    size_t i = start;
    while (i + 32 <= stop) {
        uint32_t def_mask = avx2_encode_block32(bases + i, codes);
        uint32_t b_cnt = 0;
        if (def_mask == 0xFFFFFFFFU && qskip <= 1 && speed == 0) {
            for (uint32_t j = 0; j < 32; j++) {
                uint64_t x = codes[j];
                uint64_t x2 = 3ULL ^ x;
                kmer = ((kmer << 2) | x) & mask;
                rkmer = ((rkmer >> 2) | (x2 << shift2)) & mask;
                len++;
                size_t pos = i + j;
                if (len >= minlen2 && pos >= minlen) {
                    uint64_t val = (rcomp && rkmer > kmer) ? rkmer : kmer;
                    uint64_t key = (val & middle_mask) | kmask;
                    uint64_t h = bbduk_mix64_avx2(key);
                    __builtin_prefetch(&tbl->bloom[h & tbl->bloom_mask], 0, 1);
                    b_keys[b_cnt] = key;
                    b_hash[b_cnt] = h;
                    b_cnt++;
                }
            }
        } else {
            for (uint32_t j = 0; j < 32; j++) {
                uint32_t is_def = (def_mask >> j) & 1U;
                uint64_t x = codes[j];
                uint64_t x2 = is_def ? (3ULL ^ x) : 0ULL;
                kmer = ((kmer << 2) | x) & mask;
                rkmer = ((rkmer >> 2) | (x2 << shift2)) & mask;
                if (forbid_ns && !is_def) {
                    len = 0;
                    rkmer = 0;
                } else {
                    len++;
                }
                size_t pos = i + j;
                if (len >= minlen2 && pos >= minlen) {
                    if (qskip > 1 && (pos % qskip != 0)) continue;
                    uint64_t val = (rcomp && rkmer > kmer) ? rkmer : kmer;
                    uint64_t key = (val & middle_mask) | kmask;
                    if (speed > 0 && ((key & 0x7fffffffffffffffULL) % 17ULL) < speed) continue;
                    uint64_t h = bbduk_mix64_avx2(key);
                    __builtin_prefetch(&tbl->bloom[h & tbl->bloom_mask], 0, 1);
                    b_keys[b_cnt] = key;
                    b_hash[b_cnt] = h;
                    b_cnt++;
                }
            }
        }
        for (uint32_t j = 0; j < b_cnt; j++) {
            uint32_t id = bbduk_table_lookup_avx2(tbl, b_keys[j], b_hash[j]);
            if (id > 0) {
                if (res.found == max_bad_kmers) {
                    res.trigger_id = id;
                    res.found++;
                    return res;
                }
                res.found++;
            }
        }
        i += 32;
    }

    uint32_t b_cnt = 0;
    for (; i < stop; i++) {
        uint8_t b = bases[i];
        uint64_t x = BASE_TO_NUM0_AVX2[b];
        uint64_t x2 = BASE_TO_COMP0_AVX2[b];
        kmer = ((kmer << 2) | x) & mask;
        rkmer = ((rkmer >> 2) | (x2 << shift2)) & mask;
        if (forbid_ns && !IS_DEFINED_AVX2[b]) {
            len = 0;
            rkmer = 0;
        } else {
            len++;
        }
        if (len >= minlen2 && i >= minlen) {
            if (qskip > 1 && (i % qskip != 0)) continue;
            uint64_t val = (rcomp && rkmer > kmer) ? rkmer : kmer;
            uint64_t key = (val & middle_mask) | kmask;
            if (speed > 0 && ((key & 0x7fffffffffffffffULL) % 17ULL) < speed) continue;
            uint64_t h = bbduk_mix64_avx2(key);
            __builtin_prefetch(&tbl->bloom[h & tbl->bloom_mask], 0, 1);
            b_keys[b_cnt] = key;
            b_hash[b_cnt] = h;
            b_cnt++;
        }
    }
    for (uint32_t j = 0; j < b_cnt; j++) {
        uint32_t id = bbduk_table_lookup_avx2(tbl, b_keys[j], b_hash[j]);
        if (id > 0) {
            if (res.found == max_bad_kmers) {
                res.trigger_id = id;
                res.found++;
                return res;
            }
            res.found++;
        }
    }
    return res;
}

#endif /* BBDUK_ARCH_X86_64 */
