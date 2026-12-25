#include "cutadapt_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <string.h>

static inline int eq_upper_tail_avx512(const uint8_t *a, const uint8_t *b_upper, size_t len) {
    size_t k = 0;
    while (k + 8 <= len) {
        uint64_t va, vb;
        memcpy(&va, a + k, 8);
        memcpy(&vb, b_upper + k, 8);
        if ((va & 0xDFDFDFDFDFDFDFDFULL) != vb) return 0;
        k += 8;
    }
    if (k + 4 <= len) {
        uint32_t va, vb;
        memcpy(&va, a + k, 4);
        memcpy(&vb, b_upper + k, 4);
        if ((va & 0xDFDFDFDFu) != vb) return 0;
        k += 4;
    }
    for (; k < len; k++) {
        if ((a[k] & 0xDFu) != b_upper[k]) {
            return 0;
        }
    }
    return 1;
}

static inline void expand_win_avx512(size_t pos, uint32_t adapt_pos, size_t exact_len,
                                     uint32_t max_err, size_t hlen,
                                     size_t *wstart, size_t *wend, int *hit) {
    size_t left_pad = (size_t)adapt_pos + (size_t)max_err;
    size_t cs = (pos > left_pad) ? (pos - left_pad) : 0;
    size_t right_add = (exact_len > adapt_pos ? (exact_len - adapt_pos) : 0) + (size_t)max_err;
    size_t ce = pos + right_add;
    if (ce > hlen) ce = hlen;
    if (!*hit) {
        *wstart = cs;
        *wend = ce;
        *hit = 1;
    } else {
        if (cs < *wstart) *wstart = cs;
        if (ce > *wend) *wend = ce;
    }
}

ptrdiff_t ca_find_exact_casei_avx512(const uint8_t *haystack, size_t hlen,
                                     const uint8_t *needle, size_t nlen) {
    if (nlen == 0) return 0;
    if (hlen < nlen) return -1;
    const size_t limit = hlen - nlen;
    const size_t count = limit + 1;
    const __m512i vmask = _mm512_set1_epi8((char)0xDF);
    const __m512i vfirst = _mm512_set1_epi8((char)needle[0]);

    if (nlen == 1) {
        if (hlen >= 64) {
            size_t i = 0;
            for (;;) {
                __m512i v = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i)), vmask);
                uint64_t m = (uint64_t)_mm512_cmpeq_epi8_mask(v, vfirst);
                if (m != 0) return (ptrdiff_t)(i + (size_t)__builtin_ctzll(m));
                if (i + 64 == hlen) break;
                i += 64;
                if (i + 64 > hlen) i = hlen - 64;
            }
            return -1;
        }
        return ca_find_exact_casei_avx2(haystack, hlen, needle, nlen);
    }

    if (count >= 64) {
        const __m512i vlast = _mm512_set1_epi8((char)needle[nlen - 1]);
        const size_t last_off = nlen - 1;
        size_t i = 0;
        for (;;) {
            __m512i v0 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i)), vmask);
            __m512i v1 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i + last_off)), vmask);
            uint64_t m = (uint64_t)(_mm512_cmpeq_epi8_mask(v0, vfirst) & _mm512_cmpeq_epi8_mask(v1, vlast));
            while (m != 0) {
                size_t pos = i + (size_t)__builtin_ctzll(m);
                if (nlen <= 2 || eq_upper_tail_avx512(haystack + pos + 1, needle + 1, nlen - 2)) {
                    return (ptrdiff_t)pos;
                }
                m &= m - 1;
            }
            if (i + 64 == count) break;
            i += 64;
            if (i + 64 > count) i = count - 64;
        }
        return -1;
    }
    return ca_find_exact_casei_avx2(haystack, hlen, needle, nlen);
}

int ca_prefilter_seeds_casei_avx512(const uint8_t *haystack, size_t hlen,
                                    const uint8_t *seeds_buf,
                                    const uint32_t *seed_offsets,
                                    const uint32_t *seed_lens,
                                    uint32_t num_seeds) {
    if (num_seeds == 0) return 1;
    if (num_seeds <= 4) {
        uint32_t min_len = seed_lens[0];
        uint32_t max_len = seed_lens[0];
        for (uint32_t s = 1; s < num_seeds; s++) {
            if (seed_lens[s] < min_len) min_len = seed_lens[s];
            if (seed_lens[s] > max_len) max_len = seed_lens[s];
        }
        if (min_len >= 2 && hlen >= (size_t)max_len + 63) {
            const __m512i vmask = _mm512_set1_epi8((char)0xDF);
            __m512i vf[4], vs1[4];
            for (uint32_t s = 0; s < num_seeds; s++) {
                const uint8_t *p = seeds_buf + seed_offsets[s];
                vf[s] = _mm512_set1_epi8((char)p[0]);
                vs1[s] = _mm512_set1_epi8((char)p[1]);
            }
            const size_t safe_end = hlen - max_len + 1;
            size_t i = 0;
            for (;;) {
                __m512i v0 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i)), vmask);
                __m512i v1 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i + 1)), vmask);
                uint64_t any = 0;
                uint64_t ms[4];
                for (uint32_t s = 0; s < num_seeds; s++) {
                    ms[s] = (uint64_t)(_mm512_cmpeq_epi8_mask(v0, vf[s]) & _mm512_cmpeq_epi8_mask(v1, vs1[s]));
                    any |= ms[s];
                }
                if (any != 0) {
                    for (uint32_t s = 0; s < num_seeds; s++) {
                        uint64_t m = ms[s];
                        if (m != 0) {
                            const uint8_t *needle = seeds_buf + seed_offsets[s];
                            const size_t nlen = seed_lens[s];
                            while (m != 0) {
                                size_t pos = i + (size_t)__builtin_ctzll(m);
                                if (nlen <= 2 || eq_upper_tail_avx512(haystack + pos + 2, needle + 2, nlen - 2)) {
                                    return 1;
                                }
                                m &= m - 1;
                            }
                        }
                    }
                }
                if (i + 64 == safe_end) break;
                i += 64;
                if (i + 64 > safe_end) i = safe_end - 64;
            }
            for (uint32_t s = 0; s < num_seeds; s++) {
                const size_t nlen = seed_lens[s];
                if (nlen < max_len && hlen >= nlen && safe_end <= hlen - nlen) {
                    const uint8_t *needle = seeds_buf + seed_offsets[s];
                    if (ca_find_exact_casei_scalar(haystack + safe_end, hlen - safe_end, needle, nlen) >= 0) {
                        return 1;
                    }
                }
            }
            return 0;
        }
    }
    return ca_prefilter_seeds_casei_avx2(haystack, hlen, seeds_buf, seed_offsets, seed_lens, num_seeds);
}

ptrdiff_t ca_scan_full_seeds_casei_avx512(
    const uint8_t *haystack, size_t hlen,
    const uint8_t *exact_needle, size_t exact_len,
    const uint8_t *seeds_buf,
    const uint32_t *seed_offsets,
    const uint32_t *seed_lens,
    const uint32_t *seed_adapt_pos,
    uint32_t num_seeds,
    uint32_t max_err,
    size_t *out_win_start,
    size_t *out_win_end) {
    if (num_seeds == 0 || num_seeds > 4) {
        return ca_scan_full_seeds_casei_scalar(
            haystack, hlen, exact_needle, exact_len,
            seeds_buf, seed_offsets, seed_lens, seed_adapt_pos,
            num_seeds, max_err, out_win_start, out_win_end);
    }
    uint32_t min_len = seed_lens[0];
    uint32_t max_len = seed_lens[0];
    for (uint32_t s = 1; s < num_seeds; s++) {
        if (seed_lens[s] < min_len) min_len = seed_lens[s];
        if (seed_lens[s] > max_len) max_len = seed_lens[s];
    }
    if (min_len < 3 || hlen < (size_t)max_len + 63) {
        return ca_scan_full_seeds_casei_avx2(
            haystack, hlen, exact_needle, exact_len,
            seeds_buf, seed_offsets, seed_lens, seed_adapt_pos,
            num_seeds, max_err, out_win_start, out_win_end);
    }

    const __m512i vmask = _mm512_set1_epi8((char)0xDF);
    __m512i vf[4], vs1[4], vs2[4], vs3[4], vs4[4];
    const int use5 = (min_len >= 5);
    for (uint32_t s = 0; s < num_seeds; s++) {
        const uint8_t *p = seeds_buf + seed_offsets[s];
        vf[s]  = _mm512_set1_epi8((char)p[0]);
        vs1[s] = _mm512_set1_epi8((char)p[1]);
        vs2[s] = _mm512_set1_epi8((char)p[2]);
        vs3[s] = use5 ? _mm512_set1_epi8((char)p[3]) : vf[s];
        vs4[s] = use5 ? _mm512_set1_epi8((char)p[4]) : vf[s];
    }

    int hit = 0;
    size_t wstart = hlen, wend = 0;
    const size_t safe_end = hlen - max_len + 1;
    size_t i = 0;
    if (use5) {
        for (;;) {
            __m512i v0 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i)), vmask);
            __m512i v1 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i + 1)), vmask);
            __m512i v2 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i + 2)), vmask);
            __m512i v3 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i + 3)), vmask);
            __m512i v4 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i + 4)), vmask);
            uint64_t any = 0;
            uint64_t ms[4];
            for (uint32_t s = 0; s < num_seeds; s++) {
                ms[s] = (uint64_t)(_mm512_cmpeq_epi8_mask(v0, vf[s]) &
                                   _mm512_cmpeq_epi8_mask(v1, vs1[s]) &
                                   _mm512_cmpeq_epi8_mask(v2, vs2[s]) &
                                   _mm512_cmpeq_epi8_mask(v3, vs3[s]) &
                                   _mm512_cmpeq_epi8_mask(v4, vs4[s]));
                any |= ms[s];
            }
            if (any != 0) {
                for (uint32_t s = 0; s < num_seeds; s++) {
                    uint64_t m = ms[s];
                    if (m != 0) {
                        const uint8_t *needle = seeds_buf + seed_offsets[s];
                        const size_t nlen = seed_lens[s];
                        while (m != 0) {
                            size_t pos = i + (size_t)__builtin_ctzll(m);
                            if (nlen <= 5 || eq_upper_tail_avx512(haystack + pos + 5, needle + 5, nlen - 5)) {
                                if (s == 0 && exact_needle && pos + exact_len <= hlen &&
                                    eq_upper_tail_avx512(haystack + pos + nlen, exact_needle + nlen, exact_len - nlen)) {
                                    return (ptrdiff_t)pos;
                                }
                                expand_win_avx512(pos, seed_adapt_pos[s], exact_len, max_err, hlen, &wstart, &wend, &hit);
                            }
                            m &= m - 1;
                        }
                    }
                }
            }
            if (i + 64 == safe_end) break;
            i += 64;
            if (i + 64 > safe_end) i = safe_end - 64;
        }
    } else {
        for (;;) {
            __m512i v0 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i)), vmask);
            __m512i v1 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i + 1)), vmask);
            __m512i v2 = _mm512_and_si512(_mm512_loadu_si512((const void *)(haystack + i + 2)), vmask);
            uint64_t any = 0;
            uint64_t ms[4];
            for (uint32_t s = 0; s < num_seeds; s++) {
                ms[s] = (uint64_t)(_mm512_cmpeq_epi8_mask(v0, vf[s]) &
                                   _mm512_cmpeq_epi8_mask(v1, vs1[s]) &
                                   _mm512_cmpeq_epi8_mask(v2, vs2[s]));
                any |= ms[s];
            }
            if (any != 0) {
                for (uint32_t s = 0; s < num_seeds; s++) {
                    uint64_t m = ms[s];
                    if (m != 0) {
                        const uint8_t *needle = seeds_buf + seed_offsets[s];
                        const size_t nlen = seed_lens[s];
                        while (m != 0) {
                            size_t pos = i + (size_t)__builtin_ctzll(m);
                            if (nlen <= 3 || eq_upper_tail_avx512(haystack + pos + 3, needle + 3, nlen - 3)) {
                                if (s == 0 && exact_needle && pos + exact_len <= hlen &&
                                    eq_upper_tail_avx512(haystack + pos + nlen, exact_needle + nlen, exact_len - nlen)) {
                                    return (ptrdiff_t)pos;
                                }
                                expand_win_avx512(pos, seed_adapt_pos[s], exact_len, max_err, hlen, &wstart, &wend, &hit);
                            }
                            m &= m - 1;
                        }
                    }
                }
            }
            if (i + 64 == safe_end) break;
            i += 64;
            if (i + 64 > safe_end) i = safe_end - 64;
        }
    }

    for (uint32_t s = 0; s < num_seeds; s++) {
        const size_t nlen = seed_lens[s];
        if (nlen < max_len && hlen >= nlen && safe_end <= hlen - nlen) {
            const uint8_t *needle = seeds_buf + seed_offsets[s];
            const size_t limit = hlen - nlen;
            for (size_t pos = safe_end; pos <= limit; pos++) {
                if ((haystack[pos] & 0xDFu) == needle[0] &&
                    (haystack[pos + 1] & 0xDFu) == needle[1] &&
                    eq_upper_tail_avx512(haystack + pos + 2, needle + 2, nlen - 2)) {
                    if (s == 0 && exact_needle && pos + exact_len <= hlen &&
                        eq_upper_tail_avx512(haystack + pos + nlen, exact_needle + nlen, exact_len - nlen)) {
                        return (ptrdiff_t)pos;
                    }
                    expand_win_avx512(pos, seed_adapt_pos[s], exact_len, max_err, hlen, &wstart, &wend, &hit);
                }
            }
        }
    }

    if (!hit) return -1;
    *out_win_start = wstart;
    *out_win_end = wend;
    return -2;
}

size_t ca_find_exact_3p_overhang_avx512(const uint8_t *read, size_t n,
                                        const uint8_t *adapt, size_t m,
                                        size_t min_ov, size_t max_ov) {
    return ca_find_exact_3p_overhang_avx2(read, n, adapt, m, min_ov, max_ov);
}

size_t ca_find_exact_5p_overhang_avx512(const uint8_t *read, size_t n,
                                        const uint8_t *adapt, size_t m,
                                        size_t min_ov, size_t max_ov) {
    return ca_find_exact_5p_overhang_avx2(read, n, adapt, m, min_ov, max_ov);
}

size_t ca_count_n_avx512(const uint8_t *seq, size_t len) {
    const __m512i vmask = _mm512_set1_epi8((char)0xDF);
    const __m512i vn = _mm512_set1_epi8('N');
    size_t count = 0;
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_and_si512(_mm512_loadu_si512((const void *)(seq + i)), vmask);
        uint64_t m = (uint64_t)_mm512_cmpeq_epi8_mask(v, vn);
        count += (size_t)__builtin_popcountll(m);
        i += 64;
    }
    for (; i < len; i++) {
        count += ((seq[i] & 0xDFu) == 'N');
    }
    return count;
}

void ca_revcomp_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    ca_revcomp_avx2(src, dst, len);
}
#endif
