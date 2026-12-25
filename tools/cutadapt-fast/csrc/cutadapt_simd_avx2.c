#include "cutadapt_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#include <string.h>

static inline int eq_upper_tail_avx2(const uint8_t *a, const uint8_t *b_upper, size_t len) {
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

static inline void expand_win_avx2(size_t pos, uint32_t adapt_pos, size_t exact_len,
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

ptrdiff_t ca_find_exact_casei_avx2(const uint8_t *haystack, size_t hlen,
                                   const uint8_t *needle, size_t nlen) {
    if (nlen == 0) return 0;
    if (hlen < nlen) return -1;
    const size_t limit = hlen - nlen;
    const size_t count = limit + 1;
    const __m256i vmask = _mm256_set1_epi8((char)0xDF);
    const __m256i vfirst = _mm256_set1_epi8((char)needle[0]);

    if (nlen == 1) {
        size_t i = 0;
        while (i + 32 <= hlen) {
            __m256i v = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i)), vmask);
            uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vfirst));
            if (m != 0) return (ptrdiff_t)(i + (size_t)__builtin_ctz(m));
            i += 32;
        }
        if (hlen >= 32) {
            size_t tail = hlen - 32;
            __m256i v = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + tail)), vmask);
            uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vfirst));
            if (m != 0) return (ptrdiff_t)(tail + (size_t)__builtin_ctz(m));
            return -1;
        }
        for (; i < hlen; i++) {
            if ((haystack[i] & 0xDFu) == needle[0]) return (ptrdiff_t)i;
        }
        return -1;
    }

    const __m256i vlast = _mm256_set1_epi8((char)needle[nlen - 1]);
    const size_t last_off = nlen - 1;
    if (count >= 32) {
        size_t i = 0;
        for (;;) {
            __m256i v0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i)), vmask);
            __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i + last_off)), vmask);
            __m256i eq = _mm256_and_si256(_mm256_cmpeq_epi8(v0, vfirst), _mm256_cmpeq_epi8(v1, vlast));
            uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
            while (m != 0) {
                size_t pos = i + (size_t)__builtin_ctz(m);
                if (nlen <= 2 || eq_upper_tail_avx2(haystack + pos + 1, needle + 1, nlen - 2)) {
                    return (ptrdiff_t)pos;
                }
                m &= m - 1;
            }
            if (i + 32 == count) break;
            i += 32;
            if (i + 32 > count) i = count - 32;
        }
        return -1;
    }

    for (size_t i = 0; i <= limit; i++) {
        if ((haystack[i] & 0xDFu) == needle[0] &&
            (haystack[i + last_off] & 0xDFu) == needle[last_off]) {
            if (nlen <= 2 || eq_upper_tail_avx2(haystack + i + 1, needle + 1, nlen - 2)) {
                return (ptrdiff_t)i;
            }
        }
    }
    return -1;
}

int ca_prefilter_seeds_casei_avx2(const uint8_t *haystack, size_t hlen,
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
        if (min_len >= 5 && hlen >= 36 && hlen < (size_t)max_len + 31) {
            /* Single-vector 5-byte AVX2 path for short tails (cuts false positives 16x vs 3-byte) */
            const __m256i vmask = _mm256_set1_epi8((char)0xDF);
            __m256i v0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack)), vmask);
            __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + 1)), vmask);
            __m256i v2 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + 2)), vmask);
            __m256i v3 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + 3)), vmask);
            __m256i v4 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + 4)), vmask);
            __m256i any = _mm256_setzero_si256();
            __m256i eqs[4];
            for (uint32_t s = 0; s < num_seeds; s++) {
                const uint8_t *p = seeds_buf + seed_offsets[s];
                __m256i e01 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(v0, _mm256_set1_epi8((char)p[0])),
                    _mm256_cmpeq_epi8(v1, _mm256_set1_epi8((char)p[1])));
                __m256i e23 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(v2, _mm256_set1_epi8((char)p[2])),
                    _mm256_cmpeq_epi8(v3, _mm256_set1_epi8((char)p[3])));
                eqs[s] = _mm256_and_si256(_mm256_and_si256(e01, e23),
                                          _mm256_cmpeq_epi8(v4, _mm256_set1_epi8((char)p[4])));
                any = _mm256_or_si256(any, eqs[s]);
            }
            if (!_mm256_testz_si256(any, any)) {
                for (uint32_t s = 0; s < num_seeds; s++) {
                    const size_t nlen = seed_lens[s];
                    if (hlen < nlen) continue;
                    const size_t max_pos = hlen - nlen;
                    uint32_t m = (uint32_t)_mm256_movemask_epi8(eqs[s]);
                    if (max_pos < 31) {
                        m &= (1u << (max_pos + 1)) - 1u;
                    }
                    if (m != 0) {
                        const uint8_t *needle = seeds_buf + seed_offsets[s];
                        while (m != 0) {
                            size_t pos = (size_t)__builtin_ctz(m);
                            if (nlen <= 5 || eq_upper_tail_avx2(haystack + pos + 5, needle + 5, nlen - 5)) {
                                return 1;
                            }
                            m &= m - 1;
                        }
                    }
                }
            }
            for (uint32_t s = 0; s < num_seeds; s++) {
                const size_t nlen = seed_lens[s];
                if (hlen >= nlen + 32) {
                    const uint8_t *needle = seeds_buf + seed_offsets[s];
                    if (ca_find_exact_casei_scalar(haystack + 32, hlen - 32, needle, nlen) >= 0) {
                        return 1;
                    }
                }
            }
            return 0;
        }
        if (min_len >= 3 && hlen >= 34 && hlen < (size_t)max_len + 31) {
            /* Single-vector AVX2 path for short tails (e.g. 34..40 byte 3'/5' overhang tails) */
            const __m256i vmask = _mm256_set1_epi8((char)0xDF);
            __m256i v0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack)), vmask);
            __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + 1)), vmask);
            __m256i v2 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + 2)), vmask);
            __m256i any = _mm256_setzero_si256();
            __m256i eqs[4];
            for (uint32_t s = 0; s < num_seeds; s++) {
                const uint8_t *p = seeds_buf + seed_offsets[s];
                __m256i e01 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(v0, _mm256_set1_epi8((char)p[0])),
                    _mm256_cmpeq_epi8(v1, _mm256_set1_epi8((char)p[1])));
                eqs[s] = _mm256_and_si256(e01, _mm256_cmpeq_epi8(v2, _mm256_set1_epi8((char)p[2])));
                any = _mm256_or_si256(any, eqs[s]);
            }
            if (!_mm256_testz_si256(any, any)) {
                for (uint32_t s = 0; s < num_seeds; s++) {
                    const size_t nlen = seed_lens[s];
                    if (hlen < nlen) continue;
                    const size_t max_pos = hlen - nlen;
                    uint32_t m = (uint32_t)_mm256_movemask_epi8(eqs[s]);
                    if (max_pos < 31) {
                        m &= (1u << (max_pos + 1)) - 1u;
                    }
                    if (m != 0) {
                        const uint8_t *needle = seeds_buf + seed_offsets[s];
                        while (m != 0) {
                            size_t pos = (size_t)__builtin_ctz(m);
                            if (nlen <= 3 || eq_upper_tail_avx2(haystack + pos + 3, needle + 3, nlen - 3)) {
                                return 1;
                            }
                            m &= m - 1;
                        }
                    }
                }
            }
            /* Check any positions >= 32 (possible only if hlen - nlen >= 32) */
            for (uint32_t s = 0; s < num_seeds; s++) {
                const size_t nlen = seed_lens[s];
                if (hlen >= nlen + 32) {
                    const uint8_t *needle = seeds_buf + seed_offsets[s];
                    if (ca_find_exact_casei_scalar(haystack + 32, hlen - 32, needle, nlen) >= 0) {
                        return 1;
                    }
                }
            }
            return 0;
        }
        if (min_len >= 2 && hlen >= (size_t)max_len + 31) {
            const __m256i vmask = _mm256_set1_epi8((char)0xDF);
            __m256i vf[4], vs1[4];
            for (uint32_t s = 0; s < num_seeds; s++) {
                const uint8_t *p = seeds_buf + seed_offsets[s];
                vf[s] = _mm256_set1_epi8((char)p[0]);
                vs1[s] = _mm256_set1_epi8((char)p[1]);
            }
            const size_t safe_end = hlen - max_len + 1;
            size_t i = 0;
            for (;;) {
                __m256i v0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i)), vmask);
                __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i + 1)), vmask);
                __m256i any = _mm256_setzero_si256();
                __m256i eqs[4];
                for (uint32_t s = 0; s < num_seeds; s++) {
                    eqs[s] = _mm256_and_si256(_mm256_cmpeq_epi8(v0, vf[s]), _mm256_cmpeq_epi8(v1, vs1[s]));
                    any = _mm256_or_si256(any, eqs[s]);
                }
                if (!_mm256_testz_si256(any, any)) {
                    for (uint32_t s = 0; s < num_seeds; s++) {
                        uint32_t m = (uint32_t)_mm256_movemask_epi8(eqs[s]);
                        if (m != 0) {
                            const uint8_t *needle = seeds_buf + seed_offsets[s];
                            const size_t nlen = seed_lens[s];
                            while (m != 0) {
                                size_t pos = i + (size_t)__builtin_ctz(m);
                                if (nlen <= 2 || eq_upper_tail_avx2(haystack + pos + 2, needle + 2, nlen - 2)) {
                                    return 1;
                                }
                                m &= m - 1;
                            }
                        }
                    }
                }
                if (i + 32 == safe_end) break;
                i += 32;
                if (i + 32 > safe_end) i = safe_end - 32;
            }
            /* Check shorter seeds in the final [safe_end .. hlen - nlen] strip */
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
    return ca_prefilter_seeds_casei_scalar(haystack, hlen, seeds_buf, seed_offsets, seed_lens, num_seeds);
}

ptrdiff_t ca_scan_full_seeds_casei_avx2(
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
    if (min_len < 3 || hlen < (size_t)max_len + 31) {
        return ca_scan_full_seeds_casei_scalar(
            haystack, hlen, exact_needle, exact_len,
            seeds_buf, seed_offsets, seed_lens, seed_adapt_pos,
            num_seeds, max_err, out_win_start, out_win_end);
    }

    const __m256i vmask = _mm256_set1_epi8((char)0xDF);
    __m256i vf[4], vs1[4], vs2[4], vs3[4], vs4[4];
    const int use5 = (min_len >= 5);
    const int use4 = (min_len >= 4);
    for (uint32_t s = 0; s < num_seeds; s++) {
        const uint8_t *p = seeds_buf + seed_offsets[s];
        vf[s]  = _mm256_set1_epi8((char)p[0]);
        vs1[s] = _mm256_set1_epi8((char)p[1]);
        vs2[s] = _mm256_set1_epi8((char)p[2]);
        vs3[s] = use4 ? _mm256_set1_epi8((char)p[3]) : vf[s];
        vs4[s] = use5 ? _mm256_set1_epi8((char)p[4]) : vf[s];
    }

    int hit = 0;
    size_t wstart = hlen, wend = 0;
    const size_t safe_end = hlen - max_len + 1;
    size_t i = 0;
    if (use5) {
        for (;;) {
            __m256i v0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i)), vmask);
            __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i + 1)), vmask);
            __m256i v2 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i + 2)), vmask);
            __m256i v3 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i + 3)), vmask);
            __m256i v4 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i + 4)), vmask);
            __m256i any = _mm256_setzero_si256();
            __m256i eqs[4];
            for (uint32_t s = 0; s < num_seeds; s++) {
                __m256i e01 = _mm256_and_si256(_mm256_cmpeq_epi8(v0, vf[s]), _mm256_cmpeq_epi8(v1, vs1[s]));
                __m256i e23 = _mm256_and_si256(_mm256_cmpeq_epi8(v2, vs2[s]), _mm256_cmpeq_epi8(v3, vs3[s]));
                eqs[s] = _mm256_and_si256(_mm256_and_si256(e01, e23), _mm256_cmpeq_epi8(v4, vs4[s]));
                any = _mm256_or_si256(any, eqs[s]);
            }
            if (!_mm256_testz_si256(any, any)) {
                for (uint32_t s = 0; s < num_seeds; s++) {
                    uint32_t m = (uint32_t)_mm256_movemask_epi8(eqs[s]);
                    if (m != 0) {
                        const uint8_t *needle = seeds_buf + seed_offsets[s];
                        const size_t nlen = seed_lens[s];
                        while (m != 0) {
                            size_t pos = i + (size_t)__builtin_ctz(m);
                            if (nlen <= 5 || eq_upper_tail_avx2(haystack + pos + 5, needle + 5, nlen - 5)) {
                                if (s == 0 && exact_needle && pos + exact_len <= hlen &&
                                    eq_upper_tail_avx2(haystack + pos + nlen, exact_needle + nlen, exact_len - nlen)) {
                                    return (ptrdiff_t)pos;
                                }
                                expand_win_avx2(pos, seed_adapt_pos[s], exact_len, max_err, hlen, &wstart, &wend, &hit);
                            }
                            m &= m - 1;
                        }
                    }
                }
            }
            if (i + 32 == safe_end) break;
            i += 32;
            if (i + 32 > safe_end) i = safe_end - 32;
        }
    } else {
        for (;;) {
            __m256i v0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i)), vmask);
            __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i + 1)), vmask);
            __m256i v2 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(haystack + i + 2)), vmask);
            __m256i any = _mm256_setzero_si256();
            __m256i eqs[4];
            for (uint32_t s = 0; s < num_seeds; s++) {
                __m256i e01 = _mm256_and_si256(_mm256_cmpeq_epi8(v0, vf[s]), _mm256_cmpeq_epi8(v1, vs1[s]));
                eqs[s] = _mm256_and_si256(e01, _mm256_cmpeq_epi8(v2, vs2[s]));
                any = _mm256_or_si256(any, eqs[s]);
            }
            if (!_mm256_testz_si256(any, any)) {
                for (uint32_t s = 0; s < num_seeds; s++) {
                    uint32_t m = (uint32_t)_mm256_movemask_epi8(eqs[s]);
                    if (m != 0) {
                        const uint8_t *needle = seeds_buf + seed_offsets[s];
                        const size_t nlen = seed_lens[s];
                        while (m != 0) {
                            size_t pos = i + (size_t)__builtin_ctz(m);
                            if (nlen <= 3 || eq_upper_tail_avx2(haystack + pos + 3, needle + 3, nlen - 3)) {
                                if (s == 0 && exact_needle && pos + exact_len <= hlen &&
                                    eq_upper_tail_avx2(haystack + pos + nlen, exact_needle + nlen, exact_len - nlen)) {
                                    return (ptrdiff_t)pos;
                                }
                                expand_win_avx2(pos, seed_adapt_pos[s], exact_len, max_err, hlen, &wstart, &wend, &hit);
                            }
                            m &= m - 1;
                        }
                    }
                }
            }
            if (i + 32 == safe_end) break;
            i += 32;
            if (i + 32 > safe_end) i = safe_end - 32;
        }
    }

    /* Check shorter seeds in the tiny trailing [safe_end .. hlen - nlen] region */
    for (uint32_t s = 0; s < num_seeds; s++) {
        const size_t nlen = seed_lens[s];
        if (nlen < max_len && hlen >= nlen && safe_end <= hlen - nlen) {
            const uint8_t *needle = seeds_buf + seed_offsets[s];
            const size_t limit = hlen - nlen;
            for (size_t pos = safe_end; pos <= limit; pos++) {
                if ((haystack[pos] & 0xDFu) == needle[0] &&
                    (haystack[pos + 1] & 0xDFu) == needle[1] &&
                    eq_upper_tail_avx2(haystack + pos + 2, needle + 2, nlen - 2)) {
                    if (s == 0 && exact_needle && pos + exact_len <= hlen &&
                        eq_upper_tail_avx2(haystack + pos + nlen, exact_needle + nlen, exact_len - nlen)) {
                        return (ptrdiff_t)pos;
                    }
                    expand_win_avx2(pos, seed_adapt_pos[s], exact_len, max_err, hlen, &wstart, &wend, &hit);
                }
            }
        }
    }

    if (!hit) return -1;
    *out_win_start = wstart;
    *out_win_end = wend;
    return -2;
}

size_t ca_find_exact_3p_overhang_avx2(const uint8_t *read, size_t n,
                                      const uint8_t *adapt, size_t m,
                                      size_t min_ov, size_t max_ov) {
    size_t hi = max_ov;
    if (hi > n) hi = n;
    if (hi > m) hi = m;
    if (hi < min_ov) return 0;
    const size_t span = hi - min_ov + 1;
    if (min_ov >= 3 && n >= 34 && span <= 32) {
        const size_t base_pos = n - hi;
        const size_t load_pos = (base_pos + 34 <= n) ? base_pos : (n - 34);
        const uint32_t shift = (uint32_t)(base_pos - load_pos);
        const __m256i vmask = _mm256_set1_epi8((char)0xDF);
        const __m256i va0 = _mm256_set1_epi8((char)adapt[0]);
        const __m256i va1 = _mm256_set1_epi8((char)adapt[1]);
        const __m256i va2 = _mm256_set1_epi8((char)adapt[2]);
        __m256i v0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(read + load_pos)), vmask);
        __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(read + load_pos + 1)), vmask);
        __m256i v2 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(read + load_pos + 2)), vmask);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_and_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(v0, va0), _mm256_cmpeq_epi8(v1, va1)),
                _mm256_cmpeq_epi8(v2, va2))
        );
        mask >>= shift;
        if (span < 32) {
            mask &= (1u << span) - 1u;
        }
        while (mask != 0) {
            uint32_t bit = (uint32_t)__builtin_ctz(mask);
            size_t start = base_pos + (size_t)bit;
            size_t l = n - start;
            if (l <= 3 || eq_upper_tail_avx2(read + start + 3, adapt + 3, l - 3)) {
                return l;
            }
            mask &= mask - 1;
        }
        return 0;
    }
    if (min_ov >= 2 && n >= 33 && span <= 32) {
        const size_t base_pos = n - hi;
        /* Ensure base_pos + 33 <= n by shifting load start left if needed */
        const size_t load_pos = (base_pos + 33 <= n) ? base_pos : (n - 33);
        const uint32_t shift = (uint32_t)(base_pos - load_pos);
        const __m256i vmask = _mm256_set1_epi8((char)0xDF);
        const __m256i va0 = _mm256_set1_epi8((char)adapt[0]);
        const __m256i va1 = _mm256_set1_epi8((char)adapt[1]);
        __m256i v0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(read + load_pos)), vmask);
        __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(read + load_pos + 1)), vmask);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_and_si256(_mm256_cmpeq_epi8(v0, va0), _mm256_cmpeq_epi8(v1, va1))
        );
        mask >>= shift;
        if (span < 32) {
            mask &= (1u << span) - 1u;
        }
        while (mask != 0) {
            uint32_t bit = (uint32_t)__builtin_ctz(mask);
            size_t start = base_pos + (size_t)bit;
            size_t l = n - start;
            if (l <= 2 || eq_upper_tail_avx2(read + start + 2, adapt + 2, l - 2)) {
                return l;
            }
            mask &= mask - 1;
        }
        return 0;
    }
    return ca_find_exact_3p_overhang_scalar(read, n, adapt, m, min_ov, max_ov);
}

size_t ca_find_exact_5p_overhang_avx2(const uint8_t *read, size_t n,
                                      const uint8_t *adapt, size_t m,
                                      size_t min_ov, size_t max_ov) {
    size_t hi = max_ov;
    if (hi > n) hi = n;
    if (hi > m) hi = m;
    if (hi < min_ov) return 0;
    const size_t span = hi - min_ov + 1;
    if (min_ov >= 3 && n >= 34 && span <= 32) {
        const size_t base_pos = min_ov - 3;
        const size_t load_pos = (base_pos + 34 <= n) ? base_pos : (n - 34);
        const uint32_t shift = (uint32_t)(base_pos - load_pos);
        const __m256i vmask = _mm256_set1_epi8((char)0xDF);
        const __m256i vam3 = _mm256_set1_epi8((char)adapt[m - 3]);
        const __m256i vam2 = _mm256_set1_epi8((char)adapt[m - 2]);
        const __m256i vam1 = _mm256_set1_epi8((char)adapt[m - 1]);
        __m256i v0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(read + load_pos)), vmask);
        __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(read + load_pos + 1)), vmask);
        __m256i v2 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(read + load_pos + 2)), vmask);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_and_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(v0, vam3), _mm256_cmpeq_epi8(v1, vam2)),
                _mm256_cmpeq_epi8(v2, vam1))
        );
        mask >>= shift;
        if (span < 32) {
            mask &= (1u << span) - 1u;
        }
        while (mask != 0) {
            uint32_t bit = 31u - (uint32_t)__builtin_clz(mask);
            size_t l = min_ov + (size_t)bit;
            if (l <= 3 || eq_upper_tail_avx2(read, adapt + (m - l), l - 3)) {
                return l;
            }
            mask &= ~(1u << bit);
        }
        return 0;
    }
    if (min_ov >= 2 && n >= 33 && span <= 32) {
        /* Looking for read[l-2..l] == adapt[m-2..m] for l in [min_ov..hi], i.e. idx = l-2 in [min_ov-2 .. hi-2] */
        const size_t base_pos = min_ov - 2;
        const size_t load_pos = (base_pos + 33 <= n) ? base_pos : (n - 33);
        const uint32_t shift = (uint32_t)(base_pos - load_pos);
        const __m256i vmask = _mm256_set1_epi8((char)0xDF);
        const __m256i vam2 = _mm256_set1_epi8((char)adapt[m - 2]);
        const __m256i vam1 = _mm256_set1_epi8((char)adapt[m - 1]);
        __m256i v0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(read + load_pos)), vmask);
        __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(read + load_pos + 1)), vmask);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_and_si256(_mm256_cmpeq_epi8(v0, vam2), _mm256_cmpeq_epi8(v1, vam1))
        );
        mask >>= shift;
        if (span < 32) {
            mask &= (1u << span) - 1u;
        }
        /* Highest bit = longest overlap L! */
        while (mask != 0) {
            uint32_t bit = 31u - (uint32_t)__builtin_clz(mask);
            size_t l = min_ov + (size_t)bit;
            if (l <= 2 || eq_upper_tail_avx2(read, adapt + (m - l), l - 2)) {
                return l;
            }
            mask &= ~(1u << bit);
        }
        return 0;
    }
    return ca_find_exact_5p_overhang_scalar(read, n, adapt, m, min_ov, max_ov);
}

size_t ca_count_n_avx2(const uint8_t *seq, size_t len) {
    const __m256i vmask = _mm256_set1_epi8((char)0xDF);
    const __m256i vn = _mm256_set1_epi8('N');
    size_t count = 0;
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(seq + i)), vmask);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vn));
        count += (size_t)__builtin_popcount(m);
        i += 32;
    }
    for (; i < len; i++) {
        count += ((seq[i] & 0xDFu) == 'N');
    }
    return count;
}

void ca_revcomp_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i vrev = _mm256_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
    );
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i vN = _mm256_set1_epi8('N');

    size_t i = 0;
    while (i + 32 <= len) {
        const uint8_t *p = src + (len - i - 32);
        __m256i raw = _mm256_loadu_si256((const __m256i *)p);
        __m256i rev = _mm256_shuffle_epi8(_mm256_permute2x128_si256(raw, raw, 0x01), vrev);

        __m256i isA = _mm256_cmpeq_epi8(rev, vA);
        __m256i isC = _mm256_cmpeq_epi8(rev, vC);
        __m256i isG = _mm256_cmpeq_epi8(rev, vG);
        __m256i isT = _mm256_cmpeq_epi8(rev, vT);
        __m256i isN = _mm256_cmpeq_epi8(rev, vN);
        __m256i known = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(isA, isC), _mm256_or_si256(isG, isT)),
            isN
        );

        if ((uint32_t)_mm256_movemask_epi8(known) == 0xFFFFFFFFu) {
            __m256i out = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(isA, vT), _mm256_and_si256(isT, vA)),
                _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(isC, vG), _mm256_and_si256(isG, vC)),
                    _mm256_and_si256(isN, vN)
                )
            );
            _mm256_storeu_si256((__m256i *)(dst + i), out);
        } else {
            ca_revcomp_scalar(p, dst + i, 32);
        }
        i += 32;
    }
    if (i < len) {
        ca_revcomp_scalar(src, dst + i, len - i);
    }
}
#endif
