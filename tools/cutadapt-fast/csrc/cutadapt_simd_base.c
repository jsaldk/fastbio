#include "cutadapt_simd.h"

static inline int eq_upper_slice(const uint8_t *a, const uint8_t *b_upper, size_t len) {
    for (size_t k = 0; k < len; k++) {
        if ((a[k] & 0xDFu) != b_upper[k]) {
            return 0;
        }
    }
    return 1;
}

static inline void expand_win(size_t pos, uint32_t adapt_pos, size_t exact_len,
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

ptrdiff_t ca_find_exact_casei_scalar(const uint8_t *haystack, size_t hlen,
                                     const uint8_t *needle, size_t nlen) {
    if (nlen == 0) return 0;
    if (hlen < nlen) return -1;
    const size_t limit = hlen - nlen;
    const uint8_t first = needle[0];
    const uint8_t last = needle[nlen - 1];
    if (nlen == 1) {
        for (size_t i = 0; i <= limit; i++) {
            if ((haystack[i] & 0xDFu) == first) return (ptrdiff_t)i;
        }
        return -1;
    }
    for (size_t i = 0; i <= limit; i++) {
        if ((haystack[i] & 0xDFu) == first && (haystack[i + nlen - 1] & 0xDFu) == last) {
            if (nlen <= 2 || eq_upper_slice(haystack + i + 1, needle + 1, nlen - 2)) {
                return (ptrdiff_t)i;
            }
        }
    }
    return -1;
}

int ca_prefilter_seeds_casei_scalar(const uint8_t *haystack, size_t hlen,
                                    const uint8_t *seeds_buf,
                                    const uint32_t *seed_offsets,
                                    const uint32_t *seed_lens,
                                    uint32_t num_seeds) {
    for (uint32_t s = 0; s < num_seeds; s++) {
        const uint8_t *needle = seeds_buf + seed_offsets[s];
        const size_t nlen = seed_lens[s];
        if (ca_find_exact_casei_scalar(haystack, hlen, needle, nlen) >= 0) {
            return 1;
        }
    }
    return 0;
}

ptrdiff_t ca_scan_full_seeds_casei_scalar(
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
    int hit = 0;
    size_t wstart = hlen, wend = 0;
    for (uint32_t s = 0; s < num_seeds; s++) {
        const uint8_t *needle = seeds_buf + seed_offsets[s];
        const size_t nlen = seed_lens[s];
        if (hlen < nlen) continue;
        const size_t limit = hlen - nlen;
        const uint8_t b0 = needle[0];
        const uint8_t b1 = needle[nlen - 1];
        for (size_t i = 0; i <= limit; i++) {
            if ((haystack[i] & 0xDFu) == b0 && (haystack[i + nlen - 1] & 0xDFu) == b1) {
                if (nlen <= 2 || eq_upper_slice(haystack + i + 1, needle + 1, nlen - 2)) {
                    if (s == 0 && exact_needle && i + exact_len <= hlen &&
                        eq_upper_slice(haystack + i + nlen, exact_needle + nlen, exact_len - nlen)) {
                        return (ptrdiff_t)i;
                    }
                    expand_win(i, seed_adapt_pos[s], exact_len, max_err, hlen, &wstart, &wend, &hit);
                }
            }
        }
    }
    if (!hit) return -1;
    *out_win_start = wstart;
    *out_win_end = wend;
    return -2;
}

size_t ca_find_exact_3p_overhang_scalar(const uint8_t *read, size_t n,
                                        const uint8_t *adapt, size_t m,
                                        size_t min_ov, size_t max_ov) {
    size_t hi = max_ov;
    if (hi > n) hi = n;
    if (hi > m) hi = m;
    if (hi < min_ov) return 0;
    const uint8_t a0 = adapt[0];
    const uint8_t a1 = (min_ov >= 2) ? adapt[1] : 0;
    for (size_t l = hi; l >= min_ov; l--) {
        size_t start = n - l;
        if ((read[start] & 0xDFu) == a0 && (min_ov < 2 || (read[start + 1] & 0xDFu) == a1)) {
            if (l <= 2 || eq_upper_slice(read + start + 2, adapt + 2, l - 2)) {
                return l;
            }
        }
        if (l == min_ov) break;
    }
    return 0;
}

size_t ca_find_exact_5p_overhang_scalar(const uint8_t *read, size_t n,
                                        const uint8_t *adapt, size_t m,
                                        size_t min_ov, size_t max_ov) {
    size_t hi = max_ov;
    if (hi > n) hi = n;
    if (hi > m) hi = m;
    if (hi < min_ov) return 0;
    const uint8_t am1 = adapt[m - 1];
    const uint8_t am2 = (m >= 2) ? adapt[m - 2] : 0;
    for (size_t l = hi; l >= min_ov; l--) {
        if ((read[l - 1] & 0xDFu) == am1 && (l < 2 || (read[l - 2] & 0xDFu) == am2)) {
            if (l <= 2 || eq_upper_slice(read, adapt + (m - l), l - 2)) {
                return l;
            }
        }
        if (l == min_ov) break;
    }
    return 0;
}

size_t ca_count_n_scalar(const uint8_t *seq, size_t len) {
    size_t count = 0;
    for (size_t i = 0; i < len; i++) {
        count += ((seq[i] & 0xDFu) == 'N');
    }
    return count;
}

static const uint8_t RC_LUT[256] = {
    ['A'] = 'T', ['a'] = 't',
    ['T'] = 'A', ['t'] = 'a',
    ['U'] = 'A', ['u'] = 'a',
    ['C'] = 'G', ['c'] = 'g',
    ['G'] = 'C', ['g'] = 'c',
    ['N'] = 'N', ['n'] = 'n',
    ['R'] = 'Y', ['r'] = 'y',
    ['Y'] = 'R', ['y'] = 'r',
    ['S'] = 'S', ['s'] = 's',
    ['W'] = 'W', ['w'] = 'w',
    ['K'] = 'M', ['k'] = 'm',
    ['M'] = 'K', ['m'] = 'k',
    ['B'] = 'V', ['b'] = 'v',
    ['V'] = 'B', ['v'] = 'b',
    ['D'] = 'H', ['d'] = 'h',
    ['H'] = 'D', ['h'] = 'd',
};

void ca_revcomp_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; i++) {
        uint8_t b = src[len - 1 - i];
        uint8_t c = RC_LUT[b];
        dst[i] = c ? c : b;
    }
}

int ca_myers_exists_64(const uint64_t *peq, uint32_t m,
                       const uint8_t *read, size_t n,
                       uint32_t min_overlap,
                       const uint32_t *max_err_by_len,
                       uint32_t flags) {
    if (m == 0 || m > 64) return 1;
    const int start_within_seq2 = (flags & 1u) != 0;
    const int stop_within_seq1  = (flags & 2u) != 0;
    const int stop_within_seq2  = (flags & 4u) != 0;
    const int reverse_read      = (flags & 8u) != 0;

    uint64_t pv = ~0ULL;
    uint64_t mv = 0ULL;
    uint32_t score = m;
    const uint64_t high_bit = 1ULL << (m - 1);
    const uint32_t max_err_full = max_err_by_len[m];

    if (stop_within_seq2 && m >= min_overlap && score <= max_err_full) {
        return 1;
    }

    const uint64_t ph_lsb = start_within_seq2 ? 0ULL : 1ULL;

    if (!reverse_read) {
        for (size_t j = 0; j < n; j++) {
            uint64_t eq = peq[read[j]];
            uint64_t xv = eq | mv;
            uint64_t xh = (((eq & pv) + pv) ^ pv) | eq;
            uint64_t ph = mv | ~(xh | pv);
            uint64_t mh = pv & xh;
            if (ph & high_bit) {
                score++;
            } else if (mh & high_bit) {
                score--;
            }
            if (stop_within_seq2 && score <= max_err_full) {
                return 1;
            }
            ph = (ph << 1) | ph_lsb;
            mh = (mh << 1);
            pv = mh | ~(xv | ph);
            mv = ph & xv;
        }
    } else {
        for (size_t idx = n; idx > 0; idx--) {
            uint64_t eq = peq[read[idx - 1]];
            uint64_t xv = eq | mv;
            uint64_t xh = (((eq & pv) + pv) ^ pv) | eq;
            uint64_t ph = mv | ~(xh | pv);
            uint64_t mh = pv & xh;
            if (ph & high_bit) {
                score++;
            } else if (mh & high_bit) {
                score--;
            }
            if (stop_within_seq2 && score <= max_err_full) {
                return 1;
            }
            ph = (ph << 1) | ph_lsb;
            mh = (mh << 1);
            pv = mh | ~(xv | ph);
            mv = ph & xv;
        }
    }

    if (stop_within_seq1) {
        uint32_t col_score = 0;
        for (uint32_t i = 1; i <= m; i++) {
            uint64_t bit = 1ULL << (i - 1);
            if (pv & bit) {
                col_score++;
            } else if (mv & bit) {
                col_score--;
            }
            if (i >= min_overlap && col_score <= max_err_by_len[i]) {
                return 1;
            }
        }
    } else if (!stop_within_seq2) {
        if (score <= max_err_full) {
            return 1;
        }
    }

    return 0;
}

size_t ca_qual_trim_3p(const uint8_t *qual, size_t len, int cutoff, int base) {
    if (len == 0 || cutoff <= 0) return len;
    const int thresh = cutoff + base;
    if ((int)qual[len - 1] > thresh) return len;

    int s = 0;
    int max_qual = 0;
    size_t max_i = len;
    for (size_t i = len; i > 0; i--) {
        s += thresh - (int)qual[i - 1];
        if (s < 0) break;
        if (s > max_qual) {
            max_qual = s;
            max_i = i - 1;
        }
    }
    return max_i;
}

size_t ca_qual_trim_5p(const uint8_t *qual, size_t len, int cutoff, int base) {
    if (len == 0 || cutoff <= 0) return 0;
    const int thresh = cutoff + base;
    if ((int)qual[0] > thresh) return 0;

    int s = 0;
    int max_qual = 0;
    size_t max_i = 0;
    for (size_t i = 0; i < len; i++) {
        s += thresh - (int)qual[i];
        if (s < 0) break;
        if (s > max_qual) {
            max_qual = s;
            max_i = i + 1;
        }
    }
    return max_i;
}

size_t ca_nextseq_trim_3p(const uint8_t *seq, const uint8_t *qual,
                          size_t len, int cutoff, int base) {
    if (len == 0 || cutoff <= 0) return len;
    const int thresh = cutoff + base;
    const uint8_t last_b = seq[len - 1];
    if (last_b != 'G' && last_b != 'g' && (int)qual[len - 1] > thresh) {
        return len;
    }

    int s = 0;
    int max_qual = 0;
    size_t max_i = len;
    for (size_t i = len; i > 0; i--) {
        const size_t idx = i - 1;
        const uint8_t b = seq[idx];
        const int q = (int)qual[idx] - base;
        if (b == 'G' || b == 'g') {
            s += (q < cutoff) ? (cutoff - q) : 1;
        } else {
            s += cutoff - q;
        }
        if (s < 0) break;
        if (s > max_qual) {
            max_qual = s;
            max_i = idx;
        }
    }
    return max_i;
}
