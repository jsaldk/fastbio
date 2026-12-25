#include "ufasta_simd.h"
#include <immintrin.h>

size_t ufasta_find_byte_avx2(const uint8_t *buf, size_t len, uint8_t needle) {
    const __m256i target = _mm256_set1_epi8((char)needle);
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i eq = _mm256_cmpeq_epi8(v, target);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
        if (mask != 0) {
            return i + (size_t)__builtin_ctz(mask);
        }
        i += 32;
    }
    for (; i < len; ++i) {
        if (buf[i] == needle) return i;
    }
    return len;
}

uint64_t ufasta_count_byte_avx2(const uint8_t *buf, size_t len, uint8_t needle) {
    const __m256i target = _mm256_set1_epi8((char)needle);
    const __m256i zero = _mm256_setzero_si256();
    uint64_t total = 0;
    size_t i = 0;
    while (i + 32 * 8 <= len) {
        __m256i acc = _mm256_setzero_si256();
        for (int u = 0; u < 8; ++u) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i + (size_t)u * 32));
            __m256i eq = _mm256_cmpeq_epi8(v, target);
            acc = _mm256_sub_epi8(acc, eq);
        }
        __m256i sad = _mm256_sad_epu8(acc, zero);
        uint64_t lanes[4];
        _mm256_storeu_si256((__m256i *)lanes, sad);
        total += lanes[0] + lanes[1] + lanes[2] + lanes[3];
        i += 32 * 8;
    }
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i eq = _mm256_cmpeq_epi8(v, target);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
        total += (uint64_t)__builtin_popcount(mask);
        i += 32;
    }
    for (; i < len; ++i) {
        total += (buf[i] == needle);
    }
    return total;
}

static inline size_t copy_strip_nl_from_mask_avx2(const uint8_t *src, uint32_t mask, uint8_t *dst) {
    size_t out = 0;
    size_t prev = 0;
    while (mask != 0) {
        size_t pos = (size_t)__builtin_ctz(mask);
        size_t span = pos - prev;
        if (span > 0) {
            __builtin_memcpy(dst + out, src + prev, span);
            out += span;
        }
        prev = pos + 1;
        mask &= mask - 1;
    }
    if (prev < 32) {
        __builtin_memcpy(dst + out, src + prev, 32 - prev);
        out += 32 - prev;
    }
    return out;
}

static inline int is_ascii_ws(uint8_t c) {
    return c == '\n' || c == '\r' || c == ' ' || c == '\t' || c == '\v' || c == '\f';
}

size_t ufasta_copy_strip_nl_avx2(const uint8_t *src, size_t len, uint8_t *dst) {
    const __m256i nl = _mm256_set1_epi8('\n');
    size_t i = 0;
    size_t out = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i eq = _mm256_cmpeq_epi8(v, nl);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
        if (mask == 0) {
            _mm256_storeu_si256((__m256i *)(dst + out), v);
            out += 32;
        } else {
            out += copy_strip_nl_from_mask_avx2(src + i, mask, dst + out);
        }
        i += 32;
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        if (c != '\n') dst[out++] = c;
    }
    return out;
}

size_t ufasta_copy_strip_ws_avx2(const uint8_t *src, size_t len, uint8_t *dst) {
    const __m256i sp = _mm256_set1_epi8(' ');
    size_t i = 0;
    size_t out = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        /* Every ASCII whitespace char ('\t', '\n', '\v', '\f', '\r', ' ') is <= ' ' */
        __m256i gt = _mm256_cmpgt_epi8(v, sp);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(gt);
        if (mask == 0xFFFFFFFFu) {
            _mm256_storeu_si256((__m256i *)(dst + out), v);
            out += 32;
        } else {
            uint32_t le_mask = ~mask;
            size_t prev = 0;
            while (le_mask != 0) {
                size_t pos = (size_t)__builtin_ctz(le_mask);
                if (is_ascii_ws(src[i + pos])) {
                    size_t span = pos - prev;
                    if (span > 0) {
                        __builtin_memcpy(dst + out, src + i + prev, span);
                        out += span;
                    }
                    prev = pos + 1;
                }
                le_mask &= le_mask - 1;
            }
            if (prev < 32) {
                __builtin_memcpy(dst + out, src + i + prev, 32 - prev);
                out += 32 - prev;
            }
        }
        i += 32;
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        if (!is_ascii_ws(c)) {
            dst[out++] = c;
        }
    }
    return out;
}

size_t ufasta_copy_strip_nl_case_avx2(const uint8_t *src, size_t len, uint8_t *dst, int to_upper, int strip_ws) {
    const __m256i nl = _mm256_set1_epi8('\n');
    const __m256i sp = _mm256_set1_epi8(' ');
    const __m256i lo_bound = _mm256_set1_epi8((char)('a' - 1));
    const __m256i lo_hi = _mm256_set1_epi8((char)('z' + 1));
    const __m256i up_bound = _mm256_set1_epi8((char)('A' - 1));
    const __m256i up_hi = _mm256_set1_epi8((char)('Z' + 1));
    const __m256i delta32 = _mm256_set1_epi8(32);

    size_t i = 0;
    size_t out = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        uint32_t bad_mask;
        if (strip_ws) {
            bad_mask = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(v, sp));
        } else {
            bad_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, nl));
        }
        if (to_upper > 0) {
            __m256i m = _mm256_and_si256(_mm256_cmpgt_epi8(v, lo_bound), _mm256_cmpgt_epi8(lo_hi, v));
            v = _mm256_sub_epi8(v, _mm256_and_si256(m, delta32));
        } else if (to_upper < 0) {
            __m256i m = _mm256_and_si256(_mm256_cmpgt_epi8(v, up_bound), _mm256_cmpgt_epi8(up_hi, v));
            v = _mm256_add_epi8(v, _mm256_and_si256(m, delta32));
        }
        if (bad_mask == 0) {
            _mm256_storeu_si256((__m256i *)(dst + out), v);
            out += 32;
        } else if (!strip_ws) {
            uint8_t tmp[32];
            _mm256_storeu_si256((__m256i *)tmp, v);
            out += copy_strip_nl_from_mask_avx2(tmp, bad_mask, dst + out);
        } else {
            uint8_t tmp[32];
            _mm256_storeu_si256((__m256i *)tmp, v);
            size_t prev = 0;
            while (bad_mask != 0) {
                size_t pos = (size_t)__builtin_ctz(bad_mask);
                if (is_ascii_ws(tmp[pos])) {
                    size_t span = pos - prev;
                    if (span > 0) {
                        __builtin_memcpy(dst + out, tmp + prev, span);
                        out += span;
                    }
                    prev = pos + 1;
                }
                bad_mask &= bad_mask - 1;
            }
            if (prev < 32) {
                __builtin_memcpy(dst + out, tmp + prev, 32 - prev);
                out += 32 - prev;
            }
        }
        i += 32;
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        if (strip_ws) {
            if (is_ascii_ws(c)) continue;
        } else if (c == '\n') {
            continue;
        }
        if (to_upper > 0 && c >= 'a' && c <= 'z') c -= 32;
        else if (to_upper < 0 && c >= 'A' && c <= 'Z') c += 32;
        dst[out++] = c;
    }
    return out;
}

void ufasta_revcomp_bytes_avx2(const uint8_t *src, size_t len, uint8_t *dst) {
    const __m256i rev_idx = _mm256_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
    );
    const __m256i bit_case = _mm256_set1_epi8(0x20);
    const __m256i off_a = _mm256_set1_epi8('A');
    const __m256i max_25 = _mm256_set1_epi8(25);
    const __m256i lut_delta_lo = _mm256_setr_epi8(
        'T'-'A', 0, 'G'-'C', 0, 0, 0, 'C'-'G', 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        'T'-'A', 0, 'G'-'C', 0, 0, 0, 'C'-'G', 0,
        0, 0, 0, 0, 0, 0, 0, 0
    );
    const __m256i lut_delta_hi = _mm256_setr_epi8(
        0, 0, 0, 'A'-'T', 'A'-'U', 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 'A'-'T', 'A'-'U', 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0
    );
    const __m256i sixteen = _mm256_set1_epi8(16);

    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i upper = _mm256_andnot_si256(bit_case, v);
        __m256i idx = _mm256_sub_epi8(upper, off_a);
        /* Only apply delta when 0 <= idx <= 25 (unsigned check via saturating sub or cmp) */
        __m256i valid = _mm256_cmpeq_epi8(_mm256_max_epu8(idx, max_25), max_25);
        __m256i dlo = _mm256_shuffle_epi8(lut_delta_lo, idx);
        __m256i idx_hi = _mm256_sub_epi8(idx, sixteen);
        __m256i dhi = _mm256_shuffle_epi8(lut_delta_hi, idx_hi);
        __m256i is_hi = _mm256_cmpgt_epi8(idx, _mm256_set1_epi8(15));
        __m256i delta = _mm256_blendv_epi8(dlo, dhi, is_hi);
        delta = _mm256_and_si256(delta, valid);
        __m256i comp = _mm256_add_epi8(v, delta);
        __m256i rev_lanes = _mm256_shuffle_epi8(comp, rev_idx);
        __m256i rev = _mm256_permute2x128_si256(rev_lanes, rev_lanes, 0x01);
        _mm256_storeu_si256((__m256i *)(dst + len - i - 32), rev);
        i += 32;
    }
    for (; i < len; ++i) {
        dst[len - 1 - i] = ufasta_comp_lut[src[i]];
    }
}
