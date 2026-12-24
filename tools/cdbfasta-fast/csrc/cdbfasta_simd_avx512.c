#include "cdbfasta_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

size_t cdbfasta_scan_fasta_starts_avx512(
    const uint8_t *buf,
    size_t len,
    uint8_t delim,
    int check_zero,
    uint64_t base_off,
    uint64_t *out,
    size_t cap) {
    size_t count = 0;
    if (len == 0) {
        return 0;
    }
    if (check_zero && buf[0] == delim) {
        if (out && count < cap) {
            out[count] = base_off;
        }
        count++;
    }
    if (len < 2) {
        return count;
    }

    const __m512i v_nl = _mm512_set1_epi8('\n');
    const __m512i v_dl = _mm512_set1_epi8((char)delim);
    size_t limit = len - 1;
    size_t i = 0;
    for (; i + 64 <= limit; i += 64) {
        __m512i v0 = _mm512_loadu_si512((const void *)(buf + i));
        __m512i v1 = _mm512_loadu_si512((const void *)(buf + i + 1));
        uint64_t m0 = (uint64_t)_mm512_cmpeq_epi8_mask(v0, v_nl);
        uint64_t m1 = (uint64_t)_mm512_cmpeq_epi8_mask(v1, v_dl);
        uint64_t mask = m0 & m1;
        if (mask) {
            if (!out) {
                count += (size_t)__builtin_popcountll(mask);
            } else {
                while (mask) {
                    unsigned bit = (unsigned)__builtin_ctzll(mask);
                    if (count < cap) {
                        out[count] = base_off + (uint64_t)(i + bit + 1);
                    }
                    count++;
                    mask &= mask - 1ull;
                }
            }
        }
    }
    for (; i < limit; i++) {
        if (buf[i] == '\n' && buf[i + 1] == delim) {
            if (out && count < cap) {
                out[count] = base_off + (uint64_t)(i + 1);
            }
            count++;
        }
    }
    return count;
}

size_t cdbfasta_scan_newlines_avx512(
    const uint8_t *buf,
    size_t len,
    uint64_t base_off,
    uint64_t *out,
    size_t cap) {
    size_t count = 0;
    const __m512i v_nl = _mm512_set1_epi8('\n');
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_nl);
        if (mask) {
            if (!out) {
                count += (size_t)__builtin_popcountll(mask);
            } else {
                while (mask) {
                    unsigned bit = (unsigned)__builtin_ctzll(mask);
                    if (count < cap) {
                        out[count] = base_off + (uint64_t)(i + bit);
                    }
                    count++;
                    mask &= mask - 1ull;
                }
            }
        }
    }
    for (; i < len; i++) {
        if (buf[i] == '\n') {
            if (out && count < cap) {
                out[count] = base_off + (uint64_t)i;
            }
            count++;
        }
    }
    return count;
}

size_t cdbfasta_find_byte_avx512(const uint8_t *buf, size_t len, uint8_t needle) {
    const __m512i v_n = _mm512_set1_epi8((char)needle);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_n);
        if (mask) {
            return i + (size_t)__builtin_ctzll(mask);
        }
    }
    for (; i < len; i++) {
        if (buf[i] == needle) {
            return i;
        }
    }
    return len;
}

void cdbfasta_ascii_tolower_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i v_a = _mm512_set1_epi8('A');
    const __m512i v_z = _mm512_set1_epi8('Z');
    const __m512i v_32 = _mm512_set1_epi8(32);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 ge_a = _mm512_cmpge_epu8_mask(v, v_a);
        __mmask64 le_z = _mm512_cmple_epu8_mask(v, v_z);
        __m512i res = _mm512_mask_add_epi8(v, ge_a & le_z, v, v_32);
        _mm512_storeu_si512((void *)(dst + i), res);
    }
    for (; i < len; i++) {
        uint8_t c = src[i];
        dst[i] = (uint8_t)((c >= 'A' && c <= 'Z') ? (c + 32u) : c);
    }
}
#endif
