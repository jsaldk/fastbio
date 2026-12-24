#include "cdbfasta_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

size_t cdbfasta_scan_fasta_starts_avx2(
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

    const __m256i v_nl = _mm256_set1_epi8('\n');
    const __m256i v_dl = _mm256_set1_epi8((char)delim);
    size_t limit = len - 1;
    size_t i = 0;
    for (; i + 32 <= limit; i += 32) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + 1));
        __m256i eq0 = _mm256_cmpeq_epi8(v0, v_nl);
        __m256i eq1 = _mm256_cmpeq_epi8(v1, v_dl);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(eq0, eq1));
        if (mask) {
            if (!out) {
                count += (size_t)__builtin_popcount(mask);
            } else {
                while (mask) {
                    unsigned bit = (unsigned)__builtin_ctz(mask);
                    if (count < cap) {
                        out[count] = base_off + (uint64_t)(i + bit + 1);
                    }
                    count++;
                    mask &= mask - 1u;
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

size_t cdbfasta_scan_newlines_avx2(
    const uint8_t *buf,
    size_t len,
    uint64_t base_off,
    uint64_t *out,
    size_t cap) {
    size_t count = 0;
    const __m256i v_nl = _mm256_set1_epi8('\n');
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_nl));
        if (mask) {
            if (!out) {
                count += (size_t)__builtin_popcount(mask);
            } else {
                while (mask) {
                    unsigned bit = (unsigned)__builtin_ctz(mask);
                    if (count < cap) {
                        out[count] = base_off + (uint64_t)(i + bit);
                    }
                    count++;
                    mask &= mask - 1u;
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

size_t cdbfasta_find_byte_avx2(const uint8_t *buf, size_t len, uint8_t needle) {
    const __m256i v_n = _mm256_set1_epi8((char)needle);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_n));
        if (mask) {
            return i + (size_t)__builtin_ctz(mask);
        }
    }
    for (; i < len; i++) {
        if (buf[i] == needle) {
            return i;
        }
    }
    return len;
}

void cdbfasta_ascii_tolower_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i v_sub = _mm256_set1_epi8((char)('A' + 128));
    const __m256i v_rng = _mm256_set1_epi8((char)(26 - 128));
    const __m256i v_32 = _mm256_set1_epi8(32);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(src + i));
        __m256i shifted = _mm256_sub_epi8(v, v_sub);
        __m256i is_upper = _mm256_cmpgt_epi8(v_rng, shifted);
        __m256i add = _mm256_and_si256(is_upper, v_32);
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), _mm256_add_epi8(v, add));
    }
    for (; i < len; i++) {
        uint8_t c = src[i];
        dst[i] = (uint8_t)((c >= 'A' && c <= 'Z') ? (c + 32u) : c);
    }
}
#endif
