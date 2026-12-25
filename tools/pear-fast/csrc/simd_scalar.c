#include "simd_kernels.h"

#include <limits.h>
#include <stdlib.h>

static inline void count_match_n_scalar_inline(const uint8_t *a, const uint8_t *b, size_t len,
                                               uint32_t *out_matches, uint32_t *out_n) {
    uint32_t m = 0;
    uint32_t n = 0;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t wa, wb;
        __builtin_memcpy(&wa, a + i, 8);
        __builtin_memcpy(&wb, b + i, 8);
        uint64_t nmask = (wa | wb) & 0x8080808080808080ULL;
        if (nmask) {
            n += (uint32_t)__builtin_popcountll(nmask);
        }
        uint64_t x = wa ^ wb;
        uint64_t neq = (x | (x >> 1)) & 0x0101010101010101ULL;
        uint64_t is_n = (nmask >> 7);
        uint64_t not_match = neq | is_n;
        m += 8u - (uint32_t)__builtin_popcountll(not_match);
    }
    for (; i < len; ++i) {
        uint8_t ca = a[i];
        uint8_t cb = b[i];
        if ((ca | cb) & 0x80u) {
            n++;
        } else if (ca == cb) {
            m++;
        }
    }
    *out_matches = m;
    *out_n = n;
}

static inline uint32_t count_match_no_n_scalar_inline(const uint8_t *a, const uint8_t *b, size_t len) {
    uint32_t m = 0;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t wa, wb;
        __builtin_memcpy(&wa, a + i, 8);
        __builtin_memcpy(&wb, b + i, 8);
        uint64_t x = wa ^ wb;
        uint64_t neq = (x | (x >> 1)) & 0x0101010101010101ULL;
        m += 8u - (uint32_t)__builtin_popcountll(neq);
    }
    for (; i < len; ++i) {
        m += (a[i] == b[i]);
    }
    return m;
}

static inline int has_n_scalar_inline(const uint8_t *seq, size_t len) {
    size_t i = 0;
    uint64_t acc = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        __builtin_memcpy(&w, seq + i, 8);
        acc |= w;
    }
    if (acc & 0x8080808080808080ULL) return 1;
    for (; i < len; ++i) {
        if (seq[i] & 0x80u) return 1;
    }
    return 0;
}

static inline uint32_t count_lowq_scalar_inline(const uint8_t *q, size_t len) {
    uint32_t cnt = 0;
    for (size_t i = 0; i < len; ++i) {
        cnt += (q[i] < 15u);
    }
    return cnt;
}

void pear_simd_count_match_n_scalar(const uint8_t *a, const uint8_t *b, size_t len,
                                    uint32_t *out_matches, uint32_t *out_n) {
    count_match_n_scalar_inline(a, b, len, out_matches, out_n);
}

void pear_simd_count_bases_scalar(const uint8_t *seq, size_t len, uint64_t counts[5]) {
    uint64_t a = 0, c = 0, g = 0, t = 0, n = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = seq[i] & 0xDFu;
        if (b == 'A') a++;
        else if (b == 'C') c++;
        else if (b == 'G') g++;
        else if (b == 'T') t++;
        else n++;
    }
    counts[0] += a;
    counts[1] += c;
    counts[2] += g;
    counts[3] += t;
    counts[4] += n;
}

#define PEAR_ALIGN_FN pear_simd_align_pair_scalar
#define PEAR_COUNT_MATCH_N_FN count_match_n_scalar_inline
#define PEAR_COUNT_MATCH_NO_N_FN count_match_no_n_scalar_inline
#define PEAR_COUNT_LOWQ_FN count_lowq_scalar_inline
#define PEAR_HAS_N_FN has_n_scalar_inline
#include "simd_align_impl.h"
