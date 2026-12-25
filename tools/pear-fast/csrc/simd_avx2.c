#include "simd_kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <limits.h>
#include <stdlib.h>

static inline void count_match_n_avx2_inline(const uint8_t *a, const uint8_t *b, size_t len,
                                             uint32_t *out_matches, uint32_t *out_n) {
    uint32_t m = 0;
    uint32_t n = 0;
    size_t i = 0;

    for (; i + 32 <= len; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i vor = _mm256_or_si256(va, vb);
        uint32_t nbits = (uint32_t)_mm256_movemask_epi8(vor);
        uint32_t eqbits = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb));
        m += (uint32_t)__builtin_popcount(eqbits & ~nbits);
        n += (uint32_t)__builtin_popcount(nbits);
    }
    if (i + 16 <= len) {
        __m128i va = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(b + i));
        __m128i vor = _mm_or_si128(va, vb);
        uint32_t nbits = (uint32_t)_mm_movemask_epi8(vor);
        uint32_t eqbits = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb));
        m += (uint32_t)__builtin_popcount(eqbits & ~nbits);
        n += (uint32_t)__builtin_popcount(nbits);
        i += 16;
    }
    for (; i + 8 <= len; i += 8) {
        uint64_t wa, wb;
        __builtin_memcpy(&wa, a + i, 8);
        __builtin_memcpy(&wb, b + i, 8);
        uint64_t nmask = (wa | wb) & 0x8080808080808080ULL;
        if (nmask) n += (uint32_t)__builtin_popcountll(nmask);
        uint64_t x = wa ^ wb;
        uint64_t neq = (x | (x >> 1)) & 0x0101010101010101ULL;
        m += 8u - (uint32_t)__builtin_popcountll(neq | (nmask >> 7));
    }
    for (; i < len; ++i) {
        uint8_t ca = a[i];
        uint8_t cb = b[i];
        if ((ca | cb) & 0x80u) n++;
        else if (ca == cb) m++;
    }

    *out_matches = m;
    *out_n = n;
}

static inline uint32_t count_match_no_n_avx2_inline(const uint8_t *a, const uint8_t *b, size_t len) {
    uint32_t m = 0;
    size_t i = 0;

    for (; i + 64 <= len; i += 64) {
        __m256i va0 = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb0 = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i va1 = _mm256_loadu_si256((const __m256i *)(a + i + 32));
        __m256i vb1 = _mm256_loadu_si256((const __m256i *)(b + i + 32));
        uint32_t e0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va0, vb0));
        uint32_t e1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va1, vb1));
        m += (uint32_t)__builtin_popcountll(((uint64_t)e1 << 32) | (uint64_t)e0);
    }
    if (i + 32 <= len) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        uint32_t e = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb));
        m += (uint32_t)__builtin_popcount(e);
        i += 32;
    }
    if (i + 16 <= len) {
        __m128i va = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(b + i));
        uint32_t e = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb));
        m += (uint32_t)__builtin_popcount(e);
        i += 16;
    }
    if (i + 8 <= len) {
        uint64_t wa, wb;
        __builtin_memcpy(&wa, a + i, 8);
        __builtin_memcpy(&wb, b + i, 8);
        uint64_t x = wa ^ wb;
        uint64_t neq = (x | (x >> 1)) & 0x0101010101010101ULL;
        m += 8u - (uint32_t)__builtin_popcountll(neq);
        i += 8;
    }
    for (; i < len; ++i) {
        m += (a[i] == b[i]);
    }
    return m;
}

static inline int has_n_avx2_inline(const uint8_t *seq, size_t len) {
    size_t i = 0;
    __m256i acc = _mm256_setzero_si256();
    for (; i + 32 <= len; i += 32) {
        acc = _mm256_or_si256(acc, _mm256_loadu_si256((const __m256i *)(seq + i)));
    }
    if (_mm256_movemask_epi8(acc) != 0) return 1;
    uint64_t sacc = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        __builtin_memcpy(&w, seq + i, 8);
        sacc |= w;
    }
    if (sacc & 0x8080808080808080ULL) return 1;
    for (; i < len; ++i) {
        if (seq[i] & 0x80u) return 1;
    }
    return 0;
}

static inline uint32_t count_lowq_avx2_inline(const uint8_t *q, size_t len) {
    const __m256i v15 = _mm256_set1_epi8(15);
    uint32_t cnt = 0;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(q + i));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(v15, v));
        cnt += (uint32_t)__builtin_popcount(mask);
    }
    for (; i < len; ++i) {
        cnt += (q[i] < 15u);
    }
    return cnt;
}

void pear_simd_count_match_n_avx2(const uint8_t *a, const uint8_t *b, size_t len,
                                  uint32_t *out_matches, uint32_t *out_n) {
    count_match_n_avx2_inline(a, b, len, out_matches, out_n);
}

void pear_simd_count_bases_avx2(const uint8_t *seq, size_t len, uint64_t counts[5]) {
    uint64_t a = 0, c = 0, g = 0, t = 0;
    size_t i = 0;
    const __m256i mask_up = _mm256_set1_epi8((char)0xDF);
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');

    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(seq + i)), mask_up);
        a += (uint32_t)__builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vA)));
        c += (uint32_t)__builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vC)));
        g += (uint32_t)__builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vG)));
        t += (uint32_t)__builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vT)));
    }
    uint64_t acgt = a + c + g + t;
    uint64_t n = (i >= acgt) ? (i - acgt) : 0;
    counts[0] += a;
    counts[1] += c;
    counts[2] += g;
    counts[3] += t;
    counts[4] += n;

    if (i < len) {
        pear_simd_count_bases_scalar(seq + i, len - i, counts);
    }
}

#define PEAR_ALIGN_FN pear_simd_align_pair_avx2
#define PEAR_COUNT_MATCH_N_FN count_match_n_avx2_inline
#define PEAR_COUNT_MATCH_NO_N_FN count_match_no_n_avx2_inline
#define PEAR_COUNT_LOWQ_FN count_lowq_avx2_inline
#define PEAR_HAS_N_FN has_n_avx2_inline
#include "simd_align_impl.h"
#endif
