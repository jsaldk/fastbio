#include "simd_kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <limits.h>
#include <stdlib.h>

static inline void count_match_n_avx512_inline(const uint8_t *a, const uint8_t *b, size_t len,
                                               uint32_t *out_matches, uint32_t *out_n) {
    uint32_t m = 0;
    uint32_t n = 0;
    size_t i = 0;
    const __m512i nflag = _mm512_set1_epi8((char)0x80);

    for (; i + 64 <= len; i += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __m512i vor = _mm512_or_si512(va, vb);
        __mmask64 nbits = _mm512_test_epi8_mask(vor, nflag);
        __mmask64 eqbits = _mm512_cmpeq_epi8_mask(va, vb);
        m += (uint32_t)__builtin_popcountll((unsigned long long)(eqbits & ~nbits));
        n += (uint32_t)__builtin_popcountll((unsigned long long)nbits);
    }

    if (i < len) {
        __mmask64 tail = (len - i >= 64) ? ~0ULL : ((1ULL << (len - i)) - 1ULL);
        __m512i va = _mm512_maskz_loadu_epi8(tail, (const void *)(a + i));
        __m512i vb = _mm512_maskz_loadu_epi8(tail, (const void *)(b + i));
        __m512i vor = _mm512_or_si512(va, vb);
        __mmask64 nbits = _mm512_mask_test_epi8_mask(tail, vor, nflag);
        __mmask64 eqbits = _mm512_mask_cmpeq_epi8_mask(tail, va, vb);
        m += (uint32_t)__builtin_popcountll((unsigned long long)(eqbits & ~nbits));
        n += (uint32_t)__builtin_popcountll((unsigned long long)nbits);
    }

    *out_matches = m;
    *out_n = n;
}

static inline uint32_t count_match_no_n_avx512_inline(const uint8_t *a, const uint8_t *b, size_t len) {
    uint32_t m = 0;
    size_t i = 0;

    for (; i + 64 <= len; i += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __mmask64 eqbits = _mm512_cmpeq_epi8_mask(va, vb);
        m += (uint32_t)__builtin_popcountll((unsigned long long)eqbits);
    }

    if (i < len) {
        __mmask64 tail = (len - i >= 64) ? ~0ULL : ((1ULL << (len - i)) - 1ULL);
        __m512i va = _mm512_maskz_loadu_epi8(tail, (const void *)(a + i));
        __m512i vb = _mm512_maskz_loadu_epi8(tail, (const void *)(b + i));
        __mmask64 eqbits = _mm512_mask_cmpeq_epi8_mask(tail, va, vb);
        m += (uint32_t)__builtin_popcountll((unsigned long long)eqbits);
    }

    return m;
}

static inline int has_n_avx512_inline(const uint8_t *seq, size_t len) {
    const __m512i nflag = _mm512_set1_epi8((char)0x80);
    __m512i acc = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        acc = _mm512_or_si512(acc, _mm512_loadu_si512((const void *)(seq + i)));
    }
    if (i < len) {
        __mmask64 tail = (len - i >= 64) ? ~0ULL : ((1ULL << (len - i)) - 1ULL);
        acc = _mm512_or_si512(acc, _mm512_maskz_loadu_epi8(tail, (const void *)(seq + i)));
    }
    return _mm512_test_epi8_mask(acc, nflag) != 0;
}

static inline uint32_t count_lowq_avx512_inline(const uint8_t *q, size_t len) {
    const __m512i v15 = _mm512_set1_epi8(15);
    uint32_t cnt = 0;
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(q + i));
        cnt += (uint32_t)__builtin_popcountll((unsigned long long)_mm512_cmplt_epu8_mask(v, v15));
    }
    if (i < len) {
        __mmask64 tail = (len - i >= 64) ? ~0ULL : ((1ULL << (len - i)) - 1ULL);
        __m512i v = _mm512_maskz_loadu_epi8(tail, (const void *)(q + i));
        cnt += (uint32_t)__builtin_popcountll((unsigned long long)_mm512_mask_cmplt_epu8_mask(tail, v, v15));
    }
    return cnt;
}

void pear_simd_count_match_n_avx512(const uint8_t *a, const uint8_t *b, size_t len,
                                    uint32_t *out_matches, uint32_t *out_n) {
    count_match_n_avx512_inline(a, b, len, out_matches, out_n);
}

void pear_simd_count_bases_avx512(const uint8_t *seq, size_t len, uint64_t counts[5]) {
    uint64_t a = 0, c = 0, g = 0, t = 0;
    size_t i = 0;
    const __m512i mask_up = _mm512_set1_epi8((char)0xDF);
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vC = _mm512_set1_epi8('C');
    const __m512i vG = _mm512_set1_epi8('G');
    const __m512i vT = _mm512_set1_epi8('T');

    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_and_si512(_mm512_loadu_si512((const void *)(seq + i)), mask_up);
        a += (uint32_t)__builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(v, vA));
        c += (uint32_t)__builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(v, vC));
        g += (uint32_t)__builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(v, vG));
        t += (uint32_t)__builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(v, vT));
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

#define PEAR_ALIGN_FN pear_simd_align_pair_avx512
#define PEAR_COUNT_MATCH_N_FN count_match_n_avx512_inline
#define PEAR_COUNT_MATCH_NO_N_FN count_match_no_n_avx512_inline
#define PEAR_COUNT_LOWQ_FN count_lowq_avx512_inline
#define PEAR_HAS_N_FN has_n_avx512_inline
#include "simd_align_impl.h"
#endif
