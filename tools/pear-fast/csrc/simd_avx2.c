#include "simd_kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void pear_simd_count_match_n_avx2(const uint8_t *a, const uint8_t *b, size_t len,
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
        uint32_t mbits = eqbits & ~nbits;
        m += (uint32_t)__builtin_popcount(mbits);
        n += (uint32_t)__builtin_popcount(nbits);
    }

    if (i < len) {
        uint32_t tm = 0, tn = 0;
        pear_simd_count_match_n_scalar(a + i, b + i, len - i, &tm, &tn);
        m += tm;
        n += tn;
    }

    *out_matches = m;
    *out_n = n;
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
#endif
