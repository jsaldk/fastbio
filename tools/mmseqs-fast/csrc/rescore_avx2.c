/* SIMD diagonal Hamming match count (AVX2): 32 bytes per iteration. */
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

uint32_t mmsf_hamming_eq_avx2(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0;
    uint32_t eq = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb));
        eq += (uint32_t)__builtin_popcount(m);
    }
    for (; i < len; i++) {
        eq += (uint32_t)(a[i] == b[i]);
    }
    return eq;
}
