/* SIMD diagonal Hamming match count (AVX-512BW): 64 bytes per iteration. */
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

uint32_t mmsf_hamming_eq_avx512(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0;
    uint32_t eq = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __mmask64 m = _mm512_cmpeq_epi8_mask(va, vb);
        eq += (uint32_t)__builtin_popcountll((uint64_t)m);
    }
    for (; i < len; i++) {
        eq += (uint32_t)(a[i] == b[i]);
    }
    return eq;
}
