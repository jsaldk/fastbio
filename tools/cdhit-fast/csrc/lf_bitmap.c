#include <stdint.h>
#include <stddef.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

// PR #95 AVX2 line-bitmap (4x32 = 128 bytes/iter) for streaming FASTA line indexing.
#if defined(__x86_64__)
__attribute__((target("avx2")))
void cdf_lf_bitmap_avx2(const uint8_t* input, size_t n, uint8_t* output) {
    const __m256i lf = _mm256_set1_epi8(10);
    size_t i = 0;
    uint8_t* dst = output;
    for (; i + 128 <= n; i += 128, dst += 16) {
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(input + i)), lf));
        uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(input + i + 32)), lf));
        uint32_t m2 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(input + i + 64)), lf));
        uint32_t m3 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(input + i + 96)), lf));
        __builtin_memcpy(dst,      &m0, 4);
        __builtin_memcpy(dst + 4,  &m1, 4);
        __builtin_memcpy(dst + 8,  &m2, 4);
        __builtin_memcpy(dst + 12, &m3, 4);
    }
    for (; i + 32 <= n; i += 32, dst += 4) {
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(input + i)), lf));
        __builtin_memcpy(dst, &m0, 4);
    }
    if (i < n) {
        uint32_t mask = 0;
        size_t rem = n - i;
        for (size_t k = 0; k < rem; k++) {
            if (input[i + k] == 10) mask |= (1u << k);
        }
        size_t out_bytes = (rem + 7) >> 3;
        for (size_t b = 0; b < out_bytes; b++) {
            dst[b] = (uint8_t)(mask >> (b * 8));
        }
    }
}
#endif

void cdf_lf_bitmap_scalar(const uint8_t* input, size_t n, uint8_t* output) {
    size_t out_bytes = (n + 7) >> 3;
    for (size_t b = 0; b < out_bytes; b++) {
        uint8_t m = 0;
        size_t base = b * 8;
        size_t end = base + 8 < n ? base + 8 : n;
        for (size_t k = base; k < end; k++) {
            if (input[k] == 10) m |= (uint8_t)(1u << (k - base));
        }
        output[b] = m;
    }
}

void cdf_lf_bitmap(int level, const uint8_t* input, size_t n, uint8_t* output) {
#if defined(__x86_64__)
    if (level >= 1) {
        cdf_lf_bitmap_avx2(input, n, output);
        return;
    }
#else
    (void)level;
#endif
    cdf_lf_bitmap_scalar(input, n, output);
}
