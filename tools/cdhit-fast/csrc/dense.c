// Dense word-count filter for short words (small word space): every table sequence keeps a
// byte vector of saturated word counts; the shared-word count of a pair is
// sum_w min(q[w], r[w]), computed 64 (AVX-512) or 32 (AVX2) words per instruction.
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

static size_t scan_scalar(const uint8_t* q, const uint8_t* tab, size_t stride, size_t n, uint32_t thr, const uint8_t* cls,
                          uint32_t* out) {
    size_t m = 0;
    for (size_t r = 0; r < n; r++) {
        if (cls && cls[r] == 0) continue;
        const uint8_t* t = tab + r * stride;
        uint32_t s = 0;
        for (size_t k = 0; k < stride; k++) s += q[k] < t[k] ? q[k] : t[k];
        if (s >= thr) out[m++] = (uint32_t)r;
    }
    return m;
}

#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw"))) static size_t scan_avx512(const uint8_t* q, const uint8_t* tab, size_t stride,
                                                                     size_t n, uint32_t thr, const uint8_t* cls,
                                                                     uint32_t* out) {
    size_t m = 0;
    const size_t nc = stride / 64;
    const __m512i z = _mm512_setzero_si512();
    for (size_t r = 0; r < n; r++) {
        if (cls && cls[r] == 0) continue;
        const uint8_t* t = tab + r * stride;
        _mm_prefetch((const char*)(t + 4 * stride), _MM_HINT_T0);
        __m512i acc = z;
        for (size_t c = 0; c < nc; c++) {
            const __m512i a = _mm512_loadu_si512(q + 64 * c);
            const __m512i b = _mm512_loadu_si512(t + 64 * c);
            acc = _mm512_add_epi64(acc, _mm512_sad_epu8(_mm512_min_epu8(a, b), z));
        }
        const uint64_t s = (uint64_t)_mm512_reduce_add_epi64(acc);
        if (s >= thr) out[m++] = (uint32_t)r;
    }
    return m;
}

__attribute__((target("avx2"))) static size_t scan_avx2(const uint8_t* q, const uint8_t* tab, size_t stride, size_t n,
                                                        uint32_t thr, const uint8_t* cls, uint32_t* out) {
    size_t m = 0;
    const size_t nc = stride / 32;
    const __m256i z = _mm256_setzero_si256();
    for (size_t r = 0; r < n; r++) {
        if (cls && cls[r] == 0) continue;
        const uint8_t* t = tab + r * stride;
        _mm_prefetch((const char*)(t + 4 * stride), _MM_HINT_T0);
        __m256i acc = z;
        for (size_t c = 0; c < nc; c++) {
            const __m256i a = _mm256_loadu_si256((const __m256i*)(q + 32 * c));
            const __m256i b = _mm256_loadu_si256((const __m256i*)(t + 32 * c));
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_min_epu8(a, b), z));
        }
        const __m128i h = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        const uint64_t s = (uint64_t)_mm_cvtsi128_si64(h) + (uint64_t)_mm_extract_epi64(h, 1);
        if (s >= thr) out[m++] = (uint32_t)r;
    }
    return m;
}
#endif

// Rows [0, n) of `tab` (row stride `stride` bytes, a multiple of 64). Rows with cls[r] == 0
// are skipped (cls may be NULL). Writes ids whose saturated count reaches thr; returns count.
size_t cdf_dense_scan(int level, const uint8_t* q, const uint8_t* tab, size_t stride, size_t n, uint32_t thr,
                      const uint8_t* cls, uint32_t* out) {
#if defined(__x86_64__)
    if (level >= 2) return scan_avx512(q, tab, stride, n, thr, cls, out);
    if (level == 1) return scan_avx2(q, tab, stride, n, thr, cls, out);
#endif
    return scan_scalar(q, tab, stride, n, thr, cls, out);
}
