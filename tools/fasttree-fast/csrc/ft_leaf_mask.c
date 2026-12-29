/* GPL-2.0-or-later. Experimental leaf-vs-leaf distance scan.
 * Adapt fast-mafft's bit-mask approach to FastTree's own scoring rules.
 * No table of pair scores and no changes to NJ candidate selection. */
#include <stddef.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

__attribute__((target("avx2,popcnt")))
static int leaf_avx2(const unsigned char *a, const unsigned char *b, int n,
                     const double *matrix, double *top) {
    const __m256i gap = _mm256_set1_epi8(127);
    const __m256i limit = _mm256_set1_epi8(19);
    int used = 0, diff = 0, i = 0;
    double sum = 0.0;
    for (; n - i >= 32; i += 32) {
        const __m256i x = _mm256_loadu_si256((const __m256i *)(a + i));
        const __m256i y = _mm256_loadu_si256((const __m256i *)(b + i));
        const __m256i gaps = _mm256_or_si256(_mm256_cmpeq_epi8(x, gap),
                                               _mm256_cmpeq_epi8(y, gap));
        unsigned mask = ~(unsigned)_mm256_movemask_epi8(gaps);
        used += __builtin_popcount(mask);
        if (!matrix) {
            unsigned same = (unsigned)_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, y));
            diff += __builtin_popcount(mask & ~same);
        } else {
            /* seq_dist is public. Hand arbitrary out-of-range codes back
             * to the checked Rust indexing path before any table lookup. */
            __m256i largest = _mm256_max_epu8(x, y);
            __m256i ok = _mm256_cmpeq_epi8(_mm256_min_epu8(largest, limit), largest);
            if (mask & ~(unsigned)_mm256_movemask_epi8(ok)) return -1;
            if (mask == ~0u) {
                for (int j = i; j < i + 32; ++j) sum += matrix[a[j] * 20 + b[j]];
                continue;
            }
            /* Walk set bits in column order. No horizontal FP sum. */
            while (mask) {
                int j = i + __builtin_ctz(mask);
                sum += matrix[a[j] * 20 + b[j]];
                mask &= mask - 1;
            }
        }
    }
    for (; i < n; ++i) {
        if (a[i] == 127 || b[i] == 127) continue;
        ++used;
        if (!matrix) diff += a[i] != b[i];
        else {
            if (a[i] >= 20 || b[i] >= 20) return -1;
            sum += matrix[a[i] * 20 + b[i]];
        }
    }
    *top = matrix ? sum : (double)diff;
    return used;
}
#endif

/* Return -1 to request the existing Rust fallback. */
int ft_seq_mask(const unsigned char *a, const unsigned char *b, int n,
                const double *matrix, double *top) {
#if defined(__x86_64__) || defined(__i386__)
    if (n >= 32 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt"))
        return leaf_avx2(a, b, n, matrix, top);
#endif
    return -1;
}
