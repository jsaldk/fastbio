/* GPL-2.0-or-later. Ordered AVX2 + 64-bit active-mask leaf distance scan.
 * Preserves exact column-order FP summation with -ffp-contract=off. */
#include <stddef.h>
#include <stdint.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

static int g_leaf_avx2_ok = -1;

static inline int leaf_has_avx2_popcnt(void) {
    int v = g_leaf_avx2_ok;
    if (v < 0) {
        __builtin_cpu_init();
        v = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")) ? 1 : 0;
        g_leaf_avx2_ok = v;
    }
    return v;
}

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
        if (!mask) continue;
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

/* Bitmask-guided leaf distance for validated Profile codes (<20 or 127).
 * Intersects 64-column active masks so gappy HomFam pairs skip 64 cols/AND. */
__attribute__((target("avx2,popcnt")))
static int leaf_masked_popcnt(const unsigned char *a, const unsigned char *b,
                              const uint64_t *ma, const uint64_t *mb, int n,
                              const double *matrix, double *top) {
    const int nw = (n + 63) >> 6;
    int used = 0, diff = 0;
    double sum = 0.0;
    if (!matrix) {
        for (int w = 0; w < nw; ++w) {
            uint64_t m = ma[w] & mb[w];
            if (!m) continue;
            used += __builtin_popcountll(m);
            const int base = w << 6;
            if (base + 64 <= n) {
                unsigned mlo = (unsigned)m;
                if (mlo) {
                    unsigned same = (unsigned)_mm256_movemask_epi8(
                        _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(a + base)),
                                          _mm256_loadu_si256((const __m256i *)(b + base))));
                    diff += __builtin_popcount(mlo & ~same);
                }
                unsigned mhi = (unsigned)(m >> 32);
                if (mhi) {
                    unsigned same = (unsigned)_mm256_movemask_epi8(
                        _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(a + base + 32)),
                                          _mm256_loadu_si256((const __m256i *)(b + base + 32))));
                    diff += __builtin_popcount(mhi & ~same);
                }
            } else {
                while (m) {
                    int j = base + __builtin_ctzll(m);
                    diff += (a[j] != b[j]);
                    m &= m - 1;
                }
            }
        }
        *top = (double)diff;
        return used;
    }
    for (int w = 0; w < nw; ++w) {
        uint64_t m = ma[w] & mb[w];
        if (!m) continue;
        used += __builtin_popcountll(m);
        const int base = w << 6;
        while (m) {
            int j = base + __builtin_ctzll(m);
            sum += matrix[(size_t)a[j] * 20 + b[j]];
            m &= m - 1;
        }
    }
    *top = sum;
    return used;
}
#endif

/* Return -1 to request the existing Rust fallback. */
int ft_seq_mask(const unsigned char *a, const unsigned char *b, int n,
                const double *matrix, double *top) {
#if defined(__x86_64__) || defined(__i386__)
    if (n >= 32 && leaf_has_avx2_popcnt())
        return leaf_avx2(a, b, n, matrix, top);
#endif
    return -1;
}

int ft_seq_dist_masked(const unsigned char *a, const unsigned char *b,
                       const uint64_t *ma, const uint64_t *mb, int n,
                       const double *matrix, double *top) {
#if defined(__x86_64__) || defined(__i386__)
    if (leaf_has_avx2_popcnt())
        return leaf_masked_popcnt(a, b, ma, mb, n, matrix, top);
#endif
    const int nw = (n + 63) >> 6;
    int used = 0, diff = 0;
    double sum = 0.0;
    for (int w = 0; w < nw; ++w) {
        uint64_t m = ma[w] & mb[w];
        if (!m) continue;
        const int base = w << 6;
        while (m) {
            int j = base + __builtin_ctzll(m);
            ++used;
            if (!matrix) diff += (a[j] != b[j]);
            else sum += matrix[(size_t)a[j] * 20 + b[j]];
            m &= m - 1;
        }
    }
    *top = matrix ? sum : (double)diff;
    return used;
}
