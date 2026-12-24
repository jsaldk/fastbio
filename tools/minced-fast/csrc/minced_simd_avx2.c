#include "minced_simd.h"
#include <immintrin.h>
#include <string.h>

static const uint8_t IS_BAD_BASE[256] = {
    [0 ... 255] = 1,
    ['A'] = 0, ['C'] = 0, ['G'] = 0, ['T'] = 0,
    ['a'] = 0, ['c'] = 0, ['g'] = 0, ['t'] = 0,
};

static inline int is_valid_kmer(const uint8_t *p, uint32_t k) {
    uint8_t bad = 0;
    for (uint32_t t = 0; t < k; t++) {
        bad |= IS_BAD_BASE[p[t]];
    }
    return bad == 0;
}

static inline int kmer_eq(const uint8_t *a, const uint8_t *b, uint32_t k) {
    if (k == 8u) {
        uint64_t va, vb;
        memcpy(&va, a, 8);
        memcpy(&vb, b, 8);
        return va == vb;
    }
    return memcmp(a, b, k) == 0;
}

/*
 * Direct-sequence AVX2 lag-window k-mer repeat-pair scanner:
 * Zero build_kmers pass! For each stride position `i` (i % step == 0), filters all
 * lag offsets [d_min .. d_max] using 4-byte simultaneous AVX2 comparisons (32 positions
 * per vector; default 49-bp lag window finishes in ONLY 2 vector iterations!), then
 * confirms exact k-mer match on the rare (<0.4%) survivors.
 */
size_t minced_simd_scan_chunk_avx2(
    const uint8_t *seq,
    size_t seq_len,
    size_t start_pos,
    size_t end_pos_excl,
    uint32_t k,
    uint32_t step,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t *out_pos,
    size_t out_cap
) {
    if (k < 6u || k > 9u || step == 0u || d_min > d_max || seq_len < (size_t)d_min + (size_t)k) {
        return 0;
    }
    size_t max_valid_excl = seq_len - (size_t)d_min - (size_t)k + 1u;
    if (end_pos_excl > max_valid_excl) end_pos_excl = max_valid_excl;
    if (start_pos >= end_pos_excl) return 0;

    const size_t win_len = (size_t)(d_max - d_min) + 1u;
    const size_t safe_vec_end = (seq_len >= (size_t)d_max + (size_t)k + 32u)
        ? (seq_len - (size_t)d_max - (size_t)k - 32u)
        : 0u;
    const size_t vec_excl = (end_pos_excl < safe_vec_end) ? end_pos_excl : safe_vec_end;

    const uint32_t o1 = 2u;
    const uint32_t o2 = k - 3u;
    const uint32_t o3 = k - 1u;
    size_t out_n = 0;

    size_t i = start_pos;
    if (win_len >= 32u) {
        const size_t last_off = win_len - 32u;
        for (; i < vec_excl; i += (size_t)step) {
            const uint8_t *p = seq + i;
            if (!is_valid_kmer(p, k)) continue;

            __m256i v0 = _mm256_set1_epi8((char)p[0]);
            __m256i v1 = _mm256_set1_epi8((char)p[o1]);
            __m256i v2 = _mm256_set1_epi8((char)p[o2]);
            __m256i v3 = _mm256_set1_epi8((char)p[o3]);

            const uint8_t *base = p + (size_t)d_min;
            int found = 0;

            for (size_t off = 0; off < last_off; off += 32u) {
                const uint8_t *w = base + off;
                __m256i m = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w)), v0);
                m = _mm256_and_si256(m, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + o1)), v1));
                m = _mm256_and_si256(m, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + o2)), v2));
                m = _mm256_and_si256(m, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + o3)), v3));
                uint32_t bits = (uint32_t)_mm256_movemask_epi8(m);
                while (bits != 0u) {
                    int tz = __builtin_ctz(bits);
                    if (kmer_eq(p, w + (size_t)tz, k)) {
                        found = 1;
                        break;
                    }
                    bits &= bits - 1u;
                }
                if (found) break;
            }
            if (!found) {
                const uint8_t *w = base + last_off;
                __m256i m = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w)), v0);
                m = _mm256_and_si256(m, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + o1)), v1));
                m = _mm256_and_si256(m, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + o2)), v2));
                m = _mm256_and_si256(m, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + o3)), v3));
                uint32_t bits = (uint32_t)_mm256_movemask_epi8(m);
                while (bits != 0u) {
                    int tz = __builtin_ctz(bits);
                    if (kmer_eq(p, w + (size_t)tz, k)) {
                        found = 1;
                        break;
                    }
                    bits &= bits - 1u;
                }
            }
            if (found && out_n < out_cap) {
                out_pos[out_n++] = (uint32_t)i;
            }
        }
    }

    /* Scalar tail near contig end or when win_len < 32 */
    const size_t max_kmer_start = seq_len - (size_t)k;
    for (; i < end_pos_excl; i += (size_t)step) {
        const uint8_t *p = seq + i;
        if (!is_valid_kmer(p, k)) continue;
        size_t j_end = i + (size_t)d_max;
        if (j_end > max_kmer_start) j_end = max_kmer_start;
        for (size_t j = i + (size_t)d_min; j <= j_end; j++) {
            if (kmer_eq(p, seq + j, k)) {
                if (out_n < out_cap) {
                    out_pos[out_n++] = (uint32_t)i;
                }
                break;
            }
        }
    }

    return out_n;
}
