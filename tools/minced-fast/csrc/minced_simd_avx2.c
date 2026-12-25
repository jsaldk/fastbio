#include "minced_simd.h"
#include <immintrin.h>
#include <string.h>

static const uint8_t IS_BAD_BASE[256] = {
    [0 ... 255] = 1,
    ['A'] = 0, ['C'] = 0, ['G'] = 0, ['T'] = 0,
    ['a'] = 0, ['c'] = 0, ['g'] = 0, ['t'] = 0,
};

static inline int is_valid_kmer(const uint8_t *p, uint32_t k) {
    if (k == 8u) {
        uint8_t bad = IS_BAD_BASE[p[0]] | IS_BAD_BASE[p[1]] | IS_BAD_BASE[p[2]] | IS_BAD_BASE[p[3]]
                    | IS_BAD_BASE[p[4]] | IS_BAD_BASE[p[5]] | IS_BAD_BASE[p[6]] | IS_BAD_BASE[p[7]];
        return bad == 0;
    }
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

static inline uint32_t match_exact_k_avx2(const uint8_t *w, const __m256i *vp, uint32_t k) {
    __m256i m = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)w), vp[0]);
    for (uint32_t t = 1; t < k; t++) {
        m = _mm256_and_si256(m, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + t)), vp[t]));
    }
    return (uint32_t)_mm256_movemask_epi8(m);
}

static inline uint32_t match_exact_8_avx2(const uint8_t *w, const __m256i *vp) {
    __m256i m0 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + 0)), vp[0]);
    __m256i m1 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + 1)), vp[1]);
    __m256i m2 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + 2)), vp[2]);
    __m256i m3 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + 3)), vp[3]);
    __m256i m4 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + 4)), vp[4]);
    __m256i m5 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + 5)), vp[5]);
    __m256i m6 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + 6)), vp[6]);
    __m256i m7 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(w + 7)), vp[7]);
    __m256i a = _mm256_and_si256(_mm256_and_si256(m0, m1), _mm256_and_si256(m2, m3));
    __m256i b = _mm256_and_si256(_mm256_and_si256(m4, m5), _mm256_and_si256(m6, m7));
    return (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(a, b));
}

/*
 * Direct-sequence AVX2 exact k-mer repeat-pair scanner:
 * Compares all k bytes in SIMD (unaligned loads only) with balanced AND reduction
 * tree, eliminating the ~19% false-positive survivor loop and scalar kmer_eq calls.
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
    const size_t safe_vec_end = (seq_len >= (size_t)d_max + (size_t)k + 64u)
        ? (seq_len - (size_t)d_max - (size_t)k - 64u)
        : 0u;
    const size_t vec_excl = (end_pos_excl < safe_vec_end) ? end_pos_excl : safe_vec_end;

    size_t out_n = 0;
    size_t i = start_pos;

    if (k == 8u && win_len > 32u && win_len <= 64u) {
        const uint32_t rem = (uint32_t)(win_len - 32u);
        const uint32_t tail_mask = (rem == 32u) ? ~0u : ((1u << rem) - 1u);
        for (; i < vec_excl; i += (size_t)step) {
            const uint8_t *p = seq + i;
            if (!is_valid_kmer(p, 8u)) continue;

            __m256i vp[8];
            vp[0] = _mm256_set1_epi8((char)p[0]);
            vp[1] = _mm256_set1_epi8((char)p[1]);
            vp[2] = _mm256_set1_epi8((char)p[2]);
            vp[3] = _mm256_set1_epi8((char)p[3]);
            vp[4] = _mm256_set1_epi8((char)p[4]);
            vp[5] = _mm256_set1_epi8((char)p[5]);
            vp[6] = _mm256_set1_epi8((char)p[6]);
            vp[7] = _mm256_set1_epi8((char)p[7]);

            const uint8_t *w = p + (size_t)d_min;
            uint32_t b0 = match_exact_8_avx2(w, vp);
            if (__builtin_expect(b0 != 0u, 0)) {
                if (out_n < out_cap) out_pos[out_n++] = (uint32_t)i;
                continue;
            }
            uint32_t b1 = match_exact_8_avx2(w + 32u, vp) & tail_mask;
            if (__builtin_expect(b1 != 0u, 0)) {
                if (out_n < out_cap) out_pos[out_n++] = (uint32_t)i;
            }
        }
    } else if (win_len >= 32u) {
        const size_t last_off = win_len - 32u;
        for (; i < vec_excl; i += (size_t)step) {
            const uint8_t *p = seq + i;
            if (!is_valid_kmer(p, k)) continue;

            __m256i vp[9];
            for (uint32_t t = 0; t < k; t++) {
                vp[t] = _mm256_set1_epi8((char)p[t]);
            }

            const uint8_t *base = p + (size_t)d_min;
            int found = 0;
            for (size_t off = 0; off < last_off; off += 32u) {
                uint32_t bits = (k == 8u)
                    ? match_exact_8_avx2(base + off, vp)
                    : match_exact_k_avx2(base + off, vp, k);
                if (__builtin_expect(bits != 0u, 0)) {
                    found = 1;
                    break;
                }
            }
            if (!found) {
                uint32_t bits = (k == 8u)
                    ? match_exact_8_avx2(base + last_off, vp)
                    : match_exact_k_avx2(base + last_off, vp, k);
                if (__builtin_expect(bits != 0u, 0)) {
                    found = 1;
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
