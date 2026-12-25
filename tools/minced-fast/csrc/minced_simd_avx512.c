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

static inline __mmask64 match_exact_k_avx512(
    const uint8_t *w, const __m512i *vp, uint32_t k, __mmask64 init_mask
) {
    __mmask64 m = _mm512_mask_cmpeq_epi8_mask(init_mask, _mm512_loadu_si512((const void *)w), vp[0]);
    for (uint32_t t = 1; t < k; t++) {
        m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + t)), vp[t]);
    }
    return m;
}

static inline __mmask64 match_exact_8_avx512(
    const uint8_t *w, const __m512i *vp, __mmask64 init_mask
) {
    __mmask64 m = _mm512_mask_cmpeq_epi8_mask(init_mask, _mm512_loadu_si512((const void *)(w + 0)), vp[0]);
    m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + 1)), vp[1]);
    m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + 2)), vp[2]);
    m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + 3)), vp[3]);
    m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + 4)), vp[4]);
    m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + 5)), vp[5]);
    m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + 6)), vp[6]);
    m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + 7)), vp[7]);
    return m;
}

/*
 * Direct-sequence AVX-512BW exact k-mer repeat-pair scanner:
 * Scans up to 64 lag positions using a single chained mask register (unaligned loads only),
 * eliminating false-positive survivor loops and scalar kmer_eq calls.
 */
size_t minced_simd_scan_chunk_avx512(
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

    if (win_len <= 64u) {
        const __mmask64 win_mask = (win_len == 64u) ? ~0ULL : ((1ULL << win_len) - 1ULL);
        for (; i < vec_excl; i += (size_t)step) {
            const uint8_t *p = seq + i;
            if (!is_valid_kmer(p, k)) continue;

            __m512i vp[9];
            for (uint32_t t = 0; t < k; t++) {
                vp[t] = _mm512_set1_epi8((char)p[t]);
            }

            const uint8_t *w = p + (size_t)d_min;
            __mmask64 m = (k == 8u)
                ? match_exact_8_avx512(w, vp, win_mask)
                : match_exact_k_avx512(w, vp, k, win_mask);
            if (__builtin_expect((uint64_t)m != 0ULL, 0)) {
                if (out_n < out_cap) {
                    out_pos[out_n++] = (uint32_t)i;
                }
            }
        }
    } else {
        const size_t last_off = win_len - 64u;
        for (; i < vec_excl; i += (size_t)step) {
            const uint8_t *p = seq + i;
            if (!is_valid_kmer(p, k)) continue;

            __m512i vp[9];
            for (uint32_t t = 0; t < k; t++) {
                vp[t] = _mm512_set1_epi8((char)p[t]);
            }

            const uint8_t *base = p + (size_t)d_min;
            int found = 0;
            for (size_t off = 0; off < last_off; off += 64u) {
                __mmask64 m = (k == 8u)
                    ? match_exact_8_avx512(base + off, vp, ~0ULL)
                    : match_exact_k_avx512(base + off, vp, k, ~0ULL);
                if (__builtin_expect((uint64_t)m != 0ULL, 0)) {
                    found = 1;
                    break;
                }
            }
            if (!found) {
                __mmask64 m = (k == 8u)
                    ? match_exact_8_avx512(base + last_off, vp, ~0ULL)
                    : match_exact_k_avx512(base + last_off, vp, k, ~0ULL);
                if (__builtin_expect((uint64_t)m != 0ULL, 0)) {
                    found = 1;
                }
            }
            if (found && out_n < out_cap) {
                out_pos[out_n++] = (uint32_t)i;
            }
        }
    }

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
