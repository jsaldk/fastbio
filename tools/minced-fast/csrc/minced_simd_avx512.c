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
 * Direct-sequence AVX-512BW lag-window k-mer repeat-pair scanner:
 * Scans up to 64 lag positions in a SINGLE vector mask operation (default 49-bp window
 * finishes in ONE single iteration per stride position!).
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

    const uint32_t o1 = 2u;
    const uint32_t o2 = k - 3u;
    const uint32_t o3 = k - 1u;
    size_t out_n = 0;

    size_t i = start_pos;
    if (win_len <= 64u) {
        const __mmask64 win_mask = (win_len == 64u) ? ~0ULL : ((1ULL << win_len) - 1ULL);
        for (; i < vec_excl; i += (size_t)step) {
            const uint8_t *p = seq + i;
            if (!is_valid_kmer(p, k)) continue;

            __m512i v0 = _mm512_set1_epi8((char)p[0]);
            __m512i v1 = _mm512_set1_epi8((char)p[o1]);
            __m512i v2 = _mm512_set1_epi8((char)p[o2]);
            __m512i v3 = _mm512_set1_epi8((char)p[o3]);

            const uint8_t *w = p + (size_t)d_min;
            __mmask64 m = _mm512_mask_cmpeq_epi8_mask(win_mask, _mm512_loadu_si512((const void *)w), v0);
            m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + o1)), v1);
            m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + o2)), v2);
            m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + o3)), v3);

            uint64_t bits = (uint64_t)m;
            while (bits != 0ULL) {
                int tz = __builtin_ctzll(bits);
                if (kmer_eq(p, w + (size_t)tz, k)) {
                    if (out_n < out_cap) {
                        out_pos[out_n++] = (uint32_t)i;
                    }
                    break;
                }
                bits &= bits - 1ULL;
            }
        }
    } else {
        const size_t last_off = win_len - 64u;
        for (; i < vec_excl; i += (size_t)step) {
            const uint8_t *p = seq + i;
            if (!is_valid_kmer(p, k)) continue;

            __m512i v0 = _mm512_set1_epi8((char)p[0]);
            __m512i v1 = _mm512_set1_epi8((char)p[o1]);
            __m512i v2 = _mm512_set1_epi8((char)p[o2]);
            __m512i v3 = _mm512_set1_epi8((char)p[o3]);

            const uint8_t *base = p + (size_t)d_min;
            int found = 0;
            for (size_t off = 0; off < last_off; off += 64u) {
                const uint8_t *w = base + off;
                __mmask64 m = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)w), v0);
                m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + o1)), v1);
                m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + o2)), v2);
                m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + o3)), v3);
                uint64_t bits = (uint64_t)m;
                while (bits != 0ULL) {
                    int tz = __builtin_ctzll(bits);
                    if (kmer_eq(p, w + (size_t)tz, k)) {
                        found = 1;
                        break;
                    }
                    bits &= bits - 1ULL;
                }
                if (found) break;
            }
            if (!found) {
                const uint8_t *w = base + last_off;
                __mmask64 m = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)w), v0);
                m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + o1)), v1);
                m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + o2)), v2);
                m = _mm512_mask_cmpeq_epi8_mask(m, _mm512_loadu_si512((const void *)(w + o3)), v3);
                uint64_t bits = (uint64_t)m;
                while (bits != 0ULL) {
                    int tz = __builtin_ctzll(bits);
                    if (kmer_eq(p, w + (size_t)tz, k)) {
                        found = 1;
                        break;
                    }
                    bits &= bits - 1ULL;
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
