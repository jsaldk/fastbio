#include "minced_simd.h"
#include <stdlib.h>

static const uint8_t BASE_LUT[256] = {
    ['A'] = 0, ['C'] = 1, ['G'] = 2, ['T'] = 3,
    ['a'] = 0, ['c'] = 1, ['g'] = 2, ['t'] = 3,
    [0 ... 64] = 4,
    [66] = 4, [68 ... 70] = 4, [72 ... 83] = 4, [85 ... 96] = 4,
    [98] = 4, [100 ... 102] = 4, [104 ... 115] = 4, [117 ... 255] = 4,
};

#define TILE_BASES 4096u
#define STACK_MAX_LAG 1024u
#define SENTINEL_PAD 16u
#define KMER_INVALID 0xFFFFFFFFu
#define KMER_PAD     0xFFFFFFFEu

static inline void build_kmers(
    const uint8_t *p,
    size_t n_kmers,
    uint32_t k,
    uint32_t *kmers
) {
    const uint32_t mask = (1u << (2u * k)) - 1u;
    const size_t total_bytes = n_kmers + (size_t)k - 1u;
    uint32_t code = 0u;
    uint32_t bad_run = 0u;
    for (size_t idx = 0; idx < total_bytes; idx++) {
        uint8_t b = BASE_LUT[p[idx]];
        if (b < 4u) {
            code = ((code << 2u) | (uint32_t)b) & mask;
            if (bad_run > 0u) bad_run--;
        } else {
            code = 0u;
            bad_run = k;
        }
        if (idx + 1u >= (size_t)k) {
            kmers[idx + 1u - (size_t)k] = (bad_run == 0u) ? code : KMER_INVALID;
        }
    }
    for (size_t i = 0; i < SENTINEL_PAD; i++) {
        kmers[n_kmers + i] = KMER_PAD;
    }
}

size_t minced_simd_scan_chunk_scalar(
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
    if (k < 1u || k > 15u || step == 0u || d_min > d_max || seq_len < (size_t)d_min + (size_t)k) {
        return 0;
    }
    size_t max_valid_excl = seq_len - (size_t)d_min - (size_t)k + 1u;
    if (end_pos_excl > max_valid_excl) end_pos_excl = max_valid_excl;
    if (start_pos >= end_pos_excl) return 0;

    uint32_t stack_buf[TILE_BASES + STACK_MAX_LAG + SENTINEL_PAD + 16u];
    uint32_t *kmers = stack_buf;
    uint32_t *heap_buf = NULL;
    size_t need_cap = (size_t)TILE_BASES + (size_t)d_max + SENTINEL_PAD + 16u;
    if ((size_t)d_max > STACK_MAX_LAG) {
        heap_buf = (uint32_t *)malloc(need_cap * sizeof(uint32_t));
        if (!heap_buf) return 0;
        kmers = heap_buf;
    }

    size_t out_n = 0;
    size_t max_kmer_start = seq_len - (size_t)k;

    for (size_t t_start = start_pos; t_start < end_pos_excl; ) {
        size_t t_end = t_start + TILE_BASES;
        if (t_end > end_pos_excl) t_end = end_pos_excl;
        /* Ensure t_end aligns with next stride position after last i in tile */
        size_t last_i = t_start + ((t_end - 1u - t_start) / (size_t)step) * (size_t)step;
        size_t max_j = last_i + (size_t)d_max;
        if (max_j > max_kmer_start) max_j = max_kmer_start;
        size_t n_kmers = max_j - t_start + 1u;

        build_kmers(seq + t_start, n_kmers, k, kmers);

        for (size_t i = t_start; i < t_end; i += (size_t)step) {
            size_t rel = i - t_start;
            uint32_t q = kmers[rel];
            if (q == KMER_INVALID) continue;
            const uint32_t *win = kmers + rel + (size_t)d_min;
            size_t wlen = (size_t)(d_max - d_min) + 1u;
            if (rel + (size_t)d_max >= n_kmers) {
                wlen = n_kmers - (rel + (size_t)d_min);
            }
            for (size_t off = 0; off < wlen; off++) {
                if (win[off] == q) {
                    if (out_n < out_cap) {
                        out_pos[out_n++] = (uint32_t)i;
                    }
                    break;
                }
            }
        }
        t_start = last_i + (size_t)step;
    }

    if (heap_buf) free(heap_buf);
    return out_n;
}
