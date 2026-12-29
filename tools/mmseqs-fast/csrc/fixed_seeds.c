/* Compile the six supported MMseqs target seed shapes into straight-line
 * loads. This file is also the kernel used by the optional JIT trial.
 * Input is encoded. Caller reserves n-span+1 output words.
 */
#include <stddef.h>
#include <stdint.h>

static inline size_t scan(const uint8_t *seq, size_t n, const int8_t *diag,
                          int threshold, uint64_t *out, const uint8_t *offset,
                          size_t k, size_t span) {
    if (n < span) return 0;
    /* Fold validity into the diagonal table. Even six +127 scores cannot
     * offset one -1024. With scoring disabled every valid word scores 0. */
    int16_t score_of[256];
    for (unsigned i = 0; i < 20; ++i) score_of[i] = threshold > 0 ? diag[i] : 0;
    for (unsigned i = 20; i < 256; ++i) score_of[i] = -1024;
    if (threshold < 0) threshold = 0;
    size_t count = 0;
    for (size_t pos = 0; pos <= n - span; ++pos) {
        uint32_t key = 0, power = 1;
        int score = 0;
        for (size_t j = 0; j < k; ++j) {
            uint8_t c = seq[pos + offset[j]];
            score += score_of[c];
            key += power * c;
            power *= 20;
        }
        /* Write at most one word per window. The next valid seed overwrites
         * any rejected word. Keep the low 16 position bits as in index.rs. */
        out[count] = ((uint64_t)key << 16) | (uint16_t)pos;
        count += score >= threshold;
    }
    return count;
}

static inline size_t fixed(const uint8_t *seq, size_t n, const int8_t *diag,
                           int threshold, uint64_t *out, unsigned shape) {
    static const uint8_t dense[] = {0, 1, 2, 3, 4, 5, 6};
    static const uint8_t s5[] = {0, 1, 4, 9, 11};
    static const uint8_t s6[] = {0, 1, 3, 5, 8, 9};
    static const uint8_t s7[] = {0, 1, 3, 5, 6, 9, 10};
    switch (shape) {
    case 5: return scan(seq, n, diag, threshold, out, dense, 5, 5);
    case 6: return scan(seq, n, diag, threshold, out, dense, 6, 6);
    case 7: return scan(seq, n, diag, threshold, out, dense, 7, 7);
    case 15: return scan(seq, n, diag, threshold, out, s5, 5, 12);
    case 16: return scan(seq, n, diag, threshold, out, s6, 6, 10);
    case 17: return scan(seq, n, diag, threshold, out, s7, 7, 11);
    default: return 0;
    }
}

#ifndef JIT_TRIAL
size_t mmsf_fixed_seeds(const uint8_t *seq, size_t n, const int8_t *diag,
                        int threshold, uint64_t *out, unsigned shape) {
    return fixed(seq, n, diag, threshold, out, shape);
}
#endif
