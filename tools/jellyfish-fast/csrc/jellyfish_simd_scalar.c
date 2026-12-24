#include "jellyfish_simd.h"

static const uint8_t DNA_LUT[256] = {
    ['A'] = 0, ['a'] = 0,
    ['C'] = 1, ['c'] = 1,
    ['G'] = 2, ['g'] = 2,
    ['T'] = 3, ['t'] = 3,
    [0 ... 'A' - 1] = 0xFF,
    ['B'] = 0xFF,
    ['D' ... 'F'] = 0xFF,
    ['H' ... 'S'] = 0xFF,
    ['U' ... '`' ] = 0xFF,
    ['b'] = 0xFF,
    ['d' ... 'f'] = 0xFF,
    ['h' ... 's'] = 0xFF,
    ['u' ... 255] = 0xFF,
};

size_t jf_extract_kmers_scalar(const uint8_t *seq,
                               const uint8_t *qual,
                               size_t len,
                               uint8_t min_qual,
                               int k,
                               int canonical,
                               JfKmerState *state,
                               uint64_t *out_kmers) {
    const uint64_t mask = (1ULL << (2 * k)) - 1ULL;
    const unsigned int rev_shift = (unsigned int)(2 * (k - 1));
    const uint32_t uk = (uint32_t)k;
    uint64_t fwd = state->fwd;
    uint64_t rev = state->rev;
    uint32_t run = state->run;
    size_t out_n = 0;

    if (qual != NULL && min_qual > 0) {
        if (canonical) {
            for (size_t i = 0; i < len; ++i) {
                uint8_t c = DNA_LUT[seq[i]];
                if (c > 3 || qual[i] < min_qual) {
                    run = 0;
                    fwd = 0;
                    rev = 0;
                    continue;
                }
                fwd = ((fwd << 2) | (uint64_t)c) & mask;
                rev = (rev >> 2) | (((uint64_t)(c ^ 3u)) << rev_shift);
                if (++run >= uk) {
                    out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
                }
            }
        } else {
            for (size_t i = 0; i < len; ++i) {
                uint8_t c = DNA_LUT[seq[i]];
                if (c > 3 || qual[i] < min_qual) {
                    run = 0;
                    fwd = 0;
                    continue;
                }
                fwd = ((fwd << 2) | (uint64_t)c) & mask;
                if (++run >= uk) {
                    out_kmers[out_n++] = fwd;
                }
            }
        }
    } else {
        if (canonical) {
            for (size_t i = 0; i < len; ++i) {
                uint8_t c = DNA_LUT[seq[i]];
                if (c > 3) {
                    run = 0;
                    fwd = 0;
                    rev = 0;
                    continue;
                }
                fwd = ((fwd << 2) | (uint64_t)c) & mask;
                rev = (rev >> 2) | (((uint64_t)(c ^ 3u)) << rev_shift);
                if (++run >= uk) {
                    out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
                }
            }
        } else {
            for (size_t i = 0; i < len; ++i) {
                uint8_t c = DNA_LUT[seq[i]];
                if (c > 3) {
                    run = 0;
                    fwd = 0;
                    continue;
                }
                fwd = ((fwd << 2) | (uint64_t)c) & mask;
                if (++run >= uk) {
                    out_kmers[out_n++] = fwd;
                }
            }
        }
    }

    state->fwd = fwd;
    state->rev = rev;
    state->run = run;
    return out_n;
}
