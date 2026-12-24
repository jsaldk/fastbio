#include "kmc_simd.h"

static const uint8_t KMC_BASE_LUT[256] = {
    ['A'] = 0, ['a'] = 0,
    ['C'] = 1, ['c'] = 1,
    ['G'] = 2, ['g'] = 2,
    ['T'] = 3, ['t'] = 3,
    [0] = 4, [1] = 4, [2] = 4, [3] = 4, [4] = 4, [5] = 4, [6] = 4, [7] = 4,
    [8] = 4, [9] = 4, [10] = 4, [11] = 4, [12] = 4, [13] = 4, [14] = 4, [15] = 4,
    [16] = 4, [17] = 4, [18] = 4, [19] = 4, [20] = 4, [21] = 4, [22] = 4, [23] = 4,
    [24] = 4, [25] = 4, [26] = 4, [27] = 4, [28] = 4, [29] = 4, [30] = 4, [31] = 4,
    [32] = 4, [33] = 4, [34] = 4, [35] = 4, [36] = 4, [37] = 4, [38] = 4, [39] = 4,
    [40] = 4, [41] = 4, [42] = 4, [43] = 4, [44] = 4, [45] = 4, [46] = 4, [47] = 4,
    [48] = 4, [49] = 4, [50] = 4, [51] = 4, [52] = 4, [53] = 4, [54] = 4, [55] = 4,
    [56] = 4, [57] = 4, [58] = 4, [59] = 4, [60] = 4, [61] = 4, [62] = 4, [63] = 4,
    [64] = 4,
    ['B'] = 4, ['D'] = 4, ['E'] = 4, ['F'] = 4, ['H'] = 4, ['I'] = 4, ['J'] = 4,
    ['K'] = 4, ['L'] = 4, ['M'] = 4, ['N'] = 4, ['O'] = 4, ['P'] = 4, ['Q'] = 4,
    ['R'] = 4, ['S'] = 4, ['U'] = 4, ['V'] = 4, ['W'] = 4, ['X'] = 4, ['Y'] = 4, ['Z'] = 4,
    [91] = 4, [92] = 4, [93] = 4, [94] = 4, [95] = 4, [96] = 4,
    ['b'] = 4, ['d'] = 4, ['e'] = 4, ['f'] = 4, ['h'] = 4, ['i'] = 4, ['j'] = 4,
    ['k'] = 4, ['l'] = 4, ['m'] = 4, ['n'] = 4, ['o'] = 4, ['p'] = 4, ['q'] = 4,
    ['r'] = 4, ['s'] = 4, ['u'] = 4, ['v'] = 4, ['w'] = 4, ['x'] = 4, ['y'] = 4, ['z'] = 4,
    [123] = 4, [124] = 4, [125] = 4, [126] = 4, [127] = 4,
    [128 ... 255] = 4
};

size_t kmc_extract_kmers_scalar(const uint8_t *seq,
                                size_t len,
                                int k,
                                int canonical,
                                KmcKmerState *state,
                                uint64_t *out_kmers) {
    const uint64_t mask = (1ULL << (2 * k)) - 1ULL;
    const unsigned int rev_shift = (unsigned int)(2 * (k - 1));
    const uint32_t uk = (uint32_t)k;

    uint64_t fwd = state->fwd;
    uint64_t rev = state->rev;
    uint32_t run = state->run;
    size_t out_n = 0;

    if (canonical) {
        for (size_t i = 0; i < len; ++i) {
            uint8_t c = KMC_BASE_LUT[seq[i]];
            if (c > 3u) {
                run = 0;
                fwd = 0;
                rev = 0;
                continue;
            }
            fwd = ((fwd << 2) | (uint64_t)c) & mask;
            rev = (rev >> 2) | ((uint64_t)(c ^ 3u) << rev_shift);
            if (++run >= uk) {
                out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
            }
        }
    } else {
        for (size_t i = 0; i < len; ++i) {
            uint8_t c = KMC_BASE_LUT[seq[i]];
            if (c > 3u) {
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

    state->fwd = fwd;
    state->rev = rev;
    state->run = run;
    return out_n;
}
