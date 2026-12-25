#include "kmc_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

size_t kmc_extract_kmers_avx512(const uint8_t *seq,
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

    const __m512i v_df = _mm512_set1_epi8((char)0xDF);
    const __m512i v_A = _mm512_set1_epi8('A');
    const __m512i v_C = _mm512_set1_epi8('C');
    const __m512i v_G = _mm512_set1_epi8('G');
    const __m512i v_T = _mm512_set1_epi8('T');

    size_t i = 0;

    if (canonical) {
        for (; i + 64 <= len; i += 64) {
            __m512i raw = _mm512_loadu_si512((const void *)(seq + i));
            __m512i up = _mm512_and_si512(raw, v_df);
            uint64_t mA = (uint64_t)_mm512_cmpeq_epi8_mask(up, v_A);
            uint64_t mC = (uint64_t)_mm512_cmpeq_epi8_mask(up, v_C);
            uint64_t mG = (uint64_t)_mm512_cmpeq_epi8_mask(up, v_G);
            uint64_t mT = (uint64_t)_mm512_cmpeq_epi8_mask(up, v_T);

            uint64_t b0 = mC | mT;
            uint64_t b1 = mG | mT;
            uint64_t vmask = (mA | mC) | (mG | mT);

            if (vmask == ~0ULL) {
                if (run + 1 >= uk) {
                    for (int j = 0; j < 64; ++j) {
                        uint64_t c = (b0 & 1ULL) | ((b1 & 1ULL) << 1);
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                        rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                        out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
                    }
                } else {
                    uint32_t need = (uk - 1u) - run;
                    int lim = (need < 64u) ? (int)need : 64;
                    int j = 0;
                    for (; j < lim; ++j) {
                        uint64_t c = (b0 & 1ULL) | ((b1 & 1ULL) << 1);
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                        rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                    }
                    for (; j < 64; ++j) {
                        uint64_t c = (b0 & 1ULL) | ((b1 & 1ULL) << 1);
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                        rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                        out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
                    }
                }
                run += 64u;
            } else {
                for (int j = 0; j < 64; ++j) {
                    uint64_t valid_bit = vmask & 1ULL;
                    uint64_t c = (b0 & 1ULL) | ((b1 & 1ULL) << 1);
                    vmask >>= 1;
                    b0 >>= 1;
                    b1 >>= 1;
                    if (!valid_bit) {
                        run = 0;
                        fwd = 0;
                        rev = 0;
                        continue;
                    }
                    fwd = ((fwd << 2) | c) & mask;
                    rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                    if (++run >= uk) {
                        out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
                    }
                }
            }
        }
    } else {
        for (; i + 64 <= len; i += 64) {
            __m512i raw = _mm512_loadu_si512((const void *)(seq + i));
            __m512i up = _mm512_and_si512(raw, v_df);
            uint64_t mA = (uint64_t)_mm512_cmpeq_epi8_mask(up, v_A);
            uint64_t mC = (uint64_t)_mm512_cmpeq_epi8_mask(up, v_C);
            uint64_t mG = (uint64_t)_mm512_cmpeq_epi8_mask(up, v_G);
            uint64_t mT = (uint64_t)_mm512_cmpeq_epi8_mask(up, v_T);

            uint64_t b0 = mC | mT;
            uint64_t b1 = mG | mT;
            uint64_t vmask = (mA | mC) | (mG | mT);

            if (vmask == ~0ULL) {
                if (run + 1 >= uk) {
                    for (int j = 0; j < 64; ++j) {
                        uint64_t c = (b0 & 1ULL) | ((b1 & 1ULL) << 1);
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                        out_kmers[out_n++] = fwd;
                    }
                } else {
                    uint32_t need = (uk - 1u) - run;
                    int lim = (need < 64u) ? (int)need : 64;
                    int j = 0;
                    for (; j < lim; ++j) {
                        uint64_t c = (b0 & 1ULL) | ((b1 & 1ULL) << 1);
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                    }
                    for (; j < 64; ++j) {
                        uint64_t c = (b0 & 1ULL) | ((b1 & 1ULL) << 1);
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                        out_kmers[out_n++] = fwd;
                    }
                }
                run += 64u;
            } else {
                for (int j = 0; j < 64; ++j) {
                    uint64_t valid_bit = vmask & 1ULL;
                    uint64_t c = (b0 & 1ULL) | ((b1 & 1ULL) << 1);
                    vmask >>= 1;
                    b0 >>= 1;
                    b1 >>= 1;
                    if (!valid_bit) {
                        run = 0;
                        fwd = 0;
                        continue;
                    }
                    fwd = ((fwd << 2) | c) & mask;
                    if (++run >= uk) {
                        out_kmers[out_n++] = fwd;
                    }
                }
            }
        }
    }

    state->fwd = fwd;
    state->rev = rev;
    state->run = run;
    if (i < len) {
        out_n += kmc_extract_kmers_avx2(seq + i, len - i, k, canonical, state, out_kmers + out_n);
    }
    return out_n;
}
#endif
