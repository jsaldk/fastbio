#include "kmc_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

size_t kmc_extract_kmers_avx2(const uint8_t *seq,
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

    const __m256i v_df = _mm256_set1_epi8((char)0xDF);
    const __m256i v_A = _mm256_set1_epi8('A');
    const __m256i v_C = _mm256_set1_epi8('C');
    const __m256i v_G = _mm256_set1_epi8('G');
    const __m256i v_T = _mm256_set1_epi8('T');

    size_t i = 0;

    if (canonical) {
        for (; i + 32 <= len; i += 32) {
            __m256i raw = _mm256_loadu_si256((const __m256i *)(seq + i));
            __m256i up = _mm256_and_si256(raw, v_df);
            __m256i eqA = _mm256_cmpeq_epi8(up, v_A);
            __m256i eqC = _mm256_cmpeq_epi8(up, v_C);
            __m256i eqG = _mm256_cmpeq_epi8(up, v_G);
            __m256i eqT = _mm256_cmpeq_epi8(up, v_T);

            __m256i valid = _mm256_or_si256(_mm256_or_si256(eqA, eqC), _mm256_or_si256(eqG, eqT));
            uint32_t b0 = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(eqC, eqT));
            uint32_t b1 = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(eqG, eqT));
            uint32_t vmask = (uint32_t)_mm256_movemask_epi8(valid);

            if (vmask == 0xFFFFFFFFu) {
                if (run + 1 >= uk) {
                    for (int j = 0; j < 32; ++j) {
                        uint64_t c = (uint64_t)((b0 & 1u) | ((b1 & 1u) << 1));
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                        rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                        out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
                    }
                } else {
                    uint32_t need = (uk - 1u) - run;
                    int lim = (need < 32u) ? (int)need : 32;
                    int j = 0;
                    for (; j < lim; ++j) {
                        uint64_t c = (uint64_t)((b0 & 1u) | ((b1 & 1u) << 1));
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                        rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                    }
                    for (; j < 32; ++j) {
                        uint64_t c = (uint64_t)((b0 & 1u) | ((b1 & 1u) << 1));
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                        rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                        out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
                    }
                }
                run += 32u;
            } else {
                for (int j = 0; j < 32; ++j) {
                    uint32_t valid_bit = vmask & 1u;
                    uint64_t c = (uint64_t)((b0 & 1u) | ((b1 & 1u) << 1));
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
        for (; i + 32 <= len; i += 32) {
            __m256i raw = _mm256_loadu_si256((const __m256i *)(seq + i));
            __m256i up = _mm256_and_si256(raw, v_df);
            __m256i eqA = _mm256_cmpeq_epi8(up, v_A);
            __m256i eqC = _mm256_cmpeq_epi8(up, v_C);
            __m256i eqG = _mm256_cmpeq_epi8(up, v_G);
            __m256i eqT = _mm256_cmpeq_epi8(up, v_T);

            __m256i valid = _mm256_or_si256(_mm256_or_si256(eqA, eqC), _mm256_or_si256(eqG, eqT));
            uint32_t b0 = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(eqC, eqT));
            uint32_t b1 = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(eqG, eqT));
            uint32_t vmask = (uint32_t)_mm256_movemask_epi8(valid);

            if (vmask == 0xFFFFFFFFu) {
                if (run + 1 >= uk) {
                    for (int j = 0; j < 32; ++j) {
                        uint64_t c = (uint64_t)((b0 & 1u) | ((b1 & 1u) << 1));
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                        out_kmers[out_n++] = fwd;
                    }
                } else {
                    uint32_t need = (uk - 1u) - run;
                    int lim = (need < 32u) ? (int)need : 32;
                    int j = 0;
                    for (; j < lim; ++j) {
                        uint64_t c = (uint64_t)((b0 & 1u) | ((b1 & 1u) << 1));
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                    }
                    for (; j < 32; ++j) {
                        uint64_t c = (uint64_t)((b0 & 1u) | ((b1 & 1u) << 1));
                        b0 >>= 1;
                        b1 >>= 1;
                        fwd = ((fwd << 2) | c) & mask;
                        out_kmers[out_n++] = fwd;
                    }
                }
                run += 32u;
            } else {
                for (int j = 0; j < 32; ++j) {
                    uint32_t valid_bit = vmask & 1u;
                    uint64_t c = (uint64_t)((b0 & 1u) | ((b1 & 1u) << 1));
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
        out_n += kmc_extract_kmers_scalar(seq + i, len - i, k, canonical, state, out_kmers + out_n);
    }
    return out_n;
}
#endif
