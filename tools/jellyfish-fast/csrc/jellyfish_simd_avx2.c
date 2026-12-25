#include "jellyfish_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

size_t jf_extract_kmers_avx2(const uint8_t *seq,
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
    const int use_qual = (qual != NULL && min_qual > 0);

    uint64_t fwd = state->fwd;
    uint64_t rev = state->rev;
    uint32_t run = state->run;
    size_t out_n = 0;

    const __m256i v_df = _mm256_set1_epi8((char)0xDF);
    const __m256i v_A = _mm256_set1_epi8('A');
    const __m256i v_C = _mm256_set1_epi8('C');
    const __m256i v_G = _mm256_set1_epi8('G');
    const __m256i v_T = _mm256_set1_epi8('T');
    const __m256i v_1 = _mm256_set1_epi8(1);
    const __m256i v_2 = _mm256_set1_epi8(2);
    const __m256i v_minq = _mm256_set1_epi8((char)min_qual);

    uint8_t codes[32] __attribute__((aligned(32)));
    size_t i = 0;

    for (; i + 32 <= len; i += 32) {
        __m256i raw = _mm256_loadu_si256((const __m256i *)(seq + i));
        __m256i up = _mm256_and_si256(raw, v_df);
        __m256i eqA = _mm256_cmpeq_epi8(up, v_A);
        __m256i eqC = _mm256_cmpeq_epi8(up, v_C);
        __m256i eqG = _mm256_cmpeq_epi8(up, v_G);
        __m256i eqT = _mm256_cmpeq_epi8(up, v_T);
        __m256i valid = _mm256_or_si256(_mm256_or_si256(eqA, eqC), _mm256_or_si256(eqG, eqT));

        if (use_qual) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qual + i));
            __m256i qmax = _mm256_max_epu8(q, v_minq);
            __m256i qok = _mm256_cmpeq_epi8(qmax, q);
            valid = _mm256_and_si256(valid, qok);
        }

        __m256i b0 = _mm256_and_si256(_mm256_or_si256(eqC, eqT), v_1);
        __m256i b1 = _mm256_and_si256(_mm256_or_si256(eqG, eqT), v_2);
        __m256i vcode = _mm256_or_si256(b0, b1);
        _mm256_storeu_si256((__m256i *)codes, vcode);

        uint32_t vmask = (uint32_t)_mm256_movemask_epi8(valid);
        if (vmask == 0xFFFFFFFFu) {
            if (run + 1 >= uk) {
                if (canonical) {
                    for (int j = 0; j < 32; ++j) {
                        uint64_t c = (uint64_t)codes[j];
                        fwd = ((fwd << 2) | c) & mask;
                        rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                        out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
                    }
                } else {
                    for (int j = 0; j < 32; ++j) {
                        uint64_t c = (uint64_t)codes[j];
                        fwd = ((fwd << 2) | c) & mask;
                        out_kmers[out_n++] = fwd;
                    }
                }
                run += 32u;
            } else {
                uint32_t need = (uk - 1u) - run;
                int j = 0;
                int lim = (need < 32u) ? (int)need : 32;
                if (canonical) {
                    for (; j < lim; ++j) {
                        uint64_t c = (uint64_t)codes[j];
                        fwd = ((fwd << 2) | c) & mask;
                        rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                    }
                    for (; j < 32; ++j) {
                        uint64_t c = (uint64_t)codes[j];
                        fwd = ((fwd << 2) | c) & mask;
                        rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                        out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
                    }
                } else {
                    for (; j < lim; ++j) {
                        uint64_t c = (uint64_t)codes[j];
                        fwd = ((fwd << 2) | c) & mask;
                    }
                    for (; j < 32; ++j) {
                        uint64_t c = (uint64_t)codes[j];
                        fwd = ((fwd << 2) | c) & mask;
                        out_kmers[out_n++] = fwd;
                    }
                }
                run += 32u;
            }
        } else {
            if (canonical) {
                for (int j = 0; j < 32; ++j) {
                    if (!((vmask >> j) & 1u)) {
                        run = 0;
                        fwd = 0;
                        rev = 0;
                        continue;
                    }
                    uint64_t c = (uint64_t)codes[j];
                    fwd = ((fwd << 2) | c) & mask;
                    rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                    if (++run >= uk) {
                        out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
                    }
                }
            } else {
                for (int j = 0; j < 32; ++j) {
                    if (!((vmask >> j) & 1u)) {
                        run = 0;
                        fwd = 0;
                        continue;
                    }
                    uint64_t c = (uint64_t)codes[j];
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
        out_n += jf_extract_kmers_scalar(seq + i,
                                         use_qual ? (qual + i) : NULL,
                                         len - i,
                                         min_qual,
                                         k,
                                         canonical,
                                         state,
                                         out_kmers + out_n);
    }
    return out_n;
}
#endif
