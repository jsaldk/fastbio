#include "jellyfish_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

size_t jf_extract_kmers_avx512(const uint8_t *seq,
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

    const __m512i v_df = _mm512_set1_epi8((char)0xDF);
    const __m512i v_A = _mm512_set1_epi8('A');
    const __m512i v_C = _mm512_set1_epi8('C');
    const __m512i v_G = _mm512_set1_epi8('G');
    const __m512i v_T = _mm512_set1_epi8('T');
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_1 = _mm512_set1_epi8(1);
    const __m512i v_2 = _mm512_set1_epi8(2);
    const __m512i v_3 = _mm512_set1_epi8(3);
    const __m512i v_minq = _mm512_set1_epi8((char)min_qual);

    uint8_t codes[64] __attribute__((aligned(64)));
    size_t i = 0;

    for (; i + 64 <= len; i += 64) {
        __m512i raw = _mm512_loadu_si512((const void *)(seq + i));
        __m512i up = _mm512_and_si512(raw, v_df);
        __mmask64 mA = _mm512_cmpeq_epi8_mask(up, v_A);
        __mmask64 mC = _mm512_cmpeq_epi8_mask(up, v_C);
        __mmask64 mG = _mm512_cmpeq_epi8_mask(up, v_G);
        __mmask64 mT = _mm512_cmpeq_epi8_mask(up, v_T);
        __mmask64 vmask = (mA | mC) | (mG | mT);

        if (use_qual) {
            __m512i q = _mm512_loadu_si512((const void *)(qual + i));
            __mmask64 qok = _mm512_cmpge_epu8_mask(q, v_minq);
            vmask &= qok;
        }

        __m512i vcode = _mm512_mask_blend_epi8(mC, v_zero, v_1);
        vcode = _mm512_mask_blend_epi8(mG, vcode, v_2);
        vcode = _mm512_mask_blend_epi8(mT, vcode, v_3);
        _mm512_storeu_si512((void *)codes, vcode);

        if (vmask == ~0ULL) {
            if (run + 1 >= uk) {
                if (canonical) {
                    for (int j = 0; j < 64; ++j) {
                        uint64_t c = (uint64_t)codes[j];
                        fwd = ((fwd << 2) | c) & mask;
                        rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                        out_kmers[out_n++] = (fwd < rev) ? fwd : rev;
                    }
                } else {
                    for (int j = 0; j < 64; ++j) {
                        uint64_t c = (uint64_t)codes[j];
                        fwd = ((fwd << 2) | c) & mask;
                        out_kmers[out_n++] = fwd;
                    }
                }
                run += 64u;
            } else {
                uint32_t need = (uk - 1u) - run;
                int j = 0;
                int lim = (need < 64u) ? (int)need : 64;
                if (canonical) {
                    for (; j < lim; ++j) {
                        uint64_t c = (uint64_t)codes[j];
                        fwd = ((fwd << 2) | c) & mask;
                        rev = (rev >> 2) | ((c ^ 3ULL) << rev_shift);
                    }
                    for (; j < 64; ++j) {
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
                    for (; j < 64; ++j) {
                        uint64_t c = (uint64_t)codes[j];
                        fwd = ((fwd << 2) | c) & mask;
                        out_kmers[out_n++] = fwd;
                    }
                }
                run += 64u;
            }
        } else {
            if (canonical) {
                for (int j = 0; j < 64; ++j) {
                    if (!((vmask >> j) & 1ULL)) {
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
                for (int j = 0; j < 64; ++j) {
                    if (!((vmask >> j) & 1ULL)) {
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
        out_n += jf_extract_kmers_avx2(seq + i,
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
