#include "scoring_inlines.h"
#include <immintrin.h>

static const uint8_t PAIR_LUT_64[6][64] __attribute__((aligned(64))) = {
    { 0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,
      0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0 },
    { 0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,
      0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0 },
    { 0,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0, 0,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0,
      0,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0, 0,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0 },
    { 2,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0, 2,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,
      2,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0, 2,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0 },
    { 0 },
    { 0 }
};

static inline __m512i make_lut512_6(uint8_t a, uint8_t c, uint8_t g, uint8_t t) {
    __m128i lane = _mm_setr_epi8(
        (char)a, (char)c, (char)g, (char)t, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0
    );
    return _mm512_broadcast_i32x4(lane);
}

static inline __m512i make_pair_lut512(uint8_t base) {
    return _mm512_loadu_si512((const void *)PAIR_LUT_64[base < 6 ? base : 5]);
}

void af_revcomp_avx512(const uint8_t *src, uint8_t *dst, size_t n) {
    const __m128i comp16 = _mm_setr_epi8(
        3, 2, 1, 0, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5
    );
    const __m512i comp_lut = _mm512_broadcast_i32x4(comp16);
    const __m128i rev16_128 = _mm_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
    );
    const __m512i rev16 = _mm512_broadcast_i32x4(rev16_128);
    const __m512i perm_lanes = _mm512_setr_epi64(6, 7, 4, 5, 2, 3, 0, 1);

    size_t i = 0;
    while (i + 64 <= n) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i c = _mm512_shuffle_epi8(comp_lut, v);
        __m512i r = _mm512_shuffle_epi8(c, rev16);
        __m512i swapped = _mm512_permutexvar_epi64(perm_lanes, r);
        _mm512_storeu_si512((void *)(dst + n - i - 64), swapped);
        i += 64;
    }
    if (i < n) {
        af_revcomp_avx2(src + i, dst, n - i);
    }
}

size_t af_find_tstems_avx512(
    const uint8_t *seq,
    size_t start,
    size_t sl,
    size_t ss,
    int is_tmrna,
    uint8_t thresh1,
    double thresh2,
    uint32_t *out_pos,
    int32_t *out_stem,
    int32_t *out_loop,
    double *out_energy,
    size_t max_out
) {
    if (sl <= start) {
        return 0;
    }
    const __m512i lut0 = make_lut512_6(0, 0, 2, 0);
    const __m512i lut1 = is_tmrna ? make_lut512_6(1, 0, 2, 2) : make_lut512_6(1, 0, 0, 2);
    const __m512i lut2 = is_tmrna ? make_lut512_6(0, 0, 2, 2) : make_lut512_6(0, 0, 0, 2);
    const __m512i lut3 = make_lut512_6(0, 2, 0, 0);
    const __m512i vthresh = _mm512_set1_epi8((char)((int)thresh1 - 1));

    size_t count = 0;
    size_t p = start;
    while (p + 64 <= sl) {
        __m512i s0 = _mm512_shuffle_epi8(lut0, _mm512_loadu_si512((const void *)(seq + p - 3)));
        __m512i s1 = _mm512_shuffle_epi8(lut1, _mm512_loadu_si512((const void *)(seq + p - 2)));
        __m512i s2 = _mm512_shuffle_epi8(lut2, _mm512_loadu_si512((const void *)(seq + p - 1)));
        __m512i s3 = _mm512_shuffle_epi8(lut3, _mm512_loadu_si512((const void *)(seq + p)));
        __m512i sum = _mm512_add_epi8(_mm512_add_epi8(s0, s1), _mm512_add_epi8(s2, s3));
        uint64_t mask = (uint64_t)_mm512_cmpgt_epi8_mask(sum, vthresh);
        if (mask != 0) {
            uint8_t sums[64];
            _mm512_storeu_si512((void *)sums, sum);
            while (mask != 0) {
                unsigned int bit = (unsigned int)__builtin_ctzll(mask);
                mask &= mask - 1;
                if (af_score_tstem_at(
                        seq, p + bit, sums[bit], sl, ss, thresh2,
                        out_pos, out_stem, out_loop, out_energy, &count, max_out)) {
                    return max_out + 1;
                }
            }
        }
        p += 64;
    }

    if (p < sl) {
        size_t tail = af_find_tstems_avx2(
            seq, p, sl, ss, is_tmrna, thresh1, thresh2,
            out_pos + count, out_stem + count, out_loop + count, out_energy + count,
            max_out - count);
        if (tail > max_out - count) {
            return max_out + 1;
        }
        count += tail;
    }
    return count;
}

size_t af_find_astem5_avx512(
    const uint8_t *seq,
    size_t start,
    size_t end_incl,
    const uint8_t *astem3,
    int n3,
    uint8_t scan_thresh,
    double energy_thresh,
    uint32_t *out_pos,
    double *out_energy,
    size_t max_out
) {
    if (end_incl < start || n3 <= 0) {
        return 0;
    }
    if (n3 != 7) {
        return af_find_astem5_scalar(
            seq, start, end_incl, astem3, n3, scan_thresh, energy_thresh,
            out_pos, out_energy, max_out);
    }

    const __m512i lut0 = make_pair_lut512(astem3[6]);
    const __m512i lut1 = make_pair_lut512(astem3[5]);
    const __m512i lut2 = make_pair_lut512(astem3[4]);
    const __m512i lut3 = make_pair_lut512(astem3[3]);
    const __m512i lut4 = make_pair_lut512(astem3[2]);
    const __m512i lut5 = make_pair_lut512(astem3[1]);
    const __m512i lut6 = make_pair_lut512(astem3[0]);
    const __m512i vthresh = _mm512_set1_epi8((char)((int)scan_thresh - 1));

    const double *e0 = AF_BEM[astem3[0]];
    const double *e1 = AF_BEM[astem3[1]];
    const double *e2 = AF_BEM[astem3[2]];
    const double *e3 = AF_BEM[astem3[3]];
    const double *e4 = AF_BEM[astem3[4]];
    const double *e5 = AF_BEM[astem3[5]];
    const double *e6 = AF_BEM[astem3[6]];

    size_t end_excl = end_incl + 1;
    size_t count = 0;
    size_t p = start;
    while (p + 64 <= end_excl) {
        __m512i a0 = _mm512_shuffle_epi8(lut0, _mm512_loadu_si512((const void *)(seq + p)));
        __m512i a1 = _mm512_shuffle_epi8(lut1, _mm512_loadu_si512((const void *)(seq + p + 1)));
        __m512i a2 = _mm512_shuffle_epi8(lut2, _mm512_loadu_si512((const void *)(seq + p + 2)));
        __m512i a3 = _mm512_shuffle_epi8(lut3, _mm512_loadu_si512((const void *)(seq + p + 3)));
        __m512i a4 = _mm512_shuffle_epi8(lut4, _mm512_loadu_si512((const void *)(seq + p + 4)));
        __m512i a5 = _mm512_shuffle_epi8(lut5, _mm512_loadu_si512((const void *)(seq + p + 5)));
        __m512i a6 = _mm512_shuffle_epi8(lut6, _mm512_loadu_si512((const void *)(seq + p + 6)));

        __m512i sum = _mm512_add_epi8(
            _mm512_add_epi8(_mm512_add_epi8(a0, a1), _mm512_add_epi8(a2, a3)),
            _mm512_add_epi8(_mm512_add_epi8(a4, a5), a6)
        );
        uint64_t mask = (uint64_t)_mm512_cmpgt_epi8_mask(sum, vthresh);
        while (mask != 0) {
            unsigned int bit = (unsigned int)__builtin_ctzll(mask);
            mask &= mask - 1;
            size_t pos = p + bit;
            double energy = e0[seq[pos + 6]];
            energy += e1[seq[pos + 5]];
            energy += e2[seq[pos + 4]];
            energy += e3[seq[pos + 3]];
            energy += e4[seq[pos + 2]];
            energy += e5[seq[pos + 1]];
            energy += e6[seq[pos]];
            if (energy >= energy_thresh) {
                if (count >= max_out) {
                    return max_out + 1;
                }
                out_pos[count] = (uint32_t)pos;
                out_energy[count] = energy;
                count++;
            }
        }
        p += 64;
    }

    if (p <= end_incl) {
        size_t tail = af_find_astem5_avx2(
            seq, p, end_incl, astem3, 7, scan_thresh, energy_thresh,
            out_pos + count, out_energy + count, max_out - count);
        if (tail > max_out - count) {
            return max_out + 1;
        }
        count += tail;
    }
    return count;
}

size_t af_find_cstem5_scored_avx512(
    const uint8_t *seq,
    size_t start,
    size_t end_excl,
    const uint8_t *cpos,
    size_t sc_c,
    double min_energy,
    uint8_t scan_thresh,
    uint32_t *out_pos,
    int32_t *out_stem,
    int32_t *out_loop,
    double *out_energy,
    size_t max_out
) {
    if (end_excl < start + 5) {
        return 0;
    }
    const __m512i lut0 = make_pair_lut512(cpos[4]);
    const __m512i lut1 = make_pair_lut512(cpos[3]);
    const __m512i lut2 = make_pair_lut512(cpos[2]);
    const __m512i lut3 = make_pair_lut512(cpos[1]);
    const __m512i lut4 = make_pair_lut512(cpos[0]);
    const __m512i vthresh = _mm512_set1_epi8((char)((int)scan_thresh - 1));

    size_t limit = end_excl - 4;
    size_t count = 0;
    size_t p = start;
    while (p + 64 <= limit) {
        __m512i a0 = _mm512_shuffle_epi8(lut0, _mm512_loadu_si512((const void *)(seq + p)));
        __m512i a1 = _mm512_shuffle_epi8(lut1, _mm512_loadu_si512((const void *)(seq + p + 1)));
        __m512i a2 = _mm512_shuffle_epi8(lut2, _mm512_loadu_si512((const void *)(seq + p + 2)));
        __m512i a3 = _mm512_shuffle_epi8(lut3, _mm512_loadu_si512((const void *)(seq + p + 3)));
        __m512i a4 = _mm512_shuffle_epi8(lut4, _mm512_loadu_si512((const void *)(seq + p + 4)));

        __m512i sum = _mm512_add_epi8(
            _mm512_add_epi8(_mm512_add_epi8(a0, a1), _mm512_add_epi8(a2, a3)),
            a4
        );
        uint64_t mask = (uint64_t)_mm512_cmpgt_epi8_mask(sum, vthresh);
        while (mask != 0) {
            unsigned int bit = (unsigned int)__builtin_ctzll(mask);
            mask &= mask - 1;
            if (af_score_cstem_at(
                    seq, p + bit + 5, cpos, sc_c, min_energy,
                    out_pos, out_stem, out_loop, out_energy, &count, max_out)) {
                return max_out + 1;
            }
        }
        p += 64;
    }

    if (p < limit) {
        size_t tail = af_find_cstem5_scored_avx2(
            seq, p, end_excl, cpos, sc_c, min_energy, scan_thresh,
            out_pos + count, out_stem + count, out_loop + count, out_energy + count,
            max_out - count);
        if (tail > max_out - count) {
            return max_out + 1;
        }
        count += tail;
    }
    return count;
}

size_t af_find_resume_candidates_avx512(
    const uint8_t *seq,
    size_t start,
    size_t end_excl,
    uint8_t thresh,
    uint32_t *out_pos,
    uint8_t *out_c,
    size_t max_out
) {
    if (end_excl <= start + 7) {
        return 0;
    }
    const __m512i lut7 = make_lut512_6(1, 0, 0, 0);
    const __m512i lut6 = make_lut512_6(0, 1, 0, 2);
    const __m512i lut5 = make_lut512_6(3, 0, 0, 0);
    const __m512i lut4 = make_lut512_6(1, 0, 1, 0);
    const __m512i lut2 = make_lut512_6(0, 1, 0, 1);
    const __m512i lut1 = make_lut512_6(0, 0, 3, 0);
    const __m512i lut0 = make_lut512_6(0, 1, 0, 0);
    const __m512i vthresh = _mm512_set1_epi8((char)((int)thresh - 1));

    size_t count = 0;
    size_t p = start + 7;
    while (p + 64 <= end_excl) {
        __m512i a7 = _mm512_shuffle_epi8(lut7, _mm512_loadu_si512((const void *)(seq + p - 7)));
        __m512i a6 = _mm512_shuffle_epi8(lut6, _mm512_loadu_si512((const void *)(seq + p - 6)));
        __m512i a5 = _mm512_shuffle_epi8(lut5, _mm512_loadu_si512((const void *)(seq + p - 5)));
        __m512i a4 = _mm512_shuffle_epi8(lut4, _mm512_loadu_si512((const void *)(seq + p - 4)));
        __m512i a2 = _mm512_shuffle_epi8(lut2, _mm512_loadu_si512((const void *)(seq + p - 2)));
        __m512i a1 = _mm512_shuffle_epi8(lut1, _mm512_loadu_si512((const void *)(seq + p - 1)));
        __m512i a0 = _mm512_shuffle_epi8(lut0, _mm512_loadu_si512((const void *)(seq + p)));

        __m512i sum = _mm512_add_epi8(
            _mm512_add_epi8(_mm512_add_epi8(a7, a6), _mm512_add_epi8(a5, a4)),
            _mm512_add_epi8(_mm512_add_epi8(a2, a1), a0)
        );
        uint64_t mask = (uint64_t)_mm512_cmpgt_epi8_mask(sum, vthresh);
        if (mask != 0) {
            uint8_t sums[64];
            _mm512_storeu_si512((void *)sums, sum);
            while (mask != 0) {
                unsigned int bit = (unsigned int)__builtin_ctzll(mask);
                mask &= mask - 1;
                if (count >= max_out) {
                    return count;
                }
                out_pos[count] = (uint32_t)(p + bit);
                out_c[count] = sums[bit];
                count++;
            }
        }
        p += 64;
    }

    if (p < end_excl) {
        size_t tail = af_find_resume_candidates_avx2(
            seq, p - 7, end_excl, thresh, out_pos + count, out_c + count, max_out - count);
        count += tail;
    }
    return count;
}
