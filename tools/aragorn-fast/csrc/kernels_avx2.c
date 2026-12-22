#include "scoring_inlines.h"
#include <immintrin.h>

static const uint8_t PAIR_LUT_32[6][32] __attribute__((aligned(32))) = {
    { 0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0 },
    { 0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0 },
    { 0,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0, 0,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0 },
    { 2,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0, 2,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0 },
    { 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 },
    { 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 }
};

static inline __m256i make_lut_6(uint8_t a, uint8_t c, uint8_t g, uint8_t t) {
    return _mm256_setr_epi8(
        (char)a, (char)c, (char)g, (char)t, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        (char)a, (char)c, (char)g, (char)t, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0
    );
}

static inline __m256i make_pair_lut(uint8_t base) {
    return _mm256_load_si256((const __m256i *)PAIR_LUT_32[base < 6 ? base : 5]);
}

void af_revcomp_avx2(const uint8_t *src, uint8_t *dst, size_t n) {
    const __m256i comp_lut = _mm256_setr_epi8(
        3, 2, 1, 0, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
        3, 2, 1, 0, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5
    );
    const __m256i rev16 = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
    );

    size_t i = 0;
    while (i + 32 <= n) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i c = _mm256_shuffle_epi8(comp_lut, v);
        __m256i r = _mm256_shuffle_epi8(c, rev16);
        __m256i swapped = _mm256_permute2x128_si256(r, r, 0x01);
        _mm256_storeu_si256((__m256i *)(dst + n - i - 32), swapped);
        i += 32;
    }
    static const uint8_t COMP_LUT[6] = { 3, 2, 1, 0, 4, 5 };
    for (; i < n; i++) {
        uint8_t b = src[i];
        dst[n - 1 - i] = (b <= AF_BASE_NOBASE) ? COMP_LUT[b] : AF_BASE_NOBASE;
    }
}

size_t af_find_tstems_avx2(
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
    const __m256i lut0 = make_lut_6(0, 0, 2, 0);
    const __m256i lut1 = is_tmrna ? make_lut_6(1, 0, 2, 2) : make_lut_6(1, 0, 0, 2);
    const __m256i lut2 = is_tmrna ? make_lut_6(0, 0, 2, 2) : make_lut_6(0, 0, 0, 2);
    const __m256i lut3 = make_lut_6(0, 2, 0, 0);
    const __m256i vthresh = _mm256_set1_epi8((char)((int)thresh1 - 1));

    size_t count = 0;
    size_t p = start;
    while (p + 32 <= sl) {
        __m256i s0 = _mm256_shuffle_epi8(lut0, _mm256_loadu_si256((const __m256i *)(seq + p - 3)));
        __m256i s1 = _mm256_shuffle_epi8(lut1, _mm256_loadu_si256((const __m256i *)(seq + p - 2)));
        __m256i s2 = _mm256_shuffle_epi8(lut2, _mm256_loadu_si256((const __m256i *)(seq + p - 1)));
        __m256i s3 = _mm256_shuffle_epi8(lut3, _mm256_loadu_si256((const __m256i *)(seq + p)));
        __m256i sum = _mm256_add_epi8(_mm256_add_epi8(s0, s1), _mm256_add_epi8(s2, s3));
        __m256i cmp = _mm256_cmpgt_epi8(sum, vthresh);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(cmp);
        if (mask != 0) {
            uint8_t sums[32];
            _mm256_storeu_si256((__m256i *)sums, sum);
            while (mask != 0) {
                unsigned int bit = (unsigned int)__builtin_ctz(mask);
                mask &= mask - 1;
                if (af_score_tstem_at(
                        seq, p + bit, sums[bit], sl, ss, thresh2,
                        out_pos, out_stem, out_loop, out_energy, &count, max_out)) {
                    return max_out + 1;
                }
            }
        }
        p += 32;
    }

    if (p < sl) {
        size_t tail = af_find_tstems_scalar(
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

size_t af_find_astem5_avx2(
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

    const __m256i lut0 = make_pair_lut(astem3[6]);
    const __m256i lut1 = make_pair_lut(astem3[5]);
    const __m256i lut2 = make_pair_lut(astem3[4]);
    const __m256i lut3 = make_pair_lut(astem3[3]);
    const __m256i lut4 = make_pair_lut(astem3[2]);
    const __m256i lut5 = make_pair_lut(astem3[1]);
    const __m256i lut6 = make_pair_lut(astem3[0]);
    const __m256i vthresh = _mm256_set1_epi8((char)((int)scan_thresh - 1));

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
    while (p + 32 <= end_excl) {
        __m256i a0 = _mm256_shuffle_epi8(lut0, _mm256_loadu_si256((const __m256i *)(seq + p)));
        __m256i a1 = _mm256_shuffle_epi8(lut1, _mm256_loadu_si256((const __m256i *)(seq + p + 1)));
        __m256i a2 = _mm256_shuffle_epi8(lut2, _mm256_loadu_si256((const __m256i *)(seq + p + 2)));
        __m256i a3 = _mm256_shuffle_epi8(lut3, _mm256_loadu_si256((const __m256i *)(seq + p + 3)));
        __m256i a4 = _mm256_shuffle_epi8(lut4, _mm256_loadu_si256((const __m256i *)(seq + p + 4)));
        __m256i a5 = _mm256_shuffle_epi8(lut5, _mm256_loadu_si256((const __m256i *)(seq + p + 5)));
        __m256i a6 = _mm256_shuffle_epi8(lut6, _mm256_loadu_si256((const __m256i *)(seq + p + 6)));

        __m256i sum = _mm256_add_epi8(
            _mm256_add_epi8(_mm256_add_epi8(a0, a1), _mm256_add_epi8(a2, a3)),
            _mm256_add_epi8(_mm256_add_epi8(a4, a5), a6)
        );
        __m256i cmp = _mm256_cmpgt_epi8(sum, vthresh);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(cmp);
        while (mask != 0) {
            unsigned int bit = (unsigned int)__builtin_ctz(mask);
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
        p += 32;
    }

    if (p <= end_incl) {
        size_t tail = af_find_astem5_scalar(
            seq, p, end_incl, astem3, 7, scan_thresh, energy_thresh,
            out_pos + count, out_energy + count, max_out - count);
        if (tail > max_out - count) {
            return max_out + 1;
        }
        count += tail;
    }
    return count;
}

size_t af_find_cstem5_scored_avx2(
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
    const __m256i lut0 = make_pair_lut(cpos[4]);
    const __m256i lut1 = make_pair_lut(cpos[3]);
    const __m256i lut2 = make_pair_lut(cpos[2]);
    const __m256i lut3 = make_pair_lut(cpos[1]);
    const __m256i lut4 = make_pair_lut(cpos[0]);
    const __m256i vthresh = _mm256_set1_epi8((char)((int)scan_thresh - 1));

    size_t limit = end_excl - 4;
    size_t count = 0;
    size_t p = start;
    while (p + 32 <= limit) {
        __m256i a0 = _mm256_shuffle_epi8(lut0, _mm256_loadu_si256((const __m256i *)(seq + p)));
        __m256i a1 = _mm256_shuffle_epi8(lut1, _mm256_loadu_si256((const __m256i *)(seq + p + 1)));
        __m256i a2 = _mm256_shuffle_epi8(lut2, _mm256_loadu_si256((const __m256i *)(seq + p + 2)));
        __m256i a3 = _mm256_shuffle_epi8(lut3, _mm256_loadu_si256((const __m256i *)(seq + p + 3)));
        __m256i a4 = _mm256_shuffle_epi8(lut4, _mm256_loadu_si256((const __m256i *)(seq + p + 4)));

        __m256i sum = _mm256_add_epi8(
            _mm256_add_epi8(_mm256_add_epi8(a0, a1), _mm256_add_epi8(a2, a3)),
            a4
        );
        __m256i cmp = _mm256_cmpgt_epi8(sum, vthresh);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(cmp);
        while (mask != 0) {
            unsigned int bit = (unsigned int)__builtin_ctz(mask);
            mask &= mask - 1;
            if (af_score_cstem_at(
                    seq, p + bit + 5, cpos, sc_c, min_energy,
                    out_pos, out_stem, out_loop, out_energy, &count, max_out)) {
                return max_out + 1;
            }
        }
        p += 32;
    }

    if (p < limit) {
        size_t tail = af_find_cstem5_scored_scalar(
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

size_t af_find_resume_candidates_avx2(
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
    const __m256i lut7 = make_lut_6(1, 0, 0, 0);
    const __m256i lut6 = make_lut_6(0, 1, 0, 2);
    const __m256i lut5 = make_lut_6(3, 0, 0, 0);
    const __m256i lut4 = make_lut_6(1, 0, 1, 0);
    const __m256i lut2 = make_lut_6(0, 1, 0, 1);
    const __m256i lut1 = make_lut_6(0, 0, 3, 0);
    const __m256i lut0 = make_lut_6(0, 1, 0, 0);
    const __m256i vthresh = _mm256_set1_epi8((char)((int)thresh - 1));

    size_t count = 0;
    size_t p = start + 7;
    while (p + 32 <= end_excl) {
        __m256i a7 = _mm256_shuffle_epi8(lut7, _mm256_loadu_si256((const __m256i *)(seq + p - 7)));
        __m256i a6 = _mm256_shuffle_epi8(lut6, _mm256_loadu_si256((const __m256i *)(seq + p - 6)));
        __m256i a5 = _mm256_shuffle_epi8(lut5, _mm256_loadu_si256((const __m256i *)(seq + p - 5)));
        __m256i a4 = _mm256_shuffle_epi8(lut4, _mm256_loadu_si256((const __m256i *)(seq + p - 4)));
        __m256i a2 = _mm256_shuffle_epi8(lut2, _mm256_loadu_si256((const __m256i *)(seq + p - 2)));
        __m256i a1 = _mm256_shuffle_epi8(lut1, _mm256_loadu_si256((const __m256i *)(seq + p - 1)));
        __m256i a0 = _mm256_shuffle_epi8(lut0, _mm256_loadu_si256((const __m256i *)(seq + p)));

        __m256i sum = _mm256_add_epi8(
            _mm256_add_epi8(_mm256_add_epi8(a7, a6), _mm256_add_epi8(a5, a4)),
            _mm256_add_epi8(_mm256_add_epi8(a2, a1), a0)
        );
        __m256i cmp = _mm256_cmpgt_epi8(sum, vthresh);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(cmp);
        if (mask != 0) {
            uint8_t sums[32];
            _mm256_storeu_si256((__m256i *)sums, sum);
            while (mask != 0) {
                unsigned int bit = (unsigned int)__builtin_ctz(mask);
                mask &= mask - 1;
                if (count >= max_out) {
                    return count;
                }
                out_pos[count] = (uint32_t)(p + bit);
                out_c[count] = sums[bit];
                count++;
            }
        }
        p += 32;
    }

    if (p < end_excl) {
        size_t tail = af_find_resume_candidates_scalar(
            seq, p - 7, end_excl, thresh, out_pos + count, out_c + count, max_out - count);
        count += tail;
    }
    return count;
}

int af_eval_tmrna_cstem_avx2(
    const uint8_t *seq,
    size_t sa,
    size_t tpos,
    double min_c_energy,
    double *out_energy,
    int32_t *out_var,
    int32_t *out_dloop
) {
    /* Max TMBEM/PAIR_W ratio is 3.0 / 2 = 1.5 across all base pairs (incl. N). */
    int req_scan = 0;
    if (min_c_energy > 0.0) {
        req_scan = (int)((min_c_energy - 1e-9) / 1.5);
        if ((double)req_scan * 1.5 < min_c_energy - 1e-9) {
            req_scan++;
        }
        if (req_scan > 16) {
            return 0;
        }
    }

    const __m128i vthresh = _mm_set1_epi8((char)(req_scan - 1));
    const __m128i vsb = _mm_loadu_si128((const __m128i *)(seq + sa + 9));
    const __m128i v0 = vsb;
    const __m128i v1 = _mm_srli_si128(vsb, 1);
    const __m128i v2 = _mm_srli_si128(vsb, 2);
    const __m128i v3 = _mm_srli_si128(vsb, 3);
    const __m128i v4 = _mm_srli_si128(vsb, 4);
    const __m128i v5 = _mm_srli_si128(vsb, 5);
    const __m128i v6 = _mm_srli_si128(vsb, 6);
    const __m128i v7 = _mm_srli_si128(vsb, 7);

    /* Load the 12 target bases seq[tpos - 15 .. tpos - 4] into 12 XMM LUTs once. */
    __m128i tluts[12];
    const uint8_t *tbase = seq + tpos - 15;
    for (int i = 0; i < 12; i++) {
        uint8_t b = tbase[i];
        tluts[i] = _mm_load_si128((const __m128i *)PAIR_LUT_32[b < 6 ? b : 5]);
    }

    uint8_t masks[5];
    uint8_t any = 0;
    /* sf_idx = 0 => sf = tpos - 3 => target indices (sf-1..sf-8) = tbase[11..4] */
    for (int sf_idx = 0; sf_idx < 5; sf_idx++) {
        int top = 11 - sf_idx;
        __m128i s01 = _mm_add_epi8(_mm_shuffle_epi8(tluts[top],     v0), _mm_shuffle_epi8(tluts[top - 1], v1));
        __m128i s23 = _mm_add_epi8(_mm_shuffle_epi8(tluts[top - 2], v2), _mm_shuffle_epi8(tluts[top - 3], v3));
        __m128i s45 = _mm_add_epi8(_mm_shuffle_epi8(tluts[top - 4], v4), _mm_shuffle_epi8(tluts[top - 5], v5));
        __m128i s67 = _mm_add_epi8(_mm_shuffle_epi8(tluts[top - 6], v6), _mm_shuffle_epi8(tluts[top - 7], v7));
        __m128i sum = _mm_add_epi8(_mm_add_epi8(s01, s23), _mm_add_epi8(s45, s67));
        uint8_t m = (uint8_t)(_mm_movemask_epi8(_mm_cmpgt_epi8(sum, vthresh)) & 0xFF);
        masks[sf_idx] = m;
        any |= m;
    }

    if (any == 0) {
        return 0;
    }

    double best_e = -2.0e35;
    int32_t best_var = 3;
    int32_t best_dloop = 13;
    for (int sb_off = 0; sb_off < 8; sb_off++) {
        uint8_t bit = (uint8_t)(1u << sb_off);
        if ((any & bit) == 0) {
            continue;
        }
        size_t sb = sa + 9 + (size_t)sb_off;
        const double *r0 = AF_TMBEM[seq[sb]];
        const double *r1 = AF_TMBEM[seq[sb + 1]];
        const double *r2 = AF_TMBEM[seq[sb + 2]];
        const double *r3 = AF_TMBEM[seq[sb + 3]];
        const double *r4 = AF_TMBEM[seq[sb + 4]];
        const double *r5 = AF_TMBEM[seq[sb + 5]];
        const double *r6 = AF_TMBEM[seq[sb + 6]];
        const double *r7 = AF_TMBEM[seq[sb + 7]];
        for (int sf_idx = 0; sf_idx < 5; sf_idx++) {
            if ((masks[sf_idx] & bit) == 0) {
                continue;
            }
            size_t sf = tpos - 3 - (size_t)sf_idx;
            double e = r0[seq[sf - 1]];
            e += r1[seq[sf - 2]];
            e += r2[seq[sf - 3]];
            e += r3[seq[sf - 4]];
            e += r4[seq[sf - 5]];
            e += r5[seq[sf - 6]];
            e += r6[seq[sf - 7]];
            e += r7[seq[sf - 8]];
            if (e > best_e) {
                best_e = e;
                best_var = (int32_t)(3 + sf_idx);
                best_dloop = (int32_t)(9 + sb_off);
            }
        }
    }

    if (best_e >= min_c_energy) {
        *out_energy = best_e;
        *out_var = best_var;
        *out_dloop = best_dloop;
        return 1;
    }
    return 0;
}
