#include "scoring_inlines.h"

static const uint8_t COMP_LUT[6] = { 3, 2, 1, 0, 4, 5 };

void af_revcomp_scalar(const uint8_t *src, uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint8_t b = src[i];
        dst[n - 1 - i] = (b <= AF_BASE_NOBASE) ? COMP_LUT[b] : AF_BASE_NOBASE;
    }
}

size_t af_find_tstems_scalar(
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
    static const uint8_t W0[6]       = { 0, 0, 2, 0, 0, 0 };
    static const uint8_t W1_TRNA[6]  = { 1, 0, 0, 2, 0, 0 };
    static const uint8_t W1_TMRNA[6] = { 1, 0, 2, 2, 0, 0 };
    static const uint8_t W2_TRNA[6]  = { 0, 0, 0, 2, 0, 0 };
    static const uint8_t W2_TMRNA[6] = { 0, 0, 2, 2, 0, 0 };
    static const uint8_t W3[6]       = { 0, 2, 0, 0, 0, 0 };

    const uint8_t *w1 = is_tmrna ? W1_TMRNA : W1_TRNA;
    const uint8_t *w2 = is_tmrna ? W2_TMRNA : W2_TRNA;

    size_t count = 0;
    for (size_t p = start; p < sl; p++) {
        uint8_t c = (uint8_t)(W0[seq[p - 3]] + w1[seq[p - 2]] + w2[seq[p - 1]] + W3[seq[p]]);
        if (c >= thresh1) {
            if (af_score_tstem_at(
                    seq, p, c, sl, ss, thresh2,
                    out_pos, out_stem, out_loop, out_energy, &count, max_out)) {
                return max_out + 1;
            }
        }
    }
    return count;
}

size_t af_find_astem5_scalar(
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
    size_t count = 0;
    if (n3 == 7) {
        const uint8_t *w0 = AF_PAIR_W[astem3[6]];
        const uint8_t *w1 = AF_PAIR_W[astem3[5]];
        const uint8_t *w2 = AF_PAIR_W[astem3[4]];
        const uint8_t *w3 = AF_PAIR_W[astem3[3]];
        const uint8_t *w4 = AF_PAIR_W[astem3[2]];
        const uint8_t *w5 = AF_PAIR_W[astem3[1]];
        const uint8_t *w6 = AF_PAIR_W[astem3[0]];

        const double *e0 = AF_BEM[astem3[0]];
        const double *e1 = AF_BEM[astem3[1]];
        const double *e2 = AF_BEM[astem3[2]];
        const double *e3 = AF_BEM[astem3[3]];
        const double *e4 = AF_BEM[astem3[4]];
        const double *e5 = AF_BEM[astem3[5]];
        const double *e6 = AF_BEM[astem3[6]];

        for (size_t p = start; p <= end_incl; p++) {
            uint8_t s = (uint8_t)(
                w0[seq[p]] + w1[seq[p + 1]] + w2[seq[p + 2]] + w3[seq[p + 3]] +
                w4[seq[p + 4]] + w5[seq[p + 5]] + w6[seq[p + 6]]
            );
            if (s >= scan_thresh) {
                double energy = e0[seq[p + 6]];
                energy += e1[seq[p + 5]];
                energy += e2[seq[p + 4]];
                energy += e3[seq[p + 3]];
                energy += e4[seq[p + 2]];
                energy += e5[seq[p + 1]];
                energy += e6[seq[p]];
                if (energy >= energy_thresh) {
                    if (count >= max_out) {
                        return max_out + 1;
                    }
                    out_pos[count] = (uint32_t)p;
                    out_energy[count] = energy;
                    count++;
                }
            }
        }
        return count;
    }

    for (size_t p = start; p <= end_incl; p++) {
        uint8_t s = 0;
        for (int k = 0; k < n3; k++) {
            s = (uint8_t)(s + AF_PAIR_W[astem3[n3 - 1 - k]][seq[p + (size_t)k]]);
        }
        if (s >= scan_thresh) {
            double energy = AF_BEM[astem3[0]][seq[p + (size_t)(n3 - 1)]];
            for (int k = 1; k < n3; k++) {
                energy += AF_BEM[astem3[k]][seq[p + (size_t)(n3 - 1 - k)]];
            }
            if (energy >= energy_thresh) {
                if (count >= max_out) {
                    return max_out + 1;
                }
                out_pos[count] = (uint32_t)p;
                out_energy[count] = energy;
                count++;
            }
        }
    }
    return count;
}

size_t af_find_cstem5_scored_scalar(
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
    const uint8_t *w0 = AF_PAIR_W[cpos[4]];
    const uint8_t *w1 = AF_PAIR_W[cpos[3]];
    const uint8_t *w2 = AF_PAIR_W[cpos[2]];
    const uint8_t *w3 = AF_PAIR_W[cpos[1]];
    const uint8_t *w4 = AF_PAIR_W[cpos[0]];

    size_t limit = end_excl - 4;
    size_t count = 0;
    for (size_t p = start; p < limit; p++) {
        uint8_t s = (uint8_t)(
            w0[seq[p]] + w1[seq[p + 1]] + w2[seq[p + 2]] + w3[seq[p + 3]] + w4[seq[p + 4]]
        );
        if (s >= scan_thresh) {
            if (af_score_cstem_at(
                    seq, p + 5, cpos, sc_c, min_energy,
                    out_pos, out_stem, out_loop, out_energy, &count, max_out)) {
                return max_out + 1;
            }
        }
    }
    return count;
}

size_t af_find_resume_candidates_scalar(
    const uint8_t *seq,
    size_t start,
    size_t end_excl,
    uint8_t thresh,
    uint32_t *out_pos,
    uint8_t *out_c,
    size_t max_out
) {
    static const uint8_t W7[6] = { 1, 0, 0, 0, 0, 0 };
    static const uint8_t W6[6] = { 0, 1, 0, 2, 0, 0 };
    static const uint8_t W5[6] = { 3, 0, 0, 0, 0, 0 };
    static const uint8_t W4[6] = { 1, 0, 1, 0, 0, 0 };
    static const uint8_t W2[6] = { 0, 1, 0, 1, 0, 0 };
    static const uint8_t W1[6] = { 0, 0, 3, 0, 0, 0 };
    static const uint8_t W0[6] = { 0, 1, 0, 0, 0, 0 };

    if (end_excl <= start + 7) {
        return 0;
    }
    size_t count = 0;
    for (size_t p = start + 7; p < end_excl; p++) {
        uint8_t c = (uint8_t)(
            W7[seq[p - 7]] + W6[seq[p - 6]] + W5[seq[p - 5]] +
            W4[seq[p - 4]] + W2[seq[p - 2]] + W1[seq[p - 1]] + W0[seq[p]]
        );
        if (c >= thresh) {
            if (count >= max_out) {
                return count;
            }
            out_pos[count] = (uint32_t)p;
            out_c[count] = c;
            count++;
        }
    }
    return count;
}

int af_eval_tmrna_cstem_scalar(
    const uint8_t *seq,
    size_t sa,
    size_t tpos,
    double min_c_energy,
    double *out_energy,
    int32_t *out_var,
    int32_t *out_dloop
) {
    double best_e = -2.0e35;
    int32_t best_var = 3;
    int32_t best_dloop = 13;
    for (size_t sb = sa + 9; sb <= sa + 16; sb++) {
        const double *r0 = AF_TMBEM[seq[sb]];
        const double *r1 = AF_TMBEM[seq[sb + 1]];
        const double *r2 = AF_TMBEM[seq[sb + 2]];
        const double *r3 = AF_TMBEM[seq[sb + 3]];
        const double *r4 = AF_TMBEM[seq[sb + 4]];
        const double *r5 = AF_TMBEM[seq[sb + 5]];
        const double *r6 = AF_TMBEM[seq[sb + 6]];
        const double *r7 = AF_TMBEM[seq[sb + 7]];
        for (size_t sf = tpos - 3; sf >= tpos - 7; sf--) {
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
                best_var = (int32_t)(tpos - sf);
                best_dloop = (int32_t)(sb - sa);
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
