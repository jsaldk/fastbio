#ifndef AF_SCORING_INLINES_H
#define AF_SCORING_INLINES_H

#include "simd_kernels.h"

static const uint8_t AF_PAIR_W[6][6] = {
    { 0, 0, 0, 2, 0, 0 },
    { 0, 0, 2, 0, 0, 0 },
    { 0, 2, 0, 1, 0, 0 },
    { 2, 0, 1, 0, 0, 0 },
    { 0, 0, 0, 0, 0, 0 },
    { 0, 0, 0, 0, 0, 0 }
};

static const double AF_BEM[6][6] = {
    { -2.144, -0.428, -2.144,  2.500, 0.000, 0.000 },
    { -0.428, -2.144,  3.000, -2.144, 0.000, 0.000 },
    { -2.144,  3.000, -2.144,  1.286, 0.000, 0.000 },
    {  2.500, -2.144,  1.286, -0.428, 0.000, 0.000 },
    {  0.000,  0.000,  0.000,  0.000, 0.000, 0.000 },
    {  0.000,  0.000,  0.000,  0.000, 0.000, 0.000 }
};

static const double AF_CBEM[6][6] = {
    { -1.072, -0.214, -1.072,  5.000, 0.000, 0.000 },
    { -0.214, -1.072,  6.000, -1.072, 0.000, 0.000 },
    { -1.072,  6.000, -1.072,  3.400, 0.000, 0.000 },
    {  5.000, -1.072,  3.400, -0.214, 0.000, 0.000 },
    {  0.000,  0.000,  0.000,  0.000, 0.000, 0.000 },
    {  0.000,  0.000,  0.000,  0.000, 0.000, 0.000 }
};

static const double AF_TMBEM[6][6] = {
    { -1.072, -0.214, -1.072,  2.500, 0.000, 0.000 },
    { -0.214, -1.072,  3.000, -1.072, 0.000, 0.000 },
    { -1.072,  3.000, -1.072,  1.286, 0.000, 0.000 },
    {  2.500, -1.072,  1.286, -0.214, 0.000, 0.000 },
    {  0.000,  0.000,  0.000,  0.000, 0.000, 0.000 },
    {  0.000,  0.000,  0.000,  0.000, 0.000, 0.000 }
};

static const uint8_t AF_BP[6][6] = {
    { 0, 0, 0, 1, 1, 0 },
    { 0, 0, 1, 0, 1, 0 },
    { 0, 1, 0, 1, 1, 0 },
    { 1, 0, 1, 0, 1, 0 },
    { 1, 1, 1, 1, 1, 0 },
    { 0, 0, 0, 0, 0, 0 }
};

static const uint8_t AF_CY[6] = { 0, 1, 0, 1, 0, 0 };
static const uint8_t AF_CR[6] = { 1, 0, 1, 0, 0, 0 };

/* Score a single T-stem candidate at position p (si = p + 1) matching upstream order bit-for-bit. */
static inline int af_score_tstem_at(
    const uint8_t *seq,
    size_t p,
    uint8_t c,
    size_t sl,
    size_t ss,
    double thresh2,
    uint32_t *out_pos,
    int32_t *out_stem,
    int32_t *out_loop,
    double *out_energy,
    size_t *count_ptr,
    size_t max_out
) {
    size_t si = p + 1;
    double ec = (double)(3 * (int)c);
    double bloop = AF_BEM[seq[si - 3]][seq[si + 1]];
    double base = ec + bloop;

    /* Fast exact upper-bound reject: max 5-bp stem = 15.0, max GATCC = 10.0, min penalty = 0. */
    if (base + 25.0 < thresh2) {
        return 0;
    }

    size_t sb4 = si - 7;
    size_t sf4 = sb4 + 13;
    int can4 = (sb4 < sl - 8);
    int can5 = (sb4 > ss) && ((sb4 - 1) < sl - 8);

    const uint8_t *sx0 = seq + si - 2;
    const uint8_t b0 = seq[sb4];
    const uint8_t b1 = seq[sb4 + 1];
    const uint8_t b2 = seq[sb4 + 2];
    const uint8_t b3 = seq[sb4 + 3];
    const double *row0 = AF_BEM[b0];
    const double *row1 = AF_BEM[b1];
    const double *row2 = AF_BEM[b2];
    const double *row3 = AF_BEM[b3];

    static const double PEN5[5] = { 6.0, 3.0, 0.0, 3.0, 6.0 };

    /*
     * Compute shared 4-pair inner stem + gatcc once per k in 0..4, deferring tstem=5
     * hits into a tiny 5-slot buffer so output order stays strictly (tstem=4 then tstem=5).
     */
    int h5_n = 0;
    int32_t h5_loop[5];
    double h5_energy[5];

    const double *row5 = can5 ? AF_BEM[seq[sb4 - 1]] : row0;
    size_t count = *count_ptr;

    for (int k = 0; k < 5; k++) {
        const uint8_t *sx = sx0 + k;
        double g = (double)(2 * (
            (sx[0] == AF_BASE_G) +
            (sx[1] == AF_BASE_A) +
            (sx[3] == AF_BASE_T) +
            (sx[4] == AF_BASE_C) +
            (sx[5] == AF_BASE_C)
        ));
        double pen5 = PEN5[k];
        /* tstem=5 always has higher max possible score (+3 stem, -3 penalty = +6) than tstem=4. */
        if (base + 15.0 - pen5 + g < thresh2) {
            continue;
        }
        const uint8_t *sc = seq + sf4 + k;
        double p0 = row0[sc[-1]];
        double p123 = row1[sc[-2]] + row2[sc[-3]] + row3[sc[-4]];

        if (can4) {
            double e4 = (base + p0 - (pen5 + 3.0)) + p123 + g;
            if (e4 >= thresh2 - 1e-12) {
                /* Verify exact upstream addition order when near threshold */
                double exact4 = base + p0 - (pen5 + 3.0);
                exact4 += row1[sc[-2]];
                exact4 += row2[sc[-3]];
                exact4 += row3[sc[-4]];
                exact4 += g;
                if (exact4 >= thresh2) {
                    if (count >= max_out) {
                        *count_ptr = count;
                        return 1;
                    }
                    out_pos[count] = (uint32_t)sb4;
                    out_stem[count] = 4;
                    out_loop[count] = 5 + k;
                    out_energy[count] = exact4;
                    count++;
                }
            }
        }

        if (can5) {
            double p5 = row5[sc[0]];
            double e5 = (base + p5 - pen5) + p0 + p123 + g;
            if (e5 >= thresh2 - 1e-12) {
                double exact5 = base + p5 - pen5;
                exact5 += p0;
                exact5 += row1[sc[-2]];
                exact5 += row2[sc[-3]];
                exact5 += row3[sc[-4]];
                exact5 += g;
                if (exact5 >= thresh2) {
                    h5_loop[h5_n] = 5 + k;
                    h5_energy[h5_n] = exact5;
                    h5_n++;
                }
            }
        }
    }

    for (int i = 0; i < h5_n; i++) {
        if (count >= max_out) {
            *count_ptr = count;
            return 1;
        }
        out_pos[count] = (uint32_t)(sb4 - 1);
        out_stem[count] = 5;
        out_loop[count] = h5_loop[i];
        out_energy[count] = h5_energy[i];
        count++;
    }

    *count_ptr = count;
    return 0;
}

static inline int af_score_cstem_at(
    const uint8_t *seq,
    size_t si,
    const uint8_t *cpos,
    size_t sc_c,
    double min_energy,
    uint32_t *out_pos,
    int32_t *out_stem,
    int32_t *out_loop,
    double *out_energy,
    size_t *count_ptr,
    size_t max_out
) {
    int32_t cstem = 5;
    int32_t cloop = (int32_t)((ptrdiff_t)si - (ptrdiff_t)sc_c - 5);
    if (cloop == 9 &&
        AF_BP[seq[sc_c]][seq[si - 6]] &&
        AF_CY[seq[sc_c + 2]] &&
        AF_CR[seq[sc_c + 6]] &&
        AF_CY[seq[sc_c + 1]]) {
        cstem = 6;
        cloop = 7;
    }
    double ce = AF_CBEM[cpos[0]][seq[si - 1]];
    ce += AF_CBEM[cpos[1]][seq[si - 2]];
    ce += AF_CBEM[cpos[2]][seq[si - 3]];
    ce += AF_CBEM[cpos[3]][seq[si - 4]];
    ce += AF_CBEM[cpos[4]][seq[si - 5]];
    if (cstem == 6) {
        ce += AF_CBEM[seq[sc_c]][seq[si - 6]];
    }
    if (ce >= min_energy) {
        size_t count = *count_ptr;
        if (count >= max_out) {
            return 1;
        }
        out_pos[count] = (uint32_t)si;
        out_stem[count] = cstem;
        out_loop[count] = cloop;
        out_energy[count] = ce;
        *count_ptr = count + 1;
    }
    return 0;
}

#endif /* AF_SCORING_INLINES_H */
