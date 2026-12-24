#include "sw_simd.h"
#include <string.h>

#define NEG_INF (-1000000000)

int32_t fasta3_sw_scalar(
    const uint8_t *q, int32_t qlen,
    const uint8_t *t, int32_t tlen,
    const int8_t *mat, int32_t alpha_size,
    int32_t gap_first, int32_t gap_ext,
    int32_t *scratch)
{
    if (qlen <= 0 || tlen <= 0) return 0;

    int32_t *H = scratch;
    int32_t *E = scratch + qlen;

    for (int32_t i = 0; i < qlen; ++i) {
        H[i] = 0;
        E[i] = NEG_INF;
    }

    int32_t best = 0;
    for (int32_t j = 0; j < tlen; ++j) {
        const int8_t *row = mat + (size_t)t[j] * (size_t)alpha_size;
        int32_t h_diag = 0;
        int32_t f_cur = NEG_INF;
        int32_t h_up = 0;

        for (int32_t i = 0; i < qlen; ++i) {
            int32_t old_h = H[i];
            int32_t e_cur = E[i];

            int32_t f_open = h_up - gap_first;
            int32_t f_ext = f_cur - gap_ext;
            f_cur = (f_open > f_ext) ? f_open : f_ext;

            int32_t h_sub = h_diag + (int32_t)row[q[i]];
            int32_t h_cur = 0;
            if (h_sub > h_cur) h_cur = h_sub;
            if (e_cur > h_cur) h_cur = e_cur;
            if (f_cur > h_cur) h_cur = f_cur;

            if (h_cur > best) best = h_cur;

            H[i] = h_cur;
            int32_t e_open = h_cur - gap_first;
            int32_t e_next = e_cur - gap_ext;
            E[i] = (e_open > e_next) ? e_open : e_next;

            h_diag = old_h;
            h_up = h_cur;
        }
    }
    return best;
}

int32_t fasta3_sw_banded_scalar(
    const uint8_t *q, int32_t qlen,
    const uint8_t *t, int32_t tlen,
    const int8_t *mat, int32_t alpha_size,
    int32_t gap_first, int32_t gap_ext,
    int32_t d_center, int32_t band_half,
    int32_t *scratch)
{
    if (qlen <= 0 || tlen <= 0) return 0;
    if (band_half < 0) band_half = 0;

    /* For each query row i, allowed target columns j satisfy:
     *   d_low <= j - i <= d_high
     * where d_low = d_center - band_half, d_high = d_center + band_half.
     * Iterate over target columns j = j_min .. j_max; for each j,
     * active query rows are i in [max(0, j - d_high), min(qlen - 1, j - d_low)]. */
    int32_t d_low = d_center - band_half;
    int32_t d_high = d_center + band_half;

    int32_t j_start = d_low;
    if (j_start < 0) j_start = 0;
    int32_t j_end = (qlen - 1) + d_high;
    if (j_end >= tlen) j_end = tlen - 1;
    if (j_start > j_end) return 0;

    int32_t *H = scratch;
    int32_t *E = scratch + qlen;

    int32_t i_init_lo = j_start - d_high;
    if (i_init_lo < 0) i_init_lo = 0;
    int32_t i_init_hi = j_end - d_low;
    if (i_init_hi >= qlen) i_init_hi = qlen - 1;
    for (int32_t i = i_init_lo; i <= i_init_hi; ++i) {
        H[i] = 0;
        E[i] = NEG_INF;
    }

    int32_t best = 0;
    for (int32_t j = j_start; j <= j_end; ++j) {
        const int8_t *row = mat + (size_t)t[j] * (size_t)alpha_size;
        int32_t i_lo = j - d_high;
        if (i_lo < 0) i_lo = 0;
        int32_t i_hi = j - d_low;
        if (i_hi >= qlen) i_hi = qlen - 1;
        if (i_lo > i_hi) continue;

        /* h_diag for i = i_lo is H(i_lo - 1, j - 1), which was in-band at col j-1 iff i_lo > 0 and (j-1)-(i_lo-1) = j-i_lo <= d_high */
        int32_t h_diag = (i_lo > 0 && j > j_start) ? H[i_lo - 1] : 0;
        int32_t f_cur = NEG_INF;
        int32_t h_up = 0;

        for (int32_t i = i_lo; i <= i_hi; ++i) {
            int32_t old_h = H[i];
            int32_t e_cur = E[i];

            int32_t f_open = h_up - gap_first;
            int32_t f_ext = f_cur - gap_ext;
            f_cur = (f_open > f_ext) ? f_open : f_ext;

            int32_t h_sub = h_diag + (int32_t)row[q[i]];
            int32_t h_cur = 0;
            if (h_sub > h_cur) h_cur = h_sub;
            if (e_cur > h_cur) h_cur = e_cur;
            if (f_cur > h_cur) h_cur = f_cur;

            if (h_cur > best) best = h_cur;

            H[i] = h_cur;
            int32_t e_open = h_cur - gap_first;
            int32_t e_next = e_cur - gap_ext;
            E[i] = (e_open > e_next) ? e_open : e_next;

            h_diag = old_h;
            h_up = h_cur;
        }
        /* Cells above i_lo drop out of band on column j+1, reset their E so nothing leaks */
        if (i_lo > 0) {
            E[i_lo - 1] = NEG_INF;
        }
    }
    return best;
}
