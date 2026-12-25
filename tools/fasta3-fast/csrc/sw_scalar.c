#include "sw_simd.h"
#include <string.h>

#define NEG_INF (-1000000000)

static inline int32_t max_i32(int32_t a, int32_t b) {
    return (a > b) ? a : b;
}

int32_t fasta3_sw_scalar(
    const uint8_t *restrict q, int32_t qlen,
    const uint8_t *restrict t, int32_t tlen,
    const int8_t *restrict mat, int32_t alpha_size,
    int32_t gap_first, int32_t gap_ext,
    int32_t *restrict scratch)
{
    if (qlen <= 0 || tlen <= 0) return 0;

    int32_t *restrict H = scratch;
    int32_t *restrict E = scratch + qlen;

    for (int32_t i = 0; i < qlen; ++i) {
        H[i] = 0;
        E[i] = NEG_INF;
    }

    int32_t best = 0;
    for (int32_t j = 0; j < tlen; ++j) {
        const int8_t *restrict row = mat + (size_t)t[j] * (size_t)alpha_size;
        int32_t h_diag = 0;
        int32_t f_cur = NEG_INF;
        int32_t h_up = 0;

        for (int32_t i = 0; i < qlen; ++i) {
            int32_t old_h = H[i];
            int32_t e_cur = E[i];

            f_cur = max_i32(h_up - gap_first, f_cur - gap_ext);
            int32_t h_sub = h_diag + (int32_t)row[q[i]];
            int32_t h_cur = max_i32(max_i32(0, h_sub), max_i32(e_cur, f_cur));
            best = max_i32(best, h_cur);

            H[i] = h_cur;
            E[i] = max_i32(h_cur - gap_first, e_cur - gap_ext);

            h_diag = old_h;
            h_up = h_cur;
        }
    }
    return best;
}

int32_t fasta3_sw_banded_scalar(
    const uint8_t *restrict q, int32_t qlen,
    const uint8_t *restrict t, int32_t tlen,
    const int8_t *restrict mat, int32_t alpha_size,
    int32_t gap_first, int32_t gap_ext,
    int32_t d_center, int32_t band_half,
    int32_t *restrict scratch)
{
    if (qlen <= 0 || tlen <= 0) return 0;
    if (band_half < 0) band_half = 0;

    int32_t d_low = d_center - band_half;
    int32_t d_high = d_center + band_half;

    int32_t j_start = d_low;
    if (j_start < 0) j_start = 0;
    int32_t j_end = (qlen - 1) + d_high;
    if (j_end >= tlen) j_end = tlen - 1;
    if (j_start > j_end) return 0;

    int32_t *restrict H = scratch;
    int32_t *restrict E = scratch + qlen;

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
        const int8_t *restrict row = mat + (size_t)t[j] * (size_t)alpha_size;
        int32_t i_lo = j - d_high;
        if (i_lo < 0) i_lo = 0;
        int32_t i_hi = j - d_low;
        if (i_hi >= qlen) i_hi = qlen - 1;
        if (i_lo > i_hi) continue;

        int32_t h_diag = (i_lo > 0 && j > j_start) ? H[i_lo - 1] : 0;
        int32_t f_cur = NEG_INF;
        int32_t h_up = 0;

        for (int32_t i = i_lo; i <= i_hi; ++i) {
            int32_t old_h = H[i];
            int32_t e_cur = E[i];

            f_cur = max_i32(h_up - gap_first, f_cur - gap_ext);
            int32_t h_sub = h_diag + (int32_t)row[q[i]];
            int32_t h_cur = max_i32(max_i32(0, h_sub), max_i32(e_cur, f_cur));
            best = max_i32(best, h_cur);

            H[i] = h_cur;
            E[i] = max_i32(h_cur - gap_first, e_cur - gap_ext);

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
