#ifndef USA_SIMD_H
#define USA_SIMD_H

#include <stdint.h>

/* implicit modes:
 *   1: distance score 1/(d2*rc + 1) on the fly
 *   2: secondary-structure score (sec1 == sec2) ? 1.0f : 0.0f on the fly
 *   3: distance + 0.5*SS score on the fly */
typedef struct {
    int n1, n2;
    int implicit;
    const float *xr, *yr, *zr; /* rotated chain 1 (1-based, length n1) */
    const float *x2, *y2, *z2; /* chain 2 (1-based, length n2) */
    const int *sec1, *sec2;    /* secondary structure (1-based, modes 2 and 3) */
    float rc;                  /* 1.0f / (d0_search^2) */
    float gap;                 /* gap opening penalty (<= 0.0f) */
    float *scratch;            /* workspace floats: >= 8 * (n1 + 64) */
    uint8_t *bits;             /* traceback bit buffer */
    int *invmap;               /* output: 1-based [1..n2], -1 if unaligned */
} usa_dp_args;

void usa_dp_avx2(const usa_dp_args *a);
void usa_dp_avx512(const usa_dp_args *a);

/* Fused IEEE-754 rotation + d8-filtered sum of 1/(d2*rc+1) on n contiguous pairs (0-based).
 * Skips vector division on blocks where all lanes exceed d82; sums in exact left-to-right order. */
float usa_rot_score_d8_avx2(int n,
                            const float *ax, const float *ay, const float *az,
                            const float *bx, const float *by, const float *bz,
                            const double u[3][3], const double t[3],
                            float rc, float d82);
float usa_rot_score_d8_avx512(int n,
                              const float *ax, const float *ay, const float *az,
                              const float *bx, const float *by, const float *bz,
                              const double u[3][3], const double t[3],
                              float rc, float d82);

/* Fused IEEE-754 rotation + cutoff index extraction + TM score sum for rot_and_score.
 * Stores dis2_out[0..n-1], appends 1-based indices (k+1) with d2 < d_tmp2 into ia_out[1..],
 * sets *n_cut_out, and returns exact left-to-right sum of 1/(d2*rc+1) (filtered by d2 <= d82 when use_d8 != 0). */
float usa_rot_score_tm_avx2(int n,
                            const float *ax, const float *ay, const float *az,
                            const float *bx, const float *by, const float *bz,
                            const double u[3][3], const double t[3],
                            float rc, float d_tmp2, float d82, int use_d8,
                            float *dis2_out, int *ia_out, int *n_cut_out);
float usa_rot_score_tm_avx512(int n,
                              const float *ax, const float *ay, const float *az,
                              const float *bx, const float *by, const float *bz,
                              const double u[3][3], const double t[3],
                              float rc, float d_tmp2, float d82, int use_d8,
                              float *dis2_out, int *ia_out, int *n_cut_out);

/* Bit-exact sequential Kabsch cross-covariance accumulation (5 x 256-bit lanes, zero reassociation).
 * xy_packed: 8 doubles per 1-based entry [x1,y1,z1,0, x2,y2,z2,0].
 * a_dbl, b_dbl: 4 doubles per entry [x,y,z,0]. */
void usa_u3b_sums_packed_avx2(const double *xy_packed, const int *idx, int start, int n, double out15[15]);
void usa_u3b_sums_ab_avx2(const double *a_dbl, const double *b_dbl, int n, double out15[15]);

#endif
