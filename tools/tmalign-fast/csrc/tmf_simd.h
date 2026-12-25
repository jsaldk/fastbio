/* ISA-specific kernels, selected once at run time by CPUID. */
#ifndef TMF_SIMD_H
#define TMF_SIMD_H
#include <stdint.h>

/* Needleman-Wunsch style DP of the reference (gap only after a diagonal
 * move), evaluated as a skewed wavefront: SIMD lanes are consecutive
 * columns, lane k lags k rows behind lane 0.  Every cell performs exactly
 * the scalar float operations, so results are bit-identical.
 *
 * Scores are either implicit, 1/(|R x1_i - x2_j|^2 * rc + 1) from the rotated
 * chain-1 coordinates, or an explicit column-major matrix (ld = n1 + 1). */
typedef struct {
    int n1, n2;
    float gap;
    int implicit;
    const float *xr, *yr, *zr;      /* rotated chain 1, 1-based (implicit) */
    const float *x2, *y2, *z2;      /* chain 2, 1-based (implicit)        */
    float rc;                       /* 1/d0^2 (implicit)                  */
    const float *score;             /* explicit matrix or NULL             */
    float *scratch;                 /* >= 8*(n1+64) + 6*(n2+64) floats     */
    uint8_t *bits;                  /* >= 2*(n2/8+2)*(n1+80) bytes         */
    int *invmap;                    /* out: invmap[j] = i or -1, 1-based   */
} tmf_dp_args;

void tmf_dp_avx2(const tmf_dp_args *a);
void tmf_dp_avx512(const tmf_dp_args *a);

/* Fused rotation + squared distance (+ optional reciprocal TM term) over
 * n contiguous 0-based residues. Strictly IEEE-rounded, no FMA.
 * xt/yt/zt and inv_out may be NULL. */
void tmf_rotx_dist2_avx2(const double u[3][3], const double t[3],
                         const float *x1, const float *y1, const float *z1,
                         const float *x2, const float *y2, const float *z2,
                         int n, float rc,
                         float *xt, float *yt, float *zt,
                         float *dis2_out, float *inv_out);

void tmf_rotx_dist2_avx512(const double u[3][3], const double t[3],
                           const float *x1, const float *y1, const float *z1,
                           const float *x2, const float *y2, const float *z2,
                           int n, float rc,
                           float *xt, float *yt, float *zt,
                           float *dis2_out, float *inv_out);

#endif
