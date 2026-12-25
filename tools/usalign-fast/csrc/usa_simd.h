#ifndef USA_SIMD_H
#define USA_SIMD_H

#include <stdint.h>

typedef struct {
    int n1, n2;
    int implicit;           /* 1: compute 1/(1 + d^2 * rc) on the fly, 0: read score[] */
    const float *score;     /* column-major (n1+1)*(n2+1) when implicit == 0 */
    const float *xr, *yr, *zr; /* rotated chain 1 (1-based, length n1) */
    const float *x2, *y2, *z2; /* chain 2 (1-based, length n2) */
    float rc;               /* 1.0f / (d0_search^2) */
    float gap;              /* gap opening penalty (<= 0.0f) */
    float *scratch;         /* workspace floats */
    uint8_t *bits;          /* traceback bit buffer */
    int *invmap;            /* output: 1-based [1..n2], -1 if unaligned */
} usa_dp_args;

void usa_dp_avx2(const usa_dp_args *a);
void usa_dp_avx512(const usa_dp_args *a);

/* Fused IEEE-754 rotation + squared distance + 1/(d2*rc+1) on n contiguous pairs (0-based). */
void usa_rot_dist_inv_avx2(int n,
                           const float *ax, const float *ay, const float *az,
                           const float *bx, const float *by, const float *bz,
                           const double u[3][3], const double t[3], float rc,
                           float *dis2_out, float *inv_out);
void usa_rot_dist_inv_avx512(int n,
                             const float *ax, const float *ay, const float *az,
                             const float *bx, const float *by, const float *bz,
                             const double u[3][3], const double t[3], float rc,
                             float *dis2_out, float *inv_out);

#endif
