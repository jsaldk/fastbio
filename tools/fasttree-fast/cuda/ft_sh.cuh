// One SH-like bootstrap vote. Keep the CPU's draw order, comparisons (including
// ties/NaNs), and FP64 additions. col is [draw][replicate], pointing at draw 0
// of this replicate. sites is [topology][position] of *host* natural logs.
#pragma once
#include <stddef.h>

#ifdef __CUDACC__
__host__ __device__
#endif
static inline int ft_sh_vote(size_t np, size_t stride, const int *col,
                             const double *ll, const double *sites) {
    const double d1 = ll[0] - ll[1], d2 = ll[0] - ll[2];
    double a = -ll[0], b = -ll[1], c = -ll[2];
    for (size_t j = 0; j < np; ++j) {
        const int pos = col[j * stride];
        a += sites[pos];
        b += sites[np + pos];
        c += sites[2 * np + pos];
    }
    // Rotate into (best, next, last) without dynamically indexing registers.
    if (b > a) {
        if (c > b) { const double t = c; c = b; b = a; a = t; }
        else       { const double t = a; a = b; b = c; c = t; }
    } else if (c > a) {
        const double t = c; c = b; b = a; a = t;
    }
    const double r1 = a - b, r2 = a - c;
    return (r1 < r2 ? r1 : r2) < (d1 < d2 ? d1 : d2);
}
