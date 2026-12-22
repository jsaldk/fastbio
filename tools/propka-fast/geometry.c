/* Double precision geometry for PROPKA. Keep atom order and separate adds.
 * Buffers are contiguous arrays owned by the caller for each invocation. */
#include <math.h>
#include <stddef.h>

static inline double d2(const double *a, const double *b) {
    double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return x*x + y*y + z*z;
}

/* Each heavy atom stores xyz, a dense residue ordinal and its volume.
 * The query is xyz plus its own residue ordinal. */
size_t measure(const double *atoms, size_t n, const double *query,
               double cutoff2, double burial2, double floor4, double *out) {
    size_t count = 0;
    double sum = 0;
    for (size_t i = 0; i < n; ++i, atoms += 5) {
        if (atoms[3] == query[3]) continue;
        double r2 = d2(atoms, query);
        if (r2 < cutoff2) {
            double r4 = r2*r2;
            sum += atoms[4] / (r4 > floor4 ? r4 : floor4);
        }
        count += r2 < burial2;
    }
    *out = sum;
    return count;
}

/* Bound admissible pairs using ALL interaction atoms, never a centroid.
 * Keep pairs at the upstream search sentinel for its own error handling.
 * Empty groups are skipped as they are upstream. */
size_t screen(const double *xyz, const size_t *offset, size_t groups,
              const double *query, size_t m, double cutoff,
              double sentinel, size_t *out) {
    size_t count = 0;
    for (size_t g = 0; g < groups; ++g) {
        if (offset[g] == offset[g+1]) continue;
        double best = sentinel;
        for (size_t i = offset[g]; i < offset[g+1]; ++i) {
            for (size_t j = 0; j < m; ++j) {
                double d = d2(xyz + 3*i, query + 3*j);
                if (d < best) best = d;
            }
        }
        if (best == sentinel || sqrt(best) <= cutoff) out[count++] = g;
    }
    return count;
}
