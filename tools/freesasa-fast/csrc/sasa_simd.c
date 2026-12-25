#include "sasa_simd.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define FREESASA_X86_64 1
#else
#define FREESASA_X86_64 0
#endif

#define FS_PI      3.14159265358979323846264338327950288
#define FS_HALFPI  1.57079632679489661923132169163975144
#define FS_TWOPI   6.28318530717958647692528676655900577

#define FS_PI_F        3.14159265358979323846f
#define FS_HALFPI_F    1.57079632679489661923f
#define FS_TWOPI_F     6.28318530717958647693f
#define FS_INV_TWOPI_F 0.15915494309189533577f
#define FS_COV_SCALE_F 10.185916357881301489f /* 64.0f / (2*pi) */

/* Degree-4 Chebyshev minimax polynomial for f32 (asin(sqrt(t))/sqrt(t) - 1)/t on [0, 0.25]
 * Max error over [-1, 1]: 2.85e-7 rad. */
#define ACOS_F0 0.16666673123836517f
#define ACOS_F1 0.07498808950185776f
#define ACOS_F2 0.045010700821876526f
#define ACOS_F3 0.026494283229112625f
#define ACOS_F4 0.038206443190574646f

/* Degree-6 Chebyshev minimax polynomial for f32 atan(z)/z on z in [0, 1] (t = z^2)
 * Max error over [0, 1]: 5.53e-7 rad. */
#define ATAN_F0  0.9999993443489075f
#define ATAN_F1 -0.3332637548446655f
#define ATAN_F2  0.19879871606826782f
#define ATAN_F3 -0.13480405509471893f
#define ATAN_F4  0.08374155312776566f
#define ATAN_F5 -0.03689862787723541f
#define ATAN_F6  0.00782548263669014f

#define STACK_NB_CAP  256
#define STACK_ARC_CAP 512

/* -------------------------------------------------------------------------
 * Runtime CPUID detection
 * ------------------------------------------------------------------------- */

int freesasa_simd_isa_level(void) {
#if FREESASA_X86_64 && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) {
        return FREESASA_ISA_AVX512F;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return FREESASA_ISA_AVX2;
    }
#endif
    return FREESASA_ISA_SCALAR;
}

const char *freesasa_simd_isa_name(void) {
    switch (freesasa_simd_isa_level()) {
        case FREESASA_ISA_AVX512F: return "avx512f";
        case FREESASA_ISA_AVX2:    return "avx2+fma";
        default:                   return "scalar";
    }
}

/* -------------------------------------------------------------------------
 * Conservative 64-sector angular coverage bitmask (exact early exit)
 * ------------------------------------------------------------------------- */

static inline uint64_t cov_bits_f(float a, float b) {
    if (b - a < 0.11f) return 0ULL;
    int b0 = (a <= 0.0f) ? 0 : ((int)(a * FS_COV_SCALE_F) + 1);
    int b1 = (b >= FS_TWOPI_F) ? 64 : (int)(b * FS_COV_SCALE_F);
    if (b0 >= 64 || b1 <= b0) return 0ULL;
    if (b1 > 64) b1 = 64;
    int len = b1 - b0;
    if (len >= 64) return ~0ULL;
    return ((1ULL << len) - 1ULL) << b0;
}

static inline uint64_t cov_bits_d(double a, double b) {
    const double scale = 64.0 / FS_TWOPI;
    int b0 = (a <= 0.0) ? 0 : ((int)(a * scale) + 1);
    int b1 = (b >= FS_TWOPI) ? 64 : (int)(b * scale);
    if (b0 >= 64 || b1 <= b0) return 0ULL;
    if (b1 > 64) b1 = 64;
    int len = b1 - b0;
    if (len >= 64) return ~0ULL;
    return ((1ULL << len) - 1ULL) << b0;
}

/* Subtractive exposed-interval list on [0, 1) turns: exact burial early-exit,
 * zero sorting, and zero wasted arc storage on buried slices. */
#define STACK_EXP_CAP 64

typedef struct {
    float *s;
    float *e;
    int n;
    int cap;
    float s_buf[STACK_EXP_CAP];
    float e_buf[STACK_EXP_CAP];
} ExpList;

static inline void exp_init(ExpList *el) {
    el->s = el->s_buf;
    el->e = el->e_buf;
    el->s[0] = 0.0f;
    el->e[0] = 1.0f;
    el->n = 1;
    el->cap = STACK_EXP_CAP;
}

static void exp_grow(ExpList *el) {
    int new_cap = el->cap * 2;
    float *ns = (float *)malloc((size_t)new_cap * sizeof(float));
    float *ne = (float *)malloc((size_t)new_cap * sizeof(float));
    memcpy(ns, el->s, (size_t)el->n * sizeof(float));
    memcpy(ne, el->e, (size_t)el->n * sizeof(float));
    if (el->s != el->s_buf) {
        free(el->s);
        free(el->e);
    }
    el->s = ns;
    el->e = ne;
    el->cap = new_cap;
}

static inline void exp_free(ExpList *el) {
    if (el->s != el->s_buf) {
        free(el->s);
        free(el->e);
    }
}

static inline int exp_punch(ExpList *el, float lo, float hi) {
    int n = el->n;
    float *es_arr = el->s;
    float *ee_arr = el->e;
    if (n == 1) {
        float es = es_arr[0], ee = ee_arr[0];
        if (hi <= es || lo >= ee) return 1;
        if (lo <= es) {
            if (hi >= ee) { el->n = 0; return 0; }
            es_arr[0] = hi;
            return 1;
        }
        if (hi >= ee) {
            ee_arr[0] = lo;
            return 1;
        }
        ee_arr[0] = lo;
        es_arr[1] = hi;
        ee_arr[1] = ee;
        el->n = 2;
        return 2;
    }
    for (int i = 0; i < n; ) {
        float es = es_arr[i], ee = ee_arr[i];
        if (hi <= es || lo >= ee) { i++; continue; }
        if (lo <= es) {
            if (hi >= ee) {
                n--;
                es_arr[i] = es_arr[n];
                ee_arr[i] = ee_arr[n];
                continue;
            }
            es_arr[i] = hi;
            i++;
        } else if (hi >= ee) {
            ee_arr[i] = lo;
            i++;
        } else {
            ee_arr[i] = lo;
            if (n == el->cap) {
                el->n = n;
                exp_grow(el);
                es_arr = el->s;
                ee_arr = el->e;
            }
            es_arr[n] = hi;
            ee_arr[n] = ee;
            n++;
            i++;
        }
    }
    el->n = n;
    return n;
}

static inline int exp_subtract(ExpList *el, float beta_t, float alpha_t) {
    float lo = beta_t - alpha_t;
    float hi = beta_t + alpha_t;
    if (lo < 0.0f) {
        if (exp_punch(el, 0.0f, hi) == 0) return 0;
        return exp_punch(el, lo + 1.0f, 1.0f);
    }
    if (hi > 1.0f) {
        if (exp_punch(el, lo, 1.0f) == 0) return 0;
        return exp_punch(el, 0.0f, hi - 1.0f);
    }
    return exp_punch(el, lo, hi);
}

static inline double exp_exposed_rad(const ExpList *el) {
    double s = 0.0;
    for (int i = 0; i < el->n; ++i) {
        s += (double)(el->e[i] - el->s[i]);
    }
    return s > 0.0 ? s * FS_TWOPI : 0.0;
}

static inline void push_arc_d(
    double beta,
    double alpha,
    double *starts,
    double *ends,
    int *n_arcs,
    uint64_t *cov_mask
) {
    double lo = beta - alpha;
    double hi = beta + alpha;
    int n = *n_arcs;
    if (lo < 0.0) {
        starts[n] = 0.0;
        ends[n]   = hi;
        n++;
        double lo2 = lo + FS_TWOPI;
        starts[n] = lo2;
        ends[n]   = FS_TWOPI;
        n++;
        *cov_mask |= cov_bits_d(0.0, hi) | cov_bits_d(lo2, FS_TWOPI);
    } else if (hi > FS_TWOPI) {
        starts[n] = lo;
        ends[n]   = FS_TWOPI;
        n++;
        double hi2 = hi - FS_TWOPI;
        starts[n] = 0.0;
        ends[n]   = hi2;
        n++;
        *cov_mask |= cov_bits_d(lo, FS_TWOPI) | cov_bits_d(0.0, hi2);
    } else {
        starts[n] = lo;
        ends[n]   = hi;
        n++;
        *cov_mask |= cov_bits_d(lo, hi);
    }
    *n_arcs = n;
}

static inline double exposed_arc_d(double *starts, double *ends, int n_arcs) {
    if (n_arcs <= 0) return FS_TWOPI;
    if (n_arcs == 1) {
        double exposed = FS_TWOPI - (ends[0] - starts[0]);
        return exposed > 0.0 ? exposed : 0.0;
    }
    for (int i = 1; i < n_arcs; ++i) {
        double ks = starts[i];
        double ke = ends[i];
        int j = i - 1;
        while (j >= 0 && starts[j] > ks) {
            starts[j + 1] = starts[j];
            ends[j + 1]   = ends[j];
            j--;
        }
        starts[j + 1] = ks;
        ends[j + 1]   = ke;
    }
    double cur_s = starts[0];
    double cur_e = ends[0];
    double occluded = 0.0;
    for (int i = 1; i < n_arcs; ++i) {
        double s = starts[i];
        double e = ends[i];
        if (s <= cur_e) {
            if (e > cur_e) cur_e = e;
        } else {
            occluded += (cur_e - cur_s);
            cur_s = s;
            cur_e = e;
        }
    }
    occluded += (cur_e - cur_s);
    double exposed = FS_TWOPI - occluded;
    return exposed > 0.0 ? exposed : 0.0;
}

/* -------------------------------------------------------------------------
 * SoA Neighbor Buffer (stack fast-path, zero second-pass gathers!)
 * ------------------------------------------------------------------------- */

typedef struct {
    int   *idx;
    float *dx;
    float *dy;
    float *dz;
    float *d2;
    float *rj2;
    int len;
    int cap;
    int   s_idx[STACK_NB_CAP];
    float s_dx[STACK_NB_CAP];
    float s_dy[STACK_NB_CAP];
    float s_dz[STACK_NB_CAP];
    float s_d2[STACK_NB_CAP];
    float s_rj2[STACK_NB_CAP];
} NbSoa;

static inline void nbsoa_init(NbSoa *b) {
    b->idx = b->s_idx;
    b->dx  = b->s_dx;
    b->dy  = b->s_dy;
    b->dz  = b->s_dz;
    b->d2  = b->s_d2;
    b->rj2 = b->s_rj2;
    b->len = 0;
    b->cap = STACK_NB_CAP;
}

static void nbsoa_grow(NbSoa *b, int min_cap) {
    int new_cap = b->cap * 2;
    while (new_cap < min_cap) new_cap *= 2;
    int   *n_idx = (int *)malloc((size_t)new_cap * sizeof(int));
    float *n_dx  = (float *)malloc((size_t)new_cap * sizeof(float));
    float *n_dy  = (float *)malloc((size_t)new_cap * sizeof(float));
    float *n_dz  = (float *)malloc((size_t)new_cap * sizeof(float));
    float *n_d2  = (float *)malloc((size_t)new_cap * sizeof(float));
    float *n_rj2 = (float *)malloc((size_t)new_cap * sizeof(float));
    if (b->len > 0) {
        memcpy(n_idx, b->idx, (size_t)b->len * sizeof(int));
        memcpy(n_dx,  b->dx,  (size_t)b->len * sizeof(float));
        memcpy(n_dy,  b->dy,  (size_t)b->len * sizeof(float));
        memcpy(n_dz,  b->dz,  (size_t)b->len * sizeof(float));
        memcpy(n_d2,  b->d2,  (size_t)b->len * sizeof(float));
        memcpy(n_rj2, b->rj2, (size_t)b->len * sizeof(float));
    }
    if (b->idx != b->s_idx) {
        free(b->idx); free(b->dx); free(b->dy);
        free(b->dz); free(b->d2); free(b->rj2);
    }
    b->idx = n_idx; b->dx = n_dx; b->dy = n_dy;
    b->dz = n_dz; b->d2 = n_d2; b->rj2 = n_rj2;
    b->cap = new_cap;
}

static inline void nbsoa_ensure(NbSoa *b, int need) {
    if (need > b->cap) nbsoa_grow(b, need);
}

static inline void nbsoa_push(NbSoa *b, int id, float dx, float dy, float dz, float d2, float rj2) {
    if (b->len == b->cap) nbsoa_grow(b, b->cap + 16);
    int k = b->len++;
    b->idx[k] = id;
    b->dx[k]  = dx;
    b->dy[k]  = dy;
    b->dz[k]  = dz;
    b->d2[k]  = d2;
    b->rj2[k] = rj2;
}

static inline void nbsoa_append(NbSoa *dst, const NbSoa *src) {
    if (src->len == 0) return;
    nbsoa_ensure(dst, dst->len + src->len + 16);
    memcpy(dst->idx + dst->len, src->idx, (size_t)src->len * sizeof(int));
    memcpy(dst->dx  + dst->len, src->dx,  (size_t)src->len * sizeof(float));
    memcpy(dst->dy  + dst->len, src->dy,  (size_t)src->len * sizeof(float));
    memcpy(dst->dz  + dst->len, src->dz,  (size_t)src->len * sizeof(float));
    memcpy(dst->d2  + dst->len, src->d2,  (size_t)src->len * sizeof(float));
    memcpy(dst->rj2 + dst->len, src->rj2, (size_t)src->len * sizeof(float));
    dst->len += src->len;
}

static inline void nbsoa_free(NbSoa *b) {
    if (b->idx != b->s_idx) {
        free(b->idx); free(b->dx); free(b->dy);
        free(b->dz); free(b->d2); free(b->rj2);
    }
}

/* -------------------------------------------------------------------------
 * Scalar neighbor gather (f64 exact)
 * ------------------------------------------------------------------------- */

typedef struct {
    int *data;
    int len;
    int cap;
    int stack_buf[STACK_NB_CAP];
} IntBuf;

static inline void ib_init(IntBuf *b) { b->data = b->stack_buf; b->len = 0; b->cap = STACK_NB_CAP; }
static inline void ib_push(IntBuf *b, int v) {
    if (b->len == b->cap) {
        int nc = b->cap * 2;
        int *nd = (int *)malloc((size_t)nc * sizeof(int));
        memcpy(nd, b->data, (size_t)b->len * sizeof(int));
        if (b->data != b->stack_buf) free(b->data);
        b->data = nd; b->cap = nc;
    }
    b->data[b->len++] = v;
}
static inline void ib_free(IntBuf *b) { if (b->data != b->stack_buf) free(b->data); }

static int gather_neighbors_scalar(const FreeSasaGrid *g, int slot, IntBuf *close_nb, IntBuf *far_nb) {
    const double xi = g->sx[slot], yi = g->sy[slot], zi = g->sz[slot], ri = g->sr[slot];
    const int cx = (int)g->slot_cx[slot], cy = (int)g->slot_cy[slot], cz = (int)g->slot_cz[slot];
    const int x0 = (cx > 0) ? cx - 1 : 0, x1 = (cx + 1 < g->nx) ? cx + 1 : g->nx - 1;
    const int y0 = (cy > 0) ? cy - 1 : 0, y1 = (cy + 1 < g->ny) ? cy + 1 : g->ny - 1;
    const int z0 = (cz > 0) ? cz - 1 : 0, z1 = (cz + 1 < g->nz) ? cz + 1 : g->nz - 1;
    const int ny_nz = g->ny * g->nz, nz = g->nz;

    close_nb->len = 0;
    far_nb->len = 0;
    for (int gx = x0; gx <= x1; ++gx) {
        int bx = gx * ny_nz;
        for (int gy = y0; gy <= y1; ++gy) {
            int bxy = bx + gy * nz;
            for (int gz = z0; gz <= z1; ++gz) {
                int c = bxy + gz;
                int s = (int)g->cell_start[c], e = (int)g->cell_end[c];
                for (int j = s; j < e; ++j) {
                    if (j == slot) continue;
                    double rj = g->sr[j];
                    if (rj <= 0.0) continue;
                    double dx = g->sx[j] - xi, dy = g->sy[j] - yi, dz = g->sz[j] - zi;
                    double rsum = ri + rj;
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 >= rsum * rsum) continue;
                    if (rj > ri) {
                        double rdiff = rj - ri;
                        if (d2 <= rdiff * rdiff) return -1;
                    }
                    if (d2 < 0.38 * rsum * rsum) ib_push(close_nb, j);
                    else ib_push(far_nb, j);
                }
            }
        }
    }
    for (int k = 0; k < far_nb->len; ++k) ib_push(close_nb, far_nb->data[k]);
    return close_nb->len;
}

static void sr_chunk_scalar(
    const FreeSasaGrid *g, int start, int end, int n_points,
    const double *px, const double *py, const double *pz, double *out_areas
) {
    IntBuf nb, far_nb;
    ib_init(&nb); ib_init(&far_nb);
    double s_ux[STACK_NB_CAP], s_uy[STACK_NB_CAP], s_uz[STACK_NB_CAP], s_th[STACK_NB_CAP];
    double *ux = s_ux, *uy = s_uy, *uz = s_uz, *th = s_th;
    int nb_cap = STACK_NB_CAP;

    for (int slot = start; slot < end; ++slot) {
        double ri = g->sr[slot];
        if (ri <= 0.0) { out_areas[slot] = 0.0; continue; }
        int n_nb = gather_neighbors_scalar(g, slot, &nb, &far_nb);
        if (n_nb < 0) { out_areas[slot] = 0.0; continue; }
        if (n_nb == 0) { out_areas[slot] = 4.0 * FS_PI * g->sr2[slot]; continue; }
        if (n_nb > nb_cap) {
            if (ux != s_ux) { free(ux); free(uy); free(uz); free(th); }
            nb_cap = n_nb + 32;
            ux = (double *)malloc((size_t)nb_cap * sizeof(double));
            uy = (double *)malloc((size_t)nb_cap * sizeof(double));
            uz = (double *)malloc((size_t)nb_cap * sizeof(double));
            th = (double *)malloc((size_t)nb_cap * sizeof(double));
        }
        double xi = g->sx[slot], yi = g->sy[slot], zi = g->sz[slot];
        double ri2 = g->sr2[slot], inv_2ri = 0.5 / ri;
        for (int k = 0; k < n_nb; ++k) {
            int j = nb.data[k];
            double dx = g->sx[j] - xi, dy = g->sy[j] - yi, dz = g->sz[j] - zi;
            double d2 = dx * dx + dy * dy + dz * dz;
            ux[k] = dx; uy[k] = dy; uz[k] = dz;
            th[k] = (ri2 + d2 - g->sr2[j]) * inv_2ri;
        }
        int exposed = 0;
        for (int p = 0; p < n_points; ++p) {
            double x = px[p], y = py[p], z = pz[p];
            int buried = 0;
            for (int k = 0; k < n_nb; ++k) {
                if (ux[k] * x + uy[k] * y + uz[k] * z > th[k]) { buried = 1; break; }
            }
            exposed += (1 - buried);
        }
        out_areas[slot] = 4.0 * FS_PI * ri2 * (double)exposed / (double)n_points;
    }
    if (ux != s_ux) { free(ux); free(uy); free(uz); free(th); }
    ib_free(&nb); ib_free(&far_nb);
}

static void lr_chunk_scalar(
    const FreeSasaGrid *g, int start, int end, int n_slices,
    const double *z_unit, const double *r_unit, double *out_areas
) {
    IntBuf nb, far_nb;
    ib_init(&nb); ib_init(&far_nb);
    double s_dz[STACK_NB_CAP], s_dxy[STACK_NB_CAP], s_dxy2[STACK_NB_CAP], s_rj2[STACK_NB_CAP], s_beta[STACK_NB_CAP];
    double *nb_dz = s_dz, *nb_dxy = s_dxy, *nb_dxy2 = s_dxy2, *nb_rj2 = s_rj2, *nb_beta = s_beta;
    int nb_cap = STACK_NB_CAP;
    double s_as[STACK_ARC_CAP], s_ae[STACK_ARC_CAP];
    double *as = s_as, *ae = s_ae;
    int arc_cap = STACK_ARC_CAP;

    for (int slot = start; slot < end; ++slot) {
        double ri = g->sr[slot];
        if (ri <= 0.0 || n_slices <= 0) { out_areas[slot] = 0.0; continue; }
        int n_nb = gather_neighbors_scalar(g, slot, &nb, &far_nb);
        if (n_nb < 0) { out_areas[slot] = 0.0; continue; }
        if (n_nb == 0) { out_areas[slot] = 4.0 * FS_PI * g->sr2[slot]; continue; }
        if (n_nb > nb_cap) {
            if (nb_dz != s_dz) { free(nb_dz); free(nb_dxy); free(nb_dxy2); free(nb_rj2); free(nb_beta); }
            nb_cap = n_nb + 32;
            nb_dz   = (double *)malloc((size_t)nb_cap * sizeof(double));
            nb_dxy  = (double *)malloc((size_t)nb_cap * sizeof(double));
            nb_dxy2 = (double *)malloc((size_t)nb_cap * sizeof(double));
            nb_rj2  = (double *)malloc((size_t)nb_cap * sizeof(double));
            nb_beta = (double *)malloc((size_t)nb_cap * sizeof(double));
        }
        if (2 * n_nb + 4 > arc_cap) {
            if (as != s_as) { free(as); free(ae); }
            arc_cap = 2 * n_nb + 64;
            as = (double *)malloc((size_t)arc_cap * sizeof(double));
            ae = (double *)malloc((size_t)arc_cap * sizeof(double));
        }
        double xi = g->sx[slot], yi = g->sy[slot], zi = g->sz[slot];
        for (int k = 0; k < n_nb; ++k) {
            int j = nb.data[k];
            double dx = g->sx[j] - xi, dy = g->sy[j] - yi, dz = g->sz[j] - zi;
            double dxy2 = dx * dx + dy * dy;
            double b = atan2(dy, dx);
            if (b < 0.0) b += FS_TWOPI;
            nb_dz[k] = dz; nb_dxy2[k] = dxy2; nb_dxy[k] = sqrt(dxy2);
            nb_rj2[k] = g->sr2[j]; nb_beta[k] = b;
        }
        double sum_arc = 0.0;
        for (int s = 0; s < n_slices; ++s) {
            double zs = ri * z_unit[s], ris = ri * r_unit[s], ris2 = ris * ris, two_ris = 2.0 * ris;
            int n_arcs = 0, buried = 0;
            uint64_t cov = 0ULL;
            for (int k = 0; k < n_nb; ++k) {
                double dz = nb_dz[k] - zs;
                double rj2 = nb_rj2[k] - dz * dz;
                if (rj2 <= 0.0) continue;
                double num = ris2 + nb_dxy2[k] - rj2;
                double den = two_ris * nb_dxy[k];
                if (num >= den) continue;
                if (num <= -den) { buried = 1; break; }
                double cos_a = num / den;
                if (cos_a > 1.0) cos_a = 1.0; else if (cos_a < -1.0) cos_a = -1.0;
                push_arc_d(nb_beta[k], acos(cos_a), as, ae, &n_arcs, &cov);
                if (cov == ~0ULL) { buried = 1; break; }
            }
            if (!buried) sum_arc += exposed_arc_d(as, ae, n_arcs);
        }
        out_areas[slot] = sum_arc * ri * (2.0 * ri / (double)n_slices);
    }
    if (nb_dz != s_dz) { free(nb_dz); free(nb_dxy); free(nb_dxy2); free(nb_rj2); free(nb_beta); }
    if (as != s_as) { free(as); free(ae); }
    ib_free(&nb); ib_free(&far_nb);
}

/* =========================================================================
 * x86-64 AVX2+FMA and AVX-512F SIMD Engines
 * ========================================================================= */

#if FREESASA_X86_64

/* -------------------------------------------------------------------------
 * AVX2+FMA: acos (in turns [0, 0.5]) & atan2 (in turns [0, 1))
 * ------------------------------------------------------------------------- */

__attribute__((target("avx2,fma")))
static inline __m256 acos_turns_avx2(__m256 x) {
    const __m256 sign_m   = _mm256_set1_ps(-0.0f);
    const __m256 zero     = _mm256_setzero_ps();
    const __m256 half     = _mm256_set1_ps(0.5f);
    const __m256 one      = _mm256_set1_ps(1.0f);
    const __m256 two      = _mm256_set1_ps(2.0f);
    const __m256 pi       = _mm256_set1_ps(FS_PI_F);
    const __m256 half_pi  = _mm256_set1_ps(FS_HALFPI_F);
    const __m256 inv2pi   = _mm256_set1_ps(FS_INV_TWOPI_F);

    __m256 a = _mm256_andnot_ps(sign_m, x);
    __m256 big = _mm256_cmp_ps(a, half, _CMP_GT_OQ);

    __m256 t_small = _mm256_mul_ps(a, a);
    __m256 t_big   = _mm256_max_ps(zero, _mm256_mul_ps(half, _mm256_sub_ps(one, a)));
    __m256 t       = _mm256_blendv_ps(t_small, t_big, big);
    __m256 u       = _mm256_blendv_ps(a, _mm256_sqrt_ps(t_big), big);

    __m256 p = _mm256_set1_ps(ACOS_F4);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(ACOS_F3));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(ACOS_F2));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(ACOS_F1));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(ACOS_F0));

    __m256 asi = _mm256_fmadd_ps(_mm256_mul_ps(u, t), p, u);
    __m256 neg = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);

    __m256 res_small = _mm256_blendv_ps(_mm256_sub_ps(half_pi, asi), _mm256_add_ps(half_pi, asi), neg);
    __m256 two_asi   = _mm256_mul_ps(two, asi);
    __m256 res_big   = _mm256_blendv_ps(two_asi, _mm256_sub_ps(pi, two_asi), neg);
    return _mm256_mul_ps(_mm256_blendv_ps(res_small, res_big, big), inv2pi);
}

__attribute__((target("avx2,fma")))
static inline __m256 atan2_turns_avx2(__m256 y, __m256 x) {
    const __m256 sign_m  = _mm256_set1_ps(-0.0f);
    const __m256 zero    = _mm256_setzero_ps();
    const __m256 half_pi = _mm256_set1_ps(FS_HALFPI_F);
    const __m256 pi      = _mm256_set1_ps(FS_PI_F);
    const __m256 twopi   = _mm256_set1_ps(FS_TWOPI_F);
    const __m256 inv2pi  = _mm256_set1_ps(FS_INV_TWOPI_F);
    const __m256 one     = _mm256_set1_ps(1.0f);
    const __m256 eps     = _mm256_set1_ps(1e-30f);

    __m256 ax = _mm256_andnot_ps(sign_m, x);
    __m256 ay = _mm256_andnot_ps(sign_m, y);
    __m256 swap = _mm256_cmp_ps(ay, ax, _CMP_GT_OQ);

    __m256 num = _mm256_blendv_ps(ay, ax, swap);
    __m256 den = _mm256_max_ps(eps, _mm256_blendv_ps(ax, ay, swap));
    __m256 z = _mm256_div_ps(num, den);
    __m256 t = _mm256_mul_ps(z, z);

    __m256 p = _mm256_set1_ps(ATAN_F6);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(ATAN_F5));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(ATAN_F4));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(ATAN_F3));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(ATAN_F2));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(ATAN_F1));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(ATAN_F0));

    __m256 r = _mm256_mul_ps(z, p);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(half_pi, r), swap);

    __m256 x_neg = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(pi, r), x_neg);
    __m256 y_neg = _mm256_cmp_ps(y, zero, _CMP_LT_OQ);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(twopi, r), y_neg);

    __m256 turns = _mm256_mul_ps(r, inv2pi);
    turns = _mm256_blendv_ps(turns, zero, _mm256_cmp_ps(turns, one, _CMP_GE_OQ));
    return turns;
}

/* Single-pass AVX2 neighbor gather populating SoA (idx, dx, dy, dz, d2, rj2) directly */
__attribute__((target("avx2,fma")))
static int gather_neighbors_soa_avx2(
    const FreeSasaGrid *g,
    int slot,
    NbSoa *close_nb,
    NbSoa *far_nb
) {
    const float xi = g->sx32[slot];
    const float yi = g->sy32[slot];
    const float zi = g->sz32[slot];
    const float ri = g->sr32[slot];

    const __m256 vxi     = _mm256_set1_ps(xi);
    const __m256 vyi     = _mm256_set1_ps(yi);
    const __m256 vzi     = _mm256_set1_ps(zi);
    const __m256 vri     = _mm256_set1_ps(ri);
    const __m256 zero    = _mm256_setzero_ps();
    const __m256 pad     = _mm256_set1_ps(1e-4f);
    const __m256 close_k = _mm256_set1_ps(0.38f);

    const int cx = (int)g->slot_cx[slot];
    const int cy = (int)g->slot_cy[slot];
    const int cz = (int)g->slot_cz[slot];

    const int x0 = (cx > 0) ? cx - 1 : 0;
    const int x1 = (cx + 1 < g->nx) ? cx + 1 : g->nx - 1;
    const int y0 = (cy > 0) ? cy - 1 : 0;
    const int y1 = (cy + 1 < g->ny) ? cy + 1 : g->ny - 1;
    const int z0 = (cz > 0) ? cz - 1 : 0;
    const int z1 = (cz + 1 < g->nz) ? cz + 1 : g->nz - 1;

    const int ny_nz = g->ny * g->nz;
    const int nz = g->nz;
    const float *sx  = g->sx32;
    const float *sy  = g->sy32;
    const float *sz  = g->sz32;
    const float *sr  = g->sr32;
    const float *sr2 = g->sr2_32;

    close_nb->len = 0;
    far_nb->len = 0;

    for (int gx = x0; gx <= x1; ++gx) {
        int bx = gx * ny_nz;
        for (int gy = y0; gy <= y1; ++gy) {
            int bxy = bx + gy * nz;
            for (int gz = z0; gz <= z1; ++gz) {
                int c = bxy + gz;
                int s = (int)g->cell_start[c];
                int e = (int)g->cell_end[c];
                for (int j = s; j < e; j += 8) {
                    int rem = e - j;
                    int valid = (rem >= 8) ? 0xFF : ((1 << rem) - 1);

                    __m256 vrj = _mm256_loadu_ps(sr + j);
                    __m256 dx  = _mm256_sub_ps(_mm256_loadu_ps(sx + j), vxi);
                    __m256 dy  = _mm256_sub_ps(_mm256_loadu_ps(sy + j), vyi);
                    __m256 dz  = _mm256_sub_ps(_mm256_loadu_ps(sz + j), vzi);

                    __m256 d2    = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
                    __m256 rsum  = _mm256_add_ps(_mm256_add_ps(vri, vrj), pad);
                    __m256 rsum2 = _mm256_mul_ps(rsum, rsum);

                    int pos_r = _mm256_movemask_ps(_mm256_cmp_ps(vrj, zero, _CMP_GT_OQ));
                    int hit   = valid & pos_r & _mm256_movemask_ps(_mm256_cmp_ps(d2, rsum2, _CMP_LT_OQ));
                    if (!hit) continue;

                    /* Fast SIMD single-neighbor burial pre-check: rj > ri && d2 <= (rj - ri + pad)^2 */
                    __m256 rdiff = _mm256_sub_ps(vrj, vri);
                    __m256 rdiff_p = _mm256_add_ps(rdiff, pad);
                    int maybe_bur = hit
                        & _mm256_movemask_ps(_mm256_cmp_ps(rdiff, zero, _CMP_GT_OQ))
                        & _mm256_movemask_ps(_mm256_cmp_ps(d2, _mm256_mul_ps(rdiff_p, rdiff_p), _CMP_LE_OQ));

                    if (maybe_bur) {
                        int bm = maybe_bur;
                        while (bm) {
                            int lane = __builtin_ctz((unsigned)bm);
                            bm &= (bm - 1);
                            int idx = j + lane;
                            if (idx == slot) continue;
                            double rj_d = g->sr[idx], ri_d = g->sr[slot];
                            if (rj_d > ri_d) {
                                double ddx = g->sx[idx] - g->sx[slot];
                                double ddy = g->sy[idx] - g->sy[slot];
                                double ddz = g->sz[idx] - g->sz[slot];
                                double rd = rj_d - ri_d;
                                if (ddx * ddx + ddy * ddy + ddz * ddz <= rd * rd) return -1;
                            }
                        }
                    }

                    int close_m = _mm256_movemask_ps(_mm256_cmp_ps(d2, _mm256_mul_ps(close_k, rsum2), _CMP_LT_OQ));
                    float buf_dx[8], buf_dy[8], buf_dz[8], buf_d2[8];
                    _mm256_storeu_ps(buf_dx, dx);
                    _mm256_storeu_ps(buf_dy, dy);
                    _mm256_storeu_ps(buf_dz, dz);
                    _mm256_storeu_ps(buf_d2, d2);

                    while (hit) {
                        int lane = __builtin_ctz((unsigned)hit);
                        hit &= (hit - 1);
                        int idx = j + lane;
                        if (idx == slot) continue;
                        NbSoa *dst = (close_m & (1 << lane)) ? close_nb : far_nb;
                        nbsoa_push(dst, idx, buf_dx[lane], buf_dy[lane], buf_dz[lane], buf_d2[lane], sr2[idx]);
                    }
                }
            }
        }
    }
    nbsoa_append(close_nb, far_nb);
    return close_nb->len;
}

/* AVX2+FMA Shrake & Rupley: 32-wide f32 (4 x __m256) + exact f64 borderline guard */
__attribute__((target("avx2,fma")))
static void sr_chunk_avx2(
    const FreeSasaGrid *g,
    int start,
    int end,
    int n_points,
    const double *px,
    const double *py,
    const double *pz,
    const float *px32,
    const float *py32,
    const float *pz32,
    double *out_areas
) {
    NbSoa nb, far_nb;
    nbsoa_init(&nb);
    nbsoa_init(&far_nb);

    float s_th[STACK_NB_CAP];
    float *th = s_th;
    int th_cap = STACK_NB_CAP;

    const __m256 eps_pos = _mm256_set1_ps(3e-4f);
    const __m256 eps_neg = _mm256_set1_ps(-3e-4f);

    for (int slot = start; slot < end; ++slot) {
        double ri_d = g->sr[slot];
        if (ri_d <= 0.0) { out_areas[slot] = 0.0; continue; }
        int n_nb = gather_neighbors_soa_avx2(g, slot, &nb, &far_nb);
        if (n_nb < 0) { out_areas[slot] = 0.0; continue; }
        if (n_nb == 0) { out_areas[slot] = 4.0 * FS_PI * g->sr2[slot]; continue; }

        int n_pad = (n_nb + 7) & ~7;
        if (n_pad > th_cap) {
            if (th != s_th) free(th);
            th_cap = n_pad + 32;
            th = (float *)malloc((size_t)th_cap * sizeof(float));
        }

        /* Vectorized 8-wide thresh = (ri2 + d2 - rj2) / (2 * ri) */
        const __m256 vri2    = _mm256_set1_ps(g->sr2_32[slot]);
        const __m256 vinv2ri = _mm256_set1_ps(0.5f / g->sr32[slot]);
        for (int k = 0; k < n_nb; k += 8) {
            __m256 vd2  = _mm256_loadu_ps(nb.d2 + k);
            __m256 vrj2 = _mm256_loadu_ps(nb.rj2 + k);
            __m256 vth  = _mm256_mul_ps(_mm256_sub_ps(_mm256_add_ps(vri2, vd2), vrj2), vinv2ri);
            _mm256_storeu_ps(th + k, vth);
        }

        const float *ux = nb.dx;
        const float *uy = nb.dy;
        const float *uz = nb.dz;
        int exposed = 0;

        /* 32 points per outer step (4 x 8-wide __m256): 100 points = only 4 steps! */
        for (int p = 0; p < n_points; p += 32) {
            int rem = n_points - p;
            int a0 = (rem >=  8) ? 0xFF : ((rem >  0) ? ((1 << rem) - 1) : 0);
            int a1 = (rem >= 16) ? 0xFF : ((rem >  8) ? ((1 << (rem -  8)) - 1) : 0);
            int a2 = (rem >= 24) ? 0xFF : ((rem > 16) ? ((1 << (rem - 16)) - 1) : 0);
            int a3 = (rem >= 32) ? 0xFF : ((rem > 24) ? ((1 << (rem - 24)) - 1) : 0);
            int m0 = 0, m1 = 0, m2 = 0, m3 = 0;

            __m256 px0 = _mm256_loadu_ps(px32 + p),      py0 = _mm256_loadu_ps(py32 + p),      pz0 = _mm256_loadu_ps(pz32 + p);
            __m256 px1 = _mm256_loadu_ps(px32 + p +  8), py1 = _mm256_loadu_ps(py32 + p +  8), pz1 = _mm256_loadu_ps(pz32 + p +  8);
            __m256 px2 = _mm256_loadu_ps(px32 + p + 16), py2 = _mm256_loadu_ps(py32 + p + 16), pz2 = _mm256_loadu_ps(pz32 + p + 16);
            __m256 px3 = _mm256_loadu_ps(px32 + p + 24), py3 = _mm256_loadu_ps(py32 + p + 24), pz3 = _mm256_loadu_ps(pz32 + p + 24);

            for (int k = 0; k < n_nb; ++k) {
                __m256 vux = _mm256_set1_ps(ux[k]);
                __m256 vuy = _mm256_set1_ps(uy[k]);
                __m256 vuz = _mm256_set1_ps(uz[k]);
                __m256 vth = _mm256_set1_ps(th[k]);

                if (a0) {
                    __m256 d = _mm256_sub_ps(_mm256_fmadd_ps(vuz, pz0, _mm256_fmadd_ps(vuy, py0, _mm256_mul_ps(vux, px0))), vth);
                    int def = _mm256_movemask_ps(_mm256_cmp_ps(d, eps_pos, _CMP_GT_OQ));
                    a0 &= ~def; m0 &= ~def;
                    m0 |= (_mm256_movemask_ps(_mm256_cmp_ps(d, eps_neg, _CMP_GT_OQ)) & a0);
                }
                if (a1) {
                    __m256 d = _mm256_sub_ps(_mm256_fmadd_ps(vuz, pz1, _mm256_fmadd_ps(vuy, py1, _mm256_mul_ps(vux, px1))), vth);
                    int def = _mm256_movemask_ps(_mm256_cmp_ps(d, eps_pos, _CMP_GT_OQ));
                    a1 &= ~def; m1 &= ~def;
                    m1 |= (_mm256_movemask_ps(_mm256_cmp_ps(d, eps_neg, _CMP_GT_OQ)) & a1);
                }
                if (a2) {
                    __m256 d = _mm256_sub_ps(_mm256_fmadd_ps(vuz, pz2, _mm256_fmadd_ps(vuy, py2, _mm256_mul_ps(vux, px2))), vth);
                    int def = _mm256_movemask_ps(_mm256_cmp_ps(d, eps_pos, _CMP_GT_OQ));
                    a2 &= ~def; m2 &= ~def;
                    m2 |= (_mm256_movemask_ps(_mm256_cmp_ps(d, eps_neg, _CMP_GT_OQ)) & a2);
                }
                if (a3) {
                    __m256 d = _mm256_sub_ps(_mm256_fmadd_ps(vuz, pz3, _mm256_fmadd_ps(vuy, py3, _mm256_mul_ps(vux, px3))), vth);
                    int def = _mm256_movemask_ps(_mm256_cmp_ps(d, eps_pos, _CMP_GT_OQ));
                    a3 &= ~def; m3 &= ~def;
                    m3 |= (_mm256_movemask_ps(_mm256_cmp_ps(d, eps_neg, _CMP_GT_OQ)) & a3);
                }
                if ((a0 | a1 | a2 | a3) == 0) break;
            }

            uint32_t sure = (uint32_t)(a0 & ~m0)
                          | ((uint32_t)(a1 & ~m1) << 8)
                          | ((uint32_t)(a2 & ~m2) << 16)
                          | ((uint32_t)(a3 & ~m3) << 24);
            exposed += __builtin_popcount(sure);

            uint32_t check = (uint32_t)(a0 & m0)
                           | ((uint32_t)(a1 & m1) << 8)
                           | ((uint32_t)(a2 & m2) << 16)
                           | ((uint32_t)(a3 & m3) << 24);
            if (check) {
                double xi_d = g->sx[slot], yi_d = g->sy[slot], zi_d = g->sz[slot];
                double ri2_d = g->sr2[slot], inv_2ri_d = 0.5 / ri_d;
                while (check) {
                    int bit = __builtin_ctz(check);
                    check &= (check - 1);
                    int idx_p = p + bit;
                    double x = px[idx_p], y = py[idx_p], z = pz[idx_p];
                    int buried = 0;
                    for (int k = 0; k < n_nb; ++k) {
                        int j = nb.idx[k];
                        double dx = g->sx[j] - xi_d;
                        double dy = g->sy[j] - yi_d;
                        double dz = g->sz[j] - zi_d;
                        double d2 = dx * dx + dy * dy + dz * dz;
                        double rsum = ri_d + g->sr[j];
                        if (d2 >= rsum * rsum) continue;
                        double t_d = (ri2_d + d2 - g->sr2[j]) * inv_2ri_d;
                        if (dx * x + dy * y + dz * z > t_d) { buried = 1; break; }
                    }
                    exposed += (1 - buried);
                }
            }
        }
        out_areas[slot] = 4.0 * FS_PI * g->sr2[slot] * (double)exposed / (double)n_points;
    }

    if (th != s_th) free(th);
    nbsoa_free(&nb);
    nbsoa_free(&far_nb);
}

/* AVX2+FMA Lee & Richards: 3-tier SoA gather + algebraic half-num/half-den + subtractive ExpList */
__attribute__((target("avx2,fma")))
static int gather_neighbors_soa_3tier_avx2(
    const FreeSasaGrid *g,
    int slot,
    NbSoa *close_nb,
    NbSoa *mid_nb,
    NbSoa *far_nb
) {
    const float xi = g->sx32[slot];
    const float yi = g->sy32[slot];
    const float zi = g->sz32[slot];
    const float ri = g->sr32[slot];

    const __m256 vxi   = _mm256_set1_ps(xi);
    const __m256 vyi   = _mm256_set1_ps(yi);
    const __m256 vzi   = _mm256_set1_ps(zi);
    const __m256 vri   = _mm256_set1_ps(ri);
    const __m256 zero  = _mm256_setzero_ps();
    const __m256 pad   = _mm256_set1_ps(1e-4f);
    const __m256 k0    = _mm256_set1_ps(0.22f);
    const __m256 k1    = _mm256_set1_ps(0.48f);

    const int cx = (int)g->slot_cx[slot];
    const int cy = (int)g->slot_cy[slot];
    const int cz = (int)g->slot_cz[slot];

    const int x0 = (cx > 0) ? cx - 1 : 0;
    const int x1 = (cx + 1 < g->nx) ? cx + 1 : g->nx - 1;
    const int y0 = (cy > 0) ? cy - 1 : 0;
    const int y1 = (cy + 1 < g->ny) ? cy + 1 : g->ny - 1;
    const int z0 = (cz > 0) ? cz - 1 : 0;
    const int z1 = (cz + 1 < g->nz) ? cz + 1 : g->nz - 1;

    const int ny_nz = g->ny * g->nz;
    const int nz = g->nz;
    const float *sx  = g->sx32;
    const float *sy  = g->sy32;
    const float *sz  = g->sz32;
    const float *sr  = g->sr32;
    const float *sr2 = g->sr2_32;

    close_nb->len = 0;
    mid_nb->len = 0;
    far_nb->len = 0;

    for (int gx = x0; gx <= x1; ++gx) {
        int bx = gx * ny_nz;
        for (int gy = y0; gy <= y1; ++gy) {
            int bxy = bx + gy * nz;
            for (int gz = z0; gz <= z1; ++gz) {
                int c = bxy + gz;
                int s = (int)g->cell_start[c];
                int e = (int)g->cell_end[c];
                for (int j = s; j < e; j += 8) {
                    int rem = e - j;
                    int valid = (rem >= 8) ? 0xFF : ((1 << rem) - 1);

                    __m256 vrj = _mm256_loadu_ps(sr + j);
                    __m256 dx  = _mm256_sub_ps(_mm256_loadu_ps(sx + j), vxi);
                    __m256 dy  = _mm256_sub_ps(_mm256_loadu_ps(sy + j), vyi);
                    __m256 dz  = _mm256_sub_ps(_mm256_loadu_ps(sz + j), vzi);

                    __m256 d2    = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
                    __m256 rsum  = _mm256_add_ps(_mm256_add_ps(vri, vrj), pad);
                    __m256 rsum2 = _mm256_mul_ps(rsum, rsum);

                    int pos_r = _mm256_movemask_ps(_mm256_cmp_ps(vrj, zero, _CMP_GT_OQ));
                    int hit   = valid & pos_r & _mm256_movemask_ps(_mm256_cmp_ps(d2, rsum2, _CMP_LT_OQ));
                    if (!hit) continue;

                    __m256 rdiff = _mm256_sub_ps(vrj, vri);
                    __m256 rdiff_p = _mm256_add_ps(rdiff, pad);
                    int maybe_bur = hit
                        & _mm256_movemask_ps(_mm256_cmp_ps(rdiff, zero, _CMP_GT_OQ))
                        & _mm256_movemask_ps(_mm256_cmp_ps(d2, _mm256_mul_ps(rdiff_p, rdiff_p), _CMP_LE_OQ));
                    if (maybe_bur) {
                        int bm = maybe_bur;
                        while (bm) {
                            int lane = __builtin_ctz((unsigned)bm);
                            bm &= (bm - 1);
                            int idx = j + lane;
                            if (idx == slot) continue;
                            double rj_d = g->sr[idx], ri_d = g->sr[slot];
                            if (rj_d > ri_d) {
                                double ddx = g->sx[idx] - g->sx[slot];
                                double ddy = g->sy[idx] - g->sy[slot];
                                double ddz = g->sz[idx] - g->sz[slot];
                                double rd = rj_d - ri_d;
                                if (ddx * ddx + ddy * ddy + ddz * ddz <= rd * rd) return -1;
                            }
                        }
                    }

                    int m0 = _mm256_movemask_ps(_mm256_cmp_ps(d2, _mm256_mul_ps(k0, rsum2), _CMP_LT_OQ));
                    int m1 = _mm256_movemask_ps(_mm256_cmp_ps(d2, _mm256_mul_ps(k1, rsum2), _CMP_LT_OQ));
                    float buf_dx[8], buf_dy[8], buf_dz[8], buf_d2[8];
                    _mm256_storeu_ps(buf_dx, dx);
                    _mm256_storeu_ps(buf_dy, dy);
                    _mm256_storeu_ps(buf_dz, dz);
                    _mm256_storeu_ps(buf_d2, d2);

                    while (hit) {
                        int lane = __builtin_ctz((unsigned)hit);
                        hit &= (hit - 1);
                        int idx = j + lane;
                        if (idx == slot) continue;
                        NbSoa *dst = (m0 & (1 << lane)) ? close_nb : ((m1 & (1 << lane)) ? mid_nb : far_nb);
                        nbsoa_push(dst, idx, buf_dx[lane], buf_dy[lane], buf_dz[lane], buf_d2[lane], sr2[idx]);
                    }
                }
            }
        }
    }
    nbsoa_append(close_nb, mid_nb);
    nbsoa_append(close_nb, far_nb);
    return close_nb->len;
}

__attribute__((target("avx2,fma")))
static void lr_chunk_avx2(
    const FreeSasaGrid *g,
    int start,
    int end,
    int n_slices,
    const float *z_unit32,
    const float *r_unit32,
    double *out_areas
) {
    NbSoa nb, mid_nb, far_nb;
    nbsoa_init(&nb);
    nbsoa_init(&mid_nb);
    nbsoa_init(&far_nb);

    float s_dxy[STACK_NB_CAP], s_inv_dxy[STACK_NB_CAP], s_base[STACK_NB_CAP], s_beta[STACK_NB_CAP];
    float *nb_dxy = s_dxy, *nb_inv_dxy = s_inv_dxy, *nb_base = s_base, *nb_beta = s_beta;
    int aux_cap = STACK_NB_CAP;

    ExpList el;
    el.s = el.s_buf;
    el.e = el.e_buf;
    el.cap = STACK_EXP_CAP;

    const __m256 zero    = _mm256_setzero_ps();
    const __m256 one     = _mm256_set1_ps(1.0f);
    const __m256 half    = _mm256_set1_ps(0.5f);
    const __m256 neg_one = _mm256_set1_ps(-1.0f);
    const __m256 sign_m  = _mm256_set1_ps(-0.0f);

    for (int slot = start; slot < end; ++slot) {
        double ri_d = g->sr[slot];
        if (ri_d <= 0.0 || n_slices <= 0) { out_areas[slot] = 0.0; continue; }
        int n_nb = gather_neighbors_soa_3tier_avx2(g, slot, &nb, &mid_nb, &far_nb);
        if (n_nb < 0) { out_areas[slot] = 0.0; continue; }
        if (n_nb == 0) { out_areas[slot] = 4.0 * FS_PI * g->sr2[slot]; continue; }

        int n_pad = (n_nb + 7) & ~7;
        nbsoa_ensure(&nb, n_pad);
        if (n_pad > aux_cap) {
            if (nb_dxy != s_dxy) { free(nb_dxy); free(nb_inv_dxy); free(nb_base); free(nb_beta); }
            aux_cap = n_pad + 64;
            nb_dxy     = (float *)malloc((size_t)aux_cap * sizeof(float));
            nb_inv_dxy = (float *)malloc((size_t)aux_cap * sizeof(float));
            nb_base    = (float *)malloc((size_t)aux_cap * sizeof(float));
            nb_beta    = (float *)malloc((size_t)aux_cap * sizeof(float));
        }

        const float ri = g->sr32[slot];
        const __m256 vri2 = _mm256_set1_ps(g->sr2_32[slot]);
        const float *nb_dz = nb.dz;
        for (int k = 0; k < n_pad; k += 8) {
            __m256 vx = _mm256_loadu_ps(nb.dx + k);
            __m256 vy = _mm256_loadu_ps(nb.dy + k);
            __m256 dxy2 = _mm256_fmadd_ps(vy, vy, _mm256_mul_ps(vx, vx));
            __m256 dxy  = _mm256_sqrt_ps(dxy2);
            __m256 pos_dxy = _mm256_cmp_ps(dxy, zero, _CMP_GT_OQ);
            __m256 inv_dxy = _mm256_blendv_ps(zero, _mm256_div_ps(one, _mm256_blendv_ps(one, dxy, pos_dxy)), pos_dxy);
            __m256 base = _mm256_mul_ps(half, _mm256_sub_ps(_mm256_add_ps(vri2, _mm256_loadu_ps(nb.d2 + k)), _mm256_loadu_ps(nb.rj2 + k)));
            _mm256_storeu_ps(nb_dxy     + k, dxy);
            _mm256_storeu_ps(nb_inv_dxy + k, inv_dxy);
            _mm256_storeu_ps(nb_base    + k, base);
            _mm256_storeu_ps(nb_beta    + k, atan2_turns_avx2(vy, vx));
        }
        /* Sentinel padding lanes so padded elements never hit or bury */
        for (int k = n_nb; k < n_pad; ++k) {
            nb.dz[k]      = 0.0f;
            nb_dxy[k]     = 0.0f;
            nb_inv_dxy[k] = 0.0f;
            nb_base[k]    = 1e30f;
        }

        double sum_arc = 0.0;
        for (int s = 0; s < n_slices; ++s) {
            float zs      = ri * z_unit32[s];
            float ris     = ri * r_unit32[s];
            float inv_ris = (ris > 0.0f) ? (1.0f / ris) : 0.0f;

            __m256 vzs     = _mm256_set1_ps(zs);
            __m256 vris    = _mm256_set1_ps(ris);
            __m256 vinvris = _mm256_set1_ps(inv_ris);

            el.s[0] = 0.0f;
            el.e[0] = 1.0f;
            el.n = 1;
            int buried = 0;

            for (int k = 0; k < n_pad; k += 8) {
                __m256 hnum = _mm256_fnmadd_ps(vzs, _mm256_loadu_ps(nb_dz + k), _mm256_loadu_ps(nb_base + k));
                __m256 hden = _mm256_mul_ps(vris, _mm256_loadu_ps(nb_dxy + k));

                int hit_mask = _mm256_movemask_ps(_mm256_cmp_ps(hnum, hden, _CMP_LT_OQ));
                if (!hit_mask) continue;

                __m256 neg_hden = _mm256_xor_ps(hden, sign_m);
                if (_mm256_movemask_ps(_mm256_cmp_ps(hnum, neg_hden, _CMP_LE_OQ))) {
                    buried = 1;
                    break;
                }

                __m256 cos_a = _mm256_mul_ps(hnum, _mm256_mul_ps(vinvris, _mm256_loadu_ps(nb_inv_dxy + k)));
                cos_a = _mm256_min_ps(one, _mm256_max_ps(neg_one, cos_a));
                __m256 valpha = acos_turns_avx2(cos_a);

                float alphas[8];
                _mm256_storeu_ps(alphas, valpha);
                while (hit_mask) {
                    int lane = __builtin_ctz((unsigned)hit_mask);
                    hit_mask &= (hit_mask - 1);
                    if (exp_subtract(&el, nb_beta[k + lane], alphas[lane]) == 0) {
                        buried = 1;
                        break;
                    }
                }
                if (buried) break;
            }
            if (!buried) {
                sum_arc += exp_exposed_rad(&el);
            }
        }
        out_areas[slot] = sum_arc * ri_d * (2.0 * ri_d / (double)n_slices);
    }

    exp_free(&el);
    if (nb_dxy != s_dxy) { free(nb_dxy); free(nb_inv_dxy); free(nb_base); free(nb_beta); }
    nbsoa_free(&nb);
    nbsoa_free(&mid_nb);
    nbsoa_free(&far_nb);
}

/* -------------------------------------------------------------------------
 * AVX-512F: 16-wide f32 gather + acos/atan2 (in turns) + SR & LR chunks
 * ------------------------------------------------------------------------- */

__attribute__((target("avx512f")))
static inline __m512 acos_turns_avx512(__m512 x) {
    const __m512 zero    = _mm512_setzero_ps();
    const __m512 half    = _mm512_set1_ps(0.5f);
    const __m512 one     = _mm512_set1_ps(1.0f);
    const __m512 two     = _mm512_set1_ps(2.0f);
    const __m512 pi      = _mm512_set1_ps(FS_PI_F);
    const __m512 half_pi = _mm512_set1_ps(FS_HALFPI_F);
    const __m512 inv2pi  = _mm512_set1_ps(FS_INV_TWOPI_F);

    __m512 a = _mm512_abs_ps(x);
    __mmask16 big = _mm512_cmp_ps_mask(a, half, _CMP_GT_OQ);

    __m512 t_small = _mm512_mul_ps(a, a);
    __m512 t_big   = _mm512_max_ps(zero, _mm512_mul_ps(half, _mm512_sub_ps(one, a)));
    __m512 t       = _mm512_mask_blend_ps(big, t_small, t_big);
    __m512 u       = _mm512_mask_blend_ps(big, a, _mm512_sqrt_ps(t_big));

    __m512 p = _mm512_set1_ps(ACOS_F4);
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(ACOS_F3));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(ACOS_F2));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(ACOS_F1));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(ACOS_F0));

    __m512 asi = _mm512_fmadd_ps(_mm512_mul_ps(u, t), p, u);
    __mmask16 neg = _mm512_cmp_ps_mask(x, zero, _CMP_LT_OQ);

    __m512 res_small = _mm512_mask_blend_ps(neg, _mm512_sub_ps(half_pi, asi), _mm512_add_ps(half_pi, asi));
    __m512 two_asi   = _mm512_mul_ps(two, asi);
    __m512 res_big   = _mm512_mask_blend_ps(neg, two_asi, _mm512_sub_ps(pi, two_asi));
    return _mm512_mul_ps(_mm512_mask_blend_ps(big, res_small, res_big), inv2pi);
}

__attribute__((target("avx512f")))
static inline __m512 atan2_turns_avx512(__m512 y, __m512 x) {
    const __m512 zero    = _mm512_setzero_ps();
    const __m512 half_pi = _mm512_set1_ps(FS_HALFPI_F);
    const __m512 pi      = _mm512_set1_ps(FS_PI_F);
    const __m512 twopi   = _mm512_set1_ps(FS_TWOPI_F);
    const __m512 inv2pi  = _mm512_set1_ps(FS_INV_TWOPI_F);
    const __m512 one     = _mm512_set1_ps(1.0f);
    const __m512 eps     = _mm512_set1_ps(1e-30f);

    __m512 ax = _mm512_abs_ps(x);
    __m512 ay = _mm512_abs_ps(y);
    __mmask16 swap = _mm512_cmp_ps_mask(ay, ax, _CMP_GT_OQ);

    __m512 num = _mm512_mask_blend_ps(swap, ay, ax);
    __m512 den = _mm512_max_ps(eps, _mm512_mask_blend_ps(swap, ax, ay));
    __m512 z = _mm512_div_ps(num, den);
    __m512 t = _mm512_mul_ps(z, z);

    __m512 p = _mm512_set1_ps(ATAN_F6);
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(ATAN_F5));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(ATAN_F4));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(ATAN_F3));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(ATAN_F2));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(ATAN_F1));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(ATAN_F0));

    __m512 r = _mm512_mul_ps(z, p);
    r = _mm512_mask_blend_ps(swap, r, _mm512_sub_ps(half_pi, r));

    __mmask16 x_neg = _mm512_cmp_ps_mask(x, zero, _CMP_LT_OQ);
    r = _mm512_mask_blend_ps(x_neg, r, _mm512_sub_ps(pi, r));
    __mmask16 y_neg = _mm512_cmp_ps_mask(y, zero, _CMP_LT_OQ);
    r = _mm512_mask_blend_ps(y_neg, r, _mm512_sub_ps(twopi, r));

    __m512 turns = _mm512_mul_ps(r, inv2pi);
    turns = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(turns, one, _CMP_GE_OQ), turns, zero);
    return turns;
}

__attribute__((target("avx512f")))
static int gather_neighbors_soa_avx512(
    const FreeSasaGrid *g, int slot, NbSoa *close_nb, NbSoa *far_nb
) {
    const float xi = g->sx32[slot], yi = g->sy32[slot], zi = g->sz32[slot], ri = g->sr32[slot];
    const __m512 vxi = _mm512_set1_ps(xi), vyi = _mm512_set1_ps(yi);
    const __m512 vzi = _mm512_set1_ps(zi), vri = _mm512_set1_ps(ri);
    const __m512 zero = _mm512_setzero_ps(), pad = _mm512_set1_ps(1e-4f), close_k = _mm512_set1_ps(0.38f);

    const int cx = (int)g->slot_cx[slot], cy = (int)g->slot_cy[slot], cz = (int)g->slot_cz[slot];
    const int x0 = (cx > 0) ? cx - 1 : 0, x1 = (cx + 1 < g->nx) ? cx + 1 : g->nx - 1;
    const int y0 = (cy > 0) ? cy - 1 : 0, y1 = (cy + 1 < g->ny) ? cy + 1 : g->ny - 1;
    const int z0 = (cz > 0) ? cz - 1 : 0, z1 = (cz + 1 < g->nz) ? cz + 1 : g->nz - 1;
    const int ny_nz = g->ny * g->nz, nz = g->nz;
    const float *sx = g->sx32, *sy = g->sy32, *sz = g->sz32, *sr = g->sr32, *sr2 = g->sr2_32;

    close_nb->len = 0;
    far_nb->len = 0;
    for (int gx = x0; gx <= x1; ++gx) {
        int bx = gx * ny_nz;
        for (int gy = y0; gy <= y1; ++gy) {
            int bxy = bx + gy * nz;
            for (int gz = z0; gz <= z1; ++gz) {
                int c = bxy + gz;
                int s = (int)g->cell_start[c], e = (int)g->cell_end[c];
                for (int j = s; j < e; j += 16) {
                    int rem = e - j;
                    __mmask16 valid = (rem >= 16) ? (__mmask16)0xFFFF : (__mmask16)((1u << rem) - 1u);

                    __m512 vrj = _mm512_loadu_ps(sr + j);
                    __m512 dx  = _mm512_sub_ps(_mm512_loadu_ps(sx + j), vxi);
                    __m512 dy  = _mm512_sub_ps(_mm512_loadu_ps(sy + j), vyi);
                    __m512 dz  = _mm512_sub_ps(_mm512_loadu_ps(sz + j), vzi);
                    __m512 d2  = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
                    __m512 rsum  = _mm512_add_ps(_mm512_add_ps(vri, vrj), pad);
                    __m512 rsum2 = _mm512_mul_ps(rsum, rsum);

                    unsigned hit = (unsigned)(valid & _mm512_cmp_ps_mask(vrj, zero, _CMP_GT_OQ)
                                              & _mm512_cmp_ps_mask(d2, rsum2, _CMP_LT_OQ));
                    if (!hit) continue;

                    __m512 rdiff = _mm512_sub_ps(vrj, vri);
                    __m512 rdiff_p = _mm512_add_ps(rdiff, pad);
                    unsigned maybe_bur = hit
                        & (unsigned)_mm512_cmp_ps_mask(rdiff, zero, _CMP_GT_OQ)
                        & (unsigned)_mm512_cmp_ps_mask(d2, _mm512_mul_ps(rdiff_p, rdiff_p), _CMP_LE_OQ);
                    while (maybe_bur) {
                        int lane = __builtin_ctz(maybe_bur);
                        maybe_bur &= (maybe_bur - 1);
                        int idx = j + lane;
                        if (idx == slot) continue;
                        double rj_d = g->sr[idx], ri_d = g->sr[slot];
                        if (rj_d > ri_d) {
                            double ddx = g->sx[idx] - g->sx[slot];
                            double ddy = g->sy[idx] - g->sy[slot];
                            double ddz = g->sz[idx] - g->sz[slot];
                            double rd = rj_d - ri_d;
                            if (ddx * ddx + ddy * ddy + ddz * ddz <= rd * rd) return -1;
                        }
                    }

                    unsigned close_m = (unsigned)_mm512_cmp_ps_mask(d2, _mm512_mul_ps(close_k, rsum2), _CMP_LT_OQ);
                    float buf_dx[16], buf_dy[16], buf_dz[16], buf_d2[16];
                    _mm512_storeu_ps(buf_dx, dx);
                    _mm512_storeu_ps(buf_dy, dy);
                    _mm512_storeu_ps(buf_dz, dz);
                    _mm512_storeu_ps(buf_d2, d2);
                    while (hit) {
                        int lane = __builtin_ctz(hit);
                        hit &= (hit - 1);
                        int idx = j + lane;
                        if (idx == slot) continue;
                        NbSoa *dst = (close_m & (1u << lane)) ? close_nb : far_nb;
                        nbsoa_push(dst, idx, buf_dx[lane], buf_dy[lane], buf_dz[lane], buf_d2[lane], sr2[idx]);
                    }
                }
            }
        }
    }
    nbsoa_append(close_nb, far_nb);
    return close_nb->len;
}

__attribute__((target("avx512f")))
static void sr_chunk_avx512(
    const FreeSasaGrid *g, int start, int end, int n_points,
    const double *px, const double *py, const double *pz,
    const float *px32, const float *py32, const float *pz32, double *out_areas
) {
    NbSoa nb, far_nb;
    nbsoa_init(&nb); nbsoa_init(&far_nb);
    float s_th[STACK_NB_CAP];
    float *th = s_th;
    int th_cap = STACK_NB_CAP;

    const __m512 eps_pos = _mm512_set1_ps(3e-4f);
    const __m512 eps_neg = _mm512_set1_ps(-3e-4f);

    for (int slot = start; slot < end; ++slot) {
        double ri_d = g->sr[slot];
        if (ri_d <= 0.0) { out_areas[slot] = 0.0; continue; }
        int n_nb = gather_neighbors_soa_avx512(g, slot, &nb, &far_nb);
        if (n_nb < 0) { out_areas[slot] = 0.0; continue; }
        if (n_nb == 0) { out_areas[slot] = 4.0 * FS_PI * g->sr2[slot]; continue; }

        int n_pad = (n_nb + 15) & ~15;
        if (n_pad > th_cap) {
            if (th != s_th) free(th);
            th_cap = n_pad + 32;
            th = (float *)malloc((size_t)th_cap * sizeof(float));
        }
        const __m512 vri2    = _mm512_set1_ps(g->sr2_32[slot]);
        const __m512 vinv2ri = _mm512_set1_ps(0.5f / g->sr32[slot]);
        for (int k = 0; k < n_nb; k += 16) {
            __m512 vd2  = _mm512_loadu_ps(nb.d2 + k);
            __m512 vrj2 = _mm512_loadu_ps(nb.rj2 + k);
            _mm512_storeu_ps(th + k, _mm512_mul_ps(_mm512_sub_ps(_mm512_add_ps(vri2, vd2), vrj2), vinv2ri));
        }

        const float *ux = nb.dx, *uy = nb.dy, *uz = nb.dz;
        int exposed = 0;
        for (int p = 0; p < n_points; p += 32) {
            int rem = n_points - p;
            __mmask16 alive0 = (rem >= 16) ? (__mmask16)0xFFFF : (__mmask16)((1u << rem) - 1u);
            __mmask16 alive1 = (rem >= 32) ? (__mmask16)0xFFFF : ((rem > 16) ? (__mmask16)((1u << (rem - 16)) - 1u) : 0);
            __mmask16 ambig0 = 0, ambig1 = 0;

            __m512 px0 = _mm512_loadu_ps(px32 + p), py0 = _mm512_loadu_ps(py32 + p), pz0 = _mm512_loadu_ps(pz32 + p);
            __m512 px1 = _mm512_setzero_ps(), py1 = px1, pz1 = px1;
            if (alive1) { px1 = _mm512_loadu_ps(px32 + p + 16); py1 = _mm512_loadu_ps(py32 + p + 16); pz1 = _mm512_loadu_ps(pz32 + p + 16); }

            for (int k = 0; k < n_nb; ++k) {
                __m512 vux = _mm512_set1_ps(ux[k]), vuy = _mm512_set1_ps(uy[k]);
                __m512 vuz = _mm512_set1_ps(uz[k]), vth = _mm512_set1_ps(th[k]);
                __m512 vth_hi = _mm512_add_ps(vth, eps_pos);
                __m512 vth_lo = _mm512_add_ps(vth, eps_neg);
                if (alive0) {
                    __m512 d = _mm512_fmadd_ps(vuz, pz0, _mm512_fmadd_ps(vuy, py0, _mm512_mul_ps(vux, px0)));
                    __mmask16 def = _mm512_cmp_ps_mask(d, vth_hi, _CMP_GT_OQ);
                    alive0 = (__mmask16)(alive0 & ~def); ambig0 = (__mmask16)(ambig0 & ~def);
                    ambig0 = (__mmask16)(ambig0 | (_mm512_cmp_ps_mask(d, vth_lo, _CMP_GT_OQ) & alive0));
                }
                if (alive1) {
                    __m512 d = _mm512_fmadd_ps(vuz, pz1, _mm512_fmadd_ps(vuy, py1, _mm512_mul_ps(vux, px1)));
                    __mmask16 def = _mm512_cmp_ps_mask(d, vth_hi, _CMP_GT_OQ);
                    alive1 = (__mmask16)(alive1 & ~def); ambig1 = (__mmask16)(ambig1 & ~def);
                    ambig1 = (__mmask16)(ambig1 | (_mm512_cmp_ps_mask(d, vth_lo, _CMP_GT_OQ) & alive1));
                }
                if ((alive0 | alive1) == 0) break;
            }
            uint32_t sure = (uint32_t)(alive0 & ~ambig0) | ((uint32_t)(alive1 & ~ambig1) << 16);
            exposed += __builtin_popcount(sure);

            uint32_t check = (uint32_t)(alive0 & ambig0) | ((uint32_t)(alive1 & ambig1) << 16);
            if (check) {
                double xi_d = g->sx[slot], yi_d = g->sy[slot], zi_d = g->sz[slot];
                double ri2_d = g->sr2[slot], inv_2ri_d = 0.5 / ri_d;
                while (check) {
                    int bit = __builtin_ctz(check);
                    check &= (check - 1);
                    int idx_p = p + bit;
                    double x = px[idx_p], y = py[idx_p], z = pz[idx_p];
                    int buried = 0;
                    for (int k = 0; k < n_nb; ++k) {
                        int j = nb.idx[k];
                        double dx = g->sx[j] - xi_d, dy = g->sy[j] - yi_d, dz = g->sz[j] - zi_d;
                        double d2 = dx * dx + dy * dy + dz * dz;
                        double rsum = ri_d + g->sr[j];
                        if (d2 >= rsum * rsum) continue;
                        if (dx * x + dy * y + dz * z > (ri2_d + d2 - g->sr2[j]) * inv_2ri_d) { buried = 1; break; }
                    }
                    exposed += (1 - buried);
                }
            }
        }
        out_areas[slot] = 4.0 * FS_PI * g->sr2[slot] * (double)exposed / (double)n_points;
    }
    if (th != s_th) free(th);
    nbsoa_free(&nb); nbsoa_free(&far_nb);
}

__attribute__((target("avx512f")))
static void lr_chunk_avx512(
    const FreeSasaGrid *g, int start, int end, int n_slices,
    const float *z_unit32, const float *r_unit32, double *out_areas
) {
    NbSoa nb, far_nb;
    nbsoa_init(&nb); nbsoa_init(&far_nb);
    float s_dxy[STACK_NB_CAP], s_inv_dxy[STACK_NB_CAP], s_base[STACK_NB_CAP], s_beta[STACK_NB_CAP];
    float *nb_dxy = s_dxy, *nb_inv_dxy = s_inv_dxy, *nb_base = s_base, *nb_beta = s_beta;
    int aux_cap = STACK_NB_CAP;

    ExpList el;
    el.s = el.s_buf;
    el.e = el.e_buf;
    el.cap = STACK_EXP_CAP;

    const __m512 zero = _mm512_setzero_ps(), one = _mm512_set1_ps(1.0f), half = _mm512_set1_ps(0.5f), neg_one = _mm512_set1_ps(-1.0f);

    for (int slot = start; slot < end; ++slot) {
        double ri_d = g->sr[slot];
        if (ri_d <= 0.0 || n_slices <= 0) { out_areas[slot] = 0.0; continue; }
        int n_nb = gather_neighbors_soa_avx512(g, slot, &nb, &far_nb);
        if (n_nb < 0) { out_areas[slot] = 0.0; continue; }
        if (n_nb == 0) { out_areas[slot] = 4.0 * FS_PI * g->sr2[slot]; continue; }

        int n_pad = (n_nb + 15) & ~15;
        nbsoa_ensure(&nb, n_pad);
        if (n_pad > aux_cap) {
            if (nb_dxy != s_dxy) { free(nb_dxy); free(nb_inv_dxy); free(nb_base); free(nb_beta); }
            aux_cap = n_pad + 64;
            nb_dxy     = (float *)malloc((size_t)aux_cap * sizeof(float));
            nb_inv_dxy = (float *)malloc((size_t)aux_cap * sizeof(float));
            nb_base    = (float *)malloc((size_t)aux_cap * sizeof(float));
            nb_beta    = (float *)malloc((size_t)aux_cap * sizeof(float));
        }

        const float ri = g->sr32[slot];
        const __m512 vri2 = _mm512_set1_ps(g->sr2_32[slot]);
        const float *nb_dz = nb.dz;
        for (int k = 0; k < n_pad; k += 16) {
            __m512 vx = _mm512_loadu_ps(nb.dx + k);
            __m512 vy = _mm512_loadu_ps(nb.dy + k);
            __m512 dxy2 = _mm512_fmadd_ps(vy, vy, _mm512_mul_ps(vx, vx));
            __m512 dxy  = _mm512_sqrt_ps(dxy2);
            __mmask16 pos_dxy = _mm512_cmp_ps_mask(dxy, zero, _CMP_GT_OQ);
            __m512 inv_dxy = _mm512_mask_blend_ps(pos_dxy, zero, _mm512_div_ps(one, _mm512_mask_blend_ps(pos_dxy, one, dxy)));
            __m512 base = _mm512_mul_ps(half, _mm512_sub_ps(_mm512_add_ps(vri2, _mm512_loadu_ps(nb.d2 + k)), _mm512_loadu_ps(nb.rj2 + k)));
            _mm512_storeu_ps(nb_dxy     + k, dxy);
            _mm512_storeu_ps(nb_inv_dxy + k, inv_dxy);
            _mm512_storeu_ps(nb_base    + k, base);
            _mm512_storeu_ps(nb_beta    + k, atan2_turns_avx512(vy, vx));
        }
        for (int k = n_nb; k < n_pad; ++k) {
            nb.dz[k]      = 0.0f;
            nb_dxy[k]     = 0.0f;
            nb_inv_dxy[k] = 0.0f;
            nb_base[k]    = 1e30f;
        }

        double sum_arc = 0.0;
        for (int s = 0; s < n_slices; ++s) {
            float zs = ri * z_unit32[s], ris = ri * r_unit32[s];
            float inv_ris = (ris > 0.0f) ? (1.0f / ris) : 0.0f;
            __m512 vzs = _mm512_set1_ps(zs), vris = _mm512_set1_ps(ris), vinvris = _mm512_set1_ps(inv_ris);
            el.s[0] = 0.0f;
            el.e[0] = 1.0f;
            el.n = 1;
            int buried = 0;

            for (int k = 0; k < n_pad; k += 16) {
                __m512 hnum = _mm512_fnmadd_ps(vzs, _mm512_loadu_ps(nb_dz + k), _mm512_loadu_ps(nb_base + k));
                __m512 hden = _mm512_mul_ps(vris, _mm512_loadu_ps(nb_dxy + k));

                unsigned hit_mask = (unsigned)_mm512_cmp_ps_mask(hnum, hden, _CMP_LT_OQ);
                if (!hit_mask) continue;

                __m512 neg_hden = _mm512_sub_ps(zero, hden);
                if (_mm512_cmp_ps_mask(hnum, neg_hden, _CMP_LE_OQ)) { buried = 1; break; }

                __m512 cos_a = _mm512_min_ps(one, _mm512_max_ps(neg_one, _mm512_mul_ps(hnum, _mm512_mul_ps(vinvris, _mm512_loadu_ps(nb_inv_dxy + k)))));
                __m512 valpha = acos_turns_avx512(cos_a);

                float alphas[16];
                _mm512_storeu_ps(alphas, valpha);
                while (hit_mask) {
                    int lane = __builtin_ctz(hit_mask);
                    hit_mask &= (hit_mask - 1);
                    if (exp_subtract(&el, nb_beta[k + lane], alphas[lane]) == 0) { buried = 1; break; }
                }
                if (buried) break;
            }
            if (!buried) sum_arc += exp_exposed_rad(&el);
        }
        out_areas[slot] = sum_arc * ri_d * (2.0 * ri_d / (double)n_slices);
    }

    exp_free(&el);
    if (nb_dxy != s_dxy) { free(nb_dxy); free(nb_inv_dxy); free(nb_base); free(nb_beta); }
    nbsoa_free(&nb); nbsoa_free(&far_nb);
}

#endif /* FREESASA_X86_64 */

/* -------------------------------------------------------------------------
 * Public dispatch entrypoints
 * ------------------------------------------------------------------------- */

void freesasa_sr_chunk(
    const FreeSasaGrid *grid,
    int start,
    int end,
    int n_points,
    const double *px,
    const double *py,
    const double *pz,
    const float *px32,
    const float *py32,
    const float *pz32,
    double *out_areas,
    int isa_override
) {
    int isa = (isa_override >= 0) ? isa_override : freesasa_simd_isa_level();
#if FREESASA_X86_64
    if (isa >= FREESASA_ISA_AVX512F) {
        sr_chunk_avx512(grid, start, end, n_points, px, py, pz, px32, py32, pz32, out_areas);
        return;
    }
    if (isa >= FREESASA_ISA_AVX2) {
        sr_chunk_avx2(grid, start, end, n_points, px, py, pz, px32, py32, pz32, out_areas);
        return;
    }
#else
    (void)isa; (void)px32; (void)py32; (void)pz32;
#endif
    sr_chunk_scalar(grid, start, end, n_points, px, py, pz, out_areas);
}

void freesasa_lr_chunk(
    const FreeSasaGrid *grid,
    int start,
    int end,
    int n_slices,
    const double *z_unit,
    const double *r_unit,
    const float *z_unit32,
    const float *r_unit32,
    double *out_areas,
    int isa_override
) {
    int isa = (isa_override >= 0) ? isa_override : freesasa_simd_isa_level();
#if FREESASA_X86_64
    if (isa >= FREESASA_ISA_AVX512F) {
        lr_chunk_avx512(grid, start, end, n_slices, z_unit32, r_unit32, out_areas);
        return;
    }
    if (isa >= FREESASA_ISA_AVX2) {
        lr_chunk_avx2(grid, start, end, n_slices, z_unit32, r_unit32, out_areas);
        return;
    }
#else
    (void)isa; (void)z_unit32; (void)r_unit32;
#endif
    lr_chunk_scalar(grid, start, end, n_slices, z_unit, r_unit, out_areas);
}
