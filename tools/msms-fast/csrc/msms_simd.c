/*
 * Compiled twice by build.rs:
 *   -DMSMS_ISA=2 -mavx2                                 -> msms_*_avx2
 *   -DMSMS_ISA=3 -mavx512f -mavx512bw -mavx512vl -mavx512dq -> msms_*_avx512
 *
 * Uses strict IEEE-754 double-precision SIMD vectorization (4-wide AVX2 /
 * 8-wide AVX-512) with -ffp-contract=off so every predicate and arithmetic
 * result is 100% bit-identical to the scalar and CUDA implementations.
 */

#include "msms_core.h"
#include <immintrin.h>
#include <math.h>

#if MSMS_ISA == 3
#define FN_NBR      msms_find_neighbors_avx512
#define FN_NBR_SOA  msms_find_neighbors_soa_avx512
#define FN_SDF      msms_eval_sdf_avx512
#define FN_SDF_SOA  msms_eval_sdf_soa_avx512
#define FN_PROJ_SOA msms_project_vertices_soa_avx512
#define FN_PAIRS    msms_eval_pairs_compact_avx512
#else
#define FN_NBR      msms_find_neighbors_avx2
#define FN_NBR_SOA  msms_find_neighbors_soa_avx2
#define FN_SDF      msms_eval_sdf_avx2
#define FN_SDF_SOA  msms_eval_sdf_soa_avx2
#define FN_PROJ_SOA msms_project_vertices_soa_avx2
#define FN_PAIRS    msms_eval_pairs_compact_avx2
#endif

void FN_NBR(
    const double  *ax, const double *ay, const double *az, const double *ar_exp,
    const uint8_t *buried,
    const int32_t *cell_off, const int32_t *cell_idx,
    double ox, double oy, double oz, double inv_cell,
    int32_t nx, int32_t ny, int32_t nz,
    int32_t atom_lo, int32_t atom_hi,
    int32_t *out_counts,
    int32_t *out_nbrs,
    const int32_t *write_off
) {
#if MSMS_ISA == 3
    const __m512d veps = _mm512_set1_pd(1e-9);
#else
    const __m256d veps = _mm256_set1_pd(1e-9);
#endif
    for (int32_t i = atom_lo; i < atom_hi; ++i) {
        if (buried[i]) {
            if (out_counts) out_counts[i - atom_lo] = 0;
            continue;
        }
        double xi = ax[i], yi = ay[i], zi = az[i], ri = ar_exp[i];
#if MSMS_ISA == 3
        __m512d vxi = _mm512_set1_pd(xi);
        __m512d vyi = _mm512_set1_pd(yi);
        __m512d vzi = _mm512_set1_pd(zi);
        __m512d vri = _mm512_set1_pd(ri);
#else
        __m256d vxi = _mm256_set1_pd(xi);
        __m256d vyi = _mm256_set1_pd(yi);
        __m256d vzi = _mm256_set1_pd(zi);
        __m256d vri = _mm256_set1_pd(ri);
#endif
        int32_t cx = (int32_t)floor((xi - ox) * inv_cell);
        int32_t cy = (int32_t)floor((yi - oy) * inv_cell);
        int32_t cz = (int32_t)floor((zi - oz) * inv_cell);
        int32_t x0 = (cx > 0) ? cx - 1 : 0;
        int32_t x1 = (cx + 1 < nx) ? cx + 1 : nx - 1;
        int32_t y0 = (cy > 0) ? cy - 1 : 0;
        int32_t y1 = (cy + 1 < ny) ? cy + 1 : ny - 1;
        int32_t z0 = (cz > 0) ? cz - 1 : 0;
        int32_t z1 = (cz + 1 < nz) ? cz + 1 : nz - 1;
        int32_t cnt = 0;
        int32_t wpos = out_nbrs ? write_off[i - atom_lo] : 0;

        for (int32_t iz = z0; iz <= z1; ++iz) {
            for (int32_t iy = y0; iy <= y1; ++iy) {
                int32_t row = (iz * ny + iy) * nx;
                for (int32_t ix = x0; ix <= x1; ++ix) {
                    int32_t cid = row + ix;
                    int32_t s = cell_off[cid];
                    int32_t e = cell_off[cid + 1];
                    int32_t t = s;
#if MSMS_ISA == 3
                    for (; t + 8 <= e; t += 8) {
                        int32_t j0 = cell_idx[t+0], j1 = cell_idx[t+1], j2 = cell_idx[t+2], j3 = cell_idx[t+3];
                        int32_t j4 = cell_idx[t+4], j5 = cell_idx[t+5], j6 = cell_idx[t+6], j7 = cell_idx[t+7];
                        __m512d vxj = _mm512_set_pd(ax[j7], ax[j6], ax[j5], ax[j4], ax[j3], ax[j2], ax[j1], ax[j0]);
                        __m512d vyj = _mm512_set_pd(ay[j7], ay[j6], ay[j5], ay[j4], ay[j3], ay[j2], ay[j1], ay[j0]);
                        __m512d vzj = _mm512_set_pd(az[j7], az[j6], az[j5], az[j4], az[j3], az[j2], az[j1], az[j0]);
                        __m512d vrj = _mm512_set_pd(ar_exp[j7], ar_exp[j6], ar_exp[j5], ar_exp[j4], ar_exp[j3], ar_exp[j2], ar_exp[j1], ar_exp[j0]);
                        __m512d dx = _mm512_sub_pd(vxj, vxi);
                        __m512d dy = _mm512_sub_pd(vyj, vyi);
                        __m512d dz = _mm512_sub_pd(vzj, vzi);
                        __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
                        __m512d rs = _mm512_sub_pd(_mm512_add_pd(vri, vrj), veps);
                        __m512d rs2 = _mm512_mul_pd(rs, rs);
                        unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, rs2, _CMP_LT_OQ);
                        while (mask) {
                            int lane = __builtin_ctz(mask);
                            mask &= mask - 1u;
                            int32_t j = cell_idx[t + lane];
                            if (j != i && !buried[j]) {
                                if (out_nbrs) out_nbrs[wpos + cnt] = j;
                                cnt++;
                            }
                        }
                    }
#else
                    for (; t + 4 <= e; t += 4) {
                        int32_t j0 = cell_idx[t+0], j1 = cell_idx[t+1], j2 = cell_idx[t+2], j3 = cell_idx[t+3];
                        __m256d vxj = _mm256_set_pd(ax[j3], ax[j2], ax[j1], ax[j0]);
                        __m256d vyj = _mm256_set_pd(ay[j3], ay[j2], ay[j1], ay[j0]);
                        __m256d vzj = _mm256_set_pd(az[j3], az[j2], az[j1], az[j0]);
                        __m256d vrj = _mm256_set_pd(ar_exp[j3], ar_exp[j2], ar_exp[j1], ar_exp[j0]);
                        __m256d dx = _mm256_sub_pd(vxj, vxi);
                        __m256d dy = _mm256_sub_pd(vyj, vyi);
                        __m256d dz = _mm256_sub_pd(vzj, vzi);
                        __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
                        __m256d rs = _mm256_sub_pd(_mm256_add_pd(vri, vrj), veps);
                        __m256d rs2 = _mm256_mul_pd(rs, rs);
                        unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, rs2, _CMP_LT_OQ));
                        while (mask) {
                            int lane = __builtin_ctz(mask);
                            mask &= mask - 1u;
                            int32_t j = cell_idx[t + lane];
                            if (j != i && !buried[j]) {
                                if (out_nbrs) out_nbrs[wpos + cnt] = j;
                                cnt++;
                            }
                        }
                    }
#endif
                    for (; t < e; ++t) {
                        int32_t j = cell_idx[t];
                        if (j == i || buried[j]) continue;
                        double dx = ax[j] - xi;
                        double dy = ay[j] - yi;
                        double dz = az[j] - zi;
                        double rsum = ri + ar_exp[j] - 1e-9;
                        if (dx * dx + dy * dy + dz * dz < rsum * rsum) {
                            if (out_nbrs) out_nbrs[wpos + cnt] = j;
                            cnt++;
                        }
                    }
                }
            }
        }
        if (out_counts) out_counts[i - atom_lo] = cnt;
    }
}

/* Vectorized probe-distance + contact-validity inner loops inside exact SDF evaluation. */
static inline double cell_min_dist2_1d(double q, double lo, double hi) {
    if (q < lo) { double d = lo - q; return d * d; }
    if (q > hi) { double d = q - hi; return d * d; }
    return 0.0;
}

static inline double eval_sdf_one_simd(const MsmsSdfContext *ctx, double qx, double qy, double qz) {
    double best_d2 = 1e30;
    double best_d = 1e15;
    int32_t found = 0;

    /* 1. Concave valid probes (vectorized 4-wide / 8-wide squared-distance check). */
    if (ctx->p_nx > 0) {
        int32_t cx = (int32_t)floor((qx - ctx->p_ox) * ctx->p_inv_cell);
        int32_t cy = (int32_t)floor((qy - ctx->p_oy) * ctx->p_inv_cell);
        int32_t cz = (int32_t)floor((qz - ctx->p_oz) * ctx->p_inv_cell);
        if (cx >= -1 && cx <= ctx->p_nx && cy >= -1 && cy <= ctx->p_ny && cz >= -1 && cz <= ctx->p_nz) {
            double p_cell = 1.0 / ctx->p_inv_cell;
            int32_t x0 = (cx > 0) ? cx - 1 : 0;
            int32_t x1 = (cx + 1 < ctx->p_nx) ? cx + 1 : ctx->p_nx - 1;
            int32_t y0 = (cy > 0) ? cy - 1 : 0;
            int32_t y1 = (cy + 1 < ctx->p_ny) ? cy + 1 : ctx->p_ny - 1;
            int32_t z0 = (cz > 0) ? cz - 1 : 0;
            int32_t z1 = (cz + 1 < ctx->p_nz) ? cz + 1 : ctx->p_nz - 1;
#if MSMS_ISA == 3
            __m512d vqx = _mm512_set1_pd(qx), vqy = _mm512_set1_pd(qy), vqz = _mm512_set1_pd(qz);
#else
            __m256d vqx = _mm256_set1_pd(qx), vqy = _mm256_set1_pd(qy), vqz = _mm256_set1_pd(qz);
#endif
            for (int32_t iz = z0; iz <= z1; ++iz) {
                double zlo = ctx->p_oz + (double)iz * p_cell;
                double dz_min2 = cell_min_dist2_1d(qz, zlo, zlo + p_cell);
                if (dz_min2 >= best_d2) continue;
                for (int32_t iy = y0; iy <= y1; ++iy) {
                    double ylo = ctx->p_oy + (double)iy * p_cell;
                    double dyz_min2 = dz_min2 + cell_min_dist2_1d(qy, ylo, ylo + p_cell);
                    if (dyz_min2 >= best_d2) continue;
                    int32_t row = (iz * ctx->p_ny + iy) * ctx->p_nx;
                    for (int32_t ix = x0; ix <= x1; ++ix) {
                        double xlo = ctx->p_ox + (double)ix * p_cell;
                        if (dyz_min2 + cell_min_dist2_1d(qx, xlo, xlo + p_cell) >= best_d2) continue;
                        int32_t cid = row + ix;
                        int32_t t = ctx->probe_cell_off[cid];
                        int32_t e = ctx->probe_cell_off[cid + 1];
#if MSMS_ISA == 3
                        for (; t + 8 <= e; t += 8) {
                            const MsmsProbeGeom *p0 = &ctx->probes[ctx->probe_cell_idx[t+0]];
                            const MsmsProbeGeom *p1 = &ctx->probes[ctx->probe_cell_idx[t+1]];
                            const MsmsProbeGeom *p2 = &ctx->probes[ctx->probe_cell_idx[t+2]];
                            const MsmsProbeGeom *p3 = &ctx->probes[ctx->probe_cell_idx[t+3]];
                            const MsmsProbeGeom *p4 = &ctx->probes[ctx->probe_cell_idx[t+4]];
                            const MsmsProbeGeom *p5 = &ctx->probes[ctx->probe_cell_idx[t+5]];
                            const MsmsProbeGeom *p6 = &ctx->probes[ctx->probe_cell_idx[t+6]];
                            const MsmsProbeGeom *p7 = &ctx->probes[ctx->probe_cell_idx[t+7]];
                            __m512d dx = _mm512_sub_pd(vqx, _mm512_set_pd(p7->px,p6->px,p5->px,p4->px,p3->px,p2->px,p1->px,p0->px));
                            __m512d dy = _mm512_sub_pd(vqy, _mm512_set_pd(p7->py,p6->py,p5->py,p4->py,p3->py,p2->py,p1->py,p0->py));
                            __m512d dz = _mm512_sub_pd(vqz, _mm512_set_pd(p7->pz,p6->pz,p5->pz,p4->pz,p3->pz,p2->pz,p1->pz,p0->pz));
                            __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
                            double m = _mm512_reduce_min_pd(d2);
                            if (m < best_d2) { best_d2 = m; best_d = sqrt(m); found = 1; }
                        }
#else
                        for (; t + 4 <= e; t += 4) {
                            const MsmsProbeGeom *p0 = &ctx->probes[ctx->probe_cell_idx[t+0]];
                            const MsmsProbeGeom *p1 = &ctx->probes[ctx->probe_cell_idx[t+1]];
                            const MsmsProbeGeom *p2 = &ctx->probes[ctx->probe_cell_idx[t+2]];
                            const MsmsProbeGeom *p3 = &ctx->probes[ctx->probe_cell_idx[t+3]];
                            __m256d dx = _mm256_sub_pd(vqx, _mm256_set_pd(p3->px,p2->px,p1->px,p0->px));
                            __m256d dy = _mm256_sub_pd(vqy, _mm256_set_pd(p3->py,p2->py,p1->py,p0->py));
                            __m256d dz = _mm256_sub_pd(vqz, _mm256_set_pd(p3->pz,p2->pz,p1->pz,p0->pz));
                            __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
                            double tmp[4];
                            _mm256_storeu_pd(tmp, d2);
                            for (int u = 0; u < 4; ++u) {
                                if (tmp[u] < best_d2) { best_d2 = tmp[u]; best_d = sqrt(tmp[u]); found = 1; }
                            }
                        }
#endif
                        for (; t < e; ++t) {
                            const MsmsProbeGeom *pr = &ctx->probes[ctx->probe_cell_idx[t]];
                            double dx = qx - pr->px, dy = qy - pr->py, dz = qz - pr->pz;
                            double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < best_d2) { best_d2 = d2; best_d = sqrt(d2); found = 1; }
                        }
                    }
                }
            }
        }
    }

    /* 2. Exposed toric arcs in local arc cell. */
    if (ctx->a_nx > 0) {
        int32_t cx = (int32_t)floor((qx - ctx->a_ox) * ctx->a_inv_cell);
        int32_t cy = (int32_t)floor((qy - ctx->a_oy) * ctx->a_inv_cell);
        int32_t cz = (int32_t)floor((qz - ctx->a_oz) * ctx->a_inv_cell);
        if (cx >= 0 && cx < ctx->a_nx && cy >= 0 && cy < ctx->a_ny && cz >= 0 && cz < ctx->a_nz) {
            int32_t cid = (cz * ctx->a_ny + cy) * ctx->a_nx + cx;
            int32_t s = ctx->arc_cell_off[cid];
            int32_t e = ctx->arc_cell_off[cid + 1];
            for (int32_t t = s; t < e; ++t) {
                const MsmsArcGeom *ag = &ctx->arcs[ctx->arc_cell_idx[t]];
                double dx = qx - ag->mx, dy = qy - ag->my, dz = qz - ag->mz;
                double ua = dx * ag->ax + dy * ag->ay + dz * ag->az;
                double ua2 = ua * ua;
                if (ua2 >= best_d2) continue;
                double u1 = dx * ag->e1x + dy * ag->e1y + dz * ag->e1z;
                double u2 = dx * ag->e2x + dy * ag->e2y + dz * ag->e2z;
                double up = sqrt(u1 * u1 + u2 * u2);
                double dr = up - ag->rho;
                double d2 = ua2 + dr * dr;
                if (d2 >= best_d2 || up <= 1e-12) continue;
                int inside = 0;
                if (ag->theta1 - ag->theta0 >= MSMS_TWO_PI - 1e-9) {
                    inside = 1;
                } else {
                    double th = msms_atan2_pos(u2, u1);
                    if ((th >= ag->theta0 && th <= ag->theta1) ||
                        (th + MSMS_TWO_PI <= ag->theta1)) {
                        inside = 1;
                    }
                }
                if (inside) { best_d2 = d2; best_d = sqrt(d2); found = 1; }
            }
        }
    }

    /* 3. Exposed contact patches (vectorized neighbor collision test). */
    if (ctx->e_nx > 0) {
        int32_t cx = (int32_t)floor((qx - ctx->e_ox) * ctx->e_inv_cell);
        int32_t cy = (int32_t)floor((qy - ctx->e_oy) * ctx->e_inv_cell);
        int32_t cz = (int32_t)floor((qz - ctx->e_oz) * ctx->e_inv_cell);
        if (cx >= -1 && cx <= ctx->e_nx && cy >= -1 && cy <= ctx->e_ny && cz >= -1 && cz <= ctx->e_nz) {
            int32_t x0 = (cx > 0) ? cx - 1 : 0;
            int32_t x1 = (cx + 1 < ctx->e_nx) ? cx + 1 : ctx->e_nx - 1;
            int32_t y0 = (cy > 0) ? cy - 1 : 0;
            int32_t y1 = (cy + 1 < ctx->e_ny) ? cy + 1 : ctx->e_ny - 1;
            int32_t z0 = (cz > 0) ? cz - 1 : 0;
            int32_t z1 = (cz + 1 < ctx->e_nz) ? cz + 1 : ctx->e_nz - 1;
#if MSMS_ISA == 3
            const __m512d veps = _mm512_set1_pd(1e-9);
#else
            const __m256d veps = _mm256_set1_pd(1e-9);
#endif
            for (int32_t iz = z0; iz <= z1; ++iz) {
                for (int32_t iy = y0; iy <= y1; ++iy) {
                    int32_t row = (iz * ctx->e_ny + iy) * ctx->e_nx;
                    for (int32_t ix = x0; ix <= x1; ++ix) {
                        int32_t cid = row + ix;
                        int32_t s = ctx->ea_cell_off[cid];
                        int32_t e = ctx->ea_cell_off[cid + 1];
                        for (int32_t t = s; t < e; ++t) {
                            int32_t i = ctx->ea_cell_idx[t];
                            double dx = qx - ctx->ax[i];
                            double dy = qy - ctx->ay[i];
                            double dz = qz - ctx->az[i];
                            double dist2 = dx * dx + dy * dy + dz * dz;
                            double ri_exp = ctx->ar_exp[i];
                            if (dist2 >= ri_exp * ri_exp || dist2 <= 1e-18) continue;
                            if (found) {
                                double r_min = ri_exp - best_d - 1e-12;
                                if (r_min > 0.0 && dist2 < r_min * r_min) continue;
                            }
                            double dist = sqrt(dist2);
                            double dc = ri_exp - dist;
                            double dc2 = dc * dc;
                            if (dc2 >= best_d2) continue;

                            double scale = ri_exp / dist;
                            double pcx = ctx->ax[i] + dx * scale;
                            double pcy = ctx->ay[i] + dy * scale;
                            double pcz = ctx->az[i] + dz * scale;
                            int valid = 1;
                            int32_t ni = ctx->nbr_off[i], ne = ctx->nbr_off[i + 1];
#if MSMS_ISA == 3
                            __m512d vpcx = _mm512_set1_pd(pcx), vpcy = _mm512_set1_pd(pcy), vpcz = _mm512_set1_pd(pcz);
                            for (; ni + 8 <= ne; ni += 8) {
                                int32_t m0=ctx->nbr_idx[ni+0], m1=ctx->nbr_idx[ni+1], m2=ctx->nbr_idx[ni+2], m3=ctx->nbr_idx[ni+3];
                                int32_t m4=ctx->nbr_idx[ni+4], m5=ctx->nbr_idx[ni+5], m6=ctx->nbr_idx[ni+6], m7=ctx->nbr_idx[ni+7];
                                __m512d mx = _mm512_sub_pd(vpcx, _mm512_set_pd(ctx->ax[m7],ctx->ax[m6],ctx->ax[m5],ctx->ax[m4],ctx->ax[m3],ctx->ax[m2],ctx->ax[m1],ctx->ax[m0]));
                                __m512d my = _mm512_sub_pd(vpcy, _mm512_set_pd(ctx->ay[m7],ctx->ay[m6],ctx->ay[m5],ctx->ay[m4],ctx->ay[m3],ctx->ay[m2],ctx->ay[m1],ctx->ay[m0]));
                                __m512d mz = _mm512_sub_pd(vpcz, _mm512_set_pd(ctx->az[m7],ctx->az[m6],ctx->az[m5],ctx->az[m4],ctx->az[m3],ctx->az[m2],ctx->az[m1],ctx->az[m0]));
                                __m512d rm = _mm512_set_pd(ctx->ar_exp[m7],ctx->ar_exp[m6],ctx->ar_exp[m5],ctx->ar_exp[m4],ctx->ar_exp[m3],ctx->ar_exp[m2],ctx->ar_exp[m1],ctx->ar_exp[m0]);
                                __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(mx,mx), _mm512_mul_pd(my,my)), _mm512_mul_pd(mz,mz));
                                __m512d thr = _mm512_sub_pd(_mm512_mul_pd(rm, rm), veps);
                                if (_mm512_cmp_pd_mask(d2, thr, _CMP_LT_OQ)) { valid = 0; break; }
                            }
#else
                            __m256d vpcx = _mm256_set1_pd(pcx), vpcy = _mm256_set1_pd(pcy), vpcz = _mm256_set1_pd(pcz);
                            for (; ni + 4 <= ne; ni += 4) {
                                int32_t m0=ctx->nbr_idx[ni+0], m1=ctx->nbr_idx[ni+1], m2=ctx->nbr_idx[ni+2], m3=ctx->nbr_idx[ni+3];
                                __m256d mx = _mm256_sub_pd(vpcx, _mm256_set_pd(ctx->ax[m3],ctx->ax[m2],ctx->ax[m1],ctx->ax[m0]));
                                __m256d my = _mm256_sub_pd(vpcy, _mm256_set_pd(ctx->ay[m3],ctx->ay[m2],ctx->ay[m1],ctx->ay[m0]));
                                __m256d mz = _mm256_sub_pd(vpcz, _mm256_set_pd(ctx->az[m3],ctx->az[m2],ctx->az[m1],ctx->az[m0]));
                                __m256d rm = _mm256_set_pd(ctx->ar_exp[m3],ctx->ar_exp[m2],ctx->ar_exp[m1],ctx->ar_exp[m0]);
                                __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(mx,mx), _mm256_mul_pd(my,my)), _mm256_mul_pd(mz,mz));
                                __m256d thr = _mm256_sub_pd(_mm256_mul_pd(rm, rm), veps);
                                if (_mm256_movemask_pd(_mm256_cmp_pd(d2, thr, _CMP_LT_OQ))) { valid = 0; break; }
                            }
#endif
                            if (valid) {
                                for (; ni < ne; ++ni) {
                                    int32_t m = ctx->nbr_idx[ni];
                                    double mx = pcx - ctx->ax[m], my = pcy - ctx->ay[m], mz = pcz - ctx->az[m];
                                    double rm = ctx->ar_exp[m];
                                    if (mx * mx + my * my + mz * mz < rm * rm - 1e-9) {
                                        valid = 0;
                                        break;
                                    }
                                }
                            }
                            if (valid) { best_d2 = dc2; best_d = dc; found = 1; }
                        }
                    }
                }
            }
        }
    }

    return found ? (ctx->rp - best_d) : -ctx->rp;
}

void FN_SDF(
    const MsmsSdfContext *ctx,
    const double *qx,
    const double *qy,
    const double *qz,
    int32_t       lo,
    int32_t       hi,
    double       *out_phi
) {
    for (int32_t k = lo; k < hi; ++k) {
        out_phi[k] = eval_sdf_one_simd(ctx, qx[k], qy[k], qz[k]);
    }
}

/* Exact IEEE-754 SIMD minimax atan_pos / atan2 / atan2_pos / acos matching msms_geom.h bit-for-bit. */
#if MSMS_ISA == 3
static inline __m512d msms_atan_pos_vec(__m512d x) {
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vtan = _mm512_set1_pd(MSMS_TAN_PI12);
    const __m512d vsqrt3 = _mm512_set1_pd(MSMS_SQRT3);
    __mmask8 recip = _mm512_cmp_pd_mask(x, v1, _CMP_GT_OQ);
    x = _mm512_mask_div_pd(x, recip, v1, x);
    __mmask8 shift = _mm512_cmp_pd_mask(x, vtan, _CMP_GT_OQ);
    __m512d x_sh = _mm512_div_pd(_mm512_sub_pd(_mm512_mul_pd(vsqrt3, x), v1), _mm512_add_pd(vsqrt3, x));
    x = _mm512_mask_mov_pd(x, shift, x_sh);
    __m512d x2 = _mm512_mul_pd(x, x);
    __m512d p = _mm512_set1_pd(1.0 / 21.0);
    p = _mm512_add_pd(_mm512_set1_pd(-1.0 / 19.0), _mm512_mul_pd(x2, p));
    p = _mm512_add_pd(_mm512_set1_pd( 1.0 / 17.0), _mm512_mul_pd(x2, p));
    p = _mm512_add_pd(_mm512_set1_pd(-1.0 / 15.0), _mm512_mul_pd(x2, p));
    p = _mm512_add_pd(_mm512_set1_pd( 1.0 / 13.0), _mm512_mul_pd(x2, p));
    p = _mm512_add_pd(_mm512_set1_pd(-1.0 / 11.0), _mm512_mul_pd(x2, p));
    p = _mm512_add_pd(_mm512_set1_pd( 1.0 /  9.0), _mm512_mul_pd(x2, p));
    p = _mm512_add_pd(_mm512_set1_pd(-1.0 /  7.0), _mm512_mul_pd(x2, p));
    p = _mm512_add_pd(_mm512_set1_pd( 1.0 /  5.0), _mm512_mul_pd(x2, p));
    p = _mm512_add_pd(_mm512_set1_pd(-1.0 /  3.0), _mm512_mul_pd(x2, p));
    p = _mm512_add_pd(v1,                          _mm512_mul_pd(x2, p));
    __m512d r = _mm512_mul_pd(x, p);
    r = _mm512_mask_add_pd(r, shift, r, _mm512_set1_pd(MSMS_PI_6));
    r = _mm512_mask_sub_pd(r, recip, _mm512_set1_pd(MSMS_HALF_PI), r);
    return r;
}

static inline __m512d msms_atan2_vec(__m512d y, __m512d x) {
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d vneg0 = _mm512_set1_pd(-0.0);
    const __m512d vpi = _mm512_set1_pd(MSMS_PI);
    const __m512d vnpi = _mm512_set1_pd(-MSMS_PI);
    const __m512d vhpi = _mm512_set1_pd(MSMS_HALF_PI);
    const __m512d vnhpi = _mm512_set1_pd(-MSMS_HALF_PI);
    __m512d ay = _mm512_andnot_pd(vneg0, y);
    __m512d ax = _mm512_andnot_pd(vneg0, x);
    __mmask8 x_gt0 = _mm512_cmp_pd_mask(x, vzero, _CMP_GT_OQ);
    __mmask8 x_lt0 = _mm512_cmp_pd_mask(x, vzero, _CMP_LT_OQ);
    __mmask8 y_ge0 = _mm512_cmp_pd_mask(y, vzero, _CMP_GE_OQ);
    __mmask8 y_gt0 = _mm512_cmp_pd_mask(y, vzero, _CMP_GT_OQ);
    __mmask8 y_lt0 = _mm512_cmp_pd_mask(y, vzero, _CMP_LT_OQ);
    __m512d safe_ax = _mm512_mask_mov_pd(_mm512_set1_pd(1.0), x_gt0 | x_lt0, ax);
    __m512d r = msms_atan_pos_vec(_mm512_div_pd(ay, safe_ax));
    __m512d res = vzero;
    res = _mm512_mask_mov_pd(res, y_gt0, vhpi);
    res = _mm512_mask_mov_pd(res, y_lt0, vnhpi);
    __m512d pos_x = _mm512_mask_sub_pd(r, ~y_ge0, vzero, r);
    __m512d neg_x = _mm512_mask_sub_pd(_mm512_add_pd(vnpi, r), y_ge0, vpi, r);
    res = _mm512_mask_mov_pd(res, x_gt0, pos_x);
    res = _mm512_mask_mov_pd(res, x_lt0, neg_x);
    return res;
}

static inline __m512d msms_atan2_pos_vec(__m512d y, __m512d x) {
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d v2pi = _mm512_set1_pd(MSMS_TWO_PI);
    __m512d a = msms_atan2_vec(y, x);
    __mmask8 m_lt = _mm512_cmp_pd_mask(a, vzero, _CMP_LT_OQ);
    a = _mm512_mask_add_pd(a, m_lt, a, v2pi);
    __mmask8 m_ge = _mm512_cmp_pd_mask(a, v2pi, _CMP_GE_OQ);
    a = _mm512_mask_sub_pd(a, m_ge, a, v2pi);
    return a;
}

static inline __m512d msms_acos_vec(__m512d x) {
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vn1 = _mm512_set1_pd(-1.0);
    const __m512d vzero = _mm512_setzero_pd();
    __mmask8 ge1 = _mm512_cmp_pd_mask(x, v1, _CMP_GE_OQ);
    __mmask8 le1 = _mm512_cmp_pd_mask(x, vn1, _CMP_LE_OQ);
    __m512d omx2 = _mm512_max_pd(vzero, _mm512_sub_pd(v1, _mm512_mul_pd(x, x)));
    __m512d res = msms_atan2_vec(_mm512_sqrt_pd(omx2), x);
    res = _mm512_mask_mov_pd(res, ge1, vzero);
    res = _mm512_mask_mov_pd(res, le1, _mm512_set1_pd(MSMS_PI));
    return res;
}
#else
static inline __m256d msms_atan_pos_vec(__m256d x) {
    const __m256d v1 = _mm256_set1_pd(1.0);
    const __m256d vtan = _mm256_set1_pd(MSMS_TAN_PI12);
    const __m256d vsqrt3 = _mm256_set1_pd(MSMS_SQRT3);
    __m256d recip = _mm256_cmp_pd(x, v1, _CMP_GT_OQ);
    x = _mm256_blendv_pd(x, _mm256_div_pd(v1, x), recip);
    __m256d shift = _mm256_cmp_pd(x, vtan, _CMP_GT_OQ);
    __m256d x_sh = _mm256_div_pd(_mm256_sub_pd(_mm256_mul_pd(vsqrt3, x), v1), _mm256_add_pd(vsqrt3, x));
    x = _mm256_blendv_pd(x, x_sh, shift);
    __m256d x2 = _mm256_mul_pd(x, x);
    __m256d p = _mm256_set1_pd(1.0 / 21.0);
    p = _mm256_add_pd(_mm256_set1_pd(-1.0 / 19.0), _mm256_mul_pd(x2, p));
    p = _mm256_add_pd(_mm256_set1_pd( 1.0 / 17.0), _mm256_mul_pd(x2, p));
    p = _mm256_add_pd(_mm256_set1_pd(-1.0 / 15.0), _mm256_mul_pd(x2, p));
    p = _mm256_add_pd(_mm256_set1_pd( 1.0 / 13.0), _mm256_mul_pd(x2, p));
    p = _mm256_add_pd(_mm256_set1_pd(-1.0 / 11.0), _mm256_mul_pd(x2, p));
    p = _mm256_add_pd(_mm256_set1_pd( 1.0 /  9.0), _mm256_mul_pd(x2, p));
    p = _mm256_add_pd(_mm256_set1_pd(-1.0 /  7.0), _mm256_mul_pd(x2, p));
    p = _mm256_add_pd(_mm256_set1_pd( 1.0 /  5.0), _mm256_mul_pd(x2, p));
    p = _mm256_add_pd(_mm256_set1_pd(-1.0 /  3.0), _mm256_mul_pd(x2, p));
    p = _mm256_add_pd(v1,                          _mm256_mul_pd(x2, p));
    __m256d r = _mm256_mul_pd(x, p);
    r = _mm256_blendv_pd(r, _mm256_add_pd(r, _mm256_set1_pd(MSMS_PI_6)), shift);
    r = _mm256_blendv_pd(r, _mm256_sub_pd(_mm256_set1_pd(MSMS_HALF_PI), r), recip);
    return r;
}

static inline __m256d msms_atan2_vec(__m256d y, __m256d x) {
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vneg0 = _mm256_set1_pd(-0.0);
    const __m256d vpi = _mm256_set1_pd(MSMS_PI);
    const __m256d vnpi = _mm256_set1_pd(-MSMS_PI);
    const __m256d vhpi = _mm256_set1_pd(MSMS_HALF_PI);
    const __m256d vnhpi = _mm256_set1_pd(-MSMS_HALF_PI);
    __m256d ay = _mm256_andnot_pd(vneg0, y);
    __m256d ax = _mm256_andnot_pd(vneg0, x);
    __m256d x_gt0 = _mm256_cmp_pd(x, vzero, _CMP_GT_OQ);
    __m256d x_lt0 = _mm256_cmp_pd(x, vzero, _CMP_LT_OQ);
    __m256d y_ge0 = _mm256_cmp_pd(y, vzero, _CMP_GE_OQ);
    __m256d y_gt0 = _mm256_cmp_pd(y, vzero, _CMP_GT_OQ);
    __m256d y_lt0 = _mm256_cmp_pd(y, vzero, _CMP_LT_OQ);
    __m256d safe_ax = _mm256_blendv_pd(_mm256_set1_pd(1.0), ax, _mm256_or_pd(x_gt0, x_lt0));
    __m256d r = msms_atan_pos_vec(_mm256_div_pd(ay, safe_ax));
    __m256d res = _mm256_blendv_pd(vzero, vhpi, y_gt0);
    res = _mm256_blendv_pd(res, vnhpi, y_lt0);
    __m256d pos_x = _mm256_blendv_pd(_mm256_sub_pd(vzero, r), r, y_ge0);
    __m256d neg_x = _mm256_blendv_pd(_mm256_add_pd(vnpi, r), _mm256_sub_pd(vpi, r), y_ge0);
    res = _mm256_blendv_pd(res, pos_x, x_gt0);
    res = _mm256_blendv_pd(res, neg_x, x_lt0);
    return res;
}

static inline __m256d msms_atan2_pos_vec(__m256d y, __m256d x) {
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d v2pi = _mm256_set1_pd(MSMS_TWO_PI);
    __m256d a = msms_atan2_vec(y, x);
    a = _mm256_blendv_pd(a, _mm256_add_pd(a, v2pi), _mm256_cmp_pd(a, vzero, _CMP_LT_OQ));
    a = _mm256_blendv_pd(a, _mm256_sub_pd(a, v2pi), _mm256_cmp_pd(a, v2pi, _CMP_GE_OQ));
    return a;
}

static inline __m256d msms_acos_vec(__m256d x) {
    const __m256d v1 = _mm256_set1_pd(1.0);
    const __m256d vn1 = _mm256_set1_pd(-1.0);
    const __m256d vzero = _mm256_setzero_pd();
    __m256d ge1 = _mm256_cmp_pd(x, v1, _CMP_GE_OQ);
    __m256d le1 = _mm256_cmp_pd(x, vn1, _CMP_LE_OQ);
    __m256d omx2 = _mm256_max_pd(vzero, _mm256_sub_pd(v1, _mm256_mul_pd(x, x)));
    __m256d res = msms_atan2_vec(_mm256_sqrt_pd(omx2), x);
    res = _mm256_blendv_pd(res, vzero, ge1);
    res = _mm256_blendv_pd(res, _mm256_set1_pd(MSMS_PI), le1);
    return res;
}
#endif

/* 4x4 AVX2 double-precision transpose: loads 4 packed [x,y,z,w] records (1 cache line each)
 * into 4 contiguous SoA registers (ox, oy, oz, ow), cutting L1/L2/L3 cache misses by 4x! */
static inline void msms_load_t4_pd(
    const double *a0, const double *a1, const double *a2, const double *a3,
    __m256d *ox, __m256d *oy, __m256d *oz, __m256d *ow
) {
    __m256d r0 = _mm256_loadu_pd(a0);
    __m256d r1 = _mm256_loadu_pd(a1);
    __m256d r2 = _mm256_loadu_pd(a2);
    __m256d r3 = _mm256_loadu_pd(a3);
    __m256d t0 = _mm256_unpacklo_pd(r0, r1);
    __m256d t1 = _mm256_unpackhi_pd(r0, r1);
    __m256d t2 = _mm256_unpacklo_pd(r2, r3);
    __m256d t3 = _mm256_unpackhi_pd(r2, r3);
    *ox = _mm256_permute2f128_pd(t0, t2, 0x20);
    *oy = _mm256_permute2f128_pd(t1, t3, 0x20);
    *oz = _mm256_permute2f128_pd(t0, t2, 0x31);
    *ow = _mm256_permute2f128_pd(t1, t3, 0x31);
}

#if MSMS_ISA == 3
static inline void msms_load_t8_pd(
    const double *base,
    int32_t k0, int32_t k1, int32_t k2, int32_t k3,
    int32_t k4, int32_t k5, int32_t k6, int32_t k7,
    __m512d *ox, __m512d *oy, __m512d *oz, __m512d *ow
) {
    __m256d x0, y0, z0, w0, x1, y1, z1, w1;
    msms_load_t4_pd(base + ((size_t)k0 << 2), base + ((size_t)k1 << 2),
                    base + ((size_t)k2 << 2), base + ((size_t)k3 << 2),
                    &x0, &y0, &z0, &w0);
    msms_load_t4_pd(base + ((size_t)k4 << 2), base + ((size_t)k5 << 2),
                    base + ((size_t)k6 << 2), base + ((size_t)k7 << 2),
                    &x1, &y1, &z1, &w1);
    *ox = _mm512_insertf64x4(_mm512_castpd256_pd512(x0), x1, 1);
    *oy = _mm512_insertf64x4(_mm512_castpd256_pd512(y0), y1, 1);
    *oz = _mm512_insertf64x4(_mm512_castpd256_pd512(z0), z1, 1);
    *ow = _mm512_insertf64x4(_mm512_castpd256_pd512(w0), w1, 1);
}
#endif

static inline void msms_load_t8_ps(
    const float *base,
    int32_t a0, int32_t a1, int32_t a2, int32_t a3,
    int32_t a4, int32_t a5, int32_t a6, int32_t a7,
    __m256 *ox, __m256 *oy, __m256 *oz, __m256 *ow
) {
    __m128 l0 = _mm_loadu_ps(base + ((size_t)a0 << 2));
    __m128 l1 = _mm_loadu_ps(base + ((size_t)a1 << 2));
    __m128 l2 = _mm_loadu_ps(base + ((size_t)a2 << 2));
    __m128 l3 = _mm_loadu_ps(base + ((size_t)a3 << 2));
    _MM_TRANSPOSE4_PS(l0, l1, l2, l3);
    __m128 h0 = _mm_loadu_ps(base + ((size_t)a4 << 2));
    __m128 h1 = _mm_loadu_ps(base + ((size_t)a5 << 2));
    __m128 h2 = _mm_loadu_ps(base + ((size_t)a6 << 2));
    __m128 h3 = _mm_loadu_ps(base + ((size_t)a7 << 2));
    _MM_TRANSPOSE4_PS(h0, h1, h2, h3);
    *ox = _mm256_insertf128_ps(_mm256_castps128_ps256(l0), h0, 1);
    *oy = _mm256_insertf128_ps(_mm256_castps128_ps256(l1), h1, 1);
    *oz = _mm256_insertf128_ps(_mm256_castps128_ps256(l2), h2, 1);
    *ow = _mm256_insertf128_ps(_mm256_castps128_ps256(l3), h3, 1);
}

/* SIMD-accelerated pair-arc prefilter: 4-wide AVX2 / 8-wide AVX-512 sqrt-free
 * and division-free full-coverage early exit + blocker compaction, followed by
 * vectorized exact IEEE-754 acos/atan2 interval decomposition. */
static inline int eval_pair_arcs_simd(
    int32_t i,
    int32_t j,
    const double  *x,
    const double  *y,
    const double  *z,
    const double  *r_exp,
    const double  *atom_xyzr,
    const int32_t *nbr_off,
    const int32_t *nbr_idx,
    MsmsExposedArc *out_arcs
) {
    MsmsCircle c;
    if (!msms_make_circle(x[i], y[i], z[i], r_exp[i], x[j], y[j], z[j], r_exp[j], &c)) {
        return 0;
    }

    int32_t i0 = nbr_off[i], i1 = nbr_off[i + 1];
    int32_t j0 = nbr_off[j], j1 = nbr_off[j + 1];
    int32_t s0, s1;
    if ((i1 - i0) <= (j1 - j0)) { s0 = i0; s1 = i1; }
    else                        { s0 = j0; s1 = j1; }

    double rho = c.rho;
    double rho2 = rho * rho;
    double two_rho = 2.0 * rho;
    double two_rho_miss = two_rho * (1.0 - 1e-12);
    double two_rho_miss2 = two_rho_miss * two_rho_miss;
    double two_rho_safe = two_rho * (1.0 + 1e-10);
    double two_rho_safe2 = two_rho_safe * two_rho_safe;

    double  blo[256], bhi[256];
    int32_t klo[256], khi[256];
    int     nb = 0;
    const double inv_sec = 64.0 / MSMS_TWO_PI;
    uint64_t cov_mask = 0ULL;
    int32_t idx = s0;

    /* Pass 1 (SIMD): check for any single sphere covering the full circle BEFORE
     * calling acos/atan2, and compact the few surviving active blockers. */
    int32_t hit_k[256];
    double  hit_u1[256], hit_u2[256], hit_w2[256], hit_rk[256];
    int     n_hit = 0;
    int     overflow = 0;

#if MSMS_ISA == 3
    const __m512d vmx = _mm512_set1_pd(c.mx), vmy = _mm512_set1_pd(c.my), vmz = _mm512_set1_pd(c.mz);
    const __m512d ve1x = _mm512_set1_pd(c.e1x), ve1y = _mm512_set1_pd(c.e1y), ve1z = _mm512_set1_pd(c.e1z);
    const __m512d ve2x = _mm512_set1_pd(c.e2x), ve2y = _mm512_set1_pd(c.e2y), ve2z = _mm512_set1_pd(c.e2z);
    const __m512d vrho = _mm512_set1_pd(rho), vrho2 = _mm512_set1_pd(rho2);
    const __m512d vmiss2 = _mm512_set1_pd(two_rho_miss2), vsafe2 = _mm512_set1_pd(two_rho_safe2);
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d vtiny = _mm512_set1_pd(1e-22);

    for (; idx + 8 <= s1; idx += 8) {
        int32_t k0 = nbr_idx[idx+0], k1 = nbr_idx[idx+1], k2 = nbr_idx[idx+2], k3 = nbr_idx[idx+3];
        int32_t k4 = nbr_idx[idx+4], k5 = nbr_idx[idx+5], k6 = nbr_idx[idx+6], k7 = nbr_idx[idx+7];
        __m512d vx, vy, vz, rk;
        msms_load_t8_pd(atom_xyzr, k0, k1, k2, k3, k4, k5, k6, k7, &vx, &vy, &vz, &rk);
        __m512d dx = _mm512_sub_pd(vx, vmx);
        __m512d dy = _mm512_sub_pd(vy, vmy);
        __m512d dz = _mm512_sub_pd(vz, vmz);
        __m512d w2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
        __m512d maxd = _mm512_add_pd(rk, vrho);
        __mmask8 near_m = _mm512_cmp_pd_mask(w2, _mm512_mul_pd(maxd, maxd), _CMP_LT_OQ);
        if (!near_m) continue;

        __m512d rk2 = _mm512_mul_pd(rk, rk);
        __m512d u1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, ve1x), _mm512_mul_pd(dy, ve1y)), _mm512_mul_pd(dz, ve1z));
        __m512d u2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, ve2x), _mm512_mul_pd(dy, ve2y)), _mm512_mul_pd(dz, ve2z));
        __m512d up2 = _mm512_add_pd(_mm512_mul_pd(u1, u1), _mm512_mul_pd(u2, u2));
        __m512d rhs = _mm512_sub_pd(_mm512_add_pd(w2, vrho2), rk2);
        __m512d rhs2 = _mm512_mul_pd(rhs, rhs);

        __mmask8 neg_m = _mm512_cmp_pd_mask(rhs, vzero, _CMP_LT_OQ);
        __mmask8 pos_m = _mm512_cmp_pd_mask(rhs, vzero, _CMP_GT_OQ);
        __mmask8 tiny_m = _mm512_cmp_pd_mask(up2, vtiny, _CMP_LE_OQ);
        __mmask8 cov_m = near_m & neg_m & (tiny_m | _mm512_cmp_pd_mask(rhs2, _mm512_mul_pd(vmiss2, up2), _CMP_GE_OQ));
        if (cov_m) {
            unsigned cm = (unsigned)cov_m;
            while (cm) {
                int lane = __builtin_ctz(cm);
                cm &= cm - 1u;
                int32_t k = nbr_idx[idx + lane];
                if (k != i && k != j) return 0;
            }
        }
        __mmask8 miss_m = (pos_m & _mm512_cmp_pd_mask(rhs2, _mm512_mul_pd(vsafe2, up2), _CMP_GE_OQ)) | (tiny_m & ~neg_m);
        unsigned act = (unsigned)(near_m & ~miss_m);
        if (act) {
            double su1[8], su2[8], sw2[8], srk[8];
            _mm512_storeu_pd(su1, u1);
            _mm512_storeu_pd(su2, u2);
            _mm512_storeu_pd(sw2, w2);
            _mm512_storeu_pd(srk, rk);
            while (act) {
                int lane = __builtin_ctz(act);
                act &= act - 1u;
                int32_t k = nbr_idx[idx + lane];
                if (k == i || k == j) continue;
                if (n_hit < 256) {
                    hit_k[n_hit] = k;
                    hit_u1[n_hit] = su1[lane];
                    hit_u2[n_hit] = su2[lane];
                    hit_w2[n_hit] = sw2[lane];
                    hit_rk[n_hit] = srk[lane];
                    n_hit++;
                } else {
                    overflow = 1;
                }
            }
        }
    }
#else
    const __m256d vmx = _mm256_set1_pd(c.mx), vmy = _mm256_set1_pd(c.my), vmz = _mm256_set1_pd(c.mz);
    const __m256d ve1x = _mm256_set1_pd(c.e1x), ve1y = _mm256_set1_pd(c.e1y), ve1z = _mm256_set1_pd(c.e1z);
    const __m256d ve2x = _mm256_set1_pd(c.e2x), ve2y = _mm256_set1_pd(c.e2y), ve2z = _mm256_set1_pd(c.e2z);
    const __m256d vrho = _mm256_set1_pd(rho), vrho2 = _mm256_set1_pd(rho2);
    const __m256d vmiss2 = _mm256_set1_pd(two_rho_miss2), vsafe2 = _mm256_set1_pd(two_rho_safe2);
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vtiny = _mm256_set1_pd(1e-22);

    for (; idx + 4 <= s1; idx += 4) {
        int32_t k0 = nbr_idx[idx+0], k1 = nbr_idx[idx+1], k2 = nbr_idx[idx+2], k3 = nbr_idx[idx+3];
        __m256d vx, vy, vz, rk;
        msms_load_t4_pd(atom_xyzr + ((size_t)k0 << 2), atom_xyzr + ((size_t)k1 << 2),
                        atom_xyzr + ((size_t)k2 << 2), atom_xyzr + ((size_t)k3 << 2),
                        &vx, &vy, &vz, &rk);
        __m256d dx = _mm256_sub_pd(vx, vmx);
        __m256d dy = _mm256_sub_pd(vy, vmy);
        __m256d dz = _mm256_sub_pd(vz, vmz);
        __m256d w2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
        __m256d maxd = _mm256_add_pd(rk, vrho);
        unsigned near_m = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(w2, _mm256_mul_pd(maxd, maxd), _CMP_LT_OQ));
        if (!near_m) continue;

        __m256d rk2 = _mm256_mul_pd(rk, rk);
        __m256d u1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, ve1x), _mm256_mul_pd(dy, ve1y)), _mm256_mul_pd(dz, ve1z));
        __m256d u2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, ve2x), _mm256_mul_pd(dy, ve2y)), _mm256_mul_pd(dz, ve2z));
        __m256d up2 = _mm256_add_pd(_mm256_mul_pd(u1, u1), _mm256_mul_pd(u2, u2));
        __m256d rhs = _mm256_sub_pd(_mm256_add_pd(w2, vrho2), rk2);
        __m256d rhs2 = _mm256_mul_pd(rhs, rhs);

        unsigned neg_m = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(rhs, vzero, _CMP_LT_OQ));
        unsigned pos_m = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(rhs, vzero, _CMP_GT_OQ));
        unsigned tiny_m = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(up2, vtiny, _CMP_LE_OQ));
        unsigned ge_miss = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(rhs2, _mm256_mul_pd(vmiss2, up2), _CMP_GE_OQ));
        unsigned ge_safe = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(rhs2, _mm256_mul_pd(vsafe2, up2), _CMP_GE_OQ));
        unsigned cov_m = near_m & neg_m & (tiny_m | ge_miss);
        if (cov_m) {
            while (cov_m) {
                int lane = __builtin_ctz(cov_m);
                cov_m &= cov_m - 1u;
                int32_t k = nbr_idx[idx + lane];
                if (k != i && k != j) return 0;
            }
        }
        unsigned miss_m = (pos_m & ge_safe) | (tiny_m & ~neg_m);
        unsigned act = near_m & ~miss_m;
        if (act) {
            double su1[4], su2[4], sw2[4], srk[4];
            _mm256_storeu_pd(su1, u1);
            _mm256_storeu_pd(su2, u2);
            _mm256_storeu_pd(sw2, w2);
            _mm256_storeu_pd(srk, rk);
            while (act) {
                int lane = __builtin_ctz(act);
                act &= act - 1u;
                int32_t k = nbr_idx[idx + lane];
                if (k == i || k == j) continue;
                if (n_hit < 256) {
                    hit_k[n_hit] = k;
                    hit_u1[n_hit] = su1[lane];
                    hit_u2[n_hit] = su2[lane];
                    hit_w2[n_hit] = sw2[lane];
                    hit_rk[n_hit] = srk[lane];
                    n_hit++;
                } else {
                    overflow = 1;
                }
            }
        }
    }
#endif

    for (; idx < s1; ++idx) {
        int32_t k = nbr_idx[idx];
        if (k == i || k == j) continue;
        double rk = r_exp[k];
        double dx = x[k] - c.mx;
        double dy = y[k] - c.my;
        double dz = z[k] - c.mz;
        double w2 = dx * dx + dy * dy + dz * dz;
        double max_d = rk + rho;
        if (w2 >= max_d * max_d) continue;
        double u1 = dx * c.e1x + dy * c.e1y + dz * c.e1z;
        double u2 = dx * c.e2x + dy * c.e2y + dz * c.e2z;
        double up2 = u1 * u1 + u2 * u2;
        double rhs = w2 + rho2 - rk * rk;
        if (up2 <= 1e-22) {
            if (rhs < 0.0) return 0;
            continue;
        }
        double rhs2 = rhs * rhs;
        if (rhs > 0.0) {
            if (rhs2 >= two_rho_safe2 * up2) continue;
        } else {
            if (rhs2 >= two_rho_miss2 * up2) return 0;
        }
        if (n_hit < 256) {
            hit_k[n_hit] = k;
            hit_u1[n_hit] = u1;
            hit_u2[n_hit] = u2;
            hit_w2[n_hit] = w2;
            hit_rk[n_hit] = rk;
            n_hit++;
        } else {
            overflow = 1;
        }
    }

    if (overflow) {
        return msms_compute_pair_arcs(i, j, x, y, z, r_exp, nbr_off, nbr_idx, out_arcs);
    }

    /* Partition large-coverage blockers (rhs < 0, >180 deg) to the front so
     * cov_mask == ~0ULL early-exits in 2-4 blockers on buried interior pairs. */
    {
        int front = 0;
        for (int hi = 0; hi < n_hit; ++hi) {
            if (hit_w2[hi] + rho2 - hit_rk[hi] * hit_rk[hi] < 0.0) {
                if (hi != front) {
                    int32_t tk = hit_k[front]; hit_k[front] = hit_k[hi]; hit_k[hi] = tk;
                    double t1 = hit_u1[front]; hit_u1[front] = hit_u1[hi]; hit_u1[hi] = t1;
                    double t2 = hit_u2[front]; hit_u2[front] = hit_u2[hi]; hit_u2[hi] = t2;
                    double tw = hit_w2[front]; hit_w2[front] = hit_w2[hi]; hit_w2[hi] = tw;
                    double tr = hit_rk[front]; hit_rk[front] = hit_rk[hi]; hit_rk[hi] = tr;
                }
                front++;
            }
        }
    }

    /* Pass 2 (vectorized 4-wide AVX2 / 8-wide AVX-512): exact acos/atan2 interval decomposition. */
    int hi = 0;
#if MSMS_ISA == 3
    {
        const __m512d v2rho = _mm512_set1_pd(two_rho);
        const __m512d v1e11 = _mm512_set1_pd(1e-11);
        const __m512d vgm_lo = _mm512_set1_pd(-1.0 + 1e-12);
        const __m512d vgm_hi = _mm512_set1_pd( 1.0 - 1e-12);
        for (; hi + 8 <= n_hit; hi += 8) {
            __m512d vu1 = _mm512_loadu_pd(hit_u1 + hi);
            __m512d vu2 = _mm512_loadu_pd(hit_u2 + hi);
            __m512d vw2 = _mm512_loadu_pd(hit_w2 + hi);
            __m512d vrk = _mm512_loadu_pd(hit_rk + hi);
            __m512d vup = _mm512_sqrt_pd(_mm512_add_pd(_mm512_mul_pd(vu1, vu1), _mm512_mul_pd(vu2, vu2)));
            __m512d vrhs = _mm512_sub_pd(_mm512_add_pd(vw2, vrho2), _mm512_mul_pd(vrk, vrk));
            __mmask8 small_up = _mm512_cmp_pd_mask(vup, v1e11, _CMP_LE_OQ);
            if (small_up & _mm512_cmp_pd_mask(vrhs, vzero, _CMP_LT_OQ)) return 0;
            __m512d safe_den = _mm512_mask_mov_pd(_mm512_mul_pd(v2rho, vup), small_up, _mm512_set1_pd(1.0));
            __m512d vgam = _mm512_div_pd(vrhs, safe_den);
            if ((~small_up) & _mm512_cmp_pd_mask(vgam, vgm_lo, _CMP_LE_OQ)) return 0;
            unsigned act = (unsigned)((~small_up) & _mm512_cmp_pd_mask(vgam, vgm_hi, _CMP_LT_OQ));
            if (!act) continue;
            __m512d vdelta = msms_acos_vec(vgam);
            __m512d vtk = msms_atan2_pos_vec(vu2, vu1);
            double sdelta[8], stk[8];
            _mm512_storeu_pd(sdelta, vdelta);
            _mm512_storeu_pd(stk, vtk);
            while (act) {
                int lane = __builtin_ctz(act);
                act &= act - 1u;
                int32_t k_val = hit_k[hi + lane];
                double _a = stk[lane] - sdelta[lane];
                double _b = stk[lane] + sdelta[lane];
                if (_a < 0.0) {
                    double _a2 = _a + MSMS_TWO_PI;
                    int _hi0 = (int)floor(_b * inv_sec);
                    if (_hi0 > 0) cov_mask |= (_hi0 >= 64) ? ~0ULL : ((1ULL << _hi0) - 1ULL);
                    int _lo1 = (int)ceil(_a2 * inv_sec);
                    if (_lo1 < 64) cov_mask |= (_lo1 <= 0) ? ~0ULL : ~((1ULL << _lo1) - 1ULL);
                    if (cov_mask == ~0ULL) return 0;
                    if (nb + 2 <= 256) {
                        blo[nb] = 0.0; bhi[nb] = _b;          klo[nb] = k_val; khi[nb] = k_val; nb++;
                        blo[nb] = _a2; bhi[nb] = MSMS_TWO_PI; klo[nb] = k_val; khi[nb] = k_val; nb++;
                    } else {
                        return msms_compute_pair_arcs(i, j, x, y, z, r_exp, nbr_off, nbr_idx, out_arcs);
                    }
                } else if (_b > MSMS_TWO_PI) {
                    double _b2 = _b - MSMS_TWO_PI;
                    int _lo0 = (int)ceil(_a * inv_sec);
                    if (_lo0 < 64) cov_mask |= (_lo0 <= 0) ? ~0ULL : ~((1ULL << _lo0) - 1ULL);
                    int _hi1 = (int)floor(_b2 * inv_sec);
                    if (_hi1 > 0) cov_mask |= (_hi1 >= 64) ? ~0ULL : ((1ULL << _hi1) - 1ULL);
                    if (cov_mask == ~0ULL) return 0;
                    if (nb + 2 <= 256) {
                        blo[nb] = _a;  bhi[nb] = MSMS_TWO_PI; klo[nb] = k_val; khi[nb] = k_val; nb++;
                        blo[nb] = 0.0; bhi[nb] = _b2;         klo[nb] = k_val; khi[nb] = k_val; nb++;
                    } else {
                        return msms_compute_pair_arcs(i, j, x, y, z, r_exp, nbr_off, nbr_idx, out_arcs);
                    }
                } else {
                    int _lo0 = (int)ceil(_a * inv_sec);
                    int _hi0 = (int)floor(_b * inv_sec);
                    if (_hi0 > _lo0 && _lo0 < 64 && _hi0 > 0) {
                        int _l = (_lo0 < 0) ? 0 : _lo0;
                        int _h = (_hi0 > 64) ? 64 : _hi0;
                        cov_mask |= (_h == 64) ? (~0ULL << _l) : (((1ULL << _h) - 1ULL) & ~((1ULL << _l) - 1ULL));
                        if (cov_mask == ~0ULL) return 0;
                    }
                    if (nb + 1 <= 256) {
                        blo[nb] = _a; bhi[nb] = _b; klo[nb] = k_val; khi[nb] = k_val; nb++;
                    } else {
                        return msms_compute_pair_arcs(i, j, x, y, z, r_exp, nbr_off, nbr_idx, out_arcs);
                    }
                }
            }
        }
    }
#else
    {
        const __m256d v2rho = _mm256_set1_pd(two_rho);
        const __m256d v1e11 = _mm256_set1_pd(1e-11);
        const __m256d vgm_lo = _mm256_set1_pd(-1.0 + 1e-12);
        const __m256d vgm_hi = _mm256_set1_pd( 1.0 - 1e-12);
        for (; hi + 4 <= n_hit; hi += 4) {
            __m256d vu1 = _mm256_loadu_pd(hit_u1 + hi);
            __m256d vu2 = _mm256_loadu_pd(hit_u2 + hi);
            __m256d vw2 = _mm256_loadu_pd(hit_w2 + hi);
            __m256d vrk = _mm256_loadu_pd(hit_rk + hi);
            __m256d vup = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(vu1, vu1), _mm256_mul_pd(vu2, vu2)));
            __m256d vrhs = _mm256_sub_pd(_mm256_add_pd(vw2, vrho2), _mm256_mul_pd(vrk, vrk));
            __m256d small_v = _mm256_cmp_pd(vup, v1e11, _CMP_LE_OQ);
            unsigned small_up = (unsigned)_mm256_movemask_pd(small_v);
            if (small_up & (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(vrhs, vzero, _CMP_LT_OQ))) return 0;
            __m256d safe_den = _mm256_blendv_pd(_mm256_mul_pd(v2rho, vup), _mm256_set1_pd(1.0), small_v);
            __m256d vgam = _mm256_div_pd(vrhs, safe_den);
            unsigned not_small = (~small_up) & 0xFu;
            if (not_small & (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(vgam, vgm_lo, _CMP_LE_OQ))) return 0;
            unsigned act = not_small & (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(vgam, vgm_hi, _CMP_LT_OQ));
            if (!act) continue;
            __m256d vdelta = msms_acos_vec(vgam);
            __m256d vtk = msms_atan2_pos_vec(vu2, vu1);
            double sdelta[4], stk[4];
            _mm256_storeu_pd(sdelta, vdelta);
            _mm256_storeu_pd(stk, vtk);
            while (act) {
                int lane = __builtin_ctz(act);
                act &= act - 1u;
                int32_t k_val = hit_k[hi + lane];
                double _a = stk[lane] - sdelta[lane];
                double _b = stk[lane] + sdelta[lane];
                if (_a < 0.0) {
                    double _a2 = _a + MSMS_TWO_PI;
                    int _hi0 = (int)floor(_b * inv_sec);
                    if (_hi0 > 0) cov_mask |= (_hi0 >= 64) ? ~0ULL : ((1ULL << _hi0) - 1ULL);
                    int _lo1 = (int)ceil(_a2 * inv_sec);
                    if (_lo1 < 64) cov_mask |= (_lo1 <= 0) ? ~0ULL : ~((1ULL << _lo1) - 1ULL);
                    if (cov_mask == ~0ULL) return 0;
                    if (nb + 2 <= 256) {
                        blo[nb] = 0.0; bhi[nb] = _b;          klo[nb] = k_val; khi[nb] = k_val; nb++;
                        blo[nb] = _a2; bhi[nb] = MSMS_TWO_PI; klo[nb] = k_val; khi[nb] = k_val; nb++;
                    } else {
                        return msms_compute_pair_arcs(i, j, x, y, z, r_exp, nbr_off, nbr_idx, out_arcs);
                    }
                } else if (_b > MSMS_TWO_PI) {
                    double _b2 = _b - MSMS_TWO_PI;
                    int _lo0 = (int)ceil(_a * inv_sec);
                    if (_lo0 < 64) cov_mask |= (_lo0 <= 0) ? ~0ULL : ~((1ULL << _lo0) - 1ULL);
                    int _hi1 = (int)floor(_b2 * inv_sec);
                    if (_hi1 > 0) cov_mask |= (_hi1 >= 64) ? ~0ULL : ((1ULL << _hi1) - 1ULL);
                    if (cov_mask == ~0ULL) return 0;
                    if (nb + 2 <= 256) {
                        blo[nb] = _a;  bhi[nb] = MSMS_TWO_PI; klo[nb] = k_val; khi[nb] = k_val; nb++;
                        blo[nb] = 0.0; bhi[nb] = _b2;         klo[nb] = k_val; khi[nb] = k_val; nb++;
                    } else {
                        return msms_compute_pair_arcs(i, j, x, y, z, r_exp, nbr_off, nbr_idx, out_arcs);
                    }
                } else {
                    int _lo0 = (int)ceil(_a * inv_sec);
                    int _hi0 = (int)floor(_b * inv_sec);
                    if (_hi0 > _lo0 && _lo0 < 64 && _hi0 > 0) {
                        int _l = (_lo0 < 0) ? 0 : _lo0;
                        int _h = (_hi0 > 64) ? 64 : _hi0;
                        cov_mask |= (_h == 64) ? (~0ULL << _l) : (((1ULL << _h) - 1ULL) & ~((1ULL << _l) - 1ULL));
                        if (cov_mask == ~0ULL) return 0;
                    }
                    if (nb + 1 <= 256) {
                        blo[nb] = _a; bhi[nb] = _b; klo[nb] = k_val; khi[nb] = k_val; nb++;
                    } else {
                        return msms_compute_pair_arcs(i, j, x, y, z, r_exp, nbr_off, nbr_idx, out_arcs);
                    }
                }
            }
        }
    }
#endif
    for (; hi < n_hit; ++hi) {
        double u1_val = hit_u1[hi], u2_val = hit_u2[hi], w2_val = hit_w2[hi], rk_val = hit_rk[hi];
        int32_t k_val = hit_k[hi];
        double _up = sqrt(u1_val * u1_val + u2_val * u2_val);
        double _rhs = w2_val + rho2 - rk_val * rk_val;
        if (_up <= 1e-11) {
            if (_rhs < 0.0) return 0;
        } else {
            double _gamma = _rhs / (two_rho * _up);
            if (_gamma <= -1.0 + 1e-12) return 0;
            if (_gamma < 1.0 - 1e-12) {
                double _delta = msms_acos(_gamma);
                double _tk = msms_atan2_pos(u2_val, u1_val);
                double _a = _tk - _delta;
                double _b = _tk + _delta;
                if (_a < 0.0) {
                    double _a2 = _a + MSMS_TWO_PI;
                    int _hi0 = (int)floor(_b * inv_sec);
                    if (_hi0 > 0) cov_mask |= (_hi0 >= 64) ? ~0ULL : ((1ULL << _hi0) - 1ULL);
                    int _lo1 = (int)ceil(_a2 * inv_sec);
                    if (_lo1 < 64) cov_mask |= (_lo1 <= 0) ? ~0ULL : ~((1ULL << _lo1) - 1ULL);
                    if (cov_mask == ~0ULL) return 0;
                    if (nb + 2 <= 256) {
                        blo[nb] = 0.0; bhi[nb] = _b;          klo[nb] = k_val; khi[nb] = k_val; nb++;
                        blo[nb] = _a2; bhi[nb] = MSMS_TWO_PI; klo[nb] = k_val; khi[nb] = k_val; nb++;
                    } else {
                        return msms_compute_pair_arcs(i, j, x, y, z, r_exp, nbr_off, nbr_idx, out_arcs);
                    }
                } else if (_b > MSMS_TWO_PI) {
                    double _b2 = _b - MSMS_TWO_PI;
                    int _lo0 = (int)ceil(_a * inv_sec);
                    if (_lo0 < 64) cov_mask |= (_lo0 <= 0) ? ~0ULL : ~((1ULL << _lo0) - 1ULL);
                    int _hi1 = (int)floor(_b2 * inv_sec);
                    if (_hi1 > 0) cov_mask |= (_hi1 >= 64) ? ~0ULL : ((1ULL << _hi1) - 1ULL);
                    if (cov_mask == ~0ULL) return 0;
                    if (nb + 2 <= 256) {
                        blo[nb] = _a;  bhi[nb] = MSMS_TWO_PI; klo[nb] = k_val; khi[nb] = k_val; nb++;
                        blo[nb] = 0.0; bhi[nb] = _b2;         klo[nb] = k_val; khi[nb] = k_val; nb++;
                    } else {
                        return msms_compute_pair_arcs(i, j, x, y, z, r_exp, nbr_off, nbr_idx, out_arcs);
                    }
                } else {
                    int _lo0 = (int)ceil(_a * inv_sec);
                    int _hi0 = (int)floor(_b * inv_sec);
                    if (_hi0 > _lo0 && _lo0 < 64 && _hi0 > 0) {
                        int _l = (_lo0 < 0) ? 0 : _lo0;
                        int _h = (_hi0 > 64) ? 64 : _hi0;
                        cov_mask |= (_h == 64) ? (~0ULL << _l) : (((1ULL << _h) - 1ULL) & ~((1ULL << _l) - 1ULL));
                        if (cov_mask == ~0ULL) return 0;
                    }
                    if (nb + 1 <= 256) {
                        blo[nb] = _a; bhi[nb] = _b; klo[nb] = k_val; khi[nb] = k_val; nb++;
                    } else {
                        return msms_compute_pair_arcs(i, j, x, y, z, r_exp, nbr_off, nbr_idx, out_arcs);
                    }
                }
            }
        }
    }

    if (nb == 0) {
        out_arcs[0].i = i;
        out_arcs[0].j = j;
        out_arcs[0].k0 = -1;
        out_arcs[0].k1 = -1;
        out_arcs[0].theta0 = 0.0;
        out_arcs[0].theta1 = MSMS_TWO_PI;
        return 1;
    }

    for (int a = 1; a < nb; ++a) {
        double  la = blo[a], ha = bhi[a];
        int32_t kla = klo[a], kha = khi[a];
        int b = a - 1;
        while (b >= 0 && (blo[b] > la || (blo[b] == la && (bhi[b] < ha || (bhi[b] == ha && klo[b] > kla))))) {
            blo[b + 1] = blo[b]; bhi[b + 1] = bhi[b];
            klo[b + 1] = klo[b]; khi[b + 1] = khi[b];
            b--;
        }
        blo[b + 1] = la; bhi[b + 1] = ha;
        klo[b + 1] = kla; khi[b + 1] = kha;
    }

    double  mlo[256], mhi[256];
    int32_t mklo[256], mkhi[256];
    int nm = 1;
    mlo[0] = blo[0]; mhi[0] = bhi[0]; mklo[0] = klo[0]; mkhi[0] = khi[0];
    for (int a = 1; a < nb; ++a) {
        if (blo[a] <= mhi[nm - 1] + 1e-10) {
            if (bhi[a] > mhi[nm - 1]) {
                mhi[nm - 1] = bhi[a];
                mkhi[nm - 1] = khi[a];
            }
        } else {
            mlo[nm] = blo[a]; mhi[nm] = bhi[a];
            mklo[nm] = klo[a]; mkhi[nm] = khi[a];
            nm++;
        }
    }

    if (nm == 1 && mlo[0] <= 1e-10 && mhi[0] >= MSMS_TWO_PI - 1e-10) {
        return 0;
    }

    int n_out = 0;
    for (int a = 0; a + 1 < nm; ++a) {
        double g0 = mhi[a];
        double g1 = mlo[a + 1];
        if (g1 - g0 > 1e-9 && n_out < MSMS_MAX_ARCS_PER_PAIR) {
            out_arcs[n_out].i = i;
            out_arcs[n_out].j = j;
            out_arcs[n_out].k0 = mkhi[a];
            out_arcs[n_out].k1 = mklo[a + 1];
            out_arcs[n_out].theta0 = g0;
            out_arcs[n_out].theta1 = g1;
            n_out++;
        }
    }
    double wrap_len = (MSMS_TWO_PI - mhi[nm - 1]) + mlo[0];
    if (wrap_len > 1e-9 && n_out < MSMS_MAX_ARCS_PER_PAIR) {
        double g0 = mhi[nm - 1];
        double g1 = mlo[0] + MSMS_TWO_PI;
        if (g0 >= MSMS_TWO_PI - 1e-10) {
            g0 = 0.0;
            g1 = mlo[0];
        }
        out_arcs[n_out].i = i;
        out_arcs[n_out].j = j;
        out_arcs[n_out].k0 = mkhi[nm - 1];
        out_arcs[n_out].k1 = mklo[0];
        out_arcs[n_out].theta0 = g0;
        out_arcs[n_out].theta1 = g1;
        n_out++;
    }
    return n_out;
}

int32_t FN_PAIRS(
    const int32_t *pair_i,
    const int32_t *pair_j,
    int32_t        pair_lo,
    int32_t        pair_hi,
    const double  *ax,
    const double  *ay,
    const double  *az,
    const double  *ar_exp,
    const double  *atom_xyzr,
    const int32_t *nbr_off,
    const int32_t *nbr_idx,
    MsmsExposedArc *out_arcs,
    int32_t         out_cap
) {
    MsmsExposedArc tmp[MSMS_MAX_ARCS_PER_PAIR];
    int32_t total = 0;
    for (int32_t p = pair_lo; p < pair_hi; ++p) {
        int n = eval_pair_arcs_simd(
            pair_i[p], pair_j[p],
            ax, ay, az, ar_exp, atom_xyzr, nbr_off, nbr_idx,
            tmp
        );
        if (out_arcs && n > 0) {
            for (int k = 0; k < n; ++k) {
                if (total + k < out_cap) {
                    out_arcs[total + k] = tmp[k];
                }
            }
        }
        total += n;
    }
    return total;
}

/* Single-pass contiguous SoA neighbor finder (zero buried checks, zero gather). */
int32_t FN_NBR_SOA(
    const double  *ax, const double *ay, const double *az, const double *ar_exp,
    const uint8_t *buried,
    const double  *ux, const double *uy, const double *uz, const double *ur_exp,
    const int32_t *uorig,
    const int32_t *cell_off,
    double ox, double oy, double oz, double inv_cell,
    int32_t nx, int32_t ny, int32_t nz,
    int32_t atom_lo, int32_t atom_hi,
    int32_t *out_counts,
    int32_t *out_nbrs,
    int32_t  out_cap
) {
#if MSMS_ISA == 3
    const __m512d veps = _mm512_set1_pd(1e-9);
#else
    const __m256d veps = _mm256_set1_pd(1e-9);
#endif
    int32_t total = 0;
    for (int32_t i = atom_lo; i < atom_hi; ++i) {
        if (buried[i]) {
            out_counts[i - atom_lo] = 0;
            continue;
        }
        double xi = ax[i], yi = ay[i], zi = az[i], ri = ar_exp[i];
#if MSMS_ISA == 3
        __m512d vxi = _mm512_set1_pd(xi);
        __m512d vyi = _mm512_set1_pd(yi);
        __m512d vzi = _mm512_set1_pd(zi);
        __m512d vri = _mm512_set1_pd(ri);
#else
        __m256d vxi = _mm256_set1_pd(xi);
        __m256d vyi = _mm256_set1_pd(yi);
        __m256d vzi = _mm256_set1_pd(zi);
        __m256d vri = _mm256_set1_pd(ri);
#endif
        int32_t cx = (int32_t)floor((xi - ox) * inv_cell);
        int32_t cy = (int32_t)floor((yi - oy) * inv_cell);
        int32_t cz = (int32_t)floor((zi - oz) * inv_cell);
        int32_t x0 = (cx > 0) ? cx - 1 : 0;
        int32_t x1 = (cx + 1 < nx) ? cx + 1 : nx - 1;
        int32_t y0 = (cy > 0) ? cy - 1 : 0;
        int32_t y1 = (cy + 1 < ny) ? cy + 1 : ny - 1;
        int32_t z0 = (cz > 0) ? cz - 1 : 0;
        int32_t z1 = (cz + 1 < nz) ? cz + 1 : nz - 1;
        int32_t cnt = 0;

        for (int32_t iz = z0; iz <= z1; ++iz) {
            for (int32_t iy = y0; iy <= y1; ++iy) {
                int32_t row = (iz * ny + iy) * nx;
                for (int32_t ix = x0; ix <= x1; ++ix) {
                    int32_t cid = row + ix;
                    int32_t t = cell_off[cid];
                    int32_t e = cell_off[cid + 1];
#if MSMS_ISA == 3
                    for (; t + 8 <= e; t += 8) {
                        __m512d dx = _mm512_sub_pd(_mm512_loadu_pd(ux + t), vxi);
                        __m512d dy = _mm512_sub_pd(_mm512_loadu_pd(uy + t), vyi);
                        __m512d dz = _mm512_sub_pd(_mm512_loadu_pd(uz + t), vzi);
                        __m512d vrj = _mm512_loadu_pd(ur_exp + t);
                        __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
                        __m512d rs = _mm512_sub_pd(_mm512_add_pd(vri, vrj), veps);
                        unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, _mm512_mul_pd(rs, rs), _CMP_LT_OQ);
                        while (mask) {
                            int lane = __builtin_ctz(mask);
                            mask &= mask - 1u;
                            int32_t j = uorig[t + lane];
                            if (j != i) {
                                if (out_nbrs && total < out_cap) out_nbrs[total] = j;
                                total++;
                                cnt++;
                            }
                        }
                    }
#else
                    for (; t + 4 <= e; t += 4) {
                        __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(ux + t), vxi);
                        __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(uy + t), vyi);
                        __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(uz + t), vzi);
                        __m256d vrj = _mm256_loadu_pd(ur_exp + t);
                        __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
                        __m256d rs = _mm256_sub_pd(_mm256_add_pd(vri, vrj), veps);
                        unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(rs, rs), _CMP_LT_OQ));
                        while (mask) {
                            int lane = __builtin_ctz(mask);
                            mask &= mask - 1u;
                            int32_t j = uorig[t + lane];
                            if (j != i) {
                                if (out_nbrs && total < out_cap) out_nbrs[total] = j;
                                total++;
                                cnt++;
                            }
                        }
                    }
#endif
                    for (; t < e; ++t) {
                        int32_t j = uorig[t];
                        if (j == i) continue;
                        double dx = ux[t] - xi;
                        double dy = uy[t] - yi;
                        double dz = uz[t] - zi;
                        double rsum = ri + ur_exp[t] - 1e-9;
                        if (dx * dx + dy * dy + dz * dz < rsum * rsum) {
                            if (out_nbrs && total < out_cap) out_nbrs[total] = j;
                            total++;
                            cnt++;
                        }
                    }
                }
            }
        }
        out_counts[i - atom_lo] = cnt;
    }
    return total;
}

/* Full AVX2 / AVX-512 vectorized SoA SDF evaluation covering ALL THREE stages:
 * (1) contiguous SoA probes with movemask early skip + deferred sqrt,
 * (2) 4-wide/8-wide SoA toric arcs with ua2 early skip + exact-order lane checks,
 * (3) cell-AABB pruned contiguous SoA exposed atoms + SIMD neighbor validation. */
static inline void eval_sdf_soa_simd_full(
    const MsmsSdfSoaContext *ctx,
    double qx, double qy, double qz,
    int need_geom,
    MsmsSdfResult *out
) {
    double best_d2 = 1e30;
    double best_d = 1e15;
    double best_px = qx, best_py = qy, best_pz = qz;
    int32_t best_type = 0;
    int32_t best_slot = -1;
    double best_u1 = 0.0, best_u2 = 0.0, best_up = 1.0;

#if MSMS_ISA == 3
    const __m512d vqx = _mm512_set1_pd(qx), vqy = _mm512_set1_pd(qy), vqz = _mm512_set1_pd(qz);
    __m512d vbest_d2 = _mm512_set1_pd(best_d2);
#else
    const __m256d vqx = _mm256_set1_pd(qx), vqy = _mm256_set1_pd(qy), vqz = _mm256_set1_pd(qz);
    __m256d vbest_d2 = _mm256_set1_pd(best_d2);
#endif

    /* 1. Concave valid probes (contiguous cell-ordered SoA). */
    if (ctx->p_nx > 0) {
        int32_t cx = (int32_t)floor((qx - ctx->p_ox) * ctx->p_inv_cell);
        int32_t cy = (int32_t)floor((qy - ctx->p_oy) * ctx->p_inv_cell);
        int32_t cz = (int32_t)floor((qz - ctx->p_oz) * ctx->p_inv_cell);
        if (cx >= -1 && cx <= ctx->p_nx && cy >= -1 && cy <= ctx->p_ny && cz >= -1 && cz <= ctx->p_nz) {
            double p_cell = 1.0 / ctx->p_inv_cell;
            int32_t x0 = (cx > 0) ? cx - 1 : 0;
            int32_t x1 = (cx + 1 < ctx->p_nx) ? cx + 1 : ctx->p_nx - 1;
            int32_t y0 = (cy > 0) ? cy - 1 : 0;
            int32_t y1 = (cy + 1 < ctx->p_ny) ? cy + 1 : ctx->p_ny - 1;
            int32_t z0 = (cz > 0) ? cz - 1 : 0;
            int32_t z1 = (cz + 1 < ctx->p_nz) ? cz + 1 : ctx->p_nz - 1;
            for (int32_t iz = z0; iz <= z1; ++iz) {
                double zlo = ctx->p_oz + (double)iz * p_cell;
                double dz_min2 = cell_min_dist2_1d(qz, zlo, zlo + p_cell);
                if (dz_min2 >= best_d2) continue;
                for (int32_t iy = y0; iy <= y1; ++iy) {
                    double ylo = ctx->p_oy + (double)iy * p_cell;
                    double dyz_min2 = dz_min2 + cell_min_dist2_1d(qy, ylo, ylo + p_cell);
                    if (dyz_min2 >= best_d2) continue;
                    int32_t row = (iz * ctx->p_ny + iy) * ctx->p_nx;
                    for (int32_t ix = x0; ix <= x1; ++ix) {
                        double xlo = ctx->p_ox + (double)ix * p_cell;
                        if (dyz_min2 + cell_min_dist2_1d(qx, xlo, xlo + p_cell) >= best_d2) continue;
                        int32_t cid = row + ix;
                        int32_t t = ctx->probe_cell_off[cid];
                        int32_t e = ctx->probe_cell_off[cid + 1];
#if MSMS_ISA == 3
                        for (; t + 8 <= e; t += 8) {
                            __m512d dx = _mm512_sub_pd(vqx, _mm512_loadu_pd(ctx->p_px + t));
                            __m512d dy = _mm512_sub_pd(vqy, _mm512_loadu_pd(ctx->p_py + t));
                            __m512d dz = _mm512_sub_pd(vqz, _mm512_loadu_pd(ctx->p_pz + t));
                            __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
                            unsigned m = (unsigned)_mm512_cmp_pd_mask(d2, vbest_d2, _CMP_LT_OQ);
                            if (m) {
                                double tmp[8];
                                _mm512_storeu_pd(tmp, d2);
                                while (m) {
                                    int lane = __builtin_ctz(m);
                                    m &= m - 1u;
                                    if (tmp[lane] < best_d2) {
                                        best_d2 = tmp[lane];
                                        best_type = 2;
                                        best_slot = t + lane;
                                    }
                                }
                                vbest_d2 = _mm512_set1_pd(best_d2);
                            }
                        }
#else
                        for (; t + 4 <= e; t += 4) {
                            __m256d dx = _mm256_sub_pd(vqx, _mm256_loadu_pd(ctx->p_px + t));
                            __m256d dy = _mm256_sub_pd(vqy, _mm256_loadu_pd(ctx->p_py + t));
                            __m256d dz = _mm256_sub_pd(vqz, _mm256_loadu_pd(ctx->p_pz + t));
                            __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
                            unsigned m = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, vbest_d2, _CMP_LT_OQ));
                            if (m) {
                                double tmp[4];
                                _mm256_storeu_pd(tmp, d2);
                                while (m) {
                                    int lane = __builtin_ctz(m);
                                    m &= m - 1u;
                                    if (tmp[lane] < best_d2) {
                                        best_d2 = tmp[lane];
                                        best_type = 2;
                                        best_slot = t + lane;
                                    }
                                }
                                vbest_d2 = _mm256_set1_pd(best_d2);
                            }
                        }
#endif
                        for (; t < e; ++t) {
                            double dx = qx - ctx->p_px[t];
                            double dy = qy - ctx->p_py[t];
                            double dz = qz - ctx->p_pz[t];
                            double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_type = 2;
                                best_slot = t;
#if MSMS_ISA == 3
                                vbest_d2 = _mm512_set1_pd(best_d2);
#else
                                vbest_d2 = _mm256_set1_pd(best_d2);
#endif
                            }
                        }
                    }
                }
            }
        }
    }

    if (best_type != 0) {
        best_d = sqrt(best_d2);
    }

    /* 2. Exposed contact patches FIRST (cell-AABB pruned + contiguous SoA AVX2/AVX-512)
     * so best_d is tight (<= rp) on all contact voxels before scanning toric arcs! */
    if (ctx->e_nx > 0) {
        int32_t cx = (int32_t)floor((qx - ctx->e_ox) * ctx->e_inv_cell);
        int32_t cy = (int32_t)floor((qy - ctx->e_oy) * ctx->e_inv_cell);
        int32_t cz = (int32_t)floor((qz - ctx->e_oz) * ctx->e_inv_cell);
        if (cx >= -1 && cx <= ctx->e_nx && cy >= -1 && cy <= ctx->e_ny && cz >= -1 && cz <= ctx->e_nz) {
            double e_cell = 1.0 / ctx->e_inv_cell;
            double max_r2 = ctx->max_rexp_pad2;
            int32_t x0 = (cx > 0) ? cx - 1 : 0;
            int32_t x1 = (cx + 1 < ctx->e_nx) ? cx + 1 : ctx->e_nx - 1;
            int32_t y0 = (cy > 0) ? cy - 1 : 0;
            int32_t y1 = (cy + 1 < ctx->e_ny) ? cy + 1 : ctx->e_ny - 1;
            int32_t z0 = (cz > 0) ? cz - 1 : 0;
            int32_t z1 = (cz + 1 < ctx->e_nz) ? cz + 1 : ctx->e_nz - 1;
#if MSMS_ISA == 3
            const __m512d v1e18 = _mm512_set1_pd(1e-18);
            const __m512d vzero = _mm512_setzero_pd();
            __m512d vbd_eps = _mm512_set1_pd(best_d + 1e-12);
#else
            const __m256d v1e18 = _mm256_set1_pd(1e-18);
            const __m256d vzero = _mm256_setzero_pd();
            __m256d vbd_eps = _mm256_set1_pd(best_d + 1e-12);
#endif
            for (int32_t iz = z0; iz <= z1; ++iz) {
                double zlo = ctx->e_oz + (double)iz * e_cell;
                double dz_min2 = cell_min_dist2_1d(qz, zlo, zlo + e_cell);
                if (dz_min2 >= max_r2) continue;
                for (int32_t iy = y0; iy <= y1; ++iy) {
                    double ylo = ctx->e_oy + (double)iy * e_cell;
                    double dyz_min2 = dz_min2 + cell_min_dist2_1d(qy, ylo, ylo + e_cell);
                    if (dyz_min2 >= max_r2) continue;
                    int32_t row = (iz * ctx->e_ny + iy) * ctx->e_nx;
                    for (int32_t ix = x0; ix <= x1; ++ix) {
                        double xlo = ctx->e_ox + (double)ix * e_cell;
                        if (dyz_min2 + cell_min_dist2_1d(qx, xlo, xlo + e_cell) >= max_r2) continue;
                        int32_t cid = row + ix;
                        int32_t t = ctx->ea_cell_off[cid];
                        int32_t e = ctx->ea_cell_off[cid + 1];
#if MSMS_ISA == 3
                        for (; t + 8 <= e; t += 8) {
                            __m512d dx = _mm512_sub_pd(vqx, _mm512_loadu_pd(ctx->ea_x + t));
                            __m512d dy = _mm512_sub_pd(vqy, _mm512_loadu_pd(ctx->ea_y + t));
                            __m512d dz = _mm512_sub_pd(vqz, _mm512_loadu_pd(ctx->ea_z + t));
                            __m512d dist2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
                            __m512d rexp2 = _mm512_loadu_pd(ctx->ea_rexp2 + t);
                            unsigned m = (unsigned)(_mm512_cmp_pd_mask(dist2, rexp2, _CMP_LT_OQ)
                                & _mm512_cmp_pd_mask(dist2, v1e18, _CMP_GT_OQ));
                            if (!m) continue;
                            if (best_type != 0) {
                                __m512d rexp = _mm512_loadu_pd(ctx->ea_rexp + t);
                                __m512d rmin = _mm512_sub_pd(rexp, vbd_eps);
                                unsigned rej = (unsigned)(_mm512_cmp_pd_mask(rmin, vzero, _CMP_GT_OQ)
                                    & _mm512_cmp_pd_mask(dist2, _mm512_mul_pd(rmin, rmin), _CMP_LT_OQ));
                                m &= ~rej;
                                if (!m) continue;
                            }
                            double sdx[8], sdy[8], sdz[8], sd2[8];
                            _mm512_storeu_pd(sdx, dx);
                            _mm512_storeu_pd(sdy, dy);
                            _mm512_storeu_pd(sdz, dz);
                            _mm512_storeu_pd(sd2, dist2);
                            while (m) {
                                int lane = __builtin_ctz(m);
                                m &= m - 1u;
                                int32_t slot = t + lane;
                                double ri_exp = ctx->ea_rexp[slot];
                                if (best_type != 0) {
                                    double r_min = ri_exp - best_d - 1e-12;
                                    if (r_min > 0.0 && sd2[lane] < r_min * r_min) continue;
                                }
                                double dist = sqrt(sd2[lane]);
                                double dc = ri_exp - dist;
                                double dc2 = dc * dc;
                                if (dc2 >= best_d2) continue;
                                int32_t i = ctx->ea_orig[slot];
                                double scale = ri_exp / dist;
                                double pcx = ctx->ea_x[slot] + sdx[lane] * scale;
                                double pcy = ctx->ea_y[slot] + sdy[lane] * scale;
                                double pcz = ctx->ea_z[slot] + sdz[lane] * scale;
                                int valid = 1;
                                int32_t ni = ctx->nbr_off[i], ne = ctx->nbr_off[i + 1];
                                __m512d vpcx = _mm512_set1_pd(pcx), vpcy = _mm512_set1_pd(pcy), vpcz = _mm512_set1_pd(pcz);
                                for (; ni + 8 <= ne; ni += 8) {
                                    int32_t m0=ctx->nbr_idx[ni+0], m1=ctx->nbr_idx[ni+1], m2=ctx->nbr_idx[ni+2], m3=ctx->nbr_idx[ni+3];
                                    int32_t m4=ctx->nbr_idx[ni+4], m5=ctx->nbr_idx[ni+5], m6=ctx->nbr_idx[ni+6], m7=ctx->nbr_idx[ni+7];
                                    __m512d axm, aym, azm, thr;
                                    msms_load_t8_pd(ctx->atom_xyzt, m0, m1, m2, m3, m4, m5, m6, m7, &axm, &aym, &azm, &thr);
                                    __m512d mx = _mm512_sub_pd(vpcx, axm);
                                    __m512d my = _mm512_sub_pd(vpcy, aym);
                                    __m512d mz = _mm512_sub_pd(vpcz, azm);
                                    __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(mx,mx), _mm512_mul_pd(my,my)), _mm512_mul_pd(mz,mz));
                                    if (_mm512_cmp_pd_mask(d2, thr, _CMP_LT_OQ)) { valid = 0; break; }
                                }
                                if (valid) {
                                    for (; ni < ne; ++ni) {
                                        const double *am = ctx->atom_xyzt + ((size_t)ctx->nbr_idx[ni] << 2);
                                        double mx = pcx - am[0], my = pcy - am[1], mz = pcz - am[2];
                                        if (mx * mx + my * my + mz * mz < am[3]) { valid = 0; break; }
                                    }
                                }
                                if (valid) {
                                    best_d2 = dc2; best_d = dc;
                                    best_px = pcx; best_py = pcy; best_pz = pcz;
                                    best_type = 3; best_slot = i;
                                    vbd_eps = _mm512_set1_pd(best_d + 1e-12);
                                }
                            }
                        }
#else
                        for (; t + 4 <= e; t += 4) {
                            __m256d dx = _mm256_sub_pd(vqx, _mm256_loadu_pd(ctx->ea_x + t));
                            __m256d dy = _mm256_sub_pd(vqy, _mm256_loadu_pd(ctx->ea_y + t));
                            __m256d dz = _mm256_sub_pd(vqz, _mm256_loadu_pd(ctx->ea_z + t));
                            __m256d dist2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
                            __m256d rexp2 = _mm256_loadu_pd(ctx->ea_rexp2 + t);
                            unsigned m = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(dist2, rexp2, _CMP_LT_OQ))
                                & (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(dist2, v1e18, _CMP_GT_OQ));
                            if (!m) continue;
                            if (best_type != 0) {
                                __m256d rexp = _mm256_loadu_pd(ctx->ea_rexp + t);
                                __m256d rmin = _mm256_sub_pd(rexp, vbd_eps);
                                unsigned rej = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(rmin, vzero, _CMP_GT_OQ))
                                    & (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(dist2, _mm256_mul_pd(rmin, rmin), _CMP_LT_OQ));
                                m &= ~rej;
                                if (!m) continue;
                            }
                            double sdx[4], sdy[4], sdz[4], sd2[4];
                            _mm256_storeu_pd(sdx, dx);
                            _mm256_storeu_pd(sdy, dy);
                            _mm256_storeu_pd(sdz, dz);
                            _mm256_storeu_pd(sd2, dist2);
                            while (m) {
                                int lane = __builtin_ctz(m);
                                m &= m - 1u;
                                int32_t slot = t + lane;
                                double ri_exp = ctx->ea_rexp[slot];
                                if (best_type != 0) {
                                    double r_min = ri_exp - best_d - 1e-12;
                                    if (r_min > 0.0 && sd2[lane] < r_min * r_min) continue;
                                }
                                double dist = sqrt(sd2[lane]);
                                double dc = ri_exp - dist;
                                double dc2 = dc * dc;
                                if (dc2 >= best_d2) continue;
                                int32_t i = ctx->ea_orig[slot];
                                double scale = ri_exp / dist;
                                double pcx = ctx->ea_x[slot] + sdx[lane] * scale;
                                double pcy = ctx->ea_y[slot] + sdy[lane] * scale;
                                double pcz = ctx->ea_z[slot] + sdz[lane] * scale;
                                int valid = 1;
                                int32_t ni = ctx->nbr_off[i], ne = ctx->nbr_off[i + 1];
                                __m256d vpcx = _mm256_set1_pd(pcx), vpcy = _mm256_set1_pd(pcy), vpcz = _mm256_set1_pd(pcz);
                                for (; ni + 4 <= ne; ni += 4) {
                                    int32_t m0=ctx->nbr_idx[ni+0], m1=ctx->nbr_idx[ni+1], m2=ctx->nbr_idx[ni+2], m3=ctx->nbr_idx[ni+3];
                                    __m256d axm, aym, azm, thr;
                                    msms_load_t4_pd(ctx->atom_xyzt + ((size_t)m0 << 2), ctx->atom_xyzt + ((size_t)m1 << 2),
                                                    ctx->atom_xyzt + ((size_t)m2 << 2), ctx->atom_xyzt + ((size_t)m3 << 2),
                                                    &axm, &aym, &azm, &thr);
                                    __m256d mx = _mm256_sub_pd(vpcx, axm);
                                    __m256d my = _mm256_sub_pd(vpcy, aym);
                                    __m256d mz = _mm256_sub_pd(vpcz, azm);
                                    __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(mx,mx), _mm256_mul_pd(my,my)), _mm256_mul_pd(mz,mz));
                                    if (_mm256_movemask_pd(_mm256_cmp_pd(d2, thr, _CMP_LT_OQ))) { valid = 0; break; }
                                }
                                if (valid) {
                                    for (; ni < ne; ++ni) {
                                        const double *am = ctx->atom_xyzt + ((size_t)ctx->nbr_idx[ni] << 2);
                                        double mx = pcx - am[0], my = pcy - am[1], mz = pcz - am[2];
                                        if (mx * mx + my * my + mz * mz < am[3]) { valid = 0; break; }
                                    }
                                }
                                if (valid) {
                                    best_d2 = dc2; best_d = dc;
                                    best_px = pcx; best_py = pcy; best_pz = pcz;
                                    best_type = 3; best_slot = i;
                                    vbd_eps = _mm256_set1_pd(best_d + 1e-12);
                                }
                            }
                        }
#endif
                        for (; t < e; ++t) {
                            double dx = qx - ctx->ea_x[t];
                            double dy = qy - ctx->ea_y[t];
                            double dz = qz - ctx->ea_z[t];
                            double dist2 = dx * dx + dy * dy + dz * dz;
                            if (dist2 >= ctx->ea_rexp2[t] || dist2 <= 1e-18) continue;
                            double ri_exp = ctx->ea_rexp[t];
                            if (best_type != 0) {
                                double r_min = ri_exp - best_d - 1e-12;
                                if (r_min > 0.0 && dist2 < r_min * r_min) continue;
                            }
                            double dist = sqrt(dist2);
                            double dc = ri_exp - dist;
                            double dc2 = dc * dc;
                            if (dc2 >= best_d2) continue;
                            int32_t i = ctx->ea_orig[t];
                            double scale = ri_exp / dist;
                            double pcx = ctx->ea_x[t] + dx * scale;
                            double pcy = ctx->ea_y[t] + dy * scale;
                            double pcz = ctx->ea_z[t] + dz * scale;
                            int valid = 1;
                            int32_t ni = ctx->nbr_off[i], ne = ctx->nbr_off[i + 1];
#if MSMS_ISA == 3
                            __m512d vpcx = _mm512_set1_pd(pcx), vpcy = _mm512_set1_pd(pcy), vpcz = _mm512_set1_pd(pcz);
                            for (; ni + 8 <= ne; ni += 8) {
                                int32_t m0=ctx->nbr_idx[ni+0], m1=ctx->nbr_idx[ni+1], m2=ctx->nbr_idx[ni+2], m3=ctx->nbr_idx[ni+3];
                                int32_t m4=ctx->nbr_idx[ni+4], m5=ctx->nbr_idx[ni+5], m6=ctx->nbr_idx[ni+6], m7=ctx->nbr_idx[ni+7];
                                __m512d axm, aym, azm, thr;
                                msms_load_t8_pd(ctx->atom_xyzt, m0, m1, m2, m3, m4, m5, m6, m7, &axm, &aym, &azm, &thr);
                                __m512d mx = _mm512_sub_pd(vpcx, axm);
                                __m512d my = _mm512_sub_pd(vpcy, aym);
                                __m512d mz = _mm512_sub_pd(vpcz, azm);
                                __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(mx,mx), _mm512_mul_pd(my,my)), _mm512_mul_pd(mz,mz));
                                if (_mm512_cmp_pd_mask(d2, thr, _CMP_LT_OQ)) { valid = 0; break; }
                            }
#else
                            __m256d vpcx = _mm256_set1_pd(pcx), vpcy = _mm256_set1_pd(pcy), vpcz = _mm256_set1_pd(pcz);
                            for (; ni + 4 <= ne; ni += 4) {
                                int32_t m0=ctx->nbr_idx[ni+0], m1=ctx->nbr_idx[ni+1], m2=ctx->nbr_idx[ni+2], m3=ctx->nbr_idx[ni+3];
                                __m256d axm, aym, azm, thr;
                                msms_load_t4_pd(ctx->atom_xyzt + ((size_t)m0 << 2), ctx->atom_xyzt + ((size_t)m1 << 2),
                                                ctx->atom_xyzt + ((size_t)m2 << 2), ctx->atom_xyzt + ((size_t)m3 << 2),
                                                &axm, &aym, &azm, &thr);
                                __m256d mx = _mm256_sub_pd(vpcx, axm);
                                __m256d my = _mm256_sub_pd(vpcy, aym);
                                __m256d mz = _mm256_sub_pd(vpcz, azm);
                                __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(mx,mx), _mm256_mul_pd(my,my)), _mm256_mul_pd(mz,mz));
                                if (_mm256_movemask_pd(_mm256_cmp_pd(d2, thr, _CMP_LT_OQ))) { valid = 0; break; }
                            }
#endif
                            if (valid) {
                                for (; ni < ne; ++ni) {
                                    const double *am = ctx->atom_xyzt + ((size_t)ctx->nbr_idx[ni] << 2);
                                    double mx = pcx - am[0], my = pcy - am[1], mz = pcz - am[2];
                                    if (mx * mx + my * my + mz * mz < am[3]) { valid = 0; break; }
                                }
                            }
                            if (valid) {
                                best_d2 = dc2; best_d = dc;
                                best_px = pcx; best_py = pcy; best_pz = pcz;
                                best_type = 3; best_slot = i;
#if MSMS_ISA == 3
                                vbd_eps = _mm512_set1_pd(best_d + 1e-12);
#else
                                vbd_eps = _mm256_set1_pd(best_d + 1e-12);
#endif
                            }
                        }
                    }
                }
            }
        }
    }

    /* 3. Exposed toric arcs in local arc cell (8-wide AVX2 / 16-wide AVX-512 f32
     * conservative bounding-sphere prefilter -> exact strict IEEE-754 f64 check,
     * preserving 1->2->3 tie-breaking: arc wins over contact on exact d2 == best_d2). */
    if (ctx->a_nx > 0) {
        int32_t cx = (int32_t)floor((qx - ctx->a_ox) * ctx->a_inv_cell);
        int32_t cy = (int32_t)floor((qy - ctx->a_oy) * ctx->a_inv_cell);
        int32_t cz = (int32_t)floor((qz - ctx->a_oz) * ctx->a_inv_cell);
        if (cx >= 0 && cx < ctx->a_nx && cy >= 0 && cy < ctx->a_ny && cz >= 0 && cz < ctx->a_nz) {
            int32_t cid = (cz * ctx->a_ny + cy) * ctx->a_nx + cx;
            int32_t t = ctx->arc_cell_off[cid];
            int32_t e = ctx->arc_cell_off[cid + 1];
            float qxf = (float)qx, qyf = (float)qy, qzf = (float)qz;
            float bd_f = (best_type != 0) ? ((float)best_d + 1e-3f) : 1e15f;
#if MSMS_ISA == 3
            const __m512 vqxf = _mm512_set1_ps(qxf), vqyf = _mm512_set1_ps(qyf), vqzf = _mm512_set1_ps(qzf);
            __m512 vbdf = _mm512_set1_ps(bd_f);
            for (; t + 16 <= e; t += 16) {
                unsigned m;
                if (best_type != 0) {
                    const int32_t *ap = ctx->arc_cell_idx + t;
                    __m256 lx, ly, lz, lr, hx, hy, hz, hr;
                    msms_load_t8_ps(ctx->a_bsph, ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6], ap[7], &lx, &ly, &lz, &lr);
                    msms_load_t8_ps(ctx->a_bsph, ap[8], ap[9], ap[10], ap[11], ap[12], ap[13], ap[14], ap[15], &hx, &hy, &hz, &hr);
                    __m512 dxf = _mm512_sub_ps(vqxf, _mm512_insertf32x8(_mm512_castps256_ps512(lx), hx, 1));
                    __m512 dyf = _mm512_sub_ps(vqyf, _mm512_insertf32x8(_mm512_castps256_ps512(ly), hy, 1));
                    __m512 dzf = _mm512_sub_ps(vqzf, _mm512_insertf32x8(_mm512_castps256_ps512(lz), hz, 1));
                    __m512 rbf = _mm512_insertf32x8(_mm512_castps256_ps512(lr), hr, 1);
                    __m512 d2f = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dxf, dxf), _mm512_mul_ps(dyf, dyf)), _mm512_mul_ps(dzf, dzf));
                    __m512 thr = _mm512_add_ps(vbdf, rbf);
                    m = (unsigned)_mm512_cmp_ps_mask(d2f, _mm512_mul_ps(thr, thr), _CMP_LE_OQ);
                    if (!m) continue;
                } else {
                    m = 0xFFFFu;
                }
                while (m) {
                    int lane = __builtin_ctz(m);
                    m &= m - 1u;
                    int32_t aid = ctx->arc_cell_idx[t + lane];
                    double dx = qx - ctx->a_mx[aid];
                    double dy = qy - ctx->a_my[aid];
                    double dz = qz - ctx->a_mz[aid];
                    double ua = dx * ctx->a_ax[aid] + dy * ctx->a_ay[aid] + dz * ctx->a_az[aid];
                    double ua2 = ua * ua;
                    if (ua2 > best_d2) continue;
                    double u1 = dx * ctx->a_e1x[aid] + dy * ctx->a_e1y[aid] + dz * ctx->a_e1z[aid];
                    double u2 = dx * ctx->a_e2x[aid] + dy * ctx->a_e2y[aid] + dz * ctx->a_e2z[aid];
                    double up = sqrt(u1 * u1 + u2 * u2);
                    double dr = up - ctx->a_rho[aid];
                    double d2 = ua2 + dr * dr;
                    if (up <= 1e-12) continue;
                    if (!(d2 < best_d2 || (d2 == best_d2 && best_type == 3))) continue;
                    int inside = 0;
                    double t0 = ctx->a_theta0[aid], t1 = ctx->a_theta1[aid];
                    if (t1 - t0 >= MSMS_TWO_PI - 1e-9) {
                        inside = 1;
                    } else {
                        double th = msms_atan2_pos(u2, u1);
                        if ((th >= t0 && th <= t1) || (th + MSMS_TWO_PI <= t1)) inside = 1;
                    }
                    if (inside) {
                        best_d2 = d2;
                        best_d = sqrt(d2);
                        best_type = 1;
                        best_slot = aid;
                        best_u1 = u1;
                        best_u2 = u2;
                        best_up = up;
                        bd_f = (float)best_d + 1e-3f;
                        vbdf = _mm512_set1_ps(bd_f);
                    }
                }
            }
#else
            const __m256 vqxf = _mm256_set1_ps(qxf), vqyf = _mm256_set1_ps(qyf), vqzf = _mm256_set1_ps(qzf);
            __m256 vbdf = _mm256_set1_ps(bd_f);
            for (; t + 8 <= e; t += 8) {
                unsigned m;
                if (best_type != 0) {
                    const int32_t *ap = ctx->arc_cell_idx + t;
                    __m256 vx, vy, vz, rbf;
                    msms_load_t8_ps(ctx->a_bsph, ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6], ap[7], &vx, &vy, &vz, &rbf);
                    __m256 dxf = _mm256_sub_ps(vqxf, vx);
                    __m256 dyf = _mm256_sub_ps(vqyf, vy);
                    __m256 dzf = _mm256_sub_ps(vqzf, vz);
                    __m256 d2f = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dxf, dxf), _mm256_mul_ps(dyf, dyf)), _mm256_mul_ps(dzf, dzf));
                    __m256 thr = _mm256_add_ps(vbdf, rbf);
                    m = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(d2f, _mm256_mul_ps(thr, thr), _CMP_LE_OQ));
                    if (!m) continue;
                } else {
                    m = 0xFFu;
                }
                while (m) {
                    int lane = __builtin_ctz(m);
                    m &= m - 1u;
                    int32_t aid = ctx->arc_cell_idx[t + lane];
                    double dx = qx - ctx->a_mx[aid];
                    double dy = qy - ctx->a_my[aid];
                    double dz = qz - ctx->a_mz[aid];
                    double ua = dx * ctx->a_ax[aid] + dy * ctx->a_ay[aid] + dz * ctx->a_az[aid];
                    double ua2 = ua * ua;
                    if (ua2 > best_d2) continue;
                    double u1 = dx * ctx->a_e1x[aid] + dy * ctx->a_e1y[aid] + dz * ctx->a_e1z[aid];
                    double u2 = dx * ctx->a_e2x[aid] + dy * ctx->a_e2y[aid] + dz * ctx->a_e2z[aid];
                    double up = sqrt(u1 * u1 + u2 * u2);
                    double dr = up - ctx->a_rho[aid];
                    double d2 = ua2 + dr * dr;
                    if (up <= 1e-12) continue;
                    if (!(d2 < best_d2 || (d2 == best_d2 && best_type == 3))) continue;
                    int inside = 0;
                    double t0 = ctx->a_theta0[aid], t1 = ctx->a_theta1[aid];
                    if (t1 - t0 >= MSMS_TWO_PI - 1e-9) {
                        inside = 1;
                    } else {
                        double th = msms_atan2_pos(u2, u1);
                        if ((th >= t0 && th <= t1) || (th + MSMS_TWO_PI <= t1)) inside = 1;
                    }
                    if (inside) {
                        best_d2 = d2;
                        best_d = sqrt(d2);
                        best_type = 1;
                        best_slot = aid;
                        best_u1 = u1;
                        best_u2 = u2;
                        best_up = up;
                        bd_f = (float)best_d + 1e-3f;
                        vbdf = _mm256_set1_ps(bd_f);
                    }
                }
            }
#endif
            for (; t < e; ++t) {
                int32_t aid = ctx->arc_cell_idx[t];
                if (best_type != 0) {
                    const float *sp = ctx->a_bsph + ((size_t)aid << 2);
                    float dxf = qxf - sp[0];
                    float dyf = qyf - sp[1];
                    float dzf = qzf - sp[2];
                    float thr = bd_f + sp[3];
                    if (dxf * dxf + dyf * dyf + dzf * dzf > thr * thr) continue;
                }
                double dx = qx - ctx->a_mx[aid];
                double dy = qy - ctx->a_my[aid];
                double dz = qz - ctx->a_mz[aid];
                double ua = dx * ctx->a_ax[aid] + dy * ctx->a_ay[aid] + dz * ctx->a_az[aid];
                double ua2 = ua * ua;
                if (ua2 > best_d2) continue;
                double u1 = dx * ctx->a_e1x[aid] + dy * ctx->a_e1y[aid] + dz * ctx->a_e1z[aid];
                double u2 = dx * ctx->a_e2x[aid] + dy * ctx->a_e2y[aid] + dz * ctx->a_e2z[aid];
                double up = sqrt(u1 * u1 + u2 * u2);
                double dr = up - ctx->a_rho[aid];
                double d2 = ua2 + dr * dr;
                if (up <= 1e-12) continue;
                if (!(d2 < best_d2 || (d2 == best_d2 && best_type == 3))) continue;
                int inside = 0;
                double t0 = ctx->a_theta0[aid], t1 = ctx->a_theta1[aid];
                if (t1 - t0 >= MSMS_TWO_PI - 1e-9) {
                    inside = 1;
                } else {
                    double th = msms_atan2_pos(u2, u1);
                    if ((th >= t0 && th <= t1) || (th + MSMS_TWO_PI <= t1)) inside = 1;
                }
                if (inside) {
                    best_d2 = d2;
                    best_d = sqrt(d2);
                    best_type = 1;
                    best_slot = aid;
                    best_u1 = u1;
                    best_u2 = u2;
                    best_up = up;
                    bd_f = (float)best_d + 1e-3f;
                }
            }
        }
    }

    if (best_type == 0) {
        out->phi = -ctx->rp;
        out->px = qx; out->py = qy; out->pz = qz;
        out->surf_type = 0;
        out->atom_idx = -1;
        return;
    }
    out->phi = ctx->rp - best_d;
    out->surf_type = best_type;
    if (!need_geom) {
        out->px = qx; out->py = qy; out->pz = qz;
        out->atom_idx = -1;
        return;
    }
    if (best_type == 3) {
        out->px = best_px; out->py = best_py; out->pz = best_pz;
        out->atom_idx = best_slot;
    } else if (best_type == 2) {
        out->px = ctx->p_px[best_slot];
        out->py = ctx->p_py[best_slot];
        out->pz = ctx->p_pz[best_slot];
        int32_t a0 = ctx->p_a0[best_slot];
        int32_t a1 = ctx->p_a1[best_slot];
        int32_t a2 = ctx->p_a2[best_slot];
        double d0 = sqrt((qx-ctx->ax[a0])*(qx-ctx->ax[a0]) + (qy-ctx->ay[a0])*(qy-ctx->ay[a0]) + (qz-ctx->az[a0])*(qz-ctx->az[a0])) - ctx->ar[a0];
        double d1 = sqrt((qx-ctx->ax[a1])*(qx-ctx->ax[a1]) + (qy-ctx->ay[a1])*(qy-ctx->ay[a1]) + (qz-ctx->az[a1])*(qz-ctx->az[a1])) - ctx->ar[a1];
        double d2a = sqrt((qx-ctx->ax[a2])*(qx-ctx->ax[a2]) + (qy-ctx->ay[a2])*(qy-ctx->ay[a2]) + (qz-ctx->az[a2])*(qz-ctx->az[a2])) - ctx->ar[a2];
        int32_t ba = a0; double dm = d0;
        if (d1 < dm) { dm = d1; ba = a1; }
        if (d2a < dm) { ba = a2; }
        out->atom_idx = ba;
    } else {
        int32_t aid = best_slot;
        double inv_up = ctx->a_rho[aid] / best_up;
        double c1 = best_u1 * inv_up;
        double c2 = best_u2 * inv_up;
        out->px = ctx->a_mx[aid] + c1 * ctx->a_e1x[aid] + c2 * ctx->a_e2x[aid];
        out->py = ctx->a_my[aid] + c1 * ctx->a_e1y[aid] + c2 * ctx->a_e2y[aid];
        out->pz = ctx->a_mz[aid] + c1 * ctx->a_e1z[aid] + c2 * ctx->a_e2z[aid];
        int32_t ai = ctx->a_atom_i[aid], aj = ctx->a_atom_j[aid];
        double di = sqrt((qx-ctx->ax[ai])*(qx-ctx->ax[ai]) + (qy-ctx->ay[ai])*(qy-ctx->ay[ai]) + (qz-ctx->az[ai])*(qz-ctx->az[ai])) - ctx->ar[ai];
        double dj = sqrt((qx-ctx->ax[aj])*(qx-ctx->ax[aj]) + (qy-ctx->ay[aj])*(qy-ctx->ay[aj]) + (qz-ctx->az[aj])*(qz-ctx->az[aj])) - ctx->ar[aj];
        out->atom_idx = (di <= dj) ? ai : aj;
    }
}

void FN_SDF_SOA(
    const MsmsSdfSoaContext *ctx,
    const double *qx,
    const double *qy,
    const double *qz,
    int32_t       lo,
    int32_t       hi,
    double       *out_phi
) {
    for (int32_t k = lo; k < hi; ++k) {
        MsmsSdfResult res;
        eval_sdf_soa_simd_full(ctx, qx[k], qy[k], qz[k], 0, &res);
        out_phi[k] = res.phi;
    }
}

void FN_PROJ_SOA(
    const MsmsSdfSoaContext *ctx,
    const double *v0x,
    const double *v0y,
    const double *v0z,
    double        max_disp,
    int32_t       lo,
    int32_t       hi,
    double       *out_vx,
    double       *out_vy,
    double       *out_vz,
    double       *out_nx,
    double       *out_ny,
    double       *out_nz,
    int32_t      *out_type,
    int32_t      *out_atom
) {
    double max_disp2 = max_disp * max_disp;
    for (int32_t k = lo; k < hi; ++k) {
        double ox0 = v0x[k], oy0 = v0y[k], oz0 = v0z[k];
        double vx = ox0, vy = oy0, vz = oz0;
        MsmsSdfResult res;
        res.phi = 0.0; res.px = vx; res.py = vy; res.pz = vz;
        res.surf_type = 3; res.atom_idx = 0;

        for (int iter = 0; iter < 2; ++iter) {
            eval_sdf_soa_simd_full(ctx, vx, vy, vz, 1, &res);
            if (res.surf_type == 0) break;

            double nvx = vx, nvy = vy, nvz = vz;
            if (res.surf_type == 3 && res.atom_idx >= 0) {
                int32_t ai = res.atom_idx;
                double dx = vx - ctx->ax[ai];
                double dy = vy - ctx->ay[ai];
                double dz = vz - ctx->az[ai];
                double d = sqrt(dx * dx + dy * dy + dz * dz);
                if (d > 1e-12) {
                    double s = ctx->ar[ai] / d;
                    nvx = ctx->ax[ai] + dx * s;
                    nvy = ctx->ay[ai] + dy * s;
                    nvz = ctx->az[ai] + dz * s;
                }
            } else {
                double dx = vx - res.px;
                double dy = vy - res.py;
                double dz = vz - res.pz;
                double d = sqrt(dx * dx + dy * dy + dz * dz);
                if (d > 1e-12) {
                    double s = ctx->rp / d;
                    nvx = res.px + dx * s;
                    nvy = res.py + dy * s;
                    nvz = res.pz + dz * s;
                }
            }
            double ddx = nvx - ox0, ddy = nvy - oy0, ddz = nvz - oz0;
            double disp2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (disp2 > max_disp2) {
                double sc = max_disp / sqrt(disp2);
                nvx = ox0 + ddx * sc;
                nvy = oy0 + ddy * sc;
                nvz = oz0 + ddz * sc;
            }
            vx = nvx; vy = nvy; vz = nvz;
        }

        double nx = 0.0, ny = 0.0, nz = 1.0;
        if (res.surf_type == 3 && res.atom_idx >= 0) {
            int32_t ai = res.atom_idx;
            double dx = vx - ctx->ax[ai];
            double dy = vy - ctx->ay[ai];
            double dz = vz - ctx->az[ai];
            double d = sqrt(dx * dx + dy * dy + dz * dz);
            if (d > 1e-12) { nx = dx / d; ny = dy / d; nz = dz / d; }
        } else if (res.surf_type != 0) {
            double dx = res.px - vx;
            double dy = res.py - vy;
            double dz = res.pz - vz;
            double d = sqrt(dx * dx + dy * dy + dz * dz);
            if (d > 1e-12) { nx = dx / d; ny = dy / d; nz = dz / d; }
        } else if (ctx->n_atoms > 0) {
            int32_t best_a = 0;
            double best_sd = 1e30;
            int32_t cx = (int32_t)floor((vx - ctx->e_ox) * ctx->e_inv_cell);
            int32_t cy = (int32_t)floor((vy - ctx->e_oy) * ctx->e_inv_cell);
            int32_t cz = (int32_t)floor((vz - ctx->e_oz) * ctx->e_inv_cell);
            int32_t x0 = (cx > 0) ? cx - 1 : 0;
            int32_t x1 = (cx + 1 < ctx->e_nx) ? cx + 1 : ctx->e_nx - 1;
            int32_t y0 = (cy > 0) ? cy - 1 : 0;
            int32_t y1 = (cy + 1 < ctx->e_ny) ? cy + 1 : ctx->e_ny - 1;
            int32_t z0 = (cz > 0) ? cz - 1 : 0;
            int32_t z1 = (cz + 1 < ctx->e_nz) ? cz + 1 : ctx->e_nz - 1;
            for (int32_t iz = z0; iz <= z1; ++iz)
                for (int32_t iy = y0; iy <= y1; ++iy)
                    for (int32_t ix = x0; ix <= x1; ++ix) {
                        int32_t cid = (iz * ctx->e_ny + iy) * ctx->e_nx + ix;
                        for (int32_t t = ctx->ea_cell_off[cid]; t < ctx->ea_cell_off[cid + 1]; ++t) {
                            int32_t ai = ctx->ea_orig[t];
                            double dx = vx - ctx->ea_x[t], dy = vy - ctx->ea_y[t], dz = vz - ctx->ea_z[t];
                            double sd = sqrt(dx*dx + dy*dy + dz*dz) - ctx->ar[ai];
                            if (sd < best_sd) { best_sd = sd; best_a = ai; }
                        }
                    }
            double dx = vx - ctx->ax[best_a], dy = vy - ctx->ay[best_a], dz = vz - ctx->az[best_a];
            double d = sqrt(dx*dx + dy*dy + dz*dz);
            if (d > 1e-12) { nx = dx / d; ny = dy / d; nz = dz / d; }
            res.atom_idx = best_a;
            res.surf_type = 3;
        }

        out_vx[k] = vx; out_vy[k] = vy; out_vz[k] = vz;
        out_nx[k] = nx; out_ny[k] = ny; out_nz[k] = nz;
        out_type[k] = res.surf_type;
        out_atom[k] = (res.atom_idx >= 0) ? res.atom_idx : 0;
    }
}
