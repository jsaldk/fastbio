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
#define FN_NBR   msms_find_neighbors_avx512
#define FN_SDF   msms_eval_sdf_avx512
#define FN_PAIRS msms_eval_pairs_compact_avx512
#else
#define FN_NBR   msms_find_neighbors_avx2
#define FN_SDF   msms_eval_sdf_avx2
#define FN_PAIRS msms_eval_pairs_compact_avx2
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

/* SIMD-accelerated pair-arc prefilter: 4-wide AVX2 / 8-wide AVX-512 sqrt-free
 * and division-free full-coverage early exit + blocker compaction, followed by
 * strict IEEE-754 exact arc decomposition on the surviving active blockers.
 * Zero aligned ZMM loads/stores. */
static inline int eval_pair_arcs_simd(
    int32_t i,
    int32_t j,
    const double  *x,
    const double  *y,
    const double  *z,
    const double  *r_exp,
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

#define MSMS_ADD_BLOCKER(k_val, u1_val, u2_val, w2_val, rk_val) do { \
    double _up = sqrt((u1_val) * (u1_val) + (u2_val) * (u2_val)); \
    double _rhs = (w2_val) + rho2 - (rk_val) * (rk_val); \
    if (_up <= 1e-11) { \
        if (_rhs < 0.0) return 0; \
    } else { \
        double _gamma = _rhs / (two_rho * _up); \
        if (_gamma <= -1.0 + 1e-12) return 0; \
        if (_gamma < 1.0 - 1e-12) { \
            double _delta = msms_acos(_gamma); \
            double _tk = msms_atan2_pos((u2_val), (u1_val)); \
            double _a = _tk - _delta; \
            double _b = _tk + _delta; \
            if (_a < 0.0) { \
                double _a2 = _a + MSMS_TWO_PI; \
                int _hi0 = (int)floor(_b * inv_sec); \
                if (_hi0 > 0) cov_mask |= (_hi0 >= 64) ? ~0ULL : ((1ULL << _hi0) - 1ULL); \
                int _lo1 = (int)ceil(_a2 * inv_sec); \
                if (_lo1 < 64) cov_mask |= (_lo1 <= 0) ? ~0ULL : ~((1ULL << _lo1) - 1ULL); \
                if (cov_mask == ~0ULL) return 0; \
                if (nb + 2 <= 256) { \
                    blo[nb] = 0.0; bhi[nb] = _b;          klo[nb] = (k_val); khi[nb] = (k_val); nb++; \
                    blo[nb] = _a2; bhi[nb] = MSMS_TWO_PI; klo[nb] = (k_val); khi[nb] = (k_val); nb++; \
                } \
            } else if (_b > MSMS_TWO_PI) { \
                double _b2 = _b - MSMS_TWO_PI; \
                int _lo0 = (int)ceil(_a * inv_sec); \
                if (_lo0 < 64) cov_mask |= (_lo0 <= 0) ? ~0ULL : ~((1ULL << _lo0) - 1ULL); \
                int _hi1 = (int)floor(_b2 * inv_sec); \
                if (_hi1 > 0) cov_mask |= (_hi1 >= 64) ? ~0ULL : ((1ULL << _hi1) - 1ULL); \
                if (cov_mask == ~0ULL) return 0; \
                if (nb + 2 <= 256) { \
                    blo[nb] = _a;  bhi[nb] = MSMS_TWO_PI; klo[nb] = (k_val); khi[nb] = (k_val); nb++; \
                    blo[nb] = 0.0; bhi[nb] = _b2;         klo[nb] = (k_val); khi[nb] = (k_val); nb++; \
                } \
            } else { \
                int _lo0 = (int)ceil(_a * inv_sec); \
                int _hi0 = (int)floor(_b * inv_sec); \
                if (_hi0 > _lo0 && _lo0 < 64 && _hi0 > 0) { \
                    int _l = (_lo0 < 0) ? 0 : _lo0; \
                    int _h = (_hi0 > 64) ? 64 : _hi0; \
                    cov_mask |= (_h == 64) ? (~0ULL << _l) : (((1ULL << _h) - 1ULL) & ~((1ULL << _l) - 1ULL)); \
                    if (cov_mask == ~0ULL) return 0; \
                } \
                if (nb + 1 <= 256) { \
                    blo[nb] = _a; bhi[nb] = _b; klo[nb] = (k_val); khi[nb] = (k_val); nb++; \
                } \
            } \
        } \
    } \
} while (0)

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
        __m512d dx = _mm512_sub_pd(_mm512_set_pd(x[k7],x[k6],x[k5],x[k4],x[k3],x[k2],x[k1],x[k0]), vmx);
        __m512d dy = _mm512_sub_pd(_mm512_set_pd(y[k7],y[k6],y[k5],y[k4],y[k3],y[k2],y[k1],y[k0]), vmy);
        __m512d dz = _mm512_sub_pd(_mm512_set_pd(z[k7],z[k6],z[k5],z[k4],z[k3],z[k2],z[k1],z[k0]), vmz);
        __m512d rk = _mm512_set_pd(r_exp[k7],r_exp[k6],r_exp[k5],r_exp[k4],r_exp[k3],r_exp[k2],r_exp[k1],r_exp[k0]);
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
                MSMS_ADD_BLOCKER(k, su1[lane], su2[lane], sw2[lane], srk[lane]);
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
        __m256d dx = _mm256_sub_pd(_mm256_set_pd(x[k3],x[k2],x[k1],x[k0]), vmx);
        __m256d dy = _mm256_sub_pd(_mm256_set_pd(y[k3],y[k2],y[k1],y[k0]), vmy);
        __m256d dz = _mm256_sub_pd(_mm256_set_pd(z[k3],z[k2],z[k1],z[k0]), vmz);
        __m256d rk = _mm256_set_pd(r_exp[k3],r_exp[k2],r_exp[k1],r_exp[k0]);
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
                MSMS_ADD_BLOCKER(k, su1[lane], su2[lane], sw2[lane], srk[lane]);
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
        MSMS_ADD_BLOCKER(k, u1, u2, w2, rk);
    }

#undef MSMS_ADD_BLOCKER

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
        while (b >= 0 && (blo[b] > la || (blo[b] == la && bhi[b] < ha))) {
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
            ax, ay, az, ar_exp, nbr_off, nbr_idx,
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
