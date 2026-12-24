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
#define FN_NBR msms_find_neighbors_avx512
#define FN_SDF msms_eval_sdf_avx512
#else
#define FN_NBR msms_find_neighbors_avx2
#define FN_SDF msms_eval_sdf_avx2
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
        out_counts[i - atom_lo] = cnt;
    }
}

/* Vectorized probe-distance + contact-validity inner loops inside exact SDF evaluation. */
static inline double eval_sdf_one_simd(const MsmsSdfContext *ctx, double qx, double qy, double qz) {
    double best_d2 = 1e30;
    int32_t found = 0;

    /* 1. Concave valid probes (vectorized 4-wide / 8-wide squared-distance check). */
    if (ctx->p_nx > 0) {
        int32_t cx = (int32_t)floor((qx - ctx->p_ox) * ctx->p_inv_cell);
        int32_t cy = (int32_t)floor((qy - ctx->p_oy) * ctx->p_inv_cell);
        int32_t cz = (int32_t)floor((qz - ctx->p_oz) * ctx->p_inv_cell);
        if (cx >= -1 && cx <= ctx->p_nx && cy >= -1 && cy <= ctx->p_ny && cz >= -1 && cz <= ctx->p_nz) {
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
                for (int32_t iy = y0; iy <= y1; ++iy) {
                    int32_t row = (iz * ctx->p_ny + iy) * ctx->p_nx;
                    for (int32_t ix = x0; ix <= x1; ++ix) {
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
                            if (m < best_d2) { best_d2 = m; found = 1; }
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
                                if (tmp[u] < best_d2) { best_d2 = tmp[u]; found = 1; }
                            }
                        }
#endif
                        for (; t < e; ++t) {
                            const MsmsProbeGeom *pr = &ctx->probes[ctx->probe_cell_idx[t]];
                            double dx = qx - pr->px, dy = qy - pr->py, dz = qz - pr->pz;
                            double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < best_d2) { best_d2 = d2; found = 1; }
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
                if (ua * ua >= best_d2) continue;
                double u1 = dx * ag->e1x + dy * ag->e1y + dz * ag->e1z;
                double u2 = dx * ag->e2x + dy * ag->e2y + dz * ag->e2z;
                double up = sqrt(u1 * u1 + u2 * u2);
                double dr = up - ag->rho;
                double d2 = ua * ua + dr * dr;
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
                if (inside) { best_d2 = d2; found = 1; }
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
                            if (valid) { best_d2 = dc2; found = 1; }
                        }
                    }
                }
            }
        }
    }

    return found ? (ctx->rp - sqrt(best_d2)) : -ctx->rp;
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
