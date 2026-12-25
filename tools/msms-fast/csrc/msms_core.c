#include "msms_core.h"
#include <math.h>
#include <stdlib.h>

#if defined(__x86_64__) || defined(_M_X64)
static int msms_cpu_has_avx2(void) {
    return __builtin_cpu_supports("avx2") ? 1 : 0;
}
static int msms_cpu_has_avx512(void) {
    return (__builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vl") &&
            __builtin_cpu_supports("avx512dq")) ? 1 : 0;
}
#else
static int msms_cpu_has_avx2(void) { return 0; }
static int msms_cpu_has_avx512(void) { return 0; }
#endif

int32_t msms_detect_simd(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
#endif
    if (msms_cpu_has_avx512()) return MSMS_SIMD_AVX512;
    if (msms_cpu_has_avx2())   return MSMS_SIMD_AVX2;
    return MSMS_SIMD_SCALAR;
}

int32_t msms_resolve_simd(int32_t requested) {
    int32_t best = msms_detect_simd();
    if (requested == MSMS_SIMD_SCALAR) return MSMS_SIMD_SCALAR;
    if (requested == MSMS_SIMD_AVX2)   return (best >= MSMS_SIMD_AVX2) ? MSMS_SIMD_AVX2 : MSMS_SIMD_SCALAR;
    if (requested == MSMS_SIMD_AVX512) return (best >= MSMS_SIMD_AVX512) ? MSMS_SIMD_AVX512 : best;
    return best;
}

static void msms_find_neighbors_scalar(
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
    for (int32_t i = atom_lo; i < atom_hi; ++i) {
        if (buried[i]) {
            if (out_counts) out_counts[i - atom_lo] = 0;
            continue;
        }
        double xi = ax[i], yi = ay[i], zi = az[i], ri = ar_exp[i];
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
                    for (int32_t t = s; t < e; ++t) {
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

void msms_find_neighbors_range(
    const double  *ax, const double *ay, const double *az, const double *ar_exp,
    const uint8_t *buried,
    const int32_t *cell_off, const int32_t *cell_idx,
    double ox, double oy, double oz, double inv_cell,
    int32_t nx, int32_t ny, int32_t nz,
    int32_t atom_lo, int32_t atom_hi,
    int32_t simd_mode,
    int32_t *out_counts,
    int32_t *out_nbrs,
    const int32_t *write_off
) {
    int32_t isa = msms_resolve_simd(simd_mode);
    if (isa == MSMS_SIMD_AVX512) {
        msms_find_neighbors_avx512(ax, ay, az, ar_exp, buried, cell_off, cell_idx,
            ox, oy, oz, inv_cell, nx, ny, nz, atom_lo, atom_hi, out_counts, out_nbrs, write_off);
    } else if (isa == MSMS_SIMD_AVX2) {
        msms_find_neighbors_avx2(ax, ay, az, ar_exp, buried, cell_off, cell_idx,
            ox, oy, oz, inv_cell, nx, ny, nz, atom_lo, atom_hi, out_counts, out_nbrs, write_off);
    } else {
        msms_find_neighbors_scalar(ax, ay, az, ar_exp, buried, cell_off, cell_idx,
            ox, oy, oz, inv_cell, nx, ny, nz, atom_lo, atom_hi, out_counts, out_nbrs, write_off);
    }
}

int32_t msms_eval_pairs_compact(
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
    int32_t isa = msms_resolve_simd(MSMS_SIMD_AUTO);
    if (isa == MSMS_SIMD_AVX512) {
        return msms_eval_pairs_compact_avx512(
            pair_i, pair_j, pair_lo, pair_hi,
            ax, ay, az, ar_exp, nbr_off, nbr_idx, out_arcs, out_cap);
    } else if (isa == MSMS_SIMD_AVX2) {
        return msms_eval_pairs_compact_avx2(
            pair_i, pair_j, pair_lo, pair_hi,
            ax, ay, az, ar_exp, nbr_off, nbr_idx, out_arcs, out_cap);
    }
    MsmsExposedArc tmp[MSMS_MAX_ARCS_PER_PAIR];
    int32_t total = 0;
    for (int32_t p = pair_lo; p < pair_hi; ++p) {
        int n = msms_compute_pair_arcs(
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

void msms_eval_pairs_range(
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
    int32_t        simd_mode,
    int32_t       *out_counts,
    MsmsExposedArc *out_arcs
) {
    (void)simd_mode;
    for (int32_t p = pair_lo; p < pair_hi; ++p) {
        int32_t rel = p - pair_lo;
        out_counts[rel] = msms_compute_pair_arcs(
            pair_i[p], pair_j[p],
            ax, ay, az, ar_exp, nbr_off, nbr_idx,
            out_arcs + (int64_t)rel * MSMS_MAX_ARCS_PER_PAIR
        );
    }
}

static void msms_eval_sdf_scalar(
    const MsmsSdfContext *ctx,
    const double *qx,
    const double *qy,
    const double *qz,
    int32_t       lo,
    int32_t       hi,
    double       *out_phi
) {
    for (int32_t k = lo; k < hi; ++k) {
        MsmsSdfResult res;
        msms_eval_sdf_point(
            qx[k], qy[k], qz[k], ctx->rp,
            ctx->probes, ctx->probe_cell_off, ctx->probe_cell_idx,
            ctx->p_ox, ctx->p_oy, ctx->p_oz, ctx->p_inv_cell, ctx->p_nx, ctx->p_ny, ctx->p_nz,
            ctx->arcs, ctx->arc_cell_off, ctx->arc_cell_idx,
            ctx->a_ox, ctx->a_oy, ctx->a_oz, ctx->a_inv_cell, ctx->a_nx, ctx->a_ny, ctx->a_nz,
            ctx->ea_cell_off, ctx->ea_cell_idx,
            ctx->e_ox, ctx->e_oy, ctx->e_oz, ctx->e_inv_cell, ctx->e_nx, ctx->e_ny, ctx->e_nz,
            ctx->ax, ctx->ay, ctx->az, ctx->ar, ctx->ar_exp,
            ctx->nbr_off, ctx->nbr_idx,
            &res
        );
        out_phi[k] = res.phi;
    }
}

void msms_eval_sdf_range(
    const MsmsSdfContext *ctx,
    const double *qx,
    const double *qy,
    const double *qz,
    int32_t       lo,
    int32_t       hi,
    int32_t       simd_mode,
    double       *out_phi
) {
    int32_t isa = msms_resolve_simd(simd_mode);
    if (isa == MSMS_SIMD_AVX512) {
        msms_eval_sdf_avx512(ctx, qx, qy, qz, lo, hi, out_phi);
    } else if (isa == MSMS_SIMD_AVX2) {
        msms_eval_sdf_avx2(ctx, qx, qy, qz, lo, hi, out_phi);
    } else {
        msms_eval_sdf_scalar(ctx, qx, qy, qz, lo, hi, out_phi);
    }
}

void msms_project_vertices_range(
    const MsmsSdfContext *ctx,
    const double *v0x,
    const double *v0y,
    const double *v0z,
    double        max_disp,
    int32_t       lo,
    int32_t       hi,
    int32_t       simd_mode,
    double       *out_vx,
    double       *out_vy,
    double       *out_vz,
    double       *out_nx,
    double       *out_ny,
    double       *out_nz,
    int32_t      *out_type,
    int32_t      *out_atom
) {
    (void)simd_mode;
    double max_disp2 = max_disp * max_disp;
    for (int32_t k = lo; k < hi; ++k) {
        double vx = v0x[k], vy = v0y[k], vz = v0z[k];
        MsmsSdfResult res;
        res.phi = 0.0; res.px = vx; res.py = vy; res.pz = vz;
        res.surf_type = 3; res.atom_idx = 0;

        /* 2 iterations of exact analytical projection onto phi_SES = 0. */
        for (int iter = 0; iter < 2; ++iter) {
            msms_eval_sdf_point(
                vx, vy, vz, ctx->rp,
                ctx->probes, ctx->probe_cell_off, ctx->probe_cell_idx,
                ctx->p_ox, ctx->p_oy, ctx->p_oz, ctx->p_inv_cell, ctx->p_nx, ctx->p_ny, ctx->p_nz,
                ctx->arcs, ctx->arc_cell_off, ctx->arc_cell_idx,
                ctx->a_ox, ctx->a_oy, ctx->a_oz, ctx->a_inv_cell, ctx->a_nx, ctx->a_ny, ctx->a_nz,
                ctx->ea_cell_off, ctx->ea_cell_idx,
                ctx->e_ox, ctx->e_oy, ctx->e_oz, ctx->e_inv_cell, ctx->e_nx, ctx->e_ny, ctx->e_nz,
                ctx->ax, ctx->ay, ctx->az, ctx->ar, ctx->ar_exp,
                ctx->nbr_off, ctx->nbr_idx,
                &res
            );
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
            /* Clamp displacement to preserve watertight non-folding quad topology. */
            double ddx = nvx - v0x[k], ddy = nvy - v0y[k], ddz = nvz - v0z[k];
            double disp2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (disp2 > max_disp2) {
                double sc = max_disp / sqrt(disp2);
                nvx = v0x[k] + ddx * sc;
                nvy = v0y[k] + ddy * sc;
                nvz = v0z[k] + ddz * sc;
            }
            vx = nvx; vy = nvy; vz = nvz;
        }

        /* Compute exact analytical outward unit normal at final vertex. */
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
            /* Fallback: nearest atom outward normal if vertex fell just inside vdW. */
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
                            int32_t ai = ctx->ea_cell_idx[t];
                            double dx = vx - ctx->ax[ai], dy = vy - ctx->ay[ai], dz = vz - ctx->az[ai];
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
