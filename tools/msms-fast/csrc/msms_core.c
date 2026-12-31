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

static int32_t msms_find_neighbors_soa_scalar(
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
    int32_t total = 0;
    for (int32_t i = atom_lo; i < atom_hi; ++i) {
        if (buried[i]) {
            out_counts[i - atom_lo] = 0;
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

        for (int32_t iz = z0; iz <= z1; ++iz) {
            for (int32_t iy = y0; iy <= y1; ++iy) {
                int32_t row = (iz * ny + iy) * nx;
                for (int32_t ix = x0; ix <= x1; ++ix) {
                    int32_t cid = row + ix;
                    int32_t s = cell_off[cid];
                    int32_t e = cell_off[cid + 1];
                    for (int32_t t = s; t < e; ++t) {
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

int32_t msms_find_neighbors_soa_range(
    const double  *ax, const double *ay, const double *az, const double *ar_exp,
    const uint8_t *buried,
    const double  *ux, const double *uy, const double *uz, const double *ur_exp,
    const int32_t *uorig,
    const int32_t *cell_off,
    double ox, double oy, double oz, double inv_cell,
    int32_t nx, int32_t ny, int32_t nz,
    int32_t atom_lo, int32_t atom_hi,
    int32_t simd_mode,
    int32_t *out_counts,
    int32_t *out_nbrs,
    int32_t  out_cap
) {
    int32_t isa = msms_resolve_simd(simd_mode);
    if (isa == MSMS_SIMD_AVX512) {
        return msms_find_neighbors_soa_avx512(ax, ay, az, ar_exp, buried, ux, uy, uz, ur_exp, uorig,
            cell_off, ox, oy, oz, inv_cell, nx, ny, nz, atom_lo, atom_hi, out_counts, out_nbrs, out_cap);
    } else if (isa == MSMS_SIMD_AVX2) {
        return msms_find_neighbors_soa_avx2(ax, ay, az, ar_exp, buried, ux, uy, uz, ur_exp, uorig,
            cell_off, ox, oy, oz, inv_cell, nx, ny, nz, atom_lo, atom_hi, out_counts, out_nbrs, out_cap);
    }
    return msms_find_neighbors_soa_scalar(ax, ay, az, ar_exp, buried, ux, uy, uz, ur_exp, uorig,
        cell_off, ox, oy, oz, inv_cell, nx, ny, nz, atom_lo, atom_hi, out_counts, out_nbrs, out_cap);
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
    const double  *atom_xyzr,
    const int32_t *nbr_off,
    const int32_t *nbr_idx,
    int32_t        simd_mode,
    MsmsExposedArc *out_arcs,
    int32_t         out_cap
) {
    int32_t isa = msms_resolve_simd(simd_mode);
    if (isa == MSMS_SIMD_AVX512) {
        return msms_eval_pairs_compact_avx512(
            pair_i, pair_j, pair_lo, pair_hi,
            ax, ay, az, ar_exp, atom_xyzr, nbr_off, nbr_idx, out_arcs, out_cap);
    } else if (isa == MSMS_SIMD_AVX2) {
        return msms_eval_pairs_compact_avx2(
            pair_i, pair_j, pair_lo, pair_hi,
            ax, ay, az, ar_exp, atom_xyzr, nbr_off, nbr_idx, out_arcs, out_cap);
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

/* Scalar SoA SDF evaluation (exact IEEE-754 parity with SIMD SoA and AoS). */
static inline void eval_sdf_soa_scalar_full(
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

    /* 1. Probes (cell-ordered SoA). */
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
                double dz_min2 = msms_cell_min_d2_1d(qz, zlo, zlo + p_cell);
                if (dz_min2 >= best_d2) continue;
                for (int32_t iy = y0; iy <= y1; ++iy) {
                    double ylo = ctx->p_oy + (double)iy * p_cell;
                    double dyz_min2 = dz_min2 + msms_cell_min_d2_1d(qy, ylo, ylo + p_cell);
                    if (dyz_min2 >= best_d2) continue;
                    int32_t row = (iz * ctx->p_ny + iy) * ctx->p_nx;
                    for (int32_t ix = x0; ix <= x1; ++ix) {
                        double xlo = ctx->p_ox + (double)ix * p_cell;
                        if (dyz_min2 + msms_cell_min_d2_1d(qx, xlo, xlo + p_cell) >= best_d2) continue;
                        int32_t cid = row + ix;
                        int32_t s = ctx->probe_cell_off[cid];
                        int32_t e = ctx->probe_cell_off[cid + 1];
                        for (int32_t t = s; t < e; ++t) {
                            double dx = qx - ctx->p_px[t];
                            double dy = qy - ctx->p_py[t];
                            double dz = qz - ctx->p_pz[t];
                            double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_type = 2;
                                best_slot = t;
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

    /* 2. Exposed contact patches FIRST (cell-AABB pruned, contiguous SoA) to tighten
     * best_d to <= rp on contact voxels BEFORE scanning toric arcs! */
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
            for (int32_t iz = z0; iz <= z1; ++iz) {
                double zlo = ctx->e_oz + (double)iz * e_cell;
                double dz_min2 = msms_cell_min_d2_1d(qz, zlo, zlo + e_cell);
                if (dz_min2 >= max_r2) continue;
                for (int32_t iy = y0; iy <= y1; ++iy) {
                    double ylo = ctx->e_oy + (double)iy * e_cell;
                    double dyz_min2 = dz_min2 + msms_cell_min_d2_1d(qy, ylo, ylo + e_cell);
                    if (dyz_min2 >= max_r2) continue;
                    int32_t row = (iz * ctx->e_ny + iy) * ctx->e_nx;
                    for (int32_t ix = x0; ix <= x1; ++ix) {
                        double xlo = ctx->e_ox + (double)ix * e_cell;
                        if (dyz_min2 + msms_cell_min_d2_1d(qx, xlo, xlo + e_cell) >= max_r2) continue;
                        int32_t cid = row + ix;
                        int32_t s = ctx->ea_cell_off[cid];
                        int32_t e = ctx->ea_cell_off[cid + 1];
                        for (int32_t t = s; t < e; ++t) {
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
                            int32_t ns = ctx->nbr_off[i], ne = ctx->nbr_off[i + 1];
                            for (int32_t ni = ns; ni < ne; ++ni) {
                                const double *am = ctx->atom_xyzt + ((size_t)ctx->nbr_idx[ni] << 2);
                                double mx = pcx - am[0];
                                double my = pcy - am[1];
                                double mz = pcz - am[2];
                                if (mx * mx + my * my + mz * mz < am[3]) {
                                    valid = 0;
                                    break;
                                }
                            }
                            if (valid) {
                                best_d2 = dc2;
                                best_d = dc;
                                best_px = pcx; best_py = pcy; best_pz = pcz;
                                best_type = 3;
                                best_slot = i;
                            }
                        }
                    }
                }
            }
        }
    }

    /* 3. Exposed toric arcs in local arc cell (with conservative f32 sphere prefilter
     * and exact tie-breaking preserving 1->2->3 semantics: arc beats contact on exact tie). */
    if (ctx->a_nx > 0) {
        int32_t cx = (int32_t)floor((qx - ctx->a_ox) * ctx->a_inv_cell);
        int32_t cy = (int32_t)floor((qy - ctx->a_oy) * ctx->a_inv_cell);
        int32_t cz = (int32_t)floor((qz - ctx->a_oz) * ctx->a_inv_cell);
        if (cx >= 0 && cx < ctx->a_nx && cy >= 0 && cy < ctx->a_ny && cz >= 0 && cz < ctx->a_nz) {
            int32_t cid = (cz * ctx->a_ny + cy) * ctx->a_nx + cx;
            int32_t s = ctx->arc_cell_off[cid];
            int32_t e = ctx->arc_cell_off[cid + 1];
            float qxf = (float)qx, qyf = (float)qy, qzf = (float)qz;
            float bd_f = (best_type != 0) ? ((float)best_d + 1e-3f) : 1e15f;
            for (int32_t t = s; t < e; ++t) {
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
                    if ((th >= t0 && th <= t1) || (th + MSMS_TWO_PI <= t1)) {
                        inside = 1;
                    }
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

void msms_eval_sdf_soa_range(
    const MsmsSdfSoaContext *ctx,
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
        msms_eval_sdf_soa_avx512(ctx, qx, qy, qz, lo, hi, out_phi);
    } else if (isa == MSMS_SIMD_AVX2) {
        msms_eval_sdf_soa_avx2(ctx, qx, qy, qz, lo, hi, out_phi);
    } else {
        for (int32_t k = lo; k < hi; ++k) {
            MsmsSdfResult res;
            eval_sdf_soa_scalar_full(ctx, qx[k], qy[k], qz[k], 0, &res);
            out_phi[k] = res.phi;
        }
    }
}

static void msms_project_vertices_soa_scalar(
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
            eval_sdf_soa_scalar_full(ctx, vx, vy, vz, 1, &res);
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

void msms_project_vertices_soa_range(
    const MsmsSdfSoaContext *ctx,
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
    int32_t isa = msms_resolve_simd(simd_mode);
    if (isa == MSMS_SIMD_AVX512) {
        msms_project_vertices_soa_avx512(ctx, v0x, v0y, v0z, max_disp, lo, hi,
            out_vx, out_vy, out_vz, out_nx, out_ny, out_nz, out_type, out_atom);
    } else if (isa == MSMS_SIMD_AVX2) {
        msms_project_vertices_soa_avx2(ctx, v0x, v0y, v0z, max_disp, lo, hi,
            out_vx, out_vy, out_vz, out_nx, out_ny, out_nz, out_type, out_atom);
    } else {
        msms_project_vertices_soa_scalar(ctx, v0x, v0y, v0z, max_disp, lo, hi,
            out_vx, out_vy, out_vz, out_nx, out_ny, out_nz, out_type, out_atom);
    }
}
