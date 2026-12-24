/*
 * Clean-room MIT CUDA 13 / CUDA 12 backend for msms-fast.
 * Compiled with --fmad=false -prec-div=true -prec-sqrt=true -ftz=false
 * and shares csrc/msms_geom.h verbatim for 100% bit-exact CPU/GPU parity.
 */

#include "msms_cuda.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char *buf, int32_t cap, const char *msg) {
    if (buf && cap > 0) {
        snprintf(buf, (size_t)cap, "%s", msg ? msg : "unknown error");
    }
}

static void log_vram_if_enabled(const char *tag, size_t bytes_alloc) {
    const char *env = getenv("MSMS_VRAM_LOG");
    if (env && env[0] == '1') {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        double used_mib = (double)(total_b - free_b) / (1024.0 * 1024.0);
        double alloc_mib = (double)bytes_alloc / (1024.0 * 1024.0);
        fprintf(stderr, "[msms-cuda %s] alloc=%.2f MiB device_used=%.2f MiB\n",
                tag, alloc_mib, used_mib);
    }
}

#define CU_CHK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        set_err(err_buf, err_cap, cudaGetErrorString(_e)); \
        goto fail; \
    } \
} while (0)

__global__ void k_count_pair_arcs(
    int32_t n_pairs,
    const int32_t *pair_i,
    const int32_t *pair_j,
    const double  *ax,
    const double  *ay,
    const double  *az,
    const double  *ar_exp,
    const int32_t *nbr_off,
    const int32_t *nbr_idx,
    int32_t       *out_counts
) {
    int32_t p = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= n_pairs) return;
    MsmsExposedArc tmp[MSMS_MAX_ARCS_PER_PAIR];
    out_counts[p] = msms_compute_pair_arcs(
        pair_i[p], pair_j[p], ax, ay, az, ar_exp, nbr_off, nbr_idx, tmp);
}

__global__ void k_write_pair_arcs(
    int32_t n_pairs,
    const int32_t *pair_i,
    const int32_t *pair_j,
    const double  *ax,
    const double  *ay,
    const double  *az,
    const double  *ar_exp,
    const int32_t *nbr_off,
    const int32_t *nbr_idx,
    const int32_t *counts,
    const int32_t *offsets,
    MsmsExposedArc *out_arcs
) {
    int32_t p = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= n_pairs) return;
    if (counts[p] <= 0) return;
    MsmsExposedArc tmp[MSMS_MAX_ARCS_PER_PAIR];
    int n = msms_compute_pair_arcs(
        pair_i[p], pair_j[p], ax, ay, az, ar_exp, nbr_off, nbr_idx, tmp);
    int32_t off = offsets[p];
    for (int k = 0; k < n; ++k) {
        out_arcs[off + k] = tmp[k];
    }
}

struct DevSdfView {
    int32_t n_atoms;
    const double  *ax, *ay, *az, *ar, *ar_exp;
    const int32_t *nbr_off, *nbr_idx;
    double rp;

    const MsmsProbeGeom *probes;
    const int32_t *probe_cell_off, *probe_cell_idx;
    double p_ox, p_oy, p_oz, p_inv_cell;
    int32_t p_nx, p_ny, p_nz;

    const MsmsArcGeom *arcs;
    const int32_t *arc_cell_off, *arc_cell_idx;
    double a_ox, a_oy, a_oz, a_inv_cell;
    int32_t a_nx, a_ny, a_nz;

    const int32_t *ea_cell_off, *ea_cell_idx;
    double e_ox, e_oy, e_oz, e_inv_cell;
    int32_t e_nx, e_ny, e_nz;
};

__global__ void k_eval_sdf(
    DevSdfView v,
    int32_t n_pts,
    const double *qx,
    const double *qy,
    const double *qz,
    double *out_phi
) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= n_pts) return;
    MsmsSdfResult res;
    msms_eval_sdf_point(
        qx[k], qy[k], qz[k], v.rp,
        v.probes, v.probe_cell_off, v.probe_cell_idx,
        v.p_ox, v.p_oy, v.p_oz, v.p_inv_cell, v.p_nx, v.p_ny, v.p_nz,
        v.arcs, v.arc_cell_off, v.arc_cell_idx,
        v.a_ox, v.a_oy, v.a_oz, v.a_inv_cell, v.a_nx, v.a_ny, v.a_nz,
        v.ea_cell_off, v.ea_cell_idx,
        v.e_ox, v.e_oy, v.e_oz, v.e_inv_cell, v.e_nx, v.e_ny, v.e_nz,
        v.ax, v.ay, v.az, v.ar, v.ar_exp,
        v.nbr_off, v.nbr_idx,
        &res
    );
    out_phi[k] = res.phi;
}

__global__ void k_project_vertices(
    DevSdfView v,
    int32_t n_verts,
    const double *v0x,
    const double *v0y,
    const double *v0z,
    double max_disp,
    double *out_vx,
    double *out_vy,
    double *out_vz,
    double *out_nx,
    double *out_ny,
    double *out_nz,
    int32_t *out_type,
    int32_t *out_atom
) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= n_verts) return;

    double max_disp2 = max_disp * max_disp;
    double vx = v0x[k], vy = v0y[k], vz = v0z[k];
    MsmsSdfResult res;
    res.phi = 0.0; res.px = vx; res.py = vy; res.pz = vz;
    res.surf_type = 3; res.atom_idx = 0;

    for (int iter = 0; iter < 2; ++iter) {
        msms_eval_sdf_point(
            vx, vy, vz, v.rp,
            v.probes, v.probe_cell_off, v.probe_cell_idx,
            v.p_ox, v.p_oy, v.p_oz, v.p_inv_cell, v.p_nx, v.p_ny, v.p_nz,
            v.arcs, v.arc_cell_off, v.arc_cell_idx,
            v.a_ox, v.a_oy, v.a_oz, v.a_inv_cell, v.a_nx, v.a_ny, v.a_nz,
            v.ea_cell_off, v.ea_cell_idx,
            v.e_ox, v.e_oy, v.e_oz, v.e_inv_cell, v.e_nx, v.e_ny, v.e_nz,
            v.ax, v.ay, v.az, v.ar, v.ar_exp,
            v.nbr_off, v.nbr_idx,
            &res
        );
        if (res.surf_type == 0) break;

        double nvx = vx, nvy = vy, nvz = vz;
        if (res.surf_type == 3 && res.atom_idx >= 0) {
            int32_t ai = res.atom_idx;
            double dx = vx - v.ax[ai];
            double dy = vy - v.ay[ai];
            double dz = vz - v.az[ai];
            double d = sqrt(dx * dx + dy * dy + dz * dz);
            if (d > 1e-12) {
                double s = v.ar[ai] / d;
                nvx = v.ax[ai] + dx * s;
                nvy = v.ay[ai] + dy * s;
                nvz = v.az[ai] + dz * s;
            }
        } else {
            double dx = vx - res.px;
            double dy = vy - res.py;
            double dz = vz - res.pz;
            double d = sqrt(dx * dx + dy * dy + dz * dz);
            if (d > 1e-12) {
                double s = v.rp / d;
                nvx = res.px + dx * s;
                nvy = res.py + dy * s;
                nvz = res.pz + dz * s;
            }
        }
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

    double nx = 0.0, ny = 0.0, nz = 1.0;
    if (res.surf_type == 3 && res.atom_idx >= 0) {
        int32_t ai = res.atom_idx;
        double dx = vx - v.ax[ai];
        double dy = vy - v.ay[ai];
        double dz = vz - v.az[ai];
        double d = sqrt(dx * dx + dy * dy + dz * dz);
        if (d > 1e-12) { nx = dx / d; ny = dy / d; nz = dz / d; }
    } else if (res.surf_type != 0) {
        double dx = res.px - vx;
        double dy = res.py - vy;
        double dz = res.pz - vz;
        double d = sqrt(dx * dx + dy * dy + dz * dz);
        if (d > 1e-12) { nx = dx / d; ny = dy / d; nz = dz / d; }
    } else if (v.n_atoms > 0) {
        int32_t best_a = 0;
        double best_sd = 1e30;
        int32_t cx = (int32_t)floor((vx - v.e_ox) * v.e_inv_cell);
        int32_t cy = (int32_t)floor((vy - v.e_oy) * v.e_inv_cell);
        int32_t cz = (int32_t)floor((vz - v.e_oz) * v.e_inv_cell);
        int32_t x0 = (cx > 0) ? cx - 1 : 0;
        int32_t x1 = (cx + 1 < v.e_nx) ? cx + 1 : v.e_nx - 1;
        int32_t y0 = (cy > 0) ? cy - 1 : 0;
        int32_t y1 = (cy + 1 < v.e_ny) ? cy + 1 : v.e_ny - 1;
        int32_t z0 = (cz > 0) ? cz - 1 : 0;
        int32_t z1 = (cz + 1 < v.e_nz) ? cz + 1 : v.e_nz - 1;
        for (int32_t iz = z0; iz <= z1; ++iz)
            for (int32_t iy = y0; iy <= y1; ++iy)
                for (int32_t ix = x0; ix <= x1; ++ix) {
                    int32_t cid = (iz * v.e_ny + iy) * v.e_nx + ix;
                    for (int32_t t = v.ea_cell_off[cid]; t < v.ea_cell_off[cid + 1]; ++t) {
                        int32_t ai = v.ea_cell_idx[t];
                        double dx = vx - v.ax[ai], dy = vy - v.ay[ai], dz = vz - v.az[ai];
                        double sd = sqrt(dx*dx + dy*dy + dz*dz) - v.ar[ai];
                        if (sd < best_sd) { best_sd = sd; best_a = ai; }
                    }
                }
        double dx = vx - v.ax[best_a], dy = vy - v.ay[best_a], dz = vz - v.az[best_a];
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

extern "C" {

int32_t msms_cuda_probe(char *desc_buf, int32_t desc_cap) {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count <= 0) {
        set_err(desc_buf, desc_cap, e != cudaSuccess ? cudaGetErrorString(e) : "no CUDA devices");
        return -1;
    }
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, 0);
    if (e != cudaSuccess) {
        set_err(desc_buf, desc_cap, cudaGetErrorString(e));
        return -1;
    }
    int rt_ver = 0;
    cudaRuntimeGetVersion(&rt_ver);
    if (desc_buf && desc_cap > 0) {
        snprintf(desc_buf, (size_t)desc_cap, "%s sm_%d%d cu%d.%d",
                 prop.name, prop.major, prop.minor, rt_ver / 1000, (rt_ver % 1000) / 10);
    }
    return 0;
}

void msms_cuda_free_arcs(MsmsExposedArc *ptr) {
    free(ptr);
}

int32_t msms_cuda_eval_pairs(
    int32_t n_atoms,
    int32_t n_pairs,
    int32_t n_nbr_idx,
    const int32_t *pair_i,
    const int32_t *pair_j,
    const double  *ax,
    const double  *ay,
    const double  *az,
    const double  *ar_exp,
    const int32_t *nbr_off,
    const int32_t *nbr_idx,
    MsmsExposedArc **out_arcs,
    int32_t *out_count,
    char *err_buf,
    int32_t err_cap
) {
    *out_arcs = NULL;
    *out_count = 0;
    if (n_pairs <= 0) return 0;

    int32_t *d_pi = NULL, *d_pj = NULL, *d_noff = NULL, *d_nidx = NULL;
    int32_t *d_cnt = NULL, *d_off = NULL;
    double *d_ax = NULL, *d_ay = NULL, *d_az = NULL, *d_re = NULL;
    MsmsExposedArc *d_arcs = NULL;
    int32_t *h_cnt = NULL, *h_off = NULL;
    MsmsExposedArc *h_arcs = NULL;
    int32_t total = 0;
    size_t alloc_b = 0;
    int threads = 128;
    int blocks = (n_pairs + threads - 1) / threads;

    CU_CHK(cudaMalloc(&d_pi, (size_t)n_pairs * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&d_pj, (size_t)n_pairs * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&d_ax, (size_t)n_atoms * sizeof(double)));
    CU_CHK(cudaMalloc(&d_ay, (size_t)n_atoms * sizeof(double)));
    CU_CHK(cudaMalloc(&d_az, (size_t)n_atoms * sizeof(double)));
    CU_CHK(cudaMalloc(&d_re, (size_t)n_atoms * sizeof(double)));
    CU_CHK(cudaMalloc(&d_noff, (size_t)(n_atoms + 1) * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&d_nidx, (size_t)(n_nbr_idx > 0 ? n_nbr_idx : 1) * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&d_cnt, (size_t)n_pairs * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&d_off, (size_t)n_pairs * sizeof(int32_t)));

    alloc_b = (size_t)n_pairs * 4 * sizeof(int32_t) + (size_t)n_atoms * 4 * sizeof(double)
            + (size_t)(n_atoms + 1 + n_nbr_idx) * sizeof(int32_t);

    CU_CHK(cudaMemcpy(d_pi, pair_i, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CU_CHK(cudaMemcpy(d_pj, pair_j, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CU_CHK(cudaMemcpy(d_ax, ax, (size_t)n_atoms * sizeof(double), cudaMemcpyHostToDevice));
    CU_CHK(cudaMemcpy(d_ay, ay, (size_t)n_atoms * sizeof(double), cudaMemcpyHostToDevice));
    CU_CHK(cudaMemcpy(d_az, az, (size_t)n_atoms * sizeof(double), cudaMemcpyHostToDevice));
    CU_CHK(cudaMemcpy(d_re, ar_exp, (size_t)n_atoms * sizeof(double), cudaMemcpyHostToDevice));
    CU_CHK(cudaMemcpy(d_noff, nbr_off, (size_t)(n_atoms + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (n_nbr_idx > 0) {
        CU_CHK(cudaMemcpy(d_nidx, nbr_idx, (size_t)n_nbr_idx * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    k_count_pair_arcs<<<blocks, threads>>>(
        n_pairs, d_pi, d_pj, d_ax, d_ay, d_az, d_re, d_noff, d_nidx, d_cnt);
    CU_CHK(cudaGetLastError());

    h_cnt = (int32_t *)malloc((size_t)n_pairs * sizeof(int32_t));
    h_off = (int32_t *)malloc((size_t)n_pairs * sizeof(int32_t));
    if (!h_cnt || !h_off) { set_err(err_buf, err_cap, "host OOM"); goto fail; }
    CU_CHK(cudaMemcpy(h_cnt, d_cnt, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int32_t p = 0; p < n_pairs; ++p) {
        h_off[p] = total;
        total += h_cnt[p];
    }

    if (total > 0) {
        CU_CHK(cudaMemcpy(d_off, h_off, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CU_CHK(cudaMalloc(&d_arcs, (size_t)total * sizeof(MsmsExposedArc)));
        alloc_b += (size_t)total * sizeof(MsmsExposedArc);
        k_write_pair_arcs<<<blocks, threads>>>(
            n_pairs, d_pi, d_pj, d_ax, d_ay, d_az, d_re, d_noff, d_nidx, d_cnt, d_off, d_arcs);
        CU_CHK(cudaGetLastError());
        h_arcs = (MsmsExposedArc *)malloc((size_t)total * sizeof(MsmsExposedArc));
        if (!h_arcs) { set_err(err_buf, err_cap, "host OOM"); goto fail; }
        CU_CHK(cudaMemcpy(h_arcs, d_arcs, (size_t)total * sizeof(MsmsExposedArc), cudaMemcpyDeviceToHost));
    }
    log_vram_if_enabled("eval_pairs", alloc_b);

    *out_arcs = h_arcs;
    *out_count = total;
    free(h_cnt); free(h_off);
    cudaFree(d_pi); cudaFree(d_pj); cudaFree(d_ax); cudaFree(d_ay); cudaFree(d_az);
    cudaFree(d_re); cudaFree(d_noff); cudaFree(d_nidx); cudaFree(d_cnt); cudaFree(d_off);
    cudaFree(d_arcs);
    return 0;

fail:
    free(h_cnt); free(h_off); free(h_arcs);
    cudaFree(d_pi); cudaFree(d_pj); cudaFree(d_ax); cudaFree(d_ay); cudaFree(d_az);
    cudaFree(d_re); cudaFree(d_noff); cudaFree(d_nidx); cudaFree(d_cnt); cudaFree(d_off);
    cudaFree(d_arcs);
    return -1;
}

/* Helper to upload MsmsCudaSdfArgs to device and build DevSdfView. */
struct DevSdfHandle {
    double *ax, *ay, *az, *ar, *ar_exp;
    int32_t *nbr_off, *nbr_idx;
    MsmsProbeGeom *probes;
    int32_t *probe_cell_off, *probe_cell_idx;
    MsmsArcGeom *arcs;
    int32_t *arc_cell_off, *arc_cell_idx;
    int32_t *ea_cell_off, *ea_cell_idx;
    size_t alloc_bytes;
    DevSdfView view;
};

static void free_dev_sdf(DevSdfHandle *h) {
    cudaFree(h->ax); cudaFree(h->ay); cudaFree(h->az); cudaFree(h->ar); cudaFree(h->ar_exp);
    cudaFree(h->nbr_off); cudaFree(h->nbr_idx);
    cudaFree(h->probes); cudaFree(h->probe_cell_off); cudaFree(h->probe_cell_idx);
    cudaFree(h->arcs); cudaFree(h->arc_cell_off); cudaFree(h->arc_cell_idx);
    cudaFree(h->ea_cell_off); cudaFree(h->ea_cell_idx);
    memset(h, 0, sizeof(*h));
}

static int upload_dev_sdf(const MsmsCudaSdfArgs *a, DevSdfHandle *h, char *err_buf, int32_t err_cap) {
    memset(h, 0, sizeof(*h));
    size_t na = (size_t)(a->n_atoms > 0 ? a->n_atoms : 1);
    size_t nni = (size_t)(a->n_nbr_idx > 0 ? a->n_nbr_idx : 1);
    size_t np = (size_t)(a->n_probes > 0 ? a->n_probes : 1);
    size_t npc = (size_t)(a->n_probe_cells + 1);
    size_t npi = (size_t)(a->n_probe_idx > 0 ? a->n_probe_idx : 1);
    size_t nar = (size_t)(a->n_arcs > 0 ? a->n_arcs : 1);
    size_t nac = (size_t)(a->n_arc_cells + 1);
    size_t nai = (size_t)(a->n_arc_idx > 0 ? a->n_arc_idx : 1);
    size_t nec = (size_t)(a->n_ea_cells + 1);
    size_t nei = (size_t)(a->n_ea_idx > 0 ? a->n_ea_idx : 1);

    CU_CHK(cudaMalloc(&h->ax, na * sizeof(double)));
    CU_CHK(cudaMalloc(&h->ay, na * sizeof(double)));
    CU_CHK(cudaMalloc(&h->az, na * sizeof(double)));
    CU_CHK(cudaMalloc(&h->ar, na * sizeof(double)));
    CU_CHK(cudaMalloc(&h->ar_exp, na * sizeof(double)));
    CU_CHK(cudaMalloc(&h->nbr_off, (na + 1) * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&h->nbr_idx, nni * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&h->probes, np * sizeof(MsmsProbeGeom)));
    CU_CHK(cudaMalloc(&h->probe_cell_off, npc * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&h->probe_cell_idx, npi * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&h->arcs, nar * sizeof(MsmsArcGeom)));
    CU_CHK(cudaMalloc(&h->arc_cell_off, nac * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&h->arc_cell_idx, nai * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&h->ea_cell_off, nec * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&h->ea_cell_idx, nei * sizeof(int32_t)));

    h->alloc_bytes = na * 5 * sizeof(double) + (na + 1 + nni + npc + npi + nac + nai + nec + nei) * sizeof(int32_t)
                   + np * sizeof(MsmsProbeGeom) + nar * sizeof(MsmsArcGeom);

    if (a->n_atoms > 0) {
        CU_CHK(cudaMemcpy(h->ax, a->ax, (size_t)a->n_atoms * sizeof(double), cudaMemcpyHostToDevice));
        CU_CHK(cudaMemcpy(h->ay, a->ay, (size_t)a->n_atoms * sizeof(double), cudaMemcpyHostToDevice));
        CU_CHK(cudaMemcpy(h->az, a->az, (size_t)a->n_atoms * sizeof(double), cudaMemcpyHostToDevice));
        CU_CHK(cudaMemcpy(h->ar, a->ar, (size_t)a->n_atoms * sizeof(double), cudaMemcpyHostToDevice));
        CU_CHK(cudaMemcpy(h->ar_exp, a->ar_exp, (size_t)a->n_atoms * sizeof(double), cudaMemcpyHostToDevice));
        CU_CHK(cudaMemcpy(h->nbr_off, a->nbr_off, (size_t)(a->n_atoms + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    if (a->n_nbr_idx > 0)
        CU_CHK(cudaMemcpy(h->nbr_idx, a->nbr_idx, (size_t)a->n_nbr_idx * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (a->n_probes > 0)
        CU_CHK(cudaMemcpy(h->probes, a->probes, (size_t)a->n_probes * sizeof(MsmsProbeGeom), cudaMemcpyHostToDevice));
    if (a->n_probe_cells >= 0)
        CU_CHK(cudaMemcpy(h->probe_cell_off, a->probe_cell_off, npc * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (a->n_probe_idx > 0)
        CU_CHK(cudaMemcpy(h->probe_cell_idx, a->probe_cell_idx, (size_t)a->n_probe_idx * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (a->n_arcs > 0)
        CU_CHK(cudaMemcpy(h->arcs, a->arcs, (size_t)a->n_arcs * sizeof(MsmsArcGeom), cudaMemcpyHostToDevice));
    if (a->n_arc_cells >= 0)
        CU_CHK(cudaMemcpy(h->arc_cell_off, a->arc_cell_off, nac * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (a->n_arc_idx > 0)
        CU_CHK(cudaMemcpy(h->arc_cell_idx, a->arc_cell_idx, (size_t)a->n_arc_idx * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (a->n_ea_cells >= 0)
        CU_CHK(cudaMemcpy(h->ea_cell_off, a->ea_cell_off, nec * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (a->n_ea_idx > 0)
        CU_CHK(cudaMemcpy(h->ea_cell_idx, a->ea_cell_idx, (size_t)a->n_ea_idx * sizeof(int32_t), cudaMemcpyHostToDevice));

    h->view.n_atoms = a->n_atoms;
    h->view.ax = h->ax; h->view.ay = h->ay; h->view.az = h->az;
    h->view.ar = h->ar; h->view.ar_exp = h->ar_exp;
    h->view.nbr_off = h->nbr_off; h->view.nbr_idx = h->nbr_idx;
    h->view.rp = a->rp;
    h->view.probes = h->probes;
    h->view.probe_cell_off = h->probe_cell_off; h->view.probe_cell_idx = h->probe_cell_idx;
    h->view.p_ox = a->p_ox; h->view.p_oy = a->p_oy; h->view.p_oz = a->p_oz;
    h->view.p_inv_cell = a->p_inv_cell;
    h->view.p_nx = a->p_nx; h->view.p_ny = a->p_ny; h->view.p_nz = a->p_nz;
    h->view.arcs = h->arcs;
    h->view.arc_cell_off = h->arc_cell_off; h->view.arc_cell_idx = h->arc_cell_idx;
    h->view.a_ox = a->a_ox; h->view.a_oy = a->a_oy; h->view.a_oz = a->a_oz;
    h->view.a_inv_cell = a->a_inv_cell;
    h->view.a_nx = a->a_nx; h->view.a_ny = a->a_ny; h->view.a_nz = a->a_nz;
    h->view.ea_cell_off = h->ea_cell_off; h->view.ea_cell_idx = h->ea_cell_idx;
    h->view.e_ox = a->e_ox; h->view.e_oy = a->e_oy; h->view.e_oz = a->e_oz;
    h->view.e_inv_cell = a->e_inv_cell;
    h->view.e_nx = a->e_nx; h->view.e_ny = a->e_ny; h->view.e_nz = a->e_nz;
    return 0;

fail:
    free_dev_sdf(h);
    return -1;
}

int32_t msms_cuda_eval_sdf(
    const MsmsCudaSdfArgs *args,
    int32_t n_pts,
    const double *qx,
    const double *qy,
    const double *qz,
    double *out_phi,
    char *err_buf,
    int32_t err_cap
) {
    if (n_pts <= 0) return 0;
    DevSdfHandle h;
    if (upload_dev_sdf(args, &h, err_buf, err_cap) != 0) return -1;

    double *d_qx = NULL, *d_qy = NULL, *d_qz = NULL, *d_phi = NULL;
    int threads = 128;
    int blocks = (n_pts + threads - 1) / threads;

    CU_CHK(cudaMalloc(&d_qx, (size_t)n_pts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_qy, (size_t)n_pts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_qz, (size_t)n_pts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_phi, (size_t)n_pts * sizeof(double)));

    CU_CHK(cudaMemcpy(d_qx, qx, (size_t)n_pts * sizeof(double), cudaMemcpyHostToDevice));
    CU_CHK(cudaMemcpy(d_qy, qy, (size_t)n_pts * sizeof(double), cudaMemcpyHostToDevice));
    CU_CHK(cudaMemcpy(d_qz, qz, (size_t)n_pts * sizeof(double), cudaMemcpyHostToDevice));

    k_eval_sdf<<<blocks, threads>>>(h.view, n_pts, d_qx, d_qy, d_qz, d_phi);
    CU_CHK(cudaGetLastError());
    CU_CHK(cudaMemcpy(out_phi, d_phi, (size_t)n_pts * sizeof(double), cudaMemcpyDeviceToHost));
    log_vram_if_enabled("eval_sdf", h.alloc_bytes + (size_t)n_pts * 4 * sizeof(double));

    cudaFree(d_qx); cudaFree(d_qy); cudaFree(d_qz); cudaFree(d_phi);
    free_dev_sdf(&h);
    return 0;

fail:
    cudaFree(d_qx); cudaFree(d_qy); cudaFree(d_qz); cudaFree(d_phi);
    free_dev_sdf(&h);
    return -1;
}

int32_t msms_cuda_project_vertices(
    const MsmsCudaSdfArgs *args,
    int32_t n_verts,
    const double *v0x,
    const double *v0y,
    const double *v0z,
    double max_disp,
    double *out_vx,
    double *out_vy,
    double *out_vz,
    double *out_nx,
    double *out_ny,
    double *out_nz,
    int32_t *out_type,
    int32_t *out_atom,
    char *err_buf,
    int32_t err_cap
) {
    if (n_verts <= 0) return 0;
    DevSdfHandle h;
    if (upload_dev_sdf(args, &h, err_buf, err_cap) != 0) return -1;

    double *d_v0x = NULL, *d_v0y = NULL, *d_v0z = NULL;
    double *d_vx = NULL, *d_vy = NULL, *d_vz = NULL;
    double *d_nx = NULL, *d_ny = NULL, *d_nz = NULL;
    int32_t *d_type = NULL, *d_atom = NULL;
    int threads = 128;
    int blocks = (n_verts + threads - 1) / threads;

    CU_CHK(cudaMalloc(&d_v0x, (size_t)n_verts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_v0y, (size_t)n_verts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_v0z, (size_t)n_verts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_vx,  (size_t)n_verts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_vy,  (size_t)n_verts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_vz,  (size_t)n_verts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_nx,  (size_t)n_verts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_ny,  (size_t)n_verts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_nz,  (size_t)n_verts * sizeof(double)));
    CU_CHK(cudaMalloc(&d_type, (size_t)n_verts * sizeof(int32_t)));
    CU_CHK(cudaMalloc(&d_atom, (size_t)n_verts * sizeof(int32_t)));

    CU_CHK(cudaMemcpy(d_v0x, v0x, (size_t)n_verts * sizeof(double), cudaMemcpyHostToDevice));
    CU_CHK(cudaMemcpy(d_v0y, v0y, (size_t)n_verts * sizeof(double), cudaMemcpyHostToDevice));
    CU_CHK(cudaMemcpy(d_v0z, v0z, (size_t)n_verts * sizeof(double), cudaMemcpyHostToDevice));

    k_project_vertices<<<blocks, threads>>>(
        h.view, n_verts, d_v0x, d_v0y, d_v0z, max_disp,
        d_vx, d_vy, d_vz, d_nx, d_ny, d_nz, d_type, d_atom);
    CU_CHK(cudaGetLastError());

    CU_CHK(cudaMemcpy(out_vx, d_vx, (size_t)n_verts * sizeof(double), cudaMemcpyDeviceToHost));
    CU_CHK(cudaMemcpy(out_vy, d_vy, (size_t)n_verts * sizeof(double), cudaMemcpyDeviceToHost));
    CU_CHK(cudaMemcpy(out_vz, d_vz, (size_t)n_verts * sizeof(double), cudaMemcpyDeviceToHost));
    CU_CHK(cudaMemcpy(out_nx, d_nx, (size_t)n_verts * sizeof(double), cudaMemcpyDeviceToHost));
    CU_CHK(cudaMemcpy(out_ny, d_ny, (size_t)n_verts * sizeof(double), cudaMemcpyDeviceToHost));
    CU_CHK(cudaMemcpy(out_nz, d_nz, (size_t)n_verts * sizeof(double), cudaMemcpyDeviceToHost));
    CU_CHK(cudaMemcpy(out_type, d_type, (size_t)n_verts * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CU_CHK(cudaMemcpy(out_atom, d_atom, (size_t)n_verts * sizeof(int32_t), cudaMemcpyDeviceToHost));
    log_vram_if_enabled("project_verts",
        h.alloc_bytes + (size_t)n_verts * (9 * sizeof(double) + 2 * sizeof(int32_t)));

    cudaFree(d_v0x); cudaFree(d_v0y); cudaFree(d_v0z);
    cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_vz);
    cudaFree(d_nx); cudaFree(d_ny); cudaFree(d_nz);
    cudaFree(d_type); cudaFree(d_atom);
    free_dev_sdf(&h);
    return 0;

fail:
    cudaFree(d_v0x); cudaFree(d_v0y); cudaFree(d_v0z);
    cudaFree(d_vx); cudaFree(d_vy); cudaFree(d_vz);
    cudaFree(d_nx); cudaFree(d_ny); cudaFree(d_nz);
    cudaFree(d_type); cudaFree(d_atom);
    free_dev_sdf(&h);
    return -1;
}

} /* extern "C" */
