#include "hb_cuda.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define HB_EXPORT __attribute__((visibility("default")))

static void write_msg(char *buf, int32_t cap, const char *msg) {
    if (!buf || cap <= 0) return;
    snprintf(buf, (size_t)cap, "%s", msg ? msg : "");
}

static inline size_t align256(size_t n) {
    return (n + 255u) & ~((size_t)255u);
}

/* Warp-aggregated atomic append to eliminate global atomic contention on
 * high-density non-bonded (-N) batches while preserving exact hit values. */
__device__ static __forceinline__ void emit_hit_warp(
    int32_t sid,
    const HbHit &hit,
    HbCudaHit *out_hits,
    unsigned long long *out_counter,
    unsigned long long out_cap
) {
    unsigned mask = __activemask();
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    unsigned int total = (unsigned int)__popc(mask);
    unsigned int rank  = (unsigned int)__popc(mask & ((1u << lane) - 1u));
    unsigned long long base = 0;
    if (lane == leader) {
        base = atomicAdd(out_counter, (unsigned long long)total);
    }
    base = __shfl_sync(mask, base, leader);
    unsigned long long pos = base + (unsigned long long)rank;
    if (pos < out_cap) {
        HbCudaHit h;
        h.struct_id = sid;
        h.d_idx = hit.d_idx;
        h.a_idx = hit.a_idx;
        h._pad  = 0;
        h.da    = hit.da;
        h.dha   = hit.dha;
        h.ha    = hit.ha;
        h.haaa  = hit.haaa;
        h.daaa  = hit.daaa;
        out_hits[pos] = h;
    }
}

__global__ void hb_contacts_kernel(
    int32_t        total_grid_atoms,
    const double  *__restrict__ x,
    const double  *__restrict__ y,
    const double  *__restrict__ z,
    const uint8_t *__restrict__ flags,
    const double  *__restrict__ hx,
    const double  *__restrict__ hy,
    const double  *__restrict__ hz,
    const int32_t *__restrict__ aa0,
    const int32_t *__restrict__ aa1,
    const int32_t *__restrict__ excl_off,
    const int32_t *__restrict__ excl_idx,
    const float   *__restrict__ sxf,
    const float   *__restrict__ syf,
    const float   *__restrict__ szf,
    const int32_t *__restrict__ orig_idx,
    const int32_t *__restrict__ atom_cell,
    const int32_t *__restrict__ cell_start,
    const int32_t *__restrict__ cell_end,
    const int32_t *__restrict__ cell_nbrs,
    const int32_t *__restrict__ cell_nnbr,
    const int32_t *__restrict__ cell_sid,
    HbParams       params,
    float          cut2,
    HbCudaHit     *__restrict__ out_hits,
    unsigned long long *__restrict__ out_counter,
    unsigned long long  out_cap
) {
    int32_t si = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (si >= total_grid_atoms) return;

    int32_t c   = atom_cell[si];
    int32_t sid = cell_sid[c];
    int32_t a1  = cell_end[c];
    int32_t oi  = orig_idx[si];
    float   xi  = sxf[si];
    float   yi  = syf[si];
    float   zi  = szf[si];

    for (int32_t sj = si + 1; sj < a1; ++sj) {
        float dx = sxf[sj] - xi;
        float dy = syf[sj] - yi;
        float dz = szf[sj] - zi;
        if (dx * dx + dy * dy + dz * dz <= cut2) {
            HbHit tmp[2];
            int nh = hb_eval_candidate_pair(
                oi, orig_idx[sj],
                x, y, z, flags, hx, hy, hz,
                aa0, aa1, excl_off, excl_idx, &params, tmp);
            for (int k = 0; k < nh; ++k) {
                emit_hit_warp(sid, tmp[k], out_hits, out_counter, out_cap);
            }
        }
    }

    int32_t nn = cell_nnbr[c];
    const int32_t *nbrs = cell_nbrs + (int64_t)c * 14;
    for (int32_t ni = 0; ni < nn; ++ni) {
        int32_t nc = nbrs[ni];
        int32_t b0 = cell_start[nc];
        int32_t b1 = cell_end[nc];
        for (int32_t sj = b0; sj < b1; ++sj) {
            float dx = sxf[sj] - xi;
            float dy = syf[sj] - yi;
            float dz = szf[sj] - zi;
            if (dx * dx + dy * dy + dz * dz <= cut2) {
                HbHit tmp[2];
                int nh = hb_eval_candidate_pair(
                    oi, orig_idx[sj],
                    x, y, z, flags, hx, hy, hz,
                    aa0, aa1, excl_off, excl_idx, &params, tmp);
                for (int k = 0; k < nh; ++k) {
                    emit_hit_warp(sid, tmp[k], out_hits, out_counter, out_cap);
                }
            }
        }
    }
}

extern "C" HB_EXPORT int32_t hbc_probe(char *desc_buf, int32_t desc_cap) {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count <= 0) {
        write_msg(desc_buf, desc_cap,
                  e != cudaSuccess ? cudaGetErrorString(e) : "no CUDA devices available");
        return -1;
    }
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, 0);
    if (e != cudaSuccess) {
        write_msg(desc_buf, desc_cap, cudaGetErrorString(e));
        return -1;
    }
    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    snprintf(desc_buf, (size_t)desc_cap, "%s (sm_%d%d, rt=%d.%d, drv=%d.%d)",
             prop.name, prop.major, prop.minor,
             rt / 1000, (rt % 1000) / 10,
             drv / 1000, (drv % 1000) / 10);
    return 0;
}

#define CHECK_CU(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        write_msg(err_buf, err_cap, cudaGetErrorString(_e)); \
        rc = -1; \
        goto cleanup; \
    } \
} while (0)

extern "C" HB_EXPORT int32_t hbc_run_batch(
    const HbCudaBatch *b,
    HbCudaHit        **out_hits,
    int64_t           *out_count,
    char              *err_buf,
    int32_t            err_cap
) {
    *out_hits = nullptr;
    *out_count = 0;
    if (!b || b->total_atoms <= 0 || b->total_grid_atoms <= 0 || b->total_cells <= 0) return 0;

    int32_t rc = 0;
    size_t na = (size_t)b->total_atoms;
    size_t ng = (size_t)b->total_grid_atoms;
    size_t nc = (size_t)b->total_cells;
    size_t ne = (size_t)(b->total_excl > 0 ? b->total_excl : 1);

    /* Pack all input arrays into ONE contiguous 256B-aligned host+device slab
     * -> 1 cudaMalloc + 1 cudaMemcpy H2D instead of 21 separate driver round-trips! */
    size_t sz_x    = align256(na * sizeof(double));
    size_t sz_hx   = align256(na * 3 * sizeof(double));
    size_t sz_fl   = align256(na * sizeof(uint8_t));
    size_t sz_aa   = align256(na * sizeof(int32_t));
    size_t sz_eoff = align256((na + 1) * sizeof(int32_t));
    size_t sz_eidx = align256(ne * sizeof(int32_t));
    size_t sz_sf   = align256(ng * sizeof(float));
    size_t sz_gi   = align256(ng * sizeof(int32_t));
    size_t sz_ci   = align256(nc * sizeof(int32_t));
    size_t sz_cn   = align256(nc * 14 * sizeof(int32_t));
    size_t sz_cnt  = align256(sizeof(unsigned long long));

    size_t off = 0;
    size_t o_x = off; off += sz_x;
    size_t o_y = off; off += sz_x;
    size_t o_z = off; off += sz_x;
    size_t o_hx = off; off += sz_hx;
    size_t o_hy = off; off += sz_hx;
    size_t o_hz = off; off += sz_hx;
    size_t o_fl = off; off += sz_fl;
    size_t o_aa0 = off; off += sz_aa;
    size_t o_aa1 = off; off += sz_aa;
    size_t o_eoff = off; off += sz_eoff;
    size_t o_eidx = off; off += sz_eidx;
    size_t o_sxf = off; off += sz_sf;
    size_t o_syf = off; off += sz_sf;
    size_t o_szf = off; off += sz_sf;
    size_t o_orig = off; off += sz_gi;
    size_t o_acell = off; off += sz_gi;
    size_t o_cstart = off; off += sz_ci;
    size_t o_cend = off; off += sz_ci;
    size_t o_cnbrs = off; off += sz_cn;
    size_t o_cnnbr = off; off += sz_ci;
    size_t o_csid = off; off += sz_ci;
    size_t o_cnt = off; off += sz_cnt;
    size_t slab_bytes = off;

    uint8_t *h_slab = (uint8_t *)malloc(slab_bytes);
    if (!h_slab) {
        write_msg(err_buf, err_cap, "host OOM for GPU input slab");
        return -1;
    }
    memcpy(h_slab + o_x, b->x, na * sizeof(double));
    memcpy(h_slab + o_y, b->y, na * sizeof(double));
    memcpy(h_slab + o_z, b->z, na * sizeof(double));
    memcpy(h_slab + o_hx, b->hx, na * 3 * sizeof(double));
    memcpy(h_slab + o_hy, b->hy, na * 3 * sizeof(double));
    memcpy(h_slab + o_hz, b->hz, na * 3 * sizeof(double));
    memcpy(h_slab + o_fl, b->flags, na * sizeof(uint8_t));
    memcpy(h_slab + o_aa0, b->aa0, na * sizeof(int32_t));
    memcpy(h_slab + o_aa1, b->aa1, na * sizeof(int32_t));
    memcpy(h_slab + o_eoff, b->excl_off, (na + 1) * sizeof(int32_t));
    if (b->total_excl > 0) {
        memcpy(h_slab + o_eidx, b->excl_idx, (size_t)b->total_excl * sizeof(int32_t));
    }
    memcpy(h_slab + o_sxf, b->sxf, ng * sizeof(float));
    memcpy(h_slab + o_syf, b->syf, ng * sizeof(float));
    memcpy(h_slab + o_szf, b->szf, ng * sizeof(float));
    memcpy(h_slab + o_orig, b->orig_idx, ng * sizeof(int32_t));
    int32_t *h_acell = (int32_t *)(h_slab + o_acell);
    for (int32_t c = 0; c < b->total_cells; ++c) {
        for (int32_t s = b->cell_start[c]; s < b->cell_end[c]; ++s) {
            h_acell[s] = c;
        }
    }
    memcpy(h_slab + o_cstart, b->cell_start, nc * sizeof(int32_t));
    memcpy(h_slab + o_cend, b->cell_end, nc * sizeof(int32_t));
    memcpy(h_slab + o_cnbrs, b->cell_nbrs, nc * 14 * sizeof(int32_t));
    memcpy(h_slab + o_cnnbr, b->cell_nnbr, nc * sizeof(int32_t));
    memcpy(h_slab + o_csid, b->cell_sid, nc * sizeof(int32_t));
    memset(h_slab + o_cnt, 0, sizeof(unsigned long long));

    uint8_t *d_slab = nullptr;
    HbCudaHit *d_hits = nullptr;
    unsigned long long cap = b->params.nb_mode ? (unsigned long long)(ng * 8 + 4096)
                                               : (unsigned long long)(ng * 2 + 1024);
    float cut_pad = (float)(b->params.d_max + 1e-3);
    float cut2 = cut_pad * cut_pad;
    int threads = 256;
    int blocks  = (int)((ng + (size_t)threads - 1) / (size_t)threads);

    CHECK_CU(cudaMalloc(&d_slab, slab_bytes));
    CHECK_CU(cudaMemcpy(d_slab, h_slab, slab_bytes, cudaMemcpyHostToDevice));

    for (int attempt = 0; attempt < 2; ++attempt) {
        if (d_hits) { cudaFree(d_hits); d_hits = nullptr; }
        CHECK_CU(cudaMalloc(&d_hits, (size_t)cap * sizeof(HbCudaHit)));
        if (attempt > 0) {
            CHECK_CU(cudaMemset(d_slab + o_cnt, 0, sizeof(unsigned long long)));
        }

        hb_contacts_kernel<<<blocks, threads>>>(
            b->total_grid_atoms,
            (const double *)(d_slab + o_x),
            (const double *)(d_slab + o_y),
            (const double *)(d_slab + o_z),
            (const uint8_t *)(d_slab + o_fl),
            (const double *)(d_slab + o_hx),
            (const double *)(d_slab + o_hy),
            (const double *)(d_slab + o_hz),
            (const int32_t *)(d_slab + o_aa0),
            (const int32_t *)(d_slab + o_aa1),
            (const int32_t *)(d_slab + o_eoff),
            (const int32_t *)(d_slab + o_eidx),
            (const float *)(d_slab + o_sxf),
            (const float *)(d_slab + o_syf),
            (const float *)(d_slab + o_szf),
            (const int32_t *)(d_slab + o_orig),
            (const int32_t *)(d_slab + o_acell),
            (const int32_t *)(d_slab + o_cstart),
            (const int32_t *)(d_slab + o_cend),
            (const int32_t *)(d_slab + o_cnbrs),
            (const int32_t *)(d_slab + o_cnnbr),
            (const int32_t *)(d_slab + o_csid),
            b->params, cut2, d_hits,
            (unsigned long long *)(d_slab + o_cnt), cap
        );
        CHECK_CU(cudaGetLastError());
        CHECK_CU(cudaDeviceSynchronize());

        unsigned long long found = 0;
        CHECK_CU(cudaMemcpy(&found, d_slab + o_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        if (found <= cap) {
            if (getenv("HBPLUS_VRAM_LOG")) {
                double mib = (double)(slab_bytes + (size_t)cap * sizeof(HbCudaHit)) / (1024.0 * 1024.0);
                fprintf(stderr, "[hbplus-fast GPU] alloc_vram=%.2f MiB (slab=%.2f MiB, hits=%.2f MiB, found=%llu)\n",
                        mib, (double)slab_bytes / (1024.0 * 1024.0),
                        (double)((size_t)cap * sizeof(HbCudaHit)) / (1024.0 * 1024.0), found);
            }
            if (found > 0) {
                HbCudaHit *h_out = (HbCudaHit *)malloc((size_t)found * sizeof(HbCudaHit));
                if (!h_out) {
                    write_msg(err_buf, err_cap, "host OOM for hits");
                    rc = -1;
                    goto cleanup;
                }
                CHECK_CU(cudaMemcpy(h_out, d_hits, (size_t)found * sizeof(HbCudaHit), cudaMemcpyDeviceToHost));
                *out_hits = h_out;
                *out_count = (int64_t)found;
            }
            break;
        }
        cap = found;
    }

cleanup:
    free(h_slab);
    if (d_slab) cudaFree(d_slab);
    if (d_hits) cudaFree(d_hits);
    return rc;
}

extern "C" HB_EXPORT void hbc_free_hits(HbCudaHit *ptr) {
    free(ptr);
}
