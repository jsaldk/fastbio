// CUDA backend for dssp-fast (loaded at run time with dlopen).
//
// Two kernels, both bit-exact with the CPU path (built with -fmad=false so
// every double product and sum is separately rounded; sqrt, division and
// round() are IEEE / half-away-from-zero as on the host):
//
//  * dssp_hbond_kernel: one thread per residue scans the 27 cells of a
//    9 A C-alpha grid (float pre-filter, exact double distance test) and
//    keeps the two best acceptors (residue as N-H donor) and the two best
//    donors (residue as C=O acceptor). Ranking by (energy, partner index)
//    reproduces upstream's ascending-order strict-'<' updates exactly.
//
//  * dssp_acc_kernel: one warp per atom. Lanes gather the candidate
//    occluders from the 27 neighbouring grid cells with upstream's exact
//    double test (in chunks of MAXC), then decide each of the 401 surface
//    dots. Every occlusion test is first done in float with a guard band of
//    1e-3 A^2 (float error is ~1e-5 A^2); only undecided tests are repeated
//    with the exact double expression, so every decision equals the CPU's.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))
#define NDOTS 401
#define MAXC 96
#define WARPS_PER_BLOCK 8

__constant__ double c_r1[5];   // r + 1.4
__constant__ double c_rr[5];   // (r + 1.4)^2
__constant__ float c_r1f[5];
__constant__ float c_rrf[5];

struct Ctx {
    int device;
    double *dots;   // scaled dot coordinates [class][axis][dot], exact
    float *unit;    // unit dot directions [axis][dot]
    size_t cap[16];
    void *buf[16];
    size_t peak;
    size_t used;
};

static int grow(Ctx *c, int slot, size_t bytes)
{
    if (c->cap[slot] >= bytes)
        return 0;
    if (c->buf[slot]) {
        cudaFree(c->buf[slot]);
        c->used -= c->cap[slot];
        c->buf[slot] = 0;
        c->cap[slot] = 0;
    }
    size_t want = bytes + bytes / 4 + 4096;
    if (cudaMalloc(&c->buf[slot], want) != cudaSuccess)
        return -1;
    c->cap[slot] = want;
    c->used += want;
    if (c->used > c->peak)
        c->peak = c->used;
    return 0;
}

extern "C" EXPORT void *dssp_cuda_init(int device, const double *dots, const double *unit, const double *r1, const double *rr, char *info,
                                int infolen)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0 || device >= n)
        return 0;
    if (cudaSetDevice(device) != cudaSuccess)
        return 0;
    // sleep instead of spinning while waiting for the GPU, so the host
    // thread does not steal a core from the CPU workers
    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess)
        return 0;
    float uf[3 * NDOTS], r1f[5], rrf[5];
    for (int i = 0; i < 3 * NDOTS; ++i)
        uf[i] = (float)unit[i];
    for (int i = 0; i < 5; ++i) {
        r1f[i] = (float)r1[i];
        rrf[i] = (float)rr[i];
    }
    double *d_dots = 0;
    float *d_unit = 0;
    if (cudaMemcpyToSymbol(c_r1, r1, sizeof(double) * 5) != cudaSuccess ||
        cudaMemcpyToSymbol(c_rr, rr, sizeof(double) * 5) != cudaSuccess ||
        cudaMemcpyToSymbol(c_r1f, r1f, sizeof(r1f)) != cudaSuccess || cudaMemcpyToSymbol(c_rrf, rrf, sizeof(rrf)) != cudaSuccess ||
        cudaMalloc((void **)&d_dots, sizeof(double) * 5 * 3 * NDOTS) != cudaSuccess ||
        cudaMalloc((void **)&d_unit, sizeof(uf)) != cudaSuccess ||
        cudaMemcpy(d_dots, dots, sizeof(double) * 5 * 3 * NDOTS, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_unit, uf, sizeof(uf), cudaMemcpyHostToDevice) != cudaSuccess)
        return 0;
    Ctx *c = (Ctx *)calloc(1, sizeof(Ctx));
    c->device = device;
    c->dots = d_dots;
    c->unit = d_unit;
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    if (info && infolen > 0)
        snprintf(info, infolen, "%s (sm_%d%d, %.1f GiB), runtime %d.%d, driver %d.%d", p.name, p.major, p.minor,
                 p.totalGlobalMem / 1073741824.0, rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);
    return c;
}

extern "C" EXPORT size_t dssp_cuda_peak(void *ctx)
{
    return ctx ? ((Ctx *)ctx)->peak : 0;
}

extern "C" EXPORT void dssp_cuda_free(void *ctx)
{
    Ctx *c = (Ctx *)ctx;
    if (!c)
        return;
    cudaSetDevice(c->device);
    for (int i = 0; i < 16; ++i)
        if (c->buf[i])
            cudaFree(c->buf[i]);
    cudaFree(c->dots);
    cudaFree(c->unit);
    free(c);
}

// ---------------------------------------------------------------- H-bonds

struct ResGeom {
    double n[3], h[3], c[3], o[3], ca[3];
};

struct HbStruct {
    uint64_t res_base;   // first residue of the structure in the batch
    uint64_t cell_base;  // offset of its cell_start array
    uint64_t item_base;  // offset of its cell-sorted residue list
    int32_t dims[3];
    int32_t pad;
};

__device__ __forceinline__ double ddist(const double *a, const double *b)
{
    double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return sqrt(x * x + y * y + z * z);
}

__device__ __forceinline__ double energy(const ResGeom &d, int dpro, const ResGeom &a, int *nan)
{
    if (dpro)
        return 0.0;
    const double K = -27.888;
    double dho = ddist(d.h, a.o), dhc = ddist(d.h, a.c), dnc = ddist(d.n, a.c), dno = ddist(d.n, a.o);
    double r;
    if (dho < 0.5 || dhc < 0.5 || dnc < 0.5 || dno < 0.5)
        r = -9.9;
    else
        r = K / dho - K / dhc + K / dnc - K / dno;
    if (r != r) {
        *nan = 1;
        return 0.0;
    }
    r = round(r * 1000.0) / 1000.0;
    if (r < -9.9)
        r = -9.9;
    return r;
}

// Upstream visits partners in ascending order and replaces a slot only on a
// strictly lower energy; that keeps the two smallest (energy, partner index)
// pairs in lexicographic order, which is what this selection computes for
// any visiting order. Slots start at (0.0, -1): only negative energies enter.
__device__ __forceinline__ void push2(int *p, double *e, int partner, double v)
{
    bool b0 = v < e[0] || (v == e[0] && p[0] >= 0 && partner < p[0]);
    if (b0) {
        p[1] = p[0];
        e[1] = e[0];
        p[0] = partner;
        e[0] = v;
        return;
    }
    bool b1 = v < e[1] || (v == e[1] && p[1] >= 0 && partner < p[1]);
    if (b1) {
        p[1] = partner;
        e[1] = v;
    }
}

__global__ void dssp_hbond_kernel(uint64_t n, const ResGeom *__restrict__ res, const uint8_t *__restrict__ pro,
                                  const uint32_t *__restrict__ rcell, const uint32_t *__restrict__ rsid,
                                  const HbStruct *__restrict__ st, const uint32_t *__restrict__ cstart,
                                  const uint32_t *__restrict__ items, int32_t *ap, double *ae, int32_t *dp, double *de,
                                  int *nanflag)
{
    uint64_t r = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n)
        return;
    const HbStruct S = st[rsid[r]];
    const uint32_t c = rcell[r];
    const int dx = S.dims[0], dy = S.dims[1], dz = S.dims[2];
    const int cx = (int)(c % (uint32_t)dx), cy = (int)((c / (uint32_t)dx) % (uint32_t)dy), cz = (int)(c / ((uint32_t)dx * (uint32_t)dy));
    const uint32_t *cs = cstart + S.cell_base;
    const uint32_t *it = items + S.item_base;
    int accp[2] = {-1, -1}, donp[2] = {-1, -1};
    double acce[2] = {0.0, 0.0}, done[2] = {0.0, 0.0};
    const ResGeom me = res[r];
    const int mepro = pro[r];
    const int64_t rl = (int64_t)(r - S.res_base);
    int nan = 0;
    for (int z = max(cz - 1, 0); z <= min(cz + 1, dz - 1); ++z) {
        for (int y = max(cy - 1, 0); y <= min(cy + 1, dy - 1); ++y) {
            int row = (z * dy + y) * dx;
            uint32_t rs = cs[row + max(cx - 1, 0)], re = cs[row + min(cx + 1, dx - 1) + 1];
            for (uint32_t k = rs; k < re; ++k) {
                int64_t xl = it[k];
                if (xl == rl)
                    continue;
                const ResGeom &other = res[S.res_base + xl];
                // float pre-filter (error < 0.05 A^2 for |coordinates| < 1e4 A),
                // then the exact double test
                float fx = (float)me.ca[0] - (float)other.ca[0], fy = (float)me.ca[1] - (float)other.ca[1],
                      fz = (float)me.ca[2] - (float)other.ca[2];
                if (fx * fx + fy * fy + fz * fz > 82.0f)
                    continue;
                if (!(ddist(me.ca, other.ca) < 9.0))
                    continue;
                if (rl != xl + 1)
                    push2(accp, acce, (int)xl, energy(me, mepro, other, &nan));
                if (xl != rl + 1)
                    push2(donp, done, (int)xl, energy(other, pro[S.res_base + xl], me, &nan));
            }
        }
    }
    if (nan)
        atomicExch(nanflag, 1);
    ap[2 * r] = accp[0];
    ap[2 * r + 1] = accp[1];
    ae[2 * r] = acce[0];
    ae[2 * r + 1] = acce[1];
    dp[2 * r] = donp[0];
    dp[2 * r + 1] = donp[1];
    de[2 * r] = done[0];
    de[2 * r + 1] = done[1];
}

// Partner indices returned are local to each structure.
extern "C" EXPORT int dssp_cuda_hbond(void *ctx, uint64_t n, const double *geom, const uint8_t *pro, const uint32_t *rcell,
                                      const uint32_t *rsid, int nstruct, const HbStruct *st, uint64_t ncs,
                                      const uint32_t *cstart, uint64_t nitems, const uint32_t *items, int32_t *ap, double *ae,
                                      int32_t *dp, double *de)
{
    Ctx *c = (Ctx *)ctx;
    if (!c)
        return -1;
    if (n == 0)
        return 0;
    cudaSetDevice(c->device);
    if (grow(c, 0, sizeof(ResGeom) * n) || grow(c, 1, n) || grow(c, 2, sizeof(uint32_t) * 2 * n) ||
        grow(c, 3, sizeof(HbStruct) * (size_t)nstruct) || grow(c, 4, sizeof(int32_t) * 4 * n) ||
        grow(c, 5, sizeof(double) * 4 * n) || grow(c, 6, sizeof(int)) || grow(c, 13, sizeof(uint32_t) * ncs) ||
        grow(c, 14, sizeof(uint32_t) * (nitems + 1)))
        return -1;
    ResGeom *d_res = (ResGeom *)c->buf[0];
    uint8_t *d_pro = (uint8_t *)c->buf[1];
    uint32_t *d_rc = (uint32_t *)c->buf[2];
    HbStruct *d_st = (HbStruct *)c->buf[3];
    int32_t *d_p = (int32_t *)c->buf[4];
    double *d_e = (double *)c->buf[5];
    int *d_nan = (int *)c->buf[6];
    uint32_t *d_cs = (uint32_t *)c->buf[13], *d_it = (uint32_t *)c->buf[14];
    cudaMemcpy(d_res, geom, sizeof(ResGeom) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pro, pro, n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rc, rcell, sizeof(uint32_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rc + n, rsid, sizeof(uint32_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_st, st, sizeof(HbStruct) * (size_t)nstruct, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cs, cstart, sizeof(uint32_t) * ncs, cudaMemcpyHostToDevice);
    cudaMemcpy(d_it, items, sizeof(uint32_t) * nitems, cudaMemcpyHostToDevice);
    cudaMemset(d_nan, 0, sizeof(int));
    int bs = 128;
    dssp_hbond_kernel<<<(unsigned)((n + bs - 1) / bs), bs>>>(n, d_res, d_pro, d_rc, d_rc + n, d_st, d_cs, d_it, d_p, d_e,
                                                             d_p + 2 * n, d_e + 2 * n, d_nan);
    if (cudaGetLastError() != cudaSuccess)
        return -1;
    cudaMemcpy(ap, d_p, sizeof(int32_t) * 2 * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(dp, d_p + 2 * n, sizeof(int32_t) * 2 * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(ae, d_e, sizeof(double) * 2 * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(de, d_e + 2 * n, sizeof(double) * 2 * n, cudaMemcpyDeviceToHost);
    int nan = 0;
    if (cudaMemcpy(&nan, d_nan, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
        return -1;
    return nan ? 2 : 0;
}

// ---------------------------------------------------------- accessibility

struct AccStruct {
    uint64_t atom_base;  // first atom (cell-sorted) of the structure
    uint64_t cell_base;  // offset of its cell_start array
    int32_t dims[3];
    int32_t pad;
};

// Exact candidate geometry, recomputed from global memory whenever the
// float pre-test cannot decide (same double expressions as the CPU).
__device__ __forceinline__ bool exact_free(const double *X, const double *Y, const double *Z, const uint8_t *cls, uint64_t g, double ax,
                                           double ay, double az, double px, double py, double pz)
{
    double lx = X[g] - ax, ly = Y[g] - ay, lz = Z[g] - az;
    double qx = px - lx, qy = py - ly, qz = pz - lz;
    double d = qx * qx + qy * qy + qz * qz;
    return c_rr[cls[g]] < d;
}

__global__ void __launch_bounds__(32 * WARPS_PER_BLOCK)
dssp_acc_kernel(uint64_t natoms, const double *__restrict__ X, const double *__restrict__ Y, const double *__restrict__ Z,
                const uint8_t *__restrict__ cls, const uint32_t *__restrict__ cell, const uint32_t *__restrict__ sid,
                const AccStruct *__restrict__ st, const uint32_t *__restrict__ cstart, const double *__restrict__ dots,
                const float *__restrict__ unit, uint16_t *__restrict__ out)
{
    __shared__ float u_x[NDOTS], u_y[NDOTS], u_z[NDOTS];
    __shared__ float f_x[WARPS_PER_BLOCK][MAXC], f_y[WARPS_PER_BLOCK][MAXC], f_z[WARPS_PER_BLOCK][MAXC], f_rr[WARPS_PER_BLOCK][MAXC];
    __shared__ uint32_t f_g[WARPS_PER_BLOCK][MAXC];
    for (int i = threadIdx.x; i < NDOTS; i += blockDim.x) {
        u_x[i] = unit[i];
        u_y[i] = unit[NDOTS + i];
        u_z[i] = unit[2 * NDOTS + i];
    }
    __syncthreads();
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint64_t a = (uint64_t)blockIdx.x * WARPS_PER_BLOCK + w;
    if (a >= natoms)
        return;
    const AccStruct S = st[sid[a]];
    const double ax = X[a], ay = Y[a], az = Z[a];
    const int ca = cls[a];
    const double ra1 = c_r1[ca];
    const uint32_t c = cell[a];
    const int dx = S.dims[0], dy = S.dims[1], dz = S.dims[2];
    const int cx = (int)(c % (uint32_t)dx), cy = (int)((c / (uint32_t)dx) % (uint32_t)dy), cz = (int)(c / ((uint32_t)dx * (uint32_t)dy));
    const uint32_t *cs = cstart + S.cell_base;
    const float R = c_r1f[ca];
    const double *DX = dots + (ca * 3 + 0) * NDOTS, *DY = dots + (ca * 3 + 1) * NDOTS, *DZ = dots + (ca * 3 + 2) * NDOTS;
    const float G = 1e-3f;
    // lane handles dots lane + 32*q (q < 13); bit q set = dot already covered
    uint32_t covered = 0;
    // Candidates are taken MAXC at a time in scan order; a second pass over
    // the cells only happens for very crowded atoms.
    for (int c0 = 0;; c0 += MAXC) {
        int n = 0;
        for (int z = max(cz - 1, 0); z <= min(cz + 1, dz - 1); ++z) {
            for (int y = max(cy - 1, 0); y <= min(cy + 1, dy - 1); ++y) {
                int row = (z * dy + y) * dx;
                uint32_t rs = cs[row + max(cx - 1, 0)], re = cs[row + min(cx + 1, dx - 1) + 1];
                for (uint32_t j0 = rs; j0 < re; j0 += 32) {
                    uint32_t j = j0 + lane;
                    bool keep = false;
                    double bx = 0, by = 0, bz = 0;
                    int cb = 0;
                    if (j < re) {
                        uint64_t g = S.atom_base + j;
                        bx = X[g];
                        by = Y[g];
                        bz = Z[g];
                        cb = cls[g];
                        double ddx = ax - bx, ddy = ay - by, ddz = az - bz;
                        double dist = ddx * ddx + ddy * ddy + ddz * ddz;
                        double t = ra1 + c_r1[cb];
                        t = t * t;
                        keep = dist < t && dist > 0.0001;
                    }
                    unsigned m = __ballot_sync(0xffffffffu, keep);
                    if (keep) {
                        int pos = n + __popc(m & ((1u << lane) - 1)) - c0;
                        if (pos >= 0 && pos < MAXC) {
                            f_x[w][pos] = (float)(bx - ax);
                            f_y[w][pos] = (float)(by - ay);
                            f_z[w][pos] = (float)(bz - az);
                            f_rr[w][pos] = c_rrf[cb];
                            f_g[w][pos] = j;
                        }
                    }
                    n += __popc(m);
                }
            }
        }
        __syncwarp();
        const int nc = min(n - c0, MAXC);
        for (int q = 0; q * 32 + lane < NDOTS; ++q) {
            if ((covered >> q) & 1)
                continue;
            const int i = q * 32 + lane;
            float px = u_x[i] * R, py = u_y[i] * R, pz = u_z[i] * R;
            for (int k = 0; k < nc; ++k) {
                float ex = px - f_x[w][k], ey = py - f_y[w][k], ez = pz - f_z[w][k];
                float d = ex * ex + ey * ey + ez * ez;
                float r = f_rr[w][k];
                if (d > r + G)
                    continue;   // certainly outside this sphere
                if (d < r - G || !exact_free(X, Y, Z, cls, S.atom_base + f_g[w][k], ax, ay, az, DX[i], DY[i], DZ[i])) {
                    covered |= 1u << q;
                    break;
                }
            }
        }
        __syncwarp();   // the chunk buffers are rewritten by the next pass
        if (n <= c0 + MAXC)
            break;
    }
    int nfree = 0;
    for (int q = 0; q * 32 + lane < NDOTS; ++q)
        nfree += ((covered >> q) & 1) ? 0 : 1;
    for (int o = 16; o > 0; o >>= 1)
        nfree += __shfl_down_sync(0xffffffffu, nfree, o);
    if (lane == 0)
        out[a] = (uint16_t)nfree;
}

extern "C" EXPORT int dssp_cuda_acc(void *ctx, uint64_t natoms, const double *x, const double *y, const double *z, const uint8_t *cls,
                             const uint32_t *cell, const uint32_t *sid, int nstruct, const AccStruct *st, uint64_t ncstart,
                             const uint32_t *cstart, uint16_t *out)
{
    Ctx *c = (Ctx *)ctx;
    if (!c)
        return -1;
    if (natoms == 0)
        return 0;
    cudaSetDevice(c->device);
    size_t nd = sizeof(double) * natoms;
    if (grow(c, 7, 3 * nd) || grow(c, 8, natoms) || grow(c, 9, sizeof(uint32_t) * 2 * natoms) ||
        grow(c, 10, sizeof(AccStruct) * (size_t)nstruct) || grow(c, 11, sizeof(uint32_t) * ncstart) ||
        grow(c, 12, sizeof(uint16_t) * natoms))
        return -1;
    double *d_x = (double *)c->buf[7];
    uint8_t *d_cls = (uint8_t *)c->buf[8];
    uint32_t *d_cell = (uint32_t *)c->buf[9];
    AccStruct *d_st = (AccStruct *)c->buf[10];
    uint32_t *d_cs = (uint32_t *)c->buf[11];
    uint16_t *d_out = (uint16_t *)c->buf[12];
    cudaMemcpy(d_x, x, nd, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x + natoms, y, nd, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x + 2 * natoms, z, nd, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cls, cls, natoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cell, cell, sizeof(uint32_t) * natoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cell + natoms, sid, sizeof(uint32_t) * natoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_st, st, sizeof(AccStruct) * (size_t)nstruct, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cs, cstart, sizeof(uint32_t) * ncstart, cudaMemcpyHostToDevice);
    uint64_t blocks = (natoms + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    dssp_acc_kernel<<<(unsigned)blocks, 32 * WARPS_PER_BLOCK>>>(natoms, d_x, d_x + natoms, d_x + 2 * natoms, d_cls, d_cell,
                                                                d_cell + natoms, d_st, d_cs, c->dots, c->unit, d_out);
    if (cudaGetLastError() != cudaSuccess)
        return -1;
    if (cudaMemcpy(out, d_out, sizeof(uint16_t) * natoms, cudaMemcpyDeviceToHost) != cudaSuccess)
        return -1;
    return 0;
}
