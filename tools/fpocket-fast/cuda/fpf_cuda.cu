// fpocket-fast CUDA backend: Monte-Carlo pocket volumes for a whole batch of
// pockets in one launch. Loaded at runtime with dlopen (libfpocket_fast_cuda.so
// for CUDA 13, libfpocket_fast_cuda_cu12.so for CUDA 12); the host binary
// never links against CUDA. Built with --fmad=false so every float operation
// matches the CPU kernels bit for bit.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../csrc/fpf_mc.h"

#define FPF_API extern "C" __attribute__((visibility("default")))

__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__global__ void mc_kernel(const FpfMcJob *__restrict__ jobs, const uint64_t *__restrict__ job_start, int njobs,
                          uint64_t total, const uint32_t *__restrict__ cell_start, const float *__restrict__ sx,
                          const float *__restrict__ sy, const float *__restrict__ sz, const float *__restrict__ sr2,
                          uint32_t *__restrict__ counts) {
    uint64_t g = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = g < total;
    int jb = 0;
    uint32_t rep = 0;
    bool hit = false;
    if (valid) {
        int lo = 0, hi = njobs - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (job_start[mid] <= g) lo = mid; else hi = mid - 1;
        }
        jb = lo;
        const FpfMcJob j = jobs[jb];
        uint64_t s = g - job_start[jb];
        rep = (uint32_t)(s / j.niter);
        uint64_t b = j.seed + s * 2u;
        uint64_t h1 = mix64(b);
        uint64_t h2 = mix64(b + 1u);
        const float K = 1.0f / 16777216.0f;
        float ux = __fmul_rn((float)(h1 >> 40), K);
        float uy = __fmul_rn((float)((h1 >> 16) & 0xffffffULL), K);
        float uz = __fmul_rn((float)(h2 >> 40), K);
        float x = __fadd_rn(j.bmin[0], __fmul_rn(ux, __fsub_rn(j.bmax[0], j.bmin[0])));
        float y = __fadd_rn(j.bmin[1], __fmul_rn(uy, __fsub_rn(j.bmax[1], j.bmin[1])));
        float z = __fadd_rn(j.bmin[2], __fmul_rn(uz, __fsub_rn(j.bmax[2], j.bmin[2])));
        long ix = (long)(((double)x - j.lo[0]) * (1.0 / j.cs[0]));
        long iy = (long)(((double)y - j.lo[1]) * (1.0 / j.cs[1]));
        long iz = (long)(((double)z - j.lo[2]) * (1.0 / j.cs[2]));
        ix = ix < 0 ? 0 : (ix > j.dims[0] - 1 ? j.dims[0] - 1 : ix);
        iy = iy < 0 ? 0 : (iy > j.dims[1] - 1 ? j.dims[1] - 1 : iy);
        iz = iz < 0 ? 0 : (iz > j.dims[2] - 1 ? j.dims[2] - 1 : iz);
        uint32_t c = (uint32_t)((iz * j.dims[1] + iy) * j.dims[0] + ix);
        const uint32_t *cs = cell_start + j.cell_off;
        uint32_t a = j.sph_off + cs[c], e = j.sph_off + cs[c + 1];
        for (uint32_t k = a; k < e; k++) {
            float xt = __fsub_rn(sx[k], x), yt = __fsub_rn(sy[k], y), zt = __fsub_rn(sz[k], z);
            float d = __fadd_rn(__fmul_rn(xt, xt), __fmul_rn(yt, yt));
            d = __fadd_rn(d, __fmul_rn(zt, zt));
            if (sr2[k] > d) { hit = true; break; }
        }
    }
    // warp aggregation: consecutive samples usually share (job, repetition)
    unsigned key = valid && hit ? (unsigned)(jb * FPF_MC_REPS + rep) : 0xffffffffu;
    unsigned peers = __match_any_sync(0xffffffffu, key);
    if (key != 0xffffffffu) {
        int leader = __ffs(peers) - 1;
        if ((int)(threadIdx.x & 31) == leader) atomicAdd(&counts[key], (unsigned)__popc(peers));
    }
}

struct Pool {
    void *p;
    size_t cap;
};

static int g_dev = -1;
static Pool g_pools[9];

static int ensure(Pool *pl, size_t bytes) {
    if (pl->cap >= bytes) return 0;
    if (pl->p) cudaFree(pl->p);
    pl->p = NULL;
    pl->cap = 0;
    size_t want = bytes + bytes / 4 + 4096;
    if (cudaMalloc(&pl->p, want) != cudaSuccess) return -1;
    pl->cap = want;
    return 0;
}

// Returns the number of usable devices (0 when none) and the first device name.
FPF_API int fpf_cuda_probe(char *name, int name_len, int *runtime_version, int *driver_version) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) {
        cudaGetLastError();
        return 0;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 0;
    if (name && name_len > 0) {
        strncpy(name, prop.name, (size_t)name_len - 1);
        name[name_len - 1] = 0;
    }
    if (runtime_version) cudaRuntimeGetVersion(runtime_version);
    if (driver_version) cudaDriverGetVersion(driver_version);
    return n;
}

FPF_API int fpf_cuda_init(int device) {
    if (cudaSetDevice(device) != cudaSuccess) return -1;
    // force context creation and a first kernel-image load to fail early
    if (cudaFree(0) != cudaSuccess) return -2;
    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, mc_kernel) != cudaSuccess) return -3;
    g_dev = device;
    return 0;
}

// counts: njobs * FPF_MC_REPS. Returns 0 on success, a CUDA error code otherwise.
FPF_API int fpf_cuda_mc(const FpfMcJob *jobs, int njobs, const uint32_t *cell_start, uint64_t n_cell_start,
                        const float *sx, const float *sy, const float *sz, const float *sr2, uint64_t n_sph,
                        uint32_t *counts) {
    if (g_dev < 0) return -1;
    if (njobs <= 0) return 0;
    uint64_t *job_start = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)njobs);
    if (!job_start) return -4;
    uint64_t total = 0;
    for (int i = 0; i < njobs; i++) {
        job_start[i] = total;
        total += (uint64_t)jobs[i].niter * FPF_MC_REPS;
    }
    size_t sz_jobs = sizeof(FpfMcJob) * (size_t)njobs, sz_js = sizeof(uint64_t) * (size_t)njobs;
    size_t sz_cs = sizeof(uint32_t) * (size_t)n_cell_start, sz_s = sizeof(float) * (size_t)(n_sph ? n_sph : 1);
    size_t sz_cnt = sizeof(uint32_t) * (size_t)njobs * FPF_MC_REPS;
    int rc = 0;
    if (ensure(&g_pools[0], sz_jobs) || ensure(&g_pools[1], sz_js) || ensure(&g_pools[2], sz_cs) ||
        ensure(&g_pools[3], sz_s) || ensure(&g_pools[4], sz_s) || ensure(&g_pools[5], sz_s) ||
        ensure(&g_pools[6], sz_s) || ensure(&g_pools[7], sz_cnt)) {
        free(job_start);
        return -5;
    }
#define FPF_TRY(call)                                  \
    do {                                               \
        cudaError_t e_ = (call);                       \
        if (e_ != cudaSuccess) {                       \
            free(job_start);                           \
            return (int)e_;                            \
        }                                              \
    } while (0)
    FPF_TRY(cudaMemcpy(g_pools[0].p, jobs, sz_jobs, cudaMemcpyHostToDevice));
    FPF_TRY(cudaMemcpy(g_pools[1].p, job_start, sz_js, cudaMemcpyHostToDevice));
    FPF_TRY(cudaMemcpy(g_pools[2].p, cell_start, sz_cs, cudaMemcpyHostToDevice));
    if (n_sph) {
        FPF_TRY(cudaMemcpy(g_pools[3].p, sx, sz_s, cudaMemcpyHostToDevice));
        FPF_TRY(cudaMemcpy(g_pools[4].p, sy, sz_s, cudaMemcpyHostToDevice));
        FPF_TRY(cudaMemcpy(g_pools[5].p, sz, sz_s, cudaMemcpyHostToDevice));
        FPF_TRY(cudaMemcpy(g_pools[6].p, sr2, sz_s, cudaMemcpyHostToDevice));
    }
    FPF_TRY(cudaMemset(g_pools[7].p, 0, sz_cnt));
#undef FPF_TRY
    free(job_start);
    if (total > 0) {
        unsigned threads = 256;
        uint64_t blocks = (total + threads - 1) / threads;
        if (blocks > 0x7fffffffULL) return -6; /* exceeds gridDim.x */
        mc_kernel<<<(unsigned)blocks, threads>>>((const FpfMcJob *)g_pools[0].p, (const uint64_t *)g_pools[1].p, njobs,
                                                 total, (const uint32_t *)g_pools[2].p, (const float *)g_pools[3].p,
                                                 (const float *)g_pools[4].p, (const float *)g_pools[5].p,
                                                 (const float *)g_pools[6].p, (uint32_t *)g_pools[7].p);
        cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) return (int)le;
    }
    cudaError_t e = cudaMemcpy(counts, g_pools[7].p, sz_cnt, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) rc = (int)e;
    return rc;
}

FPF_API void fpf_cuda_vram(uint64_t *used_pool_bytes) {
    size_t t = 0;
    for (int i = 0; i < 9; i++) t += g_pools[i].cap;
    if (used_pool_bytes) *used_pool_bytes = t;
}
