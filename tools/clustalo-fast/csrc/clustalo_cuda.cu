// CUDA backend for clustalo-fast: exact Clustal Omega k-tuple (ktup = 1) pair distances.
//
// One warp per sequence pair. The warp counts diagonal matches in shared memory; lane 0 then
// runs the reference selection of significant diagonals (quicksort restricted to the
// top positions) and the fragment chaining as a prefix-max Fenwick tree over seq2 columns,
// processing hits in exactly the reference order. Results are bit-identical to the CPU path.
//
// Built twice (CUDA 13 and CUDA 12) with a static cudart and loaded with dlopen at runtime.

#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#include "clustalo_cuda.h"

namespace {

struct Ctx {
    int dev;
    int sms;
    int smem_optin;
    int n;
    int limit;
    int8_t *d_codes;
    uint64_t *d_code_off;
    int32_t *d_lens;
    uint32_t *d_occ_start;
    uint32_t *d_occ_pos;
    uint64_t *d_occ_off;
    // reusable per-call buffers
    uint32_t *d_pairs;
    uint32_t *d_mals;
    double *d_out;
    int32_t *d_acc;
    size_t seq_bytes;
    size_t cap_pairs;
    size_t cap_acc;
    size_t vram_now;
    size_t vram_peak;
};

#define CK(x)                                    \
    do {                                         \
        cudaError_t e_ = (x);                    \
        if (e_ != cudaSuccess) return (int)e_;   \
    } while (0)

int dalloc(Ctx *c, void **p, size_t bytes) {
    CK(cudaMalloc(p, bytes ? bytes : 1));
    c->vram_now += bytes;
    if (c->vram_now > c->vram_peak) c->vram_peak = c->vram_now;
    return 0;
}

void dfree(Ctx *c, void *p, size_t bytes) {
    if (p) {
        cudaFree(p);
        c->vram_now -= bytes;
    }
}

__device__ void quick_select(int32_t *a1, int32_t *a2, int size, int t0, int t1) {
    int lst[64], ust[64];
    lst[1] = 1;
    ust[1] = size - 1;
    int p = 1;
    while (p > 0) {
        int lo = lst[p], hi = ust[p];
        if (!(lo < hi && lo <= t1 && hi >= t0)) {
            p--;
            continue;
        }
        int i = lo - 1;
        int j = hi;
        int piv = a1[j];
        while (i < j) {
            i++;
            while (a1[i] < piv) i++;
            j--;
            while (j > i) {
                if (a1[j] <= piv) break;
                j--;
            }
            if (i < j) {
                int t = a1[i]; a1[i] = a1[j]; a1[j] = t;
                t = a2[i]; a2[i] = a2[j]; a2[j] = t;
            }
        }
        j = ust[p];
        {
            int t = a1[i]; a1[i] = a1[j]; a1[j] = t;
            t = a2[i]; a2[i] = a2[j]; a2[j] = t;
        }
        if (i - lst[p] < ust[p] - i) {
            lst[p + 1] = lst[p];
            ust[p + 1] = i - 1;
            lst[p] = i + 1;
        } else {
            lst[p + 1] = i + 1;
            ust[p + 1] = ust[p];
            ust[p] = i - 1;
        }
        p++;
    }
}

struct Params {
    const int8_t *codes;
    const uint64_t *code_off;
    const int32_t *lens;
    const uint32_t *occ_start;
    const uint32_t *occ_pos;
    const uint64_t *occ_off;
    int limit;
    const uint32_t *pairs;
    const uint32_t *mals;
    int npairs;
    int signif, window, wind_gap, max_res_code;
    int tlmax, l2max, fragmax;
    int32_t *acc;
    double *out;
};

__global__ void __launch_bounds__(32) ktuple_kernel(Params P) {
    extern __shared__ unsigned char smem[];
    int32_t *displ = (int32_t *)smem;
    int32_t *diag = displ + (P.tlmax + 1);
    size_t off = (size_t)2 * (P.tlmax + 1) * sizeof(int32_t);
    off = (off + 7) & ~(size_t)7;
    long long *fen = (long long *)(smem + off);
    __shared__ int s_ranges[2 * 16];
    __shared__ int s_nr;
    const int lane = threadIdx.x;
    int32_t *acc_fs = P.acc + (size_t)blockIdx.x * 3 * P.fragmax;
    int32_t *acc_i = acc_fs + P.fragmax;
    int32_t *acc_j = acc_i + P.fragmax;

    for (int pi = blockIdx.x; pi < P.npairs; pi += gridDim.x) {
        const uint32_t a = P.pairs[2 * pi], b = P.pairs[2 * pi + 1];
        const int l1 = P.lens[a], l2 = P.lens[b];
        const int tl1 = l1 + l2 - 1;
        const int mal = (int)P.mals[pi];
        const int8_t *c1 = P.codes + P.code_off[a];
        const int8_t *c2 = P.codes + P.code_off[b];
        for (int i = lane + 1; i <= tl1; i += 32) {
            displ[i] = 0;
            diag[i] = i;
        }
        __syncwarp();
        // diagonal match counts (order-free integer sums)
        const uint32_t *os1 = P.occ_start + (size_t)a * (P.limit + 2);
        const uint32_t *os2 = P.occ_start + (size_t)b * (P.limit + 2);
        const uint32_t *op1 = P.occ_pos + P.occ_off[a];
        const uint32_t *op2 = P.occ_pos + P.occ_off[b];
        for (int c = 1; c <= P.limit; c++) {
            uint32_t a0 = os1[c], a1 = os1[c + 1];
            uint32_t b0 = os2[c], b1 = os2[c + 1];
            if (a0 == a1 || b0 == b1) continue;
            for (uint32_t ia = a0; ia < a1; ia++) {
                int base = (int)op1[ia] + l2;
                for (uint32_t ib = b0 + lane; ib < b1; ib += 32) atomicAdd(&displ[base - (int)op2[ib]], 1);
            }
        }
        __syncwarp();
        if (lane == 0) {
            int j = tl1 - P.signif + 1;
            if (j < 1) j = 1;
            quick_select(displ, diag, tl1, j, tl1 - 1);
            int wl[16], wh[16], nw = 0;
            for (int i = tl1; i >= j; i--) {
                if (displ[i] > 0 && nw < 16) {
                    int pos = diag[i];
                    int l = (1 > pos - P.window) ? 1 : pos - P.window;
                    int m = (tl1 < pos + P.window) ? tl1 : pos + P.window;
                    wl[nw] = l;
                    wh[nw] = m;
                    nw++;
                }
            }
            // sort windows by (lo, hi) and merge into disjoint ascending ranges
            for (int x = 1; x < nw; x++) {
                int kl = wl[x], kh = wh[x], y = x - 1;
                while (y >= 0 && (wl[y] > kl || (wl[y] == kl && wh[y] > kh))) {
                    wl[y + 1] = wl[y];
                    wh[y + 1] = wh[y];
                    y--;
                }
                wl[y + 1] = kl;
                wh[y + 1] = kh;
            }
            int nr = 0;
            for (int x = 0; x < nw; x++) {
                if (nr > 0 && wl[x] <= s_ranges[2 * (nr - 1) + 1] + 1) {
                    if (wh[x] > s_ranges[2 * (nr - 1) + 1]) s_ranges[2 * (nr - 1) + 1] = wh[x];
                } else {
                    s_ranges[2 * nr] = wl[x];
                    s_ranges[2 * nr + 1] = wh[x];
                    nr++;
                }
            }
            s_nr = nr;
        }
        __syncwarp();
        for (int i = lane + 1; i <= tl1; i += 32) displ[i] = 0;
        for (int i = lane; i <= l2; i += 32) fen[i] = 0;
        __syncwarp();
        if (lane == 0) {
            const int nr = s_nr;
            const int lim_frag = 2 * mal;
            int curr_frag = 0, max_fs = 0;
            int npend = 0;
            int pj[64];
            long long pk[64];
            for (int i = 1; i <= l1; i++) {
                for (int q = 0; q < npend; q++) {
                    long long key = pk[q];
                    for (int x = pj[q]; x <= l2; x += x & (-x))
                        if (fen[x] < key) fen[x] = key;
                }
                npend = 0;
                const int r = c1[i];
                if (r < 0 || r > P.max_res_code) continue;
                for (int q = 0; q < nr; q++) {
                    const int dlo = s_ranges[2 * q], dhi = s_ranges[2 * q + 1];
                    int vhi = i + l2 - dlo;
                    if (vhi > l2) vhi = l2;
                    int vlo = i + l2 - dhi;
                    if (vlo < 1) vlo = 1;
                    for (int vn2 = vhi; vn2 >= vlo; vn2--) {
                        if (c2[vn2] != r) continue;
                        const int osptr = i - vn2 + l2;
                        long long best = 0;
                        for (int x = vn2 - 1; x > 0; x &= x - 1)
                            if (fen[x] > best) best = fen[x];
                        int fs;
                        if (best == 0) {
                            fs = 1;
                        } else {
                            const int nx = (int)(best & 0xffffffffLL);
                            const int fsn = acc_fs[nx], tv1 = acc_i[nx], tv2 = acc_j[nx];
                            if (i - vn2 == tv1 - tv2) {
                                fs = fsn + 1;
                            } else {
                                const int d = displ[osptr];
                                int subt1;
                                if (d == 0) {
                                    subt1 = 1;
                                } else if (i > acc_i[d]) {
                                    subt1 = acc_fs[d] + 1;
                                } else {
                                    subt1 = acc_fs[d] + (i - acc_i[d]);
                                }
                                const int subt2 = fsn - P.wind_gap + 1;
                                fs = subt2 > subt1 ? subt2 : subt1;
                            }
                        }
                        curr_frag++;
                        if (curr_frag >= lim_frag) goto done;
                        displ[osptr] = curr_frag;
                        acc_fs[curr_frag] = fs;
                        acc_i[curr_frag] = i;
                        acc_j[curr_frag] = vn2;
                        if (fs > max_fs) max_fs = fs;
                        pj[npend] = vn2;
                        pk[npend] = ((long long)fs << 32) | (long long)curr_frag;
                        npend++;
                    }
                }
            }
        done:
            double calc = 0.0;
            if (max_fs != 0) {
                const double dsr = (double)(l1 < l2 ? l1 : l2);
                calc = ((double)max_fs / dsr) * 100.0;
            }
            P.out[pi] = (100.0 - calc) / 100.0;
        }
        __syncwarp();
    }
}

}  // namespace

extern "C" {

void *cf_init(int dev, char *name, size_t name_len, int *cc_major, int *cc_minor) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= dev) return NULL;
    if (cudaSetDevice(dev) != cudaSuccess) return NULL;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return NULL;
    // force context creation; fails cleanly on driver/runtime mismatch
    if (cudaFree(0) != cudaSuccess) return NULL;
    Ctx *c = (Ctx *)calloc(1, sizeof(Ctx));
    if (!c) return NULL;
    c->dev = dev;
    c->sms = prop.multiProcessorCount;
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    c->smem_optin = optin;
    if (name && name_len) {
        strncpy(name, prop.name, name_len - 1);
        name[name_len - 1] = 0;
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return c;
}

void cf_destroy(void *ctx) {
    Ctx *c = (Ctx *)ctx;
    if (!c) return;
    cudaSetDevice(c->dev);
    cudaFree(c->d_codes);
    cudaFree(c->d_code_off);
    cudaFree(c->d_lens);
    cudaFree(c->d_occ_start);
    cudaFree(c->d_occ_pos);
    cudaFree(c->d_occ_off);
    cudaFree(c->d_pairs);
    cudaFree(c->d_mals);
    cudaFree(c->d_out);
    cudaFree(c->d_acc);
    free(c);
}

unsigned long long cf_peak_vram(void *ctx) { return ctx ? ((Ctx *)ctx)->vram_peak : 0; }

int cf_upload_seqs(void *ctx, int n, const int8_t *codes, unsigned long long codes_len, const uint64_t *code_off,
                   const int32_t *lens, int limit, const uint32_t *occ_start, const uint32_t *occ_pos,
                   unsigned long long occ_len, const uint64_t *occ_off) {
    Ctx *c = (Ctx *)ctx;
    CK(cudaSetDevice(c->dev));
    if (c->d_codes) {
        cudaFree(c->d_codes);
        cudaFree(c->d_code_off);
        cudaFree(c->d_lens);
        cudaFree(c->d_occ_start);
        cudaFree(c->d_occ_pos);
        cudaFree(c->d_occ_off);
        c->vram_now -= c->seq_bytes;
        c->d_codes = NULL;
    }
    c->seq_bytes = codes_len + n * (2 * sizeof(uint64_t) + sizeof(int32_t)) + (size_t)n * (limit + 2) * sizeof(uint32_t) +
                   occ_len * sizeof(uint32_t);
    int rc;
    if ((rc = dalloc(c, (void **)&c->d_codes, codes_len))) return rc;
    if ((rc = dalloc(c, (void **)&c->d_code_off, n * sizeof(uint64_t)))) return rc;
    if ((rc = dalloc(c, (void **)&c->d_lens, n * sizeof(int32_t)))) return rc;
    if ((rc = dalloc(c, (void **)&c->d_occ_start, (size_t)n * (limit + 2) * sizeof(uint32_t)))) return rc;
    if ((rc = dalloc(c, (void **)&c->d_occ_pos, occ_len * sizeof(uint32_t)))) return rc;
    if ((rc = dalloc(c, (void **)&c->d_occ_off, n * sizeof(uint64_t)))) return rc;
    CK(cudaMemcpy(c->d_codes, codes, codes_len, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c->d_code_off, code_off, n * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c->d_lens, lens, n * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c->d_occ_start, occ_start, (size_t)n * (limit + 2) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c->d_occ_pos, occ_pos, occ_len * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c->d_occ_off, occ_off, n * sizeof(uint64_t), cudaMemcpyHostToDevice));
    c->n = n;
    c->limit = limit;
    return 0;
}

int cf_ktuple(void *ctx, int npairs, const uint32_t *pairs, const uint32_t *mals, int batch_maxlen, int signif,
              int window, int wind_gap, int max_res_code, double *out) {
    Ctx *c = (Ctx *)ctx;
    if (npairs <= 0) return 0;
    CK(cudaSetDevice(c->dev));
    const int tlmax = 2 * batch_maxlen;
    const int l2max = batch_maxlen;
    size_t smem = (size_t)2 * (tlmax + 1) * sizeof(int32_t);
    smem = (smem + 7) & ~(size_t)7;
    smem += (size_t)(l2max + 1) * sizeof(long long);
    if ((int)smem > c->smem_optin) return CF_ERR_TOO_LONG;
    CK(cudaFuncSetAttribute(ktuple_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    int per_sm = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, ktuple_kernel, 32, smem));
    if (per_sm < 1) return CF_ERR_TOO_LONG;
    int grid = c->sms * per_sm;
    if (grid > npairs) grid = npairs;
    uint32_t maxmal = 0;
    for (int i = 0; i < npairs; i++)
        if (mals[i] > maxmal) maxmal = mals[i];
    // fragments per pair never exceed min(2 * mal, hits); hits <= l1 * (#significant diagonals)
    long long fragmax = 2LL * maxmal + 2;
    long long hitcap = (long long)batch_maxlen * 16 * 11 + 2;
    if (fragmax > hitcap) fragmax = hitcap;
    int rc;
    if ((size_t)npairs > c->cap_pairs) {
        dfree(c, c->d_pairs, c->cap_pairs * 2 * sizeof(uint32_t));
        dfree(c, c->d_mals, c->cap_pairs * sizeof(uint32_t));
        dfree(c, c->d_out, c->cap_pairs * sizeof(double));
        c->d_pairs = NULL;
        c->d_mals = NULL;
        c->d_out = NULL;
        c->cap_pairs = 0;
        if ((rc = dalloc(c, (void **)&c->d_pairs, (size_t)npairs * 2 * sizeof(uint32_t)))) return rc;
        if ((rc = dalloc(c, (void **)&c->d_mals, (size_t)npairs * sizeof(uint32_t)))) return rc;
        if ((rc = dalloc(c, (void **)&c->d_out, (size_t)npairs * sizeof(double)))) return rc;
        c->cap_pairs = npairs;
    }
    size_t acc_need = (size_t)grid * 3 * (size_t)fragmax;
    if (acc_need > c->cap_acc) {
        dfree(c, c->d_acc, c->cap_acc * sizeof(int32_t));
        c->d_acc = NULL;
        c->cap_acc = 0;
        if ((rc = dalloc(c, (void **)&c->d_acc, acc_need * sizeof(int32_t)))) return rc;
        c->cap_acc = acc_need;
    }
    CK(cudaMemcpy(c->d_pairs, pairs, (size_t)npairs * 2 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c->d_mals, mals, (size_t)npairs * sizeof(uint32_t), cudaMemcpyHostToDevice));
    Params P;
    P.codes = c->d_codes;
    P.code_off = c->d_code_off;
    P.lens = c->d_lens;
    P.occ_start = c->d_occ_start;
    P.occ_pos = c->d_occ_pos;
    P.occ_off = c->d_occ_off;
    P.limit = c->limit;
    P.pairs = c->d_pairs;
    P.mals = c->d_mals;
    P.npairs = npairs;
    P.signif = signif;
    P.window = window;
    P.wind_gap = wind_gap;
    P.max_res_code = max_res_code;
    P.tlmax = tlmax;
    P.l2max = l2max;
    P.fragmax = (int)fragmax;
    P.acc = c->d_acc;
    P.out = c->d_out;
    ktuple_kernel<<<grid, 32, smem>>>(P);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(out, c->d_out, (size_t)npairs * sizeof(double), cudaMemcpyDeviceToHost));
    return 0;
}

const char *cf_error_string(int code) {
    if (code == CF_ERR_TOO_LONG) return "sequences too long for the shared-memory k-tuple kernel";
    return cudaGetErrorString((cudaError_t)code);
}

int cf_runtime_version(void) {
    int v = 0;
    cudaRuntimeGetVersion(&v);
    return v;
}

}  // extern "C"
