// cdhit-fast CUDA backend: device-resident k-mer word index + word-filter counting.
// Loaded at runtime with dlopen; plain C ABI, no CUDA link dependency in the host binary.
//
// Index: postings are (key = word << 32 | local_rep, cnt). Two sorted levels:
//   frozen  - large, rebuilt rarely (merge of frozen + fresh, or a remap/compaction)
//   fresh   - postings of recent windows, re-sorted on every commit
// Per-word offsets for both levels are dense arrays of naan + 1 entries.
// Local representative ids grow with insertion order and remaps are monotone, so every
// word's frozen run followed by its fresh run is in ascending rep order.
//
// Counting: one thread block per query slot, shared-memory counters over chunks of reps;
// each warp walks the postings of one word.
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <climits>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <vector>

#define API extern "C" __attribute__((visibility("default")))

// All device memory is stream-ordered (cudaMallocAsync on the work stream, pool kept): a
// growing buffer never forces a device-wide synchronisation.
static cudaStream_t g_ast = 0;
template <class T> struct Buf {
    T* p = nullptr;
    size_t cap = 0;  // elements
    int need(size_t n) {
        if (cap >= n) return 0;
        if (p) cudaFreeAsync(p, g_ast);
        p = nullptr;
        size_t c = n + n / 2 + 4096;
        if (c < 2 * cap) c = 2 * cap;
        if (cudaMallocAsync((void**)&p, c * sizeof(T), g_ast) != cudaSuccess) {
            cudaGetLastError();
            c = n;
            if (cudaMallocAsync((void**)&p, c * sizeof(T), g_ast) != cudaSuccess) {
                cudaGetLastError();
                p = nullptr;
                cap = 0;
                return -1;
            }
        }
        cap = c;
        return 0;
    }
};

struct Level {
    Buf<uint64_t> key;
    Buf<uint32_t> cnt;
    Buf<uint32_t> off;
    size_t n = 0;
};

static struct {
    int ok = 0;
    int sms = 1;
    cudaStream_t st;
    size_t naan = 0;
    Level fz, fr;
    Buf<uint64_t> key_in, key_tmp;
    Buf<uint32_t> cnt_in, cnt_tmp;
    Buf<uint8_t> temp;
    Buf<uint32_t> remap;
    Buf<uint8_t> flags;
    Buf<uint32_t> qbuf, out;
    Buf<unsigned long long> counter;
    Buf<int> nsel;
    int key_bits = 64;
} g;

#define CK(x)                                    \
    do {                                         \
        if ((x) != cudaSuccess) return -__LINE__; \
    } while (0)

API int cdf_abi_version(void) { return 5; }

API int cdf_init(int device, char* name, int name_len, size_t* total_mem, int* cc) {
    const bool verbose = getenv("CDHIT_FAST_STATS") != nullptr;
    auto now = [] {
        timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        return t.tv_sec + t.tv_nsec * 1e-9;
    };
    const double t0 = now();
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return -1;
    const double t1 = now();
    if (device < 0 || device >= n) device = 0;
    if (cudaSetDevice(device) != cudaSuccess) return -2;
    if (cudaFree(nullptr) != cudaSuccess) return -2;  // create the context here
    const double t2 = now();
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess) return -3;
    if (name && name_len > 0) {
        strncpy(name, p.name, name_len - 1);
        name[name_len - 1] = 0;
    }
    if (total_mem) *total_mem = p.totalGlobalMem;
    if (cc) *cc = p.major * 10 + p.minor;
    g.sms = p.multiProcessorCount;
    if (cudaStreamCreateWithFlags(&g.st, cudaStreamNonBlocking) != cudaSuccess) return -4;
    g_ast = g.st;
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) {
        uint64_t keep = UINT64_MAX;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
    }
    if (g.counter.need(1) || g.nsel.need(1)) return -5;
    if (cudaMemsetAsync(g.counter.p, 0, 8, g.st) != cudaSuccess) return -6;
    if (cudaStreamSynchronize(g.st) != cudaSuccess) return -7;
    if (verbose) fprintf(stderr, "[cdhit-fast] cuda init: driver %.3fs context %.3fs rest %.3fs\n", t1 - t0, t2 - t1, now() - t2);
    g.ok = 1;
    return 0;
}

// off[w] = lower_bound(key, w << 32) for w in [0, naan]
__global__ void offsets_kernel(const uint64_t* __restrict__ key, size_t n, uint32_t* __restrict__ off, size_t naan) {
    for (size_t w = blockIdx.x * (size_t)blockDim.x + threadIdx.x; w <= naan; w += (size_t)gridDim.x * blockDim.x) {
        const uint64_t t = (uint64_t)w << 32;
        size_t lo = 0, hi = n;
        while (lo < hi) {
            size_t mid = (lo + hi) >> 1;
            if (key[mid] < t) lo = mid + 1;
            else hi = mid;
        }
        off[w] = (uint32_t)lo;
    }
}

static int build_offsets(Level& L) {
    if (L.off.need(g.naan + 1)) return -1;
    offsets_kernel<<<g.sms * 8, 256, 0, g.st>>>(L.key.p, L.n, L.off.p, g.naan);
    CK(cudaGetLastError());
    return 0;
}

// Sort (key_in, cnt_in)[0..n) into level L.
static int sort_into(Level& L, size_t n) {
    if (L.key.need(n + 1) || L.cnt.need(n + 1)) return -1;
    L.n = n;
    if (n > 0) {
        size_t tb = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, tb, g.key_in.p, L.key.p, g.cnt_in.p, L.cnt.p, (int)n, 0, g.key_bits, g.st);
        if (g.temp.need(tb)) return -2;
        CK(cub::DeviceRadixSort::SortPairs(g.temp.p, tb, g.key_in.p, L.key.p, g.cnt_in.p, L.cnt.p, (int)n, 0, g.key_bits, g.st));
    }
    return build_offsets(L);
}

API int cdf_tab_reset(size_t naan) {
    if (!g.ok) return -1;
    g.naan = naan;
    int b = 1;
    while (((size_t)1 << b) <= naan) b++;
    g.key_bits = 32 + b;
    g.fz.n = 0;
    g.fr.n = 0;
    if (build_offsets(g.fz) || build_offsets(g.fr)) return -2;
    return 0;
}

__global__ void unpack_kernel(uint64_t* __restrict__ k, uint32_t* __restrict__ c, const uint32_t* __restrict__ t, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        k[i] = ((uint64_t)t[3 * i] << 32) | t[3 * i + 1];
        c[i] = t[3 * i + 2];
    }
}

// Append postings given as (word, rep, cnt) triples. The fresh level is re-sorted; when it
// outgrows a quarter of the frozen level, both are merged into frozen.
API int cdf_tab_add(const uint32_t* trip, size_t n) {
    if (!g.ok) return -1;
    const bool merge = g.fr.n + n > g.fz.n / 4 + ((size_t)4 << 20);
    const size_t m = (merge ? g.fz.n : 0) + g.fr.n + n;
    if (g.key_in.need(m + 1) || g.cnt_in.need(m + 1) || g.cnt_tmp.need(3 * n + 1)) return -2;
    if (n) CK(cudaMemcpyAsync(g.cnt_tmp.p, trip, n * 12, cudaMemcpyHostToDevice, g.st));
    size_t pos = 0;
    if (merge && g.fz.n) {
        CK(cudaMemcpyAsync(g.key_in.p, g.fz.key.p, g.fz.n * 8, cudaMemcpyDeviceToDevice, g.st));
        CK(cudaMemcpyAsync(g.cnt_in.p, g.fz.cnt.p, g.fz.n * 4, cudaMemcpyDeviceToDevice, g.st));
        pos = g.fz.n;
    }
    if (g.fr.n) {
        CK(cudaMemcpyAsync(g.key_in.p + pos, g.fr.key.p, g.fr.n * 8, cudaMemcpyDeviceToDevice, g.st));
        CK(cudaMemcpyAsync(g.cnt_in.p + pos, g.fr.cnt.p, g.fr.n * 4, cudaMemcpyDeviceToDevice, g.st));
        pos += g.fr.n;
    }
    if (n) {
        unpack_kernel<<<g.sms * 8, 256, 0, g.st>>>(g.key_in.p + pos, g.cnt_in.p + pos, g.cnt_tmp.p, n);
        CK(cudaGetLastError());
    }
    int e;
    if (merge) {
        if ((e = sort_into(g.fz, m))) return e;
        g.fr.n = 0;
        if ((e = build_offsets(g.fr))) return e;
    } else {
        if ((e = sort_into(g.fr, m))) return e;
    }
    CK(cudaStreamSynchronize(g.st));
    return 0;
}

__global__ void remap_kernel(const uint64_t* __restrict__ kin, const uint32_t* __restrict__ cin, size_t n,
                             const uint32_t* __restrict__ remap, uint64_t* __restrict__ kout, uint32_t* __restrict__ cout,
                             uint8_t* __restrict__ flags) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint64_t k = kin[i];
        const uint32_t nr = remap[(uint32_t)k];
        flags[i] = nr != 0xffffffffu;
        kout[i] = (k & 0xffffffff00000000ull) | nr;
        cout[i] = cin[i];
    }
}

static int remap_level(Level& L) {
    if (L.n == 0) return build_offsets(L);
    if (g.key_in.need(L.n) || g.cnt_in.need(L.n) || g.flags.need(L.n)) return -1;
    remap_kernel<<<g.sms * 8, 256, 0, g.st>>>(L.key.p, L.cnt.p, L.n, g.remap.p, g.key_in.p, g.cnt_in.p, g.flags.p);
    CK(cudaGetLastError());
    size_t tb = 0, tb2 = 0;
    cub::DeviceSelect::Flagged(nullptr, tb, g.key_in.p, g.flags.p, L.key.p, g.nsel.p, (int)L.n, g.st);
    cub::DeviceSelect::Flagged(nullptr, tb2, g.cnt_in.p, g.flags.p, L.cnt.p, g.nsel.p, (int)L.n, g.st);
    if (tb2 > tb) tb = tb2;
    if (g.temp.need(tb)) return -2;
    CK(cub::DeviceSelect::Flagged(g.temp.p, tb, g.key_in.p, g.flags.p, L.key.p, g.nsel.p, (int)L.n, g.st));
    CK(cub::DeviceSelect::Flagged(g.temp.p, tb, g.cnt_in.p, g.flags.p, L.cnt.p, g.nsel.p, (int)L.n, g.st));
    int ns = 0;
    CK(cudaMemcpyAsync(&ns, g.nsel.p, 4, cudaMemcpyDeviceToHost, g.st));
    CK(cudaStreamSynchronize(g.st));
    L.n = (size_t)ns;
    return build_offsets(L);
}

// Drop / renumber local representatives: remap[old] = new id or 0xffffffff (drop).
// Must be monotone on kept ids.
API int cdf_tab_remap(const uint32_t* remap, size_t nloc) {
    if (!g.ok) return -1;
    if (g.remap.need(nloc + 1)) return -2;
    CK(cudaMemcpyAsync(g.remap.p, remap, nloc * 4, cudaMemcpyHostToDevice, g.st));
    int e;
    if ((e = remap_level(g.fz)) || (e = remap_level(g.fr))) return e;
    CK(cudaStreamSynchronize(g.st));
    return 0;
}

API size_t cdf_tab_size(void) { return g.fz.n + g.fr.n; }

struct LevelView {
    const uint64_t* key;
    const uint32_t* cnt;
    const uint32_t* off;
};

// ---------------------------------------------------------------------------------------
// Batch pipeline: candidate counting -> diag_test -> threshold, all on the device.
//
// Slot header (16 u32 per (query, strand) slot):
//   0 word_begin  1 word_end   2 limit   3 min count   4 kmax (int)   5 seq id   6 comp
//   7 len         8 aa1        9 aas (int)            10 band_width   11 index base (set here)
//   12 skip counting (pairs for this slot are supplied by the host)
// Words: (word, qcnt, j0) triples. Candidates: (slot, local rep, j0) triples.
// Survivors: (slot, local rep, j0, best_sum, band_left, band_center, band_right, 0);
// best_sum == INT_MIN means "diag_test not computed here" (CPU computes it).
#define HS 16

static Buf<uint8_t> g_res;
static Buf<uint64_t> g_soff;
static Buf<uint32_t> g_hdr, g_words, g_qidx, g_cand, g_seqmap, g_big, g_dz, g_dz2, g_rows, g_surv;
static Buf<uint8_t> g_cls;
static Buf<unsigned long long> g_ctr;  // [0] candidates [1] survivors [2] [4] [5] tier overflow [3] dp max cells
static size_t g_nloc = 0;
static size_t g_maxlen = 0;  // longest sequence of the run
static size_t dz_C = 0, dz_cap = 0, dz_n = 0;  // dense table: C u32 columns x cap reps

API int cdf_seqs(const uint8_t* res, size_t nres, const uint64_t* off, size_t nseq) {
    if (!g.ok) return -1;
    if (g_res.need(nres + 8) || g_soff.need(nseq + 1) || g_ctr.need(8)) return -2;
    CK(cudaMemcpyAsync(g_res.p, res, nres, cudaMemcpyHostToDevice, g.st));
    CK(cudaMemcpyAsync(g_soff.p, off, (nseq + 1) * 8, cudaMemcpyHostToDevice, g.st));
    CK(cudaStreamSynchronize(g.st));
    g_maxlen = 0;
    for (size_t i = 0; i < nseq; i++)
        if (off[i + 1] - off[i] > g_maxlen) g_maxlen = off[i + 1] - off[i];
    return 0;
}

// Per batch: local id -> sequence id, and class (0 = dead) of every local id.
API int cdf_block(const uint32_t* seqmap, const uint8_t* cls, size_t nloc) {
    if (!g.ok) return -1;
    if (g_seqmap.need(nloc + 1) || g_cls.need(nloc + 1)) return -2;
    if (nloc) {
        CK(cudaMemcpyAsync(g_seqmap.p, seqmap, nloc * 4, cudaMemcpyHostToDevice, g.st));
        CK(cudaMemcpyAsync(g_cls.p, cls, nloc, cudaMemcpyHostToDevice, g.st));
    }
    g_nloc = nloc;
    return 0;
}

// ---- dense count table (short words): column-major u32 (4 word counts per u32)
__global__ void dz_put(uint32_t* __restrict__ T, size_t cap, size_t C, size_t at, const uint32_t* __restrict__ rows, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n * C; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / C, c = i % C;
        T[c * cap + at + r] = rows[i];
    }
}
__global__ void dz_copy(uint32_t* __restrict__ dst, size_t dcap, const uint32_t* __restrict__ src, size_t scap, size_t C, size_t n,
                        const uint32_t* __restrict__ remap) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n * C; i += (size_t)gridDim.x * blockDim.x) {
        const size_t c = i / n, r = i % n;
        const uint32_t nr = remap ? remap[r] : (uint32_t)r;
        if (nr != 0xffffffffu) dst[c * dcap + nr] = src[c * scap + r];
    }
}
API int cdf_dense_reset(size_t stride_bytes) {
    dz_C = stride_bytes / 4;
    dz_n = 0;
    return 0;
}
// rows: n x stride bytes (row-major)
API int cdf_dense_add(const uint8_t* rows, size_t n) {
    if (!g.ok) return -1;
    if (!n) return 0;
    if (dz_n + n > dz_cap) {
        size_t nc = (dz_n + n) * 2 + 1024;
        if (g_dz2.need(nc * dz_C)) return -2;
        if (dz_n) {
            dz_copy<<<g.sms * 8, 256, 0, g.st>>>(g_dz2.p, nc, g_dz.p, dz_cap, dz_C, dz_n, nullptr);
            CK(cudaGetLastError());
        }
        std::swap(g_dz, g_dz2);
        dz_cap = nc;
    }
    if (g_rows.need(n * dz_C)) return -3;
    CK(cudaMemcpyAsync(g_rows.p, rows, n * dz_C * 4, cudaMemcpyHostToDevice, g.st));
    dz_put<<<g.sms * 8, 256, 0, g.st>>>(g_dz.p, dz_cap, dz_C, dz_n, g_rows.p, n);
    CK(cudaGetLastError());
    dz_n += n;
    CK(cudaStreamSynchronize(g.st));
    return 0;
}
API int cdf_dense_remap(const uint32_t* remap, size_t nloc) {
    if (!g.ok) return -1;
    if (g.remap.need(nloc + 1) || g_dz2.need(dz_cap * dz_C + 1)) return -2;
    CK(cudaMemcpyAsync(g.remap.p, remap, nloc * 4, cudaMemcpyHostToDevice, g.st));
    size_t kept = 0;
    for (size_t i = 0; i < nloc; i++) kept += remap[i] != 0xffffffffu;
    if (nloc) {
        dz_copy<<<g.sms * 8, 256, 0, g.st>>>(g_dz2.p, dz_cap, g_dz.p, dz_cap, dz_C, nloc, g.remap.p);
        CK(cudaGetLastError());
    }
    std::swap(g_dz, g_dz2);
    dz_n = kept;
    CK(cudaStreamSynchronize(g.st));
    return 0;
}

// ---- sparse counting (posting lists)
// One block per slot walks representatives in chunks of CCH ids: shared-memory counters,
// one warp per query word advancing a cursor through that word's (rep-sorted) postings of
// both levels, then a sweep that claims every rep reaching the minimum. The first shared
// query word index (j0) is tracked alongside the count; reps whose j0 exceeds kmax are dropped.
#define CCH 8192
__global__ void __launch_bounds__(512) count_kernel(LevelView A, LevelView B, const uint32_t* __restrict__ hdr,
                                                    const uint32_t* __restrict__ words, int nq, size_t nreps,
                                                    uint32_t* __restrict__ cur, size_t curcap, uint32_t* __restrict__ out,
                                                    size_t out_cap, unsigned long long* counter) {
    extern __shared__ uint32_t acc[];
    uint32_t* jm = acc + CCH;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarp = blockDim.x >> 5;
    uint32_t* cu = cur + (size_t)blockIdx.x * curcap;
    for (int q = blockIdx.x; q < nq; q += gridDim.x) {
        const uint32_t* h = hdr + HS * (size_t)q;
        if (h[12]) continue;
        const uint32_t wb = h[0], we = h[1];
        const size_t lim = h[2] < nreps ? h[2] : nreps;
        const uint32_t m = h[3] > 0 ? h[3] : 1;
        const int kmax = (int)h[4];
        for (uint32_t wi = wb + threadIdx.x; wi < we; wi += blockDim.x) {
            const uint32_t w = words[3 * (size_t)wi];
            cu[2 * (wi - wb)] = A.off[w];
            cu[2 * (wi - wb) + 1] = B.off[w];
        }
        for (size_t c0 = 0; c0 < lim; c0 += CCH) {
            const uint32_t n = (uint32_t)(lim - c0 < CCH ? lim - c0 : CCH);
            const uint32_t c1 = (uint32_t)c0 + n;
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                acc[i] = 0;
                jm[i] = 0xffffffffu;
            }
            __syncthreads();
            for (uint32_t wi = wb + warp; wi < we; wi += nwarp) {
                const uint32_t w = words[3 * (size_t)wi], qc = words[3 * (size_t)wi + 1], qj = words[3 * (size_t)wi + 2];
#pragma unroll
                for (int lv = 0; lv < 2; lv++) {
                    const LevelView& L = lv ? B : A;
                    uint32_t k = cu[2 * (wi - wb) + lv];
                    const uint32_t e = L.off[w + 1];
                    while (k < e) {
                        const uint32_t ix = k + lane;
                        bool in = false;
                        if (ix < e) {
                            const uint32_t r = (uint32_t)L.key[ix];
                            if (r < c1) {
                                in = true;
                                const uint32_t rc = L.cnt[ix];
                                atomicAdd(&acc[r - (uint32_t)c0], rc < qc ? rc : qc);
                                atomicMin(&jm[r - (uint32_t)c0], qj);
                            }
                        }
                        const int nin = __popc(__ballot_sync(0xffffffffu, in));
                        k += nin;
                        if (nin < 32) break;
                    }
                    if (lane == 0) cu[2 * (wi - wb) + lv] = k;
                }
            }
            __syncthreads();
            for (uint32_t base = 0; base < n; base += blockDim.x) {
                const uint32_t i = base + threadIdx.x;
                const bool hit = i < n && acc[i] >= m && (int)jm[i] <= kmax;
                const unsigned b = __ballot_sync(0xffffffffu, hit);
                if (b) {
                    unsigned long long p0 = 0;
                    if (lane == 0) p0 = atomicAdd(counter, (unsigned long long)__popc(b));
                    p0 = __shfl_sync(0xffffffffu, p0, 0);
                    if (hit) {
                        const unsigned long long p = p0 + __popc(b & ((1u << lane) - 1));
                        if (p < out_cap) {
                            out[3 * p] = (uint32_t)q;
                            out[3 * p + 1] = (uint32_t)c0 + i;
                            out[3 * p + 2] = jm[i];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ---- dense counting: one block per slot, threads over representatives
__global__ void __launch_bounds__(256) dense_kernel(const uint32_t* __restrict__ T, size_t cap, int C, const uint32_t* __restrict__ hdr,
                                                    const uint32_t* __restrict__ words, int nq, const uint8_t* __restrict__ cls,
                                                    size_t nloc, uint32_t* __restrict__ out, size_t out_cap,
                                                    unsigned long long* counter) {
    extern __shared__ uint32_t qrow[];
    for (int q = blockIdx.x; q < nq; q += gridDim.x) {
        const uint32_t* h = hdr + HS * (size_t)q;
        if (h[12]) continue;
        const uint32_t wb = h[0], we = h[1];
        const uint32_t m = h[3] > 0 ? h[3] : 1;
        const int kmax = (int)h[4];
        size_t n = h[2] < nloc ? h[2] : nloc;
        __syncthreads();
        for (int c = threadIdx.x; c < C; c += blockDim.x) qrow[c] = 0;
        __syncthreads();
        for (uint32_t wi = wb + threadIdx.x; wi < we; wi += blockDim.x) {
            const uint32_t w = words[3 * (size_t)wi], qc = words[3 * (size_t)wi + 1];
            atomicOr(&qrow[w >> 2], (qc & 0xffu) << ((w & 3) * 8));  // host guarantees qc <= 255
        }
        __syncthreads();
        for (size_t r = threadIdx.x; r < n; r += blockDim.x) {
            if (cls[r] == 0) continue;
            uint32_t sum = 0;
            for (int c = 0; c < C; c++) sum += __vsadu4(__vminu4(qrow[c], T[(size_t)c * cap + r]), 0u);
            if (sum < m) continue;
            int j0 = -1;
            for (uint32_t wi = wb; wi < we; wi++) {
                const uint32_t w = words[3 * (size_t)wi];
                if ((T[(size_t)(w >> 2) * cap + r] >> ((w & 3) * 8)) & 0xffu) {
                    j0 = (int)words[3 * (size_t)wi + 2];
                    break;
                }
            }
            if (j0 < 0 || j0 > kmax) continue;
            const unsigned long long p = atomicAdd(counter, 1ull);
            if (p < out_cap) {
                out[3 * p] = (uint32_t)q;
                out[3 * p + 1] = (uint32_t)r;
                out[3 * p + 2] = (uint32_t)j0;
            }
        }
    }
}

// ---- diag_test
// survivor record: slot, local rep, j0, best_sum, band left/center/right, dp status,
// iden_no, alnln, info[5], pad (dp status 0 = not computed, 1 = aligned, 2 = rejected)
#define RS 16
__device__ __forceinline__ uint8_t qres(const uint8_t* s, int len, int k, int comp) {
    if (!comp) return s[k];
    const uint8_t c = s[len - 1 - k];
    return c < 4 ? (uint8_t)(3 - c) : c;  // reverse complement: A<->T, C<->G; others unchanged
}

__device__ __forceinline__ int code_at(const uint8_t* s, int len, int k, int comp, int est) {
    if (!est) return qres(s, len, k, comp) * 21 + qres(s, len, k + 1, comp);
    const uint8_t a = qres(s, len, k, comp), b = qres(s, len, k + 1, comp), c = qres(s, len, k + 2, comp),
                  d = qres(s, len, k + 3, comp);
    if (a >= 4 || b >= 4 || c >= 4 || d >= 4) return -1;
    return a * 64 + b * 16 + c * 4 + d;
}

// Query position index (ComputeAAP / ComputeAAP2) per slot: begin[NC + 1] then positions.
__global__ void aap_kernel(const uint8_t* __restrict__ res, const uint64_t* __restrict__ soff, const uint32_t* __restrict__ hdr,
                           int nq, uint32_t* __restrict__ qidx, int est) {
    const int NC = est ? 256 : 441;
    __shared__ uint32_t cnt[441];
    for (int q = blockIdx.x; q < nq; q += gridDim.x) {
        const uint32_t* h = hdr + HS * (size_t)q;
        const uint32_t sid = h[5], comp = h[6], base = h[11];
        const uint8_t* s = res + soff[sid];
        const int len = (int)(soff[sid + 1] - soff[sid]);
        const int nk = len - (est ? 3 : 1);
        for (int c = threadIdx.x; c < NC; c += blockDim.x) cnt[c] = 0;
        __syncthreads();
        for (int k = threadIdx.x; k < nk; k += blockDim.x) {
            const int c = code_at(s, len, k, comp, est);
            if (c >= 0) atomicAdd(&cnt[c], 1u);
        }
        __syncthreads();
        uint32_t* begin = qidx + base;
        if (threadIdx.x == 0) {
            uint32_t m = 0;
            for (int c = 0; c < NC; c++) {
                begin[c] = m;
                m += cnt[c];
                cnt[c] = 0;
            }
            begin[NC] = m;
        }
        __syncthreads();
        uint32_t* list = begin + NC + 1;
        for (int k = threadIdx.x; k < nk; k += blockDim.x) {
            const int c = code_at(s, len, k, comp, est);
            if (c >= 0) list[begin[c] + atomicAdd(&cnt[c], 1u)] = (uint32_t)k;
        }
        __syncthreads();
    }
}

// One warp evaluates one candidate: histogram in `dg` (shared or global memory), lane 0
// runs CD-HIT's band scan. Returns via the survivor list.
template <bool BLOCK>
__device__ void diag_one(const uint8_t* __restrict__ res, const uint64_t* __restrict__ soff, const uint32_t* __restrict__ hdr,
                         const uint32_t* __restrict__ qidx, const uint32_t* __restrict__ seqmap, const uint32_t* cand, int est,
                         double thd, uint32_t* dg, uint32_t* __restrict__ surv, size_t surv_cap,
                         unsigned long long* counter) {
    const int lane = threadIdx.x & 31;
    const int t0 = BLOCK ? (int)threadIdx.x : lane, nt = BLOCK ? (int)blockDim.x : 32;
    const int NC = est ? 256 : 441;
    const uint32_t slot = cand[0], rl = cand[1], j0 = cand[2];
    const uint32_t* h = hdr + HS * (size_t)slot;
    const int len1 = (int)h[7], aa1 = (int)h[8], aas = (int)h[9], bwp = (int)h[10];
    const uint32_t rid = seqmap[rl];
    const uint8_t* r = res + soff[rid];
    const int len2 = (int)(soff[rid + 1] - soff[rid]);
    const int nall = len1 + len2 - 1;
    const int bw = bwp < len1 + len2 - 2 ? bwp : len1 + len2 - 2;
    for (int k = t0; k <= nall; k += nt) dg[k] = 0;
    if (BLOCK) __syncthreads();
    else __syncwarp();
    const uint32_t* begin = qidx + h[11];
    const uint32_t* list = begin + NC + 1;
    const int nk = len2 - (est ? 3 : 1);
    for (int i = t0; i < nk; i += nt) {
        int c;
        uint32_t cpx;
        if (!est) {
            c = r[i] * 21 + r[i + 1];
            cpx = 1 + (r[i] != r[i + 1]);
        } else {
            const uint8_t a = r[i], b = r[i + 1], cc = r[i + 2], d = r[i + 3];
            if (a >= 4 || b >= 4 || cc >= 4 || d >= 4) continue;
            c = a * 64 + b * 16 + cc * 4 + d;
            cpx = 1 + (a != b) + (b != cc) + (cc != d);
        }
        const uint32_t s = begin[c], e = begin[c + 1];
        const int i1 = len1 - 1 + i;
        const uint32_t inc = 1u | (cpx << 16);
        for (uint32_t k = s; k < e; k++) atomicAdd(&dg[i1 - (int)list[k]], inc);
    }
    if (BLOCK) {
        __syncthreads();
        if (threadIdx.x >= 32) {
            __syncthreads();
            return;
        }
    } else __syncwarp();
    // Band scan of diag_test_aapn, warp-parallel. Window sums along the diagonals are an
    // inclusive scan of (dg[j] - dg[j - w]); the sequential loop updates its best window
    // exactly at the positions where the running sum2 sets a new strict record, and the
    // longest-diagonal tracker only looks at the initial window and those record positions,
    // keeping the first occurrence of its maximum.
    const int band_b = aa1 - 1 >= 0 ? aa1 - 1 : 0;
    const int band_e = nall - band_b;
    const int band_m = (band_b + bw - 1 < band_e) ? band_b + bw - 1 : band_e;
    const int w = band_m - band_b + 1;
    int best_score = 0, best_score2 = 0, max_diag2 = 0, imax_diag = 0;
    {
        int s1 = 0, s2 = 0, m2 = 0, im = 0x7fffffff;
        for (int i = band_b + lane; i <= band_m; i += 32) {
            const uint32_t v = dg[i];
            s1 += v & 0xffff;
            const int d2 = v >> 16;
            s2 += d2;
            if (d2 > m2) {
                m2 = d2;
                im = i;
            }
        }
        for (int o = 16; o; o >>= 1) {
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
            s2 += __shfl_xor_sync(0xffffffffu, s2, o);
            const int om = __shfl_xor_sync(0xffffffffu, m2, o), oi = __shfl_xor_sync(0xffffffffu, im, o);
            if (om > m2 || (om == m2 && oi < im)) {
                m2 = om;
                im = oi;
            }
        }
        best_score = s1;
        best_score2 = s2;
        if (m2 > 0) {
            max_diag2 = m2;
            imax_diag = im;
        }
    }
    int from = band_b, end = band_m, score = best_score, score2 = best_score2;
    for (int j0t = band_m + 1; j0t < band_e; j0t += 32) {
        const int j = j0t + lane;
        const bool valid = j < band_e;
        int dl1 = 0, dl2 = 0, d2j = 0;
        if (valid) {
            const uint32_t vj = dg[j], vk = dg[j - w];
            dl1 = (int)(vj & 0xffff) - (int)(vk & 0xffff);
            d2j = (int)(vj >> 16);
            dl2 = d2j - (int)(vk >> 16);
        }
        for (int o = 1; o < 32; o <<= 1) {
            const int t1 = __shfl_up_sync(0xffffffffu, dl1, o), t2 = __shfl_up_sync(0xffffffffu, dl2, o);
            if (lane >= o) {
                dl1 += t1;
                dl2 += t2;
            }
        }
        const int S1 = score + dl1, S2 = score2 + dl2;
        // exclusive running maximum of S2 over valid lanes
        int pm = valid ? S2 : INT_MIN;
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, pm, o);
            if (lane >= o && t > pm) pm = t;
        }
        int ex = __shfl_up_sync(0xffffffffu, pm, 1);
        if (lane == 0) ex = INT_MIN;
        const bool rec = valid && S2 > best_score2 && S2 > ex;
        const unsigned rb = __ballot_sync(0xffffffffu, rec);
        if (rb) {
            const int last = 31 - __clz(rb);
            from = __shfl_sync(0xffffffffu, j - w + 1, last);
            end = __shfl_sync(0xffffffffu, j, last);
            best_score = __shfl_sync(0xffffffffu, S1, last);
            best_score2 = __shfl_sync(0xffffffffu, S2, last);
            int m2 = rec ? d2j : -1, ml = lane;
            for (int o = 16; o; o >>= 1) {
                const int om = __shfl_xor_sync(0xffffffffu, m2, o), ol = __shfl_xor_sync(0xffffffffu, ml, o);
                if (om > m2 || (om == m2 && ol < ml)) {
                    m2 = om;
                    ml = ol;
                }
            }
            if (m2 > max_diag2) {
                max_diag2 = m2;
                imax_diag = j0t + ml;
            }
        }
        const int lv = (band_e - 1 - j0t) < 31 ? (band_e - 1 - j0t) : 31;
        score = __shfl_sync(0xffffffffu, S1, lv);
        score2 = __shfl_sync(0xffffffffu, S2, lv);
    }
    if (lane == 0) {
        int mlen = imax_diag;
        if (imax_diag > len1) mlen = nall - imax_diag;
        const int emax = (int)((1.0 - thd) * mlen) + 1;
        for (int j = from; j < imax_diag; j++) {
            const int dj = dg[j] & 0xffff;
            if ((imax_diag - j) > emax || dj < 1) {
                best_score -= dj;
                from++;
            } else break;
        }
        for (int j = end; j > imax_diag; j--) {
            const int dj = dg[j] & 0xffff;
            if ((j - imax_diag) > emax || dj < 1) {
                best_score -= dj;
                end--;
            } else break;
        }
        if (best_score >= aas) {
            const unsigned long long p = atomicAdd(counter, 1ull);
            if (p < surv_cap) {
                uint32_t* o = surv + RS * p;
                o[0] = slot;
                o[1] = rl;
                o[2] = j0;
                o[3] = (uint32_t)best_score;
                o[4] = (uint32_t)(from - len1 + 1);
                o[5] = (uint32_t)(imax_diag - len1 + 1);
                o[6] = (uint32_t)(end - len1 + 1);
                o[7] = 0;
            }
        }
    }
    if (BLOCK) __syncthreads();
    else __syncwarp();
}

__device__ __forceinline__ void emit_raw(const uint32_t* cand, uint32_t* surv, size_t surv_cap, unsigned long long* counter) {
    const unsigned long long p = atomicAdd(counter, 1ull);
    if (p < surv_cap) {
        uint32_t* o = surv + RS * p;
        o[0] = cand[0];
        o[1] = cand[1];
        o[2] = cand[2];
        o[3] = 0x80000000u;
        o[4] = o[5] = o[6] = o[7] = 0;
    }
}

// Candidates (all, or those in `list`) whose histogram fits in `nallmax + 1` words of shared
// memory per warp; longer ones are appended to `big` (count in *bigctr).
__global__ void __launch_bounds__(256) diag_small(const uint8_t* __restrict__ res, const uint64_t* __restrict__ soff,
                                                  const uint32_t* __restrict__ hdr, const uint32_t* __restrict__ qidx,
                                                  const uint32_t* __restrict__ seqmap, const uint8_t* __restrict__ cls,
                                                  const uint32_t* __restrict__ cand, const uint32_t* __restrict__ list, size_t nc,
                                                  int est, double thd, int nallmax, uint32_t* __restrict__ surv, size_t surv_cap,
                                                  uint32_t* __restrict__ big, unsigned long long* bigctr, unsigned long long* ctr) {
    extern __shared__ uint32_t sm[];
    const int warp = threadIdx.x >> 5, nw = blockDim.x >> 5, lane = threadIdx.x & 31;
    uint32_t* dg = sm + (size_t)warp * (nallmax + 1);
    for (size_t li = (size_t)blockIdx.x * nw + warp; li < nc; li += (size_t)gridDim.x * nw) {
        const size_t pi = list ? list[li] : li;
        const uint32_t* c = cand + 3 * pi;
        if (c[0] == 0xffffffffu || cls[c[1]] == 0) continue;
        const uint32_t* h = hdr + HS * (size_t)c[0];
        const uint32_t rid = seqmap[c[1]];
        const int len1 = (int)h[7], len2 = (int)(soff[rid + 1] - soff[rid]);
        // packed histogram: diag2 <= (est ? 4 : 2) * min(len1, len2) must fit in 16 bits
        if ((len1 < len2 ? len1 : len2) > (est ? 16383 : 32767)) {
            if (lane == 0) emit_raw(c, surv, surv_cap, ctr + 1);
            continue;
        }
        if (len1 + len2 - 1 > nallmax) {
            if (lane == 0) big[atomicAdd(bigctr, 1ull)] = (uint32_t)pi;
            continue;
        }
        diag_one<false>(res, soff, hdr, qidx, seqmap, c, est, thd, dg, surv, surv_cap, ctr + 1);
    }
}

// Long candidates: one block per pair, histogram of up to `nallmax + 1` words in shared memory.
__global__ void __launch_bounds__(512) diag_block(const uint8_t* __restrict__ res, const uint64_t* __restrict__ soff,
                                                  const uint32_t* __restrict__ hdr, const uint32_t* __restrict__ qidx,
                                                  const uint32_t* __restrict__ seqmap, const uint32_t* __restrict__ cand,
                                                  const uint32_t* __restrict__ list, size_t n, int est, double thd, int nallmax,
                                                  uint32_t* __restrict__ surv, size_t surv_cap, uint32_t* __restrict__ big,
                                                  unsigned long long* bigctr, unsigned long long* ctr) {
    extern __shared__ uint32_t sm[];
    for (size_t li = blockIdx.x; li < n; li += gridDim.x) {
        const uint32_t* c = cand + 3 * (size_t)list[li];
        const uint32_t* h = hdr + HS * (size_t)c[0];
        const uint32_t rid = seqmap[c[1]];
        if ((int)h[7] + (int)(soff[rid + 1] - soff[rid]) - 1 > nallmax) {
            if (threadIdx.x == 0) big[atomicAdd(bigctr, 1ull)] = list[li];
            continue;
        }
        diag_one<true>(res, soff, hdr, qidx, seqmap, c, est, thd, sm, surv, surv_cap, ctr + 1);
    }
}

// Pass 2: long candidates with per-warp global scratch.
__global__ void __launch_bounds__(256) diag_big(const uint8_t* __restrict__ res, const uint64_t* __restrict__ soff,
                                                const uint32_t* __restrict__ hdr, const uint32_t* __restrict__ qidx,
                                                const uint32_t* __restrict__ seqmap, const uint32_t* __restrict__ cand,
                                                const uint32_t* __restrict__ big, size_t nb, int est, double thd,
                                                uint32_t* __restrict__ gscr, size_t nallcap, uint32_t* __restrict__ surv,
                                                size_t surv_cap, unsigned long long* ctr) {
    const int warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const size_t gw = (size_t)blockIdx.x * nw + warp;
    uint32_t* dg = gscr + gw * (nallcap + 1);
    for (size_t bi = gw; bi < nb; bi += (size_t)gridDim.x * nw)
        diag_one<false>(res, soff, hdr, qidx, seqmap, cand + 3 * (size_t)big[bi], est, thd, dg, surv, surv_cap, ctr + 1);
}

// ---- banded alignment of survivors (CD-HIT local_band_align), one warp per pair.
// Same recurrence and anti-diagonal layout as csrc/band.c: cell (i, j1), j1 = j - i - band_left,
// lives at (2 i + j1) * H + (j1 >> 1). Lanes fill one anti-diagonal at a time; lane 0 traces back.
#define BK_NONE 0
#define BK_LEFT 1
#define BK_TOP 2
#define BK_DIAG 3
struct DpParams {
    int64_t gap, ext;
    int global, est, unmatch_len, ok;
    double short_unmatch_per, long_unmatch_per;
};
static DpParams g_dp;
static Buf<int32_t> g_mat;
static Buf<int64_t> g_dps;
static Buf<uint8_t> g_dpb;
static const size_t DP_SMALL = (size_t)1 << 15;  // cells per warp in the wide pass

__device__ __forceinline__ size_t dp_at(int H, int i, int j1) { return (size_t)(2 * i + j1) * H + (j1 >> 1); }

__device__ void dp_one(const uint8_t* __restrict__ q, int len1, int comp, const uint8_t* __restrict__ s2, int len2, int bl,
                       int bc, int br, const DpParams& P, const int32_t* __restrict__ mat, int64_t* __restrict__ S,
                       uint8_t* __restrict__ B, uint32_t* o) {
    const int lane = threadIdx.x & 31;
    const int bw = br - bl + 1, H = bw / 2 + 1;
    // edges (match upstream 32-bit int * int wrap before widening to int64_t)
    const uint32_t ext32 = (uint32_t)(int32_t)P.ext;
    if (bl < 0) {
        const int tband = br < 0 ? br : 0;
        for (int k = bl + lane; k <= tband; k += 32) {
            const int i = -k, j1 = k - bl;
            S[dp_at(H, i, j1)] = (int64_t)(int32_t)(ext32 * (uint32_t)i);
            B[dp_at(H, i, j1)] = k == tband ? BK_NONE : BK_TOP;
        }
    }
    __syncwarp();
    if (br >= 0) {
        const int tband = bl > 0 ? bl : 0;
        for (int j = tband + lane; j <= br; j += 32) {
            const int j1 = j - bl;
            S[dp_at(H, 0, j1)] = (int64_t)(int32_t)(ext32 * (uint32_t)j);
            B[dp_at(H, 0, j1)] = j == tband ? BK_NONE : BK_LEFT;
        }
    }
    __syncwarp();
    const int max_diag = bc - bl;
    const int emax = 2 * len1 + bw - 1;
    for (int e = 2; e <= emax; e++) {
        const int p = e & 1;
        int j1lo = p, j1hi = (bw - 1) - ((bw - 1 - p) & 1);
        const int a = e - 2 * len1;
        if (a > j1lo) j1lo = a + ((a - p) & 1);
        if (e - 2 < j1hi) j1hi = e - 2;
        const int b = 2 * (1 - bl) - e;
        if (b > j1lo) j1lo = b + ((b - p) & 1);
        const int c = 2 * (len2 - bl) - e;
        if (c < j1hi) j1hi = c - ((c - p) & 1);
        if (j1hi >= j1lo) {
            const size_t base = (size_t)e * H;
            for (int s = (j1lo >> 1) + lane; s <= (j1hi >> 1); s += 32) {
                const int j1 = 2 * s + p, i = (e - j1) >> 1, j = j1 + i + bl;
                int32_t sij = mat[qres(q, len1, i - 1, comp) * 23 + s2[j - 1]];
                int x = j1 - max_diag;
                if (x < 0) x = -x;
                if (sij > 0) sij += 4 - (x & 3);
                const size_t idx = base + s;
                int64_t best = S[idx - 2 * (size_t)H] + sij;
                uint8_t bk = BK_DIAG;
                const int64_t gap0 = (i == len1 || j == len2) ? P.ext : P.gap;
                if (j1 > 0) {
                    const size_t li = idx - H - 1 + p;
                    const int64_t v = S[li] + (B[li] == BK_LEFT ? P.ext : gap0);
                    if (v > best) {
                        best = v;
                        bk = BK_LEFT;
                    }
                }
                if (j1 + 1 < bw) {
                    const size_t ti = idx - H + p;
                    const int64_t v = S[ti] + (B[ti] == BK_TOP ? P.ext : gap0);
                    if (v > best) {
                        best = v;
                        bk = BK_TOP;
                    }
                }
                S[idx] = best;
                B[idx] = bk;
            }
        }
        __syncwarp();
    }
    if (lane != 0) return;
    int i, j;
    if (len2 - bl < len1) {
        i = len2 - bl;
        j = len2;
    } else if (len1 + br < len2) {
        i = len1;
        j = len1 + br;
    } else {
        i = len1;
        j = len2;
    }
    int j1 = j - i - bl;
    const int64_t best_score1 = S[dp_at(H, i, j1)];
    uint8_t bk = B[dp_at(H, i, j1)];
    int count = 0, count2 = 0, count3 = 0;
    int begin1 = 0, begin2 = 0, end1 = 0, end2 = 0;
    int gbegin1 = 0, gbegin2 = 0, gend1 = 0, gend2 = 0;
    int64_t smin = best_score1, smax = best_score1 - 1;
    int posmin = 0, posmax = 0, pos = 0, masked = 0;
    while (bk != BK_NONE) {
        const int64_t sc = S[dp_at(H, i, j1)];
        if (bk == BK_TOP || bk == BK_LEFT) {
            if (sc < smin) {
                count2 = 0;
                smin = sc;
                posmin = pos - 1;
                begin1 = i;
                begin2 = j;
            }
            if (bk == BK_TOP) {
                i -= 1;
                j1 += 1;
            } else {
                j1 -= 1;
                j -= 1;
            }
        } else {
            if (P.global) {
                if (i == 1 || j == 1) {
                    gbegin1 = i - 1;
                    gbegin2 = j - 1;
                } else if (i == len1 || j == len2) {
                    gend1 = i - 1;
                    gend2 = j - 1;
                }
            }
            i -= 1;
            j -= 1;
            const uint8_t a = qres(q, len1, i, comp), bb = s2[j];
            const int m = a == bb;
            if (sc > smax) {
                count = 0;
                smax = sc;
                posmax = pos;
                end1 = i;
                end2 = j;
            }
            if (P.est && (a > 4 || bb > 4)) {
                masked += 1;
            } else {
                count += m;
                count2 += m;
                count3 += m;
            }
            if (sc < smin) {
                const int mm = m == 0;
                count2 = 0;
                smin = sc;
                posmin = pos - mm;
                begin1 = i + mm;
                begin2 = j + mm;
            }
        }
        pos += 1;
        bk = B[dp_at(H, i, j1)];
    }
    const int iden_no = P.global ? count3 : count - count2;
    const int alnln = posmin - posmax + 1 - masked;
    const int umtail1 = len1 - 1 - end1, umtail2 = len2 - 1 - end2;
    const int umhead = begin1 < begin2 ? begin1 : begin2;
    const int umtail = umtail1 < umtail2 ? umtail1 : umtail2;
    const int umlen = umhead + umtail;
    if (umlen > P.unmatch_len || (double)umlen > len1 * P.short_unmatch_per || (double)umlen > len2 * P.long_unmatch_per) {
        o[7] = 2;
        return;
    }
    o[8] = (uint32_t)iden_no;
    o[9] = (uint32_t)alnln;
    o[10] = (uint32_t)(P.global ? gbegin1 : begin1);
    o[11] = (uint32_t)(P.global ? gend1 : end1);
    o[12] = (uint32_t)(P.global ? gbegin2 : begin2);
    o[13] = (uint32_t)(P.global ? gend2 : end2);
    o[14] = (uint32_t)masked;
    o[7] = 1;
}

// Wide pass (big == 0): every pair up to `cap` cells; records the largest need of the rest in
// ctr[3]. Big pass (big == 1): only pairs still pending with more than DP_SMALL cells.
__global__ void __launch_bounds__(256) dp_kernel(const uint8_t* __restrict__ res, const uint64_t* __restrict__ soff,
                                                 const uint32_t* __restrict__ hdr, const uint32_t* __restrict__ seqmap,
                                                 uint32_t* __restrict__ surv, size_t ns, DpParams P, const int32_t* __restrict__ gmat,
                                                 int64_t* __restrict__ S, uint8_t* __restrict__ B, size_t cap, int big,
                                                 unsigned long long* ctr) {
    __shared__ int32_t mat[23 * 23];
    for (int k = threadIdx.x; k < 23 * 23; k += blockDim.x) mat[k] = gmat[k];
    __syncthreads();
    const size_t warp = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    const size_t nw = ((size_t)gridDim.x * blockDim.x) >> 5;
    S += warp * cap;
    B += warp * cap;
    for (size_t p = warp; p < ns; p += nw) {
        uint32_t* o = surv + RS * p;
        if (big && o[7] != 0) continue;
        if ((int)o[3] == INT_MIN) continue;  // diag left to the host
        const uint32_t* h = hdr + HS * (size_t)o[0];
        const int len1 = (int)h[7], comp = (int)h[6];
        const uint32_t qid = h[5], rid = seqmap[o[1]];
        const int len2 = (int)(soff[rid + 1] - soff[rid]);
        const int bl = (int)o[4], bc = (int)o[5], br = (int)o[6];
        if (br >= len2 || bl <= -len1 || bl > br) {
            if ((threadIdx.x & 31) == 0) o[7] = 2;
            continue;
        }
        const int bw = br - bl + 1;
        const size_t cells = (size_t)(2 * len1 + bw) * (bw / 2 + 1);
        if (cells > cap || (big && cells <= DP_SMALL)) {
            if (!big && (threadIdx.x & 31) == 0) atomicMax(ctr + 3, (unsigned long long)cells);
            continue;
        }
        dp_one(res + soff[qid], len1, comp, res + soff[rid], len2, bl, bc, br, P, mat, S, B, o);
        __syncwarp();
    }
}

API int cdf_dp_params(const int32_t* mat, int64_t gap, int64_t ext, int global, int est, int unmatch_len,
                      double short_unmatch_per, double long_unmatch_per) {
    if (!g.ok) return -1;
    if (g_mat.need(23 * 23)) return -2;
    CK(cudaMemcpyAsync(g_mat.p, mat, 23 * 23 * 4, cudaMemcpyHostToDevice, g.st));
    CK(cudaStreamSynchronize(g.st));
    g_dp = DpParams{gap, ext, global, est, unmatch_len, 1, short_unmatch_per, long_unmatch_per};
    return 0;
}

static int run_dp(size_t ns) {
    if (!g_dp.ok || !ns) return 0;
    // wide pass: many warps, small per-warp scratch
    size_t nw = (size_t)g.sms * 16;
    if (g_dps.need(nw * DP_SMALL) || g_dpb.need(nw * DP_SMALL)) return -20;
    dp_kernel<<<(unsigned)(nw / 8), 256, 0, g.st>>>(g_res.p, g_soff.p, g_hdr.p, g_seqmap.p, g_surv.p, ns, g_dp, g_mat.p,
                                                   g_dps.p, g_dpb.p, DP_SMALL, 0, g_ctr.p);
    CK(cudaGetLastError());
    unsigned long long big = 0;
    CK(cudaMemcpyAsync(&big, g_ctr.p + 3, 8, cudaMemcpyDeviceToHost, g.st));
    CK(cudaStreamSynchronize(g.st));
    if (!big) return 0;
    // big pass: as many warps as 1.5 GiB of scratch allows; larger pairs stay with the host
    const size_t budget = (size_t)3 << 29;
    size_t cap = big;
    if (cap * 9 * 32 > budget) cap = budget / (9 * 32);
    nw = budget / (cap * 9);
    if (nw > (size_t)g.sms * 32) nw = (size_t)g.sms * 32;
    nw = nw / 8 * 8;
    if (g_dps.need(nw * cap) || g_dpb.need(nw * cap)) return -21;
    dp_kernel<<<(unsigned)(nw / 8), 256, 0, g.st>>>(g_res.p, g_soff.p, g_hdr.p, g_seqmap.p, g_surv.p, ns, g_dp, g_mat.p,
                                                   g_dps.p, g_dpb.p, cap, 1, g_ctr.p);
    CK(cudaGetLastError());
    return 0;
}

static int g_wpb[2] = {0, 0};
static unsigned long long g_stat[2] = {0, 0};  // diag_test pairs, survivors (aligned on the device)

API void cdf_counters(unsigned long long* out) {
    out[0] = g_stat[0];
    out[1] = g_stat[1];
}
static const int NALLT[2] = {2047, 6143};  // shared-memory histogram tiers
static Buf<uint32_t> g_gscr, g_big2, g_big3, g_cur;

// mode 0: sparse counting, 1: dense counting. Slots with hdr[12] != 0 are not counted; the
// host supplies their candidates in `extra` (slot, local rep, j0 triples). Returns the
// number of survivors (RS u32 each) or, if larger than out_cap / RS, the size needed.
API long long cdf_filter(int mode, uint32_t* hdr, int nq, const uint32_t* words, size_t nwords, const uint32_t* extra,
                         size_t nextra, int est, double thd, uint32_t* out, size_t out_cap) {
    if (!g.ok) return -1;
    if (nq <= 0) return 0;
    const int NC = est ? 256 : 441;
    size_t tot = 0;
    uint32_t maxlen = 0;
    size_t maxwords = 0;
    for (int q = 0; q < nq; q++) {
        if (hdr[HS * q + 1] - hdr[HS * q] > maxwords) maxwords = hdr[HS * q + 1] - hdr[HS * q];
        hdr[HS * q + 11] = (uint32_t)tot;
        tot += NC + 1 + hdr[HS * q + 7];
        if (hdr[HS * q + 7] > maxlen) maxlen = hdr[HS * q + 7];
    }
    if (g_hdr.need((size_t)nq * HS) || g_words.need(nwords * 3 + 1) || g_qidx.need(tot + 1)) return -2;
    CK(cudaMemcpyAsync(g_hdr.p, hdr, (size_t)nq * HS * 4, cudaMemcpyHostToDevice, g.st));
    if (nwords) CK(cudaMemcpyAsync(g_words.p, words, nwords * 12, cudaMemcpyHostToDevice, g.st));
    CK(cudaMemsetAsync(g_ctr.p, 0, 64, g.st));
    const size_t nreps = g_nloc ? g_nloc : 1;
    // 1. candidates
    size_t cand_cap = g_cand.cap / 3;
    if (cand_cap < ((size_t)1 << 20)) {
        if (g_cand.need(((size_t)3 << 20))) return -3;
        cand_cap = g_cand.cap / 3;
    }
    unsigned long long ncand = 0;
    for (int attempt = 0; attempt < 2; attempt++) {
        CK(cudaMemsetAsync(g_ctr.p, 0, 8, g.st));
        if (mode == 0) {
            size_t blocks = (size_t)g.sms * 3;
            if (blocks > (size_t)nq) blocks = nq;
            if (g_cur.need(blocks * 2 * maxwords + 1)) return -4;
            static int attr = 0;
            if (!attr) {
                CK(cudaFuncSetAttribute(count_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, CCH * 8));
                attr = 1;
            }
            LevelView A{g.fz.key.p, g.fz.cnt.p, g.fz.off.p}, B{g.fr.key.p, g.fr.cnt.p, g.fr.off.p};
            count_kernel<<<(unsigned)blocks, 512, CCH * 8, g.st>>>(A, B, g_hdr.p, g_words.p, nq, nreps, g_cur.p, 2 * maxwords,
                                                                   g_cand.p, cand_cap, g_ctr.p);
        } else {
            dense_kernel<<<(unsigned)(nq < g.sms * 8 ? nq : g.sms * 8), 256, dz_C * 4, g.st>>>(
                g_dz.p, dz_cap, (int)dz_C, g_hdr.p, g_words.p, nq, g_cls.p, g_nloc, g_cand.p, cand_cap, g_ctr.p);
        }
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(&ncand, g_ctr.p, 8, cudaMemcpyDeviceToHost, g.st));
        CK(cudaStreamSynchronize(g.st));
        if (ncand + nextra <= cand_cap) break;
        if (attempt == 1) return -5;
        if (g_cand.need((ncand + nextra) * 3 + 3)) return -6;
        cand_cap = g_cand.cap / 3;
    }
    if (nextra) CK(cudaMemcpyAsync(g_cand.p + 3 * ncand, extra, nextra * 12, cudaMemcpyHostToDevice, g.st));
    const size_t nc = ncand + nextra;
    g_stat[0] += nc;
    // 2. query position indexes
    aap_kernel<<<g.sms * 4, 256, 0, g.st>>>(g_res.p, g_soff.p, g_hdr.p, nq, g_qidx.p, est);
    CK(cudaGetLastError());
    // 3. diag_test + threshold
    if (!g_wpb[0]) {
        int dev = 0, optin = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        for (int t = 0; t < 2; t++) {
            g_wpb[t] = optin / ((NALLT[t] + 1) * 4);
            if (g_wpb[t] > 8) g_wpb[t] = 8;
            if (g_wpb[t] < 1) return -8;
        }
        int mx = 0;
        for (int t = 0; t < 2; t++)
            if (g_wpb[t] * (NALLT[t] + 1) * 4 > mx) mx = g_wpb[t] * (NALLT[t] + 1) * 4;
        CK(cudaFuncSetAttribute(diag_small, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
    }
    if (g_big.need(nc + 1) || g_big2.need(nc + 1) || g_surv.need(out_cap + RS)) return -9;
    const size_t surv_cap = out_cap / RS;
    if (nc) {
        // tier 0 over all candidates, tier 1 over tier-0 overflow, global scratch for the rest
        const uint32_t* list = nullptr;
        size_t n = nc;
        uint32_t* outl[2] = {g_big.p, g_big2.p};
        unsigned long long nb = 0;
        for (int t = 0; t < 2 && n; t++) {
            size_t blocks = (n + g_wpb[t] - 1) / g_wpb[t];
            if (blocks > (size_t)g.sms * 64) blocks = (size_t)g.sms * 64;
            diag_small<<<(unsigned)blocks, g_wpb[t] * 32, (size_t)g_wpb[t] * (NALLT[t] + 1) * 4, g.st>>>(
                g_res.p, g_soff.p, g_hdr.p, g_qidx.p, g_seqmap.p, g_cls.p, g_cand.p, list, n, est, thd, NALLT[t], g_surv.p,
                surv_cap, outl[t], g_ctr.p + 2 + 2 * t, g_ctr.p);
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(&nb, g_ctr.p + 2 + 2 * t, 8, cudaMemcpyDeviceToHost, g.st));
            CK(cudaStreamSynchronize(g.st));
            list = outl[t];
            n = nb;
        }
        if (nb) {
            // one block per pair with the largest shared-memory histogram
            int dev = 0, optin = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            const int nallb = optin / 4 - 1;
            static int attr = 0;
            if (!attr) {
                CK(cudaFuncSetAttribute(diag_block, cudaFuncAttributeMaxDynamicSharedMemorySize, (nallb + 1) * 4));
                attr = 1;
            }
            if (g_big3.need(nb + 1)) return -11;
            diag_block<<<(unsigned)(nb < (size_t)g.sms * 4 ? nb : (size_t)g.sms * 4), 512, (size_t)(nallb + 1) * 4, g.st>>>(
                g_res.p, g_soff.p, g_hdr.p, g_qidx.p, g_seqmap.p, g_cand.p, g_big2.p, nb, est, thd, nallb, g_surv.p, surv_cap,
                g_big3.p, g_ctr.p + 5, g_ctr.p);
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(&nb, g_ctr.p + 5, 8, cudaMemcpyDeviceToHost, g.st));
            CK(cudaStreamSynchronize(g.st));
        }
        if (nb) {
            // histogram bound: longest query of the batch + longest sequence of the run
            const size_t nallcap = (size_t)maxlen + g_maxlen;
            size_t nwarps = (size_t)g.sms * 32;
            while (nwarps > 32 && nwarps * (nallcap + 1) * 4 > ((size_t)1 << 30)) nwarps /= 2;
            nwarps = nwarps / 8 * 8;
            if (g_gscr.need(nwarps * (nallcap + 1))) return -10;
            diag_big<<<(unsigned)(nwarps / 8), 256, 0, g.st>>>(g_res.p, g_soff.p, g_hdr.p, g_qidx.p, g_seqmap.p, g_cand.p,
                                                                g_big3.p, nb, est, thd, g_gscr.p, nallcap, g_surv.p, surv_cap,
                                                                g_ctr.p);
            CK(cudaGetLastError());
        }
    }
    unsigned long long ns = 0;
    CK(cudaMemcpyAsync(&ns, g_ctr.p + 1, 8, cudaMemcpyDeviceToHost, g.st));
    CK(cudaStreamSynchronize(g.st));
    if (ns <= surv_cap && ns) {
        g_stat[1] += ns;
        int e = run_dp(ns);
        if (e) return e;
        CK(cudaMemcpyAsync(out, g_surv.p, ns * RS * 4, cudaMemcpyDeviceToHost, g.st));
        CK(cudaStreamSynchronize(g.st));
    }
    return (long long)ns;
}
