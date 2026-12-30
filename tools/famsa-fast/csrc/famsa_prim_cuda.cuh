// SPDX-License-Identifier: GPL-3.0-only
// Exact CUDA-Graph Prim MST kernel with length-bound pruning, cached query masks,
// 128-stride coalesced packed sequence slabs, and periodic live-vertex stream compaction.
// Adapted from yunyun3906/WarpMSA @ f4da3190165a4dd5d6f2d6944f024fbba1111587 (GPL-3.0-only).
#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace famsa_prim {

using Key  = unsigned long long;
using Word = unsigned int;

constexpr int kBlock   = 128;
constexpr int kChoices = 256;
constexpr int kSymbols = 24;
constexpr int kMaxLen  = 2304;
constexpr int kCap     = (kMaxLen + 31) / 32;
constexpr int kTop21   = (1 << 21) - 1;
constexpr Key kInf     = ~Key(0);

struct PairNumber { int a, b; unsigned r; };

__host__ __device__ inline Key pairs_of(int n) {
    return (Key(n) * Key(n - 1)) >> 1;
}

__host__ __device__ inline Key encode_tri(unsigned r, int u, int v, int n) {
    const int a = u < v ? u : v;
    const int b = u < v ? v : u;
    return Key(r) * pairs_of(n) + pairs_of(n - 1 - a) + Key(n - b);
}

__host__ __device__ inline PairNumber decode_tri(Key key, int n) {
    const Key span = pairs_of(n);
    const Key rank = (key - 1) / span;
    const Key offset = (key - 1) - rank * span;
    int lo = 1, hi = n;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (pairs_of(mid) <= offset) lo = mid;
        else hi = mid;
    }
    return {n - 1 - lo, n - 1 - int(offset - pairs_of(lo)), unsigned(rank)};
}

__host__ __device__ inline Key packkey(unsigned r, int u, int v, int n, bool tri) {
    if (tri) return encode_tri(r, u, v, n);
    int i = u < v ? u : v;
    int j = u < v ? v : u;
    return (Key(r) << 42) | (Key(kTop21 - i) << 21) | Key(kTop21 - j);
}

__host__ __device__ inline PairNumber unpackkey(Key k, int n, bool tri) {
    if (tri) return decode_tri(k, n);
    return {kTop21 - int((k >> 21) & kTop21), kTop21 - int(k & kTop21), unsigned(k >> 42)};
}

struct CudaErr : std::runtime_error {
    cudaError_t code;
    CudaErr(cudaError_t c, const char* what)
        : std::runtime_error(std::string(what) + ": " + cudaGetErrorString(c)), code(c) {}
};

inline void ck(cudaError_t code, const char* what) {
    if (code != cudaSuccess) {
        throw CudaErr(code, what);
    }
}
#define FAMSA_PRIM_TRY(x) ::famsa_prim::ck((x), #x)

// Distinctive return codes for caller triage (unsupported shape / OOM vs invariant violation):
constexpr int kRcOk          = 0;
constexpr int kRcInvariant   = -11;
constexpr int kRcUnsupported = -20;
constexpr int kRcOom         = -21;
constexpr int kRcRuntime     = -22;

struct CaptureGuard {
    cudaStream_t s = nullptr;
    bool active = false;
    void begin(cudaStream_t stream) {
        FAMSA_PRIM_TRY(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        s = stream;
        active = true;
    }
    void end(cudaGraph_t* out_graph) {
        active = false;
        FAMSA_PRIM_TRY(cudaStreamEndCapture(s, out_graph));
    }
    ~CaptureGuard() {
        if (active && s) {
            cudaGraph_t abandoned = nullptr;
            if (cudaStreamEndCapture(s, &abandoned) == cudaSuccess && abandoned) {
                cudaGraphDestroy(abandoned);
            }
            cudaGetLastError();
        }
    }
};

struct StreamSyncGuard {
    cudaStream_t s = nullptr;
    explicit StreamSyncGuard(cudaStream_t stream) : s(stream) {}
    void disarm() { s = nullptr; }
    ~StreamSyncGuard() {
        if (s) {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(s, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone) {
                cudaStreamSynchronize(s);
            }
            cudaGetLastError();
        }
    }
};

static inline bool env_flag_set(const char* name) {
    const char* v = std::getenv(name);
    return v && (v[0] == '1' || v[0] == 't' || v[0] == 'T');
}

template <class T>
struct DevBuf {
    T* p = nullptr;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    ~DevBuf() { if (p) cudaFree(p); }
    void alloc(size_t n, size_t& bytes) {
        FAMSA_PRIM_TRY(cudaMalloc((void**)&p, n * sizeof(T)));
        bytes += n * sizeof(T);
    }
    void upload(const std::vector<T>& h, size_t& bytes, cudaStream_t s) {
        alloc(h.size(), bytes);
        FAMSA_PRIM_TRY(cudaMemcpyAsync(p, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice, s));
    }
};

struct Control {
    cudaStream_t s = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exe = nullptr;
    Control() = default;
    Control(const Control&) = delete;
    void open() {
        FAMSA_PRIM_TRY(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        FAMSA_PRIM_TRY(cudaEventCreate(&start));
        FAMSA_PRIM_TRY(cudaEventCreate(&stop));
    }
    ~Control() {
        if (exe) cudaGraphExecDestroy(exe);
        if (graph) cudaGraphDestroy(graph);
        if (s) cudaStreamDestroy(s);
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }
};

struct View {
    const Word *len, *col, *ranks;
    Word *mask;
    Key *best, *partial, *edges;
    int *info;
    int n, rd, blocks;
    const Word *packed;
    const int *live;
    int count;
    const Word *slab, *offset;
    bool cache, tri;
    Word *visited;
};

__device__ __forceinline__ Key smaller(Key a, Key b) { return a < b ? a : b; }

template <int B>
__device__ __forceinline__ Key min_block(Key x) {
    __shared__ Key vals[B / 32];
    int lane = threadIdx.x & 31;
#if __CUDA_ARCH__ >= 800
    Word h  = Word(x >> 32);
    Word hi = __reduce_min_sync(0xffffffff, h);
    Word lo = __reduce_min_sync(0xffffffff, h == hi ? Word(x) : ~0u);
    x = (Key(hi) << 32) | lo;
#else
    for (int s = 16; s; s >>= 1) x = smaller(x, __shfl_down_sync(0xffffffff, x, s));
#endif
    if (!lane) vals[threadIdx.x / 32] = x;
    __syncthreads();
    if (threadIdx.x < 32) {
        x = lane < B / 32 ? vals[lane] : kInf;
        for (int s = (B / 32) / 2; s; s >>= 1) x = smaller(x, __shfl_down_sync(0xffffffff, x, s));
    }
    return x;
}

__device__ __forceinline__ unsigned address(View a, int id) {
    return a.slab[id >> 7] + (id & 127);
}

__device__ __forceinline__ void make_mask(View a, int q) {
    if (a.cache) a.mask += a.offset[q];
    unsigned n = a.len[q], w = (n + 31) / 32;
    for (unsigned i = threadIdx.x; i < w * kSymbols; i += blockDim.x) a.mask[i] = 0;
    __syncthreads();
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        unsigned c = (a.col[address(a, q) + (i / 4) * 128] >> (8 * (i % 4))) & 255u;
        if (c < 20u) atomicOr(a.mask + kSymbols * (i / 32) + c, 1u << (i % 32));
    }
}

__global__ void make_all(View a) { make_mask(a, blockIdx.x); }
__global__ void commit(View a, int rounds) { a.info[0] += rounds; }

__global__ void init(View a) {
    if (!threadIdx.x) {
        a.info[0] = 0; a.info[1] = 0; a.best[0] = 0; a.info[2] = 0;
    }
    if (!a.cache) make_mask(a, 0);
}

__global__ void advance(View a) {
    Key x = kInf;
    for (int i = threadIdx.x; i < a.blocks; i += blockDim.x) x = smaller(x, a.partial[i]);
    x = min_block<kChoices>(x);
    __shared__ int q;
    if (threadIdx.x == 0) {
        PairNumber p = unpackkey(x == kInf ? Key(1) : x, a.n, a.tri);
        int i = p.a, j = p.b;
        int k = a.info[0];
        if (x == kInf || x == 0 || i < 0 || i >= j || j >= a.n || k >= a.n - 1 ||
            (a.best[i] == 0) == (a.best[j] == 0)) {
            a.info[2] = 1;
            q = 0;
        } else {
            q = a.best[i] == 0 ? j : i;
            a.info[0] = k + 1;
            a.info[1] = q;
            a.best[q] = 0;
            a.edges[k] = x;
        }
    }
    __syncthreads();
    if (!a.cache && a.info[0] < a.n - 1) make_mask(a, q);
}

__global__ void select_live(View a, int* live, int expected) {
    __shared__ int counts[32];
    int lane = threadIdx.x % 32, group = threadIdx.x / 32, base = 0;
    for (int i = 0; i < a.n; i += blockDim.x) {
        int k = i + threadIdx.x;
        bool keep = (k < a.n && (a.visited ? !a.visited[k] : a.best[k] != 0));
        unsigned ballot = __ballot_sync(0xffffffff, keep);
        if (lane == 0) counts[group] = __popc(ballot);
        __syncthreads();
        if (group == 0) {
            int x = lane < int(blockDim.x / 32) ? counts[lane] : 0;
            for (int d = 1; d < int(blockDim.x / 32); d *= 2) {
                int prev = __shfl_up_sync(0xffffffff, x, d);
                if (lane >= d) x += prev;
            }
            if (lane < int(blockDim.x / 32)) counts[lane] = x;
        }
        __syncthreads();
        int pos = base + (group == 0 ? 0 : counts[group - 1]) + __popc(ballot & ((1u << lane) - 1u));
        if (keep && pos < expected) live[pos] = k;
        base += counts[blockDim.x / 32 - 1];
        __syncthreads();
    }
    if (!threadIdx.x && base != expected) a.info[2] = 1;
}

__global__ void gather(View a, const int* live, Word* dst, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    int id = live[t];
    if (id < 0 || id >= a.n) { atomicExch(a.info + 2, 1); return; }
    for (int j = blockIdx.y; j < int((a.len[id] + 3) / 4); j += gridDim.y) {
        dst[address(a, t) + j * 128] = a.col[address(a, id) + j * 128];
    }
}

template <int W>
__device__ __forceinline__ unsigned lcs(const View& a, int v, int n, const Word* m, int words) {
    Word x[W];
    #pragma unroll
    for (int j = 0; j < W; ++j) x[j] = ~0u;
    for (int k = 0; k < n; k += 4) {
        Word chars = a.packed[(k / 4) * 128 + v];
        #pragma unroll 4
        for (int i = 0; i < 4; ++i) {
            Word sym = (chars >> (i * 8)) & 255u, cy = 0;
            #pragma unroll
            for (int j = 0; j < W; ++j) {
                Word old = x[j];
                Word hit = old & m[j * kSymbols + sym];
                Key sum  = Key(old) + hit + cy;
                cy = Word(sum >> 32);
                x[j] = Word(sum) | (old & ~m[j * kSymbols + sym]);
            }
        }
    }
    unsigned z = 0;
    #pragma unroll
    for (int j = 0; j < W; ++j) if (j < words) z += __popc(~x[j]);
    return z;
}

__device__ __forceinline__ int width_bucket(int w) {
    return w <= 8 ? w : w <= 12 ? 12 : w <= 16 ? 16 : w <= 24 ? 24 : w <= 32 ? 32 : w <= 48 ? 48 : 72;
}

template <int MaxW>
__device__ __forceinline__ unsigned calc(const View& a, int v, int n, const Word* m, int w) {
#define FP_C(W) case W: return lcs<W>(a, v, n, m, w)
    switch (width_bucket(w)) {
        FP_C(1); FP_C(2); FP_C(3); FP_C(4); FP_C(5); FP_C(6); FP_C(7); FP_C(8);
    }
    if constexpr (MaxW > 8) {
        switch (width_bucket(w)) { FP_C(12); FP_C(16); FP_C(24); }
        if constexpr (MaxW > 24) { switch (width_bucket(w)) { FP_C(32); FP_C(48); FP_C(72); } }
    }
#undef FP_C
    atomicExch(a.info + 2, 1);
    return 0;
}

template <int MaxW, bool Fuse, bool Direct = false>
__global__ void relax(View a, int offset) {
    __shared__ Word m[MaxW * kSymbols];
    int q = 0, t = blockIdx.x * blockDim.x + threadIdx.x;
    int k = 0;
    if constexpr (Fuse) {
        k = a.info[0] + offset;
        if (k) {
            Key last = a.edges[k - 1];
            if (!last || last == kInf) { if (!t) atomicExch(a.info + 2, 1); return; }
            auto x = Direct ? unpackkey(last >> 1, a.n, false) : unpackkey(last, a.n, a.tri);
            if (x.a < 0 || x.a >= x.b || x.b >= a.n) { if (!t) atomicExch(a.info + 2, 1); return; }
            if constexpr (Direct) {
                q = (last & 1) ? x.b : x.a;
            } else {
                if ((a.best[x.a] == last) == (a.best[x.b] == last)) {
                    if (!t) atomicExch(a.info + 2, 1);
                    return;
                }
                q = (a.best[x.a] == last) ? x.a : x.b;
            }
        }
    } else {
        q = a.info[1];
    }

    int v = (t < a.count && a.live) ? a.live[t] : t;
    int len = a.len[q], w = (len + 31) / 32;
    const Word* qm = a.mask + (a.cache ? a.offset[q] : 0);
    for (int i = threadIdx.x; i < width_bucket(w) * kSymbols; i += blockDim.x) {
        m[i] = i < w * kSymbols ? qm[i] : 0;
    }
    __syncthreads();

    Key key = 0;
    if (t < a.count && unsigned(v) < unsigned(a.n)) {
        if constexpr (Direct) {
            if (v == q) a.best[v] = 0;
            else key = a.best[v];
        } else if constexpr (Fuse) {
            if (v == q) a.visited[v] = 1;
            else if (!a.visited[v]) key = a.best[v];
        } else {
            key = a.best[v];
        }
    }

    auto candidate = [&](Word rank) -> Key {
        if constexpr (Direct) return (packkey(rank, q, v, a.n, false) << 1) | Key(v > q);
        else return packkey(rank, q, v, a.n, a.tri);
    };

    if (key) {
        int n = a.len[v];
        const Word* r = a.ranks + (n + len) * a.rd;
        if (r[min(len, n)] == ~0u) {
            atomicExch(a.info + 2, 1);
        } else if (candidate(r[min(len, n)]) < key) {
            unsigned l = calc<MaxW>(a, address(a, t), n, m, w);
            if (l > unsigned(min(len, n))) { atomicExch(a.info + 2, 1); l = 0; }
            if (r[l] == ~0u) atomicExch(a.info + 2, 1);
            else key = smaller(key, candidate(r[l]));
            a.best[v] = key;
        }
    }

    key = min_block<kBlock>(key ? key : kInf);
    if (threadIdx.x == 0) {
        if constexpr (Fuse) { if (key != kInf) atomicMin(a.edges + k, key); }
        else a.partial[blockIdx.x] = key;
    }
}

inline int run_prim_mst(
    int gpu_id,
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    int dist_mode,
    uint32_t* out_u,
    uint32_t* out_v,
    double* out_dist)
{
    if (n_seqs < 2 || n_seqs > 2000000u) return kRcUnsupported;
    if (dist_mode != FAMSA_DIST_INDEL_DIV_LCS && dist_mode != FAMSA_DIST_INDEL075_DIV_LCS) {
        return kRcUnsupported;
    }
    const bool use_pow075 = (dist_mode == FAMSA_DIST_INDEL075_DIV_LCS);
    uint32_t max_len = 0;
    for (uint32_t i = 0; i < n_seqs; ++i) {
        if (lens[i] == 0) return kRcUnsupported;
        if (lens[i] > max_len) max_len = lens[i];
    }
    if (max_len > (uint32_t)kMaxLen) return kRcUnsupported;

    try {
        FAMSA_PRIM_TRY(cudaSetDevice(gpu_id));
        const int n = (int)n_seqs;
        const int m = (int)max_len;
        const int rd = m + 1;

        std::vector<double> pow075(2 * m + 1, 0.0);
        if (use_pow075) {
            for (int i = 0; i <= 2 * m; ++i) pow075[i] = std::pow(double(i), 0.75);
        }
        auto metric = [&](int sum, int l) -> double {
            if (l == 0) return std::nextafter(DBL_MAX, 0.0);
            int indel = sum - 2 * l;
            return use_pow075 ? (pow075[indel] / double(l)) : (double(indel) / double(l));
        };

        std::vector<Word> h_lens(n);
        std::vector<int> freq(m + 1, 0), upper(2 * m + 1, -1);
        for (int i = 0; i < n; ++i) { h_lens[i] = lens[i]; freq[lens[i]]++; }
        for (int a = 1; a <= m; ++a) if (freq[a]) {
            for (int b = a; b <= m; ++b) if (freq[b] > (a == b)) upper[a + b] = a;
        }

        std::vector<std::pair<double, unsigned>> order;
        order.reserve(size_t(m) * m);
        for (int sum = 2; sum <= 2 * m; ++sum) {
            for (int l = 0; l <= upper[sum]; ++l) {
                order.emplace_back(metric(sum, l), unsigned(sum * rd + l));
            }
        }
        std::sort(order.begin(), order.end());
        std::vector<Word> h_ranks(size_t(2 * m + 1) * rd, ~0u);
        std::vector<double> h_values;
        h_values.reserve(order.size());
        for (const auto& kv : order) {
            if (h_values.empty() || h_values.back() != kv.first) h_values.push_back(kv.first);
            h_ranks[kv.second] = unsigned(h_values.size() - 1);
        }

        const bool force_tri = env_flag_set("FAMSA_PRIM_FORCE_TRI");
        const bool tri = force_tri || (n > kTop21) || (h_values.size() >= (1u << 22));
        if (h_values.empty() || h_values.size() > (~Key(0) - 1) / pairs_of(n)) return kRcUnsupported;

        const int nb = (n + 127) / 128;
        std::vector<Word> h_slab(nb + 1, 0);
        Word high = 0;
        for (int i = n - 1; i >= 0; --i) {
            if (h_lens[i] > high) high = h_lens[i];
            if (!(i & 127)) h_slab[i / 128] = 128u * ((high + 3u) / 4u);
        }
        size_t words = 0;
        for (auto& v : h_slab) {
            Word step = v;
            v = Word(words);
            words += step;
            if (words >= 2100000000ull) return kRcUnsupported;
        }
        std::vector<Word> h_cols(words, 0x16161616u);
        std::vector<Word> h_maskoff;
        h_maskoff.reserve(n + 1);
        h_maskoff.push_back(0);
        uint64_t mask_sz = 0;
        for (int i = 0; i < n; ++i) {
            mask_sz += 24ull * ((h_lens[i] + 31u) / 32u);
            if (mask_sz > std::numeric_limits<Word>::max()) { h_maskoff.clear(); break; }
            h_maskoff.push_back(Word(mask_sz));
        }

        for (int i = 0; i < n; ++i) {
            const uint8_t* s = seqs_flat + offsets[i];
            Word L = h_lens[i];
            Word base = h_slab[i / 128] + (i & 127);
            for (Word j = 0; j < L; j += 4) {
                Word val = 0;
                for (Word k = 0; k < 4; ++k) {
                    uint8_t c = (j + k < L) ? s[j + k] : 22u;
                    if (c >= 20u) c = 22u;
                    val |= Word(c) << (8 * k);
                }
                h_cols[base + 128u * (j / 4)] = val;
            }
        }

        Control ctl;
        ctl.open();
        auto stream = ctl.s;
        size_t avail = 0, total = 0;
        FAMSA_PRIM_TRY(cudaMemGetInfo(&avail, &total));
        size_t need = (h_lens.size() + h_cols.size() + h_ranks.size() + h_slab.size() + h_maskoff.size()) * sizeof(Word)
                    + size_t(n) * 24 + (1u << 20);
        const bool force_nocache = env_flag_set("FAMSA_PRIM_FORCE_NOCACHE");
        const bool force_nodirect = env_flag_set("FAMSA_PRIM_FORCE_NODIRECT");
        bool cache = !force_nocache && !h_maskoff.empty() &&
            need + (size_t(512) << 20) + sizeof(Word) * (size_t(h_maskoff.back()) + h_cols.size() + n) < avail;
        if (cache) need += sizeof(Word) * size_t(h_maskoff.back());
        if (need + (size_t(256) << 20) > avail) return kRcOom;

        int blocks = (n + kBlock - 1) / kBlock;
        const bool compact = (n >= 24576) &&
            (need + h_cols.size() * sizeof(Word) + size_t(n) * sizeof(int) + (size_t(256) << 20) < avail);
        const bool fuse = cache;
        const bool direct = !force_nodirect && fuse && !tri && h_values.size() < (1u << 21);

        size_t alloc_bytes = 0;
        DevBuf<Word> d_len, d_col, d_ranks, d_mask, d_packed, d_slab, d_offset, d_visited;
        DevBuf<int>  d_live, d_info;
        DevBuf<Key>  d_best, d_partial, d_edges;
        // Declared after DevBufs so on unwind the stream synchronizes before async-uploaded host
        // vectors or device buffers are freed.
        StreamSyncGuard sync_guard(stream);
        if (compact) { d_packed.alloc(h_cols.size(), alloc_bytes); d_live.alloc(n, alloc_bytes); }
        d_len.upload(h_lens, alloc_bytes, stream);
        d_col.upload(h_cols, alloc_bytes, stream);
        d_ranks.upload(h_ranks, alloc_bytes, stream);
        d_slab.upload(h_slab, alloc_bytes, stream);
        if (cache) d_offset.upload(h_maskoff, alloc_bytes, stream);
        if (fuse && !direct) {
            d_visited.alloc(n, alloc_bytes);
            FAMSA_PRIM_TRY(cudaMemsetAsync(d_visited.p, 0, n * sizeof(Word), stream));
        }
        d_mask.alloc(cache ? h_maskoff.back() : kCap * kSymbols, alloc_bytes);
        d_best.alloc(n, alloc_bytes);
        d_partial.alloc(blocks, alloc_bytes);
        d_edges.alloc(n - 1, alloc_bytes);
        d_info.alloc(3, alloc_bytes);
        FAMSA_PRIM_TRY(cudaMemsetAsync(d_best.p, 0xff, n * sizeof(Key), stream));
        if (fuse) FAMSA_PRIM_TRY(cudaMemsetAsync(d_edges.p, 0xff, (n - 1) * sizeof(Key), stream));

        View a{d_len.p, d_col.p, d_ranks.p, d_mask.p, d_best.p, d_partial.p, d_edges.p, d_info.p,
               n, rd, blocks, d_col.p, nullptr, n, d_slab.p, d_offset.p, cache, tri, d_visited.p};

        FAMSA_PRIM_TRY(cudaEventRecord(ctl.start, stream));
        if (cache) make_all<<<n, 128, 0, stream>>>(a);
        init<<<1, kChoices, 0, stream>>>(a);
        const bool tiny = (m <= 256);
        FAMSA_PRIM_TRY(cudaGetLastError());

        auto step = [&](int off) {
            if (fuse) {
                if (direct) {
                    if (tiny)        relax<8, true, true><<<a.blocks, kBlock, 0, stream>>>(a, off);
                    else if (m<=768) relax<24, true, true><<<a.blocks, kBlock, 0, stream>>>(a, off);
                    else             relax<72, true, true><<<a.blocks, kBlock, 0, stream>>>(a, off);
                } else if (tiny) {
                    relax<8, true><<<a.blocks, kBlock, 0, stream>>>(a, off);
                } else if (m <= 768) {
                    relax<24, true><<<a.blocks, kBlock, 0, stream>>>(a, off);
                } else {
                    relax<72, true><<<a.blocks, kBlock, 0, stream>>>(a, off);
                }
            } else {
                if (tiny)        relax<8, false><<<a.blocks, kBlock, 0, stream>>>(a, 0);
                else if (m<=768) relax<24, false><<<a.blocks, kBlock, 0, stream>>>(a, 0);
                else             relax<72, false><<<a.blocks, kBlock, 0, stream>>>(a, 0);
                advance<<<1, kChoices, 0, stream>>>(a);
            }
        };

        constexpr int kBatch = 128;
        int k = 0;
        while (k < n - 1) {
            if (k && compact) {
                int remaining = n - k - (fuse ? 0 : 1);
                select_live<<<1, 512, 0, stream>>>(a, d_live.p, remaining);
                gather<<<dim3((remaining + 127) / 128, 16), 128, 0, stream>>>(a, d_live.p, d_packed.p, remaining);
                a.live = d_live.p; a.packed = d_packed.p; a.count = remaining;
                a.blocks = (remaining + kBlock - 1) / kBlock;
            }
            int end = n - 1;
            if (compact && end - k > 12288) {
                end = k + std::max(4096, ((n - k) / 6 / kBatch) * kBatch);
            }
            if (end - k >= kBatch) {
                {
                    CaptureGuard cap_guard;
                    cap_guard.begin(stream);
                    for (int i = 0; i < kBatch; ++i) step(i);
                    if (fuse) commit<<<1, 1, 0, stream>>>(a, kBatch);
                    cap_guard.end(&ctl.graph);
                }
                FAMSA_PRIM_TRY(cudaGraphInstantiate(&ctl.exe, ctl.graph, 0));
                for (; k + kBatch <= end; k += kBatch) {
                    FAMSA_PRIM_TRY(cudaGraphLaunch(ctl.exe, stream));
                    if ((k & 4095) == 0) FAMSA_PRIM_TRY(cudaStreamSynchronize(stream));
                }
                FAMSA_PRIM_TRY(cudaGraphExecDestroy(ctl.exe)); ctl.exe = nullptr;
                FAMSA_PRIM_TRY(cudaGraphDestroy(ctl.graph)); ctl.graph = nullptr;
            }
            int start = k;
            for (; k < end; ++k) {
                step(k - start);
                if ((k & 4095) == 0) FAMSA_PRIM_TRY(cudaStreamSynchronize(stream));
            }
            if (fuse && end > start) commit<<<1, 1, 0, stream>>>(a, end - start);
            if (k < n - 1) FAMSA_PRIM_TRY(cudaStreamSynchronize(stream));
        }

        FAMSA_PRIM_TRY(cudaGetLastError());
        FAMSA_PRIM_TRY(cudaEventRecord(ctl.stop, stream));
        int state[3] = {};
        std::vector<Key> h_edges(n - 1);
        FAMSA_PRIM_TRY(cudaMemcpyAsync(state, d_info.p, sizeof(state), cudaMemcpyDeviceToHost, stream));
        FAMSA_PRIM_TRY(cudaMemcpyAsync(h_edges.data(), d_edges.p, sizeof(Key) * (n - 1), cudaMemcpyDeviceToHost, stream));
        FAMSA_PRIM_TRY(cudaStreamSynchronize(stream));
        sync_guard.disarm();
        if (state[0] != n - 1 || state[2] != 0) return kRcInvariant;

        if (direct) {
            std::vector<unsigned char> used(n, 0);
            used[0] = 1;
            for (Key& ek : h_edges) {
                if (!ek || ek == kInf) return kRcInvariant;
                PairNumber e = unpackkey(ek >> 1, n, false);
                int v = (ek & 1) ? e.b : e.a;
                int u = (ek & 1) ? e.a : e.b;
                if (e.a < 0 || e.a >= e.b || e.b >= n || used[v] || !used[u]) return kRcInvariant;
                used[v] = 1;
                ek >>= 1;
            }
        } else {
            // Verify spanning-tree connectivity (acyclic n-1 edges across 0..n-1)
            std::vector<int> par(n);
            for (int i = 0; i < n; ++i) par[i] = i;
            auto find_root = [&](int x) {
                while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
                return x;
            };
            for (int i = 0; i < n - 1; ++i) {
                if ((tri && h_edges[i] == 0) || h_edges[i] == kInf) return kRcInvariant;
                PairNumber e = unpackkey(h_edges[i], n, tri);
                if (e.a < 0 || e.a >= e.b || e.b >= n || e.r >= h_values.size()) return kRcInvariant;
                int ra = find_root(e.a), rb = find_root(e.b);
                if (ra == rb) return kRcInvariant;
                par[ra] = rb;
            }
        }

        for (int i = 0; i < n - 1; ++i) {
            PairNumber e = unpackkey(h_edges[i], n, tri);
            if (e.a < 0 || e.a >= e.b || e.b >= n || e.r >= h_values.size()) return kRcInvariant;
            out_u[i] = (uint32_t)e.a;
            out_v[i] = (uint32_t)e.b;
            out_dist[i] = h_values[e.r];
        }

        // Emit FAMSA_PRIM_STATS strictly AFTER all endpoint, spanning-tree, and rank validations pass.
        if (std::getenv("FAMSA_PRIM_STATS")) {
            float gpu_ms = 0.0f;
            cudaEventElapsedTime(&gpu_ms, ctl.start, ctl.stop);
            std::fprintf(stderr,
                "FAMSA_PRIM_STATS n=%d maxlen=%d ranks=%zu alloc_bytes=%zu kernel_ms=%.3f direct=%d compact=%d cache=%d tri=%d\n",
                n, m, h_values.size(), alloc_bytes, (double)gpu_ms, int(direct), int(compact), int(cache), int(tri));
        }
        return kRcOk;
    } catch (const CudaErr& e) {
        cudaGetLastError();
        return (e.code == cudaErrorMemoryAllocation) ? kRcOom : kRcRuntime;
    } catch (...) {
        cudaGetLastError();
        return kRcRuntime;
    }
}

} // namespace famsa_prim
