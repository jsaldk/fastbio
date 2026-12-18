// kraken2-fast CUDA engine (built twice: CUDA 13 and CUDA 12), loaded by the
// Rust binary with dlopen. One thread classifies one fragment (one or two
// mates): 2-bit encoding, rolling canonical l-mers, sliding-window minimizer,
// MurmurHash3 + linear-probe lookup in the VRAM-resident compact hash table,
// and run-length encoding of the per-k-mer taxa (upstream `taxa` vector).
// Runs are then compacted on the device so only a few bytes per read return.

#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <string>
#include <vector>

#define K2F_EXPORT extern "C" __attribute__((visibility("default")))

struct K2fParams {
    uint32_t k, l, w, value_bits;
    uint64_t lmer_mask, spaced, toggle, min_hash, capacity;
    uint64_t fm_magic;
    uint32_t fm_shift, fm_kind;
    uint32_t marker_ambig, marker_mate;
};

struct Run {
    uint32_t code;
    uint32_t count;
};

struct K2fSlotBufs {
    uint8_t *seq;          // pinned: concatenated mate sequences
    uint64_t *frags;       // pinned: per fragment off1, len1, off2, len2
    uint64_t *cap_off;     // pinned: per fragment scratch offset (host computed)
    Run *runs;             // pinned: compacted runs (out)
    uint32_t *run_len;     // pinned: runs per fragment (out)
    uint32_t *run_off;     // pinned: offset of each fragment's runs (out)
    int64_t *hit_groups;   // pinned: minimizer hit groups per fragment (out)
};

struct Slot {
    cudaStream_t stream = nullptr;
    K2fSlotBufs h{};
    // capacities (elements)
    uint64_t seq_cap = 0, frag_cap = 0, run_cap = 0;
    uint8_t *d_seq = nullptr;
    uint64_t *d_frags = nullptr, *d_cap_off = nullptr;
    Run *d_scratch = nullptr, *d_runs = nullptr;
    uint32_t *d_run_len = nullptr, *d_run_off = nullptr;
    int64_t *d_hg = nullptr;
    void *d_temp = nullptr;
    size_t temp_bytes = 0;
};

struct Engine {
    int device = 0;
    K2fParams p{};
    uint32_t *d_table = nullptr;
    std::vector<Slot> slots;
    std::string err;
};

static void set_err(Engine *e, const char *what, cudaError_t c) {
    char b[512];
    snprintf(b, sizeof b, "%s: %s", what, cudaGetErrorString(c));
    e->err = b;
}

#define CK(e, call)                                   \
    do {                                              \
        cudaError_t c_ = (call);                      \
        if (c_ != cudaSuccess) {                      \
            set_err((e), #call, c_);                  \
            return -1;                                \
        }                                             \
    } while (0)

// ---------------------------------------------------------------- device code

__device__ __forceinline__ uint64_t murmur3(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

__device__ __forceinline__ uint64_t fast_rem(const K2fParams &p, uint64_t n) {
    uint64_t q;
    if (p.fm_kind == 0) {
        q = n >> p.fm_shift;
    } else if (p.fm_kind == 1) {
        q = __umul64hi(p.fm_magic, n) >> p.fm_shift;
    } else {
        uint64_t t = __umul64hi(p.fm_magic, n);
        q = (((n - t) >> 1) + t) >> p.fm_shift;
    }
    return n - q * p.capacity;
}

__device__ __forceinline__ uint32_t probe(const uint32_t *__restrict__ table, const K2fParams &p, uint64_t hc) {
    const uint32_t vb = p.value_bits;
    const uint32_t vmask = (uint32_t)((1ull << vb) - 1);
    const uint32_t key = (uint32_t)(hc >> (32 + vb));
    const uint64_t first = fast_rem(p, hc);
    uint64_t idx = first;
    for (;;) {
        uint32_t c = __ldg(table + idx);
        uint32_t v = c & vmask;
        if (!v) return 0;
        if ((c >> vb) == key) return v;
        if (++idx == p.capacity) idx = 0;
        if (idx == first) return 0;
    }
}

__device__ __forceinline__ uint32_t encode(uint8_t ch) {
    uint8_t lc = ch | 0x20;
    return lc == 'a' ? 0u : lc == 'c' ? 1u : lc == 'g' ? 2u : lc == 't' ? 3u : 0xFFu;
}

template <int W>
__global__ void __launch_bounds__(128) classify_kernel(K2fParams p, const uint32_t *__restrict__ table,
                                                       const uint8_t *__restrict__ seq,
                                                       const uint64_t *__restrict__ frags, uint32_t n, int paired,
                                                       int quick, long long mhg,
                                                       const uint64_t *__restrict__ cap_off, Run *scratch,
                                                       uint32_t *run_len, int64_t *hg_out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Run *out = scratch + cap_off[i];
    uint32_t nr = 0;
    uint32_t cur_code = 0, cur_count = 0;  // pending run (cur_count == 0: none)
    long long hg = 0;
    bool stopped = false;
    const uint32_t k = p.k, l = p.l;
    const uint64_t mask = p.lmer_mask, spaced = p.spaced, toggle = p.toggle;
    const uint32_t rshift = 2 * (l - 1);
    const int mates = paired ? 2 : 1;

#define K2F_EMIT(code_)                                              \
    do {                                                             \
        uint32_t c__ = (code_);                                      \
        if (cur_count && c__ == cur_code) {                          \
            cur_count++;                                             \
        } else {                                                     \
            if (cur_count) out[nr++] = Run{cur_code, cur_count};     \
            cur_code = c__;                                          \
            cur_count = 1;                                           \
        }                                                            \
    } while (0)

    for (int mate = 0; mate < mates && !stopped; mate++) {
        const uint64_t off = frags[4 * (uint64_t)i + 2 * mate];
        const uint64_t len = frags[4 * (uint64_t)i + 2 * mate + 1];
        if (len >= k) {
            const uint8_t *s = seq + off;
            uint64_t fwd = 0, rev = 0;
            uint32_t clean = 0;
            uint64_t ring[W];
#pragma unroll
            for (int t = 0; t < W; t++) ring[t] = 0;
            uint64_t last = ~0ull;
            uint32_t last_taxon = 0;
            for (uint64_t pos = 0; pos < len; pos++) {
                uint32_t c = encode(__ldg(s + pos));
                uint64_t cand = 0;
                if (c == 0xFFu) {
                    clean = 0;
                } else {
                    clean++;
                    fwd = ((fwd << 2) | c) & mask;
                    rev = (rev >> 2) | ((uint64_t)(c ^ 3u) << rshift);
                    uint64_t canon = fwd < rev ? fwd : rev;
                    cand = (canon & spaced) ^ toggle;
                }
#pragma unroll
                for (int t = W - 1; t > 0; t--) ring[t] = ring[t - 1];
                ring[0] = cand;
                if (pos + 1 >= k) {
                    uint32_t code;
                    if (clean >= k) {
                        uint64_t m = ring[0];
#pragma unroll
                        for (int t = 1; t < W; t++) m = ring[t] < m ? ring[t] : m;
                        m ^= toggle;
                        if (m != last) {
                            last = m;
                            uint64_t hc = murmur3(m);
                            last_taxon = (p.min_hash && hc < p.min_hash) ? 0u : probe(table, p, hc);
                            hg += last_taxon != 0;
                        }
                        code = last_taxon;
                        if (quick && code && hg >= mhg) {
                            stopped = true;
                            break;
                        }
                    } else {
                        code = p.marker_ambig;
                    }
                    K2F_EMIT(code);
                }
            }
        }
        if (!stopped && paired && mate == 0) K2F_EMIT(p.marker_mate);
    }
    if (cur_count) out[nr++] = Run{cur_code, cur_count};
    run_len[i] = nr;
    hg_out[i] = hg;
#undef K2F_EMIT
}

__global__ void compact_kernel(uint32_t n, const uint64_t *__restrict__ cap_off, const Run *__restrict__ scratch,
                               const uint32_t *__restrict__ run_len, const uint32_t *__restrict__ run_off,
                               Run *out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Run *src = scratch + cap_off[i];
    Run *dst = out + run_off[i];
    for (uint32_t j = 0; j < run_len[i]; j++) dst[j] = src[j];
}

// ------------------------------------------------------------------ host API

K2F_EXPORT const char *k2f_cuda_version(void) {
#if CUDART_VERSION >= 13000
    return "cu13";
#else
    return "cu12";
#endif
}

K2F_EXPORT int k2f_cuda_device_count(void) {
    int n = 0;
    cudaError_t c = cudaGetDeviceCount(&n);
    if (c != cudaSuccess) return -(int)c;
    return n;
}

K2F_EXPORT int k2f_cuda_device_info(int dev, char *name, size_t name_len, uint64_t *free_b, uint64_t *total_b,
                                    int *cc_major, int *cc_minor) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return -1;
    if (name && name_len) {
        strncpy(name, prop.name, name_len - 1);
        name[name_len - 1] = 0;
    }
    *cc_major = prop.major;
    *cc_minor = prop.minor;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return -1;
    *free_b = f;
    *total_b = t;
    return 0;
}

K2F_EXPORT const char *k2f_cuda_last_error(void *h) {
    return h ? ((Engine *)h)->err.c_str() : "null handle";
}

K2F_EXPORT void *k2f_cuda_create(int dev, const K2fParams *p, int nslots, char *err, size_t errlen) {
    auto fail = [&](const char *what, cudaError_t c) -> void * {
        if (err && errlen) snprintf(err, errlen, "%s: %s", what, cudaGetErrorString(c));
        return nullptr;
    };
    cudaError_t c = cudaSetDevice(dev);
    if (c != cudaSuccess) return fail("cudaSetDevice", c);
    Engine *e = new Engine();
    e->device = dev;
    e->p = *p;
    c = cudaMalloc(&e->d_table, p->capacity * sizeof(uint32_t));
    if (c != cudaSuccess) {
        delete e;
        return fail("cudaMalloc(table)", c);
    }
    e->slots.resize(nslots > 0 ? nslots : 1);
    for (auto &s : e->slots) {
        c = cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking);
        if (c != cudaSuccess) {
            cudaFree(e->d_table);
            delete e;
            return fail("cudaStreamCreate", c);
        }
    }
    return e;
}

// Pinned host staging memory for the table upload (DMA at full PCIe speed).
K2F_EXPORT void *k2f_cuda_host_alloc(void *h, uint64_t bytes) {
    Engine *e = (Engine *)h;
    void *p = nullptr;
    if (cudaSetDevice(e->device) != cudaSuccess || cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess)
        return nullptr;
    return p;
}

K2F_EXPORT void k2f_cuda_host_free(void *h, void *p) {
    (void)h;
    cudaFreeHost(p);
}

K2F_EXPORT int k2f_cuda_upload_table(void *h, uint64_t cell_off, const uint32_t *cells, uint64_t n) {
    Engine *e = (Engine *)h;
    CK(e, cudaSetDevice(e->device));
    CK(e, cudaMemcpy(e->d_table + cell_off, cells, n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return 0;
}

static void free_slot(Slot &s) {
    cudaFreeHost(s.h.seq);
    cudaFreeHost(s.h.frags);
    cudaFreeHost(s.h.cap_off);
    cudaFreeHost(s.h.runs);
    cudaFreeHost(s.h.run_len);
    cudaFreeHost(s.h.run_off);
    cudaFreeHost(s.h.hit_groups);
    cudaFree(s.d_seq);
    cudaFree(s.d_frags);
    cudaFree(s.d_cap_off);
    cudaFree(s.d_scratch);
    cudaFree(s.d_runs);
    cudaFree(s.d_run_len);
    cudaFree(s.d_run_off);
    cudaFree(s.d_hg);
    cudaFree(s.d_temp);
    cudaStream_t st = s.stream;
    s = Slot();
    s.stream = st;
}

static uint64_t grow(uint64_t need, uint64_t have) {
    if (need <= have) return have;
    uint64_t c = have ? have : 1;
    while (c < need) c *= 2;
    return c;
}

// Ensure slot buffers hold seq_bytes / nfrag / run_cap and return the pinned
// host views.
K2F_EXPORT int k2f_cuda_reserve(void *h, int slot, uint64_t seq_bytes, uint64_t nfrag, uint64_t run_cap,
                                K2fSlotBufs *out) {
    Engine *e = (Engine *)h;
    Slot &s = e->slots[slot];
    CK(e, cudaSetDevice(e->device));
    if (seq_bytes > s.seq_cap) {
        uint64_t c = grow(seq_bytes, s.seq_cap);
        cudaFreeHost(s.h.seq);
        cudaFree(s.d_seq);
        s.h.seq = nullptr;
        s.d_seq = nullptr;
        CK(e, cudaMallocHost((void **)&s.h.seq, c));
        CK(e, cudaMalloc((void **)&s.d_seq, c));
        s.seq_cap = c;
    }
    if (nfrag > s.frag_cap) {
        uint64_t c = grow(nfrag, s.frag_cap);
        cudaFreeHost(s.h.frags);
        cudaFreeHost(s.h.cap_off);
        cudaFreeHost(s.h.run_len);
        cudaFreeHost(s.h.run_off);
        cudaFreeHost(s.h.hit_groups);
        cudaFree(s.d_frags);
        cudaFree(s.d_cap_off);
        cudaFree(s.d_run_len);
        cudaFree(s.d_run_off);
        cudaFree(s.d_hg);
        cudaFree(s.d_temp);
        s.d_temp = nullptr;
        CK(e, cudaMallocHost((void **)&s.h.frags, c * 4 * sizeof(uint64_t)));
        CK(e, cudaMallocHost((void **)&s.h.cap_off, c * sizeof(uint64_t)));
        CK(e, cudaMallocHost((void **)&s.h.run_len, c * sizeof(uint32_t)));
        CK(e, cudaMallocHost((void **)&s.h.run_off, c * sizeof(uint32_t)));
        CK(e, cudaMallocHost((void **)&s.h.hit_groups, c * sizeof(int64_t)));
        CK(e, cudaMalloc((void **)&s.d_frags, c * 4 * sizeof(uint64_t)));
        CK(e, cudaMalloc((void **)&s.d_cap_off, c * sizeof(uint64_t)));
        CK(e, cudaMalloc((void **)&s.d_run_len, c * sizeof(uint32_t)));
        CK(e, cudaMalloc((void **)&s.d_run_off, c * sizeof(uint32_t)));
        CK(e, cudaMalloc((void **)&s.d_hg, c * sizeof(int64_t)));
        size_t tb = 0;
        CK(e, cub::DeviceScan::ExclusiveSum(nullptr, tb, s.d_run_len, s.d_run_off, (int)c, s.stream));
        CK(e, cudaMalloc(&s.d_temp, tb));
        s.temp_bytes = tb;
        s.frag_cap = c;
    }
    if (run_cap > s.run_cap) {
        uint64_t c = grow(run_cap, s.run_cap);
        cudaFreeHost(s.h.runs);
        cudaFree(s.d_scratch);
        cudaFree(s.d_runs);
        s.h.runs = nullptr;
        CK(e, cudaMallocHost((void **)&s.h.runs, c * sizeof(Run)));
        CK(e, cudaMalloc((void **)&s.d_scratch, c * sizeof(Run)));
        CK(e, cudaMalloc((void **)&s.d_runs, c * sizeof(Run)));
        s.run_cap = c;
    }
    *out = s.h;
    return 0;
}

typedef void (*KernelFn)(K2fParams, const uint32_t *, const uint8_t *, const uint64_t *, uint32_t, int, int,
                         long long, const uint64_t *, Run *, uint32_t *, int64_t *);

static KernelFn pick_kernel(uint32_t w) {
    switch (w) {
        case 1: return classify_kernel<1>;
        case 2: return classify_kernel<2>;
        case 3: return classify_kernel<3>;
        case 4: return classify_kernel<4>;
        case 5: return classify_kernel<5>;
        case 6: return classify_kernel<6>;
        case 7: return classify_kernel<7>;
        case 8: return classify_kernel<8>;
        default: return nullptr;
    }
}

// Classify nfrag fragments staged in the slot's pinned buffers. On return the
// slot's runs/run_len/run_off/hit_groups hold the results; *total_runs is the
// number of compacted runs.
K2F_EXPORT int k2f_cuda_classify(void *h, int slot, uint64_t seq_bytes, uint32_t nfrag, int paired, int quick,
                                 int64_t mhg, uint64_t *total_runs) {
    Engine *e = (Engine *)h;
    Slot &s = e->slots[slot];
    KernelFn kern = pick_kernel(e->p.w);
    if (!kern) {
        e->err = "unsupported minimizer window";
        return -1;
    }
    CK(e, cudaSetDevice(e->device));
    cudaStream_t st = s.stream;
    CK(e, cudaMemcpyAsync(s.d_seq, s.h.seq, seq_bytes, cudaMemcpyHostToDevice, st));
    CK(e, cudaMemcpyAsync(s.d_frags, s.h.frags, (uint64_t)nfrag * 4 * sizeof(uint64_t), cudaMemcpyHostToDevice, st));
    CK(e, cudaMemcpyAsync(s.d_cap_off, s.h.cap_off, (uint64_t)nfrag * sizeof(uint64_t), cudaMemcpyHostToDevice, st));
    const int bs = 128;
    const unsigned grid = (nfrag + bs - 1) / bs;
    kern<<<grid, bs, 0, st>>>(e->p, e->d_table, s.d_seq, s.d_frags, nfrag, paired, quick, (long long)mhg,
                              s.d_cap_off, s.d_scratch, s.d_run_len, s.d_hg);
    CK(e, cudaGetLastError());
    size_t tb = s.temp_bytes;
    CK(e, cub::DeviceScan::ExclusiveSum(s.d_temp, tb, s.d_run_len, s.d_run_off, (int)nfrag, st));
    compact_kernel<<<grid, bs, 0, st>>>(nfrag, s.d_cap_off, s.d_scratch, s.d_run_len, s.d_run_off, s.d_runs);
    CK(e, cudaGetLastError());
    CK(e, cudaMemcpyAsync(s.h.run_len, s.d_run_len, nfrag * sizeof(uint32_t), cudaMemcpyDeviceToHost, st));
    CK(e, cudaMemcpyAsync(s.h.run_off, s.d_run_off, nfrag * sizeof(uint32_t), cudaMemcpyDeviceToHost, st));
    CK(e, cudaMemcpyAsync(s.h.hit_groups, s.d_hg, nfrag * sizeof(int64_t), cudaMemcpyDeviceToHost, st));
    CK(e, cudaStreamSynchronize(st));
    uint64_t total = nfrag ? (uint64_t)s.h.run_off[nfrag - 1] + s.h.run_len[nfrag - 1] : 0;
    if (total) {
        CK(e, cudaMemcpyAsync(s.h.runs, s.d_runs, total * sizeof(Run), cudaMemcpyDeviceToHost, st));
        CK(e, cudaStreamSynchronize(st));
    }
    *total_runs = total;
    return 0;
}

K2F_EXPORT void k2f_cuda_destroy(void *h) {
    Engine *e = (Engine *)h;
    if (!e) return;
    cudaSetDevice(e->device);
    for (auto &s : e->slots) {
        free_slot(s);
        if (s.stream) cudaStreamDestroy(s.stream);
    }
    cudaFree(e->d_table);
    delete e;
}
