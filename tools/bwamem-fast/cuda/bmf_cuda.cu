// bwamem-fast CUDA engine: batched FM-index seeding (mem_collect_intv before its
// final sort) and suffix-array lookups for every seed occurrence that
// mem_chain visits. Exact ports of the BWA-MEM 0.7.17 routines; results are
// bit-identical to the CPU path. Loaded at runtime with dlopen.
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#define BMF_API extern "C" __attribute__((visibility("default")))

struct BmfIntv {
    uint64_t x0, x1, x2, info;
};
struct BmfIndexDesc {
    const uint32_t* bwt;
    uint64_t bwt_words;
    uint64_t l2[5];
    uint64_t primary;
    uint64_t seq_len;
    const uint64_t* sa;  // sa[1 .. n_sa-1] as stored in the .sa file
    uint64_t n_sa;
    uint64_t sa_intv;
};
struct BmfOpt {
    int32_t min_seed_len;
    int32_t split_len;
    int32_t split_width;
    int32_t max_occ;
    uint64_t max_mem_intv;
};
struct BmfOut {
    const BmfIntv* intv;     // per read, unsorted (collect_intv order before introsort)
    const uint32_t* cnt;     // intervals per read, BMF_OVF = do this read on the CPU
    const uint64_t* off;     // first interval of each read
    const uint64_t* sa;      // SA values, grouped per interval in mem_chain's k order
    const uint64_t* sa_off;  // first SA value of each interval
    uint64_t n_intv;
    uint64_t n_sa;
};

static const uint32_t BMF_OVF = 0xffffffffu;
static const int MAXLEN = 256;          // longer reads go to the CPU
static const int LCAP = MAXLEN + 2;     // smem1a scratch entries
static const int MEMCAP = 512;          // intervals per read
static const int PER_THREAD = MEMCAP + 3 * LCAP;

struct DIdx {
    const uint32_t* __restrict__ bwt;
    const uint64_t* __restrict__ sa;
    uint64_t l2[5];
    uint64_t primary, seq_len, sa_intv;
};

#define LO 0x5555555555555555ULL

__device__ __forceinline__ void load_block(const DIdx& I, uint64_t k, uint32_t w[16]) {
    const uint4* p = reinterpret_cast<const uint4*>(I.bwt + ((k >> 7) << 4));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 v = __ldg(p + i);
        w[4 * i] = v.x;
        w[4 * i + 1] = v.y;
        w[4 * i + 2] = v.z;
        w[4 * i + 3] = v.w;
    }
}

__device__ __forceinline__ uint64_t word64(const uint32_t w[16], int q) {
    return ((uint64_t)w[8 + 2 * q] << 32) | w[8 + 2 * q + 1];
}

__device__ __forceinline__ void count4(const uint32_t w[16], uint64_t m, uint64_t cnt[4]) {
    uint32_t a = 0, c = 0, g = 0;
    int full = (int)(m >> 5);
    for (int q = 0; q < full; ++q) {
        uint64_t x = word64(w, q);
        uint64_t lo = x & LO, hi = (x >> 1) & LO;
        a += __popcll(~(hi | lo) & LO);
        c += __popcll(lo & ~hi);
        g += __popcll(hi & ~lo);
    }
    uint32_t r = (uint32_t)(m & 31);
    if (r) {
        uint64_t x = word64(w, full);
        uint64_t mask = ~0ULL << (64 - 2 * r);
        uint64_t lo = x & LO & mask, hi = (x >> 1) & LO & mask;
        a += __popcll(~(hi | lo) & LO & mask);
        c += __popcll(lo & ~hi);
        g += __popcll(hi & ~lo);
    }
    uint32_t t = (uint32_t)m - a - c - g;
    cnt[0] += a;
    cnt[1] += c;
    cnt[2] += g;
    cnt[3] += t;
}

__device__ __forceinline__ void block_counts(const uint32_t w[16], uint64_t cnt[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) cnt[i] = (uint64_t)w[2 * i] | ((uint64_t)w[2 * i + 1] << 32);
}

__device__ __forceinline__ void occ4(const DIdx& I, uint64_t k, uint64_t cnt[4]) {
    if (k == ~0ULL) {
        cnt[0] = cnt[1] = cnt[2] = cnt[3] = 0;
        return;
    }
    k -= (k >= I.primary);
    uint32_t w[16];
    load_block(I, k, w);
    block_counts(w, cnt);
    count4(w, (k & 127) + 1, cnt);
}

__device__ __forceinline__ void occ4_2(const DIdx& I, uint64_t k, uint64_t l, uint64_t ck[4], uint64_t cl[4]) {
    uint64_t k2 = k - (uint64_t)(k >= I.primary);
    uint64_t l2 = l - (uint64_t)(l >= I.primary);
    if ((l2 >> 7) != (k2 >> 7) || k == ~0ULL || l == ~0ULL) {
        occ4(I, k, ck);
        occ4(I, l, cl);
    } else {
        uint32_t w[16];
        load_block(I, k2, w);
        block_counts(w, ck);
#pragma unroll
        for (int i = 0; i < 4; ++i) cl[i] = ck[i];
        count4(w, (k2 & 127) + 1, ck);
        count4(w, (l2 & 127) + 1, cl);
    }
}

__device__ __forceinline__ void set_intv(const DIdx& I, int c, BmfIntv& ik) {
    ik.x0 = I.l2[c] + 1;
    ik.x2 = I.l2[c + 1] - I.l2[c];
    ik.x1 = I.l2[3 - c] + 1;
    ik.info = 0;
}

__device__ void extend(const DIdx& I, const BmfIntv& ik, BmfIntv ok[4], int is_back) {
    uint64_t ikx_nb = is_back ? ik.x0 : ik.x1;
    uint64_t ikx_b = is_back ? ik.x1 : ik.x0;
    uint64_t tk[4], tl[4];
    occ4_2(I, ikx_nb - 1, ikx_nb - 1 + ik.x2, tk, tl);
    for (int i = 0; i < 4; ++i) {
        uint64_t v = I.l2[i] + 1 + tk[i];
        if (is_back) ok[i].x0 = v; else ok[i].x1 = v;
        ok[i].x2 = tl[i] - tk[i];
    }
    uint64_t b3 = ikx_b + (uint64_t)(ikx_nb <= I.primary && ikx_nb + ik.x2 - 1 >= I.primary);
    uint64_t b2 = b3 + ok[3].x2, b1 = b2 + ok[2].x2, b0 = b1 + ok[1].x2;
    if (is_back) {
        ok[3].x1 = b3; ok[2].x1 = b2; ok[1].x1 = b1; ok[0].x1 = b0;
    } else {
        ok[3].x0 = b3; ok[2].x0 = b2; ok[1].x0 = b1; ok[0].x0 = b0;
    }
}

// bwt_smem1a; returns the next start position. Arrays hold up to LCAP entries.
__device__ int smem1a(const DIdx& I, const uint8_t* q, int len, int x, uint64_t min_intv, uint64_t max_intv,
                      BmfIntv* mem, int* n_mem, BmfIntv* prev, BmfIntv* curr) {
    int nm = 0;
    *n_mem = 0;
    if (q[x] > 3) return x + 1;
    if (min_intv < 1) min_intv = 1;
    BmfIntv ik, ok[4];
    set_intv(I, q[x], ik);
    ik.info = (uint64_t)(x + 1);
    int nc = 0;
    int i = x + 1;
    for (; i < len; ++i) {
        if (ik.x2 < max_intv) {
            curr[nc++] = ik;
            break;
        } else if (q[i] < 4) {
            int c = 3 - q[i];
            extend(I, ik, ok, 0);
            if (ok[c].x2 != ik.x2) {
                curr[nc++] = ik;
                if (ok[c].x2 < min_intv) break;
            }
            ik = ok[c];
            ik.info = (uint64_t)(i + 1);
        } else {
            curr[nc++] = ik;
            break;
        }
    }
    if (i == len) curr[nc++] = ik;
    for (int a = 0, b = nc - 1; a < b; ++a, --b) {
        BmfIntv t = curr[a]; curr[a] = curr[b]; curr[b] = t;
    }
    int ret = (int)curr[0].info;
    BmfIntv* pv = curr; int np = nc;
    BmfIntv* cu = prev;
    for (i = x - 1; i >= -1; --i) {
        int c = i < 0 ? -1 : (q[i] < 4 ? q[i] : -1);
        nc = 0;
        for (int j = 0; j < np; ++j) {
            BmfIntv p = pv[j];
            if (c >= 0 && ik.x2 >= max_intv) extend(I, p, ok, 1);
            if (c < 0 || ik.x2 < max_intv || ok[c].x2 < min_intv) {
                if (nc == 0) {
                    if (nm == 0 || (uint64_t)(i + 1) < mem[nm - 1].info >> 32) {
                        ik = p;
                        ik.info |= (uint64_t)(i + 1) << 32;
                        mem[nm++] = ik;
                    }
                }
            } else if (nc == 0 || ok[c].x2 != cu[nc - 1].x2) {
                ok[c].info = p.info;
                cu[nc++] = ok[c];
            }
        }
        if (nc == 0) break;
        BmfIntv* t = pv; pv = cu; cu = t; np = nc;
    }
    for (int a = 0, b = nm - 1; a < b; ++a, --b) {
        BmfIntv t = mem[a]; mem[a] = mem[b]; mem[b] = t;
    }
    *n_mem = nm;
    return ret;
}

__device__ int seed_strategy1(const DIdx& I, const uint8_t* q, int len, int x, int min_len, int max_intv, BmfIntv* mem) {
    mem->x0 = mem->x1 = mem->x2 = mem->info = 0;
    if (q[x] > 3) return x + 1;
    BmfIntv ik, ok[4];
    set_intv(I, q[x], ik);
    for (int i = x + 1; i < len; ++i) {
        if (q[i] < 4) {
            int c = 3 - q[i];
            extend(I, ik, ok, 0);
            if (ok[c].x2 < (uint64_t)(int64_t)max_intv && i - x >= min_len) {
                *mem = ok[c];
                mem->info = ((uint64_t)x << 32) | (uint64_t)(i + 1);
                return i + 1;
            }
            ik = ok[c];
        } else {
            return i + 1;
        }
    }
    return len;
}

// mem_collect_intv without the final sort; returns -1 on overflow.
__device__ int collect_intv(const DIdx& I, const BmfOpt& o, const uint8_t* seq, int len, BmfIntv* mem, BmfIntv* mem1,
                            BmfIntv* prev, BmfIntv* curr) {
    int n = 0, n1;
    int x = 0;
    while (x < len) {
        if (seq[x] < 4) {
            x = smem1a(I, seq, len, x, 1, 0, mem1, &n1, prev, curr);
            for (int k = 0; k < n1; ++k) {
                const BmfIntv& p = mem1[k];
                int slen = (int)((int64_t)(uint32_t)p.info - (int64_t)(p.info >> 32));
                if (slen >= o.min_seed_len) {
                    if (n >= MEMCAP) return -1;
                    mem[n++] = p;
                }
            }
        } else {
            ++x;
        }
    }
    int old_n = n;
    for (int k = 0; k < old_n; ++k) {
        BmfIntv p = mem[k];
        int start = (int)(p.info >> 32), end = (int)(uint32_t)p.info;
        if (end - start < o.split_len || p.x2 > (uint64_t)(int64_t)o.split_width) continue;
        smem1a(I, seq, len, (start + end) >> 1, p.x2 + 1, 0, mem1, &n1, prev, curr);
        for (int j = 0; j < n1; ++j) {
            const BmfIntv& m = mem1[j];
            if ((int64_t)(uint32_t)m.info - (int64_t)(m.info >> 32) >= o.min_seed_len) {
                if (n >= MEMCAP) return -1;
                mem[n++] = m;
            }
        }
    }
    if (o.max_mem_intv > 0) {
        x = 0;
        while (x < len) {
            if (seq[x] < 4) {
                BmfIntv m;
                x = seed_strategy1(I, seq, len, x, o.min_seed_len, (int)o.max_mem_intv, &m);
                if (m.x2 > 0) {
                    if (n >= MEMCAP) return -1;
                    mem[n++] = m;
                }
            } else {
                ++x;
            }
        }
    }
    return n;
}

__global__ void k_seed(DIdx I, BmfOpt o, const uint8_t* __restrict__ seqs, const uint64_t* __restrict__ offs, uint32_t n_reads,
                       BmfIntv* scratch, unsigned int* next, BmfIntv* out, unsigned long long* total, uint64_t cap,
                       uint32_t* cnt, uint64_t* off) {
    uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    BmfIntv* mem = scratch + tid * PER_THREAD;
    BmfIntv* mem1 = mem + MEMCAP;
    BmfIntv* prev = mem1 + LCAP;
    BmfIntv* curr = prev + LCAP;
    for (;;) {
        unsigned int r = atomicAdd(next, 1u);
        if (r >= n_reads) break;
        const uint8_t* s = seqs + offs[r];
        int len = (int)(offs[r + 1] - offs[r]);
        if (len > MAXLEN) {
            cnt[r] = BMF_OVF;
            off[r] = 0;
            continue;
        }
        int n = len < o.min_seed_len ? 0 : collect_intv(I, o, s, len, mem, mem1, prev, curr);
        if (n < 0) {
            cnt[r] = BMF_OVF;
            off[r] = 0;
            continue;
        }
        unsigned long long pos = n ? atomicAdd(total, (unsigned long long)n) : 0;
        if (pos + n > cap) {
            for (uint64_t j = pos; j < cap; ++j) out[j] = BmfIntv{0, 0, 0, 0};
            cnt[r] = BMF_OVF;
            off[r] = 0;
            continue;
        }
        for (int j = 0; j < n; ++j) out[pos + j] = mem[j];
        cnt[r] = (uint32_t)n;
        off[r] = pos;
    }
}

__device__ __forceinline__ uint64_t lookup_step(uint64_t x2, int max_occ) {
    return x2 > (uint64_t)max_occ ? x2 / (uint64_t)max_occ : 1;
}

__global__ void k_count(const BmfIntv* __restrict__ iv, uint64_t n, int max_occ, uint64_t* cnt) {
    uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (i > n) return;
    if (i == n) {
        cnt[i] = 0;
        return;
    }
    uint64_t x2 = iv[i].x2;
    uint64_t step = lookup_step(x2, max_occ);
    uint64_t c = (x2 + step - 1) / step;
    cnt[i] = c < (uint64_t)max_occ ? c : (uint64_t)max_occ;
}

__device__ uint64_t occ1(const DIdx& I, uint64_t k, int c) {
    if (k == I.seq_len) return I.l2[c + 1] - I.l2[c];
    if (k == ~0ULL) return 0;
    k -= (k >= I.primary);
    uint32_t w[16];
    load_block(I, k, w);
    uint64_t n = (uint64_t)w[2 * c] | ((uint64_t)w[2 * c + 1] << 32);
    const uint64_t pats[4] = {0ULL, LO, LO << 1, ~0ULL};
    uint64_t pat = pats[c];
    uint64_t m = (k & 127) + 1;
    int full = (int)(m >> 5);
    for (int q = 0; q < full; ++q) {
        uint64_t y = word64(w, q) ^ pat;
        n += __popcll(~(y | (y >> 1)) & LO);
    }
    uint32_t r = (uint32_t)(m & 31);
    if (r) {
        uint64_t y = word64(w, full) ^ pat;
        uint64_t mask = ~0ULL << (64 - 2 * r);
        n += __popcll(~(y | (y >> 1)) & LO & mask);
    }
    return n;
}

__device__ __forceinline__ uint64_t inv_psi(const DIdx& I, uint64_t k) {
    uint64_t x = k - (uint64_t)(k > I.primary);
    uint32_t wv = __ldg(I.bwt + (((x >> 7) << 4) + 8 + ((x & 0x7f) >> 4)));
    int c = (int)((wv >> (((~x) & 15) << 1)) & 3);
    x = I.l2[c] + occ1(I, k, c);
    return k == I.primary ? 0 : x;
}

__global__ void k_sa(DIdx I, const BmfIntv* __restrict__ iv, const uint64_t* __restrict__ sa_off, uint64_t n_iv, uint64_t n_sa,
                     int max_occ, uint64_t* out) {
    uint64_t g = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (g >= n_sa) return;
    // last interval whose offset is <= g
    uint64_t lo = 0, hi = n_iv;
    while (lo < hi) {
        uint64_t mid = (lo + hi) >> 1;
        if (sa_off[mid] <= g) lo = mid + 1; else hi = mid;
    }
    uint64_t i = lo - 1;
    const BmfIntv p = iv[i];
    uint64_t k = p.x0 + (g - sa_off[i]) * lookup_step(p.x2, max_occ);
    uint64_t mask = I.sa_intv - 1, s = 0;
    while (k & mask) {
        ++s;
        k = inv_psi(I, k);
    }
    out[g] = s + I.sa[k / I.sa_intv];
}

// ----------------------------------------------------------------------------
// host side
// ----------------------------------------------------------------------------

template <class T>
struct DBuf {
    T* p = nullptr;
    size_t n = 0;
    cudaError_t want(size_t m) {
        if (m <= n) return cudaSuccess;
        if (p) cudaFree(p);
        p = nullptr;
        n = 0;
        size_t m2 = m + m / 4 + 64;
        cudaError_t e = cudaMalloc(&p, m2 * sizeof(T));
        if (e == cudaSuccess) n = m2;
        return e;
    }
    void drop() {
        if (p) cudaFree(p);
        p = nullptr;
        n = 0;
    }
};
template <class T>
struct HBuf {
    T* p = nullptr;
    size_t n = 0;
    cudaError_t want(size_t m) {
        if (m <= n) return cudaSuccess;
        if (p) cudaFreeHost(p);
        p = nullptr;
        n = 0;
        size_t m2 = m + m / 4 + 64;
        cudaError_t e = cudaMallocHost(&p, m2 * sizeof(T));
        if (e == cudaSuccess) n = m2;
        return e;
    }
    void drop() {
        if (p) cudaFreeHost(p);
        p = nullptr;
        n = 0;
    }
};

struct Handle {
    int dev = 0;
    DIdx I;
    uint32_t* d_bwt = nullptr;
    uint64_t* d_sa = nullptr;
    uint64_t index_bytes = 0;
    uint32_t threads = 0;
    DBuf<BmfIntv> scratch;
    DBuf<uint8_t> seqs;
    DBuf<uint64_t> offs, off, cntsa, sa;
    DBuf<uint32_t> cnt;
    DBuf<BmfIntv> intv;
    DBuf<uint8_t> cubtmp;
    DBuf<unsigned long long> ctr;  // [0] total intervals, [1] next read
    HBuf<BmfIntv> h_intv;
    HBuf<uint32_t> h_cnt;
    HBuf<uint64_t> h_off, h_saoff, h_sa;
    cudaStream_t st = nullptr;
    std::string err;
};

#define CK(h, x)                                                                                     \
    do {                                                                                             \
        cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                     \
            (h)->err = std::string(#x) + ": " + cudaGetErrorString(e_);                              \
            return -1;                                                                               \
        }                                                                                            \
    } while (0)

BMF_API const char* bmf_cuda_version() {
    static char buf[64];
    snprintf(buf, sizeof buf, "cudart %d.%d", CUDART_VERSION / 1000, (CUDART_VERSION % 1000) / 10);
    return buf;
}

BMF_API int bmf_cuda_device_count() {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) return -(int)e;
    return n;
}

BMF_API int bmf_cuda_device_info(int dev, char* name, size_t name_len, uint64_t* free_b, uint64_t* total_b, int* major, int* minor) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return -1;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return -1;
    snprintf(name, name_len, "%s", p.name);
    *free_b = f;
    *total_b = t;
    *major = p.major;
    *minor = p.minor;
    return 0;
}

BMF_API const char* bmf_cuda_last_error(void* hv) {
    return hv ? static_cast<Handle*>(hv)->err.c_str() : "null handle";
}

static int upload(Handle* h, const BmfIndexDesc* d) {
    CK(h, cudaSetDevice(h->dev));
    CK(h, cudaStreamCreateWithFlags(&h->st, cudaStreamNonBlocking));
    CK(h, cudaMalloc(&h->d_bwt, d->bwt_words * 4 + 64));
    CK(h, cudaMemcpy(h->d_bwt, d->bwt, d->bwt_words * 4, cudaMemcpyHostToDevice));
    CK(h, cudaMalloc(&h->d_sa, d->n_sa * 8));
    uint64_t neg = ~0ULL;
    CK(h, cudaMemcpy(h->d_sa, &neg, 8, cudaMemcpyHostToDevice));
    if (d->n_sa > 1) CK(h, cudaMemcpy(h->d_sa + 1, d->sa, (d->n_sa - 1) * 8, cudaMemcpyHostToDevice));
    h->index_bytes = d->bwt_words * 4 + d->n_sa * 8;
    h->I.bwt = h->d_bwt;
    h->I.sa = h->d_sa;
    for (int i = 0; i < 5; ++i) h->I.l2[i] = d->l2[i];
    h->I.primary = d->primary;
    h->I.seq_len = d->seq_len;
    h->I.sa_intv = d->sa_intv;
    // persistent seeding threads, each with PER_THREAD scratch intervals
    size_t f = 0, t = 0;
    CK(h, cudaMemGetInfo(&f, &t));
    uint64_t per = (uint64_t)PER_THREAD * sizeof(BmfIntv);
    uint64_t budget = f / 4;
    uint64_t th = budget / per;
    if (th > 65536) th = 65536;
    th &= ~127ULL;
    if (th < 1024) {
        h->err = "not enough device memory for seeding scratch";
        return -1;
    }
    h->threads = (uint32_t)th;
    CK(h, h->scratch.want(th * PER_THREAD));
    CK(h, h->ctr.want(2));
    return 0;
}

BMF_API void bmf_cuda_destroy(void* hv) {
    if (!hv) return;
    Handle* h = static_cast<Handle*>(hv);
    cudaSetDevice(h->dev);
    if (h->d_bwt) cudaFree(h->d_bwt);
    if (h->d_sa) cudaFree(h->d_sa);
    h->scratch.drop(); h->seqs.drop(); h->offs.drop(); h->off.drop(); h->cntsa.drop(); h->sa.drop();
    h->cnt.drop(); h->intv.drop(); h->cubtmp.drop(); h->ctr.drop();
    h->h_intv.drop(); h->h_cnt.drop(); h->h_off.drop(); h->h_saoff.drop(); h->h_sa.drop();
    if (h->st) cudaStreamDestroy(h->st);
    delete h;
}

BMF_API void* bmf_cuda_create(int dev, const BmfIndexDesc* d, char* err, size_t err_len) {
    Handle* h = new Handle();
    h->dev = dev;
    if (upload(h, d) != 0) {
        snprintf(err, err_len, "%s", h->err.c_str());
        bmf_cuda_destroy(h);
        return nullptr;
    }
    return h;
}

/// Device memory held by the engine (index + seeding scratch), bytes.
BMF_API uint64_t bmf_cuda_resident_bytes(void* hv) {
    Handle* h = static_cast<Handle*>(hv);
    return h->index_bytes + h->scratch.n * sizeof(BmfIntv);
}

BMF_API int bmf_cuda_seed(void* hv, const BmfOpt* o, const uint8_t* seqs, uint64_t n_bases, const uint64_t* offs, uint32_t n_reads,
                          BmfOut* out) {
    Handle* h = static_cast<Handle*>(hv);
    memset(out, 0, sizeof *out);
    if (n_reads == 0) return 0;
    CK(h, cudaSetDevice(h->dev));
    cudaStream_t st = h->st;
    CK(h, h->seqs.want(n_bases + 16));
    CK(h, h->offs.want(n_reads + 1));
    CK(h, h->cnt.want(n_reads));
    CK(h, h->off.want(n_reads));
    uint64_t cap = (uint64_t)n_reads * 48 + 4096;
    CK(h, h->intv.want(cap));
    cap = h->intv.n;
    CK(h, cudaMemcpyAsync(h->seqs.p, seqs, n_bases, cudaMemcpyHostToDevice, st));
    CK(h, cudaMemcpyAsync(h->offs.p, offs, (n_reads + 1) * 8, cudaMemcpyHostToDevice, st));
    CK(h, cudaMemsetAsync(h->ctr.p, 0, 2 * sizeof(unsigned long long), st));
    uint32_t bs = 128;
    k_seed<<<h->threads / bs, bs, 0, st>>>(h->I, *o, h->seqs.p, h->offs.p, n_reads, h->scratch.p,
                                           reinterpret_cast<unsigned int*>(h->ctr.p + 1), h->intv.p, h->ctr.p, cap, h->cnt.p, h->off.p);
    CK(h, cudaGetLastError());
    unsigned long long tot = 0;
    CK(h, cudaMemcpyAsync(&tot, h->ctr.p, 8, cudaMemcpyDeviceToHost, st));
    CK(h, cudaStreamSynchronize(st));
    uint64_t n_iv = tot < cap ? tot : cap;
    // lookups per interval -> exclusive scan
    CK(h, h->cntsa.want(n_iv + 1));
    k_count<<<(uint32_t)((n_iv + 1 + 255) / 256), 256, 0, st>>>(h->intv.p, n_iv, o->max_occ, h->cntsa.p);
    CK(h, cudaGetLastError());
    size_t tb = 0;
    CK(h, cub::DeviceScan::ExclusiveSum(nullptr, tb, h->cntsa.p, h->cntsa.p, n_iv + 1, st));
    CK(h, h->cubtmp.want(tb));
    CK(h, cub::DeviceScan::ExclusiveSum(h->cubtmp.p, tb, h->cntsa.p, h->cntsa.p, n_iv + 1, st));
    uint64_t n_sa = 0;
    CK(h, cudaMemcpyAsync(&n_sa, h->cntsa.p + n_iv, 8, cudaMemcpyDeviceToHost, st));
    CK(h, cudaStreamSynchronize(st));
    CK(h, h->sa.want(n_sa + 1));
    if (n_sa) {
        k_sa<<<(uint32_t)((n_sa + 255) / 256), 256, 0, st>>>(h->I, h->intv.p, h->cntsa.p, n_iv, n_sa, o->max_occ, h->sa.p);
        CK(h, cudaGetLastError());
    }
    CK(h, h->h_intv.want(n_iv + 1));
    CK(h, h->h_cnt.want(n_reads));
    CK(h, h->h_off.want(n_reads));
    CK(h, h->h_saoff.want(n_iv + 1));
    CK(h, h->h_sa.want(n_sa + 1));
    CK(h, cudaMemcpyAsync(h->h_intv.p, h->intv.p, n_iv * sizeof(BmfIntv), cudaMemcpyDeviceToHost, st));
    CK(h, cudaMemcpyAsync(h->h_cnt.p, h->cnt.p, n_reads * 4, cudaMemcpyDeviceToHost, st));
    CK(h, cudaMemcpyAsync(h->h_off.p, h->off.p, n_reads * 8, cudaMemcpyDeviceToHost, st));
    CK(h, cudaMemcpyAsync(h->h_saoff.p, h->cntsa.p, (n_iv + 1) * 8, cudaMemcpyDeviceToHost, st));
    if (n_sa) CK(h, cudaMemcpyAsync(h->h_sa.p, h->sa.p, n_sa * 8, cudaMemcpyDeviceToHost, st));
    CK(h, cudaStreamSynchronize(st));
    out->intv = h->h_intv.p;
    out->cnt = h->h_cnt.p;
    out->off = h->h_off.p;
    out->sa = h->h_sa.p;
    out->sa_off = h->h_saoff.p;
    out->n_intv = n_iv;
    out->n_sa = n_sa;
    return 0;
}
