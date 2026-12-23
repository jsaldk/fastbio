// Exhaustive ungapped diagonal prefilter on the GPU.
//
// Score of a (query, target) pair = min(max over cells of the per-diagonal Kadane value, cap)
// with S = max(S + s, 0); this equals MMseqs2's saturating u8 kernel (see src/ungapped.rs).
// Cells are computed in packed half2: integers are exact below 2048 and every value stays
// below the cap (<= 255) until the cap is first crossed, after which only "max >= cap" matters.
//
// One warp scores one target against one query tile of 64*K positions. Lane l owns tile
// positions [l*2K, l*2K + 2K); register r holds the pair (l*2K + r, l*2K + K + r), so the
// diagonal predecessor of register r is register r-1 and only register 0 needs data from
// the neighbouring lane. Longer queries run tile by tile (one launch per tile); the last
// tile row of every column is carried to the next tile through a per-target boundary array.
#include <cuda_fp16.h>
#include <stdint.h>

#define ALPH 21
#define PROF_ROWS 22  // 21 residues + the padding residue (code 21) of target tails
#define WARPS 8

struct UngappedArgs {
    const uint32_t *tres;     // target residues, 4 per word, tails padded with code 21
    const uint32_t *toff;     // word offset of sorted target i
    const uint32_t *tlen;     // padded length (multiple of 4) of sorted target i
    const uint32_t *tkey;     // key of sorted target i
    uint32_t nt;
    const int8_t *qprof;      // per query: ALPH * qlen signed scores, row-major [residue][pos]
    const uint64_t *qprof_off;
    const uint32_t *qlen;
    const uint8_t *qcap;
    uint32_t tile_start;      // first query position of this tile
    uint32_t first_tile, last_tile;
    __half *bnd;              // boundary value per padded target residue (multi-tile only)
    uint8_t *scores;          // [query][key]
    uint64_t score_stride;
};

template <int K>
__device__ __forceinline__ void ungapped_body(const UngappedArgs &a) {
    // [row][r/2][lane] -> uint2 (two half2 registers)
    __shared__ uint2 prof[PROF_ROWS * (K / 2) * 32];
    const int q = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const uint32_t qlen = a.qlen[q];
    const int8_t *qp = a.qprof + a.qprof_off[q];

    for (int idx = threadIdx.x; idx < PROF_ROWS * (K / 2) * 32; idx += blockDim.x) {
        const int l = idx & 31;
        const int rp = (idx >> 5) % (K / 2);
        const int row = (idx >> 5) / (K / 2);
        float s[4];
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const uint32_t p0 = a.tile_start + l * 2 * K + rp * 2 + e;
            const uint32_t p1 = p0 + K;
            if (row == ALPH) {
                s[e * 2] = s[e * 2 + 1] = -1024.0f;
            } else {
                s[e * 2] = p0 < qlen ? (float)qp[(size_t)row * qlen + p0] : 0.0f;
                s[e * 2 + 1] = p1 < qlen ? (float)qp[(size_t)row * qlen + p1] : 0.0f;
            }
        }
        __half2 h0 = __floats2half2_rn(s[0], s[1]);
        __half2 h1 = __floats2half2_rn(s[2], s[3]);
        uint2 w;
        w.x = *reinterpret_cast<uint32_t *>(&h0);
        w.y = *reinterpret_cast<uint32_t *>(&h1);
        prof[idx] = w;
    }
    __syncthreads();

    const __half2 zero2 = __float2half2_rn(0.0f);
#if __CUDA_ARCH__ >= 800
    const __half2 one2 = __float2half2_rn(1.0f);
#endif
    const float cap = (float)a.qcap[q];
    const uint32_t gw = blockIdx.x * WARPS + warp;
    const uint32_t nw = gridDim.x * WARPS;
    const bool first = a.first_tile != 0, last = a.last_tile != 0;
    for (uint32_t ti = gw; ti < a.nt; ti += nw) {
        const uint32_t *tw = a.tres + a.toff[ti];
        const uint32_t tl = a.tlen[ti];
        __half *bnd = a.bnd ? a.bnd + (size_t)a.toff[ti] * 4 : nullptr;
        __half2 H[K];
        __half2 M = zero2;
#pragma unroll
        for (int r = 0; r < K; r++) H[r] = zero2;
        __half carry = __float2half_rn(0.0f);  // lane 31: boundary value of the previous column
        for (uint32_t j4 = 0; j4 < tl; j4 += 4) {
            const uint32_t w4 = __ldg(tw + (j4 >> 2));
            __half bin[4];
            if (!first && lane == 31) {
                // read before this tile overwrites the same slots below
#pragma unroll
                for (int c = 0; c < 4; c++) bin[c] = bnd[j4 + c];
            }
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t res = (w4 >> (8 * c)) & 0xff;
                // lane 0 receives lane 31's word whose .y is the carried boundary
                __half2 send = H[K - 1];
                if (lane == 31) send = __halves2half2(__low2half(send), carry);
                const __half2 up = __shfl_sync(0xffffffffu, send, (lane + 31) & 31);
                if (lane == 31) carry = first ? __float2half_rn(0.0f) : bin[c];
                const __half2 pred = __halves2half2(__high2half(up), __low2half(H[K - 1]));
                const uint2 *pr = prof + (size_t)res * (K / 2) * 32 + lane;
#pragma unroll
                for (int rp = K / 2 - 1; rp >= 0; rp--) {
                    const uint2 w = pr[rp * 32];
                    const __half2 s0 = *reinterpret_cast<const __half2 *>(&w.x);
                    const __half2 s1 = *reinterpret_cast<const __half2 *>(&w.y);
                    const int r1 = rp * 2 + 1, r0 = rp * 2;
                    const __half2 src = r0 == 0 ? pred : H[r0 - 1];
#if __CUDA_ARCH__ >= 800
                    H[r1] = __hfma2_relu(H[r0], one2, s1);
                    H[r0] = __hfma2_relu(src, one2, s0);
#else
                    H[r1] = __hmax2(__hadd2(H[r0], s1), zero2);
                    H[r0] = __hmax2(__hadd2(src, s0), zero2);
#endif
                    M = __hmax2(M, H[r1]);
                    M = __hmax2(M, H[r0]);
                }
                if (!last && lane == 31) bnd[j4 + c] = __high2half(H[K - 1]);
            }
        }
        float m = fmaxf(__low2float(M), __high2float(M));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) {
            const uint32_t s = (uint32_t)fminf(m, cap);
            uint8_t *dst = a.scores + (size_t)q * a.score_stride + a.tkey[ti];
            *dst = first ? (uint8_t)s : (uint8_t)max((uint32_t)*dst, s);
        }
    }
}

#define INST(K) \
    extern "C" __global__ void __launch_bounds__(WARPS * 32) mmsf_ungapped_k##K(UngappedArgs a) { ungapped_body<K>(a); }
INST(2)
INST(4)
INST(6)
INST(8)
INST(12)
INST(16)

// ---------------------------------------------------------------------------------------
// Per-query hit selection: upstream filter + top `max_seqs` by (score desc, key asc).
// One block of 1024 threads per query; output is unordered (the host sorts <= max_seqs hits).

struct SelectArgs {
    const uint8_t *scores;
    uint64_t score_stride;
    uint32_t nkeys;
    const uint32_t *tlen_by_key;  // real target lengths
    const uint32_t *qlen;
    const uint32_t *qkey;
    uint32_t same_db;
    int32_t min_score;
    float cov_thr;
    int32_t cov_mode;
    uint32_t max_seqs;
    uint32_t *out_key;            // [query][max_seqs]
    uint8_t *out_score;
    uint32_t *out_count;
};

__device__ __forceinline__ bool can_be_covered(float c, int mode, float ql, float tl) {
    switch (mode) {
    case 0: return ql / tl >= c && tl / ql >= c;
    case 1: return tl / ql >= c;
    case 2: return ql / tl >= c;
    case 3: return tl / ql >= c && tl / ql <= 1.0f;
    case 4: return ql / tl >= c && ql / tl <= 1.0f;
    case 5: return fminf(tl, ql) / fmaxf(tl, ql) >= c;
    default: return true;
    }
}

extern "C" __global__ void __launch_bounds__(1024) mmsf_select_topk(SelectArgs a) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_cnt[32];
    __shared__ uint32_t s_theta, s_need, s_ties, s_out;
    const int q = blockIdx.x;
    const int tid = threadIdx.x;
    const uint8_t *sc = a.scores + (size_t)q * a.score_stride;
    const float ql = (float)a.qlen[q];
    const uint32_t qk = a.qkey[q];
    for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    for (uint32_t k = tid; k < a.nkeys; k += blockDim.x) {
        const int s = sc[k];
        const bool ident = a.same_db && k == qk;
        if ((ident || s > a.min_score) && can_be_covered(a.cov_thr, a.cov_mode, ql, (float)a.tlen_by_key[k]))
            atomicAdd(&hist[s], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0, theta = 0, need = hist[0];
        for (int s = 255; s >= 0; s--) {
            if (cum + hist[s] >= a.max_seqs) {
                theta = s;
                need = a.max_seqs - cum;
                break;
            }
            cum += hist[s];
        }
        s_theta = theta;
        s_need = need;
        s_ties = 0;
        s_out = 0;
    }
    __syncthreads();
    const uint32_t theta = s_theta, need = s_need;
    const int lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    for (uint32_t base = 0; base < a.nkeys; base += blockDim.x) {
        const uint32_t k = base + tid;
        bool acc = false;
        int s = 0;
        if (k < a.nkeys) {
            s = sc[k];
            const bool ident = a.same_db && k == qk;
            acc = (ident || s > a.min_score) && can_be_covered(a.cov_thr, a.cov_mode, ql, (float)a.tlen_by_key[k]);
        }
        const bool tie = acc && (uint32_t)s == theta;
        const uint32_t bal = __ballot_sync(0xffffffffu, tie);
        if (lane == 0) warp_cnt[warp] = __popc(bal);
        __syncthreads();
        uint32_t before = s_ties;
        for (int w = 0; w < warp; w++) before += warp_cnt[w];
        before += __popc(bal & ((1u << lane) - 1u));
        const bool take = acc && ((uint32_t)s > theta || (tie && before < need));
        if (take) {
            const uint32_t pos = atomicAdd(&s_out, 1u);
            a.out_key[(size_t)q * a.max_seqs + pos] = k;
            a.out_score[(size_t)q * a.max_seqs + pos] = (uint8_t)s;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t t = 0;
            for (int w = 0; w < nwarps; w++) t += warp_cnt[w];
            s_ties += t;
        }
        __syncthreads();
    }
    if (tid == 0) a.out_count[q] = s_out;
}
