// CUDA 13/12 kernels for foldseek-fast:
// 1. Warp-cooperative half2 exhaustive ungapped 3Di diagonal prefilter (fsf_ungapped_k* + fsf_select_topk).
// 2. Warp-cooperative exact int32 Gotoh Smith-Waterman for 3Di-only and dual-alphabet 3Di+AA (fsf_sw_batch).
#include <cuda_fp16.h>
#include <stdint.h>

#define ALPH 21
#define PROF_ROWS 22
#define WARPS 8

// ==================== 1. GPU Ungapped 3Di Prefilter ====================

struct UngappedArgs {
    const uint32_t *tres;
    const uint32_t *toff;
    const uint32_t *tlen;
    const uint32_t *tkey;
    uint32_t nt;
    const int8_t *qprof;
    const uint64_t *qprof_off;
    const uint32_t *qlen;
    const uint8_t *qcap;
    uint32_t tile_start;
    uint32_t first_tile, last_tile;
    __half *bnd;
    uint8_t *scores;
    uint64_t score_stride;
};

template <int K>
__device__ __forceinline__ void ungapped_body(const UngappedArgs &a) {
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
        __half carry = __float2half_rn(0.0f);

        for (uint32_t j4 = 0; j4 < tl; j4 += 4) {
            const uint32_t w4 = __ldg(tw + (j4 >> 2));
            __half bin[4];
            if (!first && lane == 31) {
#pragma unroll
                for (int c = 0; c < 4; c++) bin[c] = bnd[j4 + c];
            }
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t res = (w4 >> (8 * c)) & 0xff;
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
    extern "C" __global__ void __launch_bounds__(WARPS * 32) fsf_ungapped_k##K(UngappedArgs a) { ungapped_body<K>(a); }
INST(2)
INST(4)
INST(6)
INST(8)
INST(12)
INST(16)

struct SelectArgs {
    const uint8_t *scores;
    uint64_t score_stride;
    uint32_t nkeys;
    const uint32_t *tlen_by_key;
    const uint32_t *qlen;
    const uint32_t *qkey;
    uint32_t same_db;
    int32_t min_score;
    float cov_thr;
    int32_t cov_mode;
    uint32_t max_seqs;
    uint32_t *out_key;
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

extern "C" __global__ void __launch_bounds__(1024) fsf_select_topk(SelectArgs a) {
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

// ==================== 2. GPU Dual-Alphabet 3Di+AA Gotoh Smith-Waterman ====================

struct SwBatchArgs {
    const uint8_t *q_ss;
    const uint8_t *q_aa;
    const int16_t *q_cb;        // combined per-position comp bias (length = total query residues)
    const uint64_t *q_off;
    const uint32_t *q_len;
    const uint8_t *t_ss;
    const uint8_t *t_aa;
    const uint64_t *t_off;
    const uint32_t *t_len;
    const int16_t *mat_ss;      // 21 * 21 scaled 3Di matrix
    const int16_t *mat_aa;      // 21 * 21 scaled AA matrix (ignored if dual == 0)
    const uint32_t *pair_q;
    const uint32_t *pair_t;
    uint32_t n_pairs;
    int32_t gap_open;
    int32_t gap_extend;
    int32_t dual;               // 1 = 3Di + AA, 0 = 3Di only
    int32_t *bnd_h;             // per-warp boundary buffer [total_warps * bnd_stride]
    int32_t *bnd_f;
    uint32_t bnd_stride;        // >= max target len
    int32_t *out_score;
    int32_t *out_qend;
    int32_t *out_tend;
};

#define SW_WARPS 8

extern "C" __global__ void __launch_bounds__(SW_WARPS * 32) fsf_sw_batch(SwBatchArgs a) {
    __shared__ int16_t s_ss[ALPH * ALPH];
    __shared__ int16_t s_aa[ALPH * ALPH];
    for (int i = threadIdx.x; i < ALPH * ALPH; i += blockDim.x) {
        s_ss[i] = a.mat_ss[i];
        s_aa[i] = a.dual ? a.mat_aa[i] : 0;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const uint32_t gw = blockIdx.x * SW_WARPS + warp;
    const uint32_t nw = gridDim.x * SW_WARPS;
    const int32_t go = a.gap_open;
    const int32_t ge = a.gap_extend;
    int32_t *wh = a.bnd_h + (size_t)gw * a.bnd_stride;
    int32_t *wf = a.bnd_f + (size_t)gw * a.bnd_stride;

    for (uint32_t p = gw; p < a.n_pairs; p += nw) {
        const uint32_t qi = a.pair_q[p];
        const uint32_t ti = a.pair_t[p];
        const int32_t qlen = (int32_t)a.q_len[qi];
        const int32_t tlen = (int32_t)a.t_len[ti];
        const uint8_t *qss = a.q_ss + a.q_off[qi];
        const uint8_t *qaa = a.q_aa + a.q_off[qi];
        const int16_t *qcb = a.q_cb + a.q_off[qi];
        const uint8_t *tss = a.t_ss + a.t_off[ti];
        const uint8_t *taa = a.t_aa + a.t_off[ti];

        int32_t best_s = 0;
        int32_t best_q = qlen - 1;
        int32_t best_t = -1;

        for (int32_t q0 = 0; q0 < qlen; q0 += 32) {
            const int32_t qpos = q0 + lane;
            const bool active_q = qpos < qlen;
            const int32_t qs = active_q ? (int32_t)qss[qpos] : 20;
            const int32_t qa = active_q ? (int32_t)qaa[qpos] : 20;
            const int32_t cb = active_q ? (int32_t)qcb[qpos] : 0;
            const int16_t *row_ss = s_ss + qs * ALPH;
            const int16_t *row_aa = s_aa + qa * ALPH;

            int32_t h_cur = 0;
            int32_t e_cur = 0;
            int32_t f_cur = 0;
            int32_t h_diag = 0;

            const int32_t steps = tlen + 31;
            const bool has_next_strip = (q0 + 32) < qlen;

            for (int32_t s = 0; s < steps; s++) {
                const int32_t j = s - lane;
                int32_t h_up = __shfl_up_sync(0xffffffffu, h_cur, 1);
                int32_t f_up = __shfl_up_sync(0xffffffffu, f_cur, 1);
                if (lane == 0) {
                    if (q0 == 0 || j < 0 || j >= tlen) {
                        h_up = 0;
                        f_up = 0;
                    } else {
                        h_up = wh[j];
                        f_up = wf[j];
                    }
                }
                __syncwarp();

                if (active_q && j >= 0 && j < tlen) {
                    const int32_t ts = (int32_t)tss[j];
                    int32_t sub = (int32_t)row_ss[ts] + cb;
                    if (a.dual) sub += (int32_t)row_aa[(int32_t)taa[j]];

                    int32_t e_next = max(h_cur - go, e_cur - ge);
                    if (e_next < 0) e_next = 0;
                    int32_t f_next = max(h_up - go, f_up - ge);
                    if (f_next < 0) f_next = 0;
                    int32_t h_next = h_diag + sub;
                    h_next = max(h_next, max(e_next, f_next));
                    if (h_next < 0) h_next = 0;

                    h_diag = h_up;
                    h_cur = h_next;
                    e_cur = e_next;
                    f_cur = f_next;

                    if (h_cur > best_s || (h_cur == best_s && best_s > 0 && (j < best_t || (j == best_t && qpos < best_q)))) {
                        best_s = h_cur;
                        best_q = qpos;
                        best_t = j;
                    }
                } else {
                    h_diag = (j >= 0) ? h_up : 0;
                    h_cur = 0;
                    e_cur = 0;
                    f_cur = 0;
                }

                if (has_next_strip && lane == 31 && j >= 0 && j < tlen) {
                    wh[j] = h_cur;
                    wf[j] = f_cur;
                }
                __syncwarp();
            }
        }

        // Warp reduction for (best_s desc, best_t asc, best_q asc)
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            int32_t os = __shfl_down_sync(0xffffffffu, best_s, off);
            int32_t ot = __shfl_down_sync(0xffffffffu, best_t, off);
            int32_t oq = __shfl_down_sync(0xffffffffu, best_q, off);
            if (os > best_s || (os == best_s && os > 0 && (ot < best_t || (ot == best_t && oq < best_q)))) {
                best_s = os;
                best_t = ot;
                best_q = oq;
            }
        }
        if (lane == 0) {
            a.out_score[p] = best_s;
            a.out_qend[p] = best_q;
            a.out_tend[p] = best_t;
        }
    }
}
