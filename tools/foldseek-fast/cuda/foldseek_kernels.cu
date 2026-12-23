// CUDA 13/12 kernels for foldseek-fast v0.2.0:
// 1. Warp-cooperative half2 exhaustive ungapped 3Di diagonal prefilter (fsf_ungapped_k* + fsf_select_topk).
// 2. 4-rows/lane (128-row strip) exact int32 dual-alphabet 3Di+AA Forward Gotoh SW (fsf_sw_fwd_128).
// 3. 4-rows/lane (128-row strip) exact int32 dual-alphabet 3Di+AA Reverse Gotoh SW (fsf_sw_rev_128).
// 4. 1-warp/pair anti-diagonal banded affine-gap Gotoh traceback (fsf_banded_traceback).
// 5. Exact IEEE-754 GPU C-alpha LDDT (fsf_lddt_batch) and Kabsch TM-score (fsf_tm_batch).
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define ALPH 21
#define PROF_ROWS 22
#define WARPS 8
#define SW_WARPS 8
#define TB_WARPS 4
#define TB_MAX_BW 254
#define TB_NEG_INF (-500000000)
#define LDDT_WARPS 4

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
    if (c <= 0.0f) return true;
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

// ==================== 2. GPU 4-Rows/Lane Forward Gotoh SW (128 rows/strip) ====================

struct SwFwdArgs {
    const uint8_t *q_ss;
    const uint8_t *q_aa;
    const int16_t *q_cb;
    const uint64_t *q_off;
    const uint32_t *q_len;
    const uint8_t *t_ss;
    const uint8_t *t_aa;
    const uint64_t *t_off;
    const uint32_t *t_len;
    const int16_t *mat_ss;
    const int16_t *mat_aa;
    const uint32_t *pair_q;
    const uint32_t *pair_t;
    const uint32_t *pair_out;
    uint32_t n_pairs;
    int32_t gap_open;
    int32_t gap_extend;
    int32_t dual;
    int2 *bnd_hf;               // per-warp coalesced (h3, f_last) boundary [total_warps * bnd_stride]
    uint32_t bnd_stride;
    int32_t *out_score;
    int32_t *out_qend;
    int32_t *out_tend;
};

#define UPD_BEST_SW(HVAL, QROW)                                                                            \
    do {                                                                                                   \
        if ((HVAL) > best_s ||                                                                             \
            ((HVAL) == best_s && (HVAL) > 0 && (j < best_t || (j == best_t && (QROW) < best_q)))) {        \
            best_s = (HVAL);                                                                               \
            best_t = j;                                                                                    \
            best_q = (QROW);                                                                               \
        }                                                                                                  \
    } while (0)

extern "C" __global__ void __launch_bounds__(SW_WARPS * 32) fsf_sw_fwd_128(SwFwdArgs a) {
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
    const bool dual = (a.dual != 0);
    int2 *wbnd = a.bnd_hf + (size_t)gw * a.bnd_stride;

    for (uint32_t p = gw; p < a.n_pairs; p += nw) {
        const uint32_t qi = a.pair_q[p];
        const uint32_t ti = a.pair_t[p];
        const uint32_t dst = a.pair_out[p];
        const int32_t qlen = (int32_t)a.q_len[qi];
        const int32_t tlen = (int32_t)a.t_len[ti];
        if (qlen <= 0 || tlen <= 0) {
            if (lane == 0) {
                a.out_score[dst] = 0;
                a.out_qend[dst] = qlen > 0 ? qlen - 1 : 0;
                a.out_tend[dst] = -1;
            }
            continue;
        }
        const uint64_t qoff = a.q_off[qi];
        const uint64_t toff = a.t_off[ti];
        const uint8_t *qss = a.q_ss + qoff;
        const uint8_t *qaa = a.q_aa + qoff;
        const int16_t *qcb = a.q_cb + qoff;
        const uint8_t *tss = a.t_ss + toff;
        const uint8_t *taa = a.t_aa + toff;

        int32_t best_s = 0;
        int32_t best_q = qlen - 1;
        int32_t best_t = -1;
        const int32_t steps = tlen + 31;

        for (int32_t q0 = 0; q0 < qlen; q0 += 128) {
            const int32_t bq = q0 + (lane << 2);
            const bool act0 = (bq + 0) < qlen;
            const bool act1 = (bq + 1) < qlen;
            const bool act2 = (bq + 2) < qlen;
            const bool act3 = (bq + 3) < qlen;

            const int16_t *rss0 = s_ss + (act0 ? (int32_t)qss[bq + 0] : 20) * ALPH;
            const int16_t *rss1 = s_ss + (act1 ? (int32_t)qss[bq + 1] : 20) * ALPH;
            const int16_t *rss2 = s_ss + (act2 ? (int32_t)qss[bq + 2] : 20) * ALPH;
            const int16_t *rss3 = s_ss + (act3 ? (int32_t)qss[bq + 3] : 20) * ALPH;

            const int16_t *raa0 = s_aa + (act0 ? (int32_t)qaa[bq + 0] : 20) * ALPH;
            const int16_t *raa1 = s_aa + (act1 ? (int32_t)qaa[bq + 1] : 20) * ALPH;
            const int16_t *raa2 = s_aa + (act2 ? (int32_t)qaa[bq + 2] : 20) * ALPH;
            const int16_t *raa3 = s_aa + (act3 ? (int32_t)qaa[bq + 3] : 20) * ALPH;

            const int32_t cb0 = act0 ? (int32_t)qcb[bq + 0] : 0;
            const int32_t cb1 = act1 ? (int32_t)qcb[bq + 1] : 0;
            const int32_t cb2 = act2 ? (int32_t)qcb[bq + 2] : 0;
            const int32_t cb3 = act3 ? (int32_t)qcb[bq + 3] : 0;

            int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
            int32_t f_last = 0;
            int32_t h_diag0 = 0;
            const bool has_next_strip = (q0 + 128) < qlen;
            const bool is_first_strip = (q0 == 0);

            for (int32_t s = 0; s < steps; s++) {
                const int32_t j = s - lane;
                int32_t h_up = __shfl_up_sync(0xffffffffu, h3, 1);
                int32_t f_up = __shfl_up_sync(0xffffffffu, f_last, 1);
                if (lane == 0) {
                    if (is_first_strip || j < 0 || j >= tlen) {
                        h_up = 0;
                        f_up = 0;
                    } else {
                        int2 b = wbnd[j];
                        h_up = b.x;
                        f_up = b.y;
                    }
                }

                if (act0 && j >= 0 && j < tlen) {
                    const int32_t ts = (int32_t)__ldg(tss + j);
                    const int32_t ta = dual ? (int32_t)__ldg(taa + j) : 0;

                    const int32_t ph0 = h0;
                    e0 = max(0, max(e0 - ge, ph0 - go));
                    int32_t sub0 = (int32_t)rss0[ts] + cb0 + (dual ? (int32_t)raa0[ta] : 0);
                    h0 = max(0, max(h_diag0 + sub0, max(e0, f_up)));
                    int32_t f_cur = max(0, max(f_up - ge, h0 - go));
                    h_diag0 = h_up;
                    if (is_first_strip) {
                        if (h0 > best_s) { best_s = h0; best_t = j; best_q = bq + 0; }
                    } else {
                        UPD_BEST_SW(h0, bq + 0);
                    }

                    if (act1) {
                        const int32_t ph1 = h1;
                        e1 = max(0, max(e1 - ge, ph1 - go));
                        int32_t sub1 = (int32_t)rss1[ts] + cb1 + (dual ? (int32_t)raa1[ta] : 0);
                        h1 = max(0, max(ph0 + sub1, max(e1, f_cur)));
                        f_cur = max(0, max(f_cur - ge, h1 - go));
                        if (is_first_strip) {
                            if (h1 > best_s) { best_s = h1; best_t = j; best_q = bq + 1; }
                        } else {
                            UPD_BEST_SW(h1, bq + 1);
                        }

                        if (act2) {
                            const int32_t ph2 = h2;
                            e2 = max(0, max(e2 - ge, ph2 - go));
                            int32_t sub2 = (int32_t)rss2[ts] + cb2 + (dual ? (int32_t)raa2[ta] : 0);
                            h2 = max(0, max(ph1 + sub2, max(e2, f_cur)));
                            f_cur = max(0, max(f_cur - ge, h2 - go));
                            if (is_first_strip) {
                                if (h2 > best_s) { best_s = h2; best_t = j; best_q = bq + 2; }
                            } else {
                                UPD_BEST_SW(h2, bq + 2);
                            }

                            if (act3) {
                                const int32_t ph3 = h3;
                                e3 = max(0, max(e3 - ge, ph3 - go));
                                int32_t sub3 = (int32_t)rss3[ts] + cb3 + (dual ? (int32_t)raa3[ta] : 0);
                                h3 = max(0, max(ph2 + sub3, max(e3, f_cur)));
                                f_last = max(0, max(f_cur - ge, h3 - go));
                                if (is_first_strip) {
                                    if (h3 > best_s) { best_s = h3; best_t = j; best_q = bq + 3; }
                                } else {
                                    UPD_BEST_SW(h3, bq + 3);
                                }
                            } else {
                                h3 = 0; f_last = 0;
                            }
                        } else {
                            h2 = 0; h3 = 0; f_last = 0;
                        }
                    } else {
                        h1 = 0; h2 = 0; h3 = 0; f_last = 0;
                    }
                } else {
                    h_diag0 = (j >= 0) ? h_up : 0;
                    h0 = 0; h1 = 0; h2 = 0; h3 = 0;
                    e0 = 0; e1 = 0; e2 = 0; e3 = 0;
                    f_last = 0;
                }

                if (has_next_strip && lane == 31 && j >= 0 && j < tlen) {
                    wbnd[j] = make_int2(h3, f_last);
                }
            }
        }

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
            a.out_score[dst] = best_s;
            a.out_qend[dst] = best_q;
            a.out_tend[dst] = best_t;
        }
    }
}

// ==================== 3. GPU 4-Rows/Lane Reverse Gotoh SW (128 rows/strip) ====================

struct SwRevArgs {
    const uint8_t *q_ss;
    const uint8_t *q_aa;
    const int16_t *q_cb;
    const uint64_t *q_off;
    const uint8_t *t_ss;
    const uint8_t *t_aa;
    const uint64_t *t_off;
    const int16_t *mat_ss;
    const int16_t *mat_aa;
    const uint32_t *pair_q;
    const uint32_t *pair_t;
    const uint32_t *pair_qend;
    const uint32_t *pair_tend;
    const int32_t *pair_tscore;
    const uint32_t *pair_out;
    uint32_t n_pairs;
    int32_t gap_open;
    int32_t gap_extend;
    int32_t dual;
    int2 *bnd_hf;
    uint32_t bnd_stride;
    int32_t *out_qstart;
    int32_t *out_tstart;
};

extern "C" __global__ void __launch_bounds__(SW_WARPS * 32) fsf_sw_rev_128(SwRevArgs a) {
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
    const bool dual = (a.dual != 0);
    int2 *wbnd = a.bnd_hf + (size_t)gw * a.bnd_stride;

    for (uint32_t p = gw; p < a.n_pairs; p += nw) {
        const uint32_t qi = a.pair_q[p];
        const uint32_t ti = a.pair_t[p];
        const uint32_t dst = a.pair_out[p];
        const int32_t q_end = (int32_t)a.pair_qend[p];
        const int32_t t_end = (int32_t)a.pair_tend[p];
        const int32_t tscore = a.pair_tscore[p];
        const int32_t qlen = q_end + 1;
        const int32_t tlen = t_end + 1;

        const uint64_t qoff = a.q_off[qi];
        const uint64_t toff = a.t_off[ti];
        const uint8_t *qss = a.q_ss + qoff;
        const uint8_t *qaa = a.q_aa + qoff;
        const int16_t *qcb = a.q_cb + qoff;
        const uint8_t *tss = a.t_ss + toff;
        const uint8_t *taa = a.t_aa + toff;

        int32_t best_s = 0;
        int32_t best_q = qlen - 1;
        int32_t best_t = -1; // reversed target index k in [0..tlen-1]
        int32_t tlen_eff = tlen;

        for (int32_t q0 = 0; q0 < qlen; q0 += 128) {
            const int32_t bq = q0 + (lane << 2);
            const bool act0 = (bq + 0) < qlen;
            const bool act1 = (bq + 1) < qlen;
            const bool act2 = (bq + 2) < qlen;
            const bool act3 = (bq + 3) < qlen;

            const int32_t rq0 = q_end - (bq + 0);
            const int32_t rq1 = q_end - (bq + 1);
            const int32_t rq2 = q_end - (bq + 2);
            const int32_t rq3 = q_end - (bq + 3);

            const int16_t *rss0 = s_ss + (act0 ? (int32_t)qss[rq0] : 20) * ALPH;
            const int16_t *rss1 = s_ss + (act1 ? (int32_t)qss[rq1] : 20) * ALPH;
            const int16_t *rss2 = s_ss + (act2 ? (int32_t)qss[rq2] : 20) * ALPH;
            const int16_t *rss3 = s_ss + (act3 ? (int32_t)qss[rq3] : 20) * ALPH;

            const int16_t *raa0 = s_aa + (act0 ? (int32_t)qaa[rq0] : 20) * ALPH;
            const int16_t *raa1 = s_aa + (act1 ? (int32_t)qaa[rq1] : 20) * ALPH;
            const int16_t *raa2 = s_aa + (act2 ? (int32_t)qaa[rq2] : 20) * ALPH;
            const int16_t *raa3 = s_aa + (act3 ? (int32_t)qaa[rq3] : 20) * ALPH;

            const int32_t cb0 = act0 ? (int32_t)qcb[rq0] : 0;
            const int32_t cb1 = act1 ? (int32_t)qcb[rq1] : 0;
            const int32_t cb2 = act2 ? (int32_t)qcb[rq2] : 0;
            const int32_t cb3 = act3 ? (int32_t)qcb[rq3] : 0;

            int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
            int32_t f_last = 0;
            int32_t h_diag0 = 0;
            const bool has_next_strip = (q0 + 128) < qlen;
            int32_t stop_s = tlen_eff + 31;
            bool strip_stopped = false;

            for (int32_t s = 0; s < stop_s; s++) {
                const int32_t j = s - lane;
                int32_t h_up = __shfl_up_sync(0xffffffffu, h3, 1);
                int32_t f_up = __shfl_up_sync(0xffffffffu, f_last, 1);
                if (lane == 0) {
                    if (q0 == 0 || j < 0 || j >= tlen_eff) {
                        h_up = 0;
                        f_up = 0;
                    } else {
                        int2 b = wbnd[j];
                        h_up = b.x;
                        f_up = b.y;
                    }
                }

                bool lane_hit = false;
                if (act0 && j >= 0 && j < tlen_eff) {
                    const int32_t rt = t_end - j;
                    const int32_t ts = (int32_t)__ldg(tss + rt);
                    const int32_t ta = dual ? (int32_t)__ldg(taa + rt) : 0;

                    const int32_t ph0 = h0;
                    e0 = max(0, max(e0 - ge, ph0 - go));
                    int32_t sub0 = (int32_t)rss0[ts] + cb0 + (dual ? (int32_t)raa0[ta] : 0);
                    h0 = max(0, max(h_diag0 + sub0, max(e0, f_up)));
                    int32_t f_cur = max(0, max(f_up - ge, h0 - go));
                    h_diag0 = h_up;
                    UPD_BEST_SW(h0, bq + 0);
                    if (h0 >= tscore) lane_hit = true;

                    if (act1) {
                        const int32_t ph1 = h1;
                        e1 = max(0, max(e1 - ge, ph1 - go));
                        int32_t sub1 = (int32_t)rss1[ts] + cb1 + (dual ? (int32_t)raa1[ta] : 0);
                        h1 = max(0, max(ph0 + sub1, max(e1, f_cur)));
                        f_cur = max(0, max(f_cur - ge, h1 - go));
                        UPD_BEST_SW(h1, bq + 1);
                        if (h1 >= tscore) lane_hit = true;

                        if (act2) {
                            const int32_t ph2 = h2;
                            e2 = max(0, max(e2 - ge, ph2 - go));
                            int32_t sub2 = (int32_t)rss2[ts] + cb2 + (dual ? (int32_t)raa2[ta] : 0);
                            h2 = max(0, max(ph1 + sub2, max(e2, f_cur)));
                            f_cur = max(0, max(f_cur - ge, h2 - go));
                            UPD_BEST_SW(h2, bq + 2);
                            if (h2 >= tscore) lane_hit = true;

                            if (act3) {
                                const int32_t ph3 = h3;
                                e3 = max(0, max(e3 - ge, ph3 - go));
                                int32_t sub3 = (int32_t)rss3[ts] + cb3 + (dual ? (int32_t)raa3[ta] : 0);
                                h3 = max(0, max(ph2 + sub3, max(e3, f_cur)));
                                f_last = max(0, max(f_cur - ge, h3 - go));
                                UPD_BEST_SW(h3, bq + 3);
                                if (h3 >= tscore) lane_hit = true;
                            } else {
                                h3 = 0; f_last = 0;
                            }
                        } else {
                            h2 = 0; h3 = 0; f_last = 0;
                        }
                    } else {
                        h1 = 0; h2 = 0; h3 = 0; f_last = 0;
                    }
                } else {
                    h_diag0 = (j >= 0) ? h_up : 0;
                    h0 = 0; h1 = 0; h2 = 0; h3 = 0;
                    e0 = 0; e1 = 0; e2 = 0; e3 = 0;
                    f_last = 0;
                }

                if (has_next_strip && lane == 31 && j >= 0 && j < tlen_eff) {
                    wbnd[j] = make_int2(h3, f_last);
                }

                // Exact per-strip early termination: only triggers when THIS strip hits tscore
                if (!strip_stopped && __any_sync(0xffffffffu, lane_hit)) {
                    strip_stopped = true;
                    stop_s = min(stop_s, s + 32);
                }
            }

            // Narrow tlen_eff for subsequent strips if target_score was already reached
            if (has_next_strip && __any_sync(0xffffffffu, best_s >= tscore)) {
                int32_t min_k = (best_s >= tscore && best_t >= 0) ? best_t : tlen_eff;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    min_k = min(min_k, __shfl_xor_sync(0xffffffffu, min_k, off));
                }
                if (min_k + 1 < tlen_eff) {
                    tlen_eff = min_k + 1;
                }
            }
        }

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
            int32_t t_start = (best_t >= 0) ? (t_end - best_t) : 0;
            if (t_start < 0) t_start = 0;
            int32_t q_start = q_end - max(0, best_q);
            if (q_start < 0) q_start = 0;
            a.out_qstart[dst] = q_start;
            a.out_tstart[dst] = t_start;
        }
    }
}

// ==================== 4. GPU 1-Warp/Pair Anti-Diagonal Banded Gotoh Traceback ====================

struct TracebackArgs {
    const uint8_t *q_ss;
    const uint8_t *q_aa;
    const int16_t *q_cb;
    const uint64_t *q_off;
    const uint8_t *t_ss;
    const uint8_t *t_aa;
    const uint64_t *t_off;
    const int16_t *mat_ss;
    const int16_t *mat_aa;
    const uint32_t *pair_q;
    const uint32_t *pair_t;
    const uint32_t *pair_qs;
    const uint32_t *pair_qe;
    const uint32_t *pair_ts;
    const uint32_t *pair_te;
    const int32_t *pair_tscore;
    const uint32_t *pair_out;
    const uint64_t *pair_aln_off;   // offset into out_pq/out_pt (or nullptr if !need_pairs)
    const uint64_t *pair_ops_off;   // offset into out_ops (or nullptr if !need_cigar)
    uint32_t n_pairs;
    int32_t gap_open;
    int32_t gap_extend;
    int32_t dual;
    uint8_t *dir_buf;               // [total_warps * dir_slot_bytes]
    uint32_t dir_slot_bytes;
    uint8_t *ops_scratch;           // [total_warps * max_ops]
    uint32_t max_ops;
    uint8_t *out_status;            // 0=ok, 1=cpu_fallback
    uint32_t *out_alnlen;
    uint32_t *out_nident;
    uint32_t *out_mismatch;
    uint32_t *out_gapopen;
    uint32_t *out_npairs;
    uint32_t *out_pq;
    uint32_t *out_pt;
    uint8_t *out_ops;
};

extern "C" __global__ void __launch_bounds__(TB_WARPS * 32) fsf_banded_traceback(TracebackArgs a) {
    __shared__ int16_t s_ss[ALPH * ALPH];
    __shared__ int16_t s_aa[ALPH * ALPH];
    __shared__ int32_t sH_all[TB_WARPS][512];
    __shared__ int32_t sE_all[TB_WARPS][512];
    __shared__ int32_t sF_all[TB_WARPS][512];

    for (int i = threadIdx.x; i < ALPH * ALPH; i += blockDim.x) {
        s_ss[i] = a.mat_ss[i];
        s_aa[i] = a.dual ? a.mat_aa[i] : 0;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const uint32_t gw = blockIdx.x * TB_WARPS + warp;
    const uint32_t nw = gridDim.x * TB_WARPS;
    const int32_t go = a.gap_open;
    const int32_t ge = a.gap_extend;
    const bool dual = (a.dual != 0);

    int32_t *sH = sH_all[warp];
    int32_t *sE = sE_all[warp];
    int32_t *sF = sF_all[warp];
    uint8_t *wdir = a.dir_buf + (size_t)gw * a.dir_slot_bytes;
    uint8_t *wops = a.ops_scratch + (size_t)gw * a.max_ops;

    for (uint32_t p = gw; p < a.n_pairs; p += nw) {
        const uint32_t qi = a.pair_q[p];
        const uint32_t ti = a.pair_t[p];
        const uint32_t dst = a.pair_out[p];
        const int32_t qs = (int32_t)a.pair_qs[p];
        const int32_t qe = (int32_t)a.pair_qe[p];
        const int32_t ts = (int32_t)a.pair_ts[p];
        const int32_t te = (int32_t)a.pair_te[p];
        const int32_t tscore = a.pair_tscore[p];
        const int32_t ql = qe - qs + 1;
        const int32_t tl = te - ts + 1;

        if (ql <= 0 || tl <= 0 || (uint32_t)(ql + tl) > a.max_ops) {
            if (lane == 0) a.out_status[dst] = 1;
            continue;
        }

        const uint64_t qoff = a.q_off[qi] + (uint64_t)qs;
        const uint64_t toff = a.t_off[ti] + (uint64_t)ts;
        const uint8_t *qss = a.q_ss + qoff;
        const uint8_t *qaa = a.q_aa + qoff;
        const int16_t *qcb = a.q_cb + qoff;
        const uint8_t *tss = a.t_ss + toff;
        const uint8_t *taa = a.t_aa + toff;

        int32_t diff_len = ql - tl;
        if (diff_len < 0) diff_len = -diff_len;
        int32_t bw = max(diff_len, 8) + 8;
        const int32_t max_bw = max(ql, tl) + 2;

        bool fallback = false;
        while (true) {
            const int32_t stride = 2 * bw + 1;
            if (bw > TB_MAX_BW || (size_t)ql * (size_t)stride > (size_t)a.dir_slot_bytes) {
                fallback = true;
                break;
            }
            for (int32_t idx = lane; idx < stride + 2; idx += 32) {
                sH[idx] = TB_NEG_INF;
                sE[idx] = TB_NEG_INF;
                sF[idx] = TB_NEG_INF;
            }
            __syncwarp();

            const int32_t max_s = (ql - 1) + (tl - 1);
            for (int32_t s = 0; s <= max_s; s++) {
                const int32_t band_lo = (s > bw) ? ((s - bw + 1) >> 1) : 0;
                const int32_t i_lo = max(band_lo, s - tl + 1);
                const int32_t i_hi = min(ql - 1, min(s, (s + bw) >> 1));

                for (int32_t i = i_lo + lane; i <= i_hi; i += 32) {
                    const int32_t j = s - i;
                    const int32_t u = j - i + bw;
                    const int32_t idx = u + 1;

                    const int32_t qsc = (int32_t)__ldg(qss + i);
                    const int32_t tsc = (int32_t)__ldg(tss + j);
                    int32_t sub = (int32_t)s_ss[qsc * ALPH + tsc] + (int32_t)__ldg(qcb + i);
                    if (dual) {
                        const int32_t qac = (int32_t)__ldg(qaa + i);
                        const int32_t tac = (int32_t)__ldg(taa + j);
                        sub += (int32_t)s_aa[qac * ALPH + tac];
                    }

                    int32_t diag;
                    if (i == 0 && j == 0) {
                        diag = sub;
                    } else if (i == 0 || j == 0) {
                        diag = TB_NEG_INF;
                    } else {
                        diag = sH[idx] + sub;
                    }

                    int32_t e_val = TB_NEG_INF;
                    uint8_t e_ext = 0;
                    if (i > 0) {
                        const int32_t h_up = sH[idx + 1];
                        const int32_t e_up = sE[idx + 1];
                        const int32_t open = h_up - go;
                        const int32_t ext = e_up - ge;
                        if (ext >= open) {
                            e_val = ext;
                            e_ext = 1;
                        } else {
                            e_val = open;
                            e_ext = 0;
                        }
                    }

                    int32_t f_val = TB_NEG_INF;
                    uint8_t f_ext = 0;
                    if (j > 0 && u > 0) {
                        const int32_t h_left = sH[idx - 1];
                        const int32_t f_left = sF[idx - 1];
                        const int32_t open = h_left - go;
                        const int32_t ext = f_left - ge;
                        if (ext >= open) {
                            f_val = ext;
                            f_ext = 1;
                        } else {
                            f_val = open;
                            f_ext = 0;
                        }
                    }

                    int32_t h_val;
                    uint8_t h_src;
                    if (diag >= e_val && diag >= f_val) {
                        h_val = diag;
                        h_src = 0;
                    } else if (e_val >= f_val) {
                        h_val = e_val;
                        h_src = 1;
                    } else {
                        h_val = f_val;
                        h_src = 2;
                    }

                    sH[idx] = h_val;
                    sE[idx] = e_val;
                    sF[idx] = f_val;
                    wdir[(size_t)i * (size_t)stride + (size_t)u] = h_src | (e_ext << 2) | (f_ext << 3);
                }
                __syncwarp();
            }

            const int32_t u_end = (tl - 1) - (ql - 1) + bw;
            const int32_t end_score = (u_end >= 0 && u_end < stride) ? sH[u_end + 1] : TB_NEG_INF;
            if (end_score >= tscore || bw >= max_bw) {
                if (lane == 0) {
                    uint32_t nops = 0;
                    int32_t bi = ql - 1;
                    int32_t bj = tl - 1;
                    uint8_t state = 0;
                    while (bi > 0 || bj > 0) {
                        const int32_t bu = bj - bi + bw;
                        const uint8_t code = (bu >= 0 && bu < stride) ? wdir[(size_t)bi * (size_t)stride + (size_t)bu] : 0;
                        const uint8_t act = (state == 0) ? (code & 3) : state;
                        if (act == 0) {
                            wops[nops++] = (uint8_t)'M';
                            if (bi == 0 || bj == 0) break;
                            bi--;
                            bj--;
                            state = 0;
                        } else if (act == 1) {
                            wops[nops++] = (uint8_t)'I';
                            state = ((code >> 2) & 1) ? 1 : 0;
                            if (bi == 0) break;
                            bi--;
                        } else {
                            wops[nops++] = (uint8_t)'D';
                            state = ((code >> 3) & 1) ? 2 : 0;
                            if (bj == 0) break;
                            bj--;
                        }
                    }
                    wops[nops++] = (uint8_t)'M';

                    // Walk forward (reverse of wops) to compute exact stats, aligned pairs, and optional raw ops
                    uint32_t alnlen = nops;
                    uint32_t nident = 0;
                    uint32_t mismatch = 0;
                    uint32_t gapopen = 0;
                    uint32_t npairs = 0;
                    int32_t qp = 0;
                    int32_t tp = 0;
                    uint8_t prev_op = 0;
                    uint32_t *dst_pq = a.out_pq ? (a.out_pq + a.pair_aln_off[dst]) : nullptr;
                    uint32_t *dst_pt = a.out_pt ? (a.out_pt + a.pair_aln_off[dst]) : nullptr;
                    uint8_t *dst_ops = a.out_ops ? (a.out_ops + a.pair_ops_off[dst]) : nullptr;

                    for (uint32_t k = 0; k < nops; k++) {
                        const uint8_t op = wops[nops - 1 - k];
                        if (dst_ops) dst_ops[k] = op;
                        if (op == (uint8_t)'M') {
                            if (qp < ql && tp < tl) {
                                const uint8_t qa = qaa[qp];
                                const uint8_t ta = taa[tp];
                                if (qa == ta && qa < 20) nident++;
                                else mismatch++;
                                if (dst_pq) {
                                    dst_pq[npairs] = (uint32_t)(qs + qp);
                                    dst_pt[npairs] = (uint32_t)(ts + tp);
                                }
                                npairs++;
                            }
                            qp++;
                            tp++;
                        } else if (op == (uint8_t)'I') {
                            if (prev_op != (uint8_t)'I') gapopen++;
                            qp++;
                        } else {
                            if (prev_op != (uint8_t)'D') gapopen++;
                            tp++;
                        }
                        prev_op = op;
                    }
                    a.out_status[dst] = 0;
                    a.out_alnlen[dst] = alnlen;
                    a.out_nident[dst] = nident;
                    a.out_mismatch[dst] = mismatch;
                    a.out_gapopen[dst] = gapopen;
                    a.out_npairs[dst] = npairs;
                }
                break;
            }
            bw = min(bw * 2, max_bw);
        }

        if (fallback && lane == 0) {
            a.out_status[dst] = 1;
        }
        __syncwarp();
    }
}

// ==================== 5. Exact IEEE-754 GPU C-alpha LDDT ====================

struct LddtBatchArgs {
    const uint32_t *q_lddt_off;     // flat query neighbor CSR offsets [sum(qlen+1)]
    const uint32_t *q_lddt_nbr_j;   // flat query neighbor indices
    const float *q_lddt_nbr_d;      // flat query neighbor distances
    const uint64_t *q_off_base;     // base offset in q_lddt_off per query
    const uint64_t *q_nbr_base;     // base offset in q_lddt_nbr_* per query
    const uint32_t *q_len;
    const float4 *t_ca;             // compact decoded target CA coordinates
    const uint64_t *t_ca_off;       // offset in t_ca per compact target index
    const uint32_t *t_ca_len;
    const uint32_t *pair_q;
    const uint32_t *pair_tc;        // compact target index
    const uint64_t *pair_aln_off;
    const uint32_t *pair_npairs;
    const uint32_t *aln_pq;
    const uint32_t *aln_pt;
    const uint32_t *pair_out;
    uint32_t n_pairs;
    float *out_lddt;                // < 0.0f signals CPU fallback (ql > 1024)
};

extern "C" __global__ void __launch_bounds__(LDDT_WARPS * 32) fsf_lddt_batch(LddtBatchArgs a) {
    __shared__ uint16_t s_q2t_all[LDDT_WARPS][1024];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const uint32_t gw = blockIdx.x * LDDT_WARPS + warp;
    const uint32_t nw = gridDim.x * LDDT_WARPS;
    uint16_t *s_q2t = s_q2t_all[warp];

    for (uint32_t p = gw; p < a.n_pairs; p += nw) {
        const uint32_t qi = a.pair_q[p];
        const uint32_t tc = a.pair_tc[p];
        const uint32_t dst = a.pair_out[p];
        const uint32_t ql = a.q_len[qi];
        const uint32_t tl = a.t_ca_len[tc];
        const uint32_t np = a.pair_npairs[p];

        if (np < 2 || ql == 0 || tl == 0) {
            if (lane == 0) a.out_lddt[dst] = 0.0f;
            continue;
        }
        if (ql > 1024 || tl >= 65535) {
            if (lane == 0) a.out_lddt[dst] = -1.0f;
            continue;
        }

        const uint64_t aoff = a.pair_aln_off[p];
        const uint32_t *pq = a.aln_pq + aoff;
        const uint32_t *pt = a.aln_pt + aoff;

        for (uint32_t i = lane; i < ql; i += 32) s_q2t[i] = 0xffffu;
        __syncwarp();
        for (uint32_t k = lane; k < np; k += 32) {
            const uint32_t qpos = pq[k];
            const uint32_t tpos = pt[k];
            if (qpos < ql && tpos < tl) s_q2t[qpos] = (uint16_t)tpos;
        }
        __syncwarp();

        const uint32_t *qoff = a.q_lddt_off + a.q_off_base[qi];
        const uint64_t nbase = a.q_nbr_base[qi];
        const uint32_t *nbr_j = a.q_lddt_nbr_j + nbase;
        const float *nbr_d = a.q_lddt_nbr_d + nbase;
        const float4 *tca = a.t_ca + a.t_ca_off[tc];

        double sum_res = 0.0;
        uint32_t valid = 0;

        for (uint32_t base = 0; base < np; base += 32) {
            const uint32_t k = base + lane;
            double my_term = 0.0;
            int my_valid = 0;
            if (k < np) {
                const uint32_t qpos = pq[k];
                const uint32_t tpos = pt[k];
                if (qpos < ql && tpos < tl) {
                    const float4 ta = tca[tpos];
                    if (isfinite(ta.x)) {
                        const uint32_t na = qoff[qpos];
                        const uint32_t nb = qoff[qpos + 1];
                        const uint32_t cnt = nb - na;
                        if (cnt > 0) {
                            const uint32_t tot = cnt * 4u;
                            uint32_t preserved = 0u;
                            for (uint32_t ni = na; ni < nb; ni++) {
                                const uint32_t qj = nbr_j[ni];
                                const uint16_t tj = s_q2t[qj];
                                if (tj != 0xffffu) {
                                    const float4 tb = tca[tj];
                                    if (isfinite(tb.x)) {
                                        const float dx = __fsub_rn(ta.x, tb.x);
                                        const float dy = __fsub_rn(ta.y, tb.y);
                                        const float dz = __fsub_rn(ta.z, tb.z);
                                        const float d2 = __fadd_rn(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)), __fmul_rn(dz, dz));
                                        const float diff = fabsf(__fsub_rn(nbr_d[ni], __fsqrt_rn(d2)));
                                        if (diff < 0.5f) preserved += 4u;
                                        else if (diff < 1.0f) preserved += 3u;
                                        else if (diff < 2.0f) preserved += 2u;
                                        else if (diff < 4.0f) preserved += 1u;
                                    }
                                }
                            }
                            my_term = __ddiv_rn((double)preserved, (double)tot);
                            my_valid = 1;
                        }
                    }
                }
            }
            for (int l = 0; l < 32; l++) {
                const double tv = __shfl_sync(0xffffffffu, my_term, l);
                const int vv = __shfl_sync(0xffffffffu, my_valid, l);
                if (lane == 0 && vv) {
                    sum_res = __dadd_rn(sum_res, tv);
                    valid++;
                }
            }
        }
        if (lane == 0) {
            a.out_lddt[dst] = (valid == 0) ? 0.0f : (float)__ddiv_rn(sum_res, (double)valid);
        }
    }
}

// ==================== 6. Exact IEEE-754 GPU Kabsch TM-Score ====================

__device__ __forceinline__ double fs_dadd(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double fs_dsub(double a, double b) { return __dsub_rn(a, b); }
__device__ __forceinline__ double fs_dmul(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double fs_ddiv(double a, double b) { return __ddiv_rn(a, b); }
__device__ __forceinline__ double fs_dsq(double a) { return __dsqrt_rn(a); }

__device__ __forceinline__ void apply_rt_d(const double rot[3][3], const double t[3], const double p[3], double out[3]) {
    out[0] = fs_dadd(fs_dadd(fs_dadd(fs_dmul(rot[0][0], p[0]), fs_dmul(rot[0][1], p[1])), fs_dmul(rot[0][2], p[2])), t[0]);
    out[1] = fs_dadd(fs_dadd(fs_dadd(fs_dmul(rot[1][0], p[0]), fs_dmul(rot[1][1], p[1])), fs_dmul(rot[1][2], p[2])), t[1]);
    out[2] = fs_dadd(fs_dadd(fs_dadd(fs_dmul(rot[2][0], p[0]), fs_dmul(rot[2][1], p[1])), fs_dmul(rot[2][2], p[2])), t[2]);
}

__device__ __forceinline__ double dist2_d(const double a[3], const double b[3]) {
    const double dx = fs_dsub(a[0], b[0]);
    const double dy = fs_dsub(a[1], b[1]);
    const double dz = fs_dsub(a[2], b[2]);
    return fs_dadd(fs_dadd(fs_dmul(dx, dx), fs_dmul(dy, dy)), fs_dmul(dz, dz));
}

__device__ __forceinline__ void cross3_d(const double a[3], const double b[3], double out[3]) {
    out[0] = fs_dsub(fs_dmul(a[1], b[2]), fs_dmul(a[2], b[1]));
    out[1] = fs_dsub(fs_dmul(a[2], b[0]), fs_dmul(a[0], b[2]));
    out[2] = fs_dsub(fs_dmul(a[0], b[1]), fs_dmul(a[1], b[0]));
}

__device__ __forceinline__ void norm3_d(const double a[3], double out[3]) {
    const double l = fs_dsq(fs_dadd(fs_dadd(fs_dmul(a[0], a[0]), fs_dmul(a[1], a[1])), fs_dmul(a[2], a[2])));
    if (l > 1e-12) {
        out[0] = fs_ddiv(a[0], l);
        out[1] = fs_ddiv(a[1], l);
        out[2] = fs_ddiv(a[2], l);
    } else {
        out[0] = 0.0;
        out[1] = 0.0;
        out[2] = 0.0;
    }
}

__device__ void jacobi_sym3_d(double a[3][3], double evals[3], double evecs[3][3]) {
    double v[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    for (int it = 0; it < 24; it++) {
        int p = 0, q = 1;
        double max_off = fabs(a[0][1]);
        if (fabs(a[0][2]) > max_off) { max_off = fabs(a[0][2]); p = 0; q = 2; }
        if (fabs(a[1][2]) > max_off) { max_off = fabs(a[1][2]); p = 1; q = 2; }
        if (max_off < 1e-12) break;
        const double app = a[p][p];
        const double aqq = a[q][q];
        const double apq = a[p][q];
        const double tau = fs_ddiv(fs_dsub(aqq, app), fs_dmul(2.0, apq));
        const double t = (tau >= 0.0)
            ? fs_ddiv(1.0, fs_dadd(tau, fs_dsq(fs_dadd(1.0, fs_dmul(tau, tau)))))
            : fs_ddiv(-1.0, fs_dadd(-tau, fs_dsq(fs_dadd(1.0, fs_dmul(tau, tau)))));
        const double c = fs_ddiv(1.0, fs_dsq(fs_dadd(1.0, fs_dmul(t, t))));
        const double s = fs_dmul(t, c);
        a[p][p] = fs_dsub(app, fs_dmul(t, apq));
        a[q][q] = fs_dadd(aqq, fs_dmul(t, apq));
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for (int r = 0; r < 3; r++) {
            if (r != p && r != q) {
                const double arp = a[r][p];
                const double arq = a[r][q];
                a[r][p] = fs_dsub(fs_dmul(c, arp), fs_dmul(s, arq));
                a[p][r] = a[r][p];
                a[r][q] = fs_dadd(fs_dmul(s, arp), fs_dmul(c, arq));
                a[q][r] = a[r][q];
            }
        }
        for (int r = 0; r < 3; r++) {
            const double vrp = v[r][p];
            const double vrq = v[r][q];
            v[r][p] = fs_dsub(fs_dmul(c, vrp), fs_dmul(s, vrq));
            v[r][q] = fs_dadd(fs_dmul(s, vrp), fs_dmul(c, vrq));
        }
    }
    const double vals[3] = {a[0][0], a[1][1], a[2][2]};
    int ord[3] = {0, 1, 2};
    if (vals[ord[0]] < vals[ord[1]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
    if (vals[ord[1]] < vals[ord[2]]) { int tmp = ord[1]; ord[1] = ord[2]; ord[2] = tmp; }
    if (vals[ord[0]] < vals[ord[1]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
    evals[0] = vals[ord[0]];
    evals[1] = vals[ord[1]];
    evals[2] = vals[ord[2]];
    for (int c = 0; c < 3; c++) {
        for (int r = 0; r < 3; r++) evecs[r][c] = v[r][ord[c]];
    }
}

__device__ void kabsch_from_h(const double h[3][3], const double cp[3], const double cq[3],
                              double rot[3][3], double trans[3]) {
    double hth[3][3];
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            hth[a][b] = fs_dadd(fs_dadd(fs_dmul(h[0][a], h[0][b]), fs_dmul(h[1][a], h[1][b])), fs_dmul(h[2][a], h[2][b]));
        }
    }
    double evals[3], v[3][3];
    jacobi_sym3_d(hth, evals, v);
    double v0[3] = {v[0][0], v[1][0], v[2][0]};
    double v1[3] = {v[0][1], v[1][1], v[2][1]};
    double v2[3];
    cross3_d(v0, v1, v2);
    double v_cols[3][3] = {{v0[0], v0[1], v0[2]}, {v1[0], v1[1], v1[2]}, {v2[0], v2[1], v2[2]}};

    double hv0[3] = {
        fs_dadd(fs_dadd(fs_dmul(h[0][0], v0[0]), fs_dmul(h[0][1], v0[1])), fs_dmul(h[0][2], v0[2])),
        fs_dadd(fs_dadd(fs_dmul(h[1][0], v0[0]), fs_dmul(h[1][1], v0[1])), fs_dmul(h[1][2], v0[2])),
        fs_dadd(fs_dadd(fs_dmul(h[2][0], v0[0]), fs_dmul(h[2][1], v0[1])), fs_dmul(h[2][2], v0[2]))
    };
    double u0[3] = {1.0, 0.0, 0.0};
    if (evals[0] > 1e-12) norm3_d(hv0, u0);

    double u1[3];
    if (evals[1] > 1e-12) {
        double raw[3] = {
            fs_dadd(fs_dadd(fs_dmul(h[0][0], v1[0]), fs_dmul(h[0][1], v1[1])), fs_dmul(h[0][2], v1[2])),
            fs_dadd(fs_dadd(fs_dmul(h[1][0], v1[0]), fs_dmul(h[1][1], v1[1])), fs_dmul(h[1][2], v1[2])),
            fs_dadd(fs_dadd(fs_dmul(h[2][0], v1[0]), fs_dmul(h[2][1], v1[1])), fs_dmul(h[2][2], v1[2]))
        };
        const double dot = fs_dadd(fs_dadd(fs_dmul(raw[0], u0[0]), fs_dmul(raw[1], u0[1])), fs_dmul(raw[2], u0[2]));
        double orth[3] = {
            fs_dsub(raw[0], fs_dmul(dot, u0[0])),
            fs_dsub(raw[1], fs_dmul(dot, u0[1])),
            fs_dsub(raw[2], fs_dmul(dot, u0[2]))
        };
        norm3_d(orth, u1);
    } else {
        double cand[3] = {fabs(u0[0]) < 0.9 ? 1.0 : 0.0, fabs(u0[0]) < 0.9 ? 0.0 : 1.0, 0.0};
        double cr[3];
        cross3_d(u0, cand, cr);
        norm3_d(cr, u1);
    }
    if (u1[0] == 0.0 && u1[1] == 0.0 && u1[2] == 0.0) {
        double cand[3] = {fabs(u0[0]) < 0.9 ? 1.0 : 0.0, fabs(u0[0]) < 0.9 ? 0.0 : 1.0, 0.0};
        double cr[3];
        cross3_d(u0, cand, cr);
        norm3_d(cr, u1);
    }
    double u2[3];
    cross3_d(u0, u1, u2);
    double u_cols[3][3] = {{u0[0], u0[1], u0[2]}, {u1[0], u1[1], u1[2]}, {u2[0], u2[1], u2[2]}};

    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            rot[a][b] = fs_dadd(fs_dadd(fs_dmul(u_cols[0][a], v_cols[0][b]), fs_dmul(u_cols[1][a], v_cols[1][b])),
                             fs_dmul(u_cols[2][a], v_cols[2][b]));
        }
    }
    for (int a = 0; a < 3; a++) {
        const double rcp = fs_dadd(fs_dadd(fs_dmul(rot[a][0], cp[0]), fs_dmul(rot[a][1], cp[1])), fs_dmul(rot[a][2], cp[2]));
        trans[a] = fs_dsub(cq[a], rcp);
    }
}

__device__ void kabsch_range(const float4 *qca, const float4 *tca, const uint32_t *pq, const uint32_t *pt,
                             uint32_t s, uint32_t n, double rot[3][3], double trans[3]) {
    if (n < 3) {
        rot[0][0] = 1.0; rot[0][1] = 0.0; rot[0][2] = 0.0;
        rot[1][0] = 0.0; rot[1][1] = 1.0; rot[1][2] = 0.0;
        rot[2][0] = 0.0; rot[2][1] = 0.0; rot[2][2] = 1.0;
        trans[0] = 0.0; trans[1] = 0.0; trans[2] = 0.0;
        return;
    }
    const double inv_n = fs_ddiv(1.0, (double)n);
    double cp[3] = {0.0, 0.0, 0.0};
    double cq[3] = {0.0, 0.0, 0.0};
    for (uint32_t i = s; i < s + n; i++) {
        const float4 pa = qca[pq[i]];
        const float4 pb = tca[pt[i]];
        cp[0] = fs_dadd(cp[0], (double)pa.x);
        cp[1] = fs_dadd(cp[1], (double)pa.y);
        cp[2] = fs_dadd(cp[2], (double)pa.z);
        cq[0] = fs_dadd(cq[0], (double)pb.x);
        cq[1] = fs_dadd(cq[1], (double)pb.y);
        cq[2] = fs_dadd(cq[2], (double)pb.z);
    }
    for (int a = 0; a < 3; a++) {
        cp[a] = fs_dmul(cp[a], inv_n);
        cq[a] = fs_dmul(cq[a], inv_n);
    }
    double h[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    for (uint32_t i = s; i < s + n; i++) {
        const float4 pa = qca[pq[i]];
        const float4 pb = tca[pt[i]];
        const double dp0 = fs_dsub((double)pa.x, cp[0]);
        const double dp1 = fs_dsub((double)pa.y, cp[1]);
        const double dp2 = fs_dsub((double)pa.z, cp[2]);
        const double dq0 = fs_dsub((double)pb.x, cq[0]);
        const double dq1 = fs_dsub((double)pb.y, cq[1]);
        const double dq2 = fs_dsub((double)pb.z, cq[2]);
        h[0][0] = fs_dadd(h[0][0], fs_dmul(dq0, dp0)); h[0][1] = fs_dadd(h[0][1], fs_dmul(dq0, dp1)); h[0][2] = fs_dadd(h[0][2], fs_dmul(dq0, dp2));
        h[1][0] = fs_dadd(h[1][0], fs_dmul(dq1, dp0)); h[1][1] = fs_dadd(h[1][1], fs_dmul(dq1, dp1)); h[1][2] = fs_dadd(h[1][2], fs_dmul(dq1, dp2));
        h[2][0] = fs_dadd(h[2][0], fs_dmul(dq2, dp0)); h[2][1] = fs_dadd(h[2][1], fs_dmul(dq2, dp1)); h[2][2] = fs_dadd(h[2][2], fs_dmul(dq2, dp2));
    }
    kabsch_from_h(h, cp, cq, rot, trans);
}

__device__ bool kabsch_subset(const float4 *qca, const float4 *tca, const uint32_t *pq, const uint32_t *pt,
                              uint32_t n, const double rot_in[3][3], const double trans_in[3], double cut2,
                              double rot_out[3][3], double trans_out[3]) {
    uint32_t cnt = 0;
    double cp[3] = {0.0, 0.0, 0.0};
    double cq[3] = {0.0, 0.0, 0.0};
    for (uint32_t i = 0; i < n; i++) {
        const float4 pa = qca[pq[i]];
        const float4 pb = tca[pt[i]];
        double p3[3] = {(double)pa.x, (double)pa.y, (double)pa.z};
        double q3[3] = {(double)pb.x, (double)pb.y, (double)pb.z};
        double rp[3];
        apply_rt_d(rot_in, trans_in, p3, rp);
        if (dist2_d(rp, q3) <= cut2) {
            cp[0] = fs_dadd(cp[0], p3[0]);
            cp[1] = fs_dadd(cp[1], p3[1]);
            cp[2] = fs_dadd(cp[2], p3[2]);
            cq[0] = fs_dadd(cq[0], q3[0]);
            cq[1] = fs_dadd(cq[1], q3[1]);
            cq[2] = fs_dadd(cq[2], q3[2]);
            cnt++;
        }
    }
    if (cnt < 3 || cnt == n) return false;
    const double inv_n = fs_ddiv(1.0, (double)cnt);
    for (int a = 0; a < 3; a++) {
        cp[a] = fs_dmul(cp[a], inv_n);
        cq[a] = fs_dmul(cq[a], inv_n);
    }
    double h[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    for (uint32_t i = 0; i < n; i++) {
        const float4 pa = qca[pq[i]];
        const float4 pb = tca[pt[i]];
        double p3[3] = {(double)pa.x, (double)pa.y, (double)pa.z};
        double q3[3] = {(double)pb.x, (double)pb.y, (double)pb.z};
        double rp[3];
        apply_rt_d(rot_in, trans_in, p3, rp);
        if (dist2_d(rp, q3) <= cut2) {
            const double dp0 = fs_dsub(p3[0], cp[0]);
            const double dp1 = fs_dsub(p3[1], cp[1]);
            const double dp2 = fs_dsub(p3[2], cp[2]);
            const double dq0 = fs_dsub(q3[0], cq[0]);
            const double dq1 = fs_dsub(q3[1], cq[1]);
            const double dq2 = fs_dsub(q3[2], cq[2]);
            h[0][0] = fs_dadd(h[0][0], fs_dmul(dq0, dp0)); h[0][1] = fs_dadd(h[0][1], fs_dmul(dq0, dp1)); h[0][2] = fs_dadd(h[0][2], fs_dmul(dq0, dp2));
            h[1][0] = fs_dadd(h[1][0], fs_dmul(dq1, dp0)); h[1][1] = fs_dadd(h[1][1], fs_dmul(dq1, dp1)); h[1][2] = fs_dadd(h[1][2], fs_dmul(dq1, dp2));
            h[2][0] = fs_dadd(h[2][0], fs_dmul(dq2, dp0)); h[2][1] = fs_dadd(h[2][1], fs_dmul(dq2, dp1)); h[2][2] = fs_dadd(h[2][2], fs_dmul(dq2, dp2));
        }
    }
    kabsch_from_h(h, cp, cq, rot_out, trans_out);
    return true;
}

struct TmBatchArgs {
    const float4 *q_ca;
    const uint64_t *q_ca_off;
    const uint32_t *q_len;
    const float4 *t_ca;
    const uint64_t *t_ca_off;
    const uint32_t *t_ca_len;
    const double *d0_table;         // precomputed CPU tm_d0(0..d0_table_len-1)
    uint32_t d0_table_len;
    const uint32_t *pair_q;
    const uint32_t *pair_tc;
    const uint64_t *pair_aln_off;
    const uint32_t *pair_npairs;
    const uint32_t *aln_pq;
    const uint32_t *aln_pt;
    const uint32_t *pair_out;
    uint32_t n_pairs;
    float *out_alntm;               // < 0.0f signals CPU fallback (non-finite CA or huge len)
    float *out_qtm;
    float *out_ttm;
    float *out_rmsd;
};

extern "C" __global__ void __launch_bounds__(128) fsf_tm_batch(TmBatchArgs a) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= a.n_pairs) return;

    const uint32_t qi = a.pair_q[p];
    const uint32_t tc = a.pair_tc[p];
    const uint32_t dst = a.pair_out[p];
    const uint32_t ql = a.q_len[qi];
    const uint32_t tl = a.t_ca_len[tc];
    const uint32_t np = a.pair_npairs[p];

    if (np < 3) {
        a.out_alntm[dst] = 0.0f;
        a.out_qtm[dst] = 0.0f;
        a.out_ttm[dst] = 0.0f;
        a.out_rmsd[dst] = 0.0f;
        return;
    }

    const float4 *qca = a.q_ca + a.q_ca_off[qi];
    const float4 *tca = a.t_ca + a.t_ca_off[tc];
    const uint64_t aoff = a.pair_aln_off[p];
    const uint32_t *pq = a.aln_pq + aoff;
    const uint32_t *pt = a.aln_pt + aoff;

    // Fast check: all aligned pairs valid & finite (else delegate rare NaN-CA pair to CPU)
    if (np >= a.d0_table_len || ql >= a.d0_table_len || tl >= a.d0_table_len) {
        a.out_alntm[dst] = -1.0f;
        return;
    }
    for (uint32_t i = 0; i < np; i++) {
        const uint32_t qpos = pq[i];
        const uint32_t tpos = pt[i];
        if (qpos >= ql || tpos >= tl || !isfinite(qca[qpos].x) || !isfinite(tca[tpos].x)) {
            a.out_alntm[dst] = -1.0f;
            return;
        }
    }

    const uint32_t l_aln = np;
    const uint32_t l_q = ql > 0 ? ql : 1;
    const uint32_t l_t = tl > 0 ? tl : 1;
    const double d0_aln = a.d0_table[l_aln];
    const double d0_q = a.d0_table[l_q];
    const double d0_t = a.d0_table[l_t];
    const double d0_search = fmin(fmax(d0_aln, 4.5), 8.0);
    const double inv_d0_aln2 = fs_ddiv(1.0, fs_dmul(d0_aln, d0_aln));

    double full_rot[3][3], full_trans[3];
    kabsch_range(qca, tca, pq, pt, 0, np, full_rot, full_trans);
    double full_ss = 0.0;
    for (uint32_t i = 0; i < np; i++) {
        const float4 pa = qca[pq[i]];
        const float4 pb = tca[pt[i]];
        double p3[3] = {(double)pa.x, (double)pa.y, (double)pa.z};
        double q3[3] = {(double)pb.x, (double)pb.y, (double)pb.z};
        double rp[3];
        apply_rt_d(full_rot, full_trans, p3, rp);
        full_ss = fs_dadd(full_ss, dist2_d(rp, q3));
    }
    const float rmsd = (float)fs_dsq(fs_ddiv(full_ss, (double)np));

    double best_sum = 0.0;
    double best_rot[3][3], best_trans[3];
    for (int r = 0; r < 3; r++) {
        best_trans[r] = full_trans[r];
        for (int c = 0; c < 3; c++) best_rot[r][c] = full_rot[r][c];
    }

    uint32_t frag_lens[3];
    uint32_t nfrags = 0;
    frag_lens[nfrags++] = np;
    if (np >= 16) frag_lens[nfrags++] = np / 2;
    if (np >= 36) frag_lens[nfrags++] = max(np / 4, 12u);

    const double d0s_plus = fs_dadd(d0_search, 0.5);
    const double cut2 = fs_dmul(d0s_plus, d0s_plus);

    for (uint32_t fi = 0; fi < nfrags; fi++) {
        const uint32_t f_len = frag_lens[fi];
        const uint32_t step = max(f_len / 2, 8u);
        uint32_t s = 0;
        while (s + f_len <= np) {
            double rot[3][3], trans[3];
            if (s == 0 && f_len == np) {
                for (int r = 0; r < 3; r++) {
                    trans[r] = full_trans[r];
                    for (int c = 0; c < 3; c++) rot[r][c] = full_rot[r][c];
                }
            } else {
                kabsch_range(qca, tca, pq, pt, s, f_len, rot, trans);
            }
            for (int iter = 0; iter < 2; iter++) {
                double tm_sum = 0.0;
                for (uint32_t i = 0; i < np; i++) {
                    const float4 pa = qca[pq[i]];
                    const float4 pb = tca[pt[i]];
                    double p3[3] = {(double)pa.x, (double)pa.y, (double)pa.z};
                    double q3[3] = {(double)pb.x, (double)pb.y, (double)pb.z};
                    double rp[3];
                    apply_rt_d(rot, trans, p3, rp);
                    const double d2 = dist2_d(rp, q3);
                    tm_sum = fs_dadd(tm_sum, fs_ddiv(1.0, fs_dadd(1.0, fs_dmul(d2, inv_d0_aln2))));
                }
                if (tm_sum > best_sum) {
                    best_sum = tm_sum;
                    for (int r = 0; r < 3; r++) {
                        best_trans[r] = trans[r];
                        for (int c = 0; c < 3; c++) best_rot[r][c] = rot[r][c];
                    }
                }
                if (iter == 1) break;
                double nrot[3][3], ntrans[3];
                if (!kabsch_subset(qca, tca, pq, pt, np, rot, trans, cut2, nrot, ntrans)) break;
                for (int r = 0; r < 3; r++) {
                    trans[r] = ntrans[r];
                    for (int c = 0; c < 3; c++) rot[r][c] = nrot[r][c];
                }
            }
            if (s + f_len == np) break;
            s = min(s + step, np - f_len);
        }
    }

    const double inv_d0_q2 = fs_ddiv(1.0, fs_dmul(d0_q, d0_q));
    const double inv_d0_t2 = fs_ddiv(1.0, fs_dmul(d0_t, d0_t));
    double q_sum = 0.0;
    double t_sum = 0.0;
    for (uint32_t i = 0; i < np; i++) {
        const float4 pa = qca[pq[i]];
        const float4 pb = tca[pt[i]];
        double p3[3] = {(double)pa.x, (double)pa.y, (double)pa.z};
        double q3[3] = {(double)pb.x, (double)pb.y, (double)pb.z};
        double rp[3];
        apply_rt_d(best_rot, best_trans, p3, rp);
        const double d2 = dist2_d(rp, q3);
        q_sum = fs_dadd(q_sum, fs_ddiv(1.0, fs_dadd(1.0, fs_dmul(d2, inv_d0_q2))));
        t_sum = fs_dadd(t_sum, fs_ddiv(1.0, fs_dadd(1.0, fs_dmul(d2, inv_d0_t2))));
    }

    a.out_alntm[dst] = (float)fmin(fs_ddiv(best_sum, (double)l_aln), 1.0);
    a.out_qtm[dst] = (float)fmin(fs_ddiv(q_sum, (double)l_q), 1.0);
    a.out_ttm[dst] = (float)fmin(fs_ddiv(t_sum, (double)l_t), 1.0);
    a.out_rmsd[dst] = rmsd;
}
