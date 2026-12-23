// CUDA kernels for easy-linclust / easy-cluster acceleration:
//   1. mmsf_comp_bias_gpu: bit-exact IEEE-754 FMA local composition-bias correction
//   2. mmsf_sw_byte_gpu_{16,32,large}: exact 32-lane striped byte SW (1 warp = 1 pair, fwd & rev)
//   3. mmsf_sw_word_gpu_{16,32,64,large}: exact 16-lane striped word SW (1 half-warp = 1 pair, fwd & rev)
//   4. mmsf_kmer_extract_gpu: bit-exact reduced-alphabet rolling k-mer extraction + top-m selection
//
// All striped SW kernels reproduce MMseqs2 18-8cc5c AVX2 32-lane byte / 16-lane word
// semantics bit-for-bit, using O(log L) warp prefix-max lazy-F propagation.
#include <math.h>
#include <stdint.h>

#ifndef ALPH
#define ALPH 21
#endif
#define MAT_STRIDE 22  // col 21 is 0 for out-of-bounds query padding

// ---------------------------------------------------------------------------------------
// 1. Composition bias correction (exact FMA match with SubMatrix::local_bias_correction)

struct CompBiasArgs {
    const uint8_t *enc;
    const uint32_t *seq_off;
    const uint32_t *seq_len;
    uint32_t n_seqs;
    const int8_t *sub_mat;  // 21 * 21
    const double *p_back;   // 21
    float scale;
    uint32_t comp_bias;     // 0 or 1
    int32_t min_mat;
    int8_t *cb_out;
    uint8_t *bias_out;
    int16_t *self_score_out;
};

extern "C" __global__ void __launch_bounds__(128) mmsf_comp_bias_gpu(CompBiasArgs a) {
    __shared__ int8_t s_mat[ALPH * ALPH];
    __shared__ double s_pback[ALPH];
    __shared__ int s_min[4];
    __shared__ int s_sum[4];

    const uint32_t s = blockIdx.x;
    if (s >= a.n_seqs) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t off = a.seq_off[s];
    const uint32_t len = a.seq_len[s];

    for (uint32_t i = tid; i < ALPH * ALPH; i += blockDim.x) s_mat[i] = a.sub_mat[i];
    if (tid < ALPH) s_pback[tid] = a.p_back[tid];
    __syncthreads();

    int my_min = 0;
    int my_self = 0;
    const uint8_t *seq = a.enc + off;
    int8_t *dst = a.cb_out + off;
    const int n = (int)len;

    if (a.comp_bias == 0) {
        for (int i = (int)tid; i < n; i += (int)blockDim.x) {
            dst[i] = 0;
            const int qi = (int)seq[i];
            my_self += (int)s_mat[qi * ALPH + qi];
        }
    } else {
        for (int i = (int)tid; i < n; i += (int)blockDim.x) {
            const int min_pos = i > 20 ? i - 20 : 0;
            const int max_pos = (i + 20) < n ? (i + 20) : n;
            const int wlen = max_pos - min_pos;
            const int qi = (int)seq[i];
            const int8_t *row = s_mat + qi * ALPH;
            int sum = -(int)row[qi];
            for (int j = min_pos; j < max_pos; j++) sum += (int)row[seq[j]];
            float d = (float)((double)(float)sum / (-1.0 * (double)wlen));
#pragma unroll
            for (int aa = 0; aa < ALPH; aa++) {
                d = (float)fma(s_pback[aa], (double)row[aa], (double)d);
            }
            const double t = (double)(a.scale * d);
            const int8_t c = (int8_t)(int32_t)(t < 0.0 ? t - 0.5 : t + 0.5);
            dst[i] = c;
            if ((int)c < my_min) my_min = (int)c;
            my_self += (int)row[qi] + (int)c;
        }
    }
    const unsigned mask = 0xffffffffu;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const int v = __shfl_xor_sync(mask, my_min, o);
        if (v < my_min) my_min = v;
        my_self += __shfl_xor_sync(mask, my_self, o);
    }
    if ((tid & 31) == 0) {
        s_min[tid >> 5] = my_min;
        s_sum[tid >> 5] = my_self;
    }
    __syncthreads();
    if (tid == 0) {
        int mn = s_min[0];
        if (s_min[1] < mn) mn = s_min[1];
        if (s_min[2] < mn) mn = s_min[2];
        if (s_min[3] < mn) mn = s_min[3];
        const int mm = a.min_mat < 0 ? -a.min_mat : a.min_mat;
        const int mc = mn < 0 ? -mn : mn;
        a.bias_out[s] = (uint8_t)(mm + mc);
        a.self_score_out[s] = (int16_t)(s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]);
    }
}

// ---------------------------------------------------------------------------------------
// 2. Exact 32-lane striped byte Smith-Waterman (1 warp = 1 pair)

struct SwPair {
    uint32_t q_idx;
    uint32_t t_idx;
    int32_t q_end;      // used when rev=1 (ql = q_end + 1)
    int32_t db_end;     // used when rev=1 (dl = db_end + 1)
    int32_t terminate;  // <0 for fwd, >=0 for rev
    uint32_t orig_idx;  // output slot index
};

struct SwEndOut {
    int32_t score;   // -1 on byte overflow
    int32_t db_end;
    int32_t q_end;
};

struct SwArgs {
    const uint8_t *enc;
    const int8_t *cb;
    const uint32_t *seq_off;
    const uint32_t *seq_len;
    const uint8_t *q_bias;
    const int8_t *sub_mat22;  // [ALPH][22], col 21 == 0
    const SwPair *pairs;
    uint32_t n_pairs;
    int32_t go;
    int32_t ge;
    int32_t rev;
    uint8_t *workspace;       // for large kernels only
    uint32_t ws_stride;       // per-lane-group elements for large kernels
    SwEndOut *out;
};

template <int MAX_SEG>
__device__ __forceinline__ void sw_byte_reg_body(const SwArgs &a) {
    __shared__ int8_t s_mat[ALPH * MAT_STRIDE];
    for (int i = threadIdx.x; i < ALPH * MAT_STRIDE; i += blockDim.x) s_mat[i] = a.sub_mat22[i];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const uint32_t pair_i = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (pair_i >= a.n_pairs) return;

    const SwPair pr = a.pairs[pair_i];
    const uint32_t q_off = a.seq_off[pr.q_idx];
    const uint32_t t_off = a.seq_off[pr.t_idx];
    const int qlen = a.rev ? (pr.q_end + 1) : (int)a.seq_len[pr.q_idx];
    const int dlen = a.rev ? (pr.db_end + 1) : (int)a.seq_len[pr.t_idx];
    const uint32_t bias = (uint32_t)a.q_bias[pr.q_idx];
    const uint32_t go = (uint32_t)a.go;
    const uint32_t ge = (uint32_t)a.ge;
    const int seg = (qlen + 31) >> 5;
    const int term = pr.terminate;
    const unsigned mask = 0xffffffffu;

    uint8_t q_res[MAX_SEG];
    uint8_t q_cb_bias[MAX_SEG];
    uint8_t H[MAX_SEG];
    uint8_t E[MAX_SEG];
    for (int j = 0; j < seg; j++) {
        const int p = j + lane * seg;
        if (p < qlen) {
            const int qpos = a.rev ? (pr.q_end - p) : p;
            q_res[j] = a.enc[q_off + qpos];
            q_cb_bias[j] = (uint8_t)((int)a.cb[q_off + qpos] + (int)bias);
        } else {
            q_res[j] = ALPH;  // col 21 -> score 0
            q_cb_bias[j] = (uint8_t)bias;
        }
        H[j] = 0;
        E[j] = 0;
    }

    const uint8_t *db = a.enc + t_off;
    uint32_t best_max = 0;
    int end_db = -1;
    int end_q = qlen - 1;

    for (int k = 0; k < dlen; k++) {
        const int col = a.rev ? (dlen - 1 - k) : k;
        const int8_t *t_row = s_mat + (int)db[col] * MAT_STRIDE;
        const uint32_t h_carry = __shfl_up_sync(mask, (uint32_t)H[seg - 1], 1);
        uint32_t h_prev = (lane == 0) ? 0u : h_carry;
        uint32_t f = 0u;
        uint32_t colmax = 0u;

        for (int j = 0; j < seg; j++) {
            const uint32_t h_old = (uint32_t)H[j];
            const uint32_t pval = (uint32_t)((int)t_row[q_res[j]] + (int)q_cb_bias[j]);
            uint32_t h = h_prev + pval;
            if (h > 255u) h = 255u;
            h = (h > bias) ? (h - bias) : 0u;
            uint32_t e = (uint32_t)E[j];
            if (e > h) h = e;
            if (f > h) h = f;
            if (h > colmax) colmax = h;
            H[j] = (uint8_t)h;
            const uint32_t h_go = (h > go) ? (h - go) : 0u;
            e = (e > ge) ? (e - ge) : 0u;
            if (h_go > e) e = h_go;
            E[j] = (uint8_t)e;
            f = (f > ge) ? (f - ge) : 0u;
            if (h_go > f) f = h_go;
            h_prev = h_old;
        }

        // O(log 32) prefix-max lazy-F across all 32 warp lanes
        const uint32_t f_up = __shfl_up_sync(mask, f, 1);
        f = (lane == 0) ? 0u : f_up;
        if (__any_sync(mask, f > 0u)) {
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                uint32_t step = (uint32_t)seg * ge * (uint32_t)d;
                if (step > 255u) step = 255u;
                const uint32_t fn = __shfl_up_sync(mask, f, d);
                if (lane >= d && fn > step) {
                    const uint32_t cand = fn - step;
                    if (cand > f) f = cand;
                }
            }
            for (int j = 0; j < seg; j++) {
                uint32_t h = (uint32_t)H[j];
                const uint32_t h_go = (h > go) ? (h - go) : 0u;
                if (!__any_sync(mask, f > h_go)) break;
                if (f > h) h = f;
                H[j] = (uint8_t)h;
                f = (f > ge) ? (f - ge) : 0u;
            }
        }

        // Warp-reduce colmax
        uint32_t cmax = colmax;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint32_t v = __shfl_xor_sync(mask, cmax, o);
            if (v > cmax) cmax = v;
        }
        if (cmax > best_max) {
            best_max = cmax;
            if (!a.rev && best_max + bias >= 255u) {
                if (lane == 0) a.out[pr.orig_idx] = {-1, -1, -1};
                return;
            }
            end_db = col;
            if (term < 0 || (int)best_max == term) {
                int my_q = qlen - 1;
                if (colmax == best_max) {
                    for (int j = 0; j < seg; j++) {
                        if ((uint32_t)H[j] == best_max) {
                            const int cand = j + lane * seg;
                            if (cand < my_q) my_q = cand;
                            break;
                        }
                    }
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const int v = __shfl_xor_sync(mask, my_q, o);
                    if (v < my_q) my_q = v;
                }
                end_q = my_q;
            }
        }
        if (term >= 0 && (int)best_max == term) break;
    }

    if (lane == 0) a.out[pr.orig_idx] = {(int32_t)best_max, end_db, end_q};
}

extern "C" __global__ void __launch_bounds__(128) mmsf_sw_byte_gpu_16(SwArgs a) { sw_byte_reg_body<16>(a); }
extern "C" __global__ void __launch_bounds__(128) mmsf_sw_byte_gpu_32(SwArgs a) { sw_byte_reg_body<32>(a); }

// Large byte kernel (qlen > 1024): persistent warp pool using global workspace [warp_slot][2][seg][32].
extern "C" __global__ void __launch_bounds__(128) mmsf_sw_byte_gpu_large(SwArgs a) {
    __shared__ int8_t s_mat[ALPH * MAT_STRIDE];
    for (int i = threadIdx.x; i < ALPH * MAT_STRIDE; i += blockDim.x) s_mat[i] = a.sub_mat22[i];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const uint32_t warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t n_warps = gridDim.x * (blockDim.x >> 5);
    const unsigned mask = 0xffffffffu;
    const uint32_t go = (uint32_t)a.go;
    const uint32_t ge = (uint32_t)a.ge;
    uint8_t *H_ws = a.workspace + (size_t)warp_id * (size_t)a.ws_stride * 2 * 32;
    uint8_t *E_ws = H_ws + (size_t)a.ws_stride * 32;

    for (uint32_t pair_i = warp_id; pair_i < a.n_pairs; pair_i += n_warps) {
        const SwPair pr = a.pairs[pair_i];
        const uint32_t q_off = a.seq_off[pr.q_idx];
        const uint32_t t_off = a.seq_off[pr.t_idx];
        const int qlen = a.rev ? (pr.q_end + 1) : (int)a.seq_len[pr.q_idx];
        const int dlen = a.rev ? (pr.db_end + 1) : (int)a.seq_len[pr.t_idx];
        const uint32_t bias = (uint32_t)a.q_bias[pr.q_idx];
        const int seg = (qlen + 31) >> 5;
        const int term = pr.terminate;
        const uint8_t *qenc = a.enc + q_off;
        const int8_t *qcb = a.cb + q_off;
        const uint8_t *db = a.enc + t_off;

        for (int j = 0; j < seg; j++) {
            H_ws[j * 32 + lane] = 0;
            E_ws[j * 32 + lane] = 0;
        }
        uint32_t best_max = 0;
        int end_db = -1;
        int end_q = qlen - 1;
        bool overflow = false;

        for (int k = 0; k < dlen; k++) {
            const int col = a.rev ? (dlen - 1 - k) : k;
            const int8_t *t_row = s_mat + (int)db[col] * MAT_STRIDE;
            const uint32_t h_carry = __shfl_up_sync(mask, (uint32_t)H_ws[(seg - 1) * 32 + lane], 1);
            uint32_t h_prev = (lane == 0) ? 0u : h_carry;
            uint32_t f = 0u, colmax = 0u;
            for (int j = 0; j < seg; j++) {
                const int p = j + lane * seg;
                uint32_t pval = bias;
                if (p < qlen) {
                    const int qpos = a.rev ? (pr.q_end - p) : p;
                    pval = (uint32_t)((int)t_row[qenc[qpos]] + (int)qcb[qpos] + (int)bias);
                }
                const uint32_t h_old = (uint32_t)H_ws[j * 32 + lane];
                uint32_t h = h_prev + pval;
                if (h > 255u) h = 255u;
                h = (h > bias) ? (h - bias) : 0u;
                uint32_t e = (uint32_t)E_ws[j * 32 + lane];
                if (e > h) h = e;
                if (f > h) h = f;
                if (h > colmax) colmax = h;
                H_ws[j * 32 + lane] = (uint8_t)h;
                const uint32_t h_go = (h > go) ? (h - go) : 0u;
                e = (e > ge) ? (e - ge) : 0u;
                if (h_go > e) e = h_go;
                E_ws[j * 32 + lane] = (uint8_t)e;
                f = (f > ge) ? (f - ge) : 0u;
                if (h_go > f) f = h_go;
                h_prev = h_old;
            }
            const uint32_t f_up = __shfl_up_sync(mask, f, 1);
            f = (lane == 0) ? 0u : f_up;
            if (__any_sync(mask, f > 0u)) {
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    uint32_t step = (uint32_t)seg * ge * (uint32_t)d;
                    if (step > 255u) step = 255u;
                    const uint32_t fn = __shfl_up_sync(mask, f, d);
                    if (lane >= d && fn > step) {
                        const uint32_t cand = fn - step;
                        if (cand > f) f = cand;
                    }
                }
                for (int j = 0; j < seg; j++) {
                    uint32_t h = (uint32_t)H_ws[j * 32 + lane];
                    const uint32_t h_go = (h > go) ? (h - go) : 0u;
                    if (!__any_sync(mask, f > h_go)) break;
                    if (f > h) h = f;
                    H_ws[j * 32 + lane] = (uint8_t)h;
                    f = (f > ge) ? (f - ge) : 0u;
                }
            }
            uint32_t cmax = colmax;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const uint32_t v = __shfl_xor_sync(mask, cmax, o);
                if (v > cmax) cmax = v;
            }
            if (cmax > best_max) {
                best_max = cmax;
                if (!a.rev && best_max + bias >= 255u) {
                    overflow = true;
                    break;
                }
                end_db = col;
                if (term < 0 || (int)best_max == term) {
                    int my_q = qlen - 1;
                    if (colmax == best_max) {
                        for (int j = 0; j < seg; j++) {
                            if ((uint32_t)H_ws[j * 32 + lane] == best_max) {
                                const int cand = j + lane * seg;
                                if (cand < my_q) my_q = cand;
                                break;
                            }
                        }
                    }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        const int v = __shfl_xor_sync(mask, my_q, o);
                        if (v < my_q) my_q = v;
                    }
                    end_q = my_q;
                }
            }
            if (term >= 0 && (int)best_max == term) break;
        }
        if (lane == 0) {
            if (overflow) a.out[pr.orig_idx] = {-1, -1, -1};
            else a.out[pr.orig_idx] = {(int32_t)best_max, end_db, end_q};
        }
    }
}

// ---------------------------------------------------------------------------------------
// 3. Exact 16-lane striped word Smith-Waterman (1 half-warp = 16 lanes = 1 pair)

template <int MAX_SEG>
__device__ __forceinline__ void sw_word_reg_body(const SwArgs &a) {
    __shared__ int8_t s_mat[ALPH * MAT_STRIDE];
    for (int i = threadIdx.x; i < ALPH * MAT_STRIDE; i += blockDim.x) s_mat[i] = a.sub_mat22[i];
    __syncthreads();

    const int lane = threadIdx.x & 15;
    const int half = (threadIdx.x >> 4) & 1;
    const unsigned mask = half ? 0xffff0000u : 0x0000ffffu;
    const uint32_t pair_i = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    if (pair_i >= a.n_pairs) return;

    const SwPair pr = a.pairs[pair_i];
    const uint32_t q_off = a.seq_off[pr.q_idx];
    const uint32_t t_off = a.seq_off[pr.t_idx];
    const int qlen = a.rev ? (pr.q_end + 1) : (int)a.seq_len[pr.q_idx];
    const int dlen = a.rev ? (pr.db_end + 1) : (int)a.seq_len[pr.t_idx];
    const int go = a.go;
    const int ge = a.ge;
    const int seg = (qlen + 15) >> 4;
    const int term = pr.terminate;

    uint8_t q_res[MAX_SEG];
    int8_t q_cb[MAX_SEG];
    int16_t H[MAX_SEG];
    int16_t E[MAX_SEG];
    for (int j = 0; j < seg; j++) {
        const int p = j + lane * seg;
        if (p < qlen) {
            const int qpos = a.rev ? (pr.q_end - p) : p;
            q_res[j] = a.enc[q_off + qpos];
            q_cb[j] = a.cb[q_off + qpos];
        } else {
            q_res[j] = ALPH;
            q_cb[j] = 0;
        }
        H[j] = 0;
        E[j] = 0;
    }

    const uint8_t *db = a.enc + t_off;
    int best_max = 0;
    int end_db = 0;
    int end_q = qlen - 1;

    for (int k = 0; k < dlen; k++) {
        const int col = a.rev ? (dlen - 1 - k) : k;
        const int8_t *t_row = s_mat + (int)db[col] * MAT_STRIDE;
        const int h_carry = __shfl_up_sync(mask, (int)H[seg - 1], 1, 16);
        int h_prev = (lane == 0) ? 0 : h_carry;
        int f = 0;
        int colmax = 0;

        for (int j = 0; j < seg; j++) {
            const int h_old = (int)H[j];
            int h = h_prev + (int)t_row[q_res[j]] + (int)q_cb[j];
            if (h > 32767) h = 32767;
            int e = (int)E[j];
            if (e > h) h = e;
            if (f > h) h = f;
            if (h > colmax) colmax = h;
            H[j] = (int16_t)h;
            const int h_go = h > go ? (h - go) : 0;
            e = e > ge ? (e - ge) : 0;
            if (h_go > e) e = h_go;
            E[j] = (int16_t)e;
            f = f > ge ? (f - ge) : 0;
            if (h_go > f) f = h_go;
            h_prev = h_old;
        }

        // O(log 16) prefix-max lazy-F across 16 half-warp lanes
        const int f_up = __shfl_up_sync(mask, f, 1, 16);
        f = (lane == 0) ? 0 : f_up;
        if (__any_sync(mask, f > 0)) {
#pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
                int step = seg * ge * d;
                if (step > 32767) step = 32767;
                const int fn = __shfl_up_sync(mask, f, d, 16);
                if (lane >= d && fn > step) {
                    const int cand = fn - step;
                    if (cand > f) f = cand;
                }
            }
            for (int j = 0; j < seg; j++) {
                int h = (int)H[j];
                if (f > h) h = f;
                H[j] = (int16_t)h;
                const int h_go = h > go ? (h - go) : 0;
                f = f > ge ? (f - ge) : 0;
                if (!__any_sync(mask, f > h_go)) break;
            }
        }

        // Half-warp reduce colmax
        int cmax = colmax;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            const int v = __shfl_xor_sync(mask, cmax, o, 16);
            if (v > cmax) cmax = v;
        }
        if (cmax > best_max) {
            best_max = cmax;
            end_db = col;
            if (term < 0 || best_max == term) {
                int my_q = qlen - 1;
                if (colmax == best_max) {
                    for (int j = 0; j < seg; j++) {
                        if ((int)H[j] == best_max) {
                            const int cand = j + lane * seg;
                            if (cand < my_q) my_q = cand;
                            break;
                        }
                    }
                }
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    const int v = __shfl_xor_sync(mask, my_q, o, 16);
                    if (v < my_q) my_q = v;
                }
                end_q = my_q;
            }
        }
        if (term >= 0 && best_max == term) break;
    }

    if (lane == 0) a.out[pr.orig_idx] = {best_max, end_db, end_q};
}

// Shared-memory backed word kernel for medium queries (seg <= 64, qlen <= 1024).
// Hoists q_res and q_cb into shared memory once so the DP loop has ZERO global reads of query.
// HALF_WARPS=8, MAX_SEG=32 -> 24 KB smem; HALF_WARPS=4, MAX_SEG=64 -> 24 KB smem.
template <int MAX_SEG, int HALF_WARPS>
__device__ __forceinline__ void sw_word_smem_body(const SwArgs &a) {
    __shared__ int8_t s_mat[ALPH * MAT_STRIDE];
    __shared__ int16_t s_H[HALF_WARPS][MAX_SEG][16];
    __shared__ int16_t s_E[HALF_WARPS][MAX_SEG][16];
    __shared__ uint8_t s_qres[HALF_WARPS][MAX_SEG][16];
    __shared__ int8_t s_qcb[HALF_WARPS][MAX_SEG][16];
    for (int i = threadIdx.x; i < ALPH * MAT_STRIDE; i += blockDim.x) s_mat[i] = a.sub_mat22[i];
    __syncthreads();

    const int lane = threadIdx.x & 15;
    const int hw = threadIdx.x >> 4;
    const unsigned mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const uint32_t pair_i = blockIdx.x * HALF_WARPS + hw;
    if (pair_i >= a.n_pairs) return;

    const SwPair pr = a.pairs[pair_i];
    const uint32_t q_off = a.seq_off[pr.q_idx];
    const uint32_t t_off = a.seq_off[pr.t_idx];
    const int qlen = a.rev ? (pr.q_end + 1) : (int)a.seq_len[pr.q_idx];
    const int dlen = a.rev ? (pr.db_end + 1) : (int)a.seq_len[pr.t_idx];
    const int go = a.go;
    const int ge = a.ge;
    const int seg = (qlen + 15) >> 4;
    const int term = pr.terminate;
    const uint8_t *qenc = a.enc + q_off;
    const int8_t *qcb = a.cb + q_off;
    const uint8_t *db = a.enc + t_off;

    for (int j = 0; j < seg; j++) {
        const int p = j + lane * seg;
        if (p < qlen) {
            const int qpos = a.rev ? (pr.q_end - p) : p;
            s_qres[hw][j][lane] = qenc[qpos];
            s_qcb[hw][j][lane] = qcb[qpos];
        } else {
            s_qres[hw][j][lane] = ALPH;
            s_qcb[hw][j][lane] = 0;
        }
        s_H[hw][j][lane] = 0;
        s_E[hw][j][lane] = 0;
    }

    int best_max = 0;
    int end_db = 0;
    int end_q = qlen - 1;

    for (int k = 0; k < dlen; k++) {
        const int col = a.rev ? (dlen - 1 - k) : k;
        const int8_t *t_row = s_mat + (int)__ldg(db + col) * MAT_STRIDE;
        const int h_carry = __shfl_up_sync(mask, (int)s_H[hw][seg - 1][lane], 1, 16);
        int h_prev = (lane == 0) ? 0 : h_carry;
        int f = 0, colmax = 0;

        for (int j = 0; j < seg; j++) {
            const int sc = (int)t_row[s_qres[hw][j][lane]] + (int)s_qcb[hw][j][lane];
            const int h_old = (int)s_H[hw][j][lane];
            int h = h_prev + sc;
            if (h > 32767) h = 32767;
            int e = (int)s_E[hw][j][lane];
            if (e > h) h = e;
            if (f > h) h = f;
            if (h > colmax) colmax = h;
            s_H[hw][j][lane] = (int16_t)h;
            const int h_go = h > go ? (h - go) : 0;
            e = e > ge ? (e - ge) : 0;
            if (h_go > e) e = h_go;
            s_E[hw][j][lane] = (int16_t)e;
            f = f > ge ? (f - ge) : 0;
            if (h_go > f) f = h_go;
            h_prev = h_old;
        }

        const int f_up = __shfl_up_sync(mask, f, 1, 16);
        f = (lane == 0) ? 0 : f_up;
        if (__any_sync(mask, f > 0)) {
#pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
                int step = seg * ge * d;
                if (step > 32767) step = 32767;
                const int fn = __shfl_up_sync(mask, f, d, 16);
                if (lane >= d && fn > step) {
                    const int cand = fn - step;
                    if (cand > f) f = cand;
                }
            }
            for (int j = 0; j < seg; j++) {
                int h = (int)s_H[hw][j][lane];
                if (f > h) h = f;
                s_H[hw][j][lane] = (int16_t)h;
                const int h_go = h > go ? (h - go) : 0;
                f = f > ge ? (f - ge) : 0;
                if (!__any_sync(mask, f > h_go)) break;
            }
        }

        int cmax = colmax;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            const int v = __shfl_xor_sync(mask, cmax, o, 16);
            if (v > cmax) cmax = v;
        }
        if (cmax > best_max) {
            best_max = cmax;
            end_db = col;
            if (term < 0 || best_max == term) {
                int my_q = qlen - 1;
                if (colmax == best_max) {
                    for (int j = 0; j < seg; j++) {
                        if ((int)s_H[hw][j][lane] == best_max) {
                            const int cand = j + lane * seg;
                            if (cand < my_q) my_q = cand;
                            break;
                        }
                    }
                }
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    const int v = __shfl_xor_sync(mask, my_q, o, 16);
                    if (v < my_q) my_q = v;
                }
                end_q = my_q;
            }
        }
        if (term >= 0 && best_max == term) break;
    }

    if (lane == 0) a.out[pr.orig_idx] = {best_max, end_db, end_q};
}

extern "C" __global__ void __launch_bounds__(128) mmsf_sw_word_gpu_16(SwArgs a) { sw_word_reg_body<16>(a); }
extern "C" __global__ void __launch_bounds__(128) mmsf_sw_word_gpu_32(SwArgs a) { sw_word_smem_body<32, 8>(a); }
extern "C" __global__ void __launch_bounds__(64)  mmsf_sw_word_gpu_64(SwArgs a) { sw_word_smem_body<64, 4>(a); }

// Large word kernel (qlen > 1024): persistent half-warp pool using global workspace [hw][2][seg][16].
extern "C" __global__ void __launch_bounds__(128) mmsf_sw_word_gpu_large(SwArgs a) {
    __shared__ int8_t s_mat[ALPH * MAT_STRIDE];
    for (int i = threadIdx.x; i < ALPH * MAT_STRIDE; i += blockDim.x) s_mat[i] = a.sub_mat22[i];
    __syncthreads();

    const int lane = threadIdx.x & 15;
    const int half = (threadIdx.x >> 4) & 1;
    const unsigned mask = half ? 0xffff0000u : 0x0000ffffu;
    const uint32_t hw_id = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    const uint32_t n_hws = gridDim.x * (blockDim.x >> 4);
    const int go = a.go;
    const int ge = a.ge;
    int16_t *H_ws = reinterpret_cast<int16_t *>(a.workspace) + (size_t)hw_id * (size_t)a.ws_stride * 2 * 16;
    int16_t *E_ws = H_ws + (size_t)a.ws_stride * 16;

    for (uint32_t pair_i = hw_id; pair_i < a.n_pairs; pair_i += n_hws) {
        const SwPair pr = a.pairs[pair_i];
        const uint32_t q_off = a.seq_off[pr.q_idx];
        const uint32_t t_off = a.seq_off[pr.t_idx];
        const int qlen = a.rev ? (pr.q_end + 1) : (int)a.seq_len[pr.q_idx];
        const int dlen = a.rev ? (pr.db_end + 1) : (int)a.seq_len[pr.t_idx];
        const int seg = (qlen + 15) >> 4;
        const int term = pr.terminate;
        const uint8_t *qenc = a.enc + q_off;
        const int8_t *qcb = a.cb + q_off;
        const uint8_t *db = a.enc + t_off;

        for (int j = 0; j < seg; j++) {
            H_ws[j * 16 + lane] = 0;
            E_ws[j * 16 + lane] = 0;
        }
        int best_max = 0;
        int end_db = 0;
        int end_q = qlen - 1;

        for (int k = 0; k < dlen; k++) {
            const int col = a.rev ? (dlen - 1 - k) : k;
            const int8_t *t_row = s_mat + (int)db[col] * MAT_STRIDE;
            const int h_carry = __shfl_up_sync(mask, (int)H_ws[(seg - 1) * 16 + lane], 1, 16);
            int h_prev = (lane == 0) ? 0 : h_carry;
            int f = 0, colmax = 0;
            for (int j = 0; j < seg; j++) {
                const int p = j + lane * seg;
                int sc = 0;
                if (p < qlen) {
                    const int qpos = a.rev ? (pr.q_end - p) : p;
                    sc = (int)t_row[qenc[qpos]] + (int)qcb[qpos];
                }
                const int h_old = (int)H_ws[j * 16 + lane];
                int h = h_prev + sc;
                if (h > 32767) h = 32767;
                int e = (int)E_ws[j * 16 + lane];
                if (e > h) h = e;
                if (f > h) h = f;
                if (h > colmax) colmax = h;
                H_ws[j * 16 + lane] = (int16_t)h;
                const int h_go = h > go ? (h - go) : 0;
                e = e > ge ? (e - ge) : 0;
                if (h_go > e) e = h_go;
                E_ws[j * 16 + lane] = (int16_t)e;
                f = f > ge ? (f - ge) : 0;
                if (h_go > f) f = h_go;
                h_prev = h_old;
            }
            const int f_up = __shfl_up_sync(mask, f, 1, 16);
            f = (lane == 0) ? 0 : f_up;
            if (__any_sync(mask, f > 0)) {
#pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    int step = seg * ge * d;
                    if (step > 32767) step = 32767;
                    const int fn = __shfl_up_sync(mask, f, d, 16);
                    if (lane >= d && fn > step) {
                        const int cand = fn - step;
                        if (cand > f) f = cand;
                    }
                }
                for (int j = 0; j < seg; j++) {
                    int h = (int)H_ws[j * 16 + lane];
                    if (f > h) h = f;
                    H_ws[j * 16 + lane] = (int16_t)h;
                    const int h_go = h > go ? (h - go) : 0;
                    f = f > ge ? (f - ge) : 0;
                    if (!__any_sync(mask, f > h_go)) break;
                }
            }
            int cmax = colmax;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const int v = __shfl_xor_sync(mask, cmax, o, 16);
                if (v > cmax) cmax = v;
            }
            if (cmax > best_max) {
                best_max = cmax;
                end_db = col;
                if (term < 0 || best_max == term) {
                    int my_q = qlen - 1;
                    if (colmax == best_max) {
                        for (int j = 0; j < seg; j++) {
                            if ((int)H_ws[j * 16 + lane] == best_max) {
                                const int cand = j + lane * seg;
                                if (cand < my_q) my_q = cand;
                                break;
                            }
                        }
                    }
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) {
                        const int v = __shfl_xor_sync(mask, my_q, o, 16);
                        if (v < my_q) my_q = v;
                    }
                    end_q = my_q;
                }
            }
            if (term >= 0 && best_max == term) break;
        }
        if (lane == 0) a.out[pr.orig_idx] = {best_max, end_db, end_q};
    }
}

// ---------------------------------------------------------------------------------------
// 4. Bit-exact GPU k-mer extraction (contiguous k-mers, kps <= 64, max_len <= 65535)

struct KmerPos16Gpu {
    uint64_t kmer;
    uint32_t id;
    uint16_t seq_len;
    uint16_t pos;
};

struct KmerExtractArgs {
    const uint8_t *raw;
    const uint64_t *seq_off;
    const uint32_t *seq_len;
    uint32_t n_seqs;
    const uint8_t *aa2num;      // 256
    const uint64_t *mul_top;    // 32
    uint64_t base;
    uint64_t hash_shift;
    uint32_t k;
    uint32_t x_code;
    uint32_t kmers_per_seq;
    float kmers_per_seq_scale;
    const uint64_t *out_off;    // per-seq output slot offset (size n_seqs)
    KmerPos16Gpu *out_kmers;
    uint32_t *out_cnt;
};

__device__ __forceinline__ uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

__device__ __forceinline__ uint64_t xxh64_u64_dev(uint64_t input, uint64_t seed) {
    const uint64_t P1 = 0x9E3779B185EBCA87ULL;
    const uint64_t P2 = 0xC2B2AE3D27D4EB4FULL;
    const uint64_t P3 = 0x165667B19E3779F9ULL;
    const uint64_t P4 = 0x85EBCA77C2B2AE63ULL;
    const uint64_t P5 = 0x27D4EB2F165667C5ULL;
    uint64_t h = seed + P5 + 8ULL;
    uint64_t k1 = rotl64(input * P2, 31) * P1;
    h ^= k1;
    h = rotl64(h, 27) * P1 + P4;
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

__device__ __forceinline__ void heap_sift_down(uint16_t *h, int i, int n) {
    const uint16_t val = h[i];
    while (true) {
        int c = (i << 1) + 1;
        if (c >= n) break;
        if (c + 1 < n && h[c + 1] > h[c]) c++;
        if (h[c] <= val) break;
        h[i] = h[c];
        i = c;
    }
    h[i] = val;
}

extern "C" __global__ void __launch_bounds__(256) mmsf_kmer_extract_gpu(KmerExtractArgs a) {
    __shared__ uint8_t s_aa[256];
    __shared__ uint64_t s_mul[32];
    s_aa[threadIdx.x] = a.aa2num[threadIdx.x];
    if (threadIdx.x < 32) s_mul[threadIdx.x] = a.mul_top[threadIdx.x];
    __syncthreads();

    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= a.n_seqs) return;

    const uint8_t *raw = a.raw + a.seq_off[id];
    const uint32_t l = a.seq_len[id];
    const uint32_t k = a.k;
    const uint64_t base = a.base;
    const uint64_t shift = a.hash_shift;
    const uint8_t x_code = (uint8_t)a.x_code;
    KmerPos16Gpu *dst = a.out_kmers + a.out_off[id];

    uint64_t sh = 0;
    for (uint32_t i = 0; i < l; i++) sh = sh * 31ULL + (uint64_t)s_aa[raw[i]];
    dst[0] = {xxh64_u64_dev(sh, shift), id, (uint16_t)l, 0};
    uint32_t emitted = 1;

    if (l < k) {
        a.out_cnt[id] = emitted;
        return;
    }

    const int64_t kps_m1 = (int64_t)a.kmers_per_seq - 1;
    const uint32_t considered = (uint32_t)((float)kps_m1 + a.kmers_per_seq_scale * (float)l);
    if (considered == 0) {
        a.out_cnt[id] = emitted;
        return;
    }

    // Pass 1 (backwards rolling polynomial): count valid k-mers & maintain max-heap of size `considered`.
    uint16_t heap[64];
    uint32_t hsz = 0;
    uint32_t valid_cnt = 0;
    const uint32_t last_start = l - k;
    uint64_t idx = 0, pw = 1;
    uint32_t bad = 0;
    for (uint32_t o = 0; o < k; o++) {
        const uint8_t c = s_aa[raw[last_start + o]];
        if (c == x_code && bad == 0) bad = k - o;
        idx += (uint64_t)c * pw;
        pw *= base;
    }
    const uint64_t init_idx = idx;
    const uint32_t init_bad = bad;
    if (bad == 0) {
        const uint16_t h = (uint16_t)xxh64_u64_dev(idx, shift);
        valid_cnt++;
        if (hsz < considered) {
            heap[hsz++] = h;
            if (hsz == considered) {
                for (int i = (int)(hsz / 2) - 1; i >= 0; i--) heap_sift_down(heap, i, (int)hsz);
            }
        }
    }
    uint32_t pos = last_start;
    while (pos > 0) {
        pos--;
        const uint8_t c_in = s_aa[raw[pos]];
        const uint8_t c_out = s_aa[raw[pos + k]];
        idx = (idx - s_mul[c_out]) * base + (uint64_t)c_in;
        if (c_in == x_code) bad = k;
        else if (bad > 0) bad--;
        if (bad == 0) {
            const uint16_t h = (uint16_t)xxh64_u64_dev(idx, shift);
            valid_cnt++;
            if (hsz < considered) {
                heap[hsz++] = h;
                if (hsz == considered) {
                    for (int i = (int)(hsz / 2) - 1; i >= 0; i--) heap_sift_down(heap, i, (int)hsz);
                }
            } else if (h < heap[0]) {
                heap[0] = h;
                heap_sift_down(heap, 0, (int)considered);
            }
        }
    }

    if (valid_cnt == 0) {
        a.out_cnt[id] = emitted;
        return;
    }
    const uint32_t kc = valid_cnt < considered ? valid_cnt : considered;

    if (kc == valid_cnt) {
        // Emit all valid k-mers directly via backwards rolling pass.
        idx = init_idx;
        bad = init_bad;
        if (bad == 0) dst[emitted++] = {idx, id, (uint16_t)l, (uint16_t)last_start};
        pos = last_start;
        while (pos > 0) {
            pos--;
            const uint8_t c_in = s_aa[raw[pos]];
            const uint8_t c_out = s_aa[raw[pos + k]];
            idx = (idx - s_mul[c_out]) * base + (uint64_t)c_in;
            if (c_in == x_code) bad = k;
            else if (bad > 0) bad--;
            if (bad == 0) dst[emitted++] = {idx, id, (uint16_t)l, (uint16_t)pos};
        }
        a.out_cnt[id] = emitted;
        return;
    }

    const uint16_t T = heap[0];
    // Pass 2: count in_bins (h <= T) and optimistically collect into dst if no tie overflow.
    uint32_t in_bins = 0;
    idx = init_idx;
    bad = init_bad;
    if (bad == 0) {
        const uint16_t h = (uint16_t)xxh64_u64_dev(idx, shift);
        if (h <= T) {
            if (in_bins < kc) dst[1 + in_bins] = {idx, id, (uint16_t)l, (uint16_t)last_start};
            in_bins++;
        }
    }
    pos = last_start;
    while (pos > 0) {
        pos--;
        const uint8_t c_in = s_aa[raw[pos]];
        const uint8_t c_out = s_aa[raw[pos + k]];
        idx = (idx - s_mul[c_out]) * base + (uint64_t)c_in;
        if (c_in == x_code) bad = k;
        else if (bad > 0) bad--;
        if (bad == 0) {
            const uint16_t h = (uint16_t)xxh64_u64_dev(idx, shift);
            if (h <= T) {
                if (in_bins < kc) dst[1 + in_bins] = {idx, id, (uint16_t)l, (uint16_t)pos};
                in_bins++;
            }
        }
    }

    if (in_bins == kc) {
        // Common case (~99.5%): no tie excess at T, all kc items already written to dst[1..1+kc].
        a.out_cnt[id] = 1 + kc;
        return;
    }

    // Rare tie-excess case (~0.5%): exact forward scan reproducing upstream `too_much` tie-break.
    uint32_t threshold = (uint32_t)T + 1;
    int32_t too_much = (int32_t)(in_bins - kc);
    uint32_t selected = 0;
    for (uint32_t p = 0; p <= last_start && selected < kc; p++) {
        uint64_t fidx = 0, fpw = 1;
        bool has_x = false;
        for (uint32_t o = 0; o < k; o++) {
            const uint8_t c = s_aa[raw[p + o]];
            if (c == x_code) has_x = true;
            fidx += (uint64_t)c * fpw;
            fpw *= base;
        }
        if (has_x) continue;
        const uint32_t h = (uint32_t)(uint16_t)xxh64_u64_dev(fidx, shift);
        if (h < threshold) {
            if (h == threshold - 1 && too_much != 0) {
                too_much--;
                if (too_much == 0) threshold--;
            }
            dst[1 + selected] = {fidx, id, (uint16_t)l, (uint16_t)p};
            selected++;
        }
    }
    a.out_cnt[id] = 1 + selected;
}
