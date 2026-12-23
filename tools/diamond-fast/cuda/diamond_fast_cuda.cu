#include <cuda_runtime.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define DF_CUDA_ABI_VERSION 4
#define DF_EXPORT __attribute__((visibility("default")))
#define DF_NEG_INF (-1000000000)
#define DF_MAX_SHAPES 32

struct DfCudaShapeDesc {
    uint8_t  offsets[16];
    uint32_t weight;
    uint32_t span;
    uint64_t bloom_off;
    uint32_t bloom_mask;
    uint32_t bucket_mask;
    uint64_t bucket_off;
    uint64_t entry_off;
    uint32_t num_entries;
    uint32_t pad;
};

struct DfCudaUngappedHit {
    uint32_t qid;
    uint32_t tid;
    int32_t  diag;
    int32_t  d_lo;
    int32_t  d_hi;
    int32_t  score;
};

struct DfCudaSwTask {
    uint32_t qid;
    uint32_t tid;
    int32_t  center_diag;
    int32_t  band_half;
};

struct DfCudaSwResult {
    int32_t score;
    int32_t q_end;
    int32_t t_end;
    int32_t pad;
};

struct DfCudaTbTask {
    uint32_t qid;
    uint32_t tid;
    int32_t  center_diag;
    int32_t  band_half;
    int32_t  q_end_hint;
    int32_t  pad;
};

struct DfCudaAlnStats {
    int32_t  raw_score;
    uint32_t qstart;
    uint32_t qend;
    uint32_t sstart;
    uint32_t send;
    uint32_t aln_len;
    uint32_t nident;
    uint32_t mismatch;
    uint32_t gapopen;
    uint32_t gaps;
    uint32_t positive;
    uint32_t valid;
};

__constant__ uint8_t         c_red13[32] = {
    0, 2, 4, 3, 10, 4, 3, 11, 9, 5, 6, 2, 6, 7, 12, 1,
    1, 8, 7, 5,  3, 3, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13
};
__constant__ int8_t          c_mat32[1024];
__constant__ DfCudaShapeDesc c_shapes[DF_MAX_SHAPES];

static char   g_err[512] = "";
static size_t g_cur_bytes = 0;
static size_t g_peak_bytes = 0;

struct DevBuf {
    void*  ptr = nullptr;
    size_t cap = 0;
};

static bool ensure_buf(DevBuf& b, size_t need) {
    if (need == 0) need = 64;
    if (b.cap >= need) return true;
    if (b.ptr) {
        cudaFree(b.ptr);
        g_cur_bytes -= b.cap;
        b.ptr = nullptr;
        b.cap = 0;
    }
    cudaError_t e = cudaMalloc(&b.ptr, need);
    if (e != cudaSuccess) {
        snprintf(g_err, sizeof(g_err), "cudaMalloc(%zu): %s", need, cudaGetErrorString(e));
        return false;
    }
    b.cap = need;
    g_cur_bytes += need;
    if (g_cur_bytes > g_peak_bytes) g_peak_bytes = g_cur_bytes;
    return true;
}

static void free_buf(DevBuf& b) {
    if (b.ptr) {
        cudaFree(b.ptr);
        g_cur_bytes -= b.cap;
        b.ptr = nullptr;
        b.cap = 0;
    }
}

static DevBuf g_t_seqs, g_t_offsets, g_t_lengths;
static DevBuf g_q_seqs, g_q_red, g_q_bias, g_q_offsets, g_q_lengths;
static DevBuf g_bloom, g_bstarts, g_ekeys, g_evals;
static DevBuf g_hits, g_hit_count;
static DevBuf g_sw_tasks, g_sw_out;
static DevBuf g_tb_tasks, g_tb_out, g_tb_slab;
static uint32_t g_num_shapes = 0;
static uint32_t g_max_span = 0;
static cudaStream_t g_stream = nullptr;

static bool check_cuda(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    snprintf(g_err, sizeof(g_err), "%s: %s", what, cudaGetErrorString(e));
    return false;
}

__device__ __forceinline__ uint64_t df_mix64_dev(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ unsigned long long df_pack_sd_dev(int32_t score, int32_t diag) {
    uint32_t d_inv = 0xFFFFFFFFu - (uint32_t)(diag + 0x40000000);
    return ((unsigned long long)(uint32_t)score << 32) | (unsigned long long)d_inv;
}

__device__ __forceinline__ int32_t df_ungapped_xdrop_dev(
    const uint8_t* __restrict__ q, int32_t qlen, int32_t qpos,
    const uint8_t* __restrict__ t, int32_t tlen, int32_t tpos,
    int32_t xdrop) {
    int32_t best_r = 0, cur = 0;
    int32_t qi = qpos, ti = tpos;
    while (qi < qlen && ti < tlen) {
        uint32_t qa = (uint32_t)(__ldg(q + qi) & 0x1Fu);
        uint32_t ta = (uint32_t)(__ldg(t + ti) & 0x1Fu);
        cur += (int32_t)c_mat32[(qa << 5) | ta];
        if (cur > best_r) {
            best_r = cur;
        } else if (best_r - cur > xdrop) {
            break;
        }
        qi++;
        ti++;
    }
    int32_t best_l = 0;
    cur = 0;
    qi = qpos - 1;
    ti = tpos - 1;
    while (qi >= 0 && ti >= 0) {
        uint32_t qa = (uint32_t)(__ldg(q + qi) & 0x1Fu);
        uint32_t ta = (uint32_t)(__ldg(t + ti) & 0x1Fu);
        cur += (int32_t)c_mat32[(qa << 5) | ta];
        if (cur > best_l) {
            best_l = cur;
        } else if (best_l - cur > xdrop) {
            break;
        }
        qi--;
        ti--;
    }
    return best_r + best_l;
}

/* 4 warps (128 threads) per block; 1 warp per target sequence with 64-slot warp-shared dedup. */
__global__ void k_seed_ungapped(
    const uint8_t*  __restrict__ t_seqs,
    const uint64_t* __restrict__ t_offsets,
    const uint32_t* __restrict__ t_lengths,
    uint32_t t_lo,
    uint32_t t_hi,
    const uint8_t*  __restrict__ q_seqs,
    const uint8_t*  __restrict__ q_red,
    const uint64_t* __restrict__ q_offsets,
    const uint32_t* __restrict__ q_lengths,
    uint32_t num_shapes,
    uint32_t max_span,
    const uint64_t* __restrict__ bloom_words,
    const uint32_t* __restrict__ bucket_starts,
    const uint64_t* __restrict__ entry_keys,
    const uint64_t* __restrict__ entry_vals,
    int32_t xdrop_ungap,
    int32_t ungapped_cutoff,
    DfCudaUngappedHit* __restrict__ out_hits,
    uint32_t cap,
    uint32_t* __restrict__ out_count) {
    constexpr int WARPS_PER_BLK = 4;
    constexpr int TILE = 128;
    constexpr int SMEM_STRIDE = TILE + 32;
    constexpr int DEDUP_SLOTS = 64;
    __shared__ uint8_t            s_red[WARPS_PER_BLK][SMEM_STRIDE];
    __shared__ uint32_t           s_qid[WARPS_PER_BLK][DEDUP_SLOTS];
    __shared__ unsigned long long s_pk[WARPS_PER_BLK][DEDUP_SLOTS];
    __shared__ int32_t            s_dlo[WARPS_PER_BLK][DEDUP_SLOTS];
    __shared__ int32_t            s_dhi[WARPS_PER_BLK][DEDUP_SLOTS];

    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    uint32_t tid = t_lo + (uint32_t)(blockIdx.x * WARPS_PER_BLK + warp_in_blk);
    if (tid >= t_hi) return;

    uint32_t tlen = t_lengths[tid];
    if (tlen < 8) return;
    const uint8_t* tseq = t_seqs + t_offsets[tid];
    uint8_t* my_red = s_red[warp_in_blk];
    uint32_t* my_qid = s_qid[warp_in_blk];
    unsigned long long* my_pk = s_pk[warp_in_blk];
    int32_t* my_dlo = s_dlo[warp_in_blk];
    int32_t* my_dhi = s_dhi[warp_in_blk];

    /* Initialize warp-shared 64-slot associative dedup table (2 slots/lane). */
    for (int sl = lane; sl < DEDUP_SLOTS; sl += 32) {
        my_qid[sl] = 0xFFFFFFFFu;
        my_pk[sl] = 0ULL;
        my_dlo[sl] = INT_MAX;
        my_dhi[sl] = INT_MIN;
    }
    __syncwarp();

    int32_t strong_cut = ungapped_cutoff + 14;

    for (uint32_t tile = 0; tile < tlen; tile += TILE) {
        uint32_t rem = tlen - tile;
        uint32_t load_len = rem < (uint32_t)(TILE + max_span) ? rem : (uint32_t)(TILE + max_span);
        for (uint32_t i = (uint32_t)lane; i < load_len; i += 32u) {
            uint8_t b = __ldg(tseq + tile + i);
            my_red[i] = (b & 0x80u) ? 13u : c_red13[b & 0x1Fu];
        }
        __syncwarp();

        uint32_t chunk_lim = rem < (uint32_t)TILE ? rem : (uint32_t)TILE;
        for (uint32_t off = (uint32_t)lane; off < chunk_lim; off += 32u) {
            uint32_t pos = tile + off;
            uint8_t prev_tred = 13u;
            if (pos > 0) {
                if (off > 0) {
                    prev_tred = my_red[off - 1];
                } else {
                    uint8_t pb = __ldg(tseq + pos - 1);
                    prev_tred = (pb & 0x80u) ? 13u : c_red13[pb & 0x1Fu];
                }
            }
            for (uint32_t s = 0; s < num_shapes; s++) {
                const DfCudaShapeDesc sh = c_shapes[s];
                if (pos + sh.span > tlen) continue;
                uint64_t key = 0;
                uint32_t bad = 0;
                if (sh.weight == 9u) {
                    uint8_t c0 = my_red[off + sh.offsets[0]], c1 = my_red[off + sh.offsets[1]];
                    uint8_t c2 = my_red[off + sh.offsets[2]], c3 = my_red[off + sh.offsets[3]];
                    uint8_t c4 = my_red[off + sh.offsets[4]], c5 = my_red[off + sh.offsets[5]];
                    uint8_t c6 = my_red[off + sh.offsets[6]], c7 = my_red[off + sh.offsets[7]];
                    uint8_t c8 = my_red[off + sh.offsets[8]];
                    bad = (c0 >= 13u) | (c1 >= 13u) | (c2 >= 13u) | (c3 >= 13u) | (c4 >= 13u)
                        | (c5 >= 13u) | (c6 >= 13u) | (c7 >= 13u) | (c8 >= 13u);
                    key = ((uint64_t)c0 << 32) | ((uint64_t)c1 << 28) | ((uint64_t)c2 << 24)
                        | ((uint64_t)c3 << 20) | ((uint64_t)c4 << 16) | ((uint64_t)c5 << 12)
                        | ((uint64_t)c6 << 8)  | ((uint64_t)c7 << 4)  | (uint64_t)c8;
                } else if (sh.weight == 8u) {
                    uint8_t c0 = my_red[off + sh.offsets[0]], c1 = my_red[off + sh.offsets[1]];
                    uint8_t c2 = my_red[off + sh.offsets[2]], c3 = my_red[off + sh.offsets[3]];
                    uint8_t c4 = my_red[off + sh.offsets[4]], c5 = my_red[off + sh.offsets[5]];
                    uint8_t c6 = my_red[off + sh.offsets[6]], c7 = my_red[off + sh.offsets[7]];
                    bad = (c0 >= 13u) | (c1 >= 13u) | (c2 >= 13u) | (c3 >= 13u)
                        | (c4 >= 13u) | (c5 >= 13u) | (c6 >= 13u) | (c7 >= 13u);
                    key = ((uint64_t)c0 << 28) | ((uint64_t)c1 << 24) | ((uint64_t)c2 << 20)
                        | ((uint64_t)c3 << 16) | ((uint64_t)c4 << 12) | ((uint64_t)c5 << 8)
                        | ((uint64_t)c6 << 4)  | (uint64_t)c7;
                } else {
                    #pragma unroll 1
                    for (uint32_t w = 0; w < sh.weight; w++) {
                        uint8_t c = my_red[off + sh.offsets[w]];
                        bad |= (c >= 13u);
                        key = (key << 4) | (uint64_t)c;
                    }
                }
                if (bad) continue;

                uint64_t h = df_mix64_dev(key);
                uint32_t widx = (uint32_t)((h >> 39) & sh.bloom_mask);
                uint64_t bm = (1ULL << (h & 63u))
                            | (1ULL << ((h >> 6) & 63u))
                            | (1ULL << ((h >> 12) & 63u));
                if ((__ldg(bloom_words + sh.bloom_off + widx) & bm) != bm) continue;

                uint32_t bkt = (uint32_t)((h >> 18) & sh.bucket_mask);
                uint32_t lo = __ldg(bucket_starts + sh.bucket_off + bkt);
                uint32_t hi = __ldg(bucket_starts + sh.bucket_off + bkt + 1);
                const uint64_t* ekeys = entry_keys + sh.entry_off;
                const uint64_t* evals = entry_vals + sh.entry_off;
                for (uint32_t e = lo; e < hi; e++) {
                    if (__ldg(ekeys + e) != key) continue;
                    uint64_t val = __ldg(evals + e);
                    uint32_t qid = (uint32_t)(val >> 32);
                    uint32_t qpos = (uint32_t)(val & 0xFFFFFFFFu);
                    uint64_t qoff = q_offsets[qid];
                    if (qpos > 0 && prev_tred < 13u && __ldg(q_red + qoff + qpos - 1) == prev_tred) {
                        continue;
                    }
                    int32_t sc = df_ungapped_xdrop_dev(
                        q_seqs + qoff,
                        (int32_t)q_lengths[qid],
                        (int32_t)qpos,
                        tseq,
                        (int32_t)tlen,
                        (int32_t)pos,
                        xdrop_ungap);
                    if (sc >= ungapped_cutoff) {
                        int32_t diag = (int32_t)qpos - (int32_t)pos;
                        unsigned long long pk = df_pack_sd_dev(sc, diag);
                        uint32_t start_sl = (qid * 2654435761u) & (DEDUP_SLOTS - 1);
                        bool placed = false;
                        for (int probe = 0; probe < DEDUP_SLOTS; probe++) {
                            uint32_t sl = (start_sl + (uint32_t)probe) & (DEDUP_SLOTS - 1);
                            uint32_t cur = my_qid[sl];
                            if (cur == qid) {
                                atomicMax(&my_pk[sl], pk);
                                if (sc >= strong_cut) {
                                    atomicMin(&my_dlo[sl], diag);
                                    atomicMax(&my_dhi[sl], diag);
                                }
                                placed = true;
                                break;
                            }
                            if (cur == 0xFFFFFFFFu) {
                                uint32_t old = atomicCAS(&my_qid[sl], 0xFFFFFFFFu, qid);
                                if (old == 0xFFFFFFFFu || old == qid) {
                                    atomicMax(&my_pk[sl], pk);
                                    if (sc >= strong_cut) {
                                        atomicMin(&my_dlo[sl], diag);
                                        atomicMax(&my_dhi[sl], diag);
                                    }
                                    placed = true;
                                    break;
                                }
                            }
                        }
                        if (!placed) {
                            /* Rare hub target (>64 matching queries): spill associatively */
                            uint32_t dst = atomicAdd(out_count, 1u);
                            if (dst < cap) {
                                out_hits[dst].qid = qid;
                                out_hits[dst].tid = tid;
                                out_hits[dst].diag = diag;
                                out_hits[dst].d_lo = (sc >= strong_cut) ? diag : INT_MAX;
                                out_hits[dst].d_hi = (sc >= strong_cut) ? diag : INT_MIN;
                                out_hits[dst].score = sc;
                            }
                        }
                    }
                }
            }
        }
        __syncwarp();
    }

    /* Flush warp-shared dedup table in 2 warp-ballot steps (<= 2 global atomics per target!). */
    for (int half = 0; half < DEDUP_SLOTS; half += 32) {
        int sl = half + lane;
        uint32_t qid = my_qid[sl];
        bool valid = (qid != 0xFFFFFFFFu);
        unsigned mask = __ballot_sync(0xFFFFFFFFu, valid);
        int cnt = __popc(mask);
        if (cnt > 0) {
            uint32_t base = 0;
            if (lane == 0) {
                base = atomicAdd(out_count, (uint32_t)cnt);
            }
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (valid) {
                unsigned lower = mask & ((1u << lane) - 1u);
                uint32_t dst = base + (uint32_t)__popc(lower);
                if (dst < cap) {
                    unsigned long long pk = my_pk[sl];
                    uint32_t d_inv = (uint32_t)(pk & 0xFFFFFFFFULL);
                    out_hits[dst].qid = qid;
                    out_hits[dst].tid = tid;
                    out_hits[dst].diag = (int32_t)(0xFFFFFFFFu - d_inv) - 0x40000000;
                    out_hits[dst].d_lo = my_dlo[sl];
                    out_hits[dst].d_hi = my_dhi[sl];
                    out_hits[dst].score = (int32_t)(uint32_t)(pk >> 32);
                }
            }
        }
    }
}

/* 2 warps (64 threads) per block; 1 warp per SwTask, supporting band_half <= 256 (ZERO CPU fallback). */
__global__ void k_banded_sw(
    const DfCudaSwTask* __restrict__ tasks,
    uint32_t num_tasks,
    const uint8_t*  __restrict__ q_seqs,
    const int8_t*   __restrict__ q_bias,
    const uint64_t* __restrict__ q_offsets,
    const uint32_t* __restrict__ q_lengths,
    const uint8_t*  __restrict__ t_seqs,
    const uint64_t* __restrict__ t_offsets,
    const uint32_t* __restrict__ t_lengths,
    int32_t gap_open,
    int32_t gap_extend,
    DfCudaSwResult* __restrict__ out) {
    constexpr int WARPS_PER_BLK = 2;
    constexpr int MAX_BW = 520;
    __shared__ int32_t s_h[WARPS_PER_BLK][2][MAX_BW];
    __shared__ int32_t s_f[WARPS_PER_BLK][2][MAX_BW];

    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    uint32_t task_idx = (uint32_t)(blockIdx.x * WARPS_PER_BLK + warp_in_blk);
    if (task_idx >= num_tasks) return;

    DfCudaSwTask tk = tasks[task_idx];
    uint64_t qoff = q_offsets[tk.qid];
    const uint8_t* q = q_seqs + qoff;
    const int8_t* qb = q_bias + qoff;
    const uint8_t* t = t_seqs + t_offsets[tk.tid];
    int32_t qlen = (int32_t)q_lengths[tk.qid];
    int32_t tlen = (int32_t)t_lengths[tk.tid];
    int32_t center = tk.center_diag;
    int32_t bh = tk.band_half;
    if (bh > 256) bh = 256;
    int32_t bw = 2 * bh + 1;
    int32_t g_open_ext = gap_open + gap_extend;

    int prev_buf = 0;
    for (int32_t b = lane; b <= bw; b += 32) {
        s_h[warp_in_blk][0][b] = 0;
        s_f[warp_in_blk][0][b] = DF_NEG_INF;
    }
    __syncwarp();

    int32_t best_score = 0;
    int32_t best_i = -1;
    int32_t best_j = -1;

    int32_t i_start = center - bh;
    if (i_start < 0) i_start = 0;
    int32_t i_end = (tlen - 1) + center + bh;
    if (i_end >= qlen) i_end = qlen - 1;

    for (int32_t i = i_start; i <= i_end; i++) {
        int curr_buf = prev_buf ^ 1;
        int32_t j_min = i - center - bh;
        int32_t j_lo = j_min > 0 ? j_min : 0;
        int32_t j_hi = i - center + bh;
        if (j_hi >= tlen) j_hi = tlen - 1;

        int32_t b_lo = j_lo - j_min;
        int32_t b_hi = j_hi - j_min;
        for (int32_t b = lane; b < b_lo; b += 32) {
            s_h[warp_in_blk][curr_buf][b] = 0;
            s_f[warp_in_blk][curr_buf][b] = DF_NEG_INF;
        }
        for (int32_t b = b_hi + 1 + lane; b <= bw; b += 32) {
            s_h[warp_in_blk][curr_buf][b] = 0;
            s_f[warp_in_blk][curr_buf][b] = DF_NEG_INF;
        }
        if (lane == 0) {
            s_h[warp_in_blk][prev_buf][bw] = DF_NEG_INF;
            s_f[warp_in_blk][prev_buf][bw] = DF_NEG_INF;
        }
        __syncwarp();

        uint32_t q_row = ((uint32_t)(__ldg(q + i) & 0x1Fu)) << 5;
        int32_t bias_i = (int32_t)__ldg(qb + i);
        int32_t e_carry = DF_NEG_INF;

        for (int32_t j_chunk = j_lo; j_chunk <= j_hi; j_chunk += 32) {
            int32_t j = j_chunk + lane;
            int32_t b = j - j_min;
            bool active = (j <= j_hi);

            int32_t h0 = 0;
            int32_t f_val = DF_NEG_INF;
            if (active) {
                int32_t diag_h = (i > 0 && j > 0) ? s_h[warp_in_blk][prev_buf][b] : 0;
                int32_t m = diag_h + ((int32_t)c_mat32[q_row | (uint32_t)(__ldg(t + j) & 0x1Fu)] - bias_i);
                if (i > 0 && b + 1 < bw) {
                    int32_t fo = s_h[warp_in_blk][prev_buf][b + 1] - g_open_ext;
                    int32_t fe = s_f[warp_in_blk][prev_buf][b + 1] - gap_extend;
                    f_val = fe >= fo ? fe : fo;
                }
                h0 = m > 0 ? m : 0;
                if (f_val > h0) h0 = f_val;
            }

            /* Exact 32-lane warp prefix-max scan for E */
            int32_t h0_left = __shfl_up_sync(0xFFFFFFFFu, h0, 1);
            int32_t e = e_carry - lane * gap_extend;
            if (lane > 0) {
                int32_t eo = h0_left - g_open_ext;
                if (eo > e) e = eo;
            }
            #pragma unroll
            for (int delta = 1; delta < 32; delta <<= 1) {
                int32_t up = __shfl_up_sync(0xFFFFFFFFu, e, delta);
                if (lane >= delta) {
                    int32_t cand = up - delta * gap_extend;
                    if (cand > e) e = cand;
                }
            }

            int32_t h = h0 > e ? h0 : e;
            if (active) {
                s_h[warp_in_blk][curr_buf][b] = h;
                s_f[warp_in_blk][curr_buf][b] = f_val;
                if (h > best_score) {
                    best_score = h;
                    best_i = i;
                    best_j = j;
                }
            }
            int32_t ec1 = h - g_open_ext;
            int32_t ec2 = e - gap_extend;
            int32_t next_ec = ec2 >= ec1 ? ec2 : ec1;
            e_carry = __shfl_sync(0xFFFFFFFFu, next_ec, 31);
        }

        __syncwarp();
        prev_buf = curr_buf;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        int32_t os = __shfl_down_sync(0xFFFFFFFFu, best_score, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        int32_t oj = __shfl_down_sync(0xFFFFFFFFu, best_j, offset);
        bool better = (os > best_score) ||
                      (os == best_score && os > 0 &&
                       (oi < best_i || (oi == best_i && oj < best_j)));
        if (better) {
            best_score = os;
            best_i = oi;
            best_j = oj;
        }
    }

    if (lane == 0) {
        out[task_idx].score = best_score;
        out[task_idx].q_end = best_i;
        out[task_idx].t_end = best_j;
        out[task_idx].pad = 0;
    }
}

/* 1 warp (32 threads) per block, grid-stride over passing alignments, reusing a fixed per-block
   VRAM traceback slab. Computes exact alignment stats bit-identical to CPU banded_sw_traceback. */
__global__ void k_banded_sw_tb_stats(
    const DfCudaTbTask* __restrict__ tasks,
    uint32_t num_tasks,
    const uint8_t*  __restrict__ q_seqs,
    const int8_t*   __restrict__ q_bias,
    const uint64_t* __restrict__ q_offsets,
    const uint32_t* __restrict__ q_lengths,
    const uint8_t*  __restrict__ t_seqs,
    const uint64_t* __restrict__ t_offsets,
    const uint32_t* __restrict__ t_lengths,
    int32_t gap_open,
    int32_t gap_extend,
    uint8_t* __restrict__ tb_slab,
    size_t slab_per_blk,
    DfCudaAlnStats* __restrict__ out) {
    constexpr int MAX_BW = 520;
    __shared__ int32_t s_h[2][MAX_BW];
    __shared__ int32_t s_f[2][MAX_BW];

    int lane = threadIdx.x & 31;
    uint8_t* my_tb = tb_slab + (size_t)blockIdx.x * slab_per_blk;
    int32_t g_open_ext = gap_open + gap_extend;

    for (uint32_t task_idx = blockIdx.x; task_idx < num_tasks; task_idx += gridDim.x) {
        DfCudaTbTask tk = tasks[task_idx];
        uint64_t qoff = q_offsets[tk.qid];
        const uint8_t* q = q_seqs + qoff;
        const int8_t* qb = q_bias + qoff;
        const uint8_t* t = t_seqs + t_offsets[tk.tid];
        int32_t qlen = (int32_t)q_lengths[tk.qid];
        int32_t tlen = (int32_t)t_lengths[tk.tid];
        int32_t center = tk.center_diag;
        int32_t bh = tk.band_half;
        if (bh > 256) bh = 256;
        int32_t bw = 2 * bh + 1;

        int32_t i_start = center - bh;
        if (i_start < 0) i_start = 0;
        int32_t i_end = (tlen - 1) + center + bh;
        if (i_end >= qlen) i_end = qlen - 1;
        if (tk.q_end_hint >= i_start && tk.q_end_hint < i_end) {
            i_end = tk.q_end_hint;
        }
        if (i_start > i_end) {
            if (lane == 0) {
                memset(&out[task_idx], 0, sizeof(DfCudaAlnStats));
                out[task_idx].valid = 1;
            }
            continue;
        }
        size_t need = (size_t)(i_end - i_start + 1) * (size_t)bw;
        if (need > slab_per_blk) {
            if (lane == 0) out[task_idx].valid = 0; /* host fallback for rare giant protein */
            continue;
        }

        int prev_buf = 0;
        for (int32_t b = lane; b <= bw; b += 32) {
            s_h[0][b] = 0;
            s_f[0][b] = DF_NEG_INF;
        }
        __syncwarp();

        int32_t best_score = 0;
        int32_t best_i = -1;
        int32_t best_j = -1;

        for (int32_t i = i_start; i <= i_end; i++) {
            int curr_buf = prev_buf ^ 1;
            int32_t j_min = i - center - bh;
            int32_t j_lo = j_min > 0 ? j_min : 0;
            int32_t j_hi = i - center + bh;
            if (j_hi >= tlen) j_hi = tlen - 1;

            int32_t b_lo = j_lo - j_min;
            int32_t b_hi = j_hi - j_min;
            for (int32_t b = lane; b < b_lo; b += 32) {
                s_h[curr_buf][b] = 0;
                s_f[curr_buf][b] = DF_NEG_INF;
            }
            for (int32_t b = b_hi + 1 + lane; b <= bw; b += 32) {
                s_h[curr_buf][b] = 0;
                s_f[curr_buf][b] = DF_NEG_INF;
            }
            if (lane == 0) {
                s_h[prev_buf][bw] = DF_NEG_INF;
                s_f[prev_buf][bw] = DF_NEG_INF;
            }
            __syncwarp();

            uint8_t* tb_row = my_tb + (size_t)(i - i_start) * (size_t)bw;
            uint32_t q_row = ((uint32_t)(__ldg(q + i) & 0x1Fu)) << 5;
            int32_t bias_i = (int32_t)__ldg(qb + i);
            int32_t e_carry = DF_NEG_INF;
            int32_t prev_chunk_h = 0;
            int32_t prev_chunk_e = DF_NEG_INF;

            for (int32_t j_chunk = j_lo; j_chunk <= j_hi; j_chunk += 32) {
                int32_t j = j_chunk + lane;
                int32_t b = j - j_min;
                bool active = (j <= j_hi);

                int32_t m = DF_NEG_INF;
                int32_t f_val = DF_NEG_INF;
                uint8_t f_ext_bit = 0u;
                int32_t h0 = 0;
                if (active) {
                    int32_t diag_h = (i > 0 && j > 0) ? s_h[prev_buf][b] : 0;
                    m = diag_h + ((int32_t)c_mat32[q_row | (uint32_t)(__ldg(t + j) & 0x1Fu)] - bias_i);
                    if (i > 0 && b + 1 < bw) {
                        int32_t fo = s_h[prev_buf][b + 1] - g_open_ext;
                        int32_t fe = s_f[prev_buf][b + 1] - gap_extend;
                        if (fe >= fo) {
                            f_val = fe;
                            f_ext_bit = 8u;
                        } else {
                            f_val = fo;
                        }
                    }
                    h0 = m > 0 ? m : 0;
                    if (f_val > h0) h0 = f_val;
                }

                int32_t h0_left = __shfl_up_sync(0xFFFFFFFFu, h0, 1);
                int32_t e = e_carry - lane * gap_extend;
                if (lane > 0) {
                    int32_t eo = h0_left - g_open_ext;
                    if (eo > e) e = eo;
                }
                #pragma unroll
                for (int delta = 1; delta < 32; delta <<= 1) {
                    int32_t up = __shfl_up_sync(0xFFFFFFFFu, e, delta);
                    if (lane >= delta) {
                        int32_t cand = up - delta * gap_extend;
                        if (cand > e) e = cand;
                    }
                }

                int32_t h = h0 > e ? h0 : e;
                int32_t h_left = __shfl_up_sync(0xFFFFFFFFu, h, 1);
                int32_t e_left = __shfl_up_sync(0xFFFFFFFFu, e, 1);
                if (lane == 0) {
                    h_left = prev_chunk_h;
                    e_left = prev_chunk_e;
                }

                if (active) {
                    s_h[curr_buf][b] = h;
                    s_f[curr_buf][b] = f_val;
                    uint8_t e_ext_bit = 0u;
                    if (j > j_lo) {
                        int32_t eo = h_left - g_open_ext;
                        int32_t ee = e_left - gap_extend;
                        if (ee >= eo) e_ext_bit = 4u;
                    }
                    uint8_t src = 0u;
                    int32_t hc = 0;
                    if (m > hc) { hc = m; src = 1u; }
                    if (e > hc) { hc = e; src = 2u; }
                    if (f_val > hc) { hc = f_val; src = 3u; }
                    tb_row[b] = src | e_ext_bit | f_ext_bit;

                    if (h > best_score) {
                        best_score = h;
                        best_i = i;
                        best_j = j;
                    }
                }

                prev_chunk_h = __shfl_sync(0xFFFFFFFFu, h, 31);
                prev_chunk_e = __shfl_sync(0xFFFFFFFFu, e, 31);
                int32_t ec1 = prev_chunk_h - g_open_ext;
                int32_t ec2 = prev_chunk_e - gap_extend;
                e_carry = ec2 >= ec1 ? ec2 : ec1;
            }
            __syncwarp();
            prev_buf = curr_buf;
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            int32_t os = __shfl_down_sync(0xFFFFFFFFu, best_score, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
            int32_t oj = __shfl_down_sync(0xFFFFFFFFu, best_j, offset);
            bool better = (os > best_score) ||
                          (os == best_score && os > 0 &&
                           (oi < best_i || (oi == best_i && oj < best_j)));
            if (better) {
                best_score = os;
                best_i = oi;
                best_j = oj;
            }
        }

        if (lane == 0) {
            DfCudaAlnStats st;
            memset(&st, 0, sizeof(st));
            st.valid = 1;
            if (best_score > 0 && best_i >= 0 && best_j >= 0) {
                int32_t ci = best_i;
                int32_t cj = best_j;
                uint8_t state = 0;
                int32_t q_start_0 = best_i;
                int32_t t_start_0 = best_j;
                uint32_t aln_len = 0, nident = 0, mismatch = 0, gapopen = 0, gaps = 0, positive = 0;
                uint8_t prev_op = 0;

                while (ci >= i_start && cj >= 0) {
                    int32_t j_min = ci - center - bh;
                    int32_t b = cj - j_min;
                    if (b < 0 || b >= bw) break;
                    uint8_t code = my_tb[(size_t)(ci - i_start) * (size_t)bw + (size_t)b];
                    uint8_t op = 0;
                    if (state == 0) {
                        uint8_t src = code & 3u;
                        if (src == 0) break;
                        q_start_0 = ci;
                        t_start_0 = cj;
                        if (src == 1u) {
                            op = 1u; /* M */
                            uint32_t qa = (uint32_t)(q[ci] & 0x1Fu);
                            uint32_t ta = (uint32_t)(t[cj] & 0x1Fu);
                            if (qa == ta && qa < 22u) { nident++; positive++; }
                            else {
                                mismatch++;
                                if (c_mat32[(qa << 5) | ta] > 0) positive++;
                            }
                            ci--; cj--;
                        } else if (src == 2u) {
                            op = 2u; /* D */
                            if (prev_op != 2u) gapopen++;
                            gaps++;
                            state = (code & 4u) ? 1u : 0u;
                            cj--;
                        } else {
                            op = 3u; /* I */
                            if (prev_op != 3u) gapopen++;
                            gaps++;
                            state = (code & 8u) ? 2u : 0u;
                            ci--;
                        }
                    } else if (state == 1u) {
                        q_start_0 = ci;
                        t_start_0 = cj;
                        op = 2u;
                        if (prev_op != 2u) gapopen++;
                        gaps++;
                        state = (code & 4u) ? 1u : 0u;
                        cj--;
                    } else {
                        q_start_0 = ci;
                        t_start_0 = cj;
                        op = 3u;
                        if (prev_op != 3u) gapopen++;
                        gaps++;
                        state = (code & 8u) ? 2u : 0u;
                        ci--;
                    }
                    aln_len++;
                    prev_op = op;
                }
                st.raw_score = best_score;
                st.qstart = (uint32_t)(q_start_0 + 1);
                st.qend = (uint32_t)(best_i + 1);
                st.sstart = (uint32_t)(t_start_0 + 1);
                st.send = (uint32_t)(best_j + 1);
                st.aln_len = aln_len;
                st.nident = nident;
                st.mismatch = mismatch;
                st.gapopen = gapopen;
                st.gaps = gaps;
                st.positive = positive;
            }
            out[task_idx] = st;
        }
        __syncwarp();
    }
}

extern "C" {

DF_EXPORT int df_cuda_abi_version(void) {
    return DF_CUDA_ABI_VERSION;
}

DF_EXPORT const char* df_cuda_last_error(void) {
    return g_err;
}

DF_EXPORT size_t df_cuda_peak_bytes(void) {
    return g_peak_bytes;
}

DF_EXPORT int df_cuda_open(int device, char* name_buf, int name_cap, int* sm_out, size_t* total_mem_out) {
    int count = 0;
    if (!check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount")) return -1;
    if (count <= 0) {
        snprintf(g_err, sizeof(g_err), "no CUDA devices available");
        return -1;
    }
    if (device < 0 || device >= count) device = 0;
    if (!check_cuda(cudaSetDevice(device), "cudaSetDevice")) return -1;

    cudaDeviceProp prop;
    if (!check_cuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties")) return -1;
    if (name_buf && name_cap > 0) {
        snprintf(name_buf, (size_t)name_cap, "%s", prop.name);
    }
    if (sm_out) *sm_out = prop.multiProcessorCount;
    if (total_mem_out) *total_mem_out = prop.totalGlobalMem;

    if (!g_stream) {
        if (!check_cuda(cudaStreamCreate(&g_stream), "cudaStreamCreate")) return -1;
    }
    return 0;
}

DF_EXPORT void df_cuda_close(void) {
    free_buf(g_t_seqs);
    free_buf(g_t_offsets);
    free_buf(g_t_lengths);
    free_buf(g_q_seqs);
    free_buf(g_q_red);
    free_buf(g_q_bias);
    free_buf(g_q_offsets);
    free_buf(g_q_lengths);
    free_buf(g_bloom);
    free_buf(g_bstarts);
    free_buf(g_ekeys);
    free_buf(g_evals);
    free_buf(g_hits);
    free_buf(g_hit_count);
    free_buf(g_sw_tasks);
    free_buf(g_sw_out);
    free_buf(g_tb_tasks);
    free_buf(g_tb_out);
    free_buf(g_tb_slab);
    if (g_stream) {
        cudaStreamDestroy(g_stream);
        g_stream = nullptr;
    }
}

DF_EXPORT int df_cuda_upload_targets(
    const uint8_t*  t_seqs,
    size_t          t_seqs_len,
    const uint64_t* t_offsets,
    const uint32_t* t_lengths,
    uint32_t        num_targets) {
    if (!ensure_buf(g_t_seqs, t_seqs_len)) return -1;
    if (!ensure_buf(g_t_offsets, (size_t)num_targets * sizeof(uint64_t))) return -1;
    if (!ensure_buf(g_t_lengths, (size_t)num_targets * sizeof(uint32_t))) return -1;
    if (t_seqs_len > 0 && !check_cuda(cudaMemcpyAsync(g_t_seqs.ptr, t_seqs, t_seqs_len, cudaMemcpyHostToDevice, g_stream), "H2D t_seqs")) return -1;
    if (num_targets > 0) {
        if (!check_cuda(cudaMemcpyAsync(g_t_offsets.ptr, t_offsets, (size_t)num_targets * sizeof(uint64_t), cudaMemcpyHostToDevice, g_stream), "H2D t_offsets")) return -1;
        if (!check_cuda(cudaMemcpyAsync(g_t_lengths.ptr, t_lengths, (size_t)num_targets * sizeof(uint32_t), cudaMemcpyHostToDevice, g_stream), "H2D t_lengths")) return -1;
    }
    return check_cuda(cudaStreamSynchronize(g_stream), "sync upload_targets") ? 0 : -1;
}

DF_EXPORT int df_cuda_upload_queries(
    const uint8_t*         q_seqs,
    const uint8_t*         q_red,
    const int8_t*          q_bias,
    size_t                 q_seqs_len,
    const uint64_t*        q_offsets,
    const uint32_t*        q_lengths,
    uint32_t               num_queries,
    const DfCudaShapeDesc* shapes,
    uint32_t               num_shapes,
    const uint64_t*        bloom_words,
    size_t                 bloom_len,
    const uint32_t*        bucket_starts,
    size_t                 bstarts_len,
    const uint64_t*        entry_keys,
    const uint64_t*        entry_vals,
    size_t                 entries_len,
    const int8_t*          mat32) {
    if (num_shapes > DF_MAX_SHAPES) {
        snprintf(g_err, sizeof(g_err), "num_shapes %u > max %d", num_shapes, DF_MAX_SHAPES);
        return -1;
    }
    if (!check_cuda(cudaMemcpyToSymbolAsync(c_mat32, mat32, 1024, 0, cudaMemcpyHostToDevice, g_stream), "c_mat32")) return -1;
    if (num_shapes > 0) {
        if (!check_cuda(cudaMemcpyToSymbolAsync(c_shapes, shapes, (size_t)num_shapes * sizeof(DfCudaShapeDesc), 0, cudaMemcpyHostToDevice, g_stream), "c_shapes")) return -1;
    }
    uint32_t max_sp = 0;
    for (uint32_t s = 0; s < num_shapes; s++) {
        if (shapes[s].span > max_sp) max_sp = shapes[s].span;
    }
    g_num_shapes = num_shapes;
    g_max_span = max_sp;

    if (!ensure_buf(g_q_seqs, q_seqs_len)) return -1;
    if (!ensure_buf(g_q_red, q_seqs_len)) return -1;
    if (!ensure_buf(g_q_bias, q_seqs_len)) return -1;
    if (!ensure_buf(g_q_offsets, (size_t)num_queries * sizeof(uint64_t))) return -1;
    if (!ensure_buf(g_q_lengths, (size_t)num_queries * sizeof(uint32_t))) return -1;
    if (!ensure_buf(g_bloom, bloom_len * sizeof(uint64_t))) return -1;
    if (!ensure_buf(g_bstarts, bstarts_len * sizeof(uint32_t))) return -1;
    if (!ensure_buf(g_ekeys, entries_len * sizeof(uint64_t))) return -1;
    if (!ensure_buf(g_evals, entries_len * sizeof(uint64_t))) return -1;

    if (q_seqs_len > 0) {
        if (!check_cuda(cudaMemcpyAsync(g_q_seqs.ptr, q_seqs, q_seqs_len, cudaMemcpyHostToDevice, g_stream), "H2D q_seqs")) return -1;
        if (!check_cuda(cudaMemcpyAsync(g_q_red.ptr, q_red, q_seqs_len, cudaMemcpyHostToDevice, g_stream), "H2D q_red")) return -1;
        if (!check_cuda(cudaMemcpyAsync(g_q_bias.ptr, q_bias, q_seqs_len, cudaMemcpyHostToDevice, g_stream), "H2D q_bias")) return -1;
    }
    if (num_queries > 0) {
        if (!check_cuda(cudaMemcpyAsync(g_q_offsets.ptr, q_offsets, (size_t)num_queries * sizeof(uint64_t), cudaMemcpyHostToDevice, g_stream), "H2D q_offsets")) return -1;
        if (!check_cuda(cudaMemcpyAsync(g_q_lengths.ptr, q_lengths, (size_t)num_queries * sizeof(uint32_t), cudaMemcpyHostToDevice, g_stream), "H2D q_lengths")) return -1;
    }
    if (bloom_len > 0 && !check_cuda(cudaMemcpyAsync(g_bloom.ptr, bloom_words, bloom_len * sizeof(uint64_t), cudaMemcpyHostToDevice, g_stream), "H2D bloom")) return -1;
    if (bstarts_len > 0 && !check_cuda(cudaMemcpyAsync(g_bstarts.ptr, bucket_starts, bstarts_len * sizeof(uint32_t), cudaMemcpyHostToDevice, g_stream), "H2D bstarts")) return -1;
    if (entries_len > 0) {
        if (!check_cuda(cudaMemcpyAsync(g_ekeys.ptr, entry_keys, entries_len * sizeof(uint64_t), cudaMemcpyHostToDevice, g_stream), "H2D ekeys")) return -1;
        if (!check_cuda(cudaMemcpyAsync(g_evals.ptr, entry_vals, entries_len * sizeof(uint64_t), cudaMemcpyHostToDevice, g_stream), "H2D evals")) return -1;
    }
    return check_cuda(cudaStreamSynchronize(g_stream), "sync upload_queries") ? 0 : -1;
}

DF_EXPORT int df_cuda_seed_ungapped(
    uint32_t           t_lo,
    uint32_t           t_hi,
    int32_t            xdrop_ungap,
    int32_t            ungapped_cutoff,
    DfCudaUngappedHit* out_hits,
    uint32_t           cap,
    uint32_t*          out_count) {
    if (t_hi <= t_lo || g_num_shapes == 0) {
        *out_count = 0;
        return 0;
    }
    if (!ensure_buf(g_hits, (size_t)cap * sizeof(DfCudaUngappedHit))) return -1;
    if (!ensure_buf(g_hit_count, sizeof(uint32_t))) return -1;
    if (!check_cuda(cudaMemsetAsync(g_hit_count.ptr, 0, sizeof(uint32_t), g_stream), "memset hit_count")) return -1;

    uint32_t n = t_hi - t_lo;
    uint32_t blocks = (n + 3u) / 4u;
    k_seed_ungapped<<<blocks, 128, 0, g_stream>>>(
        (const uint8_t*)g_t_seqs.ptr,
        (const uint64_t*)g_t_offsets.ptr,
        (const uint32_t*)g_t_lengths.ptr,
        t_lo,
        t_hi,
        (const uint8_t*)g_q_seqs.ptr,
        (const uint8_t*)g_q_red.ptr,
        (const uint64_t*)g_q_offsets.ptr,
        (const uint32_t*)g_q_lengths.ptr,
        g_num_shapes,
        g_max_span,
        (const uint64_t*)g_bloom.ptr,
        (const uint32_t*)g_bstarts.ptr,
        (const uint64_t*)g_ekeys.ptr,
        (const uint64_t*)g_evals.ptr,
        xdrop_ungap,
        ungapped_cutoff,
        (DfCudaUngappedHit*)g_hits.ptr,
        cap,
        (uint32_t*)g_hit_count.ptr);
    if (!check_cuda(cudaGetLastError(), "k_seed_ungapped launch")) return -1;

    uint32_t cnt = 0;
    if (!check_cuda(cudaMemcpyAsync(&cnt, g_hit_count.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost, g_stream), "D2H hit_count")) return -1;
    if (!check_cuda(cudaStreamSynchronize(g_stream), "sync seed_ungapped")) return -1;
    *out_count = cnt;
    if (cnt > cap) return 1;
    if (cnt > 0) {
        if (!check_cuda(cudaMemcpyAsync(out_hits, g_hits.ptr, (size_t)cnt * sizeof(DfCudaUngappedHit), cudaMemcpyDeviceToHost, g_stream), "D2H hits")) return -1;
        if (!check_cuda(cudaStreamSynchronize(g_stream), "sync D2H hits")) return -1;
    }
    return 0;
}

DF_EXPORT int df_cuda_banded_sw(
    const DfCudaSwTask* tasks,
    uint32_t            num_tasks,
    int32_t             gap_open,
    int32_t             gap_extend,
    DfCudaSwResult*     out) {
    if (num_tasks == 0) return 0;
    if (!ensure_buf(g_sw_tasks, (size_t)num_tasks * sizeof(DfCudaSwTask))) return -1;
    if (!ensure_buf(g_sw_out, (size_t)num_tasks * sizeof(DfCudaSwResult))) return -1;
    if (!check_cuda(cudaMemcpyAsync(g_sw_tasks.ptr, tasks, (size_t)num_tasks * sizeof(DfCudaSwTask), cudaMemcpyHostToDevice, g_stream), "H2D sw_tasks")) return -1;

    uint32_t blocks = (num_tasks + 1u) / 2u;
    k_banded_sw<<<blocks, 64, 0, g_stream>>>(
        (const DfCudaSwTask*)g_sw_tasks.ptr,
        num_tasks,
        (const uint8_t*)g_q_seqs.ptr,
        (const int8_t*)g_q_bias.ptr,
        (const uint64_t*)g_q_offsets.ptr,
        (const uint32_t*)g_q_lengths.ptr,
        (const uint8_t*)g_t_seqs.ptr,
        (const uint64_t*)g_t_offsets.ptr,
        (const uint32_t*)g_t_lengths.ptr,
        gap_open,
        gap_extend,
        (DfCudaSwResult*)g_sw_out.ptr);
    if (!check_cuda(cudaGetLastError(), "k_banded_sw launch")) return -1;
    if (!check_cuda(cudaMemcpyAsync(out, g_sw_out.ptr, (size_t)num_tasks * sizeof(DfCudaSwResult), cudaMemcpyDeviceToHost, g_stream), "D2H sw_out")) return -1;
    return check_cuda(cudaStreamSynchronize(g_stream), "sync banded_sw") ? 0 : -1;
}

DF_EXPORT int df_cuda_banded_tb_stats(
    const DfCudaTbTask* tasks,
    uint32_t            num_tasks,
    int32_t             gap_open,
    int32_t             gap_extend,
    DfCudaAlnStats*     out) {
    if (num_tasks == 0) return 0;
    if (!ensure_buf(g_tb_tasks, (size_t)num_tasks * sizeof(DfCudaTbTask))) return -1;
    if (!ensure_buf(g_tb_out, (size_t)num_tasks * sizeof(DfCudaAlnStats))) return -1;
    uint32_t blocks = num_tasks < 256u ? num_tasks : 256u;
    size_t slab_per_blk = 1024u * 1024u; /* 1 MB/block -> <= 256 MB VRAM total */
    if (!ensure_buf(g_tb_slab, (size_t)blocks * slab_per_blk)) return -1;

    if (!check_cuda(cudaMemcpyAsync(g_tb_tasks.ptr, tasks, (size_t)num_tasks * sizeof(DfCudaTbTask), cudaMemcpyHostToDevice, g_stream), "H2D tb_tasks")) return -1;

    k_banded_sw_tb_stats<<<blocks, 32, 0, g_stream>>>(
        (const DfCudaTbTask*)g_tb_tasks.ptr,
        num_tasks,
        (const uint8_t*)g_q_seqs.ptr,
        (const int8_t*)g_q_bias.ptr,
        (const uint64_t*)g_q_offsets.ptr,
        (const uint32_t*)g_q_lengths.ptr,
        (const uint8_t*)g_t_seqs.ptr,
        (const uint64_t*)g_t_offsets.ptr,
        (const uint32_t*)g_t_lengths.ptr,
        gap_open,
        gap_extend,
        (uint8_t*)g_tb_slab.ptr,
        slab_per_blk,
        (DfCudaAlnStats*)g_tb_out.ptr);
    if (!check_cuda(cudaGetLastError(), "k_banded_sw_tb_stats launch")) return -1;
    if (!check_cuda(cudaMemcpyAsync(out, g_tb_out.ptr, (size_t)num_tasks * sizeof(DfCudaAlnStats), cudaMemcpyDeviceToHost, g_stream), "D2H tb_out")) return -1;
    return check_cuda(cudaStreamSynchronize(g_stream), "sync banded_tb_stats") ? 0 : -1;
}

} /* extern "C" */
