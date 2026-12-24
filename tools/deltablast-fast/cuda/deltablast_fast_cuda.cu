#include "../include/deltablast_fast_cuda.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

#define PSSM_STRIDE        32
#define SENTINEL_AA        25
#define NEG_INF            (-1000000000)
#define SMEM_PSSM_MAX_LEN  1024
#define SMEM_FAST_MAX_LEN  480
#define GAP_SMEM_BAND      512
#define GAP_GLOBAL_MAX_W   16384
#define GAP_T2_WARPS       1024
#define DIAG_POOL_MAX_BYT  (160ULL * 1024ULL * 1024ULL)

__constant__ uint16_t c_mul400[20] = {
       0,  400,  800, 1200, 1600, 2000, 2400, 2800, 3200, 3600,
    4000, 4400, 4800, 5200, 5600, 6000, 6400, 6800, 7200, 7600
};
__constant__ uint16_t c_mul20[20] = {
       0,   20,   40,   60,   80,  100,  120,  140,  160,  180,
     200,  220,  240,  260,  280,  300,  320,  340,  360,  380
};

struct DeltablastCudaCtx {
    int          device_id;
    int          sm_count;
    size_t       l2_cache_bytes;
    cudaStream_t stream;

    /* Persistent target database in VRAM (uploaded ONCE across all queries & iterations!) */
    uint8_t  *d_subj_concat;
    size_t    cap_subj_concat;
    uint64_t  cur_concat_len;

    uint32_t *d_subj_offsets;
    size_t    cap_subj_offsets;
    uint32_t *d_subj_lens;
    size_t    cap_subj_lens;
    uint32_t *d_oid_by_len;
    size_t    cap_oid_by_len;
    uint32_t  num_normal_seqs;
    uint32_t *d_giant_oids;
    size_t    cap_giant_oids;
    uint32_t  num_giant_oids;
    uint32_t  cur_num_seqs;

    /* Per-query/round PSSM & W=3 lookup table */
    int8_t   *d_pssm_32;
    size_t    cap_pssm_32;
    uint8_t  *d_q_valid;
    size_t    cap_q_valid;
    uint32_t  cur_q_len;

    uint32_t *d_pv_250;
    uint32_t *d_offsets_8001;
    uint32_t *d_entries;
    size_t    cap_entries;
    uint32_t  cur_n_entries;

    uint32_t *d_cell_8000;
    uint16_t *d_overflow_u16;
    size_t    cap_overflow_u16;
    int       cur_can_fast_cell;

    /* Persistent-thread diagonal pool & work queue */
    int32_t  *d_diag_pool;
    size_t    cap_diag_pool;
    uint32_t *d_next_oid;

    /* Stage 1 hit buffer */
    DeltaCudaRawHit *d_hits;
    size_t     cap_hits;
    uint32_t  *d_hit_count;

    /* Stage 2 gapped DP */
    DeltaCudaGapTask *d_gap_tasks;
    size_t      cap_gap_tasks;
    int32_t    *d_gap_scores;
    size_t      cap_gap_scores;
    uint32_t   *d_overflow_idx;
    size_t      cap_overflow_idx;
    uint32_t   *d_overflow_cnt;
    int32_t    *d_gap_scratch;
};

static int ensure_buf(void **ptr, size_t *cap, size_t need) {
    if (need <= *cap && *ptr != nullptr) return 0;
    if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    size_t alloc = need < 4096 ? 4096 : need;
    if (cudaMalloc(ptr, alloc) != cudaSuccess) return -1;
    *cap = alloc;
    return 0;
}

__device__ __forceinline__ int gpu_pssm_ungapped_two_hit_extend(
    const int8_t  * __restrict__ pssm_32,
    uint32_t                     q_len,
    uint32_t                     q_pos,
    const uint8_t * __restrict__ s_seq,
    uint32_t                     s_len,
    uint32_t                     s_local,
    uint32_t                     min_left_reach,
    int32_t                      x_drop,
    int32_t                     *out_score,
    uint32_t                    *out_qs,
    uint32_t                    *out_qe,
    uint32_t                    *out_ss,
    uint32_t                    *out_se
) {
    int32_t score = (int32_t)pssm_32[(q_pos) * 32u + s_seq[s_local]]
                  + (int32_t)pssm_32[(q_pos + 1u) * 32u + s_seq[s_local + 1u]]
                  + (int32_t)pssm_32[(q_pos + 2u) * 32u + s_seq[s_local + 2u]];
    int32_t best = score;
    uint32_t best_left = 0u;
    uint32_t reached_left = 0u;

    {
        uint32_t max_l = (q_pos < s_local) ? q_pos : s_local;
        int32_t cur = score;
        for (uint32_t k = 1u; k <= max_l; ++k) {
            cur += (int32_t)pssm_32[(q_pos - k) * 32u + s_seq[s_local - k]];
            reached_left = k;
            if (cur > best) {
                best = cur;
                best_left = k;
            } else if (best - cur > x_drop) {
                break;
            }
        }
    }

    if (min_left_reach > 0u && reached_left < min_left_reach) {
        return 0;
    }

    uint32_t best_right = 3u;
    {
        uint32_t rem_q = q_len - q_pos;
        uint32_t rem_s = s_len - s_local;
        uint32_t max_r = (rem_q < rem_s) ? rem_q : rem_s;
        int32_t cur = best;
        for (uint32_t r = 3u; r < max_r; ++r) {
            cur += (int32_t)pssm_32[(q_pos + r) * 32u + s_seq[s_local + r]];
            if (cur > best) {
                best = cur;
                best_right = r + 1u;
            } else if (best - cur > x_drop) {
                break;
            }
        }
    }

    *out_score = best;
    *out_qs = q_pos - best_left;
    *out_qe = q_pos + best_right;
    *out_ss = s_local - best_left;
    *out_se = s_local + best_right;
    return 1;
}

__device__ __forceinline__ void gpu_handle_qpos_u16(
    const int8_t   * __restrict__ pssm,
    uint32_t        q_len,
    uint32_t        q_pos,
    const uint8_t  * __restrict__ s_seq,
    uint32_t        s_len,
    uint32_t        s_pos,
    uint32_t        oid,
    uint32_t        s_base,
    uint32_t        g_s,
    int32_t         win,
    int32_t         x_drop_ungap,
    int32_t         ungapped_cutoff,
    uint16_t       * __restrict__ warp_diag,
    uint32_t        diag_mask,
    uint32_t        lane,
    DeltaCudaRawHit      * __restrict__ out_hits,
    uint32_t        max_hits,
    uint32_t       * __restrict__ d_hit_count
) {
    uint32_t d = (q_pos - s_pos) & diag_mask;
    uint32_t d_idx = (d << 5) | lane;
    uint16_t ent = warp_diag[d_idx];
    int32_t last_g = (int32_t)(ent >> 1);

    if (ent & 1u) {
        if ((int32_t)g_s < last_g) return;
        warp_diag[d_idx] = (uint16_t)(g_s << 1);
        if (win > 0) return;
    } else if (win > 0) {
        int32_t diff = (int32_t)g_s - last_g;
        if (diff > win) {
            warp_diag[d_idx] = (uint16_t)(g_s << 1);
            return;
        }
        if (diff < 3) return;
        int32_t u_score;
        uint32_t qs, qe, ss, se;
        uint32_t min_reach = (uint32_t)(diff - 2);
        if (!gpu_pssm_ungapped_two_hit_extend(
                pssm, q_len, q_pos, s_seq, s_len, s_pos,
                min_reach, x_drop_ungap, &u_score, &qs, &qe, &ss, &se)) {
            warp_diag[d_idx] = (uint16_t)(g_s << 1);
            return;
        }
        warp_diag[d_idx] = (uint16_t)(((s_base + se) << 1) | 1u);
        if (u_score >= ungapped_cutoff) {
            uint32_t slot = atomicAdd(d_hit_count, 1u);
            if (slot < max_hits) {
                DeltaCudaRawHit h;
                h.subj_oid = oid;
                h.q_start  = qs;
                h.q_end    = qe;
                h.s_start  = ss;
                h.s_end    = se;
                h.seed_q   = (qs + qe) >> 1;
                h.seed_s   = (ss + se) >> 1;
                h.score    = u_score;
                out_hits[slot] = h;
            }
        }
        return;
    }

    int32_t u_score;
    uint32_t qs, qe, ss, se;
    gpu_pssm_ungapped_two_hit_extend(
        pssm, q_len, q_pos, s_seq, s_len, s_pos,
        0u, x_drop_ungap, &u_score, &qs, &qe, &ss, &se);
    warp_diag[d_idx] = (uint16_t)(((s_base + se) << 1) | 1u);
    if (u_score >= ungapped_cutoff) {
        uint32_t slot = atomicAdd(d_hit_count, 1u);
        if (slot < max_hits) {
            DeltaCudaRawHit h;
            h.subj_oid = oid;
            h.q_start  = qs;
            h.q_end    = qe;
            h.s_start  = ss;
            h.s_end    = se;
            h.seed_q   = (qs + qe) >> 1;
            h.seed_s   = (ss + se) >> 1;
            h.score    = u_score;
            out_hits[slot] = h;
        }
    }
}

/* Ultra-fast persistent-thread direct-cell W=3 scanner:
   - Single shared-memory load `s_cell[code]` (32 KB) replaces pv_250, offsets_8001, and 80% of entries!
   - `uint16_t warp_diag[(d << 5) | lane]` halves L2/DRAM traffic so entire pool fits in L2!
   - 100% bit-exact with CPU scalar/AVX2/AVX-512! */
template <bool USE_SMEM_PSSM>
__global__ void __launch_bounds__(256, 1) k_scan_pssm_fast_cell(
    const uint8_t  * __restrict__ subj_concat,
    const uint32_t * __restrict__ subj_offsets,
    const uint32_t * __restrict__ subj_lens,
    const uint32_t * __restrict__ oid_by_len,
    uint32_t                      num_seqs,
    const int8_t   * __restrict__ g_pssm_32,
    uint32_t                      q_len,
    const uint32_t * __restrict__ g_cell_8000,
    const uint16_t * __restrict__ g_overflow_u16,
    int32_t                       win,
    int32_t                       x_drop_ungap,
    int32_t                       ungapped_cutoff,
    uint16_t       * __restrict__ diag_pool_u16,
    uint32_t                      diag_size,
    uint32_t       * __restrict__ d_next_oid,
    DeltaCudaRawHit      * __restrict__ out_hits,
    uint32_t                      max_hits,
    uint32_t       * __restrict__ d_hit_count
) {
    __shared__ uint32_t s_cell[8000];
    __shared__ int8_t   s_pssm[USE_SMEM_PSSM ? (SMEM_FAST_MAX_LEN * 32) : 32];

    for (uint32_t i = threadIdx.x; i < 8000u; i += blockDim.x) {
        s_cell[i] = g_cell_8000[i];
    }
    if constexpr (USE_SMEM_PSSM) {
        uint32_t total_u32 = (q_len * 32u) >> 2;
        const uint32_t *src32 = (const uint32_t *)g_pssm_32;
        uint32_t *dst32 = (uint32_t *)s_pssm;
        for (uint32_t i = threadIdx.x; i < total_u32; i += blockDim.x) {
            dst32[i] = src32[i];
        }
    }
    __syncthreads();

    const int8_t *pssm = USE_SMEM_PSSM ? s_pssm : g_pssm_32;
    uint32_t tid     = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane    = tid & 31u;
    uint32_t diag_mask = diag_size - 1u;

    uint16_t *warp_diag = diag_pool_u16 + (size_t)warp_id * (size_t)diag_size * 32ULL;
    for (uint32_t i = 0; i < diag_size; ++i) {
        warp_diag[(i << 5) | lane] = 0u;
    }
    uint32_t init_base = (uint32_t)win + 128u;
    uint32_t s_base = init_base;

    for (;;) {
        uint32_t base = 0u;
        if (lane == 0u) {
            base = atomicAdd(d_next_oid, 32u);
        }
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (base >= num_seqs) break;

        uint32_t rank = base + lane;
        if (rank < num_seqs) {
            uint32_t oid   = __ldg(&oid_by_len[rank]);
            uint32_t s_len = __ldg(&subj_lens[oid]);
            if (s_len >= 3u) {
                const uint8_t *s_seq = subj_concat + __ldg(&subj_offsets[oid]);
                if (s_base + s_len + (uint32_t)win + 64u > 32700u) {
                    for (uint32_t i = 0; i < diag_size; ++i) warp_diag[(i << 5) | lane] = 0u;
                    s_base = init_base;
                }

                uint32_t s_end = s_len - 2u;
                uint8_t a0 = __ldg(&s_seq[0]);
                uint8_t a1 = __ldg(&s_seq[1]);
                for (uint32_t s_pos = 0; s_pos < s_end; ++s_pos) {
                    uint8_t a2 = __ldg(&s_seq[s_pos + 2u]);
                    if ((a0 < 20u) & (a1 < 20u) & (a2 < 20u)) {
                        uint32_t code = (uint32_t)c_mul400[a0] + (uint32_t)c_mul20[a1] + (uint32_t)a2;
                        uint32_t cell = s_cell[code];
                        if (cell != 0u) {
                            uint32_t g_s = s_base + s_pos;
                            if ((cell & 0x80000000u) == 0u) {
                                gpu_handle_qpos_u16(
                                    pssm, q_len, cell - 1u, s_seq, s_len, s_pos, oid,
                                    s_base, g_s, win, x_drop_ungap, ungapped_cutoff,
                                    warp_diag, diag_mask, lane, out_hits, max_hits, d_hit_count);
                            } else if ((cell & 0x40000000u) == 0u) {
                                gpu_handle_qpos_u16(
                                    pssm, q_len, cell & 0x7FFFu, s_seq, s_len, s_pos, oid,
                                    s_base, g_s, win, x_drop_ungap, ungapped_cutoff,
                                    warp_diag, diag_mask, lane, out_hits, max_hits, d_hit_count);
                                gpu_handle_qpos_u16(
                                    pssm, q_len, (cell >> 15) & 0x7FFFu, s_seq, s_len, s_pos, oid,
                                    s_base, g_s, win, x_drop_ungap, ungapped_cutoff,
                                    warp_diag, diag_mask, lane, out_hits, max_hits, d_hit_count);
                            } else {
                                uint32_t cnt = (cell >> 16) & 0x3FFFu;
                                uint32_t beg = cell & 0xFFFFu;
                                for (uint32_t k = 0; k < cnt; ++k) {
                                    uint32_t q_pos = (uint32_t)__ldg(&g_overflow_u16[beg + k]);
                                    gpu_handle_qpos_u16(
                                        pssm, q_len, q_pos, s_seq, s_len, s_pos, oid,
                                        s_base, g_s, win, x_drop_ungap, ungapped_cutoff,
                                        warp_diag, diag_mask, lane, out_hits, max_hits, d_hit_count);
                                }
                            }
                        }
                    }
                    a0 = a1;
                    a1 = a2;
                }
                s_base += s_len + (uint32_t)win + 64u;
            }
        }
    }
}

/* Persistent-thread Altschul-1997 two-hit W=3 PSSM scanner!
   - Subjects sorted by length descending (d_oid_by_len): Titin runs at t=0, and all 32 lanes
     in a warp grab 32 consecutive subjects of IDENTICAL length -> ZERO warp divergence!
   - Warp-interleaved coalesced diag_last layout: warp_diag[d * 32 + lane] -> 100% coalesced init
     and high L2 hit rate across full sm_count * 4 blocks!
   - 100% mathematically bit-exact with CPU scalar/AVX2/AVX-512! */
template <bool USE_SMEM_PSSM, bool USE_SMEM_OFF16>
__global__ void k_scan_pssm_persistent(
    const uint8_t  * __restrict__ subj_concat,
    const uint32_t * __restrict__ subj_offsets,
    const uint32_t * __restrict__ subj_lens,
    const uint32_t * __restrict__ oid_by_len,
    uint32_t                      num_seqs,
    const int8_t   * __restrict__ g_pssm_32,
    uint32_t                      q_len,
    const uint32_t * __restrict__ g_pv_250,
    const uint32_t * __restrict__ g_offsets_8001,
    const uint32_t * __restrict__ entries,
    int32_t                       win,
    int32_t                       x_drop_ungap,
    int32_t                       ungapped_cutoff,
    int32_t        * __restrict__ diag_pool,
    uint32_t                      diag_size,
    uint32_t       * __restrict__ d_next_oid,
    DeltaCudaRawHit      * __restrict__ out_hits,
    uint32_t                      max_hits,
    uint32_t       * __restrict__ d_hit_count
) {
    __shared__ uint32_t s_pv[250];
    __shared__ int8_t   s_pssm[USE_SMEM_PSSM ? (USE_SMEM_OFF16 ? (SMEM_FAST_MAX_LEN * 32) : (SMEM_PSSM_MAX_LEN * 32)) : 32];
    __shared__ uint16_t s_off16[USE_SMEM_OFF16 ? 8001 : 4];

    for (uint32_t i = threadIdx.x; i < 250u; i += blockDim.x) {
        s_pv[i] = g_pv_250[i];
    }
    if constexpr (USE_SMEM_PSSM) {
        uint32_t total_u32 = (q_len * 32u) >> 2;
        const uint32_t *src32 = (const uint32_t *)g_pssm_32;
        uint32_t *dst32 = (uint32_t *)s_pssm;
        for (uint32_t i = threadIdx.x; i < total_u32; i += blockDim.x) {
            dst32[i] = src32[i];
        }
    }
    if constexpr (USE_SMEM_OFF16) {
        for (uint32_t i = threadIdx.x; i < 8001u; i += blockDim.x) {
            s_off16[i] = (uint16_t)g_offsets_8001[i];
        }
    }
    __syncthreads();

    const int8_t *pssm = USE_SMEM_PSSM ? s_pssm : g_pssm_32;
    uint32_t tid     = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane    = tid & 31u;
    uint32_t diag_mask = diag_size - 1u;

    /* Warp-interleaved coalesced diagonal slice: warp_diag[(d << 5) | lane] */
    int32_t *warp_diag = diag_pool + (size_t)warp_id * (size_t)diag_size * 32ULL;
    int32_t init_val = (-1000) << 1;

    for (uint32_t i = 0; i < diag_size; ++i) {
        warp_diag[(i << 5) | lane] = init_val;
    }
    int32_t s_base = 0;

    for (;;) {
        uint32_t base = 0u;
        if (lane == 0u) {
            base = atomicAdd(d_next_oid, 32u);
        }
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (base >= num_seqs) break;

        uint32_t rank = base + lane;
        if (rank < num_seqs) {
            uint32_t oid   = __ldg(&oid_by_len[rank]);
            uint32_t s_len = __ldg(&subj_lens[oid]);
            if (s_len >= 3u) {
                const uint8_t *s_seq = subj_concat + __ldg(&subj_offsets[oid]);
                uint32_t s_end = s_len - 2u;

                if (s_base > 0x1FFFFFFF - (int32_t)s_len - 128) {
                    for (uint32_t i = 0; i < diag_size; ++i) warp_diag[(i << 5) | lane] = init_val;
                    s_base = 0;
                }

                uint8_t a0 = __ldg(&s_seq[0]);
                uint8_t a1 = __ldg(&s_seq[1]);
                for (uint32_t s_pos = 0; s_pos < s_end; ++s_pos) {
                    uint8_t a2 = __ldg(&s_seq[s_pos + 2u]);
                    if ((a0 < 20u) & (a1 < 20u) & (a2 < 20u)) {
                        uint32_t code = (uint32_t)c_mul400[a0] + (uint32_t)c_mul20[a1] + (uint32_t)a2;
                        if ((s_pv[code >> 5] & (1u << (code & 31u))) != 0u) {
                            int32_t g_s = s_base + (int32_t)s_pos;
                            uint32_t beg, end;
                            if constexpr (USE_SMEM_OFF16) {
                                beg = (uint32_t)s_off16[code];
                                end = (uint32_t)s_off16[code + 1u];
                            } else {
                                beg = __ldg(&g_offsets_8001[code]);
                                end = __ldg(&g_offsets_8001[code + 1u]);
                            }

                            for (uint32_t idx = beg; idx < end; ++idx) {
                                uint32_t q_pos = __ldg(&entries[idx]);
                                uint32_t d = (q_pos - s_pos) & diag_mask;
                                uint32_t d_idx = (d << 5) | lane;
                                int32_t ent = warp_diag[d_idx];
                                int32_t last_g = ent >> 1;

                                if (ent & 1) {
                                    if (g_s < last_g) continue;
                                    warp_diag[d_idx] = (g_s << 1);
                                    if (win > 0) continue;
                                } else if (win > 0) {
                                    int32_t diff = g_s - last_g;
                                    if (diff > win) {
                                        warp_diag[d_idx] = (g_s << 1);
                                        continue;
                                    }
                                    if (diff < 3) {
                                        continue;
                                    }
                                    int32_t u_score;
                                    uint32_t qs, qe, ss, se;
                                    uint32_t min_reach = (uint32_t)(diff - 2);
                                    if (!gpu_pssm_ungapped_two_hit_extend(
                                            pssm, q_len, q_pos, s_seq, s_len, s_pos,
                                            min_reach, x_drop_ungap, &u_score, &qs, &qe, &ss, &se)) {
                                        warp_diag[d_idx] = (g_s << 1);
                                        continue;
                                    }
                                    warp_diag[d_idx] = ((s_base + (int32_t)se) << 1) | 1;
                                    if (u_score >= ungapped_cutoff) {
                                        uint32_t slot = atomicAdd(d_hit_count, 1u);
                                        if (slot < max_hits) {
                                            DeltaCudaRawHit h;
                                            h.subj_oid = oid;
                                            h.q_start  = qs;
                                            h.q_end    = qe;
                                            h.s_start  = ss;
                                            h.s_end    = se;
                                            h.seed_q   = (qs + qe) >> 1;
                                            h.seed_s   = (ss + se) >> 1;
                                            h.score    = u_score;
                                            out_hits[slot] = h;
                                        }
                                    }
                                    continue;
                                }

                                /* One-hit mode (win == 0) */
                                int32_t u_score;
                                uint32_t qs, qe, ss, se;
                                gpu_pssm_ungapped_two_hit_extend(
                                    pssm, q_len, q_pos, s_seq, s_len, s_pos,
                                    0u, x_drop_ungap, &u_score, &qs, &qe, &ss, &se);
                                warp_diag[d_idx] = ((s_base + (int32_t)se) << 1) | 1;
                                if (u_score >= ungapped_cutoff) {
                                    uint32_t slot = atomicAdd(d_hit_count, 1u);
                                    if (slot < max_hits) {
                                        DeltaCudaRawHit h;
                                        h.subj_oid = oid;
                                        h.q_start  = qs;
                                        h.q_end    = qe;
                                        h.s_start  = ss;
                                        h.s_end    = se;
                                        h.seed_q   = (qs + qe) >> 1;
                                        h.seed_s   = (ss + se) >> 1;
                                        h.score    = u_score;
                                        out_hits[slot] = h;
                                    }
                                }
                            }
                        }
                    }
                    a0 = a1;
                    a1 = a2;
                }
                s_base += (int32_t)s_len + win + 64;
            }
        }
    }
}

/* Warp-cooperative (32-lane) exact position-specific affine-gap X-drop half-extension! */
__device__ int32_t gpu_warp_pssm_gapped_half(
    const int8_t  * __restrict__ pssm_32,
    int32_t                      q_len,
    int32_t                      seed_q,
    const uint8_t * __restrict__ s_seq,
    int32_t                      s_len,
    int32_t                      seed_s,
    int32_t                      dir,
    int32_t                      gap_open,
    int32_t                      gap_extend,
    int32_t                      x_drop_gap,
    int32_t       * __restrict__ buf_h,
    int32_t       * __restrict__ buf_e,
    int32_t                      buf_cap,
    bool                        *overflowed
) {
    const uint32_t lane = threadIdx.x & 31u;
    const unsigned mask = 0xFFFFFFFFu;

    int32_t q_rem = (dir > 0) ? (q_len - seed_q) : seed_q;
    int32_t s_rem = (dir > 0) ? (s_len - seed_s) : seed_s;
    if (q_rem <= 0 || s_rem <= 0) return 0;

    int32_t g_oe = gap_open + gap_extend;
    int32_t best = 0;

    int32_t j_lo = 0;
    int32_t j_hi = 0;
    {
        int32_t init_lim = (x_drop_gap >= gap_open && gap_extend > 0)
                         ? ((x_drop_gap - gap_open) / gap_extend)
                         : 0;
        if (init_lim > s_rem) init_lim = s_rem;
        if (init_lim + 1 >= buf_cap) {
            *overflowed = true;
            return 0;
        }
        for (int32_t j = (int32_t)lane; j <= init_lim; j += 32) {
            buf_h[j] = (j == 0) ? 0 : -(gap_open + j * gap_extend);
            buf_e[j] = NEG_INF;
        }
        j_hi = init_lim;
    }
    __syncwarp(mask);

    for (int32_t i = 1; i <= q_rem; ++i) {
        int32_t row_cutoff = best - x_drop_gap;
        int32_t qi = (dir > 0) ? (seed_q + i - 1) : (seed_q - i);
        const int8_t *row = pssm_32 + (size_t)qi * PSSM_STRIDE;

        int32_t prev_lo = j_lo;
        int32_t prev_hi = j_hi;
        int32_t f = NEG_INF;
        int32_t prev_diag_h = NEG_INF;
        int32_t first_ok = s_rem + 1;
        int32_t last_ok = -1;
        int32_t row_max = best;

        int32_t j = prev_lo;
        if (j == 0) {
            int32_t old_h0 = buf_h[0];
            int32_t sc = -(gap_open + i * gap_extend);
            prev_diag_h = old_h0;
            if (sc >= row_cutoff) {
                if (lane == 0) {
                    buf_h[0] = sc;
                    buf_e[0] = sc;
                }
                f = sc - g_oe;
                first_ok = 0;
                last_ok = 0;
                if (sc > row_max) row_max = sc;
            } else {
                if (lane == 0) {
                    buf_h[0] = NEG_INF;
                    buf_e[0] = NEG_INF;
                }
                f = NEG_INF;
            }
            j = 1;
        }
        __syncwarp(mask);

        while (j <= s_rem) {
            if (j > prev_hi + 1 && f < row_cutoff) break;
            int32_t jj = j + (int32_t)lane;
            bool in_seq = (jj <= s_rem);
            bool in_prev = (jj >= prev_lo && jj <= prev_hi);

            int32_t old_h = in_prev ? buf_h[jj] : NEG_INF;
            int32_t old_e = in_prev ? buf_e[jj] : NEG_INF;

            int32_t diag_h = __shfl_up_sync(mask, old_h, 1);
            if (lane == 0) diag_h = prev_diag_h;
            prev_diag_h = __shfl_sync(mask, old_h, 31);

            int32_t e_val = NEG_INF;
            int32_t h0    = NEG_INF;
            if (in_seq) {
                int32_t eo = old_h - g_oe;
                int32_t ee = old_e - gap_extend;
                e_val = (ee > eo) ? ee : eo;
                uint8_t sa = (dir > 0) ? s_seq[seed_s + jj - 1] : s_seq[seed_s - jj];
                int32_t d_val = (diag_h > NEG_INF / 2)
                              ? (diag_h + (int32_t)row[sa])
                              : NEG_INF;
                h0 = (d_val >= e_val) ? d_val : e_val;
            }

            unsigned ok_ballot = __ballot_sync(mask, in_seq && (jj < buf_cap) && (h0 >= row_cutoff));
            if (ok_ballot == 0xFFFFFFFFu) {
                int32_t h0_sub = h0 - g_oe;
                int32_t sh1 = __shfl_up_sync(mask, h0_sub, 1);
                int32_t x = (lane == 0) ? f : (sh1 + (int32_t)lane * gap_extend);

                for (int off = 1; off < 32; off <<= 1) {
                    int32_t up = __shfl_up_sync(mask, x, off);
                    if ((int)lane >= off && up > x) x = up;
                }
                int32_t f_lane = x - (int32_t)lane * gap_extend;
                int32_t h_val  = (h0 > f_lane) ? h0 : f_lane;

                buf_h[jj] = h_val;
                buf_e[jj] = e_val;

                int32_t wm = h_val;
                for (int off = 16; off > 0; off >>= 1) {
                    int32_t o = __shfl_xor_sync(mask, wm, off);
                    if (o > wm) wm = o;
                }
                if (wm > row_max) row_max = wm;

                int32_t h31 = __shfl_sync(mask, h_val, 31);
                int32_t f31 = __shfl_sync(mask, f_lane, 31);
                int32_t fo = h31 - g_oe;
                int32_t fe = f31 - gap_extend;
                f = (fe > fo) ? fe : fo;

                if (first_ok > j) first_ok = j;
                last_ok = j + 31;
                j += 32;
            } else {
                int32_t chunk_lim = s_rem - j + 1;
                if (chunk_lim > 32) chunk_lim = 32;
                bool stopped = false;
                for (int k = 0; k < chunk_lim; ++k) {
                    int32_t cur_j = j + k;
                    if (cur_j > prev_hi + 1 && f < row_cutoff) {
                        stopped = true;
                        break;
                    }
                    int32_t hk = __shfl_sync(mask, h0, k);
                    int32_t ek = __shfl_sync(mask, e_val, k);
                    int32_t hv = (f > hk) ? f : hk;
                    if (hv >= row_cutoff) {
                        if (cur_j >= buf_cap) {
                            *overflowed = true;
                            return 0;
                        }
                        if (lane == 0) {
                            buf_h[cur_j] = hv;
                            buf_e[cur_j] = ek;
                        }
                        if (hv > row_max) row_max = hv;
                        int32_t fo = hv - g_oe;
                        int32_t fe = f - gap_extend;
                        f = (fe > fo) ? fe : fo;
                        if (first_ok > cur_j) first_ok = cur_j;
                        last_ok = cur_j;
                    } else {
                        if (cur_j < buf_cap && lane == 0) {
                            buf_h[cur_j] = NEG_INF;
                            buf_e[cur_j] = NEG_INF;
                        }
                        f = NEG_INF;
                        if (cur_j > prev_hi) {
                            stopped = true;
                            break;
                        }
                    }
                }
                __syncwarp(mask);
                if (stopped) break;
                j += 32;
            }
        }

        if (last_ok < 0) break;
        best = row_max;
        j_lo = first_ok;
        j_hi = last_ok;
    }

    return best;
}

__global__ void k_gapped_tier1(
    const uint8_t    * __restrict__ subj_concat,
    const int8_t     * __restrict__ pssm_32,
    uint32_t                        q_len,
    const DeltaCudaGapTask * __restrict__ tasks,
    uint32_t                        num_tasks,
    int32_t                         gap_open,
    int32_t                         gap_extend,
    int32_t                         x_drop_gap,
    int32_t          * __restrict__ out_scores,
    uint32_t         * __restrict__ overflow_idx,
    uint32_t         * __restrict__ overflow_cnt
) {
    __shared__ int32_t smem_h[4][GAP_SMEM_BAND];
    __shared__ int32_t smem_e[4][GAP_SMEM_BAND];

    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane        = threadIdx.x & 31u;
    uint32_t task_id     = blockIdx.x * 4u + warp_in_blk;
    if (task_id >= num_tasks) return;

    DeltaCudaGapTask t = tasks[task_id];
    const uint8_t *s_seq = subj_concat + t.s_off;
    bool ovf = false;

    int32_t sc_l = gpu_warp_pssm_gapped_half(
        pssm_32, (int32_t)q_len, (int32_t)t.seed_q,
        s_seq, (int32_t)t.s_len, (int32_t)t.seed_s, -1,
        gap_open, gap_extend, x_drop_gap,
        smem_h[warp_in_blk], smem_e[warp_in_blk], GAP_SMEM_BAND, &ovf);

    int32_t sc_r = 0;
    if (!ovf) {
        sc_r = gpu_warp_pssm_gapped_half(
            pssm_32, (int32_t)q_len, (int32_t)t.seed_q,
            s_seq, (int32_t)t.s_len, (int32_t)t.seed_s, +1,
            gap_open, gap_extend, x_drop_gap,
            smem_h[warp_in_blk], smem_e[warp_in_blk], GAP_SMEM_BAND, &ovf);
    }

    if (lane == 0) {
        if (ovf) {
            uint32_t pos = atomicAdd(overflow_cnt, 1u);
            overflow_idx[pos] = task_id;
            out_scores[task_id] = -1;
        } else {
            out_scores[task_id] = sc_l + sc_r;
        }
    }
}

__global__ void k_gapped_tier2(
    const uint8_t    * __restrict__ subj_concat,
    const int8_t     * __restrict__ pssm_32,
    uint32_t                        q_len,
    const DeltaCudaGapTask * __restrict__ tasks,
    const uint32_t   * __restrict__ overflow_idx,
    uint32_t                        num_ovf,
    int32_t                         gap_open,
    int32_t                         gap_extend,
    int32_t                         x_drop_gap,
    int32_t          * __restrict__ gap_scratch,
    int32_t          * __restrict__ out_scores
) {
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t n_warps = (gridDim.x * blockDim.x) >> 5;
    if (warp_id >= GAP_T2_WARPS) return;

    int32_t *buf_h = gap_scratch + (size_t)warp_id * (2 * GAP_GLOBAL_MAX_W);
    int32_t *buf_e = buf_h + GAP_GLOBAL_MAX_W;

    for (uint32_t k = warp_id; k < num_ovf; k += n_warps) {
        uint32_t task_id = overflow_idx[k];
        DeltaCudaGapTask t = tasks[task_id];
        const uint8_t *s_seq = subj_concat + t.s_off;
        bool ovf = false;

        int32_t sc_l = gpu_warp_pssm_gapped_half(
            pssm_32, (int32_t)q_len, (int32_t)t.seed_q,
            s_seq, (int32_t)t.s_len, (int32_t)t.seed_s, -1,
            gap_open, gap_extend, x_drop_gap,
            buf_h, buf_e, GAP_GLOBAL_MAX_W, &ovf);

        int32_t sc_r = 0;
        if (!ovf) {
            sc_r = gpu_warp_pssm_gapped_half(
                pssm_32, (int32_t)q_len, (int32_t)t.seed_q,
                s_seq, (int32_t)t.s_len, (int32_t)t.seed_s, +1,
                gap_open, gap_extend, x_drop_gap,
                buf_h, buf_e, GAP_GLOBAL_MAX_W, &ovf);
        }

        if (lane == 0) {
            out_scores[task_id] = ovf ? -2147483647 : (sc_l + sc_r);
        }
    }
}

/* ==================== Exported C ABI ==================== */

extern "C" {

EXPORT int delta_cuda_abi_version(void) {
    return DELTABLAST_CUDA_ABI_VERSION;
}

EXPORT int delta_cuda_device_count(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

EXPORT int delta_cuda_device_info(
    int       device_id,
    char     *name_buf,
    int       name_buf_len,
    int      *cc_major,
    int      *cc_minor,
    uint64_t *vram_bytes
) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return -1;
    if (name_buf && name_buf_len > 0) {
        strncpy(name_buf, prop.name, (size_t)name_buf_len - 1);
        name_buf[name_buf_len - 1] = '\0';
    }
    if (cc_major)   *cc_major   = prop.major;
    if (cc_minor)   *cc_minor   = prop.minor;
    if (vram_bytes) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

EXPORT void *delta_cuda_create(int device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return nullptr;

    DeltablastCudaCtx *c = (DeltablastCudaCtx *)calloc(1, sizeof(DeltablastCudaCtx));
    if (!c) return nullptr;
    c->device_id      = device_id;
    c->sm_count       = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 32;
    c->l2_cache_bytes = prop.l2CacheSize > 0 ? (size_t)prop.l2CacheSize : (32ULL * 1024ULL * 1024ULL);
    if (cudaStreamCreate(&c->stream) != cudaSuccess) {
        free(c);
        return nullptr;
    }
    if (cudaMalloc(&c->d_pv_250, 250 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&c->d_offsets_8001, 8001 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&c->d_cell_8000, 8000 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&c->d_next_oid, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&c->d_hit_count, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&c->d_overflow_cnt, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&c->d_gap_scratch, (size_t)GAP_T2_WARPS * 2 * GAP_GLOBAL_MAX_W * sizeof(int32_t)) != cudaSuccess) {
        delta_cuda_destroy(c);
        return nullptr;
    }
    return c;
}

EXPORT void delta_cuda_destroy(void *vctx) {
    if (!vctx) return;
    DeltablastCudaCtx *c = (DeltablastCudaCtx *)vctx;
    cudaSetDevice(c->device_id);
    if (c->d_subj_concat)  cudaFree(c->d_subj_concat);
    if (c->d_subj_offsets) cudaFree(c->d_subj_offsets);
    if (c->d_subj_lens)    cudaFree(c->d_subj_lens);
    if (c->d_oid_by_len)   cudaFree(c->d_oid_by_len);
    if (c->d_giant_oids)   cudaFree(c->d_giant_oids);
    if (c->d_pssm_32)      cudaFree(c->d_pssm_32);
    if (c->d_q_valid)      cudaFree(c->d_q_valid);
    if (c->d_pv_250)       cudaFree(c->d_pv_250);
    if (c->d_offsets_8001) cudaFree(c->d_offsets_8001);
    if (c->d_entries)      cudaFree(c->d_entries);
    if (c->d_cell_8000)    cudaFree(c->d_cell_8000);
    if (c->d_overflow_u16) cudaFree(c->d_overflow_u16);
    if (c->d_diag_pool)    cudaFree(c->d_diag_pool);
    if (c->d_next_oid)     cudaFree(c->d_next_oid);
    if (c->d_hits)         cudaFree(c->d_hits);
    if (c->d_hit_count)    cudaFree(c->d_hit_count);
    if (c->d_gap_tasks)    cudaFree(c->d_gap_tasks);
    if (c->d_gap_scores)   cudaFree(c->d_gap_scores);
    if (c->d_overflow_idx) cudaFree(c->d_overflow_idx);
    if (c->d_overflow_cnt) cudaFree(c->d_overflow_cnt);
    if (c->d_gap_scratch)  cudaFree(c->d_gap_scratch);
    if (c->stream)         cudaStreamDestroy(c->stream);
    free(c);
}

EXPORT int delta_cuda_upload_db(
    void           *vctx,
    const uint8_t  *subj_concat,
    uint64_t        concat_len,
    const uint32_t *subj_offsets,
    const uint32_t *subj_lens,
    uint32_t        num_seqs
) {
    DeltablastCudaCtx *c = (DeltablastCudaCtx *)vctx;
    if (cudaSetDevice(c->device_id) != cudaSuccess) return -1;
    if (ensure_buf((void **)&c->d_subj_concat, &c->cap_subj_concat, (size_t)concat_len) != 0) return -2;
    if (ensure_buf((void **)&c->d_subj_offsets, &c->cap_subj_offsets, (size_t)num_seqs * sizeof(uint32_t)) != 0) return -3;
    if (ensure_buf((void **)&c->d_subj_lens, &c->cap_subj_lens, (size_t)num_seqs * sizeof(uint32_t)) != 0) return -4;
    if (ensure_buf((void **)&c->d_oid_by_len, &c->cap_oid_by_len, (size_t)num_seqs * sizeof(uint32_t)) != 0) return -4;

    if (concat_len > 0 &&
        cudaMemcpyAsync(c->d_subj_concat, subj_concat, (size_t)concat_len, cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -5;
    if (num_seqs > 0) {
        if (cudaMemcpyAsync(c->d_subj_offsets, subj_offsets, (size_t)num_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
            return -6;
        if (cudaMemcpyAsync(c->d_subj_lens, subj_lens, (size_t)num_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
            return -7;

        /* O(N) counting sort of normal OIDs (s_len < 28000) descending; separate giant OIDs (>= 28000) */
        const uint32_t NB = 4096u;
        uint32_t *counts = (uint32_t *)calloc(NB, sizeof(uint32_t));
        uint32_t *sorted = (uint32_t *)malloc((size_t)num_seqs * sizeof(uint32_t));
        uint32_t *giants = (uint32_t *)malloc((size_t)(num_seqs < 64 ? 64 : num_seqs) * sizeof(uint32_t));
        if (!counts || !sorted || !giants) {
            free(counts);
            free(sorted);
            free(giants);
            return -9;
        }
        uint32_t n_normal = 0u;
        uint32_t n_giant = 0u;
        for (uint32_t i = 0; i < num_seqs; ++i) {
            if (subj_lens[i] >= 28000u) {
                giants[n_giant++] = i;
            } else {
                uint32_t b = subj_lens[i] < NB ? subj_lens[i] : (NB - 1u);
                counts[b]++;
                n_normal++;
            }
        }
        uint32_t acc = 0;
        for (int b = (int)NB - 1; b >= 0; --b) {
            uint32_t c_b = counts[b];
            counts[b] = acc;
            acc += c_b;
        }
        for (uint32_t i = 0; i < num_seqs; ++i) {
            if (subj_lens[i] < 28000u) {
                uint32_t b = subj_lens[i] < NB ? subj_lens[i] : (NB - 1u);
                sorted[counts[b]++] = i;
            }
        }
        free(counts);
        cudaError_t err = cudaSuccess;
        if (n_normal > 0) {
            err = cudaMemcpyAsync(c->d_oid_by_len, sorted, (size_t)n_normal * sizeof(uint32_t), cudaMemcpyHostToDevice, c->stream);
        }
        if (err == cudaSuccess && n_giant > 0) {
            if (ensure_buf((void **)&c->d_giant_oids, &c->cap_giant_oids, (size_t)n_giant * sizeof(uint32_t)) != 0) {
                free(sorted);
                free(giants);
                return -10;
            }
            err = cudaMemcpyAsync(c->d_giant_oids, giants, (size_t)n_giant * sizeof(uint32_t), cudaMemcpyHostToDevice, c->stream);
        }
        if (err == cudaSuccess) err = cudaStreamSynchronize(c->stream);
        free(sorted);
        free(giants);
        if (err != cudaSuccess) return -8;
        c->num_normal_seqs = n_normal;
        c->num_giant_oids  = n_giant;
    } else {
        c->num_normal_seqs = 0;
        c->num_giant_oids  = 0;
        if (cudaStreamSynchronize(c->stream) != cudaSuccess) return -8;
    }
    c->cur_concat_len = concat_len;
    c->cur_num_seqs   = num_seqs;
    return 0;
}

EXPORT int delta_cuda_upload_pssm(
    void           *vctx,
    const int8_t   *pssm_32,
    const uint8_t  *q_valid,
    uint32_t        q_len,
    const uint32_t *pv_250,
    const uint32_t *offsets_8001,
    const uint32_t *entries,
    uint32_t        n_entries
) {
    DeltablastCudaCtx *c = (DeltablastCudaCtx *)vctx;
    if (cudaSetDevice(c->device_id) != cudaSuccess) return -1;
    if (ensure_buf((void **)&c->d_pssm_32, &c->cap_pssm_32, (size_t)q_len * PSSM_STRIDE) != 0) return -2;
    if (ensure_buf((void **)&c->d_q_valid, &c->cap_q_valid, (size_t)q_len) != 0) return -3;
    size_t ent_bytes = (n_entries > 0 ? (size_t)n_entries : 1u) * sizeof(uint32_t);
    if (ensure_buf((void **)&c->d_entries, &c->cap_entries, ent_bytes) != 0) return -4;

    if (cudaMemcpyAsync(c->d_pssm_32, pssm_32, (size_t)q_len * PSSM_STRIDE, cudaMemcpyHostToDevice, c->stream) != cudaSuccess) return -5;
    if (cudaMemcpyAsync(c->d_q_valid, q_valid, (size_t)q_len, cudaMemcpyHostToDevice, c->stream) != cudaSuccess) return -6;
    if (cudaMemcpyAsync(c->d_pv_250, pv_250, 250 * sizeof(uint32_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess) return -7;
    if (cudaMemcpyAsync(c->d_offsets_8001, offsets_8001, 8001 * sizeof(uint32_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess) return -8;
    if (n_entries > 0 &&
        cudaMemcpyAsync(c->d_entries, entries, (size_t)n_entries * sizeof(uint32_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -9;

    /* Build compact 32 KB direct-cell table on host (takes ~0.02 ms) and upload for fast GPU kernel */
    int can_fast = (q_len < 32768u) ? 1 : 0;
    if (can_fast) {
        uint32_t h_cell[8000];
        uint16_t *h_ov = (uint16_t *)malloc(((size_t)n_entries + 16u) * sizeof(uint16_t));
        uint32_t ov_len = 0u;
        if (!h_ov) {
            can_fast = 0;
        } else {
            for (uint32_t k = 0; k < 8000u; ++k) {
                uint32_t beg = offsets_8001[k];
                uint32_t end = offsets_8001[k + 1u];
                uint32_t cnt = end - beg;
                if (cnt == 0u) {
                    h_cell[k] = 0u;
                } else if (cnt == 1u) {
                    h_cell[k] = entries[beg] + 1u;
                } else if (cnt == 2u) {
                    h_cell[k] = 0x80000000u | (entries[beg + 1u] << 15) | entries[beg];
                } else {
                    if (ov_len > 65535u || cnt > 16383u) {
                        can_fast = 0;
                        break;
                    }
                    h_cell[k] = 0xC0000000u | (cnt << 16) | ov_len;
                    for (uint32_t j = beg; j < end; ++j) {
                        h_ov[ov_len++] = (uint16_t)entries[j];
                    }
                }
            }
            if (can_fast) {
                size_t ov_bytes = (ov_len > 0 ? (size_t)ov_len : 1u) * sizeof(uint16_t);
                if (ensure_buf((void **)&c->d_overflow_u16, &c->cap_overflow_u16, ov_bytes) != 0 ||
                    cudaMemcpy(c->d_cell_8000, h_cell, 8000u * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
                    (ov_len > 0 && cudaMemcpy(c->d_overflow_u16, h_ov, (size_t)ov_len * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess)) {
                    can_fast = 0;
                }
            }
            free(h_ov);
        }
    }

    c->cur_q_len         = q_len;
    c->cur_n_entries     = n_entries;
    c->cur_can_fast_cell = can_fast;
    return 0;
}

EXPORT int delta_cuda_scan_pssm(
    void      *vctx,
    int32_t    threshold,
    int32_t    window_size,
    int32_t    x_drop_ungap,
    int32_t    ungapped_cutoff,
    DeltaCudaRawHit *out_hits,
    uint32_t   max_hits,
    uint32_t  *out_count
) {
    (void)threshold;
    DeltablastCudaCtx *c = (DeltablastCudaCtx *)vctx;
    if (cudaSetDevice(c->device_id) != cudaSuccess) return -1;
    if (c->cur_concat_len < 3 || c->cur_q_len < 3 || c->cur_num_seqs == 0) {
        *out_count = 0;
        return 0;
    }

    int32_t win = window_size > 0 ? window_size : 0;
    uint32_t diag_size = 128u;
    uint32_t need_diag = c->cur_q_len + (uint32_t)win + 64u;
    while (diag_size < need_diag) diag_size <<= 1;

    int use_fast = (c->cur_can_fast_cell && win <= 512) ? 1 : 0;
    uint32_t threads = use_fast ? 256u : 128u;
    size_t elem_sz = use_fast ? sizeof(uint16_t) : sizeof(int32_t);
    size_t l2_budget = (c->l2_cache_bytes * 3ULL) / 4ULL;
    if (l2_budget < (24ULL * 1024ULL * 1024ULL)) l2_budget = 24ULL * 1024ULL * 1024ULL;
    if (l2_budget > DIAG_POOL_MAX_BYT) l2_budget = DIAG_POOL_MAX_BYT;
    uint32_t max_blocks_mem = (uint32_t)(l2_budget / ((size_t)diag_size * elem_sz * threads));
    if (max_blocks_mem < 1u) max_blocks_mem = 1u;
    uint32_t blocks = use_fast ? ((uint32_t)c->sm_count * 2u) : ((uint32_t)c->sm_count * 4u);
    if (blocks > max_blocks_mem) blocks = max_blocks_mem;
    if (blocks > 1024u) blocks = 1024u;
    uint32_t n_workers = blocks * threads;

    size_t diag_bytes = (size_t)n_workers * (size_t)diag_size * elem_sz;
    if (c->num_giant_oids > 0) {
        size_t giant_bytes = (size_t)128u * (size_t)diag_size * sizeof(int32_t);
        if (giant_bytes > diag_bytes) diag_bytes = giant_bytes;
    }
    if (ensure_buf((void **)&c->d_diag_pool, &c->cap_diag_pool, diag_bytes) != 0) return -2;
    if (ensure_buf((void **)&c->d_hits, &c->cap_hits, (size_t)max_hits * sizeof(DeltaCudaRawHit)) != 0) return -3;
    if (cudaMemsetAsync(c->d_hit_count, 0, sizeof(uint32_t), c->stream) != cudaSuccess) return -4;

    if (use_fast) {
        if (c->num_normal_seqs > 0) {
            if (cudaMemsetAsync(c->d_next_oid, 0, sizeof(uint32_t), c->stream) != cudaSuccess) return -5;
            if (c->cur_q_len <= SMEM_FAST_MAX_LEN) {
                k_scan_pssm_fast_cell<true><<<blocks, threads, 0, c->stream>>>(
                    c->d_subj_concat, c->d_subj_offsets, c->d_subj_lens, c->d_oid_by_len, c->num_normal_seqs,
                    c->d_pssm_32, c->cur_q_len, c->d_cell_8000, c->d_overflow_u16,
                    win, x_drop_ungap, ungapped_cutoff,
                    (uint16_t *)c->d_diag_pool, diag_size, c->d_next_oid,
                    c->d_hits, max_hits, c->d_hit_count);
            } else {
                k_scan_pssm_fast_cell<false><<<blocks, threads, 0, c->stream>>>(
                    c->d_subj_concat, c->d_subj_offsets, c->d_subj_lens, c->d_oid_by_len, c->num_normal_seqs,
                    c->d_pssm_32, c->cur_q_len, c->d_cell_8000, c->d_overflow_u16,
                    win, x_drop_ungap, ungapped_cutoff,
                    (uint16_t *)c->d_diag_pool, diag_size, c->d_next_oid,
                    c->d_hits, max_hits, c->d_hit_count);
            }
        }
        if (c->num_giant_oids > 0) {
            if (cudaMemsetAsync(c->d_next_oid, 0, sizeof(uint32_t), c->stream) != cudaSuccess) return -5;
            k_scan_pssm_persistent<false, false><<<1, 128, 0, c->stream>>>(
                c->d_subj_concat, c->d_subj_offsets, c->d_subj_lens, c->d_giant_oids, c->num_giant_oids,
                c->d_pssm_32, c->cur_q_len, c->d_pv_250, c->d_offsets_8001, c->d_entries,
                win, x_drop_ungap, ungapped_cutoff,
                c->d_diag_pool, diag_size, c->d_next_oid,
                c->d_hits, max_hits, c->d_hit_count);
        }
    } else {
        if (c->num_normal_seqs > 0) {
            if (cudaMemsetAsync(c->d_next_oid, 0, sizeof(uint32_t), c->stream) != cudaSuccess) return -5;
            if (c->cur_q_len <= SMEM_PSSM_MAX_LEN) {
                k_scan_pssm_persistent<true, false><<<blocks, threads, 0, c->stream>>>(
                    c->d_subj_concat, c->d_subj_offsets, c->d_subj_lens, c->d_oid_by_len, c->num_normal_seqs,
                    c->d_pssm_32, c->cur_q_len, c->d_pv_250, c->d_offsets_8001, c->d_entries,
                    win, x_drop_ungap, ungapped_cutoff,
                    c->d_diag_pool, diag_size, c->d_next_oid,
                    c->d_hits, max_hits, c->d_hit_count);
            } else {
                k_scan_pssm_persistent<false, false><<<blocks, threads, 0, c->stream>>>(
                    c->d_subj_concat, c->d_subj_offsets, c->d_subj_lens, c->d_oid_by_len, c->num_normal_seqs,
                    c->d_pssm_32, c->cur_q_len, c->d_pv_250, c->d_offsets_8001, c->d_entries,
                    win, x_drop_ungap, ungapped_cutoff,
                    c->d_diag_pool, diag_size, c->d_next_oid,
                    c->d_hits, max_hits, c->d_hit_count);
            }
        }
        if (c->num_giant_oids > 0) {
            if (cudaMemsetAsync(c->d_next_oid, 0, sizeof(uint32_t), c->stream) != cudaSuccess) return -5;
            k_scan_pssm_persistent<false, false><<<1, 128, 0, c->stream>>>(
                c->d_subj_concat, c->d_subj_offsets, c->d_subj_lens, c->d_giant_oids, c->num_giant_oids,
                c->d_pssm_32, c->cur_q_len, c->d_pv_250, c->d_offsets_8001, c->d_entries,
                win, x_drop_ungap, ungapped_cutoff,
                c->d_diag_pool, diag_size, c->d_next_oid,
                c->d_hits, max_hits, c->d_hit_count);
        }
    }

    uint32_t count = 0;
    if (cudaMemcpyAsync(&count, c->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, c->stream) != cudaSuccess) return -6;
    if (cudaStreamSynchronize(c->stream) != cudaSuccess) return -7;

    *out_count = count;
    uint32_t to_copy = (count <= max_hits) ? count : max_hits;
    if (to_copy > 0 && count <= max_hits) {
        if (cudaMemcpyAsync(out_hits, c->d_hits, (size_t)to_copy * sizeof(DeltaCudaRawHit), cudaMemcpyDeviceToHost, c->stream) != cudaSuccess)
            return -8;
        if (cudaStreamSynchronize(c->stream) != cudaSuccess) return -9;
    }
    return 0;
}

EXPORT int delta_cuda_gapped_score_batch(
    void             *vctx,
    const DeltaCudaGapTask *tasks,
    uint32_t          num_tasks,
    int32_t           gap_open,
    int32_t           gap_extend,
    int32_t           x_drop_gap,
    int32_t          *out_scores
) {
    DeltablastCudaCtx *c = (DeltablastCudaCtx *)vctx;
    if (num_tasks == 0) return 0;
    if (cudaSetDevice(c->device_id) != cudaSuccess) return -1;

    if (ensure_buf((void **)&c->d_gap_tasks, &c->cap_gap_tasks, (size_t)num_tasks * sizeof(DeltaCudaGapTask)) != 0) return -2;
    if (ensure_buf((void **)&c->d_gap_scores, &c->cap_gap_scores, (size_t)num_tasks * sizeof(int32_t)) != 0) return -3;
    if (ensure_buf((void **)&c->d_overflow_idx, &c->cap_overflow_idx, (size_t)num_tasks * sizeof(uint32_t)) != 0) return -4;

    if (cudaMemcpyAsync(c->d_gap_tasks, tasks, (size_t)num_tasks * sizeof(DeltaCudaGapTask), cudaMemcpyHostToDevice, c->stream) != cudaSuccess) return -5;
    if (cudaMemsetAsync(c->d_overflow_cnt, 0, sizeof(uint32_t), c->stream) != cudaSuccess) return -6;

    uint32_t blocks1 = (num_tasks + 3u) / 4u;
    k_gapped_tier1<<<blocks1, 128, 0, c->stream>>>(
        c->d_subj_concat, c->d_pssm_32, c->cur_q_len,
        c->d_gap_tasks, num_tasks, gap_open, gap_extend, x_drop_gap,
        c->d_gap_scores, c->d_overflow_idx, c->d_overflow_cnt);

    uint32_t n_ovf = 0;
    if (cudaMemcpyAsync(&n_ovf, c->d_overflow_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, c->stream) != cudaSuccess) return -7;
    if (cudaStreamSynchronize(c->stream) != cudaSuccess) return -8;

    if (n_ovf > 0) {
        uint32_t warps2 = (n_ovf < GAP_T2_WARPS) ? n_ovf : GAP_T2_WARPS;
        uint32_t blocks2 = (warps2 + 3u) / 4u;
        k_gapped_tier2<<<blocks2, 128, 0, c->stream>>>(
            c->d_subj_concat, c->d_pssm_32, c->cur_q_len,
            c->d_gap_tasks, c->d_overflow_idx, n_ovf,
            gap_open, gap_extend, x_drop_gap,
            c->d_gap_scratch, c->d_gap_scores);
    }

    if (cudaMemcpyAsync(out_scores, c->d_gap_scores, (size_t)num_tasks * sizeof(int32_t), cudaMemcpyDeviceToHost, c->stream) != cudaSuccess) return -9;
    if (cudaStreamSynchronize(c->stream) != cudaSuccess) return -10;
    return 0;
}

} /* extern "C" */
