// Clean-room CUDA 13 / CUDA 12 GPU backend for windowmasker-fast:
//   - Pass 1 (-mk_counts): tiled canonical n-mer counting + GPU histogram + exact sorted compaction
//   - Pass 2 (-ustat):     shared-memory prefix-sum tiled repeat masking with associative-monoid output
//   - Optional (-dust):    exact Morgulis et al. (2006) GPU tiled SDUST

#include "../include/windowmasker_fast_cuda.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define EXPORT __attribute__((visibility("default")))

namespace {

__constant__ uint8_t c_strict_lut[256];
__constant__ uint8_t c_dust_lut[256];
static bool g_luts_init = false;

static void init_luts() {
    if (g_luts_init) return;
    uint8_t strict[256];
    uint8_t dust[256];
    for (int i = 0; i < 256; ++i) {
        strict[i] = 4;
        dust[i] = 0;
    }
    strict[(uint8_t)'A'] = strict[(uint8_t)'a'] = 0;
    strict[(uint8_t)'C'] = strict[(uint8_t)'c'] = 1;
    strict[(uint8_t)'G'] = strict[(uint8_t)'g'] = 2;
    strict[(uint8_t)'T'] = strict[(uint8_t)'t'] = 3;

    dust[(uint8_t)'C'] = dust[(uint8_t)'c'] = 1;
    dust[(uint8_t)'G'] = dust[(uint8_t)'g'] = 2;
    dust[(uint8_t)'T'] = dust[(uint8_t)'t'] = 3;
    dust[(uint8_t)'U'] = dust[(uint8_t)'u'] = 3;
    dust[(uint8_t)'N'] = dust[(uint8_t)'n'] = 4;
    dust[(uint8_t)'-'] = 4;

    cudaMemcpyToSymbol(c_strict_lut, strict, 256);
    cudaMemcpyToSymbol(c_dust_lut, dust, 256);
    g_luts_init = true;
}

__device__ __forceinline__ uint32_t dev_revcomp(uint32_t x, uint32_t unit_len) {
    x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4) | ((x >> 4) & 0x0F0F0F0Fu);
    x = ((x & 0x00FF00FFu) << 8) | ((x >> 8) & 0x00FF00FFu);
    x = (x << 16) | (x >> 16);
    return (~x) >> (32u - 2u * unit_len);
}

struct TileDesc {
    uint64_t seq_off;
    uint32_t seq_id;
    uint32_t start;
    uint32_t count; // number of unit starts (Pass 1) or window starts (Pass 2)
};

// Persistent GPU scratch buffer pool (freed cleanly in wm_cuda_cleanup)
struct GpuPool {
    uint8_t *d_seq = nullptr;
    size_t seq_cap = 0;

    TileDesc *d_tiles = nullptr;
    size_t tiles_cap = 0;

    uint32_t *d_counts = nullptr;
    size_t counts_cap = 0;

    unsigned long long *d_hist = nullptr; // 502 u64s: [0..=500] hist, [501] ecodes

    uint32_t *d_chunk_cnt = nullptr;
    uint32_t *d_chunk_off = nullptr;
    size_t chunks_cap = 0;

    uint32_t *d_out_codes = nullptr;
    uint32_t *d_out_vals = nullptr;
    size_t entries_cap = 0;

    uint16_t *d_scores = nullptr;
    size_t scores_cap = 0;

    WmCudaComp *d_comps = nullptr;
    size_t comps_cap = 0;
    uint32_t *d_comp_cnt = nullptr;

    // Dust buffers
    uint64_t *d_seq_off = nullptr;
    uint32_t *d_seq_len = nullptr;
    size_t nseq_cap = 0;

    uint32_t *d_dtile_sid = nullptr;
    uint32_t *d_dtile_st = nullptr;
    uint32_t *d_dtile_en = nullptr;
    size_t dtiles_cap = 0;

    uint32_t *d_hit_sid = nullptr;
    uint32_t *d_hit_from = nullptr;
    uint32_t *d_hit_to = nullptr;
    size_t hits_cap = 0;
    uint32_t *d_hit_cnt = nullptr;

    template <typename T>
    static bool ensure_buf(T **ptr, size_t *cap, size_t need) {
        if (need == 0) need = 1;
        if (*cap >= need && *ptr != nullptr) return true;
        if (*ptr) {
            cudaFree(*ptr);
            *ptr = nullptr;
            *cap = 0;
        }
        size_t alloc_n = need;
        if (cudaMalloc((void **)ptr, alloc_n * sizeof(T)) != cudaSuccess) {
            return false;
        }
        *cap = alloc_n;
        return true;
    }

    void free_all() {
        if (d_seq) cudaFree(d_seq);
        if (d_tiles) cudaFree(d_tiles);
        if (d_counts) cudaFree(d_counts);
        if (d_hist) cudaFree(d_hist);
        if (d_chunk_cnt) cudaFree(d_chunk_cnt);
        if (d_chunk_off) cudaFree(d_chunk_off);
        if (d_out_codes) cudaFree(d_out_codes);
        if (d_out_vals) cudaFree(d_out_vals);
        if (d_scores) cudaFree(d_scores);
        if (d_comps) cudaFree(d_comps);
        if (d_comp_cnt) cudaFree(d_comp_cnt);
        if (d_seq_off) cudaFree(d_seq_off);
        if (d_seq_len) cudaFree(d_seq_len);
        if (d_dtile_sid) cudaFree(d_dtile_sid);
        if (d_dtile_st) cudaFree(d_dtile_st);
        if (d_dtile_en) cudaFree(d_dtile_en);
        if (d_hit_sid) cudaFree(d_hit_sid);
        if (d_hit_from) cudaFree(d_hit_from);
        if (d_hit_to) cudaFree(d_hit_to);
        if (d_hit_cnt) cudaFree(d_hit_cnt);
        *this = GpuPool{};
    }
};

static GpuPool g_pool;

// ==================== PASS 1 KERNELS (-mk_counts) ====================

static constexpr uint32_t P1_TILE_ST = 4096u;

__global__ void k_count_canonical_tiles(
    const uint8_t *flat_ascii,
    const TileDesc *tiles,
    uint32_t n_tiles,
    uint32_t unit_len,
    uint32_t *d_counts
) {
    uint32_t bid = blockIdx.x;
    if (bid >= n_tiles) return;

    __shared__ uint8_t s_dna[P1_TILE_ST + 32];
    TileDesc td = tiles[bid];
    uint32_t slice_len = td.count + unit_len - 1u;
    const uint8_t *src = flat_ascii + td.seq_off + td.start;

    for (uint32_t i = threadIdx.x; i < slice_len; i += blockDim.x) {
        s_dna[i] = c_strict_lut[src[i]];
    }
    __syncthreads();

    // 256 threads x 16 starts = 4096 starts per block
    uint32_t my_start = threadIdx.x * 16u;
    if (my_start >= td.count) return;
    uint32_t my_end = my_start + 16u;
    if (my_end > td.count) my_end = td.count;

    uint32_t mask = (unit_len == 16u) ? 0xFFFFFFFFu : ((1u << (2u * unit_len)) - 1u);
    uint32_t shift = 2u * (unit_len - 1u);

    uint32_t u = 0u;
    uint32_t rc = 0u;
    uint32_t valid = 0u;
    uint32_t prev_c = 0u;
    uint32_t run_len = 0u;

    uint32_t pos_end = my_end + unit_len - 1u;
    for (uint32_t p = my_start; p < pos_end; ++p) {
        uint8_t b = s_dna[p];
        if (b >= 4u) {
            valid = 0u;
            u = 0u;
            rc = 0u;
        } else {
            u = ((u << 2) | (uint32_t)b) & mask;
            rc = (rc >> 2) | (((uint32_t)b ^ 3u) << shift);
            valid++;
            if (valid >= unit_len) {
                uint32_t c = (u < rc) ? u : rc;
                if (run_len > 0u && c == prev_c) {
                    run_len++;
                } else {
                    if (run_len > 0u) atomicAdd(&d_counts[prev_c], run_len);
                    prev_c = c;
                    run_len = 1u;
                }
            }
        }
    }
    if (run_len > 0u) {
        atomicAdd(&d_counts[prev_c], run_len);
    }
}

__global__ void k_build_hist(
    const uint32_t *d_counts,
    uint32_t table_size,
    uint32_t unit_len,
    unsigned long long *d_hist
) {
    __shared__ uint32_t s_hist[501];
    __shared__ unsigned long long s_ecodes;

    for (uint32_t i = threadIdx.x; i <= 500u; i += blockDim.x) {
        s_hist[i] = 0u;
    }
    if (threadIdx.x == 0) s_ecodes = 0ULL;
    __syncthreads();

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t c = idx; c < table_size; c += stride) {
        uint32_t raw = d_counts[c];
        if (raw == 0u) continue;
        uint32_t rc = dev_revcomp(c, unit_len);
        bool is_pal = (c == rc);
        uint32_t cnt = is_pal ? (raw * 2u) : raw;
        uint32_t w = is_pal ? 1u : 2u;
        uint32_t bin = (cnt < 500u) ? cnt : 500u;
        atomicAdd(&s_hist[bin], w);
        atomicAdd(&s_ecodes, (unsigned long long)w);
    }
    __syncthreads();

    for (uint32_t i = threadIdx.x; i <= 500u; i += blockDim.x) {
        uint32_t v = s_hist[i];
        if (v > 0u) atomicAdd(&d_hist[i], (unsigned long long)v);
    }
    if (threadIdx.x == 0 && s_ecodes > 0ULL) {
        atomicAdd(&d_hist[501], s_ecodes);
    }
}

static constexpr uint32_t P1_CHUNK = 16384u;

__global__ void k_count_chunks(
    const uint32_t *d_counts,
    uint32_t table_size,
    uint32_t unit_len,
    uint32_t store_low,
    uint32_t *d_chunk_cnt
) {
    __shared__ uint32_t s_cnt[256];
    uint32_t bid = blockIdx.x;
    uint32_t base = bid * P1_CHUNK;
    uint32_t my_base = base + threadIdx.x * 64u;
    uint32_t my_end = my_base + 64u;
    if (my_end > table_size) my_end = table_size;

    uint32_t cnt = 0u;
    for (uint32_t c = my_base; c < my_end; ++c) {
        uint32_t raw = d_counts[c];
        if (raw == 0u) continue;
        uint32_t eff = (c == dev_revcomp(c, unit_len)) ? (raw * 2u) : raw;
        if (eff >= store_low) cnt++;
    }
    s_cnt[threadIdx.x] = cnt;
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t sum = 0u;
        for (int i = 0; i < 256; ++i) sum += s_cnt[i];
        d_chunk_cnt[bid] = sum;
    }
}

__global__ void k_compact_chunks(
    const uint32_t *d_counts,
    uint32_t table_size,
    uint32_t unit_len,
    uint32_t store_low,
    uint32_t store_high,
    const uint32_t *d_chunk_off,
    uint32_t *d_out_codes,
    uint32_t *d_out_vals
) {
    __shared__ uint32_t s_tcnt[256];
    __shared__ uint32_t s_toff[256];

    uint32_t bid = blockIdx.x;
    uint32_t base = bid * P1_CHUNK;
    uint32_t my_base = base + threadIdx.x * 64u;
    uint32_t my_end = my_base + 64u;
    if (my_end > table_size) my_end = table_size;

    uint32_t cnt = 0u;
    for (uint32_t c = my_base; c < my_end; ++c) {
        uint32_t raw = d_counts[c];
        if (raw == 0u) continue;
        uint32_t eff = (c == dev_revcomp(c, unit_len)) ? (raw * 2u) : raw;
        if (eff >= store_low) cnt++;
    }
    s_tcnt[threadIdx.x] = cnt;
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t acc = d_chunk_off[bid];
        for (int i = 0; i < 256; ++i) {
            s_toff[i] = acc;
            acc += s_tcnt[i];
        }
    }
    __syncthreads();

    if (cnt == 0u) return;
    uint32_t out_p = s_toff[threadIdx.x];
    for (uint32_t c = my_base; c < my_end; ++c) {
        uint32_t raw = d_counts[c];
        if (raw == 0u) continue;
        uint32_t eff = (c == dev_revcomp(c, unit_len)) ? (raw * 2u) : raw;
        if (eff >= store_low) {
            d_out_codes[out_p] = c;
            d_out_vals[out_p] = (eff > store_high) ? store_high : eff;
            out_p++;
        }
    }
}

// ==================== PASS 2 KERNEL (-ustat) ====================

static constexpr uint32_t P2_TILE_W = 2048u;
static constexpr uint32_t P2_MAX_WIN = 128u;
static constexpr uint32_t P2_MAX_SLICE = P2_TILE_W + P2_MAX_WIN; // 2176

__global__ void k_wm_mask_tiles(
    const uint8_t *flat_ascii,
    const TileDesc *tiles,
    uint32_t n_tiles,
    uint32_t unit_len,
    uint32_t win_len,
    uint32_t k_units,
    uint32_t ext_sum,
    uint32_t thr_sum,
    const uint16_t *d_scores,
    WmCudaComp *d_out_comps,
    uint32_t out_cap,
    uint32_t *d_comp_cnt
) {
    uint32_t bid = blockIdx.x;
    if (bid >= n_tiles) return;

    __shared__ uint8_t  s_dna[P2_MAX_SLICE + 4];
    __shared__ uint32_t s_sc_pref[P2_MAX_SLICE + 4];
    __shared__ uint16_t s_bad_pref[P2_MAX_SLICE + 4];
    __shared__ uint32_t s_blk_sc[256];
    __shared__ uint16_t s_blk_bad[256];
    __shared__ uint32_t s_ext_bits[P2_TILE_W / 32u];
    __shared__ uint32_t s_trig_bits[P2_TILE_W / 32u];

    TileDesc td = tiles[bid];
    uint32_t tile_w = td.count;
    uint32_t slice_len = tile_w + win_len - 1u;
    uint32_t tile_u = tile_w + k_units - 1u;
    const uint8_t *src = flat_ascii + td.seq_off + td.start;

    for (uint32_t i = threadIdx.x; i < slice_len; i += blockDim.x) {
        s_dna[i] = c_strict_lut[src[i]];
    }
    __syncthreads();

    // Per-thread local prefix sums over 9 contiguous positions (256 * 9 = 2304 >= 2176)
    uint32_t p_start = threadIdx.x * 9u;
    uint32_t p_end = p_start + 9u;
    if (p_end > slice_len) p_end = slice_len;

    uint32_t my_sc = 0u;
    uint16_t my_bad = 0u;
    for (uint32_t p = p_start; p < p_end; ++p) {
        if (s_dna[p] >= 4u) my_bad++;
        s_bad_pref[p + 1u] = my_bad;

        if (p < tile_u) {
            uint32_t u = 0u;
            bool ok = true;
            for (uint32_t j = 0u; j < unit_len; ++j) {
                uint8_t b = s_dna[p + j];
                if (b >= 4u) {
                    ok = false;
                    break;
                }
                u = (u << 2) | (uint32_t)b;
            }
            if (ok) my_sc += (uint32_t)d_scores[u];
            s_sc_pref[p + 1u] = my_sc;
        }
    }
    s_blk_sc[threadIdx.x] = my_sc;
    s_blk_bad[threadIdx.x] = my_bad;
    __syncthreads();

    if (threadIdx.x == 0) {
        s_sc_pref[0] = 0u;
        s_bad_pref[0] = 0u;
        uint32_t acc_sc = 0u;
        uint16_t acc_bad = 0u;
        for (int i = 0; i < 256; ++i) {
            uint32_t vs = s_blk_sc[i];
            uint16_t vb = s_blk_bad[i];
            s_blk_sc[i] = acc_sc;
            s_blk_bad[i] = acc_bad;
            acc_sc += vs;
            acc_bad += vb;
        }
    }
    __syncthreads();

    uint32_t off_sc = s_blk_sc[threadIdx.x];
    uint16_t off_bad = s_blk_bad[threadIdx.x];
    for (uint32_t p = p_start; p < p_end; ++p) {
        s_bad_pref[p + 1u] = (uint16_t)(s_bad_pref[p + 1u] + off_bad);
        if (p < tile_u) {
            s_sc_pref[p + 1u] += off_sc;
        }
    }
    __syncthreads();

    // Classify all 2048 windows via warp ballot (8 warps x 8 iterations = 64 words)
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t it = 0u; it < 8u; ++it) {
        uint32_t w_word = warp_id + it * 8u;
        uint32_t w = w_word * 32u + lane;
        bool valid = (w < tile_w) && (s_bad_pref[w + win_len] == s_bad_pref[w]);
        uint32_t wsum = valid ? (s_sc_pref[w + k_units] - s_sc_pref[w]) : 0u;
        bool is_trig = valid && (wsum >= thr_sum);
        bool is_ext = valid && (is_trig || wsum >= ext_sum);
        uint32_t eb = __ballot_sync(0xFFFFFFFFu, is_ext);
        uint32_t tb = __ballot_sync(0xFFFFFFFFu, is_trig);
        if (lane == 0u) {
            s_ext_bits[w_word] = eb;
            s_trig_bits[w_word] = tb;
        }
    }
    __syncthreads();

    if (threadIdx.x != 0) return;

    // Thread 0 extracts exact associative-monoid ExtComp records from 64 bitmask words
    uint32_t n_words = (tile_w + 31u) >> 5;
    uint32_t tile_first_ws = td.start;
    uint32_t next_tile_ws = td.start + tile_w;

    bool active = false;
    WmCudaComp cur{};
    cur.seq_id = td.seq_id;

    auto emit_if_needed = [&](const WmCudaComp &c) {
        bool has_trig = (c.trig_start != 0xFFFFFFFFu);
        bool touches_left = (c.ext_start == tile_first_ws);
        bool touches_right = (c.ext_end + 1u >= next_tile_ws);
        if (has_trig || touches_left || touches_right) {
            uint32_t slot = atomicAdd(d_comp_cnt, 1u);
            if (slot < out_cap) {
                d_out_comps[slot] = c;
            }
        }
    };

    for (uint32_t ww = 0u; ww < n_words; ++ww) {
        uint32_t eb = s_ext_bits[ww];
        if (eb == 0u) {
            if (active) {
                uint32_t grp_ws = td.start + (ww << 5);
                if (grp_ws > cur.ext_end + 1u) {
                    emit_if_needed(cur);
                    active = false;
                }
            }
            continue;
        }
        uint32_t tb = s_trig_bits[ww];
        uint32_t base_ws = td.start + (ww << 5);
        while (eb != 0u) {
            uint32_t bit = (uint32_t)(__ffs((int)eb) - 1);
            eb &= eb - 1u;
            uint32_t ws = base_ws + bit;
            uint32_t we = ws + win_len - 1u;
            bool is_trig = ((tb >> bit) & 1u) != 0u;
            if (active && ws <= cur.ext_end + 1u) {
                if (we > cur.ext_end) cur.ext_end = we;
            } else {
                if (active) emit_if_needed(cur);
                active = true;
                cur.seq_id = td.seq_id;
                cur.ext_start = ws;
                cur.ext_end = we;
                cur.trig_start = 0xFFFFFFFFu;
                cur.trig_end = 0u;
            }
            if (is_trig) {
                if (cur.trig_start == 0xFFFFFFFFu) cur.trig_start = ws;
                cur.trig_end = we;
            }
        }
    }
    if (active) {
        emit_if_needed(cur);
    }
}

// ==================== OPTIONAL SDUST GPU KERNEL (-dust true) ====================

struct GpuPerfect {
    uint32_t start;
    uint32_t finish;
    uint32_t r;
    uint32_t l;
};

__device__ __forceinline__ uint8_t gpu_triplet_at(const uint8_t *seq, uint32_t idx) {
    uint8_t b0 = c_dust_lut[seq[idx]];
    uint8_t b1 = c_dust_lut[seq[idx + 1]];
    uint8_t b2 = c_dust_lut[seq[idx + 2]];
    return (uint8_t)((b0 << 4) | (b1 << 2) | b2);
}

__global__ void k_dust_tiles(
    const uint8_t *flat_ascii,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    const uint32_t *tile_sid,
    const uint32_t *tile_start,
    const uint32_t *tile_end,
    uint32_t num_tiles,
    uint32_t window,
    uint32_t level,
    uint32_t r_min,
    uint32_t *out_sid,
    uint32_t *out_from,
    uint32_t *out_to,
    uint32_t max_hits,
    uint32_t *d_hit_count
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_tiles) return;

    uint32_t sid = tile_sid[tid];
    uint32_t emit_start = tile_start[tid];
    uint32_t emit_end = tile_end[tid];
    uint32_t seq_len = seq_lens[sid];
    if (seq_len < 3u || emit_start >= emit_end) return;

    const uint8_t *seq = flat_ascii + seq_offsets[sid];
    uint32_t n_tri = seq_len - 2u;
    uint32_t w_tri = window - 2u;

    uint32_t run_start = (emit_start > w_tri) ? (emit_start - w_tri) : 0u;
    uint32_t run_end = emit_end + w_tri;
    if (run_end > n_tri) run_end = n_tri;

    uint16_t c_w[64];
    uint16_t c_v[64];
    for (int k = 0; k < 64; ++k) { c_w[k] = 0; c_v[k] = 0; }
    uint32_t r_w = 0, r_v = 0;
    uint32_t w_start = run_start;
    uint32_t l_pos = run_start;

    uint8_t tri_ring[128];
    GpuPerfect p_list[128];
    GpuPerfect p_scratch[128];
    p_list[0] = GpuPerfect{0u, 0u, 0u, 0u};
    int p_len = 0;

    auto save_at = [&](uint32_t target_start) {
        if (p_len > 0 && p_list[p_len - 1].start == target_start) {
            uint32_t max_fin = p_list[p_len - 1].finish;
            p_len--;
            while (p_len > 0 && p_list[p_len - 1].start == target_start) {
                if (p_list[p_len - 1].finish > max_fin) max_fin = p_list[p_len - 1].finish;
                p_len--;
            }
            if (target_start >= emit_start && target_start < emit_end) {
                uint32_t slot = atomicAdd(d_hit_count, 1u);
                if (slot < max_hits) {
                    out_sid[slot] = sid;
                    out_from[slot] = target_start;
                    out_to[slot] = max_fin + 2u;
                }
            }
        }
    };

    for (uint32_t t = run_start; t < run_end; ++t) {
        if (t - w_start >= w_tri) {
            save_at(w_start);
            uint8_t old_tri = tri_ring[w_start & 127u];
            uint16_t cw = c_w[old_tri] - 1;
            c_w[old_tri] = cw;
            r_w -= (uint32_t)cw;
            if (l_pos == w_start) {
                uint16_t cv = c_v[old_tri] - 1;
                c_v[old_tri] = cv;
                r_v -= (uint32_t)cv;
                l_pos++;
            }
            w_start++;
        }

        uint8_t cur = gpu_triplet_at(seq, t);
        tri_ring[t & 127u] = cur;

        uint16_t prev_cw = c_w[cur];
        r_w += (uint32_t)prev_cw;
        c_w[cur] = prev_cw + 1;

        uint16_t prev_cv = c_v[cur];
        r_v += (uint32_t)prev_cv;
        c_v[cur] = prev_cv + 1;

        while (r_v >= r_min && l_pos <= t) {
            uint8_t rem = tri_ring[l_pos & 127u];
            uint16_t cv = c_v[rem] - 1;
            c_v[rem] = cv;
            r_v -= (uint32_t)cv;
            l_pos++;
        }

        if (prev_cw == 0 || l_pos <= w_start) continue;
        uint32_t min_l = t - (l_pos - 1u);
        if (10u * r_w <= level * min_l) continue;

        uint16_t cc[64];
        for (int k = 0; k < 64; ++k) cc[k] = c_v[k];
        uint32_t r = r_v;

        int p_idx = 0;
        uint32_t max_r = level;
        uint32_t max_l = 10u;

        while (p_idx < p_len && p_list[p_idx].start >= l_pos) {
            GpuPerfect p = p_list[p_idx];
            if ((uint64_t)p.r * (uint64_t)max_l > (uint64_t)max_r * (uint64_t)p.l) {
                max_r = p.r;
                max_l = p.l;
            }
            p_idx++;
        }

        int s_len = 0;
        int prev_emit = 0;
        bool inserted = false;

        uint32_t j = l_pos;
        while (j > w_start) {
            j--;
            uint8_t tj = tri_ring[j & 127u];
            uint16_t c = cc[tj];
            r += (uint32_t)c;
            cc[tj] = c + 1;

            while (p_idx < p_len && p_list[p_idx].start >= j) {
                GpuPerfect p = p_list[p_idx];
                if ((uint64_t)p.r * (uint64_t)max_l > (uint64_t)max_r * (uint64_t)p.l) {
                    max_r = p.r;
                    max_l = p.l;
                }
                p_idx++;
            }

            uint32_t l = t - j;
            uint64_t lhs = (uint64_t)r * (uint64_t)max_l;
            uint64_t rhs = (uint64_t)max_r * (uint64_t)l;
            bool is_perf = (max_l == 10u && max_r == level) ? (lhs > rhs) : (lhs >= rhs);
            if (is_perf) {
                max_r = r;
                max_l = l;
                int copy_end = p_idx;
                while (copy_end > prev_emit && p_list[copy_end - 1].start == j) {
                    copy_end--;
                }
                for (int q = prev_emit; q < copy_end; ++q) p_scratch[s_len++] = p_list[q];
                p_scratch[s_len++] = GpuPerfect{j, t, r, l};
                prev_emit = p_idx;
                inserted = true;
            }
        }

        if (inserted) {
            for (int q = prev_emit; q < p_len; ++q) p_scratch[s_len++] = p_list[q];
            for (int q = 0; q < s_len; ++q) p_list[q] = p_scratch[q];
            p_len = s_len;
        }
    }

    while (p_len > 0) {
        save_at(p_list[p_len - 1].start);
    }
}

static void host_compute_thresholds(
    const uint64_t *hist,
    uint64_t ecodes,
    uint32_t *t_low,
    uint32_t *t_ext,
    uint32_t *t_thr,
    uint32_t *t_high
) {
    if (ecodes == 0) {
        *t_low = *t_ext = *t_thr = *t_high = 1u;
        return;
    }
    uint32_t tl = 0, te = 0, tt = 0, th = 0;
    uint64_t cum = 0;
    double inv = 100.0 / (double)ecodes;
    for (uint32_t i = 1u; i <= 500u; ++i) {
        cum += hist[i];
        double pct = (double)cum * inv;
        if (tl == 0 && pct >= 90.0) tl = i;
        if (te == 0 && pct >= 99.0) te = i;
        if (tt == 0 && pct >= 99.5) tt = i;
        if (th == 0 && pct >= 99.8) { th = i; break; }
    }
    if (tl == 0) tl = 500u;
    if (te == 0) te = 500u;
    if (tt == 0) tt = 500u;
    if (th == 0) th = 500u;
    *t_low = tl;
    *t_ext = te;
    *t_thr = tt;
    *t_high = th;
}

} // namespace

extern "C" {

EXPORT int wm_cuda_probe(
    int *dev_count,
    char *name_buf,
    size_t name_cap,
    int *cc_major,
    int *cc_minor
) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        if (dev_count) *dev_count = 0;
        return WM_CUDA_ERR_NO_DEV;
    }
    if (dev_count) *dev_count = count;
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) return WM_CUDA_ERR_RUNTIME;
    if (name_buf && name_cap > 0) {
        snprintf(name_buf, name_cap, "%s", prop.name);
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return WM_CUDA_OK;
}

EXPORT const char *wm_cuda_flavor(void) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    return "cuda13";
#elif defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    return "cuda12";
#else
    return "cuda";
#endif
}

EXPORT int wm_cuda_mk_counts(
    const uint8_t *flat_ascii,
    size_t total_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t n_seqs,
    uint32_t unit_len,
    uint32_t user_t_low,
    uint32_t user_t_high,
    uint64_t *out_hist_501,
    uint64_t *out_ecodes,
    uint32_t *out_t_low,
    uint32_t *out_t_extend,
    uint32_t *out_t_thres,
    uint32_t *out_t_high,
    uint32_t *out_codes,
    uint32_t *out_counts,
    uint32_t out_cap,
    uint32_t *out_n_entries
) {
    if (unit_len == 0u || unit_len > 13u) {
        return WM_CUDA_ERR_UNSUPP;
    }
    init_luts();

    uint32_t table_size = 1u << (2u * unit_len);
    std::vector<TileDesc> h_tiles;
    h_tiles.reserve((total_len / P1_TILE_ST) + n_seqs + 1u);
    for (uint32_t s = 0u; s < n_seqs; ++s) {
        uint32_t slen = seq_lens[s];
        if (slen < unit_len) continue;
        uint32_t n_st = slen - unit_len + 1u;
        uint64_t off = seq_offsets[s];
        for (uint32_t st = 0u; st < n_st; st += P1_TILE_ST) {
            uint32_t cnt = n_st - st;
            if (cnt > P1_TILE_ST) cnt = P1_TILE_ST;
            h_tiles.push_back(TileDesc{off, s, st, cnt});
        }
    }

    if (h_tiles.empty()) {
        memset(out_hist_501, 0, 501 * sizeof(uint64_t));
        *out_ecodes = 0;
        *out_t_low = *out_t_extend = *out_t_thres = *out_t_high = 1u;
        *out_n_entries = 0u;
        return WM_CUDA_OK;
    }

    uint32_t n_chunks = (table_size + P1_CHUNK - 1u) / P1_CHUNK;
    if (!GpuPool::ensure_buf(&g_pool.d_seq, &g_pool.seq_cap, total_len) ||
        !GpuPool::ensure_buf(&g_pool.d_tiles, &g_pool.tiles_cap, h_tiles.size()) ||
        !GpuPool::ensure_buf(&g_pool.d_counts, &g_pool.counts_cap, table_size) ||
        !GpuPool::ensure_buf(&g_pool.d_chunk_cnt, &g_pool.chunks_cap, n_chunks)) {
        return WM_CUDA_ERR_RUNTIME;
    }
    if (!g_pool.d_chunk_off || g_pool.chunks_cap < n_chunks) {
        if (g_pool.d_chunk_off) cudaFree(g_pool.d_chunk_off);
        if (cudaMalloc((void **)&g_pool.d_chunk_off, g_pool.chunks_cap * sizeof(uint32_t)) != cudaSuccess) {
            g_pool.d_chunk_off = nullptr;
            return WM_CUDA_ERR_RUNTIME;
        }
    }
    if (!g_pool.d_hist) {
        if (cudaMalloc((void **)&g_pool.d_hist, 502 * sizeof(unsigned long long)) != cudaSuccess) {
            g_pool.d_hist = nullptr;
            return WM_CUDA_ERR_RUNTIME;
        }
    }

    if (cudaMemcpy(g_pool.d_seq, flat_ascii, total_len, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_pool.d_tiles, h_tiles.data(), h_tiles.size() * sizeof(TileDesc), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_pool.d_counts, 0, (size_t)table_size * sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(g_pool.d_hist, 0, 502 * sizeof(unsigned long long)) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }

    k_count_canonical_tiles<<<(uint32_t)h_tiles.size(), 256>>>(
        g_pool.d_seq, g_pool.d_tiles, (uint32_t)h_tiles.size(), unit_len, g_pool.d_counts
    );

    uint32_t hist_grid = (table_size + 255u) / 256u;
    if (hist_grid > 1024u) hist_grid = 1024u;
    k_build_hist<<<hist_grid, 256>>>(g_pool.d_counts, table_size, unit_len, g_pool.d_hist);

    unsigned long long h_hist_raw[502];
    if (cudaMemcpy(h_hist_raw, g_pool.d_hist, 502 * sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }
    for (int i = 0; i <= 500; ++i) out_hist_501[i] = (uint64_t)h_hist_raw[i];
    uint64_t ecodes = (uint64_t)h_hist_raw[501];
    *out_ecodes = ecodes;

    uint32_t tl = 0, te = 0, tt = 0, th = 0;
    host_compute_thresholds(out_hist_501, ecodes, &tl, &te, &tt, &th);
    *out_t_low = tl;
    *out_t_extend = te;
    *out_t_thres = tt;
    *out_t_high = th;

    uint32_t store_low = (user_t_low > 0u) ? user_t_low : tl;
    uint32_t store_high = (user_t_high > 0u) ? user_t_high : th;

    k_count_chunks<<<n_chunks, 256>>>(
        g_pool.d_counts, table_size, unit_len, store_low, g_pool.d_chunk_cnt
    );
    std::vector<uint32_t> h_ccnt(n_chunks);
    if (cudaMemcpy(h_ccnt.data(), g_pool.d_chunk_cnt, n_chunks * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }
    std::vector<uint32_t> h_coff(n_chunks);
    uint32_t total_entries = 0u;
    for (uint32_t i = 0u; i < n_chunks; ++i) {
        h_coff[i] = total_entries;
        total_entries += h_ccnt[i];
    }
    *out_n_entries = total_entries;
    if (total_entries == 0u) {
        return WM_CUDA_OK;
    }
    if (total_entries > out_cap) {
        return WM_CUDA_ERR_OVERFLOW;
    }

    if (!GpuPool::ensure_buf(&g_pool.d_out_codes, &g_pool.entries_cap, total_entries)) {
        return WM_CUDA_ERR_RUNTIME;
    }
    if (g_pool.d_out_vals) {
        cudaFree(g_pool.d_out_vals);
        g_pool.d_out_vals = nullptr;
    }
    if (cudaMalloc((void **)&g_pool.d_out_vals, g_pool.entries_cap * sizeof(uint32_t)) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }

    if (cudaMemcpy(g_pool.d_chunk_off, h_coff.data(), n_chunks * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }
    k_compact_chunks<<<n_chunks, 256>>>(
        g_pool.d_counts, table_size, unit_len, store_low, store_high,
        g_pool.d_chunk_off, g_pool.d_out_codes, g_pool.d_out_vals
    );
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }
    if (cudaMemcpy(out_codes, g_pool.d_out_codes, total_entries * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_counts, g_pool.d_out_vals, total_entries * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }
    return WM_CUDA_OK;
}

EXPORT int wm_cuda_mask_batch(
    const uint8_t *flat_ascii,
    size_t total_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t n_seqs,
    uint32_t unit_len,
    uint32_t win_len,
    uint32_t ext_sum,
    uint32_t thr_sum,
    const uint16_t *scores_table,
    size_t table_size,
    WmCudaComp *out_comps,
    uint32_t out_cap,
    uint32_t *out_n_comps
) {
    if (unit_len == 0u || unit_len > 13u || win_len < unit_len || win_len > P2_MAX_WIN) {
        return WM_CUDA_ERR_UNSUPP;
    }
    if (n_seqs == 0u || total_len == 0u) {
        *out_n_comps = 0u;
        return WM_CUDA_OK;
    }
    init_luts();

    std::vector<TileDesc> h_tiles;
    h_tiles.reserve((total_len / P2_TILE_W) + n_seqs + 1u);
    for (uint32_t s = 0u; s < n_seqs; ++s) {
        uint32_t slen = seq_lens[s];
        if (slen < win_len) continue;
        uint32_t n_w = slen - win_len + 1u;
        uint64_t off = seq_offsets[s];
        for (uint32_t w = 0u; w < n_w; w += P2_TILE_W) {
            uint32_t cnt = n_w - w;
            if (cnt > P2_TILE_W) cnt = P2_TILE_W;
            h_tiles.push_back(TileDesc{off, s, w, cnt});
        }
    }
    if (h_tiles.empty()) {
        *out_n_comps = 0u;
        return WM_CUDA_OK;
    }

    if (!GpuPool::ensure_buf(&g_pool.d_seq, &g_pool.seq_cap, total_len) ||
        !GpuPool::ensure_buf(&g_pool.d_tiles, &g_pool.tiles_cap, h_tiles.size()) ||
        !GpuPool::ensure_buf(&g_pool.d_scores, &g_pool.scores_cap, table_size) ||
        !GpuPool::ensure_buf(&g_pool.d_comps, &g_pool.comps_cap, out_cap)) {
        return WM_CUDA_ERR_RUNTIME;
    }
    if (!g_pool.d_comp_cnt) {
        if (cudaMalloc((void **)&g_pool.d_comp_cnt, sizeof(uint32_t)) != cudaSuccess) {
            g_pool.d_comp_cnt = nullptr;
            return WM_CUDA_ERR_RUNTIME;
        }
    }

    if (cudaMemcpy(g_pool.d_seq, flat_ascii, total_len, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_pool.d_tiles, h_tiles.data(), h_tiles.size() * sizeof(TileDesc), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_pool.d_scores, scores_table, table_size * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_pool.d_comp_cnt, 0, sizeof(uint32_t)) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }

    uint32_t k_units = win_len - unit_len + 1u;
    k_wm_mask_tiles<<<(uint32_t)h_tiles.size(), 256>>>(
        g_pool.d_seq, g_pool.d_tiles, (uint32_t)h_tiles.size(),
        unit_len, win_len, k_units, ext_sum, thr_sum,
        g_pool.d_scores, g_pool.d_comps, out_cap, g_pool.d_comp_cnt
    );
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }

    uint32_t total = 0u;
    if (cudaMemcpy(&total, g_pool.d_comp_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }
    *out_n_comps = total;
    if (total > out_cap) {
        return WM_CUDA_ERR_OVERFLOW;
    }
    if (total > 0u) {
        if (cudaMemcpy(out_comps, g_pool.d_comps, total * sizeof(WmCudaComp), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return WM_CUDA_ERR_RUNTIME;
        }
    }
    return WM_CUDA_OK;
}

EXPORT int wm_cuda_dust_batch(
    const uint8_t *flat_ascii,
    size_t total_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t n_seqs,
    uint32_t window,
    uint32_t level,
    uint32_t *out_sid,
    uint32_t *out_from,
    uint32_t *out_to,
    uint32_t out_cap,
    uint32_t *out_hit_count
) {
    if (n_seqs == 0u || total_len == 0u || window < 3u || window > 128u) {
        *out_hit_count = 0u;
        return WM_CUDA_OK;
    }
    init_luts();

    const uint32_t tile_size = 4096u;
    std::vector<uint32_t> h_sid, h_st, h_en;
    h_sid.reserve((total_len / tile_size) + n_seqs + 1u);
    h_st.reserve(h_sid.capacity());
    h_en.reserve(h_sid.capacity());
    for (uint32_t s = 0u; s < n_seqs; ++s) {
        uint32_t slen = seq_lens[s];
        if (slen < 3u) continue;
        uint32_t n_tri = slen - 2u;
        for (uint32_t st = 0u; st < n_tri; st += tile_size) {
            uint32_t en = st + tile_size;
            if (en > n_tri) en = n_tri;
            h_sid.push_back(s);
            h_st.push_back(st);
            h_en.push_back(en);
        }
    }
    uint32_t n_tiles = (uint32_t)h_sid.size();
    if (n_tiles == 0u) {
        *out_hit_count = 0u;
        return WM_CUDA_OK;
    }

    if (!GpuPool::ensure_buf(&g_pool.d_seq, &g_pool.seq_cap, total_len) ||
        !GpuPool::ensure_buf(&g_pool.d_seq_off, &g_pool.nseq_cap, n_seqs)) {
        return WM_CUDA_ERR_RUNTIME;
    }
    if (g_pool.d_seq_len) cudaFree(g_pool.d_seq_len);
    if (cudaMalloc((void **)&g_pool.d_seq_len, g_pool.nseq_cap * sizeof(uint32_t)) != cudaSuccess) {
        g_pool.d_seq_len = nullptr;
        return WM_CUDA_ERR_RUNTIME;
    }
    if (!GpuPool::ensure_buf(&g_pool.d_dtile_sid, &g_pool.dtiles_cap, n_tiles)) {
        return WM_CUDA_ERR_RUNTIME;
    }
    if (g_pool.d_dtile_st) cudaFree(g_pool.d_dtile_st);
    if (g_pool.d_dtile_en) cudaFree(g_pool.d_dtile_en);
    if (cudaMalloc((void **)&g_pool.d_dtile_st, g_pool.dtiles_cap * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void **)&g_pool.d_dtile_en, g_pool.dtiles_cap * sizeof(uint32_t)) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }
    if (!GpuPool::ensure_buf(&g_pool.d_hit_sid, &g_pool.hits_cap, out_cap)) {
        return WM_CUDA_ERR_RUNTIME;
    }
    if (g_pool.d_hit_from) cudaFree(g_pool.d_hit_from);
    if (g_pool.d_hit_to) cudaFree(g_pool.d_hit_to);
    if (cudaMalloc((void **)&g_pool.d_hit_from, g_pool.hits_cap * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void **)&g_pool.d_hit_to, g_pool.hits_cap * sizeof(uint32_t)) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }
    if (!g_pool.d_hit_cnt) {
        if (cudaMalloc((void **)&g_pool.d_hit_cnt, sizeof(uint32_t)) != cudaSuccess) {
            g_pool.d_hit_cnt = nullptr;
            return WM_CUDA_ERR_RUNTIME;
        }
    }

    if (cudaMemcpy(g_pool.d_seq, flat_ascii, total_len, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_pool.d_seq_off, seq_offsets, n_seqs * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_pool.d_seq_len, seq_lens, n_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_pool.d_dtile_sid, h_sid.data(), n_tiles * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_pool.d_dtile_st, h_st.data(), n_tiles * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_pool.d_dtile_en, h_en.data(), n_tiles * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_pool.d_hit_cnt, 0, sizeof(uint32_t)) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }

    uint32_t l_min = level / 5u;
    uint32_t r_min = (level * l_min) / 10u + 1u;
    uint32_t grid = (n_tiles + 127u) / 128u;
    k_dust_tiles<<<grid, 128>>>(
        g_pool.d_seq, g_pool.d_seq_off, g_pool.d_seq_len,
        g_pool.d_dtile_sid, g_pool.d_dtile_st, g_pool.d_dtile_en, n_tiles,
        window, level, r_min,
        g_pool.d_hit_sid, g_pool.d_hit_from, g_pool.d_hit_to, out_cap, g_pool.d_hit_cnt
    );
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }

    uint32_t total = 0u;
    if (cudaMemcpy(&total, g_pool.d_hit_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return WM_CUDA_ERR_RUNTIME;
    }
    *out_hit_count = total;
    if (total > out_cap) {
        return WM_CUDA_ERR_OVERFLOW;
    }
    if (total > 0u) {
        if (cudaMemcpy(out_sid, g_pool.d_hit_sid, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_from, g_pool.d_hit_from, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_to, g_pool.d_hit_to, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return WM_CUDA_ERR_RUNTIME;
        }
    }
    return WM_CUDA_OK;
}

EXPORT void wm_cuda_cleanup(void) {
    g_pool.free_all();
}

} // extern "C"
