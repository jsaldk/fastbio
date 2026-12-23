// minimap2-fast Dual CUDA 13 / CUDA 12 GPU Engine (clean-room).
// Implements 100% bit-exact GPU counterparts of:
//   1. mm2_gpu_chain_dp_batch  (two-tier: 1-thread/read for small, 1-warp/read shared-ring for large)
//   2. mm2_gpu_ksw2_extd2_batch (persistent-warp anti-diagonal two-piece affine-gap KSW2 + on-GPU traceback)
// Compiled with static cudart & hidden visibility; loaded at runtime via dlopen.

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define MM2_API extern "C" __attribute__((visibility("default")))
#define MM2_NEG_INF (-1000000000)
#define CHAIN_RING 512
#define CHAIN_RING_MASK (CHAIN_RING - 1)

struct Mm2ChainParams {
    int32_t max_dist_x;
    int32_t max_dist_y;
    int32_t bw;
    int32_t max_iter;
    int32_t avg_span_num;
};

struct Mm2AlignParams {
    int32_t match_a;
    int32_t mismatch_b;
    int32_t ambig;
    int32_t o1;
    int32_t e1;
    int32_t o2;
    int32_t e2;
    int32_t zdrop;
    int32_t end_bonus;
    int32_t band;
    int32_t mode;
};

struct Mm2AlignTask {
    uint32_t q_off;
    uint32_t t_off;
    uint32_t cigar_off;
    uint32_t cigar_cap;
    int32_t qlen;
    int32_t tlen;
    int32_t band;
    int32_t mode;
};

struct Mm2AlignResult {
    int32_t score;
    int32_t max_q;
    int32_t max_t;
    int32_t n_cigar;   /* -1 = scratch overflow, caller runs CPU fallback */
    int32_t zdropped;
};

struct Mm2GpuDeviceInfo {
    char name[128];
    int32_t cc_major;
    int32_t cc_minor;
    int32_t sms;
    int32_t runtime_ver;
    int32_t driver_ver;
    uint64_t total_mem;
    uint64_t free_mem;
};

__device__ __forceinline__ int32_t d_floor_div2(int32_t x) {
    return (x >= 0) ? (x >> 1) : -((-x + 1) >> 1);
}

__device__ __forceinline__ int32_t d_ceil_div2(int32_t x) {
    return d_floor_div2(x + 1);
}

__device__ __forceinline__ int32_t d_div100(int32_t v) {
    return (int32_t)(((uint64_t)(uint32_t)v * 0x51EB851FULL) >> 37);
}

__device__ __forceinline__ int32_t d_ilog2_pos(int32_t dd) {
    return 31 - __clz((unsigned int)dd);
}

__device__ __forceinline__ int32_t d_chain_beta(int32_t dd, int32_t avg_span_num) {
    if (dd == 0) return 0;
    return d_div100(dd * avg_span_num) + (d_ilog2_pos(dd) >> 1);
}

__device__ __forceinline__ int32_t d_sub_score(
    uint8_t qa, uint8_t tb, int32_t match_a, int32_t mismatch_b, int32_t ambig
) {
    if (qa >= 4 || tb >= 4) return ambig;
    return (qa == tb) ? match_a : -mismatch_b;
}

__device__ __forceinline__ void d_compute_band(
    int32_t qlen, int32_t tlen, int32_t band, int32_t mode,
    int32_t* out_k_min, int32_t* out_k_max, int32_t* out_diag_stride
) {
    int32_t k_min, k_max;
    if (mode == 0) {
        int32_t diff = tlen - qlen;
        k_min = (diff < 0 ? diff : 0) - band;
        k_max = (diff > 0 ? diff : 0) + band;
    } else {
        k_min = -band;
        k_max = band;
    }
    if (k_min < -qlen) k_min = -qlen;
    if (k_max > tlen) k_max = tlen;
    *out_k_min = k_min;
    *out_k_max = k_max;
    *out_diag_stride = ((k_max - k_min) >> 1) + 2;
}

__device__ __forceinline__ uint64_t d_wang_hash64(uint64_t key, uint64_t mask) {
    key = (~key + (key << 21)) & mask;
    key ^= key >> 24;
    key = (key + (key << 3) + (key << 8)) & mask;
    key ^= key >> 14;
    key = (key + (key << 2) + (key << 4)) & mask;
    key ^= key >> 28;
    key = (key + (key << 31)) & mask;
    return key;
}

__device__ __forceinline__ bool d_anc_less(
    uint64_t rr_a, int32_t x_a, int32_t y_a,
    uint64_t rr_b, int32_t x_b, int32_t y_b
) {
    if (rr_a != rr_b) return rr_a < rr_b;
    if (x_a != x_b) return x_a < x_b;
    return y_a < y_b;
}

__device__ void d_sift_down(
    uint64_t* rr, int32_t* x, int32_t* y, int32_t* w,
    int32_t start, int32_t end
) {
    int32_t root = start;
    while ((root << 1) + 1 <= end) {
        int32_t child = (root << 1) + 1;
        int32_t swap_i = root;
        if (d_anc_less(rr[swap_i], x[swap_i], y[swap_i], rr[child], x[child], y[child])) {
            swap_i = child;
        }
        if (child + 1 <= end &&
            d_anc_less(rr[swap_i], x[swap_i], y[swap_i], rr[child + 1], x[child + 1], y[child + 1])) {
            swap_i = child + 1;
        }
        if (swap_i == root) return;
        uint64_t tr = rr[root]; rr[root] = rr[swap_i]; rr[swap_i] = tr;
        int32_t tx = x[root];   x[root]  = x[swap_i];  x[swap_i]  = tx;
        int32_t ty = y[root];   y[root]  = y[swap_i];  y[swap_i]  = ty;
        int32_t tw = w[root];   w[root]  = w[swap_i];  w[swap_i]  = tw;
        root = swap_i;
    }
}

__device__ void d_heapsort_anchors(
    uint64_t* rr, int32_t* x, int32_t* y, int32_t* w, int32_t n
) {
    if (n <= 1) return;
    if (n <= 32) {
        /* Fast insertion sort for tiny short-read anchor arrays */
        for (int32_t i = 1; i < n; ++i) {
            uint64_t kr = rr[i];
            int32_t kx = x[i], ky = y[i], kw = w[i];
            int32_t j = i - 1;
            while (j >= 0 && d_anc_less(kr, kx, ky, rr[j], x[j], y[j])) {
                rr[j + 1] = rr[j]; x[j + 1] = x[j]; y[j + 1] = y[j]; w[j + 1] = w[j];
                --j;
            }
            rr[j + 1] = kr; x[j + 1] = kx; y[j + 1] = ky; w[j + 1] = kw;
        }
        return;
    }
    for (int32_t start = (n - 2) >> 1; start >= 0; --start) {
        d_sift_down(rr, x, y, w, start, n - 1);
    }
    for (int32_t end = n - 1; end > 0; --end) {
        uint64_t tr = rr[0]; rr[0] = rr[end]; rr[end] = tr;
        int32_t tx = x[0];   x[0]  = x[end];  x[end]  = tx;
        int32_t ty = y[0];   y[0]  = y[end];  y[end]  = ty;
        int32_t tw = w[0];   w[0]  = w[end];  w[end]  = tw;
        d_sift_down(rr, x, y, w, 0, end - 1);
    }
}

__device__ __forceinline__ uint32_t d_lookup_count(
    uint64_t h,
    const uint64_t* __restrict__ ht_keys,
    const uint64_t* __restrict__ ht_vals,
    uint64_t ht_mask
) {
    uint64_t slot = h & ht_mask;
    while (true) {
        uint64_t k = __ldg(ht_keys + slot);
        if (k == h) {
            uint64_t v = __ldg(ht_vals + slot);
            if (v & (1ULL << 63)) return 1u;
            return (uint32_t)(v & 0xFFFFFFFFULL);
        }
        if (k == ~0ULL) return 0u;
        slot = (slot + 1ULL) & ht_mask;
    }
}

__device__ __forceinline__ uint32_t d_lookup_emit(
    uint64_t h, int32_t qpos, uint8_t qstrand, int32_t qlen, int32_t k_span,
    const uint64_t* __restrict__ ht_keys,
    const uint64_t* __restrict__ ht_vals,
    const uint64_t* __restrict__ positions,
    uint64_t ht_mask,
    uint64_t* out_rr, int32_t* out_x, int32_t* out_y, int32_t* out_w, uint32_t pos_idx
) {
    uint64_t slot = h & ht_mask;
    int32_t qpos_rc = (qlen - 1 - qpos) + k_span - 1;
    while (true) {
        uint64_t k = __ldg(ht_keys + slot);
        if (k == h) {
            uint64_t v = __ldg(ht_vals + slot);
            if (v & (1ULL << 63)) {
                uint64_t val = v & ~(1ULL << 63);
                uint32_t rid = (uint32_t)((val >> 32) & 0x7FFFFFFFULL);
                int32_t tpos = (int32_t)((val >> 1) & 0x7FFFFFFFULL);
                uint8_t tstrand = (uint8_t)(val & 1ULL);
                uint64_t rev = (uint64_t)(qstrand ^ tstrand);
                out_rr[pos_idx] = ((uint64_t)rid << 1) | rev;
                out_x[pos_idx] = tpos;
                out_y[pos_idx] = (rev == 0ULL) ? qpos : qpos_rc;
                out_w[pos_idx] = k_span;
                return pos_idx + 1u;
            }
            uint32_t cnt = (uint32_t)(v & 0xFFFFFFFFULL);
            if (cnt == 0u) return pos_idx;
            uint64_t off = v >> 32;
            for (uint32_t m = 0; m < cnt; ++m) {
                uint64_t val = __ldg(positions + off + m);
                uint32_t rid = (uint32_t)((val >> 32) & 0x7FFFFFFFULL);
                int32_t tpos = (int32_t)((val >> 1) & 0x7FFFFFFFULL);
                uint8_t tstrand = (uint8_t)(val & 1ULL);
                uint64_t rev = (uint64_t)(qstrand ^ tstrand);
                out_rr[pos_idx] = ((uint64_t)rid << 1) | rev;
                out_x[pos_idx] = tpos;
                out_y[pos_idx] = (rev == 0ULL) ? qpos : qpos_rc;
                out_w[pos_idx] = k_span;
                ++pos_idx;
            }
            return pos_idx;
        }
        if (k == ~0ULL) return pos_idx;
        slot = (slot + 1ULL) & ht_mask;
    }
}

/* =========================================================================
 * Kernel 0A: GPU Minimizer Sketching + Hash Lookup Anchor Count (1 thread/read)
 * Exact mirror of src/sketch.rs::sketch_nt4 (non-HPC, w <= 32)
 * ========================================================================= */
__global__ void k_sketch_seed_count(
    const uint8_t* __restrict__ q_nt4,
    const uint32_t* __restrict__ q_offs,
    int32_t n_reads,
    int32_t k,
    int32_t w,
    const uint64_t* __restrict__ ht_keys,
    const uint64_t* __restrict__ ht_vals,
    uint64_t ht_mask,
    uint32_t* __restrict__ out_cnts
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_reads) return;

    uint32_t q_start = q_offs[r];
    int32_t qlen = (int32_t)(q_offs[r + 1] - q_start);
    if (qlen < k) {
        out_cnts[r] = 0u;
        return;
    }

    const uint8_t* seq = q_nt4 + q_start;
    const int shift1 = 2 * (k - 1);
    const uint64_t mask = (k >= 32) ? ~0ULL : ((1ULL << (2 * k)) - 1ULL);

    uint64_t buf_h[32];
    for (int j = 0; j < w; ++j) buf_h[j] = ~0ULL;

    uint64_t kmer_f = 0, kmer_r = 0;
    int32_t l = 0, filled = 0, buf_pos = 0, min_pos = 0;
    uint64_t min_h = ~0ULL;
    uint32_t total = 0u;

    for (int32_t i = 0; i < qlen; ++i) {
        uint8_t c = seq[i];
        if (c >= 4u) {
            l = 0; kmer_f = 0; kmer_r = 0;
            filled = 0; buf_pos = 0; min_pos = 0; min_h = ~0ULL;
            for (int j = 0; j < w; ++j) buf_h[j] = ~0ULL;
            continue;
        }
        kmer_f = ((kmer_f << 2) | (uint64_t)c) & mask;
        kmer_r = (kmer_r >> 2) | ((uint64_t)(3u - c) << shift1);
        ++l;
        if (l < k) continue;

        uint64_t h = ~0ULL;
        if (kmer_f != kmer_r) {
            uint64_t canon = (kmer_f < kmer_r) ? kmer_f : kmer_r;
            h = d_wang_hash64(canon, mask);
        }
        buf_h[buf_pos] = h;
        ++filled;

        if (filled == w) {
            min_h = ~0ULL;
            min_pos = 0;
            for (int j = 0; j < w; ++j) {
                int idx = buf_pos + 1 + j;
                if (idx >= w) idx -= w;
                if (buf_h[idx] <= min_h) {
                    min_h = buf_h[idx];
                    min_pos = idx;
                }
            }
            if (min_h != ~0ULL) total += d_lookup_count(min_h, ht_keys, ht_vals, ht_mask);
        } else if (filled > w) {
            if (h <= min_h) {
                min_h = h;
                min_pos = buf_pos;
                if (min_h != ~0ULL) total += d_lookup_count(min_h, ht_keys, ht_vals, ht_mask);
            } else if (buf_pos == min_pos) {
                min_h = ~0ULL;
                for (int j = 0; j < w; ++j) {
                    int idx = buf_pos + 1 + j;
                    if (idx >= w) idx -= w;
                    if (buf_h[idx] <= min_h) {
                        min_h = buf_h[idx];
                        min_pos = idx;
                    }
                }
                if (min_h != ~0ULL) total += d_lookup_count(min_h, ht_keys, ht_vals, ht_mask);
            }
        }
        ++buf_pos;
        if (buf_pos == w) buf_pos = 0;
    }

    if (filled > 0 && filled < w) {
        uint64_t best = ~0ULL;
        for (int j = 0; j < filled; ++j) {
            if (buf_h[j] <= best) best = buf_h[j];
        }
        if (best != ~0ULL) total += d_lookup_count(best, ht_keys, ht_vals, ht_mask);
    }

    out_cnts[r] = total;
}

/* =========================================================================
 * Kernel 0B: GPU Minimizer Emit + Per-Read Heapsort + Exact Dedup
 * ========================================================================= */
__global__ void k_sketch_seed_emit_sort(
    const uint8_t* __restrict__ q_nt4,
    const uint32_t* __restrict__ q_offs,
    int32_t n_reads,
    int32_t k,
    int32_t w,
    const uint64_t* __restrict__ ht_keys,
    const uint64_t* __restrict__ ht_vals,
    const uint64_t* __restrict__ positions,
    uint64_t ht_mask,
    const uint32_t* __restrict__ anc_offs,
    uint64_t* __restrict__ out_rr,
    int32_t* __restrict__ out_x,
    int32_t* __restrict__ out_y,
    int32_t* __restrict__ out_w,
    uint32_t* __restrict__ out_dedup_len
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_reads) return;

    uint32_t base = anc_offs[r];
    uint32_t raw_cnt = anc_offs[r + 1] - base;
    if (raw_cnt == 0u) {
        out_dedup_len[r] = 0u;
        return;
    }

    uint32_t q_start = q_offs[r];
    int32_t qlen = (int32_t)(q_offs[r + 1] - q_start);
    const uint8_t* seq = q_nt4 + q_start;
    const int shift1 = 2 * (k - 1);
    const uint64_t mask = (k >= 32) ? ~0ULL : ((1ULL << (2 * k)) - 1ULL);

    uint64_t buf_h[32];
    int32_t  buf_p[32];
    uint8_t  buf_s[32];
    for (int j = 0; j < w; ++j) { buf_h[j] = ~0ULL; buf_p[j] = 0; buf_s[j] = 0; }

    uint64_t kmer_f = 0, kmer_r = 0;
    int32_t l = 0, filled = 0, buf_pos = 0, min_pos = 0;
    uint64_t min_h = ~0ULL;
    int32_t  min_p = 0;
    uint8_t  min_s = 0;

    uint64_t* r_rr = out_rr + base;
    int32_t*  r_x  = out_x  + base;
    int32_t*  r_y  = out_y  + base;
    int32_t*  r_w  = out_w  + base;
    uint32_t emitted = 0u;

    for (int32_t i = 0; i < qlen; ++i) {
        uint8_t c = seq[i];
        if (c >= 4u) {
            l = 0; kmer_f = 0; kmer_r = 0;
            filled = 0; buf_pos = 0; min_pos = 0; min_h = ~0ULL;
            for (int j = 0; j < w; ++j) { buf_h[j] = ~0ULL; buf_p[j] = 0; buf_s[j] = 0; }
            continue;
        }
        kmer_f = ((kmer_f << 2) | (uint64_t)c) & mask;
        kmer_r = (kmer_r >> 2) | ((uint64_t)(3u - c) << shift1);
        ++l;
        if (l < k) continue;

        uint64_t h = ~0ULL;
        uint8_t st = 0u;
        if (kmer_f != kmer_r) {
            st = (kmer_f < kmer_r) ? 0u : 1u;
            uint64_t canon = (st == 0u) ? kmer_f : kmer_r;
            h = d_wang_hash64(canon, mask);
        }
        buf_h[buf_pos] = h;
        buf_p[buf_pos] = i;
        buf_s[buf_pos] = st;
        ++filled;

        if (filled == w) {
            min_h = ~0ULL; min_pos = 0; min_p = 0; min_s = 0;
            for (int j = 0; j < w; ++j) {
                int idx = buf_pos + 1 + j;
                if (idx >= w) idx -= w;
                if (buf_h[idx] <= min_h) {
                    min_h = buf_h[idx]; min_p = buf_p[idx]; min_s = buf_s[idx];
                    min_pos = idx;
                }
            }
            if (min_h != ~0ULL)
                emitted = d_lookup_emit(min_h, min_p, min_s, qlen, k, ht_keys, ht_vals, positions, ht_mask, r_rr, r_x, r_y, r_w, emitted);
        } else if (filled > w) {
            if (h <= min_h) {
                min_h = h; min_p = i; min_s = st; min_pos = buf_pos;
                if (min_h != ~0ULL)
                    emitted = d_lookup_emit(min_h, min_p, min_s, qlen, k, ht_keys, ht_vals, positions, ht_mask, r_rr, r_x, r_y, r_w, emitted);
            } else if (buf_pos == min_pos) {
                min_h = ~0ULL; min_p = 0; min_s = 0;
                for (int j = 0; j < w; ++j) {
                    int idx = buf_pos + 1 + j;
                    if (idx >= w) idx -= w;
                    if (buf_h[idx] <= min_h) {
                        min_h = buf_h[idx]; min_p = buf_p[idx]; min_s = buf_s[idx];
                        min_pos = idx;
                    }
                }
                if (min_h != ~0ULL)
                    emitted = d_lookup_emit(min_h, min_p, min_s, qlen, k, ht_keys, ht_vals, positions, ht_mask, r_rr, r_x, r_y, r_w, emitted);
            }
        }
        ++buf_pos;
        if (buf_pos == w) buf_pos = 0;
    }

    if (filled > 0 && filled < w) {
        uint64_t best_h = ~0ULL;
        int32_t best_p = 0;
        uint8_t best_s = 0;
        for (int j = 0; j < filled; ++j) {
            if (buf_h[j] <= best_h) {
                best_h = buf_h[j]; best_p = buf_p[j]; best_s = buf_s[j];
            }
        }
        if (best_h != ~0ULL)
            emitted = d_lookup_emit(best_h, best_p, best_s, qlen, k, ht_keys, ht_vals, positions, ht_mask, r_rr, r_x, r_y, r_w, emitted);
    }

    d_heapsort_anchors(r_rr, r_x, r_y, r_w, (int32_t)emitted);

    /* Deduplicate exact identical (rid_rev, x, y) matching CPU */
    uint32_t out_n = 0u;
    uint64_t prev_rr = ~0ULL;
    int32_t prev_x = -1, prev_y = -1;
    for (uint32_t i = 0; i < emitted; ++i) {
        if (r_rr[i] == prev_rr && r_x[i] == prev_x && r_y[i] == prev_y) continue;
        prev_rr = r_rr[i]; prev_x = r_x[i]; prev_y = r_y[i];
        if (out_n != i) {
            r_rr[out_n] = r_rr[i];
            r_x[out_n]  = r_x[i];
            r_y[out_n]  = r_y[i];
            r_w[out_n]  = r_w[i];
        }
        ++out_n;
    }
    out_dedup_len[r] = out_n;
}

/* =========================================================================
 * Kernel 1A: Small/Medium Read Chaining DP (1 thread per read)
 * ========================================================================= */
__global__ void k_chain_dp_small(
    const uint32_t* __restrict__ read_ids,
    int32_t n_items,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ lens_opt,
    const uint64_t* __restrict__ rid_rev,
    const int32_t* __restrict__ x,
    const int32_t* __restrict__ y,
    const int32_t* __restrict__ w,
    Mm2ChainParams p,
    int32_t* __restrict__ out_f,
    int32_t* __restrict__ out_p
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_items) return;

    uint32_t r = read_ids[idx];
    uint32_t base = offsets[r];
    int32_t n = lens_opt ? (int32_t)lens_opt[r] : (int32_t)(offsets[r + 1] - base);

    const uint64_t* rr = rid_rev + base;
    const int32_t* rx = x + base;
    const int32_t* ry = y + base;
    const int32_t* rw = w + base;
    int32_t* rf = out_f + base;
    int32_t* rp = out_p + base;

    int32_t j_start = 0;
    for (int32_t i = 0; i < n; ++i) {
        uint64_t rr_i = rr[i];
        int32_t xi = rx[i];
        int32_t yi = ry[i];
        int32_t wi = rw[i];

        while (j_start < i && (rr[j_start] != rr_i || xi - rx[j_start] > p.max_dist_x)) {
            ++j_start;
        }
        int32_t lo = i - p.max_iter;
        if (lo < j_start) lo = j_start;

        int32_t best_sc = MM2_NEG_INF;
        int32_t best_j = -1;

        for (int32_t j = lo; j < i; ++j) {
            int32_t dx = xi - rx[j];
            int32_t dy = yi - ry[j];
            if (dx <= 0 || dy <= 0 || dy > p.max_dist_y) continue;
            int32_t dd = (dx >= dy) ? (dx - dy) : (dy - dx);
            if (dd > p.bw) continue;
            int32_t min_d = (dx < dy) ? dx : dy;
            int32_t alpha = (min_d < wi) ? min_d : wi;
            int32_t beta = d_chain_beta(dd, p.avg_span_num);
            int32_t sc = rf[j] + alpha - beta;
            if (sc > best_sc || (sc == best_sc && j > best_j)) {
                best_sc = sc;
                best_j = j;
            }
        }
        if (best_sc > wi) {
            rf[i] = best_sc;
            rp[i] = best_j;
        } else {
            rf[i] = wi;
            rp[i] = -1;
        }
    }
}

/* =========================================================================
 * Kernel 1B: Large Read Chaining DP (1 warp = 32 threads per read, shared ring)
 * ========================================================================= */
__global__ void k_chain_dp_warp(
    const uint32_t* __restrict__ read_ids,
    int32_t n_items,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ lens_opt,
    const uint64_t* __restrict__ rid_rev,
    const int32_t* __restrict__ x,
    const int32_t* __restrict__ y,
    const int32_t* __restrict__ w,
    Mm2ChainParams p,
    int32_t* __restrict__ out_f,
    int32_t* __restrict__ out_p
) {
    /* 4 warps (128 threads) per block */
    __shared__ int32_t s_x[4 * CHAIN_RING];
    __shared__ int32_t s_y[4 * CHAIN_RING];
    __shared__ int32_t s_f[4 * CHAIN_RING];

    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warp_global = (blockIdx.x << 2) + warp_in_block;
    if (warp_global >= n_items) return;

    int32_t* wx = s_x + warp_in_block * CHAIN_RING;
    int32_t* wy = s_y + warp_in_block * CHAIN_RING;
    int32_t* wf = s_f + warp_in_block * CHAIN_RING;

    uint32_t r = read_ids[warp_global];
    uint32_t base = offsets[r];
    int32_t n = lens_opt ? (int32_t)lens_opt[r] : (int32_t)(offsets[r + 1] - base);

    const uint64_t* rr = rid_rev + base;
    const int32_t* rx = x + base;
    const int32_t* ry = y + base;
    const int32_t* rw = w + base;
    int32_t* rf = out_f + base;
    int32_t* rp = out_p + base;

    const bool use_ring = (p.max_iter <= CHAIN_RING);
    int32_t j_start = 0;

    for (int32_t i = 0; i < n; ++i) {
        uint64_t rr_i = rr[i];
        int32_t xi = rx[i];
        int32_t yi = ry[i];
        int32_t wi = rw[i];

        if (lane == 0) {
            while (j_start < i && (rr[j_start] != rr_i || xi - rx[j_start] > p.max_dist_x)) {
                ++j_start;
            }
        }
        j_start = __shfl_sync(0xFFFFFFFFu, j_start, 0);

        int32_t lo = i - p.max_iter;
        if (lo < j_start) lo = j_start;

        int32_t best_sc = MM2_NEG_INF;
        int32_t best_j = -1;

        for (int32_t j = lo + lane; j < i; j += 32) {
            int32_t xj, yj, fj;
            if (use_ring) {
                int slot = j & CHAIN_RING_MASK;
                xj = wx[slot];
                yj = wy[slot];
                fj = wf[slot];
            } else {
                xj = rx[j];
                yj = ry[j];
                fj = rf[j];
            }
            int32_t dx = xi - xj;
            int32_t dy = yi - yj;
            if (dx > 0 && dy > 0 && dy <= p.max_dist_y) {
                int32_t dd = (dx >= dy) ? (dx - dy) : (dy - dx);
                if (dd <= p.bw) {
                    int32_t min_d = (dx < dy) ? dx : dy;
                    int32_t alpha = (min_d < wi) ? min_d : wi;
                    int32_t beta = d_chain_beta(dd, p.avg_span_num);
                    int32_t sc = fj + alpha - beta;
                    if (sc > best_sc || (sc == best_sc && j > best_j)) {
                        best_sc = sc;
                        best_j = j;
                    }
                }
            }
        }

        /* Exact deterministic warp reduction: max sc, ties broken by larger j */
        for (int offset = 16; offset > 0; offset >>= 1) {
            int32_t o_sc = __shfl_down_sync(0xFFFFFFFFu, best_sc, offset);
            int32_t o_j  = __shfl_down_sync(0xFFFFFFFFu, best_j, offset);
            if (o_sc > best_sc || (o_sc == best_sc && o_j > best_j)) {
                best_sc = o_sc;
                best_j = o_j;
            }
        }

        if (lane == 0) {
            int32_t f_val, p_val;
            if (best_sc > wi) {
                f_val = best_sc;
                p_val = best_j;
            } else {
                f_val = wi;
                p_val = -1;
            }
            rf[i] = f_val;
            rp[i] = p_val;
            if (use_ring) {
                int slot = i & CHAIN_RING_MASK;
                wx[slot] = xi;
                wy[slot] = yi;
                wf[slot] = f_val;
            }
        }
        __syncwarp();
    }
}

/* =========================================================================
 * Kernel 2: Persistent-Warp Anti-Diagonal Banded KSW2 + On-GPU Traceback
 * ========================================================================= */
__device__ int32_t d_traceback_cigar(
    const uint8_t* __restrict__ tb_buf,
    int32_t diag_stride,
    int32_t k_max,
    int32_t end_i,
    int32_t end_j,
    uint32_t* __restrict__ cigar_out,
    uint32_t cigar_cap
) {
    int32_t ci = end_i;
    int32_t cj = end_j;
    int32_t state = 0;
    int32_t n_ops = 0;

    while (ci > 0 && cj > 0) {
        int32_t d = ci + cj;
        int32_t i_lo_band = d_ceil_div2(d - k_max);
        uint8_t b = tb_buf[(size_t)d * (size_t)diag_stride + (size_t)(ci - i_lo_band)];
        if (state == 0) {
            state = (int32_t)(b & 7u);
        }
        uint32_t op;
        if (state == 0) {
            op = 0u;
            ci -= 1;
            cj -= 1;
            state = 0;
        } else if (state == 1) {
            op = 2u;
            cj -= 1;
            state = (b & 8u) ? 1 : 0;
        } else if (state == 2) {
            op = 1u;
            ci -= 1;
            state = (b & 16u) ? 2 : 0;
        } else if (state == 3) {
            op = 2u;
            cj -= 1;
            state = (b & 32u) ? 3 : 0;
        } else {
            op = 1u;
            ci -= 1;
            state = (b & 64u) ? 4 : 0;
        }
        if (n_ops > 0 && (cigar_out[n_ops - 1] & 0xFu) == op) {
            cigar_out[n_ops - 1] += 16u;
        } else {
            if ((uint32_t)n_ops >= cigar_cap) return -1;
            cigar_out[n_ops++] = (1u << 4) | op;
        }
    }
    if (ci > 0) {
        if (n_ops > 0 && (cigar_out[n_ops - 1] & 0xFu) == 1u) {
            cigar_out[n_ops - 1] += ((uint32_t)ci << 4);
        } else {
            if ((uint32_t)n_ops >= cigar_cap) return -1;
            cigar_out[n_ops++] = ((uint32_t)ci << 4) | 1u;
        }
    }
    if (cj > 0) {
        if (n_ops > 0 && (cigar_out[n_ops - 1] & 0xFu) == 2u) {
            cigar_out[n_ops - 1] += ((uint32_t)cj << 4);
        } else {
            if ((uint32_t)n_ops >= cigar_cap) return -1;
            cigar_out[n_ops++] = ((uint32_t)cj << 4) | 2u;
        }
    }
    for (int32_t l = 0, r = n_ops - 1; l < r; ++l, --r) {
        uint32_t tmp = cigar_out[l];
        cigar_out[l] = cigar_out[r];
        cigar_out[r] = tmp;
    }
    return n_ops;
}

__global__ void k_ksw2_extd2_warp(
    const uint8_t* __restrict__ q_pool,
    const uint8_t* __restrict__ t_pool,
    const Mm2AlignTask* __restrict__ tasks,
    int32_t n_tasks,
    Mm2AlignParams base_p,
    int32_t* __restrict__ dp_slab,
    size_t dp_per_warp_i32,
    uint8_t* __restrict__ tb_slab,
    size_t tb_per_warp_bytes,
    uint32_t* __restrict__ cigar_pool,
    Mm2AlignResult* __restrict__ results
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int warp_in_block = threadIdx.x >> 5;
    int n_warps = (gridDim.x * blockDim.x) >> 5;
    int lane = threadIdx.x & 31;

    /* On-chip shared memory rolling DP buffer for qlen <= 128 (4 warps x 15 x 132 x 4B = 31.68 KB) */
    __shared__ int32_t s_dp_block[4 * 15 * 132];
    int32_t* my_smem_dp = s_dp_block + warp_in_block * (15 * 132);
    int32_t* my_glob_dp = dp_slab + (size_t)warp_global * dp_per_warp_i32;
    uint8_t* my_tb = tb_slab + (size_t)warp_global * tb_per_warp_bytes;

    const int32_t match_a = base_p.match_a;
    const int32_t mismatch_b = base_p.mismatch_b;
    const int32_t ambig = base_p.ambig;
    const int32_t o1 = base_p.o1;
    const int32_t e1 = base_p.e1;
    const int32_t o2 = base_p.o2;
    const int32_t e2 = base_p.e2;
    const int32_t q_open1 = o1 + e1;
    const int32_t q_open2 = o2 + e2;
    const int32_t zdrop = base_p.zdrop;
    const int32_t end_bonus = base_p.end_bonus;

    for (int32_t tid = warp_global; tid < n_tasks; tid += n_warps) {
        Mm2AlignTask task = tasks[tid];
        const int32_t qlen = task.qlen;
        const int32_t tlen = task.tlen;
        const int32_t mode = task.mode;
        const uint8_t* q = q_pool + task.q_off;
        const uint8_t* t = t_pool + task.t_off;
        uint32_t* cigar_out = cigar_pool + task.cigar_off;

        if (qlen == 0 && tlen == 0) {
            if (lane == 0) {
                results[tid] = {0, 0, 0, 0, 0};
            }
            continue;
        }
        if (mode == 0) {
            if (qlen == 0) {
                if (lane == 0) {
                    int32_t c1 = o1 + tlen * e1;
                    int32_t c2 = o2 + tlen * e2;
                    if (task.cigar_cap >= 1) {
                        cigar_out[0] = ((uint32_t)tlen << 4) | 2u;
                        results[tid] = {-(c1 < c2 ? c1 : c2), 0, tlen, 1, 0};
                    } else {
                        results[tid] = {0, 0, 0, -1, 0};
                    }
                }
                continue;
            }
            if (tlen == 0) {
                if (lane == 0) {
                    int32_t c1 = o1 + qlen * e1;
                    int32_t c2 = o2 + qlen * e2;
                    if (task.cigar_cap >= 1) {
                        cigar_out[0] = ((uint32_t)qlen << 4) | 1u;
                        results[tid] = {-(c1 < c2 ? c1 : c2), qlen, 0, 1, 0};
                    } else {
                        results[tid] = {0, 0, 0, -1, 0};
                    }
                }
                continue;
            }
        } else {
            if (qlen == 0 || tlen == 0) {
                if (lane == 0) results[tid] = {0, 0, 0, 0, 0};
                continue;
            }
        }

        int32_t k_min, k_max, diag_stride;
        d_compute_band(qlen, tlen, task.band, mode, &k_min, &k_max, &diag_stride);

        const int32_t stride = qlen + 4;
        const size_t need_dp = (size_t)15 * (size_t)stride;
        const size_t need_tb = (size_t)(qlen + tlen + 2) * (size_t)diag_stride;
        const bool use_smem = (qlen <= 128);

        if ((!use_smem && need_dp > dp_per_warp_i32) || need_tb > tb_per_warp_bytes) {
            if (lane == 0) {
                results[tid] = {0, 0, 0, -1, 0};
            }
            continue;
        }

        int32_t* my_dp = use_smem ? my_smem_dp : my_glob_dp;

        int32_t* H_b[3];
        int32_t* E1_b[3];
        int32_t* F1_b[3];
        int32_t* E2_b[3];
        int32_t* F2_b[3];
        for (int r = 0; r < 3; ++r) {
            H_b[r]  = my_dp + (size_t)(r * 5 + 0) * (size_t)stride + 1;
            E1_b[r] = my_dp + (size_t)(r * 5 + 1) * (size_t)stride + 1;
            F1_b[r] = my_dp + (size_t)(r * 5 + 2) * (size_t)stride + 1;
            E2_b[r] = my_dp + (size_t)(r * 5 + 3) * (size_t)stride + 1;
            F2_b[r] = my_dp + (size_t)(r * 5 + 4) * (size_t)stride + 1;
        }

        for (size_t k = (size_t)lane; k < need_dp; k += 32) {
            my_dp[k] = MM2_NEG_INF;
        }
        __syncwarp();
        if (lane == 0) {
            H_b[1][0] = 0;
        }
        __syncwarp();

        int32_t max_h = 0, max_i = 0, max_j = 0;
        int32_t max_qe = MM2_NEG_INF, max_qe_j = 0;
        int32_t final_score = MM2_NEG_INF;
        int32_t zdropped = 0;

        int r_prev2 = 0, r_prev1 = 1, r_cur = 2;
        const int32_t max_d = qlen + tlen;

        for (int32_t d = 1; d <= max_d; ++d) {
            int32_t i_lo_band = d_ceil_div2(d - k_max);
            int32_t i_hi_band = d_floor_div2(d - k_min);

            int32_t i_min = 1;
            if (d - tlen > i_min) i_min = d - tlen;
            if (i_lo_band > i_min) i_min = i_lo_band;

            int32_t i_max = qlen;
            if (d - 1 < i_max) i_max = d - 1;
            if (i_hi_band < i_max) i_max = i_hi_band;

            int32_t* H_p2  = H_b[r_prev2];
            int32_t* H_p1  = H_b[r_prev1];
            int32_t* E1_p1 = E1_b[r_prev1];
            int32_t* F1_p1 = F1_b[r_prev1];
            int32_t* E2_p1 = E2_b[r_prev1];
            int32_t* F2_p1 = F2_b[r_prev1];

            int32_t* H_c  = H_b[r_cur];
            int32_t* E1_c = E1_b[r_cur];
            int32_t* F1_c = F1_b[r_cur];
            int32_t* E2_c = E2_b[r_cur];
            int32_t* F2_c = F2_b[r_cur];

            if (lane == 0) {
                for (int32_t g = i_min - 3; g < i_min; ++g) {
                    if (g >= 0 && g <= qlen) {
                        H_c[g] = E1_c[g] = F1_c[g] = E2_c[g] = F2_c[g] = MM2_NEG_INF;
                    }
                }
                for (int32_t g = i_max + 1; g <= i_max + 3; ++g) {
                    if (g >= 0 && g <= qlen) {
                        H_c[g] = E1_c[g] = F1_c[g] = E2_c[g] = F2_c[g] = MM2_NEG_INF;
                    }
                }
                if (d <= tlen && d <= k_max) {
                    int32_t c1 = -(o1 + d * e1);
                    int32_t c2 = -(o2 + d * e2);
                    H_c[0] = (c1 > c2) ? c1 : c2;
                    E1_c[0] = c1;
                    E2_c[0] = c2;
                    F1_c[0] = MM2_NEG_INF;
                    F2_c[0] = MM2_NEG_INF;
                }
                if (d <= qlen && -d >= k_min) {
                    int32_t c1 = -(o1 + d * e1);
                    int32_t c2 = -(o2 + d * e2);
                    H_c[d] = (c1 > c2) ? c1 : c2;
                    F1_c[d] = c1;
                    F2_c[d] = c2;
                    E1_c[d] = MM2_NEG_INF;
                    E2_c[d] = MM2_NEG_INF;
                }
            }
            __syncwarp();

            uint8_t* tb_row = my_tb + (size_t)d * (size_t)diag_stride;
            int32_t d_max_h = MM2_NEG_INF;
            int32_t d_max_i = qlen + 1;

            for (int32_t i = i_min + lane; i <= i_max; i += 32) {
                int32_t j = d - i;
                int32_t hp1_i = H_p1[i];
                int32_t hp1_im1 = H_p1[i - 1];

                int32_t e1_open = hp1_i - q_open1;
                int32_t e1_ext  = E1_p1[i] - e1;
                int32_t e1_v    = (e1_ext > e1_open) ? e1_ext : e1_open;
                uint8_t tb_e1   = (e1_ext > e1_open) ? 8u : 0u;

                int32_t f1_open = hp1_im1 - q_open1;
                int32_t f1_ext  = F1_p1[i - 1] - e1;
                int32_t f1_v    = (f1_ext > f1_open) ? f1_ext : f1_open;
                uint8_t tb_f1   = (f1_ext > f1_open) ? 16u : 0u;

                int32_t e2_open = hp1_i - q_open2;
                int32_t e2_ext  = E2_p1[i] - e2;
                int32_t e2_v    = (e2_ext > e2_open) ? e2_ext : e2_open;
                uint8_t tb_e2   = (e2_ext > e2_open) ? 32u : 0u;

                int32_t f2_open = hp1_im1 - q_open2;
                int32_t f2_ext  = F2_p1[i - 1] - e2;
                int32_t f2_v    = (f2_ext > f2_open) ? f2_ext : f2_open;
                uint8_t tb_f2   = (f2_ext > f2_open) ? 64u : 0u;

                int32_t sub = d_sub_score(q[i - 1], t[j - 1], match_a, mismatch_b, ambig);
                int32_t h = H_p2[i - 1] + sub;
                uint8_t st = 0u;
                if (e1_v > h) { h = e1_v; st = 1u; }
                if (f1_v > h) { h = f1_v; st = 2u; }
                if (e2_v > h) { h = e2_v; st = 3u; }
                if (f2_v > h) { h = f2_v; st = 4u; }

                H_c[i]  = h;
                E1_c[i] = e1_v;
                F1_c[i] = f1_v;
                E2_c[i] = e2_v;
                F2_c[i] = f2_v;
                tb_row[i - i_lo_band] = (uint8_t)(st | tb_e1 | tb_f1 | tb_e2 | tb_f2);

                if (mode == 1 && h > d_max_h) {
                    d_max_h = h;
                    d_max_i = i;
                }
            }
            __syncwarp();

            if (mode == 1) {
                if (i_min <= i_max) {
                    /* Warp reduce max d_max_h, ties broken by smallest d_max_i */
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        int32_t o_h = __shfl_down_sync(0xFFFFFFFFu, d_max_h, offset);
                        int32_t o_i = __shfl_down_sync(0xFFFFFFFFu, d_max_i, offset);
                        if (o_h > d_max_h || (o_h == d_max_h && o_i < d_max_i)) {
                            d_max_h = o_h;
                            d_max_i = o_i;
                        }
                    }
                    int32_t do_break = 0;
                    if (lane == 0) {
                        if (i_max == qlen) {
                            int32_t qe_h = H_c[qlen];
                            if (qe_h > max_qe) {
                                max_qe = qe_h;
                                max_qe_j = d - qlen;
                            }
                        }
                        if (d_max_h > max_h) {
                            max_h = d_max_h;
                            max_i = d_max_i;
                            max_j = d - d_max_i;
                        } else if (zdrop > 0 && d_max_h > MM2_NEG_INF && d_max_i <= qlen) {
                            int32_t dj = (d - d_max_i) - max_j;
                            int32_t di = d_max_i - max_i;
                            if (di >= 0 && dj >= 0) {
                                int32_t diff = (di >= dj) ? (di - dj) : (dj - di);
                                if (max_h - d_max_h > zdrop + e2 * diff) {
                                    zdropped = 1;
                                    do_break = 1;
                                }
                            }
                        }
                    }
                    do_break = __shfl_sync(0xFFFFFFFFu, do_break, 0);
                    if (do_break) break;
                }
            } else if (d == max_d && lane == 0) {
                final_score = H_c[qlen];
            }

            int tmp = r_prev2;
            r_prev2 = r_prev1;
            r_prev1 = r_cur;
            r_cur = tmp;
        }

        if (lane == 0) {
            Mm2AlignResult out = {0, 0, 0, 0, zdropped};
            if (mode == 0) {
                out.score = final_score;
                out.max_q = qlen;
                out.max_t = tlen;
                out.n_cigar = d_traceback_cigar(my_tb, diag_stride, k_max, qlen, tlen, cigar_out, task.cigar_cap);
            } else {
                int32_t end_i = max_i, end_j = max_j, sc = max_h;
                if (end_bonus > 0 && max_qe != MM2_NEG_INF && max_qe + end_bonus >= max_h) {
                    end_i = qlen;
                    end_j = max_qe_j;
                    sc = max_qe;
                }
                if (sc > 0 && (end_i > 0 || end_j > 0)) {
                    out.score = sc;
                    out.max_q = end_i;
                    out.max_t = end_j;
                    out.n_cigar = d_traceback_cigar(my_tb, diag_stride, k_max, end_i, end_j, cigar_out, task.cigar_cap);
                }
            }
            results[tid] = out;
        }
        __syncwarp();
    }
}

/* =========================================================================
 * Persistent GPU Context & C ABI
 * ========================================================================= */
struct GpuCtx {
    int device_id;
    int sms;
    cudaStream_t stream;

    /* GPU-resident minimizer index (uploaded once per index) */
    uint64_t* d_ht_keys;
    uint64_t* d_ht_vals;
    uint64_t* d_positions;
    uint64_t  idx_ht_mask;
    int32_t   idx_k;
    int32_t   idx_w;
    bool      idx_loaded;

    /* Seeding scratch */
    uint8_t*  d_seed_q_nt4;  size_t cap_seed_q_nt4;
    uint32_t* d_seed_q_offs; size_t cap_seed_q_offs;
    uint32_t* d_seed_cnts;   size_t cap_seed_cnts;
    uint32_t* d_dedup_len;   size_t cap_dedup_len;

    /* Chaining reusable device buffers */
    uint32_t* d_small_ids; size_t cap_small_ids;
    uint32_t* d_large_ids; size_t cap_large_ids;
    uint32_t* d_offsets;   size_t cap_offsets;
    uint64_t* d_rid_rev;   size_t cap_anchors;
    int32_t*  d_x;
    int32_t*  d_y;
    int32_t*  d_w;
    int32_t*  d_out_f;
    int32_t*  d_out_p;

    /* Alignment reusable device buffers */
    uint8_t*       d_q_pool;     size_t cap_q_pool;
    uint8_t*       d_t_pool;     size_t cap_t_pool;
    Mm2AlignTask*  d_tasks;      size_t cap_tasks;
    Mm2AlignResult* d_results;   size_t cap_results;
    uint32_t*      d_cigar_pool; size_t cap_cigar_pool;

    int32_t*       d_dp_slab;    size_t cap_dp_slab;
    uint8_t*       d_tb_slab;    size_t cap_tb_slab;
};

static int ensure_buf(void** ptr, size_t* cap, size_t need) {
    if (need <= *cap) return 0;
    if (*ptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    size_t alloc_sz = need + (need >> 2) + 4096;
    cudaError_t err = cudaMalloc(ptr, alloc_sz);
    if (err != cudaSuccess) return (int)err;
    *cap = alloc_sz;
    return 0;
}

MM2_API int32_t mm2_cuda_device_count(int32_t* out_count) {
    int cnt = 0;
    cudaError_t err = cudaGetDeviceCount(&cnt);
    if (err != cudaSuccess) {
        *out_count = 0;
        return (int32_t)err;
    }
    *out_count = cnt;
    return 0;
}

MM2_API const char* mm2_cuda_flavor(void) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    return "cuda13";
#else
    return "cuda12";
#endif
}

MM2_API int32_t mm2_cuda_device_info(int32_t dev, Mm2GpuDeviceInfo* info) {
    memset(info, 0, sizeof(*info));
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) return (int32_t)err;
    memcpy(info->name, prop.name, sizeof(info->name) - 1);
    info->name[sizeof(info->name) - 1] = '\0';
    info->cc_major = prop.major;
    info->cc_minor = prop.minor;
    info->sms = prop.multiProcessorCount;
    cudaRuntimeGetVersion(&info->runtime_ver);
    cudaDriverGetVersion(&info->driver_ver);
    info->total_mem = (uint64_t)prop.totalGlobalMem;
    size_t free_b = 0, total_b = 0;
    if (cudaSetDevice(dev) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        info->free_mem = (uint64_t)free_b;
    }
    return 0;
}

MM2_API void* mm2_cuda_ctx_create(int32_t dev, int32_t* out_err) {
    *out_err = 0;
    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess) {
        *out_err = (int32_t)err;
        return nullptr;
    }
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) {
        *out_err = (int32_t)err;
        return nullptr;
    }
    GpuCtx* ctx = new GpuCtx();
    memset(ctx, 0, sizeof(*ctx));
    ctx->device_id = dev;
    ctx->sms = prop.multiProcessorCount;
    err = cudaStreamCreate(&ctx->stream);
    if (err != cudaSuccess) {
        delete ctx;
        *out_err = (int32_t)err;
        return nullptr;
    }
    return (void*)ctx;
}

MM2_API void mm2_cuda_ctx_destroy(void* vctx) {
    if (!vctx) return;
    GpuCtx* ctx = (GpuCtx*)vctx;
    cudaSetDevice(ctx->device_id);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    if (ctx->d_ht_keys) cudaFree(ctx->d_ht_keys);
    if (ctx->d_ht_vals) cudaFree(ctx->d_ht_vals);
    if (ctx->d_positions) cudaFree(ctx->d_positions);
    if (ctx->d_seed_q_nt4) cudaFree(ctx->d_seed_q_nt4);
    if (ctx->d_seed_q_offs) cudaFree(ctx->d_seed_q_offs);
    if (ctx->d_seed_cnts) cudaFree(ctx->d_seed_cnts);
    if (ctx->d_dedup_len) cudaFree(ctx->d_dedup_len);
    if (ctx->d_small_ids) cudaFree(ctx->d_small_ids);
    if (ctx->d_large_ids) cudaFree(ctx->d_large_ids);
    if (ctx->d_offsets) cudaFree(ctx->d_offsets);
    if (ctx->d_rid_rev) cudaFree(ctx->d_rid_rev);
    if (ctx->d_x) cudaFree(ctx->d_x);
    if (ctx->d_y) cudaFree(ctx->d_y);
    if (ctx->d_w) cudaFree(ctx->d_w);
    if (ctx->d_out_f) cudaFree(ctx->d_out_f);
    if (ctx->d_out_p) cudaFree(ctx->d_out_p);
    if (ctx->d_q_pool) cudaFree(ctx->d_q_pool);
    if (ctx->d_t_pool) cudaFree(ctx->d_t_pool);
    if (ctx->d_tasks) cudaFree(ctx->d_tasks);
    if (ctx->d_results) cudaFree(ctx->d_results);
    if (ctx->d_cigar_pool) cudaFree(ctx->d_cigar_pool);
    if (ctx->d_dp_slab) cudaFree(ctx->d_dp_slab);
    if (ctx->d_tb_slab) cudaFree(ctx->d_tb_slab);
    delete ctx;
}

MM2_API int32_t mm2_cuda_upload_index(
    void* vctx,
    const uint64_t* ht_keys,
    const uint64_t* ht_vals,
    size_t ht_cap,
    const uint64_t* positions,
    size_t pos_len,
    int32_t k,
    int32_t w
) {
    GpuCtx* ctx = (GpuCtx*)vctx;
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) return (int32_t)err;

    if (ctx->d_ht_keys) { cudaFree(ctx->d_ht_keys); ctx->d_ht_keys = nullptr; }
    if (ctx->d_ht_vals) { cudaFree(ctx->d_ht_vals); ctx->d_ht_vals = nullptr; }
    if (ctx->d_positions) { cudaFree(ctx->d_positions); ctx->d_positions = nullptr; }
    ctx->idx_loaded = false;

    if ((err = cudaMalloc(&ctx->d_ht_keys, ht_cap * sizeof(uint64_t))) != cudaSuccess) return (int32_t)err;
    if ((err = cudaMalloc(&ctx->d_ht_vals, ht_cap * sizeof(uint64_t))) != cudaSuccess) return (int32_t)err;
    size_t pos_bytes = (pos_len > 0 ? pos_len : 1) * sizeof(uint64_t);
    if ((err = cudaMalloc(&ctx->d_positions, pos_bytes)) != cudaSuccess) return (int32_t)err;

    cudaStream_t st = ctx->stream;
    cudaMemcpyAsync(ctx->d_ht_keys, ht_keys, ht_cap * sizeof(uint64_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(ctx->d_ht_vals, ht_vals, ht_cap * sizeof(uint64_t), cudaMemcpyHostToDevice, st);
    if (pos_len > 0) {
        cudaMemcpyAsync(ctx->d_positions, positions, pos_len * sizeof(uint64_t), cudaMemcpyHostToDevice, st);
    }
    err = cudaStreamSynchronize(st);
    if (err != cudaSuccess) return (int32_t)err;

    ctx->idx_ht_mask = (uint64_t)(ht_cap - 1);
    ctx->idx_k = k;
    ctx->idx_w = w;
    ctx->idx_loaded = true;
    return 0;
}

MM2_API int32_t mm2_cuda_seed_count_batch(
    void* vctx,
    const uint8_t* q_nt4, size_t q_bytes,
    const uint32_t* q_offs, int32_t n_reads,
    uint32_t* out_cnts
) {
    if (n_reads <= 0) return 0;
    GpuCtx* ctx = (GpuCtx*)vctx;
    if (!ctx->idx_loaded) return -1;
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) return (int32_t)err;

    int rc = 0;
    if ((rc = ensure_buf((void**)&ctx->d_seed_q_nt4, &ctx->cap_seed_q_nt4, q_bytes > 0 ? q_bytes : 1))) return rc;
    if ((rc = ensure_buf((void**)&ctx->d_seed_q_offs, &ctx->cap_seed_q_offs, (size_t)(n_reads + 1) * sizeof(uint32_t)))) return rc;
    if ((rc = ensure_buf((void**)&ctx->d_seed_cnts, &ctx->cap_seed_cnts, (size_t)n_reads * sizeof(uint32_t)))) return rc;

    cudaStream_t st = ctx->stream;
    if (q_bytes > 0)
        cudaMemcpyAsync(ctx->d_seed_q_nt4, q_nt4, q_bytes, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(ctx->d_seed_q_offs, q_offs, (size_t)(n_reads + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, st);

    int threads = 128;
    int blocks = (n_reads + threads - 1) / threads;
    k_sketch_seed_count<<<blocks, threads, 0, st>>>(
        ctx->d_seed_q_nt4, ctx->d_seed_q_offs, n_reads,
        ctx->idx_k, ctx->idx_w,
        ctx->d_ht_keys, ctx->d_ht_vals, ctx->idx_ht_mask,
        ctx->d_seed_cnts);

    cudaMemcpyAsync(out_cnts, ctx->d_seed_cnts, (size_t)n_reads * sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    err = cudaStreamSynchronize(st);
    return (int32_t)err;
}

MM2_API int32_t mm2_cuda_seed_emit_and_chain_batch(
    void* vctx,
    int32_t n_reads,
    const uint32_t* offsets,
    const uint32_t* small_ids, int32_t n_small,
    const uint32_t* large_ids, int32_t n_large,
    int32_t total_anchors,
    const Mm2ChainParams* p,
    uint32_t* out_dedup_len,
    uint64_t* out_rid_rev,
    int32_t* out_x,
    int32_t* out_y,
    int32_t* out_w,
    int32_t* out_f,
    int32_t* out_p
) {
    if (n_reads <= 0 || total_anchors <= 0) return 0;
    GpuCtx* ctx = (GpuCtx*)vctx;
    if (!ctx->idx_loaded) return -1;
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) return (int32_t)err;

    int rc = 0;
    if ((rc = ensure_buf((void**)&ctx->d_offsets, &ctx->cap_offsets, (size_t)(n_reads + 1) * sizeof(uint32_t)))) return rc;
    if ((rc = ensure_buf((void**)&ctx->d_dedup_len, &ctx->cap_dedup_len, (size_t)n_reads * sizeof(uint32_t)))) return rc;
    if (n_small > 0 && (rc = ensure_buf((void**)&ctx->d_small_ids, &ctx->cap_small_ids, (size_t)n_small * sizeof(uint32_t)))) return rc;
    if (n_large > 0 && (rc = ensure_buf((void**)&ctx->d_large_ids, &ctx->cap_large_ids, (size_t)n_large * sizeof(uint32_t)))) return rc;

    if ((size_t)total_anchors > ctx->cap_anchors) {
        size_t n_cap = (size_t)total_anchors + ((size_t)total_anchors >> 2) + 4096;
        if (ctx->d_rid_rev) cudaFree(ctx->d_rid_rev);
        if (ctx->d_x) cudaFree(ctx->d_x);
        if (ctx->d_y) cudaFree(ctx->d_y);
        if (ctx->d_w) cudaFree(ctx->d_w);
        if (ctx->d_out_f) cudaFree(ctx->d_out_f);
        if (ctx->d_out_p) cudaFree(ctx->d_out_p);
        ctx->d_rid_rev = nullptr; ctx->d_x = ctx->d_y = ctx->d_w = ctx->d_out_f = ctx->d_out_p = nullptr;
        ctx->cap_anchors = 0;
        if ((err = cudaMalloc(&ctx->d_rid_rev, n_cap * sizeof(uint64_t))) != cudaSuccess) return (int32_t)err;
        if ((err = cudaMalloc(&ctx->d_x, n_cap * sizeof(int32_t))) != cudaSuccess) return (int32_t)err;
        if ((err = cudaMalloc(&ctx->d_y, n_cap * sizeof(int32_t))) != cudaSuccess) return (int32_t)err;
        if ((err = cudaMalloc(&ctx->d_w, n_cap * sizeof(int32_t))) != cudaSuccess) return (int32_t)err;
        if ((err = cudaMalloc(&ctx->d_out_f, n_cap * sizeof(int32_t))) != cudaSuccess) return (int32_t)err;
        if ((err = cudaMalloc(&ctx->d_out_p, n_cap * sizeof(int32_t))) != cudaSuccess) return (int32_t)err;
        ctx->cap_anchors = n_cap;
    }

    cudaStream_t st = ctx->stream;
    cudaMemcpyAsync(ctx->d_offsets, offsets, (size_t)(n_reads + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    if (n_small > 0)
        cudaMemcpyAsync(ctx->d_small_ids, small_ids, (size_t)n_small * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    if (n_large > 0)
        cudaMemcpyAsync(ctx->d_large_ids, large_ids, (size_t)n_large * sizeof(uint32_t), cudaMemcpyHostToDevice, st);

    int threads = 128;
    int blocks = (n_reads + threads - 1) / threads;
    k_sketch_seed_emit_sort<<<blocks, threads, 0, st>>>(
        ctx->d_seed_q_nt4, ctx->d_seed_q_offs, n_reads,
        ctx->idx_k, ctx->idx_w,
        ctx->d_ht_keys, ctx->d_ht_vals, ctx->d_positions, ctx->idx_ht_mask,
        ctx->d_offsets,
        ctx->d_rid_rev, ctx->d_x, ctx->d_y, ctx->d_w, ctx->d_dedup_len);

    if (n_small > 0) {
        int b_s = (n_small + 127) / 128;
        k_chain_dp_small<<<b_s, 128, 0, st>>>(
            ctx->d_small_ids, n_small, ctx->d_offsets, ctx->d_dedup_len,
            ctx->d_rid_rev, ctx->d_x, ctx->d_y, ctx->d_w,
            *p, ctx->d_out_f, ctx->d_out_p);
    }
    if (n_large > 0) {
        int b_l = (n_large + 3) / 4;
        k_chain_dp_warp<<<b_l, 128, 0, st>>>(
            ctx->d_large_ids, n_large, ctx->d_offsets, ctx->d_dedup_len,
            ctx->d_rid_rev, ctx->d_x, ctx->d_y, ctx->d_w,
            *p, ctx->d_out_f, ctx->d_out_p);
    }

    cudaMemcpyAsync(out_dedup_len, ctx->d_dedup_len, (size_t)n_reads * sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_rid_rev, ctx->d_rid_rev, (size_t)total_anchors * sizeof(uint64_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_x, ctx->d_x, (size_t)total_anchors * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_y, ctx->d_y, (size_t)total_anchors * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_w, ctx->d_w, (size_t)total_anchors * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_f, ctx->d_out_f, (size_t)total_anchors * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_p, ctx->d_out_p, (size_t)total_anchors * sizeof(int32_t), cudaMemcpyDeviceToHost, st);

    err = cudaStreamSynchronize(st);
    return (int32_t)err;
}

MM2_API int32_t mm2_cuda_chain_dp_batch(
    void* vctx,
    int32_t n_reads,
    const uint32_t* offsets,
    const uint32_t* small_ids, int32_t n_small,
    const uint32_t* large_ids, int32_t n_large,
    const uint64_t* rid_rev,
    const int32_t* x,
    const int32_t* y,
    const int32_t* w,
    int32_t total_anchors,
    const Mm2ChainParams* p,
    int32_t* out_f,
    int32_t* out_p
) {
    if (n_reads <= 0 || total_anchors <= 0) return 0;
    GpuCtx* ctx = (GpuCtx*)vctx;
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) return (int32_t)err;

    int rc = 0;
    if ((rc = ensure_buf((void**)&ctx->d_offsets, &ctx->cap_offsets, (size_t)(n_reads + 1) * sizeof(uint32_t)))) return rc;
    if (n_small > 0 && (rc = ensure_buf((void**)&ctx->d_small_ids, &ctx->cap_small_ids, (size_t)n_small * sizeof(uint32_t)))) return rc;
    if (n_large > 0 && (rc = ensure_buf((void**)&ctx->d_large_ids, &ctx->cap_large_ids, (size_t)n_large * sizeof(uint32_t)))) return rc;

    if ((size_t)total_anchors > ctx->cap_anchors) {
        size_t n_cap = (size_t)total_anchors + ((size_t)total_anchors >> 2) + 4096;
        if (ctx->d_rid_rev) cudaFree(ctx->d_rid_rev);
        if (ctx->d_x) cudaFree(ctx->d_x);
        if (ctx->d_y) cudaFree(ctx->d_y);
        if (ctx->d_w) cudaFree(ctx->d_w);
        if (ctx->d_out_f) cudaFree(ctx->d_out_f);
        if (ctx->d_out_p) cudaFree(ctx->d_out_p);
        ctx->d_rid_rev = nullptr; ctx->d_x = ctx->d_y = ctx->d_w = ctx->d_out_f = ctx->d_out_p = nullptr;
        ctx->cap_anchors = 0;
        if ((err = cudaMalloc(&ctx->d_rid_rev, n_cap * sizeof(uint64_t))) != cudaSuccess) return (int32_t)err;
        if ((err = cudaMalloc(&ctx->d_x, n_cap * sizeof(int32_t))) != cudaSuccess) return (int32_t)err;
        if ((err = cudaMalloc(&ctx->d_y, n_cap * sizeof(int32_t))) != cudaSuccess) return (int32_t)err;
        if ((err = cudaMalloc(&ctx->d_w, n_cap * sizeof(int32_t))) != cudaSuccess) return (int32_t)err;
        if ((err = cudaMalloc(&ctx->d_out_f, n_cap * sizeof(int32_t))) != cudaSuccess) return (int32_t)err;
        if ((err = cudaMalloc(&ctx->d_out_p, n_cap * sizeof(int32_t))) != cudaSuccess) return (int32_t)err;
        ctx->cap_anchors = n_cap;
    }

    cudaStream_t st = ctx->stream;
    cudaMemcpyAsync(ctx->d_offsets, offsets, (size_t)(n_reads + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    if (n_small > 0)
        cudaMemcpyAsync(ctx->d_small_ids, small_ids, (size_t)n_small * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    if (n_large > 0)
        cudaMemcpyAsync(ctx->d_large_ids, large_ids, (size_t)n_large * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(ctx->d_rid_rev, rid_rev, (size_t)total_anchors * sizeof(uint64_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(ctx->d_x, x, (size_t)total_anchors * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(ctx->d_y, y, (size_t)total_anchors * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(ctx->d_w, w, (size_t)total_anchors * sizeof(int32_t), cudaMemcpyHostToDevice, st);

    if (n_small > 0) {
        int threads = 128;
        int blocks = (n_small + threads - 1) / threads;
        k_chain_dp_small<<<blocks, threads, 0, st>>>(
            ctx->d_small_ids, n_small, ctx->d_offsets, nullptr,
            ctx->d_rid_rev, ctx->d_x, ctx->d_y, ctx->d_w,
            *p, ctx->d_out_f, ctx->d_out_p);
    }
    if (n_large > 0) {
        int threads = 128; /* 4 warps per block */
        int blocks = (n_large + 3) / 4;
        k_chain_dp_warp<<<blocks, threads, 0, st>>>(
            ctx->d_large_ids, n_large, ctx->d_offsets, nullptr,
            ctx->d_rid_rev, ctx->d_x, ctx->d_y, ctx->d_w,
            *p, ctx->d_out_f, ctx->d_out_p);
    }

    cudaMemcpyAsync(out_f, ctx->d_out_f, (size_t)total_anchors * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_p, ctx->d_out_p, (size_t)total_anchors * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    err = cudaStreamSynchronize(st);
    return (int32_t)err;
}

MM2_API int32_t mm2_cuda_ksw2_extd2_batch(
    void* vctx,
    const uint8_t* q_pool, size_t q_pool_bytes,
    const uint8_t* t_pool, size_t t_pool_bytes,
    const Mm2AlignTask* tasks, int32_t n_tasks,
    const Mm2AlignParams* base_p,
    int32_t max_qlen_hint,
    int32_t max_tb_bytes_hint,
    uint32_t* cigar_pool, size_t cigar_pool_len,
    Mm2AlignResult* results
) {
    if (n_tasks <= 0) return 0;
    GpuCtx* ctx = (GpuCtx*)vctx;
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) return (int32_t)err;

    int rc = 0;
    if ((rc = ensure_buf((void**)&ctx->d_q_pool, &ctx->cap_q_pool, q_pool_bytes > 0 ? q_pool_bytes : 1))) return rc;
    if ((rc = ensure_buf((void**)&ctx->d_t_pool, &ctx->cap_t_pool, t_pool_bytes > 0 ? t_pool_bytes : 1))) return rc;
    if ((rc = ensure_buf((void**)&ctx->d_tasks, &ctx->cap_tasks, (size_t)n_tasks * sizeof(Mm2AlignTask)))) return rc;
    if ((rc = ensure_buf((void**)&ctx->d_results, &ctx->cap_results, (size_t)n_tasks * sizeof(Mm2AlignResult)))) return rc;
    if ((rc = ensure_buf((void**)&ctx->d_cigar_pool, &ctx->cap_cigar_pool, (cigar_pool_len > 0 ? cigar_pool_len : 1) * sizeof(uint32_t)))) return rc;

    /* Persistent warp grid sized to saturate GPU without blowing VRAM */
    int warps_per_block = 4;
    int target_warps = ctx->sms * 16;
    if (target_warps > n_tasks) target_warps = n_tasks;
    if (target_warps < 1) target_warps = 1;
    int blocks = (target_warps + warps_per_block - 1) / warps_per_block;
    int active_warps = blocks * warps_per_block;

    int32_t q_cap = max_qlen_hint > 64 ? max_qlen_hint : 64;
    if (q_cap > 4096) q_cap = 4096;
    size_t dp_per_warp_i32 = (size_t)15 * (size_t)(q_cap + 4);
    size_t tb_per_warp_bytes = max_tb_bytes_hint > 4096 ? (size_t)max_tb_bytes_hint : 4096;
    if (tb_per_warp_bytes > 262144) tb_per_warp_bytes = 262144;

    /* Clamp active_warps if scratch exceeds 512 MiB */
    size_t per_warp_total = dp_per_warp_i32 * sizeof(int32_t) + tb_per_warp_bytes;
    size_t max_slab = (size_t)512 * 1024 * 1024;
    if ((size_t)active_warps * per_warp_total > max_slab) {
        active_warps = (int)(max_slab / per_warp_total);
        if (active_warps < warps_per_block) active_warps = warps_per_block;
        blocks = active_warps / warps_per_block;
        active_warps = blocks * warps_per_block;
    }

    if ((rc = ensure_buf((void**)&ctx->d_dp_slab, &ctx->cap_dp_slab, (size_t)active_warps * dp_per_warp_i32 * sizeof(int32_t)))) return rc;
    if ((rc = ensure_buf((void**)&ctx->d_tb_slab, &ctx->cap_tb_slab, (size_t)active_warps * tb_per_warp_bytes))) return rc;

    cudaStream_t st = ctx->stream;
    if (q_pool_bytes > 0)
        cudaMemcpyAsync(ctx->d_q_pool, q_pool, q_pool_bytes, cudaMemcpyHostToDevice, st);
    if (t_pool_bytes > 0)
        cudaMemcpyAsync(ctx->d_t_pool, t_pool, t_pool_bytes, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(ctx->d_tasks, tasks, (size_t)n_tasks * sizeof(Mm2AlignTask), cudaMemcpyHostToDevice, st);

    k_ksw2_extd2_warp<<<blocks, warps_per_block * 32, 0, st>>>(
        ctx->d_q_pool, ctx->d_t_pool, ctx->d_tasks, n_tasks,
        *base_p, ctx->d_dp_slab, dp_per_warp_i32,
        ctx->d_tb_slab, tb_per_warp_bytes,
        ctx->d_cigar_pool, ctx->d_results);

    if (cigar_pool_len > 0)
        cudaMemcpyAsync(cigar_pool, ctx->d_cigar_pool, cigar_pool_len * sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(results, ctx->d_results, (size_t)n_tasks * sizeof(Mm2AlignResult), cudaMemcpyDeviceToHost, st);

    err = cudaStreamSynchronize(st);
    return (int32_t)err;
}
