#include <stdint.h>

#define ROLL_BASE 131ULL

struct GpuOverlapEdge {
    uint32_t q_idx;
    uint32_t t_idx;
    uint32_t s1;
    uint32_t ori;
    uint32_t len;
    uint32_t _pad;
};

__device__ __forceinline__ uint64_t dev_roll_pow(uint32_t m) {
    uint64_t p = 1ULL;
    for (uint32_t i = 1; i < m; i++) {
        p *= ROLL_BASE;
    }
    return p;
}

__device__ __forceinline__ uint64_t dev_hash_prefix(const uint8_t *seq, uint32_t m) {
    uint64_t h = 0ULL;
    for (uint32_t i = 0; i < m; i++) {
        h = h * ROLL_BASE + (uint64_t)seq[i] + 1ULL;
    }
    return h;
}

__device__ __forceinline__ int dev_prefix_eq(const uint8_t *a, const uint8_t *b, uint32_t len) {
    uint32_t i = 0;
    for (; i + 4 <= len; i += 4) {
        if (a[i] != b[i] || a[i + 1] != b[i + 1] || a[i + 2] != b[i + 2] || a[i + 3] != b[i + 3]) {
            return 0;
        }
    }
    for (; i < len; i++) {
        if (a[i] != b[i]) return 0;
    }
    return 1;
}

extern "C" __global__ void sga_find_exact_overlaps_kernel(
    const uint8_t *__restrict__ seqs_flat,
    const uint32_t *__restrict__ offsets,
    uint32_t n_reads,
    uint32_t min_overlap,
    uint64_t pow_m,
    const uint64_t *__restrict__ bucket_hashes,
    const uint32_t *__restrict__ bucket_offsets,
    const uint32_t *__restrict__ bucket_targets,
    uint32_t table_mask,
    uint32_t edge_cap,
    GpuOverlapEdge *__restrict__ out_edges,
    uint32_t *__restrict__ out_count
) {
    uint32_t q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_idx >= n_reads) return;

    uint32_t q_start = offsets[q_idx];
    uint32_t q_end = offsets[q_idx + 1];
    uint32_t q_len = q_end - q_start;
    if (q_len < min_overlap) return;

    uint32_t max_s1 = q_len - min_overlap;
    const uint8_t *q_fwd = seqs_flat + q_start;

    // Pass 1: fwd(q) suffix -> fwd(t) prefix (ori=0) and fwd(q) suffix -> rc(t) prefix (ori=1, 3'-3')
    uint64_t h = dev_hash_prefix(q_fwd, min_overlap);
    uint32_t bad_n = 0;
    for (uint32_t i = 0; i < min_overlap; i++) {
        if (q_fwd[i] >= 4) bad_n++;
    }
    for (uint32_t s1 = 0; s1 <= max_s1; s1++) {
        if (bad_n == 0) {
            uint32_t ov_len = q_len - s1;
            uint32_t b = (uint32_t)(h & (uint64_t)table_mask);
            uint32_t bs = bucket_offsets[b];
            uint32_t be = bucket_offsets[b + 1];
            for (uint32_t p = bs; p < be; p++) {
                if (bucket_hashes[p] != h) continue;
                uint32_t t_raw = bucket_targets[p];
                uint32_t t_idx = (t_raw < n_reads) ? t_raw : (t_raw - n_reads);
                uint32_t ori = (t_raw < n_reads) ? 0u : 1u;
                if (t_idx == q_idx && ori == 0u) continue;
                if (ori == 1u && q_idx >= t_idx) continue;
                uint32_t ts = offsets[t_raw];
                uint32_t te = offsets[t_raw + 1];
                uint32_t t_len = te - ts;
                if (ov_len > t_len) continue;
                if (dev_prefix_eq(q_fwd + s1, seqs_flat + ts, ov_len)) {
                    uint32_t dst = atomicAdd(out_count, 1u);
                    if (dst < edge_cap) {
                        GpuOverlapEdge e;
                        e.q_idx = q_idx;
                        e.t_idx = t_idx;
                        e.s1 = s1;
                        e.ori = ori;
                        e.len = ov_len;
                        e._pad = 0;
                        out_edges[dst] = e;
                    }
                }
            }
        }
        if (s1 < max_s1) {
            uint8_t old_b = q_fwd[s1];
            uint8_t new_b = q_fwd[s1 + min_overlap];
            if (old_b >= 4) bad_n--;
            if (new_b >= 4) bad_n++;
            h = (h - ((uint64_t)old_b + 1ULL) * pow_m) * ROLL_BASE + (uint64_t)new_b + 1ULL;
        }
    }

    // Pass 2: rc(q) suffix -> fwd(t) prefix (5'-5', ori=2)
    uint32_t qr_start = offsets[q_idx + n_reads];
    const uint8_t *q_rc = seqs_flat + qr_start;
    h = dev_hash_prefix(q_rc, min_overlap);
    bad_n = 0;
    for (uint32_t i = 0; i < min_overlap; i++) {
        if (q_rc[i] >= 4) bad_n++;
    }
    for (uint32_t s1 = 0; s1 <= max_s1; s1++) {
        if (bad_n == 0) {
            uint32_t ov_len = q_len - s1;
            uint32_t b = (uint32_t)(h & (uint64_t)table_mask);
            uint32_t bs = bucket_offsets[b];
            uint32_t be = bucket_offsets[b + 1];
            for (uint32_t p = bs; p < be; p++) {
                if (bucket_hashes[p] != h) continue;
                uint32_t t_raw = bucket_targets[p];
                if (t_raw >= n_reads || t_raw <= q_idx) continue;
                uint32_t ts = offsets[t_raw];
                uint32_t te = offsets[t_raw + 1];
                uint32_t t_len = te - ts;
                if (ov_len > t_len) continue;
                if (dev_prefix_eq(q_rc + s1, seqs_flat + ts, ov_len)) {
                    uint32_t dst = atomicAdd(out_count, 1u);
                    if (dst < edge_cap) {
                        GpuOverlapEdge e;
                        e.q_idx = q_idx;
                        e.t_idx = t_raw;
                        e.s1 = s1;
                        e.ori = 2u;
                        e.len = ov_len;
                        e._pad = 0;
                        out_edges[dst] = e;
                    }
                }
            }
        }
        if (s1 < max_s1) {
            uint8_t old_b = q_rc[s1];
            uint8_t new_b = q_rc[s1 + min_overlap];
            if (old_b >= 4) bad_n--;
            if (new_b >= 4) bad_n++;
            h = (h - ((uint64_t)old_b + 1ULL) * pow_m) * ROLL_BASE + (uint64_t)new_b + 1ULL;
        }
    }
}
