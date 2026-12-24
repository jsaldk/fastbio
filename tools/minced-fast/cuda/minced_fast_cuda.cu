#include "minced_fast_cuda.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#ifndef MINCED_CUDA_FLAVOR
#define MINCED_CUDA_FLAVOR "cuda13"
#endif

#define EXPORT __attribute__((visibility("default")))

static constexpr uint32_t KMER_INVALID = 0xFFFFFFFFu;
static constexpr uint32_t KMER_PAD     = 0xFFFFFFFEu;
static constexpr uint32_t BLOCK_THREADS = 256u;
static constexpr uint32_t TILE_BASES    = 2048u;
static constexpr uint32_t SMEM_MAX_LAG  = 512u;

struct TileDesc {
    uint64_t seq_offset;
    uint32_t contig_id;
    uint32_t tile_start;
    uint32_t tile_len;
    uint32_t contig_len;
};

__device__ __forceinline__ uint32_t base_code(uint8_t c) {
    switch (c) {
        case 'A': case 'a': return 0u;
        case 'C': case 'c': return 1u;
        case 'G': case 'g': return 2u;
        case 'T': case 't': return 3u;
        default: return 4u;
    }
}

__global__ void kernel_crispr_seed_scan_smem(
    const uint8_t *__restrict__ flat_seq,
    const TileDesc *__restrict__ tiles,
    uint32_t num_tiles,
    uint32_t k,
    uint32_t step,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t *__restrict__ out_cids,
    uint32_t *__restrict__ out_pos,
    uint32_t max_hits,
    uint32_t *__restrict__ hit_count
) {
    uint32_t tid_blk = blockIdx.x;
    if (tid_blk >= num_tiles) return;

    const TileDesc td = tiles[tid_blk];
    const uint32_t max_kmer_start = td.contig_len - k;
    const uint32_t last_i = td.tile_start + ((td.tile_len - 1u) / step) * step;
    uint32_t max_j = last_i + d_max;
    if (max_j > max_kmer_start) max_j = max_kmer_start;
    const uint32_t n_kmers = max_j - td.tile_start + 1u;
    const uint32_t n_bytes = n_kmers + k - 1u;

    /* Shared memory layout: [uint32_t s_kmers[TILE_BASES + SMEM_MAX_LAG + 16]] + [uint8_t s_seq[TILE_BASES + SMEM_MAX_LAG + 16]] */
    __shared__ uint32_t s_kmers[TILE_BASES + SMEM_MAX_LAG + 16u];
    __shared__ uint8_t  s_seq[TILE_BASES + SMEM_MAX_LAG + 32u];

    const uint8_t *g_ptr = flat_seq + td.seq_offset + td.tile_start;
    for (uint32_t off = threadIdx.x; off < n_bytes; off += BLOCK_THREADS) {
        s_seq[off] = g_ptr[off];
    }
    __syncthreads();

    for (uint32_t off = threadIdx.x; off < n_kmers; off += BLOCK_THREADS) {
        uint32_t code = 0u;
        uint32_t valid = 1u;
        #pragma unroll
        for (uint32_t j = 0; j < 9u; j++) {
            if (j < k) {
                uint32_t b = base_code(s_seq[off + j]);
                if (b < 4u) {
                    code = (code << 2u) | b;
                } else {
                    valid = 0u;
                }
            }
        }
        s_kmers[off] = valid ? code : KMER_INVALID;
    }
    const uint32_t pad_end = (last_i - td.tile_start) + d_max + 1u;
    for (uint32_t off = n_kmers + threadIdx.x; off < pad_end; off += BLOCK_THREADS) {
        s_kmers[off] = KMER_PAD;
    }
    __syncthreads();

    for (uint32_t sidx = threadIdx.x; ; sidx += BLOCK_THREADS) {
        uint32_t rel = sidx * step;
        if (rel >= td.tile_len) break;
        uint32_t q = s_kmers[rel];
        if (q == KMER_INVALID) continue;
        uint32_t found = 0u;
        const uint32_t *win = s_kmers + rel + d_min;
        const uint32_t wlen = (d_max - d_min) + 1u;
        #pragma unroll 8
        for (uint32_t o = 0; o < wlen; o++) {
            if (win[o] == q) {
                found = 1u;
                break;
            }
        }
        if (found) {
            uint32_t idx = atomicAdd(hit_count, 1u);
            if (idx < max_hits) {
                out_cids[idx] = td.contig_id;
                out_pos[idx] = td.tile_start + rel;
            }
        }
    }
}

__device__ __forceinline__ uint32_t load_kmer_global(const uint8_t *p, uint32_t k) {
    uint32_t code = 0u;
    for (uint32_t j = 0; j < k; j++) {
        uint32_t b = base_code(p[j]);
        if (b >= 4u) return KMER_INVALID;
        code = (code << 2u) | b;
    }
    return code;
}

__global__ void kernel_crispr_seed_scan_general(
    const uint8_t *__restrict__ flat_seq,
    const TileDesc *__restrict__ tiles,
    uint32_t num_tiles,
    uint32_t k,
    uint32_t step,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t *__restrict__ out_cids,
    uint32_t *__restrict__ out_pos,
    uint32_t max_hits,
    uint32_t *__restrict__ hit_count
) {
    uint32_t tid_blk = blockIdx.x;
    if (tid_blk >= num_tiles) return;
    const TileDesc td = tiles[tid_blk];
    const uint8_t *c_ptr = flat_seq + td.seq_offset;
    const uint32_t max_kmer_start = td.contig_len - k;

    for (uint32_t sidx = threadIdx.x; ; sidx += BLOCK_THREADS) {
        uint32_t rel = sidx * step;
        if (rel >= td.tile_len) break;
        uint32_t i = td.tile_start + rel;
        uint32_t q = load_kmer_global(c_ptr + i, k);
        if (q == KMER_INVALID) continue;
        uint32_t j_end = i + d_max;
        if (j_end > max_kmer_start) j_end = max_kmer_start;
        uint32_t found = 0u;
        for (uint32_t j = i + d_min; j <= j_end; j++) {
            if (load_kmer_global(c_ptr + j, k) == q) {
                found = 1u;
                break;
            }
        }
        if (found) {
            uint32_t idx = atomicAdd(hit_count, 1u);
            if (idx < max_hits) {
                out_cids[idx] = td.contig_id;
                out_pos[idx] = i;
            }
        }
    }
}

struct DeviceWorkspace {
    uint8_t  *d_seq = nullptr;
    size_t    cap_seq = 0;
    TileDesc *d_tiles = nullptr;
    size_t    cap_tiles = 0;
    uint32_t *d_cids = nullptr;
    uint32_t *d_pos = nullptr;
    size_t    cap_hits = 0;
    uint32_t *d_hit_count = nullptr;
};

static DeviceWorkspace g_ws;

static int ensure_workspace(size_t need_seq, size_t need_tiles, size_t need_hits) {
    if (!g_ws.d_hit_count) {
        if (cudaMalloc(&g_ws.d_hit_count, sizeof(uint32_t)) != cudaSuccess) {
            return MINCED_CUDA_ERR_OOM;
        }
    }
    if (need_seq > g_ws.cap_seq) {
        if (g_ws.d_seq) cudaFree(g_ws.d_seq);
        g_ws.d_seq = nullptr;
        g_ws.cap_seq = 0;
        if (cudaMalloc(&g_ws.d_seq, need_seq) != cudaSuccess) {
            return MINCED_CUDA_ERR_OOM;
        }
        g_ws.cap_seq = need_seq;
    }
    if (need_tiles > g_ws.cap_tiles) {
        if (g_ws.d_tiles) cudaFree(g_ws.d_tiles);
        g_ws.d_tiles = nullptr;
        g_ws.cap_tiles = 0;
        if (cudaMalloc(&g_ws.d_tiles, need_tiles * sizeof(TileDesc)) != cudaSuccess) {
            return MINCED_CUDA_ERR_OOM;
        }
        g_ws.cap_tiles = need_tiles;
    }
    if (need_hits > g_ws.cap_hits) {
        if (g_ws.d_cids) cudaFree(g_ws.d_cids);
        if (g_ws.d_pos) cudaFree(g_ws.d_pos);
        g_ws.d_cids = nullptr;
        g_ws.d_pos = nullptr;
        g_ws.cap_hits = 0;
        if (cudaMalloc(&g_ws.d_cids, need_hits * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&g_ws.d_pos, need_hits * sizeof(uint32_t)) != cudaSuccess) {
            if (g_ws.d_cids) cudaFree(g_ws.d_cids);
            if (g_ws.d_pos) cudaFree(g_ws.d_pos);
            g_ws.d_cids = nullptr;
            g_ws.d_pos = nullptr;
            return MINCED_CUDA_ERR_OOM;
        }
        g_ws.cap_hits = need_hits;
    }
    return MINCED_CUDA_OK;
}

extern "C" {

EXPORT const char *minced_cuda_flavor(void) {
    return MINCED_CUDA_FLAVOR;
}

EXPORT int minced_cuda_probe(
    int *device_count,
    char *name_buf,
    size_t name_cap,
    int *cc_major,
    int *cc_minor
) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        if (device_count) *device_count = 0;
        return MINCED_CUDA_ERR_INIT;
    }
    if (device_count) *device_count = count;
    cudaDeviceProp prop;
    memset(&prop, 0, sizeof(prop));
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return MINCED_CUDA_ERR_INIT;
    }
    if (name_buf && name_cap > 0) {
        strncpy(name_buf, prop.name, name_cap - 1);
        name_buf[name_cap - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return MINCED_CUDA_OK;
}

EXPORT int minced_cuda_scan_batch(
    const uint8_t *flat_seq,
    size_t total_len,
    const uint64_t *contig_offsets,
    const uint32_t *contig_lens,
    uint32_t num_contigs,
    uint32_t k,
    uint32_t step,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t *out_contig_ids,
    uint32_t *out_positions,
    uint32_t max_hits,
    uint32_t *out_hit_count
) {
    if (!out_hit_count) return MINCED_CUDA_ERR_PARAM;
    *out_hit_count = 0;
    if (k < 1u || k > 9u || step == 0u || d_min > d_max) {
        return MINCED_CUDA_ERR_PARAM;
    }
    if (num_contigs == 0u || total_len == 0u) {
        return MINCED_CUDA_OK;
    }
    if (!flat_seq || !contig_offsets || !contig_lens) {
        return MINCED_CUDA_ERR_PARAM;
    }

    std::vector<TileDesc> tiles;
    tiles.reserve((total_len / TILE_BASES) + num_contigs + 1u);

    for (uint32_t c = 0; c < num_contigs; c++) {
        uint32_t clen = contig_lens[c];
        if (clen < d_min + k) continue;
        uint32_t valid_excl = clen - d_min - k + 1u;
        uint64_t coff = contig_offsets[c];
        uint32_t t_start = 0u;
        while (t_start < valid_excl) {
            uint32_t t_end = t_start + TILE_BASES;
            if (t_end > valid_excl) t_end = valid_excl;
            uint32_t last_i = t_start + ((t_end - 1u - t_start) / step) * step;
            TileDesc td;
            td.seq_offset = coff;
            td.contig_id = c;
            td.tile_start = t_start;
            td.tile_len = (last_i - t_start) + 1u;
            td.contig_len = clen;
            tiles.push_back(td);
            uint64_t next_start = (uint64_t)last_i + (uint64_t)step;
            if (next_start >= valid_excl) break;
            t_start = (uint32_t)next_start;
        }
    }

    if (tiles.empty()) {
        *out_hit_count = 0;
        return MINCED_CUDA_OK;
    }

    size_t alloc_hits = (max_hits > 0u) ? (size_t)max_hits : 1u;
    int ws_rc = ensure_workspace(total_len, tiles.size(), alloc_hits);
    if (ws_rc != MINCED_CUDA_OK) return ws_rc;

    if (cudaMemcpy(g_ws.d_seq, flat_seq, total_len, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_ws.d_tiles, tiles.data(), tiles.size() * sizeof(TileDesc), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_ws.d_hit_count, 0, sizeof(uint32_t)) != cudaSuccess) {
        return MINCED_CUDA_ERR_LAUNCH;
    }

    uint32_t n_tiles = (uint32_t)tiles.size();
    if (d_max <= SMEM_MAX_LAG) {
        kernel_crispr_seed_scan_smem<<<n_tiles, BLOCK_THREADS>>>(
            g_ws.d_seq, g_ws.d_tiles, n_tiles, k, step, d_min, d_max,
            g_ws.d_cids, g_ws.d_pos, max_hits, g_ws.d_hit_count
        );
    } else {
        kernel_crispr_seed_scan_general<<<n_tiles, BLOCK_THREADS>>>(
            g_ws.d_seq, g_ws.d_tiles, n_tiles, k, step, d_min, d_max,
            g_ws.d_cids, g_ws.d_pos, max_hits, g_ws.d_hit_count
        );
    }

    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return MINCED_CUDA_ERR_LAUNCH;
    }

    uint32_t h_count = 0u;
    if (cudaMemcpy(&h_count, g_ws.d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return MINCED_CUDA_ERR_LAUNCH;
    }
    *out_hit_count = h_count;
    if (h_count > max_hits) {
        return MINCED_CUDA_ERR_OVERFLOW;
    }
    if (h_count > 0u) {
        if (cudaMemcpy(out_contig_ids, g_ws.d_cids, (size_t)h_count * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_positions, g_ws.d_pos, (size_t)h_count * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return MINCED_CUDA_ERR_LAUNCH;
        }
    }
    return MINCED_CUDA_OK;
}

EXPORT void minced_cuda_cleanup(void) {
    if (g_ws.d_seq) cudaFree(g_ws.d_seq);
    if (g_ws.d_tiles) cudaFree(g_ws.d_tiles);
    if (g_ws.d_cids) cudaFree(g_ws.d_cids);
    if (g_ws.d_pos) cudaFree(g_ws.d_pos);
    if (g_ws.d_hit_count) cudaFree(g_ws.d_hit_count);
    g_ws = DeviceWorkspace{};
}

} /* extern "C" */
