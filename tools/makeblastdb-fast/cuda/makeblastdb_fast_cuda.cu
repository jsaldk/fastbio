#include "../include/makeblastdb_fast_cuda.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>

#define EXPORT __attribute__((visibility("default")))

/* Static lookup tables in constant memory */
__constant__ uint8_t D_PROT_LUT[256] = {
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,
    0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,  25,0xFF,0xFF,   0,0xFF,0xFF,
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,   1,   2,   3,   4,   5,   6,   7,    8,   9,  27,  10,  11,  12,  13,  26,
      14,  15,  16,  17,  18,  24,  19,  20,   21,  22,  23,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,   1,   2,   3,   4,   5,   6,   7,    8,   9,  27,  10,  11,  12,  13,  26,
      14,  15,  16,  17,  18,  24,  19,  20,   21,  22,  23,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
};

__constant__ uint8_t D_NUCL4_LUT[256] = {
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,
    0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,   1,  14,   2,  13,0xFF,0xFF,   4,   11,0xFF,0xFF,  12,0xFF,   3,  15,0xFF,
    0xFF,0xFF,   5,   6,   8,   8,   7,   9,   15,  10,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,   1,  14,   2,  13,0xFF,0xFF,   4,   11,0xFF,0xFF,  12,0xFF,   3,  15,0xFF,
    0xFF,0xFF,   5,   6,   8,   8,   7,   9,   15,  10,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
};

__constant__ uint8_t D_NCBISTDAA_TO_ASCII[32] = {
    '-','A','B','C','D','E','F','G','H','I','K','L','M','N','P','Q',
    'R','S','T','V','W','X','Y','Z','U','*','O','J','X','X','X','X'
};

__constant__ uint8_t D_NA2_TO_ASCII[4] = { 'A', 'C', 'G', 'T' };

/* Deterministic position-based 2-bit placeholder for ambiguous NCBI4NA code (identical to CPU). */
__device__ __forceinline__ uint8_t na4_to_2na_det(uint8_t code4, uint32_t pos, uint32_t seq_len) {
    if (code4 == 1) return 0;
    if (code4 == 2) return 1;
    if (code4 == 4) return 2;
    if (code4 == 8) return 3;
    /* SplitMix32 over (pos, seq_len) */
    uint32_t x = pos ^ (seq_len * 0x9E3779B9u) ^ 0x85EBCA6Bu;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    x = x ^ (x >> 16);
    uint8_t choices[4];
    uint32_t nc = 0;
    if (code4 & 1) choices[nc++] = 0;
    if (code4 & 2) choices[nc++] = 1;
    if (code4 & 4) choices[nc++] = 2;
    if (code4 & 8) choices[nc++] = 3;
    if (nc == 0) return (uint8_t)(x & 3u);
    return choices[x % nc];
}

/* Kernel 1: Count valid protein residues per sequence and detect invalid characters. */
__global__ void k_prot_count(
    const uint8_t * __restrict__ raw,
    const uint64_t * __restrict__ starts,
    const uint32_t * __restrict__ raw_lens,
    uint32_t nseq,
    uint32_t * __restrict__ res_lens,
    uint32_t * __restrict__ err_flag) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nseq) return;
    uint64_t st = starts[idx];
    uint32_t rl = raw_lens[idx];
    uint32_t cnt = 0;
    for (uint32_t i = 0; i < rl; i++) {
        uint8_t c = raw[st + i];
        uint8_t v = D_PROT_LUT[c];
        if (v < 0xFE) {
            cnt++;
        } else if (v == 0xFF) {
            atomicCAS(err_flag, 0u, (uint32_t)c | 0x100u);
            return;
        }
    }
    res_lens[idx] = cnt;
}

/* Kernel 2: Encode protein sequences into .psq buffer and optionally compute BLAST sequence hash. */
__global__ void k_prot_encode(
    const uint8_t * __restrict__ raw,
    const uint64_t * __restrict__ starts,
    const uint32_t * __restrict__ raw_lens,
    const uint32_t * __restrict__ seq_offs,
    uint32_t nseq,
    uint8_t * __restrict__ psq,
    int compute_hash,
    uint32_t * __restrict__ hashes) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nseq) return;
    uint64_t st = starts[idx];
    uint32_t rl = raw_lens[idx];
    uint32_t dst = seq_offs[idx];
    uint32_t h = 0;
    for (uint32_t i = 0; i < rl; i++) {
        uint8_t v = D_PROT_LUT[raw[st + i]];
        if (v < 0xFE) {
            psq[dst++] = v;
            if (compute_hash) {
                h = h * 1103515245u + 12345u + (uint32_t)v;
            }
        }
    }
    psq[dst] = 0u; /* BLAST4 trailing sentinel byte */
    if (compute_hash) {
        hashes[idx] = h;
    }
}

/* Tile descriptor for parallel nucleotide 4NA stripping across huge chromosomes & many contigs */
struct NuclTile {
    uint64_t raw_start;
    uint32_t raw_len;
    uint32_t seq_idx;
};

__global__ void k_nucl_tile_count(
    const uint8_t * __restrict__ raw,
    const NuclTile * __restrict__ tiles,
    uint32_t ntiles,
    uint32_t * __restrict__ tile_nbases,
    uint8_t * __restrict__ seq_has_amb,
    uint32_t * __restrict__ err_flag) {
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ntiles) return;
    uint64_t st = tiles[t].raw_start;
    uint32_t rl = tiles[t].raw_len;
    uint32_t cnt = 0;
    uint8_t amb = 0;
    for (uint32_t i = 0; i < rl; i++) {
        uint8_t c = raw[st + i];
        uint8_t v = D_NUCL4_LUT[c];
        if (v < 0xFE) {
            cnt++;
            if (v != 1 && v != 2 && v != 4 && v != 8) amb = 1;
        } else if (v == 0xFF) {
            atomicCAS(err_flag, 0u, (uint32_t)c | 0x100u);
            return;
        }
    }
    tile_nbases[t] = cnt;
    if (amb) {
        seq_has_amb[tiles[t].seq_idx] = 1;
    }
}

__global__ void k_nucl_tile_write_4na(
    const uint8_t * __restrict__ raw,
    const NuclTile * __restrict__ tiles,
    const uint64_t * __restrict__ tile_dst_offs,
    uint32_t ntiles,
    uint8_t * __restrict__ out_4na) {
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ntiles) return;
    uint64_t st = tiles[t].raw_start;
    uint32_t rl = tiles[t].raw_len;
    uint64_t dst = tile_dst_offs[t];
    for (uint32_t i = 0; i < rl; i++) {
        uint8_t v = D_NUCL4_LUT[raw[st + i]];
        if (v < 0xFE) {
            out_4na[dst++] = v;
        }
    }
}

__global__ void k_nucl_hash_seq(
    const uint8_t * __restrict__ in_4na,
    const uint64_t * __restrict__ seq_base_offs,
    uint32_t nseq,
    uint32_t * __restrict__ hashes) {
    uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseq) return;
    uint64_t a = seq_base_offs[s];
    uint64_t b = seq_base_offs[s + 1];
    uint32_t h = 0;
    for (uint64_t i = a; i < b; i++) {
        h = h * 1103515245u + 12345u + (uint32_t)in_4na[i];
    }
    hashes[s] = h;
}

/* Pack 4NA -> 2NA in parallel across every packed output byte across all sequences. */
__global__ void k_nucl_pack_2na(
    const uint8_t * __restrict__ in_4na,
    const uint64_t * __restrict__ seq_base_offs,
    const uint64_t * __restrict__ packed_byte_offs,
    uint32_t nseq,
    uint64_t total_packed_bytes,
    uint8_t * __restrict__ out_2na) {
    uint64_t g = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t bidx = g; bidx < total_packed_bytes; bidx += stride) {
        /* Binary search seq index s such that packed_byte_offs[s] <= bidx < packed_byte_offs[s+1] */
        uint32_t lo = 0, hi = nseq;
        while (lo + 1 < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (packed_byte_offs[mid] <= bidx) lo = mid;
            else hi = mid;
        }
        uint32_t s = lo;
        uint64_t local_byte = bidx - packed_byte_offs[s];
        uint64_t base_start = seq_base_offs[s];
        uint32_t seq_len = (uint32_t)(seq_base_offs[s + 1] - base_start);
        uint32_t full_bytes = seq_len >> 2;
        uint32_t rem = seq_len & 3u;
        if (local_byte < full_bytes) {
            uint32_t p = (uint32_t)(local_byte << 2);
            uint8_t b0 = na4_to_2na_det(in_4na[base_start + p],     p,     seq_len);
            uint8_t b1 = na4_to_2na_det(in_4na[base_start + p + 1], p + 1, seq_len);
            uint8_t b2 = na4_to_2na_det(in_4na[base_start + p + 2], p + 2, seq_len);
            uint8_t b3 = na4_to_2na_det(in_4na[base_start + p + 3], p + 3, seq_len);
            out_2na[bidx] = (uint8_t)((b0 << 6) | (b1 << 4) | (b2 << 2) | b3);
        } else {
            /* Trailing remainder byte */
            uint8_t acc = (uint8_t)rem;
            uint32_t p = full_bytes << 2;
            for (uint32_t r = 0; r < rem; r++) {
                uint8_t br = na4_to_2na_det(in_4na[base_start + p + r], p + r, seq_len);
                acc |= (uint8_t)(br << (6 - 2 * r));
            }
            out_2na[bidx] = acc;
        }
    }
}

/* Bulk protein decode kernel */
__global__ void k_decode_prot_batch(
    const uint8_t * __restrict__ psq,
    const uint64_t * __restrict__ src_offs,
    const uint64_t * __restrict__ dst_offs,
    const uint32_t * __restrict__ lens,
    uint32_t nitems,
    uint8_t * __restrict__ out_ascii) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nitems) return;
    uint64_t s = src_offs[idx];
    uint64_t d = dst_offs[idx];
    uint32_t n = lens[idx];
    for (uint32_t i = 0; i < n; i++) {
        out_ascii[d + i] = D_NCBISTDAA_TO_ASCII[psq[s + i] & 31u];
    }
}

/* Bulk nucleotide 2NA decode kernel (parallel per output base via binary search on dst_offs) */
__global__ void k_decode_nucl_2na_flat(
    const uint8_t * __restrict__ nsq,
    const uint64_t * __restrict__ src_offs,
    const uint64_t * __restrict__ dst_offs,
    uint32_t nitems,
    uint64_t total_out,
    uint8_t * __restrict__ out_ascii) {
    uint64_t g = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t pos = g; pos < total_out; pos += stride) {
        uint32_t lo = 0, hi = nitems;
        while (lo + 1 < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (dst_offs[mid] <= pos) lo = mid;
            else hi = mid;
        }
        uint64_t local_pos = pos - dst_offs[lo];
        uint8_t b = nsq[src_offs[lo] + (local_pos >> 2)];
        uint32_t sh = 6u - 2u * (uint32_t)(local_pos & 3u);
        out_ascii[pos] = D_NA2_TO_ASCII[(b >> sh) & 3u];
    }
}

/* Simple reusable device buffer pool to avoid repeated cudaMalloc/cudaFree overhead */
struct DevBuf {
    void *ptr = nullptr;
    size_t cap = 0;
    bool ensure(size_t need) {
        if (need == 0) need = 1;
        if (cap >= need) return true;
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        if (cudaMalloc(&ptr, need) != cudaSuccess) return false;
        cap = need;
        return true;
    }
    void release() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
};

static DevBuf g_b0, g_b1, g_b2, g_b3, g_b4, g_b5, g_b6, g_b7;

extern "C" {

EXPORT const char *mbdb_cuda_flavor(void) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    return "cuda13";
#else
    return "cuda12";
#endif
}

EXPORT int mbdb_cuda_probe(
    int *device_count, char *name_buf, size_t name_cap, int *cc_major, int *cc_minor) {
    int cnt = 0;
    cudaError_t err = cudaGetDeviceCount(&cnt);
    if (err != cudaSuccess || cnt <= 0) {
        if (device_count) *device_count = 0;
        return MBDB_CUDA_ERR_RUNTIME;
    }
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        if (device_count) *device_count = 0;
        return MBDB_CUDA_ERR_RUNTIME;
    }
    if (device_count) *device_count = cnt;
    if (name_buf && name_cap > 0) {
        snprintf(name_buf, name_cap, "%s", prop.name);
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return MBDB_CUDA_OK;
}

EXPORT int mbdb_cuda_encode_prot_batch(
    const uint8_t *raw, size_t raw_len,
    const uint64_t *seq_starts, const uint32_t *seq_raw_lens, uint32_t nseq,
    uint8_t *psq_out, size_t psq_cap, size_t *out_psq_len,
    uint32_t *out_seq_offs, uint32_t *out_res_lens,
    int compute_hash, uint32_t *out_hashes, uint8_t *invalid_char_out) {
    if (nseq == 0) {
        if (psq_cap < 1) return MBDB_CUDA_ERR_ALLOC;
        psq_out[0] = 0;
        *out_psq_len = 1;
        out_seq_offs[0] = 1;
        return MBDB_CUDA_OK;
    }
    if (!g_b0.ensure(raw_len) ||
        !g_b1.ensure((size_t)nseq * sizeof(uint64_t)) ||
        !g_b2.ensure((size_t)nseq * sizeof(uint32_t)) ||
        !g_b3.ensure((size_t)nseq * sizeof(uint32_t)) ||
        !g_b4.ensure((size_t)(nseq + 1) * sizeof(uint32_t)) ||
        !g_b6.ensure(sizeof(uint32_t))) {
        return MBDB_CUDA_ERR_ALLOC;
    }
    if (compute_hash && !g_b7.ensure((size_t)nseq * sizeof(uint32_t))) {
        return MBDB_CUDA_ERR_ALLOC;
    }
    if (cudaMemcpy(g_b0.ptr, raw, raw_len, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_b1.ptr, seq_starts, (size_t)nseq * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_b2.ptr, seq_raw_lens, (size_t)nseq * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_b6.ptr, 0, sizeof(uint32_t)) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }

    uint32_t threads = 256;
    uint32_t blocks = (nseq + threads - 1) / threads;
    k_prot_count<<<blocks, threads>>>(
        (const uint8_t *)g_b0.ptr, (const uint64_t *)g_b1.ptr, (const uint32_t *)g_b2.ptr,
        nseq, (uint32_t *)g_b3.ptr, (uint32_t *)g_b6.ptr);
    if (cudaGetLastError() != cudaSuccess) return MBDB_CUDA_ERR_RUNTIME;

    uint32_t err_val = 0;
    if (cudaMemcpy(&err_val, g_b6.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }
    if (err_val != 0) {
        if (invalid_char_out) *invalid_char_out = (uint8_t)(err_val & 0xFFu);
        return MBDB_CUDA_ERR_INVALID;
    }
    if (cudaMemcpy(out_res_lens, g_b3.ptr, (size_t)nseq * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }

    uint64_t cur = 1;
    out_seq_offs[0] = 1;
    for (uint32_t i = 0; i < nseq; i++) {
        cur += (uint64_t)out_res_lens[i] + 1ull;
        if (cur > 0xFFFFFFFFull) return MBDB_CUDA_ERR_ALLOC;
        out_seq_offs[i + 1] = (uint32_t)cur;
    }
    if (cur > psq_cap) return MBDB_CUDA_ERR_ALLOC;
    if (!g_b5.ensure((size_t)cur)) return MBDB_CUDA_ERR_ALLOC;

    if (cudaMemcpy(g_b4.ptr, out_seq_offs, (size_t)(nseq + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_b5.ptr, 0, 1) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }

    k_prot_encode<<<blocks, threads>>>(
        (const uint8_t *)g_b0.ptr, (const uint64_t *)g_b1.ptr, (const uint32_t *)g_b2.ptr,
        (const uint32_t *)g_b4.ptr, nseq, (uint8_t *)g_b5.ptr,
        compute_hash, compute_hash ? (uint32_t *)g_b7.ptr : nullptr);
    if (cudaGetLastError() != cudaSuccess) return MBDB_CUDA_ERR_RUNTIME;

    if (cudaMemcpy(psq_out, g_b5.ptr, (size_t)cur, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }
    if (compute_hash) {
        if (cudaMemcpy(out_hashes, g_b7.ptr, (size_t)nseq * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return MBDB_CUDA_ERR_RUNTIME;
        }
    }
    *out_psq_len = (size_t)cur;
    return MBDB_CUDA_OK;
}

EXPORT int mbdb_cuda_encode_nucl_4na_batch(
    const uint8_t *raw, size_t raw_len,
    const uint64_t *seq_starts, const uint32_t *seq_raw_lens, uint32_t nseq,
    uint8_t *out_4na, size_t out_4na_cap,
    uint64_t *out_seq_base_offs, uint8_t *out_has_amb,
    int compute_hash, uint32_t *out_hashes, uint8_t *invalid_char_out) {
    if (nseq == 0) {
        out_seq_base_offs[0] = 0;
        return MBDB_CUDA_OK;
    }
    /* Partition sequences into ~8192-byte tiles for massive GPU parallelism even when nseq == 8 */
    const uint32_t TILE_SZ = 8192;
    std::vector<NuclTile> tiles;
    tiles.reserve((size_t)nseq + raw_len / TILE_SZ + 16);
    for (uint32_t s = 0; s < nseq; s++) {
        uint64_t st = seq_starts[s];
        uint32_t rl = seq_raw_lens[s];
        if (rl == 0) {
            tiles.push_back({st, 0, s});
        } else {
            for (uint32_t off = 0; off < rl; off += TILE_SZ) {
                uint32_t take = (rl - off < TILE_SZ) ? (rl - off) : TILE_SZ;
                tiles.push_back({st + off, take, s});
            }
        }
    }
    uint32_t ntiles = (uint32_t)tiles.size();

    if (!g_b0.ensure(raw_len) ||
        !g_b1.ensure((size_t)ntiles * sizeof(NuclTile)) ||
        !g_b2.ensure((size_t)ntiles * sizeof(uint32_t)) ||
        !g_b3.ensure((size_t)nseq * sizeof(uint8_t)) ||
        !g_b6.ensure(sizeof(uint32_t))) {
        return MBDB_CUDA_ERR_ALLOC;
    }
    if (cudaMemcpy(g_b0.ptr, raw, raw_len, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_b1.ptr, tiles.data(), (size_t)ntiles * sizeof(NuclTile), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_b3.ptr, 0, (size_t)nseq * sizeof(uint8_t)) != cudaSuccess ||
        cudaMemset(g_b6.ptr, 0, sizeof(uint32_t)) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }

    uint32_t threads = 256;
    uint32_t blocks = (ntiles + threads - 1) / threads;
    k_nucl_tile_count<<<blocks, threads>>>(
        (const uint8_t *)g_b0.ptr, (const NuclTile *)g_b1.ptr, ntiles,
        (uint32_t *)g_b2.ptr, (uint8_t *)g_b3.ptr, (uint32_t *)g_b6.ptr);
    if (cudaGetLastError() != cudaSuccess) return MBDB_CUDA_ERR_RUNTIME;

    uint32_t err_val = 0;
    if (cudaMemcpy(&err_val, g_b6.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }
    if (err_val != 0) {
        if (invalid_char_out) *invalid_char_out = (uint8_t)(err_val & 0xFFu);
        return MBDB_CUDA_ERR_INVALID;
    }

    std::vector<uint32_t> h_tile_nb(ntiles);
    if (cudaMemcpy(h_tile_nb.data(), g_b2.ptr, (size_t)ntiles * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_has_amb, g_b3.ptr, (size_t)nseq * sizeof(uint8_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }

    std::vector<uint64_t> h_tile_offs(ntiles);
    uint64_t cur = 0;
    uint32_t cur_seq = 0;
    out_seq_base_offs[0] = 0;
    for (uint32_t t = 0; t < ntiles; t++) {
        while (cur_seq < tiles[t].seq_idx) {
            cur_seq++;
            out_seq_base_offs[cur_seq] = cur;
        }
        h_tile_offs[t] = cur;
        cur += (uint64_t)h_tile_nb[t];
    }
    while (cur_seq < nseq) {
        cur_seq++;
        out_seq_base_offs[cur_seq] = cur;
    }
    if (cur > out_4na_cap) return MBDB_CUDA_ERR_ALLOC;

    if (!g_b4.ensure((size_t)ntiles * sizeof(uint64_t)) ||
        !g_b5.ensure((size_t)(cur > 0 ? cur : 1))) {
        return MBDB_CUDA_ERR_ALLOC;
    }
    if (cudaMemcpy(g_b4.ptr, h_tile_offs.data(), (size_t)ntiles * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }

    k_nucl_tile_write_4na<<<blocks, threads>>>(
        (const uint8_t *)g_b0.ptr, (const NuclTile *)g_b1.ptr,
        (const uint64_t *)g_b4.ptr, ntiles, (uint8_t *)g_b5.ptr);
    if (cudaGetLastError() != cudaSuccess) return MBDB_CUDA_ERR_RUNTIME;

    if (cur > 0) {
        if (cudaMemcpy(out_4na, g_b5.ptr, (size_t)cur, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return MBDB_CUDA_ERR_RUNTIME;
        }
    }

    if (compute_hash) {
        if (!g_b4.ensure((size_t)(nseq + 1) * sizeof(uint64_t)) ||
            !g_b7.ensure((size_t)nseq * sizeof(uint32_t))) {
            return MBDB_CUDA_ERR_ALLOC;
        }
        if (cudaMemcpy(g_b4.ptr, out_seq_base_offs, (size_t)(nseq + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return MBDB_CUDA_ERR_RUNTIME;
        }
        uint32_t sblocks = (nseq + threads - 1) / threads;
        k_nucl_hash_seq<<<sblocks, threads>>>(
            (const uint8_t *)g_b5.ptr, (const uint64_t *)g_b4.ptr, nseq, (uint32_t *)g_b7.ptr);
        if (cudaGetLastError() != cudaSuccess) return MBDB_CUDA_ERR_RUNTIME;
        if (cudaMemcpy(out_hashes, g_b7.ptr, (size_t)nseq * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return MBDB_CUDA_ERR_RUNTIME;
        }
    }
    return MBDB_CUDA_OK;
}

EXPORT int mbdb_cuda_pack_nucl_2na_batch(
    const uint8_t *in_4na, size_t total_bases,
    const uint64_t *seq_base_offs, const uint64_t *packed_byte_offs,
    uint32_t nseq, uint8_t *out_2na, size_t out_2na_cap) {
    if (nseq == 0) return MBDB_CUDA_OK;
    uint64_t total_packed = packed_byte_offs[nseq];
    if (total_packed > out_2na_cap) return MBDB_CUDA_ERR_ALLOC;
    if (!g_b0.ensure(total_bases > 0 ? total_bases : 1) ||
        !g_b1.ensure((size_t)(nseq + 1) * sizeof(uint64_t)) ||
        !g_b2.ensure((size_t)(nseq + 1) * sizeof(uint64_t)) ||
        !g_b3.ensure((size_t)(total_packed > 0 ? total_packed : 1))) {
        return MBDB_CUDA_ERR_ALLOC;
    }
    if (total_bases > 0) {
        if (cudaMemcpy(g_b0.ptr, in_4na, total_bases, cudaMemcpyHostToDevice) != cudaSuccess) {
            return MBDB_CUDA_ERR_RUNTIME;
        }
    }
    if (cudaMemcpy(g_b1.ptr, seq_base_offs, (size_t)(nseq + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_b2.ptr, packed_byte_offs, (size_t)(nseq + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }

    uint32_t threads = 256;
    uint64_t need_blocks = (total_packed + threads - 1) / threads;
    uint32_t blocks = (need_blocks > 65535ull) ? 65535u : (uint32_t)need_blocks;
    if (blocks == 0) blocks = 1;
    k_nucl_pack_2na<<<blocks, threads>>>(
        (const uint8_t *)g_b0.ptr, (const uint64_t *)g_b1.ptr,
        (const uint64_t *)g_b2.ptr, nseq, total_packed, (uint8_t *)g_b3.ptr);
    if (cudaGetLastError() != cudaSuccess) return MBDB_CUDA_ERR_RUNTIME;
    if (total_packed > 0) {
        if (cudaMemcpy(out_2na, g_b3.ptr, (size_t)total_packed, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return MBDB_CUDA_ERR_RUNTIME;
        }
    }
    return MBDB_CUDA_OK;
}

EXPORT int mbdb_cuda_decode_prot_batch(
    const uint8_t *psq, size_t psq_len,
    const uint64_t *src_offs, const uint64_t *dst_offs, const uint32_t *lens,
    uint32_t nitems, uint8_t *out_ascii, size_t out_cap) {
    if (nitems == 0 || out_cap == 0) return MBDB_CUDA_OK;
    if (!g_b0.ensure(psq_len) ||
        !g_b1.ensure((size_t)nitems * sizeof(uint64_t)) ||
        !g_b2.ensure((size_t)nitems * sizeof(uint64_t)) ||
        !g_b3.ensure((size_t)nitems * sizeof(uint32_t)) ||
        !g_b4.ensure(out_cap)) {
        return MBDB_CUDA_ERR_ALLOC;
    }
    if (cudaMemcpy(g_b0.ptr, psq, psq_len, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_b1.ptr, src_offs, (size_t)nitems * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_b2.ptr, dst_offs, (size_t)nitems * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_b3.ptr, lens, (size_t)nitems * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }
    uint32_t threads = 256;
    uint32_t blocks = (nitems + threads - 1) / threads;
    k_decode_prot_batch<<<blocks, threads>>>(
        (const uint8_t *)g_b0.ptr, (const uint64_t *)g_b1.ptr,
        (const uint64_t *)g_b2.ptr, (const uint32_t *)g_b3.ptr,
        nitems, (uint8_t *)g_b4.ptr);
    if (cudaGetLastError() != cudaSuccess) return MBDB_CUDA_ERR_RUNTIME;
    if (cudaMemcpy(out_ascii, g_b4.ptr, out_cap, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }
    return MBDB_CUDA_OK;
}

EXPORT int mbdb_cuda_decode_nucl_2na_batch(
    const uint8_t *nsq, size_t nsq_len,
    const uint64_t *src_offs, const uint64_t *dst_offs, const uint32_t *nbases,
    uint32_t nitems, uint8_t *out_ascii, size_t out_cap) {
    (void)nbases;
    if (nitems == 0 || out_cap == 0) return MBDB_CUDA_OK;
    if (!g_b0.ensure(nsq_len) ||
        !g_b1.ensure((size_t)nitems * sizeof(uint64_t)) ||
        !g_b2.ensure((size_t)nitems * sizeof(uint64_t)) ||
        !g_b4.ensure(out_cap)) {
        return MBDB_CUDA_ERR_ALLOC;
    }
    if (cudaMemcpy(g_b0.ptr, nsq, nsq_len, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_b1.ptr, src_offs, (size_t)nitems * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_b2.ptr, dst_offs, (size_t)nitems * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }
    uint32_t threads = 256;
    uint64_t need_blocks = (out_cap + threads - 1) / threads;
    uint32_t blocks = (need_blocks > 65535ull) ? 65535u : (uint32_t)need_blocks;
    if (blocks == 0) blocks = 1;
    k_decode_nucl_2na_flat<<<blocks, threads>>>(
        (const uint8_t *)g_b0.ptr, (const uint64_t *)g_b1.ptr,
        (const uint64_t *)g_b2.ptr, nitems, (uint64_t)out_cap, (uint8_t *)g_b4.ptr);
    if (cudaGetLastError() != cudaSuccess) return MBDB_CUDA_ERR_RUNTIME;
    if (cudaMemcpy(out_ascii, g_b4.ptr, out_cap, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return MBDB_CUDA_ERR_RUNTIME;
    }
    return MBDB_CUDA_OK;
}

EXPORT void mbdb_cuda_cleanup(void) {
    g_b0.release();
    g_b1.release();
    g_b2.release();
    g_b3.release();
    g_b4.release();
    g_b5.release();
    g_b6.release();
    g_b7.release();
}

} /* extern "C" */
