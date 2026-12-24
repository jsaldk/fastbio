#include "../include/pilercr_fast_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct PilercrCudaCtx {
    int device_id;
    uint8_t *d_seq;
    uint64_t d_seq_cap;
    uint8_t *d_flags;
    uint64_t d_flags_cap;
};

__device__ __forceinline__ uint64_t gpu_run_mask64(uint64_t lo, uint64_t hi, uint32_t seed_k) {
    uint64_t r = lo;
    for (uint32_t s = 1u; s < seed_k; ++s) {
        r &= (lo >> s) | (hi << (64u - s));
    }
    return r;
}

__device__ __forceinline__ int gpu_verify_seed_hit(
    const uint8_t *seq,
    uint64_t seq_len,
    uint64_t pos,
    uint32_t d,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches
) {
    uint8_t b0 = seq[pos];
    uint8_t b1 = seq[pos + 1u];
    int p1 = 1;
    int p2 = 1;
    for (uint32_t i = 1u; i < seed_k; ++i) {
        uint8_t bi = seq[pos + (uint64_t)i];
        if (bi != b0) p1 = 0;
        if (bi != ((i & 1u) ? b1 : b0)) p2 = 0;
    }
    if (p1 | p2) {
        return 0;
    }
    if (verify_len <= seed_k || verify_min_matches <= seed_k) {
        return 1;
    }
    uint32_t rem = verify_len - seed_k;
    if (rem > 32u) rem = 32u;
    uint32_t need = verify_min_matches - seed_k;

    uint32_t lp0[33], lp1[33], lp2[33];
    uint32_t max_l = (pos < (uint64_t)rem) ? (uint32_t)pos : rem;
    lp0[0] = 0u;
    lp1[0] = 0u;
    lp2[0] = 0u;
    for (uint32_t i = 1u; i <= max_l; ++i) {
        uint64_t q = pos - (uint64_t)i;
        uint8_t a = seq[q];
        uint32_t v = (uint32_t)(a < 4u);
        lp0[i] = lp0[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d] == a));
        lp1[i] = lp1[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d - 1ULL] == a));
        lp2[i] = lp2[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d + 1ULL] == a));
    }

    uint32_t rp0[33], rp1[33], rp2[33];
    uint64_t rstart = pos + (uint64_t)seed_k;
    uint64_t avail_r = (rstart < seq_len) ? (seq_len - rstart) : 0ULL;
    uint32_t max_r = (avail_r < (uint64_t)rem) ? (uint32_t)avail_r : rem;
    rp0[0] = 0u;
    rp1[0] = 0u;
    rp2[0] = 0u;
    for (uint32_t i = 1u; i <= max_r; ++i) {
        uint64_t q = rstart + (uint64_t)(i - 1u);
        uint8_t a = seq[q];
        uint32_t v = (uint32_t)(a < 4u);
        rp0[i] = rp0[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d] == a));
        rp1[i] = rp1[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d - 1ULL] == a));
        rp2[i] = rp2[i - 1u] + (v & (uint32_t)(seq[q + (uint64_t)d + 1ULL] == a));
    }

    for (uint32_t l = 0u; l <= max_l; ++l) {
        uint32_t r = rem - l;
        if (r > max_r) continue;
        uint32_t br_max = rp0[r];
        if (rp1[r] > br_max) br_max = rp1[r];
        if (rp2[r] > br_max) br_max = rp2[r];
        if (lp0[l] + br_max >= need) return 1;
        uint32_t bl_max = lp0[l];
        if (lp1[l] > bl_max) bl_max = lp1[l];
        if (lp2[l] > bl_max) bl_max = lp2[l];
        if (bl_max + rp0[r] >= need) return 1;
    }
    return 0;
}

__device__ __forceinline__ int gpu_check_masks_256(
    const uint8_t *seq,
    uint64_t seq_len,
    uint64_t base,
    uint32_t d,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches,
    uint64_t m0,
    uint64_t m1,
    uint64_t m2,
    uint64_t m3,
    uint64_t m_tail
) {
    uint64_t r0 = gpu_run_mask64(m0, m1, seed_k);
    uint64_t r1 = gpu_run_mask64(m1, m2, seed_k);
    uint64_t r2 = gpu_run_mask64(m2, m3, seed_k);
    uint64_t r3 = gpu_run_mask64(m3, m_tail, seed_k);
    if ((r0 | r1 | r2 | r3) == 0ULL) {
        return 0;
    }
    uint64_t rs[4] = { r0, r1, r2, r3 };
    for (uint32_t w = 0u; w < 4u; ++w) {
        uint64_t r = rs[w];
        while (r != 0ULL) {
            uint32_t bit = (uint32_t)(__ffsll((long long)r) - 1);
            r &= (r - 1ULL);
            uint64_t pos = base + (uint64_t)w * 64ULL + (uint64_t)bit;
            if (pos < seq_len &&
                gpu_verify_seed_hit(seq, seq_len, pos, d, seed_k, verify_len, verify_min_matches)) {
                return 1;
            }
        }
    }
    return 0;
}

/*
 * 128 threads (4 warps) per block; each warp scans one 256-bp block using
 * shared-memory tiling (when tile fits in shared memory) and warp ballot_sync
 * to produce the exact same 256+16 bit match masks as CPU AVX-512/AVX2/scalar.
 */
__global__ void kernel_pilercr_seed_scan_shmem(
    const uint8_t *__restrict__ seq,
    uint64_t seq_len,
    uint64_t n_blocks,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches,
    uint8_t *__restrict__ out_flags
) {
    extern __shared__ uint8_t s_seq[];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint64_t tile_block0 = (uint64_t)blockIdx.x * 4ULL;
    const uint64_t tile_base = tile_block0 * 256ULL;
    const uint32_t tile_bytes = 1024u + 16u + d_max;

    for (uint32_t idx = tid; idx < tile_bytes; idx += 128u) {
        s_seq[idx] = seq[tile_base + (uint64_t)idx];
    }
    __syncthreads();

    const uint64_t blk = tile_block0 + (uint64_t)warp_id;
    if (blk >= n_blocks) {
        return;
    }

    const uint32_t woff = warp_id * 256u;
    const uint64_t base = blk * 256ULL;

    const uint8_t a0 = s_seq[woff + 0u + lane];
    const uint8_t a1 = s_seq[woff + 32u + lane];
    const uint8_t a2 = s_seq[woff + 64u + lane];
    const uint8_t a3 = s_seq[woff + 96u + lane];
    const uint8_t a4 = s_seq[woff + 128u + lane];
    const uint8_t a5 = s_seq[woff + 160u + lane];
    const uint8_t a6 = s_seq[woff + 192u + lane];
    const uint8_t a7 = s_seq[woff + 224u + lane];
    const uint8_t at = (lane < 16u) ? s_seq[woff + 256u + lane] : 0xFFu;

    int found = 0;
    for (uint32_t d = d_min; d <= d_max; ++d) {
        const uint32_t boff = woff + d;
        uint32_t c0 = __ballot_sync(0xFFFFFFFFu, (a0 < 4u) && (a0 == s_seq[boff + 0u + lane]));
        uint32_t c1 = __ballot_sync(0xFFFFFFFFu, (a1 < 4u) && (a1 == s_seq[boff + 32u + lane]));
        uint32_t c2 = __ballot_sync(0xFFFFFFFFu, (a2 < 4u) && (a2 == s_seq[boff + 64u + lane]));
        uint32_t c3 = __ballot_sync(0xFFFFFFFFu, (a3 < 4u) && (a3 == s_seq[boff + 96u + lane]));
        uint32_t c4 = __ballot_sync(0xFFFFFFFFu, (a4 < 4u) && (a4 == s_seq[boff + 128u + lane]));
        uint32_t c5 = __ballot_sync(0xFFFFFFFFu, (a5 < 4u) && (a5 == s_seq[boff + 160u + lane]));
        uint32_t c6 = __ballot_sync(0xFFFFFFFFu, (a6 < 4u) && (a6 == s_seq[boff + 192u + lane]));
        uint32_t c7 = __ballot_sync(0xFFFFFFFFu, (a7 < 4u) && (a7 == s_seq[boff + 224u + lane]));
        uint32_t ct = __ballot_sync(0xFFFFFFFFu, (lane < 16u) && (at < 4u) && (at == s_seq[boff + 256u + lane]));

        if (lane == 0u) {
            uint64_t m0 = (uint64_t)c0 | ((uint64_t)c1 << 32);
            uint64_t m1 = (uint64_t)c2 | ((uint64_t)c3 << 32);
            uint64_t m2 = (uint64_t)c4 | ((uint64_t)c5 << 32);
            uint64_t m3 = (uint64_t)c6 | ((uint64_t)c7 << 32);
            uint64_t mt = (uint64_t)(ct & 0xFFFFu);
            found = gpu_check_masks_256(
                seq, seq_len, base, d, seed_k, verify_len, verify_min_matches,
                m0, m1, m2, m3, mt);
        }
        found = __shfl_sync(0xFFFFFFFFu, found, 0);
        if (found != 0) {
            break;
        }
    }

    if (lane == 0u) {
        out_flags[blk] = (uint8_t)found;
    }
}

__global__ void kernel_pilercr_seed_scan_global(
    const uint8_t *__restrict__ seq,
    uint64_t seq_len,
    uint64_t n_blocks,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches,
    uint8_t *__restrict__ out_flags
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t blk = (uint64_t)blockIdx.x * 4ULL + (uint64_t)warp_id;
    if (blk >= n_blocks) {
        return;
    }
    const uint64_t base = blk * 256ULL;
    const uint8_t *a = seq + base;
    const uint8_t a0 = a[0u + lane];
    const uint8_t a1 = a[32u + lane];
    const uint8_t a2 = a[64u + lane];
    const uint8_t a3 = a[96u + lane];
    const uint8_t a4 = a[128u + lane];
    const uint8_t a5 = a[160u + lane];
    const uint8_t a6 = a[192u + lane];
    const uint8_t a7 = a[224u + lane];
    const uint8_t at = (lane < 16u) ? a[256u + lane] : 0xFFu;

    int found = 0;
    for (uint32_t d = d_min; d <= d_max; ++d) {
        const uint8_t *b = a + d;
        uint32_t c0 = __ballot_sync(0xFFFFFFFFu, (a0 < 4u) && (a0 == b[0u + lane]));
        uint32_t c1 = __ballot_sync(0xFFFFFFFFu, (a1 < 4u) && (a1 == b[32u + lane]));
        uint32_t c2 = __ballot_sync(0xFFFFFFFFu, (a2 < 4u) && (a2 == b[64u + lane]));
        uint32_t c3 = __ballot_sync(0xFFFFFFFFu, (a3 < 4u) && (a3 == b[96u + lane]));
        uint32_t c4 = __ballot_sync(0xFFFFFFFFu, (a4 < 4u) && (a4 == b[128u + lane]));
        uint32_t c5 = __ballot_sync(0xFFFFFFFFu, (a5 < 4u) && (a5 == b[160u + lane]));
        uint32_t c6 = __ballot_sync(0xFFFFFFFFu, (a6 < 4u) && (a6 == b[192u + lane]));
        uint32_t c7 = __ballot_sync(0xFFFFFFFFu, (a7 < 4u) && (a7 == b[224u + lane]));
        uint32_t ct = __ballot_sync(0xFFFFFFFFu, (lane < 16u) && (at < 4u) && (at == b[256u + lane]));

        if (lane == 0u) {
            uint64_t m0 = (uint64_t)c0 | ((uint64_t)c1 << 32);
            uint64_t m1 = (uint64_t)c2 | ((uint64_t)c3 << 32);
            uint64_t m2 = (uint64_t)c4 | ((uint64_t)c5 << 32);
            uint64_t m3 = (uint64_t)c6 | ((uint64_t)c7 << 32);
            uint64_t mt = (uint64_t)(ct & 0xFFFFu);
            found = gpu_check_masks_256(
                seq, seq_len, base, d, seed_k, verify_len, verify_min_matches,
                m0, m1, m2, m3, mt);
        }
        found = __shfl_sync(0xFFFFFFFFu, found, 0);
        if (found != 0) {
            break;
        }
    }
    if (lane == 0u) {
        out_flags[blk] = (uint8_t)found;
    }
}

extern "C" {

int pilercr_cuda_abi_version(void) {
    return PILERCR_CUDA_ABI_VERSION;
}

int pilercr_cuda_device_count(void) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) {
        return 0;
    }
    return cnt;
}

int pilercr_cuda_device_info(
    int device_id,
    char *name_buf,
    int name_cap,
    int *cc_major,
    int *cc_minor,
    uint64_t *vram_bytes
) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return -1;
    }
    if (name_buf && name_cap > 0) {
        strncpy(name_buf, prop.name, (size_t)(name_cap - 1));
        name_buf[name_cap - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (vram_bytes) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

void *pilercr_cuda_create(int device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) {
        return NULL;
    }
    if (cudaFree(0) != cudaSuccess) {
        return NULL;
    }
    PilercrCudaCtx *c = (PilercrCudaCtx *)calloc(1, sizeof(PilercrCudaCtx));
    if (!c) return NULL;
    c->device_id = device_id;
    return (void *)c;
}

void pilercr_cuda_destroy(void *ctx) {
    if (!ctx) return;
    PilercrCudaCtx *c = (PilercrCudaCtx *)ctx;
    cudaSetDevice(c->device_id);
    if (c->d_seq) cudaFree(c->d_seq);
    if (c->d_flags) cudaFree(c->d_flags);
    free(c);
}

int pilercr_cuda_scan_blocks(
    void *ctx,
    const uint8_t *seq,
    uint64_t seq_len,
    uint64_t padded_len,
    uint64_t n_blocks,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches,
    uint8_t *out_block_flags
) {
    if (!ctx || !seq || !out_block_flags) return -1;
    if (n_blocks == 0ULL) return 0;

    PilercrCudaCtx *c = (PilercrCudaCtx *)ctx;
    if (cudaSetDevice(c->device_id) != cudaSuccess) return -2;

    if (padded_len > c->d_seq_cap) {
        if (c->d_seq) {
            cudaFree(c->d_seq);
            c->d_seq = NULL;
            c->d_seq_cap = 0;
        }
        if (cudaMalloc(&c->d_seq, (size_t)padded_len) != cudaSuccess) return -3;
        c->d_seq_cap = padded_len;
    }
    if (n_blocks > c->d_flags_cap) {
        if (c->d_flags) {
            cudaFree(c->d_flags);
            c->d_flags = NULL;
            c->d_flags_cap = 0;
        }
        if (cudaMalloc(&c->d_flags, (size_t)n_blocks) != cudaSuccess) return -4;
        c->d_flags_cap = n_blocks;
    }

    if (cudaMemcpy(c->d_seq, seq, (size_t)padded_len, cudaMemcpyHostToDevice) != cudaSuccess) {
        return -5;
    }

    const uint64_t grid_u64 = (n_blocks + 3ULL) / 4ULL;
    const uint32_t grid_x = (uint32_t)grid_u64;
    const uint32_t shmem_bytes = 1024u + 16u + d_max;

    if (shmem_bytes <= 16384u) {
        kernel_pilercr_seed_scan_shmem<<<grid_x, 128u, shmem_bytes>>>(
            c->d_seq, seq_len, n_blocks, d_min, d_max,
            seed_k, verify_len, verify_min_matches, c->d_flags);
    } else {
        kernel_pilercr_seed_scan_global<<<grid_x, 128u>>>(
            c->d_seq, seq_len, n_blocks, d_min, d_max,
            seed_k, verify_len, verify_min_matches, c->d_flags);
    }

    if (cudaGetLastError() != cudaSuccess) return -6;
    if (cudaDeviceSynchronize() != cudaSuccess) return -7;
    if (cudaMemcpy(out_block_flags, c->d_flags, (size_t)n_blocks, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -8;
    }
    return 0;
}

} /* extern "C" */
