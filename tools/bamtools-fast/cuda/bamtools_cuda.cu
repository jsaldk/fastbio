#include <stdint.h>

extern "C" __global__ void bt_cuda_stats_kernel(
    const uint16_t *__restrict__ flags,
    const uint8_t *__restrict__ mapqs,
    uint64_t n,
    unsigned long long *__restrict__ out
) {
    __shared__ unsigned long long smem[16];
    int tid = (int)threadIdx.x;
    if (tid < 16) smem[tid] = 0ULL;
    __syncthreads();

    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    unsigned long long l_total = 0, l_map = 0, l_fwd = 0, l_rev = 0;
    unsigned long long l_qc = 0, l_dup = 0, l_pair = 0, l_prop = 0;
    unsigned long long l_both = 0, l_fst = 0, l_snd = 0, l_sgl = 0;
    unsigned long long l_mq = 0, l_sec = 0, l_sup = 0;

    for (uint64_t i = idx; i < n; i += stride) {
        uint16_t f = flags[i];
        l_total++;
        int is_paired = (f & 0x0001u) != 0;
        int is_proper = (f & 0x0002u) != 0;
        int is_unmap  = (f & 0x0004u) != 0;
        int is_munmap = (f & 0x0008u) != 0;
        int is_rev    = (f & 0x0010u) != 0;
        int is_first  = (f & 0x0040u) != 0;
        int is_second = (f & 0x0080u) != 0;
        int is_sec    = (f & 0x0100u) != 0;
        int is_qc     = (f & 0x0200u) != 0;
        int is_dup    = (f & 0x0400u) != 0;
        int is_supp   = (f & 0x0800u) != 0;

        if (!is_unmap) {
            l_map++;
        }
        if (is_rev) l_rev++; else l_fwd++;
        if (is_qc) l_qc++;
        if (is_dup) l_dup++;
        if (is_sec) l_sec++;
        if (is_supp) l_sup++;
        if (is_paired) {
            l_pair++;
            if (is_proper) l_prop++;
            if (!is_unmap && !is_munmap) l_both++;
            if (!is_unmap && is_munmap) l_sgl++;
            if (is_first) l_fst++;
            if (is_second) l_snd++;
        }
        l_mq += (unsigned long long)mapqs[i];
    }

    if (l_total) atomicAdd(&smem[0],  l_total);
    if (l_map)   atomicAdd(&smem[1],  l_map);
    if (l_fwd)   atomicAdd(&smem[2],  l_fwd);
    if (l_rev)   atomicAdd(&smem[3],  l_rev);
    if (l_qc)    atomicAdd(&smem[4],  l_qc);
    if (l_dup)   atomicAdd(&smem[5],  l_dup);
    if (l_pair)  atomicAdd(&smem[6],  l_pair);
    if (l_prop)  atomicAdd(&smem[7],  l_prop);
    if (l_both)  atomicAdd(&smem[8],  l_both);
    if (l_fst)   atomicAdd(&smem[9],  l_fst);
    if (l_snd)   atomicAdd(&smem[10], l_snd);
    if (l_sgl)   atomicAdd(&smem[11], l_sgl);
    if (l_mq)    atomicAdd(&smem[12], l_mq);
    if (l_sec)   atomicAdd(&smem[13], l_sec);
    if (l_sup)   atomicAdd(&smem[14], l_sup);
    __syncthreads();

    if (tid < 16 && smem[tid]) {
        atomicAdd(&out[tid], smem[tid]);
    }
}

extern "C" __global__ void bt_cuda_filter_kernel(
    const uint16_t *__restrict__ flags,
    const uint8_t *__restrict__ mapqs,
    uint64_t n,
    uint16_t req_bits,
    uint16_t exc_bits,
    uint8_t min_mapq,
    uint8_t max_mapq,
    uint8_t exact_mode,
    uint16_t exact_flag,
    uint8_t *__restrict__ out_mask
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint16_t f = flags[idx];
    uint8_t q = mapqs[idx];
    uint8_t ok = 1;
    if (exact_mode && f != exact_flag) ok = 0;
    if ((f & req_bits) != req_bits) ok = 0;
    if ((f & exc_bits) != 0) ok = 0;
    if (q < min_mapq || q > max_mapq) ok = 0;
    out_mask[idx] = ok;
}

extern "C" __global__ void bt_cuda_qual_agg_kernel(
    const uint8_t *__restrict__ quals,
    uint64_t n,
    unsigned long long *__restrict__ sum_out,
    unsigned long long *__restrict__ bins
) {
    __shared__ unsigned long long s_bins[64];
    int tid = (int)threadIdx.x;
    if (tid < 64) s_bins[tid] = 0ULL;
    __syncthreads();

    unsigned long long l_sum = 0;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = idx; i < n; i += stride) {
        uint8_t q = quals[i];
        if (q < 255u) {
            l_sum += (unsigned long long)q;
            uint32_t b = q < 63u ? q : 63u;
            atomicAdd(&s_bins[b], 1ULL);
        }
    }
    __syncthreads();
    if (tid < 64 && s_bins[tid]) atomicAdd(&bins[tid], s_bins[tid]);

    // Warp-level reduce for sum
    unsigned long long v = l_sum;
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    if ((tid & 31) == 0 && v) atomicAdd(sum_out, v);
}
