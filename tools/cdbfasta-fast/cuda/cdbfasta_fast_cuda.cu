#include "../include/cdbfasta_fast_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#if defined(__GNUC__)
#define CDB_API __attribute__((visibility("default")))
#else
#define CDB_API
#endif

namespace {

constexpr int kBlockThreads = 256;
constexpr size_t kBytesPerThread = 64;

struct DevBuf {
    void *ptr = nullptr;
    size_t cap = 0;

    bool ensure(size_t bytes) {
        if (bytes == 0) {
            return true;
        }
        if (bytes <= cap && ptr != nullptr) {
            return true;
        }
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        size_t alloc = bytes;
        if (alloc < 4096) {
            alloc = 4096;
        }
        if (cudaMalloc(&ptr, alloc) != cudaSuccess) {
            ptr = nullptr;
            cap = 0;
            return false;
        }
        cap = alloc;
        return true;
    }

    void reset() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
};

struct CudaState {
    DevBuf d_in;
    DevBuf d_blk_cnt;
    DevBuf d_blk_off;
    DevBuf d_rec_off;
    DevBuf d_rec_len;
    DevBuf d_key_len;
    DevBuf d_hash;
    DevBuf d_lhash;
    DevBuf d_has_up;
    DevBuf d_nl_off;
    DevBuf d_bad_flag;

    DevBuf d_cidx;
    size_t cached_cidx_len = 0;
    uint64_t cached_cidx_sig = 0;

    DevBuf d_qbytes;
    DevBuf d_qoffs;
    DevBuf d_qlens;
    DevBuf d_qcounts;
    DevBuf d_qhit_offs;
    DevBuf d_out_db_off;
    DevBuf d_out_db_len;

    void reset_all() {
        d_in.reset();
        d_blk_cnt.reset();
        d_blk_off.reset();
        d_rec_off.reset();
        d_rec_len.reset();
        d_key_len.reset();
        d_hash.reset();
        d_lhash.reset();
        d_has_up.reset();
        d_nl_off.reset();
        d_bad_flag.reset();
        d_cidx.reset();
        cached_cidx_len = 0;
        cached_cidx_sig = 0;
        d_qbytes.reset();
        d_qoffs.reset();
        d_qlens.reset();
        d_qcounts.reset();
        d_qhit_offs.reset();
        d_out_db_off.reset();
        d_out_db_len.reset();
    }
};

CudaState g_state;

__device__ __forceinline__ bool is_default_stop(uint8_t c) {
    return (c <= 32u) && (c != 31u);
}

__device__ __forceinline__ uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

__device__ __forceinline__ uint32_t djb_hash_dev(const uint8_t *p, uint32_t len, int to_lower, uint8_t *out_has_upper) {
    uint32_t h = 5381u;
    uint8_t has_up = 0;
    for (uint32_t i = 0; i < len; i++) {
        uint8_t c = p[i];
        if (c >= 'A' && c <= 'Z') {
            has_up = 1;
            if (to_lower) {
                c = (uint8_t)(c + 32u);
            }
        }
        h = ((h << 5) + h) ^ (uint32_t)c;
    }
    if (out_has_upper) {
        *out_has_upper = has_up;
    }
    return h;
}

__device__ __forceinline__ uint32_t extract_key_len_dev(
    const uint8_t *buf, size_t len, uint64_t rec_off, int extract_mode) {
    size_t start = (size_t)rec_off + 1;
    if (start >= len) {
        return 0;
    }
    size_t p = start;
    while (p < len && !is_default_stop(buf[p])) {
        p++;
    }
    size_t tok_len = p - start;
    if (extract_mode == 1 && tok_len > 0) {
        /* -c shortcut mode: take first db|acc pair if leading char is not '|' */
        if (buf[start] != '|') {
            size_t first_pipe = tok_len;
            size_t second_pipe = tok_len;
            for (size_t i = 0; i < tok_len; i++) {
                if (buf[start + i] == '|') {
                    if (first_pipe == tok_len) {
                        first_pipe = i;
                    } else {
                        second_pipe = i;
                        break;
                    }
                }
            }
            if (first_pipe < tok_len && first_pipe > 0 && second_pipe > first_pipe + 1) {
                tok_len = second_pipe;
            }
        }
    }
    return (uint32_t)tok_len;
}

__global__ void k_count_fasta_starts(
    const uint8_t *buf, size_t len, uint8_t delim, int check_zero, uint32_t *blk_counts) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    size_t tid = (size_t)blockIdx.x * kBlockThreads + threadIdx.x;
    size_t start = tid * kBytesPerThread;
    size_t end = start + kBytesPerThread;
    size_t limit = (len > 0) ? (len - 1) : 0;
    if (end > limit) {
        end = limit;
    }

    uint32_t c = 0;
    if (tid == 0 && check_zero && len > 0 && buf[0] == delim) {
        c++;
    }
    for (size_t i = start; i < end; i++) {
        if (buf[i] == '\n' && buf[i + 1] == delim) {
            c++;
        }
    }
    s_cnt[threadIdx.x] = c;
    __syncthreads();

    for (int s = kBlockThreads / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_cnt[threadIdx.x] += s_cnt[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        blk_counts[blockIdx.x] = s_cnt[0];
    }
}

__global__ void k_write_fasta_starts(
    const uint8_t *buf, size_t len, uint8_t delim, int check_zero,
    const uint32_t *blk_offs, uint64_t *out_offs) {
    __shared__ uint32_t s_scan[kBlockThreads];
    size_t tid = (size_t)blockIdx.x * kBlockThreads + threadIdx.x;
    size_t start = tid * kBytesPerThread;
    size_t end = start + kBytesPerThread;
    size_t limit = (len > 0) ? (len - 1) : 0;
    if (end > limit) {
        end = limit;
    }

    uint32_t c = 0;
    if (tid == 0 && check_zero && len > 0 && buf[0] == delim) {
        c++;
    }
    for (size_t i = start; i < end; i++) {
        if (buf[i] == '\n' && buf[i + 1] == delim) {
            c++;
        }
    }
    s_scan[threadIdx.x] = c;
    __syncthreads();

    /* Inclusive Hillis-Steele scan in shared memory */
    for (int offset = 1; offset < kBlockThreads; offset <<= 1) {
        uint32_t val = (threadIdx.x >= offset) ? s_scan[threadIdx.x - offset] : 0u;
        __syncthreads();
        s_scan[threadIdx.x] += val;
        __syncthreads();
    }
    uint32_t local_base = s_scan[threadIdx.x] - c;
    uint32_t write_idx = blk_offs[blockIdx.x] + local_base;

    if (tid == 0 && check_zero && len > 0 && buf[0] == delim) {
        out_offs[write_idx++] = 0ull;
    }
    for (size_t i = start; i < end; i++) {
        if (buf[i] == '\n' && buf[i + 1] == delim) {
            out_offs[write_idx++] = (uint64_t)(i + 1);
        }
    }
}

__global__ void k_extract_fasta_keys(
    const uint8_t *buf, size_t len, const uint64_t *rec_offs, size_t nrec,
    int extract_mode, int case_insensitive,
    uint32_t *out_key_lens, uint32_t *out_hashes,
    uint32_t *out_lower_hashes, uint8_t *out_has_upper) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrec) {
        return;
    }
    uint64_t off = rec_offs[r];
    uint32_t klen = extract_key_len_dev(buf, len, off, extract_mode);
    out_key_lens[r] = klen;
    const uint8_t *kp = buf + off + 1;
    uint8_t has_up = 0;
    out_hashes[r] = djb_hash_dev(kp, klen, 0, &has_up);
    if (case_insensitive) {
        out_has_upper[r] = has_up;
        out_lower_hashes[r] = has_up ? djb_hash_dev(kp, klen, 1, nullptr) : out_hashes[r];
    }
}

__global__ void k_count_newlines(const uint8_t *buf, size_t len, uint32_t *blk_counts) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    size_t tid = (size_t)blockIdx.x * kBlockThreads + threadIdx.x;
    size_t start = tid * kBytesPerThread;
    size_t end = start + kBytesPerThread;
    if (end > len) {
        end = len;
    }
    uint32_t c = 0;
    for (size_t i = start; i < end; i++) {
        if (buf[i] == '\n') {
            c++;
        }
    }
    s_cnt[threadIdx.x] = c;
    __syncthreads();
    for (int s = kBlockThreads / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_cnt[threadIdx.x] += s_cnt[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        blk_counts[blockIdx.x] = s_cnt[0];
    }
}

__global__ void k_write_newlines(
    const uint8_t *buf, size_t len, const uint32_t *blk_offs, uint64_t *out_offs) {
    __shared__ uint32_t s_scan[kBlockThreads];
    size_t tid = (size_t)blockIdx.x * kBlockThreads + threadIdx.x;
    size_t start = tid * kBytesPerThread;
    size_t end = start + kBytesPerThread;
    if (end > len) {
        end = len;
    }
    uint32_t c = 0;
    for (size_t i = start; i < end; i++) {
        if (buf[i] == '\n') {
            c++;
        }
    }
    s_scan[threadIdx.x] = c;
    __syncthreads();
    for (int offset = 1; offset < kBlockThreads; offset <<= 1) {
        uint32_t val = (threadIdx.x >= offset) ? s_scan[threadIdx.x - offset] : 0u;
        __syncthreads();
        s_scan[threadIdx.x] += val;
        __syncthreads();
    }
    uint32_t write_idx = blk_offs[blockIdx.x] + (s_scan[threadIdx.x] - c);
    for (size_t i = start; i < end; i++) {
        if (buf[i] == '\n') {
            out_offs[write_idx++] = (uint64_t)i;
        }
    }
}

__global__ void k_extract_fastq_records(
    const uint8_t *buf, size_t len, const uint64_t *nl_offs, size_t num_nl, size_t nrec,
    int extract_mode, int case_insensitive,
    uint32_t *bad_flag,
    uint64_t *out_rec_offs, uint32_t *out_rec_lens,
    uint32_t *out_key_lens, uint32_t *out_hashes,
    uint32_t *out_lower_hashes, uint8_t *out_has_upper) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrec) {
        return;
    }
    uint64_t rec_start = (r == 0) ? 0ull : (nl_offs[r * 4 - 1] + 1ull);
    uint64_t plus_start = nl_offs[r * 4 + 1] + 1ull;
    uint64_t rec_end = (r * 4 + 3 < num_nl) ? nl_offs[r * 4 + 3] : (uint64_t)len;
    if (rec_start >= len || plus_start >= len || buf[rec_start] != '@' || buf[plus_start] != '+') {
        atomicExch(bad_flag, 1u);
        return;
    }
    out_rec_offs[r] = rec_start;
    out_rec_lens[r] = (uint32_t)(rec_end - rec_start);
    if (extract_mode <= 1) {
        uint32_t klen = extract_key_len_dev(buf, len, rec_start, extract_mode);
        out_key_lens[r] = klen;
        const uint8_t *kp = buf + rec_start + 1;
        uint8_t has_up = 0;
        out_hashes[r] = djb_hash_dev(kp, klen, 0, &has_up);
        if (case_insensitive) {
            out_has_upper[r] = has_up;
            out_lower_hashes[r] = has_up ? djb_hash_dev(kp, klen, 1, nullptr) : out_hashes[r];
        }
    }
}

__device__ __forceinline__ bool key_equals_dev(
    const uint8_t *cidx_key, const uint8_t *q_key, uint32_t len, int case_insensitive) {
    if (!case_insensitive) {
        for (uint32_t i = 0; i < len; i++) {
            if (cidx_key[i] != q_key[i]) {
                return false;
            }
        }
        return true;
    } else {
        for (uint32_t i = 0; i < len; i++) {
            uint8_t c = q_key[i];
            if (c >= 'A' && c <= 'Z') {
                c = (uint8_t)(c + 32u);
            }
            if (cidx_key[i] != c) {
                return false;
            }
        }
        return true;
    }
}

__device__ __forceinline__ void decode_cdb_val(
    const uint8_t *val_ptr, uint32_t vlen, uint64_t *out_off, uint32_t *out_len) {
    if (vlen == 8u) {
        *out_off = (uint64_t)read_u32_le(val_ptr);
        *out_len = read_u32_le(val_ptr + 4);
    } else if (vlen == 12u) {
        *out_off = read_u64_le(val_ptr);
        *out_len = read_u32_le(val_ptr + 8);
    } else if (vlen >= 16u) {
        *out_off = read_u64_le(val_ptr);
        *out_len = (uint32_t)read_u64_le(val_ptr + 8);
    } else {
        *out_off = 0ull;
        *out_len = 0u;
    }
}

__global__ void k_yank_probe_first(
    const uint8_t *cidx, size_t cidx_len,
    const uint8_t *q_bytes, const uint64_t *q_offs, const uint32_t *q_lens,
    uint32_t num_queries, int case_insensitive,
    uint32_t *out_counts, uint64_t *out_db_offs, uint32_t *out_db_lens) {
    uint32_t qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= num_queries) {
        return;
    }
    const uint8_t *qk = q_bytes + q_offs[qi];
    uint32_t qlen = q_lens[qi];
    uint32_t h = djb_hash_dev(qk, qlen, case_insensitive, nullptr);
    uint32_t bucket = h & 0xffu;
    uint32_t tbl_pos = read_u32_le(cidx + bucket * 8u);
    uint32_t tbl_len = read_u32_le(cidx + bucket * 8u + 4u);
    if (tbl_len == 0u || (size_t)tbl_pos + (size_t)tbl_len * 8u > cidx_len) {
        out_counts[qi] = 0u;
        out_db_offs[qi] = 0ull;
        out_db_lens[qi] = 0u;
        return;
    }
    uint32_t slot = (h >> 8) % tbl_len;
    for (uint32_t step = 0; step < tbl_len; step++) {
        size_t spos = (size_t)tbl_pos + (size_t)slot * 8u;
        uint32_t sh = read_u32_le(cidx + spos);
        uint32_t rec_pos = read_u32_le(cidx + spos + 4u);
        if (rec_pos == 0u) {
            break;
        }
        if (sh == h && (size_t)rec_pos + 8u <= cidx_len) {
            uint32_t kl = read_u32_le(cidx + rec_pos);
            uint32_t vl = read_u32_le(cidx + rec_pos + 4u);
            if (kl == qlen && (size_t)rec_pos + 8u + kl + vl <= cidx_len) {
                if (key_equals_dev(cidx + rec_pos + 8u, qk, qlen, case_insensitive)) {
                    uint64_t dbo = 0;
                    uint32_t dbl = 0;
                    decode_cdb_val(cidx + rec_pos + 8u + kl, vl, &dbo, &dbl);
                    out_counts[qi] = 1u;
                    out_db_offs[qi] = dbo;
                    out_db_lens[qi] = dbl;
                    return;
                }
            }
        }
        slot++;
        if (slot == tbl_len) {
            slot = 0u;
        }
    }
    out_counts[qi] = 0u;
    out_db_offs[qi] = 0ull;
    out_db_lens[qi] = 0u;
}

__global__ void k_yank_count_all(
    const uint8_t *cidx, size_t cidx_len,
    const uint8_t *q_bytes, const uint64_t *q_offs, const uint32_t *q_lens,
    uint32_t num_queries, int case_insensitive,
    uint32_t *out_counts) {
    uint32_t qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= num_queries) {
        return;
    }
    const uint8_t *qk = q_bytes + q_offs[qi];
    uint32_t qlen = q_lens[qi];
    uint32_t h = djb_hash_dev(qk, qlen, case_insensitive, nullptr);
    uint32_t bucket = h & 0xffu;
    uint32_t tbl_pos = read_u32_le(cidx + bucket * 8u);
    uint32_t tbl_len = read_u32_le(cidx + bucket * 8u + 4u);
    if (tbl_len == 0u || (size_t)tbl_pos + (size_t)tbl_len * 8u > cidx_len) {
        out_counts[qi] = 0u;
        return;
    }
    uint32_t hits = 0u;
    uint32_t slot = (h >> 8) % tbl_len;
    for (uint32_t step = 0; step < tbl_len; step++) {
        size_t spos = (size_t)tbl_pos + (size_t)slot * 8u;
        uint32_t sh = read_u32_le(cidx + spos);
        uint32_t rec_pos = read_u32_le(cidx + spos + 4u);
        if (rec_pos == 0u) {
            break;
        }
        if (sh == h && (size_t)rec_pos + 8u <= cidx_len) {
            uint32_t kl = read_u32_le(cidx + rec_pos);
            uint32_t vl = read_u32_le(cidx + rec_pos + 4u);
            if (kl == qlen && (size_t)rec_pos + 8u + kl + vl <= cidx_len) {
                if (key_equals_dev(cidx + rec_pos + 8u, qk, qlen, case_insensitive)) {
                    hits++;
                }
            }
        }
        slot++;
        if (slot == tbl_len) {
            slot = 0u;
        }
    }
    out_counts[qi] = hits;
}

__global__ void k_yank_write_all(
    const uint8_t *cidx, size_t cidx_len,
    const uint8_t *q_bytes, const uint64_t *q_offs, const uint32_t *q_lens,
    uint32_t num_queries, int case_insensitive,
    const uint32_t *hit_offs,
    uint64_t *out_db_offs, uint32_t *out_db_lens) {
    uint32_t qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= num_queries) {
        return;
    }
    const uint8_t *qk = q_bytes + q_offs[qi];
    uint32_t qlen = q_lens[qi];
    uint32_t h = djb_hash_dev(qk, qlen, case_insensitive, nullptr);
    uint32_t bucket = h & 0xffu;
    uint32_t tbl_pos = read_u32_le(cidx + bucket * 8u);
    uint32_t tbl_len = read_u32_le(cidx + bucket * 8u + 4u);
    if (tbl_len == 0u || (size_t)tbl_pos + (size_t)tbl_len * 8u > cidx_len) {
        return;
    }
    uint32_t widx = hit_offs[qi];
    uint32_t slot = (h >> 8) % tbl_len;
    for (uint32_t step = 0; step < tbl_len; step++) {
        size_t spos = (size_t)tbl_pos + (size_t)slot * 8u;
        uint32_t sh = read_u32_le(cidx + spos);
        uint32_t rec_pos = read_u32_le(cidx + spos + 4u);
        if (rec_pos == 0u) {
            break;
        }
        if (sh == h && (size_t)rec_pos + 8u <= cidx_len) {
            uint32_t kl = read_u32_le(cidx + rec_pos);
            uint32_t vl = read_u32_le(cidx + rec_pos + 4u);
            if (kl == qlen && (size_t)rec_pos + 8u + kl + vl <= cidx_len) {
                if (key_equals_dev(cidx + rec_pos + 8u, qk, qlen, case_insensitive)) {
                    uint64_t dbo = 0;
                    uint32_t dbl = 0;
                    decode_cdb_val(cidx + rec_pos + 8u + kl, vl, &dbo, &dbl);
                    out_db_offs[widx] = dbo;
                    out_db_lens[widx] = dbl;
                    widx++;
                }
            }
        }
        slot++;
        if (slot == tbl_len) {
            slot = 0u;
        }
    }
}

} /* namespace */

extern "C" {

CDB_API int cdbfasta_cuda_probe(
    int *out_count, char *out_name, size_t name_cap, int *out_cc_major, int *out_cc_minor) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        if (out_count) *out_count = 0;
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    cudaDeviceProp prop;
    memset(&prop, 0, sizeof(prop));
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (out_count) *out_count = count;
    if (out_name && name_cap > 0) {
        snprintf(out_name, name_cap, "%s", prop.name);
    }
    if (out_cc_major) *out_cc_major = prop.major;
    if (out_cc_minor) *out_cc_minor = prop.minor;
    return CDBFASTA_CUDA_OK;
}

CDB_API const char *cdbfasta_cuda_flavor(void) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    return "cuda13";
#else
    return "cuda12";
#endif
}

CDB_API int cdbfasta_cuda_scan_fasta_chunk(
    const uint8_t *buf,
    size_t len,
    uint8_t delim,
    int check_zero,
    int extract_mode,
    int case_insensitive,
    size_t cap,
    size_t *out_count,
    uint64_t *out_rec_offs,
    uint32_t *out_key_lens,
    uint32_t *out_hashes,
    uint32_t *out_lower_hashes,
    uint8_t *out_has_upper) {
    if (!out_count) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (len == 0) {
        *out_count = 0;
        return CDBFASTA_CUDA_OK;
    }
    size_t tile_bytes = (size_t)kBlockThreads * kBytesPerThread;
    size_t nblocks = (len + tile_bytes - 1) / tile_bytes;
    if (nblocks == 0) nblocks = 1;

    if (!g_state.d_in.ensure(len) ||
        !g_state.d_blk_cnt.ensure(nblocks * sizeof(uint32_t)) ||
        !g_state.d_blk_off.ensure(nblocks * sizeof(uint32_t))) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (cudaMemcpy(g_state.d_in.ptr, buf, len, cudaMemcpyHostToDevice) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }

    k_count_fasta_starts<<<(unsigned)nblocks, kBlockThreads>>>(
        (const uint8_t *)g_state.d_in.ptr, len, delim, check_zero,
        (uint32_t *)g_state.d_blk_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }

    std::vector<uint32_t> h_cnt(nblocks);
    if (cudaMemcpy(h_cnt.data(), g_state.d_blk_cnt.ptr, nblocks * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }

    std::vector<uint32_t> h_off(nblocks);
    size_t total = 0;
    for (size_t b = 0; b < nblocks; b++) {
        h_off[b] = (uint32_t)total;
        total += h_cnt[b];
    }
    *out_count = total;
    if (total == 0) {
        return CDBFASTA_CUDA_OK;
    }
    if (total > cap) {
        return CDBFASTA_CUDA_ERR_OVERFLOW;
    }

    if (cudaMemcpy(g_state.d_blk_off.ptr, h_off.data(), nblocks * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (!g_state.d_rec_off.ensure(total * sizeof(uint64_t))) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }

    k_write_fasta_starts<<<(unsigned)nblocks, kBlockThreads>>>(
        (const uint8_t *)g_state.d_in.ptr, len, delim, check_zero,
        (const uint32_t *)g_state.d_blk_off.ptr,
        (uint64_t *)g_state.d_rec_off.ptr);
    if (cudaGetLastError() != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }

    if (extract_mode <= 1) {
        if (!g_state.d_key_len.ensure(total * sizeof(uint32_t)) ||
            !g_state.d_hash.ensure(total * sizeof(uint32_t))) {
            return CDBFASTA_CUDA_ERR_RUNTIME;
        }
        if (case_insensitive) {
            if (!g_state.d_lhash.ensure(total * sizeof(uint32_t)) ||
                !g_state.d_has_up.ensure(total * sizeof(uint8_t))) {
                return CDBFASTA_CUDA_ERR_RUNTIME;
            }
        }
        size_t kblocks = (total + kBlockThreads - 1) / kBlockThreads;
        k_extract_fasta_keys<<<(unsigned)kblocks, kBlockThreads>>>(
            (const uint8_t *)g_state.d_in.ptr, len,
            (const uint64_t *)g_state.d_rec_off.ptr, total,
            extract_mode, case_insensitive,
            (uint32_t *)g_state.d_key_len.ptr,
            (uint32_t *)g_state.d_hash.ptr,
            case_insensitive ? (uint32_t *)g_state.d_lhash.ptr : nullptr,
            case_insensitive ? (uint8_t *)g_state.d_has_up.ptr : nullptr);
        if (cudaGetLastError() != cudaSuccess) {
            return CDBFASTA_CUDA_ERR_RUNTIME;
        }
    }

    if (cudaMemcpy(out_rec_offs, g_state.d_rec_off.ptr, total * sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (extract_mode <= 1) {
        if (cudaMemcpy(out_key_lens, g_state.d_key_len.ptr, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_hashes, g_state.d_hash.ptr, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return CDBFASTA_CUDA_ERR_RUNTIME;
        }
        if (case_insensitive) {
            if (cudaMemcpy(out_lower_hashes, g_state.d_lhash.ptr, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(out_has_upper, g_state.d_has_up.ptr, total * sizeof(uint8_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return CDBFASTA_CUDA_ERR_RUNTIME;
            }
        }
    }
    return CDBFASTA_CUDA_OK;
}

CDB_API int cdbfasta_cuda_scan_fastq_chunk(
    const uint8_t *buf,
    size_t len,
    int extract_mode,
    int case_insensitive,
    size_t cap,
    size_t *out_count,
    uint64_t *out_rec_offs,
    uint32_t *out_rec_lens,
    uint32_t *out_key_lens,
    uint32_t *out_hashes,
    uint32_t *out_lower_hashes,
    uint8_t *out_has_upper) {
    if (!out_count) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (len == 0) {
        *out_count = 0;
        return CDBFASTA_CUDA_OK;
    }
    size_t tile_bytes = (size_t)kBlockThreads * kBytesPerThread;
    size_t nblocks = (len + tile_bytes - 1) / tile_bytes;
    if (nblocks == 0) nblocks = 1;

    if (!g_state.d_in.ensure(len) ||
        !g_state.d_blk_cnt.ensure(nblocks * sizeof(uint32_t)) ||
        !g_state.d_blk_off.ensure(nblocks * sizeof(uint32_t)) ||
        !g_state.d_bad_flag.ensure(sizeof(uint32_t))) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (cudaMemcpy(g_state.d_in.ptr, buf, len, cudaMemcpyHostToDevice) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }

    k_count_newlines<<<(unsigned)nblocks, kBlockThreads>>>(
        (const uint8_t *)g_state.d_in.ptr, len, (uint32_t *)g_state.d_blk_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }

    std::vector<uint32_t> h_cnt(nblocks);
    if (cudaMemcpy(h_cnt.data(), g_state.d_blk_cnt.ptr, nblocks * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    std::vector<uint32_t> h_off(nblocks);
    size_t num_nl = 0;
    for (size_t b = 0; b < nblocks; b++) {
        h_off[b] = (uint32_t)num_nl;
        num_nl += h_cnt[b];
    }
    size_t num_lines = num_nl + ((buf[len - 1] != '\n') ? 1 : 0);
    if (num_lines == 0 || (num_lines % 4) != 0) {
        return CDBFASTA_CUDA_ERR_NON4LINE;
    }
    size_t nrec = num_lines / 4;
    *out_count = nrec;
    if (nrec > cap) {
        return CDBFASTA_CUDA_ERR_OVERFLOW;
    }

    if (cudaMemcpy(g_state.d_blk_off.ptr, h_off.data(), nblocks * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (!g_state.d_nl_off.ensure((num_nl > 0 ? num_nl : 1) * sizeof(uint64_t)) ||
        !g_state.d_rec_off.ensure(nrec * sizeof(uint64_t)) ||
        !g_state.d_rec_len.ensure(nrec * sizeof(uint32_t))) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (extract_mode <= 1) {
        if (!g_state.d_key_len.ensure(nrec * sizeof(uint32_t)) ||
            !g_state.d_hash.ensure(nrec * sizeof(uint32_t))) {
            return CDBFASTA_CUDA_ERR_RUNTIME;
        }
        if (case_insensitive) {
            if (!g_state.d_lhash.ensure(nrec * sizeof(uint32_t)) ||
                !g_state.d_has_up.ensure(nrec * sizeof(uint8_t))) {
                return CDBFASTA_CUDA_ERR_RUNTIME;
            }
        }
    }

    k_write_newlines<<<(unsigned)nblocks, kBlockThreads>>>(
        (const uint8_t *)g_state.d_in.ptr, len,
        (const uint32_t *)g_state.d_blk_off.ptr,
        (uint64_t *)g_state.d_nl_off.ptr);
    if (cudaGetLastError() != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }

    uint32_t zero = 0;
    if (cudaMemcpy(g_state.d_bad_flag.ptr, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    size_t rblocks = (nrec + kBlockThreads - 1) / kBlockThreads;
    k_extract_fastq_records<<<(unsigned)rblocks, kBlockThreads>>>(
        (const uint8_t *)g_state.d_in.ptr, len,
        (const uint64_t *)g_state.d_nl_off.ptr, num_nl, nrec,
        extract_mode, case_insensitive,
        (uint32_t *)g_state.d_bad_flag.ptr,
        (uint64_t *)g_state.d_rec_off.ptr,
        (uint32_t *)g_state.d_rec_len.ptr,
        extract_mode <= 1 ? (uint32_t *)g_state.d_key_len.ptr : nullptr,
        extract_mode <= 1 ? (uint32_t *)g_state.d_hash.ptr : nullptr,
        (extract_mode <= 1 && case_insensitive) ? (uint32_t *)g_state.d_lhash.ptr : nullptr,
        (extract_mode <= 1 && case_insensitive) ? (uint8_t *)g_state.d_has_up.ptr : nullptr);
    if (cudaGetLastError() != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }

    uint32_t bad = 0;
    if (cudaMemcpy(&bad, g_state.d_bad_flag.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (bad != 0) {
        return CDBFASTA_CUDA_ERR_NON4LINE;
    }

    if (cudaMemcpy(out_rec_offs, g_state.d_rec_off.ptr, nrec * sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_rec_lens, g_state.d_rec_len.ptr, nrec * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (extract_mode <= 1) {
        if (cudaMemcpy(out_key_lens, g_state.d_key_len.ptr, nrec * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_hashes, g_state.d_hash.ptr, nrec * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return CDBFASTA_CUDA_ERR_RUNTIME;
        }
        if (case_insensitive) {
            if (cudaMemcpy(out_lower_hashes, g_state.d_lhash.ptr, nrec * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(out_has_upper, g_state.d_has_up.ptr, nrec * sizeof(uint8_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return CDBFASTA_CUDA_ERR_RUNTIME;
            }
        }
    }
    return CDBFASTA_CUDA_OK;
}

CDB_API int cdbfasta_cuda_yank_probe(
    const uint8_t *cidx_buf,
    size_t cidx_len,
    uint64_t cidx_sig,
    const uint8_t *q_bytes,
    size_t q_bytes_len,
    const uint64_t *q_offs,
    const uint32_t *q_lens,
    uint32_t num_queries,
    int case_insensitive,
    int allow_multi,
    size_t max_hits,
    size_t *out_total_hits,
    uint32_t *out_counts,
    uint32_t *out_hit_offsets,
    uint64_t *out_db_offs,
    uint32_t *out_db_lens) {
    if (!out_total_hits || cidx_len < 2048) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (num_queries == 0) {
        *out_total_hits = 0;
        return CDBFASTA_CUDA_OK;
    }
    if (g_state.cached_cidx_len != cidx_len || g_state.cached_cidx_sig != cidx_sig || g_state.d_cidx.ptr == nullptr) {
        if (!g_state.d_cidx.ensure(cidx_len)) {
            return CDBFASTA_CUDA_ERR_RUNTIME;
        }
        if (cudaMemcpy(g_state.d_cidx.ptr, cidx_buf, cidx_len, cudaMemcpyHostToDevice) != cudaSuccess) {
            return CDBFASTA_CUDA_ERR_RUNTIME;
        }
        g_state.cached_cidx_len = cidx_len;
        g_state.cached_cidx_sig = cidx_sig;
    }

    size_t qb_alloc = q_bytes_len > 0 ? q_bytes_len : 1;
    if (!g_state.d_qbytes.ensure(qb_alloc) ||
        !g_state.d_qoffs.ensure((size_t)num_queries * sizeof(uint64_t)) ||
        !g_state.d_qlens.ensure((size_t)num_queries * sizeof(uint32_t)) ||
        !g_state.d_qcounts.ensure((size_t)num_queries * sizeof(uint32_t))) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (q_bytes_len > 0) {
        if (cudaMemcpy(g_state.d_qbytes.ptr, q_bytes, q_bytes_len, cudaMemcpyHostToDevice) != cudaSuccess) {
            return CDBFASTA_CUDA_ERR_RUNTIME;
        }
    }
    if (cudaMemcpy(g_state.d_qoffs.ptr, q_offs, (size_t)num_queries * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_state.d_qlens.ptr, q_lens, (size_t)num_queries * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }

    unsigned qblocks = (num_queries + kBlockThreads - 1) / kBlockThreads;

    if (!allow_multi) {
        if ((size_t)num_queries > max_hits) {
            *out_total_hits = num_queries;
            return CDBFASTA_CUDA_ERR_OVERFLOW;
        }
        if (!g_state.d_out_db_off.ensure((size_t)num_queries * sizeof(uint64_t)) ||
            !g_state.d_out_db_len.ensure((size_t)num_queries * sizeof(uint32_t))) {
            return CDBFASTA_CUDA_ERR_RUNTIME;
        }
        k_yank_probe_first<<<qblocks, kBlockThreads>>>(
            (const uint8_t *)g_state.d_cidx.ptr, cidx_len,
            (const uint8_t *)g_state.d_qbytes.ptr,
            (const uint64_t *)g_state.d_qoffs.ptr,
            (const uint32_t *)g_state.d_qlens.ptr,
            num_queries, case_insensitive,
            (uint32_t *)g_state.d_qcounts.ptr,
            (uint64_t *)g_state.d_out_db_off.ptr,
            (uint32_t *)g_state.d_out_db_len.ptr);
        if (cudaGetLastError() != cudaSuccess) {
            return CDBFASTA_CUDA_ERR_RUNTIME;
        }
        if (cudaMemcpy(out_counts, g_state.d_qcounts.ptr, (size_t)num_queries * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_db_offs, g_state.d_out_db_off.ptr, (size_t)num_queries * sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_db_lens, g_state.d_out_db_len.ptr, (size_t)num_queries * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return CDBFASTA_CUDA_ERR_RUNTIME;
        }
        for (uint32_t i = 0; i < num_queries; i++) {
            out_hit_offsets[i] = i;
        }
        *out_total_hits = num_queries;
        return CDBFASTA_CUDA_OK;
    }

    k_yank_count_all<<<qblocks, kBlockThreads>>>(
        (const uint8_t *)g_state.d_cidx.ptr, cidx_len,
        (const uint8_t *)g_state.d_qbytes.ptr,
        (const uint64_t *)g_state.d_qoffs.ptr,
        (const uint32_t *)g_state.d_qlens.ptr,
        num_queries, case_insensitive,
        (uint32_t *)g_state.d_qcounts.ptr);
    if (cudaGetLastError() != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (cudaMemcpy(out_counts, g_state.d_qcounts.ptr, (size_t)num_queries * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    size_t total_hits = 0;
    for (uint32_t i = 0; i < num_queries; i++) {
        out_hit_offsets[i] = (uint32_t)total_hits;
        total_hits += out_counts[i];
    }
    *out_total_hits = total_hits;
    if (total_hits == 0) {
        return CDBFASTA_CUDA_OK;
    }
    if (total_hits > max_hits) {
        return CDBFASTA_CUDA_ERR_OVERFLOW;
    }
    if (!g_state.d_qhit_offs.ensure((size_t)num_queries * sizeof(uint32_t)) ||
        !g_state.d_out_db_off.ensure(total_hits * sizeof(uint64_t)) ||
        !g_state.d_out_db_len.ensure(total_hits * sizeof(uint32_t))) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (cudaMemcpy(g_state.d_qhit_offs.ptr, out_hit_offsets, (size_t)num_queries * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    k_yank_write_all<<<qblocks, kBlockThreads>>>(
        (const uint8_t *)g_state.d_cidx.ptr, cidx_len,
        (const uint8_t *)g_state.d_qbytes.ptr,
        (const uint64_t *)g_state.d_qoffs.ptr,
        (const uint32_t *)g_state.d_qlens.ptr,
        num_queries, case_insensitive,
        (const uint32_t *)g_state.d_qhit_offs.ptr,
        (uint64_t *)g_state.d_out_db_off.ptr,
        (uint32_t *)g_state.d_out_db_len.ptr);
    if (cudaGetLastError() != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    if (cudaMemcpy(out_db_offs, g_state.d_out_db_off.ptr, total_hits * sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_db_lens, g_state.d_out_db_len.ptr, total_hits * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return CDBFASTA_CUDA_ERR_RUNTIME;
    }
    return CDBFASTA_CUDA_OK;
}

CDB_API void cdbfasta_cuda_cleanup(void) {
    g_state.reset_all();
}

} /* extern "C" */
