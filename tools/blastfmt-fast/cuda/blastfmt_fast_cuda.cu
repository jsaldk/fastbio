#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#include "../include/blastfmt_fast_cuda.h"

#define BF_EXPORT __attribute__((visibility("default")))

static __device__ __forceinline__ int d_is_ws(uint8_t c) {
    return (c == '\n' || c == '\r' || c == ' ' || c == '\t');
}

static __device__ __forceinline__ int d_is_lo(uint8_t c) {
    return (c >= 'a' && c <= 'z');
}

/*
 * Pass 1 for single-sequence / flat-chunk parallel scan:
 * Each thread processes one contiguous raw byte slice [start, end).
 * Outputs:
 *   chunk_non_ws[c]  : number of non-whitespace bytes in chunk c
 *   chunk_starts[c]  : number of lowercase run starts in chunk c (1-based local)
 *   chunk_first_lo[c]: 1 if first non-ws byte in chunk c is lowercase (0 if upper or empty)
 *   chunk_last_lo[c] : 1 if last non-ws byte in chunk c is lowercase (0 if upper or empty)
 */
__global__ void k_count_chunks(
    const uint8_t *__restrict__ raw,
    size_t len,
    size_t chunk_size,
    size_t n_chunks,
    uint32_t *__restrict__ chunk_non_ws,
    uint32_t *__restrict__ chunk_n_intervals,
    uint8_t *__restrict__ chunk_first_lo,
    uint8_t *__restrict__ chunk_last_lo,
    uint32_t *__restrict__ chunk_first_run_len
) {
    size_t cid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= n_chunks) return;

    size_t beg = cid * chunk_size;
    size_t end = beg + chunk_size;
    if (end > len) end = len;

    uint32_t nws = 0;
    uint32_t nint = 0;
    uint32_t first_run = 0;
    int first_seen = 0;
    int first_run_closed = 0;
    uint8_t first_lo = 0;
    uint8_t prev_lo = 0;

    for (size_t i = beg; i < end; ++i) {
        uint8_t c = raw[i];
        if (d_is_ws(c)) continue;
        uint8_t lo = (uint8_t)d_is_lo(c);
        if (!first_seen) {
            first_seen = 1;
            first_lo = lo;
            if (!lo) first_run_closed = 1;
        }
        if (lo) {
            if (!first_run_closed) first_run++;
            if (!prev_lo) nint++;
        } else {
            first_run_closed = 1;
        }
        prev_lo = lo;
        nws++;
    }

    chunk_non_ws[cid] = nws;
    chunk_n_intervals[cid] = nint;
    chunk_first_lo[cid] = first_seen ? first_lo : 2; /* 2 = empty chunk */
    chunk_last_lo[cid] = first_seen ? prev_lo : 2;
    chunk_first_run_len[cid] = first_run;
}

/*
 * Pass 2 for single-sequence parallel scan:
 * Given exclusive prefix sum of chunk_non_ws (`base_pos`) and exclusive prefix sum of
 * merged interval count (`base_out`), each thread emits its exact [from, to] intervals.
 * A run starting at the very first non-ws byte of chunk c is suppressed if `prev_nonempty_last_lo[c] == 1`
 * (it is merged into the previous chunk's open run). Similarly, an open run at the end of chunk c
 * extends through subsequent chunks until the first non-empty chunk ending in upper or EOF.
 */
__global__ void k_emit_chunks(
    const uint8_t *__restrict__ raw,
    size_t len,
    size_t chunk_size,
    size_t n_chunks,
    const uint64_t *__restrict__ chunk_pos_off,
    const uint64_t *__restrict__ chunk_out_off,
    const uint8_t *__restrict__ prev_last_lo,
    const uint8_t *__restrict__ next_first_lo,
    const uint64_t *__restrict__ chunk_close_pos,
    BfMaskInterval *__restrict__ out_intervals,
    size_t out_cap
) {
    size_t cid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= n_chunks) return;

    size_t beg = cid * chunk_size;
    size_t end = beg + chunk_size;
    if (end > len) end = len;

    uint32_t pos = (uint32_t)chunk_pos_off[cid];
    uint64_t out_idx = chunk_out_off[cid];

    int first_seen = 0;
    uint8_t in_run = 0;
    uint32_t rs = 0;
    uint8_t prev_lo = prev_last_lo[cid];

    for (size_t i = beg; i < end; ++i) {
        uint8_t c = raw[i];
        if (d_is_ws(c)) continue;
        uint8_t lo = (uint8_t)d_is_lo(c);
        if (!first_seen) {
            first_seen = 1;
            if (lo && prev_lo == 1) {
                /* Continuation of run opened in an earlier chunk. */
                in_run = 0;
            } else if (lo) {
                in_run = 1;
                rs = pos;
            }
        } else {
            if (lo && !in_run) {
                /* Check if we were inside a continued run from previous chunk */
                if (!(prev_lo == 1)) {
                    in_run = 1;
                    rs = pos;
                }
            } else if (!lo) {
                if (in_run) {
                    if (out_idx < out_cap) {
                        out_intervals[out_idx].from = rs;
                        out_intervals[out_idx].to = pos - 1;
                    }
                    out_idx++;
                    in_run = 0;
                }
                prev_lo = 0;
            }
        }
        pos++;
    }

    if (in_run) {
        uint32_t close_p = (next_first_lo[cid] == 1) ? (uint32_t)chunk_close_pos[cid] : (pos - 1);
        if (out_idx < out_cap) {
            out_intervals[out_idx].from = rs;
            out_intervals[out_idx].to = close_p;
        }
    }
}

/*
 * Fast per-sequence kernel for batch FASTA (count pass).
 */
__global__ void k_batch_count_seqs(
    const uint8_t *__restrict__ raw,
    const uint64_t *__restrict__ starts,
    const uint64_t *__restrict__ ends,
    size_t n_seqs,
    uint32_t *__restrict__ seq_counts
) {
    size_t sid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= n_seqs) return;

    uint64_t beg = starts[sid];
    uint64_t end = ends[sid];
    uint32_t cnt = 0;
    uint8_t in_run = 0;

    for (uint64_t i = beg; i < end; ++i) {
        uint8_t c = raw[i];
        if (d_is_ws(c)) continue;
        if (d_is_lo(c)) {
            if (!in_run) {
                in_run = 1;
                cnt++;
            }
        } else {
            in_run = 0;
        }
    }
    seq_counts[sid] = cnt;
}

/*
 * Fast per-sequence kernel for batch FASTA (emit pass).
 */
__global__ void k_batch_emit_seqs(
    const uint8_t *__restrict__ raw,
    const uint64_t *__restrict__ starts,
    const uint64_t *__restrict__ ends,
    const uint64_t *__restrict__ offsets,
    size_t n_seqs,
    BfMaskInterval *__restrict__ out_intervals,
    size_t out_cap
) {
    size_t sid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= n_seqs) return;

    uint64_t beg = starts[sid];
    uint64_t end = ends[sid];
    uint64_t out_idx = offsets[sid];
    uint32_t pos = 0;
    uint32_t rs = 0;
    uint8_t in_run = 0;

    for (uint64_t i = beg; i < end; ++i) {
        uint8_t c = raw[i];
        if (d_is_ws(c)) continue;
        if (d_is_lo(c)) {
            if (!in_run) {
                in_run = 1;
                rs = pos;
            }
        } else if (in_run) {
            if (out_idx < out_cap) {
                out_intervals[out_idx].from = rs;
                out_intervals[out_idx].to = pos - 1;
            }
            out_idx++;
            in_run = 0;
        }
        pos++;
    }
    if (in_run && out_idx < out_cap) {
        out_intervals[out_idx].from = rs;
        out_intervals[out_idx].to = pos - 1;
    }
}

extern "C" BF_EXPORT int bf_cuda_device_count(int *out_count) {
    if (!out_count) return -1;
    int c = 0;
    cudaError_t err = cudaGetDeviceCount(&c);
    if (err != cudaSuccess) {
        *out_count = 0;
        return (int)err;
    }
    *out_count = c;
    return 0;
}

extern "C" BF_EXPORT int bf_cuda_device_info(
    int device_id,
    char *name_buf,
    size_t name_cap,
    int *cc_major,
    int *cc_minor
) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) return (int)err;
    if (name_buf && name_cap > 0) {
        strncpy(name_buf, prop.name, name_cap - 1);
        name_buf[name_cap - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return 0;
}

extern "C" BF_EXPORT int bf_cuda_scan_lower_runs(
    int device_id,
    const uint8_t *data,
    size_t len,
    BfMaskInterval *out_intervals,
    size_t out_cap,
    size_t *out_count,
    uint64_t *out_total_non_nl
) {
    if (!out_count || !out_total_non_nl) return -1;
    *out_count = 0;
    *out_total_non_nl = 0;
    if (len == 0) return 0;

    if (cudaSetDevice(device_id) != cudaSuccess) return -2;

    const size_t chunk_size = 4096;
    const size_t n_chunks = (len + chunk_size - 1) / chunk_size;

    uint8_t *d_raw = nullptr;
    uint32_t *d_nws = nullptr, *d_nint = nullptr, *d_frun = nullptr;
    uint8_t *d_first = nullptr, *d_last = nullptr;

    cudaError_t err = cudaMalloc(&d_raw, len);
    if (err != cudaSuccess) return (int)err;
    err = cudaMalloc(&d_nws, n_chunks * sizeof(uint32_t));
    if (err != cudaSuccess) { cudaFree(d_raw); return (int)err; }
    err = cudaMalloc(&d_nint, n_chunks * sizeof(uint32_t));
    if (err != cudaSuccess) { cudaFree(d_raw); cudaFree(d_nws); return (int)err; }
    err = cudaMalloc(&d_first, n_chunks);
    if (err != cudaSuccess) { cudaFree(d_raw); cudaFree(d_nws); cudaFree(d_nint); return (int)err; }
    err = cudaMalloc(&d_last, n_chunks);
    if (err != cudaSuccess) { cudaFree(d_raw); cudaFree(d_nws); cudaFree(d_nint); cudaFree(d_first); return (int)err; }
    err = cudaMalloc(&d_frun, n_chunks * sizeof(uint32_t));
    if (err != cudaSuccess) { cudaFree(d_raw); cudaFree(d_nws); cudaFree(d_nint); cudaFree(d_first); cudaFree(d_last); return (int)err; }

    err = cudaMemcpy(d_raw, data, len, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) goto cleanup1;

    {
        int threads = 256;
        int blocks = (int)((n_chunks + threads - 1) / threads);
        k_count_chunks<<<blocks, threads>>>(d_raw, len, chunk_size, n_chunks, d_nws, d_nint, d_first, d_last, d_frun);
        err = cudaGetLastError();
        if (err != cudaSuccess) goto cleanup1;
    }

    {
        std::vector<uint32_t> h_nws(n_chunks), h_nint(n_chunks), h_frun(n_chunks);
        std::vector<uint8_t> h_first(n_chunks), h_last(n_chunks);
        cudaMemcpy(h_nws.data(), d_nws, n_chunks * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_nint.data(), d_nint, n_chunks * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_first.data(), d_first, n_chunks, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_last.data(), d_last, n_chunks, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_frun.data(), d_frun, n_chunks * sizeof(uint32_t), cudaMemcpyDeviceToHost);

        std::vector<uint64_t> h_pos_off(n_chunks), h_out_off(n_chunks), h_close_pos(n_chunks);
        std::vector<uint8_t> h_prev_last(n_chunks), h_next_first(n_chunks);

        uint64_t pos_acc = 0;
        uint8_t running_last = 0;
        uint64_t out_acc = 0;
        for (size_t c = 0; c < n_chunks; ++c) {
            h_pos_off[c] = pos_acc;
            h_prev_last[c] = running_last;
            h_out_off[c] = out_acc;
            uint32_t cnt = h_nint[c];
            if (h_first[c] == 1 && running_last == 1 && cnt > 0) {
                cnt--;
            }
            out_acc += cnt;
            pos_acc += h_nws[c];
            if (h_last[c] != 2) {
                running_last = h_last[c];
            }
        }
        *out_total_non_nl = pos_acc;
        *out_count = (size_t)out_acc;

        /* Walk backwards to compute exact inclusive close_pos for chunks ending in lowercase. */
        uint8_t running_first = 0;
        uint64_t running_close = pos_acc > 0 ? pos_acc - 1 : 0;
        for (size_t rc = n_chunks; rc-- > 0; ) {
            h_next_first[rc] = running_first;
            h_close_pos[rc] = running_close;
            if (h_first[rc] == 0) {
                running_first = 0;
            } else if (h_first[rc] == 1) {
                if (h_frun[rc] < h_nws[rc]) {
                    /* First run ends inside chunk rc at exact offset h_pos_off[rc] + h_frun[rc] - 1. */
                    running_close = h_pos_off[rc] + h_frun[rc] - 1;
                }
                /* Else entire non-empty chunk rc is lowercase, so keep running_close from later chunk. */
                running_first = 1;
            }
        }

        if (out_acc == 0) {
            err = cudaSuccess;
            goto cleanup1;
        }
        if (out_acc > out_cap) {
            err = (cudaError_t)2;
            goto cleanup1;
        }

        /* For guaranteed bit-exactness across multi-chunk open runs, emit via GPU when out_acc fits. */
        uint64_t *d_pos_off = nullptr, *d_out_off = nullptr, *d_close_pos = nullptr;
        uint8_t *d_prev_last = nullptr, *d_next_first = nullptr;
        BfMaskInterval *d_out = nullptr;

        cudaMalloc(&d_pos_off, n_chunks * sizeof(uint64_t));
        cudaMalloc(&d_out_off, n_chunks * sizeof(uint64_t));
        cudaMalloc(&d_close_pos, n_chunks * sizeof(uint64_t));
        cudaMalloc(&d_prev_last, n_chunks);
        cudaMalloc(&d_next_first, n_chunks);
        cudaMalloc(&d_out, (size_t)out_acc * sizeof(BfMaskInterval));

        cudaMemcpy(d_pos_off, h_pos_off.data(), n_chunks * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_out_off, h_out_off.data(), n_chunks * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_close_pos, h_close_pos.data(), n_chunks * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_prev_last, h_prev_last.data(), n_chunks, cudaMemcpyHostToDevice);
        cudaMemcpy(d_next_first, h_next_first.data(), n_chunks, cudaMemcpyHostToDevice);

        int threads = 256;
        int blocks = (int)((n_chunks + threads - 1) / threads);
        k_emit_chunks<<<blocks, threads>>>(
            d_raw, len, chunk_size, n_chunks,
            d_pos_off, d_out_off, d_prev_last, d_next_first, d_close_pos,
            d_out, (size_t)out_acc
        );
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            err = cudaMemcpy(out_intervals, d_out, (size_t)out_acc * sizeof(BfMaskInterval), cudaMemcpyDeviceToHost);
        }

        cudaFree(d_pos_off);
        cudaFree(d_out_off);
        cudaFree(d_close_pos);
        cudaFree(d_prev_last);
        cudaFree(d_next_first);
        cudaFree(d_out);
    }

cleanup1:
    cudaFree(d_raw);
    cudaFree(d_nws);
    cudaFree(d_nint);
    cudaFree(d_first);
    cudaFree(d_last);
    cudaFree(d_frun);
    return (int)err;
}

extern "C" BF_EXPORT int bf_cuda_scan_fasta_batch(
    int device_id,
    const uint8_t *raw_data,
    size_t raw_len,
    const uint64_t *seq_body_starts,
    const uint64_t *seq_body_ends,
    size_t n_seqs,
    BfMaskInterval *out_intervals,
    size_t out_cap,
    uint64_t *out_seq_offsets,
    size_t *out_total_intervals
) {
    if (!out_seq_offsets || !out_total_intervals) return -1;
    *out_total_intervals = 0;
    if (n_seqs == 0) {
        out_seq_offsets[0] = 0;
        return 0;
    }
    if (cudaSetDevice(device_id) != cudaSuccess) return -2;

    uint8_t *d_raw = nullptr;
    uint64_t *d_starts = nullptr, *d_ends = nullptr, *d_offsets = nullptr;
    uint32_t *d_counts = nullptr;
    BfMaskInterval *d_out = nullptr;

    cudaError_t err = cudaMalloc(&d_raw, raw_len ? raw_len : 1);
    if (err != cudaSuccess) return (int)err;
    err = cudaMalloc(&d_starts, n_seqs * sizeof(uint64_t));
    if (err != cudaSuccess) { cudaFree(d_raw); return (int)err; }
    err = cudaMalloc(&d_ends, n_seqs * sizeof(uint64_t));
    if (err != cudaSuccess) { cudaFree(d_raw); cudaFree(d_starts); return (int)err; }
    err = cudaMalloc(&d_counts, n_seqs * sizeof(uint32_t));
    if (err != cudaSuccess) { cudaFree(d_raw); cudaFree(d_starts); cudaFree(d_ends); return (int)err; }

    if (raw_len > 0) {
        err = cudaMemcpy(d_raw, raw_data, raw_len, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) goto cleanup;
    }
    err = cudaMemcpy(d_starts, seq_body_starts, n_seqs * sizeof(uint64_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) goto cleanup;
    err = cudaMemcpy(d_ends, seq_body_ends, n_seqs * sizeof(uint64_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) goto cleanup;

    {
        int threads = 256;
        int blocks = (int)((n_seqs + threads - 1) / threads);
        k_batch_count_seqs<<<blocks, threads>>>(d_raw, d_starts, d_ends, n_seqs, d_counts);
        err = cudaGetLastError();
        if (err != cudaSuccess) goto cleanup;

        std::vector<uint32_t> h_counts(n_seqs);
        err = cudaMemcpy(h_counts.data(), d_counts, n_seqs * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) goto cleanup;

        uint64_t acc = 0;
        for (size_t i = 0; i < n_seqs; ++i) {
            out_seq_offsets[i] = acc;
            acc += h_counts[i];
        }
        out_seq_offsets[n_seqs] = acc;
        *out_total_intervals = (size_t)acc;

        if (acc == 0) {
            err = cudaSuccess;
            goto cleanup;
        }
        if (acc > out_cap) {
            err = (cudaError_t)2;
            goto cleanup;
        }

        err = cudaMalloc(&d_offsets, (n_seqs + 1) * sizeof(uint64_t));
        if (err != cudaSuccess) goto cleanup;
        err = cudaMalloc(&d_out, (size_t)acc * sizeof(BfMaskInterval));
        if (err != cudaSuccess) { cudaFree(d_offsets); goto cleanup; }

        err = cudaMemcpy(d_offsets, out_seq_offsets, (n_seqs + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) { cudaFree(d_offsets); cudaFree(d_out); goto cleanup; }

        k_batch_emit_seqs<<<blocks, threads>>>(d_raw, d_starts, d_ends, d_offsets, n_seqs, d_out, (size_t)acc);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            err = cudaMemcpy(out_intervals, d_out, (size_t)acc * sizeof(BfMaskInterval), cudaMemcpyDeviceToHost);
        }
        cudaFree(d_offsets);
        cudaFree(d_out);
    }

cleanup:
    cudaFree(d_raw);
    cudaFree(d_starts);
    cudaFree(d_ends);
    cudaFree(d_counts);
    return (int)err;
}
