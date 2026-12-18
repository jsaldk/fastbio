/*
 * mafft-fast CUDA kernels: warp-per-pair register-only __shfl_up_sync
 * anti-diagonal wavefront DP + L2-hot device traceback for L-INS-i (L__align11)
 * and G-INS-i (G__align11).
 *
 * Every lane executes the exact integer recurrence of csrc/mafft_dp_template.h
 * (bit-identical to C MAFFT 7.526 and rust-MAFFT). Compiled with -fmad=false.
 */
#include "mafft_cuda.h"
#include <cuda_runtime.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WARPS_PER_BLOCK 4
#define THREADS_PER_BLOCK (WARPS_PER_BLOCK * 32)
#define LOCALSTOP16 ((int16_t)-32768)
#define MAX_SHMEM_N 1024

static inline int pick_gpu(int gpu_id) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
    int id = (gpu_id >= 0 && gpu_id < count) ? gpu_id : 0;
    if (cudaSetDevice(id) != cudaSuccess) return -1;
    return id;
}

extern "C" int mafft_cuda_available(int gpu_id) {
    return pick_gpu(gpu_id) >= 0 ? 1 : 0;
}

extern "C" int mafft_cuda_device_info(int gpu_id, char *buf, int buf_len) {
    if (!buf || buf_len <= 0) return -1;
    int id = pick_gpu(gpu_id);
    if (id < 0) return -1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, id) != cudaSuccess) return -1;
    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    snprintf(buf, (size_t)buf_len,
             "CUDA GPU %d: %s (sm_%d%d, %.1f GiB VRAM, driver %d.%d, runtime %d.%d)",
             id, prop.name, prop.major, prop.minor,
             (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
             drv / 1000, (drv % 100) / 10, rt / 1000, (rt % 100) / 10);
    return 0;
}

/* Warp-per-pair local (L__align11) or global (G__align11) DP + device traceback.
 * Shared memory per warp: 3 * (max_n_in_batch + 1) * sizeof(int32_t).
 */
template <bool IS_GLOBAL>
__global__ void mafft_pair_dp_kernel(
    int head_gap,
    int tail_gap,
    const uint8_t *__restrict__ flat_seqs,
    const int32_t *__restrict__ seq_offs,
    const int32_t *__restrict__ seq_lens,
    int A,
    const int32_t *__restrict__ mtx,
    int32_t open_pen,
    int32_t ext_pen,
    int32_t thr,
    int batch_start,
    int batch_count,
    int max_n_stride,
    const int32_t *__restrict__ pair_i,
    const int32_t *__restrict__ pair_j,
    int16_t *__restrict__ ijp_slab,
    const int64_t *__restrict__ ijp_offs,
    int32_t *__restrict__ out_score,
    int32_t *__restrict__ out_off1,
    int32_t *__restrict__ out_off2,
    int32_t *__restrict__ out_nops,
    const int64_t *__restrict__ op_offs,
    uint8_t *__restrict__ out_ops
) {
    extern __shared__ int32_t shmem[];
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bidx = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (bidx >= batch_count) return;

    const int p = batch_start + bidx;
    const int si = pair_i[p];
    const int sj = pair_j[p];
    const int n = seq_lens[si];
    const int m = seq_lens[sj];
    const uint8_t *s1 = flat_seqs + seq_offs[si];
    const uint8_t *s2 = flat_seqs + seq_offs[sj];
    const int Z = A - 1;

    if (n <= 0 || m <= 0 || n > max_n_stride - 1 || n >= 32000 || m >= 32000) {
        if (lane == 0) {
            out_nops[p] = -1;
            out_score[p] = 0;
            out_off1[p] = 0;
            out_off2[p] = 0;
        }
        return;
    }

    int32_t *border_cur = shmem + (size_t)warp_in_block * 3 * max_n_stride;
    int32_t *border_mi  = border_cur + max_n_stride;
    int32_t *border_mpi = border_mi  + max_n_stride;
    int16_t *ijp = ijp_slab + ijp_offs[bidx];
    const int ijp_stride = m + 1;

    /* Initialize column-0 border (initverticalw) in parallel across warp. */
    const int s2_0 = (int)s2[0];
    for (int k = lane; k <= n; k += 32) {
        int32_t v = (k < n) ? mtx[(int)s1[k] * A + s2_0] : 0;
        if (IS_GLOBAL && head_gap && k >= 1) v += open_pen;
        border_cur[k] = v;
    }
    __syncwarp();

    const int n_rows = IS_GLOBAL ? (tail_gap ? n : (n - 1)) : n;
    const int n_stripes = (m + 31) >> 5;
    const int s1_0 = (int)s1[0];

    int32_t best_wm = INT_MIN;
    int32_t best_i = 0;
    int32_t best_j = 0;
    int32_t final_wm = 0;

    for (int s = 0; s < n_stripes; s++) {
        const int j = (s << 5) + lane + 1;
        const int s2_code = (j < m) ? (int)s2[j] : Z;
        const int s2_prev = (j - 1 < m) ? (int)s2[j - 1] : Z;

        int32_t prev_val = (j < m) ? mtx[s1_0 * A + s2_code] : 0;
        if (IS_GLOBAL && head_gap && j <= m) prev_val += open_pen;

        int32_t mj = (j <= m) ? mtx[s1_0 * A + s2_prev] : 0;
        if (IS_GLOBAL && head_gap && (j - 1) >= 1 && j <= m) mj += open_pen;
        int32_t mpj = 0;

        const int32_t next_border0 = prev_val;
        int32_t last_old_prev = 0;
        int32_t last_mi = 0;
        int32_t last_mpi = 0;

        const int n_steps = n_rows + 31;
        for (int step = 1; step <= n_steps; step++) {
            const int i = step - lane;
            const int32_t sh_pd  = __shfl_up_sync(0xffffffff, last_old_prev, 1);
            const int32_t sh_mi  = __shfl_up_sync(0xffffffff, last_mi, 1);
            const int32_t sh_mpi = __shfl_up_sync(0xffffffff, last_mpi, 1);

            if (i >= 1 && i <= n_rows && j <= m) {
                const int32_t pd = (lane == 0) ? border_cur[i - 1] : sh_pd;
                int32_t mi  = (lane == 0) ? ((s == 0) ? border_cur[i - 1] : border_mi[i]) : sh_mi;
                int32_t mpi = (lane == 0) ? ((s == 0) ? 0 : border_mpi[i]) : sh_mpi;

                int32_t wm = pd;
                int32_t tr = 0;
                int32_t g = mi + open_pen;
                if (g > wm) {
                    wm = g;
                    tr = -(j - mpi);
                }
                if (IS_GLOBAL) {
                    if (pd >= mi) { mi = pd; mpi = j - 1; }
                    mi += (i < n) ? ext_pen : 0;
                } else {
                    if (pd > mi) { mi = pd; mpi = j - 1; }
                    mi += ext_pen;
                }

                g = mj + open_pen;
                if (g > wm) {
                    wm = g;
                    tr = i - mpj;
                }
                if (IS_GLOBAL) {
                    if (pd >= mj) { mj = pd; mpj = i - 1; }
                    if (j < m) mj += ext_pen;
                } else {
                    if (pd > mj) { mj = pd; mpj = i - 1; }
                    mj += ext_pen;
                }

                if (!IS_GLOBAL) {
                    if (wm > best_wm ||
                        (wm == best_wm && (i < best_i || (i == best_i && j < best_j)))) {
                        best_wm = wm;
                        best_i = i;
                        best_j = j;
                    }
                    if (wm < thr) {
                        tr = LOCALSTOP16;
                        wm = thr;
                    }
                } else {
                    if (i == n_rows && j == m) {
                        final_wm = wm;
                    }
                }

                ijp[(size_t)i * ijp_stride + j] = (int16_t)tr;
                const int32_t ms = (i < n && j < m) ? mtx[(int)s1[i] * A + s2_code] : 0;
                last_old_prev = prev_val;
                prev_val = ms + wm;
                last_mi = mi;
                last_mpi = mpi;

                if (lane == 31) {
                    border_cur[i] = prev_val;
                    border_mi[i] = mi;
                    border_mpi[i] = mpi;
                }
            }
            /* Safe to update border_cur[0] for next stripe after step 1 (lane 0 read it at step 1). */
            if (step == 2 && lane == 31) {
                border_cur[0] = next_border0;
            }
        }
        /* Handle very short n_rows == 1 where step == 2 still ran (n_steps = 32). */
        __syncwarp();
    }

    if (!IS_GLOBAL) {
        /* Warp reduction of (best_wm, best_i, best_j) with exact row-major tie-break. */
        for (int off = 16; off > 0; off >>= 1) {
            const int32_t cw = __shfl_down_sync(0xffffffff, best_wm, off);
            const int32_t ci = __shfl_down_sync(0xffffffff, best_i, off);
            const int32_t cj = __shfl_down_sync(0xffffffff, best_j, off);
            if (cw > best_wm ||
                (cw == best_wm && (ci < best_i || (ci == best_i && cj < best_j)))) {
                best_wm = cw;
                best_i = ci;
                best_j = cj;
            }
        }
    } else {
        /* Broadcast final_wm from the lane holding j == m. */
        const int target_lane = (m - 1) & 31;
        final_wm = __shfl_sync(0xffffffff, final_wm, target_lane);
    }

    /* Lane 0 runs exact Ltracking / Atracking traceback while ijp is hot in L2. */
    if (lane == 0) {
        uint8_t *ops = out_ops + op_offs[p];
        int nops = 0;
        if (!IS_GLOBAL) {
            if (best_i == 0 || best_j == 0 || best_wm <= 0) {
                out_score[p] = 0;
                out_off1[p] = 0;
                out_off2[p] = 0;
                out_nops[p] = 0;
                return;
            }
            int iin = best_i;
            int jin = best_j;
            int last_ifi = iin;
            int last_jfi = jin;
            while (iin > 0 && jin > 0 && iin <= n && jin <= m) {
                const int16_t v = ijp[(size_t)iin * ijp_stride + jin];
                if (v == LOCALSTOP16) {
                    last_ifi = iin;
                    last_jfi = jin;
                    break;
                }
                int ifi, jfi;
                if (v < 0) {
                    ifi = iin - 1;
                    jfi = jin + (int)v;
                    for (int l = jin - jfi - 1; l > 0; l--) ops[nops++] = 2; /* Insert */
                } else if (v > 0) {
                    ifi = iin - (int)v;
                    jfi = jin - 1;
                    for (int l = iin - ifi - 1; l > 0; l--) ops[nops++] = 1; /* Delete */
                } else {
                    ifi = iin - 1;
                    jfi = jin - 1;
                }
                if (ifi < n && jfi < m) {
                    ops[nops++] = 0; /* Match */
                }
                last_ifi = ifi;
                last_jfi = jfi;
                if (ifi <= 0 || jfi <= 0 ||
                    ijp[(size_t)ifi * ijp_stride + jfi] == LOCALSTOP16) {
                    break;
                }
                iin = ifi;
                jin = jfi;
            }
            /* Reverse ops to forward order. */
            for (int a = 0, b = nops - 1; a < b; a++, b--) {
                uint8_t t = ops[a]; ops[a] = ops[b]; ops[b] = t;
            }
            out_score[p] = best_wm;
            out_off1[p] = last_ifi > 0 ? last_ifi : 0;
            out_off2[p] = last_jfi > 0 ? last_jfi : 0;
            out_nops[p] = nops;
        } else {
            /* Global Atracking from (n, m) back to (0, 0). */
            int iin = n;
            int jin = m;
            while (iin > 0 && jin > 0) {
                const int16_t v = (iin <= n_rows) ? ijp[(size_t)iin * ijp_stride + jin] : 0;
                if (v == 0) {
                    ops[nops++] = 0;
                    iin--; jin--;
                } else if (v < 0) {
                    const int k = -(int)v;
                    const int ifi = iin - 1;
                    const int jfi = jin - k;
                    for (int jj = jin - 1; jj > jfi; jj--) ops[nops++] = 2; /* Insert */
                    ops[nops++] = 0; /* Match */
                    iin = ifi; jin = jfi;
                } else {
                    const int k = (int)v;
                    const int ifi = iin - k;
                    const int jfi = jin - 1;
                    for (int ii = iin - 1; ii > ifi; ii--) ops[nops++] = 1; /* Delete */
                    ops[nops++] = 0; /* Match */
                    iin = ifi; jin = jfi;
                }
            }
            while (iin > 0) { ops[nops++] = 1; iin--; }
            while (jin > 0) { ops[nops++] = 2; jin--; }
            for (int a = 0, b = nops - 1; a < b; a++, b--) {
                uint8_t t = ops[a]; ops[a] = ops[b]; ops[b] = t;
            }
            out_score[p] = tail_gap ? final_wm : 0;
            out_off1[p] = 0;
            out_off2[p] = 0;
            out_nops[p] = nops;
        }
    }
}

#define CUDA_CHK(expr) do { if ((expr) != cudaSuccess) { rc = -2; goto cleanup; } } while (0)

extern "C" int mafft_cuda_align_pairs(
    int gpu_id,
    int is_global,
    int head_gap,
    int tail_gap,
    int n_seqs,
    const uint8_t *flat_seqs,
    const int32_t *seq_offs,
    const int32_t *seq_lens,
    int n_alpha_stride,
    const int32_t *mtx,
    int32_t open_pen,
    int32_t ext_pen,
    int32_t thr,
    int n_pairs,
    const int32_t *pair_i,
    const int32_t *pair_j,
    int32_t *out_score,
    int32_t *out_off1,
    int32_t *out_off2,
    int32_t *out_nops,
    const int64_t *op_offs,
    uint8_t *out_ops
) {
    if (n_pairs <= 0 || n_seqs <= 0) return 0;
    if (pick_gpu(gpu_id) < 0) return -1;

    int max_n = 0;
    int64_t total_seq_bytes = 0;
    for (int i = 0; i < n_seqs; i++) {
        if (seq_lens[i] > max_n) max_n = seq_lens[i];
        int64_t end = (int64_t)seq_offs[i] + seq_lens[i];
        if (end > total_seq_bytes) total_seq_bytes = end;
    }
    if (max_n > MAX_SHMEM_N) return -3; /* caller falls back to CPU for ultra-long seqs */

    const int max_n_stride = max_n + 1;
    const size_t shmem_bytes = (size_t)WARPS_PER_BLOCK * 3 * max_n_stride * sizeof(int32_t);
    const int64_t total_op_bytes = op_offs[n_pairs];

    /* Bounded VRAM slab for ijp traceback: min(512 MiB, 25% of free VRAM). */
    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    size_t slab_bytes = 512ULL << 20;
    if (free_mem > 0 && free_mem / 4 < slab_bytes) slab_bytes = free_mem / 4;
    if (slab_bytes < (64ULL << 20)) slab_bytes = 64ULL << 20;
    const int64_t slab_elems = (int64_t)(slab_bytes / sizeof(int16_t));

    int rc = 0;
    uint8_t *d_seqs = NULL, *d_ops = NULL;
    int32_t *d_soffs = NULL, *d_slens = NULL, *d_mtx = NULL;
    int32_t *d_pi = NULL, *d_pj = NULL;
    int32_t *d_score = NULL, *d_off1 = NULL, *d_off2 = NULL, *d_nops = NULL;
    int64_t *d_op_offs = NULL, *d_ijp_offs = NULL;
    int16_t *d_ijp = NULL;
    int64_t *h_ijp_offs = (int64_t *)malloc((size_t)n_pairs * sizeof(int64_t));
    if (!h_ijp_offs) { rc = -4; goto cleanup; }

    CUDA_CHK(cudaMalloc(&d_seqs, (size_t)(total_seq_bytes > 0 ? total_seq_bytes : 1)));
    CUDA_CHK(cudaMalloc(&d_soffs, (size_t)n_seqs * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_slens, (size_t)n_seqs * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_mtx, (size_t)n_alpha_stride * n_alpha_stride * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_pi, (size_t)n_pairs * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_pj, (size_t)n_pairs * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_score, (size_t)n_pairs * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_off1, (size_t)n_pairs * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_off2, (size_t)n_pairs * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_nops, (size_t)n_pairs * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_op_offs, (size_t)(n_pairs + 1) * sizeof(int64_t)));
    CUDA_CHK(cudaMalloc(&d_ops, (size_t)(total_op_bytes > 0 ? total_op_bytes : 1)));
    CUDA_CHK(cudaMalloc(&d_ijp_offs, (size_t)n_pairs * sizeof(int64_t)));
    CUDA_CHK(cudaMalloc(&d_ijp, (size_t)slab_elems * sizeof(int16_t)));

    CUDA_CHK(cudaMemcpy(d_seqs, flat_seqs, (size_t)total_seq_bytes, cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_soffs, seq_offs, (size_t)n_seqs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_slens, seq_lens, (size_t)n_seqs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_mtx, mtx, (size_t)n_alpha_stride * n_alpha_stride * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_pi, pair_i, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_pj, pair_j, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_op_offs, op_offs, (size_t)(n_pairs + 1) * sizeof(int64_t), cudaMemcpyHostToDevice));

    /* Launch batches that fit inside `d_ijp`. */
    for (int start = 0; start < n_pairs; ) {
        int64_t cur_off = 0;
        int cnt = 0;
        while (start + cnt < n_pairs) {
            const int p = start + cnt;
            const int64_t n = seq_lens[pair_i[p]];
            const int64_t m = seq_lens[pair_j[p]];
            const int64_t need = (n + 1) * (m + 1);
            if (need > slab_elems) {
                if (cnt == 0) { rc = -5; goto cleanup; }
                break;
            }
            if (cur_off + need > slab_elems) break;
            h_ijp_offs[cnt] = cur_off;
            cur_off += need;
            cnt++;
        }
        CUDA_CHK(cudaMemcpy(d_ijp_offs, h_ijp_offs, (size_t)cnt * sizeof(int64_t), cudaMemcpyHostToDevice));
        const int blocks = (cnt + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        if (is_global) {
            mafft_pair_dp_kernel<true><<<blocks, THREADS_PER_BLOCK, shmem_bytes>>>(
                head_gap, tail_gap, d_seqs, d_soffs, d_slens, n_alpha_stride, d_mtx,
                open_pen, ext_pen, thr, start, cnt, max_n_stride,
                d_pi, d_pj, d_ijp, d_ijp_offs,
                d_score, d_off1, d_off2, d_nops, d_op_offs, d_ops);
        } else {
            mafft_pair_dp_kernel<false><<<blocks, THREADS_PER_BLOCK, shmem_bytes>>>(
                head_gap, tail_gap, d_seqs, d_soffs, d_slens, n_alpha_stride, d_mtx,
                open_pen, ext_pen, thr, start, cnt, max_n_stride,
                d_pi, d_pj, d_ijp, d_ijp_offs,
                d_score, d_off1, d_off2, d_nops, d_op_offs, d_ops);
        }
        CUDA_CHK(cudaGetLastError());
        start += cnt;
    }

    CUDA_CHK(cudaDeviceSynchronize());
    CUDA_CHK(cudaMemcpy(out_score, d_score, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(out_off1, d_off1, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(out_off2, d_off2, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(out_nops, d_nops, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (total_op_bytes > 0) {
        CUDA_CHK(cudaMemcpy(out_ops, d_ops, (size_t)total_op_bytes, cudaMemcpyDeviceToHost));
    }

cleanup:
    free(h_ijp_offs);
    cudaFree(d_seqs); cudaFree(d_soffs); cudaFree(d_slens); cudaFree(d_mtx);
    cudaFree(d_pi); cudaFree(d_pj);
    cudaFree(d_score); cudaFree(d_off1); cudaFree(d_off2); cudaFree(d_nops);
    cudaFree(d_op_offs); cudaFree(d_ops); cudaFree(d_ijp_offs); cudaFree(d_ijp);
    return rc;
}
