/* muscle_cuda.cu - Clean-room CUDA backend for muscle-fast (MUSCLE 5.3 PPP).
 *
 * Implements:
 *   1. mf_cuda_posteriors: warp-per-pair register-only __shfl_up_sync 32-row
 *      strip 5-state Pair-HMM Forward-Backward + fused exact mf_post_value +
 *      warp-cooperative EA DP + CSR compaction in bounded single-slab VRAM.
 *   2. mf_cuda_consistency: GPU CSC build + zero-ping-pong multi-iteration
 *      sparse ProbCons consistency transformation in exact ascending (Z, z)
 *      order with explicit __fmaf_rn for 100% bit-exact GPU == CPU parity.
 *
 * Compiled with --fmad=false so every FMA matches muscle_core.h explicitly.
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "muscle_core.h"

typedef struct mf_entry {
    float p;
    uint32_t col;
} mf_entry_t;

typedef struct mf_cuda_ctx {
    int dev_id;
    uint64_t peak_vram;
    cudaStream_t stream;
    /* Cached sparse store in VRAM for zero-reupload GPU BuildPost */
    uint32_t sp_nseq;
    uint64_t sp_npairs;
    uint64_t sp_total_off;
    uint64_t sp_total_ent;
    uint32_t *d_sp_seq_len;
    uint64_t *d_sp_row_off;
    uint64_t *d_sp_ent_off;
    uint32_t *d_sp_offsets;
    mf_entry_t *d_sp_entries;
    /* Reusable BuildPost scratch */
    uint32_t *d_smi1, *d_smi2, *d_p2c1, *d_p2c2;
    uint64_t *d_p2c1_off, *d_p2c2_off;
    double *d_post_f64;
    float *d_post_f32;
    uint64_t cap_n1, cap_n2, cap_p2c1, cap_p2c2, cap_post;
} mf_cuda_ctx_t;

static void free_cached_sparse(mf_cuda_ctx_t *ctx) {
    cudaFree(ctx->d_sp_seq_len); ctx->d_sp_seq_len = NULL;
    cudaFree(ctx->d_sp_row_off); ctx->d_sp_row_off = NULL;
    cudaFree(ctx->d_sp_ent_off); ctx->d_sp_ent_off = NULL;
    cudaFree(ctx->d_sp_offsets); ctx->d_sp_offsets = NULL;
    cudaFree(ctx->d_sp_entries); ctx->d_sp_entries = NULL;
    ctx->sp_nseq = 0; ctx->sp_npairs = 0; ctx->sp_total_off = 0; ctx->sp_total_ent = 0;
}

static inline void track_vram(mf_cuda_ctx_t *ctx, uint64_t bytes) {
    if (bytes > ctx->peak_vram) ctx->peak_vram = bytes;
}

__device__ __forceinline__ uint64_t d_pair_index(uint32_t n, uint32_t i, uint32_t j) {
    return (uint64_t)i * n - ((uint64_t)i * (i + 1)) / 2 + (j - i - 1);
}

/* ============================================================================
 * Kernel 1: Warp-per-pair 5-state Pair-HMM Forward + Backward + Posterior +
 *           EA DP + per-row sparse count.
 * ============================================================================ */
struct PairBatchDesc {
    uint32_t xi, yi;
    uint32_t lx, ly;
    uint64_t x_off, y_off;
    uint64_t fm_off;      /* offset into d_fm (lx * ly floats) */
    uint64_t bdr_off;     /* offset into d_border (5 * (ly + 1) floats) */
    uint64_t col_off;     /* offset into d_col0 (2 * (lx + 1) floats) */
    uint64_t roff_off;    /* offset into d_row_off_batch (lx + 1 uint32s) */
};

__global__ void k_pair_post_and_count(
    const mf_hmm_t *__restrict__ hmm,
    const uint8_t *__restrict__ seqs,
    const PairBatchDesc *__restrict__ descs,
    uint32_t npairs_batch,
    float *__restrict__ d_fm,
    float *__restrict__ d_border,
    float *__restrict__ d_col0,
    uint32_t *__restrict__ d_offsets,
    uint32_t *__restrict__ d_pair_nnz,
    float *__restrict__ d_pair_ea)
{
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31;
    if (warp_id >= npairs_batch) return;

    const PairBatchDesc d = descs[warp_id];
    const uint32_t LX = d.lx;
    const uint32_t LY = d.ly;
    const uint8_t *X = seqs + d.x_off;
    const uint8_t *Y = seqs + d.y_off;
    float *fm = d_fm + d.fm_off;
    float *bdr = d_border + d.bdr_off;
    float *colIX = d_col0 + d.col_off;
    float *colJX = colIX + (LX + 1);
    uint32_t *offs = d_offsets + d.roff_off;

    const float tSM = hmm->start[MF_M];
    const float tSI = hmm->start[MF_IX];
    const float tSJ = hmm->start[MF_JX];
    const float tMM = hmm->trans[MF_M][MF_M];
    const float tMI = hmm->trans[MF_M][MF_IX];
    const float tMJ = hmm->trans[MF_M][MF_JX];
    const float tII = hmm->trans[MF_IX][MF_IX];
    const float tIM = hmm->trans[MF_IX][MF_M];
    const float tJJ = hmm->trans[MF_JX][MF_JX];
    const float tJM = hmm->trans[MF_JX][MF_M];
    const float *Ins = hmm->ins;
    const float *Match = hmm->match;
    const float LZ = MF_LOG_ZERO;
    const uint32_t W = LY + 1;

    /* Initialize row 0 in bdr and col 0 in colIX/colJX (lane 0 sequential for exactness) */
    if (lane == 0) {
        bdr[0 * W + 0] = LZ; bdr[1 * W + 0] = LZ; bdr[2 * W + 0] = LZ;
        bdr[3 * W + 0] = LZ; bdr[4 * W + 0] = LZ;
        float iy = tSI + Ins[Y[0]];
        float jy = tSJ + Ins[Y[0]];
        for (uint32_t j = 1; j <= LY; ++j) {
            if (j >= 2) {
                float e = Ins[Y[j - 1]];
                iy = (iy + e) + tII;
                jy = (jy + e) + tJJ;
            }
            bdr[0 * W + j] = LZ;
            bdr[1 * W + j] = LZ;
            bdr[2 * W + j] = iy;
            bdr[3 * W + j] = LZ;
            bdr[4 * W + j] = jy;
        }
        colIX[0] = LZ;
        colJX[0] = LZ;
        float ix = tSI + Ins[X[0]];
        float jx = tSJ + Ins[X[0]];
        colIX[1] = ix;
        colJX[1] = jx;
        for (uint32_t i = 2; i <= LX; ++i) {
            float e = Ins[X[i - 1]];
            ix = (ix + e) + tII;
            jx = (jx + e) + tJJ;
            colIX[i] = ix;
            colJX[i] = jx;
        }
    }
    __syncwarp();

    const float emit00 = tSM + Match[X[0] * 256 + Y[0]];
    float endM = LZ, endIX = LZ, endIY = LZ, endJX = LZ, endJY = LZ;

    /* ---------------- Forward pass: 32-row vertical strips ---------------- */
    for (uint32_t i0 = 1; i0 <= LX; i0 += 32) {
        const uint32_t i = i0 + lane;
        const bool active = (i <= LX);
        const uint8_t x = active ? X[i - 1] : 0;
        const float ex = Ins[x];
        const float *mrow = Match + (uint32_t)x * 256;

        /* Left neighbor (i, 0) */
        float lM = LZ, lIY = LZ, lJY = LZ;
        /* Upper-left neighbor (i-1, 0) */
        float ulM = LZ, ulIY = LZ, ulJY = LZ;
        float ulIX = (i > 1 && i <= LX) ? colIX[i - 1] : LZ;
        float ulJX = (i > 1 && i <= LX) ? colJX[i - 1] : LZ;

        /* Registers holding this lane's output from the previous step for shfl_up */
        float pM = LZ, pIX = LZ, pIY = LZ, pJX = LZ, pJY = LZ;

        const uint32_t nsteps = LY + 31;
        for (uint32_t s = 0; s < nsteps; ++s) {
            /* Fetch upper neighbor (i-1, j) from lane-1's previous step */
            float shM  = __shfl_up_sync(0xffffffffu, pM, 1);
            float shIX = __shfl_up_sync(0xffffffffu, pIX, 1);
            float shIY = __shfl_up_sync(0xffffffffu, pIY, 1);
            float shJX = __shfl_up_sync(0xffffffffu, pJX, 1);
            float shJY = __shfl_up_sync(0xffffffffu, pJY, 1);

            int j = (int)s - (int)lane + 1;
            if (j >= 1 && j <= (int)LY) {
                float uM, uIX, uIY, uJX, uJY;
                if (lane == 0) {
                    uM  = bdr[0 * W + j];
                    uIX = bdr[1 * W + j];
                    uIY = bdr[2 * W + j];
                    uJX = bdr[3 * W + j];
                    uJY = bdr[4 * W + j];
                } else {
                    uM = shM; uIX = shIX; uIY = shIY; uJX = shJX; uJY = shJY;
                }
                if (active) {
                    uint8_t y = Y[j - 1];
                    float ey = Ins[y];
                    float cM;
                    if (i == 1 && j == 1) {
                        cM = emit00;
                    } else {
                        cM = mf_log_add5(
                            ulM  + tMM,
                            ulIX + tIM,
                            ulJX + tJM,
                            ulIY + tIM,
                            ulJY + tJM) + mrow[y];
                    }
                    float cIX = mf_log_add(uIX + tII, uM + tMI) + ex;
                    float cJX = mf_log_add(uJX + tJJ, uM + tMJ) + ex;
                    float cIY = mf_log_add(lIY + tII, lM + tMI) + ey;
                    float cJY = mf_log_add(lJY + tJJ, lM + tMJ) + ey;

                    fm[(uint64_t)(i - 1) * LY + (j - 1)] = cM;
                    pM = cM; pIX = cIX; pIY = cIY; pJX = cJX; pJY = cJY;
                    lM = cM; lIY = cIY; lJY = cJY;
                    ulM = uM; ulIX = uIX; ulIY = uIY; ulJX = uJX; ulJY = uJY;

                    if (lane == 31) {
                        bdr[0 * W + j] = cM;
                        bdr[1 * W + j] = cIX;
                        bdr[2 * W + j] = cIY;
                        bdr[3 * W + j] = cJX;
                        bdr[4 * W + j] = cJY;
                    }
                    if (i == LX && j == (int)LY) {
                        endM = cM; endIX = cIX; endIY = cIY; endJX = cJX; endJY = cJY;
                    }
                }
            }
        }
        __syncwarp();
    }

    /* Broadcast final cell (LX, LY) from the lane that owned i == LX */
    uint32_t last_lane = (LX - 1) & 31;
    endM  = __shfl_sync(0xffffffffu, endM,  last_lane);
    endIX = __shfl_sync(0xffffffffu, endIX, last_lane);
    endIY = __shfl_sync(0xffffffffu, endIY, last_lane);
    endJX = __shfl_sync(0xffffffffu, endJX, last_lane);
    endJY = __shfl_sync(0xffffffffu, endJY, last_lane);

    float total = LZ;
    total = mf_log_add(total, endM  + tSM);
    total = mf_log_add(total, endIX + tSI);
    total = mf_log_add(total, endIY + tSI);
    total = mf_log_add(total, endJX + tSJ);
    total = mf_log_add(total, endJY + tSJ);

    /* ---------------- Backward pass + fused posterior ---------------- */
    /* First handle row i = LX (populates bdr[0..LY] and writes post row LX-1) */
    if (lane == 0) {
        bdr[0 * W + LY] = tSM;
        bdr[1 * W + LY] = tSI;
        bdr[2 * W + LY] = tSI;
        bdr[3 * W + LY] = tSJ;
        bdr[4 * W + LY] = tSJ;
        float bIY = tSI, bJY = tSJ;
        fm[(uint64_t)(LX - 1) * LY + (LY - 1)] =
            mf_post_value(fm[(uint64_t)(LX - 1) * LY + (LY - 1)], tSM, total);
        for (int j = (int)LY - 1; j >= 1; --j) {
            float ey = Ins[Y[j]];
            float nIY = bIY + ey;
            float nJY = bJY + ey;
            float bM = mf_log_add(tMI + nIY, tMJ + nJY);
            bIY = tII + nIY;
            bJY = tJJ + nJY;
            bdr[0 * W + j] = bM;
            bdr[1 * W + j] = LZ;
            bdr[2 * W + j] = bIY;
            bdr[3 * W + j] = LZ;
            bdr[4 * W + j] = bJY;
            fm[(uint64_t)(LX - 1) * LY + (j - 1)] =
                mf_post_value(fm[(uint64_t)(LX - 1) * LY + (j - 1)], bM, total);
        }
    }
    __syncwarp();

    /* Remaining rows i = LX - 1 down to 1 in 32-row strips */
    for (int i_hi = (int)LX - 1; i_hi >= 1; i_hi -= 32) {
        const int i = i_hi - (int)lane;
        const bool active = (i >= 1);
        const uint8_t x = active ? X[i] : 0;
        const float ex = Ins[x];
        const float *mrow = Match + (uint32_t)x * 256;

        float rIY = LZ, rJY = LZ;
        float urM = LZ;
        float pM = LZ, pIX = LZ, pIY = LZ, pJX = LZ, pJY = LZ;

        const uint32_t nsteps = LY + 31;
        for (uint32_t s = 0; s < nsteps; ++s) {
            float shM  = __shfl_up_sync(0xffffffffu, pM, 1);
            float shIX = __shfl_up_sync(0xffffffffu, pIX, 1);
            float shIY = __shfl_up_sync(0xffffffffu, pIY, 1);
            float shJX = __shfl_up_sync(0xffffffffu, pJX, 1);
            float shJY = __shfl_up_sync(0xffffffffu, pJY, 1);

            int j = (int)LY - ((int)s - (int)lane);
            if (j >= 1 && j <= (int)LY) {
                float uM, uIX, uIY, uJX, uJY;
                if (lane == 0) {
                    uM  = bdr[0 * W + j];
                    uIX = bdr[1 * W + j];
                    uIY = bdr[2 * W + j];
                    uJX = bdr[3 * W + j];
                    uJY = bdr[4 * W + j];
                } else {
                    uM = shM; uIX = shIX; uIY = shIY; uJX = shJX; uJY = shJY;
                }
                if (active) {
                    float cM, cIX, cIY, cJX, cJY;
                    if (j == (int)LY) {
                        float nIX = uIX + ex;
                        float nJX = uJX + ex;
                        cM  = mf_log_add(tMI + nIX, tMJ + nJX);
                        cIX = tII + nIX;
                        cJX = tJJ + nJX;
                        cIY = LZ;
                        cJY = LZ;
                    } else {
                        uint8_t y = Y[j];
                        float ey = Ins[y];
                        float exy = mrow[y];
                        float nM  = urM + exy;
                        float nIX = uIX + ex;
                        float nJX = uJX + ex;
                        float nIY = rIY + ey;
                        float nJY = rJY + ey;
                        cM  = mf_log_add5(tMM + nM, tMI + nIX, tMJ + nJX, tMI + nIY, tMJ + nJY);
                        cIX = mf_log_add(tII + nIX, tIM + nM);
                        cJX = mf_log_add(tJJ + nJX, tJM + nM);
                        cIY = mf_log_add(tII + nIY, tIM + nM);
                        cJY = mf_log_add(tJJ + nJY, tJM + nM);
                    }
                    float fwdM = fm[(uint64_t)(i - 1) * LY + (j - 1)];
                    fm[(uint64_t)(i - 1) * LY + (j - 1)] = mf_post_value(fwdM, cM, total);

                    pM = cM; pIX = cIX; pIY = cIY; pJX = cJX; pJY = cJY;
                    rIY = cIY; rJY = cJY;
                    urM = uM;

                    if (lane == 31) {
                        bdr[0 * W + j] = cM;
                        bdr[1 * W + j] = cIX;
                        bdr[2 * W + j] = cIY;
                        bdr[3 * W + j] = cJX;
                        bdr[4 * W + j] = cJY;
                    }
                }
            }
        }
        __syncwarp();
    }

    /* ---------------- Warp-cooperative EA DP + row nnz counts ---------------- */
    /* Reuse bdr[0..LY] as the strip border for EA DP */
    for (uint32_t j = lane; j <= LY; j += 32) bdr[j] = 0.0f;
    __syncwarp();

    float ea_score = 0.0f;
    for (uint32_t i0 = 1; i0 <= LX; i0 += 32) {
        const uint32_t i = i0 + lane;
        const bool active = (i <= LX);
        float lval = 0.0f, ulval = 0.0f, pval = 0.0f;
        uint32_t rcount = 0;
        const uint32_t nsteps = LY + 31;
        for (uint32_t s = 0; s < nsteps; ++s) {
            float sh = __shfl_up_sync(0xffffffffu, pval, 1);
            int j = (int)s - (int)lane + 1;
            if (j >= 1 && j <= (int)LY) {
                float uval = (lane == 0) ? bdr[j] : sh;
                if (active) {
                    float pv = fm[(uint64_t)(i - 1) * LY + (j - 1)];
                    if (pv >= MF_MIN_SPARSE_PROB) ++rcount;
                    float cur = mf_best3(ulval + pv, uval, lval);
                    pval = cur;
                    lval = cur;
                    ulval = uval;
                    if (lane == 31) bdr[j] = cur;
                    if (i == LX && j == (int)LY) ea_score = cur;
                }
            }
        }
        if (active) offs[i] = rcount;
        __syncwarp();
    }

    /* Prefix-sum row counts into offs[0..LX] and write pair nnz + EA */
    if (lane == 0) {
        uint32_t sum = 0;
        offs[0] = 0;
        for (uint32_t i = 1; i <= LX; ++i) {
            sum += offs[i];
            offs[i] = sum;
        }
        d_pair_nnz[warp_id] = sum;
    }
    ea_score = __shfl_sync(0xffffffffu, ea_score, last_lane);
    if (lane == 0) {
        uint32_t mn = (LX < LY) ? LX : LY;
        d_pair_ea[warp_id] = ea_score / (float)mn;
    }
}

/* ============================================================================
 * Kernel 2: Compact dense post slab into flat CSR entries (1 warp per pair).
 * ============================================================================ */
__global__ void k_pair_compact(
    const PairBatchDesc *__restrict__ descs,
    uint32_t npairs_batch,
    const float *__restrict__ d_fm,
    const uint32_t *__restrict__ d_offsets,
    const uint64_t *__restrict__ d_batch_ent_off,
    mf_entry_t *__restrict__ d_entries)
{
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31;
    if (warp_id >= npairs_batch) return;

    const PairBatchDesc d = descs[warp_id];
    const uint32_t LX = d.lx;
    const uint32_t LY = d.ly;
    const float *fm = d_fm + d.fm_off;
    const uint32_t *offs = d_offsets + d.roff_off;
    mf_entry_t *ent = d_entries + d_batch_ent_off[warp_id];

    for (uint32_t i = lane; i < LX; i += 32) {
        uint32_t pos = offs[i];
        const float *row = fm + (uint64_t)i * LY;
        for (uint32_t j = 0; j < LY; ++j) {
            float p = row[j];
            if (p >= MF_MIN_SPARSE_PROB) {
                ent[pos].p = p;
                ent[pos].col = j;
                ++pos;
            }
        }
    }
}

/* ============================================================================
 * GPU Sparse ProbCons Consistency Kernels
 * ============================================================================ */
__global__ void k_build_csc(
    uint32_t nseq,
    uint64_t npairs,
    const uint32_t *__restrict__ seq_len,
    const uint32_t *__restrict__ pair_x,
    const uint32_t *__restrict__ pair_y,
    const uint64_t *__restrict__ row_off,
    const uint64_t *__restrict__ ent_off,
    const uint32_t *__restrict__ offsets,
    const mf_entry_t *__restrict__ entries,
    const uint64_t *__restrict__ trow_off,
    uint32_t *__restrict__ toffsets,
    mf_entry_t *__restrict__ tentries,
    uint32_t *__restrict__ csr_to_csc,
    uint32_t *__restrict__ scratch_cnt)
{
    uint64_t pidx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pidx >= npairs) return;

    uint32_t xi = pair_x[pidx];
    uint32_t yi = pair_y[pidx];
    uint32_t lx = seq_len[xi];
    uint32_t ly = seq_len[yi];
    const uint32_t *off = offsets + row_off[pidx];
    const mf_entry_t *ent = entries + ent_off[pidx];
    uint32_t *toff = toffsets + trow_off[pidx];
    mf_entry_t *tent = tentries + ent_off[pidx];
    uint32_t *map = csr_to_csc + ent_off[pidx];
    uint32_t *cnt = scratch_cnt + trow_off[pidx];

    for (uint32_t c = 0; c <= ly; ++c) cnt[c] = 0;
    uint32_t nnz = off[lx];
    for (uint32_t k = 0; k < nnz; ++k) cnt[ent[k].col + 1] += 1;
    for (uint32_t c = 0; c < ly; ++c) cnt[c + 1] += cnt[c];
    for (uint32_t c = 0; c <= ly; ++c) toff[c] = cnt[c];
    for (uint32_t r = 0; r < lx; ++r) {
        for (uint32_t k = off[r]; k < off[r + 1]; ++k) {
            uint32_t c = ent[k].col;
            uint32_t pos = cnt[c]++;
            tent[pos].p = ent[k].p;
            tent[pos].col = r;
            map[k] = pos;
        }
    }
}

struct RowTask {
    uint32_t x_seq;
    uint32_t y_seq;
    uint32_t row_x;
    uint32_t pad;
    uint64_t pxy;
};

/* 1 thread per (pair, row_x): exact ascending (Z, z) order with __fmaf_rn. */
__global__ void k_cons_rows(
    uint32_t nseq,
    float inv_n,
    const RowTask *__restrict__ tasks,
    uint64_t ntasks,
    const uint64_t *__restrict__ row_off,
    const uint64_t *__restrict__ ent_off,
    const uint32_t *__restrict__ offsets,
    const mf_entry_t *__restrict__ entries,
    const uint64_t *__restrict__ trow_off,
    const uint32_t *__restrict__ toffsets,
    const mf_entry_t *__restrict__ tentries,
    float *__restrict__ new_probs)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= ntasks) return;

    const RowTask rt = tasks[tid];
    const uint32_t X = rt.x_seq;
    const uint32_t Y = rt.y_seq;
    const uint32_t x = rt.row_x;
    const uint64_t pxy = rt.pxy;

    const uint32_t *oxy = offsets + row_off[pxy];
    const uint32_t a_xy = oxy[x];
    const uint32_t nxy = oxy[x + 1] - a_xy;
    if (nxy == 0) return;

    const uint64_t base_xy = ent_off[pxy] + a_xy;
    const mf_entry_t *rxy = entries + base_xy;

    /* Process row entries in chunks of 32 (usually 1 chunk covers the whole row) */
    for (uint32_t chunk = 0; chunk < nxy; chunk += 32) {
        const uint32_t cn = (nxy - chunk < 32) ? (nxy - chunk) : 32;
        float acc[32];
        uint32_t ycol[32];
        for (uint32_t e = 0; e < cn; ++e) {
            acc[e] = rxy[chunk + e].p * 2.0f;
            ycol[e] = rxy[chunk + e].col;
        }
        const uint32_t ymin = ycol[0];
        const uint32_t ymax = ycol[cn - 1];

        for (uint32_t Z = 0; Z < nseq; ++Z) {
            if (Z == X || Z == Y) continue;
            uint32_t na;
            const mf_entry_t *A;
            uint64_t pb;
            int btrans;
            if (Z < X) {
                uint64_t pzx = d_pair_index(nseq, Z, X);
                const uint32_t *to = toffsets + trow_off[pzx];
                uint32_t st = to[x];
                na = to[x + 1] - st;
                A = tentries + ent_off[pzx] + st;
                pb = d_pair_index(nseq, Z, Y);
                btrans = 0;
            } else if (Z < Y) {
                uint64_t pxz = d_pair_index(nseq, X, Z);
                const uint32_t *oo = offsets + row_off[pxz];
                uint32_t st = oo[x];
                na = oo[x + 1] - st;
                A = entries + ent_off[pxz] + st;
                pb = d_pair_index(nseq, Z, Y);
                btrans = 0;
            } else {
                uint64_t pxz = d_pair_index(nseq, X, Z);
                const uint32_t *oo = offsets + row_off[pxz];
                uint32_t st = oo[x];
                na = oo[x + 1] - st;
                A = entries + ent_off[pxz] + st;
                pb = d_pair_index(nseq, Y, Z);
                btrans = 1;
            }
            if (na == 0) continue;
            const uint32_t *b_off = btrans ? (toffsets + trow_off[pb]) : (offsets + row_off[pb]);
            const mf_entry_t *b_base = btrans ? (tentries + ent_off[pb]) : (entries + ent_off[pb]);

            for (uint32_t a = 0; a < na; ++a) {
                const float pa = A[a].p;
                const uint32_t z = A[a].col;
                const uint32_t bst = b_off[z];
                const uint32_t nb = b_off[z + 1] - bst;
                if (nb == 0) continue;
                const mf_entry_t *Bv = b_base + bst;
                if (Bv[nb - 1].col < ymin || Bv[0].col > ymax) continue;
                uint32_t ib = 0, ie = 0;
                while (ib < nb && ie < cn) {
                    uint32_t yb = Bv[ib].col;
                    uint32_t ye = ycol[ie];
                    if (yb == ye) {
                        acc[ie] = __fmaf_rn(pa, Bv[ib].p, acc[ie]);
                        ++ib;
                        ++ie;
                    } else if (yb < ye) {
                        ++ib;
                    } else {
                        ++ie;
                    }
                }
            }
        }
        for (uint32_t e = 0; e < cn; ++e) {
            new_probs[base_xy + chunk + e] = acc[e] * inv_n;
        }
    }
}

__global__ void k_apply_probs(
    uint64_t npairs,
    const uint64_t *__restrict__ ent_off,
    uint64_t total_ent,
    const float *__restrict__ new_probs,
    const uint32_t *__restrict__ csr_to_csc,
    mf_entry_t *__restrict__ entries,
    mf_entry_t *__restrict__ tentries)
{
    /* Pair-level parallel update would be uneven; instead map global k -> pair via ent_off?
     * Even simpler: 1 warp per pair updates all entries of that pair! */
    uint64_t pidx = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    if (pidx >= npairs) return;
    uint64_t eo = ent_off[pidx];
    uint64_t eo_end = (pidx + 1 < npairs) ? ent_off[pidx + 1] : total_ent;
    mf_entry_t *tent = tentries + eo;
    for (uint64_t k = eo + lane; k < eo_end; k += 32) {
        float p = new_probs[k];
        entries[k].p = p;
        tent[csr_to_csc[k]].p = p;
    }
}

__global__ void k_build_post_f64(
    uint32_t nseq,
    const uint32_t *__restrict__ seq_len,
    const uint64_t *__restrict__ row_off,
    const uint64_t *__restrict__ ent_off,
    const uint32_t *__restrict__ offsets,
    const mf_entry_t *__restrict__ entries,
    uint32_t n1,
    const uint32_t *__restrict__ smi1,
    const uint32_t *__restrict__ p2c1,
    const uint64_t *__restrict__ p2c1_off,
    uint32_t n2,
    const uint32_t *__restrict__ smi2,
    const uint32_t *__restrict__ p2c2,
    const uint64_t *__restrict__ p2c2_off,
    uint32_t C2,
    double *__restrict__ post_f64)
{
    uint64_t warp_id = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint64_t total_pairs = (uint64_t)n1 * n2;
    if (warp_id >= total_pairs) return;

    uint32_t a = (uint32_t)(warp_id / n2);
    uint32_t b = (uint32_t)(warp_id - (uint64_t)a * n2);
    uint32_t S1 = smi1[a];
    uint32_t S2 = smi2[b];
    const uint32_t *pc1 = p2c1 + p2c1_off[a];
    const uint32_t *pc2 = p2c2 + p2c2_off[b];

    if (S1 < S2) {
        uint64_t p = d_pair_index(nseq, S1, S2);
        uint32_t LX = seq_len[S1];
        const uint32_t *off = offsets + row_off[p];
        const mf_entry_t *ent = entries + ent_off[p];
        for (uint32_t i = lane; i < LX; i += 32) {
            uint64_t base = (uint64_t)pc1[i] * C2;
            uint32_t k0 = off[i], k1 = off[i + 1];
            for (uint32_t k = k0; k < k1; ++k) {
                atomicAdd(&post_f64[base + pc2[ent[k].col]], (double)ent[k].p);
            }
        }
    } else {
        uint64_t p = d_pair_index(nseq, S2, S1);
        uint32_t LX = seq_len[S2];
        const uint32_t *off = offsets + row_off[p];
        const mf_entry_t *ent = entries + ent_off[p];
        for (uint32_t i = lane; i < LX; i += 32) {
            uint32_t col2 = pc2[i];
            uint32_t k0 = off[i], k1 = off[i + 1];
            for (uint32_t k = k0; k < k1; ++k) {
                atomicAdd(&post_f64[(uint64_t)pc1[ent[k].col] * C2 + col2], (double)ent[k].p);
            }
        }
    }
}

__global__ void k_f64_to_f32(const double *__restrict__ src, float *__restrict__ dst, uint64_t n) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = (float)src[idx];
}

/* ============================================================================
 * Exported C ABI (loaded via dlopen by Rust cuda_loader.rs)
 * ============================================================================ */
extern "C" {

void *mf_cuda_init(int gpu_id, char *name_out, size_t name_cap, int *cc_major, int *cc_minor) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return NULL;
    if (gpu_id < 0 || gpu_id >= count) gpu_id = 0;
    if (cudaSetDevice(gpu_id) != cudaSuccess) return NULL;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, gpu_id) != cudaSuccess) return NULL;
    if (name_out && name_cap > 0) {
        strncpy(name_out, prop.name, name_cap - 1);
        name_out[name_cap - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;

    mf_cuda_ctx_t *ctx = (mf_cuda_ctx_t *)calloc(1, sizeof(mf_cuda_ctx_t));
    if (!ctx) return NULL;
    ctx->dev_id = gpu_id;
    ctx->peak_vram = 0;
    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        free(ctx);
        return NULL;
    }
    return ctx;
}

void mf_cuda_destroy(void *vctx) {
    mf_cuda_ctx_t *ctx = (mf_cuda_ctx_t *)vctx;
    if (!ctx) return;
    free_cached_sparse(ctx);
    cudaFree(ctx->d_smi1); cudaFree(ctx->d_smi2);
    cudaFree(ctx->d_p2c1); cudaFree(ctx->d_p2c2);
    cudaFree(ctx->d_p2c1_off); cudaFree(ctx->d_p2c2_off);
    cudaFree(ctx->d_post_f64); cudaFree(ctx->d_post_f32);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}

uint64_t mf_cuda_peak_vram(void *vctx) {
    mf_cuda_ctx_t *ctx = (mf_cuda_ctx_t *)vctx;
    return ctx ? ctx->peak_vram : 0;
}

void mf_cuda_free_host(void *ptr) {
    free(ptr);
}

int mf_cuda_posteriors(
    void *vctx,
    const mf_hmm_t *hmm,
    uint32_t nseq,
    const uint8_t *seqs_flat,
    const uint64_t *seq_off,
    const uint32_t *seq_len,
    float *ea_mat,
    uint64_t *row_off_out,
    uint64_t *ent_off_out,
    uint32_t **offsets_out,
    mf_entry_t **entries_out,
    uint64_t *total_off_out,
    uint64_t *total_ent_out)
{
    mf_cuda_ctx_t *ctx = (mf_cuda_ctx_t *)vctx;
    if (!ctx || nseq < 2) return -1;
    cudaSetDevice(ctx->dev_id);

    const uint64_t npairs = ((uint64_t)nseq * (nseq - 1)) / 2;
    uint64_t seqs_bytes = seq_off[nseq - 1] + seq_len[nseq - 1];
    uint64_t total_off = 0;
    for (uint32_t i = 0; i < nseq; ++i)
        total_off += (uint64_t)(nseq - 1 - i) * (seq_len[i] + 1);

    uint32_t *h_offsets = (uint32_t *)malloc(total_off * sizeof(uint32_t));
    if (!h_offsets) return -2;

    /* Initial host entries capacity (grows dynamically if needed) */
    uint64_t ent_cap = total_off * 16 + 4096;
    mf_entry_t *h_entries = (mf_entry_t *)malloc(ent_cap * sizeof(mf_entry_t));
    if (!h_entries) { free(h_offsets); return -2; }

    /* Upload HMM and concatenated sequences */
    mf_hmm_t *d_hmm = NULL;
    uint8_t *d_seqs = NULL;
    if (cudaMalloc(&d_hmm, sizeof(mf_hmm_t)) != cudaSuccess ||
        cudaMalloc(&d_seqs, seqs_bytes) != cudaSuccess) {
        free(h_offsets); free(h_entries);
        cudaFree(d_hmm); cudaFree(d_seqs);
        return -3;
    }
    cudaMemcpyAsync(d_hmm, hmm, sizeof(mf_hmm_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(d_seqs, seqs_flat, seqs_bytes, cudaMemcpyHostToDevice, ctx->stream);

    /* Bounded single-slab VRAM budget: <= 384 MiB for fm slab */
    const uint64_t MAX_FM_FLOATS = (384ULL * 1024 * 1024) / sizeof(float);
    const uint32_t MAX_BATCH_PAIRS = 8192;

    PairBatchDesc *h_descs = (PairBatchDesc *)malloc(MAX_BATCH_PAIRS * sizeof(PairBatchDesc));
    uint32_t *h_pair_nnz = (uint32_t *)malloc(MAX_BATCH_PAIRS * sizeof(uint32_t));
    float *h_pair_ea = (float *)malloc(MAX_BATCH_PAIRS * sizeof(float));
    uint64_t *h_batch_ent_off = (uint64_t *)malloc(MAX_BATCH_PAIRS * sizeof(uint64_t));

    float *d_fm = NULL, *d_border = NULL, *d_col0 = NULL, *d_pair_ea = NULL;
    uint32_t *d_off_batch = NULL, *d_pair_nnz = NULL;
    uint64_t *d_batch_ent_off = NULL;
    PairBatchDesc *d_descs = NULL;
    mf_entry_t *d_ent_batch = NULL;
    uint64_t cap_fm = 0, cap_bdr = 0, cap_col = 0, cap_off = 0, cap_ent = 0;

    cudaMalloc(&d_descs, MAX_BATCH_PAIRS * sizeof(PairBatchDesc));
    cudaMalloc(&d_pair_nnz, MAX_BATCH_PAIRS * sizeof(uint32_t));
    cudaMalloc(&d_pair_ea, MAX_BATCH_PAIRS * sizeof(float));
    cudaMalloc(&d_batch_ent_off, MAX_BATCH_PAIRS * sizeof(uint64_t));

    uint64_t cur_pidx = 0;
    uint64_t cur_row_off = 0;
    uint64_t cur_ent_off = 0;
    uint32_t pi = 0, pj = 1;

    while (cur_pidx < npairs) {
        uint32_t nb = 0;
        uint64_t sum_fm = 0, sum_bdr = 0, sum_col = 0, sum_off = 0;

        while (cur_pidx + nb < npairs && nb < MAX_BATCH_PAIRS) {
            uint32_t lx = seq_len[pi];
            uint32_t ly = seq_len[pj];
            uint64_t fm_sz = (uint64_t)lx * ly;
            if (nb > 0 && sum_fm + fm_sz > MAX_FM_FLOATS) break;

            PairBatchDesc &bd = h_descs[nb];
            bd.xi = pi;
            bd.yi = pj;
            bd.lx = lx;
            bd.ly = ly;
            bd.x_off = seq_off[pi];
            bd.y_off = seq_off[pj];
            bd.fm_off = sum_fm;
            bd.bdr_off = sum_bdr;
            bd.col_off = sum_col;
            bd.roff_off = sum_off;

            row_off_out[cur_pidx + nb] = cur_row_off + sum_off;
            sum_fm += fm_sz;
            sum_bdr += 5ULL * (ly + 1);
            sum_col += 2ULL * (lx + 1);
            sum_off += (uint64_t)(lx + 1);
            ++nb;

            ++pj;
            if (pj >= nseq) { ++pi; pj = pi + 1; }
        }

        /* Grow single-slab device buffers if needed */
        if (sum_fm > cap_fm) { cudaFree(d_fm); cudaMalloc(&d_fm, sum_fm * sizeof(float)); cap_fm = sum_fm; }
        if (sum_bdr > cap_bdr) { cudaFree(d_border); cudaMalloc(&d_border, sum_bdr * sizeof(float)); cap_bdr = sum_bdr; }
        if (sum_col > cap_col) { cudaFree(d_col0); cudaMalloc(&d_col0, sum_col * sizeof(float)); cap_col = sum_col; }
        if (sum_off > cap_off) { cudaFree(d_off_batch); cudaMalloc(&d_off_batch, sum_off * sizeof(uint32_t)); cap_off = sum_off; }

        cudaMemcpyAsync(d_descs, h_descs, nb * sizeof(PairBatchDesc), cudaMemcpyHostToDevice, ctx->stream);

        /* Launch 4 warps (128 threads) per block */
        uint32_t warps_per_blk = 4;
        uint32_t grid = (nb + warps_per_blk - 1) / warps_per_blk;
        k_pair_post_and_count<<<grid, warps_per_blk * 32, 0, ctx->stream>>>(
            d_hmm, d_seqs, d_descs, nb, d_fm, d_border, d_col0, d_off_batch, d_pair_nnz, d_pair_ea);

        cudaMemcpyAsync(h_pair_nnz, d_pair_nnz, nb * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream);
        cudaMemcpyAsync(h_pair_ea, d_pair_ea, nb * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream);
        cudaMemcpyAsync(h_offsets + cur_row_off, d_off_batch, sum_off * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream);
        cudaStreamSynchronize(ctx->stream);

        uint64_t batch_ent = 0;
        for (uint32_t k = 0; k < nb; ++k) {
            h_batch_ent_off[k] = batch_ent;
            ent_off_out[cur_pidx + k] = cur_ent_off + batch_ent;
            batch_ent += h_pair_nnz[k];
            uint32_t xi = h_descs[k].xi, yi = h_descs[k].yi;
            ea_mat[(uint64_t)xi * nseq + yi] = h_pair_ea[k];
            ea_mat[(uint64_t)yi * nseq + xi] = h_pair_ea[k];
        }

        if (batch_ent > cap_ent) {
            cudaFree(d_ent_batch);
            cudaMalloc(&d_ent_batch, batch_ent * sizeof(mf_entry_t));
            cap_ent = batch_ent;
        }
        uint64_t vram_now = sizeof(mf_hmm_t) + seqs_bytes +
                            (cap_fm + cap_bdr + cap_col) * sizeof(float) +
                            cap_off * sizeof(uint32_t) + cap_ent * sizeof(mf_entry_t);
        track_vram(ctx, vram_now);

        if (batch_ent > 0) {
            if (cur_ent_off + batch_ent > ent_cap) {
                while (cur_ent_off + batch_ent > ent_cap) ent_cap *= 2;
                h_entries = (mf_entry_t *)realloc(h_entries, ent_cap * sizeof(mf_entry_t));
            }
            cudaMemcpyAsync(d_batch_ent_off, h_batch_ent_off, nb * sizeof(uint64_t), cudaMemcpyHostToDevice, ctx->stream);
            k_pair_compact<<<grid, warps_per_blk * 32, 0, ctx->stream>>>(
                d_descs, nb, d_fm, d_off_batch, d_batch_ent_off, d_ent_batch);
            cudaMemcpyAsync(h_entries + cur_ent_off, d_ent_batch, batch_ent * sizeof(mf_entry_t), cudaMemcpyDeviceToHost, ctx->stream);
            cudaStreamSynchronize(ctx->stream);
        }

        cur_row_off += sum_off;
        cur_ent_off += batch_ent;
        cur_pidx += nb;
    }

    cudaFree(d_hmm); cudaFree(d_seqs); cudaFree(d_fm); cudaFree(d_border);
    cudaFree(d_col0); cudaFree(d_off_batch); cudaFree(d_pair_nnz); cudaFree(d_pair_ea);
    cudaFree(d_batch_ent_off); cudaFree(d_descs); cudaFree(d_ent_batch);
    free(h_descs); free(h_pair_nnz); free(h_pair_ea); free(h_batch_ent_off);

    *offsets_out = h_offsets;
    *entries_out = h_entries;
    *total_off_out = cur_row_off;
    *total_ent_out = cur_ent_off;
    return 0;
}

int mf_cuda_consistency(
    void *vctx,
    uint32_t nseq,
    const uint32_t *seq_len,
    uint32_t iters,
    const uint64_t *row_off,
    const uint64_t *ent_off,
    const uint32_t *offsets,
    uint64_t total_off,
    mf_entry_t *entries,
    uint64_t total_ent)
{
    mf_cuda_ctx_t *ctx = (mf_cuda_ctx_t *)vctx;
    if (!ctx || nseq < 3 || iters == 0) return 0;
    cudaSetDevice(ctx->dev_id);

    const uint64_t npairs = ((uint64_t)nseq * (nseq - 1)) / 2;

    uint32_t *h_px = (uint32_t *)malloc(npairs * sizeof(uint32_t));
    uint32_t *h_py = (uint32_t *)malloc(npairs * sizeof(uint32_t));
    uint64_t *h_trow_off = (uint64_t *)malloc(npairs * sizeof(uint64_t));
    uint64_t total_toff = 0;
    uint64_t total_tasks = 0;
    {
        uint64_t p = 0;
        for (uint32_t i = 0; i < nseq; ++i) {
            for (uint32_t j = i + 1; j < nseq; ++j) {
                h_px[p] = i;
                h_py[p] = j;
                h_trow_off[p] = total_toff;
                total_toff += (uint64_t)seq_len[j] + 1;
                total_tasks += seq_len[i];
                ++p;
            }
        }
    }
    RowTask *h_tasks = (RowTask *)malloc(total_tasks * sizeof(RowTask));
    {
        uint64_t t = 0, p = 0;
        for (uint32_t i = 0; i < nseq; ++i) {
            for (uint32_t j = i + 1; j < nseq; ++j) {
                uint32_t lx = seq_len[i];
                for (uint32_t x = 0; x < lx; ++x) {
                    h_tasks[t].x_seq = i;
                    h_tasks[t].y_seq = j;
                    h_tasks[t].row_x = x;
                    h_tasks[t].pad = 0;
                    h_tasks[t].pxy = p;
                    ++t;
                }
                ++p;
            }
        }
    }

    uint32_t *d_seq_len = NULL, *d_px = NULL, *d_py = NULL;
    uint64_t *d_row_off = NULL, *d_ent_off = NULL, *d_trow_off = NULL;
    uint32_t *d_offsets = NULL, *d_toffsets = NULL, *d_csr_to_csc = NULL, *d_scratch_cnt = NULL;
    mf_entry_t *d_entries = NULL, *d_tentries = NULL;
    float *d_new_probs = NULL;
    RowTask *d_tasks = NULL;

    cudaMalloc(&d_seq_len, nseq * sizeof(uint32_t));
    cudaMalloc(&d_px, npairs * sizeof(uint32_t));
    cudaMalloc(&d_py, npairs * sizeof(uint32_t));
    cudaMalloc(&d_row_off, npairs * sizeof(uint64_t));
    cudaMalloc(&d_ent_off, npairs * sizeof(uint64_t));
    cudaMalloc(&d_trow_off, npairs * sizeof(uint64_t));
    cudaMalloc(&d_offsets, total_off * sizeof(uint32_t));
    cudaMalloc(&d_toffsets, total_toff * sizeof(uint32_t));
    cudaMalloc(&d_scratch_cnt, total_toff * sizeof(uint32_t));
    cudaMalloc(&d_entries, total_ent * sizeof(mf_entry_t));
    cudaMalloc(&d_tentries, total_ent * sizeof(mf_entry_t));
    cudaMalloc(&d_csr_to_csc, total_ent * sizeof(uint32_t));
    cudaMalloc(&d_new_probs, total_ent * sizeof(float));
    cudaMalloc(&d_tasks, total_tasks * sizeof(RowTask));

    uint64_t vram_cons = nseq * 4ULL + npairs * (8ULL + 24ULL) +
                         (total_off + 2 * total_toff) * 4ULL +
                         total_ent * (2 * sizeof(mf_entry_t) + 8ULL) +
                         total_tasks * sizeof(RowTask);
    track_vram(ctx, vram_cons);

    cudaMemcpyAsync(d_seq_len, seq_len, nseq * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(d_px, h_px, npairs * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(d_py, h_py, npairs * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(d_row_off, row_off, npairs * sizeof(uint64_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(d_ent_off, ent_off, npairs * sizeof(uint64_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(d_trow_off, h_trow_off, npairs * sizeof(uint64_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(d_offsets, offsets, total_off * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(d_entries, entries, total_ent * sizeof(mf_entry_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(d_tasks, h_tasks, total_tasks * sizeof(RowTask), cudaMemcpyHostToDevice, ctx->stream);

    /* Build CSC + csr_to_csc once on GPU */
    {
        uint32_t blk = 128;
        uint32_t grd = (uint32_t)((npairs + blk - 1) / blk);
        k_build_csc<<<grd, blk, 0, ctx->stream>>>(
            nseq, npairs, d_seq_len, d_px, d_py, d_row_off, d_ent_off, d_offsets, d_entries,
            d_trow_off, d_toffsets, d_tentries, d_csr_to_csc, d_scratch_cnt);
    }

    const float inv_n = 1.0f / (float)nseq;
    for (uint32_t it = 0; it < iters; ++it) {
        {
            uint32_t blk = 128;
            uint32_t grd = (uint32_t)((total_tasks + blk - 1) / blk);
            k_cons_rows<<<grd, blk, 0, ctx->stream>>>(
                nseq, inv_n, d_tasks, total_tasks, d_row_off, d_ent_off, d_offsets, d_entries,
                d_trow_off, d_toffsets, d_tentries, d_new_probs);
        }
        {
            uint32_t warps_per_blk = 4;
            uint32_t grd = (uint32_t)((npairs + warps_per_blk - 1) / warps_per_blk);
            k_apply_probs<<<grd, warps_per_blk * 32, 0, ctx->stream>>>(
                npairs, d_ent_off, total_ent, d_new_probs, d_csr_to_csc, d_entries, d_tentries);
        }
    }

    cudaMemcpyAsync(entries, d_entries, total_ent * sizeof(mf_entry_t), cudaMemcpyDeviceToHost, ctx->stream);
    cudaError_t err = cudaStreamSynchronize(ctx->stream);

    /* Keep d_seq_len, d_row_off, d_ent_off, d_offsets, d_entries resident for GPU BuildPost */
    free_cached_sparse(ctx);
    ctx->sp_nseq = nseq;
    ctx->sp_npairs = npairs;
    ctx->sp_total_off = total_off;
    ctx->sp_total_ent = total_ent;
    ctx->d_sp_seq_len = d_seq_len;
    ctx->d_sp_row_off = d_row_off;
    ctx->d_sp_ent_off = d_ent_off;
    ctx->d_sp_offsets = d_offsets;
    ctx->d_sp_entries = d_entries;

    cudaFree(d_px); cudaFree(d_py);
    cudaFree(d_trow_off);
    cudaFree(d_toffsets); cudaFree(d_scratch_cnt);
    cudaFree(d_tentries); cudaFree(d_csr_to_csc);
    cudaFree(d_new_probs); cudaFree(d_tasks);
    free(h_px); free(h_py); free(h_trow_off); free(h_tasks);

    return (err == cudaSuccess) ? 0 : -4;
}

int mf_cuda_build_post(
    void *vctx,
    uint32_t n1, const uint32_t *smi1, const uint32_t *p2c1, uint64_t p2c1_len, const uint64_t *p2c1_off,
    uint32_t n2, const uint32_t *smi2, const uint32_t *p2c2, uint64_t p2c2_len, const uint64_t *p2c2_off,
    uint32_t C1, uint32_t C2, float *post_out)
{
    mf_cuda_ctx_t *ctx = (mf_cuda_ctx_t *)vctx;
    if (!ctx || !ctx->d_sp_entries) return -1;
    cudaSetDevice(ctx->dev_id);

    uint64_t ncells = (uint64_t)C1 * C2;
    if (n1 > ctx->cap_n1) {
        cudaFree(ctx->d_smi1); cudaFree(ctx->d_p2c1_off);
        cudaMalloc(&ctx->d_smi1, n1 * sizeof(uint32_t));
        cudaMalloc(&ctx->d_p2c1_off, n1 * sizeof(uint64_t));
        ctx->cap_n1 = n1;
    }
    if (n2 > ctx->cap_n2) {
        cudaFree(ctx->d_smi2); cudaFree(ctx->d_p2c2_off);
        cudaMalloc(&ctx->d_smi2, n2 * sizeof(uint32_t));
        cudaMalloc(&ctx->d_p2c2_off, n2 * sizeof(uint64_t));
        ctx->cap_n2 = n2;
    }
    if (p2c1_len > ctx->cap_p2c1) {
        cudaFree(ctx->d_p2c1);
        cudaMalloc(&ctx->d_p2c1, p2c1_len * sizeof(uint32_t));
        ctx->cap_p2c1 = p2c1_len;
    }
    if (p2c2_len > ctx->cap_p2c2) {
        cudaFree(ctx->d_p2c2);
        cudaMalloc(&ctx->d_p2c2, p2c2_len * sizeof(uint32_t));
        ctx->cap_p2c2 = p2c2_len;
    }
    if (ncells > ctx->cap_post) {
        cudaFree(ctx->d_post_f64); cudaFree(ctx->d_post_f32);
        cudaMalloc(&ctx->d_post_f64, ncells * sizeof(double));
        cudaMalloc(&ctx->d_post_f32, ncells * sizeof(float));
        ctx->cap_post = ncells;
    }

    cudaMemsetAsync(ctx->d_post_f64, 0, ncells * sizeof(double), ctx->stream);
    cudaMemcpyAsync(ctx->d_smi1, smi1, n1 * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_smi2, smi2, n2 * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_p2c1, p2c1, p2c1_len * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_p2c2, p2c2, p2c2_len * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_p2c1_off, p2c1_off, n1 * sizeof(uint64_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_p2c2_off, p2c2_off, n2 * sizeof(uint64_t), cudaMemcpyHostToDevice, ctx->stream);

    uint64_t total_pairs = (uint64_t)n1 * n2;
    uint32_t warps_per_blk = 4;
    uint32_t grd = (uint32_t)((total_pairs + warps_per_blk - 1) / warps_per_blk);
    k_build_post_f64<<<grd, warps_per_blk * 32, 0, ctx->stream>>>(
        ctx->sp_nseq, ctx->d_sp_seq_len, ctx->d_sp_row_off, ctx->d_sp_ent_off,
        ctx->d_sp_offsets, ctx->d_sp_entries,
        n1, ctx->d_smi1, ctx->d_p2c1, ctx->d_p2c1_off,
        n2, ctx->d_smi2, ctx->d_p2c2, ctx->d_p2c2_off,
        C2, ctx->d_post_f64);

    uint32_t grd2 = (uint32_t)((ncells + 255) / 256);
    k_f64_to_f32<<<grd2, 256, 0, ctx->stream>>>(ctx->d_post_f64, ctx->d_post_f32, ncells);
    cudaMemcpyAsync(post_out, ctx->d_post_f32, ncells * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream);
    cudaError_t err = cudaStreamSynchronize(ctx->stream);
    return (err == cudaSuccess) ? 0 : -5;
}

} /* extern "C" */
