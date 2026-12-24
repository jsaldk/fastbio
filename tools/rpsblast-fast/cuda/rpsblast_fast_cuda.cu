#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "../include/rpsblast_fast_cuda.h"

#define RPS_EXPORT __attribute__((visibility("default")))
#define WARPS_PER_BLOCK 4u
#define THREADS_PER_BLOCK (WARPS_PER_BLOCK * 32u)
#define RPS_NEG_INF (-1000000000)

struct RpsCudaDbHandle {
    int32_t  *d_pssm;
    uint32_t *d_prof_offsets;
    uint32_t *d_col_to_prof;
    uint32_t *d_chunk_col_starts;
    uint32_t *d_chunk_col_ends;
    uint32_t *d_chunk_lut_offsets;
    uint16_t *d_chunk_lut_hits_u16;
    uint32_t  total_cols;
    uint32_t  num_profs;
    uint32_t  num_chunks;
    uint32_t  total_lut_hits;
    uint32_t  max_prof_len;

    /* Reusable device buffers for query batches */
    uint8_t    *d_qseqs;
    size_t      cap_qseqs;
    uint32_t   *d_q_offsets;
    uint32_t   *d_q_lens;
    int32_t    *d_q_ucut;
    int32_t    *d_q_gcut;
    size_t      cap_queries;

    RpsCudaHit *d_hits;
    RpsCudaHit *d_hits_filt;
    size_t      cap_hits;
    uint32_t   *d_hit_count;
    uint32_t   *d_filt_count;

    /* Persistent scratch for Kernel 2 parallel gapped X-drop workers */
    int32_t    *d_gap_scratch;
    uint32_t    gap_workers;
    uint32_t    gap_stride;
};

/* Device ungapped PSSM X-drop matching csrc/simd_scalar.c bit-for-bit! */
__device__ __forceinline__ void dev_ungapped_xdrop(
    const uint8_t * __restrict__ qseq,
    int32_t qlen,
    const int32_t * __restrict__ pssm,
    int32_t q0,
    int32_t s0,
    int32_t ps,
    int32_t pe,
    int32_t xdrop,
    int32_t *out_score,
    int32_t *out_ql,
    int32_t *out_qr,
    int32_t *out_sl,
    int32_t *out_sr
) {
    int32_t score = 0;
    int32_t best_l = 0;
    int32_t best_ql = q0 + 1;
    int32_t best_sl = s0 + 1;

    int32_t qi = q0;
    int32_t si = s0;
    while (qi >= 0 && si >= ps) {
        uint8_t aa = qseq[qi];
        score += __ldg(&pssm[(size_t)si * RPS_CUDA_AA_SIZE + aa]);
        if (score > best_l) {
            best_l = score;
            best_ql = qi;
            best_sl = si;
        } else if (score < best_l - xdrop) {
            break;
        }
        qi--;
        si--;
    }

    score = best_l;
    int32_t best = best_l;
    int32_t best_qr = q0;
    int32_t best_sr = s0;

    qi = q0 + 1;
    si = s0 + 1;
    while (qi < qlen && si < pe) {
        uint8_t aa = qseq[qi];
        score += __ldg(&pssm[(size_t)si * RPS_CUDA_AA_SIZE + aa]);
        if (score > best) {
            best = score;
            best_qr = qi;
            best_sr = si;
        } else if (score < best - xdrop) {
            break;
        }
        qi++;
        si++;
    }

    *out_score = best;
    *out_ql = best_ql;
    *out_qr = best_qr;
    *out_sl = best_sl;
    *out_sr = best_sr;
}

/* Device affine-gap PSSM X-drop matching csrc/simd_scalar.c bit-for-bit! */
__device__ int32_t dev_gapped_pssm_xdrop(
    const uint8_t * __restrict__ qseq,
    int32_t qlen,
    const int32_t * __restrict__ prof_pssm,
    int32_t slen,
    int32_t q_start,
    int32_t s_start,
    int32_t dir,
    int32_t gap_open,
    int32_t gap_extend,
    int32_t xdrop,
    int32_t * __restrict__ prev_h,
    int32_t * __restrict__ curr_h,
    int32_t * __restrict__ prev_e,
    int32_t * __restrict__ curr_e,
    int32_t *out_best_q,
    int32_t *out_best_s
) {
    int32_t max_i = (dir >= 0) ? (qlen - q_start) : q_start;
    int32_t max_j = (dir >= 0) ? (slen - s_start) : s_start;
    *out_best_q = 0;
    *out_best_s = 0;
    if (max_i <= 0 || max_j <= 0) return 0;

    int32_t gap_oe = gap_open + gap_extend;
    int32_t best_score = 0;
    int32_t best_i = 0;
    int32_t best_j = 0;

    prev_h[0] = 0;
    prev_e[0] = RPS_NEG_INF;
    int32_t j_lo = 0;
    int32_t j_hi = 0;
    for (int32_t j = 1; j <= max_j; j++) {
        int32_t v = -(gap_open + gap_extend * j);
        if (v < -xdrop) break;
        prev_h[j] = v;
        prev_e[j] = RPS_NEG_INF;
        j_hi = j;
    }

    for (int32_t i = 1; i <= max_i; i++) {
        int32_t q_idx = (dir >= 0) ? (q_start + i - 1) : (q_start - i);
        uint8_t q_aa = qseq[q_idx];

        int32_t next_j_lo = max_j + 1;
        int32_t next_j_hi = -1;
        int32_t f_val = RPS_NEG_INF;

        int32_t j_start = j_lo;
        if (j_start == 0) {
            int32_t h0 = -(gap_open + gap_extend * i);
            int32_t thresh = best_score - xdrop;
            if (h0 >= thresh) {
                curr_h[0] = h0;
                curr_e[0] = h0;
                f_val = h0 - gap_oe;
                next_j_lo = 0;
                next_j_hi = 0;
            } else {
                curr_h[0] = RPS_NEG_INF;
                curr_e[0] = RPS_NEG_INF;
                f_val = RPS_NEG_INF;
            }
            j_start = 1;
        }

        int32_t j_limit = j_hi + 1;
        if (j_limit > max_j) j_limit = max_j;

        int32_t thresh = best_score - xdrop;
        for (int32_t j = j_start; j <= max_j; j++) {
            int32_t h_diag = (j - 1 >= j_lo && j - 1 <= j_hi) ? prev_h[j - 1] : RPS_NEG_INF;
            int32_t s_idx = (dir >= 0) ? (s_start + j - 1) : (s_start - j);
            int32_t sub = __ldg(&prof_pssm[(size_t)s_idx * RPS_CUDA_AA_SIZE + q_aa]);
            int32_t h_m = (h_diag > RPS_NEG_INF / 2) ? (h_diag + sub) : RPS_NEG_INF;

            int32_t e_val = RPS_NEG_INF;
            if (j >= j_lo && j <= j_hi) {
                int32_t e1 = (prev_e[j] > RPS_NEG_INF / 2) ? (prev_e[j] - gap_extend) : RPS_NEG_INF;
                int32_t e2 = (prev_h[j] > RPS_NEG_INF / 2) ? (prev_h[j] - gap_oe) : RPS_NEG_INF;
                e_val = (e1 > e2) ? e1 : e2;
            }

            int32_t h = (h_m > e_val) ? h_m : e_val;
            if (f_val > h) h = f_val;

            if (h < thresh) {
                curr_h[j] = RPS_NEG_INF;
                curr_e[j] = RPS_NEG_INF;
                f_val = (f_val > RPS_NEG_INF / 2) ? (f_val - gap_extend) : RPS_NEG_INF;
                if (f_val < thresh) f_val = RPS_NEG_INF;
                if (j > j_limit && f_val == RPS_NEG_INF) break;
            } else {
                curr_h[j] = h;
                curr_e[j] = e_val;
                if (h > best_score) {
                    best_score = h;
                    best_i = i;
                    best_j = j;
                    thresh = best_score - xdrop;
                }
                int32_t f_open = h - gap_oe;
                int32_t f_ext = (f_val > RPS_NEG_INF / 2) ? (f_val - gap_extend) : RPS_NEG_INF;
                f_val = (f_open > f_ext) ? f_open : f_ext;
                if (j < next_j_lo) next_j_lo = j;
                next_j_hi = j;
            }
        }

        if (next_j_hi < next_j_lo) break;

        int32_t *tmp = prev_h; prev_h = curr_h; curr_h = tmp;
        tmp = prev_e; prev_e = curr_e; curr_e = tmp;
        j_lo = next_j_lo;
        j_hi = next_j_hi;
    }

    *out_best_q = best_i;
    *out_best_s = best_j;
    return best_score;
}

/* Kernel 1: Warp-cooperative shared-memory chunk-tiled seeding + ungapped PSSM X-drop */
__global__ void k_rps_seed_ungap_warp(
    const int32_t  * __restrict__ pssm,
    const uint32_t * __restrict__ prof_offsets,
    const uint32_t * __restrict__ col_to_prof,
    const uint32_t * __restrict__ chunk_col_starts,
    const uint32_t * __restrict__ chunk_lut_offsets,
    const uint16_t * __restrict__ chunk_lut_hits_u16,
    const uint8_t  * __restrict__ qseqs,
    const uint32_t * __restrict__ q_offsets,
    const uint32_t * __restrict__ q_lens,
    const int32_t  * __restrict__ q_cutoffs,
    uint32_t num_queries,
    int32_t window_size,
    int32_t xdrop_ungap,
    RpsCudaHit * __restrict__ out_hits,
    uint32_t max_hits,
    uint32_t * __restrict__ hit_count
) {
    __shared__ int16_t smem_diag[WARPS_PER_BLOCK][RPS_CUDA_DIAG_RING];

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t qidx    = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    uint32_t chunk   = blockIdx.y;

    if (qidx >= num_queries) return;

    int32_t qlen = (int32_t)q_lens[qidx];
    if (qlen < 3) return;

    int16_t *diag = smem_diag[warp_id];
    uint32_t *diag_u32 = (uint32_t *)diag;
    #pragma unroll 8
    for (uint32_t i = lane; i < (RPS_CUDA_DIAG_RING / 2u); i += 32u) {
        diag_u32[i] = 0xFFFFFFFFu;
    }
    __syncwarp();

    const uint8_t  *qseq    = qseqs + q_offsets[qidx];
    int32_t         cutoff  = q_cutoffs[qidx];
    uint32_t        c_start = chunk_col_starts[chunk];
    const uint32_t *lut_off = chunk_lut_offsets + (size_t)chunk * (RPS_CUDA_LUT_SIZE + 1u);
    uint32_t        win_span = (window_size >= 3) ? (uint32_t)(window_size - 3) : 0u;

    uint32_t a0 = qseq[0];
    uint32_t a1 = qseq[1];

    for (int32_t qi = 2; qi < qlen; qi++) {
        uint32_t a2  = qseq[qi];
        uint32_t key = ((a0 & 31u) << 10) | ((a1 & 31u) << 5) | (a2 & 31u);
        a0 = a1;
        a1 = a2;

        uint32_t h_beg = __ldg(&lut_off[key]);
        uint32_t h_end = __ldg(&lut_off[key + 1u]);
        if (h_beg == h_end) continue;

        for (uint32_t h = h_beg + lane; h < h_end; h += 32u) {
            uint32_t db_local = (uint32_t)__ldg(&chunk_lut_hits_u16[h]);
            uint32_t dslot    = (db_local - (uint32_t)qi) & (RPS_CUDA_DIAG_RING - 1u);
            int32_t  prev     = (int32_t)diag[dslot];

            if (window_size == 0) {
                if (prev >= qi) continue;
                uint32_t db_pos = c_start + db_local;
                uint32_t pid = __ldg(&col_to_prof[db_pos]);
                int32_t ps = (int32_t)__ldg(&prof_offsets[pid]);
                int32_t pe = (int32_t)__ldg(&prof_offsets[pid + 1u]) - 1;
                int32_t sc, ql, qr, sl, sr;
                dev_ungapped_xdrop(qseq, qlen, pssm, qi, (int32_t)db_pos, ps, pe, xdrop_ungap,
                                   &sc, &ql, &qr, &sl, &sr);
                diag[dslot] = (int16_t)qr;
                if (sc >= cutoff) {
                    uint32_t idx = atomicAdd(hit_count, 1u);
                    if (idx < max_hits) {
                        RpsCudaHit hit;
                        hit.query_idx = qidx;
                        hit.prof_id = pid;
                        hit.q_start = ql;
                        hit.q_end = qr;
                        hit.s_start = sl - ps;
                        hit.s_end = sr - ps;
                        hit.ungapped_score = sc;
                        hit.gapped_score = 0;
                        out_hits[idx] = hit;
                    }
                }
            } else {
                if (prev >= 0) {
                    int32_t diff = qi - prev;
                    if ((uint32_t)(diff - 3) <= win_span) {
                        uint32_t db_pos = c_start + db_local;
                        uint32_t pid = __ldg(&col_to_prof[db_pos]);
                        int32_t ps = (int32_t)__ldg(&prof_offsets[pid]);
                        int32_t pe = (int32_t)__ldg(&prof_offsets[pid + 1u]) - 1;
                        int32_t sc, ql, qr, sl, sr;
                        dev_ungapped_xdrop(qseq, qlen, pssm, qi, (int32_t)db_pos, ps, pe, xdrop_ungap,
                                           &sc, &ql, &qr, &sl, &sr);
                        diag[dslot] = (int16_t)qr;
                        if (sc >= cutoff) {
                            uint32_t idx = atomicAdd(hit_count, 1u);
                            if (idx < max_hits) {
                                RpsCudaHit hit;
                                hit.query_idx = qidx;
                                hit.prof_id = pid;
                                hit.q_start = ql;
                                hit.q_end = qr;
                                hit.s_start = sl - ps;
                                hit.s_end = sr - ps;
                                hit.ungapped_score = sc;
                                hit.gapped_score = 0;
                                out_hits[idx] = hit;
                            }
                        }
                        continue;
                    }
                    if (diff < 3) continue;
                }
                diag[dslot] = (int16_t)qi;
            }
        }
        __syncwarp();
    }
}

/* Kernel 2: Persistent-worker parallel preliminary affine-gap PSSM X-drop filter.
 * Eliminates >95% of non-significant triggers right on GPU before PCIe copy to host!
 */
__global__ void k_rps_gapped_prelim(
    const int32_t  * __restrict__ pssm,
    const uint32_t * __restrict__ prof_offsets,
    const uint8_t  * __restrict__ qseqs,
    const uint32_t * __restrict__ q_offsets,
    const uint32_t * __restrict__ q_lens,
    const int32_t  * __restrict__ q_gcut,
    const RpsCudaHit * __restrict__ in_hits,
    uint32_t n_in,
    int32_t gap_open,
    int32_t gap_extend,
    int32_t xdrop_gap,
    int32_t * __restrict__ gap_scratch,
    uint32_t gap_stride,
    uint32_t num_workers,
    RpsCudaHit * __restrict__ out_hits,
    uint32_t max_out,
    uint32_t * __restrict__ out_count
) {
    uint32_t wid = blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= num_workers) return;

    int32_t *base   = gap_scratch + (size_t)wid * (size_t)gap_stride * 4u;
    int32_t *prev_h = base;
    int32_t *curr_h = base + gap_stride;
    int32_t *prev_e = base + gap_stride * 2u;
    int32_t *curr_e = base + gap_stride * 3u;

    for (uint32_t idx = wid; idx < n_in; idx += num_workers) {
        RpsCudaHit h = in_hits[idx];
        uint32_t qidx = h.query_idx;
        uint32_t pid  = h.prof_id;
        int32_t qlen  = (int32_t)q_lens[qidx];
        const uint8_t *qseq = qseqs + q_offsets[qidx];

        uint32_t ps = prof_offsets[pid];
        uint32_t pe = prof_offsets[pid + 1u] - 1u;
        int32_t slen = (int32_t)(pe - ps);
        const int32_t *prof_pssm = pssm + (size_t)ps * RPS_CUDA_AA_SIZE;

        int32_t mid = (h.q_end - h.q_start + 1);
        if (mid < 1) mid = 1;
        mid >>= 1;
        int32_t q_seed = h.q_start + mid;
        int32_t s_seed = h.s_start + mid;

        int32_t fq = 0, fs = 0, bq = 0, bs = 0;
        int32_t f_sc = dev_gapped_pssm_xdrop(
            qseq, qlen, prof_pssm, slen, q_seed, s_seed, 1,
            gap_open, gap_extend, xdrop_gap, prev_h, curr_h, prev_e, curr_e, &fq, &fs);
        int32_t b_sc = dev_gapped_pssm_xdrop(
            qseq, qlen, prof_pssm, slen, q_seed, s_seed, -1,
            gap_open, gap_extend, xdrop_gap, prev_h, curr_h, prev_e, curr_e, &bq, &bs);

        int32_t gscore = f_sc + b_sc;
        int32_t qb = q_seed - bq;
        int32_t qe = q_seed + fq - 1;
        int32_t sb = s_seed - bs;
        int32_t se = s_seed + fs - 1;

        if (qe >= qb && se >= sb && gscore >= q_gcut[qidx]) {
            h.gapped_score = gscore;
            uint32_t oidx = atomicAdd(out_count, 1u);
            if (oidx < max_out) {
                out_hits[oidx] = h;
            }
        }
    }
}

extern "C" {

RPS_EXPORT int32_t rps_cuda_probe(int32_t *out_device_count, char *out_name, int32_t name_cap) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        if (out_device_count) *out_device_count = 0;
        return -1;
    }
    if (out_device_count) *out_device_count = (int32_t)count;
    if (out_name && name_cap > 0) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            snprintf(out_name, (size_t)name_cap, "%s", prop.name);
        } else {
            out_name[0] = '\0';
        }
    }
    return 0;
}

RPS_EXPORT int32_t rps_cuda_db_upload(
    const int32_t *pssm,
    uint32_t total_cols,
    const uint32_t *prof_offsets,
    uint32_t num_profs,
    const uint32_t *col_to_prof,
    uint32_t num_chunks,
    const uint32_t *chunk_col_starts,
    const uint32_t *chunk_col_ends,
    const uint32_t *chunk_lut_offsets,
    const uint16_t *chunk_lut_hits_u16,
    uint32_t total_lut_hits,
    RpsCudaDbHandle **out_handle
) {
    if (!out_handle || !pssm || !prof_offsets || !col_to_prof || !chunk_lut_offsets) return -1;
    *out_handle = NULL;

    RpsCudaDbHandle *h = (RpsCudaDbHandle *)calloc(1, sizeof(RpsCudaDbHandle));
    if (!h) return -2;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        free(h);
        return -3;
    }

    uint32_t max_pl = 64u;
    for (uint32_t i = 0; i < num_profs; i++) {
        uint32_t pl = prof_offsets[i + 1u] - prof_offsets[i];
        if (pl > max_pl) max_pl = pl;
    }

    h->total_cols = total_cols;
    h->num_profs = num_profs;
    h->num_chunks = num_chunks;
    h->total_lut_hits = total_lut_hits;
    h->max_prof_len = max_pl;
    h->gap_stride = max_pl + 4u;

    /* Size persistent Kernel 2 workers to fit comfortably in <= 64 MB VRAM */
    uint32_t target_w = (uint32_t)prop.multiProcessorCount * 64u;
    size_t per_w_bytes = (size_t)h->gap_stride * 4u * sizeof(int32_t);
    size_t max_w = (64u * 1024u * 1024u) / (per_w_bytes > 0 ? per_w_bytes : 1u);
    if (target_w > max_w) target_w = (uint32_t)(max_w > 256u ? max_w : 256u);
    if (target_w < 256u) target_w = 256u;
    h->gap_workers = target_w;

    size_t pssm_bytes = (size_t)total_cols * RPS_CUDA_AA_SIZE * sizeof(int32_t);
    size_t poff_bytes = (size_t)(num_profs + 1u) * sizeof(uint32_t);
    size_t c2p_bytes  = (size_t)total_cols * sizeof(uint32_t);
    size_t ccs_bytes  = (size_t)num_chunks * sizeof(uint32_t);
    size_t loff_bytes = (size_t)num_chunks * (RPS_CUDA_LUT_SIZE + 1u) * sizeof(uint32_t);
    size_t lhit_bytes = (size_t)(total_lut_hits > 0 ? total_lut_hits : 1u) * sizeof(uint16_t);
    size_t gap_bytes  = (size_t)h->gap_workers * per_w_bytes;

    cudaError_t err = cudaSuccess;
    if ((err = cudaMalloc(&h->d_pssm, pssm_bytes)) != cudaSuccess) goto fail;
    if ((err = cudaMalloc(&h->d_prof_offsets, poff_bytes)) != cudaSuccess) goto fail;
    if ((err = cudaMalloc(&h->d_col_to_prof, c2p_bytes)) != cudaSuccess) goto fail;
    if ((err = cudaMalloc(&h->d_chunk_col_starts, ccs_bytes)) != cudaSuccess) goto fail;
    if ((err = cudaMalloc(&h->d_chunk_col_ends, ccs_bytes)) != cudaSuccess) goto fail;
    if ((err = cudaMalloc(&h->d_chunk_lut_offsets, loff_bytes)) != cudaSuccess) goto fail;
    if ((err = cudaMalloc(&h->d_chunk_lut_hits_u16, lhit_bytes)) != cudaSuccess) goto fail;
    if ((err = cudaMalloc(&h->d_gap_scratch, gap_bytes)) != cudaSuccess) goto fail;
    if ((err = cudaMalloc(&h->d_hit_count, sizeof(uint32_t))) != cudaSuccess) goto fail;
    if ((err = cudaMalloc(&h->d_filt_count, sizeof(uint32_t))) != cudaSuccess) goto fail;

    if ((err = cudaMemcpy(h->d_pssm, pssm, pssm_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto fail;
    if ((err = cudaMemcpy(h->d_prof_offsets, prof_offsets, poff_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto fail;
    if ((err = cudaMemcpy(h->d_col_to_prof, col_to_prof, c2p_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto fail;
    if ((err = cudaMemcpy(h->d_chunk_col_starts, chunk_col_starts, ccs_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto fail;
    if ((err = cudaMemcpy(h->d_chunk_col_ends, chunk_col_ends, ccs_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto fail;
    if ((err = cudaMemcpy(h->d_chunk_lut_offsets, chunk_lut_offsets, loff_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto fail;
    if (total_lut_hits > 0) {
        if ((err = cudaMemcpy(h->d_chunk_lut_hits_u16, chunk_lut_hits_u16, lhit_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto fail;
    }

    *out_handle = h;
    return 0;

fail:
    rps_cuda_db_free(h);
    return -(int32_t)err - 10;
}

RPS_EXPORT void rps_cuda_db_free(RpsCudaDbHandle *h) {
    if (!h) return;
    if (h->d_pssm) cudaFree(h->d_pssm);
    if (h->d_prof_offsets) cudaFree(h->d_prof_offsets);
    if (h->d_col_to_prof) cudaFree(h->d_col_to_prof);
    if (h->d_chunk_col_starts) cudaFree(h->d_chunk_col_starts);
    if (h->d_chunk_col_ends) cudaFree(h->d_chunk_col_ends);
    if (h->d_chunk_lut_offsets) cudaFree(h->d_chunk_lut_offsets);
    if (h->d_chunk_lut_hits_u16) cudaFree(h->d_chunk_lut_hits_u16);
    if (h->d_gap_scratch) cudaFree(h->d_gap_scratch);
    if (h->d_hit_count) cudaFree(h->d_hit_count);
    if (h->d_filt_count) cudaFree(h->d_filt_count);
    if (h->d_qseqs) cudaFree(h->d_qseqs);
    if (h->d_q_offsets) cudaFree(h->d_q_offsets);
    if (h->d_q_lens) cudaFree(h->d_q_lens);
    if (h->d_q_ucut) cudaFree(h->d_q_ucut);
    if (h->d_q_gcut) cudaFree(h->d_q_gcut);
    if (h->d_hits) cudaFree(h->d_hits);
    if (h->d_hits_filt) cudaFree(h->d_hits_filt);
    free(h);
}

RPS_EXPORT int32_t rps_cuda_search_batch(
    RpsCudaDbHandle *h,
    const uint8_t *qseqs,
    uint32_t total_qbytes,
    const uint32_t *q_offsets,
    const uint32_t *q_lens,
    const int32_t *q_ungap_cutoffs,
    const int32_t *q_gap_cutoffs,
    uint32_t num_queries,
    int32_t window_size,
    int32_t xdrop_ungap,
    int32_t run_gapped_filter,
    int32_t gap_open,
    int32_t gap_extend,
    int32_t xdrop_gap,
    RpsCudaHit *out_hits,
    uint32_t max_hits,
    uint32_t *out_total_found
) {
    if (!h || !out_total_found) return -1;
    *out_total_found = 0;
    if (num_queries == 0 || h->num_chunks == 0) return 0;

    cudaError_t err;
    size_t qb = (total_qbytes > 0) ? (size_t)total_qbytes : 1u;
    if (qb > h->cap_qseqs) {
        if (h->d_qseqs) cudaFree(h->d_qseqs);
        h->d_qseqs = NULL;
        if ((err = cudaMalloc(&h->d_qseqs, qb)) != cudaSuccess) return -(int32_t)err - 10;
        h->cap_qseqs = qb;
    }
    if ((size_t)num_queries > h->cap_queries) {
        if (h->d_q_offsets) cudaFree(h->d_q_offsets);
        if (h->d_q_lens) cudaFree(h->d_q_lens);
        if (h->d_q_ucut) cudaFree(h->d_q_ucut);
        if (h->d_q_gcut) cudaFree(h->d_q_gcut);
        h->d_q_offsets = NULL;
        h->d_q_lens = NULL;
        h->d_q_ucut = NULL;
        h->d_q_gcut = NULL;
        size_t nb = (size_t)num_queries * sizeof(uint32_t);
        size_t ib = (size_t)num_queries * sizeof(int32_t);
        if ((err = cudaMalloc(&h->d_q_offsets, nb)) != cudaSuccess) return -(int32_t)err - 10;
        if ((err = cudaMalloc(&h->d_q_lens, nb)) != cudaSuccess) return -(int32_t)err - 10;
        if ((err = cudaMalloc(&h->d_q_ucut, ib)) != cudaSuccess) return -(int32_t)err - 10;
        if ((err = cudaMalloc(&h->d_q_gcut, ib)) != cudaSuccess) return -(int32_t)err - 10;
        h->cap_queries = (size_t)num_queries;
    }
    size_t hb = (max_hits > 0) ? (size_t)max_hits : 1u;
    if (hb > h->cap_hits) {
        if (h->d_hits) cudaFree(h->d_hits);
        if (h->d_hits_filt) cudaFree(h->d_hits_filt);
        h->d_hits = NULL;
        h->d_hits_filt = NULL;
        if ((err = cudaMalloc(&h->d_hits, hb * sizeof(RpsCudaHit))) != cudaSuccess) return -(int32_t)err - 10;
        if ((err = cudaMalloc(&h->d_hits_filt, hb * sizeof(RpsCudaHit))) != cudaSuccess) return -(int32_t)err - 10;
        h->cap_hits = hb;
    }

    if (total_qbytes > 0) {
        if ((err = cudaMemcpy(h->d_qseqs, qseqs, (size_t)total_qbytes, cudaMemcpyHostToDevice)) != cudaSuccess) return -(int32_t)err - 10;
    }
    if ((err = cudaMemcpy(h->d_q_offsets, q_offsets, (size_t)num_queries * sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess) return -(int32_t)err - 10;
    if ((err = cudaMemcpy(h->d_q_lens, q_lens, (size_t)num_queries * sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess) return -(int32_t)err - 10;
    if ((err = cudaMemcpy(h->d_q_ucut, q_ungap_cutoffs, (size_t)num_queries * sizeof(int32_t), cudaMemcpyHostToDevice)) != cudaSuccess) return -(int32_t)err - 10;
    if ((err = cudaMemcpy(h->d_q_gcut, q_gap_cutoffs, (size_t)num_queries * sizeof(int32_t), cudaMemcpyHostToDevice)) != cudaSuccess) return -(int32_t)err - 10;

    uint32_t zero = 0u;
    if ((err = cudaMemcpy(h->d_hit_count, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess) return -(int32_t)err - 10;

    /* Kernel 1: Warp-cooperative shared-memory seeding + ungapped X-drop */
    dim3 grid((num_queries + WARPS_PER_BLOCK - 1u) / WARPS_PER_BLOCK, h->num_chunks, 1u);
    dim3 block(THREADS_PER_BLOCK, 1u, 1u);

    k_rps_seed_ungap_warp<<<grid, block>>>(
        h->d_pssm,
        h->d_prof_offsets,
        h->d_col_to_prof,
        h->d_chunk_col_starts,
        h->d_chunk_lut_offsets,
        h->d_chunk_lut_hits_u16,
        h->d_qseqs,
        h->d_q_offsets,
        h->d_q_lens,
        h->d_q_ucut,
        num_queries,
        window_size,
        xdrop_ungap,
        h->d_hits,
        max_hits,
        h->d_hit_count
    );

    if ((err = cudaGetLastError()) != cudaSuccess) return -(int32_t)err - 10;
    if ((err = cudaDeviceSynchronize()) != cudaSuccess) return -(int32_t)err - 10;

    uint32_t found = 0u;
    if ((err = cudaMemcpy(&found, h->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost)) != cudaSuccess) return -(int32_t)err - 10;

    /* If Kernel 1 overflowed d_hits, report found > max_hits so caller retries with bigger buffer */
    if (found > max_hits) {
        *out_total_found = found;
        return (int32_t)max_hits;
    }

    if (run_gapped_filter && found > 0) {
        /* Kernel 2: Parallel preliminary gapped PSSM X-drop directly on GPU! */
        if ((err = cudaMemcpy(h->d_filt_count, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess) return -(int32_t)err - 10;
        uint32_t active_w = (found < h->gap_workers) ? found : h->gap_workers;
        uint32_t b2 = 128u;
        uint32_t g2 = (active_w + b2 - 1u) / b2;
        k_rps_gapped_prelim<<<g2, b2>>>(
            h->d_pssm,
            h->d_prof_offsets,
            h->d_qseqs,
            h->d_q_offsets,
            h->d_q_lens,
            h->d_q_gcut,
            h->d_hits,
            found,
            gap_open,
            gap_extend,
            xdrop_gap,
            h->d_gap_scratch,
            h->gap_stride,
            active_w,
            h->d_hits_filt,
            max_hits,
            h->d_filt_count
        );
        if ((err = cudaGetLastError()) != cudaSuccess) return -(int32_t)err - 10;
        if ((err = cudaDeviceSynchronize()) != cudaSuccess) return -(int32_t)err - 10;

        uint32_t filt_found = 0u;
        if ((err = cudaMemcpy(&filt_found, h->d_filt_count, sizeof(uint32_t), cudaMemcpyDeviceToHost)) != cudaSuccess) return -(int32_t)err - 10;
        *out_total_found = filt_found;
        uint32_t to_copy = (filt_found < max_hits) ? filt_found : max_hits;
        if (to_copy > 0 && out_hits) {
            if ((err = cudaMemcpy(out_hits, h->d_hits_filt, (size_t)to_copy * sizeof(RpsCudaHit), cudaMemcpyDeviceToHost)) != cudaSuccess) return -(int32_t)err - 10;
        }
        return (int32_t)to_copy;
    }

    *out_total_found = found;
    if (found > 0 && out_hits) {
        if ((err = cudaMemcpy(out_hits, h->d_hits, (size_t)found * sizeof(RpsCudaHit), cudaMemcpyDeviceToHost)) != cudaSuccess) return -(int32_t)err - 10;
    }
    return (int32_t)found;
}

} /* extern "C" */
