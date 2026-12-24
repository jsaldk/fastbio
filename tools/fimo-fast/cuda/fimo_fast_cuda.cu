#include "../include/fimo_fast_cuda.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#define FIMO_EXPORT __attribute__((visibility("default")))

#define BLOCK_THREADS 128
#define TILE_POS      512
#define SMEM_MAX_W    128
#define SMEM_SEQ_CAP  (TILE_POS + SMEM_MAX_W)
#define SMEM_PSSM_CAP 2048

struct FimoCudaCtx {
    int device;
    uint32_t alen;
    uint32_t stride;
    uint32_t n_motifs;
    int has_rev;

    FimoCudaMotifMeta *d_metas;
    int16_t *d_pssm_fwd;
    int16_t *d_pssm_rev;
    size_t pssm_fwd_cap;
    size_t pssm_rev_cap;
    size_t motif_cap;

    uint8_t *d_seq;
    size_t seq_cap;

    FimoCudaTile *d_tiles;
    size_t tile_cap;

    int32_t *d_best_fwd;
    int32_t *d_best_rev;
    size_t best_fwd_cap;
    size_t best_rev_cap;

    FimoCudaHit *d_hits;
    size_t hit_cap;
    uint32_t *d_hit_count;
};

static inline bool ensure_buf(void **ptr, size_t *cap, size_t need) {
    if (need == 0) need = 1;
    if (*cap >= need && *ptr != nullptr) return true;
    if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    size_t alloc = need + (need >> 3);
    if (cudaMalloc(ptr, alloc) != cudaSuccess) {
        if (cudaMalloc(ptr, need) != cudaSuccess) return false;
        *cap = need;
        return true;
    }
    *cap = alloc;
    return true;
}

__device__ __forceinline__ void emit_hit_ballot(
    bool cond,
    uint32_t seq_idx,
    uint32_t pos,
    uint16_t motif_idx,
    uint8_t strand,
    int32_t score,
    FimoCudaHit *d_hits,
    uint32_t max_hits,
    uint32_t *d_hit_count
) {
    unsigned mask = __ballot_sync(0xffffffffu, cond);
    if (mask == 0u) return;
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    uint32_t base = 0;
    if (lane == leader) {
        base = atomicAdd(d_hit_count, (uint32_t)__popc(mask));
    }
    base = __shfl_sync(0xffffffffu, base, leader);
    if (cond) {
        uint32_t off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
        uint32_t idx = base + off;
        if (idx < max_hits) {
            FimoCudaHit h;
            h.seq_idx = seq_idx;
            h.pos = pos;
            h.motif_idx = motif_idx;
            h.strand = strand;
            h._pad = 0;
            h.score = score;
            d_hits[idx] = h;
        }
    }
}

__device__ __forceinline__ int32_t block_reduce_max(int32_t val, int32_t *warp_buf) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        int32_t other = __shfl_down_sync(0xffffffffu, val, offset);
        if (other > val) val = other;
    }
    if (lane == 0) warp_buf[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = (lane < (BLOCK_THREADS / 32)) ? warp_buf[lane] : INT32_MIN;
        for (int offset = (BLOCK_THREADS / 64); offset > 0; offset >>= 1) {
            int32_t other = __shfl_down_sync(0xffffffffu, val, offset);
            if (other > val) val = other;
        }
    }
    return val;
}

__global__ void fimo_scan_tiles_kernel(
    const uint8_t           *__restrict__ d_seq,
    const FimoCudaTile      *__restrict__ d_tiles,
    uint32_t                 n_tiles,
    const FimoCudaMotifMeta *__restrict__ d_metas,
    const int16_t           *__restrict__ d_pssm_fwd,
    const int16_t           *__restrict__ d_pssm_rev,
    uint32_t                 n_motifs,
    uint32_t                 alen,
    uint32_t                 stride,
    int                      scan_rc,
    int                      allow_ambig,
    int                      track_best,
    int                      sep_strands,
    int32_t                 *__restrict__ d_best_fwd,
    int32_t                 *__restrict__ d_best_rev,
    FimoCudaHit             *__restrict__ d_hits,
    uint32_t                 max_hits,
    uint32_t                *__restrict__ d_hit_count
) {
    uint32_t tidx = blockIdx.x;
    if (tidx >= n_tiles) return;

    FimoCudaTile tile = d_tiles[tidx];
    uint32_t seq_idx    = tile.seq_idx;
    uint32_t seq_off    = tile.seq_off;
    uint32_t seq_len    = tile.seq_len;
    uint32_t tile_start = tile.tile_start;
    uint32_t tile_len   = tile.tile_len;

    __shared__ uint8_t s_seq[SMEM_SEQ_CAP];
    __shared__ int16_t s_pf[SMEM_PSSM_CAP];
    __shared__ int16_t s_pr[SMEM_PSSM_CAP];
    __shared__ int32_t s_warp[BLOCK_THREADS / 32];

    /* Load sequence tile + lookahead up to SMEM_MAX_W bytes into shared memory */
    uint32_t avail = (tile_start < seq_len) ? (seq_len - tile_start) : 0u;
    uint32_t load_len = tile_len + SMEM_MAX_W;
    if (load_len > avail) load_len = avail;
    if (load_len > SMEM_SEQ_CAP) load_len = SMEM_SEQ_CAP;

    for (uint32_t i = threadIdx.x; i < load_len; i += BLOCK_THREADS) {
        s_seq[i] = d_seq[seq_off + tile_start + i];
    }
    __syncthreads();

    for (uint32_t m = 0; m < n_motifs; m++) {
        FimoCudaMotifMeta meta = d_metas[m];
        uint32_t w = meta.width;
        if (w == 0 || seq_len < w) continue;
        uint32_t seq_max_pos = seq_len - w + 1u;
        if (tile_start >= seq_max_pos) continue;
        uint32_t local_end = seq_max_pos - tile_start;
        if (local_end > tile_len) local_end = tile_len;

        uint32_t pssm_elems = w * stride;
        bool use_smem_pssm = (pssm_elems <= SMEM_PSSM_CAP);
        bool use_smem_seq  = (local_end + w - 1u <= load_len);

        const int16_t *g_pf = d_pssm_fwd + meta.pssm_off;
        const int16_t *g_pr = scan_rc ? (d_pssm_rev + meta.pssm_off) : nullptr;

        if (use_smem_pssm) {
            for (uint32_t i = threadIdx.x; i < pssm_elems; i += BLOCK_THREADS) {
                s_pf[i] = g_pf[i];
                if (scan_rc) s_pr[i] = g_pr[i];
            }
            __syncthreads();
        }

        const int16_t *pf = use_smem_pssm ? s_pf : g_pf;
        const int16_t *pr = scan_rc ? (use_smem_pssm ? s_pr : g_pr) : nullptr;
        int32_t min_score = meta.min_score;

        int32_t t_best_f = INT32_MIN;
        int32_t t_best_r = INT32_MIN;

        uint32_t n_iters = (local_end + BLOCK_THREADS - 1u) / BLOCK_THREADS;
        for (uint32_t it = 0; it < n_iters; it++) {
            uint32_t t = it * BLOCK_THREADS + threadIdx.x;
            bool in_bounds = (t < local_end);
            bool hit_f = false;
            bool hit_r = false;
            int32_t sf = 0;
            int32_t sr = 0;

            if (in_bounds) {
                bool bad = false;
                if (use_smem_seq) {
                    const uint8_t *p = s_seq + t;
                    if (scan_rc) {
                        for (uint32_t j = 0; j < w; j++) {
                            uint8_t c = p[j];
                            if (c >= alen) {
                                if (!allow_ambig) { bad = true; break; }
                                c = (uint8_t)alen;
                            }
                            sf += (int32_t)pf[j * stride + c];
                            sr += (int32_t)pr[j * stride + c];
                        }
                    } else {
                        for (uint32_t j = 0; j < w; j++) {
                            uint8_t c = p[j];
                            if (c >= alen) {
                                if (!allow_ambig) { bad = true; break; }
                                c = (uint8_t)alen;
                            }
                            sf += (int32_t)pf[j * stride + c];
                        }
                    }
                } else {
                    const uint8_t *p = d_seq + seq_off + tile_start + t;
                    if (scan_rc) {
                        for (uint32_t j = 0; j < w; j++) {
                            uint8_t c = p[j];
                            if (c >= alen) {
                                if (!allow_ambig) { bad = true; break; }
                                c = (uint8_t)alen;
                            }
                            sf += (int32_t)pf[j * stride + c];
                            sr += (int32_t)pr[j * stride + c];
                        }
                    } else {
                        for (uint32_t j = 0; j < w; j++) {
                            uint8_t c = p[j];
                            if (c >= alen) {
                                if (!allow_ambig) { bad = true; break; }
                                c = (uint8_t)alen;
                            }
                            sf += (int32_t)pf[j * stride + c];
                        }
                    }
                }

                if (!bad) {
                    if (track_best) {
                        if (sf > t_best_f) t_best_f = sf;
                        if (scan_rc) {
                            if (sep_strands) {
                                if (sr > t_best_r) t_best_r = sr;
                            } else {
                                if (sr > t_best_f) t_best_f = sr;
                            }
                        }
                    }
                    if (sf >= min_score) hit_f = true;
                    if (scan_rc && sr >= min_score) hit_r = true;
                }
            }

            uint32_t abs_pos = tile_start + t;
            emit_hit_ballot(hit_f, seq_idx, abs_pos, (uint16_t)m, 0, sf, d_hits, max_hits, d_hit_count);
            if (scan_rc) {
                emit_hit_ballot(hit_r, seq_idx, abs_pos, (uint16_t)m, 1, sr, d_hits, max_hits, d_hit_count);
            }
        }

        if (track_best) {
            int32_t bf = block_reduce_max(t_best_f, s_warp);
            if (threadIdx.x == 0 && bf != INT32_MIN) {
                atomicMax(&d_best_fwd[(size_t)seq_idx * n_motifs + m], bf);
            }
            if (scan_rc && sep_strands) {
                __syncthreads();
                int32_t br = block_reduce_max(t_best_r, s_warp);
                if (threadIdx.x == 0 && br != INT32_MIN) {
                    atomicMax(&d_best_rev[(size_t)seq_idx * n_motifs + m], br);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void fill_i32_kernel(int32_t *buf, size_t n, int32_t val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = val;
}

extern "C" {

FIMO_EXPORT int fimo_cuda_abi_version(void) {
    return 1;
}

FIMO_EXPORT int fimo_cuda_toolkit_major(void) {
#ifdef __CUDACC_VER_MAJOR__
    return __CUDACC_VER_MAJOR__;
#else
    return 0;
#endif
}

FIMO_EXPORT int fimo_cuda_device_count(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

FIMO_EXPORT int fimo_cuda_device_info(
    int dev, char *name_buf, int name_cap,
    int *cc_major, int *cc_minor, uint64_t *vram_bytes
) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return -1;
    if (name_buf != nullptr && name_cap > 0) {
        strncpy(name_buf, prop.name, (size_t)(name_cap - 1));
        name_buf[name_cap - 1] = '\0';
    }
    if (cc_major != nullptr) *cc_major = prop.major;
    if (cc_minor != nullptr) *cc_minor = prop.minor;
    if (vram_bytes != nullptr) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

FIMO_EXPORT void *fimo_cuda_create(int dev) {
    if (cudaSetDevice(dev) != cudaSuccess) return nullptr;
    FimoCudaCtx *c = (FimoCudaCtx *)calloc(1, sizeof(FimoCudaCtx));
    if (c == nullptr) return nullptr;
    c->device = dev;
    if (cudaMalloc(&c->d_hit_count, sizeof(uint32_t)) != cudaSuccess) {
        free(c);
        return nullptr;
    }
    return c;
}

FIMO_EXPORT void fimo_cuda_destroy(void *ctx) {
    if (ctx == nullptr) return;
    FimoCudaCtx *c = (FimoCudaCtx *)ctx;
    cudaSetDevice(c->device);
    if (c->d_metas) cudaFree(c->d_metas);
    if (c->d_pssm_fwd) cudaFree(c->d_pssm_fwd);
    if (c->d_pssm_rev) cudaFree(c->d_pssm_rev);
    if (c->d_seq) cudaFree(c->d_seq);
    if (c->d_tiles) cudaFree(c->d_tiles);
    if (c->d_best_fwd) cudaFree(c->d_best_fwd);
    if (c->d_best_rev) cudaFree(c->d_best_rev);
    if (c->d_hits) cudaFree(c->d_hits);
    if (c->d_hit_count) cudaFree(c->d_hit_count);
    free(c);
}

FIMO_EXPORT int fimo_cuda_upload_motifs(
    void                    *ctx,
    uint32_t                 alen,
    uint32_t                 n_motifs,
    const FimoCudaMotifMeta *metas,
    const int16_t           *pssm_fwd,
    const int16_t           *pssm_rev,
    uint32_t                 pssm_total_elems
) {
    if (ctx == nullptr || metas == nullptr || pssm_fwd == nullptr) return -1;
    FimoCudaCtx *c = (FimoCudaCtx *)ctx;
    if (cudaSetDevice(c->device) != cudaSuccess) return -2;

    c->alen = alen;
    c->stride = alen + 1u;
    c->n_motifs = n_motifs;
    c->has_rev = (pssm_rev != nullptr) ? 1 : 0;

    size_t meta_bytes = (size_t)n_motifs * sizeof(FimoCudaMotifMeta);
    if (!ensure_buf((void **)&c->d_metas, &c->motif_cap, meta_bytes)) return -3;

    size_t pssm_bytes = (size_t)pssm_total_elems * sizeof(int16_t);
    if (!ensure_buf((void **)&c->d_pssm_fwd, &c->pssm_fwd_cap, pssm_bytes)) return -4;
    if (pssm_rev != nullptr) {
        if (!ensure_buf((void **)&c->d_pssm_rev, &c->pssm_rev_cap, pssm_bytes)) return -5;
    }

    if (cudaMemcpy(c->d_metas, metas, meta_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -6;
    if (cudaMemcpy(c->d_pssm_fwd, pssm_fwd, pssm_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -7;
    if (pssm_rev != nullptr) {
        if (cudaMemcpy(c->d_pssm_rev, pssm_rev, pssm_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -8;
    }
    return 0;
}

FIMO_EXPORT int fimo_cuda_scan_batch(
    void               *ctx,
    const uint8_t      *seq_concat,
    uint32_t            seq_concat_len,
    uint32_t            n_batch_seqs,
    const FimoCudaTile *tiles,
    uint32_t            n_tiles,
    int                 scan_rc,
    int                 allow_ambig,
    int                 track_best,
    int                 sep_strands,
    int32_t            *out_best_fwd,
    int32_t            *out_best_rev,
    FimoCudaHit        *out_hits,
    uint32_t            max_hits,
    uint32_t           *out_total_hits
) {
    if (ctx == nullptr || out_total_hits == nullptr) return -1;
    *out_total_hits = 0;
    if (n_tiles == 0 || n_batch_seqs == 0) return 0;

    FimoCudaCtx *c = (FimoCudaCtx *)ctx;
    if (cudaSetDevice(c->device) != cudaSuccess) return -2;
    if (scan_rc && !c->has_rev) return -3;

    if (!ensure_buf((void **)&c->d_seq, &c->seq_cap, (size_t)seq_concat_len)) return -4;
    if (!ensure_buf((void **)&c->d_tiles, &c->tile_cap, (size_t)n_tiles * sizeof(FimoCudaTile))) return -5;
    if (max_hits > 0) {
        if (!ensure_buf((void **)&c->d_hits, &c->hit_cap, (size_t)max_hits * sizeof(FimoCudaHit))) return -6;
    }

    size_t best_elems = (size_t)n_batch_seqs * (size_t)c->n_motifs;
    if (track_best) {
        size_t best_bytes = best_elems * sizeof(int32_t);
        if (!ensure_buf((void **)&c->d_best_fwd, &c->best_fwd_cap, best_bytes)) return -7;
        if (scan_rc && sep_strands) {
            if (!ensure_buf((void **)&c->d_best_rev, &c->best_rev_cap, best_bytes)) return -8;
        }
        uint32_t fb = (uint32_t)((best_elems + 255) / 256);
        fill_i32_kernel<<<fb, 256>>>(c->d_best_fwd, best_elems, INT32_MIN);
        if (scan_rc && sep_strands) {
            fill_i32_kernel<<<fb, 256>>>(c->d_best_rev, best_elems, INT32_MIN);
        }
    }

    if (cudaMemcpy(c->d_seq, seq_concat, (size_t)seq_concat_len, cudaMemcpyHostToDevice) != cudaSuccess) return -9;
    if (cudaMemcpy(c->d_tiles, tiles, (size_t)n_tiles * sizeof(FimoCudaTile), cudaMemcpyHostToDevice) != cudaSuccess) return -10;
    if (cudaMemset(c->d_hit_count, 0, sizeof(uint32_t)) != cudaSuccess) return -11;

    fimo_scan_tiles_kernel<<<n_tiles, BLOCK_THREADS>>>(
        c->d_seq, c->d_tiles, n_tiles,
        c->d_metas, c->d_pssm_fwd, c->d_pssm_rev,
        c->n_motifs, c->alen, c->stride,
        scan_rc, allow_ambig, track_best, sep_strands,
        c->d_best_fwd, c->d_best_rev,
        c->d_hits, max_hits, c->d_hit_count
    );

    if (cudaGetLastError() != cudaSuccess) return -12;
    if (cudaDeviceSynchronize() != cudaSuccess) return -13;

    uint32_t total = 0;
    if (cudaMemcpy(&total, c->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -14;
    *out_total_hits = total;

    uint32_t copy_n = (total < max_hits) ? total : max_hits;
    if (copy_n > 0 && out_hits != nullptr) {
        if (cudaMemcpy(out_hits, c->d_hits, (size_t)copy_n * sizeof(FimoCudaHit), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return -15;
        }
    }

    if (track_best) {
        if (out_best_fwd != nullptr) {
            if (cudaMemcpy(out_best_fwd, c->d_best_fwd, best_elems * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return -16;
            }
        }
        if (scan_rc && sep_strands && out_best_rev != nullptr) {
            if (cudaMemcpy(out_best_rev, c->d_best_rev, best_elems * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return -17;
            }
        }
    }
    return 0;
}

} /* extern "C" */
