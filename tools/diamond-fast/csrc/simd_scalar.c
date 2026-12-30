#include "simd_kernels.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define DF_NEG_INF (-1000000000)

static inline uint64_t df_pack_score_diag(int32_t score, int32_t diag) {
    uint32_t d_inv = 0xFFFFFFFFu - (uint32_t)(diag + 0x40000000);
    return ((uint64_t)(uint32_t)score << 32) | (uint64_t)d_inv;
}

static inline int32_t df_unpack_score(uint64_t pk) {
    return (int32_t)(uint32_t)(pk >> 32);
}

static inline int32_t df_unpack_diag(uint64_t pk) {
    uint32_t d_inv = (uint32_t)(pk & 0xFFFFFFFFu);
    return (int32_t)(0xFFFFFFFFu - d_inv) - 0x40000000;
}

uint64_t df_mask_tantan_periods_scalar(const uint8_t* red, size_t len, uint32_t max_p) {
    if (len < 36 || max_p < 4) return 0ULL;
    if (max_p > 48) max_p = 48;
    uint64_t mask = 0ULL;
    for (uint32_t p = 4; p <= max_p; p++) {
        int32_t cur = 0;
        for (size_t i = p; i < len; i++) {
            uint8_t a = red[i];
            if (a < 13u && a == red[i - p]) {
                cur += 3;
                if (cur >= 58) {
                    mask |= (1ULL << p);
                    break;
                }
            } else if (cur > 0) {
                cur -= 2;
                if (cur < 0) cur = 0;
            }
        }
    }
    return mask;
}

void df_scan_targets_scalar(
    const DfSeedCtx* ctx,
    const uint8_t*   t_seqs,
    const uint64_t*  t_offsets,
    const uint32_t*  t_lengths,
    uint32_t         t_lo,
    uint32_t         t_hi,
    DfEmitHitFn      emit,
    void*            emit_ctx) {
    uint8_t stack_red[4096];
    uint8_t* heap_red = NULL;
    size_t heap_cap = 0;

    uint32_t nq = ctx->num_queries;
    uint32_t* seen_epoch = (uint32_t*)calloc((size_t)nq + 1, sizeof(uint32_t));
    uint64_t* best_pk = (uint64_t*)malloc(((size_t)nq + 1) * sizeof(uint64_t));
    int32_t*  d_lo_arr = (int32_t*)malloc(((size_t)nq + 1) * sizeof(int32_t));
    int32_t*  d_hi_arr = (int32_t*)malloc(((size_t)nq + 1) * sizeof(int32_t));
    uint32_t* touched = (uint32_t*)malloc(((size_t)nq + 1) * sizeof(uint32_t));
    uint32_t epoch = 0;
    int32_t strong_cut = ctx->ungapped_cutoff + 14;

    for (uint32_t tid = t_lo; tid < t_hi; tid++) {
        uint32_t tlen = t_lengths[tid];
        if (tlen < 8) continue;
        const uint8_t* tseq = t_seqs + t_offsets[tid];

        uint8_t* tred = stack_red;
        if (tlen > sizeof(stack_red)) {
            if (tlen > heap_cap) {
                heap_cap = (size_t)tlen + 1024;
                heap_red = (uint8_t*)realloc(heap_red, heap_cap);
            }
            tred = heap_red;
        }
        for (uint32_t i = 0; i < tlen; i++) {
            uint8_t b = tseq[i];
            tred[i] = (b & 0x80u) ? 13u : DF_AA_TO_RED13[b & 0x1Fu];
        }

        epoch++;
        if (epoch == 0) {
            memset(seen_epoch, 0, ((size_t)nq + 1) * sizeof(uint32_t));
            epoch = 1;
        }
        uint32_t n_touched = 0;

        for (uint32_t s = 0; s < ctx->num_shapes; s++) {
            const DfShapeDesc* sh = &ctx->shapes[s];
            uint32_t span = sh->span;
            if (tlen < span) continue;
            uint32_t weight = sh->weight;
            uint32_t lim = tlen - span + 1;
            const uint64_t* bloom = ctx->bloom_words + sh->bloom_off;
            const uint32_t* bstarts = ctx->bucket_starts + sh->bucket_off;
            const uint64_t* ekeys = ctx->entry_keys + sh->entry_off;
            const uint64_t* evals = ctx->entry_vals + sh->entry_off;
            uint32_t bmask_w = sh->bloom_mask;
            uint32_t bucket_mask = sh->bucket_mask;

            for (uint32_t pos = 0; pos < lim; pos++) {
                uint64_t key = 0;
                int valid = 1;
                for (uint32_t w = 0; w < weight; w++) {
                    uint8_t c = tred[pos + sh->offsets[w]];
                    if (c >= 13u) {
                        valid = 0;
                        break;
                    }
                    key = (key << 4) | (uint64_t)c;
                }
                if (!valid) continue;

                uint64_t h = df_mix64(key);
                uint32_t widx = (uint32_t)((h >> 39) & bmask_w);
                uint64_t bm = (1ULL << (h & 63u))
                            | (1ULL << ((h >> 6) & 63u))
                            | (1ULL << ((h >> 12) & 63u));
                if ((bloom[widx] & bm) != bm) continue;

                uint32_t bkt = (uint32_t)((h >> 18) & bucket_mask);
                uint32_t lo = bstarts[bkt];
                uint32_t hi = bstarts[bkt + 1];
                uint8_t prev_tred = (pos > 0) ? tred[pos - 1] : 13u;

                for (uint32_t e = lo; e < hi; e++) {
                    if (ekeys[e] != key) continue;
                    uint64_t val = evals[e];
                    uint32_t qid = (uint32_t)(val >> 32);
                    uint32_t qpos = (uint32_t)(val & 0xFFFFFFFFu);
                    uint64_t qoff = ctx->q_offsets[qid];
                    if (qpos > 0 && prev_tred < 13u && ctx->q_red[qoff + qpos - 1] == prev_tred) {
                        continue;
                    }
                    int32_t sc = df_ungapped_xdrop(
                        ctx->q_seqs + qoff,
                        (int32_t)ctx->q_lengths[qid],
                        (int32_t)qpos,
                        tseq,
                        (int32_t)tlen,
                        (int32_t)pos,
                        ctx->mat32,
                        ctx->xdrop_ungap);
                    if (sc >= ctx->ungapped_cutoff) {
                        int32_t diag = (int32_t)qpos - (int32_t)pos;
                        uint64_t pk = df_pack_score_diag(sc, diag);
                        if (seen_epoch[qid] != epoch) {
                            seen_epoch[qid] = epoch;
                            best_pk[qid] = pk;
                            if (sc >= strong_cut) {
                                d_lo_arr[qid] = diag;
                                d_hi_arr[qid] = diag;
                            } else {
                                d_lo_arr[qid] = INT32_MAX;
                                d_hi_arr[qid] = INT32_MIN;
                            }
                            touched[n_touched++] = qid;
                        } else {
                            if (pk > best_pk[qid]) best_pk[qid] = pk;
                            if (sc >= strong_cut) {
                                if (diag < d_lo_arr[qid]) d_lo_arr[qid] = diag;
                                if (diag > d_hi_arr[qid]) d_hi_arr[qid] = diag;
                            }
                        }
                    }
                }
            }
        }

        for (uint32_t k = 0; k < n_touched; k++) {
            uint32_t qid = touched[k];
            DfUngappedHit hit;
            hit.qid = qid;
            hit.tid = tid;
            hit.diag = df_unpack_diag(best_pk[qid]);
            hit.d_lo = d_lo_arr[qid];
            hit.d_hi = d_hi_arr[qid];
            hit.score = df_unpack_score(best_pk[qid]);
            emit(emit_ctx, hit);
        }
    }

    free(heap_red);
    free(seen_epoch);
    free(best_pk);
    free(d_lo_arr);
    free(d_hi_arr);
    free(touched);
}

void df_banded_sw_batch_scalar(
    const DfSwTask*  tasks,
    size_t           num_tasks,
    const uint8_t*   q_seqs,
    const int8_t*    q_bias,
    const uint64_t*  q_offsets,
    const uint32_t*  q_lengths,
    const uint8_t*   t_seqs,
    const uint64_t*  t_offsets,
    const uint32_t*  t_lengths,
    const int8_t*    mat32,
    int32_t          gap_open,
    int32_t          gap_extend,
    DfSwScoreResult* out) {
    int32_t g_open_ext = gap_open + gap_extend;
    int32_t h_buf0[528], h_buf1[528], f_buf0[528], f_buf1[528];

    for (size_t idx = 0; idx < num_tasks; idx++) {
        DfSwTask tk = tasks[idx];
        uint64_t qoff = q_offsets[tk.qid];
        const uint8_t* q = q_seqs + qoff;
        const int8_t* qb = q_bias + qoff;
        const uint8_t* t = t_seqs + t_offsets[tk.tid];
        int32_t qlen = (int32_t)q_lengths[tk.qid];
        int32_t tlen = (int32_t)t_lengths[tk.tid];
        int32_t center = tk.center_diag;
        int32_t bh = tk.band_half;
        if (bh > 256) bh = 256;
        int32_t bw = 2 * bh + 1;

        int32_t* h_prev = h_buf0;
        int32_t* h_curr = h_buf1;
        int32_t* f_prev = f_buf0;
        int32_t* f_curr = f_buf1;
        for (int32_t b = 0; b < bw; b++) {
            h_prev[b] = 0;
            f_prev[b] = DF_NEG_INF;
        }

        int32_t best_score = 0, best_i = -1, best_j = -1;
        int32_t i_start = center - bh;
        if (i_start < 0) i_start = 0;
        int32_t i_end = (tlen - 1) + center + bh;
        if (i_end >= qlen) i_end = qlen - 1;

        for (int32_t i = i_start; i <= i_end; i++) {
            int32_t j_min = i - center - bh;
            int32_t j_lo = j_min > 0 ? j_min : 0;
            int32_t j_hi = i - center + bh;
            if (j_hi >= tlen) j_hi = tlen - 1;
            const int8_t* row_mat = mat32 + ((uint32_t)(q[i] & 0x1Fu) << 5);
            int32_t bias_i = (int32_t)qb[i];

            int32_t b_lo = j_lo - j_min;
            int32_t b_hi = j_hi - j_min;
            for (int32_t b = 0; b < b_lo; b++) {
                h_curr[b] = 0;
                f_curr[b] = DF_NEG_INF;
            }
            for (int32_t b = b_hi + 1; b < bw; b++) {
                h_curr[b] = 0;
                f_curr[b] = DF_NEG_INF;
            }

            int32_t e_val = DF_NEG_INF;
            for (int32_t j = j_lo; j <= j_hi; j++) {
                int32_t b = j - j_min;
                int32_t diag_h = (i > 0 && j > 0) ? h_prev[b] : 0;
                int32_t m = diag_h + ((int32_t)row_mat[t[j] & 0x1Fu] - bias_i);

                int32_t f_val = DF_NEG_INF;
                if (i > 0 && b + 1 < bw) {
                    int32_t f_open = h_prev[b + 1] - g_open_ext;
                    int32_t f_ext = f_prev[b + 1] - gap_extend;
                    f_val = f_ext >= f_open ? f_ext : f_open;
                }
                f_curr[b] = f_val;

                int32_t h_no_e = m > 0 ? m : 0;
                if (f_val > h_no_e) h_no_e = f_val;

                if (j > j_lo) {
                    int32_t e_open = h_curr[b - 1] - g_open_ext;
                    int32_t e_ext = e_val - gap_extend;
                    e_val = e_ext >= e_open ? e_ext : e_open;
                } else {
                    e_val = DF_NEG_INF;
                }

                int32_t h = h_no_e > e_val ? h_no_e : e_val;
                h_curr[b] = h;
                if (h > best_score) {
                    best_score = h;
                    best_i = i;
                    best_j = j;
                }
            }

            int32_t* tmp = h_prev; h_prev = h_curr; h_curr = tmp;
            tmp = f_prev; f_prev = f_curr; f_curr = tmp;
        }

        out[idx].score = best_score;
        out[idx].q_end = best_i;
        out[idx].t_end = best_j;
        out[idx].pad = 0;
    }
}
