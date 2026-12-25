#include "simd_kernels.h"
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define DF_NEG_INF (-1000000000)

static inline uint64_t df_pack_sd_avx512(int32_t score, int32_t diag) {
    uint32_t d_inv = 0xFFFFFFFFu - (uint32_t)(diag + 0x40000000);
    return ((uint64_t)(uint32_t)score << 32) | (uint64_t)d_inv;
}

static inline int32_t df_unpack_s_avx512(uint64_t pk) {
    return (int32_t)(uint32_t)(pk >> 32);
}

static inline int32_t df_unpack_d_avx512(uint64_t pk) {
    uint32_t d_inv = (uint32_t)(pk & 0xFFFFFFFFu);
    return (int32_t)(0xFFFFFFFFu - d_inv) - 0x40000000;
}

#if defined(__x86_64__)

static inline void aa_to_red13_avx512(const uint8_t* src, uint8_t* dst, uint32_t len) {
    const __m512i lut_lo = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 2, 4, 3, 10, 4, 3, 11, 9, 5, 6, 2, 6, 7, 12, 1));
    const __m512i lut_hi = _mm512_broadcast_i32x4(_mm_setr_epi8(
        1, 8, 7, 5, 3, 3, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13));
    const __m512i v_1f = _mm512_set1_epi8(0x1F);
    const __m512i v_0f = _mm512_set1_epi8(0x0F);
    const __m512i v_15 = _mm512_set1_epi8(15);
    const __m512i v_13 = _mm512_set1_epi8(13);
    const __m512i v_zero = _mm512_setzero_si512();

    uint32_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i raw = _mm512_loadu_si512((const void*)(src + i));
        __mmask64 m_masked = _mm512_cmplt_epi8_mask(raw, v_zero);
        __m512i code = _mm512_and_si512(raw, v_1f);
        __m512i idx = _mm512_and_si512(code, v_0f);
        __mmask64 m_hi = _mm512_cmpgt_epi8_mask(code, v_15);
        __m512i r_lo = _mm512_shuffle_epi8(lut_lo, idx);
        __m512i r_hi = _mm512_shuffle_epi8(lut_hi, idx);
        __m512i res = _mm512_mask_blend_epi8(m_hi, r_lo, r_hi);
        res = _mm512_mask_blend_epi8(m_masked, res, v_13);
        _mm512_storeu_si512((void*)(dst + i), res);
    }
    for (; i < len; i++) {
        uint8_t b = src[i];
        dst[i] = (b & 0x80u) ? 13u : DF_AA_TO_RED13[b & 0x1Fu];
    }
}

void df_scan_targets_avx512(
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
        aa_to_red13_avx512(tseq, tred, tlen);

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

            uint8_t o0 = sh->offsets[0], o1 = sh->offsets[1], o2 = sh->offsets[2], o3 = sh->offsets[3];
            uint8_t o4 = sh->offsets[4], o5 = sh->offsets[5], o6 = sh->offsets[6], o7 = sh->offsets[7];
            uint8_t o8 = sh->offsets[8], o9 = sh->offsets[9];

            /* Software-pipelined bloom prefetch ring buffer (overlaps 16 independent L2/L3 loads). */
            enum { PF = 16 };
            uint64_t pf_key[PF];
            uint64_t pf_h[PF];
            uint64_t pf_bm[PF];
            uint32_t pf_widx[PF];
            uint32_t pf_pos[PF];
            uint32_t pf_head = 0, pf_count = 0;

            for (uint32_t pos = 0; pos <= lim; pos++) {
                if (pos < lim) {
                    const uint8_t* p = tred + pos;
                    uint64_t key = 0;
                    uint8_t bad = 0;
                    if (weight == 9u) {
                        uint8_t c0 = p[o0], c1 = p[o1], c2 = p[o2], c3 = p[o3], c4 = p[o4];
                        uint8_t c5 = p[o5], c6 = p[o6], c7 = p[o7], c8 = p[o8];
                        bad = (c0 >= 13u) | (c1 >= 13u) | (c2 >= 13u) | (c3 >= 13u) | (c4 >= 13u)
                            | (c5 >= 13u) | (c6 >= 13u) | (c7 >= 13u) | (c8 >= 13u);
                        key = ((uint64_t)c0 << 32) | ((uint64_t)c1 << 28) | ((uint64_t)c2 << 24)
                            | ((uint64_t)c3 << 20) | ((uint64_t)c4 << 16) | ((uint64_t)c5 << 12)
                            | ((uint64_t)c6 << 8)  | ((uint64_t)c7 << 4)  | (uint64_t)c8;
                    } else if (weight == 8u) {
                        uint8_t c0 = p[o0], c1 = p[o1], c2 = p[o2], c3 = p[o3];
                        uint8_t c4 = p[o4], c5 = p[o5], c6 = p[o6], c7 = p[o7];
                        bad = (c0 >= 13u) | (c1 >= 13u) | (c2 >= 13u) | (c3 >= 13u)
                            | (c4 >= 13u) | (c5 >= 13u) | (c6 >= 13u) | (c7 >= 13u);
                        key = ((uint64_t)c0 << 28) | ((uint64_t)c1 << 24) | ((uint64_t)c2 << 20)
                            | ((uint64_t)c3 << 16) | ((uint64_t)c4 << 12) | ((uint64_t)c5 << 8)
                            | ((uint64_t)c6 << 4)  | (uint64_t)c7;
                    } else if (weight == 10u) {
                        uint8_t c0 = p[o0], c1 = p[o1], c2 = p[o2], c3 = p[o3], c4 = p[o4];
                        uint8_t c5 = p[o5], c6 = p[o6], c7 = p[o7], c8 = p[o8], c9 = p[o9];
                        bad = (c0 >= 13u) | (c1 >= 13u) | (c2 >= 13u) | (c3 >= 13u) | (c4 >= 13u)
                            | (c5 >= 13u) | (c6 >= 13u) | (c7 >= 13u) | (c8 >= 13u) | (c9 >= 13u);
                        key = ((uint64_t)c0 << 36) | ((uint64_t)c1 << 32) | ((uint64_t)c2 << 28)
                            | ((uint64_t)c3 << 24) | ((uint64_t)c4 << 20) | ((uint64_t)c5 << 16)
                            | ((uint64_t)c6 << 12) | ((uint64_t)c7 << 8)  | ((uint64_t)c8 << 4)
                            | (uint64_t)c9;
                    } else {
                        for (uint32_t w = 0; w < weight; w++) {
                            uint8_t c = p[sh->offsets[w]];
                            bad |= (c >= 13u);
                            key = (key << 4) | (uint64_t)c;
                        }
                    }
                    if (!bad) {
                        uint64_t h = df_mix64(key);
                        uint32_t widx = (uint32_t)((h >> 39) & bmask_w);
                        uint64_t bm = (1ULL << (h & 63u))
                                    | (1ULL << ((h >> 6) & 63u))
                                    | (1ULL << ((h >> 12) & 63u));
                        __builtin_prefetch(&bloom[widx], 0, 3);
                        uint32_t slot = (pf_head + pf_count) & (PF - 1);
                        pf_key[slot] = key;
                        pf_h[slot] = h;
                        pf_bm[slot] = bm;
                        pf_widx[slot] = widx;
                        pf_pos[slot] = pos;
                        pf_count++;
                    }
                }

                while (pf_count >= PF || (pos == lim && pf_count > 0)) {
                    uint32_t slot = pf_head;
                    pf_head = (pf_head + 1) & (PF - 1);
                    pf_count--;

                    uint32_t widx = pf_widx[slot];
                    uint64_t bm = pf_bm[slot];
                    if ((bloom[widx] & bm) != bm) continue;

                    uint64_t key = pf_key[slot];
                    uint64_t h = pf_h[slot];
                    uint32_t qpos_t = pf_pos[slot];
                    uint32_t bkt = (uint32_t)((h >> 18) & bucket_mask);
                    uint32_t lo = bstarts[bkt];
                    uint32_t hi = bstarts[bkt + 1];
                    uint8_t prev_tred = (qpos_t > 0) ? tred[qpos_t - 1] : 13u;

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
                            (int32_t)qpos_t,
                            ctx->mat32,
                            ctx->xdrop_ungap);
                        if (sc >= ctx->ungapped_cutoff) {
                            int32_t diag = (int32_t)qpos - (int32_t)qpos_t;
                            uint64_t pk = df_pack_sd_avx512(sc, diag);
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
        }

        for (uint32_t k = 0; k < n_touched; k++) {
            uint32_t qid = touched[k];
            DfUngappedHit hit;
            hit.qid = qid;
            hit.tid = tid;
            hit.diag = df_unpack_d_avx512(best_pk[qid]);
            hit.d_lo = d_lo_arr[qid];
            hit.d_hi = d_hi_arr[qid];
            hit.score = df_unpack_s_avx512(best_pk[qid]);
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

void df_banded_sw_batch_avx512(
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
    const int32_t g_open_ext = gap_open + gap_extend;
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_neg = _mm512_set1_epi32(DF_NEG_INF);
    const __m512i v_goe = _mm512_set1_epi32(g_open_ext);
    const __m512i v_ge1 = _mm512_set1_epi32(gap_extend);
    const __m512i v_ge2 = _mm512_set1_epi32(gap_extend * 2);
    const __m512i v_ge4 = _mm512_set1_epi32(gap_extend * 4);
    const __m512i v_ge8 = _mm512_set1_epi32(gap_extend * 8);
    const __m512i v_decay_carry = _mm512_setr_epi32(
        gap_extend * 0, gap_extend * 1, gap_extend * 2, gap_extend * 3,
        gap_extend * 4, gap_extend * 5, gap_extend * 6, gap_extend * 7,
        gap_extend * 8, gap_extend * 9, gap_extend * 10, gap_extend * 11,
        gap_extend * 12, gap_extend * 13, gap_extend * 14, gap_extend * 15);

    int32_t __attribute__((aligned(64))) h_buf0[544];
    int32_t __attribute__((aligned(64))) h_buf1[544];
    int32_t __attribute__((aligned(64))) f_buf0[544];
    int32_t __attribute__((aligned(64))) f_buf1[544];
    int32_t __attribute__((aligned(64))) sub_buf[16];
    int32_t __attribute__((aligned(64))) e_tmp[16];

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
        for (int32_t b = 0; b <= bw + 16; b++) {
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
            for (int32_t b = b_hi + 1; b <= bw + 16; b++) {
                h_curr[b] = 0;
                f_curr[b] = DF_NEG_INF;
            }
            h_prev[bw] = DF_NEG_INF;
            f_prev[bw] = DF_NEG_INF;

            int32_t e_carry = DF_NEG_INF;
            int32_t j = j_lo;

            if (j == 0 && j <= j_hi) {
                int32_t b = j - j_min;
                int32_t m = (int32_t)row_mat[t[0] & 0x1Fu] - bias_i;
                int32_t f_val = DF_NEG_INF;
                if (i > 0 && b + 1 < bw) {
                    int32_t fo = h_prev[b + 1] - g_open_ext;
                    int32_t fe = f_prev[b + 1] - gap_extend;
                    f_val = fe >= fo ? fe : fo;
                }
                f_curr[b] = f_val;
                int32_t h = m > 0 ? m : 0;
                if (f_val > h) h = f_val;
                h_curr[b] = h;
                e_carry = h - g_open_ext;
                if (h > best_score) {
                    best_score = h;
                    best_i = i;
                    best_j = 0;
                }
                j = 1;
            }

            if (i > 0) {
                __m512i v_bias = _mm512_set1_epi32(bias_i);
                for (; j + 15 <= j_hi; j += 16) {
                    int32_t b = j - j_min;
                    for (int32_t k = 0; k < 16; k++) {
                        sub_buf[k] = (int32_t)row_mat[t[j + k] & 0x1Fu];
                    }
                    __m512i v_sub = _mm512_sub_epi32(_mm512_loadu_si512((const void*)sub_buf), v_bias);
                    __m512i v_hp = _mm512_loadu_si512((const void*)(h_prev + b));
                    __m512i v_m = _mm512_add_epi32(v_hp, v_sub);

                    __m512i v_hp1 = _mm512_loadu_si512((const void*)(h_prev + b + 1));
                    __m512i v_fp1 = _mm512_loadu_si512((const void*)(f_prev + b + 1));
                    __m512i v_f = _mm512_max_epi32(
                        _mm512_sub_epi32(v_hp1, v_goe),
                        _mm512_sub_epi32(v_fp1, v_ge1));
                    _mm512_storeu_si512((void*)(f_curr + b), v_f);

                    __m512i v_h0 = _mm512_max_epi32(v_zero, _mm512_max_epi32(v_m, v_f));

                    __m512i v_e_from_carry = _mm512_sub_epi32(_mm512_set1_epi32(e_carry), v_decay_carry);
                    __m512i v_open = _mm512_alignr_epi32(_mm512_sub_epi32(v_h0, v_goe), v_neg, 15);
                    __m512i v_e = _mm512_max_epi32(v_e_from_carry, v_open);
                    v_e = _mm512_max_epi32(v_e, _mm512_sub_epi32(_mm512_alignr_epi32(v_e, v_neg, 15), v_ge1));
                    v_e = _mm512_max_epi32(v_e, _mm512_sub_epi32(_mm512_alignr_epi32(v_e, v_neg, 14), v_ge2));
                    v_e = _mm512_max_epi32(v_e, _mm512_sub_epi32(_mm512_alignr_epi32(v_e, v_neg, 12), v_ge4));
                    v_e = _mm512_max_epi32(v_e, _mm512_sub_epi32(_mm512_alignr_epi32(v_e, v_neg, 8), v_ge8));

                    __m512i v_h = _mm512_max_epi32(v_h0, v_e);
                    _mm512_storeu_si512((void*)(h_curr + b), v_h);
                    _mm512_storeu_si512((void*)e_tmp, v_e);

                    int32_t ec1 = h_curr[b + 15] - g_open_ext;
                    int32_t ec2 = e_tmp[15] - gap_extend;
                    e_carry = ec2 >= ec1 ? ec2 : ec1;

                    __mmask16 m_gt = _mm512_cmpgt_epi32_mask(v_h, _mm512_set1_epi32(best_score));
                    if (m_gt != 0) {
                        for (int32_t k = 0; k < 16; k++) {
                            int32_t hv = h_curr[b + k];
                            if (hv > best_score) {
                                best_score = hv;
                                best_i = i;
                                best_j = j + k;
                            }
                        }
                    }
                }
            }

            for (; j <= j_hi; j++) {
                int32_t b = j - j_min;
                int32_t diag_h = (i > 0 && j > 0) ? h_prev[b] : 0;
                int32_t m = diag_h + ((int32_t)row_mat[t[j] & 0x1Fu] - bias_i);
                int32_t f_val = DF_NEG_INF;
                if (i > 0 && b + 1 < bw) {
                    int32_t fo = h_prev[b + 1] - g_open_ext;
                    int32_t fe = f_prev[b + 1] - gap_extend;
                    f_val = fe >= fo ? fe : fo;
                }
                f_curr[b] = f_val;
                int32_t h_no_e = m > 0 ? m : 0;
                if (f_val > h_no_e) h_no_e = f_val;
                int32_t e_val = (j > j_lo) ? e_carry : DF_NEG_INF;
                int32_t h = h_no_e > e_val ? h_no_e : e_val;
                h_curr[b] = h;
                int32_t ec1 = h - g_open_ext;
                int32_t ec2 = e_val - gap_extend;
                e_carry = ec2 >= ec1 ? ec2 : ec1;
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

#endif /* __x86_64__ */
