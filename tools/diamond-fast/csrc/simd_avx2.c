#include "simd_kernels.h"
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define DF_NEG_INF (-1000000000)

static inline uint64_t df_pack_sd_avx2(int32_t score, int32_t diag) {
    uint32_t d_inv = 0xFFFFFFFFu - (uint32_t)(diag + 0x40000000);
    return ((uint64_t)(uint32_t)score << 32) | (uint64_t)d_inv;
}

static inline int32_t df_unpack_s_avx2(uint64_t pk) {
    return (int32_t)(uint32_t)(pk >> 32);
}

static inline int32_t df_unpack_d_avx2(uint64_t pk) {
    uint32_t d_inv = (uint32_t)(pk & 0xFFFFFFFFu);
    return (int32_t)(0xFFFFFFFFu - d_inv) - 0x40000000;
}

#if defined(__x86_64__)

static inline void aa_to_red13_avx2(const uint8_t* src, uint8_t* dst, uint32_t len) {
    const __m256i lut_lo = _mm256_setr_epi8(
        0, 2, 4, 3, 10, 4, 3, 11, 9, 5, 6, 2, 6, 7, 12, 1,
        0, 2, 4, 3, 10, 4, 3, 11, 9, 5, 6, 2, 6, 7, 12, 1);
    const __m256i lut_hi = _mm256_setr_epi8(
        1, 8, 7, 5, 3, 3, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
        1, 8, 7, 5, 3, 3, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13);
    const __m256i v_1f = _mm256_set1_epi8(0x1F);
    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    const __m256i v_15 = _mm256_set1_epi8(15);
    const __m256i v_13 = _mm256_set1_epi8(13);
    const __m256i v_zero = _mm256_setzero_si256();

    uint32_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i raw = _mm256_loadu_si256((const __m256i*)(src + i));
        __m256i masked = _mm256_cmpgt_epi8(v_zero, raw); /* bit 7 set -> < 0 signed */
        __m256i code = _mm256_and_si256(raw, v_1f);
        __m256i idx = _mm256_and_si256(code, v_0f);
        __m256i hi_sel = _mm256_cmpgt_epi8(code, v_15);
        __m256i r_lo = _mm256_shuffle_epi8(lut_lo, idx);
        __m256i r_hi = _mm256_shuffle_epi8(lut_hi, idx);
        __m256i res = _mm256_blendv_epi8(r_lo, r_hi, hi_sel);
        res = _mm256_blendv_epi8(res, v_13, masked);
        _mm256_storeu_si256((__m256i*)(dst + i), res);
    }
    for (; i < len; i++) {
        uint8_t b = src[i];
        dst[i] = (b & 0x80u) ? 13u : DF_AA_TO_RED13[b & 0x1Fu];
    }
}

typedef struct {
    uint64_t key;
    uint64_t h;
    uint64_t bm;
    uint32_t widx;
    uint32_t pos;
} DfPfSlotAvx2;

static inline void df_probe_hit_avx2(
    const DfSeedCtx* ctx,
    const uint8_t*   tseq,
    const uint8_t*   tred,
    uint32_t         tlen,
    uint32_t         qpos_t,
    uint64_t         key,
    uint64_t         h,
    const uint32_t*  bstarts,
    const uint64_t*  ekeys,
    const uint64_t*  evals,
    uint32_t         bucket_mask,
    int32_t          strong_cut,
    uint32_t         epoch,
    uint32_t*        seen_epoch,
    uint64_t*        best_pk,
    int32_t*         d_lo_arr,
    int32_t*         d_hi_arr,
    uint32_t*        touched,
    uint32_t*        n_touched) {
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
            uint64_t pk = df_pack_sd_avx2(sc, diag);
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
                touched[(*n_touched)++] = qid;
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

void df_scan_targets_avx2(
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
        aa_to_red13_avx2(tseq, tred, tlen);

        epoch++;
        if (epoch == 0) {
            memset(seen_epoch, 0, ((size_t)nq + 1) * sizeof(uint32_t));
            epoch = 1;
        }
        uint32_t n_touched = 0;

#define DF_SCAN_SHAPE_LOOP_AVX2(...)                                                         \
    do {                                                                                     \
        for (uint32_t pos = 0; pos <= lim; pos++) {                                          \
            if (pos < lim) {                                                                 \
                const uint8_t* p = tred + pos;                                               \
                uint64_t key = 0;                                                            \
                uint8_t bad = 0;                                                             \
                __VA_ARGS__                                                                  \
                if (!bad) {                                                                  \
                    uint64_t h = df_mix64(key);                                              \
                    uint32_t widx = (uint32_t)((h >> 39) & bmask_w);                         \
                    uint64_t bm = (1ULL << (h & 63u))                                        \
                                | (1ULL << ((h >> 6) & 63u))                                 \
                                | (1ULL << ((h >> 12) & 63u));                               \
                    __builtin_prefetch(&bloom[widx], 0, 3);                                  \
                    DfPfSlotAvx2* sl = &pf[(pf_head + pf_count) & (PF - 1)];                 \
                    sl->key = key; sl->h = h; sl->bm = bm; sl->widx = widx; sl->pos = pos;   \
                    pf_count++;                                                              \
                }                                                                            \
            }                                                                                \
            while (pf_count >= PF || (pos == lim && pf_count > 0)) {                         \
                const DfPfSlotAvx2* sl = &pf[pf_head];                                       \
                pf_head = (pf_head + 1) & (PF - 1);                                          \
                pf_count--;                                                                  \
                if ((bloom[sl->widx] & sl->bm) != sl->bm) continue;                          \
                df_probe_hit_avx2(                                                           \
                    ctx, tseq, tred, tlen, sl->pos, sl->key, sl->h,                          \
                    bstarts, ekeys, evals, bucket_mask, strong_cut, epoch,                   \
                    seen_epoch, best_pk, d_lo_arr, d_hi_arr, touched, &n_touched);           \
            }                                                                                \
        }                                                                                    \
    } while (0)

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

            enum { PF = 16 };
            DfPfSlotAvx2 pf[PF];
            uint32_t pf_head = 0, pf_count = 0;

            if (weight == 9u) {
                DF_SCAN_SHAPE_LOOP_AVX2({
                    uint8_t c0 = p[o0], c1 = p[o1], c2 = p[o2], c3 = p[o3], c4 = p[o4];
                    uint8_t c5 = p[o5], c6 = p[o6], c7 = p[o7], c8 = p[o8];
                    bad = (c0 >= 13u) | (c1 >= 13u) | (c2 >= 13u) | (c3 >= 13u) | (c4 >= 13u)
                        | (c5 >= 13u) | (c6 >= 13u) | (c7 >= 13u) | (c8 >= 13u);
                    key = ((uint64_t)c0 << 32) | ((uint64_t)c1 << 28) | ((uint64_t)c2 << 24)
                        | ((uint64_t)c3 << 20) | ((uint64_t)c4 << 16) | ((uint64_t)c5 << 12)
                        | ((uint64_t)c6 << 8)  | ((uint64_t)c7 << 4)  | (uint64_t)c8;
                });
            } else if (weight == 8u) {
                DF_SCAN_SHAPE_LOOP_AVX2({
                    uint8_t c0 = p[o0], c1 = p[o1], c2 = p[o2], c3 = p[o3];
                    uint8_t c4 = p[o4], c5 = p[o5], c6 = p[o6], c7 = p[o7];
                    bad = (c0 >= 13u) | (c1 >= 13u) | (c2 >= 13u) | (c3 >= 13u)
                        | (c4 >= 13u) | (c5 >= 13u) | (c6 >= 13u) | (c7 >= 13u);
                    key = ((uint64_t)c0 << 28) | ((uint64_t)c1 << 24) | ((uint64_t)c2 << 20)
                        | ((uint64_t)c3 << 16) | ((uint64_t)c4 << 12) | ((uint64_t)c5 << 8)
                        | ((uint64_t)c6 << 4)  | (uint64_t)c7;
                });
            } else if (weight == 10u) {
                DF_SCAN_SHAPE_LOOP_AVX2({
                    uint8_t c0 = p[o0], c1 = p[o1], c2 = p[o2], c3 = p[o3], c4 = p[o4];
                    uint8_t c5 = p[o5], c6 = p[o6], c7 = p[o7], c8 = p[o8], c9 = p[o9];
                    bad = (c0 >= 13u) | (c1 >= 13u) | (c2 >= 13u) | (c3 >= 13u) | (c4 >= 13u)
                        | (c5 >= 13u) | (c6 >= 13u) | (c7 >= 13u) | (c8 >= 13u) | (c9 >= 13u);
                    key = ((uint64_t)c0 << 36) | ((uint64_t)c1 << 32) | ((uint64_t)c2 << 28)
                        | ((uint64_t)c3 << 24) | ((uint64_t)c4 << 20) | ((uint64_t)c5 << 16)
                        | ((uint64_t)c6 << 12) | ((uint64_t)c7 << 8)  | ((uint64_t)c8 << 4)
                        | (uint64_t)c9;
                });
            } else {
                DF_SCAN_SHAPE_LOOP_AVX2({
                    for (uint32_t w = 0; w < weight; w++) {
                        uint8_t c = p[sh->offsets[w]];
                        bad |= (c >= 13u);
                        key = (key << 4) | (uint64_t)c;
                    }
                });
            }
        }
#undef DF_SCAN_SHAPE_LOOP_AVX2

        for (uint32_t k = 0; k < n_touched; k++) {
            uint32_t qid = touched[k];
            DfUngappedHit hit;
            hit.qid = qid;
            hit.tid = tid;
            hit.diag = df_unpack_d_avx2(best_pk[qid]);
            hit.d_lo = d_lo_arr[qid];
            hit.d_hi = d_hi_arr[qid];
            hit.score = df_unpack_s_avx2(best_pk[qid]);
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

/* Shift an 8x int32 AVX2 vector left by `k` lanes, filling low lanes with NEG_INF. */
static inline __m256i shift_left_i32_1(__m256i v, __m256i neg) {
    __m256i hi_carry = _mm256_permute2x128_si256(neg, v, 0x20);
    return _mm256_alignr_epi8(v, hi_carry, 12);
}

static inline __m256i shift_left_i32_2(__m256i v, __m256i neg) {
    __m256i hi_carry = _mm256_permute2x128_si256(neg, v, 0x20);
    return _mm256_alignr_epi8(v, hi_carry, 8);
}

static inline __m256i shift_left_i32_4(__m256i v, __m256i neg) {
    return _mm256_permute2x128_si256(neg, v, 0x20);
}

/* Shift a 16x int16 AVX2 vector left by `k` lanes, filling low lanes with NEG_INF_16. */
static inline __m256i shift_left_i16_1(__m256i v, __m256i neg) {
    __m256i hi_carry = _mm256_permute2x128_si256(neg, v, 0x20);
    return _mm256_alignr_epi8(v, hi_carry, 14);
}

static inline __m256i shift_left_i16_2(__m256i v, __m256i neg) {
    __m256i hi_carry = _mm256_permute2x128_si256(neg, v, 0x20);
    return _mm256_alignr_epi8(v, hi_carry, 12);
}

static inline __m256i shift_left_i16_4(__m256i v, __m256i neg) {
    __m256i hi_carry = _mm256_permute2x128_si256(neg, v, 0x20);
    return _mm256_alignr_epi8(v, hi_carry, 8);
}

static inline __m256i shift_left_i16_8(__m256i v, __m256i neg) {
    return _mm256_permute2x128_si256(neg, v, 0x20);
}

static inline DfSwScoreResult banded_sw_one_i32_avx2(
    const uint8_t* q, const int8_t* qb, int32_t qlen,
    const uint8_t* t, int32_t tlen,
    int32_t center, int32_t bh,
    const int8_t* mat32, int32_t gap_open, int32_t gap_extend,
    int32_t* h_buf0, int32_t* h_buf1, int32_t* f_buf0, int32_t* f_buf1) {
    const int32_t g_open_ext = gap_open + gap_extend;
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_neg = _mm256_set1_epi32(DF_NEG_INF);
    const __m256i v_goe = _mm256_set1_epi32(g_open_ext);
    const __m256i v_ge1 = _mm256_set1_epi32(gap_extend);
    const __m256i v_ge2 = _mm256_set1_epi32(gap_extend * 2);
    const __m256i v_ge4 = _mm256_set1_epi32(gap_extend * 4);
    const __m256i v_decay_carry = _mm256_setr_epi32(
        0, gap_extend * 1, gap_extend * 2, gap_extend * 3,
        gap_extend * 4, gap_extend * 5, gap_extend * 6, gap_extend * 7);
    const __m128i v128_1f = _mm_set1_epi8(0x1F);
    const __m128i v128_0f = _mm_set1_epi8(0x0F);
    const __m128i v128_15 = _mm_set1_epi8(15);

    if (bh > 256) bh = 256;
    int32_t bw = 2 * bh + 1;

    int32_t* h_prev = h_buf0;
    int32_t* h_curr = h_buf1;
    int32_t* f_prev = f_buf0;
    int32_t* f_curr = f_buf1;
    for (int32_t b = 0; b <= bw + 8; b++) {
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
        const __m128i lut_lo = _mm_loadu_si128((const __m128i*)row_mat);
        const __m128i lut_hi = _mm_loadu_si128((const __m128i*)(row_mat + 16));

        int32_t b_lo = j_lo - j_min;
        int32_t b_hi = j_hi - j_min;
        if (b_lo > 0) {
            h_curr[b_lo - 1] = 0;
            f_curr[b_lo - 1] = DF_NEG_INF;
        }
        h_curr[b_hi + 1] = 0;
        f_curr[b_hi + 1] = DF_NEG_INF;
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
            __m256i v_bias = _mm256_set1_epi32(bias_i);
            __m256i v_best = _mm256_set1_epi32(best_score);
            for (; j + 7 <= j_hi; j += 8) {
                int32_t b = j - j_min;
                __m128i raw = _mm_loadl_epi64((const __m128i*)(t + j));
                __m128i code = _mm_and_si128(raw, v128_1f);
                __m128i idx_v = _mm_and_si128(code, v128_0f);
                __m128i hi_sel = _mm_cmpgt_epi8(code, v128_15);
                __m128i s8 = _mm_blendv_epi8(
                    _mm_shuffle_epi8(lut_lo, idx_v),
                    _mm_shuffle_epi8(lut_hi, idx_v),
                    hi_sel);
                __m256i v_sub = _mm256_sub_epi32(_mm256_cvtepi8_epi32(s8), v_bias);
                __m256i v_hp = _mm256_loadu_si256((const __m256i*)(h_prev + b));
                __m256i v_m = _mm256_add_epi32(v_hp, v_sub);

                __m256i v_hp1 = _mm256_loadu_si256((const __m256i*)(h_prev + b + 1));
                __m256i v_fp1 = _mm256_loadu_si256((const __m256i*)(f_prev + b + 1));
                __m256i v_f = _mm256_max_epi32(
                    _mm256_sub_epi32(v_hp1, v_goe),
                    _mm256_sub_epi32(v_fp1, v_ge1));
                _mm256_storeu_si256((__m256i*)(f_curr + b), v_f);

                __m256i v_h0 = _mm256_max_epi32(v_zero, _mm256_max_epi32(v_m, v_f));

                __m256i v_e_from_carry = _mm256_sub_epi32(_mm256_set1_epi32(e_carry), v_decay_carry);
                __m256i v_open = shift_left_i32_1(_mm256_sub_epi32(v_h0, v_goe), v_neg);
                __m256i v_e = _mm256_max_epi32(v_e_from_carry, v_open);
                v_e = _mm256_max_epi32(v_e, _mm256_sub_epi32(shift_left_i32_1(v_e, v_neg), v_ge1));
                v_e = _mm256_max_epi32(v_e, _mm256_sub_epi32(shift_left_i32_2(v_e, v_neg), v_ge2));
                v_e = _mm256_max_epi32(v_e, _mm256_sub_epi32(shift_left_i32_4(v_e, v_neg), v_ge4));

                __m256i v_h = _mm256_max_epi32(v_h0, v_e);
                _mm256_storeu_si256((__m256i*)(h_curr + b), v_h);

                int32_t last_h = _mm256_extract_epi32(v_h, 7);
                int32_t last_e = _mm256_extract_epi32(v_e, 7);
                int32_t ec1 = last_h - g_open_ext;
                int32_t ec2 = last_e - gap_extend;
                e_carry = ec2 >= ec1 ? ec2 : ec1;

                __m256i v_cmp = _mm256_cmpgt_epi32(v_h, v_best);
                if (!_mm256_testz_si256(v_cmp, v_cmp)) {
                    for (int32_t k = 0; k < 8; k++) {
                        int32_t hv = h_curr[b + k];
                        if (hv > best_score) {
                            best_score = hv;
                            best_i = i;
                            best_j = j + k;
                        }
                    }
                    v_best = _mm256_set1_epi32(best_score);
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

    DfSwScoreResult r;
    r.score = best_score;
    r.q_end = best_i;
    r.t_end = best_j;
    r.pad = 0;
    return r;
}

void df_banded_sw_batch_avx2(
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
    const int use_i16 = (gap_open >= 0 && gap_extend >= 1 && g_open_ext <= 1024);
    const int16_t NEG16 = -30000;
    const int16_t SAT_LIMIT = 20000;

    const __m256i v_zero16 = _mm256_setzero_si256();
    const __m256i v_neg16 = _mm256_set1_epi16(NEG16);
    const __m256i v_goe16 = _mm256_set1_epi16((int16_t)g_open_ext);
    const __m256i v_ge1_16 = _mm256_set1_epi16((int16_t)gap_extend);
    const __m256i v_ge2_16 = _mm256_set1_epi16((int16_t)(gap_extend * 2));
    const __m256i v_ge4_16 = _mm256_set1_epi16((int16_t)(gap_extend * 4));
    const __m256i v_ge8_16 = _mm256_set1_epi16((int16_t)(gap_extend * 8));
    const __m256i v_decay16 = _mm256_setr_epi16(
        0, (int16_t)(gap_extend * 1), (int16_t)(gap_extend * 2), (int16_t)(gap_extend * 3),
        (int16_t)(gap_extend * 4), (int16_t)(gap_extend * 5), (int16_t)(gap_extend * 6), (int16_t)(gap_extend * 7),
        (int16_t)(gap_extend * 8), (int16_t)(gap_extend * 9), (int16_t)(gap_extend * 10), (int16_t)(gap_extend * 11),
        (int16_t)(gap_extend * 12), (int16_t)(gap_extend * 13), (int16_t)(gap_extend * 14), (int16_t)(gap_extend * 15));
    const __m128i v128_1f = _mm_set1_epi8(0x1F);
    const __m128i v128_0f = _mm_set1_epi8(0x0F);
    const __m128i v128_15 = _mm_set1_epi8(15);

    int16_t __attribute__((aligned(32))) h16_0[560];
    int16_t __attribute__((aligned(32))) h16_1[560];
    int16_t __attribute__((aligned(32))) f16_0[560];
    int16_t __attribute__((aligned(32))) f16_1[560];

    int32_t __attribute__((aligned(32))) h32_0[544];
    int32_t __attribute__((aligned(32))) h32_1[544];
    int32_t __attribute__((aligned(32))) f32_0[544];
    int32_t __attribute__((aligned(32))) f32_1[544];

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

        if (!use_i16) {
            out[idx] = banded_sw_one_i32_avx2(
                q, qb, qlen, t, tlen, center, bh, mat32, gap_open, gap_extend,
                h32_0, h32_1, f32_0, f32_1);
            continue;
        }

        int32_t bw = 2 * bh + 1;
        int16_t* h_prev = h16_0;
        int16_t* h_curr = h16_1;
        int16_t* f_prev = f16_0;
        int16_t* f_curr = f16_1;
        for (int32_t b = 0; b <= bw + 16; b++) {
            h_prev[b] = 0;
            f_prev[b] = NEG16;
        }

        int16_t best_score = 0;
        int32_t best_i = -1, best_j = -1;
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
            const __m128i lut_lo = _mm_loadu_si128((const __m128i*)row_mat);
            const __m128i lut_hi = _mm_loadu_si128((const __m128i*)(row_mat + 16));

            int32_t b_lo = j_lo - j_min;
            int32_t b_hi = j_hi - j_min;
            if (b_lo > 0) {
                h_curr[b_lo - 1] = 0;
                f_curr[b_lo - 1] = NEG16;
            }
            h_curr[b_hi + 1] = 0;
            f_curr[b_hi + 1] = NEG16;
            h_prev[bw] = NEG16;
            f_prev[bw] = NEG16;

            int32_t e_carry = NEG16;
            int32_t j = j_lo;

            if (j == 0 && j <= j_hi) {
                int32_t b = j - j_min;
                int32_t m = (int32_t)row_mat[t[0] & 0x1Fu] - bias_i;
                int32_t f_val = NEG16;
                if (i > 0 && b + 1 < bw) {
                    int32_t fo = (int32_t)h_prev[b + 1] - g_open_ext;
                    int32_t fe = (int32_t)f_prev[b + 1] - gap_extend;
                    f_val = fe >= fo ? fe : fo;
                    if (f_val < NEG16) f_val = NEG16;
                }
                f_curr[b] = (int16_t)f_val;
                int32_t h = m > 0 ? m : 0;
                if (f_val > h) h = f_val;
                if (h > 32767) h = 32767;
                h_curr[b] = (int16_t)h;
                e_carry = h - g_open_ext;
                if (e_carry < NEG16) e_carry = NEG16;
                if ((int16_t)h > best_score) {
                    best_score = (int16_t)h;
                    best_i = i;
                    best_j = 0;
                }
                j = 1;
            }

            if (i > 0) {
                __m256i v_bias = _mm256_set1_epi16((int16_t)bias_i);
                __m256i v_best = _mm256_set1_epi16(best_score);
                for (; j + 15 <= j_hi; j += 16) {
                    int32_t b = j - j_min;
                    __m128i raw = _mm_loadu_si128((const __m128i*)(t + j));
                    __m128i code = _mm_and_si128(raw, v128_1f);
                    __m128i idx_v = _mm_and_si128(code, v128_0f);
                    __m128i hi_sel = _mm_cmpgt_epi8(code, v128_15);
                    __m128i s8 = _mm_blendv_epi8(
                        _mm_shuffle_epi8(lut_lo, idx_v),
                        _mm_shuffle_epi8(lut_hi, idx_v),
                        hi_sel);
                    __m256i v_sub = _mm256_subs_epi16(_mm256_cvtepi8_epi16(s8), v_bias);
                    __m256i v_hp = _mm256_loadu_si256((const __m256i*)(h_prev + b));
                    __m256i v_m = _mm256_adds_epi16(v_hp, v_sub);

                    __m256i v_hp1 = _mm256_loadu_si256((const __m256i*)(h_prev + b + 1));
                    __m256i v_fp1 = _mm256_loadu_si256((const __m256i*)(f_prev + b + 1));
                    __m256i v_f = _mm256_max_epi16(
                        _mm256_subs_epi16(v_hp1, v_goe16),
                        _mm256_subs_epi16(v_fp1, v_ge1_16));
                    _mm256_storeu_si256((__m256i*)(f_curr + b), v_f);

                    __m256i v_h0 = _mm256_max_epi16(v_zero16, _mm256_max_epi16(v_m, v_f));

                    __m256i v_open_src = _mm256_cmpgt_epi16(v_h0, v_goe16);
                    __m256i v_h;
                    if (e_carry <= 0 && _mm256_testz_si256(v_open_src, v_open_src)) {
                        v_h = v_h0;
                        _mm256_storeu_si256((__m256i*)(h_curr + b), v_h);
                        e_carry = 0;
                    } else {
                        __m256i v_ec = _mm256_subs_epi16(_mm256_set1_epi16((int16_t)e_carry), v_decay16);
                        __m256i v_open = shift_left_i16_1(_mm256_subs_epi16(v_h0, v_goe16), v_neg16);
                        __m256i v_e = _mm256_max_epi16(v_ec, v_open);
                        v_e = _mm256_max_epi16(v_e, _mm256_subs_epi16(shift_left_i16_1(v_e, v_neg16), v_ge1_16));
                        v_e = _mm256_max_epi16(v_e, _mm256_subs_epi16(shift_left_i16_2(v_e, v_neg16), v_ge2_16));
                        v_e = _mm256_max_epi16(v_e, _mm256_subs_epi16(shift_left_i16_4(v_e, v_neg16), v_ge4_16));
                        v_e = _mm256_max_epi16(v_e, _mm256_subs_epi16(shift_left_i16_8(v_e, v_neg16), v_ge8_16));

                        v_h = _mm256_max_epi16(v_h0, v_e);
                        _mm256_storeu_si256((__m256i*)(h_curr + b), v_h);

                        int32_t last_h = (int16_t)_mm256_extract_epi16(v_h, 15);
                        int32_t last_e = (int16_t)_mm256_extract_epi16(v_e, 15);
                        int32_t ec1 = last_h - g_open_ext;
                        int32_t ec2 = last_e - gap_extend;
                        e_carry = ec2 >= ec1 ? ec2 : ec1;
                        if (e_carry < NEG16) e_carry = NEG16;
                    }

                    __m256i v_cmp = _mm256_cmpgt_epi16(v_h, v_best);
                    if (!_mm256_testz_si256(v_cmp, v_cmp)) {
                        for (int32_t k = 0; k < 16; k++) {
                            int16_t hv = h_curr[b + k];
                            if (hv > best_score) {
                                best_score = hv;
                                best_i = i;
                                best_j = j + k;
                            }
                        }
                        v_best = _mm256_set1_epi16(best_score);
                    }
                }
            }

            for (; j <= j_hi; j++) {
                int32_t b = j - j_min;
                int32_t diag_h = (i > 0 && j > 0) ? (int32_t)h_prev[b] : 0;
                int32_t m = diag_h + ((int32_t)row_mat[t[j] & 0x1Fu] - bias_i);
                int32_t f_val = NEG16;
                if (i > 0 && b + 1 < bw) {
                    int32_t fo = (int32_t)h_prev[b + 1] - g_open_ext;
                    int32_t fe = (int32_t)f_prev[b + 1] - gap_extend;
                    f_val = fe >= fo ? fe : fo;
                    if (f_val < NEG16) f_val = NEG16;
                }
                f_curr[b] = (int16_t)f_val;
                int32_t h_no_e = m > 0 ? m : 0;
                if (f_val > h_no_e) h_no_e = f_val;
                int32_t e_val = (j > j_lo) ? e_carry : NEG16;
                int32_t h = h_no_e > e_val ? h_no_e : e_val;
                if (h > 32767) h = 32767;
                h_curr[b] = (int16_t)h;
                int32_t ec1 = h - g_open_ext;
                int32_t ec2 = e_val - gap_extend;
                e_carry = ec2 >= ec1 ? ec2 : ec1;
                if (e_carry < NEG16) e_carry = NEG16;
                if ((int16_t)h > best_score) {
                    best_score = (int16_t)h;
                    best_i = i;
                    best_j = j;
                }
            }

            int16_t* tmp = h_prev; h_prev = h_curr; h_curr = tmp;
            tmp = f_prev; f_prev = f_curr; f_curr = tmp;
        }

        if (best_score >= SAT_LIMIT) {
            out[idx] = banded_sw_one_i32_avx2(
                q, qb, qlen, t, tlen, center, bh, mat32, gap_open, gap_extend,
                h32_0, h32_1, f32_0, f32_1);
        } else {
            out[idx].score = (int32_t)best_score;
            out[idx].q_end = best_i;
            out[idx].t_end = best_j;
            out[idx].pad = 0;
        }
    }
}

#endif /* __x86_64__ */
