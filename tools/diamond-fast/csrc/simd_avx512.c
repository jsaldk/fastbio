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

uint64_t df_mask_tantan_periods_avx512(const uint8_t* red, size_t len, uint32_t max_p) {
    if (len < 36 || max_p < 4) return 0ULL;
    if (max_p > 48) max_p = 48;

    uint8_t stack_pad[4096 + 64];
    uint8_t* heap_pad = NULL;
    uint8_t* padded = stack_pad;
    if (len > 4096) {
        heap_pad = (uint8_t*)malloc(len + 64);
        if (!heap_pad) {
            return (((1ULL << (max_p + 1)) - 1ULL) & ~0xFULL);
        }
        padded = heap_pad;
    }

    memset(padded, 13, 48);
    memset(padded + 48 + len, 13, 16);
    const __m512i v_13 = _mm512_set1_epi8(13);
    size_t c = 0;
    for (; c + 64 <= len; c += 64) {
        __m512i v = _mm512_loadu_si512((const void*)(red + c));
        v = _mm512_min_epu8(v, v_13);
        _mm512_storeu_si512((void*)(padded + 48 + c), v);
    }
    for (; c < len; c++) {
        uint8_t b = red[c];
        padded[48 + c] = (b < 13u) ? b : 13u;
    }

    const __m512i v_5 = _mm512_set1_epi8(5);
    const __m512i v_2 = _mm512_set1_epi8(2);
    const __m512i v_58 = _mm512_set1_epi8(58);
    __m512i cur = _mm512_setzero_si512(); /* lane k (0..44) -> period p = 48 - k */
    __m512i mx = _mm512_setzero_si512();

    for (size_t i = 4; i < len; i++) {
        uint8_t a = padded[48 + i];
        uint8_t key = (a < 13u) ? a : 0xFFu;
        __m512i va = _mm512_set1_epi8((char)key);
        __m512i prev = _mm512_loadu_si512((const void*)(padded + i));
        __mmask64 eq = _mm512_cmpeq_epi8_mask(va, prev);
        cur = _mm512_mask_adds_epu8(cur, eq, cur, v_5);
        cur = _mm512_subs_epu8(cur, v_2);
        mx = _mm512_max_epu8(mx, cur);
    }

    free(heap_pad);

    __mmask64 hits = _mm512_cmpeq_epi8_mask(_mm512_max_epu8(mx, v_58), mx) & ((1ULL << 45) - 1ULL);
    if (hits == 0ULL) return 0ULL;

    uint64_t out = 0ULL;
    while (hits) {
        int k = __builtin_ctzll(hits);
        hits &= hits - 1ULL;
        uint32_t p = (uint32_t)(48 - k);
        if (p <= max_p) out |= (1ULL << p);
    }
    return out;
}

static inline void aa_to_red13_avx512(const uint8_t* src, uint8_t* dst, uint32_t len) {
    const __m512i lut_lo = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 2, 4, 3, 10, 4, 3, 11, 9, 5, 6, 2, 6, 7, 12, 1));
    const __m512i lut_hi = _mm512_broadcast_i32x4(_mm_setr_epi8(
        1, 8, 7, 5, 3, 3, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80));
    const __m512i v_1f = _mm512_set1_epi8(0x1F);
    const __m512i v_0f = _mm512_set1_epi8(0x0F);
    const __m512i v_15 = _mm512_set1_epi8(15);
    const __m512i v_inv = _mm512_set1_epi8((char)0x80);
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
        res = _mm512_mask_blend_epi8(m_masked, res, v_inv);
        _mm512_storeu_si512((void*)(dst + i), res);
    }
    for (; i < len; i++) {
        uint8_t b = src[i];
        if (b & 0x80u) {
            dst[i] = 0x80u;
        } else {
            uint8_t r = DF_AA_TO_RED13[b & 0x1Fu];
            dst[i] = (r < 13u) ? r : 0x80u;
        }
    }
}

static inline __m512i df_load8_u8_to_u64_avx512(const uint8_t* ptr) {
    uint64_t raw;
    memcpy(&raw, ptr, sizeof(raw));
    return _mm512_cvtepu8_epi64(_mm_cvtsi64_si128((long long)raw));
}

static inline __m512i df_mul64_const_avx512(__m512i a, __m512i b_lo, __m512i b_hi) {
    __m512i a_hi = _mm512_srli_epi64(a, 32);
    __m512i p_ll = _mm512_mul_epu32(a, b_lo);
    __m512i p_lh = _mm512_mul_epu32(a, b_hi);
    __m512i p_hl = _mm512_mul_epu32(a_hi, b_lo);
    __m512i mid = _mm512_slli_epi64(_mm512_add_epi64(p_lh, p_hl), 32);
    return _mm512_add_epi64(p_ll, mid);
}

static inline __m512i df_mix64_avx512(
    __m512i x, __m512i m1_lo, __m512i m1_hi, __m512i m2_lo, __m512i m2_hi) {
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 30));
    x = df_mul64_const_avx512(x, m1_lo, m1_hi);
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 27));
    x = df_mul64_const_avx512(x, m2_lo, m2_hi);
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 31));
    return x;
}

static inline void df_probe_hit_avx512(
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
    uint8_t prev_tred = (qpos_t > 0) ? tred[qpos_t - 1] : 0x80u;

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

void df_scan_targets_avx512(
    const DfSeedCtx* ctx,
    const uint8_t*   t_seqs,
    const uint64_t*  t_offsets,
    const uint32_t*  t_lengths,
    uint32_t         t_lo,
    uint32_t         t_hi,
    DfEmitHitFn      emit,
    void*            emit_ctx) {
    uint8_t stack_red[4096 + 16];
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

    const __m512i v_m1_lo = _mm512_set1_epi64((long long)0x1ce4e5b9ULL);
    const __m512i v_m1_hi = _mm512_set1_epi64((long long)0xbf58476dULL);
    const __m512i v_m2_lo = _mm512_set1_epi64((long long)0x133111ebULL);
    const __m512i v_m2_hi = _mm512_set1_epi64((long long)0x94d049bbULL);
    const __m512i v_one = _mm512_set1_epi64(1);
    const __m512i v_63 = _mm512_set1_epi64(63);
    const __m512i v_80 = _mm512_set1_epi64(0x80);

    for (uint32_t tid = t_lo; tid < t_hi; tid++) {
        uint32_t tlen = t_lengths[tid];
        if (tlen < 8) continue;
        const uint8_t* tseq = t_seqs + t_offsets[tid];

        uint8_t* tred = stack_red;
        if (tlen > 4096) {
            if ((size_t)tlen + 16 > heap_cap) {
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

#define DF_CHECK_8_LANES_AVX512(KEY_VEC, OR_VEC)                                             \
    do {                                                                                     \
        __mmask8 bad_mask = _mm512_test_epi64_mask((OR_VEC), v_80);                          \
        if (__builtin_expect(bad_mask != 0xFFu, 1)) {                                        \
            __m512i h = df_mix64_avx512((KEY_VEC), v_m1_lo, v_m1_hi, v_m2_lo, v_m2_hi);      \
            __m512i v_widx = _mm512_and_si512(_mm512_srli_epi64(h, 39), v_bmask_w);          \
            __m512i bm0 = _mm512_sllv_epi64(v_one, _mm512_and_si512(h, v_63));               \
            __m512i bm1 = _mm512_sllv_epi64(                                                 \
                v_one, _mm512_and_si512(_mm512_srli_epi64(h, 6), v_63));                     \
            __m512i bm2 = _mm512_sllv_epi64(                                                 \
                v_one, _mm512_and_si512(_mm512_srli_epi64(h, 12), v_63));                    \
            __m512i bm = _mm512_or_si512(_mm512_or_si512(bm0, bm1), bm2);                    \
            _Alignas(64) uint64_t widx_a[8];                                                 \
            _Alignas(64) uint64_t bm_a[8];                                                   \
            _mm512_store_si512((void*)widx_a, v_widx);                                       \
            _mm512_store_si512((void*)bm_a, bm);                                             \
            uint32_t hit_mask = 0;                                                           \
            for (int lane = 0; lane < 8; lane++) {                                           \
                if ((bloom[widx_a[lane]] & bm_a[lane]) == bm_a[lane]) {                      \
                    hit_mask |= (1u << lane);                                                \
                }                                                                            \
            }                                                                                \
            hit_mask &= (uint32_t)(~bad_mask) & 0xFFu;                                       \
            if (__builtin_expect(hit_mask != 0u, 0)) {                                       \
                _Alignas(64) uint64_t key_a[8];                                              \
                _Alignas(64) uint64_t h_a[8];                                                \
                _mm512_store_si512((void*)key_a, (KEY_VEC));                                 \
                _mm512_store_si512((void*)h_a, h);                                           \
                for (int lane = 0; lane < 8; lane++) {                                       \
                    if (hit_mask & (1u << lane)) {                                           \
                        df_probe_hit_avx512(                                                 \
                            ctx, tseq, tred, tlen, pos + (uint32_t)lane,                     \
                            key_a[lane], h_a[lane],                                          \
                            bstarts, ekeys, evals, bucket_mask, strong_cut, epoch,           \
                            seen_epoch, best_pk, d_lo_arr, d_hi_arr, touched, &n_touched);   \
                    }                                                                        \
                }                                                                            \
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
            const __m512i v_bmask_w = _mm512_set1_epi64((long long)bmask_w);

            uint8_t o0 = sh->offsets[0], o1 = sh->offsets[1], o2 = sh->offsets[2], o3 = sh->offsets[3];
            uint8_t o4 = sh->offsets[4], o5 = sh->offsets[5], o6 = sh->offsets[6], o7 = sh->offsets[7];
            uint8_t o8 = sh->offsets[8], o9 = sh->offsets[9];

            uint32_t pos = 0;
            uint32_t lim8 = (lim >= 8u) ? (lim - 7u) : 0u;

            if (weight == 9u) {
                for (; pos < lim8; pos += 8) {
                    const uint8_t* p = tred + pos;
                    __m512i c0 = df_load8_u8_to_u64_avx512(p + o0);
                    __m512i c1 = df_load8_u8_to_u64_avx512(p + o1);
                    __m512i c2 = df_load8_u8_to_u64_avx512(p + o2);
                    __m512i c3 = df_load8_u8_to_u64_avx512(p + o3);
                    __m512i c4 = df_load8_u8_to_u64_avx512(p + o4);
                    __m512i c5 = df_load8_u8_to_u64_avx512(p + o5);
                    __m512i c6 = df_load8_u8_to_u64_avx512(p + o6);
                    __m512i c7 = df_load8_u8_to_u64_avx512(p + o7);
                    __m512i c8 = df_load8_u8_to_u64_avx512(p + o8);
                    __m512i or03 = _mm512_or_si512(_mm512_or_si512(c0, c1), _mm512_or_si512(c2, c3));
                    __m512i or47 = _mm512_or_si512(_mm512_or_si512(c4, c5), _mm512_or_si512(c6, c7));
                    __m512i or_v = _mm512_or_si512(_mm512_or_si512(or03, or47), c8);
                    __m512i k01 = _mm512_or_si512(_mm512_slli_epi64(c0, 4), c1);
                    __m512i k23 = _mm512_or_si512(_mm512_slli_epi64(c2, 4), c3);
                    __m512i k45 = _mm512_or_si512(_mm512_slli_epi64(c4, 4), c5);
                    __m512i k67 = _mm512_or_si512(_mm512_slli_epi64(c6, 4), c7);
                    __m512i k03 = _mm512_or_si512(_mm512_slli_epi64(k01, 8), k23);
                    __m512i k47 = _mm512_or_si512(_mm512_slli_epi64(k45, 8), k67);
                    __m512i k07 = _mm512_or_si512(_mm512_slli_epi64(k03, 16), k47);
                    __m512i key = _mm512_or_si512(_mm512_slli_epi64(k07, 4), c8);
                    DF_CHECK_8_LANES_AVX512(key, or_v);
                }
            } else if (weight == 8u) {
                for (; pos < lim8; pos += 8) {
                    const uint8_t* p = tred + pos;
                    __m512i c0 = df_load8_u8_to_u64_avx512(p + o0);
                    __m512i c1 = df_load8_u8_to_u64_avx512(p + o1);
                    __m512i c2 = df_load8_u8_to_u64_avx512(p + o2);
                    __m512i c3 = df_load8_u8_to_u64_avx512(p + o3);
                    __m512i c4 = df_load8_u8_to_u64_avx512(p + o4);
                    __m512i c5 = df_load8_u8_to_u64_avx512(p + o5);
                    __m512i c6 = df_load8_u8_to_u64_avx512(p + o6);
                    __m512i c7 = df_load8_u8_to_u64_avx512(p + o7);
                    __m512i or_v = _mm512_or_si512(
                        _mm512_or_si512(_mm512_or_si512(c0, c1), _mm512_or_si512(c2, c3)),
                        _mm512_or_si512(_mm512_or_si512(c4, c5), _mm512_or_si512(c6, c7)));
                    __m512i k01 = _mm512_or_si512(_mm512_slli_epi64(c0, 4), c1);
                    __m512i k23 = _mm512_or_si512(_mm512_slli_epi64(c2, 4), c3);
                    __m512i k45 = _mm512_or_si512(_mm512_slli_epi64(c4, 4), c5);
                    __m512i k67 = _mm512_or_si512(_mm512_slli_epi64(c6, 4), c7);
                    __m512i k03 = _mm512_or_si512(_mm512_slli_epi64(k01, 8), k23);
                    __m512i k47 = _mm512_or_si512(_mm512_slli_epi64(k45, 8), k67);
                    __m512i key = _mm512_or_si512(_mm512_slli_epi64(k03, 16), k47);
                    DF_CHECK_8_LANES_AVX512(key, or_v);
                }
            } else if (weight == 10u) {
                for (; pos < lim8; pos += 8) {
                    const uint8_t* p = tred + pos;
                    __m512i c0 = df_load8_u8_to_u64_avx512(p + o0);
                    __m512i c1 = df_load8_u8_to_u64_avx512(p + o1);
                    __m512i c2 = df_load8_u8_to_u64_avx512(p + o2);
                    __m512i c3 = df_load8_u8_to_u64_avx512(p + o3);
                    __m512i c4 = df_load8_u8_to_u64_avx512(p + o4);
                    __m512i c5 = df_load8_u8_to_u64_avx512(p + o5);
                    __m512i c6 = df_load8_u8_to_u64_avx512(p + o6);
                    __m512i c7 = df_load8_u8_to_u64_avx512(p + o7);
                    __m512i c8 = df_load8_u8_to_u64_avx512(p + o8);
                    __m512i c9 = df_load8_u8_to_u64_avx512(p + o9);
                    __m512i or03 = _mm512_or_si512(_mm512_or_si512(c0, c1), _mm512_or_si512(c2, c3));
                    __m512i or47 = _mm512_or_si512(_mm512_or_si512(c4, c5), _mm512_or_si512(c6, c7));
                    __m512i or_v = _mm512_or_si512(_mm512_or_si512(or03, or47), _mm512_or_si512(c8, c9));
                    __m512i k01 = _mm512_or_si512(_mm512_slli_epi64(c0, 4), c1);
                    __m512i k23 = _mm512_or_si512(_mm512_slli_epi64(c2, 4), c3);
                    __m512i k45 = _mm512_or_si512(_mm512_slli_epi64(c4, 4), c5);
                    __m512i k67 = _mm512_or_si512(_mm512_slli_epi64(c6, 4), c7);
                    __m512i k89 = _mm512_or_si512(_mm512_slli_epi64(c8, 4), c9);
                    __m512i k03 = _mm512_or_si512(_mm512_slli_epi64(k01, 8), k23);
                    __m512i k47 = _mm512_or_si512(_mm512_slli_epi64(k45, 8), k67);
                    __m512i k07 = _mm512_or_si512(_mm512_slli_epi64(k03, 16), k47);
                    __m512i key = _mm512_or_si512(_mm512_slli_epi64(k07, 8), k89);
                    DF_CHECK_8_LANES_AVX512(key, or_v);
                }
            }

            for (; pos < lim; pos++) {
                const uint8_t* p = tred + pos;
                uint64_t key = 0;
                uint8_t bad = 0;
                for (uint32_t w = 0; w < weight; w++) {
                    uint8_t c = p[sh->offsets[w]];
                    bad |= (c & 0x80u);
                    key = (key << 4) | (uint64_t)c;
                }
                if (bad) continue;
                uint64_t h = df_mix64(key);
                uint32_t widx = (uint32_t)((h >> 39) & bmask_w);
                uint64_t bm = (1ULL << (h & 63u))
                            | (1ULL << ((h >> 6) & 63u))
                            | (1ULL << ((h >> 12) & 63u));
                if ((bloom[widx] & bm) != bm) continue;
                df_probe_hit_avx512(
                    ctx, tseq, tred, tlen, pos, key, h,
                    bstarts, ekeys, evals, bucket_mask, strong_cut, epoch,
                    seen_epoch, best_pk, d_lo_arr, d_hi_arr, touched, &n_touched);
            }
        }
#undef DF_CHECK_8_LANES_AVX512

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

static inline DfSwScoreResult banded_sw_one_i32_avx512(
    const uint8_t* q, const int8_t* qb, int32_t qlen,
    const uint8_t* t, int32_t tlen,
    int32_t center, int32_t bh,
    const int8_t* mat32, int32_t gap_open, int32_t gap_extend,
    int32_t* h_buf0, int32_t* h_buf1, int32_t* f_buf0, int32_t* f_buf1) {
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
    const __m128i v128_1f = _mm_set1_epi8(0x1F);
    const __m128i v128_0f = _mm_set1_epi8(0x0F);
    const __m128i v128_15 = _mm_set1_epi8(15);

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

    int32_t e_tmp[16];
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
            __m512i v_bias = _mm512_set1_epi32(bias_i);
            __m512i v_best = _mm512_set1_epi32(best_score);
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
                __m512i v_sub = _mm512_sub_epi32(_mm512_cvtepi8_epi32(s8), v_bias);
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

                __mmask16 m_gt = _mm512_cmpgt_epi32_mask(v_h, v_best);
                if (m_gt != 0) {
                    for (int32_t k = 0; k < 16; k++) {
                        int32_t hv = h_curr[b + k];
                        if (hv > best_score) {
                            best_score = hv;
                            best_i = i;
                            best_j = j + k;
                        }
                    }
                    v_best = _mm512_set1_epi32(best_score);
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

static inline __m512i make_shift_idx_i16(int shift) {
    int16_t idx[32];
    for (int k = 0; k < 32; k++) {
        idx[k] = (int16_t)((k >= shift) ? (k - shift) : 32);
    }
    return _mm512_loadu_si512((const void*)idx);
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
    const int use_i16 = (gap_open >= 0 && gap_extend >= 1 && g_open_ext <= 1024);
    const int16_t NEG16 = -30000;
    const int16_t SAT_LIMIT = 20000;

    const __m512i v_zero16 = _mm512_setzero_si512();
    const __m512i v_neg16 = _mm512_set1_epi16(NEG16);
    const __m512i v_goe16 = _mm512_set1_epi16((int16_t)g_open_ext);
    const __m512i v_ge1_16 = _mm512_set1_epi16((int16_t)gap_extend);
    const __m512i v_ge2_16 = _mm512_set1_epi16((int16_t)(gap_extend * 2));
    const __m512i v_ge4_16 = _mm512_set1_epi16((int16_t)(gap_extend * 4));
    const __m512i v_ge8_16 = _mm512_set1_epi16((int16_t)(gap_extend * 8));
    const __m512i v_ge16_16 = _mm512_set1_epi16((int16_t)(gap_extend * 16));
    int16_t decay_arr[32];
    for (int k = 0; k < 32; k++) decay_arr[k] = (int16_t)(gap_extend * k);
    const __m512i v_decay16 = _mm512_loadu_si512((const void*)decay_arr);
    const __m512i sh1 = make_shift_idx_i16(1);
    const __m512i sh2 = make_shift_idx_i16(2);
    const __m512i sh4 = make_shift_idx_i16(4);
    const __m512i sh8 = make_shift_idx_i16(8);
    const __m512i sh16 = make_shift_idx_i16(16);

    const __m256i v256_1f = _mm256_set1_epi8(0x1F);
    const __m256i v256_0f = _mm256_set1_epi8(0x0F);
    const __m256i v256_15 = _mm256_set1_epi8(15);

    int16_t h16_0[576];
    int16_t h16_1[576];
    int16_t f16_0[576];
    int16_t f16_1[576];
    int16_t e_tmp16[32];

    int32_t h32_0[544];
    int32_t h32_1[544];
    int32_t f32_0[544];
    int32_t f32_1[544];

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
            out[idx] = banded_sw_one_i32_avx512(
                q, qb, qlen, t, tlen, center, bh, mat32, gap_open, gap_extend,
                h32_0, h32_1, f32_0, f32_1);
            continue;
        }

        int32_t bw = 2 * bh + 1;
        int16_t* h_prev = h16_0;
        int16_t* h_curr = h16_1;
        int16_t* f_prev = f16_0;
        int16_t* f_curr = f16_1;
        for (int32_t b = 0; b <= bw + 32; b++) {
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
            const __m128i lut_lo128 = _mm_loadu_si128((const __m128i*)row_mat);
            const __m128i lut_hi128 = _mm_loadu_si128((const __m128i*)(row_mat + 16));
            const __m256i lut_lo = _mm256_broadcastsi128_si256(lut_lo128);
            const __m256i lut_hi = _mm256_broadcastsi128_si256(lut_hi128);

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
                __m512i v_bias = _mm512_set1_epi16((int16_t)bias_i);
                __m512i v_best = _mm512_set1_epi16(best_score);
                for (; j + 31 <= j_hi; j += 32) {
                    int32_t b = j - j_min;
                    __m256i raw = _mm256_loadu_si256((const __m256i*)(t + j));
                    __m256i code = _mm256_and_si256(raw, v256_1f);
                    __m256i idx_v = _mm256_and_si256(code, v256_0f);
                    __m256i hi_sel = _mm256_cmpgt_epi8(code, v256_15);
                    __m256i s8 = _mm256_blendv_epi8(
                        _mm256_shuffle_epi8(lut_lo, idx_v),
                        _mm256_shuffle_epi8(lut_hi, idx_v),
                        hi_sel);
                    __m512i v_sub = _mm512_subs_epi16(_mm512_cvtepi8_epi16(s8), v_bias);
                    __m512i v_hp = _mm512_loadu_si512((const void*)(h_prev + b));
                    __m512i v_m = _mm512_adds_epi16(v_hp, v_sub);

                    __m512i v_hp1 = _mm512_loadu_si512((const void*)(h_prev + b + 1));
                    __m512i v_fp1 = _mm512_loadu_si512((const void*)(f_prev + b + 1));
                    __m512i v_f = _mm512_max_epi16(
                        _mm512_subs_epi16(v_hp1, v_goe16),
                        _mm512_subs_epi16(v_fp1, v_ge1_16));
                    _mm512_storeu_si512((void*)(f_curr + b), v_f);

                    __m512i v_h0 = _mm512_max_epi16(v_zero16, _mm512_max_epi16(v_m, v_f));

                    __mmask32 m_open = _mm512_cmpgt_epi16_mask(v_h0, v_goe16);
                    __m512i v_h;
                    if (e_carry <= 0 && m_open == 0) {
                        v_h = v_h0;
                        _mm512_storeu_si512((void*)(h_curr + b), v_h);
                        e_carry = 0;
                    } else {
                        __m512i v_ec = _mm512_subs_epi16(_mm512_set1_epi16((int16_t)e_carry), v_decay16);
                        __m512i v_open = _mm512_permutex2var_epi16(_mm512_subs_epi16(v_h0, v_goe16), sh1, v_neg16);
                        __m512i v_e = _mm512_max_epi16(v_ec, v_open);
                        v_e = _mm512_max_epi16(v_e, _mm512_subs_epi16(_mm512_permutex2var_epi16(v_e, sh1, v_neg16), v_ge1_16));
                        v_e = _mm512_max_epi16(v_e, _mm512_subs_epi16(_mm512_permutex2var_epi16(v_e, sh2, v_neg16), v_ge2_16));
                        v_e = _mm512_max_epi16(v_e, _mm512_subs_epi16(_mm512_permutex2var_epi16(v_e, sh4, v_neg16), v_ge4_16));
                        v_e = _mm512_max_epi16(v_e, _mm512_subs_epi16(_mm512_permutex2var_epi16(v_e, sh8, v_neg16), v_ge8_16));
                        v_e = _mm512_max_epi16(v_e, _mm512_subs_epi16(_mm512_permutex2var_epi16(v_e, sh16, v_neg16), v_ge16_16));

                        v_h = _mm512_max_epi16(v_h0, v_e);
                        _mm512_storeu_si512((void*)(h_curr + b), v_h);
                        _mm512_storeu_si512((void*)e_tmp16, v_e);

                        int32_t ec1 = (int32_t)h_curr[b + 31] - g_open_ext;
                        int32_t ec2 = (int32_t)e_tmp16[31] - gap_extend;
                        e_carry = ec2 >= ec1 ? ec2 : ec1;
                        if (e_carry < NEG16) e_carry = NEG16;
                    }

                    __mmask32 m_gt = _mm512_cmpgt_epi16_mask(v_h, v_best);
                    if (m_gt != 0) {
                        for (int32_t k = 0; k < 32; k++) {
                            int16_t hv = h_curr[b + k];
                            if (hv > best_score) {
                                best_score = hv;
                                best_i = i;
                                best_j = j + k;
                            }
                        }
                        v_best = _mm512_set1_epi16(best_score);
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
            out[idx] = banded_sw_one_i32_avx512(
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
