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

uint64_t df_mask_tantan_periods_avx2(const uint8_t* red, size_t len, uint32_t max_p) {
    if (len < 36 || max_p < 4) return 0ULL;
    if (max_p > 48) max_p = 48;

    uint8_t stack_pad[4096 + 48];
    uint8_t* heap_pad = NULL;
    uint8_t* padded = stack_pad;
    if (len > 4096) {
        heap_pad = (uint8_t*)malloc(len + 48);
        if (!heap_pad) {
            /* Conservative OOM fallback: report all valid periods so exact Rust Kadane runs. */
            return (((1ULL << (max_p + 1)) - 1ULL) & ~0xFULL);
        }
        padded = heap_pad;
    }

    memset(padded, 13, 48);
    /* Clamp any byte >= 13 to 13 so invalid marker 0xFF can never match any byte in padded. */
    const __m256i v_13 = _mm256_set1_epi8(13);
    size_t c = 0;
    for (; c + 32 <= len; c += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(red + c));
        v = _mm256_min_epu8(v, v_13);
        _mm256_storeu_si256((__m256i*)(padded + 48 + c), v);
    }
    for (; c < len; c++) {
        uint8_t b = red[c];
        padded[48 + c] = (b < 13u) ? b : 13u;
    }

    const __m256i v_5 = _mm256_set1_epi8(5);
    const __m256i v_2 = _mm256_set1_epi8(2);
    const __m256i v_58 = _mm256_set1_epi8(58);
    __m256i cur_lo = _mm256_setzero_si256(); /* periods 35 down to 4 (lane k -> p = 35 - k) */
    __m256i mx_lo = _mm256_setzero_si256();

    const __m128i v128_5 = _mm_set1_epi8(5);
    const __m128i v128_2 = _mm_set1_epi8(2);
    const __m128i v128_58 = _mm_set1_epi8(58);
    __m128i cur_hi = _mm_setzero_si128(); /* periods 48 down to 36 (lane k -> p = 48 - k) */
    __m128i mx_hi = _mm_setzero_si128();

    if (max_p > 35) {
        for (size_t i = 4; i < len; i++) {
            uint8_t a = padded[48 + i];
            uint8_t key = (a < 13u) ? a : 0xFFu;
            __m256i va = _mm256_set1_epi8((char)key);
            __m256i prev_lo = _mm256_loadu_si256((const __m256i*)(padded + 48 + i - 35));
            __m256i eq_lo = _mm256_cmpeq_epi8(va, prev_lo);
            cur_lo = _mm256_adds_epu8(cur_lo, _mm256_and_si256(eq_lo, v_5));
            cur_lo = _mm256_subs_epu8(cur_lo, v_2);
            mx_lo = _mm256_max_epu8(mx_lo, cur_lo);

            __m128i va128 = _mm256_castsi256_si128(va);
            __m128i prev_hi = _mm_loadu_si128((const __m128i*)(padded + 48 + i - 48));
            __m128i eq_hi = _mm_cmpeq_epi8(va128, prev_hi);
            cur_hi = _mm_adds_epu8(cur_hi, _mm_and_si128(eq_hi, v128_5));
            cur_hi = _mm_subs_epu8(cur_hi, v128_2);
            mx_hi = _mm_max_epu8(mx_hi, cur_hi);
        }
    } else {
        for (size_t i = 4; i < len; i++) {
            uint8_t a = padded[48 + i];
            uint8_t key = (a < 13u) ? a : 0xFFu;
            __m256i va = _mm256_set1_epi8((char)key);
            __m256i prev_lo = _mm256_loadu_si256((const __m256i*)(padded + 48 + i - 35));
            __m256i eq_lo = _mm256_cmpeq_epi8(va, prev_lo);
            cur_lo = _mm256_adds_epu8(cur_lo, _mm256_and_si256(eq_lo, v_5));
            cur_lo = _mm256_subs_epu8(cur_lo, v_2);
            mx_lo = _mm256_max_epu8(mx_lo, cur_lo);
        }
    }

    free(heap_pad);

    __m256i ge_lo = _mm256_cmpeq_epi8(_mm256_max_epu8(mx_lo, v_58), mx_lo);
    uint32_t m_lo = (uint32_t)_mm256_movemask_epi8(ge_lo);
    uint32_t m_hi = 0;
    if (max_p > 35) {
        __m128i ge_hi = _mm_cmpeq_epi8(_mm_max_epu8(mx_hi, v128_58), mx_hi);
        m_hi = (uint32_t)_mm_movemask_epi8(ge_hi) & 0x1FFFu;
    }
    if ((m_lo | m_hi) == 0u) return 0ULL;

    uint64_t out = 0ULL;
    while (m_lo) {
        int k = __builtin_ctz(m_lo);
        m_lo &= m_lo - 1u;
        uint32_t p = (uint32_t)(35 - k);
        if (p <= max_p) out |= (1ULL << p);
    }
    while (m_hi) {
        int k = __builtin_ctz(m_hi);
        m_hi &= m_hi - 1u;
        uint32_t p = (uint32_t)(48 - k);
        if (p <= max_p) out |= (1ULL << p);
    }
    return out;
}

static inline void aa_to_red13_avx2(const uint8_t* src, uint8_t* dst, uint32_t len) {
    /* Encode invalid/masked residues as 0x80 so bit-7 OR detects invalid across 4 AVX2 lanes. */
    const __m256i lut_lo = _mm256_setr_epi8(
        0, 2, 4, 3, 10, 4, 3, 11, 9, 5, 6, 2, 6, 7, 12, 1,
        0, 2, 4, 3, 10, 4, 3, 11, 9, 5, 6, 2, 6, 7, 12, 1);
    const __m256i lut_hi = _mm256_setr_epi8(
        1, 8, 7, 5, 3, 3, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
        1, 8, 7, 5, 3, 3, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
    const __m256i v_1f = _mm256_set1_epi8(0x1F);
    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    const __m256i v_15 = _mm256_set1_epi8(15);
    const __m256i v_inv = _mm256_set1_epi8((char)0x80);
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
        res = _mm256_blendv_epi8(res, v_inv, masked);
        _mm256_storeu_si256((__m256i*)(dst + i), res);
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

static inline __m256i df_load4_u8_to_u64_avx2(const uint8_t* ptr) {
    uint32_t raw;
    memcpy(&raw, ptr, sizeof(raw));
    return _mm256_cvtepu8_epi64(_mm_cvtsi32_si128((int)raw));
}

static inline __m256i df_mul64_const_avx2(__m256i a, __m256i b_lo, __m256i b_hi) {
    __m256i a_hi = _mm256_srli_epi64(a, 32);
    __m256i p_ll = _mm256_mul_epu32(a, b_lo);
    __m256i p_lh = _mm256_mul_epu32(a, b_hi);
    __m256i p_hl = _mm256_mul_epu32(a_hi, b_lo);
    __m256i mid = _mm256_slli_epi64(_mm256_add_epi64(p_lh, p_hl), 32);
    return _mm256_add_epi64(p_ll, mid);
}

static inline __m256i df_mix64_avx2(
    __m256i x, __m256i m1_lo, __m256i m1_hi, __m256i m2_lo, __m256i m2_hi) {
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 30));
    x = df_mul64_const_avx2(x, m1_lo, m1_hi);
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 27));
    x = df_mul64_const_avx2(x, m2_lo, m2_hi);
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 31));
    return x;
}

typedef struct {
    uint64_t val;
    uint32_t pos;
    uint16_t tid_rel;
    uint16_t pad;
} DfBatchMatchAvx2;

/* Strict per-worker match buffer cap (65,536 * 16 B = 1 MiB; <= 2 MiB with count-sort scratch).
 * Dense batches exceeding this cap fall back cleanly to zero-buffer exact scalar scanning. */
enum { DF_AVX2_MAX_BATCH_MATCHES = 65536 };

static inline int df_collect_bloom_hit_avx2(
    uint16_t          tid_rel,
    uint32_t          qpos_t,
    const uint8_t*    tred,
    uint64_t          key,
    uint64_t          h,
    const uint32_t*   bstarts,
    const uint64_t*   ekeys,
    const uint64_t*   evals,
    const uint64_t*   q_offsets,
    const uint8_t*    q_red,
    uint32_t          bucket_mask,
    DfBatchMatchAvx2** matches_ptr,
    size_t*           n_matches,
    size_t*           cap_matches) {
    uint32_t bkt = (uint32_t)((h >> 18) & bucket_mask);
    uint32_t lo = bstarts[bkt];
    uint32_t hi = bstarts[bkt + 1];
    uint8_t prev_tred = (qpos_t > 0) ? tred[qpos_t - 1] : 0x80u;

    for (uint32_t e = lo; e < hi; e++) {
        if (ekeys[e] != key) continue;
        uint64_t val = evals[e];
        uint32_t qid = (uint32_t)(val >> 32);
        uint32_t qpos = (uint32_t)(val & 0xFFFFFFFFu);
        uint64_t qoff = q_offsets[qid];
        if (qpos > 0 && prev_tred < 13u && q_red[qoff + qpos - 1] == prev_tred) {
            continue;
        }
        if (__builtin_expect(*n_matches >= (size_t)DF_AVX2_MAX_BATCH_MATCHES, 0)) {
            return -2; /* dense-batch cap reached: fall back to zero-buffer scalar for this batch */
        }
        if (__builtin_expect(*n_matches == *cap_matches, 0)) {
            size_t ncap = (*cap_matches == 0) ? 1024 : (*cap_matches * 2);
            if (ncap > (size_t)DF_AVX2_MAX_BATCH_MATCHES) {
                ncap = (size_t)DF_AVX2_MAX_BATCH_MATCHES;
            }
            DfBatchMatchAvx2* np = (DfBatchMatchAvx2*)realloc(
                *matches_ptr, ncap * sizeof(DfBatchMatchAvx2));
            if (!np) return -1;
            *matches_ptr = np;
            *cap_matches = ncap;
        }
        DfBatchMatchAvx2* m = &(*matches_ptr)[(*n_matches)++];
        m->val = val;
        m->pos = qpos_t;
        m->tid_rel = tid_rel;
        m->pad = 0;
    }
    return 0;
}

static uint64_t g_df_avx2_dense_fallbacks = 0;
static uint64_t g_df_avx2_normal_batches = 0;
static uint64_t g_df_avx2_peak_combined_bytes = 0;

void df_avx2_reset_test_stats(void) {
    __atomic_store_n(&g_df_avx2_dense_fallbacks, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_df_avx2_normal_batches, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_df_avx2_peak_combined_bytes, 0, __ATOMIC_RELAXED);
}

void df_avx2_read_test_stats(
    uint64_t* fallbacks,
    uint64_t* normal_batches,
    uint64_t* peak_combined_bytes) {
    if (fallbacks) *fallbacks = __atomic_load_n(&g_df_avx2_dense_fallbacks, __ATOMIC_RELAXED);
    if (normal_batches) *normal_batches = __atomic_load_n(&g_df_avx2_normal_batches, __ATOMIC_RELAXED);
    if (peak_combined_bytes) *peak_combined_bytes = __atomic_load_n(&g_df_avx2_peak_combined_bytes, __ATOMIC_RELAXED);
}

static inline void df_avx2_record_peak_bytes(size_t cap_matches, size_t cap_sorted) {
    uint64_t bytes = (uint64_t)(cap_matches + cap_sorted) * (uint64_t)sizeof(DfBatchMatchAvx2);
    uint64_t cur = __atomic_load_n(&g_df_avx2_peak_combined_bytes, __ATOMIC_RELAXED);
    while (bytes > cur && !__atomic_compare_exchange_n(
            &g_df_avx2_peak_combined_bytes, &cur, bytes, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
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
    enum { MAX_BATCH = 512, BATCH_RED_BUDGET = 196608 };
    size_t batch_red_cap = BATCH_RED_BUDGET + 64;
    uint8_t* batch_red = (uint8_t*)malloc(batch_red_cap);
    uint32_t batch_tids[MAX_BATCH];
    uint32_t batch_off[MAX_BATCH];
    uint32_t batch_len[MAX_BATCH];
    uint32_t tid_counts[MAX_BATCH];
    uint32_t tid_starts[MAX_BATCH + 1];

    uint32_t nq = ctx->num_queries;
    uint32_t* seen_epoch = (uint32_t*)calloc((size_t)nq + 1, sizeof(uint32_t));
    uint64_t* best_pk = (uint64_t*)malloc(((size_t)nq + 1) * sizeof(uint64_t));
    int32_t*  d_lo_arr = (int32_t*)malloc(((size_t)nq + 1) * sizeof(int32_t));
    int32_t*  d_hi_arr = (int32_t*)malloc(((size_t)nq + 1) * sizeof(int32_t));
    uint32_t* touched = (uint32_t*)malloc(((size_t)nq + 1) * sizeof(uint32_t));
    DfBatchMatchAvx2* matches = (DfBatchMatchAvx2*)malloc(2048 * sizeof(DfBatchMatchAvx2));
    size_t cap_matches = matches ? 2048 : 0;
    DfBatchMatchAvx2* sorted = NULL;
    size_t cap_sorted = 0;

    if (!batch_red || !seen_epoch || !best_pk || !d_lo_arr || !d_hi_arr || !touched) {
        free(batch_red); free(seen_epoch); free(best_pk);
        free(d_lo_arr); free(d_hi_arr); free(touched); free(matches);
        df_scan_targets_scalar(ctx, t_seqs, t_offsets, t_lengths, t_lo, t_hi, emit, emit_ctx);
        return;
    }

    uint32_t epoch = 0;
    int32_t strong_cut = ctx->ungapped_cutoff + 14;

    const __m256i v_m1_lo = _mm256_set1_epi64x((long long)0x1ce4e5b9ULL);
    const __m256i v_m1_hi = _mm256_set1_epi64x((long long)0xbf58476dULL);
    const __m256i v_m2_lo = _mm256_set1_epi64x((long long)0x133111ebULL);
    const __m256i v_m2_hi = _mm256_set1_epi64x((long long)0x94d049bbULL);
    const __m256i v_one = _mm256_set1_epi64x(1);
    const __m256i v_63 = _mm256_set1_epi64x(63);

    /* Keep one shape's bloom+bucket tables L2-hot across up to 512 targets at a time. */
    uint32_t tid_cur = t_lo;
    int oom_fallback = 0;
    uint32_t fallback_tid = t_hi;
    while (tid_cur < t_hi) {
        uint32_t batch_start_tid = tid_cur;
        uint32_t nb = 0;
        size_t red_used = 0;
        while (tid_cur < t_hi && nb < MAX_BATCH) {
            uint32_t tlen = t_lengths[tid_cur];
            if (tlen < 8) {
                tid_cur++;
                continue;
            }
            size_t need = (size_t)tlen + 16;
            if (nb > 0 && red_used + need > BATCH_RED_BUDGET) {
                break;
            }
            if (red_used + need > batch_red_cap) {
                size_t ncap = red_used + need + 1024;
                uint8_t* np = (uint8_t*)realloc(batch_red, ncap);
                if (!np) {
                    oom_fallback = 1;
                    fallback_tid = batch_start_tid;
                    break;
                }
                batch_red = np;
                batch_red_cap = ncap;
            }
            batch_tids[nb] = tid_cur;
            batch_off[nb] = (uint32_t)red_used;
            batch_len[nb] = tlen;
            aa_to_red13_avx2(t_seqs + t_offsets[tid_cur], batch_red + red_used, tlen);
            red_used += need;
            nb++;
            tid_cur++;
        }
        if (oom_fallback) break;
        if (nb == 0) break;

        size_t n_matches = 0;
        int batch_dense_cap = 0;

#define DF_FLUSH_PREV_4_AVX2()                                                               \
    do {                                                                                     \
        if (pf_has) {                                                                        \
            int hit_mask =                                                                   \
                (((bloom[pf_widx[0]] & pf_bm[0]) == pf_bm[0]) ? 1 : 0)                       \
              | (((bloom[pf_widx[1]] & pf_bm[1]) == pf_bm[1]) ? 2 : 0)                       \
              | (((bloom[pf_widx[2]] & pf_bm[2]) == pf_bm[2]) ? 4 : 0)                       \
              | (((bloom[pf_widx[3]] & pf_bm[3]) == pf_bm[3]) ? 8 : 0);                      \
            hit_mask &= (~pf_bad) & 0xF;                                                     \
            if (__builtin_expect(hit_mask != 0, 0)) {                                        \
                for (int lane = 0; lane < 4; lane++) {                                       \
                    if (hit_mask & (1 << lane)) {                                            \
                        int rc = df_collect_bloom_hit_avx2(                                  \
                            (uint16_t)bi, pf_pos + (uint32_t)lane, tred,                     \
                            pf_key[lane], pf_h[lane],                                        \
                            bstarts, ekeys, evals, ctx->q_offsets, ctx->q_red,               \
                            bucket_mask, &matches, &n_matches, &cap_matches);                \
                        if (rc == -2) {                                                      \
                            batch_dense_cap = 1;                                             \
                            break;                                                           \
                        } else if (rc != 0) {                                                \
                            oom_fallback = 1;                                                \
                            fallback_tid = batch_start_tid;                                  \
                            break;                                                           \
                        }                                                                    \
                    }                                                                        \
                }                                                                            \
            }                                                                                \
            pf_has = 0;                                                                      \
        }                                                                                    \
    } while (0)

#define DF_PIPELINE_4_LANES_AVX2(KEY_VEC, OR_VEC)                                            \
    do {                                                                                     \
        int bad_mask = _mm256_movemask_pd(                                                   \
            _mm256_castsi256_pd(_mm256_slli_epi64((OR_VEC), 56)));                           \
        if (__builtin_expect(bad_mask != 0xF, 1)) {                                          \
            __m256i h = df_mix64_avx2((KEY_VEC), v_m1_lo, v_m1_hi, v_m2_lo, v_m2_hi);        \
            __m256i v_widx = _mm256_and_si256(_mm256_srli_epi64(h, 39), v_bmask_w);          \
            __m256i bm0 = _mm256_sllv_epi64(v_one, _mm256_and_si256(h, v_63));               \
            __m256i bm1 = _mm256_sllv_epi64(                                                 \
                v_one, _mm256_and_si256(_mm256_srli_epi64(h, 6), v_63));                     \
            __m256i bm2 = _mm256_sllv_epi64(                                                 \
                v_one, _mm256_and_si256(_mm256_srli_epi64(h, 12), v_63));                    \
            __m256i bm = _mm256_or_si256(_mm256_or_si256(bm0, bm1), bm2);                    \
            _Alignas(32) uint64_t cur_widx[4];                                               \
            _Alignas(32) uint64_t cur_bm[4];                                                 \
            _mm256_store_si256((__m256i*)cur_widx, v_widx);                                  \
            _mm256_store_si256((__m256i*)cur_bm, bm);                                        \
            __builtin_prefetch(&bloom[cur_widx[0]], 0, 3);                                   \
            __builtin_prefetch(&bloom[cur_widx[1]], 0, 3);                                   \
            __builtin_prefetch(&bloom[cur_widx[2]], 0, 3);                                   \
            __builtin_prefetch(&bloom[cur_widx[3]], 0, 3);                                   \
            DF_FLUSH_PREV_4_AVX2();                                                          \
            memcpy(pf_widx, cur_widx, sizeof(cur_widx));                                     \
            memcpy(pf_bm, cur_bm, sizeof(cur_bm));                                           \
            _mm256_store_si256((__m256i*)pf_key, (KEY_VEC));                                 \
            _mm256_store_si256((__m256i*)pf_h, h);                                           \
            pf_pos = pos;                                                                    \
            pf_bad = bad_mask;                                                               \
            pf_has = 1;                                                                      \
        }                                                                                    \
    } while (0)

        for (uint32_t s = 0; s < ctx->num_shapes; s++) {
            const DfShapeDesc* sh = &ctx->shapes[s];
            uint32_t span = sh->span;
            uint32_t weight = sh->weight;
            const uint64_t* bloom = ctx->bloom_words + sh->bloom_off;
            const uint32_t* bstarts = ctx->bucket_starts + sh->bucket_off;
            const uint64_t* ekeys = ctx->entry_keys + sh->entry_off;
            const uint64_t* evals = ctx->entry_vals + sh->entry_off;
            uint32_t bmask_w = sh->bloom_mask;
            uint32_t bucket_mask = sh->bucket_mask;
            const __m256i v_bmask_w = _mm256_set1_epi64x((long long)bmask_w);

            uint8_t o0 = sh->offsets[0], o1 = sh->offsets[1], o2 = sh->offsets[2], o3 = sh->offsets[3];
            uint8_t o4 = sh->offsets[4], o5 = sh->offsets[5], o6 = sh->offsets[6], o7 = sh->offsets[7];
            uint8_t o8 = sh->offsets[8], o9 = sh->offsets[9];

            for (uint32_t bi = 0; bi < nb; bi++) {
                uint32_t tlen = batch_len[bi];
                if (tlen < span) continue;
                const uint8_t* tred = batch_red + batch_off[bi];
                uint32_t lim = tlen - span + 1;
                uint32_t pos = 0;
                uint32_t lim4 = (lim >= 4u) ? (lim - 3u) : 0u;

                _Alignas(32) uint64_t pf_widx[4];
                _Alignas(32) uint64_t pf_bm[4];
                _Alignas(32) uint64_t pf_key[4];
                _Alignas(32) uint64_t pf_h[4];
                uint32_t pf_pos = 0;
                int pf_bad = 0;
                int pf_has = 0;

                if (weight == 9u) {
                    for (; pos < lim4; pos += 4) {
                        const uint8_t* p = tred + pos;
                        __m256i c0 = df_load4_u8_to_u64_avx2(p + o0);
                        __m256i c1 = df_load4_u8_to_u64_avx2(p + o1);
                        __m256i c2 = df_load4_u8_to_u64_avx2(p + o2);
                        __m256i c3 = df_load4_u8_to_u64_avx2(p + o3);
                        __m256i c4 = df_load4_u8_to_u64_avx2(p + o4);
                        __m256i c5 = df_load4_u8_to_u64_avx2(p + o5);
                        __m256i c6 = df_load4_u8_to_u64_avx2(p + o6);
                        __m256i c7 = df_load4_u8_to_u64_avx2(p + o7);
                        __m256i c8 = df_load4_u8_to_u64_avx2(p + o8);
                        __m256i or01 = _mm256_or_si256(c0, c1);
                        __m256i or23 = _mm256_or_si256(c2, c3);
                        __m256i or45 = _mm256_or_si256(c4, c5);
                        __m256i or67 = _mm256_or_si256(c6, c7);
                        __m256i or_v = _mm256_or_si256(
                            _mm256_or_si256(_mm256_or_si256(or01, or23), _mm256_or_si256(or45, or67)),
                            c8);
                        __m256i k01 = _mm256_or_si256(_mm256_slli_epi64(c0, 4), c1);
                        __m256i k23 = _mm256_or_si256(_mm256_slli_epi64(c2, 4), c3);
                        __m256i k45 = _mm256_or_si256(_mm256_slli_epi64(c4, 4), c5);
                        __m256i k67 = _mm256_or_si256(_mm256_slli_epi64(c6, 4), c7);
                        __m256i k03 = _mm256_or_si256(_mm256_slli_epi64(k01, 8), k23);
                        __m256i k47 = _mm256_or_si256(_mm256_slli_epi64(k45, 8), k67);
                        __m256i k07 = _mm256_or_si256(_mm256_slli_epi64(k03, 16), k47);
                        __m256i key = _mm256_or_si256(_mm256_slli_epi64(k07, 4), c8);
                        DF_PIPELINE_4_LANES_AVX2(key, or_v);
                    }
                } else if (weight == 8u) {
                    for (; pos < lim4; pos += 4) {
                        const uint8_t* p = tred + pos;
                        __m256i c0 = df_load4_u8_to_u64_avx2(p + o0);
                        __m256i c1 = df_load4_u8_to_u64_avx2(p + o1);
                        __m256i c2 = df_load4_u8_to_u64_avx2(p + o2);
                        __m256i c3 = df_load4_u8_to_u64_avx2(p + o3);
                        __m256i c4 = df_load4_u8_to_u64_avx2(p + o4);
                        __m256i c5 = df_load4_u8_to_u64_avx2(p + o5);
                        __m256i c6 = df_load4_u8_to_u64_avx2(p + o6);
                        __m256i c7 = df_load4_u8_to_u64_avx2(p + o7);
                        __m256i or_v = _mm256_or_si256(
                            _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3)),
                            _mm256_or_si256(_mm256_or_si256(c4, c5), _mm256_or_si256(c6, c7)));
                        __m256i k01 = _mm256_or_si256(_mm256_slli_epi64(c0, 4), c1);
                        __m256i k23 = _mm256_or_si256(_mm256_slli_epi64(c2, 4), c3);
                        __m256i k45 = _mm256_or_si256(_mm256_slli_epi64(c4, 4), c5);
                        __m256i k67 = _mm256_or_si256(_mm256_slli_epi64(c6, 4), c7);
                        __m256i k03 = _mm256_or_si256(_mm256_slli_epi64(k01, 8), k23);
                        __m256i k47 = _mm256_or_si256(_mm256_slli_epi64(k45, 8), k67);
                        __m256i key = _mm256_or_si256(_mm256_slli_epi64(k03, 16), k47);
                        DF_PIPELINE_4_LANES_AVX2(key, or_v);
                    }
                } else if (weight == 10u) {
                    for (; pos < lim4; pos += 4) {
                        const uint8_t* p = tred + pos;
                        __m256i c0 = df_load4_u8_to_u64_avx2(p + o0);
                        __m256i c1 = df_load4_u8_to_u64_avx2(p + o1);
                        __m256i c2 = df_load4_u8_to_u64_avx2(p + o2);
                        __m256i c3 = df_load4_u8_to_u64_avx2(p + o3);
                        __m256i c4 = df_load4_u8_to_u64_avx2(p + o4);
                        __m256i c5 = df_load4_u8_to_u64_avx2(p + o5);
                        __m256i c6 = df_load4_u8_to_u64_avx2(p + o6);
                        __m256i c7 = df_load4_u8_to_u64_avx2(p + o7);
                        __m256i c8 = df_load4_u8_to_u64_avx2(p + o8);
                        __m256i c9 = df_load4_u8_to_u64_avx2(p + o9);
                        __m256i or03 = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));
                        __m256i or47 = _mm256_or_si256(_mm256_or_si256(c4, c5), _mm256_or_si256(c6, c7));
                        __m256i or_v = _mm256_or_si256(_mm256_or_si256(or03, or47), _mm256_or_si256(c8, c9));
                        __m256i k01 = _mm256_or_si256(_mm256_slli_epi64(c0, 4), c1);
                        __m256i k23 = _mm256_or_si256(_mm256_slli_epi64(c2, 4), c3);
                        __m256i k45 = _mm256_or_si256(_mm256_slli_epi64(c4, 4), c5);
                        __m256i k67 = _mm256_or_si256(_mm256_slli_epi64(c6, 4), c7);
                        __m256i k89 = _mm256_or_si256(_mm256_slli_epi64(c8, 4), c9);
                        __m256i k03 = _mm256_or_si256(_mm256_slli_epi64(k01, 8), k23);
                        __m256i k47 = _mm256_or_si256(_mm256_slli_epi64(k45, 8), k67);
                        __m256i k07 = _mm256_or_si256(_mm256_slli_epi64(k03, 16), k47);
                        __m256i key = _mm256_or_si256(_mm256_slli_epi64(k07, 8), k89);
                        DF_PIPELINE_4_LANES_AVX2(key, or_v);
                    }
                }
                DF_FLUSH_PREV_4_AVX2();

                /* Exact scalar tail (and generic weights outside {8,9,10}). */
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
                    int rc = df_collect_bloom_hit_avx2(
                        (uint16_t)bi, pos, tred, key, h,
                        bstarts, ekeys, evals, ctx->q_offsets, ctx->q_red, bucket_mask,
                        &matches, &n_matches, &cap_matches);
                    if (rc == -2) {
                        batch_dense_cap = 1;
                        break;
                    } else if (rc != 0) {
                        oom_fallback = 1;
                        fallback_tid = batch_start_tid;
                        break;
                    }
                }
                if (oom_fallback || batch_dense_cap) break;
            }
            if (oom_fallback || batch_dense_cap) break;
        }
#undef DF_PIPELINE_4_LANES_AVX2
#undef DF_FLUSH_PREV_4_AVX2

        if (oom_fallback) break;
        if (batch_dense_cap) {
            /* Dense batch exceeded DF_AVX2_MAX_BATCH_MATCHES: process this batch with zero-buffer
             * exact scalar scan to keep per-worker RSS strictly bounded, then continue AVX2. */
            __atomic_fetch_add(&g_df_avx2_dense_fallbacks, 1, __ATOMIC_RELAXED);
            df_avx2_record_peak_bytes(cap_matches, cap_sorted);
            df_scan_targets_scalar(
                ctx, t_seqs, t_offsets, t_lengths, batch_start_tid, tid_cur, emit, emit_ctx);
            continue;
        }
        if (n_matches == 0) continue;

        /* Stable count-sort matches by tid_rel so per-target (s, pos, e) order is preserved bit-for-bit. */
        memset(tid_counts, 0, nb * sizeof(uint32_t));
        for (size_t m = 0; m < n_matches; m++) {
            tid_counts[matches[m].tid_rel]++;
        }
        uint32_t acc = 0;
        for (uint32_t bi = 0; bi < nb; bi++) {
            tid_starts[bi] = acc;
            acc += tid_counts[bi];
            tid_counts[bi] = tid_starts[bi];
        }
        tid_starts[nb] = acc;

        if (n_matches > cap_sorted) {
            size_t ncap = n_matches + 1024;
            if (ncap > (size_t)DF_AVX2_MAX_BATCH_MATCHES) {
                ncap = (size_t)DF_AVX2_MAX_BATCH_MATCHES;
            }
            DfBatchMatchAvx2* np = (DfBatchMatchAvx2*)realloc(sorted, ncap * sizeof(DfBatchMatchAvx2));
            if (!np) {
                oom_fallback = 1;
                fallback_tid = batch_start_tid;
                break;
            }
            sorted = np;
            cap_sorted = ncap;
        }
        df_avx2_record_peak_bytes(cap_matches, cap_sorted);
        __atomic_fetch_add(&g_df_avx2_normal_batches, 1, __ATOMIC_RELAXED);
        for (size_t m = 0; m < n_matches; m++) {
            uint32_t bi = matches[m].tid_rel;
            sorted[tid_counts[bi]++] = matches[m];
        }

        for (uint32_t bi = 0; bi < nb; bi++) {
            uint32_t m_lo = tid_starts[bi];
            uint32_t m_hi = tid_starts[bi + 1];
            if (m_lo == m_hi) continue;

            uint32_t tid = batch_tids[bi];
            uint32_t tlen = batch_len[bi];
            const uint8_t* tseq = t_seqs + t_offsets[tid];
            epoch++;
            if (epoch == 0) {
                memset(seen_epoch, 0, ((size_t)nq + 1) * sizeof(uint32_t));
                epoch = 1;
            }
            uint32_t n_touched = 0;

            for (uint32_t m = m_lo; m < m_hi; m++) {
                uint64_t val = sorted[m].val;
                uint32_t qid = (uint32_t)(val >> 32);
                uint32_t qpos = (uint32_t)(val & 0xFFFFFFFFu);
                uint32_t tpos = sorted[m].pos;
                uint64_t qoff = ctx->q_offsets[qid];
                int32_t sc = df_ungapped_xdrop(
                    ctx->q_seqs + qoff,
                    (int32_t)ctx->q_lengths[qid],
                    (int32_t)qpos,
                    tseq,
                    (int32_t)tlen,
                    (int32_t)tpos,
                    ctx->mat32,
                    ctx->xdrop_ungap);
                if (sc >= ctx->ungapped_cutoff) {
                    int32_t diag = (int32_t)qpos - (int32_t)tpos;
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
    }

    free(batch_red);
    free(seen_epoch);
    free(best_pk);
    free(d_lo_arr);
    free(d_hi_arr);
    free(touched);
    free(matches);
    free(sorted);
    if (oom_fallback && fallback_tid < t_hi) {
        df_scan_targets_scalar(ctx, t_seqs, t_offsets, t_lengths, fallback_tid, t_hi, emit, emit_ctx);
    }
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
