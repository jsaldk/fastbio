#include "simd_kernels.h"
#include <immintrin.h>
#include <stdlib.h>

static inline __m512i shift_left_1byte_avx512(__m512i v) {
    /* Shift 64 bytes left by 1 byte across 128-bit lanes, inserting 0 at byte 0 */
    __m512i zero = _mm512_setzero_si512();
    __m512i lane_idx = _mm512_set_epi32(11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 16, 16, 16, 16);
    __m512i prev_lane = _mm512_permutex2var_epi32(v, lane_idx, zero);
    return _mm512_alignr_epi8(v, prev_lane, 15);
}

static inline uint8_t hmax_epu8_avx512(__m512i v) {
    __m256i lo = _mm512_castsi512_si256(v);
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m256i m256 = _mm256_max_epu8(lo, hi);
    __m128i m = _mm_max_epu8(_mm256_castsi256_si128(m256), _mm256_extracti128_si256(m256, 1));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    return (uint8_t)_mm_cvtsi128_si32(m);
}

static inline void record_ssv_hit_avx512(
    int32_t pos,
    int32_t seq_len,
    int32_t win_pad_left,
    int32_t win_pad_right,
    uint8_t score,
    ifast_ssv_hit_t* out_hits,
    size_t* n_hits,
    size_t max_hits
) {
    int32_t s = pos - win_pad_left;
    if (s < 0) s = 0;
    int32_t e = pos + win_pad_right;
    if (e >= seq_len) e = seq_len - 1;
    if (*n_hits > 0 && s <= out_hits[*n_hits - 1].end + 1) {
        if (e > out_hits[*n_hits - 1].end) out_hits[*n_hits - 1].end = e;
        if (score > out_hits[*n_hits - 1].max_u8) out_hits[*n_hits - 1].max_u8 = score;
    } else if (*n_hits < max_hits) {
        out_hits[*n_hits].start = s;
        out_hits[*n_hits].end = e;
        out_hits[*n_hits].max_u8 = score;
        (*n_hits)++;
    }
}

static inline int32_t find_kmax_avx512(const __m512i* dp, int32_t q_vecs, int32_t m_states, uint8_t target) {
    __m512i vt = _mm512_set1_epi8((char)target);
    int32_t best_k = m_states;
    for (int32_t q = 0; q < q_vecs; ++q) {
        __mmask64 mask = _mm512_cmpeq_epi8_mask(dp[q], vt);
        if (mask != 0) {
            int lane = __builtin_ctzll((unsigned long long)mask);
            int32_t k = lane * q_vecs + q;
            if (k < best_k) best_k = k;
        }
    }
    return (best_k < m_states) ? best_k : (m_states / 2);
}

static inline void record_ssv_hit_kmax_avx512(
    int32_t pos,
    int32_t seq_len,
    int32_t m_states,
    int32_t k_max,
    int32_t win_pad_left,
    int32_t win_pad_right,
    uint8_t score,
    ifast_ssv_hit_t* out_hits,
    size_t* n_hits,
    size_t max_hits
) {
    int32_t slack = win_pad_left - m_states;
    if (slack < 12) slack = 12;
    if (slack > 32) slack = 32;
    int32_t pl = (k_max + 1) + slack;
    int32_t pr = (m_states - k_max) + slack;
    if (pl > win_pad_left) pl = win_pad_left;
    if (pr > win_pad_right) pr = win_pad_right;
    record_ssv_hit_avx512(pos, seq_len, pl, pr, score, out_hits, n_hits, max_hits);
}

size_t ifast_ssv_scan_avx512(
    const uint8_t* seq,
    size_t seq_len,
    const uint8_t* rbv,
    int32_t m_states,
    int32_t q_vecs,
    uint8_t bias_b,
    uint8_t thresh_u8,
    int32_t win_pad_left,
    int32_t win_pad_right,
    ifast_ssv_hit_t* out_hits,
    size_t max_hits
) {
    if (seq_len == 0 || q_vecs <= 0) return 0;

    const __m512i v_bias = _mm512_set1_epi8((char)bias_b);
    const __m512i v_thr = _mm512_set1_epi8((char)thresh_u8);
    const size_t sym_stride = (size_t)q_vecs * 64u;
    const int32_t slen = (int32_t)seq_len;
    size_t n_hits = 0;

    __m512i stack_dp[64];
    __m512i* dp = (q_vecs <= 64) ? stack_dp : (__m512i*)aligned_alloc(64, (size_t)q_vecs * sizeof(__m512i));
    if (!dp) return 0;
    for (int32_t q = 0; q < q_vecs; ++q) dp[q] = _mm512_setzero_si512();

    for (size_t i = 0; i < seq_len; ++i) {
        uint8_t sym = seq[i];
        if (sym > 4) sym = 4;
        const uint8_t* r = rbv + (size_t)sym * sym_stride;

        __m512i prev = shift_left_1byte_avx512(dp[q_vecs - 1]);
        __m512i vmax = _mm512_setzero_si512();

        for (int32_t q = 0; q < q_vecs; ++q) {
            __m512i cur = dp[q];
            __m512i cost = _mm512_loadu_si512((const void*)(r + (size_t)q * 64u));
            __m512i val = _mm512_subs_epu8(_mm512_adds_epu8(prev, v_bias), cost);
            dp[q] = val;
            vmax = _mm512_max_epu8(vmax, val);
            prev = cur;
        }

        __mmask64 mask = _mm512_cmpge_epu8_mask(vmax, v_thr);
        if (mask != 0) {
            uint8_t sc = hmax_epu8_avx512(vmax);
            int32_t km = find_kmax_avx512(dp, q_vecs, m_states, sc);
            record_ssv_hit_kmax_avx512((int32_t)i, slen, m_states, km, win_pad_left, win_pad_right, sc, out_hits, &n_hits, max_hits);
        }
    }

    if (dp != stack_dp) free(dp);
    return n_hits;
}
