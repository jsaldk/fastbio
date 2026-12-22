#include "simd_kernels.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

static inline __m256i shift_left_1byte_avx2(__m256i v) {
    /* Shift 32 bytes left by 1 byte across the 128-bit lane boundary, shifting 0 into byte 0 */
    __m256i zero = _mm256_setzero_si256();
    __m256i hi_carry = _mm256_permute2x128_si256(zero, v, 0x21);
    return _mm256_alignr_epi8(v, hi_carry, 15);
}

static inline uint8_t hmax_epu8_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i m = _mm_max_epu8(lo, hi);
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    return (uint8_t)_mm_cvtsi128_si32(m);
}

static inline void record_ssv_hit_avx2(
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

static inline int32_t find_kmax_avx2(const __m256i* dp, int32_t q_vecs, int32_t m_states, uint8_t target) {
    __m256i vt = _mm256_set1_epi8((char)target);
    int32_t best_k = m_states;
    for (int32_t q = 0; q < q_vecs; ++q) {
        int mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(dp[q], vt));
        if (mask != 0) {
            int lane = __builtin_ctz((unsigned int)mask);
            int32_t k = lane * q_vecs + q;
            if (k < best_k) best_k = k;
        }
    }
    return (best_k < m_states) ? best_k : (m_states / 2);
}

static inline void record_ssv_hit_kmax_avx2(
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
    record_ssv_hit_avx2(pos, seq_len, pl, pr, score, out_hits, n_hits, max_hits);
}

size_t ifast_ssv_scan_avx2(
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

    const __m256i v_bias = _mm256_set1_epi8((char)bias_b);
    const uint8_t thr_m1 = (thresh_u8 > 0) ? (uint8_t)(thresh_u8 - 1) : 0;
    const __m256i v_thr_m1 = _mm256_set1_epi8((char)thr_m1);
    const size_t sym_stride = (size_t)q_vecs * 32u;
    const int32_t slen = (int32_t)seq_len;
    size_t n_hits = 0;

    /* Fast register-resident specializations for small models (Q <= 6 covers M <= 192!) */
    if (q_vecs == 1) {
        __m256i d0 = _mm256_setzero_si256();
        for (size_t i = 0; i < seq_len; ++i) {
            uint8_t sym = seq[i];
            if (sym > 4) sym = 4;
            const uint8_t* r = rbv + (size_t)sym * sym_stride;
            __m256i p0 = shift_left_1byte_avx2(d0);
            d0 = _mm256_subs_epu8(_mm256_adds_epu8(p0, v_bias), _mm256_loadu_si256((const __m256i*)r));
            __m256i over = _mm256_subs_epu8(d0, v_thr_m1);
            if (!_mm256_testz_si256(over, over)) {
                uint8_t sc = hmax_epu8_avx2(d0);
                __m256i tmp[1] = { d0 };
                int32_t km = find_kmax_avx2(tmp, 1, m_states, sc);
                record_ssv_hit_kmax_avx2((int32_t)i, slen, m_states, km, win_pad_left, win_pad_right, sc, out_hits, &n_hits, max_hits);
            }
        }
        return n_hits;
    }

    if (q_vecs == 2) {
        __m256i d0 = _mm256_setzero_si256();
        __m256i d1 = _mm256_setzero_si256();
        for (size_t i = 0; i < seq_len; ++i) {
            uint8_t sym = seq[i];
            if (sym > 4) sym = 4;
            const uint8_t* r = rbv + (size_t)sym * sym_stride;
            __m256i p0 = shift_left_1byte_avx2(d1);
            __m256i n0 = _mm256_subs_epu8(_mm256_adds_epu8(p0, v_bias), _mm256_loadu_si256((const __m256i*)(r + 0)));
            __m256i n1 = _mm256_subs_epu8(_mm256_adds_epu8(d0, v_bias), _mm256_loadu_si256((const __m256i*)(r + 32)));
            d0 = n0; d1 = n1;
            __m256i vmax = _mm256_max_epu8(d0, d1);
            __m256i over = _mm256_subs_epu8(vmax, v_thr_m1);
            if (!_mm256_testz_si256(over, over)) {
                uint8_t sc = hmax_epu8_avx2(vmax);
                __m256i tmp[2] = { d0, d1 };
                int32_t km = find_kmax_avx2(tmp, 2, m_states, sc);
                record_ssv_hit_kmax_avx2((int32_t)i, slen, m_states, km, win_pad_left, win_pad_right, sc, out_hits, &n_hits, max_hits);
            }
        }
        return n_hits;
    }

    if (q_vecs == 3) {
        __m256i d0 = _mm256_setzero_si256();
        __m256i d1 = _mm256_setzero_si256();
        __m256i d2 = _mm256_setzero_si256();
        for (size_t i = 0; i < seq_len; ++i) {
            uint8_t sym = seq[i];
            if (sym > 4) sym = 4;
            const uint8_t* r = rbv + (size_t)sym * sym_stride;
            __m256i p0 = shift_left_1byte_avx2(d2);
            __m256i n0 = _mm256_subs_epu8(_mm256_adds_epu8(p0, v_bias), _mm256_loadu_si256((const __m256i*)(r + 0)));
            __m256i n1 = _mm256_subs_epu8(_mm256_adds_epu8(d0, v_bias), _mm256_loadu_si256((const __m256i*)(r + 32)));
            __m256i n2 = _mm256_subs_epu8(_mm256_adds_epu8(d1, v_bias), _mm256_loadu_si256((const __m256i*)(r + 64)));
            d0 = n0; d1 = n1; d2 = n2;
            __m256i vmax = _mm256_max_epu8(_mm256_max_epu8(d0, d1), d2);
            __m256i over = _mm256_subs_epu8(vmax, v_thr_m1);
            if (!_mm256_testz_si256(over, over)) {
                uint8_t sc = hmax_epu8_avx2(vmax);
                __m256i tmp[3] = { d0, d1, d2 };
                int32_t km = find_kmax_avx2(tmp, 3, m_states, sc);
                record_ssv_hit_kmax_avx2((int32_t)i, slen, m_states, km, win_pad_left, win_pad_right, sc, out_hits, &n_hits, max_hits);
            }
        }
        return n_hits;
    }

    if (q_vecs == 4) {
        __m256i d0 = _mm256_setzero_si256();
        __m256i d1 = _mm256_setzero_si256();
        __m256i d2 = _mm256_setzero_si256();
        __m256i d3 = _mm256_setzero_si256();
        for (size_t i = 0; i < seq_len; ++i) {
            uint8_t sym = seq[i];
            if (sym > 4) sym = 4;
            const uint8_t* r = rbv + (size_t)sym * sym_stride;
            __m256i p0 = shift_left_1byte_avx2(d3);
            __m256i n0 = _mm256_subs_epu8(_mm256_adds_epu8(p0, v_bias), _mm256_loadu_si256((const __m256i*)(r + 0)));
            __m256i n1 = _mm256_subs_epu8(_mm256_adds_epu8(d0, v_bias), _mm256_loadu_si256((const __m256i*)(r + 32)));
            __m256i n2 = _mm256_subs_epu8(_mm256_adds_epu8(d1, v_bias), _mm256_loadu_si256((const __m256i*)(r + 64)));
            __m256i n3 = _mm256_subs_epu8(_mm256_adds_epu8(d2, v_bias), _mm256_loadu_si256((const __m256i*)(r + 96)));
            d0 = n0; d1 = n1; d2 = n2; d3 = n3;
            __m256i vmax = _mm256_max_epu8(_mm256_max_epu8(d0, d1), _mm256_max_epu8(d2, d3));
            __m256i over = _mm256_subs_epu8(vmax, v_thr_m1);
            if (!_mm256_testz_si256(over, over)) {
                uint8_t sc = hmax_epu8_avx2(vmax);
                __m256i tmp[4] = { d0, d1, d2, d3 };
                int32_t km = find_kmax_avx2(tmp, 4, m_states, sc);
                record_ssv_hit_kmax_avx2((int32_t)i, slen, m_states, km, win_pad_left, win_pad_right, sc, out_hits, &n_hits, max_hits);
            }
        }
        return n_hits;
    }

    if (q_vecs == 5) {
        __m256i d0 = _mm256_setzero_si256();
        __m256i d1 = _mm256_setzero_si256();
        __m256i d2 = _mm256_setzero_si256();
        __m256i d3 = _mm256_setzero_si256();
        __m256i d4 = _mm256_setzero_si256();
        for (size_t i = 0; i < seq_len; ++i) {
            uint8_t sym = seq[i];
            if (sym > 4) sym = 4;
            const uint8_t* r = rbv + (size_t)sym * sym_stride;
            __m256i p0 = shift_left_1byte_avx2(d4);
            __m256i n0 = _mm256_subs_epu8(_mm256_adds_epu8(p0, v_bias), _mm256_loadu_si256((const __m256i*)(r + 0)));
            __m256i n1 = _mm256_subs_epu8(_mm256_adds_epu8(d0, v_bias), _mm256_loadu_si256((const __m256i*)(r + 32)));
            __m256i n2 = _mm256_subs_epu8(_mm256_adds_epu8(d1, v_bias), _mm256_loadu_si256((const __m256i*)(r + 64)));
            __m256i n3 = _mm256_subs_epu8(_mm256_adds_epu8(d2, v_bias), _mm256_loadu_si256((const __m256i*)(r + 96)));
            __m256i n4 = _mm256_subs_epu8(_mm256_adds_epu8(d3, v_bias), _mm256_loadu_si256((const __m256i*)(r + 128)));
            d0 = n0; d1 = n1; d2 = n2; d3 = n3; d4 = n4;
            __m256i vmax = _mm256_max_epu8(_mm256_max_epu8(_mm256_max_epu8(d0, d1), _mm256_max_epu8(d2, d3)), d4);
            __m256i over = _mm256_subs_epu8(vmax, v_thr_m1);
            if (!_mm256_testz_si256(over, over)) {
                uint8_t sc = hmax_epu8_avx2(vmax);
                __m256i tmp[5] = { d0, d1, d2, d3, d4 };
                int32_t km = find_kmax_avx2(tmp, 5, m_states, sc);
                record_ssv_hit_kmax_avx2((int32_t)i, slen, m_states, km, win_pad_left, win_pad_right, sc, out_hits, &n_hits, max_hits);
            }
        }
        return n_hits;
    }

    if (q_vecs == 6) {
        __m256i d0 = _mm256_setzero_si256();
        __m256i d1 = _mm256_setzero_si256();
        __m256i d2 = _mm256_setzero_si256();
        __m256i d3 = _mm256_setzero_si256();
        __m256i d4 = _mm256_setzero_si256();
        __m256i d5 = _mm256_setzero_si256();
        for (size_t i = 0; i < seq_len; ++i) {
            uint8_t sym = seq[i];
            if (sym > 4) sym = 4;
            const uint8_t* r = rbv + (size_t)sym * sym_stride;
            __m256i p0 = shift_left_1byte_avx2(d5);
            __m256i n0 = _mm256_subs_epu8(_mm256_adds_epu8(p0, v_bias), _mm256_loadu_si256((const __m256i*)(r + 0)));
            __m256i n1 = _mm256_subs_epu8(_mm256_adds_epu8(d0, v_bias), _mm256_loadu_si256((const __m256i*)(r + 32)));
            __m256i n2 = _mm256_subs_epu8(_mm256_adds_epu8(d1, v_bias), _mm256_loadu_si256((const __m256i*)(r + 64)));
            __m256i n3 = _mm256_subs_epu8(_mm256_adds_epu8(d2, v_bias), _mm256_loadu_si256((const __m256i*)(r + 96)));
            __m256i n4 = _mm256_subs_epu8(_mm256_adds_epu8(d3, v_bias), _mm256_loadu_si256((const __m256i*)(r + 128)));
            __m256i n5 = _mm256_subs_epu8(_mm256_adds_epu8(d4, v_bias), _mm256_loadu_si256((const __m256i*)(r + 160)));
            d0 = n0; d1 = n1; d2 = n2; d3 = n3; d4 = n4; d5 = n5;
            __m256i vmax = _mm256_max_epu8(_mm256_max_epu8(_mm256_max_epu8(d0, d1), _mm256_max_epu8(d2, d3)), _mm256_max_epu8(d4, d5));
            __m256i over = _mm256_subs_epu8(vmax, v_thr_m1);
            if (!_mm256_testz_si256(over, over)) {
                uint8_t sc = hmax_epu8_avx2(vmax);
                __m256i tmp[6] = { d0, d1, d2, d3, d4, d5 };
                int32_t km = find_kmax_avx2(tmp, 6, m_states, sc);
                record_ssv_hit_kmax_avx2((int32_t)i, slen, m_states, km, win_pad_left, win_pad_right, sc, out_hits, &n_hits, max_hits);
            }
        }
        return n_hits;
    }

    /* General Q path */
    __m256i stack_dp[128];
    __m256i* dp = (q_vecs <= 128) ? stack_dp : (__m256i*)aligned_alloc(32, (size_t)q_vecs * sizeof(__m256i));
    if (!dp) return 0;
    for (int32_t q = 0; q < q_vecs; ++q) dp[q] = _mm256_setzero_si256();

    for (size_t i = 0; i < seq_len; ++i) {
        uint8_t sym = seq[i];
        if (sym > 4) sym = 4;
        const uint8_t* r = rbv + (size_t)sym * sym_stride;

        __m256i prev = shift_left_1byte_avx2(dp[q_vecs - 1]);
        __m256i vmax = _mm256_setzero_si256();

        for (int32_t q = 0; q < q_vecs; ++q) {
            __m256i cur = dp[q];
            __m256i cost = _mm256_loadu_si256((const __m256i*)(r + (size_t)q * 32u));
            __m256i val = _mm256_subs_epu8(_mm256_adds_epu8(prev, v_bias), cost);
            dp[q] = val;
            vmax = _mm256_max_epu8(vmax, val);
            prev = cur;
        }

        __m256i over = _mm256_subs_epu8(vmax, v_thr_m1);
        if (!_mm256_testz_si256(over, over)) {
            uint8_t sc = hmax_epu8_avx2(vmax);
            int32_t km = find_kmax_avx2(dp, q_vecs, m_states, sc);
            record_ssv_hit_kmax_avx2((int32_t)i, slen, m_states, km, win_pad_left, win_pad_right, sc, out_hits, &n_hits, max_hits);
        }
    }

    if (dp != stack_dp) free(dp);
    return n_hits;
}
