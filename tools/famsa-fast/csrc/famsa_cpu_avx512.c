#include "famsa_kernels.h"
#include <immintrin.h>
#include <limits.h>
#include <stdint.h>

static inline __m512i avx512_prefix_sum_i64(__m512i ch, __m512i v_zero) {
    __m512i s = _mm512_add_epi64(ch, _mm512_alignr_epi64(ch, v_zero, 7));
    s = _mm512_add_epi64(s, _mm512_alignr_epi64(s, v_zero, 6));
    return _mm512_add_epi64(s, _mm512_alignr_epi64(s, v_zero, 4));
}

// Register-only 8-lane inclusive prefix-max (adapted from WarpMSA GPL-3.0-only simd.hpp).
static inline __m512i avx512_inclusive_max_i64(__m512i v, __m512i v_min) {
    v = _mm512_max_epi64(v, _mm512_alignr_epi64(v, v_min, 7));
    v = _mm512_max_epi64(v, _mm512_alignr_epi64(v, v_min, 6));
    return _mm512_max_epi64(v, _mm512_alignr_epi64(v, v_min, 4));
}

static inline __m512i avx512_load_u8(const uint64_t* U, uint32_t W, uint32_t w,
                                     uint8_t c0, uint8_t c1, uint8_t c2, uint8_t c3,
                                     uint8_t c4, uint8_t c5, uint8_t c6, uint8_t c7) {
    return _mm512_set_epi64(
        (long long)U[(size_t)c7 * W + w],
        (long long)U[(size_t)c6 * W + w],
        (long long)U[(size_t)c5 * W + w],
        (long long)U[(size_t)c4 * W + w],
        (long long)U[(size_t)c3 * W + w],
        (long long)U[(size_t)c2 * W + w],
        (long long)U[(size_t)c1 * W + w],
        (long long)U[(size_t)c0 * W + w]
    );
}

static inline __m512i avx512_step_word0(__m512i v, __m512i u, __mmask8* out_carry) {
    __m512i t = _mm512_and_si512(v, u);
    __m512i v2 = _mm512_add_epi64(v, t);
    *out_carry = _mm512_cmplt_epu64_mask(v2, v);
    // 0xF2 = A | (~B & C) with A=v2, B=u, C=v -> v2 | (v & ~u)
    return _mm512_ternarylogic_epi64(v2, u, v, 0xF2);
}

static inline __m512i avx512_step_word(__m512i v, __m512i u, __mmask8 carry,
                                       __m512i ones, __m512i zeros, __mmask8* out_carry) {
    __m512i t = _mm512_and_si512(v, u);
    __m512i s1 = _mm512_add_epi64(v, t);
    __mmask8 c1 = _mm512_cmplt_epu64_mask(s1, v);
    __m512i v2 = _mm512_mask_add_epi64(s1, carry, s1, ones);
    __mmask8 c2 = _mm512_mask_cmpeq_epu64_mask(carry, v2, zeros);
    *out_carry = c1 | c2;
    return _mm512_ternarylogic_epi64(v2, u, v, 0xF2);
}

static inline __m512i avx512_step_last(__m512i v, __m512i u, __mmask8 carry, __m512i ones) {
    __m512i t = _mm512_and_si512(v, u);
    __m512i s1 = _mm512_add_epi64(v, t);
    __m512i v2 = _mm512_mask_add_epi64(s1, carry, s1, ones);
    return _mm512_ternarylogic_epi64(v2, u, v, 0xF2);
}

#define AVX512_POPCNT_STORE8(acc_vec, out8) do { \
    uint64_t tmp8[8]; \
    _mm512_storeu_si512((__m512i*)tmp8, (acc_vec)); \
    for (int _k = 0; _k < 8; ++_k) (out8)[_k] = (uint32_t)tmp8[_k]; \
} while (0)

static void lcs_avx512_block8(
    const uint64_t* U, uint32_t W,
    const uint8_t* const* seqs,
    const uint32_t* lens,
    uint32_t* out8)
{
    const uint8_t* s0 = seqs[0]; uint32_t l0 = lens[0];
    const uint8_t* s1 = seqs[1]; uint32_t l1 = lens[1];
    const uint8_t* s2 = seqs[2]; uint32_t l2 = lens[2];
    const uint8_t* s3 = seqs[3]; uint32_t l3 = lens[3];
    const uint8_t* s4 = seqs[4]; uint32_t l4 = lens[4];
    const uint8_t* s5 = seqs[5]; uint32_t l5 = lens[5];
    const uint8_t* s6 = seqs[6]; uint32_t l6 = lens[6];
    const uint8_t* s7 = seqs[7]; uint32_t l7 = lens[7];

    uint32_t min_len = l0, max_len = l0;
    for (int k = 1; k < 8; ++k) {
        if (lens[k] < min_len) min_len = lens[k];
        if (lens[k] > max_len) max_len = lens[k];
    }

    __m512i all_ones = _mm512_set1_epi64(-1LL);
    __m512i ones     = _mm512_set1_epi64(1LL);
    __m512i zeros    = _mm512_setzero_si512();

    if (W == 1) {
        __m512i V0 = all_ones;
        for (uint32_t p = 0; p < min_len; ++p) {
            __m512i u0 = avx512_load_u8(U, 1, 0, s0[p], s1[p], s2[p], s3[p], s4[p], s5[p], s6[p], s7[p]);
            __m512i v2 = _mm512_add_epi64(V0, _mm512_and_si512(V0, u0));
            V0 = _mm512_ternarylogic_epi64(v2, u0, V0, 0xF2);
        }
        for (uint32_t p = min_len; p < max_len; ++p) {
            __m512i u0 = avx512_load_u8(U, 1, 0,
                p < l0 ? s0[p] : 22, p < l1 ? s1[p] : 22, p < l2 ? s2[p] : 22, p < l3 ? s3[p] : 22,
                p < l4 ? s4[p] : 22, p < l5 ? s5[p] : 22, p < l6 ? s6[p] : 22, p < l7 ? s7[p] : 22);
            __m512i v2 = _mm512_add_epi64(V0, _mm512_and_si512(V0, u0));
            V0 = _mm512_ternarylogic_epi64(v2, u0, V0, 0xF2);
        }
        __m512i acc = _mm512_popcnt_epi64(_mm512_xor_si512(V0, all_ones));
        AVX512_POPCNT_STORE8(acc, out8);
        return;
    }

    if (W == 2) {
        __m512i V0 = all_ones, V1 = all_ones;
        for (uint32_t p = 0; p < max_len; ++p) {
            uint8_t c0 = p < l0 ? s0[p] : 22, c1 = p < l1 ? s1[p] : 22;
            uint8_t c2 = p < l2 ? s2[p] : 22, c3 = p < l3 ? s3[p] : 22;
            uint8_t c4 = p < l4 ? s4[p] : 22, c5 = p < l5 ? s5[p] : 22;
            uint8_t c6 = p < l6 ? s6[p] : 22, c7 = p < l7 ? s7[p] : 22;
            __mmask8 carry;
            V0 = avx512_step_word0(V0, avx512_load_u8(U, 2, 0, c0, c1, c2, c3, c4, c5, c6, c7), &carry);
            V1 = avx512_step_last (V1, avx512_load_u8(U, 2, 1, c0, c1, c2, c3, c4, c5, c6, c7), carry, ones);
        }
        __m512i acc = _mm512_add_epi64(
            _mm512_popcnt_epi64(_mm512_xor_si512(V0, all_ones)),
            _mm512_popcnt_epi64(_mm512_xor_si512(V1, all_ones)));
        AVX512_POPCNT_STORE8(acc, out8);
        return;
    }

    if (W == 3) {
        __m512i V0 = all_ones, V1 = all_ones, V2 = all_ones;
        for (uint32_t p = 0; p < max_len; ++p) {
            uint8_t c0 = p < l0 ? s0[p] : 22, c1 = p < l1 ? s1[p] : 22;
            uint8_t c2 = p < l2 ? s2[p] : 22, c3 = p < l3 ? s3[p] : 22;
            uint8_t c4 = p < l4 ? s4[p] : 22, c5 = p < l5 ? s5[p] : 22;
            uint8_t c6 = p < l6 ? s6[p] : 22, c7 = p < l7 ? s7[p] : 22;
            __mmask8 carry;
            V0 = avx512_step_word0(V0, avx512_load_u8(U, 3, 0, c0, c1, c2, c3, c4, c5, c6, c7), &carry);
            V1 = avx512_step_word (V1, avx512_load_u8(U, 3, 1, c0, c1, c2, c3, c4, c5, c6, c7), carry, ones, zeros, &carry);
            V2 = avx512_step_last (V2, avx512_load_u8(U, 3, 2, c0, c1, c2, c3, c4, c5, c6, c7), carry, ones);
        }
        __m512i acc = _mm512_add_epi64(
            _mm512_add_epi64(
                _mm512_popcnt_epi64(_mm512_xor_si512(V0, all_ones)),
                _mm512_popcnt_epi64(_mm512_xor_si512(V1, all_ones))),
            _mm512_popcnt_epi64(_mm512_xor_si512(V2, all_ones)));
        AVX512_POPCNT_STORE8(acc, out8);
        return;
    }

    if (W == 4) {
        __m512i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones;
        for (uint32_t p = 0; p < max_len; ++p) {
            uint8_t c0 = p < l0 ? s0[p] : 22, c1 = p < l1 ? s1[p] : 22;
            uint8_t c2 = p < l2 ? s2[p] : 22, c3 = p < l3 ? s3[p] : 22;
            uint8_t c4 = p < l4 ? s4[p] : 22, c5 = p < l5 ? s5[p] : 22;
            uint8_t c6 = p < l6 ? s6[p] : 22, c7 = p < l7 ? s7[p] : 22;
            __mmask8 carry;
            V0 = avx512_step_word0(V0, avx512_load_u8(U, 4, 0, c0, c1, c2, c3, c4, c5, c6, c7), &carry);
            V1 = avx512_step_word (V1, avx512_load_u8(U, 4, 1, c0, c1, c2, c3, c4, c5, c6, c7), carry, ones, zeros, &carry);
            V2 = avx512_step_word (V2, avx512_load_u8(U, 4, 2, c0, c1, c2, c3, c4, c5, c6, c7), carry, ones, zeros, &carry);
            V3 = avx512_step_last (V3, avx512_load_u8(U, 4, 3, c0, c1, c2, c3, c4, c5, c6, c7), carry, ones);
        }
        __m512i acc = _mm512_add_epi64(
            _mm512_add_epi64(
                _mm512_popcnt_epi64(_mm512_xor_si512(V0, all_ones)),
                _mm512_popcnt_epi64(_mm512_xor_si512(V1, all_ones))),
            _mm512_add_epi64(
                _mm512_popcnt_epi64(_mm512_xor_si512(V2, all_ones)),
                _mm512_popcnt_epi64(_mm512_xor_si512(V3, all_ones))));
        AVX512_POPCNT_STORE8(acc, out8);
        return;
    }

    __m512i V_stack[32];
    __m512i* V = (W <= 32) ? V_stack : (__m512i*)__builtin_alloca(W * sizeof(__m512i));
    for (uint32_t w = 0; w < W; ++w) V[w] = all_ones;

    for (uint32_t p = 0; p < max_len; ++p) {
        uint8_t c0 = p < l0 ? s0[p] : 22, c1 = p < l1 ? s1[p] : 22;
        uint8_t c2 = p < l2 ? s2[p] : 22, c3 = p < l3 ? s3[p] : 22;
        uint8_t c4 = p < l4 ? s4[p] : 22, c5 = p < l5 ? s5[p] : 22;
        uint8_t c6 = p < l6 ? s6[p] : 22, c7 = p < l7 ? s7[p] : 22;
        __mmask8 carry;
        V[0] = avx512_step_word0(V[0], avx512_load_u8(U, W, 0, c0, c1, c2, c3, c4, c5, c6, c7), &carry);
        for (uint32_t w = 1; w + 1 < W; ++w) {
            V[w] = avx512_step_word(V[w], avx512_load_u8(U, W, w, c0, c1, c2, c3, c4, c5, c6, c7), carry, ones, zeros, &carry);
        }
        V[W - 1] = avx512_step_last(V[W - 1], avx512_load_u8(U, W, W - 1, c0, c1, c2, c3, c4, c5, c6, c7), carry, ones);
    }

    __m512i acc = zeros;
    for (uint32_t w = 0; w < W; ++w) {
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(V[w], all_ones)));
    }
    AVX512_POPCNT_STORE8(acc, out8);
}

void famsa_cpu_lcs_avx512(
    const uint64_t* U,
    uint32_t W,
    const uint8_t* const* target_seqs,
    const uint32_t* target_lens,
    uint32_t n_targets,
    uint32_t* out_lcs)
{
    if (W == 0) {
        for (uint32_t i = 0; i < n_targets; ++i) out_lcs[i] = 0;
        return;
    }
    uint32_t i = 0;
    for (; i + 8 <= n_targets; i += 8) {
        lcs_avx512_block8(U, W, target_seqs + i, target_lens + i, out_lcs + i);
    }
    if (i < n_targets) {
        famsa_cpu_lcs_scalar(U, W, target_seqs + i, target_lens + i, n_targets - i, out_lcs + i);
    }
}

void famsa_cpu_dp_dot_row_avx512(
    const int64_t* s2_soa, uint32_t stride_j,
    const uint32_t* col1_syms, const int64_t* col1_cnts, uint32_t col1_size,
    uint32_t j_start, uint32_t j_end, int64_t* out_t)
{
    if (j_start > j_end) return;
    if (col1_size == 0) {
        for (uint32_t j = j_start; j <= j_end; ++j) out_t[j] = 0;
        return;
    }

    const int64_t* one_rows[32];
    const int64_t* mul_rows[32];
    int64_t mul_cnts[32];
    uint32_t n_one = 0;
    uint32_t n_mul = 0;
    for (uint32_t k = 0; k < col1_size; ++k) {
        const int64_t* rk = s2_soa + (size_t)col1_syms[k] * stride_j;
        int64_t ck = col1_cnts[k];
        if (ck == 1) {
            one_rows[n_one++] = rk;
        } else {
            mul_rows[n_mul] = rk;
            mul_cnts[n_mul] = ck;
            n_mul++;
        }
    }

    uint32_t j = j_start;
    for (; j + 8 <= j_end + 1; j += 8) {
        __m512i acc = _mm512_setzero_si512();
        for (uint32_t k = 0; k < n_one; ++k) {
            acc = _mm512_add_epi64(acc, _mm512_loadu_si512((const __m512i*)(one_rows[k] + j)));
        }
        for (uint32_t k = 0; k < n_mul; ++k) {
            __m512i vck = _mm512_set1_epi64(mul_cnts[k]);
            acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(_mm512_loadu_si512((const __m512i*)(mul_rows[k] + j)), vck));
        }
        _mm512_storeu_si512((__m512i*)(out_t + j), acc);
    }
    for (; j <= j_end; ++j) {
        int64_t acc = 0;
        for (uint32_t k = 0; k < n_one; ++k) acc += one_rows[k][j];
        for (uint32_t k = 0; k < n_mul; ++k) acc += mul_cnts[k] * mul_rows[k][j];
        out_t[j] = acc;
    }
}

void famsa_cpu_dp_row_seqseq_avx512(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* score_row,
    const uint8_t* seq2_syms,
    int64_t h_go, int64_t h_ge,
    int64_t v_go, int64_t v_ge,
    uint32_t j_start, uint32_t j_end,
    uint8_t* dp_row)
{
    if (j_start > j_end) return;

    __m512i prev_cd = _mm512_set1_epi64(curr_d[j_start - 1]);
    __m512i v_hprev = _mm512_set1_epi64(curr_h[j_start - 1]);
    __m512i v_hgo   = _mm512_set1_epi64(h_go);
    __m512i v_s     = _mm512_setr_epi64(h_ge, 2 * h_ge, 3 * h_ge, 4 * h_ge,
                                        5 * h_ge, 6 * h_ge, 7 * h_ge, 8 * h_ge);
    __m512i v_vgo   = _mm512_set1_epi64(v_go);
    __m512i v_vge   = _mm512_set1_epi64(v_ge);
    __m512i v_min   = _mm512_set1_epi64(INT64_MIN);
    __m512i v_idx7  = _mm512_set1_epi64(7);
    __m512i v_1     = _mm512_set1_epi64(1);
    __m512i v_2     = _mm512_set1_epi64(2);
    __m512i v_4     = _mm512_set1_epi64(4);
    __m512i v_32    = _mm512_set1_epi64(32);

    uint32_t j = j_start;
    for (; j + 8 <= j_end + 1; j += 8) {
        __m512i pd = _mm512_loadu_si512((const __m512i*)(prev_d + j - 1));
        __m512i ph = _mm512_loadu_si512((const __m512i*)(prev_h + j - 1));
        __m512i pv = _mm512_loadu_si512((const __m512i*)(prev_v + j - 1));
        __m512i vt = _mm512_set_epi64(
            score_row[seq2_syms[j + 6]], score_row[seq2_syms[j + 5]],
            score_row[seq2_syms[j + 4]], score_row[seq2_syms[j + 3]],
            score_row[seq2_syms[j + 2]], score_row[seq2_syms[j + 1]],
            score_row[seq2_syms[j]],     score_row[seq2_syms[j - 1]]);

        __mmask8 md_vh = _mm512_cmpgt_epi64_mask(pv, ph);
        __m512i best_hv = _mm512_mask_blend_epi64(md_vh, ph, pv);
        __mmask8 md_d = _mm512_cmpgt_epi64_mask(pd, best_hv);
        __m512i cd = _mm512_add_epi64(_mm512_mask_blend_epi64(md_d, best_hv, pd), vt);
        _mm512_storeu_si512((__m512i*)(curr_d + j), cd);

        __m512i vd = _mm512_add_epi64(_mm512_loadu_si512((const __m512i*)(prev_d + j)), v_vgo);
        __m512i vv = _mm512_add_epi64(_mm512_loadu_si512((const __m512i*)(prev_v + j)), v_vge);
        __mmask8 mv_d = _mm512_cmpgt_epi64_mask(vd, vv);
        _mm512_storeu_si512((__m512i*)(curr_v + j), _mm512_mask_blend_epi64(mv_d, vv, vd));

        __m512i ld = _mm512_alignr_epi64(cd, prev_cd, 7);
        prev_cd = cd;
        __m512i cand   = _mm512_sub_epi64(_mm512_add_epi64(ld, v_hgo), v_s);
        __m512i best   = _mm512_max_epi64(v_hprev, avx512_inclusive_max_i64(cand, v_min));
        __m512i prior  = _mm512_alignr_epi64(best, v_hprev, 7);
        __mmask8 m_open = _mm512_cmpgt_epi64_mask(cand, prior);
        __m512i ch_out = _mm512_add_epi64(best, v_s);
        _mm512_storeu_si512((__m512i*)(curr_h + j), ch_out);
        v_hprev = _mm512_permutexvar_epi64(v_idx7, ch_out);

        __m512i code = _mm512_maskz_mov_epi64((__mmask8)(~md_d), _mm512_mask_blend_epi64(md_vh, v_1, v_2));
        code = _mm512_or_si512(code, _mm512_maskz_mov_epi64((__mmask8)(~m_open), v_4));
        code = _mm512_or_si512(code, _mm512_maskz_mov_epi64((__mmask8)(~mv_d), v_32));
        _mm_storel_epi64((__m128i*)(dp_row + j), _mm512_cvtepi64_epi8(code));
    }

    if (j <= j_end) {
        famsa_cpu_dp_row_seqseq_scalar(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            score_row, seq2_syms, h_go, h_ge, v_go, v_ge, j, j_end, dp_row);
    }
}

void famsa_cpu_dp_row_seqprof_avx512(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* h_start,
    const int64_t* h_cont,
    const int64_t* v_start,
    const int64_t* v_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row)
{
    if (j_start > j_end) return;

    __m512i prev_cd = _mm512_set1_epi64(curr_d[j_start - 1]);
    __m512i prev_cv = _mm512_set1_epi64(curr_v[j_start - 1]);
    __m512i v_hprev = _mm512_set1_epi64(curr_h[j_start - 1]);
    __m512i v_zero  = _mm512_setzero_si512();
    __m512i v_min   = _mm512_set1_epi64(INT64_MIN);
    __m512i v_idx7  = _mm512_set1_epi64(7);
    __m512i v_1     = _mm512_set1_epi64(1);
    __m512i v_2     = _mm512_set1_epi64(2);
    __m512i v_4     = _mm512_set1_epi64(4);
    __m512i v_8     = _mm512_set1_epi64(8);
    __m512i v_16    = _mm512_set1_epi64(16);
    __m512i v_32    = _mm512_set1_epi64(32);

    uint32_t j = j_start;
    for (; j + 8 <= j_end + 1; j += 8) {
        __m512i pd = _mm512_loadu_si512((const __m512i*)(prev_d + j - 1));
        __m512i ph = _mm512_loadu_si512((const __m512i*)(prev_h + j - 1));
        __m512i pv = _mm512_loadu_si512((const __m512i*)(prev_v + j - 1));
        __m512i tv = _mm512_add_epi64(pv, _mm512_loadu_si512((const __m512i*)(gaps_p2_change + j)));

        __mmask8 md_hv = _mm512_cmpgt_epi64_mask(ph, tv);
        __m512i best_hv = _mm512_mask_blend_epi64(md_hv, tv, ph);
        __mmask8 md_d = _mm512_cmpgt_epi64_mask(pd, best_hv);
        __m512i cd = _mm512_add_epi64(
            _mm512_mask_blend_epi64(md_d, best_hv, pd),
            _mm512_loadu_si512((const __m512i*)(t_row + j)));
        _mm512_storeu_si512((__m512i*)(curr_d + j), cd);

        __m512i ud = _mm512_loadu_si512((const __m512i*)(prev_d + j));
        __m512i uh = _mm512_loadu_si512((const __m512i*)(prev_h + j));
        __m512i uv = _mm512_loadu_si512((const __m512i*)(prev_v + j));
        __mmask8 mv_dh = _mm512_cmpgt_epi64_mask(ud, uh);
        __m512i v_dh = _mm512_add_epi64(
            _mm512_mask_blend_epi64(mv_dh, uh, ud),
            _mm512_loadu_si512((const __m512i*)(v_start + j)));
        __m512i vv = _mm512_add_epi64(uv, _mm512_loadu_si512((const __m512i*)(v_cont + j)));
        __mmask8 mv_v = _mm512_cmpgt_epi64_mask(v_dh, vv);
        __m512i cv = _mm512_mask_blend_epi64(mv_v, vv, v_dh);
        _mm512_storeu_si512((__m512i*)(curr_v + j), cv);

        __m512i ld = _mm512_alignr_epi64(cd, prev_cd, 7);
        __m512i lv = _mm512_alignr_epi64(cv, prev_cv, 7);
        prev_cd = cd;
        prev_cv = cv;

        __mmask8 mh_dv = _mm512_cmpgt_epi64_mask(ld, lv);
        __m512i h_dv = _mm512_add_epi64(
            _mm512_mask_blend_epi64(mh_dv, lv, ld),
            _mm512_loadu_si512((const __m512i*)(h_start + j)));
        __m512i ch_vec = _mm512_loadu_si512((const __m512i*)(h_cont + j));
        __m512i s      = avx512_prefix_sum_i64(ch_vec, v_zero);
        __m512i cand   = _mm512_sub_epi64(h_dv, s);
        __m512i best   = _mm512_max_epi64(v_hprev, avx512_inclusive_max_i64(cand, v_min));
        __m512i prior  = _mm512_alignr_epi64(best, v_hprev, 7);
        __mmask8 m_open = _mm512_cmpgt_epi64_mask(cand, prior);
        __m512i ch_out = _mm512_add_epi64(best, s);
        _mm512_storeu_si512((__m512i*)(curr_h + j), ch_out);
        v_hprev = _mm512_permutexvar_epi64(v_idx7, ch_out);

        __m512i code = _mm512_maskz_mov_epi64((__mmask8)(~md_d), _mm512_mask_blend_epi64(md_hv, v_2, v_1));
        __m512i ch_c = _mm512_mask_blend_epi64(m_open, v_4, _mm512_maskz_mov_epi64((__mmask8)(~mh_dv), v_8));
        __m512i cv_c = _mm512_mask_blend_epi64(mv_v, v_32, _mm512_maskz_mov_epi64((__mmask8)(~mv_dh), v_16));
        code = _mm512_or_si512(_mm512_or_si512(code, ch_c), cv_c);
        _mm_storel_epi64((__m128i*)(dp_row + j), _mm512_cvtepi64_epi8(code));
    }

    if (j <= j_end) {
        famsa_cpu_dp_row_seqprof_scalar(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            t_row, gaps_p2_change, h_start, h_cont, v_start, v_cont,
            j, j_end, dp_row);
    }
}

void famsa_cpu_dp_row_profprof_avx512(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* p2_n_sym,
    const int64_t* v_gap_start,
    const int64_t* v_gap_cont,
    int64_t col1_n_non_gaps,
    int64_t row_delta_t,
    int64_t row_h_start,
    int64_t row_h_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row)
{
    if (j_start > j_end) return;

    __m512i prev_cd = _mm512_set1_epi64(curr_d[j_start - 1]);
    __m512i prev_cv = _mm512_set1_epi64(curr_v[j_start - 1]);
    __m512i v_hprev = _mm512_set1_epi64(curr_h[j_start - 1]);

    __m512i v_c1   = _mm512_set1_epi64(col1_n_non_gaps);
    __m512i v_dt   = _mm512_set1_epi64(row_delta_t);
    __m512i v_hs   = _mm512_set1_epi64(row_h_start);
    __m512i v_hc   = _mm512_set1_epi64(row_h_cont);
    __m512i v_zero = _mm512_setzero_si512();
    __m512i v_min  = _mm512_set1_epi64(INT64_MIN);
    __m512i v_idx7 = _mm512_set1_epi64(7);
    __m512i v_1    = _mm512_set1_epi64(1);
    __m512i v_2    = _mm512_set1_epi64(2);
    __m512i v_4    = _mm512_set1_epi64(4);
    __m512i v_8    = _mm512_set1_epi64(8);
    __m512i v_16   = _mm512_set1_epi64(16);
    __m512i v_32   = _mm512_set1_epi64(32);
    int has_dt = (row_delta_t != 0);

    uint32_t j = j_start;
    for (; j + 8 <= j_end + 1; j += 8) {
        __m512i n2 = _mm512_loadu_si512((const __m512i*)(p2_n_sym + j));

        __m512i pd = _mm512_loadu_si512((const __m512i*)(prev_d + j - 1));
        __m512i ph = _mm512_loadu_si512((const __m512i*)(prev_h + j - 1));
        __m512i pv = _mm512_loadu_si512((const __m512i*)(prev_v + j - 1));
        __m512i th = has_dt ? _mm512_add_epi64(ph, _mm512_mullo_epi64(v_dt, n2)) : ph;
        __m512i g2 = _mm512_loadu_si512((const __m512i*)(gaps_p2_change + j));
        __m512i tv = _mm512_add_epi64(pv, _mm512_mullo_epi64(g2, v_c1));

        __mmask8 md_hv = _mm512_cmpgt_epi64_mask(th, tv);
        __m512i best_hv = _mm512_mask_blend_epi64(md_hv, tv, th);
        __mmask8 md_d = _mm512_cmpgt_epi64_mask(pd, best_hv);
        __m512i cd = _mm512_add_epi64(
            _mm512_mask_blend_epi64(md_d, best_hv, pd),
            _mm512_loadu_si512((const __m512i*)(t_row + j)));
        _mm512_storeu_si512((__m512i*)(curr_d + j), cd);

        __m512i ud = _mm512_loadu_si512((const __m512i*)(prev_d + j));
        __m512i uh = _mm512_loadu_si512((const __m512i*)(prev_h + j));
        __m512i uv = _mm512_loadu_si512((const __m512i*)(prev_v + j));
        __mmask8 mv_dh = _mm512_cmpgt_epi64_mask(ud, uh);
        __m512i vs = _mm512_mullo_epi64(_mm512_loadu_si512((const __m512i*)(v_gap_start + j)), v_c1);
        __m512i vc = _mm512_mullo_epi64(_mm512_loadu_si512((const __m512i*)(v_gap_cont + j)), v_c1);
        __m512i v_dh = _mm512_add_epi64(_mm512_mask_blend_epi64(mv_dh, uh, ud), vs);
        __m512i vv = _mm512_add_epi64(uv, vc);
        __mmask8 mv_v = _mm512_cmpgt_epi64_mask(v_dh, vv);
        __m512i cv = _mm512_mask_blend_epi64(mv_v, vv, v_dh);
        _mm512_storeu_si512((__m512i*)(curr_v + j), cv);

        __m512i ld = _mm512_alignr_epi64(cd, prev_cd, 7);
        __m512i lv = _mm512_alignr_epi64(cv, prev_cv, 7);
        prev_cd = cd;
        prev_cv = cv;

        __mmask8 mh_dv = _mm512_cmpgt_epi64_mask(ld, lv);
        __m512i gh     = _mm512_mullo_epi64(v_hs, n2);
        __m512i ch_vec = _mm512_mullo_epi64(v_hc, n2);
        __m512i h_dv   = _mm512_add_epi64(_mm512_mask_blend_epi64(mh_dv, lv, ld), gh);
        __m512i s      = avx512_prefix_sum_i64(ch_vec, v_zero);
        __m512i cand   = _mm512_sub_epi64(h_dv, s);
        __m512i best   = _mm512_max_epi64(v_hprev, avx512_inclusive_max_i64(cand, v_min));
        __m512i prior  = _mm512_alignr_epi64(best, v_hprev, 7);
        __mmask8 m_open = _mm512_cmpgt_epi64_mask(cand, prior);
        __m512i ch_out = _mm512_add_epi64(best, s);
        _mm512_storeu_si512((__m512i*)(curr_h + j), ch_out);
        v_hprev = _mm512_permutexvar_epi64(v_idx7, ch_out);

        __m512i code = _mm512_maskz_mov_epi64((__mmask8)(~md_d), _mm512_mask_blend_epi64(md_hv, v_2, v_1));
        __m512i ch_c = _mm512_mask_blend_epi64(m_open, v_4, _mm512_maskz_mov_epi64((__mmask8)(~mh_dv), v_8));
        __m512i cv_c = _mm512_mask_blend_epi64(mv_v, v_32, _mm512_maskz_mov_epi64((__mmask8)(~mv_dh), v_16));
        code = _mm512_or_si512(_mm512_or_si512(code, ch_c), cv_c);
        _mm_storel_epi64((__m128i*)(dp_row + j), _mm512_cvtepi64_epi8(code));
    }

    if (j <= j_end) {
        famsa_cpu_dp_row_profprof_scalar(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            t_row, gaps_p2_change, p2_n_sym, v_gap_start, v_gap_cont,
            col1_n_non_gaps, row_delta_t, row_h_start, row_h_cont,
            j, j_end, dp_row);
    }
}
