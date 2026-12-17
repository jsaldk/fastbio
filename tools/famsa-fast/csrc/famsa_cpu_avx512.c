#include "famsa_kernels.h"
#include <immintrin.h>
#include <stdint.h>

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
    const int64_t* r0 = s2_soa + (size_t)col1_syms[0] * stride_j;
    int64_t c0 = col1_cnts[0];
    __m512i vc0 = _mm512_set1_epi64(c0);
    uint32_t j = j_start;
    if (c0 == 1) {
        for (; j + 8 <= j_end + 1; j += 8) {
            _mm512_storeu_si512((__m512i*)(out_t + j), _mm512_loadu_si512((const __m512i*)(r0 + j)));
        }
        for (; j <= j_end; ++j) out_t[j] = r0[j];
    } else {
        for (; j + 8 <= j_end + 1; j += 8) {
            __m512i vr = _mm512_loadu_si512((const __m512i*)(r0 + j));
            _mm512_storeu_si512((__m512i*)(out_t + j), _mm512_mullo_epi64(vr, vc0));
        }
        for (; j <= j_end; ++j) out_t[j] = c0 * r0[j];
    }
    for (uint32_t k = 1; k < col1_size; ++k) {
        const int64_t* rk = s2_soa + (size_t)col1_syms[k] * stride_j;
        int64_t ck = col1_cnts[k];
        __m512i vck = _mm512_set1_epi64(ck);
        uint32_t jj = j_start;
        if (ck == 1) {
            for (; jj + 8 <= j_end + 1; jj += 8) {
                __m512i acc = _mm512_loadu_si512((const __m512i*)(out_t + jj));
                __m512i vr  = _mm512_loadu_si512((const __m512i*)(rk + jj));
                _mm512_storeu_si512((__m512i*)(out_t + jj), _mm512_add_epi64(acc, vr));
            }
            for (; jj <= j_end; ++jj) out_t[jj] += rk[jj];
        } else {
            for (; jj + 8 <= j_end + 1; jj += 8) {
                __m512i acc = _mm512_loadu_si512((const __m512i*)(out_t + jj));
                __m512i vr  = _mm512_loadu_si512((const __m512i*)(rk + jj));
                _mm512_storeu_si512((__m512i*)(out_t + jj), _mm512_add_epi64(acc, _mm512_mullo_epi64(vr, vck)));
            }
            for (; jj <= j_end; ++jj) out_t[jj] += ck * rk[jj];
        }
    }
}
