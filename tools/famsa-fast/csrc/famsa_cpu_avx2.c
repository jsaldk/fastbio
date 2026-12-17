#include "famsa_kernels.h"
#include <immintrin.h>
#include <stdint.h>

static inline __m256i avx2_step_word0(__m256i v, __m256i u, __m256i* out_carry) {
    __m256i t = _mm256_and_si256(v, u);
    __m256i v2 = _mm256_add_epi64(v, t);
    // carry-out of v + t: MSB of (v & t) | ((v | t) & ~v2)
    __m256i vt_and = _mm256_and_si256(v, t);
    __m256i vt_or  = _mm256_or_si256(v, t);
    __m256i cbits  = _mm256_or_si256(vt_and, _mm256_andnot_si256(v2, vt_or));
    *out_carry = _mm256_srli_epi64(cbits, 63);
    // v_next = v2 | (v & ~u)
    return _mm256_or_si256(v2, _mm256_andnot_si256(u, v));
}

static inline __m256i avx2_step_word(__m256i v, __m256i u, __m256i carry, __m256i* out_carry) {
    __m256i t = _mm256_and_si256(v, u);
    __m256i s1 = _mm256_add_epi64(v, t);
    __m256i v2 = _mm256_add_epi64(s1, carry);
    __m256i vt_and = _mm256_and_si256(v, t);
    __m256i vt_or  = _mm256_or_si256(v, t);
    __m256i cbits  = _mm256_or_si256(vt_and, _mm256_andnot_si256(v2, vt_or));
    *out_carry = _mm256_srli_epi64(cbits, 63);
    return _mm256_or_si256(v2, _mm256_andnot_si256(u, v));
}

static inline __m256i avx2_step_last(__m256i v, __m256i u, __m256i carry) {
    __m256i t = _mm256_and_si256(v, u);
    __m256i s1 = _mm256_add_epi64(v, t);
    __m256i v2 = _mm256_add_epi64(s1, carry);
    return _mm256_or_si256(v2, _mm256_andnot_si256(u, v));
}

static inline __m256i avx2_load_u4(const uint64_t* U, uint32_t W, uint32_t w,
                                   uint8_t c0, uint8_t c1, uint8_t c2, uint8_t c3) {
    return _mm256_set_epi64x(
        (long long)U[(size_t)c3 * W + w],
        (long long)U[(size_t)c2 * W + w],
        (long long)U[(size_t)c1 * W + w],
        (long long)U[(size_t)c0 * W + w]
    );
}

#define AVX2_BODY_W1 \
    do { \
        __m256i u0 = avx2_load_u4(U, 1, 0, c0, c1, c2, c3); \
        __m256i t0 = _mm256_and_si256(V0, u0); \
        __m256i v2 = _mm256_add_epi64(V0, t0); \
        V0 = _mm256_or_si256(v2, _mm256_andnot_si256(u0, V0)); \
    } while (0)

static void lcs_avx2_block4_general(
    const uint64_t* U, uint32_t W,
    const uint8_t* s0, uint32_t l0,
    const uint8_t* s1, uint32_t l1,
    const uint8_t* s2, uint32_t l2,
    const uint8_t* s3, uint32_t l3,
    uint32_t* out4)
{
    uint32_t min_len = l0;
    if (l1 < min_len) min_len = l1;
    if (l2 < min_len) min_len = l2;
    if (l3 < min_len) min_len = l3;
    uint32_t max_len = l0;
    if (l1 > max_len) max_len = l1;
    if (l2 > max_len) max_len = l2;
    if (l3 > max_len) max_len = l3;

    __m256i all_ones = _mm256_set1_epi64x(-1LL);

    if (W == 1) {
        __m256i V0 = all_ones;
        for (uint32_t p = 0; p < min_len; ++p) {
            uint8_t c0 = s0[p], c1 = s1[p], c2 = s2[p], c3 = s3[p];
            AVX2_BODY_W1;
        }
        for (uint32_t p = min_len; p < max_len; ++p) {
            uint8_t c0 = (p < l0) ? s0[p] : 22;
            uint8_t c1 = (p < l1) ? s1[p] : 22;
            uint8_t c2 = (p < l2) ? s2[p] : 22;
            uint8_t c3 = (p < l3) ? s3[p] : 22;
            AVX2_BODY_W1;
        }
        uint64_t tmp[4];
        _mm256_storeu_si256((__m256i*)tmp, _mm256_xor_si256(V0, all_ones));
        for (int k = 0; k < 4; ++k) out4[k] = (uint32_t)__builtin_popcountll(tmp[k]);
        return;
    }

    __m256i V_stack[32];
    __m256i* V = (W <= 32) ? V_stack : (__m256i*)__builtin_alloca(W * sizeof(__m256i));
    for (uint32_t w = 0; w < W; ++w) V[w] = all_ones;

    for (uint32_t p = 0; p < max_len; ++p) {
        uint8_t c0 = (p < l0) ? s0[p] : 22;
        uint8_t c1 = (p < l1) ? s1[p] : 22;
        uint8_t c2 = (p < l2) ? s2[p] : 22;
        uint8_t c3 = (p < l3) ? s3[p] : 22;
        __m256i carry;
        V[0] = avx2_step_word0(V[0], avx2_load_u4(U, W, 0, c0, c1, c2, c3), &carry);
        for (uint32_t w = 1; w + 1 < W; ++w) {
            V[w] = avx2_step_word(V[w], avx2_load_u4(U, W, w, c0, c1, c2, c3), carry, &carry);
        }
        V[W - 1] = avx2_step_last(V[W - 1], avx2_load_u4(U, W, W - 1, c0, c1, c2, c3), carry);
    }

    uint32_t acc[4] = {0, 0, 0, 0};
    for (uint32_t w = 0; w < W; ++w) {
        uint64_t tmp[4];
        _mm256_storeu_si256((__m256i*)tmp, _mm256_xor_si256(V[w], all_ones));
        acc[0] += (uint32_t)__builtin_popcountll(tmp[0]);
        acc[1] += (uint32_t)__builtin_popcountll(tmp[1]);
        acc[2] += (uint32_t)__builtin_popcountll(tmp[2]);
        acc[3] += (uint32_t)__builtin_popcountll(tmp[3]);
    }
    for (int k = 0; k < 4; ++k) out4[k] = acc[k];
}

void famsa_cpu_lcs_avx2(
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
    for (; i + 4 <= n_targets; i += 4) {
        lcs_avx2_block4_general(
            U, W,
            target_seqs[i + 0], target_lens[i + 0],
            target_seqs[i + 1], target_lens[i + 1],
            target_seqs[i + 2], target_lens[i + 2],
            target_seqs[i + 3], target_lens[i + 3],
            out_lcs + i);
    }
    if (i < n_targets) {
        famsa_cpu_lcs_scalar(U, W, target_seqs + i, target_lens + i, n_targets - i, out_lcs + i);
    }
}

void famsa_cpu_dp_dot_row_avx2(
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
    if (c0 == 1) {
        uint32_t j = j_start;
        for (; j + 4 <= j_end + 1; j += 4) {
            _mm256_storeu_si256((__m256i*)(out_t + j), _mm256_loadu_si256((const __m256i*)(r0 + j)));
        }
        for (; j <= j_end; ++j) out_t[j] = r0[j];
    } else {
        for (uint32_t j = j_start; j <= j_end; ++j) out_t[j] = c0 * r0[j];
    }
    for (uint32_t k = 1; k < col1_size; ++k) {
        const int64_t* rk = s2_soa + (size_t)col1_syms[k] * stride_j;
        int64_t ck = col1_cnts[k];
        if (ck == 1) {
            uint32_t j = j_start;
            for (; j + 4 <= j_end + 1; j += 4) {
                __m256i a = _mm256_loadu_si256((const __m256i*)(out_t + j));
                __m256i b = _mm256_loadu_si256((const __m256i*)(rk + j));
                _mm256_storeu_si256((__m256i*)(out_t + j), _mm256_add_epi64(a, b));
            }
            for (; j <= j_end; ++j) out_t[j] += rk[j];
        } else {
            for (uint32_t j = j_start; j <= j_end; ++j) out_t[j] += ck * rk[j];
        }
    }
}
