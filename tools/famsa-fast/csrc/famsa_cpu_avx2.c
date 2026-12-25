#include "famsa_kernels.h"
#include <immintrin.h>
#include <stdint.h>

static inline __m256i avx2_step_word0(__m256i v, __m256i u, __m256i* out_carry) {
    __m256i t = _mm256_and_si256(v, u);
    __m256i v2 = _mm256_add_epi64(v, t);
    __m256i vt_and = _mm256_and_si256(v, t);
    __m256i vt_or  = _mm256_or_si256(v, t);
    __m256i cbits  = _mm256_or_si256(vt_and, _mm256_andnot_si256(v2, vt_or));
    *out_carry = _mm256_srli_epi64(cbits, 63);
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

static inline void avx2_popcnt_add(__m256i v, __m256i all_ones, uint32_t acc[4]) {
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i*)tmp, _mm256_xor_si256(v, all_ones));
    acc[0] += (uint32_t)__builtin_popcountll(tmp[0]);
    acc[1] += (uint32_t)__builtin_popcountll(tmp[1]);
    acc[2] += (uint32_t)__builtin_popcountll(tmp[2]);
    acc[3] += (uint32_t)__builtin_popcountll(tmp[3]);
}

#define AVX2_STEP_CHAR_W1(c0,c1,c2,c3) do { \
    __m256i _u0 = avx2_load_u4(U, 1, 0, c0, c1, c2, c3); \
    __m256i _v2 = _mm256_add_epi64(V0, _mm256_and_si256(V0, _u0)); \
    V0 = _mm256_or_si256(_v2, _mm256_andnot_si256(_u0, V0)); \
} while (0)

#define AVX2_STEP_CHAR_W2(c0,c1,c2,c3) do { \
    __m256i _c; \
    V0 = avx2_step_word0(V0, avx2_load_u4(U, 2, 0, c0, c1, c2, c3), &_c); \
    V1 = avx2_step_last (V1, avx2_load_u4(U, 2, 1, c0, c1, c2, c3), _c); \
} while (0)

#define AVX2_STEP_CHAR_W3(c0,c1,c2,c3) do { \
    __m256i _c; \
    V0 = avx2_step_word0(V0, avx2_load_u4(U, 3, 0, c0, c1, c2, c3), &_c); \
    V1 = avx2_step_word (V1, avx2_load_u4(U, 3, 1, c0, c1, c2, c3), _c, &_c); \
    V2 = avx2_step_last (V2, avx2_load_u4(U, 3, 2, c0, c1, c2, c3), _c); \
} while (0)

#define AVX2_STEP_CHAR_W4(c0,c1,c2,c3) do { \
    __m256i _c; \
    V0 = avx2_step_word0(V0, avx2_load_u4(U, 4, 0, c0, c1, c2, c3), &_c); \
    V1 = avx2_step_word (V1, avx2_load_u4(U, 4, 1, c0, c1, c2, c3), _c, &_c); \
    V2 = avx2_step_word (V2, avx2_load_u4(U, 4, 2, c0, c1, c2, c3), _c, &_c); \
    V3 = avx2_step_last (V3, avx2_load_u4(U, 4, 3, c0, c1, c2, c3), _c); \
} while (0)

#define AVX2_STEP_CHAR_W5(c0,c1,c2,c3) do { \
    __m256i _c; \
    V0 = avx2_step_word0(V0, avx2_load_u4(U, 5, 0, c0, c1, c2, c3), &_c); \
    V1 = avx2_step_word (V1, avx2_load_u4(U, 5, 1, c0, c1, c2, c3), _c, &_c); \
    V2 = avx2_step_word (V2, avx2_load_u4(U, 5, 2, c0, c1, c2, c3), _c, &_c); \
    V3 = avx2_step_word (V3, avx2_load_u4(U, 5, 3, c0, c1, c2, c3), _c, &_c); \
    V4 = avx2_step_last (V4, avx2_load_u4(U, 5, 4, c0, c1, c2, c3), _c); \
} while (0)

#define AVX2_STEP_CHAR_W6(c0,c1,c2,c3) do { \
    __m256i _c; \
    V0 = avx2_step_word0(V0, avx2_load_u4(U, 6, 0, c0, c1, c2, c3), &_c); \
    V1 = avx2_step_word (V1, avx2_load_u4(U, 6, 1, c0, c1, c2, c3), _c, &_c); \
    V2 = avx2_step_word (V2, avx2_load_u4(U, 6, 2, c0, c1, c2, c3), _c, &_c); \
    V3 = avx2_step_word (V3, avx2_load_u4(U, 6, 3, c0, c1, c2, c3), _c, &_c); \
    V4 = avx2_step_word (V4, avx2_load_u4(U, 6, 4, c0, c1, c2, c3), _c, &_c); \
    V5 = avx2_step_last (V5, avx2_load_u4(U, 6, 5, c0, c1, c2, c3), _c); \
} while (0)

#define AVX2_STEP_CHAR_W7(c0,c1,c2,c3) do { \
    __m256i _c; \
    V0 = avx2_step_word0(V0, avx2_load_u4(U, 7, 0, c0, c1, c2, c3), &_c); \
    V1 = avx2_step_word (V1, avx2_load_u4(U, 7, 1, c0, c1, c2, c3), _c, &_c); \
    V2 = avx2_step_word (V2, avx2_load_u4(U, 7, 2, c0, c1, c2, c3), _c, &_c); \
    V3 = avx2_step_word (V3, avx2_load_u4(U, 7, 3, c0, c1, c2, c3), _c, &_c); \
    V4 = avx2_step_word (V4, avx2_load_u4(U, 7, 4, c0, c1, c2, c3), _c, &_c); \
    V5 = avx2_step_word (V5, avx2_load_u4(U, 7, 5, c0, c1, c2, c3), _c, &_c); \
    V6 = avx2_step_last (V6, avx2_load_u4(U, 7, 6, c0, c1, c2, c3), _c); \
} while (0)

#define AVX2_STEP_CHAR_W8(c0,c1,c2,c3) do { \
    __m256i _c; \
    V0 = avx2_step_word0(V0, avx2_load_u4(U, 8, 0, c0, c1, c2, c3), &_c); \
    V1 = avx2_step_word (V1, avx2_load_u4(U, 8, 1, c0, c1, c2, c3), _c, &_c); \
    V2 = avx2_step_word (V2, avx2_load_u4(U, 8, 2, c0, c1, c2, c3), _c, &_c); \
    V3 = avx2_step_word (V3, avx2_load_u4(U, 8, 3, c0, c1, c2, c3), _c, &_c); \
    V4 = avx2_step_word (V4, avx2_load_u4(U, 8, 4, c0, c1, c2, c3), _c, &_c); \
    V5 = avx2_step_word (V5, avx2_load_u4(U, 8, 5, c0, c1, c2, c3), _c, &_c); \
    V6 = avx2_step_word (V6, avx2_load_u4(U, 8, 6, c0, c1, c2, c3), _c, &_c); \
    V7 = avx2_step_last (V7, avx2_load_u4(U, 8, 7, c0, c1, c2, c3), _c); \
} while (0)

#define AVX2_LOOP(STEP_MACRO) do { \
    for (uint32_t p = 0; p < min_len; ++p) { \
        STEP_MACRO(s0[p], s1[p], s2[p], s3[p]); \
    } \
    for (uint32_t p = min_len; p < max_len; ++p) { \
        STEP_MACRO(p < l0 ? s0[p] : 22, p < l1 ? s1[p] : 22, p < l2 ? s2[p] : 22, p < l3 ? s3[p] : 22); \
    } \
} while (0)

static void lcs_avx2_block4(
    const uint64_t* U, uint32_t W,
    const uint8_t* s0, uint32_t l0,
    const uint8_t* s1, uint32_t l1,
    const uint8_t* s2, uint32_t l2,
    const uint8_t* s3, uint32_t l3,
    uint32_t* out4)
{
    uint32_t min_len = l0, max_len = l0;
    if (l1 < min_len) min_len = l1;
    if (l2 < min_len) min_len = l2;
    if (l3 < min_len) min_len = l3;
    if (l1 > max_len) max_len = l1;
    if (l2 > max_len) max_len = l2;
    if (l3 > max_len) max_len = l3;

    __m256i all_ones = _mm256_set1_epi64x(-1LL);
    uint32_t acc[4] = {0, 0, 0, 0};

    switch (W) {
    case 1: {
        __m256i V0 = all_ones;
        AVX2_LOOP(AVX2_STEP_CHAR_W1);
        avx2_popcnt_add(V0, all_ones, acc);
        break;
    }
    case 2: {
        __m256i V0 = all_ones, V1 = all_ones;
        AVX2_LOOP(AVX2_STEP_CHAR_W2);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        break;
    }
    case 3: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones;
        AVX2_LOOP(AVX2_STEP_CHAR_W3);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc);
        break;
    }
    case 4: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones;
        AVX2_LOOP(AVX2_STEP_CHAR_W4);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc); avx2_popcnt_add(V3, all_ones, acc);
        break;
    }
    case 5: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones;
        AVX2_LOOP(AVX2_STEP_CHAR_W5);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc); avx2_popcnt_add(V3, all_ones, acc);
        avx2_popcnt_add(V4, all_ones, acc);
        break;
    }
    case 6: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones, V5 = all_ones;
        AVX2_LOOP(AVX2_STEP_CHAR_W6);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc); avx2_popcnt_add(V3, all_ones, acc);
        avx2_popcnt_add(V4, all_ones, acc); avx2_popcnt_add(V5, all_ones, acc);
        break;
    }
    case 7: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones, V5 = all_ones, V6 = all_ones;
        AVX2_LOOP(AVX2_STEP_CHAR_W7);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc); avx2_popcnt_add(V3, all_ones, acc);
        avx2_popcnt_add(V4, all_ones, acc); avx2_popcnt_add(V5, all_ones, acc);
        avx2_popcnt_add(V6, all_ones, acc);
        break;
    }
    case 8: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones, V5 = all_ones, V6 = all_ones, V7 = all_ones;
        AVX2_LOOP(AVX2_STEP_CHAR_W8);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc); avx2_popcnt_add(V3, all_ones, acc);
        avx2_popcnt_add(V4, all_ones, acc); avx2_popcnt_add(V5, all_ones, acc);
        avx2_popcnt_add(V6, all_ones, acc); avx2_popcnt_add(V7, all_ones, acc);
        break;
    }
    default: {
        __m256i V_stack[32];
        __m256i* V = (W <= 32) ? V_stack : (__m256i*)__builtin_alloca(W * sizeof(__m256i));
        for (uint32_t w = 0; w < W; ++w) V[w] = all_ones;
        for (uint32_t p = 0; p < max_len; ++p) {
            uint8_t c0 = p < l0 ? s0[p] : 22, c1 = p < l1 ? s1[p] : 22;
            uint8_t c2 = p < l2 ? s2[p] : 22, c3 = p < l3 ? s3[p] : 22;
            __m256i carry;
            V[0] = avx2_step_word0(V[0], avx2_load_u4(U, W, 0, c0, c1, c2, c3), &carry);
            for (uint32_t w = 1; w + 1 < W; ++w) {
                V[w] = avx2_step_word(V[w], avx2_load_u4(U, W, w, c0, c1, c2, c3), carry, &carry);
            }
            V[W - 1] = avx2_step_last(V[W - 1], avx2_load_u4(U, W, W - 1, c0, c1, c2, c3), carry);
        }
        for (uint32_t w = 0; w < W; ++w) avx2_popcnt_add(V[w], all_ones, acc);
        break;
    }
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
        lcs_avx2_block4(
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

static inline __m256i avx2_mullo_epi64(__m256i a, __m256i b) {
    __m256i a_hi = _mm256_srli_epi64(a, 32);
    __m256i b_hi = _mm256_srli_epi64(b, 32);
    __m256i lo_lo = _mm256_mul_epu32(a, b);
    __m256i lo_hi = _mm256_mul_epu32(a, b_hi);
    __m256i hi_lo = _mm256_mul_epu32(a_hi, b);
    __m256i cross = _mm256_slli_epi64(_mm256_add_epi64(lo_hi, hi_lo), 32);
    return _mm256_add_epi64(lo_lo, cross);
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
    uint32_t j = j_start;
    if (c0 == 1) {
        for (; j + 4 <= j_end + 1; j += 4) {
            _mm256_storeu_si256((__m256i*)(out_t + j), _mm256_loadu_si256((const __m256i*)(r0 + j)));
        }
        for (; j <= j_end; ++j) out_t[j] = r0[j];
    } else {
        __m256i vc0 = _mm256_set1_epi64x(c0);
        for (; j + 4 <= j_end + 1; j += 4) {
            __m256i vr = _mm256_loadu_si256((const __m256i*)(r0 + j));
            _mm256_storeu_si256((__m256i*)(out_t + j), avx2_mullo_epi64(vr, vc0));
        }
        for (; j <= j_end; ++j) out_t[j] = c0 * r0[j];
    }
    for (uint32_t k = 1; k < col1_size; ++k) {
        const int64_t* rk = s2_soa + (size_t)col1_syms[k] * stride_j;
        int64_t ck = col1_cnts[k];
        uint32_t jj = j_start;
        if (ck == 1) {
            for (; jj + 4 <= j_end + 1; jj += 4) {
                __m256i a = _mm256_loadu_si256((const __m256i*)(out_t + jj));
                __m256i b = _mm256_loadu_si256((const __m256i*)(rk + jj));
                _mm256_storeu_si256((__m256i*)(out_t + jj), _mm256_add_epi64(a, b));
            }
            for (; jj <= j_end; ++jj) out_t[jj] += rk[jj];
        } else {
            __m256i vck = _mm256_set1_epi64x(ck);
            for (; jj + 4 <= j_end + 1; jj += 4) {
                __m256i a = _mm256_loadu_si256((const __m256i*)(out_t + jj));
                __m256i b = _mm256_loadu_si256((const __m256i*)(rk + jj));
                _mm256_storeu_si256((__m256i*)(out_t + jj), _mm256_add_epi64(a, avx2_mullo_epi64(b, vck)));
            }
            for (; jj <= j_end; ++jj) out_t[jj] += ck * rk[jj];
        }
    }
}
