#include "famsa_kernels.h"
#include <immintrin.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

static inline __m256i avx2_step_word0(__m256i v, __m256i u, __m256i* out_carry) {
    __m256i t = _mm256_and_si256(v, u);
    __m256i v2 = _mm256_add_epi64(v, t);
    // Since t = v & u <= v bit-by-bit, carry_out(v + t) = MSB(t | (v & ~v2)).
    __m256i cbits = _mm256_or_si256(t, _mm256_andnot_si256(v2, v));
    *out_carry = _mm256_srli_epi64(cbits, 63);
    return _mm256_or_si256(v2, _mm256_andnot_si256(u, v));
}

static inline __m256i avx2_step_word(__m256i v, __m256i u, __m256i carry, __m256i* out_carry) {
    __m256i t = _mm256_and_si256(v, u);
    __m256i s1 = _mm256_add_epi64(v, t);
    __m256i v2 = _mm256_add_epi64(s1, carry);
    __m256i cbits = _mm256_or_si256(t, _mm256_andnot_si256(v2, v));
    *out_carry = _mm256_srli_epi64(cbits, 63);
    return _mm256_or_si256(v2, _mm256_andnot_si256(u, v));
}

static inline __m256i avx2_step_last(__m256i v, __m256i u, __m256i carry) {
    __m256i t = _mm256_and_si256(v, u);
    __m256i s1 = _mm256_add_epi64(v, t);
    __m256i v2 = _mm256_add_epi64(s1, carry);
    return _mm256_or_si256(v2, _mm256_andnot_si256(u, v));
}

static inline __m256i avx2_load_pm(const __m128i* p01, const __m128i* p23, uint32_t w) {
    __m128i lo = _mm_loadu_si128(p01 + w);
    __m128i hi = _mm_loadu_si128(p23 + w);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline __m256i avx2_load_u4_ptrs(
    const uint64_t* u0, const uint64_t* u1,
    const uint64_t* u2, const uint64_t* u3, uint32_t w)
{
    __m128i lo = _mm_unpacklo_epi64(
        _mm_loadl_epi64((const __m128i*)(u0 + w)),
        _mm_loadl_epi64((const __m128i*)(u1 + w)));
    __m128i hi = _mm_unpacklo_epi64(
        _mm_loadl_epi64((const __m128i*)(u2 + w)),
        _mm_loadl_epi64((const __m128i*)(u3 + w)));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline void avx2_popcnt_add(__m256i v, __m256i all_ones, uint32_t acc[4]) {
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i*)tmp, _mm256_xor_si256(v, all_ones));
    acc[0] += (uint32_t)__builtin_popcountll(tmp[0]);
    acc[1] += (uint32_t)__builtin_popcountll(tmp[1]);
    acc[2] += (uint32_t)__builtin_popcountll(tmp[2]);
    acc[3] += (uint32_t)__builtin_popcountll(tmp[3]);
}

#define U4_PTRS(W_CONST, c0, c1, c2, c3) \
    const uint64_t* _u0 = U + (size_t)(c0) * (W_CONST); \
    const uint64_t* _u1 = U + (size_t)(c1) * (W_CONST); \
    const uint64_t* _u2 = U + (size_t)(c2) * (W_CONST); \
    const uint64_t* _u3 = U + (size_t)(c3) * (W_CONST)

#define AVX2_STEP_W1(V, c0, c1, c2, c3) do { \
    U4_PTRS(1u, c0, c1, c2, c3); \
    __m256i _m0 = avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0); \
    __m256i _v2 = _mm256_add_epi64(V##0, _mm256_and_si256(V##0, _m0)); \
    V##0 = _mm256_or_si256(_v2, _mm256_andnot_si256(_m0, V##0)); \
} while (0)

#define AVX2_STEP_W2(V, c0, c1, c2, c3) do { \
    U4_PTRS(2u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0), &_c); \
    V##1 = avx2_step_last (V##1, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 1), _c); \
} while (0)

#define AVX2_STEP_W3(V, c0, c1, c2, c3) do { \
    U4_PTRS(3u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0), &_c); \
    V##1 = avx2_step_word (V##1, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 1), _c, &_c); \
    V##2 = avx2_step_last (V##2, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 2), _c); \
} while (0)

#define AVX2_STEP_W4(V, c0, c1, c2, c3) do { \
    U4_PTRS(4u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0), &_c); \
    V##1 = avx2_step_word (V##1, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 1), _c, &_c); \
    V##2 = avx2_step_word (V##2, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 2), _c, &_c); \
    V##3 = avx2_step_last (V##3, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 3), _c); \
} while (0)

#define AVX2_STEP_W5(V, c0, c1, c2, c3) do { \
    U4_PTRS(5u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0), &_c); \
    V##1 = avx2_step_word (V##1, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 1), _c, &_c); \
    V##2 = avx2_step_word (V##2, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 2), _c, &_c); \
    V##3 = avx2_step_word (V##3, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 3), _c, &_c); \
    V##4 = avx2_step_last (V##4, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 4), _c); \
} while (0)

#define AVX2_STEP_W6(V, c0, c1, c2, c3) do { \
    U4_PTRS(6u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0), &_c); \
    V##1 = avx2_step_word (V##1, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 1), _c, &_c); \
    V##2 = avx2_step_word (V##2, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 2), _c, &_c); \
    V##3 = avx2_step_word (V##3, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 3), _c, &_c); \
    V##4 = avx2_step_word (V##4, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 4), _c, &_c); \
    V##5 = avx2_step_last (V##5, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 5), _c); \
} while (0)

#define AVX2_STEP_W7(V, c0, c1, c2, c3) do { \
    U4_PTRS(7u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0), &_c); \
    V##1 = avx2_step_word (V##1, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 1), _c, &_c); \
    V##2 = avx2_step_word (V##2, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 2), _c, &_c); \
    V##3 = avx2_step_word (V##3, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 3), _c, &_c); \
    V##4 = avx2_step_word (V##4, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 4), _c, &_c); \
    V##5 = avx2_step_word (V##5, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 5), _c, &_c); \
    V##6 = avx2_step_last (V##6, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 6), _c); \
} while (0)

#define AVX2_STEP_W8(V, c0, c1, c2, c3) do { \
    U4_PTRS(8u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0), &_c); \
    V##1 = avx2_step_word (V##1, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 1), _c, &_c); \
    V##2 = avx2_step_word (V##2, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 2), _c, &_c); \
    V##3 = avx2_step_word (V##3, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 3), _c, &_c); \
    V##4 = avx2_step_word (V##4, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 4), _c, &_c); \
    V##5 = avx2_step_word (V##5, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 5), _c, &_c); \
    V##6 = avx2_step_word (V##6, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 6), _c, &_c); \
    V##7 = avx2_step_last (V##7, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 7), _c); \
} while (0)

#define AVX2_STEP_W9(V, c0, c1, c2, c3) do { \
    U4_PTRS(9u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0), &_c); \
    V##1 = avx2_step_word (V##1, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 1), _c, &_c); \
    V##2 = avx2_step_word (V##2, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 2), _c, &_c); \
    V##3 = avx2_step_word (V##3, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 3), _c, &_c); \
    V##4 = avx2_step_word (V##4, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 4), _c, &_c); \
    V##5 = avx2_step_word (V##5, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 5), _c, &_c); \
    V##6 = avx2_step_word (V##6, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 6), _c, &_c); \
    V##7 = avx2_step_word (V##7, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 7), _c, &_c); \
    V##8 = avx2_step_last (V##8, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 8), _c); \
} while (0)

#define AVX2_STEP_W10(V, c0, c1, c2, c3) do { \
    U4_PTRS(10u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0), &_c); \
    V##1 = avx2_step_word (V##1, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 1), _c, &_c); \
    V##2 = avx2_step_word (V##2, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 2), _c, &_c); \
    V##3 = avx2_step_word (V##3, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 3), _c, &_c); \
    V##4 = avx2_step_word (V##4, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 4), _c, &_c); \
    V##5 = avx2_step_word (V##5, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 5), _c, &_c); \
    V##6 = avx2_step_word (V##6, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 6), _c, &_c); \
    V##7 = avx2_step_word (V##7, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 7), _c, &_c); \
    V##8 = avx2_step_word (V##8, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 8), _c, &_c); \
    V##9 = avx2_step_last (V##9, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 9), _c); \
} while (0)

#define AVX2_STEP_W11(V, c0, c1, c2, c3) do { \
    U4_PTRS(11u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0  = avx2_step_word0(V##0,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0), &_c); \
    V##1  = avx2_step_word (V##1,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 1), _c, &_c); \
    V##2  = avx2_step_word (V##2,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 2), _c, &_c); \
    V##3  = avx2_step_word (V##3,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 3), _c, &_c); \
    V##4  = avx2_step_word (V##4,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 4), _c, &_c); \
    V##5  = avx2_step_word (V##5,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 5), _c, &_c); \
    V##6  = avx2_step_word (V##6,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 6), _c, &_c); \
    V##7  = avx2_step_word (V##7,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 7), _c, &_c); \
    V##8  = avx2_step_word (V##8,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 8), _c, &_c); \
    V##9  = avx2_step_word (V##9,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 9), _c, &_c); \
    V##10 = avx2_step_last (V##10, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 10), _c); \
} while (0)

#define AVX2_STEP_W12(V, c0, c1, c2, c3) do { \
    U4_PTRS(12u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0  = avx2_step_word0(V##0,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 0), &_c); \
    V##1  = avx2_step_word (V##1,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 1), _c, &_c); \
    V##2  = avx2_step_word (V##2,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 2), _c, &_c); \
    V##3  = avx2_step_word (V##3,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 3), _c, &_c); \
    V##4  = avx2_step_word (V##4,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 4), _c, &_c); \
    V##5  = avx2_step_word (V##5,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 5), _c, &_c); \
    V##6  = avx2_step_word (V##6,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 6), _c, &_c); \
    V##7  = avx2_step_word (V##7,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 7), _c, &_c); \
    V##8  = avx2_step_word (V##8,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 8), _c, &_c); \
    V##9  = avx2_step_word (V##9,  avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 9), _c, &_c); \
    V##10 = avx2_step_word (V##10, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 10), _c, &_c); \
    V##11 = avx2_step_last (V##11, avx2_load_u4_ptrs(_u0, _u1, _u2, _u3, 11), _c); \
} while (0)

#define AVX2_LOOP4(STEP_MACRO) do { \
    for (uint32_t p = 0; p < min_len; ++p) { \
        STEP_MACRO(V, s0[p], s1[p], s2[p], s3[p]); \
    } \
    for (uint32_t p = min_len; p < max_len; ++p) { \
        STEP_MACRO(V, p < l0 ? s0[p] : 22, p < l1 ? s1[p] : 22, p < l2 ? s2[p] : 22, p < l3 ? s3[p] : 22); \
    } \
} while (0)

#define AVX2_LOOP8(STEP_MACRO) do { \
    for (uint32_t p = 0; p < min_len; ++p) { \
        STEP_MACRO(A, s0[p], s1[p], s2[p], s3[p]); \
        STEP_MACRO(B, s4[p], s5[p], s6[p], s7[p]); \
    } \
    for (uint32_t p = min_len; p < max_len; ++p) { \
        STEP_MACRO(A, p < l0 ? s0[p] : 22, p < l1 ? s1[p] : 22, p < l2 ? s2[p] : 22, p < l3 ? s3[p] : 22); \
        STEP_MACRO(B, p < l4 ? s4[p] : 22, p < l5 ? s5[p] : 22, p < l6 ? s6[p] : 22, p < l7 ? s7[p] : 22); \
    } \
} while (0)

static void lcs_avx2_block8(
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

    __m256i all_ones = _mm256_set1_epi64x(-1LL);
    uint32_t accA[4] = {0, 0, 0, 0};
    uint32_t accB[4] = {0, 0, 0, 0};

    switch (W) {
    case 1: {
        __m256i A0 = all_ones, B0 = all_ones;
        AVX2_LOOP8(AVX2_STEP_W1);
        avx2_popcnt_add(A0, all_ones, accA); avx2_popcnt_add(B0, all_ones, accB);
        break;
    }
    case 2: {
        __m256i A0 = all_ones, A1 = all_ones, B0 = all_ones, B1 = all_ones;
        AVX2_LOOP8(AVX2_STEP_W2);
        avx2_popcnt_add(A0, all_ones, accA); avx2_popcnt_add(A1, all_ones, accA);
        avx2_popcnt_add(B0, all_ones, accB); avx2_popcnt_add(B1, all_ones, accB);
        break;
    }
    case 3: {
        __m256i A0 = all_ones, A1 = all_ones, A2 = all_ones;
        __m256i B0 = all_ones, B1 = all_ones, B2 = all_ones;
        AVX2_LOOP8(AVX2_STEP_W3);
        avx2_popcnt_add(A0, all_ones, accA); avx2_popcnt_add(A1, all_ones, accA); avx2_popcnt_add(A2, all_ones, accA);
        avx2_popcnt_add(B0, all_ones, accB); avx2_popcnt_add(B1, all_ones, accB); avx2_popcnt_add(B2, all_ones, accB);
        break;
    }
    default: { // W == 4
        __m256i A0 = all_ones, A1 = all_ones, A2 = all_ones, A3 = all_ones;
        __m256i B0 = all_ones, B1 = all_ones, B2 = all_ones, B3 = all_ones;
        AVX2_LOOP8(AVX2_STEP_W4);
        avx2_popcnt_add(A0, all_ones, accA); avx2_popcnt_add(A1, all_ones, accA);
        avx2_popcnt_add(A2, all_ones, accA); avx2_popcnt_add(A3, all_ones, accA);
        avx2_popcnt_add(B0, all_ones, accB); avx2_popcnt_add(B1, all_ones, accB);
        avx2_popcnt_add(B2, all_ones, accB); avx2_popcnt_add(B3, all_ones, accB);
        break;
    }
    }
    for (int k = 0; k < 4; ++k) {
        out8[k]     = accA[k];
        out8[k + 4] = accB[k];
    }
}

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
        AVX2_LOOP4(AVX2_STEP_W1);
        avx2_popcnt_add(V0, all_ones, acc);
        break;
    }
    case 2: {
        __m256i V0 = all_ones, V1 = all_ones;
        AVX2_LOOP4(AVX2_STEP_W2);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        break;
    }
    case 3: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones;
        AVX2_LOOP4(AVX2_STEP_W3);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc);
        break;
    }
    case 4: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones;
        AVX2_LOOP4(AVX2_STEP_W4);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc); avx2_popcnt_add(V3, all_ones, acc);
        break;
    }
    case 5: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones;
        AVX2_LOOP4(AVX2_STEP_W5);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc); avx2_popcnt_add(V3, all_ones, acc);
        avx2_popcnt_add(V4, all_ones, acc);
        break;
    }
    case 6: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones, V5 = all_ones;
        AVX2_LOOP4(AVX2_STEP_W6);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc); avx2_popcnt_add(V3, all_ones, acc);
        avx2_popcnt_add(V4, all_ones, acc); avx2_popcnt_add(V5, all_ones, acc);
        break;
    }
    case 7: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones, V5 = all_ones, V6 = all_ones;
        AVX2_LOOP4(AVX2_STEP_W7);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc); avx2_popcnt_add(V3, all_ones, acc);
        avx2_popcnt_add(V4, all_ones, acc); avx2_popcnt_add(V5, all_ones, acc);
        avx2_popcnt_add(V6, all_ones, acc);
        break;
    }
    case 8: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones, V5 = all_ones, V6 = all_ones, V7 = all_ones;
        AVX2_LOOP4(AVX2_STEP_W8);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc); avx2_popcnt_add(V3, all_ones, acc);
        avx2_popcnt_add(V4, all_ones, acc); avx2_popcnt_add(V5, all_ones, acc);
        avx2_popcnt_add(V6, all_ones, acc); avx2_popcnt_add(V7, all_ones, acc);
        break;
    }
    case 9: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones;
        __m256i V5 = all_ones, V6 = all_ones, V7 = all_ones, V8 = all_ones;
        AVX2_LOOP4(AVX2_STEP_W9);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc); avx2_popcnt_add(V2, all_ones, acc);
        avx2_popcnt_add(V3, all_ones, acc); avx2_popcnt_add(V4, all_ones, acc); avx2_popcnt_add(V5, all_ones, acc);
        avx2_popcnt_add(V6, all_ones, acc); avx2_popcnt_add(V7, all_ones, acc); avx2_popcnt_add(V8, all_ones, acc);
        break;
    }
    case 10: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones;
        __m256i V5 = all_ones, V6 = all_ones, V7 = all_ones, V8 = all_ones, V9 = all_ones;
        AVX2_LOOP4(AVX2_STEP_W10);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc); avx2_popcnt_add(V2, all_ones, acc);
        avx2_popcnt_add(V3, all_ones, acc); avx2_popcnt_add(V4, all_ones, acc); avx2_popcnt_add(V5, all_ones, acc);
        avx2_popcnt_add(V6, all_ones, acc); avx2_popcnt_add(V7, all_ones, acc); avx2_popcnt_add(V8, all_ones, acc);
        avx2_popcnt_add(V9, all_ones, acc);
        break;
    }
    case 11: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones, V5 = all_ones;
        __m256i V6 = all_ones, V7 = all_ones, V8 = all_ones, V9 = all_ones, V10 = all_ones;
        AVX2_LOOP4(AVX2_STEP_W11);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc); avx2_popcnt_add(V2, all_ones, acc);
        avx2_popcnt_add(V3, all_ones, acc); avx2_popcnt_add(V4, all_ones, acc); avx2_popcnt_add(V5, all_ones, acc);
        avx2_popcnt_add(V6, all_ones, acc); avx2_popcnt_add(V7, all_ones, acc); avx2_popcnt_add(V8, all_ones, acc);
        avx2_popcnt_add(V9, all_ones, acc); avx2_popcnt_add(V10, all_ones, acc);
        break;
    }
    case 12: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones, V4 = all_ones, V5 = all_ones;
        __m256i V6 = all_ones, V7 = all_ones, V8 = all_ones, V9 = all_ones, V10 = all_ones, V11 = all_ones;
        AVX2_LOOP4(AVX2_STEP_W12);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc); avx2_popcnt_add(V2, all_ones, acc);
        avx2_popcnt_add(V3, all_ones, acc); avx2_popcnt_add(V4, all_ones, acc); avx2_popcnt_add(V5, all_ones, acc);
        avx2_popcnt_add(V6, all_ones, acc); avx2_popcnt_add(V7, all_ones, acc); avx2_popcnt_add(V8, all_ones, acc);
        avx2_popcnt_add(V9, all_ones, acc); avx2_popcnt_add(V10, all_ones, acc); avx2_popcnt_add(V11, all_ones, acc);
        break;
    }
    default: {
        __m256i V_stack[32];
        __m256i* V = (W <= 32) ? V_stack : (__m256i*)__builtin_alloca(W * sizeof(__m256i));
        for (uint32_t w = 0; w < W; ++w) V[w] = all_ones;
        for (uint32_t p = 0; p < min_len; ++p) {
            const uint64_t* u0 = U + (size_t)s0[p] * W;
            const uint64_t* u1 = U + (size_t)s1[p] * W;
            const uint64_t* u2 = U + (size_t)s2[p] * W;
            const uint64_t* u3 = U + (size_t)s3[p] * W;
            __m256i carry;
            V[0] = avx2_step_word0(V[0], avx2_load_u4_ptrs(u0, u1, u2, u3, 0), &carry);
            for (uint32_t w = 1; w + 1 < W; ++w) {
                V[w] = avx2_step_word(V[w], avx2_load_u4_ptrs(u0, u1, u2, u3, w), carry, &carry);
            }
            V[W - 1] = avx2_step_last(V[W - 1], avx2_load_u4_ptrs(u0, u1, u2, u3, W - 1), carry);
        }
        for (uint32_t p = min_len; p < max_len; ++p) {
            uint8_t c0 = p < l0 ? s0[p] : 22, c1 = p < l1 ? s1[p] : 22;
            uint8_t c2 = p < l2 ? s2[p] : 22, c3 = p < l3 ? s3[p] : 22;
            const uint64_t* u0 = U + (size_t)c0 * W;
            const uint64_t* u1 = U + (size_t)c1 * W;
            const uint64_t* u2 = U + (size_t)c2 * W;
            const uint64_t* u3 = U + (size_t)c3 * W;
            __m256i carry;
            V[0] = avx2_step_word0(V[0], avx2_load_u4_ptrs(u0, u1, u2, u3, 0), &carry);
            for (uint32_t w = 1; w + 1 < W; ++w) {
                V[w] = avx2_step_word(V[w], avx2_load_u4_ptrs(u0, u1, u2, u3, w), carry, &carry);
            }
            V[W - 1] = avx2_step_last(V[W - 1], avx2_load_u4_ptrs(u0, u1, u2, u3, W - 1), carry);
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
    if (W <= 4) {
        for (; i + 8 <= n_targets; i += 8) {
            lcs_avx2_block8(U, W, target_seqs + i, target_lens + i, out_lcs + i);
        }
    }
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

void famsa_cpu_build_pair_masks_u128_avx2(
    const uint64_t* U,
    uint32_t W,
    uint64_t* out_pair_u)
{
    __m128i* P = (__m128i*)out_pair_u;
    switch (W) {
    case 1:
        for (uint32_t c0 = 0; c0 < 24; ++c0) {
            __m128i v0 = _mm_loadl_epi64((const __m128i*)(U + c0));
            __m128i* dst = P + (size_t)c0 * 24;
            for (uint32_t c1 = 0; c1 < 24; ++c1) {
                __m128i v1 = _mm_loadl_epi64((const __m128i*)(U + c1));
                _mm_storeu_si128(dst + c1, _mm_unpacklo_epi64(v0, v1));
            }
        }
        break;
    case 2:
        for (uint32_t c0 = 0; c0 < 24; ++c0) {
            __m128i v0 = _mm_loadu_si128((const __m128i*)(U + (size_t)c0 * 2));
            __m128i* dst = P + (size_t)c0 * 24 * 2;
            for (uint32_t c1 = 0; c1 < 24; ++c1) {
                __m128i v1 = _mm_loadu_si128((const __m128i*)(U + (size_t)c1 * 2));
                _mm_storeu_si128(dst + (size_t)c1 * 2 + 0, _mm_unpacklo_epi64(v0, v1));
                _mm_storeu_si128(dst + (size_t)c1 * 2 + 1, _mm_unpackhi_epi64(v0, v1));
            }
        }
        break;
    case 3:
        for (uint32_t c0 = 0; c0 < 24; ++c0) {
            const uint64_t* u0 = U + (size_t)c0 * 3;
            __m128i v0a = _mm_loadu_si128((const __m128i*)u0);
            __m128i v0b = _mm_loadl_epi64((const __m128i*)(u0 + 2));
            __m128i* dst = P + (size_t)c0 * 24 * 3;
            for (uint32_t c1 = 0; c1 < 24; ++c1) {
                const uint64_t* u1 = U + (size_t)c1 * 3;
                __m128i v1a = _mm_loadu_si128((const __m128i*)u1);
                __m128i v1b = _mm_loadl_epi64((const __m128i*)(u1 + 2));
                _mm_storeu_si128(dst + (size_t)c1 * 3 + 0, _mm_unpacklo_epi64(v0a, v1a));
                _mm_storeu_si128(dst + (size_t)c1 * 3 + 1, _mm_unpackhi_epi64(v0a, v1a));
                _mm_storeu_si128(dst + (size_t)c1 * 3 + 2, _mm_unpacklo_epi64(v0b, v1b));
            }
        }
        break;
    case 4:
        for (uint32_t c0 = 0; c0 < 24; ++c0) {
            const uint64_t* u0 = U + (size_t)c0 * 4;
            __m128i v0a = _mm_loadu_si128((const __m128i*)u0);
            __m128i v0b = _mm_loadu_si128((const __m128i*)(u0 + 2));
            __m128i* dst = P + (size_t)c0 * 24 * 4;
            for (uint32_t c1 = 0; c1 < 24; ++c1) {
                const uint64_t* u1 = U + (size_t)c1 * 4;
                __m128i v1a = _mm_loadu_si128((const __m128i*)u1);
                __m128i v1b = _mm_loadu_si128((const __m128i*)(u1 + 2));
                _mm_storeu_si128(dst + (size_t)c1 * 4 + 0, _mm_unpacklo_epi64(v0a, v1a));
                _mm_storeu_si128(dst + (size_t)c1 * 4 + 1, _mm_unpackhi_epi64(v0a, v1a));
                _mm_storeu_si128(dst + (size_t)c1 * 4 + 2, _mm_unpacklo_epi64(v0b, v1b));
                _mm_storeu_si128(dst + (size_t)c1 * 4 + 3, _mm_unpackhi_epi64(v0b, v1b));
            }
        }
        break;
    default:
        for (uint32_t c0 = 0; c0 < 24; ++c0) {
            const uint64_t* u0 = U + (size_t)c0 * W;
            for (uint32_t c1 = 0; c1 < 24; ++c1) {
                const uint64_t* u1 = U + (size_t)c1 * W;
                uint64_t* dst = out_pair_u + ((size_t)(c0 * 24 + c1) * W) * 2;
                for (uint32_t w = 0; w < W; ++w) {
                    dst[2 * w]     = u0[w];
                    dst[2 * w + 1] = u1[w];
                }
            }
        }
        break;
    }
}

#define PM_PTRS(W_CONST, c0, c1, c2, c3) \
    const __m128i* _p01 = P + (size_t)((uint32_t)(c0) * 24u + (uint32_t)(c1)) * (W_CONST); \
    const __m128i* _p23 = P + (size_t)((uint32_t)(c2) * 24u + (uint32_t)(c3)) * (W_CONST)

#define PM_STEP_W1(V, c0, c1, c2, c3) do { \
    PM_PTRS(1u, c0, c1, c2, c3); \
    __m256i _u0 = avx2_load_pm(_p01, _p23, 0); \
    __m256i _v2 = _mm256_add_epi64(V##0, _mm256_and_si256(V##0, _u0)); \
    V##0 = _mm256_or_si256(_v2, _mm256_andnot_si256(_u0, V##0)); \
} while (0)

#define PM_STEP_W2(V, c0, c1, c2, c3) do { \
    PM_PTRS(2u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_pm(_p01, _p23, 0), &_c); \
    V##1 = avx2_step_last (V##1, avx2_load_pm(_p01, _p23, 1), _c); \
} while (0)

#define PM_STEP_W3(V, c0, c1, c2, c3) do { \
    PM_PTRS(3u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_pm(_p01, _p23, 0), &_c); \
    V##1 = avx2_step_word (V##1, avx2_load_pm(_p01, _p23, 1), _c, &_c); \
    V##2 = avx2_step_last (V##2, avx2_load_pm(_p01, _p23, 2), _c); \
} while (0)

#define PM_STEP_W4(V, c0, c1, c2, c3) do { \
    PM_PTRS(4u, c0, c1, c2, c3); \
    __m256i _c; \
    V##0 = avx2_step_word0(V##0, avx2_load_pm(_p01, _p23, 0), &_c); \
    V##1 = avx2_step_word (V##1, avx2_load_pm(_p01, _p23, 1), _c, &_c); \
    V##2 = avx2_step_word (V##2, avx2_load_pm(_p01, _p23, 2), _c, &_c); \
    V##3 = avx2_step_last (V##3, avx2_load_pm(_p01, _p23, 3), _c); \
} while (0)

#define PM_LOOP4(STEP_MACRO) do { \
    for (uint32_t p = 0; p < min_len; ++p) { \
        STEP_MACRO(V, s0[p], s1[p], s2[p], s3[p]); \
    } \
    for (uint32_t p = min_len; p < max_len; ++p) { \
        STEP_MACRO(V, p < l0 ? s0[p] : 22, p < l1 ? s1[p] : 22, p < l2 ? s2[p] : 22, p < l3 ? s3[p] : 22); \
    } \
} while (0)

#define PM_LOOP8(STEP_MACRO) do { \
    for (uint32_t p = 0; p < min_len; ++p) { \
        STEP_MACRO(A, s0[p], s1[p], s2[p], s3[p]); \
        STEP_MACRO(B, s4[p], s5[p], s6[p], s7[p]); \
    } \
    for (uint32_t p = min_len; p < max_len; ++p) { \
        STEP_MACRO(A, p < l0 ? s0[p] : 22, p < l1 ? s1[p] : 22, p < l2 ? s2[p] : 22, p < l3 ? s3[p] : 22); \
        STEP_MACRO(B, p < l4 ? s4[p] : 22, p < l5 ? s5[p] : 22, p < l6 ? s6[p] : 22, p < l7 ? s7[p] : 22); \
    } \
} while (0)

static void lcs_avx2_pm_block8(
    const __m128i* P, uint32_t W,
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

    __m256i all_ones = _mm256_set1_epi64x(-1LL);
    uint32_t accA[4] = {0, 0, 0, 0};
    uint32_t accB[4] = {0, 0, 0, 0};

    switch (W) {
    case 1: {
        __m256i A0 = all_ones, B0 = all_ones;
        PM_LOOP8(PM_STEP_W1);
        avx2_popcnt_add(A0, all_ones, accA); avx2_popcnt_add(B0, all_ones, accB);
        break;
    }
    case 2: {
        __m256i A0 = all_ones, A1 = all_ones, B0 = all_ones, B1 = all_ones;
        PM_LOOP8(PM_STEP_W2);
        avx2_popcnt_add(A0, all_ones, accA); avx2_popcnt_add(A1, all_ones, accA);
        avx2_popcnt_add(B0, all_ones, accB); avx2_popcnt_add(B1, all_ones, accB);
        break;
    }
    case 3: {
        __m256i A0 = all_ones, A1 = all_ones, A2 = all_ones;
        __m256i B0 = all_ones, B1 = all_ones, B2 = all_ones;
        PM_LOOP8(PM_STEP_W3);
        avx2_popcnt_add(A0, all_ones, accA); avx2_popcnt_add(A1, all_ones, accA); avx2_popcnt_add(A2, all_ones, accA);
        avx2_popcnt_add(B0, all_ones, accB); avx2_popcnt_add(B1, all_ones, accB); avx2_popcnt_add(B2, all_ones, accB);
        break;
    }
    default: { // W == 4
        __m256i A0 = all_ones, A1 = all_ones, A2 = all_ones, A3 = all_ones;
        __m256i B0 = all_ones, B1 = all_ones, B2 = all_ones, B3 = all_ones;
        PM_LOOP8(PM_STEP_W4);
        avx2_popcnt_add(A0, all_ones, accA); avx2_popcnt_add(A1, all_ones, accA);
        avx2_popcnt_add(A2, all_ones, accA); avx2_popcnt_add(A3, all_ones, accA);
        avx2_popcnt_add(B0, all_ones, accB); avx2_popcnt_add(B1, all_ones, accB);
        avx2_popcnt_add(B2, all_ones, accB); avx2_popcnt_add(B3, all_ones, accB);
        break;
    }
    }
    for (int k = 0; k < 4; ++k) {
        out8[k]     = accA[k];
        out8[k + 4] = accB[k];
    }
}

static void lcs_avx2_pm_block4(
    const __m128i* P, uint32_t W,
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
        PM_LOOP4(PM_STEP_W1);
        avx2_popcnt_add(V0, all_ones, acc);
        break;
    }
    case 2: {
        __m256i V0 = all_ones, V1 = all_ones;
        PM_LOOP4(PM_STEP_W2);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        break;
    }
    case 3: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones;
        PM_LOOP4(PM_STEP_W3);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc);
        break;
    }
    case 4: {
        __m256i V0 = all_ones, V1 = all_ones, V2 = all_ones, V3 = all_ones;
        PM_LOOP4(PM_STEP_W4);
        avx2_popcnt_add(V0, all_ones, acc); avx2_popcnt_add(V1, all_ones, acc);
        avx2_popcnt_add(V2, all_ones, acc); avx2_popcnt_add(V3, all_ones, acc);
        break;
    }
    default: {
        __m256i V_stack[32];
        __m256i* V = (W <= 32) ? V_stack : (__m256i*)__builtin_alloca(W * sizeof(__m256i));
        for (uint32_t w = 0; w < W; ++w) V[w] = all_ones;
        for (uint32_t p = 0; p < min_len; ++p) {
            const __m128i* p01 = P + (size_t)((uint32_t)s0[p] * 24u + (uint32_t)s1[p]) * W;
            const __m128i* p23 = P + (size_t)((uint32_t)s2[p] * 24u + (uint32_t)s3[p]) * W;
            __m256i carry;
            V[0] = avx2_step_word0(V[0], avx2_load_pm(p01, p23, 0), &carry);
            for (uint32_t w = 1; w + 1 < W; ++w) {
                V[w] = avx2_step_word(V[w], avx2_load_pm(p01, p23, w), carry, &carry);
            }
            V[W - 1] = avx2_step_last(V[W - 1], avx2_load_pm(p01, p23, W - 1), carry);
        }
        for (uint32_t p = min_len; p < max_len; ++p) {
            uint8_t c0 = p < l0 ? s0[p] : 22, c1 = p < l1 ? s1[p] : 22;
            uint8_t c2 = p < l2 ? s2[p] : 22, c3 = p < l3 ? s3[p] : 22;
            const __m128i* p01 = P + (size_t)((uint32_t)c0 * 24u + (uint32_t)c1) * W;
            const __m128i* p23 = P + (size_t)((uint32_t)c2 * 24u + (uint32_t)c3) * W;
            __m256i carry;
            V[0] = avx2_step_word0(V[0], avx2_load_pm(p01, p23, 0), &carry);
            for (uint32_t w = 1; w + 1 < W; ++w) {
                V[w] = avx2_step_word(V[w], avx2_load_pm(p01, p23, w), carry, &carry);
            }
            V[W - 1] = avx2_step_last(V[W - 1], avx2_load_pm(p01, p23, W - 1), carry);
        }
        for (uint32_t w = 0; w < W; ++w) avx2_popcnt_add(V[w], all_ones, acc);
        break;
    }
    }
    for (int k = 0; k < 4; ++k) out4[k] = acc[k];
}

void famsa_cpu_lcs_avx2_pm(
    const uint64_t* U,
    const uint64_t* pair_u,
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
    const __m128i* P = (const __m128i*)pair_u;
    uint32_t i = 0;
    if (W <= 4) {
        for (; i + 8 <= n_targets; i += 8) {
            lcs_avx2_pm_block8(P, W, target_seqs + i, target_lens + i, out_lcs + i);
        }
    }
    for (; i + 4 <= n_targets; i += 4) {
        lcs_avx2_pm_block4(
            P, W,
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

// Exact 64-bit product a * b where 0 <= b < 2^32 (hi32 of b is zero).
static inline __m256i avx2_mullo_i64_u32(__m256i a, __m256i b_u32) {
    __m256i lo_lo = _mm256_mul_epu32(a, b_u32);
    __m256i hi_lo = _mm256_mul_epu32(_mm256_srli_epi64(a, 32), b_u32);
    return _mm256_add_epi64(lo_lo, _mm256_slli_epi64(hi_lo, 32));
}

// Shift-right-by-1-qword across 256-bit lane boundary: returns [prev[3], cur[0], cur[1], cur[2]].
static inline __m256i avx2_shift_left1_qword(__m256i prev, __m256i cur) {
    __m256i cross = _mm256_permute2x128_si256(prev, cur, 0x21);
    return _mm256_alignr_epi8(cur, cross, 8);
}

// Shift-right-by-2-qwords across 256-bit lane boundary: returns [lo[2], lo[3], cur[0], cur[1]].
static inline __m256i avx2_shift_left2_qword(__m256i lo, __m256i cur) {
    return _mm256_permute2x128_si256(lo, cur, 0x21);
}

static inline __m256i avx2_max_i64(__m256i a, __m256i b) {
    return _mm256_blendv_epi8(b, a, _mm256_cmpgt_epi64(a, b));
}

// Register-only 4-lane inclusive prefix-sum: [c0, c0+c1, c0+c1+c2, c0+c1+c2+c3].
static inline __m256i avx2_prefix_sum_i64(__m256i ch, __m256i v_zero) {
    __m256i s1 = _mm256_add_epi64(ch, avx2_shift_left1_qword(v_zero, ch));
    return _mm256_add_epi64(s1, avx2_shift_left2_qword(v_zero, s1));
}

// Register-only 4-lane inclusive prefix-max (adapted from WarpMSA GPL-3.0-only simd.hpp):
// [v0, max(v0,v1), max(v0..v2), max(v0..v3)].
static inline __m256i avx2_inclusive_max_i64(__m256i v, __m256i v_min) {
    __m256i m1 = avx2_max_i64(v, avx2_shift_left1_qword(v_min, v));
    return avx2_max_i64(m1, avx2_shift_left2_qword(v_min, m1));
}

// Pack lowest byte of each 64-bit lane into 4 contiguous dp_row bytes with zero scalar loop.
static inline void avx2_store4_lowbytes(uint8_t* dst, __m256i code) {
    const __m128i sh_lo = _mm_setr_epi8(0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i sh_hi = _mm_setr_epi8(-1, -1, 0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    __m128i lo = _mm_shuffle_epi8(_mm256_castsi256_si128(code), sh_lo);
    __m128i hi = _mm_shuffle_epi8(_mm256_extracti128_si256(code, 1), sh_hi);
    uint32_t packed = (uint32_t)_mm_cvtsi128_si32(_mm_or_si128(lo, hi));
    memcpy(dst, &packed, 4);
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
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (uint32_t k = 0; k < n_one; ++k) {
            const int64_t* rk = one_rows[k];
            acc0 = _mm256_add_epi64(acc0, _mm256_loadu_si256((const __m256i*)(rk + j)));
            acc1 = _mm256_add_epi64(acc1, _mm256_loadu_si256((const __m256i*)(rk + j + 4)));
        }
        for (uint32_t k = 0; k < n_mul; ++k) {
            const int64_t* rk = mul_rows[k];
            __m256i vck = _mm256_set1_epi64x(mul_cnts[k]);
            acc0 = _mm256_add_epi64(acc0, avx2_mullo_i64_u32(_mm256_loadu_si256((const __m256i*)(rk + j)), vck));
            acc1 = _mm256_add_epi64(acc1, avx2_mullo_i64_u32(_mm256_loadu_si256((const __m256i*)(rk + j + 4)), vck));
        }
        _mm256_storeu_si256((__m256i*)(out_t + j), acc0);
        _mm256_storeu_si256((__m256i*)(out_t + j + 4), acc1);
    }
    for (; j + 4 <= j_end + 1; j += 4) {
        __m256i acc0 = _mm256_setzero_si256();
        for (uint32_t k = 0; k < n_one; ++k) {
            acc0 = _mm256_add_epi64(acc0, _mm256_loadu_si256((const __m256i*)(one_rows[k] + j)));
        }
        for (uint32_t k = 0; k < n_mul; ++k) {
            __m256i vck = _mm256_set1_epi64x(mul_cnts[k]);
            acc0 = _mm256_add_epi64(acc0, avx2_mullo_i64_u32(_mm256_loadu_si256((const __m256i*)(mul_rows[k] + j)), vck));
        }
        _mm256_storeu_si256((__m256i*)(out_t + j), acc0);
    }
    for (; j <= j_end; ++j) {
        int64_t acc = 0;
        for (uint32_t k = 0; k < n_one; ++k) acc += one_rows[k][j];
        for (uint32_t k = 0; k < n_mul; ++k) acc += mul_cnts[k] * mul_rows[k][j];
        out_t[j] = acc;
    }
}

void famsa_cpu_dp_row_seqseq_avx2(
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

    __m256i prev_cd = _mm256_set1_epi64x(curr_d[j_start - 1]);
    __m256i v_hprev = _mm256_set1_epi64x(curr_h[j_start - 1]);
    __m256i v_hgo = _mm256_set1_epi64x(h_go);
    __m256i v_s   = _mm256_setr_epi64x(h_ge, 2 * h_ge, 3 * h_ge, 4 * h_ge);
    __m256i v_vgo = _mm256_set1_epi64x(v_go);
    __m256i v_vge = _mm256_set1_epi64x(v_ge);
    __m256i v_min = _mm256_set1_epi64x(INT64_MIN);
    __m256i v_1   = _mm256_set1_epi64x(1);
    __m256i v_2   = _mm256_set1_epi64x(2);
    __m256i v_4   = _mm256_set1_epi64x(4);
    __m256i v_32  = _mm256_set1_epi64x(32);

    uint32_t j = j_start;
    for (; j + 4 <= j_end + 1; j += 4) {
        __m256i pd = _mm256_loadu_si256((const __m256i*)(prev_d + j - 1));
        __m256i ph = _mm256_loadu_si256((const __m256i*)(prev_h + j - 1));
        __m256i pv = _mm256_loadu_si256((const __m256i*)(prev_v + j - 1));
        __m256i vt = _mm256_set_epi64x(
            score_row[seq2_syms[j + 2]],
            score_row[seq2_syms[j + 1]],
            score_row[seq2_syms[j]],
            score_row[seq2_syms[j - 1]]);

        // AlignSeqSeq: pd > ph && pd > pv -> D; else if ph >= pv -> H; else -> V
        __m256i m_vh = _mm256_cmpgt_epi64(pv, ph);
        __m256i best_hv = _mm256_blendv_epi8(ph, pv, m_vh);
        __m256i m_d = _mm256_cmpgt_epi64(pd, best_hv);
        __m256i cd = _mm256_add_epi64(_mm256_blendv_epi8(best_hv, pd, m_d), vt);
        _mm256_storeu_si256((__m256i*)(curr_d + j), cd);

        __m256i vd = _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)(prev_d + j)), v_vgo);
        __m256i vv = _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)(prev_v + j)), v_vge);
        __m256i m_v = _mm256_cmpgt_epi64(vd, vv);
        _mm256_storeu_si256((__m256i*)(curr_v + j), _mm256_blendv_epi8(vv, vd, m_v));

        // Register-only inclusive prefix-max H recurrence (zero stack spill / scalar loop)
        __m256i ld = avx2_shift_left1_qword(prev_cd, cd);
        prev_cd = cd;
        __m256i cand  = _mm256_sub_epi64(_mm256_add_epi64(ld, v_hgo), v_s);
        __m256i best  = avx2_max_i64(v_hprev, avx2_inclusive_max_i64(cand, v_min));
        __m256i prior = avx2_shift_left1_qword(v_hprev, best);
        __m256i m_open = _mm256_cmpgt_epi64(cand, prior);
        __m256i ch_out = _mm256_add_epi64(best, v_s);
        _mm256_storeu_si256((__m256i*)(curr_h + j), ch_out);
        v_hprev = _mm256_permute4x64_epi64(ch_out, 0xFF);

        __m256i code_d = _mm256_andnot_si256(m_d, _mm256_blendv_epi8(v_1, v_2, m_vh));
        __m256i code_h = _mm256_andnot_si256(m_open, v_4);
        __m256i code_v = _mm256_andnot_si256(m_v, v_32);
        avx2_store4_lowbytes(dp_row + j, _mm256_or_si256(_mm256_or_si256(code_d, code_h), code_v));
    }

    if (j <= j_end) {
        famsa_cpu_dp_row_seqseq_scalar(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            score_row, seq2_syms, h_go, h_ge, v_go, v_ge, j, j_end, dp_row);
    }
}

void famsa_cpu_dp_row_seqprof_avx2(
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

    __m256i prev_cd = _mm256_set1_epi64x(curr_d[j_start - 1]);
    __m256i prev_cv = _mm256_set1_epi64x(curr_v[j_start - 1]);
    __m256i v_hprev = _mm256_set1_epi64x(curr_h[j_start - 1]);
    __m256i v_zero  = _mm256_setzero_si256();
    __m256i v_min   = _mm256_set1_epi64x(INT64_MIN);
    __m256i v_1     = _mm256_set1_epi64x(1);
    __m256i v_2     = _mm256_set1_epi64x(2);
    __m256i v_4     = _mm256_set1_epi64x(4);
    __m256i v_8     = _mm256_set1_epi64x(8);
    __m256i v_16    = _mm256_set1_epi64x(16);
    __m256i v_32    = _mm256_set1_epi64x(32);

    uint32_t j = j_start;
    for (; j + 4 <= j_end + 1; j += 4) {
        // D state: compare (pd, ph, pv + g2_change), then add t_row once
        __m256i pd = _mm256_loadu_si256((const __m256i*)(prev_d + j - 1));
        __m256i ph = _mm256_loadu_si256((const __m256i*)(prev_h + j - 1));
        __m256i pv = _mm256_loadu_si256((const __m256i*)(prev_v + j - 1));
        __m256i g2 = _mm256_loadu_si256((const __m256i*)(gaps_p2_change + j));
        __m256i tv = _mm256_add_epi64(pv, g2);

        __m256i m_hv = _mm256_cmpgt_epi64(ph, tv);
        __m256i best_hv = _mm256_blendv_epi8(tv, ph, m_hv);
        __m256i m_d = _mm256_cmpgt_epi64(pd, best_hv);
        __m256i vt = _mm256_loadu_si256((const __m256i*)(t_row + j));
        __m256i cd = _mm256_add_epi64(_mm256_blendv_epi8(best_hv, pd, m_d), vt);
        _mm256_storeu_si256((__m256i*)(curr_d + j), cd);

        // V state: compare max(ud, uh) + v_start vs uv + v_cont
        __m256i ud = _mm256_loadu_si256((const __m256i*)(prev_d + j));
        __m256i uh = _mm256_loadu_si256((const __m256i*)(prev_h + j));
        __m256i uv = _mm256_loadu_si256((const __m256i*)(prev_v + j));
        __m256i m_dh = _mm256_cmpgt_epi64(ud, uh);
        __m256i v_dh = _mm256_add_epi64(
            _mm256_blendv_epi8(uh, ud, m_dh),
            _mm256_loadu_si256((const __m256i*)(v_start + j)));
        __m256i vv = _mm256_add_epi64(uv, _mm256_loadu_si256((const __m256i*)(v_cont + j)));
        __m256i m_v = _mm256_cmpgt_epi64(v_dh, vv);
        __m256i cv = _mm256_blendv_epi8(vv, v_dh, m_v);
        _mm256_storeu_si256((__m256i*)(curr_v + j), cv);

        // H state: register-only 4-lane prefix-sum + inclusive prefix-max
        __m256i ld = avx2_shift_left1_qword(prev_cd, cd);
        __m256i lv = avx2_shift_left1_qword(prev_cv, cv);
        prev_cd = cd;
        prev_cv = cv;

        __m256i m_dv = _mm256_cmpgt_epi64(ld, lv);
        __m256i h_dv = _mm256_add_epi64(
            _mm256_blendv_epi8(lv, ld, m_dv),
            _mm256_loadu_si256((const __m256i*)(h_start + j)));
        __m256i ch_vec = _mm256_loadu_si256((const __m256i*)(h_cont + j));
        __m256i s      = avx2_prefix_sum_i64(ch_vec, v_zero);
        __m256i cand   = _mm256_sub_epi64(h_dv, s);
        __m256i best   = avx2_max_i64(v_hprev, avx2_inclusive_max_i64(cand, v_min));
        __m256i prior  = avx2_shift_left1_qword(v_hprev, best);
        __m256i m_open = _mm256_cmpgt_epi64(cand, prior);
        __m256i ch_out = _mm256_add_epi64(best, s);
        _mm256_storeu_si256((__m256i*)(curr_h + j), ch_out);
        v_hprev = _mm256_permute4x64_epi64(ch_out, 0xFF);

        __m256i code_d = _mm256_andnot_si256(m_d, _mm256_blendv_epi8(v_2, v_1, m_hv));
        __m256i code_h = _mm256_blendv_epi8(v_4, _mm256_andnot_si256(m_dv, v_8), m_open);
        __m256i code_v = _mm256_blendv_epi8(v_32, _mm256_andnot_si256(m_dh, v_16), m_v);
        avx2_store4_lowbytes(dp_row + j, _mm256_or_si256(_mm256_or_si256(code_d, code_h), code_v));
    }

    if (j <= j_end) {
        famsa_cpu_dp_row_seqprof_scalar(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            t_row, gaps_p2_change, h_start, h_cont, v_start, v_cont,
            j, j_end, dp_row);
    }
}

void famsa_cpu_dp_row_profprof_avx2(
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

    __m256i prev_cd = _mm256_set1_epi64x(curr_d[j_start - 1]);
    __m256i prev_cv = _mm256_set1_epi64x(curr_v[j_start - 1]);
    __m256i v_hprev = _mm256_set1_epi64x(curr_h[j_start - 1]);

    __m256i v_c1   = _mm256_set1_epi64x(col1_n_non_gaps);
    __m256i v_dt   = _mm256_set1_epi64x(row_delta_t);
    __m256i v_hs   = _mm256_set1_epi64x(row_h_start);
    __m256i v_hc   = _mm256_set1_epi64x(row_h_cont);
    __m256i v_zero = _mm256_setzero_si256();
    __m256i v_min  = _mm256_set1_epi64x(INT64_MIN);
    __m256i v_1    = _mm256_set1_epi64x(1);
    __m256i v_2    = _mm256_set1_epi64x(2);
    __m256i v_4    = _mm256_set1_epi64x(4);
    __m256i v_8    = _mm256_set1_epi64x(8);
    __m256i v_16   = _mm256_set1_epi64x(16);
    __m256i v_32   = _mm256_set1_epi64x(32);
    int has_dt = (row_delta_t != 0);

    uint32_t j = j_start;
    for (; j + 4 <= j_end + 1; j += 4) {
        __m256i n2 = _mm256_loadu_si256((const __m256i*)(p2_n_sym + j));

        // D state
        __m256i pd = _mm256_loadu_si256((const __m256i*)(prev_d + j - 1));
        __m256i ph = _mm256_loadu_si256((const __m256i*)(prev_h + j - 1));
        __m256i pv = _mm256_loadu_si256((const __m256i*)(prev_v + j - 1));
        __m256i th = has_dt ? _mm256_add_epi64(ph, avx2_mullo_i64_u32(v_dt, n2)) : ph;
        __m256i g2 = _mm256_loadu_si256((const __m256i*)(gaps_p2_change + j));
        __m256i tv = _mm256_add_epi64(pv, avx2_mullo_i64_u32(g2, v_c1));

        __m256i m_hv = _mm256_cmpgt_epi64(th, tv);
        __m256i best_hv = _mm256_blendv_epi8(tv, th, m_hv);
        __m256i m_d = _mm256_cmpgt_epi64(pd, best_hv);
        __m256i vt = _mm256_loadu_si256((const __m256i*)(t_row + j));
        __m256i cd = _mm256_add_epi64(_mm256_blendv_epi8(best_hv, pd, m_d), vt);
        _mm256_storeu_si256((__m256i*)(curr_d + j), cd);

        // V state
        __m256i ud = _mm256_loadu_si256((const __m256i*)(prev_d + j));
        __m256i uh = _mm256_loadu_si256((const __m256i*)(prev_h + j));
        __m256i uv = _mm256_loadu_si256((const __m256i*)(prev_v + j));
        __m256i m_dh = _mm256_cmpgt_epi64(ud, uh);
        __m256i vs = avx2_mullo_i64_u32(_mm256_loadu_si256((const __m256i*)(v_gap_start + j)), v_c1);
        __m256i vc = avx2_mullo_i64_u32(_mm256_loadu_si256((const __m256i*)(v_gap_cont + j)), v_c1);
        __m256i v_dh = _mm256_add_epi64(_mm256_blendv_epi8(uh, ud, m_dh), vs);
        __m256i vv = _mm256_add_epi64(uv, vc);
        __m256i m_v = _mm256_cmpgt_epi64(v_dh, vv);
        __m256i cv = _mm256_blendv_epi8(vv, v_dh, m_v);
        _mm256_storeu_si256((__m256i*)(curr_v + j), cv);

        // H state: register-only 4-lane prefix-sum + inclusive prefix-max
        __m256i ld = avx2_shift_left1_qword(prev_cd, cd);
        __m256i lv = avx2_shift_left1_qword(prev_cv, cv);
        prev_cd = cd;
        prev_cv = cv;

        __m256i m_dv   = _mm256_cmpgt_epi64(ld, lv);
        __m256i gh     = avx2_mullo_i64_u32(v_hs, n2);
        __m256i ch_vec = avx2_mullo_i64_u32(v_hc, n2);
        __m256i h_dv   = _mm256_add_epi64(_mm256_blendv_epi8(lv, ld, m_dv), gh);
        __m256i s      = avx2_prefix_sum_i64(ch_vec, v_zero);
        __m256i cand   = _mm256_sub_epi64(h_dv, s);
        __m256i best   = avx2_max_i64(v_hprev, avx2_inclusive_max_i64(cand, v_min));
        __m256i prior  = avx2_shift_left1_qword(v_hprev, best);
        __m256i m_open = _mm256_cmpgt_epi64(cand, prior);
        __m256i ch_out = _mm256_add_epi64(best, s);
        _mm256_storeu_si256((__m256i*)(curr_h + j), ch_out);
        v_hprev = _mm256_permute4x64_epi64(ch_out, 0xFF);

        __m256i code_d = _mm256_andnot_si256(m_d, _mm256_blendv_epi8(v_2, v_1, m_hv));
        __m256i code_h = _mm256_blendv_epi8(v_4, _mm256_andnot_si256(m_dv, v_8), m_open);
        __m256i code_v = _mm256_blendv_epi8(v_32, _mm256_andnot_si256(m_dh, v_16), m_v);
        avx2_store4_lowbytes(dp_row + j, _mm256_or_si256(_mm256_or_si256(code_d, code_h), code_v));
    }

    if (j <= j_end) {
        famsa_cpu_dp_row_profprof_scalar(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            t_row, gaps_p2_change, p2_n_sym, v_gap_start, v_gap_cont,
            col1_n_non_gaps, row_delta_t, row_h_start, row_h_cont,
            j, j_end, dp_row);
    }
}
