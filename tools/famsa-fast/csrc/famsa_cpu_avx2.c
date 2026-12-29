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
    int64_t h_prev = curr_h[j_start - 1];
    __m256i v_hgo = _mm256_set1_epi64x(h_go);
    __m256i v_vgo = _mm256_set1_epi64x(v_go);
    __m256i v_vge = _mm256_set1_epi64x(v_ge);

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

        int md_vh = _mm256_movemask_pd(_mm256_castsi256_pd(m_vh));
        int md_d  = _mm256_movemask_pd(_mm256_castsi256_pd(m_d));

        __m256i vd = _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)(prev_d + j)), v_vgo);
        __m256i vv = _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)(prev_v + j)), v_vge);
        __m256i m_v = _mm256_cmpgt_epi64(vd, vv);
        _mm256_storeu_si256((__m256i*)(curr_v + j), _mm256_blendv_epi8(vv, vd, m_v));
        int mv_d = _mm256_movemask_pd(_mm256_castsi256_pd(m_v));

        __m256i ld = avx2_shift_left1_qword(prev_cd, cd);
        prev_cd = cd;
        int64_t hd_arr[4];
        _mm256_storeu_si256((__m256i*)hd_arr, _mm256_add_epi64(ld, v_hgo));

        for (int k = 0; k < 4; ++k) {
            int64_t hd = hd_arr[k];
            int64_t hh = h_prev + h_ge;
            uint8_t dir_h = (hd > hh) ? 0u : 1u;
            h_prev = (hd > hh) ? hd : hh;
            curr_h[j + k] = h_prev;

            uint8_t dir_d = ((md_d >> k) & 1) ? 0u : (((md_vh >> k) & 1) ? 2u : 1u);
            uint8_t dir_v = ((mv_d >> k) & 1) ? 0u : 2u;
            dp_row[j + k] = (uint8_t)(dir_d | (dir_h << 2) | (dir_v << 4));
        }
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
    int64_t h_prev = curr_h[j_start - 1];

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

        int md_hv = _mm256_movemask_pd(_mm256_castsi256_pd(m_hv));
        int md_d  = _mm256_movemask_pd(_mm256_castsi256_pd(m_d));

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

        int mv_dh = _mm256_movemask_pd(_mm256_castsi256_pd(m_dh));
        int mv_v  = _mm256_movemask_pd(_mm256_castsi256_pd(m_v));

        // H state: precompute max(left_d, left_v) + h_start in AVX2, resolve 4-step carry in GPR
        __m256i ld = avx2_shift_left1_qword(prev_cd, cd);
        __m256i lv = avx2_shift_left1_qword(prev_cv, cv);
        prev_cd = cd;
        prev_cv = cv;

        __m256i m_dv = _mm256_cmpgt_epi64(ld, lv);
        __m256i h_dv = _mm256_add_epi64(
            _mm256_blendv_epi8(lv, ld, m_dv),
            _mm256_loadu_si256((const __m256i*)(h_start + j)));
        int mh_dv = _mm256_movemask_pd(_mm256_castsi256_pd(m_dv));

        int64_t h_dv_arr[4];
        _mm256_storeu_si256((__m256i*)h_dv_arr, h_dv);

        for (int k = 0; k < 4; ++k) {
            int64_t cand = h_dv_arr[k];
            int64_t hh = h_prev + h_cont[j + k];
            uint8_t cand_dir = ((mh_dv >> k) & 1) ? 0u : 2u;
            uint8_t dir_h = (cand > hh) ? cand_dir : 1u;
            h_prev = (cand > hh) ? cand : hh;
            curr_h[j + k] = h_prev;

            uint8_t dir_d = ((md_d >> k) & 1) ? 0u : (((md_hv >> k) & 1) ? 1u : 2u);
            uint8_t dir_v = ((mv_v >> k) & 1) ? (((mv_dh >> k) & 1) ? 0u : 1u) : 2u;
            dp_row[j + k] = (uint8_t)(dir_d | (dir_h << 2) | (dir_v << 4));
        }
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
    int64_t h_prev = curr_h[j_start - 1];

    __m256i v_c1 = _mm256_set1_epi64x(col1_n_non_gaps);
    __m256i v_dt = _mm256_set1_epi64x(row_delta_t);
    __m256i v_hs = _mm256_set1_epi64x(row_h_start);
    __m256i v_hc = _mm256_set1_epi64x(row_h_cont);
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

        int md_hv = _mm256_movemask_pd(_mm256_castsi256_pd(m_hv));
        int md_d  = _mm256_movemask_pd(_mm256_castsi256_pd(m_d));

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

        int mv_dh = _mm256_movemask_pd(_mm256_castsi256_pd(m_dh));
        int mv_v  = _mm256_movemask_pd(_mm256_castsi256_pd(m_v));

        // H state
        __m256i ld = avx2_shift_left1_qword(prev_cd, cd);
        __m256i lv = avx2_shift_left1_qword(prev_cv, cv);
        prev_cd = cd;
        prev_cv = cv;

        __m256i m_dv = _mm256_cmpgt_epi64(ld, lv);
        __m256i gh = avx2_mullo_i64_u32(v_hs, n2);
        __m256i ch = avx2_mullo_i64_u32(v_hc, n2);
        __m256i h_dv = _mm256_add_epi64(_mm256_blendv_epi8(lv, ld, m_dv), gh);
        int mh_dv = _mm256_movemask_pd(_mm256_castsi256_pd(m_dv));

        int64_t h_dv_arr[4];
        int64_t ch_arr[4];
        _mm256_storeu_si256((__m256i*)h_dv_arr, h_dv);
        _mm256_storeu_si256((__m256i*)ch_arr, ch);

        for (int k = 0; k < 4; ++k) {
            int64_t cand = h_dv_arr[k];
            int64_t hh = h_prev + ch_arr[k];
            uint8_t cand_dir = ((mh_dv >> k) & 1) ? 0u : 2u;
            uint8_t dir_h = (cand > hh) ? cand_dir : 1u;
            h_prev = (cand > hh) ? cand : hh;
            curr_h[j + k] = h_prev;

            uint8_t dir_d = ((md_d >> k) & 1) ? 0u : (((md_hv >> k) & 1) ? 1u : 2u);
            uint8_t dir_v = ((mv_v >> k) & 1) ? (((mv_dh >> k) & 1) ? 0u : 1u) : 2u;
            dp_row[j + k] = (uint8_t)(dir_d | (dir_h << 2) | (dir_v << 4));
        }
    }

    if (j <= j_end) {
        famsa_cpu_dp_row_profprof_scalar(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            t_row, gaps_p2_change, p2_n_sym, v_gap_start, v_gap_cont,
            col1_n_non_gaps, row_delta_t, row_h_start, row_h_cont,
            j, j_end, dp_row);
    }
}
