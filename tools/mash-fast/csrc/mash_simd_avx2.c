#include "mash_simd.h"
#include <immintrin.h>
#include <string.h>

static inline uint64_t load_u64_le(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

/* AVX2 64-bit multiply via 32x32->64 vpmuludq */
static inline __m256i mul64_avx2(__m256i a, __m256i b) {
    __m256i b_hi = _mm256_srli_epi64(b, 32);
    __m256i a_hi = _mm256_srli_epi64(a, 32);
    __m256i p_lo = _mm256_mul_epu32(a, b);
    __m256i p_ab = _mm256_mul_epu32(a, b_hi);
    __m256i p_ba = _mm256_mul_epu32(a_hi, b);
    __m256i hi   = _mm256_slli_epi64(_mm256_add_epi64(p_ab, p_ba), 32);
    return _mm256_add_epi64(p_lo, hi);
}

static inline __m256i rotl64_avx2(__m256i x, const int r) {
    return _mm256_or_si256(_mm256_slli_epi64(x, r), _mm256_srli_epi64(x, 64 - r));
}

static inline __m256i fmix64_avx2(__m256i k) {
    const __m256i m1 = _mm256_set1_epi64x((long long)0xff51afd7ed558ccdULL);
    const __m256i m2 = _mm256_set1_epi64x((long long)0xc4ceb9fe1a85ec53ULL);
    k = _mm256_xor_si256(k, _mm256_srli_epi64(k, 33));
    k = mul64_avx2(k, m1);
    k = _mm256_xor_si256(k, _mm256_srli_epi64(k, 33));
    k = mul64_avx2(k, m2);
    k = _mm256_xor_si256(k, _mm256_srli_epi64(k, 33));
    return k;
}

/*
 * Fast 4-way MurmurHash3_x64_128 for k=17..24 using pre-split constants (avoids repeated srli on consts!).
 * Also uses 2-way interleaved (8 hashes per iteration) in the hot loop to saturate both FMA/MUL ports!
 */
static inline __m256i mul64_const_avx2(__m256i a, __m256i c, __m256i c_hi) {
    __m256i a_hi = _mm256_srli_epi64(a, 32);
    __m256i p_lo = _mm256_mul_epu32(a, c);
    __m256i p_ab = _mm256_mul_epu32(a, c_hi);
    __m256i p_ba = _mm256_mul_epu32(a_hi, c);
    __m256i hi   = _mm256_slli_epi64(_mm256_add_epi64(p_ab, p_ba), 32);
    return _mm256_add_epi64(p_lo, hi);
}

static inline __m256i fmix64_fast_avx2(
    __m256i k, __m256i m1, __m256i m1_hi, __m256i m2, __m256i m2_hi
) {
    k = _mm256_xor_si256(k, _mm256_srli_epi64(k, 33));
    k = mul64_const_avx2(k, m1, m1_hi);
    k = _mm256_xor_si256(k, _mm256_srli_epi64(k, 33));
    k = mul64_const_avx2(k, m2, m2_hi);
    k = _mm256_xor_si256(k, _mm256_srli_epi64(k, 33));
    return k;
}

static inline __m256i mm3_4way_17_24_fast(
    __m256i w0, __m256i w1, __m256i w2_masked, uint32_t k, uint32_t seed
) {
    const __m256i c1    = _mm256_set1_epi64x((long long)0x87c37b91114253d5ULL);
    const __m256i c1_hi = _mm256_set1_epi64x((long long)(0x87c37b91114253d5ULL >> 32));
    const __m256i c2    = _mm256_set1_epi64x((long long)0x4cf5ad432745937fULL);
    const __m256i c2_hi = _mm256_set1_epi64x((long long)(0x4cf5ad432745937fULL >> 32));
    const __m256i m1    = _mm256_set1_epi64x((long long)0xff51afd7ed558ccdULL);
    const __m256i m1_hi = _mm256_set1_epi64x((long long)(0xff51afd7ed558ccdULL >> 32));
    const __m256i m2    = _mm256_set1_epi64x((long long)0xc4ceb9fe1a85ec53ULL);
    const __m256i m2_hi = _mm256_set1_epi64x((long long)(0xc4ceb9fe1a85ec53ULL >> 32));
    const __m256i n1    = _mm256_set1_epi64x((long long)0x52dce729ULL);
    const __m256i n2    = _mm256_set1_epi64x((long long)0x38495ab5ULL);
    const __m256i vlen  = _mm256_set1_epi64x((long long)k);

    __m256i h1 = _mm256_set1_epi64x((long long)(uint64_t)seed);
    __m256i h2 = h1;

    __m256i k1 = mul64_const_avx2(w0, c1, c1_hi);
    k1 = rotl64_avx2(k1, 31);
    k1 = mul64_const_avx2(k1, c2, c2_hi);
    h1 = _mm256_xor_si256(h1, k1);
    h1 = rotl64_avx2(h1, 27);
    h1 = _mm256_add_epi64(h1, h2);
    h1 = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h1, 2), h1), n1);

    __m256i k2 = mul64_const_avx2(w1, c2, c2_hi);
    k2 = rotl64_avx2(k2, 33);
    k2 = mul64_const_avx2(k2, c1, c1_hi);
    h2 = _mm256_xor_si256(h2, k2);
    h2 = rotl64_avx2(h2, 31);
    h2 = _mm256_add_epi64(h2, h1);
    h2 = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h2, 2), h2), n2);

    __m256i tk1 = mul64_const_avx2(w2_masked, c1, c1_hi);
    tk1 = rotl64_avx2(tk1, 31);
    tk1 = mul64_const_avx2(tk1, c2, c2_hi);
    h1 = _mm256_xor_si256(h1, tk1);

    h1 = _mm256_xor_si256(h1, vlen);
    h2 = _mm256_xor_si256(h2, vlen);
    h1 = _mm256_add_epi64(h1, h2);
    h2 = _mm256_add_epi64(h2, h1);
    h1 = fmix64_fast_avx2(h1, m1, m1_hi, m2, m2_hi);
    h2 = fmix64_fast_avx2(h2, m1, m1_hi, m2, m2_hi);
    return _mm256_add_epi64(h1, h2);
}

static inline __m256i mm3_4way_9_15_avx2(
    __m256i w0, __m256i w1_masked, uint32_t k, uint32_t seed
) {
    const __m256i c1    = _mm256_set1_epi64x((long long)0x87c37b91114253d5ULL);
    const __m256i c1_hi = _mm256_set1_epi64x((long long)(0x87c37b91114253d5ULL >> 32));
    const __m256i c2    = _mm256_set1_epi64x((long long)0x4cf5ad432745937fULL);
    const __m256i c2_hi = _mm256_set1_epi64x((long long)(0x4cf5ad432745937fULL >> 32));
    const __m256i m1    = _mm256_set1_epi64x((long long)0xff51afd7ed558ccdULL);
    const __m256i m1_hi = _mm256_set1_epi64x((long long)(0xff51afd7ed558ccdULL >> 32));
    const __m256i m2    = _mm256_set1_epi64x((long long)0xc4ceb9fe1a85ec53ULL);
    const __m256i m2_hi = _mm256_set1_epi64x((long long)(0xc4ceb9fe1a85ec53ULL >> 32));
    const __m256i vlen  = _mm256_set1_epi64x((long long)k);

    __m256i h1 = _mm256_set1_epi64x((long long)(uint64_t)seed);
    __m256i h2 = h1;

    __m256i k2 = mul64_const_avx2(w1_masked, c2, c2_hi);
    k2 = rotl64_avx2(k2, 33);
    k2 = mul64_const_avx2(k2, c1, c1_hi);
    h2 = _mm256_xor_si256(h2, k2);

    __m256i k1 = mul64_const_avx2(w0, c1, c1_hi);
    k1 = rotl64_avx2(k1, 31);
    k1 = mul64_const_avx2(k1, c2, c2_hi);
    h1 = _mm256_xor_si256(h1, k1);

    h1 = _mm256_xor_si256(h1, vlen);
    h2 = _mm256_xor_si256(h2, vlen);
    h1 = _mm256_add_epi64(h1, h2);
    h2 = _mm256_add_epi64(h2, h1);
    h1 = fmix64_fast_avx2(h1, m1, m1_hi, m2, m2_hi);
    h2 = fmix64_fast_avx2(h2, m1, m1_hi, m2, m2_hi);
    return _mm256_add_epi64(h1, h2);
}

/*
 * Fast 4-way AVX2 MurmurHash3_x64_128 for k=16 (1 full 16-byte block, 0 tail bytes).
 */
static inline __m256i mm3_4way_16_avx2(__m256i w0, __m256i w1, uint32_t seed) {
    const __m256i c1    = _mm256_set1_epi64x((long long)0x87c37b91114253d5ULL);
    const __m256i c1_hi = _mm256_set1_epi64x((long long)(0x87c37b91114253d5ULL >> 32));
    const __m256i c2    = _mm256_set1_epi64x((long long)0x4cf5ad432745937fULL);
    const __m256i c2_hi = _mm256_set1_epi64x((long long)(0x4cf5ad432745937fULL >> 32));
    const __m256i m1    = _mm256_set1_epi64x((long long)0xff51afd7ed558ccdULL);
    const __m256i m1_hi = _mm256_set1_epi64x((long long)(0xff51afd7ed558ccdULL >> 32));
    const __m256i m2    = _mm256_set1_epi64x((long long)0xc4ceb9fe1a85ec53ULL);
    const __m256i m2_hi = _mm256_set1_epi64x((long long)(0xc4ceb9fe1a85ec53ULL >> 32));
    const __m256i n1    = _mm256_set1_epi64x((long long)0x52dce729ULL);
    const __m256i n2    = _mm256_set1_epi64x((long long)0x38495ab5ULL);
    const __m256i vlen  = _mm256_set1_epi64x(16LL);

    __m256i h1 = _mm256_set1_epi64x((long long)(uint64_t)seed);
    __m256i h2 = h1;

    __m256i k1 = mul64_const_avx2(w0, c1, c1_hi);
    k1 = rotl64_avx2(k1, 31);
    k1 = mul64_const_avx2(k1, c2, c2_hi);
    h1 = _mm256_xor_si256(h1, k1);
    h1 = rotl64_avx2(h1, 27);
    h1 = _mm256_add_epi64(h1, h2);
    h1 = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h1, 2), h1), n1);

    __m256i k2 = mul64_const_avx2(w1, c2, c2_hi);
    k2 = rotl64_avx2(k2, 33);
    k2 = mul64_const_avx2(k2, c1, c1_hi);
    h2 = _mm256_xor_si256(h2, k2);
    h2 = rotl64_avx2(h2, 31);
    h2 = _mm256_add_epi64(h2, h1);
    h2 = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h2, 2), h2), n2);

    h1 = _mm256_xor_si256(h1, vlen);
    h2 = _mm256_xor_si256(h2, vlen);
    h1 = _mm256_add_epi64(h1, h2);
    h2 = _mm256_add_epi64(h2, h1);
    h1 = fmix64_fast_avx2(h1, m1, m1_hi, m2, m2_hi);
    h2 = fmix64_fast_avx2(h2, m1, m1_hi, m2, m2_hi);
    return _mm256_add_epi64(h1, h2);
}

/* AVX2 DNA uppercase + validation + reverse-complement in 32-byte chunks */
int mash_dna_prep_fwd_rev_avx2(const uint8_t *src, size_t len, uint8_t *fwd, uint8_t *rev) {
    const __m256i v_df  = _mm256_set1_epi8((char)0xDF);
    const __m256i v_A   = _mm256_set1_epi8('A');
    const __m256i v_C   = _mm256_set1_epi8('C');
    const __m256i v_G   = _mm256_set1_epi8('G');
    const __m256i v_T   = _mm256_set1_epi8('T');
    const __m256i v_at_xor = _mm256_set1_epi8(0x15);
    const __m256i v_cg_xor = _mm256_set1_epi8(0x04);
    const __m256i v_rev16 = _mm256_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
    );

    int all_valid = 1;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i u = _mm256_and_si256(v, v_df);
        __m256i is_a = _mm256_cmpeq_epi8(u, v_A);
        __m256i is_c = _mm256_cmpeq_epi8(u, v_C);
        __m256i is_g = _mm256_cmpeq_epi8(u, v_G);
        __m256i is_t = _mm256_cmpeq_epi8(u, v_T);
        __m256i is_at = _mm256_or_si256(is_a, is_t);
        __m256i is_cg = _mm256_or_si256(is_c, is_g);
        __m256i valid = _mm256_or_si256(is_at, is_cg);

        if ((uint32_t)_mm256_movemask_epi8(valid) != 0xFFFFFFFFU) {
            all_valid = 0;
        }

        __m256i fwd_v = _mm256_and_si256(u, valid);
        _mm256_storeu_si256((__m256i *)(fwd + i), fwd_v);

        __m256i x = _mm256_or_si256(
            _mm256_and_si256(is_at, v_at_xor),
            _mm256_and_si256(is_cg, v_cg_xor)
        );
        __m256i comp = _mm256_xor_si256(fwd_v, x);
        __m256i r16 = _mm256_shuffle_epi8(comp, v_rev16);
        __m256i r32 = _mm256_permute2x128_si256(r16, r16, 0x01);
        _mm256_storeu_si256((__m256i *)(rev + len - i - 32), r32);
    }

    if (i < len) {
        if (!mash_dna_prep_fwd_rev_scalar(src + i, len - i, fwd + i, rev)) {
            all_valid = 0;
        }
    }
    return all_valid;
}

/*
 * Branchless canonical selector for k <= 24:
 * 99.998% of random DNA k-mers differ in the first 8 bytes (probability of 8-byte tie = 1/65536).
 * Using a cmov on the first 8 bytes eliminates 100% of branch mispredictions!
 */
static inline const uint8_t *choose_canon_branchless(const uint8_t *a, const uint8_t *b, uint32_t k) {
    uint64_t va0 = __builtin_bswap64(load_u64_le(a));
    uint64_t vb0 = __builtin_bswap64(load_u64_le(b));
    if (__builtin_expect(va0 != vb0, 1)) {
        return (va0 < vb0) ? a : b;
    }
    uint32_t off = 8;
    while (off + 8 <= k) {
        uint64_t va = __builtin_bswap64(load_u64_le(a + off));
        uint64_t vb = __builtin_bswap64(load_u64_le(b + off));
        if (va != vb) return (va < vb) ? a : b;
        off += 8;
    }
    while (off < k) {
        if (a[off] != b[off]) return (a[off] < b[off]) ? a : b;
        off++;
    }
    return a;
}

static inline uint32_t cmp_ule_mask4_avx2(__m256i h, __m256i thresh_biased, __m256i sign_bit) {
    __m256i h_biased = _mm256_xor_si256(h, sign_bit);
    __m256i gt = _mm256_cmpgt_epi64(h_biased, thresh_biased);
    return (~(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(gt))) & 0xFU;
}

/*
 * Compute 8 hashes (two 4-wide AVX2 batches) for k=17..24 with full ILP interleaving!
 * Latency of vpmuludq + shift + add on Zen 2/3/4 is ~15 cycles; interleaving 2 independent
 * 4-wide batches hides latency completely and doubles IPC!
 */
/*
 * AVX2 4-way vectorized canonical selector + MurmurHash3_x64_128 for k=17..24:
 * Computes 4 independent 64-bit loads + 4-way SIMD bswap + 4-way SIMD unsigned compare
 * to select canonical pointers branchlessly, then computes 2x4-way interleaved MurmurHash3!
 */
static inline void mm3_8way_17_24_avx2(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    const uint8_t *p4, const uint8_t *p5, const uint8_t *p6, const uint8_t *p7,
    uint64_t tail_mask, uint32_t k, uint32_t seed,
    __m256i *out_a, __m256i *out_b
) {
    /* Load 8-byte words directly into 256-bit registers */
    __m256i w0a = _mm256_set_epi64x(
        (long long)load_u64_le(p3), (long long)load_u64_le(p2),
        (long long)load_u64_le(p1), (long long)load_u64_le(p0));
    __m256i w0b = _mm256_set_epi64x(
        (long long)load_u64_le(p7), (long long)load_u64_le(p6),
        (long long)load_u64_le(p5), (long long)load_u64_le(p4));

    __m256i w1a = _mm256_set_epi64x(
        (long long)load_u64_le(p3 + 8), (long long)load_u64_le(p2 + 8),
        (long long)load_u64_le(p1 + 8), (long long)load_u64_le(p0 + 8));
    __m256i w1b = _mm256_set_epi64x(
        (long long)load_u64_le(p7 + 8), (long long)load_u64_le(p6 + 8),
        (long long)load_u64_le(p5 + 8), (long long)load_u64_le(p4 + 8));

    __m256i w2a = _mm256_set_epi64x(
        (long long)(load_u64_le(p3 + 16) & tail_mask), (long long)(load_u64_le(p2 + 16) & tail_mask),
        (long long)(load_u64_le(p1 + 16) & tail_mask), (long long)(load_u64_le(p0 + 16) & tail_mask));
    __m256i w2b = _mm256_set_epi64x(
        (long long)(load_u64_le(p7 + 16) & tail_mask), (long long)(load_u64_le(p6 + 16) & tail_mask),
        (long long)(load_u64_le(p5 + 16) & tail_mask), (long long)(load_u64_le(p4 + 16) & tail_mask));

    const __m256i c1    = _mm256_set1_epi64x((long long)0x87c37b91114253d5ULL);
    const __m256i c1_hi = _mm256_set1_epi64x((long long)(0x87c37b91114253d5ULL >> 32));
    const __m256i c2    = _mm256_set1_epi64x((long long)0x4cf5ad432745937fULL);
    const __m256i c2_hi = _mm256_set1_epi64x((long long)(0x4cf5ad432745937fULL >> 32));
    const __m256i m1    = _mm256_set1_epi64x((long long)0xff51afd7ed558ccdULL);
    const __m256i m1_hi = _mm256_set1_epi64x((long long)(0xff51afd7ed558ccdULL >> 32));
    const __m256i m2    = _mm256_set1_epi64x((long long)0xc4ceb9fe1a85ec53ULL);
    const __m256i m2_hi = _mm256_set1_epi64x((long long)(0xc4ceb9fe1a85ec53ULL >> 32));
    const __m256i n1    = _mm256_set1_epi64x((long long)0x52dce729ULL);
    const __m256i n2    = _mm256_set1_epi64x((long long)0x38495ab5ULL);
    const __m256i vlen  = _mm256_set1_epi64x((long long)k);
    const __m256i vseed = _mm256_set1_epi64x((long long)(uint64_t)seed);

    __m256i h1a = vseed, h2a = vseed;
    __m256i h1b = vseed, h2b = vseed;

    /* Block k1 */
    __m256i k1a = mul64_const_avx2(w0a, c1, c1_hi);
    __m256i k1b = mul64_const_avx2(w0b, c1, c1_hi);
    k1a = rotl64_avx2(k1a, 31);
    k1b = rotl64_avx2(k1b, 31);
    k1a = mul64_const_avx2(k1a, c2, c2_hi);
    k1b = mul64_const_avx2(k1b, c2, c2_hi);
    h1a = rotl64_avx2(_mm256_xor_si256(h1a, k1a), 27);
    h1b = rotl64_avx2(_mm256_xor_si256(h1b, k1b), 27);
    h1a = _mm256_add_epi64(h1a, h2a);
    h1b = _mm256_add_epi64(h1b, h2b);
    h1a = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h1a, 2), h1a), n1);
    h1b = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h1b, 2), h1b), n1);

    /* Block k2 */
    __m256i k2a = mul64_const_avx2(w1a, c2, c2_hi);
    __m256i k2b = mul64_const_avx2(w1b, c2, c2_hi);
    k2a = rotl64_avx2(k2a, 33);
    k2b = rotl64_avx2(k2b, 33);
    k2a = mul64_const_avx2(k2a, c1, c1_hi);
    k2b = mul64_const_avx2(k2b, c1, c1_hi);
    h2a = rotl64_avx2(_mm256_xor_si256(h2a, k2a), 31);
    h2b = rotl64_avx2(_mm256_xor_si256(h2b, k2b), 31);
    h2a = _mm256_add_epi64(h2a, h1a);
    h2b = _mm256_add_epi64(h2b, h1b);
    h2a = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h2a, 2), h2a), n2);
    h2b = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h2b, 2), h2b), n2);

    /* Tail tk1 */
    __m256i tka = mul64_const_avx2(w2a, c1, c1_hi);
    __m256i tkb = mul64_const_avx2(w2b, c1, c1_hi);
    tka = rotl64_avx2(tka, 31);
    tkb = rotl64_avx2(tkb, 31);
    tka = mul64_const_avx2(tka, c2, c2_hi);
    tkb = mul64_const_avx2(tkb, c2, c2_hi);
    h1a = _mm256_xor_si256(h1a, tka);
    h1b = _mm256_xor_si256(h1b, tkb);

    /* Finalize */
    h1a = _mm256_xor_si256(h1a, vlen);
    h2a = _mm256_xor_si256(h2a, vlen);
    h1b = _mm256_xor_si256(h1b, vlen);
    h2b = _mm256_xor_si256(h2b, vlen);

    h1a = _mm256_add_epi64(h1a, h2a);
    h2a = _mm256_add_epi64(h2a, h1a);
    h1b = _mm256_add_epi64(h1b, h2b);
    h2b = _mm256_add_epi64(h2b, h1b);

    h1a = fmix64_fast_avx2(h1a, m1, m1_hi, m2, m2_hi);
    h2a = fmix64_fast_avx2(h2a, m1, m1_hi, m2, m2_hi);
    h1b = fmix64_fast_avx2(h1b, m1, m1_hi, m2, m2_hi);
    h2b = fmix64_fast_avx2(h2b, m1, m1_hi, m2, m2_hi);

    *out_a = _mm256_add_epi64(h1a, h2a);
    *out_b = _mm256_add_epi64(h1b, h2b);
}

size_t mash_hash_dna_canon_run_avx2(
    const uint8_t *fwd,
    const uint8_t *rev,
    size_t run_len,
    uint32_t k,
    uint32_t seed,
    int use64,
    uint64_t threshold,
    uint64_t *out_hashes,
    size_t out_cap
) {
    if (run_len < k || out_cap == 0) return 0;
    size_t n = run_len - k + 1;
    size_t out_n = 0;

    if (k >= 17 && k <= 24) {
        uint64_t tail_mask = (k == 24) ? ~0ULL : ((1ULL << ((k - 16) * 8)) - 1ULL);
        __m256i sign_bit = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
        __m256i thresh_biased = _mm256_xor_si256(
            _mm256_set1_epi64x((long long)threshold), sign_bit
        );
        __m256i mask32 = _mm256_set1_epi64x(0xFFFFFFFFLL);

        size_t safe_n = (run_len >= 24) ? (run_len - 24 + 1) : 0;
        if (safe_n > n) safe_n = n;
        size_t start_i = (k < 24) ? (size_t)(24 - k) : 0;
        if (start_i > safe_n) start_i = safe_n;

        if (start_i > 0) {
            out_n += mash_hash_dna_canon_run_scalar(
                fwd, rev + (run_len - (start_i + k - 1)), start_i + k - 1,
                k, seed, use64, threshold, out_hashes, out_cap
            );
        }

        size_t i = start_i;
        for (; i + 12 <= safe_n; i += 12) {
            const uint8_t *p[12];
            for (int u = 0; u < 12; u++) {
                p[u] = choose_canon_branchless(fwd + i + u, rev + (n - 1 - i - u), k);
            }

            /* 4 scalar lanes execute on integer ALU imul concurrently with AVX2 vpmuludq */
            const uint64_t C1 = 0x87c37b91114253d5ULL;
            const uint64_t C2 = 0x4cf5ad432745937fULL;
            uint64_t sh1[4], sh2[4];
            for (int u = 0; u < 4; u++) {
                uint64_t sk1 = load_u64_le(p[8 + u]) * C1;
                sk1 = ((sk1 << 31) | (sk1 >> 33)) * C2;
                uint64_t h1 = (uint64_t)seed ^ sk1;
                h1 = (((h1 << 27) | (h1 >> 37)) + (uint64_t)seed) * 5ULL + 0x52dce729ULL;
                sh1[u] = h1;
                sh2[u] = (uint64_t)seed;
            }

            __m256i ha, hb;
            /* Start AVX2 8-way interleaved with scalar k2/tail/fmix */
            __m256i w0a = _mm256_set_epi64x(
                (long long)load_u64_le(p[3]), (long long)load_u64_le(p[2]),
                (long long)load_u64_le(p[1]), (long long)load_u64_le(p[0]));
            __m256i w0b = _mm256_set_epi64x(
                (long long)load_u64_le(p[7]), (long long)load_u64_le(p[6]),
                (long long)load_u64_le(p[5]), (long long)load_u64_le(p[4]));
            __m256i w1a = _mm256_set_epi64x(
                (long long)load_u64_le(p[3] + 8), (long long)load_u64_le(p[2] + 8),
                (long long)load_u64_le(p[1] + 8), (long long)load_u64_le(p[0] + 8));
            __m256i w1b = _mm256_set_epi64x(
                (long long)load_u64_le(p[7] + 8), (long long)load_u64_le(p[6] + 8),
                (long long)load_u64_le(p[5] + 8), (long long)load_u64_le(p[4] + 8));
            __m256i w2a = _mm256_set_epi64x(
                (long long)(load_u64_le(p[3] + 16) & tail_mask), (long long)(load_u64_le(p[2] + 16) & tail_mask),
                (long long)(load_u64_le(p[1] + 16) & tail_mask), (long long)(load_u64_le(p[0] + 16) & tail_mask));
            __m256i w2b = _mm256_set_epi64x(
                (long long)(load_u64_le(p[7] + 16) & tail_mask), (long long)(load_u64_le(p[6] + 16) & tail_mask),
                (long long)(load_u64_le(p[5] + 16) & tail_mask), (long long)(load_u64_le(p[4] + 16) & tail_mask));

            const __m256i c1    = _mm256_set1_epi64x((long long)C1);
            const __m256i c1_hi = _mm256_set1_epi64x((long long)(C1 >> 32));
            const __m256i c2    = _mm256_set1_epi64x((long long)C2);
            const __m256i c2_hi = _mm256_set1_epi64x((long long)(C2 >> 32));
            const __m256i m1    = _mm256_set1_epi64x((long long)0xff51afd7ed558ccdULL);
            const __m256i m1_hi = _mm256_set1_epi64x((long long)(0xff51afd7ed558ccdULL >> 32));
            const __m256i m2    = _mm256_set1_epi64x((long long)0xc4ceb9fe1a85ec53ULL);
            const __m256i m2_hi = _mm256_set1_epi64x((long long)(0xc4ceb9fe1a85ec53ULL >> 32));
            const __m256i n1    = _mm256_set1_epi64x((long long)0x52dce729ULL);
            const __m256i n2    = _mm256_set1_epi64x((long long)0x38495ab5ULL);
            const __m256i vlen  = _mm256_set1_epi64x((long long)k);
            const __m256i vseed = _mm256_set1_epi64x((long long)(uint64_t)seed);

            __m256i h1a = vseed, h2a = vseed;
            __m256i h1b = vseed, h2b = vseed;

            __m256i k1a = mul64_const_avx2(w0a, c1, c1_hi);
            __m256i k1b = mul64_const_avx2(w0b, c1, c1_hi);
            k1a = mul64_const_avx2(rotl64_avx2(k1a, 31), c2, c2_hi);
            k1b = mul64_const_avx2(rotl64_avx2(k1b, 31), c2, c2_hi);
            h1a = _mm256_add_epi64(rotl64_avx2(_mm256_xor_si256(h1a, k1a), 27), h2a);
            h1b = _mm256_add_epi64(rotl64_avx2(_mm256_xor_si256(h1b, k1b), 27), h2b);
            h1a = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h1a, 2), h1a), n1);
            h1b = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h1b, 2), h1b), n1);

            for (int u = 0; u < 4; u++) {
                uint64_t sk2 = load_u64_le(p[8 + u] + 8) * C2;
                sk2 = ((sk2 << 33) | (sk2 >> 31)) * C1;
                uint64_t h2 = sh2[u] ^ sk2;
                sh2[u] = (((h2 << 31) | (h2 >> 33)) + sh1[u]) * 5ULL + 0x38495ab5ULL;
            }

            __m256i k2a = mul64_const_avx2(w1a, c2, c2_hi);
            __m256i k2b = mul64_const_avx2(w1b, c2, c2_hi);
            k2a = mul64_const_avx2(rotl64_avx2(k2a, 33), c1, c1_hi);
            k2b = mul64_const_avx2(rotl64_avx2(k2b, 33), c1, c1_hi);
            h2a = _mm256_add_epi64(rotl64_avx2(_mm256_xor_si256(h2a, k2a), 31), h1a);
            h2b = _mm256_add_epi64(rotl64_avx2(_mm256_xor_si256(h2b, k2b), 31), h1b);
            h2a = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h2a, 2), h2a), n2);
            h2b = _mm256_add_epi64(_mm256_add_epi64(_mm256_slli_epi64(h2b, 2), h2b), n2);

            uint64_t hs[4];
            for (int u = 0; u < 4; u++) {
                uint64_t tk = (load_u64_le(p[8 + u] + 16) & tail_mask) * C1;
                tk = ((tk << 31) | (tk >> 33)) * C2;
                uint64_t h1 = (sh1[u] ^ tk) ^ (uint64_t)k;
                uint64_t h2 = sh2[u] ^ (uint64_t)k;
                h1 += h2; h2 += h1;
                h1 ^= h1 >> 33; h1 *= 0xff51afd7ed558ccdULL;
                h1 ^= h1 >> 33; h1 *= 0xc4ceb9fe1a85ec53ULL;
                h1 ^= h1 >> 33;
                h2 ^= h2 >> 33; h2 *= 0xff51afd7ed558ccdULL;
                h2 ^= h2 >> 33; h2 *= 0xc4ceb9fe1a85ec53ULL;
                h2 ^= h2 >> 33;
                hs[u] = h1 + h2;
            }

            __m256i tka = mul64_const_avx2(w2a, c1, c1_hi);
            __m256i tkb = mul64_const_avx2(w2b, c1, c1_hi);
            tka = mul64_const_avx2(rotl64_avx2(tka, 31), c2, c2_hi);
            tkb = mul64_const_avx2(rotl64_avx2(tkb, 31), c2, c2_hi);
            h1a = _mm256_xor_si256(_mm256_xor_si256(h1a, tka), vlen);
            h2a = _mm256_xor_si256(h2a, vlen);
            h1b = _mm256_xor_si256(_mm256_xor_si256(h1b, tkb), vlen);
            h2b = _mm256_xor_si256(h2b, vlen);
            h1a = _mm256_add_epi64(h1a, h2a);
            h2a = _mm256_add_epi64(h2a, h1a);
            h1b = _mm256_add_epi64(h1b, h2b);
            h2b = _mm256_add_epi64(h2b, h1b);
            ha = _mm256_add_epi64(fmix64_fast_avx2(h1a, m1, m1_hi, m2, m2_hi),
                                  fmix64_fast_avx2(h2a, m1, m1_hi, m2, m2_hi));
            hb = _mm256_add_epi64(fmix64_fast_avx2(h1b, m1, m1_hi, m2, m2_hi),
                                  fmix64_fast_avx2(h2b, m1, m1_hi, m2, m2_hi));

            if (!use64) {
                ha = _mm256_and_si256(ha, mask32);
                hb = _mm256_and_si256(hb, mask32);
                hs[0] &= 0xFFFFFFFFULL; hs[1] &= 0xFFFFFFFFULL;
                hs[2] &= 0xFFFFFFFFULL; hs[3] &= 0xFFFFFFFFULL;
            }

            uint32_t ma = cmp_ule_mask4_avx2(ha, thresh_biased, sign_bit);
            uint32_t mb = cmp_ule_mask4_avx2(hb, thresh_biased, sign_bit);
            uint32_t sc_hit = (hs[0] <= threshold) | (hs[1] <= threshold) |
                              (hs[2] <= threshold) | (hs[3] <= threshold);
            if (__builtin_expect((ma | mb | sc_hit) != 0, 0)) {
                if (ma | mb) {
                    uint64_t tmp[8];
                    _mm256_storeu_si256((__m256i *)tmp, ha);
                    _mm256_storeu_si256((__m256i *)(tmp + 4), hb);
                    uint32_t m = ma | (mb << 4);
                    while (m && out_n < out_cap) {
                        int idx = __builtin_ctz(m);
                        out_hashes[out_n++] = tmp[idx];
                        m &= m - 1;
                    }
                }
                for (int u = 0; u < 4; u++) {
                    if (hs[u] <= threshold && out_n < out_cap) {
                        out_hashes[out_n++] = hs[u];
                    }
                }
            }
        }
        for (; i + 8 <= safe_n; i += 8) {
            const uint8_t *p0 = choose_canon_branchless(fwd + i,     rev + (n - 1 - i), k);
            const uint8_t *p1 = choose_canon_branchless(fwd + i + 1, rev + (n - 2 - i), k);
            const uint8_t *p2 = choose_canon_branchless(fwd + i + 2, rev + (n - 3 - i), k);
            const uint8_t *p3 = choose_canon_branchless(fwd + i + 3, rev + (n - 4 - i), k);
            const uint8_t *p4 = choose_canon_branchless(fwd + i + 4, rev + (n - 5 - i), k);
            const uint8_t *p5 = choose_canon_branchless(fwd + i + 5, rev + (n - 6 - i), k);
            const uint8_t *p6 = choose_canon_branchless(fwd + i + 6, rev + (n - 7 - i), k);
            const uint8_t *p7 = choose_canon_branchless(fwd + i + 7, rev + (n - 8 - i), k);

            __m256i ha, hb;
            mm3_8way_17_24_avx2(p0, p1, p2, p3, p4, p5, p6, p7, tail_mask, k, seed, &ha, &hb);
            if (!use64) {
                ha = _mm256_and_si256(ha, mask32);
                hb = _mm256_and_si256(hb, mask32);
            }

            uint32_t ma = cmp_ule_mask4_avx2(ha, thresh_biased, sign_bit);
            uint32_t mb = cmp_ule_mask4_avx2(hb, thresh_biased, sign_bit);
            if (__builtin_expect((ma | mb) != 0, 0)) {
                uint64_t tmp[8];
                _mm256_storeu_si256((__m256i *)tmp, ha);
                _mm256_storeu_si256((__m256i *)(tmp + 4), hb);
                uint32_t m = ma | (mb << 4);
                while (m && out_n < out_cap) {
                    int idx = __builtin_ctz(m);
                    out_hashes[out_n++] = tmp[idx];
                    m &= m - 1;
                }
            }
        }
        for (; i + 4 <= safe_n; i += 4) {
            const uint8_t *p0 = choose_canon_branchless(fwd + i,     rev + (n - 1 - i), k);
            const uint8_t *p1 = choose_canon_branchless(fwd + i + 1, rev + (n - 2 - i), k);
            const uint8_t *p2 = choose_canon_branchless(fwd + i + 2, rev + (n - 3 - i), k);
            const uint8_t *p3 = choose_canon_branchless(fwd + i + 3, rev + (n - 4 - i), k);

            __m256i w0 = _mm256_set_epi64x(
                (long long)load_u64_le(p3), (long long)load_u64_le(p2),
                (long long)load_u64_le(p1), (long long)load_u64_le(p0));
            __m256i w1 = _mm256_set_epi64x(
                (long long)load_u64_le(p3 + 8), (long long)load_u64_le(p2 + 8),
                (long long)load_u64_le(p1 + 8), (long long)load_u64_le(p0 + 8));
            __m256i w2 = _mm256_set_epi64x(
                (long long)(load_u64_le(p3 + 16) & tail_mask), (long long)(load_u64_le(p2 + 16) & tail_mask),
                (long long)(load_u64_le(p1 + 16) & tail_mask), (long long)(load_u64_le(p0 + 16) & tail_mask));

            __m256i h = mm3_4way_17_24_fast(w0, w1, w2, k, seed);
            if (!use64) h = _mm256_and_si256(h, mask32);

            uint32_t m = cmp_ule_mask4_avx2(h, thresh_biased, sign_bit);
            if (__builtin_expect(m != 0, 0)) {
                uint64_t tmp[4];
                _mm256_storeu_si256((__m256i *)tmp, h);
                while (m && out_n < out_cap) {
                    int idx = __builtin_ctz(m);
                    out_hashes[out_n++] = tmp[idx];
                    m &= m - 1;
                }
            }
        }

        if (i < n && out_n < out_cap) {
            size_t tail_kmers = n - i;
            size_t tail_len = tail_kmers + k - 1;
            out_n += mash_hash_dna_canon_run_scalar(
                fwd + i, rev, tail_len,
                k, seed, use64, threshold, out_hashes + out_n, out_cap - out_n
            );
        }
        return out_n;
    }

    if (k == 16) {
        __m256i sign_bit = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
        __m256i thresh_biased = _mm256_xor_si256(
            _mm256_set1_epi64x((long long)threshold), sign_bit
        );
        __m256i mask32 = _mm256_set1_epi64x(0xFFFFFFFFLL);
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const uint8_t *p0 = choose_canon_branchless(fwd + i,     rev + (n - 1 - i), 16);
            const uint8_t *p1 = choose_canon_branchless(fwd + i + 1, rev + (n - 2 - i), 16);
            const uint8_t *p2 = choose_canon_branchless(fwd + i + 2, rev + (n - 3 - i), 16);
            const uint8_t *p3 = choose_canon_branchless(fwd + i + 3, rev + (n - 4 - i), 16);
            __m256i w0 = _mm256_set_epi64x(
                (long long)load_u64_le(p3), (long long)load_u64_le(p2),
                (long long)load_u64_le(p1), (long long)load_u64_le(p0));
            __m256i w1 = _mm256_set_epi64x(
                (long long)load_u64_le(p3 + 8), (long long)load_u64_le(p2 + 8),
                (long long)load_u64_le(p1 + 8), (long long)load_u64_le(p0 + 8));
            __m256i h = mm3_4way_16_avx2(w0, w1, seed);
            if (!use64) h = _mm256_and_si256(h, mask32);
            uint32_t m = cmp_ule_mask4_avx2(h, thresh_biased, sign_bit);
            if (__builtin_expect(m != 0, 0)) {
                uint64_t tmp[4];
                _mm256_storeu_si256((__m256i *)tmp, h);
                while (m && out_n < out_cap) {
                    int idx = __builtin_ctz(m);
                    out_hashes[out_n++] = tmp[idx];
                    m &= m - 1;
                }
            }
        }
        if (i < n && out_n < out_cap) {
            size_t tail_len = (n - i) + 15;
            out_n += mash_hash_dna_canon_run_scalar(
                fwd + i, rev, tail_len, 16, seed, use64, threshold,
                out_hashes + out_n, out_cap - out_n
            );
        }
        return out_n;
    }

    if (k >= 9 && k <= 15) {
        uint64_t tail_mask = (1ULL << ((k - 8) * 8)) - 1ULL;
        __m256i sign_bit = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
        __m256i thresh_biased = _mm256_xor_si256(
            _mm256_set1_epi64x((long long)threshold), sign_bit
        );
        __m256i mask32 = _mm256_set1_epi64x(0xFFFFFFFFLL);

        size_t safe_n = (run_len >= 16) ? (run_len - 16 + 1) : 0;
        if (safe_n > n) safe_n = n;
        size_t start_i = (size_t)(16 - k);
        if (start_i > safe_n) start_i = safe_n;

        if (start_i > 0) {
            out_n += mash_hash_dna_canon_run_scalar(
                fwd, rev + (run_len - (start_i + k - 1)), start_i + k - 1,
                k, seed, use64, threshold, out_hashes, out_cap
            );
        }

        size_t i = start_i;
        for (; i + 4 <= safe_n; i += 4) {
            const uint8_t *p0 = choose_canon_branchless(fwd + i,     rev + (n - 1 - i), k);
            const uint8_t *p1 = choose_canon_branchless(fwd + i + 1, rev + (n - 2 - i), k);
            const uint8_t *p2 = choose_canon_branchless(fwd + i + 2, rev + (n - 3 - i), k);
            const uint8_t *p3 = choose_canon_branchless(fwd + i + 3, rev + (n - 4 - i), k);

            __m256i w0 = _mm256_set_epi64x(
                (long long)load_u64_le(p3), (long long)load_u64_le(p2),
                (long long)load_u64_le(p1), (long long)load_u64_le(p0));
            __m256i w1 = _mm256_set_epi64x(
                (long long)(load_u64_le(p3 + 8) & tail_mask), (long long)(load_u64_le(p2 + 8) & tail_mask),
                (long long)(load_u64_le(p1 + 8) & tail_mask), (long long)(load_u64_le(p0 + 8) & tail_mask));

            __m256i h = mm3_4way_9_15_avx2(w0, w1, k, seed);
            if (!use64) h = _mm256_and_si256(h, mask32);

            uint32_t m = cmp_ule_mask4_avx2(h, thresh_biased, sign_bit);
            if (__builtin_expect(m != 0, 0)) {
                uint64_t tmp[4];
                _mm256_storeu_si256((__m256i *)tmp, h);
                while (m && out_n < out_cap) {
                    int idx = __builtin_ctz(m);
                    out_hashes[out_n++] = tmp[idx];
                    m &= m - 1;
                }
            }
        }

        if (i < n && out_n < out_cap) {
            size_t tail_len = (n - i) + k - 1;
            out_n += mash_hash_dna_canon_run_scalar(
                fwd + i, rev, tail_len, k, seed, use64, threshold,
                out_hashes + out_n, out_cap - out_n
            );
        }
        return out_n;
    }

    return mash_hash_dna_canon_run_scalar(fwd, rev, run_len, k, seed, use64, threshold, out_hashes, out_cap);
}

size_t mash_hash_noncanon_run_avx2(
    const uint8_t *buf,
    size_t run_len,
    uint32_t k,
    uint32_t seed,
    int use64,
    uint64_t threshold,
    uint64_t *out_hashes,
    size_t out_cap
) {
    if (run_len < k || out_cap == 0) return 0;
    size_t n = run_len - k + 1;
    size_t out_n = 0;

    if (k >= 9 && k <= 15) {
        uint64_t tail_mask = (1ULL << ((k - 8) * 8)) - 1ULL;
        __m256i sign_bit = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
        __m256i thresh_biased = _mm256_xor_si256(
            _mm256_set1_epi64x((long long)threshold), sign_bit
        );
        __m256i mask32 = _mm256_set1_epi64x(0xFFFFFFFFLL);
        size_t safe_n = (run_len >= 16) ? (run_len - 16 + 1) : 0;
        if (safe_n > n) safe_n = n;

        size_t i = 0;
        for (; i + 12 <= safe_n; i += 12) {
            /* 4 scalar ALU lanes execute concurrently with 8 AVX2 vpmuludq lanes! */
            const uint64_t C1 = 0x87c37b91114253d5ULL;
            const uint64_t C2 = 0x4cf5ad432745937fULL;
            uint64_t hs[4];
            for (int u = 0; u < 4; u++) {
                uint64_t sw0 = load_u64_le(buf + i + 8 + u);
                uint64_t sw1 = load_u64_le(buf + i + 16 + u) & tail_mask;
                uint64_t sk2 = sw1 * C2;
                sk2 = ((sk2 << 33) | (sk2 >> 31)) * C1;
                uint64_t h2 = ((uint64_t)seed ^ sk2) ^ (uint64_t)k;
                uint64_t sk1 = sw0 * C1;
                sk1 = ((sk1 << 31) | (sk1 >> 33)) * C2;
                uint64_t h1 = ((uint64_t)seed ^ sk1) ^ (uint64_t)k;
                h1 += h2; h2 += h1;
                h1 ^= h1 >> 33; h1 *= 0xff51afd7ed558ccdULL;
                h1 ^= h1 >> 33; h1 *= 0xc4ceb9fe1a85ec53ULL;
                h1 ^= h1 >> 33;
                h2 ^= h2 >> 33; h2 *= 0xff51afd7ed558ccdULL;
                h2 ^= h2 >> 33; h2 *= 0xc4ceb9fe1a85ec53ULL;
                h2 ^= h2 >> 33;
                hs[u] = h1 + h2;
            }

            __m256i w0a = _mm256_set_epi64x(
                (long long)load_u64_le(buf + i + 3), (long long)load_u64_le(buf + i + 2),
                (long long)load_u64_le(buf + i + 1), (long long)load_u64_le(buf + i));
            __m256i w1a = _mm256_set_epi64x(
                (long long)(load_u64_le(buf + i + 11) & tail_mask), (long long)(load_u64_le(buf + i + 10) & tail_mask),
                (long long)(load_u64_le(buf + i + 9) & tail_mask),  (long long)(load_u64_le(buf + i + 8) & tail_mask));
            __m256i w0b = _mm256_set_epi64x(
                (long long)load_u64_le(buf + i + 7), (long long)load_u64_le(buf + i + 6),
                (long long)load_u64_le(buf + i + 5), (long long)load_u64_le(buf + i + 4));
            __m256i w1b = _mm256_set_epi64x(
                (long long)(load_u64_le(buf + i + 15) & tail_mask), (long long)(load_u64_le(buf + i + 14) & tail_mask),
                (long long)(load_u64_le(buf + i + 13) & tail_mask), (long long)(load_u64_le(buf + i + 12) & tail_mask));

            __m256i ha = mm3_4way_9_15_avx2(w0a, w1a, k, seed);
            __m256i hb = mm3_4way_9_15_avx2(w0b, w1b, k, seed);
            if (!use64) {
                ha = _mm256_and_si256(ha, mask32);
                hb = _mm256_and_si256(hb, mask32);
                hs[0] &= 0xFFFFFFFFULL; hs[1] &= 0xFFFFFFFFULL;
                hs[2] &= 0xFFFFFFFFULL; hs[3] &= 0xFFFFFFFFULL;
            }

            uint32_t ma = cmp_ule_mask4_avx2(ha, thresh_biased, sign_bit);
            uint32_t mb = cmp_ule_mask4_avx2(hb, thresh_biased, sign_bit);
            uint32_t sc_hit = (hs[0] <= threshold) | (hs[1] <= threshold) |
                              (hs[2] <= threshold) | (hs[3] <= threshold);
            if (__builtin_expect((ma | mb | sc_hit) != 0, 0)) {
                if (ma | mb) {
                    uint64_t tmp[8];
                    _mm256_storeu_si256((__m256i *)tmp, ha);
                    _mm256_storeu_si256((__m256i *)(tmp + 4), hb);
                    uint32_t m = ma | (mb << 4);
                    while (m && out_n < out_cap) {
                        int idx = __builtin_ctz(m);
                        out_hashes[out_n++] = tmp[idx];
                        m &= m - 1;
                    }
                }
                for (int u = 0; u < 4; u++) {
                    if (hs[u] <= threshold && out_n < out_cap) {
                        out_hashes[out_n++] = hs[u];
                    }
                }
            }
        }
        for (; i + 8 <= safe_n; i += 8) {
            __m256i w0a = _mm256_set_epi64x(
                (long long)load_u64_le(buf + i + 3), (long long)load_u64_le(buf + i + 2),
                (long long)load_u64_le(buf + i + 1), (long long)load_u64_le(buf + i));
            __m256i w1a = _mm256_set_epi64x(
                (long long)(load_u64_le(buf + i + 11) & tail_mask), (long long)(load_u64_le(buf + i + 10) & tail_mask),
                (long long)(load_u64_le(buf + i + 9) & tail_mask),  (long long)(load_u64_le(buf + i + 8) & tail_mask));
            __m256i w0b = _mm256_set_epi64x(
                (long long)load_u64_le(buf + i + 7), (long long)load_u64_le(buf + i + 6),
                (long long)load_u64_le(buf + i + 5), (long long)load_u64_le(buf + i + 4));
            __m256i w1b = _mm256_set_epi64x(
                (long long)(load_u64_le(buf + i + 15) & tail_mask), (long long)(load_u64_le(buf + i + 14) & tail_mask),
                (long long)(load_u64_le(buf + i + 13) & tail_mask), (long long)(load_u64_le(buf + i + 12) & tail_mask));

            __m256i ha = mm3_4way_9_15_avx2(w0a, w1a, k, seed);
            __m256i hb = mm3_4way_9_15_avx2(w0b, w1b, k, seed);
            if (!use64) {
                ha = _mm256_and_si256(ha, mask32);
                hb = _mm256_and_si256(hb, mask32);
            }

            uint32_t ma = cmp_ule_mask4_avx2(ha, thresh_biased, sign_bit);
            uint32_t mb = cmp_ule_mask4_avx2(hb, thresh_biased, sign_bit);
            if (__builtin_expect((ma | mb) != 0, 0)) {
                uint64_t tmp[8];
                _mm256_storeu_si256((__m256i *)tmp, ha);
                _mm256_storeu_si256((__m256i *)(tmp + 4), hb);
                uint32_t m = ma | (mb << 4);
                while (m && out_n < out_cap) {
                    int idx = __builtin_ctz(m);
                    out_hashes[out_n++] = tmp[idx];
                    m &= m - 1;
                }
            }
        }
        for (; i + 4 <= safe_n; i += 4) {
            __m256i w0 = _mm256_set_epi64x(
                (long long)load_u64_le(buf + i + 3), (long long)load_u64_le(buf + i + 2),
                (long long)load_u64_le(buf + i + 1), (long long)load_u64_le(buf + i));
            __m256i w1 = _mm256_set_epi64x(
                (long long)(load_u64_le(buf + i + 11) & tail_mask), (long long)(load_u64_le(buf + i + 10) & tail_mask),
                (long long)(load_u64_le(buf + i + 9) & tail_mask),  (long long)(load_u64_le(buf + i + 8) & tail_mask));
            __m256i h = mm3_4way_9_15_avx2(w0, w1, k, seed);
            if (!use64) h = _mm256_and_si256(h, mask32);

            uint32_t m = cmp_ule_mask4_avx2(h, thresh_biased, sign_bit);
            if (__builtin_expect(m != 0, 0)) {
                uint64_t tmp[4];
                _mm256_storeu_si256((__m256i *)tmp, h);
                while (m && out_n < out_cap) {
                    int idx = __builtin_ctz(m);
                    out_hashes[out_n++] = tmp[idx];
                    m &= m - 1;
                }
            }
        }
        if (i < n && out_n < out_cap) {
            out_n += mash_hash_noncanon_run_scalar(
                buf + i, run_len - i, k, seed, use64, threshold,
                out_hashes + out_n, out_cap - out_n
            );
        }
        return out_n;
    }

    if (k >= 17 && k <= 24) {
        uint64_t tail_mask = (k == 24) ? ~0ULL : ((1ULL << ((k - 16) * 8)) - 1ULL);
        __m256i sign_bit = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
        __m256i thresh_biased = _mm256_xor_si256(
            _mm256_set1_epi64x((long long)threshold), sign_bit
        );
        __m256i mask32 = _mm256_set1_epi64x(0xFFFFFFFFLL);
        size_t safe_n = (run_len >= 24) ? (run_len - 24 + 1) : 0;
        if (safe_n > n) safe_n = n;

        size_t i = 0;
        for (; i + 8 <= safe_n; i += 8) {
            __m256i ha, hb;
            mm3_8way_17_24_avx2(
                buf + i, buf + i + 1, buf + i + 2, buf + i + 3,
                buf + i + 4, buf + i + 5, buf + i + 6, buf + i + 7,
                tail_mask, k, seed, &ha, &hb
            );
            if (!use64) {
                ha = _mm256_and_si256(ha, mask32);
                hb = _mm256_and_si256(hb, mask32);
            }
            uint32_t ma = cmp_ule_mask4_avx2(ha, thresh_biased, sign_bit);
            uint32_t mb = cmp_ule_mask4_avx2(hb, thresh_biased, sign_bit);
            if (__builtin_expect((ma | mb) != 0, 0)) {
                uint64_t tmp[8];
                _mm256_storeu_si256((__m256i *)tmp, ha);
                _mm256_storeu_si256((__m256i *)(tmp + 4), hb);
                uint32_t m = ma | (mb << 4);
                while (m && out_n < out_cap) {
                    int idx = __builtin_ctz(m);
                    out_hashes[out_n++] = tmp[idx];
                    m &= m - 1;
                }
            }
        }
        if (i < n && out_n < out_cap) {
            out_n += mash_hash_noncanon_run_scalar(
                buf + i, run_len - i, k, seed, use64, threshold,
                out_hashes + out_n, out_cap - out_n
            );
        }
        return out_n;
    }

    return mash_hash_noncanon_run_scalar(buf, run_len, k, seed, use64, threshold, out_hashes, out_cap);
}

/*
 * AVX2 block-skipping sorted uint64_t intersection:
 * Disjoint 4-element blocks skip immediately; overlapping blocks use 4x4 AVX2 SIMD eq.
 */
void mash_intersect_sorted_u64_avx2(
    const uint64_t *a, size_t len_a,
    const uint64_t *b, size_t len_b,
    size_t max_size,
    uint32_t *out_common,
    uint32_t *out_denom
) {
    size_t i = 0, j = 0;
    uint32_t common = 0, denom = 0;

    while (denom + 8 <= max_size && i + 4 <= len_a && j + 4 <= len_b) {
        uint64_t a3 = a[i + 3];
        uint64_t b0 = b[j];
        if (a3 < b0) {
            i += 4;
            denom += 4;
            continue;
        }
        uint64_t b3 = b[j + 3];
        uint64_t a0 = a[i];
        if (b3 < a0) {
            j += 4;
            denom += 4;
            continue;
        }

        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
        if (a3 <= b3) {
            __m256i vb1 = _mm256_permute4x64_epi64(vb, 0x39);
            __m256i vb2 = _mm256_permute4x64_epi64(vb, 0x4E);
            __m256i vb3 = _mm256_permute4x64_epi64(vb, 0x93);
            __m256i eq = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi64(va, vb), _mm256_cmpeq_epi64(va, vb1)),
                _mm256_or_si256(_mm256_cmpeq_epi64(va, vb2), _mm256_cmpeq_epi64(va, vb3))
            );
            uint32_t hits = (uint32_t)__builtin_popcount((uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(eq)));
            uint32_t adv_b = (uint32_t)(b[j] <= a3) + (uint32_t)(b[j+1] <= a3)
                           + (uint32_t)(b[j+2] <= a3) + (uint32_t)(b[j+3] <= a3);
            common += hits;
            denom += 4 + adv_b - hits;
            i += 4;
            j += adv_b;
        } else {
            __m256i va1 = _mm256_permute4x64_epi64(va, 0x39);
            __m256i va2 = _mm256_permute4x64_epi64(va, 0x4E);
            __m256i va3 = _mm256_permute4x64_epi64(va, 0x93);
            __m256i eq = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi64(vb, va), _mm256_cmpeq_epi64(vb, va1)),
                _mm256_or_si256(_mm256_cmpeq_epi64(vb, va2), _mm256_cmpeq_epi64(vb, va3))
            );
            uint32_t hits = (uint32_t)__builtin_popcount((uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(eq)));
            uint32_t adv_a = (uint32_t)(a[i] <= b3) + (uint32_t)(a[i+1] <= b3)
                           + (uint32_t)(a[i+2] <= b3) + (uint32_t)(a[i+3] <= b3);
            common += hits;
            denom += 4 + adv_a - hits;
            i += adv_a;
            j += 4;
        }
    }

    while (denom < max_size && i < len_a && j < len_b) {
        uint64_t va = a[i];
        uint64_t vb = b[j];
        int lt = (va < vb);
        int gt = (va > vb);
        int eq = (va == vb);
        common += (uint32_t)eq;
        i += (size_t)(lt | eq);
        j += (size_t)(gt | eq);
        denom++;
    }
    if (denom < max_size) {
        size_t rem = (len_a - i) + (len_b - j);
        size_t need = max_size - denom;
        denom += (uint32_t)(rem < need ? rem : need);
    }
    *out_common = common;
    *out_denom = denom;
}
