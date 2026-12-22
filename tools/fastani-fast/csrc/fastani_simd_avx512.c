#include "fastani_simd.h"
#include <immintrin.h>
#include <string.h>

size_t fastani_prep_seq_avx512(
    const uint8_t *src, size_t len,
    uint8_t *fwd_upper, uint8_t *rc_upper, uint8_t *is_bad) {
    size_t i = 0;
    size_t bad = 0;

    const __m512i v_case = _mm512_set1_epi8(0x20);
    const __m512i v_a = _mm512_set1_epi8('a');
    const __m512i v_c = _mm512_set1_epi8('c');
    const __m512i v_g = _mm512_set1_epi8('g');
    const __m512i v_t = _mm512_set1_epi8('t');
    const __m512i v_n = _mm512_set1_epi8('N');
    const __m512i v_mask7 = _mm512_set1_epi8(0x07);
    const __m512i v_one = _mm512_set1_epi8(1);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_rc_lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
        'N', 'T', 'N', 'G', 'A', 'N', 'N', 'C',
        'N', 'N', 'N', 'N', 'N', 'N', 'N', 'N'));
    const __m512i v_rev16 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0));

    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i lo = _mm512_or_si512(v, v_case);
        __mmask64 valid = _mm512_cmpeq_epi8_mask(lo, v_a)
                        | _mm512_cmpeq_epi8_mask(lo, v_c)
                        | _mm512_cmpeq_epi8_mask(lo, v_g)
                        | _mm512_cmpeq_epi8_mask(lo, v_t);

        __m512i up = _mm512_mask_mov_epi8(v_n, valid, _mm512_andnot_si512(v_case, v));
        _mm512_storeu_si512((void *)(fwd_upper + i), up);

        __m512i idx = _mm512_and_si512(up, v_mask7);
        __m512i comp = _mm512_mask_mov_epi8(v_n, valid, _mm512_shuffle_epi8(v_rc_lut, idx));
        /* Reverse all 64 bytes using 16-byte shuffle + 4x128-bit lane reversal */
        __m512i rev_lanes = _mm512_shuffle_epi8(comp, v_rev16);
        __m512i rev = _mm512_shuffle_i64x2(rev_lanes, rev_lanes, 0x1B);
        _mm512_storeu_si512((void *)(rc_upper + len - 64 - i), rev);

        if (valid == ~0ULL) {
            _mm512_storeu_si512((void *)(is_bad + i), v_zero);
        } else {
            __m512i badv = _mm512_mask_mov_epi8(v_zero, (__mmask64)(~valid), v_one);
            _mm512_storeu_si512((void *)(is_bad + i), badv);
            bad += (size_t)__builtin_popcountll(~valid);
        }
    }

    for (; i < len; ++i) {
        uint8_t c = src[i];
        uint8_t up = 'N', rc = 'N', b = 0;
        switch (c) {
            case 'A': case 'a': up = 'A'; rc = 'T'; break;
            case 'C': case 'c': up = 'C'; rc = 'G'; break;
            case 'G': case 'g': up = 'G'; rc = 'C'; break;
            case 'T': case 't': up = 'T'; rc = 'A'; break;
            default: b = 1; bad++; break;
        }
        fwd_upper[i] = up;
        rc_upper[len - 1 - i] = rc;
        is_bad[i] = b;
    }
    return bad;
}

static inline __m512i fmix64_avx512(__m512i k) {
    const __m512i m1 = _mm512_set1_epi64((long long)0xff51afd7ed558ccdULL);
    const __m512i m2 = _mm512_set1_epi64((long long)0xc4ceb9fe1a85ec53ULL);
    k = _mm512_xor_si512(k, _mm512_srli_epi64(k, 33));
    k = _mm512_mullo_epi64(k, m1);
    k = _mm512_xor_si512(k, _mm512_srli_epi64(k, 33));
    k = _mm512_mullo_epi64(k, m2);
    k = _mm512_xor_si512(k, _mm512_srli_epi64(k, 33));
    return k;
}

static inline __m256i mm3_k16_8x_avx512(__m512i k1, __m512i k2) {
    const __m512i c1 = _mm512_set1_epi64((long long)0x87c37b91114253d5ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x4cf5ad432745937fULL);
    const __m512i v_five = _mm512_set1_epi64(5);
    const __m512i v_add1 = _mm512_set1_epi64((long long)0x52dce729ULL);
    const __m512i v_add2 = _mm512_set1_epi64((long long)0x38495ab5ULL);
    const __m512i v_len = _mm512_set1_epi64(16);

    __m512i h1 = _mm512_set1_epi64(42);
    __m512i h2 = _mm512_set1_epi64(42);

    k1 = _mm512_mullo_epi64(k1, c1);
    k1 = _mm512_rol_epi64(k1, 31);
    k1 = _mm512_mullo_epi64(k1, c2);
    h1 = _mm512_xor_si512(h1, k1);
    h1 = _mm512_rol_epi64(h1, 27);
    h1 = _mm512_add_epi64(h1, h2);
    h1 = _mm512_add_epi64(_mm512_mullo_epi64(h1, v_five), v_add1);

    k2 = _mm512_mullo_epi64(k2, c2);
    k2 = _mm512_rol_epi64(k2, 33);
    k2 = _mm512_mullo_epi64(k2, c1);
    h2 = _mm512_xor_si512(h2, k2);
    h2 = _mm512_rol_epi64(h2, 31);
    h2 = _mm512_add_epi64(h2, h1);
    h2 = _mm512_add_epi64(_mm512_mullo_epi64(h2, v_five), v_add2);

    h1 = _mm512_xor_si512(h1, v_len);
    h2 = _mm512_xor_si512(h2, v_len);
    h1 = _mm512_add_epi64(h1, h2);
    h2 = _mm512_add_epi64(h2, h1);
    h1 = fmix64_avx512(h1);
    h2 = fmix64_avx512(h2);
    h1 = _mm512_add_epi64(h1, h2);
    return _mm512_cvtepi64_epi32(h1);
}

static inline uint64_t load_u64_unaligned(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

void fastani_hash_kmers_avx512(
    const uint8_t *fwd_upper, const uint8_t *rc_upper,
    size_t len, uint32_t k, uint32_t *out_hashes) {
    if (k != 16 || len < 16) {
        fastani_hash_kmers_scalar(fwd_upper, rc_upper, len, k, out_hashes);
        return;
    }
    size_t n = len - 16 + 1;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        size_t r = len - 16 - i;
        __m512i fk1 = _mm512_set_epi64(
            (long long)load_u64_unaligned(fwd_upper + i + 7),
            (long long)load_u64_unaligned(fwd_upper + i + 6),
            (long long)load_u64_unaligned(fwd_upper + i + 5),
            (long long)load_u64_unaligned(fwd_upper + i + 4),
            (long long)load_u64_unaligned(fwd_upper + i + 3),
            (long long)load_u64_unaligned(fwd_upper + i + 2),
            (long long)load_u64_unaligned(fwd_upper + i + 1),
            (long long)load_u64_unaligned(fwd_upper + i));
        __m512i fk2 = _mm512_set_epi64(
            (long long)load_u64_unaligned(fwd_upper + i + 15),
            (long long)load_u64_unaligned(fwd_upper + i + 14),
            (long long)load_u64_unaligned(fwd_upper + i + 13),
            (long long)load_u64_unaligned(fwd_upper + i + 12),
            (long long)load_u64_unaligned(fwd_upper + i + 11),
            (long long)load_u64_unaligned(fwd_upper + i + 10),
            (long long)load_u64_unaligned(fwd_upper + i + 9),
            (long long)load_u64_unaligned(fwd_upper + i + 8));

        __m512i rk1 = _mm512_set_epi64(
            (long long)load_u64_unaligned(rc_upper + r - 7),
            (long long)load_u64_unaligned(rc_upper + r - 6),
            (long long)load_u64_unaligned(rc_upper + r - 5),
            (long long)load_u64_unaligned(rc_upper + r - 4),
            (long long)load_u64_unaligned(rc_upper + r - 3),
            (long long)load_u64_unaligned(rc_upper + r - 2),
            (long long)load_u64_unaligned(rc_upper + r - 1),
            (long long)load_u64_unaligned(rc_upper + r));
        __m512i rk2 = _mm512_set_epi64(
            (long long)load_u64_unaligned(rc_upper + r + 1),
            (long long)load_u64_unaligned(rc_upper + r + 2),
            (long long)load_u64_unaligned(rc_upper + r + 3),
            (long long)load_u64_unaligned(rc_upper + r + 4),
            (long long)load_u64_unaligned(rc_upper + r + 5),
            (long long)load_u64_unaligned(rc_upper + r + 6),
            (long long)load_u64_unaligned(rc_upper + r + 7),
            (long long)load_u64_unaligned(rc_upper + r + 8));

        __m256i hf = mm3_k16_8x_avx512(fk1, fk2);
        __m256i hr = mm3_k16_8x_avx512(rk1, rk2);
        __m256i hmin = _mm256_min_epu32(hf, hr);
        _mm256_storeu_si256((__m256i *)(out_hashes + i), hmin);
    }
    if (i < n) {
        fastani_hash_kmers_scalar(
            fwd_upper + i,
            rc_upper,
            len - i,
            16,
            out_hashes + i);
    }
}
