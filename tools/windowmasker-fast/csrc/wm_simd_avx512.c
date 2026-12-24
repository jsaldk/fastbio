#include "wm_simd.h"
#include <immintrin.h>

/*
 * AVX-512 kernels — strictly unaligned loads/stores (_mm512_loadu_* / _mm512_storeu_*),
 * zero aligned zmm memory operands.
 */

int wm_encode_dna_strict_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i v_or   = _mm512_set1_epi8(0x20);
    const __m512i v_a    = _mm512_set1_epi8('a');
    const __m512i v_c    = _mm512_set1_epi8('c');
    const __m512i v_g    = _mm512_set1_epi8('g');
    const __m512i v_t    = _mm512_set1_epi8('t');
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_1    = _mm512_set1_epi8(1);
    const __m512i v_2    = _mm512_set1_epi8(2);
    const __m512i v_3    = _mm512_set1_epi8(3);
    const __m512i v_4    = _mm512_set1_epi8(4);

    uint64_t any_bad_mask = 0ULL;
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i low = _mm512_or_si512(v, v_or);
        __mmask64 ma = _mm512_cmpeq_epi8_mask(low, v_a);
        __mmask64 mc = _mm512_cmpeq_epi8_mask(low, v_c);
        __mmask64 mg = _mm512_cmpeq_epi8_mask(low, v_g);
        __mmask64 mt = _mm512_cmpeq_epi8_mask(low, v_t);
        uint64_t valid = (uint64_t)(ma | mc | mg | mt);
        any_bad_mask |= (~valid);

        __m512i out = _mm512_mask_mov_epi8(v_4, ma, v_zero);
        out = _mm512_mask_mov_epi8(out, mc, v_1);
        out = _mm512_mask_mov_epi8(out, mg, v_2);
        out = _mm512_mask_mov_epi8(out, mt, v_3);
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    int any_bad = (any_bad_mask != 0ULL) ? 1 : 0;
    if (i < len) {
        any_bad |= wm_encode_dna_strict_scalar(src + i, dst + i, len - i);
    }
    return any_bad;
}

int wm_encode_dna_dust_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i v_or   = _mm512_set1_epi8(0x20);
    const __m512i v_c    = _mm512_set1_epi8('c');
    const __m512i v_g    = _mm512_set1_epi8('g');
    const __m512i v_t    = _mm512_set1_epi8('t');
    const __m512i v_u    = _mm512_set1_epi8('u');
    const __m512i v_n    = _mm512_set1_epi8('n');
    const __m512i v_dash = _mm512_set1_epi8('-');
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_1    = _mm512_set1_epi8(1);
    const __m512i v_2    = _mm512_set1_epi8(2);
    const __m512i v_3    = _mm512_set1_epi8(3);
    const __m512i v_4    = _mm512_set1_epi8(4);

    uint64_t any_n_mask = 0ULL;
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i low = _mm512_or_si512(v, v_or);
        __mmask64 mc = _mm512_cmpeq_epi8_mask(low, v_c);
        __mmask64 mg = _mm512_cmpeq_epi8_mask(low, v_g);
        __mmask64 mt = _mm512_cmpeq_epi8_mask(low, v_t) | _mm512_cmpeq_epi8_mask(low, v_u);
        __mmask64 mn = _mm512_cmpeq_epi8_mask(low, v_n) | _mm512_cmpeq_epi8_mask(v, v_dash);
        any_n_mask |= (uint64_t)mn;

        __m512i out = _mm512_mask_mov_epi8(v_zero, mc, v_1);
        out = _mm512_mask_mov_epi8(out, mg, v_2);
        out = _mm512_mask_mov_epi8(out, mt, v_3);
        out = _mm512_mask_mov_epi8(out, mn, v_4);
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    int any_n = (any_n_mask != 0ULL) ? 1 : 0;
    if (i < len) {
        any_n |= wm_encode_dna_dust_scalar(src + i, dst + i, len - i);
    }
    return any_n;
}

void wm_pack_triplets_avx512(const uint8_t *dna, uint8_t *tri, size_t len) {
    if (len < 3) return;
    size_t n = len - 2;
    size_t i = 0;
    const __m512i m4 = _mm512_set1_epi8(0x30);
    const __m512i m2 = _mm512_set1_epi8(0x0C);
    for (; i + 64 <= n; i += 64) {
        __m512i a = _mm512_loadu_si512((const void *)(dna + i));
        __m512i b = _mm512_loadu_si512((const void *)(dna + i + 1));
        __m512i c = _mm512_loadu_si512((const void *)(dna + i + 2));
        __m512i s4 = _mm512_and_si512(_mm512_slli_epi16(a, 4), m4);
        __m512i s2 = _mm512_and_si512(_mm512_slli_epi16(b, 2), m2);
        __m512i res = _mm512_or_si512(_mm512_or_si512(s4, s2), c);
        _mm512_storeu_si512((void *)(tri + i), res);
    }
    for (; i < n; ++i) {
        tri[i] = (uint8_t)((dna[i] << 4) | (dna[i + 1] << 2) | dna[i + 2]);
    }
}

void wm_normalize_upper_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i v_a  = _mm512_set1_epi8('a');
    const __m512i v_z  = _mm512_set1_epi8('z');
    const __m512i v_32 = _mm512_set1_epi8(32);
    const __m512i v_U  = _mm512_set1_epi8('U');
    const __m512i v_T  = _mm512_set1_epi8('T');
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 is_low = _mm512_cmpge_epu8_mask(v, v_a) & _mm512_cmple_epu8_mask(v, v_z);
        __m512i up = _mm512_mask_sub_epi8(v, is_low, v, v_32);
        __mmask64 is_u = _mm512_cmpeq_epi8_mask(up, v_U);
        up = _mm512_mask_mov_epi8(up, is_u, v_T);
        _mm512_storeu_si512((void *)(dst + i), up);
    }
    if (i < len) {
        wm_normalize_upper_scalar(src + i, dst + i, len - i);
    }
}

void wm_extract_canon_batch_avx512(
    const uint8_t *dna,
    size_t len,
    uint32_t unit_len,
    uint32_t *out_canon
) {
    if (len < (size_t)unit_len || unit_len == 0 || unit_len > 16) return;
    size_t n_out = len - (size_t)unit_len + 1u;
    const __m512i v_3 = _mm512_set1_epi32(3);
    size_t i = 0;
    for (; i + 16 <= n_out; i += 16) {
        __m512i u = _mm512_setzero_si512();
        __m512i rc = _mm512_setzero_si512();
        for (uint32_t j = 0; j < unit_len; ++j) {
            __m128i bf = _mm_loadu_si128((const __m128i *)(dna + i + j));
            __m512i bf32 = _mm512_cvtepu8_epi32(bf);
            u = _mm512_or_si512(_mm512_slli_epi32(u, 2), bf32);

            __m128i br = _mm_loadu_si128((const __m128i *)(dna + i + (unit_len - 1u - j)));
            __m512i br32 = _mm512_xor_si512(_mm512_cvtepu8_epi32(br), v_3);
            rc = _mm512_or_si512(_mm512_slli_epi32(rc, 2), br32);
        }
        __m512i c = _mm512_min_epu32(u, rc);
        _mm512_storeu_si512((void *)(out_canon + i), c);
    }
    if (i < n_out) {
        wm_extract_canon_batch_scalar(dna + i, len - i, unit_len, out_canon + i);
    }
}

void wm_classify_prefix_windows_avx512(
    const uint32_t *prefix,
    size_t n_win,
    uint32_t k_units,
    uint32_t ext_sum,
    uint32_t thr_sum,
    uint16_t *out_ext_bits,
    uint16_t *out_trig_bits
) {
    const __m512i v_ext = _mm512_set1_epi32((int)ext_sum);
    const __m512i v_thr = _mm512_set1_epi32((int)thr_sum);
    size_t n_full = n_win >> 4;
    for (size_t g = 0; g < n_full; ++g) {
        size_t base = g << 4;
        __m512i p_hi = _mm512_loadu_si512((const void *)(prefix + base + k_units));
        __m512i p_lo = _mm512_loadu_si512((const void *)(prefix + base));
        __m512i s = _mm512_sub_epi32(p_hi, p_lo);
        __mmask16 tb = _mm512_cmpge_epu32_mask(s, v_thr);
        __mmask16 eb = tb | _mm512_cmpge_epu32_mask(s, v_ext);
        out_ext_bits[g] = (uint16_t)eb;
        out_trig_bits[g] = (uint16_t)tb;
    }
    size_t rem_base = n_full << 4;
    if (rem_base < n_win) {
        uint16_t eb = 0u;
        uint16_t tb = 0u;
        size_t lim = n_win - rem_base;
        for (size_t j = 0; j < lim; ++j) {
            uint32_t s = prefix[rem_base + j + k_units] - prefix[rem_base + j];
            if (s >= thr_sum) {
                tb |= (uint16_t)(1u << j);
                eb |= (uint16_t)(1u << j);
            } else if (s >= ext_sum) {
                eb |= (uint16_t)(1u << j);
            }
        }
        out_ext_bits[n_full] = eb;
        out_trig_bits[n_full] = tb;
    }
}
