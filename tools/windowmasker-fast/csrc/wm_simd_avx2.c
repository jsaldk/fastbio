#include "wm_simd.h"
#include <immintrin.h>

/* AVX2 kernels — strictly unaligned loads/stores (_mm256_loadu_* / _mm256_storeu_*). */

int wm_encode_dna_strict_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i v_or   = _mm256_set1_epi8(0x20);
    const __m256i v_a    = _mm256_set1_epi8('a');
    const __m256i v_c    = _mm256_set1_epi8('c');
    const __m256i v_g    = _mm256_set1_epi8('g');
    const __m256i v_t    = _mm256_set1_epi8('t');
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_1    = _mm256_set1_epi8(1);
    const __m256i v_2    = _mm256_set1_epi8(2);
    const __m256i v_3    = _mm256_set1_epi8(3);
    const __m256i v_4    = _mm256_set1_epi8(4);

    int any_bad_bits = 0;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i low = _mm256_or_si256(v, v_or);
        __m256i ma = _mm256_cmpeq_epi8(low, v_a);
        __m256i mc = _mm256_cmpeq_epi8(low, v_c);
        __m256i mg = _mm256_cmpeq_epi8(low, v_g);
        __m256i mt = _mm256_cmpeq_epi8(low, v_t);
        __m256i valid = _mm256_or_si256(_mm256_or_si256(ma, mc), _mm256_or_si256(mg, mt));
        int valid_mask = _mm256_movemask_epi8(valid);
        any_bad_bits |= (~valid_mask);

        __m256i out = _mm256_blendv_epi8(v_4, v_zero, ma);
        out = _mm256_blendv_epi8(out, v_1, mc);
        out = _mm256_blendv_epi8(out, v_2, mg);
        out = _mm256_blendv_epi8(out, v_3, mt);
        _mm256_storeu_si256((__m256i *)(dst + i), out);
    }
    int any_bad = (any_bad_bits != 0) ? 1 : 0;
    if (i < len) {
        any_bad |= wm_encode_dna_strict_scalar(src + i, dst + i, len - i);
    }
    return any_bad;
}

int wm_encode_dna_dust_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i v_or   = _mm256_set1_epi8(0x20);
    const __m256i v_c    = _mm256_set1_epi8('c');
    const __m256i v_g    = _mm256_set1_epi8('g');
    const __m256i v_t    = _mm256_set1_epi8('t');
    const __m256i v_u    = _mm256_set1_epi8('u');
    const __m256i v_n    = _mm256_set1_epi8('n');
    const __m256i v_dash = _mm256_set1_epi8('-');
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_1    = _mm256_set1_epi8(1);
    const __m256i v_2    = _mm256_set1_epi8(2);
    const __m256i v_3    = _mm256_set1_epi8(3);
    const __m256i v_4    = _mm256_set1_epi8(4);

    int any_n_bits = 0;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i low = _mm256_or_si256(v, v_or);
        __m256i mc = _mm256_cmpeq_epi8(low, v_c);
        __m256i mg = _mm256_cmpeq_epi8(low, v_g);
        __m256i mt = _mm256_or_si256(_mm256_cmpeq_epi8(low, v_t), _mm256_cmpeq_epi8(low, v_u));
        __m256i mn = _mm256_or_si256(_mm256_cmpeq_epi8(low, v_n), _mm256_cmpeq_epi8(v, v_dash));
        any_n_bits |= _mm256_movemask_epi8(mn);

        __m256i out = _mm256_blendv_epi8(v_zero, v_1, mc);
        out = _mm256_blendv_epi8(out, v_2, mg);
        out = _mm256_blendv_epi8(out, v_3, mt);
        out = _mm256_blendv_epi8(out, v_4, mn);
        _mm256_storeu_si256((__m256i *)(dst + i), out);
    }
    int any_n = (any_n_bits != 0) ? 1 : 0;
    if (i < len) {
        any_n |= wm_encode_dna_dust_scalar(src + i, dst + i, len - i);
    }
    return any_n;
}

void wm_pack_triplets_avx2(const uint8_t *dna, uint8_t *tri, size_t len) {
    if (len < 3) return;
    size_t n = len - 2;
    size_t i = 0;
    const __m256i m4 = _mm256_set1_epi8(0x30);
    const __m256i m2 = _mm256_set1_epi8(0x0C);
    for (; i + 32 <= n; i += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(dna + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(dna + i + 1));
        __m256i c = _mm256_loadu_si256((const __m256i *)(dna + i + 2));
        __m256i s4 = _mm256_and_si256(_mm256_slli_epi16(a, 4), m4);
        __m256i s2 = _mm256_and_si256(_mm256_slli_epi16(b, 2), m2);
        __m256i res = _mm256_or_si256(_mm256_or_si256(s4, s2), c);
        _mm256_storeu_si256((__m256i *)(tri + i), res);
    }
    for (; i < n; ++i) {
        tri[i] = (uint8_t)((dna[i] << 4) | (dna[i + 1] << 2) | dna[i + 2]);
    }
}

void wm_normalize_upper_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i v_a_m1 = _mm256_set1_epi8('a' - 1);
    const __m256i v_z_p1 = _mm256_set1_epi8('z' + 1);
    const __m256i v_32   = _mm256_set1_epi8(32);
    const __m256i v_U    = _mm256_set1_epi8('U');
    const __m256i v_T    = _mm256_set1_epi8('T');
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i ge_a = _mm256_cmpgt_epi8(v, v_a_m1);
        __m256i le_z = _mm256_cmpgt_epi8(v_z_p1, v);
        __m256i is_low = _mm256_and_si256(ge_a, le_z);
        __m256i up = _mm256_sub_epi8(v, _mm256_and_si256(is_low, v_32));
        __m256i is_u = _mm256_cmpeq_epi8(up, v_U);
        up = _mm256_blendv_epi8(up, v_T, is_u);
        _mm256_storeu_si256((__m256i *)(dst + i), up);
    }
    if (i < len) {
        wm_normalize_upper_scalar(src + i, dst + i, len - i);
    }
}

void wm_extract_canon_batch_avx2(
    const uint8_t *dna,
    size_t len,
    uint32_t unit_len,
    uint32_t *out_canon
) {
    if (len < (size_t)unit_len || unit_len == 0 || unit_len > 16) return;
    size_t n_out = len - (size_t)unit_len + 1u;
    const __m256i v_3 = _mm256_set1_epi32(3);
    size_t i = 0;
    for (; i + 8 <= n_out; i += 8) {
        __m256i u = _mm256_setzero_si256();
        __m256i rc = _mm256_setzero_si256();
        for (uint32_t j = 0; j < unit_len; ++j) {
            __m128i bf = _mm_loadl_epi64((const __m128i *)(dna + i + j));
            __m256i bf32 = _mm256_cvtepu8_epi32(bf);
            u = _mm256_or_si256(_mm256_slli_epi32(u, 2), bf32);

            __m128i br = _mm_loadl_epi64((const __m128i *)(dna + i + (unit_len - 1u - j)));
            __m256i br32 = _mm256_xor_si256(_mm256_cvtepu8_epi32(br), v_3);
            rc = _mm256_or_si256(_mm256_slli_epi32(rc, 2), br32);
        }
        __m256i c = _mm256_min_epu32(u, rc);
        _mm256_storeu_si256((__m256i *)(out_canon + i), c);
    }
    if (i < n_out) {
        wm_extract_canon_batch_scalar(dna + i, len - i, unit_len, out_canon + i);
    }
}

void wm_classify_prefix_windows_avx2(
    const uint32_t *prefix,
    size_t n_win,
    uint32_t k_units,
    uint32_t ext_sum,
    uint32_t thr_sum,
    uint16_t *out_ext_bits,
    uint16_t *out_trig_bits
) {
    const __m256i v_ext = _mm256_set1_epi32((int)ext_sum);
    const __m256i v_thr = _mm256_set1_epi32((int)thr_sum);
    size_t n_full = n_win >> 4;
    for (size_t g = 0; g < n_full; ++g) {
        size_t base = g << 4;
        __m256i p_hi0 = _mm256_loadu_si256((const __m256i *)(prefix + base + k_units));
        __m256i p_lo0 = _mm256_loadu_si256((const __m256i *)(prefix + base));
        __m256i s0 = _mm256_sub_epi32(p_hi0, p_lo0);
        __m256i mt0 = _mm256_cmpeq_epi32(_mm256_min_epu32(s0, v_thr), v_thr);
        __m256i me0 = _mm256_or_si256(mt0, _mm256_cmpeq_epi32(_mm256_min_epu32(s0, v_ext), v_ext));

        __m256i p_hi1 = _mm256_loadu_si256((const __m256i *)(prefix + base + 8 + k_units));
        __m256i p_lo1 = _mm256_loadu_si256((const __m256i *)(prefix + base + 8));
        __m256i s1 = _mm256_sub_epi32(p_hi1, p_lo1);
        __m256i mt1 = _mm256_cmpeq_epi32(_mm256_min_epu32(s1, v_thr), v_thr);
        __m256i me1 = _mm256_or_si256(mt1, _mm256_cmpeq_epi32(_mm256_min_epu32(s1, v_ext), v_ext));

        uint32_t eb0 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(me0));
        uint32_t eb1 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(me1));
        uint32_t tb0 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(mt0));
        uint32_t tb1 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(mt1));

        out_ext_bits[g]  = (uint16_t)(eb0 | (eb1 << 8));
        out_trig_bits[g] = (uint16_t)(tb0 | (tb1 << 8));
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
