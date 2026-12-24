#include "simd_kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <stdlib.h>

uint32_t star_avx2_lcp_len(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
    uint32_t i = 0;
    const __m256i v4 = _mm256_set1_epi8(4);
    while (i + 32u <= max_len) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i eq = _mm256_cmpeq_epi8(va, vb);
        __m256i lt4 = _mm256_cmpgt_epi8(v4, va);
        __m256i ok = _mm256_and_si256(eq, lt4);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(ok);
        if (mask != 0xFFFFFFFFu) {
            return i + (uint32_t)__builtin_ctz(~mask);
        }
        i += 32u;
    }
    while (i < max_len && a[i] < 4u && a[i] == b[i]) {
        ++i;
    }
    return i;
}

int32_t star_avx2_ungapped_score(
    const uint8_t *q,
    const uint8_t *r,
    uint32_t len,
    uint32_t *out_matches,
    uint32_t *out_mismatches,
    uint32_t *out_n_count
) {
    uint32_t matches = 0;
    uint32_t mismatches = 0;
    uint32_t n_count = 0;
    uint32_t i = 0;
    const __m256i v4 = _mm256_set1_epi8(4);

    while (i + 32u <= len) {
        __m256i vq = _mm256_loadu_si256((const __m256i *)(q + i));
        __m256i vr = _mm256_loadu_si256((const __m256i *)(r + i));
        __m256i q_valid = _mm256_cmpgt_epi8(v4, vq);
        __m256i r_valid = _mm256_cmpgt_epi8(v4, vr);
        __m256i both_valid = _mm256_and_si256(q_valid, r_valid);
        __m256i eq = _mm256_and_si256(_mm256_cmpeq_epi8(vq, vr), both_valid);

        uint32_t valid_m = (uint32_t)_mm256_movemask_epi8(both_valid);
        uint32_t eq_m = (uint32_t)_mm256_movemask_epi8(eq);
        uint32_t vc = (uint32_t)__builtin_popcount(valid_m);
        uint32_t ec = (uint32_t)__builtin_popcount(eq_m);
        matches += ec;
        mismatches += (vc - ec);
        n_count += (32u - vc);
        i += 32u;
    }
    for (; i < len; ++i) {
        uint8_t qb = q[i];
        uint8_t rb = r[i];
        if (qb >= 4u || rb >= 4u) {
            ++n_count;
        } else if (qb == rb) {
            ++matches;
        } else {
            ++mismatches;
        }
    }
    if (out_matches) *out_matches = matches;
    if (out_mismatches) *out_mismatches = mismatches;
    if (out_n_count) *out_n_count = n_count;
    return (int32_t)matches - (int32_t)mismatches;
}

int32_t star_avx2_best_local_ext(
    const uint8_t *q,
    const uint8_t *r,
    uint32_t len,
    int32_t dir,
    uint32_t *out_ext_len,
    uint32_t *out_matches,
    uint32_t *out_mismatches
) {
    /* Fast AVX2 prefix scan when extending forward across exact match runs */
    if (dir >= 0 && len >= 32u) {
        uint32_t lcp = star_avx2_lcp_len(q, r, len);
        if (lcp == len) {
            if (out_ext_len) *out_ext_len = len;
            if (out_matches) *out_matches = len;
            if (out_mismatches) *out_mismatches = 0;
            return (int32_t)len;
        }
        int32_t score = (int32_t)lcp;
        int32_t best_score = score;
        uint32_t best_len = lcp;
        uint32_t matches = lcp, best_matches = lcp;
        uint32_t mismatches = 0, best_mismatches = 0;
        for (uint32_t i = lcp; i < len; ++i) {
            uint8_t rb = r[i];
            if (rb == 5u) break;
            uint8_t qb = q[i];
            if (qb < 4u && rb < 4u) {
                if (qb == rb) { ++score; ++matches; }
                else { --score; ++mismatches; }
            }
            if (score > best_score) {
                best_score = score;
                best_len = i + 1u;
                best_matches = matches;
                best_mismatches = mismatches;
            }
        }
        if (out_ext_len) *out_ext_len = best_len;
        if (out_matches) *out_matches = best_matches;
        if (out_mismatches) *out_mismatches = best_mismatches;
        return best_score;
    }
    return star_scalar_best_local_ext(q, r, len, dir, out_ext_len, out_matches, out_mismatches);
}

void star_avx2_revcomp_enc(const uint8_t *src, uint32_t len, uint8_t *dst) {
    const __m256i rev_shuf = _mm256_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
    );
    const __m256i rc_lut = _mm256_setr_epi8(
        3,2,1,0,4,5,4,4,4,4,4,4,4,4,4,4,
        3,2,1,0,4,5,4,4,4,4,4,4,4,4,4,4
    );
    uint32_t i = 0;
    while (i + 32u <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + len - i - 32u));
        __m256i r = _mm256_shuffle_epi8(v, rev_shuf);
        r = _mm256_permute2x128_si256(r, r, 0x01);
        __m256i rc = _mm256_shuffle_epi8(rc_lut, r);
        _mm256_storeu_si256((__m256i *)(dst + i), rc);
        i += 32u;
    }
    static const uint8_t RC_LUT[8] = { 3, 2, 1, 0, 4, 5, 4, 4 };
    for (; i < len; ++i) {
        uint8_t b = src[len - 1u - i];
        dst[i] = (b < 8u) ? RC_LUT[b] : 4u;
    }
}

int32_t star_avx2_banded_sw(
    const uint8_t *q,
    uint32_t q_len,
    const uint8_t *r,
    uint32_t r_len,
    int32_t band,
    int32_t del_open,
    int32_t del_base,
    int32_t ins_open,
    int32_t ins_base,
    uint16_t *out_q_end,
    uint16_t *out_r_end
) {
    /* Vectorized vertical E + diagonal score pass followed by exact horizontal F pass */
    if (q_len == 0 || r_len == 0 || band < 8 || r_len < 16) {
        return star_scalar_banded_sw(q, q_len, r, r_len, band, del_open, del_base,
                                     ins_open, ins_base, out_q_end, out_r_end);
    }
    const int32_t NEG_INF = -100000000;
    uint32_t w = r_len + 1u;
    int32_t stack_buf[4096];
    int32_t *buf = stack_buf;
    if ((size_t)w * 4u > 4096u) {
        buf = (int32_t *)malloc((size_t)w * 4u * sizeof(int32_t));
        if (!buf) {
            return star_scalar_banded_sw(q, q_len, r, r_len, band, del_open, del_base,
                                         ins_open, ins_base, out_q_end, out_r_end);
        }
    }
    int32_t *h_prev = buf;
    int32_t *h_curr = buf + w;
    int32_t *e_prev = buf + 2u * w;
    int32_t *e_curr = buf + 3u * w;

    for (uint32_t j = 0; j <= r_len; ++j) {
        h_prev[j] = NEG_INF;
        e_prev[j] = NEG_INF;
    }
    h_prev[0] = 0;
    uint32_t j_init_max = (uint32_t)band < r_len ? (uint32_t)band : r_len;
    for (uint32_t j = 1; j <= j_init_max; ++j) {
        h_prev[j] = del_open + (int32_t)j * del_base;
    }

    const __m256i v_ins_base = _mm256_set1_epi32(ins_base);
    const __m256i v_ins_oe = _mm256_set1_epi32(ins_open + ins_base);
    const __m256i v_four = _mm256_set1_epi32(4);
    const __m256i v_one = _mm256_set1_epi32(1);
    const __m256i v_neg1 = _mm256_set1_epi32(-1);
    const __m256i v_zero = _mm256_setzero_si256();

    int32_t best_score = 0;
    uint16_t best_q = 0;
    uint16_t best_r = 0;

    for (uint32_t i = 1; i <= q_len; ++i) {
        int32_t j_lo_s = (int32_t)i - band;
        int32_t j_hi_s = (int32_t)i + band;
        if (j_lo_s < 1) j_lo_s = 1;
        if (j_hi_s > (int32_t)r_len) j_hi_s = (int32_t)r_len;

        if ((int32_t)i <= band) {
            h_curr[0] = ins_open + (int32_t)i * ins_base;
            e_curr[0] = h_curr[0];
        } else {
            h_curr[0] = NEG_INF;
            e_curr[0] = NEG_INF;
        }
        if (j_lo_s > 1) {
            h_curr[j_lo_s - 1] = NEG_INF;
            e_curr[j_lo_s - 1] = NEG_INF;
        }
        if (j_hi_s < (int32_t)r_len) {
            h_prev[j_hi_s + 1] = NEG_INF;
            e_prev[j_hi_s + 1] = NEG_INF;
        }

        uint8_t qb = q[i - 1u];
        __m256i v_qb = _mm256_set1_epi32((int32_t)qb);
        __m256i v_q_valid = _mm256_cmpgt_epi32(v_four, v_qb);

        int32_t j = j_lo_s;
        for (; j + 7 <= j_hi_s; j += 8) {
            __m128i r8 = _mm_loadl_epi64((const __m128i *)(r + j - 1));
            __m256i v_rb = _mm256_cvtepu8_epi32(r8);
            __m256i v_r_valid = _mm256_cmpgt_epi32(v_four, v_rb);
            __m256i v_valid = _mm256_and_si256(v_q_valid, v_r_valid);
            __m256i v_eq = _mm256_cmpeq_epi32(v_qb, v_rb);
            __m256i v_sub_valid = _mm256_blendv_epi8(v_neg1, v_one, v_eq);
            __m256i v_sub = _mm256_blendv_epi8(v_zero, v_sub_valid, v_valid);

            __m256i v_hp_m1 = _mm256_loadu_si256((const __m256i *)(h_prev + j - 1));
            __m256i v_diag = _mm256_add_epi32(v_hp_m1, v_sub);

            __m256i v_ep = _mm256_loadu_si256((const __m256i *)(e_prev + j));
            __m256i v_hp = _mm256_loadu_si256((const __m256i *)(h_prev + j));
            __m256i v_e = _mm256_max_epi32(_mm256_add_epi32(v_ep, v_ins_base),
                                           _mm256_add_epi32(v_hp, v_ins_oe));
            _mm256_storeu_si256((__m256i *)(e_curr + j), v_e);
            _mm256_storeu_si256((__m256i *)(h_curr + j), _mm256_max_epi32(v_diag, v_e));
        }
        for (; j <= j_hi_s; ++j) {
            uint8_t rb = r[j - 1];
            int32_t sub = (qb >= 4u || rb >= 4u) ? 0 : (qb == rb ? 1 : -1);
            int32_t diag = h_prev[j - 1] + sub;
            int32_t e_val = e_prev[j] + ins_base;
            int32_t e_op = h_prev[j] + ins_open + ins_base;
            if (e_op > e_val) e_val = e_op;
            e_curr[j] = e_val;
            h_curr[j] = diag > e_val ? diag : e_val;
        }

        int32_t f_val = NEG_INF;
        for (int32_t jj = j_lo_s; jj <= j_hi_s; ++jj) {
            int32_t f_open = h_curr[jj - 1] + del_open + del_base;
            int32_t f_ext = f_val + del_base;
            f_val = f_ext > f_open ? f_ext : f_open;
            int32_t h = h_curr[jj];
            if (f_val > h) {
                h = f_val;
                h_curr[jj] = h;
            }
            if (h > best_score) {
                best_score = h;
                best_q = (uint16_t)i;
                best_r = (uint16_t)jj;
            }
        }
        int32_t *tmp = h_prev; h_prev = h_curr; h_curr = tmp;
        tmp = e_prev; e_prev = e_curr; e_curr = tmp;
    }

    if (buf != stack_buf) free(buf);
    if (out_q_end) *out_q_end = best_q;
    if (out_r_end) *out_r_end = best_r;
    return best_score;
}
#endif
