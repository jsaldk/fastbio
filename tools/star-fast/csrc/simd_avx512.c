#include "simd_kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <stdlib.h>

uint32_t star_avx512_lcp_len(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
    uint32_t i = 0;
    const __m512i v4 = _mm512_set1_epi8(4);
    while (i + 64u <= max_len) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __mmask64 eq = _mm512_cmpeq_epi8_mask(va, vb);
        __mmask64 lt4 = _mm512_cmplt_epu8_mask(va, v4);
        uint64_t ok = (uint64_t)(eq & lt4);
        if (ok != 0xFFFFFFFFFFFFFFFFULL) {
            return i + (uint32_t)__builtin_ctzll(~ok);
        }
        i += 64u;
    }
    while (i < max_len && a[i] < 4u && a[i] == b[i]) {
        ++i;
    }
    return i;
}

int32_t star_avx512_ungapped_score(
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
    const __m512i v4 = _mm512_set1_epi8(4);

    while (i + 64u <= len) {
        __m512i vq = _mm512_loadu_si512((const void *)(q + i));
        __m512i vr = _mm512_loadu_si512((const void *)(r + i));
        __mmask64 q_valid = _mm512_cmplt_epu8_mask(vq, v4);
        __mmask64 r_valid = _mm512_cmplt_epu8_mask(vr, v4);
        __mmask64 both_valid = q_valid & r_valid;
        __mmask64 eq = _mm512_mask_cmpeq_epi8_mask(both_valid, vq, vr);

        uint32_t vc = (uint32_t)__builtin_popcountll((uint64_t)both_valid);
        uint32_t ec = (uint32_t)__builtin_popcountll((uint64_t)eq);
        matches += ec;
        mismatches += (vc - ec);
        n_count += (64u - vc);
        i += 64u;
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

int32_t star_avx512_best_local_ext(
    const uint8_t *q,
    const uint8_t *r,
    uint32_t len,
    int32_t dir,
    uint32_t *out_ext_len,
    uint32_t *out_matches,
    uint32_t *out_mismatches
) {
    if (dir >= 0 && len >= 64u) {
        uint32_t lcp = star_avx512_lcp_len(q, r, len);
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

void star_avx512_revcomp_enc(const uint8_t *src, uint32_t len, uint8_t *dst) {
    const __m128i rev16 = _mm_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
    );
    const __m128i rc16 = _mm_setr_epi8(
        3,2,1,0,4,5,4,4,4,4,4,4,4,4,4,4
    );
    const __m512i rev_shuf = _mm512_broadcast_i32x4(rev16);
    const __m512i lane_rev = _mm512_setr_epi64(6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i rc_lut = _mm512_broadcast_i32x4(rc16);
    uint32_t i = 0;
    while (i + 64u <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(src + len - i - 64u));
        __m512i r = _mm512_shuffle_epi8(v, rev_shuf);
        r = _mm512_permutexvar_epi64(lane_rev, r);
        __m512i rc = _mm512_shuffle_epi8(rc_lut, r);
        _mm512_storeu_si512((void *)(dst + i), rc);
        i += 64u;
    }
    static const uint8_t RC_LUT[8] = { 3, 2, 1, 0, 4, 5, 4, 4 };
    for (; i < len; ++i) {
        uint8_t b = src[len - 1u - i];
        dst[i] = (b < 8u) ? RC_LUT[b] : 4u;
    }
}

int32_t star_avx512_banded_sw(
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
    if (q_len == 0 || r_len == 0 || band < 16 || r_len < 32) {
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

    const __m512i v_ins_base = _mm512_set1_epi32(ins_base);
    const __m512i v_ins_oe = _mm512_set1_epi32(ins_open + ins_base);
    const __m512i v_four = _mm512_set1_epi32(4);
    const __m512i v_one = _mm512_set1_epi32(1);
    const __m512i v_neg1 = _mm512_set1_epi32(-1);
    const __m512i v_zero = _mm512_setzero_si512();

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
        __m512i v_qb = _mm512_set1_epi32((int32_t)qb);
        __mmask16 m_q_valid = _mm512_cmplt_epi32_mask(v_qb, v_four);

        int32_t j = j_lo_s;
        for (; j + 15 <= j_hi_s; j += 16) {
            __m128i r16 = _mm_loadu_si128((const __m128i *)(r + j - 1));
            __m512i v_rb = _mm512_cvtepu8_epi32(r16);
            __mmask16 m_valid = m_q_valid & _mm512_cmplt_epi32_mask(v_rb, v_four);
            __mmask16 m_eq = _mm512_mask_cmpeq_epi32_mask(m_valid, v_qb, v_rb);
            __m512i v_sub = _mm512_mask_blend_epi32(m_valid, v_zero,
                                                    _mm512_mask_blend_epi32(m_eq, v_neg1, v_one));

            __m512i v_hp_m1 = _mm512_loadu_si512((const void *)(h_prev + j - 1));
            __m512i v_diag = _mm512_add_epi32(v_hp_m1, v_sub);

            __m512i v_ep = _mm512_loadu_si512((const void *)(e_prev + j));
            __m512i v_hp = _mm512_loadu_si512((const void *)(h_prev + j));
            __m512i v_e = _mm512_max_epi32(_mm512_add_epi32(v_ep, v_ins_base),
                                           _mm512_add_epi32(v_hp, v_ins_oe));
            _mm512_storeu_si512((void *)(e_curr + j), v_e);
            _mm512_storeu_si512((void *)(h_curr + j), _mm512_max_epi32(v_diag, v_e));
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
