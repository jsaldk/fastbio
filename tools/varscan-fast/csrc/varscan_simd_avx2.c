#include "varscan_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <string.h>

static inline uint64_t hsum_epi64_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi64(lo, hi);
    uint64_t a = (uint64_t)_mm_cvtsi128_si64(s);
    uint64_t b = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(s, 8));
    return a + b;
}

int vs_scan_pileup_avx2(
    const uint8_t *bases,
    size_t blen,
    const uint8_t *quals,
    size_t qlen,
    uint8_t min_qual_ascii,
    VsPileupCounts *out) {
    memset(out, 0, sizeof(*out));
    size_t bi = 0;
    size_t qi = 0;

    const __m256i v_caret = _mm256_set1_epi8('^');
    const __m256i v_dollar = _mm256_set1_epi8('$');
    const __m256i v_plus = _mm256_set1_epi8('+');
    const __m256i v_minus = _mm256_set1_epi8('-');
    const __m256i v_dot = _mm256_set1_epi8('.');
    const __m256i v_comma = _mm256_set1_epi8(',');
    const __m256i v_A = _mm256_set1_epi8('A');
    const __m256i v_a = _mm256_set1_epi8('a');
    const __m256i v_C = _mm256_set1_epi8('C');
    const __m256i v_c = _mm256_set1_epi8('c');
    const __m256i v_G = _mm256_set1_epi8('G');
    const __m256i v_g = _mm256_set1_epi8('g');
    const __m256i v_T = _mm256_set1_epi8('T');
    const __m256i v_t = _mm256_set1_epi8('t');
    const __m256i v_star = _mm256_set1_epi8('*');
    const __m256i v_N = _mm256_set1_epi8('N');
    const __m256i v_n = _mm256_set1_epi8('n');
    const __m256i v_33 = _mm256_set1_epi8(33);
    const __m256i v_bias = _mm256_set1_epi8((char)0x80);
    const __m256i v_min_biased = _mm256_set1_epi8((char)(min_qual_ascii ^ 0x80u));
    const __m256i v_all1 = _mm256_set1_epi8(-1);
    const __m256i v_zero = _mm256_setzero_si256();

    __m256i acc_ref_q = v_zero;
    __m256i acc_a_q = v_zero;
    __m256i acc_c_q = v_zero;
    __m256i acc_g_q = v_zero;
    __m256i acc_t_q = v_zero;

    while (bi + 32 <= blen && qi + 32 <= qlen) {
        __m256i bv = _mm256_loadu_si256((const __m256i *)(bases + bi));
        __m256i sp = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(bv, v_caret), _mm256_cmpeq_epi8(bv, v_dollar)),
            _mm256_or_si256(_mm256_cmpeq_epi8(bv, v_plus), _mm256_cmpeq_epi8(bv, v_minus)));
        uint32_t sp_mask = (uint32_t)_mm256_movemask_epi8(sp);
        if (sp_mask == 0u) {
            __m256i qv = _mm256_loadu_si256((const __m256i *)(quals + qi));
            __m256i qv_biased = _mm256_xor_si256(qv, v_bias);
            __m256i lt = _mm256_cmpgt_epi8(v_min_biased, qv_biased);
            __m256i pass = _mm256_andnot_si256(lt, v_all1);
            __m256i q_phred = _mm256_and_si256(_mm256_sub_epi8(qv, v_33), pass);

            __m256i m_dot = _mm256_and_si256(_mm256_cmpeq_epi8(bv, v_dot), pass);
            __m256i m_com = _mm256_and_si256(_mm256_cmpeq_epi8(bv, v_comma), pass);
            __m256i m_A = _mm256_and_si256(_mm256_cmpeq_epi8(bv, v_A), pass);
            __m256i m_a = _mm256_and_si256(_mm256_cmpeq_epi8(bv, v_a), pass);
            __m256i m_C = _mm256_and_si256(_mm256_cmpeq_epi8(bv, v_C), pass);
            __m256i m_c = _mm256_and_si256(_mm256_cmpeq_epi8(bv, v_c), pass);
            __m256i m_G = _mm256_and_si256(_mm256_cmpeq_epi8(bv, v_G), pass);
            __m256i m_g = _mm256_and_si256(_mm256_cmpeq_epi8(bv, v_g), pass);
            __m256i m_T = _mm256_and_si256(_mm256_cmpeq_epi8(bv, v_T), pass);
            __m256i m_t = _mm256_and_si256(_mm256_cmpeq_epi8(bv, v_t), pass);
            __m256i m_st = _mm256_and_si256(_mm256_cmpeq_epi8(bv, v_star), pass);
            __m256i m_Nn = _mm256_and_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(bv, v_N), _mm256_cmpeq_epi8(bv, v_n)), pass);

            uint32_t c_dot = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_dot));
            uint32_t c_com = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_com));
            uint32_t c_A   = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_A));
            uint32_t c_a   = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_a));
            uint32_t c_C   = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_C));
            uint32_t c_c   = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_c));
            uint32_t c_G   = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_G));
            uint32_t c_g   = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_g));
            uint32_t c_T   = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_T));
            uint32_t c_t   = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_t));
            uint32_t c_st  = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_st));
            uint32_t c_Nn  = (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(m_Nn));

            out->ref_fwd += c_dot;
            out->ref_rev += c_com;
            out->a_fwd += c_A;
            out->a_rev += c_a;
            out->c_fwd += c_C;
            out->c_rev += c_c;
            out->g_fwd += c_G;
            out->g_rev += c_g;
            out->t_fwd += c_T;
            out->t_rev += c_t;
            out->star_cnt += c_st;
            out->n_cnt += c_Nn;
            out->qual_depth += c_dot + c_com + c_A + c_a + c_C + c_c + c_G + c_g
                             + c_T + c_t + c_st + c_Nn;

            acc_ref_q = _mm256_add_epi64(acc_ref_q,
                _mm256_sad_epu8(_mm256_and_si256(q_phred, _mm256_or_si256(m_dot, m_com)), v_zero));
            if (c_A + c_a) {
                acc_a_q = _mm256_add_epi64(acc_a_q,
                    _mm256_sad_epu8(_mm256_and_si256(q_phred, _mm256_or_si256(m_A, m_a)), v_zero));
            }
            if (c_C + c_c) {
                acc_c_q = _mm256_add_epi64(acc_c_q,
                    _mm256_sad_epu8(_mm256_and_si256(q_phred, _mm256_or_si256(m_C, m_c)), v_zero));
            }
            if (c_G + c_g) {
                acc_g_q = _mm256_add_epi64(acc_g_q,
                    _mm256_sad_epu8(_mm256_and_si256(q_phred, _mm256_or_si256(m_G, m_g)), v_zero));
            }
            if (c_T + c_t) {
                acc_t_q = _mm256_add_epi64(acc_t_q,
                    _mm256_sad_epu8(_mm256_and_si256(q_phred, _mm256_or_si256(m_T, m_t)), v_zero));
            }

            bi += 32;
            qi += 32;
            continue;
        }

        /* Special token in this 32-byte window: check for indel first */
        uint32_t ind_mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_or_si256(_mm256_cmpeq_epi8(bv, v_plus), _mm256_cmpeq_epi8(bv, v_minus)));
        if (ind_mask != 0u) {
            return 1;
        }

        /* Only '^' / '$' inside this window: consume up to and including the first special byte */
        uint32_t off = (uint32_t)__builtin_ctz(sp_mask);
        for (uint32_t k = 0; k < off; k++) {
            uint8_t b = bases[bi + k];
            uint8_t q = quals[qi + k];
            if (q >= min_qual_ascii) {
                uint64_t phred = (uint64_t)(q - 33u);
                switch (b) {
                    case '.': out->ref_fwd++; out->ref_qsum += phred; out->qual_depth++; break;
                    case ',': out->ref_rev++; out->ref_qsum += phred; out->qual_depth++; break;
                    case 'A': out->a_fwd++; out->a_qsum += phred; out->qual_depth++; break;
                    case 'a': out->a_rev++; out->a_qsum += phred; out->qual_depth++; break;
                    case 'C': out->c_fwd++; out->c_qsum += phred; out->qual_depth++; break;
                    case 'c': out->c_rev++; out->c_qsum += phred; out->qual_depth++; break;
                    case 'G': out->g_fwd++; out->g_qsum += phred; out->qual_depth++; break;
                    case 'g': out->g_rev++; out->g_qsum += phred; out->qual_depth++; break;
                    case 'T': out->t_fwd++; out->t_qsum += phred; out->qual_depth++; break;
                    case 't': out->t_rev++; out->t_qsum += phred; out->qual_depth++; break;
                    case '*': out->star_cnt++; out->qual_depth++; break;
                    case 'N': case 'n': out->n_cnt++; out->qual_depth++; break;
                    default: break;
                }
            }
        }
        bi += off;
        qi += off;
        if (bases[bi] == '^') {
            bi += 2;
        } else if (bases[bi] == '$') {
            bi += 1;
        }
    }

    out->ref_qsum += hsum_epi64_avx2(acc_ref_q);
    out->a_qsum   += hsum_epi64_avx2(acc_a_q);
    out->c_qsum   += hsum_epi64_avx2(acc_c_q);
    out->g_qsum   += hsum_epi64_avx2(acc_g_q);
    out->t_qsum   += hsum_epi64_avx2(acc_t_q);

    /* Scalar tail */
    while (bi < blen) {
        uint8_t b = bases[bi];
        if (b == '^') { bi += 2; continue; }
        if (b == '$') { bi += 1; continue; }
        if (b == '+' || b == '-') return 1;
        uint8_t q = (qi < qlen) ? quals[qi] : 0;
        bi += 1;
        qi += 1;
        if (q < min_qual_ascii) continue;
        uint64_t phred = (uint64_t)(q - 33u);
        switch (b) {
            case '.': out->ref_fwd++; out->ref_qsum += phred; out->qual_depth++; break;
            case ',': out->ref_rev++; out->ref_qsum += phred; out->qual_depth++; break;
            case 'A': out->a_fwd++; out->a_qsum += phred; out->qual_depth++; break;
            case 'a': out->a_rev++; out->a_qsum += phred; out->qual_depth++; break;
            case 'C': out->c_fwd++; out->c_qsum += phred; out->qual_depth++; break;
            case 'c': out->c_rev++; out->c_qsum += phred; out->qual_depth++; break;
            case 'G': out->g_fwd++; out->g_qsum += phred; out->qual_depth++; break;
            case 'g': out->g_rev++; out->g_qsum += phred; out->qual_depth++; break;
            case 'T': out->t_fwd++; out->t_qsum += phred; out->qual_depth++; break;
            case 't': out->t_rev++; out->t_qsum += phred; out->qual_depth++; break;
            case '*': out->star_cnt++; out->qual_depth++; break;
            case 'N': case 'n': out->n_cnt++; out->qual_depth++; break;
            default: break;
        }
    }
    return 0;
}
#endif
