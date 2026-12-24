#include "varscan_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <string.h>

static inline uint64_t hsum_epi64_avx512(__m512i v) {
    __m256i lo256 = _mm512_castsi512_si256(v);
    __m256i hi256 = _mm512_extracti64x4_epi64(v, 1);
    __m256i s256 = _mm256_add_epi64(lo256, hi256);
    __m128i lo128 = _mm256_castsi256_si128(s256);
    __m128i hi128 = _mm256_extracti128_si256(s256, 1);
    __m128i s128 = _mm_add_epi64(lo128, hi128);
    uint64_t a = (uint64_t)_mm_cvtsi128_si64(s128);
    uint64_t b = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(s128, 8));
    return a + b;
}

/* Uses ONLY unaligned loads (_mm512_loadu_si512) and zero aligned zmm memory ops. */
int vs_scan_pileup_avx512(
    const uint8_t *bases,
    size_t blen,
    const uint8_t *quals,
    size_t qlen,
    uint8_t min_qual_ascii,
    VsPileupCounts *out) {
    memset(out, 0, sizeof(*out));
    size_t bi = 0;
    size_t qi = 0;

    const __m512i v_caret  = _mm512_set1_epi8('^');
    const __m512i v_dollar = _mm512_set1_epi8('$');
    const __m512i v_plus   = _mm512_set1_epi8('+');
    const __m512i v_minus  = _mm512_set1_epi8('-');
    const __m512i v_dot    = _mm512_set1_epi8('.');
    const __m512i v_comma  = _mm512_set1_epi8(',');
    const __m512i v_A      = _mm512_set1_epi8('A');
    const __m512i v_a      = _mm512_set1_epi8('a');
    const __m512i v_C      = _mm512_set1_epi8('C');
    const __m512i v_c      = _mm512_set1_epi8('c');
    const __m512i v_G      = _mm512_set1_epi8('G');
    const __m512i v_g      = _mm512_set1_epi8('g');
    const __m512i v_T      = _mm512_set1_epi8('T');
    const __m512i v_t      = _mm512_set1_epi8('t');
    const __m512i v_star   = _mm512_set1_epi8('*');
    const __m512i v_N      = _mm512_set1_epi8('N');
    const __m512i v_n      = _mm512_set1_epi8('n');
    const __m512i v_33     = _mm512_set1_epi8(33);
    const __m512i v_minq   = _mm512_set1_epi8((char)min_qual_ascii);
    const __m512i v_zero   = _mm512_setzero_si512();

    __m512i acc_ref_q = v_zero;
    __m512i acc_a_q   = v_zero;
    __m512i acc_c_q   = v_zero;
    __m512i acc_g_q   = v_zero;
    __m512i acc_t_q   = v_zero;

    while (bi + 64 <= blen && qi + 64 <= qlen) {
        __m512i bv = _mm512_loadu_si512((const void *)(bases + bi));
        __mmask64 m_plus  = _mm512_cmpeq_epi8_mask(bv, v_plus);
        __mmask64 m_minus = _mm512_cmpeq_epi8_mask(bv, v_minus);
        if ((m_plus | m_minus) != 0ULL) {
            return 1;
        }
        __mmask64 m_sp = _mm512_cmpeq_epi8_mask(bv, v_caret)
                       | _mm512_cmpeq_epi8_mask(bv, v_dollar);
        if (m_sp == 0ULL) {
            __m512i qv = _mm512_loadu_si512((const void *)(quals + qi));
            __mmask64 pass = _mm512_cmpge_epu8_mask(qv, v_minq);
            __m512i q_phred = _mm512_maskz_sub_epi8(pass, qv, v_33);

            __mmask64 m_dot = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_dot);
            __mmask64 m_com = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_comma);
            __mmask64 m_A   = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_A);
            __mmask64 m_a   = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_a);
            __mmask64 m_C   = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_C);
            __mmask64 m_c   = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_c);
            __mmask64 m_G   = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_G);
            __mmask64 m_g   = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_g);
            __mmask64 m_T   = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_T);
            __mmask64 m_t   = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_t);
            __mmask64 m_st  = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_star);
            __mmask64 m_Nn  = _mm512_mask_cmpeq_epi8_mask(pass, bv, v_N)
                            | _mm512_mask_cmpeq_epi8_mask(pass, bv, v_n);

            uint32_t c_dot = (uint32_t)__builtin_popcountll(m_dot);
            uint32_t c_com = (uint32_t)__builtin_popcountll(m_com);
            uint32_t c_A   = (uint32_t)__builtin_popcountll(m_A);
            uint32_t c_a   = (uint32_t)__builtin_popcountll(m_a);
            uint32_t c_C   = (uint32_t)__builtin_popcountll(m_C);
            uint32_t c_c   = (uint32_t)__builtin_popcountll(m_c);
            uint32_t c_G   = (uint32_t)__builtin_popcountll(m_G);
            uint32_t c_g   = (uint32_t)__builtin_popcountll(m_g);
            uint32_t c_T   = (uint32_t)__builtin_popcountll(m_T);
            uint32_t c_t   = (uint32_t)__builtin_popcountll(m_t);
            uint32_t c_st  = (uint32_t)__builtin_popcountll(m_st);
            uint32_t c_Nn  = (uint32_t)__builtin_popcountll(m_Nn);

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

            acc_ref_q = _mm512_add_epi64(acc_ref_q,
                _mm512_sad_epu8(_mm512_maskz_mov_epi8(m_dot | m_com, q_phred), v_zero));
            if (m_A | m_a) {
                acc_a_q = _mm512_add_epi64(acc_a_q,
                    _mm512_sad_epu8(_mm512_maskz_mov_epi8(m_A | m_a, q_phred), v_zero));
            }
            if (m_C | m_c) {
                acc_c_q = _mm512_add_epi64(acc_c_q,
                    _mm512_sad_epu8(_mm512_maskz_mov_epi8(m_C | m_c, q_phred), v_zero));
            }
            if (m_G | m_g) {
                acc_g_q = _mm512_add_epi64(acc_g_q,
                    _mm512_sad_epu8(_mm512_maskz_mov_epi8(m_G | m_g, q_phred), v_zero));
            }
            if (m_T | m_t) {
                acc_t_q = _mm512_add_epi64(acc_t_q,
                    _mm512_sad_epu8(_mm512_maskz_mov_epi8(m_T | m_t, q_phred), v_zero));
            }

            bi += 64;
            qi += 64;
            continue;
        }

        /* Only '^' / '$' in this 64-byte window: consume prefix before first special */
        uint32_t off = (uint32_t)__builtin_ctzll(m_sp);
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

    out->ref_qsum += hsum_epi64_avx512(acc_ref_q);
    out->a_qsum   += hsum_epi64_avx512(acc_a_q);
    out->c_qsum   += hsum_epi64_avx512(acc_c_q);
    out->g_qsum   += hsum_epi64_avx512(acc_g_q);
    out->t_qsum   += hsum_epi64_avx512(acc_t_q);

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
