#include "seqtk_simd.h"
#include <immintrin.h>

static inline __m512i avx512_reverse_bytes(__m512i v) {
    static const uint8_t shuf16[64] __attribute__((aligned(64))) = {
        15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
    };
    static const int64_t lane_rev[8] __attribute__((aligned(64))) = {
        6, 7, 4, 5, 2, 3, 0, 1
    };
    __m512i r16 = _mm512_shuffle_epi8(v, _mm512_loadu_si512((const void *)shuf16));
    return _mm512_permutexvar_epi64(_mm512_loadu_si512((const void *)lane_rev), r16);
}

static inline int avx512_all_ascii_letters(__m512i v) {
    __m512i lower = _mm512_or_si512(v, _mm512_set1_epi8(0x20));
    __m512i diff = _mm512_sub_epi8(lower, _mm512_set1_epi8('a'));
    __mmask64 m = _mm512_cmplt_epu8_mask(diff, _mm512_set1_epi8(26));
    return m == ~0ULL;
}

static inline __m512i avx512_comp_letters(__m512i v) {
    static const uint8_t lo_bytes[64] __attribute__((aligned(64))) = {
        '@','T','V','G','H','E','F','C','D','I','J','M','L','K','N','O',
        '@','T','V','G','H','E','F','C','D','I','J','M','L','K','N','O',
        '@','T','V','G','H','E','F','C','D','I','J','M','L','K','N','O',
        '@','T','V','G','H','E','F','C','D','I','J','M','L','K','N','O'
    };
    static const uint8_t hi_bytes[64] __attribute__((aligned(64))) = {
        'P','Q','Y','S','A','A','B','W','X','R','Z','[','\\',']','^','_',
        'P','Q','Y','S','A','A','B','W','X','R','Z','[','\\',']','^','_',
        'P','Q','Y','S','A','A','B','W','X','R','Z','[','\\',']','^','_',
        'P','Q','Y','S','A','A','B','W','X','R','Z','[','\\',']','^','_'
    };
    __m512i case_bit = _mm512_and_si512(v, _mm512_set1_epi8(0x20));
    __m512i idx = _mm512_and_si512(v, _mm512_set1_epi8(0x1F));
    __mmask64 is_hi = _mm512_cmpgt_epi8_mask(idx, _mm512_set1_epi8(15));
    __m512i c_lo = _mm512_shuffle_epi8(_mm512_loadu_si512((const void *)lo_bytes), idx);
    __m512i c_hi = _mm512_shuffle_epi8(_mm512_loadu_si512((const void *)hi_bytes),
                                       _mm512_and_si512(idx, _mm512_set1_epi8(0x0F)));
    __m512i comp = _mm512_mask_mov_epi8(c_lo, is_hi, c_hi);
    return _mm512_or_si512(comp, case_bit);
}

void seqtk_revcomp_copy_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(src + len - i - 64));
        if (__builtin_expect(avx512_all_ascii_letters(v), 1)) {
            __m512i rc = avx512_reverse_bytes(avx512_comp_letters(v));
            _mm512_storeu_si512((void *)(dst + i), rc);
        } else {
            for (size_t k = 0; k < 64; ++k) {
                dst[i + k] = seqtk_comp_tab[src[len - 1 - (i + k)]];
            }
        }
        i += 64;
    }
    if (i < len) {
        seqtk_revcomp_copy_avx2(src, dst + i, len - i);
    }
}

void seqtk_revcomp_inplace_avx512(uint8_t *seq, size_t len) {
    size_t lo = 0;
    size_t hi = len;
    while (hi - lo >= 128) {
        hi -= 64;
        __m512i vl = _mm512_loadu_si512((const void *)(seq + lo));
        __m512i vr = _mm512_loadu_si512((const void *)(seq + hi));
        if (__builtin_expect(avx512_all_ascii_letters(vl) && avx512_all_ascii_letters(vr), 1)) {
            __m512i rcl = avx512_reverse_bytes(avx512_comp_letters(vl));
            __m512i rcr = avx512_reverse_bytes(avx512_comp_letters(vr));
            _mm512_storeu_si512((void *)(seq + lo), rcr);
            _mm512_storeu_si512((void *)(seq + hi), rcl);
        } else {
            for (size_t k = 0; k < 64; ++k) {
                uint8_t c0 = seqtk_comp_tab[seq[lo + k]];
                uint8_t c1 = seqtk_comp_tab[seq[hi + 63 - k]];
                seq[lo + k] = c1;
                seq[hi + 63 - k] = c0;
            }
        }
        lo += 64;
    }
    if (hi > lo) {
        seqtk_revcomp_inplace_avx2(seq + lo, hi - lo);
    }
}

void seqtk_reverse_copy_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(src + len - i - 64));
        _mm512_storeu_si512((void *)(dst + i), avx512_reverse_bytes(v));
        i += 64;
    }
    if (i < len) {
        seqtk_reverse_copy_avx2(src, dst + i, len - i);
    }
}

void seqtk_reverse_inplace_avx512(uint8_t *buf, size_t len) {
    size_t lo = 0;
    size_t hi = len;
    while (hi - lo >= 128) {
        hi -= 64;
        __m512i vl = _mm512_loadu_si512((const void *)(buf + lo));
        __m512i vr = _mm512_loadu_si512((const void *)(buf + hi));
        _mm512_storeu_si512((void *)(buf + lo), avx512_reverse_bytes(vr));
        _mm512_storeu_si512((void *)(buf + hi), avx512_reverse_bytes(vl));
        lo += 64;
    }
    if (hi > lo) {
        seqtk_reverse_inplace_avx2(buf + lo, hi - lo);
    }
}

void seqtk_comp_counts_avx512(const uint8_t *seq, size_t len, uint8_t prev_b,
                              uint8_t next_b, int upper_only, int64_t cnt[11]) {
    if (len == 0) return;

    const __m512i v_20 = _mm512_set1_epi8(0x20);
    const __m512i v_a  = _mm512_set1_epi8('a');
    const __m512i v_c  = _mm512_set1_epi8('c');
    const __m512i v_g  = _mm512_set1_epi8('g');
    const __m512i v_t  = _mm512_set1_epi8('t');
    const __m512i v_n  = _mm512_set1_epi8('n');
    const __m512i v_A  = _mm512_set1_epi8('A');
    const __m512i v_26 = _mm512_set1_epi8(26);

    int64_t ca = 0, cc = 0, cg = 0, ct = 0, cn = 0, ccpg = 0;
    uint8_t lb_nt0 = prev_b ? seqtk_nt16_table[prev_b] : 0xFF;
    uint64_t prev_cy = (lb_nt0 == 2 || lb_nt0 == 10) ? 1ULL : 0ULL;

    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(seq + i));
        __m512i low = _mm512_or_si512(v, v_20);
        uint64_t ma = (uint64_t)_mm512_cmpeq_epi8_mask(low, v_a);
        uint64_t mc = (uint64_t)_mm512_cmpeq_epi8_mask(low, v_c);
        uint64_t mg = (uint64_t)_mm512_cmpeq_epi8_mask(low, v_g);
        uint64_t mt = (uint64_t)_mm512_cmpeq_epi8_mask(low, v_t);
        uint64_t mn = (uint64_t)_mm512_cmpeq_epi8_mask(low, v_n);
        if (__builtin_expect((ma | mc | mg | mt | mn) == ~0ULL, 1)) {
            uint8_t nb_byte = (i + 64 < len) ? seq[i + 64] : next_b;
            uint64_t next_gr;
            if ((nb_byte | 0x20) == 'g') {
                next_gr = (1ULL << 63);
            } else if ((nb_byte | 0x20) == 'a' || (nb_byte | 0x20) == 'c' ||
                       (nb_byte | 0x20) == 't' || (nb_byte | 0x20) == 'n') {
                next_gr = 0ULL;
            } else {
                uint8_t nb_nt = seqtk_nt16_table[nb_byte];
                next_gr = (nb_nt == 4 || nb_nt == 5) ? (1ULL << 63) : 0ULL;
            }

            uint64_t cpg = (mc & ((mg >> 1) | next_gr)) |
                           (mg & ((mc << 1) | prev_cy));
            prev_cy = mc >> 63;

            if (upper_only) {
                uint64_t um = (uint64_t)_mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, v_A), v_26);
                ma &= um;
                mc &= um;
                mg &= um;
                mt &= um;
                mn &= um;
                cpg &= um;
            }
            ca += __builtin_popcountll(ma);
            cc += __builtin_popcountll(mc);
            cg += __builtin_popcountll(mg);
            ct += __builtin_popcountll(mt);
            cn += __builtin_popcountll(mn);
            ccpg += __builtin_popcountll(cpg);
        } else {
            uint8_t pb = (i > 0) ? seq[i - 1] : prev_b;
            uint8_t nb = (i + 64 < len) ? seq[i + 64] : next_b;
            seqtk_comp_counts_scalar(seq + i, 64, pb, nb, upper_only, cnt);
            uint8_t last_nt = seqtk_nt16_table[seq[i + 63]];
            prev_cy = (last_nt == 2 || last_nt == 10) ? 1ULL : 0ULL;
        }
        i += 64;
    }
    cnt[0] += ca;
    cnt[1] += cc;
    cnt[2] += cg;
    cnt[3] += ct;
    cnt[6] += cn;
    cnt[7] += ccpg;
    if (i < len) {
        uint8_t pb = (i > 0) ? seq[i - 1] : prev_b;
        seqtk_comp_counts_avx2(seq + i, len - i, pb, next_b, upper_only, cnt);
    }
}

void seqtk_qual_mask_avx512(uint8_t *seq, const uint8_t *qual, size_t len,
                            int qual_thres, int max_q, uint8_t mask_chr) {
    if (qual_thres < -128 || qual_thres > 127 || max_q < -128 || max_q > 127) {
        if (qual_thres > 127 || max_q < -128) {
            seqtk_qual_mask_scalar(seq, qual, len, qual_thres, max_q, mask_chr);
            return;
        }
        if (qual_thres < -128) qual_thres = -128;
        if (max_q > 127) max_q = 127;
    }
    const __m512i v_qlo = _mm512_set1_epi8((char)qual_thres);
    const __m512i v_qhi = _mm512_set1_epi8((char)max_q);
    const __m512i v_mch = _mm512_set1_epi8((char)mask_chr);
    const __m512i v_A   = _mm512_set1_epi8('A');
    const __m512i v_26  = _mm512_set1_epi8(26);
    const __m512i v_20  = _mm512_set1_epi8(0x20);

    size_t i = 0;
    if (mask_chr) {
        while (i + 64 <= len) {
            __m512i qv = _mm512_loadu_si512((const void *)(qual + i));
            __mmask64 m = _mm512_cmplt_epi8_mask(qv, v_qlo) |
                          _mm512_cmpgt_epi8_mask(qv, v_qhi);
            if (m != 0) {
                __m512i sv = _mm512_loadu_si512((const void *)(seq + i));
                sv = _mm512_mask_mov_epi8(sv, m, v_mch);
                _mm512_storeu_si512((void *)(seq + i), sv);
            }
            i += 64;
        }
    } else {
        while (i + 64 <= len) {
            __m512i qv = _mm512_loadu_si512((const void *)(qual + i));
            __mmask64 m = _mm512_cmplt_epi8_mask(qv, v_qlo) |
                          _mm512_cmpgt_epi8_mask(qv, v_qhi);
            if (m != 0) {
                __m512i sv = _mm512_loadu_si512((const void *)(seq + i));
                __mmask64 is_up = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(sv, v_A), v_26);
                sv = _mm512_mask_mov_epi8(sv, m & is_up, _mm512_or_si512(sv, v_20));
                _mm512_storeu_si512((void *)(seq + i), sv);
            }
            i += 64;
        }
    }
    if (i < len) {
        seqtk_qual_mask_avx2(seq + i, qual + i, len - i, qual_thres, max_q, mask_chr);
    }
}

void seqtk_to_upper_avx512(uint8_t *seq, size_t len) {
    const __m512i v_a  = _mm512_set1_epi8('a');
    const __m512i v_26 = _mm512_set1_epi8(26);
    const __m512i v_mask = _mm512_set1_epi8((char)~0x20);
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(seq + i));
        __mmask64 m = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, v_a), v_26);
        v = _mm512_mask_mov_epi8(v, m, _mm512_and_si512(v, v_mask));
        _mm512_storeu_si512((void *)(seq + i), v);
        i += 64;
    }
    if (i < len) seqtk_to_upper_avx2(seq + i, len - i);
}

void seqtk_to_upper_copy_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i v_a  = _mm512_set1_epi8('a');
    const __m512i v_26 = _mm512_set1_epi8(26);
    const __m512i v_mask = _mm512_set1_epi8((char)~0x20);
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 m = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, v_a), v_26);
        v = _mm512_mask_mov_epi8(v, m, _mm512_and_si512(v, v_mask));
        _mm512_storeu_si512((void *)(dst + i), v);
        i += 64;
    }
    if (i < len) seqtk_to_upper_copy_avx2(src + i, dst + i, len - i);
}

int seqtk_has_ambig_avx512(const uint8_t *seq, size_t len) {
    const __m512i v_20 = _mm512_set1_epi8(0x20);
    const __m512i v_a  = _mm512_set1_epi8('a');
    const __m512i v_c  = _mm512_set1_epi8('c');
    const __m512i v_g  = _mm512_set1_epi8('g');
    const __m512i v_t  = _mm512_set1_epi8('t');
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i low = _mm512_or_si512(_mm512_loadu_si512((const void *)(seq + i)), v_20);
        uint64_t ok = (uint64_t)_mm512_cmpeq_epi8_mask(low, v_a) |
                      (uint64_t)_mm512_cmpeq_epi8_mask(low, v_c) |
                      (uint64_t)_mm512_cmpeq_epi8_mask(low, v_g) |
                      (uint64_t)_mm512_cmpeq_epi8_mask(low, v_t);
        if (ok != ~0ULL) return 1;
        i += 64;
    }
    return seqtk_has_ambig_avx2(seq + i, len - i);
}

void seqtk_shift_qual_avx512(uint8_t *qual, size_t len, int8_t delta) {
    const __m512i vd = _mm512_set1_epi8(delta);
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(qual + i));
        _mm512_storeu_si512((void *)(qual + i), _mm512_sub_epi8(v, vd));
        i += 64;
    }
    if (i < len) seqtk_shift_qual_avx2(qual + i, len - i, delta);
}

int seqtk_all_qual_ge_avx512(const uint8_t *qual, size_t len, int8_t thresh) {
    const __m512i vt = _mm512_set1_epi8(thresh);
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(qual + i));
        if (_mm512_cmplt_epi8_mask(v, vt) != 0) return 0;
        i += 64;
    }
    return seqtk_all_qual_ge_avx2(qual + i, len - i, thresh);
}

void seqtk_fqchk_accum_u16_avx512(const uint8_t *seq, const uint8_t *qual,
                                  size_t len, uint16_t *b_pos, uint16_t *q_pos) {
    const __m512i v_20 = _mm512_set1_epi8(0x20);
    const __m512i v_a  = _mm512_set1_epi8('a');
    const __m512i v_c  = _mm512_set1_epi8('c');
    const __m512i v_g  = _mm512_set1_epi8('g');
    const __m512i v_t  = _mm512_set1_epi8('t');
    const __m512i v_33 = _mm512_set1_epi8(33);
    const __m512i v_0  = _mm512_setzero_si512();
    const __m512i v_93 = _mm512_set1_epi8(93);

    uint8_t btmp[64] __attribute__((aligned(64)));
    uint8_t qtmp[64] __attribute__((aligned(64)));

    size_t i = 0;
    while (i + 64 <= len) {
        __m512i sv = _mm512_or_si512(_mm512_loadu_si512((const void *)(seq + i)), v_20);
        __mmask64 ma = _mm512_cmpeq_epi8_mask(sv, v_a);
        __mmask64 mc = _mm512_cmpeq_epi8_mask(sv, v_c);
        __mmask64 mg = _mm512_cmpeq_epi8_mask(sv, v_g);
        __mmask64 mt = _mm512_cmpeq_epi8_mask(sv, v_t);
        __m512i b = _mm512_set1_epi8(4);
        b = _mm512_mask_mov_epi8(b, ma, _mm512_set1_epi8(0));
        b = _mm512_mask_mov_epi8(b, mc, _mm512_set1_epi8(1));
        b = _mm512_mask_mov_epi8(b, mg, _mm512_set1_epi8(2));
        b = _mm512_mask_mov_epi8(b, mt, _mm512_set1_epi8(3));
        _mm512_storeu_si512((void *)btmp, b);

        __m512i qv = _mm512_loadu_si512((const void *)(qual + i));
        __m512i q_sub = _mm512_subs_epi8(qv, v_33);
        q_sub = _mm512_max_epi8(q_sub, v_0);
        q_sub = _mm512_min_epi8(q_sub, v_93);
        _mm512_storeu_si512((void *)qtmp, q_sub);

        uint16_t *bp = b_pos + i * 5;
        uint16_t *qp = q_pos + i * 94;
        for (size_t k = 0; k < 64; k += 4) {
            ++bp[(k + 0) * 5 + btmp[k + 0]];
            ++bp[(k + 1) * 5 + btmp[k + 1]];
            ++bp[(k + 2) * 5 + btmp[k + 2]];
            ++bp[(k + 3) * 5 + btmp[k + 3]];
            ++qp[(k + 0) * 94 + qtmp[k + 0]];
            ++qp[(k + 1) * 94 + qtmp[k + 1]];
            ++qp[(k + 2) * 94 + qtmp[k + 2]];
            ++qp[(k + 3) * 94 + qtmp[k + 3]];
        }
        i += 64;
    }
    if (i < len) {
        seqtk_fqchk_accum_u16_avx2(seq + i, qual + i, len - i,
                                   b_pos + i * 5, q_pos + i * 94);
    }
}

size_t seqtk_find_next_n15_avx512(const uint8_t *seq, size_t len, size_t start) {
    const __m512i v_20 = _mm512_set1_epi8(0x20);
    const __m512i v_a  = _mm512_set1_epi8('a');
    const __m512i v_c  = _mm512_set1_epi8('c');
    const __m512i v_g  = _mm512_set1_epi8('g');
    const __m512i v_t  = _mm512_set1_epi8('t');
    size_t i = start;
    while (i + 64 <= len) {
        __m512i low = _mm512_or_si512(_mm512_loadu_si512((const void *)(seq + i)), v_20);
        uint64_t ok = (uint64_t)_mm512_cmpeq_epi8_mask(low, v_a) |
                      (uint64_t)_mm512_cmpeq_epi8_mask(low, v_c) |
                      (uint64_t)_mm512_cmpeq_epi8_mask(low, v_g) |
                      (uint64_t)_mm512_cmpeq_epi8_mask(low, v_t);
        if (ok != ~0ULL) {
            uint64_t bad = ~ok;
            while (bad) {
                unsigned bit = (unsigned)__builtin_ctzll(bad);
                if (seqtk_nt16_table[seq[i + bit]] == 15) return i + bit;
                bad &= bad - 1;
            }
        }
        i += 64;
    }
    return seqtk_find_next_n15_avx2(seq, len, i);
}

size_t seqtk_find_next_het_avx512(const uint8_t *seq, size_t len, size_t start) {
    const __m512i v_20 = _mm512_set1_epi8(0x20);
    const __m512i v_a  = _mm512_set1_epi8('a');
    const __m512i v_c  = _mm512_set1_epi8('c');
    const __m512i v_g  = _mm512_set1_epi8('g');
    const __m512i v_t  = _mm512_set1_epi8('t');
    const __m512i v_n  = _mm512_set1_epi8('n');
    size_t i = start;
    while (i + 64 <= len) {
        __m512i low = _mm512_or_si512(_mm512_loadu_si512((const void *)(seq + i)), v_20);
        uint64_t skip = (uint64_t)_mm512_cmpeq_epi8_mask(low, v_a) |
                        (uint64_t)_mm512_cmpeq_epi8_mask(low, v_c) |
                        (uint64_t)_mm512_cmpeq_epi8_mask(low, v_g) |
                        (uint64_t)_mm512_cmpeq_epi8_mask(low, v_t) |
                        (uint64_t)_mm512_cmpeq_epi8_mask(low, v_n);
        if (skip != ~0ULL) {
            uint64_t cand = ~skip;
            while (cand) {
                unsigned bit = (unsigned)__builtin_ctzll(cand);
                if (seqtk_bitcnt_table[seqtk_nt16_table[seq[i + bit]]] == 2) return i + bit;
                cand &= cand - 1;
            }
        }
        i += 64;
    }
    return seqtk_find_next_het_avx2(seq, len, i);
}

size_t seqtk_find_next_gc_hit_avx512(const uint8_t *seq, size_t len,
                                     size_t start, int is_at) {
    const __m512i v_20 = _mm512_set1_epi8(0x20);
    const __m512i v1 = _mm512_set1_epi8(is_at ? 'a' : 'c');
    const __m512i v2 = _mm512_set1_epi8(is_at ? 't' : 'g');
    const __m512i v3 = _mm512_set1_epi8(is_at ? 'w' : 's');
    size_t i = start;
    while (i + 64 <= len) {
        __m512i low = _mm512_or_si512(_mm512_loadu_si512((const void *)(seq + i)), v_20);
        uint64_t hit = (uint64_t)_mm512_cmpeq_epi8_mask(low, v1) |
                       (uint64_t)_mm512_cmpeq_epi8_mask(low, v2) |
                       (uint64_t)_mm512_cmpeq_epi8_mask(low, v3);
        if (hit != 0) return i + (size_t)__builtin_ctzll(hit);
        i += 64;
    }
    return seqtk_find_next_gc_hit_avx2(seq, len, i, is_at);
}
