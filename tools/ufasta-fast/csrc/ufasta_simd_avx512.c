#include "ufasta_simd.h"
#include <immintrin.h>

/* Strictly unaligned AVX-512F/BW/VL kernels: ZERO aligned ZMM memory ops. */

size_t ufasta_find_byte_avx512(const uint8_t *buf, size_t len, uint8_t needle) {
    const __m512i target = _mm512_set1_epi8((char)needle);
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        __mmask64 mask = _mm512_cmpeq_epi8_mask(v, target);
        if (mask != 0) {
            return i + (size_t)__builtin_ctzll(mask);
        }
        i += 64;
    }
    if (i < len) {
        __mmask64 tail = ((__mmask64)1 << (len - i)) - 1;
        __m512i v = _mm512_maskz_loadu_epi8(tail, buf + i);
        __mmask64 mask = _mm512_mask_cmpeq_epi8_mask(tail, v, target);
        if (mask != 0) {
            return i + (size_t)__builtin_ctzll(mask);
        }
    }
    return len;
}

uint64_t ufasta_count_byte_avx512(const uint8_t *buf, size_t len, uint8_t needle) {
    const __m512i target = _mm512_set1_epi8((char)needle);
    uint64_t total = 0;
    size_t i = 0;
    while (i + 64 * 4 <= len) {
        __m512i v0 = _mm512_loadu_si512((const void *)(buf + i));
        __m512i v1 = _mm512_loadu_si512((const void *)(buf + i + 64));
        __m512i v2 = _mm512_loadu_si512((const void *)(buf + i + 128));
        __m512i v3 = _mm512_loadu_si512((const void *)(buf + i + 192));
        __mmask64 m0 = _mm512_cmpeq_epi8_mask(v0, target);
        __mmask64 m1 = _mm512_cmpeq_epi8_mask(v1, target);
        __mmask64 m2 = _mm512_cmpeq_epi8_mask(v2, target);
        __mmask64 m3 = _mm512_cmpeq_epi8_mask(v3, target);
        total += (uint64_t)__builtin_popcountll(m0)
               + (uint64_t)__builtin_popcountll(m1)
               + (uint64_t)__builtin_popcountll(m2)
               + (uint64_t)__builtin_popcountll(m3);
        i += 256;
    }
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        __mmask64 m = _mm512_cmpeq_epi8_mask(v, target);
        total += (uint64_t)__builtin_popcountll(m);
        i += 64;
    }
    if (i < len) {
        __mmask64 tail = ((__mmask64)1 << (len - i)) - 1;
        __m512i v = _mm512_maskz_loadu_epi8(tail, buf + i);
        __mmask64 m = _mm512_mask_cmpeq_epi8_mask(tail, v, target);
        total += (uint64_t)__builtin_popcountll(m);
    }
    return total;
}

size_t ufasta_copy_strip_nl_avx512(const uint8_t *src, size_t len, uint8_t *dst) {
    const __m512i nl = _mm512_set1_epi8('\n');
    size_t i = 0;
    size_t out = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 eq = _mm512_cmpeq_epi8_mask(v, nl);
        if (eq == 0) {
            _mm512_storeu_si512((void *)(dst + out), v);
            out += 64;
        } else {
            for (size_t k = 0; k < 64; ++k) {
                uint8_t c = src[i + k];
                if (c != '\n') dst[out++] = c;
            }
        }
        i += 64;
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        if (c != '\n') dst[out++] = c;
    }
    return out;
}

size_t ufasta_copy_strip_ws_avx512(const uint8_t *src, size_t len, uint8_t *dst) {
    const __m512i sp = _mm512_set1_epi8(' ');
    size_t i = 0;
    size_t out = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 gt = _mm512_cmpgt_epi8_mask(v, sp);
        if (gt == ~(__mmask64)0) {
            _mm512_storeu_si512((void *)(dst + out), v);
            out += 64;
        } else {
            for (size_t k = 0; k < 64; ++k) {
                uint8_t c = src[i + k];
                if (c != '\n' && c != '\r' && c != ' ' && c != '\t' && c != '\v' && c != '\f') {
                    dst[out++] = c;
                }
            }
        }
        i += 64;
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        if (c != '\n' && c != '\r' && c != ' ' && c != '\t' && c != '\v' && c != '\f') {
            dst[out++] = c;
        }
    }
    return out;
}

size_t ufasta_copy_strip_nl_case_avx512(const uint8_t *src, size_t len, uint8_t *dst, int to_upper, int strip_ws) {
    const __m512i nl = _mm512_set1_epi8('\n');
    const __m512i sp = _mm512_set1_epi8(' ');
    const __m512i lo_a = _mm512_set1_epi8('a');
    const __m512i lo_z = _mm512_set1_epi8('z');
    const __m512i hi_a = _mm512_set1_epi8('A');
    const __m512i hi_z = _mm512_set1_epi8('Z');
    const __m512i delta32 = _mm512_set1_epi8(32);

    size_t i = 0;
    size_t out = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 ws_ok = strip_ws
            ? (_mm512_cmpgt_epi8_mask(v, sp) == ~(__mmask64)0)
            : (_mm512_cmpeq_epi8_mask(v, nl) == 0);
        if (ws_ok) {
            if (to_upper > 0) {
                __mmask64 m = _mm512_cmpge_epu8_mask(v, lo_a) & _mm512_cmple_epu8_mask(v, lo_z);
                v = _mm512_mask_sub_epi8(v, m, v, delta32);
            } else if (to_upper < 0) {
                __mmask64 m = _mm512_cmpge_epu8_mask(v, hi_a) & _mm512_cmple_epu8_mask(v, hi_z);
                v = _mm512_mask_add_epi8(v, m, v, delta32);
            }
            _mm512_storeu_si512((void *)(dst + out), v);
            out += 64;
        } else {
            for (size_t k = 0; k < 64; ++k) {
                uint8_t c = src[i + k];
                if (strip_ws) {
                    if (c == '\n' || c == '\r' || c == ' ' || c == '\t' || c == '\v' || c == '\f') continue;
                } else if (c == '\n') {
                    continue;
                }
                if (to_upper > 0 && c >= 'a' && c <= 'z') c -= 32;
                else if (to_upper < 0 && c >= 'A' && c <= 'Z') c += 32;
                dst[out++] = c;
            }
        }
        i += 64;
    }
    for (; i < len; ++i) {
        uint8_t c = src[i];
        if (strip_ws) {
            if (c == '\n' || c == '\r' || c == ' ' || c == '\t' || c == '\v' || c == '\f') continue;
        } else if (c == '\n') {
            continue;
        }
        if (to_upper > 0 && c >= 'a' && c <= 'z') c -= 32;
        else if (to_upper < 0 && c >= 'A' && c <= 'Z') c += 32;
        dst[out++] = c;
    }
    return out;
}

void ufasta_revcomp_bytes_avx512(const uint8_t *src, size_t len, uint8_t *dst) {
    /* Use AVX-512F/BW/VL 512-bit unaligned loads/stores + masked byte transforms */
    const __m512i rev_q = _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    const __m512i rev_b16 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        7,6,5,4,3,2,1,0, 15,14,13,12,11,10,9,8
    ));

    const __m512i bit_case = _mm512_set1_epi8(0x20);
    const __m512i off_a = _mm512_set1_epi8('A');
    const __m512i max_25 = _mm512_set1_epi8(25);

    const __m512i d_lo = _mm512_broadcast_i32x4(_mm_setr_epi8(
        'T'-'A', 0, 'G'-'C', 0, 0, 0, 'C'-'G', 0,
        0, 0, 0, 0, 0, 0, 0, 0
    ));
    const __m512i d_hi = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 0, 0, 'A'-'T', 'A'-'U', 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0
    ));
    const __m512i sixteen = _mm512_set1_epi8(16);

    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i upper = _mm512_andnot_si512(bit_case, v);
        __m512i idx = _mm512_sub_epi8(upper, off_a);
        __mmask64 valid = _mm512_cmple_epu8_mask(idx, max_25);
        __mmask64 is_hi = _mm512_cmpge_epu8_mask(idx, sixteen);
        __m512i dl = _mm512_shuffle_epi8(d_lo, idx);
        __m512i dh = _mm512_shuffle_epi8(d_hi, _mm512_sub_epi8(idx, sixteen));
        __m512i delta = _mm512_mask_mov_epi8(dl, is_hi, dh);
        __m512i comp = _mm512_mask_add_epi8(v, valid, v, delta);
        /* Reverse 64 bytes: reverse bytes inside each 64-bit qword, then reverse qwords */
        __m512i rev_in_q = _mm512_shuffle_epi8(comp, rev_b16);
        __m512i rev_all = _mm512_permutexvar_epi64(rev_q, rev_in_q);
        _mm512_storeu_si512((void *)(dst + len - i - 64), rev_all);
        i += 64;
    }
    for (; i < len; ++i) {
        dst[len - 1 - i] = ufasta_comp_lut[src[i]];
    }
}
