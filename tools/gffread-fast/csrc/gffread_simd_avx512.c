#include "gffread_simd.h"
#include <immintrin.h>

/* Strictly unaligned AVX-512 loads/stores (_mm512_loadu_si512 / _mm512_storeu_si512)
 * so objdump shows zero aligned zmm memory operands. */

size_t gff_find_newline_avx512(const uint8_t *buf, size_t len) {
    const __m512i nl = _mm512_set1_epi8('\n');
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        __mmask64 mask = _mm512_cmpeq_epi8_mask(v, nl);
        if (mask != 0) {
            return i + (size_t)__builtin_ctzll(mask);
        }
        i += 64;
    }
    if (i < len) {
        __mmask64 k = (len - i == 64) ? ~0ULL : ((1ULL << (len - i)) - 1ULL);
        __m512i v = _mm512_maskz_loadu_epi8(k, buf + i);
        __mmask64 mask = _mm512_mask_cmpeq_epi8_mask(k, v, nl);
        if (mask != 0) {
            return i + (size_t)__builtin_ctzll(mask);
        }
    }
    return len;
}

void gff_dna_upper_copy_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i a_m1 = _mm512_set1_epi8('a' - 1);
    const __m512i z_p1 = _mm512_set1_epi8('z' + 1);
    const __m512i diff = _mm512_set1_epi8(32);
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 m = _mm512_cmpgt_epi8_mask(v, a_m1) & _mm512_cmpgt_epi8_mask(z_p1, v);
        __m512i up = _mm512_mask_sub_epi8(v, m, v, diff);
        _mm512_storeu_si512((void *)(dst + i), up);
        i += 64;
    }
    gff_dna_upper_copy_scalar(src + i, dst + i, len - i);
}

void gff_dna_revcomp_copy_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i rev_shuf = _mm512_setr_epi32(
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203,
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203,
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203,
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203
    );
    const __m512i lane_rev = _mm512_setr_epi64(6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i to_upper = _mm512_set1_epi8((char)0xDF);
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vC = _mm512_set1_epi8('C');
    const __m512i vG = _mm512_set1_epi8('G');
    const __m512i vT = _mm512_set1_epi8('T');
    const __m512i vN = _mm512_set1_epi8('N');
    size_t i = 0;
    while (i + 64 <= len) {
        size_t s_off = len - i - 64;
        __m512i v = _mm512_loadu_si512((const void *)(src + s_off));
        __m512i r_lane = _mm512_shuffle_epi8(v, rev_shuf);
        __m512i r = _mm512_permutexvar_epi64(lane_rev, r_lane);
        __m512i u = _mm512_and_si512(r, to_upper);
        __mmask64 mA = _mm512_cmpeq_epi8_mask(u, vA);
        __mmask64 mC = _mm512_cmpeq_epi8_mask(u, vC);
        __mmask64 mG = _mm512_cmpeq_epi8_mask(u, vG);
        __mmask64 mT = _mm512_cmpeq_epi8_mask(u, vT);
        __mmask64 mN = _mm512_cmpeq_epi8_mask(u, vN);
        __mmask64 ok = mA | mC | mG | mT | mN;
        if (ok == ~0ULL) {
            __m512i out = vN;
            out = _mm512_mask_mov_epi8(out, mA, vT);
            out = _mm512_mask_mov_epi8(out, mC, vG);
            out = _mm512_mask_mov_epi8(out, mG, vC);
            out = _mm512_mask_mov_epi8(out, mT, vA);
            _mm512_storeu_si512((void *)(dst + i), out);
        } else {
            for (size_t k = 0; k < 64; k++) {
                dst[i + k] = gff_comp_lut[src[len - 1 - (i + k)]];
            }
        }
        i += 64;
    }
    for (; i < len; i++) {
        dst[i] = gff_comp_lut[src[len - 1 - i]];
    }
}

size_t gff_translate_codons_avx512(const uint8_t *dna, size_t dna_len, uint8_t *prot) {
    return gff_translate_codons_avx2(dna, dna_len, prot);
}

size_t gff_find_stop_avx512(const uint8_t *prot, size_t len) {
    const __m512i dot = _mm512_set1_epi8('.');
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(prot + i));
        __mmask64 mask = _mm512_cmpeq_epi8_mask(v, dot);
        if (mask != 0) return i + (size_t)__builtin_ctzll(mask);
        i += 64;
    }
    if (i < len) {
        __mmask64 k = (1ULL << (len - i)) - 1ULL;
        __m512i v = _mm512_maskz_loadu_epi8(k, prot + i);
        __mmask64 mask = _mm512_mask_cmpeq_epi8_mask(k, v, dot);
        if (mask != 0) return i + (size_t)__builtin_ctzll(mask);
    }
    return len;
}

size_t gff_split_tabs_avx512(const uint8_t *line, size_t len, size_t *out_starts, size_t *out_lens, size_t max_fields) {
    if (max_fields == 0) return 0;
    const __m512i tab = _mm512_set1_epi8('\t');
    size_t count = 0;
    size_t start = 0;
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(line + i));
        __mmask64 mask = _mm512_cmpeq_epi8_mask(v, tab);
        while (mask != 0) {
            unsigned int bit = (unsigned int)__builtin_ctzll(mask);
            size_t pos = i + bit;
            out_starts[count] = start;
            out_lens[count] = pos - start;
            count++;
            if (count == max_fields) return count;
            start = pos + 1;
            mask &= mask - 1;
        }
        i += 64;
    }
    if (i < len) {
        __mmask64 k = (1ULL << (len - i)) - 1ULL;
        __m512i v = _mm512_maskz_loadu_epi8(k, line + i);
        __mmask64 mask = _mm512_mask_cmpeq_epi8_mask(k, v, tab);
        while (mask != 0) {
            unsigned int bit = (unsigned int)__builtin_ctzll(mask);
            size_t pos = i + bit;
            out_starts[count] = start;
            out_lens[count] = pos - start;
            count++;
            if (count == max_fields) return count;
            start = pos + 1;
            mask &= mask - 1;
        }
    }
    if (count < max_fields) {
        out_starts[count] = start;
        out_lens[count] = len - start;
        count++;
    }
    return count;
}
