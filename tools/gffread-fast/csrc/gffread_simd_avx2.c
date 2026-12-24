#include "gffread_simd.h"
#include <immintrin.h>

size_t gff_find_newline_avx2(const uint8_t *buf, size_t len) {
    const __m256i nl = _mm256_set1_epi8('\n');
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
        int mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, nl));
        if (mask != 0) {
            return i + (size_t)__builtin_ctz((unsigned int)mask);
        }
        i += 32;
    }
    return i + gff_find_newline_scalar(buf + i, len - i);
}

void gff_dna_upper_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i a_m1 = _mm256_set1_epi8('a' - 1);
    const __m256i z_p1 = _mm256_set1_epi8('z' + 1);
    const __m256i diff = _mm256_set1_epi8(32);
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i ge_a = _mm256_cmpgt_epi8(v, a_m1);
        __m256i le_z = _mm256_cmpgt_epi8(z_p1, v);
        __m256i mask = _mm256_and_si256(ge_a, le_z);
        __m256i up = _mm256_sub_epi8(v, _mm256_and_si256(mask, diff));
        _mm256_storeu_si256((__m256i *)(dst + i), up);
        i += 32;
    }
    gff_dna_upper_copy_scalar(src + i, dst + i, len - i);
}

void gff_dna_revcomp_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    /* Fast vectorized reverse + ACGT complement for clean DNA chunks, scalar fallback for IUPAC. */
    const __m256i rev_shuf = _mm256_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
    );
    const __m256i to_upper = _mm256_set1_epi8((char)0xDF);
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i vN = _mm256_set1_epi8('N');
    size_t i = 0;
    while (i + 32 <= len) {
        size_t s_off = len - i - 32;
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + s_off));
        __m256i r_lane = _mm256_shuffle_epi8(v, rev_shuf);
        __m256i r = _mm256_permute2x128_si256(r_lane, r_lane, 0x01);
        __m256i u = _mm256_and_si256(r, to_upper);
        __m256i mA = _mm256_cmpeq_epi8(u, vA);
        __m256i mC = _mm256_cmpeq_epi8(u, vC);
        __m256i mG = _mm256_cmpeq_epi8(u, vG);
        __m256i mT = _mm256_cmpeq_epi8(u, vT);
        __m256i mN = _mm256_cmpeq_epi8(u, vN);
        __m256i ok = _mm256_or_si256(_mm256_or_si256(_mm256_or_si256(mA, mC), _mm256_or_si256(mG, mT)), mN);
        if (_mm256_movemask_epi8(ok) == -1) {
            __m256i out = vN;
            out = _mm256_blendv_epi8(out, vT, mA);
            out = _mm256_blendv_epi8(out, vG, mC);
            out = _mm256_blendv_epi8(out, vC, mG);
            out = _mm256_blendv_epi8(out, vA, mT);
            _mm256_storeu_si256((__m256i *)(dst + i), out);
        } else {
            for (size_t k = 0; k < 32; k++) {
                dst[i + k] = gff_comp_lut[src[len - 1 - (i + k)]];
            }
        }
        i += 32;
    }
    for (; i < len; i++) {
        dst[i] = gff_comp_lut[src[len - 1 - i]];
    }
}

size_t gff_translate_codons_avx2(const uint8_t *dna, size_t dna_len, uint8_t *prot) {
    /* Table-driven exact codon translation with 4-way unrolled scalar loop (no gather stalls). */
    size_t n = dna_len / 3;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        size_t o = i * 3;
        uint8_t a0 = gff_nt4_lut[dna[o]],     b0 = gff_nt4_lut[dna[o + 1]],  c0 = gff_nt4_lut[dna[o + 2]];
        uint8_t a1 = gff_nt4_lut[dna[o + 3]], b1 = gff_nt4_lut[dna[o + 4]],  c1 = gff_nt4_lut[dna[o + 5]];
        uint8_t a2 = gff_nt4_lut[dna[o + 6]], b2 = gff_nt4_lut[dna[o + 7]],  c2 = gff_nt4_lut[dna[o + 8]];
        uint8_t a3 = gff_nt4_lut[dna[o + 9]], b3 = gff_nt4_lut[dna[o + 10]], c3 = gff_nt4_lut[dna[o + 11]];
        prot[i]     = ((a0 | b0 | c0) >= 4) ? 'X' : gff_codon_lut[(a0 << 4) | (b0 << 2) | c0];
        prot[i + 1] = ((a1 | b1 | c1) >= 4) ? 'X' : gff_codon_lut[(a1 << 4) | (b1 << 2) | c1];
        prot[i + 2] = ((a2 | b2 | c2) >= 4) ? 'X' : gff_codon_lut[(a2 << 4) | (b2 << 2) | c2];
        prot[i + 3] = ((a3 | b3 | c3) >= 4) ? 'X' : gff_codon_lut[(a3 << 4) | (b3 << 2) | c3];
    }
    for (; i < n; i++) {
        uint8_t a = gff_nt4_lut[dna[i * 3]];
        uint8_t b = gff_nt4_lut[dna[i * 3 + 1]];
        uint8_t c = gff_nt4_lut[dna[i * 3 + 2]];
        prot[i] = ((a | b | c) >= 4) ? 'X' : gff_codon_lut[(a << 4) | (b << 2) | c];
    }
    return n;
}

size_t gff_find_stop_avx2(const uint8_t *prot, size_t len) {
    const __m256i dot = _mm256_set1_epi8('.');
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(prot + i));
        int mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, dot));
        if (mask != 0) return i + (size_t)__builtin_ctz((unsigned int)mask);
        i += 32;
    }
    return i + gff_find_stop_scalar(prot + i, len - i);
}

size_t gff_split_tabs_avx2(const uint8_t *line, size_t len, size_t *out_starts, size_t *out_lens, size_t max_fields) {
    if (max_fields == 0) return 0;
    const __m256i tab = _mm256_set1_epi8('\t');
    size_t count = 0;
    size_t start = 0;
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(line + i));
        unsigned int mask = (unsigned int)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, tab));
        while (mask != 0) {
            unsigned int bit = (unsigned int)__builtin_ctz(mask);
            size_t pos = i + bit;
            out_starts[count] = start;
            out_lens[count] = pos - start;
            count++;
            if (count == max_fields) return count;
            start = pos + 1;
            mask &= mask - 1;
        }
        i += 32;
    }
    for (; i < len; i++) {
        if (line[i] == '\t') {
            out_starts[count] = start;
            out_lens[count] = i - start;
            count++;
            if (count == max_fields) return count;
            start = i + 1;
        }
    }
    if (count < max_fields) {
        out_starts[count] = start;
        out_lens[count] = len - start;
        count++;
    }
    return count;
}
