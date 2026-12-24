#include "gffread_simd.h"

/* IUPAC DNA complement lookup table (uppercase output matches Cufflinks gffread). */
const uint8_t gff_comp_lut[256] = {
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','T','V','G','H','N','N','C','D','N','N','M','N','K','N','N',
    'N','N','Y','S','A','A','B','W','X','R','N','N','N','N','N','N',
    'N','T','V','G','H','N','N','C','D','N','N','M','N','K','N','N',
    'N','N','Y','S','A','A','B','W','X','R','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
};

/* Base -> 0(A), 1(C), 2(G), 3(T/U), 4(other) */
const uint8_t gff_nt4_lut[256] = {
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4,
    4,4,4,4,3,3,4,4,4,4,4,4,4,4,4,4,
    4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4,
    4,4,4,4,3,3,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
};

/* Standard genetic code indexed by (b0 << 4) | (b1 << 2) | b2 with A=0,C=1,G=2,T=3.
 * Stop codons emit '.' to match Cufflinks v2.2.1 gffread -y output exactly. */
const uint8_t gff_codon_lut[64] = {
    'K','N','K','N', /* AAA AAC AAG AAT */
    'T','T','T','T', /* ACA ACC ACG ACT */
    'R','S','R','S', /* AGA AGC AGG AGT */
    'I','I','M','I', /* ATA ATC ATG ATT */
    'Q','H','Q','H', /* CAA CAC CAG CAT */
    'P','P','P','P', /* CCA CCC CCG CCT */
    'R','R','R','R', /* CGA CGC CGG CGT */
    'L','L','L','L', /* CTA CTC CTG CTT */
    'E','D','E','D', /* GAA GAC GAG GAT */
    'A','A','A','A', /* GCA GCC GCG GCT */
    'G','G','G','G', /* GGA GGC GGG GGT */
    'V','V','V','V', /* GTA GTC GTG GTT */
    '.','Y','.','Y', /* TAA TAC TAG TAT */
    'S','S','S','S', /* TCA TCC TCG TCT */
    '.','C','W','C', /* TGA TGC TGG TGT */
    'L','F','L','F', /* TTA TTC TTG TTT */
};

size_t gff_find_newline_scalar(const uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (buf[i] == '\n') return i;
    }
    return len;
}

void gff_dna_upper_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; i++) {
        uint8_t c = src[i];
        if (c >= 'a' && c <= 'z') c = (uint8_t)(c - 32);
        dst[i] = c;
    }
}

void gff_dna_revcomp_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; i++) {
        dst[i] = gff_comp_lut[src[len - 1 - i]];
    }
}

size_t gff_translate_codons_scalar(const uint8_t *dna, size_t dna_len, uint8_t *prot) {
    size_t n = dna_len / 3;
    for (size_t i = 0; i < n; i++) {
        uint8_t a = gff_nt4_lut[dna[i * 3]];
        uint8_t b = gff_nt4_lut[dna[i * 3 + 1]];
        uint8_t c = gff_nt4_lut[dna[i * 3 + 2]];
        if ((a | b | c) >= 4) {
            prot[i] = 'X';
        } else {
            prot[i] = gff_codon_lut[(a << 4) | (b << 2) | c];
        }
    }
    return n;
}

size_t gff_find_stop_scalar(const uint8_t *prot, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (prot[i] == '.') return i;
    }
    return len;
}

size_t gff_split_tabs_scalar(const uint8_t *line, size_t len, size_t *out_starts, size_t *out_lens, size_t max_fields) {
    if (max_fields == 0) return 0;
    size_t count = 0;
    size_t start = 0;
    for (size_t i = 0; i < len; i++) {
        if (line[i] == '\t') {
            if (count < max_fields) {
                out_starts[count] = start;
                out_lens[count] = i - start;
                count++;
                if (count == max_fields) return count;
            }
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
