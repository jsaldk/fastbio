#include "seqtk_simd.h"
#include <stdio.h>
#include <string.h>

const uint8_t seqtk_nt16_table[256] = {
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15,
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15,
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15,
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15,
    15, 1,14, 2, 13,15,15, 4, 11,15,15,12, 15, 3,15,15,
    15,15, 5, 6,  8,15, 7, 9,  0,10,15,15, 15,15,15,15,
    15, 1,14, 2, 13,15,15, 4, 11,15,15,12, 15, 3,15,15,
    15,15, 5, 6,  8,15, 7, 9,  0,10,15,15, 15,15,15,15,
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15,
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15,
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15,
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15,
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15,
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15,
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15,
    15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15
};

const uint8_t seqtk_nt6_table[256] = {
    0, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 1, 5, 2,  5, 5, 5, 3,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  4, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 1, 5, 2,  5, 5, 5, 3,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  4, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,
    5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5,  5, 5, 5, 5
};

const uint8_t seqtk_nt16to4_table[16] = {
    4, 0, 1, 4, 2, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4
};

const uint8_t seqtk_bitcnt_table[16] = {
    4, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
};

const uint8_t seqtk_comp_tab[256] = {
      0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,  15,
     16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,
     32,  33,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,
     48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,
     64, 'T', 'V', 'G', 'H', 'E', 'F', 'C', 'D', 'I', 'J', 'M', 'L', 'K', 'N', 'O',
    'P', 'Q', 'Y', 'S', 'A', 'A', 'B', 'W', 'X', 'R', 'Z',  91,  92,  93,  94,  95,
     64, 't', 'v', 'g', 'h', 'e', 'f', 'c', 'd', 'i', 'j', 'm', 'l', 'k', 'n', 'o',
    'p', 'q', 'y', 's', 'a', 'a', 'b', 'w', 'x', 'r', 'z', 123, 124, 125, 126, 127,
    128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143,
    144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159,
    160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175,
    176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
    192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207,
    208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223,
    224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239,
    240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255
};

void seqtk_revcomp_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        dst[i] = seqtk_comp_tab[src[len - 1 - i]];
    }
}

void seqtk_revcomp_inplace_scalar(uint8_t *seq, size_t len) {
    size_t half = len >> 1;
    for (size_t i = 0; i < half; ++i) {
        uint8_t c0 = seqtk_comp_tab[seq[i]];
        uint8_t c1 = seqtk_comp_tab[seq[len - 1 - i]];
        seq[i] = c1;
        seq[len - 1 - i] = c0;
    }
    if (len & 1) {
        seq[half] = seqtk_comp_tab[seq[half]];
    }
}

void seqtk_reverse_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        dst[i] = src[len - 1 - i];
    }
}

void seqtk_reverse_inplace_scalar(uint8_t *buf, size_t len) {
    size_t half = len >> 1;
    for (size_t i = 0; i < half; ++i) {
        uint8_t tmp = buf[i];
        buf[i] = buf[len - 1 - i];
        buf[len - 1 - i] = tmp;
    }
}

void seqtk_comp_counts_scalar(const uint8_t *seq, size_t len, uint8_t prev_b,
                              uint8_t next_b, int upper_only, int64_t cnt[11]) {
    if (len == 0) return;
    int lb = prev_b ? (int)seqtk_nt16_table[prev_b] : -1;
    uint8_t na = seq[0];
    int nb = seqtk_nt16_table[na];
    int nc = seqtk_bitcnt_table[nb];

    for (size_t i = 0; i < len; ++i) {
        uint8_t a = na;
        int b = nb;
        int c = nc;
        na = (i + 1 < len) ? seq[i + 1] : next_b;
        nb = seqtk_nt16_table[na];
        nc = seqtk_bitcnt_table[nb];

        int is_cpg = 0;
        if (b == 2 || b == 10) {
            if (nb == 4 || nb == 5) is_cpg = 1;
        } else if (b == 4 || b == 5) {
            if (lb == 2 || lb == 10) is_cpg = 1;
        }

        if (!upper_only || (a >= 'A' && a <= 'Z')) {
            if (c > 1) ++cnt[c + 2];
            if (c == 1) ++cnt[seqtk_nt16to4_table[b]];
            if (b == 10 || b == 5) ++cnt[9];
            else if (c == 2) ++cnt[8];
            if (is_cpg) {
                ++cnt[7];
                if (b == 10 || b == 5) ++cnt[10];
            }
        }
        lb = b;
    }
}

void seqtk_qual_mask_scalar(uint8_t *seq, const uint8_t *qual, size_t len,
                            int qual_thres, int max_q, uint8_t mask_chr) {
    if (mask_chr) {
        for (size_t i = 0; i < len; ++i) {
            int q = (int)(int8_t)qual[i];
            if (q < qual_thres || q > max_q) seq[i] = mask_chr;
        }
    } else {
        for (size_t i = 0; i < len; ++i) {
            int q = (int)(int8_t)qual[i];
            if (q < qual_thres || q > max_q) {
                uint8_t c = seq[i];
                if (c >= 'A' && c <= 'Z') seq[i] = c | 0x20;
            }
        }
    }
}

void seqtk_to_upper_scalar(uint8_t *seq, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = seq[i];
        if (c >= 'a' && c <= 'z') seq[i] = c & (uint8_t)~0x20;
    }
}

void seqtk_to_upper_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = src[i];
        dst[i] = (c >= 'a' && c <= 'z') ? (c & (uint8_t)~0x20) : c;
    }
}

int seqtk_has_ambig_scalar(const uint8_t *seq, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (seqtk_nt16to4_table[seqtk_nt16_table[seq[i]]] > 3) return 1;
    }
    return 0;
}

void seqtk_shift_qual_scalar(uint8_t *qual, size_t len, int8_t delta) {
    for (size_t i = 0; i < len; ++i) {
        qual[i] = (uint8_t)((int8_t)qual[i] - delta);
    }
}

int seqtk_all_qual_ge_scalar(const uint8_t *qual, size_t len, int8_t thresh) {
    for (size_t i = 0; i < len; ++i) {
        if ((int8_t)qual[i] < thresh) return 0;
    }
    return 1;
}

void seqtk_fqchk_accum_u16_scalar(const uint8_t *seq, const uint8_t *qual,
                                  size_t len, uint16_t *b_pos,
                                  uint16_t *q_pos) {
    for (size_t i = 0; i < len; ++i) {
        int q = (int)(int8_t)qual[i] - 33;
        if (q < 0) q = 0;
        if (q > 93) q = 93;
        int b = seqtk_nt6_table[seq[i]];
        b = b ? (b - 1) : 4;
        ++b_pos[i * 5 + (size_t)b];
        ++q_pos[i * 94 + (size_t)q];
    }
}

size_t seqtk_find_next_n15_scalar(const uint8_t *seq, size_t len, size_t start) {
    for (size_t i = start; i < len; ++i) {
        if (seqtk_nt16_table[seq[i]] == 15) return i;
    }
    return len;
}

size_t seqtk_find_next_het_scalar(const uint8_t *seq, size_t len, size_t start) {
    for (size_t i = start; i < len; ++i) {
        if (seqtk_bitcnt_table[seqtk_nt16_table[seq[i]]] == 2) return i;
    }
    return len;
}

size_t seqtk_find_next_gc_hit_scalar(const uint8_t *seq, size_t len,
                                     size_t start, int is_at) {
    if (is_at) {
        for (size_t i = start; i < len; ++i) {
            uint8_t c = seqtk_nt16_table[seq[i]];
            if (c == 1 || c == 8 || c == 9) return i;
        }
    } else {
        for (size_t i = start; i < len; ++i) {
            uint8_t c = seqtk_nt16_table[seq[i]];
            if (c == 2 || c == 4 || c == 6) return i;
        }
    }
    return len;
}

size_t seqtk_gc_scan(const uint8_t *seq, size_t len, int is_at, double q,
                     int min_l, double xdropoff, seqtk_gc_reg_t *out,
                     size_t max_out) {
    uint8_t hit_tab[256];
    for (int b = 0; b < 256; ++b) {
        uint8_t c = seqtk_nt16_table[b];
        hit_tab[b] = is_at ? (uint8_t)(c == 1 || c == 8 || c == 9)
                           : (uint8_t)(c == 2 || c == 4 || c == 6);
    }

    const double step[2] = { -1.0, q };
    size_t n_out = 0;
    size_t i = 0;

    while (i < len) {
        /* Inline fast scan for next GC/AT hit */
        while (i < len && !hit_tab[seq[i]]) ++i;
        if (i >= len) break;

        int64_t start = (int64_t)i;
        int64_t max_i = (int64_t)i;
        int64_t cur_hits = 1;
        int64_t max_hits = 1;
        double sc = q;
        double max = q;
        ++i;

        /* Tight inner loop while active (sc >= 0 && max - sc <= xdropoff) */
        while (i < len) {
            uint32_t h = hit_tab[seq[i]];
            cur_hits += (int64_t)h;
            sc += step[h];
            if (sc > max) {
                max = sc;
                max_i = (int64_t)i;
                max_hits = cur_hits;
            } else if (sc < 0.0 || max - sc > xdropoff) {
                if (__builtin_expect(max_i + 1 - start >= min_l, 0)) {
                    if (n_out < max_out) {
                        out[n_out].start = (int32_t)start;
                        out[n_out].end   = (int32_t)(max_i + 1);
                        out[n_out].hits  = (int32_t)max_hits;
                    }
                    ++n_out;
                }
                i = (size_t)max_i + 1;
                max = 0.0;
                break;
            }
            ++i;
        }
        if (i >= len && max > 0.0 && max_i + 1 - start >= min_l) {
            if (n_out < max_out) {
                out[n_out].start = (int32_t)start;
                out[n_out].end   = (int32_t)(max_i + 1);
                out[n_out].hits  = (int32_t)max_hits;
            }
            ++n_out;
        }
    }
    return n_out;
}

size_t seqtk_fmt_fqchk_hdr(char *buf, size_t cap, int min_len, int max_len,
                           double avg_len, int n_diff_q) {
    int n = snprintf(buf, cap,
                     "min_len: %d; max_len: %d; avg_len: %.2f; %d distinct quality values\n",
                     min_len, max_len, avg_len, n_diff_q);
    return n > 0 ? (size_t)n : 0;
}

size_t seqtk_fmt_fqchk_row(char *buf, size_t cap, int pos, int64_t sum,
                           const int64_t b[5], double avg_q, double err_q,
                           int qthres, const int64_t q[94],
                           const int64_t allq[94], int64_t sum_low) {
    size_t off = 0;
    int n;
    if (pos <= 0) {
        n = snprintf(buf + off, cap - off, "ALL");
    } else {
        n = snprintf(buf + off, cap - off, "%d", pos);
    }
    if (n > 0) off += (size_t)n;
    n = snprintf(buf + off, cap - off, "\t%lld", (long long)sum);
    if (n > 0) off += (size_t)n;
    for (int k = 0; k <= 4; ++k) {
        n = snprintf(buf + off, cap - off, "\t%.1f", 100.0 * (double)b[k] / (double)sum);
        if (n > 0) off += (size_t)n;
    }
    n = snprintf(buf + off, cap - off, "\t%.1f\t%.1f", avg_q, err_q);
    if (n > 0) off += (size_t)n;
    if (qthres <= 0) {
        for (int k = 0; k <= 93; ++k) {
            if (allq[k] > 0) {
                n = snprintf(buf + off, cap - off, "\t%.2f",
                             100.0 * (double)q[k] / (double)sum);
                if (n > 0) off += (size_t)n;
            }
        }
    } else {
        n = snprintf(buf + off, cap - off, "\t%.1f\t%.1f",
                     100.0 * (double)sum_low / (double)sum,
                     100.0 * (double)(sum - sum_low) / (double)sum);
        if (n > 0) off += (size_t)n;
    }
    if (off < cap) buf[off++] = '\n';
    return off;
}

size_t seqtk_fmt_hety_row(char *buf, size_t cap, const char *name,
                          size_t name_len, int beg, int end, double rate,
                          int total, int hets) {
    int n = snprintf(buf, cap, "%.*s\t%d\t%d\t%.2f\t%d\t%d\n",
                     (int)name_len, name, beg, end, rate, total, hets);
    return n > 0 ? (size_t)n : 0;
}
