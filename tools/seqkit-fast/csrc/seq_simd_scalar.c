#include "seq_simd.h"

static inline uint8_t comp_byte(uint8_t b, int is_rna) {
    uint8_t lower = b | 0x20u;
    if (lower < 'a' || lower > 'z') {
        return b;
    }
    static const uint8_t dna_tbl[26] = {
        'T', 'V', 'G', 'H', 'E', 'F', 'C', 'D', 'I', 'J', 'M', 'L', 'K',
        'N', 'O', 'P', 'Q', 'Y', 'S', 'A', 'A', 'B', 'W', 'X', 'R', 'Z'
    };
    uint8_t c = dna_tbl[lower - 'a'];
    if (is_rna && lower == 'a') {
        c = 'U';
    }
    return c | (b & 0x20u);
}

void sk_count_gc_gap_default_scalar(const uint8_t *seq, size_t len,
                                    uint64_t *gc_out, uint64_t *gap_out) {
    uint64_t gc = 0, gap = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = seq[i];
        uint8_t lo = b | 0x20u;
        if (lo == 'g' || lo == 'c') {
            gc++;
        } else if (b == '-' || b == ' ' || b == '.') {
            gap++;
        }
    }
    *gc_out += gc;
    *gap_out += gap;
}

void sk_count_g_c_scalar(const uint8_t *seq, size_t len,
                         uint64_t *g_out, uint64_t *c_out) {
    uint64_t g = 0, c = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t lo = seq[i] | 0x20u;
        g += (lo == 'g');
        c += (lo == 'c');
    }
    *g_out += g;
    *c_out += c;
}

void sk_qual_hist_256(const uint8_t *qual, size_t len, uint64_t hist[256]) {
    size_t i = 0;
    if (len >= 1024) {
        uint64_t h0[256] = {0};
        uint64_t h1[256] = {0};
        uint64_t h2[256] = {0};
        uint64_t h3[256] = {0};
        for (; i + 4 <= len; i += 4) {
            h0[qual[i]]++;
            h1[qual[i + 1]]++;
            h2[qual[i + 2]]++;
            h3[qual[i + 3]]++;
        }
        for (; i < len; ++i) {
            h0[qual[i]]++;
        }
        for (size_t k = 0; k < 256; ++k) {
            hist[k] += h0[k] + h1[k] + h2[k] + h3[k];
        }
    } else {
        for (; i + 4 <= len; i += 4) {
            hist[qual[i]]++;
            hist[qual[i + 1]]++;
            hist[qual[i + 2]]++;
            hist[qual[i + 3]]++;
        }
        for (; i < len; ++i) {
            hist[qual[i]]++;
        }
    }
}

void sk_reverse_inplace_scalar(uint8_t *buf, size_t len) {
    if (len < 2) return;
    size_t i = 0, j = len - 1;
    while (i < j) {
        uint8_t tmp = buf[i];
        buf[i] = buf[j];
        buf[j] = tmp;
        ++i;
        --j;
    }
}

void sk_complement_inplace_scalar(uint8_t *buf, size_t len, int is_rna) {
    for (size_t i = 0; i < len; ++i) {
        buf[i] = comp_byte(buf[i], is_rna);
    }
}

void sk_revcomp_inplace_scalar(uint8_t *buf, size_t len, int is_rna) {
    if (len == 0) return;
    size_t i = 0, j = len - 1;
    while (i < j) {
        uint8_t a = comp_byte(buf[i], is_rna);
        uint8_t b = comp_byte(buf[j], is_rna);
        buf[i] = b;
        buf[j] = a;
        ++i;
        --j;
    }
    if (i == j) {
        buf[i] = comp_byte(buf[i], is_rna);
    }
}

void sk_to_upper_inplace_scalar(uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = buf[i];
        if (b >= 'a' && b <= 'z') {
            buf[i] = b - 32u;
        }
    }
}

void sk_to_lower_inplace_scalar(uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = buf[i];
        if (b >= 'A' && b <= 'Z') {
            buf[i] = b + 32u;
        }
    }
}

void sk_dna_to_rna_inplace_scalar(uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (buf[i] == 'T') buf[i] = 'U';
        else if (buf[i] == 't') buf[i] = 'u';
    }
}

void sk_rna_to_dna_inplace_scalar(uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (buf[i] == 'U') buf[i] = 'T';
        else if (buf[i] == 'u') buf[i] = 't';
    }
}

int sk_fasta_stats_scan_scalar(const uint8_t *data, size_t len, SkFastaStatsState *st) {
    size_t i = 0;
    if (!st->have_record) {
        while (i < len && data[i] == '\n') {
            ++i;
        }
        if (i == len) {
            return 0;
        }
        if (data[i] != '>') {
            return -1;
        }
        st->have_record = 1;
        st->in_header = 1;
        st->prev_is_nl = 0;
        st->cur_len = 0;
        ++i;
    }

    uint64_t num_seqs = st->num_seqs;
    uint64_t sum_len = st->sum_len;
    uint64_t min_len = st->min_len;
    uint64_t max_len = st->max_len;
    uint64_t cur_len = st->cur_len;
    uint32_t in_header = st->in_header;
    uint32_t prev_is_nl = st->prev_is_nl;

    for (; i < len; ++i) {
        uint8_t b = data[i];
        if (in_header) {
            if (b == '\n') {
                in_header = 0;
                prev_is_nl = 1;
            }
        } else {
            if (prev_is_nl && b == '>') {
                num_seqs += 1;
                sum_len += cur_len;
                if (cur_len < min_len) min_len = cur_len;
                if (cur_len > max_len) max_len = cur_len;
                cur_len = 0;
                in_header = 1;
                prev_is_nl = 0;
            } else if (b == '\n') {
                prev_is_nl = 1;
            } else {
                cur_len += 1;
                prev_is_nl = 0;
            }
        }
    }

    st->num_seqs = num_seqs;
    st->sum_len = sum_len;
    st->min_len = min_len;
    st->max_len = max_len;
    st->cur_len = cur_len;
    st->in_header = in_header;
    st->prev_is_nl = prev_is_nl;
    return 0;
}

int sk_fasta_fx2tab_stream_scalar(const uint8_t *data, size_t len,
                                  SkFastaFx2TabState *st,
                                  uint8_t *out, size_t out_cap,
                                  size_t *in_consumed, size_t *out_written) {
    size_t i = 0;
    size_t o = 0;
    size_t out_limit = (out_cap >= 64) ? (out_cap - 64) : 0;

    if (!st->have_record) {
        while (i < len && data[i] == '\n') {
            ++i;
        }
        if (i == len) {
            *in_consumed = i;
            *out_written = o;
            return 0;
        }
        if (data[i] != '>') {
            *in_consumed = i;
            *out_written = o;
            return -1;
        }
        st->have_record = 1;
        st->in_header = 1;
        st->prev_is_nl = 0;
        ++i;
    }

    uint32_t in_header = st->in_header;
    uint32_t prev_is_nl = st->prev_is_nl;
    uint32_t no_qual = st->no_qual;

    while (i < len && o <= out_limit) {
        uint8_t b = data[i++];
        if (in_header) {
            if (b == '\n') {
                out[o++] = '\t';
                in_header = 0;
                prev_is_nl = 1;
            } else {
                out[o++] = b;
            }
        } else {
            if (prev_is_nl && b == '>') {
                if (!no_qual) {
                    out[o++] = '\t';
                }
                out[o++] = '\n';
                in_header = 1;
                prev_is_nl = 0;
            } else if (b == '\n') {
                prev_is_nl = 1;
            } else {
                out[o++] = b;
                prev_is_nl = 0;
            }
        }
    }

    st->in_header = in_header;
    st->prev_is_nl = prev_is_nl;
    *in_consumed = i;
    *out_written = o;
    return 0;
}
