#include "bed_simd.h"
#include <string.h>

static inline int is_header_line(const uint8_t *p, size_t len) {
    if (__builtin_expect(len == 0, 0)) return 1;
    uint8_t c0 = p[0];
    if (__builtin_expect(c0 != '#' && c0 != 't' && c0 != 'b', 1)) return 0;
    if (c0 == '#') return 1;
    if (len >= 6 && (memcmp(p, "track ", 6) == 0 || memcmp(p, "track\t", 6) == 0)) return 1;
    if (len >= 8 && (memcmp(p, "browser ", 8) == 0 || memcmp(p, "browser\t", 8) == 0)) return 1;
    return 0;
}

static inline int parse_u64_fast(const uint8_t *p, const uint8_t *end, uint64_t *val) {
    if (p >= end) return 0;
    uint64_t v = 0;
    while (p < end) {
        uint8_t c = *p++;
        if (c < '0' || c > '9') return 0;
        v = v * 10 + (uint64_t)(c - '0');
    }
    *val = v;
    return 1;
}

size_t bed_simd_find_byte_base(const uint8_t *buf, size_t len, uint8_t target) {
    const uint8_t *p = (const uint8_t *)memchr(buf, target, len);
    return p ? (size_t)(p - buf) : len;
}

int64_t bed_simd_parse_bed_chunk_base(
    const uint8_t *buf,
    size_t len,
    RawBedRec *out,
    size_t max_recs,
    size_t *bytes_consumed,
    int skip_headers
) {
    size_t pos = 0;
    size_t count = 0;

    while (pos < len && count < max_recs) {
        size_t line_start = pos;
        size_t rel_nl = bed_simd_find_byte_base(buf + pos, len - pos, '\n');
        size_t line_end = pos + rel_nl;
        size_t next_pos = (line_end < len) ? (line_end + 1) : len;

        size_t trimmed_end = line_end;
        if (trimmed_end > line_start && buf[trimmed_end - 1] == '\r') {
            trimmed_end--;
        }
        size_t l_len = trimmed_end - line_start;
        if (l_len == 0) {
            pos = next_pos;
            continue;
        }

        const uint8_t *lp = buf + line_start;
        if (is_header_line(lp, l_len)) {
            if (skip_headers) {
                pos = next_pos;
                continue;
            }
            *bytes_consumed = line_start;
            return (int64_t)count;
        }

        const uint8_t *lend = lp + l_len;
        const uint8_t *t1 = (const uint8_t *)memchr(lp, '\t', l_len);
        if (!t1 || t1 == lp) {
            *bytes_consumed = line_start;
            return -1;
        }
        const uint8_t *t2 = (const uint8_t *)memchr(t1 + 1, '\t', (size_t)(lend - (t1 + 1)));
        if (!t2) {
            *bytes_consumed = line_start;
            return -1;
        }
        const uint8_t *t3 = (const uint8_t *)memchr(t2 + 1, '\t', (size_t)(lend - (t2 + 1)));
        const uint8_t *col2_end = t3 ? t3 : lend;

        uint64_t s = 0, e = 0;
        if (!parse_u64_fast(t1 + 1, t2, &s) || !parse_u64_fast(t2 + 1, col2_end, &e)) {
            *bytes_consumed = line_start;
            return -1;
        }

        uint8_t ncols = 3;
        uint8_t strand = 0;
        if (t3) {
            const uint8_t *cur = t3 + 1;
            ncols = 4;
            while (cur <= lend) {
                const uint8_t *tn = (const uint8_t *)memchr(cur, '\t', (size_t)(lend - cur));
                if (ncols == 6) {
                    const uint8_t *ce = tn ? tn : lend;
                    if (ce - cur == 1) {
                        if (*cur == '+') strand = 1;
                        else if (*cur == '-') strand = 2;
                        else strand = 3;
                    } else if (ce > cur) {
                        strand = 3;
                    }
                }
                if (!tn) break;
                if (ncols < 255) ncols++;
                cur = tn + 1;
            }
        }

        RawBedRec *r = &out[count++];
        r->start = s;
        r->end = e;
        r->line_off = (uint64_t)line_start;
        r->line_len = (uint32_t)l_len;
        r->chrom_off_rel = 0;
        r->chrom_len = (uint16_t)(t1 - lp);
        r->strand = strand;
        r->ncols = ncols;
        pos = next_pos;
    }

    *bytes_consumed = pos;
    return (int64_t)count;
}

uint64_t bed_simd_count_gt_u64_base(const uint64_t *ends, size_t n, uint64_t q_start) {
    uint64_t c = 0;
    for (size_t i = 0; i < n; i++) {
        c += (ends[i] > q_start);
    }
    return c;
}

void bed_simd_prefix_max_u64_base(const uint64_t *in, uint64_t *out, size_t n) {
    uint64_t m = 0;
    for (size_t i = 0; i < n; i++) {
        if (in[i] > m) m = in[i];
        out[i] = m;
    }
}

static const uint8_t DNA_COMP[256] = {
    ['A'] = 'T', ['T'] = 'A', ['C'] = 'G', ['G'] = 'C',
    ['a'] = 't', ['t'] = 'a', ['c'] = 'g', ['g'] = 'c',
    ['U'] = 'A', ['u'] = 'a',
    ['R'] = 'Y', ['Y'] = 'R', ['r'] = 'y', ['y'] = 'r',
    ['S'] = 'S', ['W'] = 'W', ['s'] = 's', ['w'] = 'w',
    ['K'] = 'M', ['M'] = 'K', ['k'] = 'm', ['m'] = 'k',
    ['B'] = 'V', ['V'] = 'B', ['b'] = 'v', ['v'] = 'b',
    ['D'] = 'H', ['H'] = 'D', ['d'] = 'h', ['h'] = 'd',
    ['N'] = 'N', ['n'] = 'n',
};

static const uint8_t RNA_COMP[256] = {
    ['A'] = 'U', ['U'] = 'A', ['T'] = 'A', ['C'] = 'G', ['G'] = 'C',
    ['a'] = 'u', ['u'] = 'a', ['t'] = 'a', ['c'] = 'g', ['g'] = 'c',
    ['R'] = 'Y', ['Y'] = 'R', ['r'] = 'y', ['y'] = 'r',
    ['S'] = 'S', ['W'] = 'W', ['s'] = 's', ['w'] = 'w',
    ['K'] = 'M', ['M'] = 'K', ['k'] = 'm', ['m'] = 'k',
    ['B'] = 'V', ['V'] = 'B', ['b'] = 'v', ['v'] = 'b',
    ['D'] = 'H', ['H'] = 'D', ['d'] = 'h', ['h'] = 'd',
    ['N'] = 'N', ['n'] = 'n',
};

void bed_simd_revcomp_base(const uint8_t *src, uint8_t *dst, size_t len, int is_rna) {
    const uint8_t *tbl = is_rna ? RNA_COMP : DNA_COMP;
    for (size_t i = 0; i < len; i++) {
        uint8_t b = src[len - 1 - i];
        uint8_t c = tbl[b];
        dst[i] = c ? c : b;
    }
}
