#if defined(__x86_64__)
#include "bed_simd.h"
#include <immintrin.h>
#include <string.h>

static inline int is_header_line_avx512(const uint8_t *p, size_t len) {
    if (__builtin_expect(len == 0, 0)) return 1;
    uint8_t c0 = p[0];
    if (__builtin_expect(c0 != '#' && c0 != 't' && c0 != 'b', 1)) return 0;
    if (c0 == '#') return 1;
    if (len >= 6 && (memcmp(p, "track ", 6) == 0 || memcmp(p, "track\t", 6) == 0)) return 1;
    if (len >= 8 && (memcmp(p, "browser ", 8) == 0 || memcmp(p, "browser\t", 8) == 0)) return 1;
    return 0;
}

static inline int parse_u64_avx512(const uint8_t *p, const uint8_t *end, uint64_t *val) {
    if (p >= end) return 0;
    uint64_t v = 0;
    while (p < end) {
        uint8_t c = (uint8_t)(*p++ - '0');
        if (c > 9) return 0;
        v = v * 10 + (uint64_t)c;
    }
    *val = v;
    return 1;
}

size_t bed_simd_find_byte_avx512(const uint8_t *buf, size_t len, uint8_t target) {
    size_t i = 0;
    __m512i vtarget = _mm512_set1_epi8((char)target);
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vtarget);
        if (mask != 0) {
            return i + (size_t)__builtin_ctzll(mask);
        }
        i += 64;
    }
    while (i < len) {
        if (buf[i] == target) return i;
        i++;
    }
    return len;
}

int64_t bed_simd_parse_bed_chunk_avx512(
    const uint8_t *buf,
    size_t len,
    RawBedRec *out,
    size_t max_recs,
    size_t *bytes_consumed,
    int skip_headers
) {
    size_t pos = 0;
    size_t count = 0;
    const __m512i vnl = _mm512_set1_epi8('\n');
    const __m512i vtab = _mm512_set1_epi8('\t');

    while (pos < len && count < max_recs) {
        size_t line_start = pos;
        size_t line_end = pos;
        size_t tab_pos[8];
        uint32_t ntabs = 0;

        while (line_end + 64 <= len) {
            __m512i v = _mm512_loadu_si512((const void *)(buf + line_end));
            uint64_t nl_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vnl);
            uint64_t tab_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vtab);

            if (nl_mask != 0) {
                uint32_t nl_off = (uint32_t)__builtin_ctzll(nl_mask);
                uint64_t valid_tabs = tab_mask & ((nl_off == 0) ? 0ULL : ((1ULL << nl_off) - 1ULL));
                while (valid_tabs != 0) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(valid_tabs);
                    if (ntabs < 8) tab_pos[ntabs] = line_end + bit;
                    ntabs++;
                    valid_tabs &= valid_tabs - 1;
                }
                line_end += nl_off;
                goto found_eol;
            } else {
                while (tab_mask != 0) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(tab_mask);
                    if (ntabs < 8) tab_pos[ntabs] = line_end + bit;
                    ntabs++;
                    tab_mask &= tab_mask - 1;
                }
                line_end += 64;
            }
        }
        while (line_end < len && buf[line_end] != '\n') {
            if (buf[line_end] == '\t') {
                if (ntabs < 8) tab_pos[ntabs] = line_end;
                ntabs++;
            }
            line_end++;
        }

    found_eol:;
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
        if (is_header_line_avx512(lp, l_len)) {
            if (skip_headers) {
                pos = next_pos;
                continue;
            }
            *bytes_consumed = line_start;
            return (int64_t)count;
        }

        if (ntabs < 2) {
            *bytes_consumed = line_start;
            return -1;
        }

        size_t t1 = tab_pos[0];
        size_t t2 = tab_pos[1];
        if (t1 == line_start) {
            *bytes_consumed = line_start;
            return -1;
        }
        size_t col2_end = (ntabs >= 3) ? tab_pos[2] : trimmed_end;

        uint64_t s = 0, e = 0;
        if (!parse_u64_avx512(buf + t1 + 1, buf + t2, &s) ||
            !parse_u64_avx512(buf + t2 + 1, buf + col2_end, &e)) {
            *bytes_consumed = line_start;
            return -1;
        }

        uint8_t ncols = (uint8_t)((ntabs + 1 > 255) ? 255 : (ntabs + 1));
        uint8_t strand = 0;
        if (ntabs >= 5) {
            size_t s_start = tab_pos[4] + 1;
            size_t s_end = (ntabs >= 6) ? tab_pos[5] : trimmed_end;
            if (s_end - s_start == 1) {
                uint8_t sc = buf[s_start];
                if (sc == '+') strand = 1;
                else if (sc == '-') strand = 2;
                else strand = 3;
            } else if (s_end > s_start) {
                strand = 3;
            }
        }

        RawBedRec *r = &out[count++];
        r->start = s;
        r->end = e;
        r->line_off = (uint64_t)line_start;
        r->line_len = (uint32_t)l_len;
        r->chrom_off_rel = 0;
        r->chrom_len = (uint16_t)(t1 - line_start);
        r->strand = strand;
        r->ncols = ncols;
        pos = next_pos;
    }

    *bytes_consumed = pos;
    return (int64_t)count;
}

uint64_t bed_simd_count_gt_u64_avx512(const uint64_t *ends, size_t n, uint64_t q_start) {
    size_t i = 0;
    uint64_t count = 0;
    const __m512i vq = _mm512_set1_epi64((long long)q_start);
    for (; i + 8 <= n; i += 8) {
        __m512i a = _mm512_loadu_si512((const void *)(ends + i));
        __mmask8 m = _mm512_cmpgt_epu64_mask(a, vq);
        count += (uint64_t)__builtin_popcount((unsigned)m);
    }
    for (; i < n; i++) {
        count += (ends[i] > q_start);
    }
    return count;
}

void bed_simd_prefix_max_u64_avx512(const uint64_t *in, uint64_t *out, size_t n) {
    bed_simd_prefix_max_u64_base(in, out, n);
}

void bed_simd_revcomp_avx512(const uint8_t *src, uint8_t *dst, size_t len, int is_rna) {
    bed_simd_revcomp_avx2(src, dst, len, is_rna);
}
#endif
