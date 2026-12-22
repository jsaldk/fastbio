#if defined(__x86_64__)
#include "bed_simd.h"
#include <immintrin.h>
#include <string.h>

static inline int is_header_line_avx2(const uint8_t *p, size_t len) {
    if (__builtin_expect(len == 0, 0)) return 1;
    uint8_t c0 = p[0];
    if (__builtin_expect(c0 != '#' && c0 != 't' && c0 != 'b', 1)) return 0;
    if (c0 == '#') return 1;
    if (len >= 6 && (memcmp(p, "track ", 6) == 0 || memcmp(p, "track\t", 6) == 0)) return 1;
    if (len >= 8 && (memcmp(p, "browser ", 8) == 0 || memcmp(p, "browser\t", 8) == 0)) return 1;
    return 0;
}

static inline int parse_u64_avx2(const uint8_t *p, const uint8_t *end, uint64_t *val) {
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

size_t bed_simd_find_byte_avx2(const uint8_t *buf, size_t len, uint8_t target) {
    size_t i = 0;
    __m256i vtarget = _mm256_set1_epi8((char)target);
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vtarget));
        if (mask != 0) {
            return i + (size_t)__builtin_ctz(mask);
        }
        i += 32;
    }
    while (i < len) {
        if (buf[i] == target) return i;
        i++;
    }
    return len;
}

int64_t bed_simd_parse_bed_chunk_avx2(
    const uint8_t *buf,
    size_t len,
    RawBedRec *out,
    size_t max_recs,
    size_t *bytes_consumed,
    int skip_headers
) {
    size_t pos = 0;
    size_t count = 0;
    const __m256i vnl = _mm256_set1_epi8('\n');
    const __m256i vtab = _mm256_set1_epi8('\t');

    while (pos < len && count < max_recs) {
        size_t line_start = pos;
        size_t line_end = pos;

        /* Fast SIMD scan for newline AND track tabs in the first 32 bytes */
        size_t tab_pos[8];
        uint32_t ntabs = 0;

        while (line_end + 32 <= len) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(buf + line_end));
            uint32_t nl_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vnl));
            uint32_t tab_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vtab));

            if (nl_mask != 0) {
                uint32_t nl_off = (uint32_t)__builtin_ctz(nl_mask);
                uint32_t valid_tabs = tab_mask & ((nl_off == 0) ? 0U : ((1U << nl_off) - 1U));
                while (valid_tabs != 0) {
                    uint32_t bit = (uint32_t)__builtin_ctz(valid_tabs);
                    if (ntabs < 8) tab_pos[ntabs] = line_end + bit;
                    ntabs++;
                    valid_tabs &= valid_tabs - 1;
                }
                line_end += nl_off;
                goto found_eol;
            } else {
                while (tab_mask != 0) {
                    uint32_t bit = (uint32_t)__builtin_ctz(tab_mask);
                    if (ntabs < 8) tab_pos[ntabs] = line_end + bit;
                    ntabs++;
                    tab_mask &= tab_mask - 1;
                }
                line_end += 32;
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
        if (is_header_line_avx2(lp, l_len)) {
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
        if (!parse_u64_avx2(buf + t1 + 1, buf + t2, &s) ||
            !parse_u64_avx2(buf + t2 + 1, buf + col2_end, &e)) {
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

uint64_t bed_simd_count_gt_u64_avx2(const uint64_t *ends, size_t n, uint64_t q_start) {
    size_t i = 0;
    uint64_t count = 0;
    const __m256i bias = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    const __m256i vq = _mm256_xor_si256(_mm256_set1_epi64x((long long)q_start), bias);

    __m256i acc = _mm256_setzero_si256();
    size_t limit = n & ~(size_t)15;
    for (; i < limit; i += 16) {
        __m256i a0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(ends + i)), bias);
        __m256i a1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(ends + i + 4)), bias);
        __m256i a2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(ends + i + 8)), bias);
        __m256i a3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(ends + i + 12)), bias);
        __m256i c0 = _mm256_cmpgt_epi64(a0, vq);
        __m256i c1 = _mm256_cmpgt_epi64(a1, vq);
        __m256i c2 = _mm256_cmpgt_epi64(a2, vq);
        __m256i c3 = _mm256_cmpgt_epi64(a3, vq);
        acc = _mm256_sub_epi64(acc, c0);
        acc = _mm256_sub_epi64(acc, c1);
        acc = _mm256_sub_epi64(acc, c2);
        acc = _mm256_sub_epi64(acc, c3);
    }
    for (; i + 4 <= n; i += 4) {
        __m256i a = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(ends + i)), bias);
        acc = _mm256_sub_epi64(acc, _mm256_cmpgt_epi64(a, vq));
    }
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, acc);
    count = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < n; i++) {
        count += (ends[i] > q_start);
    }
    return count;
}

void bed_simd_prefix_max_u64_avx2(const uint64_t *in, uint64_t *out, size_t n) {
    /* Prefix max has a tight loop-carried dependency; 4-wide unrolled cmov runs at ~1 cycle/elem */
    uint64_t m = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint64_t v0 = in[i];
        uint64_t v1 = in[i + 1];
        uint64_t v2 = in[i + 2];
        uint64_t v3 = in[i + 3];
        m = v0 > m ? v0 : m; out[i] = m;
        m = v1 > m ? v1 : m; out[i + 1] = m;
        m = v2 > m ? v2 : m; out[i + 2] = m;
        m = v3 > m ? v3 : m; out[i + 3] = m;
    }
    for (; i < n; i++) {
        uint64_t v = in[i];
        if (v > m) m = v;
        out[i] = m;
    }
}

void bed_simd_revcomp_avx2(const uint8_t *src, uint8_t *dst, size_t len, int is_rna) {
    if (is_rna || len < 32) {
        bed_simd_revcomp_base(src, dst, len, is_rna);
        return;
    }
    /* Fast AVX2 path for standard ACGTNacgtn (falls back on any IUPAC ambiguity char) */
    const __m256i rev_shuf = _mm256_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
    );
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vN = _mm256_set1_epi8('N');
    const __m256i vcase = _mm256_set1_epi8(0x20);
    const __m256i vupper = _mm256_set1_epi8((char)0xDF);

    size_t i = 0;
    while (i + 32 <= len) {
        const uint8_t *sp = src + len - i - 32;
        __m256i v = _mm256_loadu_si256((const __m256i *)sp);
        __m256i r = _mm256_shuffle_epi8(v, rev_shuf);
        r = _mm256_permute2x128_si256(r, r, 0x01);

        __m256i is_low = _mm256_and_si256(r, vcase);
        __m256i up = _mm256_and_si256(r, vupper);

        __m256i mA = _mm256_cmpeq_epi8(up, vA);
        __m256i mT = _mm256_cmpeq_epi8(up, vT);
        __m256i mC = _mm256_cmpeq_epi8(up, vC);
        __m256i mG = _mm256_cmpeq_epi8(up, vG);
        __m256i mN = _mm256_cmpeq_epi8(up, vN);

        __m256i ok = _mm256_or_si256(_mm256_or_si256(mA, mT), _mm256_or_si256(_mm256_or_si256(mC, mG), mN));
        if ((uint32_t)_mm256_movemask_epi8(ok) != 0xFFFFFFFFU) {
            bed_simd_revcomp_base(sp, dst + i, 32, 0);
        } else {
            __m256i out_up = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(mA, vT), _mm256_and_si256(mT, vA)),
                _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(mC, vG), _mm256_and_si256(mG, vC)),
                                _mm256_and_si256(mN, vN))
            );
            __m256i res = _mm256_or_si256(out_up, is_low);
            _mm256_storeu_si256((__m256i *)(dst + i), res);
        }
        i += 32;
    }
    if (i < len) {
        bed_simd_revcomp_base(src, dst + i, len - i, 0);
    }
}
#endif
