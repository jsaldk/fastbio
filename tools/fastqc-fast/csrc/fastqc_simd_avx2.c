#include "fastqc_simd.h"
#include <immintrin.h>
#include <string.h>

static inline uint8_t up_ascii(uint8_t c) {
    return (c >= 'a' && c <= 'z') ? (uint8_t)(c - 32) : c;
}

static inline uint64_t load_u64_unaligned(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int match_tail8(const uint8_t *p, uint64_t pat) {
    return (load_u64_unaligned(p) & 0xDFDFDFDFDFDFDFDFULL) == pat;
}

uint32_t fastqc_accum_seq_u8_avx2(
    const uint8_t *seq,
    size_t len,
    size_t gc_trunc_len,
    uint8_t *acc_a,
    uint8_t *acc_c,
    uint8_t *acc_g,
    uint8_t *acc_t,
    uint8_t *acc_n
) {
    const __m256i mask_up = _mm256_set1_epi8((char)0xDF);
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i vN = _mm256_set1_epi8('N');

    uint32_t gc = 0;
    size_t n1 = gc_trunc_len < len ? gc_trunc_len : len;
    size_t i = 0;

    for (; i + 32 <= n1; i += 32) {
        __m256i u = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(seq + i)), mask_up);
        __m256i eA = _mm256_cmpeq_epi8(u, vA);
        __m256i eC = _mm256_cmpeq_epi8(u, vC);
        __m256i eG = _mm256_cmpeq_epi8(u, vG);
        __m256i eT = _mm256_cmpeq_epi8(u, vT);
        __m256i eN = _mm256_cmpeq_epi8(u, vN);

        _mm256_storeu_si256((__m256i *)(acc_a + i), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(acc_a + i)), eA));
        _mm256_storeu_si256((__m256i *)(acc_c + i), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(acc_c + i)), eC));
        _mm256_storeu_si256((__m256i *)(acc_g + i), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(acc_g + i)), eG));
        _mm256_storeu_si256((__m256i *)(acc_t + i), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(acc_t + i)), eT));
        _mm256_storeu_si256((__m256i *)(acc_n + i), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(acc_n + i)), eN));

        uint32_t gc_mask = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(eC, eG));
        gc += (uint32_t)__builtin_popcount(gc_mask);
    }
    for (; i < n1; ++i) {
        uint8_t u = (uint8_t)(seq[i] & 0xDF);
        if (u == 'A') acc_a[i]++;
        else if (u == 'C') { acc_c[i]++; gc++; }
        else if (u == 'G') { acc_g[i]++; gc++; }
        else if (u == 'T') acc_t[i]++;
        else if (u == 'N') acc_n[i]++;
    }
    for (; i + 32 <= len; i += 32) {
        __m256i u = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(seq + i)), mask_up);
        __m256i eA = _mm256_cmpeq_epi8(u, vA);
        __m256i eC = _mm256_cmpeq_epi8(u, vC);
        __m256i eG = _mm256_cmpeq_epi8(u, vG);
        __m256i eT = _mm256_cmpeq_epi8(u, vT);
        __m256i eN = _mm256_cmpeq_epi8(u, vN);

        _mm256_storeu_si256((__m256i *)(acc_a + i), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(acc_a + i)), eA));
        _mm256_storeu_si256((__m256i *)(acc_c + i), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(acc_c + i)), eC));
        _mm256_storeu_si256((__m256i *)(acc_g + i), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(acc_g + i)), eG));
        _mm256_storeu_si256((__m256i *)(acc_t + i), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(acc_t + i)), eT));
        _mm256_storeu_si256((__m256i *)(acc_n + i), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(acc_n + i)), eN));
    }
    for (; i < len; ++i) {
        uint8_t u = (uint8_t)(seq[i] & 0xDF);
        if (u == 'A') acc_a[i]++;
        else if (u == 'C') acc_c[i]++;
        else if (u == 'G') acc_g[i]++;
        else if (u == 'T') acc_t[i]++;
        else if (u == 'N') acc_n[i]++;
    }
    return gc;
}

void fastqc_flush_u8_to_u64_avx2(uint8_t *src, uint64_t *dst, size_t len) {
    size_t i = 0;
    const __m256i zero = _mm256_setzero_si256();
    for (; i + 16 <= len; i += 16) {
        __m128i b = _mm_loadu_si128((const __m128i *)(src + i));
        __m256i q0 = _mm256_cvtepu8_epi64(b);
        __m256i q1 = _mm256_cvtepu8_epi64(_mm_srli_si128(b, 4));
        __m256i q2 = _mm256_cvtepu8_epi64(_mm_srli_si128(b, 8));
        __m256i q3 = _mm256_cvtepu8_epi64(_mm_srli_si128(b, 12));
        _mm256_storeu_si256((__m256i *)(dst + i),      _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)(dst + i)),      q0));
        _mm256_storeu_si256((__m256i *)(dst + i + 4),  _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)(dst + i + 4)),  q1));
        _mm256_storeu_si256((__m256i *)(dst + i + 8),  _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)(dst + i + 8)),  q2));
        _mm256_storeu_si256((__m256i *)(dst + i + 12), _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)(dst + i + 12)), q3));
        _mm_storeu_si128((__m128i *)(src + i), _mm256_castsi256_si128(zero));
    }
    for (; i < len; ++i) {
        dst[i] += (uint64_t)src[i];
        src[i] = 0;
    }
}

void fastqc_scan_qual_avx2(
    const uint8_t *qual,
    size_t len,
    uint16_t *qual_hist_128,
    uint8_t *out_min,
    uint8_t *out_max,
    uint64_t *out_sum
) {
    const __m256i zero = _mm256_setzero_si256();
    __m256i vmin = _mm256_set1_epi8((char)0xFF);
    __m256i vmax = _mm256_setzero_si256();
    __m256i vsum = _mm256_setzero_si256();

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(qual + i));
        vmin = _mm256_min_epu8(vmin, v);
        vmax = _mm256_max_epu8(vmax, v);
        vsum = _mm256_add_epi64(vsum, _mm256_sad_epu8(v, zero));

        /* Unrolled histogram update while qual[i..i+32] is in L1 */
        uint16_t *h = qual_hist_128 + (i << 7);
        for (size_t k = 0; k < 32; k += 4) {
            h[((k + 0) << 7) | (qual[i + k + 0] & 0x7F)]++;
            h[((k + 1) << 7) | (qual[i + k + 1] & 0x7F)]++;
            h[((k + 2) << 7) | (qual[i + k + 2] & 0x7F)]++;
            h[((k + 3) << 7) | (qual[i + k + 3] & 0x7F)]++;
        }
    }

    /* Reduce vmin, vmax, vsum */
    __m128i mn128 = _mm_min_epu8(_mm256_castsi256_si128(vmin), _mm256_extracti128_si256(vmin, 1));
    mn128 = _mm_min_epu8(mn128, _mm_srli_si128(mn128, 8));
    mn128 = _mm_min_epu8(mn128, _mm_srli_si128(mn128, 4));
    mn128 = _mm_min_epu8(mn128, _mm_srli_si128(mn128, 2));
    mn128 = _mm_min_epu8(mn128, _mm_srli_si128(mn128, 1));
    uint8_t mn = (uint8_t)_mm_cvtsi128_si32(mn128);

    __m128i mx128 = _mm_max_epu8(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1));
    mx128 = _mm_max_epu8(mx128, _mm_srli_si128(mx128, 8));
    mx128 = _mm_max_epu8(mx128, _mm_srli_si128(mx128, 4));
    mx128 = _mm_max_epu8(mx128, _mm_srli_si128(mx128, 2));
    mx128 = _mm_max_epu8(mx128, _mm_srli_si128(mx128, 1));
    uint8_t mx = (uint8_t)_mm_cvtsi128_si32(mx128);

    __m128i s128 = _mm_add_epi64(_mm256_castsi256_si128(vsum), _mm256_extracti128_si256(vsum, 1));
    uint64_t sum = (uint64_t)_mm_cvtsi128_si64(s128) + (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(s128, 8));

    for (; i < len; ++i) {
        uint8_t q = qual[i];
        if (q < mn) mn = q;
        if (q > mx) mx = q;
        sum += q;
        qual_hist_128[(i << 7) | (q & 0x7F)]++;
    }
    *out_min = mn;
    *out_max = mx;
    *out_sum = sum;
}

void fastqc_scan_default_adapters_avx2(const uint8_t *seq, size_t len, int32_t out_pos[3]) {
    out_pos[0] = -1;
    out_pos[1] = -1;
    out_pos[2] = -1;
    if (len < 12) return;

    static const uint8_t t0_b[8] = {'C','G','G','A','A','G','A','G'};
    static const uint8_t t1_b[8] = {'A','A','T','T','C','T','C','G'};
    static const uint8_t t2_b[8] = {'C','T','C','T','T','A','T','A'};
    uint64_t t0, t1, t2;
    memcpy(&t0, t0_b, 8);
    memcpy(&t1, t1_b, 8);
    memcpy(&t2, t2_b, 8);

    const __m256i mask_up = _mm256_set1_epi8((char)0xDF);
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');

    size_t limit = len - 12;
    size_t i = 0;
    /* Safe to load 32 bytes at seq+i+3 when i + 35 <= len, i.e., i + 32 <= len - 3.
       Since limit = len - 12, i + 32 <= limit + 1 implies i + 35 <= len - 8 <= len! */
    for (; i + 32 <= limit + 1; i += 32) {
        __m256i u0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(seq + i)), mask_up);
        __m256i u1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(seq + i + 1)), mask_up);
        __m256i u2 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(seq + i + 2)), mask_up);
        __m256i u3 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(seq + i + 3)), mask_up);

        if (out_pos[0] < 0) {
            __m256i eq = _mm256_and_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(u0, vA), _mm256_cmpeq_epi8(u1, vG)),
                _mm256_and_si256(_mm256_cmpeq_epi8(u2, vA), _mm256_cmpeq_epi8(u3, vT))
            );
            uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
            while (m) {
                int bit = __builtin_ctz(m);
                size_t p = i + (size_t)bit;
                if (match_tail8(seq + p + 4, t0)) {
                    out_pos[0] = (int32_t)p;
                    break;
                }
                m &= m - 1;
            }
        }
        if (out_pos[1] < 0) {
            __m256i eq = _mm256_and_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(u0, vA), _mm256_cmpeq_epi8(u1, vT)),
                _mm256_and_si256(_mm256_cmpeq_epi8(u2, vG), _mm256_cmpeq_epi8(u3, vG))
            );
            uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
            while (m) {
                int bit = __builtin_ctz(m);
                size_t p = i + (size_t)bit;
                if (match_tail8(seq + p + 4, t1)) {
                    out_pos[1] = (int32_t)p;
                    break;
                }
                m &= m - 1;
            }
        }
        if (out_pos[2] < 0) {
            __m256i eq = _mm256_and_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(u0, vC), _mm256_cmpeq_epi8(u1, vT)),
                _mm256_and_si256(_mm256_cmpeq_epi8(u2, vG), _mm256_cmpeq_epi8(u3, vT))
            );
            uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
            while (m) {
                int bit = __builtin_ctz(m);
                size_t p = i + (size_t)bit;
                if (match_tail8(seq + p + 4, t2)) {
                    out_pos[2] = (int32_t)p;
                    break;
                }
                m &= m - 1;
            }
        }
        if (out_pos[0] >= 0 && out_pos[1] >= 0 && out_pos[2] >= 0) return;
    }

    for (; i <= limit; ++i) {
        uint8_t c0 = (uint8_t)(seq[i] & 0xDF);
        if (c0 == 'A') {
            uint8_t c1 = (uint8_t)(seq[i + 1] & 0xDF);
            if (out_pos[0] < 0 && c1 == 'G' &&
                (uint8_t)(seq[i + 2] & 0xDF) == 'A' &&
                (uint8_t)(seq[i + 3] & 0xDF) == 'T' &&
                match_tail8(seq + i + 4, t0)) {
                out_pos[0] = (int32_t)i;
            } else if (out_pos[1] < 0 && c1 == 'T' &&
                (uint8_t)(seq[i + 2] & 0xDF) == 'G' &&
                (uint8_t)(seq[i + 3] & 0xDF) == 'G' &&
                match_tail8(seq + i + 4, t1)) {
                out_pos[1] = (int32_t)i;
            }
        } else if (c0 == 'C' && out_pos[2] < 0) {
            if ((uint8_t)(seq[i + 1] & 0xDF) == 'T' &&
                (uint8_t)(seq[i + 2] & 0xDF) == 'G' &&
                (uint8_t)(seq[i + 3] & 0xDF) == 'T' &&
                match_tail8(seq + i + 4, t2)) {
                out_pos[2] = (int32_t)i;
            }
        }
        if (out_pos[0] >= 0 && out_pos[1] >= 0 && out_pos[2] >= 0) break;
    }
}

int32_t fastqc_find_adapter_avx2(
    const uint8_t *seq,
    size_t len,
    const uint8_t *adapter,
    size_t adapter_len
) {
    if (adapter_len < 2 || len < adapter_len + 32) {
        return fastqc_find_adapter_scalar(seq, len, adapter, adapter_len);
    }
    const __m256i mask_up = _mm256_set1_epi8((char)0xDF);
    const __m256i a0 = _mm256_set1_epi8((char)(adapter[0] & 0xDF));
    const __m256i a1 = _mm256_set1_epi8((char)(adapter[1] & 0xDF));
    size_t limit = len - adapter_len;
    size_t i = 0;
    for (; i + 32 <= limit + 1; i += 32) {
        __m256i u0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(seq + i)), mask_up);
        __m256i u1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(seq + i + 1)), mask_up);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(
            _mm256_and_si256(_mm256_cmpeq_epi8(u0, a0), _mm256_cmpeq_epi8(u1, a1))
        );
        while (m) {
            int bit = __builtin_ctz(m);
            size_t p = i + (size_t)bit;
            size_t j = 0;
            while (j < adapter_len && up_ascii(seq[p + j]) == adapter[j]) j++;
            if (j == adapter_len) return (int32_t)p;
            m &= m - 1;
        }
    }
    int32_t tail = fastqc_find_adapter_scalar(seq + i, len - i, adapter, adapter_len);
    return tail >= 0 ? (int32_t)i + tail : -1;
}
