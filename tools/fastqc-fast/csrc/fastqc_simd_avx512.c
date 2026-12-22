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

uint32_t fastqc_accum_seq_u8_avx512(
    const uint8_t *seq,
    size_t len,
    size_t gc_trunc_len,
    uint8_t *acc_a,
    uint8_t *acc_c,
    uint8_t *acc_g,
    uint8_t *acc_t,
    uint8_t *acc_n
) {
    const __m512i mask_up = _mm512_set1_epi8((char)0xDF);
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vC = _mm512_set1_epi8('C');
    const __m512i vG = _mm512_set1_epi8('G');
    const __m512i vT = _mm512_set1_epi8('T');
    const __m512i vN = _mm512_set1_epi8('N');

    uint32_t gc = 0;
    size_t n1 = gc_trunc_len < len ? gc_trunc_len : len;
    size_t i = 0;

    for (; i + 64 <= n1; i += 64) {
        __m512i u = _mm512_and_si512(_mm512_loadu_si512((const void *)(seq + i)), mask_up);
        __mmask64 mA = _mm512_cmpeq_epi8_mask(u, vA);
        __mmask64 mC = _mm512_cmpeq_epi8_mask(u, vC);
        __mmask64 mG = _mm512_cmpeq_epi8_mask(u, vG);
        __mmask64 mT = _mm512_cmpeq_epi8_mask(u, vT);
        __mmask64 mN = _mm512_cmpeq_epi8_mask(u, vN);

        __m512i cur;
        cur = _mm512_loadu_si512((const void *)(acc_a + i));
        _mm512_storeu_si512((void *)(acc_a + i), _mm512_mask_add_epi8(cur, mA, cur, ones));
        cur = _mm512_loadu_si512((const void *)(acc_c + i));
        _mm512_storeu_si512((void *)(acc_c + i), _mm512_mask_add_epi8(cur, mC, cur, ones));
        cur = _mm512_loadu_si512((const void *)(acc_g + i));
        _mm512_storeu_si512((void *)(acc_g + i), _mm512_mask_add_epi8(cur, mG, cur, ones));
        cur = _mm512_loadu_si512((const void *)(acc_t + i));
        _mm512_storeu_si512((void *)(acc_t + i), _mm512_mask_add_epi8(cur, mT, cur, ones));
        cur = _mm512_loadu_si512((const void *)(acc_n + i));
        _mm512_storeu_si512((void *)(acc_n + i), _mm512_mask_add_epi8(cur, mN, cur, ones));

        gc += (uint32_t)__builtin_popcountll((unsigned long long)(mC | mG));
    }
    for (; i < n1; ++i) {
        uint8_t u = (uint8_t)(seq[i] & 0xDF);
        if (u == 'A') acc_a[i]++;
        else if (u == 'C') { acc_c[i]++; gc++; }
        else if (u == 'G') { acc_g[i]++; gc++; }
        else if (u == 'T') acc_t[i]++;
        else if (u == 'N') acc_n[i]++;
    }
    for (; i + 64 <= len; i += 64) {
        __m512i u = _mm512_and_si512(_mm512_loadu_si512((const void *)(seq + i)), mask_up);
        __mmask64 mA = _mm512_cmpeq_epi8_mask(u, vA);
        __mmask64 mC = _mm512_cmpeq_epi8_mask(u, vC);
        __mmask64 mG = _mm512_cmpeq_epi8_mask(u, vG);
        __mmask64 mT = _mm512_cmpeq_epi8_mask(u, vT);
        __mmask64 mN = _mm512_cmpeq_epi8_mask(u, vN);

        __m512i cur;
        cur = _mm512_loadu_si512((const void *)(acc_a + i));
        _mm512_storeu_si512((void *)(acc_a + i), _mm512_mask_add_epi8(cur, mA, cur, ones));
        cur = _mm512_loadu_si512((const void *)(acc_c + i));
        _mm512_storeu_si512((void *)(acc_c + i), _mm512_mask_add_epi8(cur, mC, cur, ones));
        cur = _mm512_loadu_si512((const void *)(acc_g + i));
        _mm512_storeu_si512((void *)(acc_g + i), _mm512_mask_add_epi8(cur, mG, cur, ones));
        cur = _mm512_loadu_si512((const void *)(acc_t + i));
        _mm512_storeu_si512((void *)(acc_t + i), _mm512_mask_add_epi8(cur, mT, cur, ones));
        cur = _mm512_loadu_si512((const void *)(acc_n + i));
        _mm512_storeu_si512((void *)(acc_n + i), _mm512_mask_add_epi8(cur, mN, cur, ones));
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

void fastqc_flush_u8_to_u64_avx512(uint8_t *src, uint64_t *dst, size_t len) {
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        __m128i b = _mm_loadu_si128((const __m128i *)(src + i));
        __m512i q0 = _mm512_cvtepu8_epi64(b);
        __m512i q1 = _mm512_cvtepu8_epi64(_mm_srli_si128(b, 8));
        _mm512_storeu_si512((void *)(dst + i),     _mm512_add_epi64(_mm512_loadu_si512((const void *)(dst + i)),     q0));
        _mm512_storeu_si512((void *)(dst + i + 8), _mm512_add_epi64(_mm512_loadu_si512((const void *)(dst + i + 8)), q1));
        _mm_storeu_si128((__m128i *)(src + i), _mm_setzero_si128());
    }
    for (; i < len; ++i) {
        dst[i] += (uint64_t)src[i];
        src[i] = 0;
    }
}

void fastqc_scan_qual_avx512(
    const uint8_t *qual,
    size_t len,
    uint16_t *qual_hist_128,
    uint8_t *out_min,
    uint8_t *out_max,
    uint64_t *out_sum
) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i vmin = _mm512_set1_epi8((char)0xFF);
    __m512i vmax = _mm512_setzero_si512();
    __m512i vsum = _mm512_setzero_si512();

    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(qual + i));
        vmin = _mm512_min_epu8(vmin, v);
        vmax = _mm512_max_epu8(vmax, v);
        vsum = _mm512_add_epi64(vsum, _mm512_sad_epu8(v, zero));

        uint16_t *h = qual_hist_128 + (i << 7);
        for (size_t k = 0; k < 64; k += 4) {
            h[((k + 0) << 7) | (qual[i + k + 0] & 0x7F)]++;
            h[((k + 1) << 7) | (qual[i + k + 1] & 0x7F)]++;
            h[((k + 2) << 7) | (qual[i + k + 2] & 0x7F)]++;
            h[((k + 3) << 7) | (qual[i + k + 3] & 0x7F)]++;
        }
    }

    __m256i mn256 = _mm256_min_epu8(_mm512_castsi512_si256(vmin), _mm512_extracti64x4_epi64(vmin, 1));
    __m128i mn128 = _mm_min_epu8(_mm256_castsi256_si128(mn256), _mm256_extracti128_si256(mn256, 1));
    mn128 = _mm_min_epu8(mn128, _mm_srli_si128(mn128, 8));
    mn128 = _mm_min_epu8(mn128, _mm_srli_si128(mn128, 4));
    mn128 = _mm_min_epu8(mn128, _mm_srli_si128(mn128, 2));
    mn128 = _mm_min_epu8(mn128, _mm_srli_si128(mn128, 1));
    uint8_t mn = (uint8_t)_mm_cvtsi128_si32(mn128);

    __m256i mx256 = _mm256_max_epu8(_mm512_castsi512_si256(vmax), _mm512_extracti64x4_epi64(vmax, 1));
    __m128i mx128 = _mm_max_epu8(_mm256_castsi256_si128(mx256), _mm256_extracti128_si256(mx256, 1));
    mx128 = _mm_max_epu8(mx128, _mm_srli_si128(mx128, 8));
    mx128 = _mm_max_epu8(mx128, _mm_srli_si128(mx128, 4));
    mx128 = _mm_max_epu8(mx128, _mm_srli_si128(mx128, 2));
    mx128 = _mm_max_epu8(mx128, _mm_srli_si128(mx128, 1));
    uint8_t mx = (uint8_t)_mm_cvtsi128_si32(mx128);

    uint64_t sum = (uint64_t)_mm512_reduce_add_epi64(vsum);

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

void fastqc_scan_default_adapters_avx512(const uint8_t *seq, size_t len, int32_t out_pos[3]) {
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

    const __m512i mask_up = _mm512_set1_epi8((char)0xDF);
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vC = _mm512_set1_epi8('C');
    const __m512i vG = _mm512_set1_epi8('G');
    const __m512i vT = _mm512_set1_epi8('T');

    size_t limit = len - 12;
    size_t i = 0;
    for (; i + 64 <= limit + 1; i += 64) {
        __m512i u0 = _mm512_and_si512(_mm512_loadu_si512((const void *)(seq + i)), mask_up);
        __m512i u1 = _mm512_and_si512(_mm512_loadu_si512((const void *)(seq + i + 1)), mask_up);
        __m512i u2 = _mm512_and_si512(_mm512_loadu_si512((const void *)(seq + i + 2)), mask_up);
        __m512i u3 = _mm512_and_si512(_mm512_loadu_si512((const void *)(seq + i + 3)), mask_up);

        if (out_pos[0] < 0) {
            uint64_t m = (uint64_t)(
                _mm512_cmpeq_epi8_mask(u0, vA) &
                _mm512_cmpeq_epi8_mask(u1, vG) &
                _mm512_cmpeq_epi8_mask(u2, vA) &
                _mm512_cmpeq_epi8_mask(u3, vT)
            );
            while (m) {
                int bit = __builtin_ctzll(m);
                size_t p = i + (size_t)bit;
                if (match_tail8(seq + p + 4, t0)) {
                    out_pos[0] = (int32_t)p;
                    break;
                }
                m &= m - 1;
            }
        }
        if (out_pos[1] < 0) {
            uint64_t m = (uint64_t)(
                _mm512_cmpeq_epi8_mask(u0, vA) &
                _mm512_cmpeq_epi8_mask(u1, vT) &
                _mm512_cmpeq_epi8_mask(u2, vG) &
                _mm512_cmpeq_epi8_mask(u3, vG)
            );
            while (m) {
                int bit = __builtin_ctzll(m);
                size_t p = i + (size_t)bit;
                if (match_tail8(seq + p + 4, t1)) {
                    out_pos[1] = (int32_t)p;
                    break;
                }
                m &= m - 1;
            }
        }
        if (out_pos[2] < 0) {
            uint64_t m = (uint64_t)(
                _mm512_cmpeq_epi8_mask(u0, vC) &
                _mm512_cmpeq_epi8_mask(u1, vT) &
                _mm512_cmpeq_epi8_mask(u2, vG) &
                _mm512_cmpeq_epi8_mask(u3, vT)
            );
            while (m) {
                int bit = __builtin_ctzll(m);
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

int32_t fastqc_find_adapter_avx512(
    const uint8_t *seq,
    size_t len,
    const uint8_t *adapter,
    size_t adapter_len
) {
    if (adapter_len < 2 || len < adapter_len + 64) {
        return fastqc_find_adapter_scalar(seq, len, adapter, adapter_len);
    }
    const __m512i mask_up = _mm512_set1_epi8((char)0xDF);
    const __m512i a0 = _mm512_set1_epi8((char)(adapter[0] & 0xDF));
    const __m512i a1 = _mm512_set1_epi8((char)(adapter[1] & 0xDF));
    size_t limit = len - adapter_len;
    size_t i = 0;
    for (; i + 64 <= limit + 1; i += 64) {
        __m512i u0 = _mm512_and_si512(_mm512_loadu_si512((const void *)(seq + i)), mask_up);
        __m512i u1 = _mm512_and_si512(_mm512_loadu_si512((const void *)(seq + i + 1)), mask_up);
        uint64_t m = (uint64_t)(
            _mm512_cmpeq_epi8_mask(u0, a0) & _mm512_cmpeq_epi8_mask(u1, a1)
        );
        while (m) {
            int bit = __builtin_ctzll(m);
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
