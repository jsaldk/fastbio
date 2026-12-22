#include "kfast_simd.h"
#include <immintrin.h>

size_t kfast_encode_2bit_avx512(const uint8_t *seq, uint8_t *out, size_t len) {
    const __m512i mask_upper = _mm512_set1_epi8((char)0xDF);
    const __m512i v_a = _mm512_set1_epi8('A');
    const __m512i v_c = _mm512_set1_epi8('C');
    const __m512i v_g = _mm512_set1_epi8('G');
    const __m512i v_t = _mm512_set1_epi8('T');
    const __m512i v_u = _mm512_set1_epi8('U');
    const __m512i v_0 = _mm512_setzero_si512();
    const __m512i v_1 = _mm512_set1_epi8(1);
    const __m512i v_2 = _mm512_set1_epi8(2);
    const __m512i v_3 = _mm512_set1_epi8(3);
    const __m512i v_ff = _mm512_set1_epi8((char)0xFF);

    size_t invalid = 0;
    size_t i = 0;
    for (; i + 64u <= len; i += 64u) {
        __m512i raw = _mm512_loadu_si512((const void *)(seq + i));
        __m512i up = _mm512_and_si512(raw, mask_upper);

        __mmask64 m_a = _mm512_cmpeq_epi8_mask(up, v_a);
        __mmask64 m_c = _mm512_cmpeq_epi8_mask(up, v_c);
        __mmask64 m_g = _mm512_cmpeq_epi8_mask(up, v_g);
        __mmask64 m_t = _mm512_cmpeq_epi8_mask(up, v_t) |
                        _mm512_cmpeq_epi8_mask(up, v_u);
        __mmask64 valid = m_a | m_c | m_g | m_t;

        __m512i enc = v_ff;
        enc = _mm512_mask_mov_epi8(enc, m_a, v_0);
        enc = _mm512_mask_mov_epi8(enc, m_c, v_1);
        enc = _mm512_mask_mov_epi8(enc, m_g, v_2);
        enc = _mm512_mask_mov_epi8(enc, m_t, v_3);
        _mm512_storeu_si512((void *)(out + i), enc);

        invalid += (size_t)__builtin_popcountll(~(uint64_t)valid);
    }
    if (i < len) {
        invalid += kfast_encode_2bit_scalar(seq + i, out + i, len - i);
    }
    return invalid;
}

static inline __m512i mul64_avx512(__m512i a, __m512i b) {
    __m512i a_hi = _mm512_srli_epi64(a, 32);
    __m512i b_hi = _mm512_srli_epi64(b, 32);
    __m512i lo_lo = _mm512_mul_epu32(a, b);
    __m512i hi_lo = _mm512_mul_epu32(a_hi, b);
    __m512i lo_hi = _mm512_mul_epu32(a, b_hi);
    __m512i cross = _mm512_slli_epi64(_mm512_add_epi64(hi_lo, lo_hi), 32);
    return _mm512_add_epi64(lo_lo, cross);
}

static inline __m512i hash64_x8_avx512(__m512i x) {
    const __m512i c1 = _mm512_set1_epi64((long long)0xbf58476d1ce4e5b9ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x94d049bb133111ebULL);
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 30));
    x = mul64_avx512(x, c1);
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 27));
    x = mul64_avx512(x, c2);
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 31));
    return x;
}

void kfast_probe_batch_avx512(const KfastSlot *table, uint64_t cap,
                              const uint64_t *kmers, size_t n,
                              uint32_t *out_contig, uint32_t *out_pos_sense) {
    if (n == 0 || cap == 0) {
        for (size_t i = 0; i < n; ++i) {
            out_contig[i] = KFAST_MISS_CONTIG;
            out_pos_sense[i] = 0;
        }
        return;
    }
    enum { CHUNK = 64 };
    uint64_t hashes[CHUNK];
    uint64_t slots[CHUNK];

    size_t i = 0;
    while (i < n) {
        size_t m = n - i;
        if (m > CHUNK) m = CHUNK;

        size_t j = 0;
        for (; j + 8u <= m; j += 8u) {
            __m512i v = _mm512_loadu_si512((const void *)(kmers + i + j));
            __m512i h = hash64_x8_avx512(v);
            _mm512_storeu_si512((void *)(hashes + j), h);
        }
        for (; j < m; ++j) {
            hashes[j] = kfast_hash64(kmers[i + j]);
        }

        for (j = 0; j < m; ++j) {
            if (kmers[i + j] != KFAST_EMPTY_KEY) {
                uint64_t s = kfast_fast_range(hashes[j], cap);
                slots[j] = s;
                __builtin_prefetch(&table[s], 0, 1);
            } else {
                slots[j] = 0;
            }
        }

        for (j = 0; j < m; ++j) {
            uint64_t key = kmers[i + j];
            if (key == KFAST_EMPTY_KEY) {
                out_contig[i + j] = KFAST_MISS_CONTIG;
                out_pos_sense[i + j] = 0;
                continue;
            }
            uint64_t s = slots[j];
            for (;;) {
                uint64_t k = table[s].key;
                if (k == key) {
                    out_contig[i + j] = table[s].contig_id;
                    out_pos_sense[i + j] = table[s].pos_and_sense;
                    break;
                }
                if (k == KFAST_EMPTY_KEY) {
                    out_contig[i + j] = KFAST_MISS_CONTIG;
                    out_pos_sense[i + j] = 0;
                    break;
                }
                s++;
                if (s == cap) s = 0;
            }
        }
        i += m;
    }
}

size_t kfast_intersect_u32_avx512(const uint32_t *a, size_t na,
                                  const uint32_t *b, size_t nb,
                                  uint32_t *out) {
    if (na == 0 || nb == 0) return 0;
    if (na > nb) {
        const uint32_t *tp = a; a = b; b = tp;
        size_t tn = na; na = nb; nb = tn;
    }
    if (nb < 16u || nb >= na * 8u) {
        return kfast_intersect_u32_scalar(a, na, b, nb, out);
    }
    size_t cnt = 0;
    size_t i = 0, j = 0;
    while (i < na && j + 16u <= nb) {
        uint32_t b_last = b[j + 15u];
        __m512i vb = _mm512_loadu_si512((const void *)(b + j));
        while (i < na && a[i] <= b_last) {
            uint32_t va = a[i];
            __m512i vva = _mm512_set1_epi32((int)va);
            if (_mm512_cmpeq_epi32_mask(vva, vb) != 0) {
                out[cnt++] = va;
            }
            i++;
        }
        j += 16u;
    }
    if (i < na && j < nb) {
        cnt += kfast_intersect_u32_scalar(a + i, na - i, b + j, nb - j, out + cnt);
    }
    return cnt;
}
