#include "kfast_simd.h"
#include <immintrin.h>

size_t kfast_encode_2bit_avx2(const uint8_t *seq, uint8_t *out, size_t len) {
    const __m256i mask_upper = _mm256_set1_epi8((char)0xDF);
    const __m256i v_a = _mm256_set1_epi8('A');
    const __m256i v_c = _mm256_set1_epi8('C');
    const __m256i v_g = _mm256_set1_epi8('G');
    const __m256i v_t = _mm256_set1_epi8('T');
    const __m256i v_u = _mm256_set1_epi8('U');
    const __m256i v_1 = _mm256_set1_epi8(1);
    const __m256i v_2 = _mm256_set1_epi8(2);
    const __m256i v_3 = _mm256_set1_epi8(3);
    const __m256i v_ff = _mm256_set1_epi8((char)0xFF);

    size_t invalid = 0;
    size_t i = 0;
    for (; i + 32u <= len; i += 32u) {
        __m256i raw = _mm256_loadu_si256((const __m256i *)(seq + i));
        __m256i up = _mm256_and_si256(raw, mask_upper);

        __m256i is_a = _mm256_cmpeq_epi8(up, v_a);
        __m256i is_c = _mm256_cmpeq_epi8(up, v_c);
        __m256i is_g = _mm256_cmpeq_epi8(up, v_g);
        __m256i is_t = _mm256_or_si256(_mm256_cmpeq_epi8(up, v_t),
                                       _mm256_cmpeq_epi8(up, v_u));

        __m256i valid = _mm256_or_si256(_mm256_or_si256(is_a, is_c),
                                        _mm256_or_si256(is_g, is_t));
        __m256i enc = _mm256_or_si256(
            _mm256_or_si256(_mm256_and_si256(is_c, v_1),
                            _mm256_and_si256(is_g, v_2)),
            _mm256_or_si256(_mm256_and_si256(is_t, v_3),
                            _mm256_andnot_si256(valid, v_ff)));
        _mm256_storeu_si256((__m256i *)(out + i), enc);

        uint32_t vmask = (uint32_t)_mm256_movemask_epi8(valid);
        invalid += (size_t)__builtin_popcount(~vmask);
    }
    if (i < len) {
        invalid += kfast_encode_2bit_scalar(seq + i, out + i, len - i);
    }
    return invalid;
}

/* 4-wide 64-bit multiplication in AVX2 (low 64 bits of a * b). */
static inline __m256i mul64_avx2(__m256i a, __m256i b) {
    __m256i a_hi = _mm256_srli_epi64(a, 32);
    __m256i b_hi = _mm256_srli_epi64(b, 32);
    __m256i lo_lo = _mm256_mul_epu32(a, b);
    __m256i hi_lo = _mm256_mul_epu32(a_hi, b);
    __m256i lo_hi = _mm256_mul_epu32(a, b_hi);
    __m256i cross = _mm256_slli_epi64(_mm256_add_epi64(hi_lo, lo_hi), 32);
    return _mm256_add_epi64(lo_lo, cross);
}

static inline __m256i hash64_x4_avx2(__m256i x) {
    const __m256i c1 = _mm256_set1_epi64x((long long)0xbf58476d1ce4e5b9ULL);
    const __m256i c2 = _mm256_set1_epi64x((long long)0x94d049bb133111ebULL);
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 30));
    x = mul64_avx2(x, c1);
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 27));
    x = mul64_avx2(x, c2);
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 31));
    return x;
}

void kfast_probe_batch_avx2(const KfastSlot *table, uint64_t cap,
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
        for (; j + 4u <= m; j += 4u) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(kmers + i + j));
            __m256i h = hash64_x4_avx2(v);
            _mm256_storeu_si256((__m256i *)(hashes + j), h);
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

size_t kfast_intersect_u32_avx2(const uint32_t *a, size_t na,
                                const uint32_t *b, size_t nb,
                                uint32_t *out) {
    if (na == 0 || nb == 0) return 0;
    if (na > nb) {
        const uint32_t *tp = a; a = b; b = tp;
        size_t tn = na; na = nb; nb = tn;
    }
    if (nb < 8u || nb >= na * 8u) {
        return kfast_intersect_u32_scalar(a, na, b, nb, out);
    }
    size_t cnt = 0;
    size_t i = 0, j = 0;
    while (i < na && j + 8u <= nb) {
        uint32_t b_last = b[j + 7u];
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
        while (i < na && a[i] <= b_last) {
            uint32_t va = a[i];
            __m256i vva = _mm256_set1_epi32((int)va);
            __m256i eq = _mm256_cmpeq_epi32(vva, vb);
            if (_mm256_movemask_epi8(eq) != 0) {
                out[cnt++] = va;
            }
            i++;
        }
        j += 8u;
    }
    if (i < na && j < nb) {
        cnt += kfast_intersect_u32_scalar(a + i, na - i, b + j, nb - j, out + cnt);
    }
    return cnt;
}
