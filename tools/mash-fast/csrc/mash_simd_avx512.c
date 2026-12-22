#include "mash_simd.h"
#include <immintrin.h>
#include <string.h>

static inline uint64_t load_u64_le(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline __m512i fmix64_avx512(__m512i k) {
    const __m512i m1 = _mm512_set1_epi64((long long)0xff51afd7ed558ccdULL);
    const __m512i m2 = _mm512_set1_epi64((long long)0xc4ceb9fe1a85ec53ULL);
    k = _mm512_xor_si512(k, _mm512_srli_epi64(k, 33));
    k = _mm512_mullo_epi64(k, m1);
    k = _mm512_xor_si512(k, _mm512_srli_epi64(k, 33));
    k = _mm512_mullo_epi64(k, m2);
    k = _mm512_xor_si512(k, _mm512_srli_epi64(k, 33));
    return k;
}

/* 8-way native AVX-512DQ+F MurmurHash3_x64_128 for k=17..24 (native vpmullq + vprolq!) */
static inline __m512i mm3_8way_17_24_avx512(
    __m512i w0, __m512i w1, __m512i w2_masked, uint32_t k, uint32_t seed
) {
    const __m512i c1 = _mm512_set1_epi64((long long)0x87c37b91114253d5ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x4cf5ad432745937fULL);
    const __m512i n1 = _mm512_set1_epi64((long long)0x52dce729ULL);
    const __m512i n2 = _mm512_set1_epi64((long long)0x38495ab5ULL);
    const __m512i vlen = _mm512_set1_epi64((long long)k);

    __m512i h1 = _mm512_set1_epi64((long long)(uint64_t)seed);
    __m512i h2 = h1;

    __m512i k1 = _mm512_mullo_epi64(w0, c1);
    k1 = _mm512_rol_epi64(k1, 31);
    k1 = _mm512_mullo_epi64(k1, c2);
    h1 = _mm512_xor_si512(h1, k1);
    h1 = _mm512_rol_epi64(h1, 27);
    h1 = _mm512_add_epi64(h1, h2);
    h1 = _mm512_add_epi64(_mm512_add_epi64(_mm512_slli_epi64(h1, 2), h1), n1);

    __m512i k2 = _mm512_mullo_epi64(w1, c2);
    k2 = _mm512_rol_epi64(k2, 33);
    k2 = _mm512_mullo_epi64(k2, c1);
    h2 = _mm512_xor_si512(h2, k2);
    h2 = _mm512_rol_epi64(h2, 31);
    h2 = _mm512_add_epi64(h2, h1);
    h2 = _mm512_add_epi64(_mm512_add_epi64(_mm512_slli_epi64(h2, 2), h2), n2);

    __m512i tk1 = _mm512_mullo_epi64(w2_masked, c1);
    tk1 = _mm512_rol_epi64(tk1, 31);
    tk1 = _mm512_mullo_epi64(tk1, c2);
    h1 = _mm512_xor_si512(h1, tk1);

    h1 = _mm512_xor_si512(h1, vlen);
    h2 = _mm512_xor_si512(h2, vlen);
    h1 = _mm512_add_epi64(h1, h2);
    h2 = _mm512_add_epi64(h2, h1);
    h1 = fmix64_avx512(h1);
    h2 = fmix64_avx512(h2);
    return _mm512_add_epi64(h1, h2);
}

static inline __m512i mm3_8way_9_15_avx512(
    __m512i w0, __m512i w1_masked, uint32_t k, uint32_t seed
) {
    const __m512i c1 = _mm512_set1_epi64((long long)0x87c37b91114253d5ULL);
    const __m512i c2 = _mm512_set1_epi64((long long)0x4cf5ad432745937fULL);
    const __m512i vlen = _mm512_set1_epi64((long long)k);

    __m512i h1 = _mm512_set1_epi64((long long)(uint64_t)seed);
    __m512i h2 = h1;

    __m512i k2 = _mm512_mullo_epi64(w1_masked, c2);
    k2 = _mm512_rol_epi64(k2, 33);
    k2 = _mm512_mullo_epi64(k2, c1);
    h2 = _mm512_xor_si512(h2, k2);

    __m512i k1 = _mm512_mullo_epi64(w0, c1);
    k1 = _mm512_rol_epi64(k1, 31);
    k1 = _mm512_mullo_epi64(k1, c2);
    h1 = _mm512_xor_si512(h1, k1);

    h1 = _mm512_xor_si512(h1, vlen);
    h2 = _mm512_xor_si512(h2, vlen);
    h1 = _mm512_add_epi64(h1, h2);
    h2 = _mm512_add_epi64(h2, h1);
    h1 = fmix64_avx512(h1);
    h2 = fmix64_avx512(h2);
    return _mm512_add_epi64(h1, h2);
}

static inline const uint8_t *choose_canon_fast(const uint8_t *a, const uint8_t *b, uint32_t k) {
    uint64_t va0 = __builtin_bswap64(load_u64_le(a));
    uint64_t vb0 = __builtin_bswap64(load_u64_le(b));
    if (va0 != vb0) return (va0 < vb0) ? a : b;
    uint32_t off = 8;
    while (off + 8 <= k) {
        uint64_t va = __builtin_bswap64(load_u64_le(a + off));
        uint64_t vb = __builtin_bswap64(load_u64_le(b + off));
        if (va != vb) return (va < vb) ? a : b;
        off += 8;
    }
    while (off < k) {
        if (a[off] != b[off]) return (a[off] < b[off]) ? a : b;
        off++;
    }
    return a;
}

int mash_dna_prep_fwd_rev_avx512(const uint8_t *src, size_t len, uint8_t *fwd, uint8_t *rev) {
    /* 64-byte AVX-512BW prep */
    const __m512i v_df = _mm512_set1_epi8((char)0xDF);
    const __m512i v_A  = _mm512_set1_epi8('A');
    const __m512i v_C  = _mm512_set1_epi8('C');
    const __m512i v_G  = _mm512_set1_epi8('G');
    const __m512i v_T  = _mm512_set1_epi8('T');
    const __m512i v_at_xor = _mm512_set1_epi8(0x15);
    const __m512i v_cg_xor = _mm512_set1_epi8(0x04);
    const __m512i v_rev16 = _mm512_setr_epi32(
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203,
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203,
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203,
        0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203
    );

    int all_valid = 1;
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i u = _mm512_and_si512(v, v_df);
        __mmask64 is_at = _mm512_cmpeq_epi8_mask(u, v_A) | _mm512_cmpeq_epi8_mask(u, v_T);
        __mmask64 is_cg = _mm512_cmpeq_epi8_mask(u, v_C) | _mm512_cmpeq_epi8_mask(u, v_G);
        __mmask64 valid = is_at | is_cg;
        if (valid != ~0ULL) all_valid = 0;

        __m512i fwd_v = _mm512_maskz_mov_epi8(valid, u);
        _mm512_storeu_si512((void *)(fwd + i), fwd_v);

        __m512i x_at = _mm512_maskz_mov_epi8(is_at, v_at_xor);
        __m512i x_cg = _mm512_maskz_mov_epi8(is_cg, v_cg_xor);
        __m512i comp = _mm512_xor_si512(fwd_v, _mm512_or_si512(x_at, x_cg));
        /* Reverse 64 bytes: shuffle within 128-bit lanes then permute 64-bit lanes */
        __m512i r16 = _mm512_shuffle_epi8(comp, v_rev16);
        __m512i idx = _mm512_setr_epi64(6, 7, 4, 5, 2, 3, 0, 1);
        __m512i r64 = _mm512_permutexvar_epi64(idx, r16);
        _mm512_storeu_si512((void *)(rev + len - i - 64), r64);
    }
    if (i < len) {
        if (!mash_dna_prep_fwd_rev_avx2(src + i, len - i, fwd + i, rev)) {
            all_valid = 0;
        }
    }
    return all_valid;
}

size_t mash_hash_dna_canon_run_avx512(
    const uint8_t *fwd,
    const uint8_t *rev,
    size_t run_len,
    uint32_t k,
    uint32_t seed,
    int use64,
    uint64_t threshold,
    uint64_t *out_hashes,
    size_t out_cap
) {
    if (run_len < k || out_cap == 0) return 0;
    size_t n = run_len - k + 1;
    size_t out_n = 0;

    if (k >= 17 && k <= 24) {
        uint64_t tail_mask = (k == 24) ? ~0ULL : ((1ULL << ((k - 16) * 8)) - 1ULL);
        __m512i vthresh = _mm512_set1_epi64((long long)threshold);
        __m512i mask32 = _mm512_set1_epi64(0xFFFFFFFFLL);

        size_t safe_n = (run_len >= 24) ? (run_len - 24 + 1) : 0;
        if (safe_n > n) safe_n = n;
        size_t start_i = (k < 24) ? (size_t)(24 - k) : 0;
        if (start_i > safe_n) start_i = safe_n;

        if (start_i > 0) {
            out_n += mash_hash_dna_canon_run_scalar(
                fwd, rev + (run_len - (start_i + k - 1)), start_i + k - 1,
                k, seed, use64, threshold, out_hashes, out_cap
            );
        }

        size_t i = start_i;
        for (; i + 8 <= safe_n; i += 8) {
            const uint8_t *p[8];
            for (int lane = 0; lane < 8; lane++) {
                p[lane] = choose_canon_fast(fwd + i + lane, rev + (n - 1 - i - lane), k);
            }
            __m512i w0 = _mm512_set_epi64(
                (long long)load_u64_le(p[7]), (long long)load_u64_le(p[6]),
                (long long)load_u64_le(p[5]), (long long)load_u64_le(p[4]),
                (long long)load_u64_le(p[3]), (long long)load_u64_le(p[2]),
                (long long)load_u64_le(p[1]), (long long)load_u64_le(p[0])
            );
            __m512i w1 = _mm512_set_epi64(
                (long long)load_u64_le(p[7] + 8), (long long)load_u64_le(p[6] + 8),
                (long long)load_u64_le(p[5] + 8), (long long)load_u64_le(p[4] + 8),
                (long long)load_u64_le(p[3] + 8), (long long)load_u64_le(p[2] + 8),
                (long long)load_u64_le(p[1] + 8), (long long)load_u64_le(p[0] + 8)
            );
            __m512i w2 = _mm512_set_epi64(
                (long long)(load_u64_le(p[7] + 16) & tail_mask), (long long)(load_u64_le(p[6] + 16) & tail_mask),
                (long long)(load_u64_le(p[5] + 16) & tail_mask), (long long)(load_u64_le(p[4] + 16) & tail_mask),
                (long long)(load_u64_le(p[3] + 16) & tail_mask), (long long)(load_u64_le(p[2] + 16) & tail_mask),
                (long long)(load_u64_le(p[1] + 16) & tail_mask), (long long)(load_u64_le(p[0] + 16) & tail_mask)
            );
            __m512i h = mm3_8way_17_24_avx512(w0, w1, w2, k, seed);
            if (!use64) h = _mm512_and_si512(h, mask32);

            __mmask8 m = _mm512_cmple_epu64_mask(h, vthresh);
            if (__builtin_expect(m != 0, 0)) {
                uint64_t tmp[8];
                _mm512_storeu_si512((void *)tmp, h);
                uint32_t mask = (uint32_t)m;
                while (mask && out_n < out_cap) {
                    int idx = __builtin_ctz(mask);
                    out_hashes[out_n++] = tmp[idx];
                    mask &= mask - 1;
                }
            }
        }
        if (i < n && out_n < out_cap) {
            size_t tail_kmers = n - i;
            size_t tail_len = tail_kmers + k - 1;
            out_n += mash_hash_dna_canon_run_scalar(
                fwd + i, rev, tail_len,
                k, seed, use64, threshold, out_hashes + out_n, out_cap - out_n
            );
        }
        return out_n;
    }

    if (k >= 9 && k <= 15) {
        uint64_t tail_mask = (1ULL << ((k - 8) * 8)) - 1ULL;
        __m512i vthresh = _mm512_set1_epi64((long long)threshold);
        __m512i mask32 = _mm512_set1_epi64(0xFFFFFFFFLL);

        size_t safe_n = (run_len >= 16) ? (run_len - 16 + 1) : 0;
        if (safe_n > n) safe_n = n;
        size_t start_i = (size_t)(16 - k);
        if (start_i > safe_n) start_i = safe_n;

        if (start_i > 0) {
            out_n += mash_hash_dna_canon_run_scalar(
                fwd, rev + (run_len - (start_i + k - 1)), start_i + k - 1,
                k, seed, use64, threshold, out_hashes, out_cap
            );
        }

        size_t i = start_i;
        for (; i + 8 <= safe_n; i += 8) {
            const uint8_t *p[8];
            for (int lane = 0; lane < 8; lane++) {
                p[lane] = choose_canon_fast(fwd + i + lane, rev + (n - 1 - i - lane), k);
            }
            __m512i w0 = _mm512_set_epi64(
                (long long)load_u64_le(p[7]), (long long)load_u64_le(p[6]),
                (long long)load_u64_le(p[5]), (long long)load_u64_le(p[4]),
                (long long)load_u64_le(p[3]), (long long)load_u64_le(p[2]),
                (long long)load_u64_le(p[1]), (long long)load_u64_le(p[0])
            );
            __m512i w1 = _mm512_set_epi64(
                (long long)(load_u64_le(p[7] + 8) & tail_mask), (long long)(load_u64_le(p[6] + 8) & tail_mask),
                (long long)(load_u64_le(p[5] + 8) & tail_mask), (long long)(load_u64_le(p[4] + 8) & tail_mask),
                (long long)(load_u64_le(p[3] + 8) & tail_mask), (long long)(load_u64_le(p[2] + 8) & tail_mask),
                (long long)(load_u64_le(p[1] + 8) & tail_mask), (long long)(load_u64_le(p[0] + 8) & tail_mask)
            );
            __m512i h = mm3_8way_9_15_avx512(w0, w1, k, seed);
            if (!use64) h = _mm512_and_si512(h, mask32);

            __mmask8 m = _mm512_cmple_epu64_mask(h, vthresh);
            if (__builtin_expect(m != 0, 0)) {
                uint64_t tmp[8];
                _mm512_storeu_si512((void *)tmp, h);
                uint32_t mask = (uint32_t)m;
                while (mask && out_n < out_cap) {
                    int idx = __builtin_ctz(mask);
                    out_hashes[out_n++] = tmp[idx];
                    mask &= mask - 1;
                }
            }
        }
        if (i < n && out_n < out_cap) {
            size_t tail_kmers = n - i;
            size_t tail_len = tail_kmers + k - 1;
            out_n += mash_hash_dna_canon_run_scalar(
                fwd + i, rev, tail_len,
                k, seed, use64, threshold, out_hashes + out_n, out_cap - out_n
            );
        }
        return out_n;
    }

    return mash_hash_dna_canon_run_scalar(fwd, rev, run_len, k, seed, use64, threshold, out_hashes, out_cap);
}

size_t mash_hash_noncanon_run_avx512(
    const uint8_t *buf,
    size_t run_len,
    uint32_t k,
    uint32_t seed,
    int use64,
    uint64_t threshold,
    uint64_t *out_hashes,
    size_t out_cap
) {
    if (run_len < k || out_cap == 0) return 0;
    size_t n = run_len - k + 1;
    size_t out_n = 0;

    if (k >= 9 && k <= 15) {
        uint64_t tail_mask = (1ULL << ((k - 8) * 8)) - 1ULL;
        __m512i vthresh = _mm512_set1_epi64((long long)threshold);
        __m512i mask32 = _mm512_set1_epi64(0xFFFFFFFFLL);
        size_t safe_n = (run_len >= 16) ? (run_len - 16 + 1) : 0;
        if (safe_n > n) safe_n = n;

        size_t i = 0;
        for (; i + 8 <= safe_n; i += 8) {
            __m512i w0 = _mm512_set_epi64(
                (long long)load_u64_le(buf + i + 7), (long long)load_u64_le(buf + i + 6),
                (long long)load_u64_le(buf + i + 5), (long long)load_u64_le(buf + i + 4),
                (long long)load_u64_le(buf + i + 3), (long long)load_u64_le(buf + i + 2),
                (long long)load_u64_le(buf + i + 1), (long long)load_u64_le(buf + i)
            );
            __m512i w1 = _mm512_set_epi64(
                (long long)(load_u64_le(buf + i + 15) & tail_mask), (long long)(load_u64_le(buf + i + 14) & tail_mask),
                (long long)(load_u64_le(buf + i + 13) & tail_mask), (long long)(load_u64_le(buf + i + 12) & tail_mask),
                (long long)(load_u64_le(buf + i + 11) & tail_mask), (long long)(load_u64_le(buf + i + 10) & tail_mask),
                (long long)(load_u64_le(buf + i + 9) & tail_mask),  (long long)(load_u64_le(buf + i + 8) & tail_mask)
            );
            __m512i h = mm3_8way_9_15_avx512(w0, w1, k, seed);
            if (!use64) h = _mm512_and_si512(h, mask32);

            __mmask8 m = _mm512_cmple_epu64_mask(h, vthresh);
            if (__builtin_expect(m != 0, 0)) {
                uint64_t tmp[8];
                _mm512_storeu_si512((void *)tmp, h);
                uint32_t mask = (uint32_t)m;
                while (mask && out_n < out_cap) {
                    int idx = __builtin_ctz(mask);
                    out_hashes[out_n++] = tmp[idx];
                    mask &= mask - 1;
                }
            }
        }
        if (i < n && out_n < out_cap) {
            out_n += mash_hash_noncanon_run_scalar(
                buf + i, run_len - i, k, seed, use64, threshold,
                out_hashes + out_n, out_cap - out_n
            );
        }
        return out_n;
    }

    if (k >= 17 && k <= 24) {
        uint64_t tail_mask = (k == 24) ? ~0ULL : ((1ULL << ((k - 16) * 8)) - 1ULL);
        __m512i vthresh = _mm512_set1_epi64((long long)threshold);
        __m512i mask32 = _mm512_set1_epi64(0xFFFFFFFFLL);
        size_t safe_n = (run_len >= 24) ? (run_len - 24 + 1) : 0;
        if (safe_n > n) safe_n = n;

        size_t i = 0;
        for (; i + 8 <= safe_n; i += 8) {
            __m512i w0 = _mm512_set_epi64(
                (long long)load_u64_le(buf + i + 7), (long long)load_u64_le(buf + i + 6),
                (long long)load_u64_le(buf + i + 5), (long long)load_u64_le(buf + i + 4),
                (long long)load_u64_le(buf + i + 3), (long long)load_u64_le(buf + i + 2),
                (long long)load_u64_le(buf + i + 1), (long long)load_u64_le(buf + i)
            );
            __m512i w1 = _mm512_set_epi64(
                (long long)load_u64_le(buf + i + 15), (long long)load_u64_le(buf + i + 14),
                (long long)load_u64_le(buf + i + 13), (long long)load_u64_le(buf + i + 12),
                (long long)load_u64_le(buf + i + 11), (long long)load_u64_le(buf + i + 10),
                (long long)load_u64_le(buf + i + 9),  (long long)load_u64_le(buf + i + 8)
            );
            __m512i w2 = _mm512_set_epi64(
                (long long)(load_u64_le(buf + i + 23) & tail_mask), (long long)(load_u64_le(buf + i + 22) & tail_mask),
                (long long)(load_u64_le(buf + i + 21) & tail_mask), (long long)(load_u64_le(buf + i + 20) & tail_mask),
                (long long)(load_u64_le(buf + i + 19) & tail_mask), (long long)(load_u64_le(buf + i + 18) & tail_mask),
                (long long)(load_u64_le(buf + i + 17) & tail_mask), (long long)(load_u64_le(buf + i + 16) & tail_mask)
            );
            __m512i h = mm3_8way_17_24_avx512(w0, w1, w2, k, seed);
            if (!use64) h = _mm512_and_si512(h, mask32);

            __mmask8 m = _mm512_cmple_epu64_mask(h, vthresh);
            if (__builtin_expect(m != 0, 0)) {
                uint64_t tmp[8];
                _mm512_storeu_si512((void *)tmp, h);
                uint32_t mask = (uint32_t)m;
                while (mask && out_n < out_cap) {
                    int idx = __builtin_ctz(mask);
                    out_hashes[out_n++] = tmp[idx];
                    mask &= mask - 1;
                }
            }
        }
        if (i < n && out_n < out_cap) {
            out_n += mash_hash_noncanon_run_scalar(
                buf + i, run_len - i, k, seed, use64, threshold,
                out_hashes + out_n, out_cap - out_n
            );
        }
        return out_n;
    }

    return mash_hash_noncanon_run_scalar(buf, run_len, k, seed, use64, threshold, out_hashes, out_cap);
}

void mash_intersect_sorted_u64_avx512(
    const uint64_t *a, size_t len_a,
    const uint64_t *b, size_t len_b,
    size_t max_size,
    uint32_t *out_common,
    uint32_t *out_denom
) {
    size_t i = 0, j = 0;
    uint32_t common = 0, denom = 0;

    while (denom + 16 <= max_size && i + 8 <= len_a && j + 8 <= len_b) {
        if (a[i + 7] < b[j]) {
            i += 8;
            denom += 8;
            continue;
        }
        if (b[j + 7] < a[i]) {
            j += 8;
            denom += 8;
            continue;
        }
        /* Overlap within 8x8: delegate to AVX2 4x4 block check or scalar step */
        uint64_t a7 = a[i + 7], b7 = b[j + 7];
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + j));
        if (a7 <= b7) {
            __mmask8 eq = 0;
            for (int rot = 0; rot < 8; rot++) {
                __m512i bval = _mm512_set1_epi64((long long)b[j + rot]);
                eq |= _mm512_cmpeq_epi64_mask(va, bval);
            }
            uint32_t hits = (uint32_t)__builtin_popcount((uint32_t)eq);
            __mmask8 le = _mm512_cmple_epu64_mask(vb, _mm512_set1_epi64((long long)a7));
            uint32_t adv_b = (uint32_t)__builtin_popcount((uint32_t)le);
            common += hits;
            denom += 8 + adv_b - hits;
            i += 8;
            j += adv_b;
        } else {
            __mmask8 eq = 0;
            for (int rot = 0; rot < 8; rot++) {
                __m512i aval = _mm512_set1_epi64((long long)a[i + rot]);
                eq |= _mm512_cmpeq_epi64_mask(vb, aval);
            }
            uint32_t hits = (uint32_t)__builtin_popcount((uint32_t)eq);
            __mmask8 le = _mm512_cmple_epu64_mask(va, _mm512_set1_epi64((long long)b7));
            uint32_t adv_a = (uint32_t)__builtin_popcount((uint32_t)le);
            common += hits;
            denom += 8 + adv_a - hits;
            i += adv_a;
            j += 8;
        }
    }

    /* Finish remaining with AVX2 / scalar */
    uint32_t rem_common = 0, rem_denom = 0;
    mash_intersect_sorted_u64_avx2(
        a + i, len_a - i, b + j, len_b - j,
        max_size - denom, &rem_common, &rem_denom
    );
    *out_common = common + rem_common;
    *out_denom = denom + rem_denom;
}
