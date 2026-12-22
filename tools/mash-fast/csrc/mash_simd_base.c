#include "mash_simd.h"
#include <string.h>

static inline uint64_t rotl64(uint64_t x, int8_t r) {
    return (x << r) | (x >> (64 - r));
}

static inline uint64_t fmix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static inline uint64_t load_u64_le(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

/* Exact MurmurHash3_x64_128 returning lower 64 bits (h1) */
static inline uint64_t mm3_x64_128_h1(const uint8_t *data, uint32_t len, uint32_t seed) {
    const uint64_t c1 = 0x87c37b91114253d5ULL;
    const uint64_t c2 = 0x4cf5ad432745937fULL;

    uint64_t h1 = (uint64_t)seed;
    uint64_t h2 = (uint64_t)seed;

    uint32_t nblocks = len >> 4;
    for (uint32_t i = 0; i < nblocks; i++) {
        uint64_t k1 = load_u64_le(data + i * 16);
        uint64_t k2 = load_u64_le(data + i * 16 + 8);

        k1 *= c1;
        k1 = rotl64(k1, 31);
        k1 *= c2;
        h1 ^= k1;

        h1 = rotl64(h1, 27);
        h1 += h2;
        h1 = h1 * 5ULL + 0x52dce729ULL;

        k2 *= c2;
        k2 = rotl64(k2, 33);
        k2 *= c1;
        h2 ^= k2;

        h2 = rotl64(h2, 31);
        h2 += h1;
        h2 = h2 * 5ULL + 0x38495ab5ULL;
    }

    const uint8_t *tail = data + nblocks * 16;
    uint64_t k1 = 0;
    uint64_t k2 = 0;

    switch (len & 15U) {
        case 15: k2 ^= ((uint64_t)tail[14]) << 48; /* fallthrough */
        case 14: k2 ^= ((uint64_t)tail[13]) << 40; /* fallthrough */
        case 13: k2 ^= ((uint64_t)tail[12]) << 32; /* fallthrough */
        case 12: k2 ^= ((uint64_t)tail[11]) << 24; /* fallthrough */
        case 11: k2 ^= ((uint64_t)tail[10]) << 16; /* fallthrough */
        case 10: k2 ^= ((uint64_t)tail[9]) << 8;   /* fallthrough */
        case 9:  k2 ^= ((uint64_t)tail[8]);
                 k2 *= c2;
                 k2 = rotl64(k2, 33);
                 k2 *= c1;
                 h2 ^= k2;
                 /* fallthrough */
        case 8:  k1 ^= ((uint64_t)tail[7]) << 56; /* fallthrough */
        case 7:  k1 ^= ((uint64_t)tail[6]) << 48; /* fallthrough */
        case 6:  k1 ^= ((uint64_t)tail[5]) << 40; /* fallthrough */
        case 5:  k1 ^= ((uint64_t)tail[4]) << 32; /* fallthrough */
        case 4:  k1 ^= ((uint64_t)tail[3]) << 24; /* fallthrough */
        case 3:  k1 ^= ((uint64_t)tail[2]) << 16; /* fallthrough */
        case 2:  k1 ^= ((uint64_t)tail[1]) << 8;  /* fallthrough */
        case 1:  k1 ^= ((uint64_t)tail[0]);
                 k1 *= c1;
                 k1 = rotl64(k1, 31);
                 k1 *= c2;
                 h1 ^= k1;
                 break;
        default: break;
    }

    h1 ^= (uint64_t)len;
    h2 ^= (uint64_t)len;
    h1 += h2;
    h2 += h1;
    h1 = fmix64(h1);
    h2 = fmix64(h2);
    h1 += h2;
    return h1;
}

/* Fast specialized k=21 MurmurHash3_x64_128 (4-way ILP unrolled) */
static inline uint64_t mm3_k21_h1(const uint8_t *p, uint32_t seed) {
    const uint64_t c1 = 0x87c37b91114253d5ULL;
    const uint64_t c2 = 0x4cf5ad432745937fULL;

    uint64_t h1 = (uint64_t)seed;
    uint64_t h2 = (uint64_t)seed;

    uint64_t k1 = load_u64_le(p);
    uint64_t k2 = load_u64_le(p + 8);
    k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1;
    h1 = rotl64(h1, 27); h1 += h2; h1 = h1 * 5ULL + 0x52dce729ULL;
    k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2;
    h2 = rotl64(h2, 31); h2 += h1; h2 = h2 * 5ULL + 0x38495ab5ULL;

    /* Tail: 5 bytes at p + 16 */
    uint32_t t4;
    memcpy(&t4, p + 16, 4);
    uint64_t tk1 = (uint64_t)t4 | ((uint64_t)p[20] << 32);
    tk1 *= c1; tk1 = rotl64(tk1, 31); tk1 *= c2; h1 ^= tk1;

    h1 ^= 21ULL; h2 ^= 21ULL;
    h1 += h2; h2 += h1;
    h1 = fmix64(h1); h2 = fmix64(h2);
    return h1 + h2;
}

/* Fast canonical comparison of two length-k ASCII strings */
static inline const uint8_t *choose_canon(const uint8_t *a, const uint8_t *b, uint32_t k) {
    /* Compare 8 bytes at a time via big-endian bswap for branch-minimal speed */
    uint32_t off = 0;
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

static const uint8_t DNA_UP[256] = {
    ['A'] = 'A', ['a'] = 'A',
    ['C'] = 'C', ['c'] = 'C',
    ['G'] = 'G', ['g'] = 'G',
    ['T'] = 'T', ['t'] = 'T',
};

static const uint8_t DNA_COMP[256] = {
    ['A'] = 'T', ['a'] = 'T',
    ['C'] = 'G', ['c'] = 'G',
    ['G'] = 'C', ['g'] = 'C',
    ['T'] = 'A', ['t'] = 'A',
};

int mash_dna_prep_fwd_rev_scalar(const uint8_t *src, size_t len, uint8_t *fwd, uint8_t *rev) {
    int all_valid = 1;
    for (size_t i = 0; i < len; i++) {
        uint8_t c = src[i];
        uint8_t u = DNA_UP[c];
        uint8_t r = DNA_COMP[c];
        fwd[i] = u;
        rev[len - 1 - i] = r;
        if (u == 0) all_valid = 0;
    }
    return all_valid;
}

size_t mash_hash_dna_canon_run_scalar(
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
    uint64_t mask = use64 ? ~0ULL : 0xFFFFFFFFULL;

    if (k == 21 && use64) {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const uint8_t *c0 = choose_canon(fwd + i,     rev + (n - 1 - i),     21);
            const uint8_t *c1 = choose_canon(fwd + i + 1, rev + (n - 2 - i),     21);
            const uint8_t *c2 = choose_canon(fwd + i + 2, rev + (n - 3 - i),     21);
            const uint8_t *c3 = choose_canon(fwd + i + 3, rev + (n - 4 - i),     21);
            uint64_t h0 = mm3_k21_h1(c0, seed);
            uint64_t h1 = mm3_k21_h1(c1, seed);
            uint64_t h2 = mm3_k21_h1(c2, seed);
            uint64_t h3 = mm3_k21_h1(c3, seed);
            if (__builtin_expect(h0 <= threshold, 0) && out_n < out_cap) out_hashes[out_n++] = h0;
            if (__builtin_expect(h1 <= threshold, 0) && out_n < out_cap) out_hashes[out_n++] = h1;
            if (__builtin_expect(h2 <= threshold, 0) && out_n < out_cap) out_hashes[out_n++] = h2;
            if (__builtin_expect(h3 <= threshold, 0) && out_n < out_cap) out_hashes[out_n++] = h3;
        }
        for (; i < n; i++) {
            const uint8_t *c = choose_canon(fwd + i, rev + (n - 1 - i), 21);
            uint64_t h = mm3_k21_h1(c, seed);
            if (__builtin_expect(h <= threshold, 0) && out_n < out_cap) out_hashes[out_n++] = h;
        }
        return out_n;
    }

    for (size_t i = 0; i < n; i++) {
        const uint8_t *c = choose_canon(fwd + i, rev + (n - 1 - i), k);
        uint64_t h = mm3_x64_128_h1(c, k, seed) & mask;
        if (__builtin_expect(h <= threshold, 0) && out_n < out_cap) {
            out_hashes[out_n++] = h;
        }
    }
    return out_n;
}

size_t mash_hash_noncanon_run_scalar(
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
    uint64_t mask = use64 ? ~0ULL : 0xFFFFFFFFULL;

    for (size_t i = 0; i < n; i++) {
        uint64_t h = mm3_x64_128_h1(buf + i, k, seed) & mask;
        if (__builtin_expect(h <= threshold, 0) && out_n < out_cap) {
            out_hashes[out_n++] = h;
        }
    }
    return out_n;
}

/* Fast specialized 4-way interleaved scalar ILP MurmurHash3_x64_128 for k=17..24.
 * On x86_64 CPUs without AVX-512DQ (no native vpmullq), 4-way interleaved 64-bit scalar `imul`
 * executes ~3x fewer uops than emulated AVX2 64-bit multiplies! */
size_t mash_hash_dna_canon_run_ilp4(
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
    if (k < 17 || k > 24) {
        return mash_hash_dna_canon_run_scalar(fwd, rev, run_len, k, seed, use64, threshold, out_hashes, out_cap);
    }

    size_t n = run_len - k + 1;
    size_t out_n = 0;
    const uint64_t c1 = 0x87c37b91114253d5ULL;
    const uint64_t c2 = 0x4cf5ad432745937fULL;
    const uint64_t tail_mask = (k == 24) ? ~0ULL : ((1ULL << ((k - 16) * 8)) - 1ULL);
    const uint64_t out_mask = use64 ? ~0ULL : 0xFFFFFFFFULL;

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
    for (; i + 4 <= safe_n; i += 4) {
        /* 4-way branchless canonical selection via first-8-byte big-endian compare */
        const uint8_t *p[4];
        for (int u = 0; u < 4; u++) {
            const uint8_t *a = fwd + i + u;
            const uint8_t *b = rev + (n - 1 - i - u);
            uint64_t va = __builtin_bswap64(load_u64_le(a));
            uint64_t vb = __builtin_bswap64(load_u64_le(b));
            if (__builtin_expect(va != vb, 1)) {
                p[u] = (va < vb) ? a : b;
            } else {
                p[u] = choose_canon(a, b, k);
            }
        }

        uint64_t h1_0 = seed, h2_0 = seed;
        uint64_t h1_1 = seed, h2_1 = seed;
        uint64_t h1_2 = seed, h2_2 = seed;
        uint64_t h1_3 = seed, h2_3 = seed;

        uint64_t k1_0 = load_u64_le(p[0]) * c1;
        uint64_t k1_1 = load_u64_le(p[1]) * c1;
        uint64_t k1_2 = load_u64_le(p[2]) * c1;
        uint64_t k1_3 = load_u64_le(p[3]) * c1;

        k1_0 = rotl64(k1_0, 31) * c2;
        k1_1 = rotl64(k1_1, 31) * c2;
        k1_2 = rotl64(k1_2, 31) * c2;
        k1_3 = rotl64(k1_3, 31) * c2;

        h1_0 = (rotl64(h1_0 ^ k1_0, 27) + h2_0) * 5ULL + 0x52dce729ULL;
        h1_1 = (rotl64(h1_1 ^ k1_1, 27) + h2_1) * 5ULL + 0x52dce729ULL;
        h1_2 = (rotl64(h1_2 ^ k1_2, 27) + h2_2) * 5ULL + 0x52dce729ULL;
        h1_3 = (rotl64(h1_3 ^ k1_3, 27) + h2_3) * 5ULL + 0x52dce729ULL;

        uint64_t k2_0 = load_u64_le(p[0] + 8) * c2;
        uint64_t k2_1 = load_u64_le(p[1] + 8) * c2;
        uint64_t k2_2 = load_u64_le(p[2] + 8) * c2;
        uint64_t k2_3 = load_u64_le(p[3] + 8) * c2;

        k2_0 = rotl64(k2_0, 33) * c1;
        k2_1 = rotl64(k2_1, 33) * c1;
        k2_2 = rotl64(k2_2, 33) * c1;
        k2_3 = rotl64(k2_3, 33) * c1;

        h2_0 = (rotl64(h2_0 ^ k2_0, 31) + h1_0) * 5ULL + 0x38495ab5ULL;
        h2_1 = (rotl64(h2_1 ^ k2_1, 31) + h1_1) * 5ULL + 0x38495ab5ULL;
        h2_2 = (rotl64(h2_2 ^ k2_2, 31) + h1_2) * 5ULL + 0x38495ab5ULL;
        h2_3 = (rotl64(h2_3 ^ k2_3, 31) + h1_3) * 5ULL + 0x38495ab5ULL;

        uint64_t t_0 = (load_u64_le(p[0] + 16) & tail_mask) * c1;
        uint64_t t_1 = (load_u64_le(p[1] + 16) & tail_mask) * c1;
        uint64_t t_2 = (load_u64_le(p[2] + 16) & tail_mask) * c1;
        uint64_t t_3 = (load_u64_le(p[3] + 16) & tail_mask) * c1;

        h1_0 ^= rotl64(t_0, 31) * c2;
        h1_1 ^= rotl64(t_1, 31) * c2;
        h1_2 ^= rotl64(t_2, 31) * c2;
        h1_3 ^= rotl64(t_3, 31) * c2;

        h1_0 ^= (uint64_t)k; h2_0 ^= (uint64_t)k;
        h1_1 ^= (uint64_t)k; h2_1 ^= (uint64_t)k;
        h1_2 ^= (uint64_t)k; h2_2 ^= (uint64_t)k;
        h1_3 ^= (uint64_t)k; h2_3 ^= (uint64_t)k;

        h1_0 += h2_0; h2_0 += h1_0;
        h1_1 += h2_1; h2_1 += h1_1;
        h1_2 += h2_2; h2_2 += h1_2;
        h1_3 += h2_3; h2_3 += h1_3;

        h1_0 = (fmix64(h1_0) + fmix64(h2_0)) & out_mask;
        h1_1 = (fmix64(h1_1) + fmix64(h2_1)) & out_mask;
        h1_2 = (fmix64(h1_2) + fmix64(h2_2)) & out_mask;
        h1_3 = (fmix64(h1_3) + fmix64(h2_3)) & out_mask;

        if (__builtin_expect((h1_0 <= threshold) | (h1_1 <= threshold) |
                             (h1_2 <= threshold) | (h1_3 <= threshold), 0)) {
            if (h1_0 <= threshold && out_n < out_cap) out_hashes[out_n++] = h1_0;
            if (h1_1 <= threshold && out_n < out_cap) out_hashes[out_n++] = h1_1;
            if (h1_2 <= threshold && out_n < out_cap) out_hashes[out_n++] = h1_2;
            if (h1_3 <= threshold && out_n < out_cap) out_hashes[out_n++] = h1_3;
        }
    }

    if (i < n && out_n < out_cap) {
        size_t tail_len = (n - i) + k - 1;
        out_n += mash_hash_dna_canon_run_scalar(
            fwd + i, rev, tail_len, k, seed, use64, threshold,
            out_hashes + out_n, out_cap - out_n
        );
    }
    return out_n;
}

/* Fast 4-way scalar ILP MurmurHash3_x64_128 for non-canonical k=9..15 (e.g. protein -a k=9!) */
size_t mash_hash_noncanon_run_ilp4(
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
    if (k < 9 || k > 15) {
        return mash_hash_noncanon_run_scalar(buf, run_len, k, seed, use64, threshold, out_hashes, out_cap);
    }
    size_t n = run_len - k + 1;
    size_t out_n = 0;
    const uint64_t c1 = 0x87c37b91114253d5ULL;
    const uint64_t c2 = 0x4cf5ad432745937fULL;
    const uint64_t tail_mask = (1ULL << ((k - 8) * 8)) - 1ULL;
    const uint64_t out_mask = use64 ? ~0ULL : 0xFFFFFFFFULL;

    size_t safe_n = (run_len >= 16) ? (run_len - 16 + 1) : 0;
    if (safe_n > n) safe_n = n;

    size_t i = 0;
    for (; i + 4 <= safe_n; i += 4) {
        uint64_t k2_0 = (load_u64_le(buf + i + 8) & tail_mask) * c2;
        uint64_t k2_1 = (load_u64_le(buf + i + 9) & tail_mask) * c2;
        uint64_t k2_2 = (load_u64_le(buf + i + 10) & tail_mask) * c2;
        uint64_t k2_3 = (load_u64_le(buf + i + 11) & tail_mask) * c2;

        uint64_t h2_0 = (uint64_t)seed ^ (rotl64(k2_0, 33) * c1);
        uint64_t h2_1 = (uint64_t)seed ^ (rotl64(k2_1, 33) * c1);
        uint64_t h2_2 = (uint64_t)seed ^ (rotl64(k2_2, 33) * c1);
        uint64_t h2_3 = (uint64_t)seed ^ (rotl64(k2_3, 33) * c1);

        uint64_t k1_0 = load_u64_le(buf + i) * c1;
        uint64_t k1_1 = load_u64_le(buf + i + 1) * c1;
        uint64_t k1_2 = load_u64_le(buf + i + 2) * c1;
        uint64_t k1_3 = load_u64_le(buf + i + 3) * c1;

        uint64_t h1_0 = (uint64_t)seed ^ (rotl64(k1_0, 31) * c2);
        uint64_t h1_1 = (uint64_t)seed ^ (rotl64(k1_1, 31) * c2);
        uint64_t h1_2 = (uint64_t)seed ^ (rotl64(k1_2, 31) * c2);
        uint64_t h1_3 = (uint64_t)seed ^ (rotl64(k1_3, 31) * c2);

        h1_0 ^= (uint64_t)k; h2_0 ^= (uint64_t)k;
        h1_1 ^= (uint64_t)k; h2_1 ^= (uint64_t)k;
        h1_2 ^= (uint64_t)k; h2_2 ^= (uint64_t)k;
        h1_3 ^= (uint64_t)k; h2_3 ^= (uint64_t)k;

        h1_0 += h2_0; h2_0 += h1_0;
        h1_1 += h2_1; h2_1 += h1_1;
        h1_2 += h2_2; h2_2 += h1_2;
        h1_3 += h2_3; h2_3 += h1_3;

        h1_0 = (fmix64(h1_0) + fmix64(h2_0)) & out_mask;
        h1_1 = (fmix64(h1_1) + fmix64(h2_1)) & out_mask;
        h1_2 = (fmix64(h1_2) + fmix64(h2_2)) & out_mask;
        h1_3 = (fmix64(h1_3) + fmix64(h2_3)) & out_mask;

        if (__builtin_expect((h1_0 <= threshold) | (h1_1 <= threshold) |
                             (h1_2 <= threshold) | (h1_3 <= threshold), 0)) {
            if (h1_0 <= threshold && out_n < out_cap) out_hashes[out_n++] = h1_0;
            if (h1_1 <= threshold && out_n < out_cap) out_hashes[out_n++] = h1_1;
            if (h1_2 <= threshold && out_n < out_cap) out_hashes[out_n++] = h1_2;
            if (h1_3 <= threshold && out_n < out_cap) out_hashes[out_n++] = h1_3;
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

void mash_intersect_sorted_u64_scalar(
    const uint64_t *a, size_t len_a,
    const uint64_t *b, size_t len_b,
    size_t max_size,
    uint32_t *out_common,
    uint32_t *out_denom
) {
    size_t i = 0, j = 0;
    uint32_t common = 0, denom = 0;
    while (denom < max_size && i < len_a && j < len_b) {
        uint64_t va = a[i];
        uint64_t vb = b[j];
        int lt = (va < vb);
        int gt = (va > vb);
        int eq = (va == vb);
        common += (uint32_t)eq;
        i += (size_t)(lt | eq);
        j += (size_t)(gt | eq);
        denom++;
    }
    if (denom < max_size) {
        size_t rem_a = len_a - i;
        size_t rem_b = len_b - j;
        size_t rem = rem_a + rem_b;
        size_t need = max_size - denom;
        denom += (uint32_t)(rem < need ? rem : need);
    }
    *out_common = common;
    *out_denom = denom;
}
