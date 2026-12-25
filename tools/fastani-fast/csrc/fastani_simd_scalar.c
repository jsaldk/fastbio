#include "fastani_simd.h"
#include <stdlib.h>
#include <string.h>

static inline uint64_t rotl64(uint64_t x, int r) {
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
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t mm3_x64_128_k16(const uint8_t *p) {
    const uint64_t c1 = 0x87c37b91114253d5ULL;
    const uint64_t c2 = 0x4cf5ad432745937fULL;
    uint64_t h1 = 42ULL;
    uint64_t h2 = 42ULL;

    uint64_t k1 = load_u64_le(p);
    uint64_t k2 = load_u64_le(p + 8);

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

    h1 ^= 16ULL;
    h2 ^= 16ULL;
    h1 += h2;
    h2 += h1;
    h1 = fmix64(h1);
    h2 = fmix64(h2);
    h1 += h2;
    return (uint32_t)h1;
}

static inline uint32_t mm3_x64_128_lt16(const uint8_t *p, uint32_t k) {
    const uint64_t c1 = 0x87c37b91114253d5ULL;
    const uint64_t c2 = 0x4cf5ad432745937fULL;
    uint64_t h1 = 42ULL;
    uint64_t h2 = 42ULL;
    uint64_t k1 = 0;
    uint64_t k2 = 0;

    switch (k) {
        case 15: k2 ^= ((uint64_t)p[14]) << 48; /* fallthrough */
        case 14: k2 ^= ((uint64_t)p[13]) << 40; /* fallthrough */
        case 13: k2 ^= ((uint64_t)p[12]) << 32; /* fallthrough */
        case 12: k2 ^= ((uint64_t)p[11]) << 24; /* fallthrough */
        case 11: k2 ^= ((uint64_t)p[10]) << 16; /* fallthrough */
        case 10: k2 ^= ((uint64_t)p[9])  << 8;  /* fallthrough */
        case 9:  k2 ^= ((uint64_t)p[8]);
                 k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2;
                 /* fallthrough */
        case 8:  k1 ^= ((uint64_t)p[7])  << 56; /* fallthrough */
        case 7:  k1 ^= ((uint64_t)p[6])  << 48; /* fallthrough */
        case 6:  k1 ^= ((uint64_t)p[5])  << 40; /* fallthrough */
        case 5:  k1 ^= ((uint64_t)p[4])  << 32; /* fallthrough */
        case 4:  k1 ^= ((uint64_t)p[3])  << 24; /* fallthrough */
        case 3:  k1 ^= ((uint64_t)p[2])  << 16; /* fallthrough */
        case 2:  k1 ^= ((uint64_t)p[1])  << 8;  /* fallthrough */
        case 1:  k1 ^= ((uint64_t)p[0]);
                 k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1;
                 break;
        default: break;
    }

    h1 ^= (uint64_t)k;
    h2 ^= (uint64_t)k;
    h1 += h2;
    h2 += h1;
    h1 = fmix64(h1);
    h2 = fmix64(h2);
    h1 += h2;
    return (uint32_t)h1;
}

size_t fastani_prep_seq_scalar(
    const uint8_t *src, size_t len,
    uint8_t *fwd_upper, uint8_t *rc_upper, uint8_t *is_bad) {
    size_t bad = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = src[i];
        uint8_t up = c;
        uint8_t rc = 'N';
        uint8_t b = 0;
        switch (c) {
            case 'A': case 'a': up = 'A'; rc = 'T'; break;
            case 'C': case 'c': up = 'C'; rc = 'G'; break;
            case 'G': case 'g': up = 'G'; rc = 'C'; break;
            case 'T': case 't': up = 'T'; rc = 'A'; break;
            default: up = 'N'; rc = 'N'; b = 1; bad++; break;
        }
        fwd_upper[i] = up;
        rc_upper[len - 1 - i] = rc;
        is_bad[i] = b;
    }
    return bad;
}

void fastani_hash_kmers_scalar(
    const uint8_t *fwd_upper, const uint8_t *rc_upper,
    size_t len, uint32_t k, uint32_t *out_hashes) {
    if (len < (size_t)k || k == 0 || k > 16) {
        return;
    }
    size_t n = len - (size_t)k + 1;
    if (k == 16) {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            size_t r0 = len - 16 - i;
            uint32_t f0 = mm3_x64_128_k16(fwd_upper + i);
            uint32_t c0 = mm3_x64_128_k16(rc_upper + r0);
            uint32_t f1 = mm3_x64_128_k16(fwd_upper + i + 1);
            uint32_t c1 = mm3_x64_128_k16(rc_upper + r0 - 1);
            uint32_t f2 = mm3_x64_128_k16(fwd_upper + i + 2);
            uint32_t c2 = mm3_x64_128_k16(rc_upper + r0 - 2);
            uint32_t f3 = mm3_x64_128_k16(fwd_upper + i + 3);
            uint32_t c3 = mm3_x64_128_k16(rc_upper + r0 - 3);
            out_hashes[i]     = f0 < c0 ? f0 : c0;
            out_hashes[i + 1] = f1 < c1 ? f1 : c1;
            out_hashes[i + 2] = f2 < c2 ? f2 : c2;
            out_hashes[i + 3] = f3 < c3 ? f3 : c3;
        }
        for (; i < n; ++i) {
            uint32_t hf = mm3_x64_128_k16(fwd_upper + i);
            uint32_t hr = mm3_x64_128_k16(rc_upper + (len - 16 - i));
            out_hashes[i] = hf < hr ? hf : hr;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            uint32_t hf = mm3_x64_128_lt16(fwd_upper + i, k);
            uint32_t hr = mm3_x64_128_lt16(rc_upper + (len - (size_t)k - i), k);
            out_hashes[i] = hf < hr ? hf : hr;
        }
    }
}

size_t fastani_winnow_u32(
    const uint32_t *hashes,
    size_t n_hashes,
    uint32_t w,
    uint32_t base_pos,
    uint32_t *out_hash,
    uint32_t *out_pos) {
    if (w == 0 || n_hashes < (size_t)w) {
        return 0;
    }
    if (w == 1) {
        for (size_t i = 0; i < n_hashes; ++i) {
            out_hash[i] = hashes[i];
            out_pos[i] = base_pos + (uint32_t)i;
        }
        return n_hashes;
    }

    size_t w_sz = (size_t)w;
    uint32_t stack_suf_h[256];
    uint32_t stack_suf_p[256];
    uint32_t *suf_h = stack_suf_h;
    uint32_t *suf_p = stack_suf_p;
    int heap_alloc = 0;
    if (w_sz > 256) {
        suf_h = (uint32_t *)malloc(w_sz * sizeof(uint32_t));
        suf_p = (uint32_t *)malloc(w_sz * sizeof(uint32_t));
        if (!suf_h || !suf_p) {
            free(suf_h);
            free(suf_p);
            return 0;
        }
        heap_alloc = 1;
    }

    size_t n_windows = n_hashes - w_sz + 1;
    uint32_t last_emitted = UINT32_MAX;
    size_t out_n = 0;

    for (size_t b_start = 0; b_start < n_windows; b_start += w_sz) {
        size_t b_end = b_start + w_sz;
        if (b_end > n_hashes) {
            b_end = n_hashes;
        }
        size_t b_len = b_end - b_start;

        /* Backward suffix rightmost-min within [b_start .. b_end) */
        uint32_t mh = hashes[b_end - 1];
        uint32_t mp = (uint32_t)(b_end - 1);
        suf_h[b_len - 1] = mh;
        suf_p[b_len - 1] = mp;
        for (size_t j = b_len - 1; j > 0; --j) {
            size_t idx = b_start + j - 1;
            uint32_t h = hashes[idx];
            if (h < mh) {
                mh = h;
                mp = (uint32_t)idx;
            }
            suf_h[j - 1] = mh;
            suf_p[j - 1] = mp;
        }

        /* Window j=0 is entirely inside [b_start .. b_end) */
        {
            uint32_t min_p = suf_p[0];
            if (min_p != last_emitted) {
                last_emitted = min_p;
                out_hash[out_n] = suf_h[0];
                out_pos[out_n] = base_pos + min_p;
                out_n++;
            }
        }

        /* Windows j=1..w-1 span the boundary b_end */
        size_t i_lim = b_start + w_sz;
        if (i_lim > n_windows) {
            i_lim = n_windows;
        }
        if (b_start + 1 < i_lim) {
            uint32_t pre_h = hashes[b_end];
            uint32_t pre_p = (uint32_t)b_end;
            for (size_t j = 1; b_start + j < i_lim; ++j) {
                if (j > 1) {
                    size_t r_idx = b_end + j - 1;
                    uint32_t rh = hashes[r_idx];
                    if (rh <= pre_h) {
                        pre_h = rh;
                        pre_p = (uint32_t)r_idx;
                    }
                }
                uint32_t sh = suf_h[j];
                uint32_t sp = suf_p[j];
                uint32_t min_h = (pre_h <= sh) ? pre_h : sh;
                uint32_t min_p = (pre_h <= sh) ? pre_p : sp;
                if (min_p != last_emitted) {
                    last_emitted = min_p;
                    out_hash[out_n] = min_h;
                    out_pos[out_n] = base_pos + min_p;
                    out_n++;
                }
            }
        }
    }

    if (heap_alloc) {
        free(suf_h);
        free(suf_p);
    }
    return out_n;
}

size_t fastani_winnow_hashes_only_u32(
    const uint32_t *hashes,
    size_t n_hashes,
    uint32_t w,
    uint32_t *out_hash) {
    if (w == 0 || n_hashes < (size_t)w) {
        return 0;
    }
    if (w == 1) {
        memcpy(out_hash, hashes, n_hashes * sizeof(uint32_t));
        return n_hashes;
    }

    size_t w_sz = (size_t)w;
    uint32_t stack_suf_h[256];
    uint32_t stack_suf_p[256];
    uint32_t *suf_h = stack_suf_h;
    uint32_t *suf_p = stack_suf_p;
    int heap_alloc = 0;
    if (w_sz > 256) {
        suf_h = (uint32_t *)malloc(w_sz * sizeof(uint32_t));
        suf_p = (uint32_t *)malloc(w_sz * sizeof(uint32_t));
        if (!suf_h || !suf_p) {
            free(suf_h);
            free(suf_p);
            return 0;
        }
        heap_alloc = 1;
    }

    size_t n_windows = n_hashes - w_sz + 1;
    uint32_t last_emitted = UINT32_MAX;
    size_t out_n = 0;

    for (size_t b_start = 0; b_start < n_windows; b_start += w_sz) {
        size_t b_end = b_start + w_sz;
        if (b_end > n_hashes) {
            b_end = n_hashes;
        }
        size_t b_len = b_end - b_start;

        uint32_t mh = hashes[b_end - 1];
        uint32_t mp = (uint32_t)(b_end - 1);
        suf_h[b_len - 1] = mh;
        suf_p[b_len - 1] = mp;
        for (size_t j = b_len - 1; j > 0; --j) {
            size_t idx = b_start + j - 1;
            uint32_t h = hashes[idx];
            if (h < mh) {
                mh = h;
                mp = (uint32_t)idx;
            }
            suf_h[j - 1] = mh;
            suf_p[j - 1] = mp;
        }

        {
            uint32_t min_p = suf_p[0];
            if (min_p != last_emitted) {
                last_emitted = min_p;
                out_hash[out_n++] = suf_h[0];
            }
        }

        size_t i_lim = b_start + w_sz;
        if (i_lim > n_windows) {
            i_lim = n_windows;
        }
        if (b_start + 1 < i_lim) {
            uint32_t pre_h = hashes[b_end];
            uint32_t pre_p = (uint32_t)b_end;
            for (size_t j = 1; b_start + j < i_lim; ++j) {
                if (j > 1) {
                    size_t r_idx = b_end + j - 1;
                    uint32_t rh = hashes[r_idx];
                    if (rh <= pre_h) {
                        pre_h = rh;
                        pre_p = (uint32_t)r_idx;
                    }
                }
                uint32_t sh = suf_h[j];
                uint32_t sp = suf_p[j];
                uint32_t min_h = (pre_h <= sh) ? pre_h : sh;
                uint32_t min_p = (pre_h <= sh) ? pre_p : sp;
                if (min_p != last_emitted) {
                    last_emitted = min_p;
                    out_hash[out_n++] = min_h;
                }
            }
        }
    }

    if (heap_alloc) {
        free(suf_h);
        free(suf_p);
    }
    return out_n;
}
