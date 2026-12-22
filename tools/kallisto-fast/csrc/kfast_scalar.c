#include "kfast_simd.h"

static inline uint8_t encode_one(uint8_t c) {
    uint8_t u = c & (uint8_t)~0x20u;
    if (u == 'A') return 0;
    if (u == 'C') return 1;
    if (u == 'G') return 2;
    if (u == 'T' || u == 'U') return 3;
    return 0xFFu;
}

size_t kfast_encode_2bit_scalar(const uint8_t *seq, uint8_t *out, size_t len) {
    size_t invalid = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t v = encode_one(seq[i]);
        out[i] = v;
        invalid += (size_t)(v == 0xFFu);
    }
    return invalid;
}

size_t kfast_extract_kmers_scalar(const uint8_t *enc, size_t len, uint32_t k,
                                  uint64_t *out_canon, uint8_t *out_sense) {
    if (len < (size_t)k || k == 0 || k > 31) {
        return 0;
    }
    const uint64_t mask = (1ULL << (2u * k)) - 1ULL;
    const uint32_t rev_shift = 2u * (k - 1u);
    uint64_t fwd = 0;
    uint64_t rev = 0;
    uint32_t valid_run = 0;
    const size_t n_out = len - (size_t)k + 1u;

    for (size_t i = 0; i < len; ++i) {
        uint8_t b = enc[i];
        if (b < 4u) {
            fwd = ((fwd << 2u) | (uint64_t)b) & mask;
            rev = (rev >> 2u) | ((uint64_t)(b ^ 3u) << rev_shift);
            valid_run++;
        } else {
            fwd = 0;
            rev = 0;
            valid_run = 0;
        }
        if (i + 1u >= (size_t)k) {
            size_t pos = i + 1u - (size_t)k;
            if (valid_run >= k) {
                if (fwd <= rev) {
                    out_canon[pos] = fwd;
                    out_sense[pos] = 1u;
                } else {
                    out_canon[pos] = rev;
                    out_sense[pos] = 0u;
                }
            } else {
                out_canon[pos] = KFAST_EMPTY_KEY;
                out_sense[pos] = 0u;
            }
        }
    }
    return n_out;
}

static inline void probe_one(const KfastSlot *table, uint64_t cap,
                             uint64_t key, uint64_t slot,
                             uint32_t *out_c, uint32_t *out_ps) {
    if (key == KFAST_EMPTY_KEY || cap == 0) {
        *out_c = KFAST_MISS_CONTIG;
        *out_ps = 0;
        return;
    }
    for (;;) {
        uint64_t k = table[slot].key;
        if (k == key) {
            *out_c = table[slot].contig_id;
            *out_ps = table[slot].pos_and_sense;
            return;
        }
        if (k == KFAST_EMPTY_KEY) {
            *out_c = KFAST_MISS_CONTIG;
            *out_ps = 0;
            return;
        }
        slot++;
        if (slot == cap) slot = 0;
    }
}

void kfast_probe_batch_scalar(const KfastSlot *table, uint64_t cap,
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
    uint64_t slots[CHUNK];
    size_t i = 0;
    while (i < n) {
        size_t m = n - i;
        if (m > CHUNK) m = CHUNK;
        for (size_t j = 0; j < m; ++j) {
            uint64_t k = kmers[i + j];
            if (k != KFAST_EMPTY_KEY) {
                uint64_t s = kfast_fast_range(kfast_hash64(k), cap);
                slots[j] = s;
                __builtin_prefetch(&table[s], 0, 1);
            } else {
                slots[j] = 0;
            }
        }
        for (size_t j = 0; j < m; ++j) {
            probe_one(table, cap, kmers[i + j], slots[j],
                      &out_contig[i + j], &out_pos_sense[i + j]);
        }
        i += m;
    }
}

static size_t gallop_search(const uint32_t *arr, size_t lo, size_t hi, uint32_t target) {
    size_t step = 1;
    while (lo + step < hi && arr[lo + step] < target) {
        lo += step;
        step <<= 1;
    }
    size_t right = lo + step;
    if (right > hi) right = hi;
    while (lo < right) {
        size_t mid = lo + ((right - lo) >> 1);
        if (arr[mid] < target) {
            lo = mid + 1;
        } else {
            right = mid;
        }
    }
    return lo;
}

size_t kfast_intersect_u32_scalar(const uint32_t *a, size_t na,
                                  const uint32_t *b, size_t nb,
                                  uint32_t *out) {
    if (na == 0 || nb == 0) return 0;
    if (na > nb) {
        const uint32_t *tp = a; a = b; b = tp;
        size_t tn = na; na = nb; nb = tn;
    }
    size_t cnt = 0;
    if (nb >= na * 8u) {
        size_t j = 0;
        for (size_t i = 0; i < na && j < nb; ++i) {
            uint32_t va = a[i];
            if (b[j] < va) {
                j = gallop_search(b, j, nb, va);
            }
            if (j < nb && b[j] == va) {
                out[cnt++] = va;
                j++;
            }
        }
        return cnt;
    }
    size_t i = 0, j = 0;
    while (i < na && j < nb) {
        uint32_t va = a[i];
        uint32_t vb = b[j];
        if (va == vb) {
            out[cnt++] = va;
            i++;
            j++;
        } else if (va < vb) {
            i++;
        } else {
            j++;
        }
    }
    return cnt;
}
