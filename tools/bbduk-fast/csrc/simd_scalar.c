#include "simd_kernels.h"

#include <stdint.h>
#include <stddef.h>

static const uint8_t BASE_TO_NUM0[256] = {
    ['A'] = 0, ['a'] = 0,
    ['C'] = 1, ['c'] = 1,
    ['G'] = 2, ['g'] = 2,
    ['T'] = 3, ['t'] = 3,
    ['U'] = 3, ['u'] = 3
};

static const uint8_t BASE_TO_COMP0[256] = {
    ['A'] = 3, ['a'] = 3,
    ['C'] = 2, ['c'] = 2,
    ['G'] = 1, ['g'] = 1,
    ['T'] = 0, ['t'] = 0,
    ['U'] = 0, ['u'] = 0
};

static const uint8_t IS_DEFINED[256] = {
    ['A'] = 1, ['a'] = 1,
    ['C'] = 1, ['c'] = 1,
    ['G'] = 1, ['g'] = 1,
    ['T'] = 1, ['t'] = 1,
    ['U'] = 1, ['u'] = 1
};

static inline uint8_t comp_char_scalar(uint8_t b) {
    switch (b) {
        case 'A': return 'T';
        case 'T': case 'U': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'a': return 't';
        case 't': case 'u': return 'a';
        case 'c': return 'g';
        case 'g': return 'c';
        case 'N': return 'N';
        case 'n': return 'n';
        case 'R': return 'Y'; case 'Y': return 'R';
        case 'S': return 'S'; case 'W': return 'W';
        case 'K': return 'M'; case 'M': return 'K';
        case 'B': return 'V'; case 'V': return 'B';
        case 'D': return 'H'; case 'H': return 'D';
        case 'r': return 'y'; case 'y': return 'r';
        case 's': return 's'; case 'w': return 'w';
        case 'k': return 'm'; case 'm': return 'k';
        case 'b': return 'v'; case 'v': return 'b';
        case 'd': return 'h'; case 'h': return 'd';
        default: return 'N';
    }
}

static inline uint64_t bbduk_mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    return x ^ (x >> 27);
}

static inline uint32_t bbduk_table_lookup(const BbdukKmerTableView *tbl, uint64_t key, uint64_t h) {
    const uint64_t bmask = (1ULL << ((h >> 32) & 63U))
                         | (1ULL << ((h >> 38) & 63U))
                         | (1ULL << ((h >> 44) & 63U))
                         | (1ULL << ((h >> 50) & 63U));
    if ((tbl->bloom[h & tbl->bloom_mask] & bmask) != bmask) {
        return 0;
    }
    uint64_t idx = h & tbl->table_mask;
    for (;;) {
        uint64_t k = tbl->keys[idx];
        if (k == key) {
            return tbl->vals[idx];
        }
        if (k == UINT64_MAX) {
            return 0;
        }
        idx = (idx + 1ULL) & tbl->table_mask;
    }
}

void bbduk_validate_and_clamp_scalar(
    uint8_t *bases,
    uint8_t *quals,
    size_t len,
    uint8_t qin_offset,
    uint8_t change_quality,
    uint8_t min_q,
    uint8_t max_q,
    uint8_t to_upper
) {
    if (to_upper) {
        for (size_t i = 0; i < len; i++) {
            uint8_t b = bases[i];
            if (b >= 'a' && b <= 'z') {
                bases[i] = (uint8_t)(b - 32);
            }
        }
    }
    if (!quals) {
        return;
    }
    if (change_quality) {
        for (size_t i = 0; i < len; i++) {
            uint8_t b = bases[i];
            uint8_t raw = quals[i];
            uint8_t q = raw >= qin_offset ? (uint8_t)(raw - qin_offset) : 0;
            if (IS_DEFINED[b]) {
                if (q < min_q) q = min_q;
                else if (q > max_q) q = max_q;
                quals[i] = q;
            } else {
                quals[i] = 0;
            }
        }
    } else {
        for (size_t i = 0; i < len; i++) {
            uint8_t raw = quals[i];
            uint8_t q = raw >= qin_offset ? (uint8_t)(raw - qin_offset) : 0;
            if (q > 93) q = 93;
            quals[i] = q;
        }
    }
}

uint64_t bbduk_mott_trim_scalar(
    const uint8_t *bases,
    const uint8_t *quals,
    size_t len,
    const float *prob_error,
    float avg_error_rate,
    float nprob,
    uint8_t fast_min_q
) {
    if (len == 0) return 0;
    if (fast_min_q > 0) {
        int all_good = 1;
        for (size_t i = 0; i < len; i++) {
            if (quals[i] < fast_min_q || bases[i] == 'N') {
                all_good = 0;
                break;
            }
        }
        if (all_good) return 0;
    }

    float max_score = 0.0f;
    float score = 0.0f;
    int64_t max_loc = -1;
    int64_t max_count = -1;
    int64_t count = 0;

    for (size_t i = 0; i < len; i++) {
        uint8_t b = bases[i];
        uint8_t q = quals[i];
        float pe = (b == 'N' || q < 1) ? nprob : prob_error[q < 128 ? q : 127];
        score = score + (avg_error_rate - pe);
        if (score > 0.0f) {
            count++;
            if (score > max_score || (score == max_score && count > max_count)) {
                max_score = score;
                max_count = count;
                max_loc = (int64_t)i;
            }
        } else {
            score = 0.0f;
            count = 0;
        }
    }

    uint32_t left, right;
    if (max_score > 0.0f) {
        left = (uint32_t)(max_loc - max_count + 1);
        right = (uint32_t)((int64_t)len - max_loc - 1);
    } else {
        left = 0;
        right = (uint32_t)len;
    }
    return ((uint64_t)left << 32) | (uint64_t)right;
}

void bbduk_revcomp_copy_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; i++) {
        dst[i] = comp_char_scalar(src[len - 1 - i]);
    }
}

void bbduk_count_overlap_scalar(
    const uint8_t *a,
    const uint8_t *b,
    size_t len,
    uint32_t *out_good,
    uint32_t *out_bad
) {
    uint32_t good = 0;
    uint32_t bad = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t ca = a[i];
        uint8_t cb = b[i];
        if (ca == cb) {
            if (ca != 'N') good++;
        } else {
            bad++;
        }
    }
    *out_good = good;
    *out_bad = bad;
}

static inline float lookup_095_scalar(const float *sum_095, size_t sum_095_len, uint32_t idx) {
    if (idx < sum_095_len) return sum_095[idx];
    float acc = sum_095[sum_095_len - 1];
    for (size_t i = sum_095_len; i <= idx; i++) acc += 0.95f;
    return acc;
}

static float find_best_ratio_scalar(
    const uint8_t *a,
    size_t alen,
    const uint8_t *b_rc,
    size_t blen,
    uint32_t min_overlap0,
    uint32_t min_overlap,
    uint32_t min_insert,
    float max_ratio,
    float offset,
    const float *sum_095,
    size_t sum_095_len
) {
    float best_ratio = max_ratio + 0.0001f;
    float halfmax = max_ratio * 0.5f;
    if (alen + blen < min_overlap) return best_ratio;
    size_t largest = alen + blen - min_overlap;
    size_t smallest = min_insert;
    if (largest < smallest) return best_ratio;

    for (size_t insert = largest;; insert--) {
        size_t istart = (insert <= blen) ? 0 : (insert - blen);
        size_t jstart = (insert >= blen) ? 0 : (blen - insert);
        size_t o1 = alen - istart;
        size_t o2 = blen - jstart;
        size_t olen = o1 < o2 ? o1 : o2;
        if (insert < olen) olen = insert;
        float badlimit = best_ratio * (float)olen;
        uint32_t good_i = 0, bad_i = 0;
        const uint8_t *pa = a + istart;
        const uint8_t *pb = b_rc + jstart;
        for (size_t i = 0; i < olen; i++) {
            uint8_t ca = pa[i], cb = pb[i];
            if (ca == cb) {
                if (ca != 'N') good_i++;
            } else {
                bad_i++;
                if (lookup_095_scalar(sum_095, sum_095_len, bad_i) > badlimit) break;
            }
        }
        float bad = lookup_095_scalar(sum_095, sum_095_len, bad_i);
        if (bad <= badlimit) {
            float good = lookup_095_scalar(sum_095, sum_095_len, good_i);
            if (bad == 0.0f && good > (float)min_overlap0 && good < (float)min_overlap) {
                return 100.0f;
            }
            float ratio = (bad + offset) / (float)olen;
            if (ratio < best_ratio) {
                best_ratio = ratio;
                if (good >= (float)min_overlap && ratio < halfmax) return best_ratio;
            }
        }
        if (insert == smallest) break;
    }
    return best_ratio;
}

int32_t bbduk_mate_by_overlap_ratio_scalar(
    const uint8_t *a,
    size_t alen,
    const uint8_t *b_rc,
    size_t blen,
    const BbdukOverlapParams *p,
    const float *sum_095,
    size_t sum_095_len
) {
    size_t min_len = alen < blen ? alen : blen;
    if (min_len == 0) return -1;
    uint32_t min_overlap = p->min_overlap;
    if (p->min_overlap0 > min_overlap) min_overlap = p->min_overlap0;
    if (min_overlap < 4) min_overlap = 4;
    uint32_t min_overlap0 = p->min_overlap0;
    if (min_overlap0 < 4) min_overlap0 = 4;
    if (min_overlap0 > min_overlap) min_overlap0 = min_overlap;

    float x = find_best_ratio_scalar(a, alen, b_rc, blen, min_overlap0, min_overlap, p->min_insert, p->max_ratio, p->offset, sum_095, sum_095_len);
    if (x > p->max_ratio) return -1;
    float max_ratio = x < p->max_ratio ? x : p->max_ratio;
    float margin2 = (p->margin + p->offset) / (float)min_len;

    int32_t best_insert = -1;
    float best_ratio = 1.0f;
    int ambig = 0;
    float second_best_ratio = 1.0f;

    if (alen + blen < min_overlap0) return -1;
    size_t largest = alen + blen - min_overlap0;
    size_t smallest = p->min_insert0;
    if (largest < smallest) return -1;

    for (size_t insert = largest;; insert--) {
        size_t istart = (insert <= blen) ? 0 : (insert - blen);
        size_t jstart = (insert >= blen) ? 0 : (blen - insert);
        size_t o1 = alen - istart;
        size_t o2 = blen - jstart;
        size_t olen = o1 < o2 ? o1 : o2;
        if (insert < olen) olen = insert;
        float mr = best_ratio < max_ratio ? best_ratio : max_ratio;
        float badlimit = 1.2f * (mr * p->margin * (float)olen) + 1.0f;
        uint32_t good_i = 0, bad_i = 0;
        const uint8_t *pa = a + istart;
        const uint8_t *pb = b_rc + jstart;
        for (size_t i = 0; i < olen; i++) {
            uint8_t ca = pa[i], cb = pb[i];
            if (ca == cb) {
                if (ca != 'N') good_i++;
            } else {
                bad_i++;
                if (lookup_095_scalar(sum_095, sum_095_len, bad_i) > badlimit) break;
            }
        }
        float bad = lookup_095_scalar(sum_095, sum_095_len, bad_i);
        if (bad <= badlimit) {
            float good = lookup_095_scalar(sum_095, sum_095_len, good_i);
            if (bad == 0.0f && good > (float)min_overlap0 && good < (float)min_overlap) return -1;
            float ratio = (bad + p->offset) / (float)olen;
            if (ratio < best_ratio * p->margin) {
                ambig = (ratio * p->margin >= best_ratio || good < (float)min_overlap);
                if (ratio < best_ratio) {
                    second_best_ratio = best_ratio;
                    best_insert = (int32_t)insert;
                    best_ratio = ratio;
                } else if (ratio < second_best_ratio) {
                    second_best_ratio = ratio;
                }
                if ((ambig && best_ratio < margin2) || second_best_ratio < p->min_second_ratio) {
                    return -1;
                }
            }
        }
        if (insert == smallest) break;
    }
    if (second_best_ratio < p->min_second_ratio) ambig = 1;
    if (!ambig && best_ratio > max_ratio) best_insert = -1;
    if (best_insert < (int32_t)p->min_insert || ambig) return -1;
    return best_insert;
}

void bbduk_quals_to_ascii_scalar(
    const uint8_t *quals,
    uint8_t *dst,
    size_t len,
    uint8_t qout_offset
) {
    for (size_t i = 0; i < len; i++) {
        dst[i] = (uint8_t)(quals[i] + qout_offset);
    }
}

uint32_t bbduk_count_ns_scalar(const uint8_t *bases, size_t len) {
    uint32_t n = 0;
    for (size_t i = 0; i < len; i++) {
        if (!IS_DEFINED[bases[i]]) n++;
    }
    return n;
}

uint8_t bbduk_min_qual_scalar(const uint8_t *quals, size_t len) {
    uint8_t m = 127;
    for (size_t i = 0; i < len; i++) {
        if (quals[i] < m) m = quals[i];
    }
    return m;
}

BbdukKtrimScanResult bbduk_ktrim_scan_scalar(
    const uint8_t *bases,
    size_t start,
    size_t stop,
    uint8_t early_exit_first,
    const BbdukKmerTableView *tbl
) {
    BbdukKtrimScanResult res;
    res.found = 0;
    res.first_id = 0;
    res.min_loc = 999999999;
    res.max_loc = -1;

    const uint64_t mask = tbl->mask;
    const uint64_t middle_mask = tbl->middle_mask;
    const uint64_t kmask = tbl->kmask;
    const uint32_t shift2 = tbl->shift2;
    const uint32_t k = tbl->k;
    const uint32_t minlen = tbl->minlen;
    const uint32_t minlen2 = tbl->minlen2;
    const uint32_t qskip = tbl->qskip;
    const uint8_t rcomp = tbl->rcomp;
    const uint8_t forbid_ns = tbl->forbid_ns;
    const uint8_t speed = tbl->speed;

    uint64_t kmer = 0;
    uint64_t rkmer = 0;
    uint32_t len = 0;

    enum { BATCH = 64 };
    uint64_t b_keys[BATCH];
    uint64_t b_hash[BATCH];
    uint32_t b_pos[BATCH];
    uint32_t b_cnt = 0;

    for (size_t i = start; i < stop; i++) {
        uint8_t b = bases[i];
        uint64_t x = BASE_TO_NUM0[b];
        uint64_t x2 = BASE_TO_COMP0[b];
        kmer = ((kmer << 2) | x) & mask;
        rkmer = ((rkmer >> 2) | (x2 << shift2)) & mask;
        if (forbid_ns && !IS_DEFINED[b]) {
            len = 0;
            rkmer = 0;
        } else {
            len++;
        }
        if (len >= minlen2 && i >= minlen) {
            if (qskip > 1 && (i % qskip != 0)) continue;
            uint64_t val = (rcomp && rkmer > kmer) ? rkmer : kmer;
            uint64_t key = (val & middle_mask) | kmask;
            if (speed > 0 && ((key & 0x7fffffffffffffffULL) % 17ULL) < speed) continue;
            uint64_t h = bbduk_mix64(key);
            __builtin_prefetch(&tbl->bloom[h & tbl->bloom_mask], 0, 1);
            b_keys[b_cnt] = key;
            b_hash[b_cnt] = h;
            b_pos[b_cnt] = (uint32_t)i;
            b_cnt++;
            if (b_cnt == BATCH) {
                for (uint32_t j = 0; j < BATCH; j++) {
                    uint32_t id = bbduk_table_lookup(tbl, b_keys[j], b_hash[j]);
                    if (id > 0) {
                        if (res.first_id == 0) res.first_id = id;
                        int32_t loc = (int32_t)b_pos[j] - (int32_t)k + 1;
                        if (loc < res.min_loc) res.min_loc = loc;
                        res.max_loc = (int32_t)b_pos[j];
                        res.found++;
                        if (early_exit_first) return res;
                    }
                }
                b_cnt = 0;
            }
        }
    }
    for (uint32_t j = 0; j < b_cnt; j++) {
        uint32_t id = bbduk_table_lookup(tbl, b_keys[j], b_hash[j]);
        if (id > 0) {
            if (res.first_id == 0) res.first_id = id;
            int32_t loc = (int32_t)b_pos[j] - (int32_t)k + 1;
            if (loc < res.min_loc) res.min_loc = loc;
            res.max_loc = (int32_t)b_pos[j];
            res.found++;
            if (early_exit_first) return res;
        }
    }
    return res;
}

BbdukKfilterScanResult bbduk_kfilter_scan_scalar(
    const uint8_t *bases,
    size_t start,
    size_t stop,
    uint32_t max_bad_kmers,
    const BbdukKmerTableView *tbl
) {
    BbdukKfilterScanResult res;
    res.found = 0;
    res.trigger_id = 0;

    const uint64_t mask = tbl->mask;
    const uint64_t middle_mask = tbl->middle_mask;
    const uint64_t kmask = tbl->kmask;
    const uint32_t shift2 = tbl->shift2;
    const uint32_t minlen = tbl->minlen;
    const uint32_t minlen2 = tbl->minlen2;
    const uint32_t qskip = tbl->qskip;
    const uint8_t rcomp = tbl->rcomp;
    const uint8_t forbid_ns = tbl->forbid_ns;
    const uint8_t speed = tbl->speed;

    uint64_t kmer = 0;
    uint64_t rkmer = 0;
    uint32_t len = 0;

    enum { BATCH = 32 };
    uint64_t b_keys[BATCH];
    uint64_t b_hash[BATCH];
    uint32_t b_cnt = 0;

    for (size_t i = start; i < stop; i++) {
        uint8_t b = bases[i];
        uint64_t x = BASE_TO_NUM0[b];
        uint64_t x2 = BASE_TO_COMP0[b];
        kmer = ((kmer << 2) | x) & mask;
        rkmer = ((rkmer >> 2) | (x2 << shift2)) & mask;
        if (forbid_ns && !IS_DEFINED[b]) {
            len = 0;
            rkmer = 0;
        } else {
            len++;
        }
        if (len >= minlen2 && i >= minlen) {
            if (qskip > 1 && (i % qskip != 0)) continue;
            uint64_t val = (rcomp && rkmer > kmer) ? rkmer : kmer;
            uint64_t key = (val & middle_mask) | kmask;
            if (speed > 0 && ((key & 0x7fffffffffffffffULL) % 17ULL) < speed) continue;
            uint64_t h = bbduk_mix64(key);
            __builtin_prefetch(&tbl->bloom[h & tbl->bloom_mask], 0, 1);
            b_keys[b_cnt] = key;
            b_hash[b_cnt] = h;
            b_cnt++;
            if (b_cnt == BATCH) {
                for (uint32_t j = 0; j < BATCH; j++) {
                    uint32_t id = bbduk_table_lookup(tbl, b_keys[j], b_hash[j]);
                    if (id > 0) {
                        if (res.found == max_bad_kmers) {
                            res.trigger_id = id;
                            res.found++;
                            return res;
                        }
                        res.found++;
                    }
                }
                b_cnt = 0;
            }
        }
    }
    for (uint32_t j = 0; j < b_cnt; j++) {
        uint32_t id = bbduk_table_lookup(tbl, b_keys[j], b_hash[j]);
        if (id > 0) {
            if (res.found == max_bad_kmers) {
                res.trigger_id = id;
                res.found++;
                return res;
            }
            res.found++;
        }
    }
    return res;
}
