// Banded global DP of CD-HIT's local_band_align, computed along anti-diagonals with
// AVX-512 (16 x i32 / 8 x i64) or AVX2 (8 x i32 / 4 x i64) lanes. Bit-identical to the
// scalar recurrence: same scores, same back pointers (diag, then left if strictly better,
// then top if strictly better), same gap-open/extension rule driven by the neighbour's
// back pointer.
//
// When all matrix/gap entries are exact multiples of MAX_SEQ (655360), no edge penalty
// wraps 32-bit int in upstream, and the rescaled score cannot overflow int32_t, we run the
// order-isomorphic i32 kernel (2x SIMD lanes, half score bandwidth). Otherwise we fall
// back to the exact i64 kernel.
//
// Storage is anti-diagonal major: cell (i, j1) with j1 = j - i - band_left lives at
//   e = 2 * i + j1, slot = j1 >> 1, index = e * H + slot, H = band_width / 2 + 1 + slack.
// For cell (e, s): diag = (e - 2, s); left = (e - 1, s - 1 + (e & 1)); top = (e - 1, s + (e & 1)).
#include <stdint.h>
#include <string.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define BK_NONE 0
#define BK_LEFT 1
#define BK_TOP 2
#define BK_DIAG 3
#define MAX_SEQ_SCALE 655360

typedef struct {
    const uint8_t* s1;
    const uint8_t* s2;
    int len1, len2;
    const int32_t* mat;  // 23 x 23
    int64_t gap, ext;
    int band_left, band_right, band_center;
    int64_t* score;  // (2 * len1 + bw + 3) * H
    uint8_t* back;
    int H;
} Dp;

typedef struct {
    const uint8_t* s1;
    const uint8_t* s2;
    int len1, len2;
    const int32_t* mat;  // 23 x 23 rescaled by S
    int32_t gap, ext;
    int band_left, band_right, band_center;
    int32_t* score;  // (2 * len1 + bw + 3) * H
    uint8_t* back;
    int H;
} Dp32;

static inline size_t at(const Dp* d, int i, int j1) { return (size_t)(2 * i + j1) * d->H + (j1 >> 1); }
static inline size_t at32(const Dp32* d, int i, int j1) { return (size_t)(2 * i + j1) * d->H + (j1 >> 1); }

// Valid DP cells on anti-diagonal e: slots s with j1 = 2s + (e&1), i = (e - j1) / 2,
// 1 <= i <= len1, 1 <= j <= len2, 0 <= j1 <= bw.
static inline void slot_range_impl(int len1, int len2, int bl, int e, int bw, int* lo, int* hi) {
    const int p = e & 1;
    int j1lo = p, j1hi = bw - ((bw - p) & 1);
    int a = e - 2 * len1;
    if (a > j1lo) j1lo = a + ((a - p) & 1);
    if (e - 2 < j1hi) j1hi = e - 2;
    int b = 2 * (1 - bl) - e;
    if (b > j1lo) j1lo = b + ((b - p) & 1);
    int c = 2 * (len2 - bl) - e;
    if (c < j1hi) j1hi = c - ((c - p) & 1);
    *lo = j1lo >> 1;
    *hi = j1hi < j1lo ? (j1lo >> 1) - 1 : (j1hi >> 1);
}

static inline void slot_range(const Dp* d, int e, int bw, int* lo, int* hi) {
    slot_range_impl(d->len1, d->len2, d->band_left, e, bw, lo, hi);
}

static inline void slot_range32(const Dp32* d, int e, int bw, int* lo, int* hi) {
    slot_range_impl(d->len1, d->len2, d->band_left, e, bw, lo, hi);
}

// =========================================================================
// Fast rescaled i32 anti-diagonal DP kernels (16 x i32 AVX-512, 8 x i32 AVX2)
// =========================================================================

static void init_edges_32(const Dp32* d) {
    const int bl = d->band_left, br = d->band_right;
    if (bl < 0) {
        int tband = br < 0 ? br : 0;
        for (int k = bl; k <= tband; k++) {
            int i = -k, j1 = k - bl;
            d->score[at32(d, i, j1)] = d->ext * i;
            d->back[at32(d, i, j1)] = BK_TOP;
        }
        d->back[at32(d, -tband, tband - bl)] = BK_NONE;
    }
    if (br >= 0) {
        int tband = bl > 0 ? bl : 0;
        for (int j = tband; j <= br; j++) {
            int j1 = j - bl;
            d->score[at32(d, 0, j1)] = d->ext * j;
            d->back[at32(d, 0, j1)] = BK_LEFT;
        }
        d->back[at32(d, 0, tband - bl)] = BK_NONE;
    }
}

static void cell_scalar_32(const Dp32* d, int e, int s, int bw, int max_diag) {
    const int p = e & 1;
    const int j1 = 2 * s + p, i = (e - j1) >> 1, j = j1 + i + d->band_left;
    const size_t H = d->H, idx = (size_t)e * H + s;
    int32_t sij = d->mat[d->s1[i - 1] * 23 + d->s2[j - 1]];
    int x = j1 - max_diag;
    if (x < 0) x = -x;
    if (sij > 0) sij += 4 - (x & 3);
    int32_t best = d->score[idx - 2 * H] + sij;
    uint8_t bk = BK_DIAG;
    const int32_t gap0 = (i == d->len1 || j == d->len2) ? d->ext : d->gap;
    if (j1 > 0) {
        size_t li = idx - H - 1 + p;
        int32_t gp = d->back[li] == BK_LEFT ? d->ext : gap0;
        int32_t v = d->score[li] + gp;
        if (v > best) {
            best = v;
            bk = BK_LEFT;
        }
    }
    if (j1 + 1 < bw) {
        size_t ti = idx - H + p;
        int32_t gp = d->back[ti] == BK_TOP ? d->ext : gap0;
        int32_t v = d->score[ti] + gp;
        if (v > best) {
            best = v;
            bk = BK_TOP;
        }
    }
    d->score[idx] = best;
    d->back[idx] = bk;
}

#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) static void fill_avx512_32(const Dp32* d, const uint8_t* s1r,
                                                                                       int bw, int max_diag) {
    const int H = d->H, emax = 2 * d->len1 + bw;
    const __m512i ext = _mm512_set1_epi32(d->ext), gap = _mm512_set1_epi32(d->gap);
    const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i four = _mm512_set1_epi32(4), three = _mm512_set1_epi32(3), zero = _mm512_setzero_si512();
    const __m512i v23 = _mm512_set1_epi32(23);
    const __m512i vbkl = _mm512_set1_epi32(BK_LEFT), vbkt = _mm512_set1_epi32(BK_TOP);
    const __m512i vdiag = _mm512_set1_epi32(BK_DIAG);
    const __m512i vlen1 = _mm512_set1_epi32(d->len1), vlen2 = _mm512_set1_epi32(d->len2);
    const __m512i vmax_diag = _mm512_set1_epi32(max_diag), vbw1 = _mm512_set1_epi32(bw - 1);
    for (int e = 2; e <= emax; e++) {
        int lo, hi;
        slot_range32(d, e, bw, &lo, &hi);
        if (hi < lo) continue;
        const int p = e & 1;
        const size_t base = (size_t)e * H;
        const __m512i vp = _mm512_set1_epi32(p);
        int s = lo;
        for (; s + 16 <= hi + 1; s += 16) {
            const __m512i vs = _mm512_add_epi32(_mm512_set1_epi32(s), lane);
            const __m512i j1 = _mm512_add_epi32(_mm512_add_epi32(vs, vs), vp);
            const int i0 = (e - (2 * s + p)) >> 1;
            const int jj0 = ((e + 2 * s + p) >> 1) + d->band_left;
            const __m512i vi = _mm512_sub_epi32(_mm512_set1_epi32(i0), lane);
            const __m512i vj = _mm512_add_epi32(_mm512_set1_epi32(jj0), lane);
            const __m128i a8 = _mm_loadu_si128((const __m128i*)(s1r + (d->len1 - i0)));
            const __m128i b8 = _mm_loadu_si128((const __m128i*)(d->s2 + (jj0 - 1)));
            const __m512i a = _mm512_cvtepu8_epi32(a8), b = _mm512_cvtepu8_epi32(b8);
            const __m512i mi = _mm512_add_epi32(_mm512_mullo_epi32(a, v23), b);
            __m512i sij = _mm512_i32gather_epi32(mi, d->mat, 4);
            __m512i x = _mm512_abs_epi32(_mm512_sub_epi32(j1, vmax_diag));
            __m512i extra = _mm512_sub_epi32(four, _mm512_and_si512(x, three));
            sij = _mm512_mask_add_epi32(sij, _mm512_cmpgt_epi32_mask(sij, zero), sij, extra);
            const size_t idx = base + s;
            __m512i best = _mm512_add_epi32(_mm512_loadu_si512(d->score + idx - 2 * H), sij);
            __m512i bk = vdiag;
            const __mmask16 edge = _mm512_cmpeq_epi32_mask(vi, vlen1) | _mm512_cmpeq_epi32_mask(vj, vlen2);
            const __m512i gap0 = _mm512_mask_blend_epi32(edge, gap, ext);
            {
                const size_t li = idx - H - 1 + p;
                const __m512i ls = _mm512_loadu_si512(d->score + li);
                const __m512i lb = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(d->back + li)));
                const __m512i gp = _mm512_mask_blend_epi32(_mm512_cmpeq_epi32_mask(lb, vbkl), gap0, ext);
                const __m512i v = _mm512_add_epi32(ls, gp);
                const __mmask16 ok = _mm512_cmpgt_epi32_mask(j1, zero) & _mm512_cmpgt_epi32_mask(v, best);
                best = _mm512_mask_blend_epi32(ok, best, v);
                bk = _mm512_mask_blend_epi32(ok, bk, vbkl);
            }
            {
                const size_t ti = idx - H + p;
                const __m512i ts = _mm512_loadu_si512(d->score + ti);
                const __m512i tb = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(d->back + ti)));
                const __m512i gp = _mm512_mask_blend_epi32(_mm512_cmpeq_epi32_mask(tb, vbkt), gap0, ext);
                const __m512i v = _mm512_add_epi32(ts, gp);
                const __mmask16 ok = _mm512_cmpgt_epi32_mask(vbw1, j1) & _mm512_cmpgt_epi32_mask(v, best);
                best = _mm512_mask_blend_epi32(ok, best, v);
                bk = _mm512_mask_blend_epi32(ok, bk, vbkt);
            }
            _mm512_storeu_si512(d->score + idx, best);
            _mm_storeu_si128((__m128i*)(d->back + idx), _mm512_cvtepi32_epi8(bk));
        }
        for (; s <= hi; s++) cell_scalar_32(d, e, s, bw, max_diag);
    }
}

__attribute__((target("avx2"))) static void fill_avx2_32(const Dp32* d, const uint8_t* s1r, int bw, int max_diag) {
    const int H = d->H, emax = 2 * d->len1 + bw;
    const __m256i ext = _mm256_set1_epi32(d->ext), gap = _mm256_set1_epi32(d->gap);
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i four = _mm256_set1_epi32(4), three = _mm256_set1_epi32(3), zero = _mm256_setzero_si256();
    const __m256i vbkl = _mm256_set1_epi32(BK_LEFT), vbkt = _mm256_set1_epi32(BK_TOP);
    const __m256i vdiag = _mm256_set1_epi32(BK_DIAG);
    const __m256i vlen1 = _mm256_set1_epi32(d->len1), vlen2 = _mm256_set1_epi32(d->len2);
    const __m256i vmax_diag = _mm256_set1_epi32(max_diag), vbw1 = _mm256_set1_epi32(bw - 1);
    const __m256i sh_mask = _mm256_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                             0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    for (int e = 2; e <= emax; e++) {
        int lo, hi;
        slot_range32(d, e, bw, &lo, &hi);
        if (hi < lo) continue;
        const int p = e & 1;
        const size_t base = (size_t)e * H;
        const __m256i vp = _mm256_set1_epi32(p);
        int s = lo;
        for (; s + 8 <= hi + 1; s += 8) {
            const __m256i vs = _mm256_add_epi32(_mm256_set1_epi32(s), lane);
            const __m256i j1 = _mm256_add_epi32(_mm256_add_epi32(vs, vs), vp);
            const int i0 = (e - (2 * s + p)) >> 1;
            const int jj0 = ((e + 2 * s + p) >> 1) + d->band_left;
            const __m256i vi = _mm256_sub_epi32(_mm256_set1_epi32(i0), lane);
            const __m256i vj = _mm256_add_epi32(_mm256_set1_epi32(jj0), lane);
            const uint8_t* ap = s1r + (d->len1 - i0);
            const uint8_t* bp = d->s2 + (jj0 - 1);
            const __m256i mi = _mm256_setr_epi32(ap[0] * 23 + bp[0], ap[1] * 23 + bp[1], ap[2] * 23 + bp[2],
                                                ap[3] * 23 + bp[3], ap[4] * 23 + bp[4], ap[5] * 23 + bp[5],
                                                ap[6] * 23 + bp[6], ap[7] * 23 + bp[7]);
            __m256i sij = _mm256_i32gather_epi32(d->mat, mi, 4);
            __m256i x = _mm256_abs_epi32(_mm256_sub_epi32(j1, vmax_diag));
            const __m256i extra = _mm256_sub_epi32(four, _mm256_and_si256(x, three));
            sij = _mm256_blendv_epi8(sij, _mm256_add_epi32(sij, extra), _mm256_cmpgt_epi32(sij, zero));
            const size_t idx = base + s;
            __m256i best = _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(d->score + idx - 2 * H)), sij);
            __m256i bk = vdiag;
            const __m256i edge = _mm256_or_si256(_mm256_cmpeq_epi32(vi, vlen1), _mm256_cmpeq_epi32(vj, vlen2));
            const __m256i gap0 = _mm256_blendv_epi8(gap, ext, edge);
            {
                const size_t li = idx - H - 1 + p;
                const __m256i ls = _mm256_loadu_si256((const __m256i*)(d->score + li));
                const __m256i lb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(d->back + li)));
                const __m256i gp = _mm256_blendv_epi8(gap0, ext, _mm256_cmpeq_epi32(lb, vbkl));
                const __m256i v = _mm256_add_epi32(ls, gp);
                const __m256i ok = _mm256_and_si256(_mm256_cmpgt_epi32(j1, zero), _mm256_cmpgt_epi32(v, best));
                best = _mm256_blendv_epi8(best, v, ok);
                bk = _mm256_blendv_epi8(bk, vbkl, ok);
            }
            {
                const size_t ti = idx - H + p;
                const __m256i ts = _mm256_loadu_si256((const __m256i*)(d->score + ti));
                const __m256i tb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(d->back + ti)));
                const __m256i gp = _mm256_blendv_epi8(gap0, ext, _mm256_cmpeq_epi32(tb, vbkt));
                const __m256i v = _mm256_add_epi32(ts, gp);
                const __m256i ok = _mm256_and_si256(_mm256_cmpgt_epi32(vbw1, j1), _mm256_cmpgt_epi32(v, best));
                best = _mm256_blendv_epi8(best, v, ok);
                bk = _mm256_blendv_epi8(bk, vbkt, ok);
            }
            _mm256_storeu_si256((__m256i*)(d->score + idx), best);
            const __m256i sh = _mm256_shuffle_epi8(bk, sh_mask);
            const uint32_t lo4 = (uint32_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(sh));
            const uint32_t hi4 = (uint32_t)_mm_cvtsi128_si32(_mm256_extracti128_si256(sh, 1));
            memcpy(d->back + idx, &lo4, 4);
            memcpy(d->back + idx + 4, &hi4, 4);
        }
        for (; s <= hi; s++) cell_scalar_32(d, e, s, bw, max_diag);
    }
}
#endif

static void fill_scalar_32(const Dp32* d, int bw, int max_diag) {
    const int emax = 2 * d->len1 + bw;
    for (int e = 2; e <= emax; e++) {
        int lo, hi;
        slot_range32(d, e, bw, &lo, &hi);
        for (int s = lo; s <= hi; s++) cell_scalar_32(d, e, s, bw, max_diag);
    }
}

// =========================================================================
// Exact i64 anti-diagonal DP kernels (fallback for extreme lengths / wraps)
// =========================================================================

// Initialise row 0 and column 0 exactly as upstream local_band_align does
// (32-bit int * int wrap before widening to int64_t).
static void init_edges(const Dp* d) {
    const int bl = d->band_left, br = d->band_right;
    const uint32_t ext32 = (uint32_t)(int32_t)d->ext;
    if (bl < 0) {
        int tband = br < 0 ? br : 0;
        for (int k = bl; k <= tband; k++) {
            int i = -k, j1 = k - bl;
            d->score[at(d, i, j1)] = (int64_t)(int32_t)(ext32 * (uint32_t)i);
            d->back[at(d, i, j1)] = BK_TOP;
        }
        d->back[at(d, -tband, tband - bl)] = BK_NONE;
    }
    if (br >= 0) {
        int tband = bl > 0 ? bl : 0;
        for (int j = tband; j <= br; j++) {
            int j1 = j - bl;
            d->score[at(d, 0, j1)] = (int64_t)(int32_t)(ext32 * (uint32_t)j);
            d->back[at(d, 0, j1)] = BK_LEFT;
        }
        d->back[at(d, 0, tband - bl)] = BK_NONE;
    }
}

static void cell_scalar(const Dp* d, int e, int s, int bw, int max_diag) {
    const int p = e & 1;
    const int j1 = 2 * s + p, i = (e - j1) >> 1, j = j1 + i + d->band_left;
    const size_t H = d->H, idx = (size_t)e * H + s;
    int32_t sij = d->mat[d->s1[i - 1] * 23 + d->s2[j - 1]];
    int x = j1 - max_diag;
    if (x < 0) x = -x;
    if (sij > 0) sij += 4 - (x & 3);
    int64_t best = d->score[idx - 2 * H] + sij;
    uint8_t bk = BK_DIAG;
    const int64_t gap0 = (i == d->len1 || j == d->len2) ? d->ext : d->gap;
    if (j1 > 0) {
        size_t li = idx - H - 1 + p;
        int64_t gp = d->back[li] == BK_LEFT ? d->ext : gap0;
        int64_t v = d->score[li] + gp;
        if (v > best) {
            best = v;
            bk = BK_LEFT;
        }
    }
    if (j1 + 1 < bw) {
        size_t ti = idx - H + p;
        int64_t gp = d->back[ti] == BK_TOP ? d->ext : gap0;
        int64_t v = d->score[ti] + gp;
        if (v > best) {
            best = v;
            bk = BK_TOP;
        }
    }
    d->score[idx] = best;
    d->back[idx] = bk;
}

#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) static void fill_avx512(const Dp* d, const uint8_t* s1r, int bw,
                                                                                    int max_diag) {
    const int H = d->H, emax = 2 * d->len1 + bw;
    const __m512i ext = _mm512_set1_epi64(d->ext), gap = _mm512_set1_epi64(d->gap);
    const __m512i lane = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i four = _mm512_set1_epi64(4), three = _mm512_set1_epi64(3), zero = _mm512_setzero_si512();
    const __m512i vbkl = _mm512_set1_epi64(BK_LEFT), vbkt = _mm512_set1_epi64(BK_TOP);
    for (int e = 2; e <= emax; e++) {
        int lo, hi;
        slot_range(d, e, bw, &lo, &hi);
        if (hi < lo) continue;
        const int p = e & 1;
        const size_t base = (size_t)e * H;
        int s = lo;
        for (; s + 8 <= hi + 1; s += 8) {
            const __m512i vs = _mm512_add_epi64(_mm512_set1_epi64(s), lane);
            const __m512i j1 = _mm512_add_epi64(_mm512_add_epi64(vs, vs), _mm512_set1_epi64(p));
            const __m512i vi = _mm512_srai_epi64(_mm512_sub_epi64(_mm512_set1_epi64(e), j1), 1);
            const __m512i vj = _mm512_add_epi64(_mm512_srai_epi64(_mm512_add_epi64(_mm512_set1_epi64(e), j1), 1),
                                                _mm512_set1_epi64(d->band_left));
            const int i0 = (e - (2 * s + p)) >> 1;
            const int jj0 = ((e + 2 * s + p) >> 1) + d->band_left;
            const __m128i a8 = _mm_loadl_epi64((const __m128i*)(s1r + (d->len1 - i0)));
            const __m128i b8 = _mm_loadl_epi64((const __m128i*)(d->s2 + (jj0 - 1)));
            const __m512i a = _mm512_cvtepu8_epi64(a8), b = _mm512_cvtepu8_epi64(b8);
            const __m512i mi = _mm512_add_epi64(_mm512_mullo_epi64(a, _mm512_set1_epi64(23)), b);
            __m512i sij = _mm512_cvtepi32_epi64(_mm512_i64gather_epi32(mi, d->mat, 4));
            __m512i x = _mm512_abs_epi64(_mm512_sub_epi64(j1, _mm512_set1_epi64(max_diag)));
            __m512i extra = _mm512_sub_epi64(four, _mm512_and_si512(x, three));
            sij = _mm512_mask_add_epi64(sij, _mm512_cmpgt_epi64_mask(sij, zero), sij, extra);
            const size_t idx = base + s;
            __m512i best = _mm512_add_epi64(_mm512_loadu_si512(d->score + idx - 2 * H), sij);
            __m512i bk = _mm512_set1_epi64(BK_DIAG);
            const __mmask8 edge = _mm512_cmpeq_epi64_mask(vi, _mm512_set1_epi64(d->len1)) |
                                  _mm512_cmpeq_epi64_mask(vj, _mm512_set1_epi64(d->len2));
            const __m512i gap0 = _mm512_mask_blend_epi64(edge, gap, ext);
            {
                const size_t li = idx - H - 1 + p;
                const __m512i ls = _mm512_loadu_si512(d->score + li);
                const __m512i lb = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(d->back + li)));
                const __m512i gp = _mm512_mask_blend_epi64(_mm512_cmpeq_epi64_mask(lb, vbkl), gap0, ext);
                const __m512i v = _mm512_add_epi64(ls, gp);
                const __mmask8 ok = _mm512_cmpgt_epi64_mask(j1, zero) & _mm512_cmpgt_epi64_mask(v, best);
                best = _mm512_mask_blend_epi64(ok, best, v);
                bk = _mm512_mask_blend_epi64(ok, bk, vbkl);
            }
            {
                const size_t ti = idx - H + p;
                const __m512i ts = _mm512_loadu_si512(d->score + ti);
                const __m512i tb = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(d->back + ti)));
                const __m512i gp = _mm512_mask_blend_epi64(_mm512_cmpeq_epi64_mask(tb, vbkt), gap0, ext);
                const __m512i v = _mm512_add_epi64(ts, gp);
                const __mmask8 ok =
                    _mm512_cmpgt_epi64_mask(_mm512_set1_epi64(bw - 1), j1) & _mm512_cmpgt_epi64_mask(v, best);
                best = _mm512_mask_blend_epi64(ok, best, v);
                bk = _mm512_mask_blend_epi64(ok, bk, vbkt);
            }
            _mm512_storeu_si512(d->score + idx, best);
            _mm_storel_epi64((__m128i*)(d->back + idx), _mm512_cvtepi64_epi8(bk));
        }
        for (; s <= hi; s++) cell_scalar(d, e, s, bw, max_diag);
    }
}

__attribute__((target("avx2"))) static void fill_avx2(const Dp* d, const uint8_t* s1r, int bw, int max_diag) {
    const int H = d->H, emax = 2 * d->len1 + bw;
    const __m256i ext = _mm256_set1_epi64x(d->ext), gap = _mm256_set1_epi64x(d->gap);
    const __m256i lane = _mm256_setr_epi64x(0, 1, 2, 3);
    const __m256i four = _mm256_set1_epi64x(4), three = _mm256_set1_epi64x(3), zero = _mm256_setzero_si256();
    const __m256i vbkl = _mm256_set1_epi64x(BK_LEFT), vbkt = _mm256_set1_epi64x(BK_TOP);
    for (int e = 2; e <= emax; e++) {
        int lo, hi;
        slot_range(d, e, bw, &lo, &hi);
        if (hi < lo) continue;
        const int p = e & 1;
        const size_t base = (size_t)e * H;
        int s = lo;
        for (; s + 4 <= hi + 1; s += 4) {
            const __m256i vs = _mm256_add_epi64(_mm256_set1_epi64x(s), lane);
            const __m256i j1 = _mm256_add_epi64(_mm256_add_epi64(vs, vs), _mm256_set1_epi64x(p));
            const int i0 = (e - (2 * s + p)) >> 1;
            const int jj0 = ((e + 2 * s + p) >> 1) + d->band_left;
            const __m256i vi = _mm256_sub_epi64(_mm256_set1_epi64x(i0), lane);
            const __m256i vj = _mm256_add_epi64(_mm256_set1_epi64x(jj0), lane);
            const uint8_t* ap = s1r + (d->len1 - i0);
            const uint8_t* bp = d->s2 + (jj0 - 1);
            const __m128i mi =
                _mm_setr_epi32(ap[0] * 23 + bp[0], ap[1] * 23 + bp[1], ap[2] * 23 + bp[2], ap[3] * 23 + bp[3]);
            __m256i sij = _mm256_cvtepi32_epi64(_mm_i32gather_epi32(d->mat, mi, 4));
            __m256i x = _mm256_sub_epi64(j1, _mm256_set1_epi64x(max_diag));
            const __m256i neg = _mm256_cmpgt_epi64(zero, x);
            x = _mm256_blendv_epi8(x, _mm256_sub_epi64(zero, x), neg);
            const __m256i extra = _mm256_sub_epi64(four, _mm256_and_si256(x, three));
            sij = _mm256_blendv_epi8(sij, _mm256_add_epi64(sij, extra), _mm256_cmpgt_epi64(sij, zero));
            const size_t idx = base + s;
            __m256i best = _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)(d->score + idx - 2 * H)), sij);
            __m256i bk = _mm256_set1_epi64x(BK_DIAG);
            const __m256i edge = _mm256_or_si256(_mm256_cmpeq_epi64(vi, _mm256_set1_epi64x(d->len1)),
                                                 _mm256_cmpeq_epi64(vj, _mm256_set1_epi64x(d->len2)));
            const __m256i gap0 = _mm256_blendv_epi8(gap, ext, edge);
            {
                const size_t li = idx - H - 1 + p;
                const __m256i ls = _mm256_loadu_si256((const __m256i*)(d->score + li));
                uint32_t lb4;
                memcpy(&lb4, d->back + li, 4);
                const __m256i lb = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128((int)lb4));
                const __m256i gp = _mm256_blendv_epi8(gap0, ext, _mm256_cmpeq_epi64(lb, vbkl));
                const __m256i v = _mm256_add_epi64(ls, gp);
                const __m256i ok = _mm256_and_si256(_mm256_cmpgt_epi64(j1, zero), _mm256_cmpgt_epi64(v, best));
                best = _mm256_blendv_epi8(best, v, ok);
                bk = _mm256_blendv_epi8(bk, vbkl, ok);
            }
            {
                const size_t ti = idx - H + p;
                const __m256i ts = _mm256_loadu_si256((const __m256i*)(d->score + ti));
                uint32_t tb4;
                memcpy(&tb4, d->back + ti, 4);
                const __m256i tb = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128((int)tb4));
                const __m256i gp = _mm256_blendv_epi8(gap0, ext, _mm256_cmpeq_epi64(tb, vbkt));
                const __m256i v = _mm256_add_epi64(ts, gp);
                const __m256i ok =
                    _mm256_and_si256(_mm256_cmpgt_epi64(_mm256_set1_epi64x(bw - 1), j1), _mm256_cmpgt_epi64(v, best));
                best = _mm256_blendv_epi8(best, v, ok);
                bk = _mm256_blendv_epi8(bk, vbkt, ok);
            }
            _mm256_storeu_si256((__m256i*)(d->score + idx), best);
            const __m256i sh = _mm256_shuffle_epi8(bk, _mm256_setr_epi8(0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                                                        -1, -1, 0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                                                        -1, -1, -1, -1, -1));
            const uint16_t lo2 = (uint16_t)_mm_extract_epi16(_mm256_castsi256_si128(sh), 0);
            const uint16_t hi2 = (uint16_t)_mm_extract_epi16(_mm256_extracti128_si256(sh, 1), 0);
            memcpy(d->back + idx, &lo2, 2);
            memcpy(d->back + idx + 2, &hi2, 2);
        }
        for (; s <= hi; s++) cell_scalar(d, e, s, bw, max_diag);
    }
}
#endif

static void fill_scalar(const Dp* d, int bw, int max_diag) {
    const int emax = 2 * d->len1 + bw;
    for (int e = 2; e <= emax; e++) {
        int lo, hi;
        slot_range(d, e, bw, &lo, &hi);
        for (int s = lo; s <= hi; s++) cell_scalar(d, e, s, bw, max_diag);
    }
}

typedef struct {
    int global_identity, is_est, unmatch_len;
    double short_unmatch_per, long_unmatch_per;
} AlnP;

// Generic traceback shared by i32 and i64 paths via `score32` (NULL means use `score64`).
static int finish_traceback(const uint8_t* s1, int len1, const uint8_t* s2, int len2, int band_left, int band_right,
                            const AlnP* p, int H, const int32_t* score32, const int64_t* score64, const uint8_t* back,
                            int32_t* out) {
    int i, j;
    if (len2 - band_left < len1) {
        i = len2 - band_left;
        j = len2;
    } else if (len1 + band_right < len2) {
        i = len1;
        j = len1 + band_right;
    } else {
        i = len1;
        j = len2;
    }
    int j1 = j - i - band_left;
    size_t idx0 = (size_t)(2 * i + j1) * H + (j1 >> 1);
    const int64_t best_score1 = score32 ? (int64_t)score32[idx0] : score64[idx0];
    uint8_t bk = back[idx0];
    int count = 0, count2 = 0, count3 = 0;
    int begin1 = 0, begin2 = 0, end1 = 0, end2 = 0;
    int gbegin1 = 0, gbegin2 = 0, gend1 = 0, gend2 = 0;
    int64_t smin = best_score1, smax = best_score1 - 1;
    int posmin = 0, posmax = 0, pos = 0, masked = 0;
    const int global = p->global_identity;
    while (bk != BK_NONE) {
        const size_t idx = (size_t)(2 * i + j1) * H + (j1 >> 1);
        const int64_t sc = score32 ? (int64_t)score32[idx] : score64[idx];
        if (bk == BK_TOP) {
            if (sc < smin) {
                count2 = 0;
                smin = sc;
                posmin = pos - 1;
                begin1 = i;
                begin2 = j;
            }
            i -= 1;
            j1 += 1;
        } else if (bk == BK_LEFT) {
            if (sc < smin) {
                count2 = 0;
                smin = sc;
                posmin = pos - 1;
                begin1 = i;
                begin2 = j;
            }
            j1 -= 1;
            j -= 1;
        } else if (bk == BK_DIAG) {
            if (global) {
                if (i == 1 || j == 1) {
                    gbegin1 = i - 1;
                    gbegin2 = j - 1;
                } else if (i == len1 || j == len2) {
                    gend1 = i - 1;
                    gend2 = j - 1;
                }
            }
            i -= 1;
            j -= 1;
            const uint8_t a = s1[i], b = s2[j];
            const int m = a == b;
            if (sc > smax) {
                count = 0;
                smax = sc;
                posmax = pos;
                end1 = i;
                end2 = j;
            }
            if (p->is_est && (a > 4 || b > 4)) {
                masked += 1;
            } else {
                count += m;
                count2 += m;
                count3 += m;
            }
            if (sc < smin) {
                const int mm = m == 0;
                count2 = 0;
                smin = sc;
                posmin = pos - mm;
                begin1 = i + mm;
                begin2 = j + mm;
            }
        }
        pos += 1;
        bk = back[(size_t)(2 * i + j1) * H + (j1 >> 1)];
    }
    const int iden_no = global ? count3 : count - count2;
    const int alnln = posmin - posmax + 1 - masked;
    const int umtail1 = len1 - 1 - end1, umtail2 = len2 - 1 - end2;
    const int umhead = begin1 < begin2 ? begin1 : begin2;
    const int umtail = umtail1 < umtail2 ? umtail1 : umtail2;
    const int umlen = umhead + umtail;
    if (umlen > p->unmatch_len) return 0;
    if ((double)umlen > len1 * p->short_unmatch_per) return 0;
    if ((double)umlen > len2 * p->long_unmatch_per) return 0;
    out[0] = iden_no;
    out[1] = alnln;
    if (global) {
        out[2] = gbegin1;
        out[3] = gend1;
        out[4] = gbegin2;
        out[5] = gend2;
    } else {
        out[2] = begin1;
        out[3] = end1;
        out[4] = begin2;
        out[5] = end2;
    }
    out[6] = masked;
    return 1;
}

// Check whether the alignment can be safely rescaled into int32_t without changing any
// comparison or losing upstream's 32-bit edge-init wrap semantics.
static int try_rescale_i32(int len1, int len2, int band_left, int band_right, const int32_t* mat, int64_t gap, int64_t ext,
                           int32_t* mat_s, int32_t* gap_s, int32_t* ext_s) {
    const int64_t max_edge = (int64_t)(band_left < 0 ? -band_left : 0) + (int64_t)(band_right > 0 ? band_right : 0);
    const int64_t ext_abs = ext < 0 ? -ext : ext;
    if (ext_abs * max_edge >= 0x7fff0000LL) return 0;
    if ((gap % MAX_SEQ_SCALE) != 0 || (ext % MAX_SEQ_SCALE) != 0) return 0;
    int64_t max_abs = 0;
    const int64_t gap_r = gap / MAX_SEQ_SCALE;
    const int64_t ext_r = ext / MAX_SEQ_SCALE;
    if ((gap_r < 0 ? -gap_r : gap_r) > max_abs) max_abs = gap_r < 0 ? -gap_r : gap_r;
    if ((ext_r < 0 ? -ext_r : ext_r) > max_abs) max_abs = ext_r < 0 ? -ext_r : ext_r;
    int32_t raw[23 * 23];
    for (int k = 0; k < 23 * 23; k++) {
        if ((mat[k] % MAX_SEQ_SCALE) != 0) return 0;
        const int32_t r = mat[k] / MAX_SEQ_SCALE;
        raw[k] = r;
        const int64_t ar = r < 0 ? -(int64_t)r : (int64_t)r;
        if (ar > max_abs) max_abs = ar;
    }
    const int64_t min_len = len1 < len2 ? len1 : len2;
    const int64_t need_extra = 4 * min_len + 1;
    int64_t S = 1;
    while (S < need_extra && S <= (1LL << 20)) S <<= 1;
    if (S < need_extra) return 0;
    const int64_t bound = max_abs * ((int64_t)(len1 + len2) + max_edge + 2) * S + 4 * (int64_t)(len1 + len2) + 64;
    if (bound >= 0x7fff0000LL) return 0;
    for (int k = 0; k < 23 * 23; k++) mat_s[k] = (int32_t)((int64_t)raw[k] * S);
    *gap_s = (int32_t)(gap_r * S);
    *ext_s = (int32_t)(ext_r * S);
    return 1;
}

// Returns 1 = ok (out filled), 0 = FAILED_FUNC, -1 = buffers too small (need *need cells).
int cdf_band_align(int level, const uint8_t* s1, int len1, const uint8_t* s2, int len2, const int32_t* mat, int64_t gap,
                   int64_t ext, int band_left, int band_center, int band_right, const AlnP* p, int64_t* score, uint8_t* back,
                   size_t cap, size_t* need, uint8_t* s1r /* len1 + len2 + 64 */, int32_t* out /* iden_no, alnln, info[5] */) {
    if (band_right >= len2 || band_left <= -len1 || band_left > band_right) return 0;
    const int bw = band_right - band_left + 1;
    const int max_diag = band_center - band_left;

    // Try fast rescaled i32 path first.
    int32_t mat_s[23 * 23];
    int32_t gap_s = 0, ext_s = 0;
    const int use_i32 = try_rescale_i32(len1, len2, band_left, band_right, mat, gap, ext, mat_s, &gap_s, &ext_s);
    if (use_i32) {
        const int H = bw / 2 + 1 + 16;  // + slack for 16-lane AVX-512 over-read
        const size_t cells = (size_t)(2 * len1 + bw + 3) * H + 32;
        *need = cells;
        if (cells > cap) return -1;
        Dp32 d;
        d.s1 = s1;
        d.s2 = s2;
        d.len1 = len1;
        d.len2 = len2;
        d.mat = mat_s;
        d.gap = gap_s;
        d.ext = ext_s;
        d.band_left = band_left;
        d.band_right = band_right;
        d.band_center = band_center;
        d.H = H;
        d.score = ((int32_t*)score) + H;
        d.back = back + H;
        init_edges_32(&d);
        for (int k = 0; k < len1; k++) s1r[k] = s1[len1 - 1 - k];
        memset(s1r + len1, 0, 16);
        uint8_t* s2p = s1r + len1 + 16;
        memcpy(s2p, s2, (size_t)len2);
        memset(s2p + len2, 0, 16);
        d.s2 = s2p;
#if defined(__x86_64__)
        if (level >= 2) fill_avx512_32(&d, s1r, bw, max_diag);
        else if (level == 1) fill_avx2_32(&d, s1r, bw, max_diag);
        else
#endif
            fill_scalar_32(&d, bw, max_diag);
        return finish_traceback(s1, len1, s2, len2, band_left, band_right, p, H, d.score, NULL, d.back, out);
    }

    // Exact i64 fallback.
    Dp d;
    d.s1 = s1;
    d.s2 = s2;
    d.len1 = len1;
    d.len2 = len2;
    d.mat = mat;
    d.gap = gap;
    d.ext = ext;
    d.band_left = band_left;
    d.band_right = band_right;
    d.band_center = band_center;
    d.H = bw / 2 + 1 + 8;  // + slack for vector over-read at slot -1 / +8
    const size_t cells = (size_t)(2 * len1 + bw + 3) * d.H + 16;
    *need = cells;
    if (cells > cap) return -1;
    d.score = score + d.H;
    d.back = back + d.H;
    init_edges(&d);
    for (int k = 0; k < len1; k++) s1r[k] = s1[len1 - 1 - k];
    memset(s1r + len1, 0, 8);
    uint8_t* s2p = s1r + len1 + 8;
    memcpy(s2p, s2, (size_t)len2);
    memset(s2p + len2, 0, 8);
    d.s2 = s2p;
#if defined(__x86_64__)
    if (level >= 2) fill_avx512(&d, s1r, bw, max_diag);
    else if (level == 1) fill_avx2(&d, s1r, bw, max_diag);
    else
#endif
        fill_scalar(&d, bw, max_diag);
    return finish_traceback(s1, len1, s2, len2, band_left, band_right, p, d.H, NULL, d.score, d.back, out);
}
