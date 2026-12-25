/*
 * emboss-align-fast: lane-batched AVX-512 / AVX2 inner kernels (v0.2.0).
 *
 * Each SIMD lane is one (a, b_l) pair; all lanes share sequence a, so the
 * row loop is uniform and only the column limits differ per lane. The
 * arithmetic is exact scaled int32 (see src/kernels.rs for the derivation)
 * and every function here must produce byte-identical trace and scores to
 * the portable Rust kernels. Compiled without -march; per-function target
 * attributes plus runtime CPUID dispatch keep it SIGILL-free everywhere.
 *
 * All ZMM loads/stores are unaligned (loadu / storeu intrinsics) so
 * no user buffer ever triggers a 64-byte alignment fault.
 *
 * GPL-2.0-or-later (algorithm and semantics from EMBOSS 6.6.0 embaln.c).
 */
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <immintrin.h>

#define N_L 1
#define N_D 2
#define N_G 4
#define N_EX 8
#define N_EY 16
#define N_XY 32

#define W_LEFT 1
#define W_DOWN 2
#define W_EO 4
#define W_EE 8
#define W_FO 16
#define W_FE 32
#define W_HPOS 64

static void *amalloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64)) return NULL;
    return p;
}

static int min_i32(const int32_t *a, int n) {
    int m = a[0];
    for (int i = 1; i < n; i++) {
        if (a[i] < m) m = a[i];
    }
    return m;
}

/* ===================================================================== */
/*                               AVX-512                                  */
/* ===================================================================== */

#define T512 __attribute__((target("avx512f,avx512bw,avx512vl")))

T512 static inline __m128i bits16(__mmask16 m, int bit) {
    return _mm_maskz_set1_epi8(m, (char)bit);
}

T512 int eaf_needle_avx512(int lena, int maxlenb, const uint8_t *arow,
                           const int32_t *prof, const int32_t *lenb,
                           const int32_t *col0, const int32_t *row0,
                           int32_t go, int32_t ge, int32_t ego, int32_t ege, int32_t thr,
                           uint8_t *trace, int32_t *fin /* [16][3] */,
                           void *work)
{
    const int L = 16;
    const size_t w = (size_t)maxlenb * L;
    const size_t need = 3 * w * sizeof(int32_t);
    int32_t *buf = work ? (int32_t *)work : (int32_t *)amalloc(need);
    if (!buf) return -1;
    int32_t *pm = buf, *px = buf + w, *py = buf + 2 * w;
    for (int x = 0; x < maxlenb; x++) {
        _mm512_storeu_si512(pm + (size_t)x * L, _mm512_loadu_si512(row0 + (size_t)(x * 3) * L));
        _mm512_storeu_si512(px + (size_t)x * L, _mm512_loadu_si512(row0 + (size_t)(x * 3 + 1) * L));
        _mm512_storeu_si512(py + (size_t)x * L, _mm512_loadu_si512(row0 + (size_t)(x * 3 + 2) * L));
    }
    const __m512i vgo = _mm512_set1_epi32(go), vge = _mm512_set1_epi32(ge);
    const __m512i vego = _mm512_set1_epi32(ego), vege = _mm512_set1_epi32(ege);
    const __m512i vthr = _mm512_set1_epi32(thr), vnthr = _mm512_set1_epi32(-thr);
    const __m512i vone = _mm512_set1_epi32(1);
    const __m512i lastcol = _mm512_sub_epi32(_mm512_loadu_si512(lenb), vone);
    int x_mid = min_i32(lenb, L) - 1;
    if (x_mid < 1) x_mid = 1;
    if (x_mid > maxlenb) x_mid = maxlenb;

    for (int y = 1; y < lena; y++) {
        const int lastrow = (y == lena - 1);
        const __m512i vgerow = lastrow ? vege : vge;
        const int32_t *pr = prof + (size_t)arow[y] * w;
        __m512i lm = _mm512_loadu_si512(col0 + (size_t)(y * 3) * L);
        __m512i lx = _mm512_loadu_si512(col0 + (size_t)(y * 3 + 1) * L);
        __m512i ly = _mm512_loadu_si512(col0 + (size_t)(y * 3 + 2) * L);
        __m512i dm = _mm512_loadu_si512(pm);
        __m512i dx = _mm512_loadu_si512(px);
        __m512i dy = _mm512_loadu_si512(py);
        _mm512_storeu_si512(pm, lm);
        _mm512_storeu_si512(px, lx);
        _mm512_storeu_si512(py, ly);
        uint8_t *trow = trace + (size_t)y * w;

        /* Interior columns: no lane is at its lastcol. */
        for (int x = 1; x < x_mid; x++) {
            const size_t i = (size_t)x * L;
            __m512i um = _mm512_loadu_si512(pm + i);
            __m512i ux = _mm512_loadu_si512(px + i);
            __m512i uy = _mm512_loadu_si512(py + i);
            __m512i m = _mm512_add_epi32(_mm512_max_epi32(_mm512_max_epi32(dm, dx), dy),
                                         _mm512_loadu_si512(pr + i));
            __m512i og = _mm512_sub_epi32(_mm512_max_epi32(um, ux), vgo);
            __m512i iy = _mm512_max_epi32(og, _mm512_sub_epi32(uy, vge));
            __m512i ix;
            if (lastrow)
                ix = _mm512_max_epi32(_mm512_sub_epi32(lm, vego), _mm512_sub_epi32(lx, vege));
            else
                ix = _mm512_max_epi32(_mm512_sub_epi32(_mm512_max_epi32(lm, ly), vgo),
                                      _mm512_sub_epi32(lx, vge));
            __mmask16 kL = _mm512_cmpeq_epi32_mask(_mm512_sub_epi32(lx, ix), vgerow);
            __mmask16 kD = _mm512_cmpeq_epi32_mask(_mm512_sub_epi32(uy, iy), vge);
            __mmask16 kG = _mm512_cmpge_epi32_mask(m, ix) & _mm512_cmpge_epi32_mask(m, iy);
            __mmask16 kEX = _mm512_cmpeq_epi32_mask(m, ix) & _mm512_cmpgt_epi32_mask(ix, vnthr) &
                            _mm512_cmplt_epi32_mask(ix, vthr);
            __mmask16 kEY = _mm512_cmpeq_epi32_mask(m, iy) & _mm512_cmpgt_epi32_mask(iy, vnthr) &
                            _mm512_cmplt_epi32_mask(iy, vthr);
            __mmask16 kXY = _mm512_cmpge_epi32_mask(ix, iy);
            __m128i t = _mm_or_si128(_mm_or_si128(bits16(kL, N_L), bits16(kD, N_D)),
                                     _mm_or_si128(_mm_or_si128(bits16(kG, N_G), bits16(kEX, N_EX)),
                                                  _mm_or_si128(bits16(kEY, N_EY), bits16(kXY, N_XY))));
            _mm_storeu_si128((__m128i *)(trow + i), t);
            _mm512_storeu_si512(pm + i, m);
            _mm512_storeu_si512(px + i, ix);
            _mm512_storeu_si512(py + i, iy);
            lm = m; lx = ix; ly = iy;
            dm = um; dx = ux; dy = uy;
        }
        /* Tail columns: some lane(s) may be at lastcol. */
        __m512i vx = _mm512_set1_epi32(x_mid);
        for (int x = x_mid; x < maxlenb; x++) {
            const size_t i = (size_t)x * L;
            __m512i um = _mm512_loadu_si512(pm + i);
            __m512i ux = _mm512_loadu_si512(px + i);
            __m512i uy = _mm512_loadu_si512(py + i);
            __m512i m = _mm512_add_epi32(_mm512_max_epi32(_mm512_max_epi32(dm, dx), dy),
                                         _mm512_loadu_si512(pr + i));
            __mmask16 lc = _mm512_cmpeq_epi32_mask(lastcol, vx);
            __m512i ogA = _mm512_sub_epi32(_mm512_max_epi32(um, ux), vgo);
            __m512i ogB = _mm512_sub_epi32(um, vego);
            __m512i og = _mm512_mask_blend_epi32(lc, ogA, ogB);
            __m512i gcol = _mm512_mask_blend_epi32(lc, vge, vege);
            __m512i iy = _mm512_max_epi32(og, _mm512_sub_epi32(uy, gcol));
            __m512i ix;
            if (lastrow)
                ix = _mm512_max_epi32(_mm512_sub_epi32(lm, vego), _mm512_sub_epi32(lx, vege));
            else
                ix = _mm512_max_epi32(_mm512_sub_epi32(_mm512_max_epi32(lm, ly), vgo),
                                      _mm512_sub_epi32(lx, vge));
            __mmask16 kL = _mm512_cmpeq_epi32_mask(_mm512_sub_epi32(lx, ix), vgerow);
            __mmask16 kD = _mm512_cmpeq_epi32_mask(_mm512_sub_epi32(uy, iy), gcol);
            __mmask16 kG = _mm512_cmpge_epi32_mask(m, ix) & _mm512_cmpge_epi32_mask(m, iy);
            __mmask16 kEX = _mm512_cmpeq_epi32_mask(m, ix) & _mm512_cmpgt_epi32_mask(ix, vnthr) &
                            _mm512_cmplt_epi32_mask(ix, vthr);
            __mmask16 kEY = _mm512_cmpeq_epi32_mask(m, iy) & _mm512_cmpgt_epi32_mask(iy, vnthr) &
                            _mm512_cmplt_epi32_mask(iy, vthr);
            __mmask16 kXY = _mm512_cmpge_epi32_mask(ix, iy);
            __m128i t = _mm_or_si128(_mm_or_si128(bits16(kL, N_L), bits16(kD, N_D)),
                                     _mm_or_si128(_mm_or_si128(bits16(kG, N_G), bits16(kEX, N_EX)),
                                                  _mm_or_si128(bits16(kEY, N_EY), bits16(kXY, N_XY))));
            _mm_storeu_si128((__m128i *)(trow + i), t);
            _mm512_storeu_si512(pm + i, m);
            _mm512_storeu_si512(px + i, ix);
            _mm512_storeu_si512(py + i, iy);
            lm = m; lx = ix; ly = iy;
            dm = um; dx = ux; dy = uy;
            vx = _mm512_add_epi32(vx, vone);
        }
    }
    for (int l = 0; l < L; l++) {
        size_t i = (size_t)(lenb[l] - 1) * L + l;
        fin[l * 3 + 0] = pm[i];
        fin[l * 3 + 1] = px[i];
        fin[l * 3 + 2] = py[i];
    }
    if (!work) free(buf);
    return 0;
}

T512 int eaf_water_avx512(int lena, int maxlenb, const uint8_t *arow,
                          const int32_t *prof, const int32_t *lenb,
                          const int32_t *row_h, const int32_t *col_h, const int32_t *maxa0,
                          int32_t go, int32_t ge,
                          uint8_t *trace, int32_t *ret, int32_t *best, int32_t *best_y, int32_t *best_x,
                          void *work)
{
    const int L = 16;
    const size_t w = (size_t)maxlenb * L;
    const size_t need = 2 * w * sizeof(int32_t);
    int32_t *buf = work ? (int32_t *)work : (int32_t *)amalloc(need);
    if (!buf) return -1;
    int32_t *hp = buf, *f = buf + w;
    const __m512i vgo = _mm512_set1_epi32(go), vge = _mm512_set1_epi32(ge);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i vone = _mm512_set1_epi32(1);
    for (int x = 0; x < maxlenb; x++) {
        __m512i h = _mm512_loadu_si512(row_h + (size_t)x * L);
        _mm512_storeu_si512(hp + (size_t)x * L, h);
        _mm512_storeu_si512(f + (size_t)x * L, _mm512_sub_epi32(_mm512_sub_epi32(h, vgo), vge));
    }
    const __m512i vlenb = _mm512_loadu_si512(lenb);
    __m512i vret = _mm512_set1_epi32(INT32_MIN);
    __m512i vbest = _mm512_loadu_si512(best);
    __m512i vby = _mm512_loadu_si512(best_y);
    __m512i vbx = _mm512_loadu_si512(best_x);
    const __m128i cLEFT = _mm_set1_epi8(W_LEFT), cDOWN = _mm_set1_epi8(W_DOWN);
    int x_mid = min_i32(lenb, L);
    if (x_mid < 1) x_mid = 1;
    if (x_mid > maxlenb) x_mid = maxlenb;

    for (int y = 1; y < lena; y++) {
        const __m512i vy = _mm512_set1_epi32(y);
        const int32_t *pr = prof + (size_t)arow[y] * w;
        __m512i left = _mm512_loadu_si512(col_h + (size_t)y * L);
        __m512i e = _mm512_loadu_si512(maxa0 + (size_t)y * L);
        __mmask16 up = _mm512_cmpgt_epi32_mask(left, vbest);
        vbest = _mm512_mask_blend_epi32(up, vbest, left);
        vby = _mm512_mask_blend_epi32(up, vby, vy);
        vbx = _mm512_mask_blend_epi32(up, vbx, zero);
        __m512i diag = _mm512_loadu_si512(hp);
        _mm512_storeu_si512(hp, left);
        uint8_t *trow = trace + (size_t)y * w;
        __m512i vx = vone;

        for (int x = 1; x < x_mid; x++) {
            const size_t i = (size_t)x * L;
            __m512i hup = _mm512_loadu_si512(hp + i);
            __m512i ms = _mm512_add_epi32(diag, _mm512_loadu_si512(pr + i));
            __m512i eb = _mm512_sub_epi32(e, vge);
            __m512i fn = _mm512_sub_epi32(left, vgo);
            e = _mm512_max_epi32(eb, fn);
            __mmask16 kEO = _mm512_cmpeq_epi32_mask(e, fn);
            __mmask16 kEE = _mm512_cmpeq_epi32_mask(e, eb);
            __mmask16 kLeft = _mm512_cmpgt_epi32_mask(e, ms);
            ms = _mm512_max_epi32(ms, e);
            __m512i fb = _mm512_sub_epi32(_mm512_loadu_si512(f + i), vge);
            __m512i fn2 = _mm512_sub_epi32(hup, vgo);
            __m512i fv = _mm512_max_epi32(fb, fn2);
            _mm512_storeu_si512(f + i, fv);
            __mmask16 kFO = _mm512_cmpeq_epi32_mask(fv, fn2);
            __mmask16 kFE = _mm512_cmpeq_epi32_mask(fv, fb);
            __mmask16 kDown = _mm512_cmpgt_epi32_mask(fv, ms);
            ms = _mm512_max_epi32(ms, fv);
            vret = _mm512_max_epi32(vret, ms);
            __m512i h = _mm512_max_epi32(ms, zero);
            _mm512_storeu_si512(hp + i, h);
            __mmask16 kH = _mm512_cmpgt_epi32_mask(h, zero);
            __mmask16 ub = _mm512_cmpgt_epi32_mask(h, vbest);
            vbest = _mm512_mask_blend_epi32(ub, vbest, h);
            vby = _mm512_mask_blend_epi32(ub, vby, vy);
            vbx = _mm512_mask_blend_epi32(ub, vbx, vx);
            __m128i c = _mm_mask_blend_epi8(kLeft & ~kDown, _mm_setzero_si128(), cLEFT);
            c = _mm_mask_blend_epi8(kDown, c, cDOWN);
            __m128i t = _mm_or_si128(_mm_or_si128(c, bits16(kEO, W_EO)),
                                     _mm_or_si128(_mm_or_si128(bits16(kEE, W_EE), bits16(kFO, W_FO)),
                                                  _mm_or_si128(bits16(kFE, W_FE), bits16(kH, W_HPOS))));
            _mm_storeu_si128((__m128i *)(trow + i), t);
            left = h;
            diag = hup;
            vx = _mm512_add_epi32(vx, vone);
        }
        for (int x = x_mid; x < maxlenb; x++) {
            const size_t i = (size_t)x * L;
            __m512i hup = _mm512_loadu_si512(hp + i);
            __m512i ms = _mm512_add_epi32(diag, _mm512_loadu_si512(pr + i));
            __m512i eb = _mm512_sub_epi32(e, vge);
            __m512i fn = _mm512_sub_epi32(left, vgo);
            e = _mm512_max_epi32(eb, fn);
            __mmask16 kEO = _mm512_cmpeq_epi32_mask(e, fn);
            __mmask16 kEE = _mm512_cmpeq_epi32_mask(e, eb);
            __mmask16 kLeft = _mm512_cmpgt_epi32_mask(e, ms);
            ms = _mm512_max_epi32(ms, e);
            __m512i fb = _mm512_sub_epi32(_mm512_loadu_si512(f + i), vge);
            __m512i fn2 = _mm512_sub_epi32(hup, vgo);
            __m512i fv = _mm512_max_epi32(fb, fn2);
            _mm512_storeu_si512(f + i, fv);
            __mmask16 kFO = _mm512_cmpeq_epi32_mask(fv, fn2);
            __mmask16 kFE = _mm512_cmpeq_epi32_mask(fv, fb);
            __mmask16 kDown = _mm512_cmpgt_epi32_mask(fv, ms);
            ms = _mm512_max_epi32(ms, fv);
            __mmask16 valid = _mm512_cmpgt_epi32_mask(vlenb, vx);
            vret = _mm512_mask_max_epi32(vret, valid, vret, ms);
            __m512i h = _mm512_max_epi32(ms, zero);
            _mm512_storeu_si512(hp + i, h);
            __mmask16 kH = _mm512_cmpgt_epi32_mask(h, zero);
            __mmask16 ub = valid & _mm512_cmpgt_epi32_mask(h, vbest);
            vbest = _mm512_mask_blend_epi32(ub, vbest, h);
            vby = _mm512_mask_blend_epi32(ub, vby, vy);
            vbx = _mm512_mask_blend_epi32(ub, vbx, vx);
            __m128i c = _mm_mask_blend_epi8(kLeft & ~kDown, _mm_setzero_si128(), cLEFT);
            c = _mm_mask_blend_epi8(kDown, c, cDOWN);
            __m128i t = _mm_or_si128(_mm_or_si128(c, bits16(kEO, W_EO)),
                                     _mm_or_si128(_mm_or_si128(bits16(kEE, W_EE), bits16(kFO, W_FO)),
                                                  _mm_or_si128(bits16(kFE, W_FE), bits16(kH, W_HPOS))));
            _mm_storeu_si128((__m128i *)(trow + i), t);
            left = h;
            diag = hup;
            vx = _mm512_add_epi32(vx, vone);
        }
    }
    _mm512_storeu_si512(ret, vret);
    _mm512_storeu_si512(best, vbest);
    _mm512_storeu_si512(best_y, vby);
    _mm512_storeu_si512(best_x, vbx);
    if (!work) free(buf);
    return 0;
}

/* ===================================================================== */
/*                                 AVX2                                   */
/* ===================================================================== */

#define T256 __attribute__((target("avx2")))

T256 static inline __m256i bits8(__m256i mask, int bit) {
    return _mm256_and_si256(mask, _mm256_set1_epi32(bit));
}

/* 8 x i32 lanes holding byte values -> 8 bytes */
T256 static inline void store8(uint8_t *dst, __m256i v) {
    const __m256i shuf = _mm256_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                          0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    __m256i p = _mm256_shuffle_epi8(v, shuf);
    uint32_t lo = (uint32_t)_mm256_extract_epi32(p, 0);
    uint32_t hi = (uint32_t)_mm256_extract_epi32(p, 4);
    uint64_t q = (uint64_t)lo | ((uint64_t)hi << 32);
    memcpy(dst, &q, 8);
}

T256 static inline __m256i cmpge(__m256i a, __m256i b) {
    return _mm256_cmpeq_epi32(_mm256_max_epi32(a, b), a);
}

T256 int eaf_needle_avx2(int lena, int maxlenb, const uint8_t *arow,
                         const int32_t *prof, const int32_t *lenb,
                         const int32_t *col0, const int32_t *row0,
                         int32_t go, int32_t ge, int32_t ego, int32_t ege, int32_t thr,
                         uint8_t *trace, int32_t *fin,
                         void *work)
{
    const int L = 8;
    const size_t w = (size_t)maxlenb * L;
    const size_t need = 3 * w * sizeof(int32_t);
    int32_t *buf = work ? (int32_t *)work : (int32_t *)amalloc(need);
    if (!buf) return -1;
    int32_t *pm = buf, *px = buf + w, *py = buf + 2 * w;
    for (int x = 0; x < maxlenb; x++) {
        _mm256_storeu_si256((__m256i *)(pm + (size_t)x * L), _mm256_loadu_si256((const __m256i *)(row0 + (size_t)(x * 3) * L)));
        _mm256_storeu_si256((__m256i *)(px + (size_t)x * L), _mm256_loadu_si256((const __m256i *)(row0 + (size_t)(x * 3 + 1) * L)));
        _mm256_storeu_si256((__m256i *)(py + (size_t)x * L), _mm256_loadu_si256((const __m256i *)(row0 + (size_t)(x * 3 + 2) * L)));
    }
    const __m256i vgo = _mm256_set1_epi32(go), vge = _mm256_set1_epi32(ge);
    const __m256i vego = _mm256_set1_epi32(ego), vege = _mm256_set1_epi32(ege);
    const __m256i vthr = _mm256_set1_epi32(thr), vnthr = _mm256_set1_epi32(-thr);
    const __m256i vone = _mm256_set1_epi32(1);
    const __m256i lastcol = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i *)lenb), vone);
    int x_mid = min_i32(lenb, L) - 1;
    if (x_mid < 1) x_mid = 1;
    if (x_mid > maxlenb) x_mid = maxlenb;

    for (int y = 1; y < lena; y++) {
        const int lastrow = (y == lena - 1);
        const __m256i vgerow = lastrow ? vege : vge;
        const int32_t *pr = prof + (size_t)arow[y] * w;
        __m256i lm = _mm256_loadu_si256((const __m256i *)(col0 + (size_t)(y * 3) * L));
        __m256i lx = _mm256_loadu_si256((const __m256i *)(col0 + (size_t)(y * 3 + 1) * L));
        __m256i ly = _mm256_loadu_si256((const __m256i *)(col0 + (size_t)(y * 3 + 2) * L));
        __m256i dm = _mm256_loadu_si256((const __m256i *)pm);
        __m256i dx = _mm256_loadu_si256((const __m256i *)px);
        __m256i dy = _mm256_loadu_si256((const __m256i *)py);
        _mm256_storeu_si256((__m256i *)pm, lm);
        _mm256_storeu_si256((__m256i *)px, lx);
        _mm256_storeu_si256((__m256i *)py, ly);
        uint8_t *trow = trace + (size_t)y * w;

        for (int x = 1; x < x_mid; x++) {
            const size_t i = (size_t)x * L;
            __m256i um = _mm256_loadu_si256((const __m256i *)(pm + i));
            __m256i ux = _mm256_loadu_si256((const __m256i *)(px + i));
            __m256i uy = _mm256_loadu_si256((const __m256i *)(py + i));
            __m256i m = _mm256_add_epi32(_mm256_max_epi32(_mm256_max_epi32(dm, dx), dy),
                                         _mm256_loadu_si256((const __m256i *)(pr + i)));
            __m256i og = _mm256_sub_epi32(_mm256_max_epi32(um, ux), vgo);
            __m256i iy = _mm256_max_epi32(og, _mm256_sub_epi32(uy, vge));
            __m256i ix;
            if (lastrow)
                ix = _mm256_max_epi32(_mm256_sub_epi32(lm, vego), _mm256_sub_epi32(lx, vege));
            else
                ix = _mm256_max_epi32(_mm256_sub_epi32(_mm256_max_epi32(lm, ly), vgo),
                                      _mm256_sub_epi32(lx, vge));
            __m256i kL = _mm256_cmpeq_epi32(_mm256_sub_epi32(lx, ix), vgerow);
            __m256i kD = _mm256_cmpeq_epi32(_mm256_sub_epi32(uy, iy), vge);
            __m256i kG = _mm256_and_si256(cmpge(m, ix), cmpge(m, iy));
            __m256i inx = _mm256_and_si256(_mm256_cmpgt_epi32(ix, vnthr), _mm256_cmpgt_epi32(vthr, ix));
            __m256i iny = _mm256_and_si256(_mm256_cmpgt_epi32(iy, vnthr), _mm256_cmpgt_epi32(vthr, iy));
            __m256i kEX = _mm256_and_si256(_mm256_cmpeq_epi32(m, ix), inx);
            __m256i kEY = _mm256_and_si256(_mm256_cmpeq_epi32(m, iy), iny);
            __m256i kXY = cmpge(ix, iy);
            __m256i t = _mm256_or_si256(_mm256_or_si256(bits8(kL, N_L), bits8(kD, N_D)),
                                        _mm256_or_si256(_mm256_or_si256(bits8(kG, N_G), bits8(kEX, N_EX)),
                                                        _mm256_or_si256(bits8(kEY, N_EY), bits8(kXY, N_XY))));
            store8(trow + i, t);
            _mm256_storeu_si256((__m256i *)(pm + i), m);
            _mm256_storeu_si256((__m256i *)(px + i), ix);
            _mm256_storeu_si256((__m256i *)(py + i), iy);
            lm = m; lx = ix; ly = iy;
            dm = um; dx = ux; dy = uy;
        }
        __m256i vx = _mm256_set1_epi32(x_mid);
        for (int x = x_mid; x < maxlenb; x++) {
            const size_t i = (size_t)x * L;
            __m256i um = _mm256_loadu_si256((const __m256i *)(pm + i));
            __m256i ux = _mm256_loadu_si256((const __m256i *)(px + i));
            __m256i uy = _mm256_loadu_si256((const __m256i *)(py + i));
            __m256i m = _mm256_add_epi32(_mm256_max_epi32(_mm256_max_epi32(dm, dx), dy),
                                         _mm256_loadu_si256((const __m256i *)(pr + i)));
            __m256i lc = _mm256_cmpeq_epi32(lastcol, vx);
            __m256i ogA = _mm256_sub_epi32(_mm256_max_epi32(um, ux), vgo);
            __m256i ogB = _mm256_sub_epi32(um, vego);
            __m256i og = _mm256_blendv_epi8(ogA, ogB, lc);
            __m256i gcol = _mm256_blendv_epi8(vge, vege, lc);
            __m256i iy = _mm256_max_epi32(og, _mm256_sub_epi32(uy, gcol));
            __m256i ix;
            if (lastrow)
                ix = _mm256_max_epi32(_mm256_sub_epi32(lm, vego), _mm256_sub_epi32(lx, vege));
            else
                ix = _mm256_max_epi32(_mm256_sub_epi32(_mm256_max_epi32(lm, ly), vgo),
                                      _mm256_sub_epi32(lx, vge));
            __m256i kL = _mm256_cmpeq_epi32(_mm256_sub_epi32(lx, ix), vgerow);
            __m256i kD = _mm256_cmpeq_epi32(_mm256_sub_epi32(uy, iy), gcol);
            __m256i kG = _mm256_and_si256(cmpge(m, ix), cmpge(m, iy));
            __m256i inx = _mm256_and_si256(_mm256_cmpgt_epi32(ix, vnthr), _mm256_cmpgt_epi32(vthr, ix));
            __m256i iny = _mm256_and_si256(_mm256_cmpgt_epi32(iy, vnthr), _mm256_cmpgt_epi32(vthr, iy));
            __m256i kEX = _mm256_and_si256(_mm256_cmpeq_epi32(m, ix), inx);
            __m256i kEY = _mm256_and_si256(_mm256_cmpeq_epi32(m, iy), iny);
            __m256i kXY = cmpge(ix, iy);
            __m256i t = _mm256_or_si256(_mm256_or_si256(bits8(kL, N_L), bits8(kD, N_D)),
                                        _mm256_or_si256(_mm256_or_si256(bits8(kG, N_G), bits8(kEX, N_EX)),
                                                        _mm256_or_si256(bits8(kEY, N_EY), bits8(kXY, N_XY))));
            store8(trow + i, t);
            _mm256_storeu_si256((__m256i *)(pm + i), m);
            _mm256_storeu_si256((__m256i *)(px + i), ix);
            _mm256_storeu_si256((__m256i *)(py + i), iy);
            lm = m; lx = ix; ly = iy;
            dm = um; dx = ux; dy = uy;
            vx = _mm256_add_epi32(vx, vone);
        }
    }
    for (int l = 0; l < L; l++) {
        size_t i = (size_t)(lenb[l] - 1) * L + l;
        fin[l * 3 + 0] = pm[i];
        fin[l * 3 + 1] = px[i];
        fin[l * 3 + 2] = py[i];
    }
    if (!work) free(buf);
    return 0;
}

T256 int eaf_water_avx2(int lena, int maxlenb, const uint8_t *arow,
                        const int32_t *prof, const int32_t *lenb,
                        const int32_t *row_h, const int32_t *col_h, const int32_t *maxa0,
                        int32_t go, int32_t ge,
                        uint8_t *trace, int32_t *ret, int32_t *best, int32_t *best_y, int32_t *best_x,
                        void *work)
{
    const int L = 8;
    const size_t w = (size_t)maxlenb * L;
    const size_t need = 2 * w * sizeof(int32_t);
    int32_t *buf = work ? (int32_t *)work : (int32_t *)amalloc(need);
    if (!buf) return -1;
    int32_t *hp = buf, *f = buf + w;
    const __m256i vgo = _mm256_set1_epi32(go), vge = _mm256_set1_epi32(ge);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i vone = _mm256_set1_epi32(1);
    for (int x = 0; x < maxlenb; x++) {
        __m256i h = _mm256_loadu_si256((const __m256i *)(row_h + (size_t)x * L));
        _mm256_storeu_si256((__m256i *)(hp + (size_t)x * L), h);
        _mm256_storeu_si256((__m256i *)(f + (size_t)x * L), _mm256_sub_epi32(_mm256_sub_epi32(h, vgo), vge));
    }
    const __m256i vlenb = _mm256_loadu_si256((const __m256i *)lenb);
    __m256i vret = _mm256_set1_epi32(INT32_MIN);
    __m256i vbest = _mm256_loadu_si256((const __m256i *)best);
    __m256i vby = _mm256_loadu_si256((const __m256i *)best_y);
    __m256i vbx = _mm256_loadu_si256((const __m256i *)best_x);
    const __m256i cLEFT = _mm256_set1_epi32(W_LEFT), cDOWN = _mm256_set1_epi32(W_DOWN);
    int x_mid = min_i32(lenb, L);
    if (x_mid < 1) x_mid = 1;
    if (x_mid > maxlenb) x_mid = maxlenb;

    for (int y = 1; y < lena; y++) {
        const __m256i vy = _mm256_set1_epi32(y);
        const int32_t *pr = prof + (size_t)arow[y] * w;
        __m256i left = _mm256_loadu_si256((const __m256i *)(col_h + (size_t)y * L));
        __m256i e = _mm256_loadu_si256((const __m256i *)(maxa0 + (size_t)y * L));
        __m256i up = _mm256_cmpgt_epi32(left, vbest);
        vbest = _mm256_blendv_epi8(vbest, left, up);
        vby = _mm256_blendv_epi8(vby, vy, up);
        vbx = _mm256_blendv_epi8(vbx, zero, up);
        __m256i diag = _mm256_loadu_si256((const __m256i *)hp);
        _mm256_storeu_si256((__m256i *)hp, left);
        uint8_t *trow = trace + (size_t)y * w;
        __m256i vx = vone;

        for (int x = 1; x < x_mid; x++) {
            const size_t i = (size_t)x * L;
            __m256i hup = _mm256_loadu_si256((const __m256i *)(hp + i));
            __m256i ms = _mm256_add_epi32(diag, _mm256_loadu_si256((const __m256i *)(pr + i)));
            __m256i eb = _mm256_sub_epi32(e, vge);
            __m256i fn = _mm256_sub_epi32(left, vgo);
            e = _mm256_max_epi32(eb, fn);
            __m256i kEO = _mm256_cmpeq_epi32(e, fn);
            __m256i kEE = _mm256_cmpeq_epi32(e, eb);
            __m256i kLeft = _mm256_cmpgt_epi32(e, ms);
            ms = _mm256_max_epi32(ms, e);
            __m256i fb = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i *)(f + i)), vge);
            __m256i fn2 = _mm256_sub_epi32(hup, vgo);
            __m256i fv = _mm256_max_epi32(fb, fn2);
            _mm256_storeu_si256((__m256i *)(f + i), fv);
            __m256i kFO = _mm256_cmpeq_epi32(fv, fn2);
            __m256i kFE = _mm256_cmpeq_epi32(fv, fb);
            __m256i kDown = _mm256_cmpgt_epi32(fv, ms);
            ms = _mm256_max_epi32(ms, fv);
            vret = _mm256_max_epi32(vret, ms);
            __m256i h = _mm256_max_epi32(ms, zero);
            _mm256_storeu_si256((__m256i *)(hp + i), h);
            __m256i kH = _mm256_cmpgt_epi32(h, zero);
            __m256i ub = _mm256_cmpgt_epi32(h, vbest);
            vbest = _mm256_blendv_epi8(vbest, h, ub);
            vby = _mm256_blendv_epi8(vby, vy, ub);
            vbx = _mm256_blendv_epi8(vbx, vx, ub);
            __m256i c = _mm256_and_si256(kLeft, cLEFT);
            c = _mm256_blendv_epi8(c, cDOWN, kDown);
            __m256i t = _mm256_or_si256(_mm256_or_si256(c, bits8(kEO, W_EO)),
                                        _mm256_or_si256(_mm256_or_si256(bits8(kEE, W_EE), bits8(kFO, W_FO)),
                                                        _mm256_or_si256(bits8(kFE, W_FE), bits8(kH, W_HPOS))));
            store8(trow + i, t);
            left = h;
            diag = hup;
            vx = _mm256_add_epi32(vx, vone);
        }
        for (int x = x_mid; x < maxlenb; x++) {
            const size_t i = (size_t)x * L;
            __m256i hup = _mm256_loadu_si256((const __m256i *)(hp + i));
            __m256i ms = _mm256_add_epi32(diag, _mm256_loadu_si256((const __m256i *)(pr + i)));
            __m256i eb = _mm256_sub_epi32(e, vge);
            __m256i fn = _mm256_sub_epi32(left, vgo);
            e = _mm256_max_epi32(eb, fn);
            __m256i kEO = _mm256_cmpeq_epi32(e, fn);
            __m256i kEE = _mm256_cmpeq_epi32(e, eb);
            __m256i kLeft = _mm256_cmpgt_epi32(e, ms);
            ms = _mm256_max_epi32(ms, e);
            __m256i fb = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i *)(f + i)), vge);
            __m256i fn2 = _mm256_sub_epi32(hup, vgo);
            __m256i fv = _mm256_max_epi32(fb, fn2);
            _mm256_storeu_si256((__m256i *)(f + i), fv);
            __m256i kFO = _mm256_cmpeq_epi32(fv, fn2);
            __m256i kFE = _mm256_cmpeq_epi32(fv, fb);
            __m256i kDown = _mm256_cmpgt_epi32(fv, ms);
            ms = _mm256_max_epi32(ms, fv);
            __m256i valid = _mm256_cmpgt_epi32(vlenb, vx);
            __m256i rmax = _mm256_max_epi32(vret, ms);
            vret = _mm256_blendv_epi8(vret, rmax, valid);
            __m256i h = _mm256_max_epi32(ms, zero);
            _mm256_storeu_si256((__m256i *)(hp + i), h);
            __m256i kH = _mm256_cmpgt_epi32(h, zero);
            __m256i ub = _mm256_and_si256(valid, _mm256_cmpgt_epi32(h, vbest));
            vbest = _mm256_blendv_epi8(vbest, h, ub);
            vby = _mm256_blendv_epi8(vby, vy, ub);
            vbx = _mm256_blendv_epi8(vbx, vx, ub);
            __m256i c = _mm256_and_si256(kLeft, cLEFT);
            c = _mm256_blendv_epi8(c, cDOWN, kDown);
            __m256i t = _mm256_or_si256(_mm256_or_si256(c, bits8(kEO, W_EO)),
                                        _mm256_or_si256(_mm256_or_si256(bits8(kEE, W_EE), bits8(kFO, W_FO)),
                                                        _mm256_or_si256(bits8(kFE, W_FE), bits8(kH, W_HPOS))));
            store8(trow + i, t);
            left = h;
            diag = hup;
            vx = _mm256_add_epi32(vx, vone);
        }
    }
    _mm256_storeu_si256((__m256i *)ret, vret);
    _mm256_storeu_si256((__m256i *)best, vbest);
    _mm256_storeu_si256((__m256i *)best_y, vby);
    _mm256_storeu_si256((__m256i *)best_x, vbx);
    if (!work) free(buf);
    return 0;
}

/* ===================================================================== */
/*            16-bit lanes (twice the pairs per vector)                   */
/*                                                                        */
/* Same recurrences and decision bits as the 32-bit kernels. The caller   */
/* (src/engine.rs) only selects these after proving that every value of   */
/* the batch, and every difference the kernels form, fits in int16.       */
/* Interfaces take int16 profiles/borders; scores and positions are       */
/* returned as int32.                                                     */
/* ===================================================================== */

/* ------------------------------ AVX-512BW ----------------------------- */

T512 static inline __m256i bits32(__mmask32 m, int bit) {
    return _mm256_maskz_set1_epi8(m, (char)bit);
}

T512 int eaf_needle16_avx512(int lena, int maxlenb, const uint8_t *arow,
                             const int16_t *prof, const int32_t *lenb,
                             const int16_t *col0, const int16_t *row0,
                             int32_t go, int32_t ge, int32_t ego, int32_t ege, int32_t thr,
                             uint8_t *trace, int32_t *fin /* [32][3] */,
                             void *work)
{
    const int L = 32;
    const size_t w = (size_t)maxlenb * L;
    const size_t need = 3 * w * sizeof(int16_t) + 64;
    int16_t *buf = work ? (int16_t *)work : (int16_t *)amalloc(need);
    if (!buf) return -1;
    int16_t *pm = buf, *px = buf + w, *py = buf + 2 * w;
    for (int x = 0; x < maxlenb; x++) {
        _mm512_storeu_si512(pm + (size_t)x * L, _mm512_loadu_si512(row0 + (size_t)(x * 3) * L));
        _mm512_storeu_si512(px + (size_t)x * L, _mm512_loadu_si512(row0 + (size_t)(x * 3 + 1) * L));
        _mm512_storeu_si512(py + (size_t)x * L, _mm512_loadu_si512(row0 + (size_t)(x * 3 + 2) * L));
    }
    int16_t lc16[32];
    for (int l = 0; l < L; l++) lc16[l] = (int16_t)(lenb[l] - 1);
    const __m512i vgo = _mm512_set1_epi16((short)go), vge = _mm512_set1_epi16((short)ge);
    const __m512i vego = _mm512_set1_epi16((short)ego), vege = _mm512_set1_epi16((short)ege);
    const __m512i vthr = _mm512_set1_epi16((short)thr), vnthr = _mm512_set1_epi16((short)-thr);
    const __m512i vone = _mm512_set1_epi16(1);
    const __m512i lastcol = _mm512_loadu_si512(lc16);
    int x_mid = min_i32(lenb, L) - 1;
    if (x_mid < 1) x_mid = 1;
    if (x_mid > maxlenb) x_mid = maxlenb;

    for (int y = 1; y < lena; y++) {
        const int lastrow = (y == lena - 1);
        const __m512i vgerow = lastrow ? vege : vge;
        const int16_t *pr = prof + (size_t)arow[y] * w;
        __m512i lm = _mm512_loadu_si512(col0 + (size_t)(y * 3) * L);
        __m512i lx = _mm512_loadu_si512(col0 + (size_t)(y * 3 + 1) * L);
        __m512i ly = _mm512_loadu_si512(col0 + (size_t)(y * 3 + 2) * L);
        __m512i dm = _mm512_loadu_si512(pm);
        __m512i dx = _mm512_loadu_si512(px);
        __m512i dy = _mm512_loadu_si512(py);
        _mm512_storeu_si512(pm, lm);
        _mm512_storeu_si512(px, lx);
        _mm512_storeu_si512(py, ly);
        uint8_t *trow = trace + (size_t)y * w;

        for (int x = 1; x < x_mid; x++) {
            const size_t i = (size_t)x * L;
            __m512i um = _mm512_loadu_si512(pm + i);
            __m512i ux = _mm512_loadu_si512(px + i);
            __m512i uy = _mm512_loadu_si512(py + i);
            __m512i m = _mm512_add_epi16(_mm512_max_epi16(_mm512_max_epi16(dm, dx), dy),
                                         _mm512_loadu_si512(pr + i));
            __m512i og = _mm512_sub_epi16(_mm512_max_epi16(um, ux), vgo);
            __m512i iy = _mm512_max_epi16(og, _mm512_sub_epi16(uy, vge));
            __m512i ix;
            if (lastrow)
                ix = _mm512_max_epi16(_mm512_sub_epi16(lm, vego), _mm512_sub_epi16(lx, vege));
            else
                ix = _mm512_max_epi16(_mm512_sub_epi16(_mm512_max_epi16(lm, ly), vgo),
                                      _mm512_sub_epi16(lx, vge));
            __mmask32 kL = _mm512_cmpeq_epi16_mask(_mm512_sub_epi16(lx, ix), vgerow);
            __mmask32 kD = _mm512_cmpeq_epi16_mask(_mm512_sub_epi16(uy, iy), vge);
            __mmask32 kG = _mm512_cmpge_epi16_mask(m, ix) & _mm512_cmpge_epi16_mask(m, iy);
            __mmask32 kEX = _mm512_cmpeq_epi16_mask(m, ix) & _mm512_cmpgt_epi16_mask(ix, vnthr) &
                            _mm512_cmplt_epi16_mask(ix, vthr);
            __mmask32 kEY = _mm512_cmpeq_epi16_mask(m, iy) & _mm512_cmpgt_epi16_mask(iy, vnthr) &
                            _mm512_cmplt_epi16_mask(iy, vthr);
            __mmask32 kXY = _mm512_cmpge_epi16_mask(ix, iy);
            __m256i t = _mm256_or_si256(_mm256_or_si256(bits32(kL, N_L), bits32(kD, N_D)),
                                        _mm256_or_si256(_mm256_or_si256(bits32(kG, N_G), bits32(kEX, N_EX)),
                                                        _mm256_or_si256(bits32(kEY, N_EY), bits32(kXY, N_XY))));
            _mm256_storeu_si256((__m256i *)(trow + i), t);
            _mm512_storeu_si512(pm + i, m);
            _mm512_storeu_si512(px + i, ix);
            _mm512_storeu_si512(py + i, iy);
            lm = m; lx = ix; ly = iy;
            dm = um; dx = ux; dy = uy;
        }
        __m512i vx = _mm512_set1_epi16((short)x_mid);
        for (int x = x_mid; x < maxlenb; x++) {
            const size_t i = (size_t)x * L;
            __m512i um = _mm512_loadu_si512(pm + i);
            __m512i ux = _mm512_loadu_si512(px + i);
            __m512i uy = _mm512_loadu_si512(py + i);
            __m512i m = _mm512_add_epi16(_mm512_max_epi16(_mm512_max_epi16(dm, dx), dy),
                                         _mm512_loadu_si512(pr + i));
            __mmask32 lc = _mm512_cmpeq_epi16_mask(lastcol, vx);
            __m512i ogA = _mm512_sub_epi16(_mm512_max_epi16(um, ux), vgo);
            __m512i ogB = _mm512_sub_epi16(um, vego);
            __m512i og = _mm512_mask_blend_epi16(lc, ogA, ogB);
            __m512i gcol = _mm512_mask_blend_epi16(lc, vge, vege);
            __m512i iy = _mm512_max_epi16(og, _mm512_sub_epi16(uy, gcol));
            __m512i ix;
            if (lastrow)
                ix = _mm512_max_epi16(_mm512_sub_epi16(lm, vego), _mm512_sub_epi16(lx, vege));
            else
                ix = _mm512_max_epi16(_mm512_sub_epi16(_mm512_max_epi16(lm, ly), vgo),
                                      _mm512_sub_epi16(lx, vge));
            __mmask32 kL = _mm512_cmpeq_epi16_mask(_mm512_sub_epi16(lx, ix), vgerow);
            __mmask32 kD = _mm512_cmpeq_epi16_mask(_mm512_sub_epi16(uy, iy), gcol);
            __mmask32 kG = _mm512_cmpge_epi16_mask(m, ix) & _mm512_cmpge_epi16_mask(m, iy);
            __mmask32 kEX = _mm512_cmpeq_epi16_mask(m, ix) & _mm512_cmpgt_epi16_mask(ix, vnthr) &
                            _mm512_cmplt_epi16_mask(ix, vthr);
            __mmask32 kEY = _mm512_cmpeq_epi16_mask(m, iy) & _mm512_cmpgt_epi16_mask(iy, vnthr) &
                            _mm512_cmplt_epi16_mask(iy, vthr);
            __mmask32 kXY = _mm512_cmpge_epi16_mask(ix, iy);
            __m256i t = _mm256_or_si256(_mm256_or_si256(bits32(kL, N_L), bits32(kD, N_D)),
                                        _mm256_or_si256(_mm256_or_si256(bits32(kG, N_G), bits32(kEX, N_EX)),
                                                        _mm256_or_si256(bits32(kEY, N_EY), bits32(kXY, N_XY))));
            _mm256_storeu_si256((__m256i *)(trow + i), t);
            _mm512_storeu_si512(pm + i, m);
            _mm512_storeu_si512(px + i, ix);
            _mm512_storeu_si512(py + i, iy);
            lm = m; lx = ix; ly = iy;
            dm = um; dx = ux; dy = uy;
            vx = _mm512_add_epi16(vx, vone);
        }
    }
    for (int l = 0; l < L; l++) {
        size_t i = (size_t)(lenb[l] - 1) * L + l;
        fin[l * 3 + 0] = pm[i];
        fin[l * 3 + 1] = px[i];
        fin[l * 3 + 2] = py[i];
    }
    if (!work) free(buf);
    return 0;
}

T512 int eaf_water16_avx512(int lena, int maxlenb, const uint8_t *arow,
                            const int16_t *prof, const int32_t *lenb,
                            const int16_t *row_h, const int16_t *col_h, const int16_t *maxa0,
                            int32_t go, int32_t ge,
                            uint8_t *trace, int32_t *ret, int32_t *best, int32_t *best_y, int32_t *best_x,
                            void *work)
{
    const int L = 32;
    const size_t w = (size_t)maxlenb * L;
    const size_t need = 2 * w * sizeof(int16_t) + 64;
    int16_t *buf = work ? (int16_t *)work : (int16_t *)amalloc(need);
    if (!buf) return -1;
    int16_t *hp = buf, *f = buf + w;
    const __m512i vgo = _mm512_set1_epi16((short)go), vge = _mm512_set1_epi16((short)ge);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i vone = _mm512_set1_epi16(1);
    for (int x = 0; x < maxlenb; x++) {
        __m512i h = _mm512_loadu_si512(row_h + (size_t)x * L);
        _mm512_storeu_si512(hp + (size_t)x * L, h);
        _mm512_storeu_si512(f + (size_t)x * L, _mm512_sub_epi16(_mm512_sub_epi16(h, vgo), vge));
    }
    int16_t tmp[4][32];
    for (int l = 0; l < L; l++) {
        tmp[0][l] = (int16_t)lenb[l];
        tmp[1][l] = (int16_t)best[l];
        tmp[2][l] = (int16_t)best_y[l];
        tmp[3][l] = (int16_t)best_x[l];
    }
    const __m512i vlenb = _mm512_loadu_si512(tmp[0]);
    __m512i vret = _mm512_set1_epi16(INT16_MIN);
    __m512i vbest = _mm512_loadu_si512(tmp[1]);
    __m512i vby = _mm512_loadu_si512(tmp[2]);
    __m512i vbx = _mm512_loadu_si512(tmp[3]);
    const __m256i cLEFT = _mm256_set1_epi8(W_LEFT), cDOWN = _mm256_set1_epi8(W_DOWN);
    int x_mid = min_i32(lenb, L);
    if (x_mid < 1) x_mid = 1;
    if (x_mid > maxlenb) x_mid = maxlenb;

    for (int y = 1; y < lena; y++) {
        const __m512i vy = _mm512_set1_epi16((short)y);
        const int16_t *pr = prof + (size_t)arow[y] * w;
        __m512i left = _mm512_loadu_si512(col_h + (size_t)y * L);
        __m512i e = _mm512_loadu_si512(maxa0 + (size_t)y * L);
        __mmask32 up = _mm512_cmpgt_epi16_mask(left, vbest);
        vbest = _mm512_mask_blend_epi16(up, vbest, left);
        vby = _mm512_mask_blend_epi16(up, vby, vy);
        vbx = _mm512_mask_blend_epi16(up, vbx, zero);
        __m512i diag = _mm512_loadu_si512(hp);
        _mm512_storeu_si512(hp, left);
        uint8_t *trow = trace + (size_t)y * w;
        __m512i vx = vone;

        for (int x = 1; x < x_mid; x++) {
            const size_t i = (size_t)x * L;
            __m512i hup = _mm512_loadu_si512(hp + i);
            __m512i ms = _mm512_add_epi16(diag, _mm512_loadu_si512(pr + i));
            __m512i eb = _mm512_sub_epi16(e, vge);
            __m512i fn = _mm512_sub_epi16(left, vgo);
            e = _mm512_max_epi16(eb, fn);
            __mmask32 kEO = _mm512_cmpeq_epi16_mask(e, fn);
            __mmask32 kEE = _mm512_cmpeq_epi16_mask(e, eb);
            __mmask32 kLeft = _mm512_cmpgt_epi16_mask(e, ms);
            ms = _mm512_max_epi16(ms, e);
            __m512i fb = _mm512_sub_epi16(_mm512_loadu_si512(f + i), vge);
            __m512i fn2 = _mm512_sub_epi16(hup, vgo);
            __m512i fv = _mm512_max_epi16(fb, fn2);
            _mm512_storeu_si512(f + i, fv);
            __mmask32 kFO = _mm512_cmpeq_epi16_mask(fv, fn2);
            __mmask32 kFE = _mm512_cmpeq_epi16_mask(fv, fb);
            __mmask32 kDown = _mm512_cmpgt_epi16_mask(fv, ms);
            ms = _mm512_max_epi16(ms, fv);
            vret = _mm512_max_epi16(vret, ms);
            __m512i h = _mm512_max_epi16(ms, zero);
            _mm512_storeu_si512(hp + i, h);
            __mmask32 kH = _mm512_cmpgt_epi16_mask(h, zero);
            __mmask32 ub = _mm512_cmpgt_epi16_mask(h, vbest);
            vbest = _mm512_mask_blend_epi16(ub, vbest, h);
            vby = _mm512_mask_blend_epi16(ub, vby, vy);
            vbx = _mm512_mask_blend_epi16(ub, vbx, vx);
            __m256i c = _mm256_mask_blend_epi8(kLeft & ~kDown, _mm256_setzero_si256(), cLEFT);
            c = _mm256_mask_blend_epi8(kDown, c, cDOWN);
            __m256i t = _mm256_or_si256(_mm256_or_si256(c, bits32(kEO, W_EO)),
                                        _mm256_or_si256(_mm256_or_si256(bits32(kEE, W_EE), bits32(kFO, W_FO)),
                                                        _mm256_or_si256(bits32(kFE, W_FE), bits32(kH, W_HPOS))));
            _mm256_storeu_si256((__m256i *)(trow + i), t);
            left = h;
            diag = hup;
            vx = _mm512_add_epi16(vx, vone);
        }
        for (int x = x_mid; x < maxlenb; x++) {
            const size_t i = (size_t)x * L;
            __m512i hup = _mm512_loadu_si512(hp + i);
            __m512i ms = _mm512_add_epi16(diag, _mm512_loadu_si512(pr + i));
            __m512i eb = _mm512_sub_epi16(e, vge);
            __m512i fn = _mm512_sub_epi16(left, vgo);
            e = _mm512_max_epi16(eb, fn);
            __mmask32 kEO = _mm512_cmpeq_epi16_mask(e, fn);
            __mmask32 kEE = _mm512_cmpeq_epi16_mask(e, eb);
            __mmask32 kLeft = _mm512_cmpgt_epi16_mask(e, ms);
            ms = _mm512_max_epi16(ms, e);
            __m512i fb = _mm512_sub_epi16(_mm512_loadu_si512(f + i), vge);
            __m512i fn2 = _mm512_sub_epi16(hup, vgo);
            __m512i fv = _mm512_max_epi16(fb, fn2);
            _mm512_storeu_si512(f + i, fv);
            __mmask32 kFO = _mm512_cmpeq_epi16_mask(fv, fn2);
            __mmask32 kFE = _mm512_cmpeq_epi16_mask(fv, fb);
            __mmask32 kDown = _mm512_cmpgt_epi16_mask(fv, ms);
            ms = _mm512_max_epi16(ms, fv);
            __mmask32 valid = _mm512_cmpgt_epi16_mask(vlenb, vx);
            vret = _mm512_mask_max_epi16(vret, valid, vret, ms);
            __m512i h = _mm512_max_epi16(ms, zero);
            _mm512_storeu_si512(hp + i, h);
            __mmask32 kH = _mm512_cmpgt_epi16_mask(h, zero);
            __mmask32 ub = valid & _mm512_cmpgt_epi16_mask(h, vbest);
            vbest = _mm512_mask_blend_epi16(ub, vbest, h);
            vby = _mm512_mask_blend_epi16(ub, vby, vy);
            vbx = _mm512_mask_blend_epi16(ub, vbx, vx);
            __m256i c = _mm256_mask_blend_epi8(kLeft & ~kDown, _mm256_setzero_si256(), cLEFT);
            c = _mm256_mask_blend_epi8(kDown, c, cDOWN);
            __m256i t = _mm256_or_si256(_mm256_or_si256(c, bits32(kEO, W_EO)),
                                        _mm256_or_si256(_mm256_or_si256(bits32(kEE, W_EE), bits32(kFO, W_FO)),
                                                        _mm256_or_si256(bits32(kFE, W_FE), bits32(kH, W_HPOS))));
            _mm256_storeu_si256((__m256i *)(trow + i), t);
            left = h;
            diag = hup;
            vx = _mm512_add_epi16(vx, vone);
        }
    }
    _mm512_storeu_si512(tmp[0], vret);
    _mm512_storeu_si512(tmp[1], vbest);
    _mm512_storeu_si512(tmp[2], vby);
    _mm512_storeu_si512(tmp[3], vbx);
    for (int l = 0; l < L; l++) {
        ret[l] = tmp[0][l] == INT16_MIN ? INT32_MIN : tmp[0][l];
        best[l] = tmp[1][l];
        best_y[l] = tmp[2][l];
        best_x[l] = tmp[3][l];
    }
    if (!work) free(buf);
    return 0;
}

/* -------------------------------- AVX2 -------------------------------- */

/* 16 x i16 lanes holding byte values -> 16 bytes */
T256 static inline void store16b(uint8_t *dst, __m256i v) {
    const __m256i shuf = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1,
                                          0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    __m256i p = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v, shuf), 0x08);
    _mm_storeu_si128((__m128i *)dst, _mm256_castsi256_si128(p));
}

T256 static inline __m256i cmpge16(__m256i a, __m256i b) {
    return _mm256_cmpeq_epi16(_mm256_max_epi16(a, b), a);
}

T256 static inline __m256i bits16v(__m256i mask, int bit) {
    return _mm256_and_si256(mask, _mm256_set1_epi16((short)bit));
}

T256 int eaf_needle16_avx2(int lena, int maxlenb, const uint8_t *arow,
                           const int16_t *prof, const int32_t *lenb,
                           const int16_t *col0, const int16_t *row0,
                           int32_t go, int32_t ge, int32_t ego, int32_t ege, int32_t thr,
                           uint8_t *trace, int32_t *fin /* [16][3] */,
                           void *work)
{
    const int L = 16;
    const size_t w = (size_t)maxlenb * L;
    const size_t need = 3 * w * sizeof(int16_t) + 64;
    int16_t *buf = work ? (int16_t *)work : (int16_t *)amalloc(need);
    if (!buf) return -1;
    int16_t *pm = buf, *px = buf + w, *py = buf + 2 * w;
    for (int x = 0; x < maxlenb; x++) {
        _mm256_storeu_si256((__m256i *)(pm + (size_t)x * L), _mm256_loadu_si256((const __m256i *)(row0 + (size_t)(x * 3) * L)));
        _mm256_storeu_si256((__m256i *)(px + (size_t)x * L), _mm256_loadu_si256((const __m256i *)(row0 + (size_t)(x * 3 + 1) * L)));
        _mm256_storeu_si256((__m256i *)(py + (size_t)x * L), _mm256_loadu_si256((const __m256i *)(row0 + (size_t)(x * 3 + 2) * L)));
    }
    int16_t lc16[16];
    for (int l = 0; l < L; l++) lc16[l] = (int16_t)(lenb[l] - 1);
    const __m256i vgo = _mm256_set1_epi16((short)go), vge = _mm256_set1_epi16((short)ge);
    const __m256i vego = _mm256_set1_epi16((short)ego), vege = _mm256_set1_epi16((short)ege);
    const __m256i vthr = _mm256_set1_epi16((short)thr), vnthr = _mm256_set1_epi16((short)-thr);
    const __m256i vone = _mm256_set1_epi16(1);
    const __m256i lastcol = _mm256_loadu_si256((const __m256i *)lc16);
    int x_mid = min_i32(lenb, L) - 1;
    if (x_mid < 1) x_mid = 1;
    if (x_mid > maxlenb) x_mid = maxlenb;

    for (int y = 1; y < lena; y++) {
        const int lastrow = (y == lena - 1);
        const __m256i vgerow = lastrow ? vege : vge;
        const int16_t *pr = prof + (size_t)arow[y] * w;
        __m256i lm = _mm256_loadu_si256((const __m256i *)(col0 + (size_t)(y * 3) * L));
        __m256i lx = _mm256_loadu_si256((const __m256i *)(col0 + (size_t)(y * 3 + 1) * L));
        __m256i ly = _mm256_loadu_si256((const __m256i *)(col0 + (size_t)(y * 3 + 2) * L));
        __m256i dm = _mm256_loadu_si256((const __m256i *)pm);
        __m256i dx = _mm256_loadu_si256((const __m256i *)px);
        __m256i dy = _mm256_loadu_si256((const __m256i *)py);
        _mm256_storeu_si256((__m256i *)pm, lm);
        _mm256_storeu_si256((__m256i *)px, lx);
        _mm256_storeu_si256((__m256i *)py, ly);
        uint8_t *trow = trace + (size_t)y * w;

        for (int x = 1; x < x_mid; x++) {
            const size_t i = (size_t)x * L;
            __m256i um = _mm256_loadu_si256((const __m256i *)(pm + i));
            __m256i ux = _mm256_loadu_si256((const __m256i *)(px + i));
            __m256i uy = _mm256_loadu_si256((const __m256i *)(py + i));
            __m256i m = _mm256_add_epi16(_mm256_max_epi16(_mm256_max_epi16(dm, dx), dy),
                                         _mm256_loadu_si256((const __m256i *)(pr + i)));
            __m256i og = _mm256_sub_epi16(_mm256_max_epi16(um, ux), vgo);
            __m256i iy = _mm256_max_epi16(og, _mm256_sub_epi16(uy, vge));
            __m256i ix;
            if (lastrow)
                ix = _mm256_max_epi16(_mm256_sub_epi16(lm, vego), _mm256_sub_epi16(lx, vege));
            else
                ix = _mm256_max_epi16(_mm256_sub_epi16(_mm256_max_epi16(lm, ly), vgo),
                                      _mm256_sub_epi16(lx, vge));
            __m256i kL = _mm256_cmpeq_epi16(_mm256_sub_epi16(lx, ix), vgerow);
            __m256i kD = _mm256_cmpeq_epi16(_mm256_sub_epi16(uy, iy), vge);
            __m256i kG = _mm256_and_si256(cmpge16(m, ix), cmpge16(m, iy));
            __m256i inx = _mm256_and_si256(_mm256_cmpgt_epi16(ix, vnthr), _mm256_cmpgt_epi16(vthr, ix));
            __m256i iny = _mm256_and_si256(_mm256_cmpgt_epi16(iy, vnthr), _mm256_cmpgt_epi16(vthr, iy));
            __m256i kEX = _mm256_and_si256(_mm256_cmpeq_epi16(m, ix), inx);
            __m256i kEY = _mm256_and_si256(_mm256_cmpeq_epi16(m, iy), iny);
            __m256i kXY = cmpge16(ix, iy);
            __m256i t = _mm256_or_si256(_mm256_or_si256(bits16v(kL, N_L), bits16v(kD, N_D)),
                                        _mm256_or_si256(_mm256_or_si256(bits16v(kG, N_G), bits16v(kEX, N_EX)),
                                                        _mm256_or_si256(bits16v(kEY, N_EY), bits16v(kXY, N_XY))));
            store16b(trow + i, t);
            _mm256_storeu_si256((__m256i *)(pm + i), m);
            _mm256_storeu_si256((__m256i *)(px + i), ix);
            _mm256_storeu_si256((__m256i *)(py + i), iy);
            lm = m; lx = ix; ly = iy;
            dm = um; dx = ux; dy = uy;
        }
        __m256i vx = _mm256_set1_epi16((short)x_mid);
        for (int x = x_mid; x < maxlenb; x++) {
            const size_t i = (size_t)x * L;
            __m256i um = _mm256_loadu_si256((const __m256i *)(pm + i));
            __m256i ux = _mm256_loadu_si256((const __m256i *)(px + i));
            __m256i uy = _mm256_loadu_si256((const __m256i *)(py + i));
            __m256i m = _mm256_add_epi16(_mm256_max_epi16(_mm256_max_epi16(dm, dx), dy),
                                         _mm256_loadu_si256((const __m256i *)(pr + i)));
            __m256i lc = _mm256_cmpeq_epi16(lastcol, vx);
            __m256i ogA = _mm256_sub_epi16(_mm256_max_epi16(um, ux), vgo);
            __m256i ogB = _mm256_sub_epi16(um, vego);
            __m256i og = _mm256_blendv_epi8(ogA, ogB, lc);
            __m256i gcol = _mm256_blendv_epi8(vge, vege, lc);
            __m256i iy = _mm256_max_epi16(og, _mm256_sub_epi16(uy, gcol));
            __m256i ix;
            if (lastrow)
                ix = _mm256_max_epi16(_mm256_sub_epi16(lm, vego), _mm256_sub_epi16(lx, vege));
            else
                ix = _mm256_max_epi16(_mm256_sub_epi16(_mm256_max_epi16(lm, ly), vgo),
                                      _mm256_sub_epi16(lx, vge));
            __m256i kL = _mm256_cmpeq_epi16(_mm256_sub_epi16(lx, ix), vgerow);
            __m256i kD = _mm256_cmpeq_epi16(_mm256_sub_epi16(uy, iy), gcol);
            __m256i kG = _mm256_and_si256(cmpge16(m, ix), cmpge16(m, iy));
            __m256i inx = _mm256_and_si256(_mm256_cmpgt_epi16(ix, vnthr), _mm256_cmpgt_epi16(vthr, ix));
            __m256i iny = _mm256_and_si256(_mm256_cmpgt_epi16(iy, vnthr), _mm256_cmpgt_epi16(vthr, iy));
            __m256i kEX = _mm256_and_si256(_mm256_cmpeq_epi16(m, ix), inx);
            __m256i kEY = _mm256_and_si256(_mm256_cmpeq_epi16(m, iy), iny);
            __m256i kXY = cmpge16(ix, iy);
            __m256i t = _mm256_or_si256(_mm256_or_si256(bits16v(kL, N_L), bits16v(kD, N_D)),
                                        _mm256_or_si256(_mm256_or_si256(bits16v(kG, N_G), bits16v(kEX, N_EX)),
                                                        _mm256_or_si256(bits16v(kEY, N_EY), bits16v(kXY, N_XY))));
            store16b(trow + i, t);
            _mm256_storeu_si256((__m256i *)(pm + i), m);
            _mm256_storeu_si256((__m256i *)(px + i), ix);
            _mm256_storeu_si256((__m256i *)(py + i), iy);
            lm = m; lx = ix; ly = iy;
            dm = um; dx = ux; dy = uy;
            vx = _mm256_add_epi16(vx, vone);
        }
    }
    for (int l = 0; l < L; l++) {
        size_t i = (size_t)(lenb[l] - 1) * L + l;
        fin[l * 3 + 0] = pm[i];
        fin[l * 3 + 1] = px[i];
        fin[l * 3 + 2] = py[i];
    }
    if (!work) free(buf);
    return 0;
}

T256 int eaf_water16_avx2(int lena, int maxlenb, const uint8_t *arow,
                          const int16_t *prof, const int32_t *lenb,
                          const int16_t *row_h, const int16_t *col_h, const int16_t *maxa0,
                          int32_t go, int32_t ge,
                          uint8_t *trace, int32_t *ret, int32_t *best, int32_t *best_y, int32_t *best_x,
                          void *work)
{
    const int L = 16;
    const size_t w = (size_t)maxlenb * L;
    const size_t need = 2 * w * sizeof(int16_t) + 64;
    int16_t *buf = work ? (int16_t *)work : (int16_t *)amalloc(need);
    if (!buf) return -1;
    int16_t *hp = buf, *f = buf + w;
    const __m256i vgo = _mm256_set1_epi16((short)go), vge = _mm256_set1_epi16((short)ge);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i vone = _mm256_set1_epi16(1);
    for (int x = 0; x < maxlenb; x++) {
        __m256i h = _mm256_loadu_si256((const __m256i *)(row_h + (size_t)x * L));
        _mm256_storeu_si256((__m256i *)(hp + (size_t)x * L), h);
        _mm256_storeu_si256((__m256i *)(f + (size_t)x * L), _mm256_sub_epi16(_mm256_sub_epi16(h, vgo), vge));
    }
    int16_t tmp[4][16];
    for (int l = 0; l < L; l++) {
        tmp[0][l] = (int16_t)lenb[l];
        tmp[1][l] = (int16_t)best[l];
        tmp[2][l] = (int16_t)best_y[l];
        tmp[3][l] = (int16_t)best_x[l];
    }
    const __m256i vlenb = _mm256_loadu_si256((const __m256i *)tmp[0]);
    __m256i vret = _mm256_set1_epi16(INT16_MIN);
    __m256i vbest = _mm256_loadu_si256((const __m256i *)tmp[1]);
    __m256i vby = _mm256_loadu_si256((const __m256i *)tmp[2]);
    __m256i vbx = _mm256_loadu_si256((const __m256i *)tmp[3]);
    const __m256i cLEFT = _mm256_set1_epi16(W_LEFT), cDOWN = _mm256_set1_epi16(W_DOWN);
    int x_mid = min_i32(lenb, L);
    if (x_mid < 1) x_mid = 1;
    if (x_mid > maxlenb) x_mid = maxlenb;

    for (int y = 1; y < lena; y++) {
        const __m256i vy = _mm256_set1_epi16((short)y);
        const int16_t *pr = prof + (size_t)arow[y] * w;
        __m256i left = _mm256_loadu_si256((const __m256i *)(col_h + (size_t)y * L));
        __m256i e = _mm256_loadu_si256((const __m256i *)(maxa0 + (size_t)y * L));
        __m256i up = _mm256_cmpgt_epi16(left, vbest);
        vbest = _mm256_blendv_epi8(vbest, left, up);
        vby = _mm256_blendv_epi8(vby, vy, up);
        vbx = _mm256_blendv_epi8(vbx, zero, up);
        __m256i diag = _mm256_loadu_si256((const __m256i *)hp);
        _mm256_storeu_si256((__m256i *)hp, left);
        uint8_t *trow = trace + (size_t)y * w;
        __m256i vx = vone;

        for (int x = 1; x < x_mid; x++) {
            const size_t i = (size_t)x * L;
            __m256i hup = _mm256_loadu_si256((const __m256i *)(hp + i));
            __m256i ms = _mm256_add_epi16(diag, _mm256_loadu_si256((const __m256i *)(pr + i)));
            __m256i eb = _mm256_sub_epi16(e, vge);
            __m256i fn = _mm256_sub_epi16(left, vgo);
            e = _mm256_max_epi16(eb, fn);
            __m256i kEO = _mm256_cmpeq_epi16(e, fn);
            __m256i kEE = _mm256_cmpeq_epi16(e, eb);
            __m256i kLeft = _mm256_cmpgt_epi16(e, ms);
            ms = _mm256_max_epi16(ms, e);
            __m256i fb = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(f + i)), vge);
            __m256i fn2 = _mm256_sub_epi16(hup, vgo);
            __m256i fv = _mm256_max_epi16(fb, fn2);
            _mm256_storeu_si256((__m256i *)(f + i), fv);
            __m256i kFO = _mm256_cmpeq_epi16(fv, fn2);
            __m256i kFE = _mm256_cmpeq_epi16(fv, fb);
            __m256i kDown = _mm256_cmpgt_epi16(fv, ms);
            ms = _mm256_max_epi16(ms, fv);
            vret = _mm256_max_epi16(vret, ms);
            __m256i h = _mm256_max_epi16(ms, zero);
            _mm256_storeu_si256((__m256i *)(hp + i), h);
            __m256i kH = _mm256_cmpgt_epi16(h, zero);
            __m256i ub = _mm256_cmpgt_epi16(h, vbest);
            vbest = _mm256_blendv_epi8(vbest, h, ub);
            vby = _mm256_blendv_epi8(vby, vy, ub);
            vbx = _mm256_blendv_epi8(vbx, vx, ub);
            __m256i c = _mm256_and_si256(kLeft, cLEFT);
            c = _mm256_blendv_epi8(c, cDOWN, kDown);
            __m256i t = _mm256_or_si256(_mm256_or_si256(c, bits16v(kEO, W_EO)),
                                        _mm256_or_si256(_mm256_or_si256(bits16v(kEE, W_EE), bits16v(kFO, W_FO)),
                                                        _mm256_or_si256(bits16v(kFE, W_FE), bits16v(kH, W_HPOS))));
            store16b(trow + i, t);
            left = h;
            diag = hup;
            vx = _mm256_add_epi16(vx, vone);
        }
        for (int x = x_mid; x < maxlenb; x++) {
            const size_t i = (size_t)x * L;
            __m256i hup = _mm256_loadu_si256((const __m256i *)(hp + i));
            __m256i ms = _mm256_add_epi16(diag, _mm256_loadu_si256((const __m256i *)(pr + i)));
            __m256i eb = _mm256_sub_epi16(e, vge);
            __m256i fn = _mm256_sub_epi16(left, vgo);
            e = _mm256_max_epi16(eb, fn);
            __m256i kEO = _mm256_cmpeq_epi16(e, fn);
            __m256i kEE = _mm256_cmpeq_epi16(e, eb);
            __m256i kLeft = _mm256_cmpgt_epi16(e, ms);
            ms = _mm256_max_epi16(ms, e);
            __m256i fb = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(f + i)), vge);
            __m256i fn2 = _mm256_sub_epi16(hup, vgo);
            __m256i fv = _mm256_max_epi16(fb, fn2);
            _mm256_storeu_si256((__m256i *)(f + i), fv);
            __m256i kFO = _mm256_cmpeq_epi16(fv, fn2);
            __m256i kFE = _mm256_cmpeq_epi16(fv, fb);
            __m256i kDown = _mm256_cmpgt_epi16(fv, ms);
            ms = _mm256_max_epi16(ms, fv);
            __m256i valid = _mm256_cmpgt_epi16(vlenb, vx);
            __m256i rmax = _mm256_max_epi16(vret, ms);
            vret = _mm256_blendv_epi8(vret, rmax, valid);
            __m256i h = _mm256_max_epi16(ms, zero);
            _mm256_storeu_si256((__m256i *)(hp + i), h);
            __m256i kH = _mm256_cmpgt_epi16(h, zero);
            __m256i ub = _mm256_and_si256(valid, _mm256_cmpgt_epi16(h, vbest));
            vbest = _mm256_blendv_epi8(vbest, h, ub);
            vby = _mm256_blendv_epi8(vby, vy, ub);
            vbx = _mm256_blendv_epi8(vbx, vx, ub);
            __m256i c = _mm256_and_si256(kLeft, cLEFT);
            c = _mm256_blendv_epi8(c, cDOWN, kDown);
            __m256i t = _mm256_or_si256(_mm256_or_si256(c, bits16v(kEO, W_EO)),
                                        _mm256_or_si256(_mm256_or_si256(bits16v(kEE, W_EE), bits16v(kFO, W_FO)),
                                                        _mm256_or_si256(bits16v(kFE, W_FE), bits16v(kH, W_HPOS))));
            store16b(trow + i, t);
            left = h;
            diag = hup;
            vx = _mm256_add_epi16(vx, vone);
        }
    }
    _mm256_storeu_si256((__m256i *)tmp[0], vret);
    _mm256_storeu_si256((__m256i *)tmp[1], vbest);
    _mm256_storeu_si256((__m256i *)tmp[2], vby);
    _mm256_storeu_si256((__m256i *)tmp[3], vbx);
    for (int l = 0; l < L; l++) {
        ret[l] = tmp[0][l] == INT16_MIN ? INT32_MIN : tmp[0][l];
        best[l] = tmp[1][l];
        best_y[l] = tmp[2][l];
        best_x[l] = tmp[3][l];
    }
    if (!work) free(buf);
    return 0;
}
