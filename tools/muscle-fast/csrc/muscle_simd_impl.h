/* muscle_simd_impl.h - inter-pair SIMD Pair-HMM forward/backward posterior.
 *
 * One batch = V pairs (X, Y_k) sharing the same X (upstream pair order makes
 * every row i of the pair triangle a run of partners j > i).  Lanes are the
 * partners.  Y_k are RIGHT-aligned in a padded width W = max LY: lane k's
 * column jb corresponds to original column j = jb - s_k with s_k = W - LY_k.
 *  - Backward: the end corner (LX, W) is common to all lanes; cells left of
 *    the lane's j=0 column are never read by lane-valid cells.
 *  - Forward: boundary column j=0 of lane k sits at jb = s_k; it is forced to
 *    the exact upstream boundary values with a per-lane blend (only for the
 *    first smax columns).
 *  - Posterior + EA DP (CalcAlnScoreFlat) run directly in shifted layout:
 *    the EA recurrence is shift invariant with zero padding and every lane's
 *    final cell is (LX, W).
 * Every lane executes exactly the scalar operation sequence of
 * muscle_dp_impl.h (selects instead of branches, explicit FMA), so results
 * are bit-identical to the scalar path and to upstream.
 */
#include <stdlib.h>
#include <string.h>

#if defined(MF_VEC_AVX512)
#define VW 16
typedef __m512 vf;
typedef __mmask16 vm;
#define vf_set1 _mm512_set1_ps
#define vf_load _mm512_loadu_ps
#define vf_loadu _mm512_loadu_ps
#define vf_store _mm512_storeu_ps
#define vf_add _mm512_add_ps
#define vf_sub _mm512_sub_ps
#define vf_mul _mm512_mul_ps
#define vf_min _mm512_min_ps
#define vf_max _mm512_max_ps
#define vf_fma _mm512_fmadd_ps
#define vm_lt(a, b) _mm512_cmp_ps_mask((a), (b), _CMP_LT_OQ)
#define vm_le(a, b) _mm512_cmp_ps_mask((a), (b), _CMP_LE_OQ)
#define vm_ge(a, b) _mm512_cmp_ps_mask((a), (b), _CMP_GE_OQ)
#define vm_eq(a, b) _mm512_cmp_ps_mask((a), (b), _CMP_EQ_OQ)
#define vm_or(a, b) ((vm)((a) | (b)))
#define vm_any(m) ((m) != 0)
#define vm_all(m) ((m) == 0xFFFFu)
#define vm_bits(m) ((uint32_t)(m))
/* select: m ? t : f */
#define vf_sel(m, t, f) _mm512_mask_blend_ps((m), (f), (t))
#define MF_SIMD(n) mf_avx512_##n
#else
#define VW 8
typedef __m256 vf;
typedef __m256 vm;
#define vf_set1 _mm256_set1_ps
#define vf_load _mm256_loadu_ps
#define vf_loadu _mm256_loadu_ps
#define vf_store _mm256_storeu_ps
#define vf_add _mm256_add_ps
#define vf_sub _mm256_sub_ps
#define vf_mul _mm256_mul_ps
#define vf_min _mm256_min_ps
#define vf_max _mm256_max_ps
#define vf_fma _mm256_fmadd_ps
#define vm_lt(a, b) _mm256_cmp_ps((a), (b), _CMP_LT_OQ)
#define vm_le(a, b) _mm256_cmp_ps((a), (b), _CMP_LE_OQ)
#define vm_ge(a, b) _mm256_cmp_ps((a), (b), _CMP_GE_OQ)
#define vm_eq(a, b) _mm256_cmp_ps((a), (b), _CMP_EQ_OQ)
#define vm_or(a, b) _mm256_or_ps((a), (b))
#define vm_any(m) (_mm256_movemask_ps(m) != 0)
#define vm_all(m) (_mm256_movemask_ps(m) == 0xFF)
#define vm_bits(m) ((uint32_t)_mm256_movemask_ps(m))
#define vf_sel(m, t, f) _mm256_blendv_ps((f), (t), (m))
#define MF_SIMD(n) mf_avx2_##n
#endif

typedef struct {
    vf c3, c2, c1, c0;
    vf t1, t25, t45, thr, lz;
} vconst_t;

static inline void vconst_init(vconst_t *c) {
#if defined(MF_VEC_AVX512)
    c->c3 = _mm512_setr_ps(-0.009350833524763f, -0.014532321752540f, -0.004605031767994f, -0.000458661602210f,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    c->c2 = _mm512_setr_ps( 0.130659527668286f,  0.139942324101744f,  0.063427417320019f,  0.009695946122598f,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    c->c1 = _mm512_setr_ps( 0.498799810682272f,  0.495635523139337f,  0.695956496475118f,  0.930734667215156f,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    c->c0 = _mm512_setr_ps( 0.693203116424741f,  0.692140569840976f,  0.514272634594009f,  0.168037164329057f,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
#else
    c->c3 = _mm256_setr_ps(-0.009350833524763f, -0.014532321752540f, -0.004605031767994f, -0.000458661602210f, 0, 0, 0, 0);
    c->c2 = _mm256_setr_ps( 0.130659527668286f,  0.139942324101744f,  0.063427417320019f,  0.009695946122598f, 0, 0, 0, 0);
    c->c1 = _mm256_setr_ps( 0.498799810682272f,  0.495635523139337f,  0.695956496475118f,  0.930734667215156f, 0, 0, 0, 0);
    c->c0 = _mm256_setr_ps( 0.693203116424741f,  0.692140569840976f,  0.514272634594009f,  0.168037164329057f, 0, 0, 0, 0);
#endif
    c->t1 = vf_set1(1.00f);
    c->t25 = vf_set1(2.50f);
    c->t45 = vf_set1(4.50f);
    c->thr = vf_set1(MF_LOG_UNDERFLOW_THRESHOLD);
    c->lz = vf_set1(MF_LOG_ZERO);
}

/* LOGEXP1 with 4-register vpermps piecewise coefficient lookup (zero spills). */
static inline vf v_logexp1(const vconst_t *c, vf x) {
    vm m1 = vm_le(x, c->t1), m2 = vm_le(x, c->t25), m3 = vm_le(x, c->t45);
#if defined(MF_VEC_AVX512)
    __m512i v1 = _mm512_set1_epi32(1);
    __m512i idx = _mm512_set1_epi32(3);
    idx = _mm512_mask_sub_epi32(idx, m3, idx, v1);
    idx = _mm512_mask_sub_epi32(idx, m2, idx, v1);
    idx = _mm512_mask_sub_epi32(idx, m1, idx, v1);
    vf k3 = _mm512_permutexvar_ps(idx, c->c3);
    vf k2 = _mm512_permutexvar_ps(idx, c->c2);
    vf k1 = _mm512_permutexvar_ps(idx, c->c1);
    vf k0 = _mm512_permutexvar_ps(idx, c->c0);
#else
    __m256i idx = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_set1_epi32(3), _mm256_castps_si256(m1)),
        _mm256_add_epi32(_mm256_castps_si256(m2), _mm256_castps_si256(m3)));
    vf k3 = _mm256_permutevar8x32_ps(c->c3, idx);
    vf k2 = _mm256_permutevar8x32_ps(c->c2, idx);
    vf k1 = _mm256_permutevar8x32_ps(c->c1, idx);
    vf k0 = _mm256_permutevar8x32_ps(c->c0, idx);
#endif
    return vf_fma(vf_fma(vf_fma(k3, x, k2), x, k1), x, k0);
}

/* exact vector LOG_ADD: lo/hi formulation equals the scalar branches. */
static inline vf v_log_add(const vconst_t *c, vf x, vf y) {
    vf lo = vf_min(x, y), hi = vf_max(x, y);
    vf d = vf_sub(hi, lo);
    vm pass = vm_or(vm_eq(lo, c->lz), vm_ge(d, c->thr));
    if (vm_all(pass)) return hi;
    vf r = vf_add(v_logexp1(c, d), lo);
    return vf_sel(pass, hi, r);
}

static inline vf v_log_add5(const vconst_t *c, vf a, vf b, vf cc, vf d, vf e) {
    return v_log_add(c, a, v_log_add(c, b, v_log_add(c, cc, v_log_add(c, d, e))));
}

#define ALIGNUP(n) (((n) + 15ull) & ~15ull)

uint64_t MF_SIMD(batch_work_floats)(const mf_pair_task_t *t, uint32_t count) {
    /* worst case over consecutive same-X groups handled in pair_post_batch */
    uint32_t lx = 0, ly = 0;
    for (uint32_t k = 0; k < count; ++k) {
        if (t[k].lx > lx) lx = t[k].lx;
        if (t[k].ly > ly) ly = t[k].ly;
    }
    uint64_t W2 = ly + 2;
    uint64_t f = 0;
    f += ALIGNUP((uint64_t)(lx + 1) * W2 * VW);   /* fm/post matrix */
    f += ALIGNUP(10ull * W2 * VW);                /* rolling rows (interleaved 5 states) */
    f += ALIGNUP(2ull * W2 * VW);                 /* insY fwd/bwd */
    f += ALIGNUP(W2 * VW);                        /* EA dp row */
    f += ALIGNUP(64ull * W2 * VW);                /* QP up to 64 letters */
    return f + 64;
}

/* Process one batch of up to VW pairs sharing X. */
static void MF_SIMD(batch_same_x)(const mf_hmm_t *h, mf_pair_task_t **lane_task, uint32_t nl,
                                  float *work, uint64_t work_floats, const vconst_t *C) {
    const float tSM = h->start[MF_M], tSI = h->start[MF_IX], tSJ = h->start[MF_JX];
    const float tMM = h->trans[MF_M][MF_M], tMI = h->trans[MF_M][MF_IX], tMJ = h->trans[MF_M][MF_JX];
    const float tII = h->trans[MF_IX][MF_IX], tIM = h->trans[MF_IX][MF_M];
    const float tJJ = h->trans[MF_JX][MF_JX], tJM = h->trans[MF_JX][MF_M];
    const float *Ins = h->ins;
    const uint8_t *X = lane_task[0]->x;
    const uint32_t LX = lane_task[0]->lx;
    uint32_t W = 0;
    for (uint32_t k = 0; k < nl; ++k)
        if (lane_task[k]->ly > W) W = lane_task[k]->ly;
    uint32_t LYk[VW], sk[VW];
    const uint8_t *Yk[VW];
    uint32_t smax = 0;
    for (uint32_t k = 0; k < VW; ++k) {
        mf_pair_task_t *t = lane_task[k < nl ? k : nl - 1];
        LYk[k] = t->ly;
        Yk[k] = t->y;
        sk[k] = W - t->ly;
        if (sk[k] > smax) smax = sk[k];
    }
    const uint64_t W2 = W + 2;
    /* distinct letters of X */
    int16_t lmap[256];
    memset(lmap, -1, sizeof(lmap));
    uint32_t nletters = 0;
    uint8_t letters[64];
    for (uint32_t i = 0; i < LX; ++i) {
        uint8_t c = X[i];
        if (lmap[c] < 0) {
            if (nletters == 64) { /* pathological alphabet: fall back to scalar */
                for (uint32_t k = 0; k < nl; ++k) {
                    mf_pair_task_t *t = lane_task[k];
                    t->nnz = MF_SUFFIX(pair_post_scalar)(h, t->x, t->lx, t->y, t->ly, work, t->offsets, t->entries, &t->ea);
                }
                return;
            }
            lmap[c] = (int16_t)nletters;
            letters[nletters++] = c;
        }
    }
    (void)work_floats;
    float *p = work;
    float *fm = p; p += ALIGNUP((uint64_t)(LX + 1) * W2 * VW);
    float *rows = p; p += ALIGNUP(10ull * W2 * VW);
    float *insY = p; p += ALIGNUP(2ull * W2 * VW); /* [jb] for fwd cell jb uses Y[jb-s-1]; bwd col jb uses Y[jb-s] = insY[jb+1] */
    float *dprow = p; p += ALIGNUP(W2 * VW);
    float *qp = p;                                  /* qp[l][jb][lane] = Match[letter l][Y_k[jb - s_k - 1]] */
    const float ins0 = Ins[0];
    for (uint64_t jb = 0; jb < W2; ++jb) {
        for (uint32_t k = 0; k < VW; ++k) {
            int64_t j = (int64_t)jb - (int64_t)sk[k] - 1;
            uint8_t y = (j >= 0 && j < (int64_t)LYk[k]) ? Yk[k][j] : 0;
            insY[jb * VW + k] = (j >= 0 && j < (int64_t)LYk[k]) ? Ins[y] : ins0;
            for (uint32_t l = 0; l < nletters; ++l)
                qp[((uint64_t)l * W2 + jb) * VW + k] = h->match[letters[l] * 256 + y];
        }
    }
    float *ra = rows, *rb = rows + 5 * W2 * VW;
#define RV(r, s, j) ((r) + ((uint64_t)(j) * 5 + (s)) * VW)
#define RVB(r, s, j) ((r) + ((uint64_t)(j) * 3 + (s)) * VW)
    const vf vLZ = vf_set1(MF_LOG_ZERO);
    const vf vtMM = vf_set1(tMM), vtMI = vf_set1(tMI), vtMJ = vf_set1(tMJ), vtII = vf_set1(tII),
             vtIM = vf_set1(tIM), vtJJ = vf_set1(tJJ), vtJM = vf_set1(tJM);
    float jbf[VW];
    (void)jbf;
    /* lane boundary column masks */
    float sf[VW];
    for (uint32_t k = 0; k < VW; ++k) sf[k] = (float)sk[k];
    const vf vs = vf_loadu(sf);
    const vf vs1 = vf_add(vs, vf_set1(1.0f));

    /* ---------------- forward ---------------- */
    float *prv = ra, *cur = rb;
    /* row 0: per lane: jb < s: LZ (unused); jb == s: all LZ; jb > s: M,IX,JX = LZ, IY/JY chain */
    {
        float iy[VW], jy[VW];
        for (uint32_t k = 0; k < VW; ++k) { iy[k] = tSI + Ins[Yk[k][0]]; jy[k] = tSJ + Ins[Yk[k][0]]; }
        for (uint64_t jb = 0; jb < W2; ++jb) {
            for (uint32_t k = 0; k < VW; ++k) {
                int64_t j = (int64_t)jb - (int64_t)sk[k];
                float vm_ = MF_LOG_ZERO, vix = MF_LOG_ZERO, vjx = MF_LOG_ZERO, viy = MF_LOG_ZERO, vjy = MF_LOG_ZERO;
                if (j >= 1 && j <= (int64_t)LYk[k]) {
                    if (j >= 2) {
                        float e = Ins[Yk[k][j - 1]];
                        iy[k] = (iy[k] + e) + tII;
                        jy[k] = (jy[k] + e) + tJJ;
                    }
                    viy = iy[k];
                    vjy = jy[k];
                }
                RV(prv, MF_M, jb)[k] = vm_;
                RV(prv, MF_IX, jb)[k] = vix;
                RV(prv, MF_JX, jb)[k] = vjx;
                RV(prv, MF_IY, jb)[k] = viy;
                RV(prv, MF_JY, jb)[k] = vjy;
            }
            vf_store(fm + jb * VW, vf_load(RV(prv, MF_M, jb)));
        }
    }
    float colIX = tSI + Ins[X[0]], colJX = tSJ + Ins[X[0]];
    vf emit00;
    {
        float e[VW];
        for (uint32_t k = 0; k < VW; ++k) e[k] = tSM + h->match[X[0] * 256 + Yk[k][0]];
        emit00 = vf_loadu(e);
    }
    for (uint32_t i = 1; i <= LX; ++i) {
        if (i >= 2) {
            float e = Ins[X[i - 1]];
            colIX = (colIX + e) + tII;
            colJX = (colJX + e) + tJJ;
        }
        const vf vcolIX = vf_set1(colIX), vcolJX = vf_set1(colJX);
        const uint8_t x = X[i - 1];
        const vf ex = vf_set1(Ins[x]);
        const float *q = qp + (uint64_t)lmap[x] * W2 * VW;
        /* jb = 0: column 0 is either the boundary (s_k == 0) or padding */
        vf cM = vLZ, cIX = vcolIX, cJX = vcolJX, cIY = vLZ, cJY = vLZ;
        vf_store(RV(cur, MF_M, 0), cM); vf_store(RV(cur, MF_IX, 0), cIX); vf_store(RV(cur, MF_JX, 0), cJX);
        vf_store(RV(cur, MF_IY, 0), cIY); vf_store(RV(cur, MF_JY, 0), cJY);
        vf pM = vf_load(RV(prv, MF_M, 0)), pIX = vf_load(RV(prv, MF_IX, 0)), pJX = vf_load(RV(prv, MF_JX, 0)),
           pIY = vf_load(RV(prv, MF_IY, 0)), pJY = vf_load(RV(prv, MF_JY, 0));
        float *frow = fm + (uint64_t)i * W2 * VW;
        vf_store(frow, cM);
        for (uint64_t jb = 1; jb <= W; ++jb) {
            const vf ey = vf_load(insY + jb * VW);
            const vf em = vf_load(q + jb * VW);
            vf nM_ = v_log_add5(C, vf_add(pM, vtMM), vf_add(pIX, vtIM), vf_add(pJX, vtJM), vf_add(pIY, vtIM),
                                vf_add(pJY, vtJM));
            vf m = vf_add(nM_, em);
            vf uM = vf_load(RV(prv, MF_M, jb)), uIX = vf_load(RV(prv, MF_IX, jb)), uJX = vf_load(RV(prv, MF_JX, jb));
            vf nIX = vf_add(v_log_add(C, vf_add(uIX, vtII), vf_add(uM, vtMI)), ex);
            vf nJX = vf_add(v_log_add(C, vf_add(uJX, vtJJ), vf_add(uM, vtMJ)), ex);
            vf nIY = vf_add(v_log_add(C, vf_add(cIY, vtII), vf_add(cM, vtMI)), ey);
            vf nJY = vf_add(v_log_add(C, vf_add(cJY, vtJJ), vf_add(cM, vtMJ)), ey);
            if (jb <= (uint64_t)smax + 1) {
                const vf vjb = vf_set1((float)jb);
                if (i == 1) {
                    vm first = vm_eq(vjb, vs1);
                    m = vf_sel(first, emit00, m);
                }
                vm bnd = vm_eq(vjb, vs);
                if (vm_any(bnd)) {
                    m = vf_sel(bnd, vLZ, m);
                    nIX = vf_sel(bnd, vcolIX, nIX);
                    nJX = vf_sel(bnd, vcolJX, nJX);
                    nIY = vf_sel(bnd, vLZ, nIY);
                    nJY = vf_sel(bnd, vLZ, nJY);
                }
            } else if (i == 1 && jb == 1) {
                m = emit00;
            }
            pM = uM; pIX = uIX; pJX = uJX;
            pIY = vf_load(RV(prv, MF_IY, jb)); pJY = vf_load(RV(prv, MF_JY, jb));
            cM = m; cIX = nIX; cJX = nJX; cIY = nIY; cJY = nJY;
            vf_store(RV(cur, MF_M, jb), cM); vf_store(RV(cur, MF_IX, jb), cIX); vf_store(RV(cur, MF_JX, jb), cJX);
            vf_store(RV(cur, MF_IY, jb), cIY); vf_store(RV(cur, MF_JY, jb), cJY);
            vf_store(frow + jb * VW, cM);
        }
        float *t = prv; prv = cur; cur = t;
    }
    /* total per lane: prv = row LX; lane final cell at jb = W */
    vf vtotal = vLZ;
    {
        const float bend[5] = {tSM, tSI, tSI, tSJ, tSJ};
        for (int s = 0; s < 5; ++s)
            vtotal = v_log_add(C, vtotal, vf_add(vf_load(RV(prv, s, W)), vf_set1(bend[s])));
    }
    /* ---------------- backward + posterior (in place into fm) ---------------- */
    /* Backward only reads M (0), IX (1), JX (2) from row i+1; IY/JY stay in registers. */
    float *nxt = ra, *bc = rb;
    const vf vminsc = vf_set1(mf_u2f(MF_MIN_SPARSE_SCORE_BITS));
    const vf vzero = vf_set1(0.0f), vone = vf_set1(1.0f);
    for (int i = (int)LX; i >= 1; --i) {
        if (i == (int)LX) {
            vf_store(RVB(bc, 0, W), vf_set1(tSM));
            vf_store(RVB(bc, 1, W), vf_set1(tSI));
            vf_store(RVB(bc, 2, W), vf_set1(tSJ));
            vf bIY = vf_set1(tSI), bJY = vf_set1(tSJ);
            for (int jb = (int)W - 1; jb >= 0; --jb) {
                const vf ey = vf_load(insY + (uint64_t)(jb + 1) * VW);
                vf nIY = vf_add(bIY, ey), nJY = vf_add(bJY, ey);
                vf m = v_log_add(C, vf_add(vtMI, nIY), vf_add(vtMJ, nJY));
                bIY = vf_add(vtII, nIY);
                bJY = vf_add(vtJJ, nJY);
                vf_store(RVB(bc, 0, jb), m);
                vf_store(RVB(bc, 1, jb), vLZ);
                vf_store(RVB(bc, 2, jb), vLZ);
            }
        } else {
            const uint8_t x = X[i];
            const vf ex = vf_set1(Ins[x]);
            const float *q = qp + (uint64_t)lmap[x] * W2 * VW;
            vf nIX = vf_add(vf_load(RVB(nxt, 1, W)), ex);
            vf nJX = vf_add(vf_load(RVB(nxt, 2, W)), ex);
            vf bM = v_log_add(C, vf_add(vtMI, nIX), vf_add(vtMJ, nJX));
            vf bIY = vLZ, bJY = vLZ;
            vf_store(RVB(bc, 0, W), bM);
            vf_store(RVB(bc, 1, W), vf_add(vtII, nIX));
            vf_store(RVB(bc, 2, W), vf_add(vtJJ, nJX));
            for (int jb = (int)W - 1; jb >= 0; --jb) {
                const vf ey = vf_load(insY + (uint64_t)(jb + 1) * VW);
                const vf exy = vf_load(q + (uint64_t)(jb + 1) * VW);
                vf nM = vf_add(vf_load(RVB(nxt, 0, jb + 1)), exy);
                vf nIX2 = vf_add(vf_load(RVB(nxt, 1, jb)), ex);
                vf nJX2 = vf_add(vf_load(RVB(nxt, 2, jb)), ex);
                vf nIY = vf_add(bIY, ey);
                vf nJY = vf_add(bJY, ey);
                bM = v_log_add5(C, vf_add(vtMM, nM), vf_add(vtMI, nIX2), vf_add(vtMJ, nJX2), vf_add(vtMI, nIY),
                                vf_add(vtMJ, nJY));
                vf bIX = v_log_add(C, vf_add(vtII, nIX2), vf_add(vtIM, nM));
                vf bJX = v_log_add(C, vf_add(vtJJ, nJX2), vf_add(vtJM, nM));
                bIY = v_log_add(C, vf_add(vtII, nIY), vf_add(vtIM, nM));
                bJY = v_log_add(C, vf_add(vtJJ, nJY), vf_add(vtJM, nM));
                vf_store(RVB(bc, 0, jb), bM);
                vf_store(RVB(bc, 1, jb), bIX);
                vf_store(RVB(bc, 2, jb), bJX);
            }
        }
        /* posterior for row i -> overwrite fm row i (never read again), columns jb (1..W) */
        const float *frow = fm + (uint64_t)i * W2 * VW;
        float *prow = fm + (uint64_t)i * W2 * VW;
        vf_store(prow, vzero);
        for (uint64_t jb = 1; jb <= W; ++jb) {
            vf sc = vf_sub(vf_add(vf_load(frow + jb * VW), vf_load(RVB(bc, 0, jb))), vtotal);
            vm keep = vm_ge(sc, vminsc);
            vf pv = vzero;
            if (vm_any(keep)) {
                float tmp[VW] __attribute__((aligned(64)));
                vf_store(tmp, sc);
                uint32_t bits = vm_bits(keep);
                for (uint32_t k = 0; k < VW; ++k)
                    if (bits & (1u << k)) tmp[k] = tmp[k] >= 0.0f ? 1.0f : mf_expf(tmp[k]);
                    else tmp[k] = 0.0f;
                pv = vf_load(tmp);
            }
            /* lane padding columns (jb <= s_k) must hold exact zeros for the EA DP */
            if (jb <= smax) pv = vf_sel(vm_le(vf_set1((float)jb), vs), vzero, pv);
            vf_store(prow + jb * VW, pv);
        }
        float *t = nxt; nxt = bc; bc = t;
    }
    (void)vone;
    /* ---------------- sparse extraction + EA DP (rows 0..LX-1 of fm hold post) ---------------- */
    uint32_t nnz[VW];
    for (uint32_t k = 0; k < VW; ++k) nnz[k] = 0;
    for (uint64_t jb = 0; jb <= W; ++jb) vf_store(dprow + jb * VW, vzero);
    const vf vmin = vf_set1(MF_MIN_SPARSE_PROB);
    const uint32_t nl_mask = (nl >= 32u) ? ~0u : ((1u << nl) - 1u);
    for (uint32_t i = 1; i <= LX; ++i) {
        const float *prow = fm + (uint64_t)i * W2 * VW;
        for (uint32_t k = 0; k < nl; ++k) lane_task[k]->offsets[i - 1] = nnz[k];
        vf currj1 = vzero;
        vf prevj1 = vf_load(dprow);
        vf_store(dprow, vzero);
        for (uint64_t jb = 1; jb <= W; ++jb) {
            vf pv = vf_load(prow + jb * VW);
            vm sp = vm_ge(pv, vmin);
            if (vm_any(sp)) {
                uint32_t bits = vm_bits(sp) & nl_mask;
                if (bits != 0) {
                    float tmp[VW] __attribute__((aligned(64)));
                    vf_store(tmp, pv);
                    while (bits != 0) {
                        uint32_t k = (uint32_t)__builtin_ctz(bits);
                        mf_entry_t *e = lane_task[k]->entries + nnz[k]++;
                        e->p = tmp[k];
                        e->col = (uint32_t)(jb - sk[k] - 1);
                        bits &= bits - 1;
                    }
                }
            }
            vf prevj = vf_load(dprow + jb * VW);
            vf b = vf_add(prevj1, pv);
            prevj1 = prevj;
            /* Best3(b, prevj, currj1) */
            vm m12 = vm_ge(b, prevj);
            vf v13 = vf_sel(vm_ge(b, currj1), b, currj1);
            vf v23 = vf_sel(vm_ge(prevj, currj1), prevj, currj1);
            currj1 = vf_sel(m12, v13, v23);
            vf_store(dprow + jb * VW, currj1);
        }
    }
    {
        float sc[VW] __attribute__((aligned(64)));
        vf_store(sc, vf_load(dprow + (uint64_t)W * VW));
        for (uint32_t k = 0; k < nl; ++k) {
            mf_pair_task_t *t = lane_task[k];
            t->offsets[LX] = nnz[k];
            t->nnz = nnz[k];
            uint32_t mn = LX < t->ly ? LX : t->ly;
            t->ea = sc[k] / (float)mn;
        }
    }
#undef RV
#undef RVB
}

/* Exact SIMD prefix-max EA DP + traceback (zero horizontal gap penalty).
 * Preserves exact IEEE-754 'B' >= 'X' >= 'Y' tie priority with zero FMA. */
uint32_t MF_SIMD(ea_dp_traceback_simd)(const float *post, uint32_t C1, uint32_t C2,
                                       float *dprows, uint8_t *tb, uint8_t *path, float *score_out) {
    float *oldr = dprows, *newr = dprows + (C2 + 1);
    const uint64_t stride = (uint64_t)C2 + 1;
    memset(oldr, 0, sizeof(float) * stride);
    memset(tb, 'Y', stride);
#ifdef MF_VEC_AVX512
    const __m512i vB = _mm512_set1_epi32('B');
    const __m512i vX = _mm512_set1_epi32('X');
    const __m512i vY = _mm512_set1_epi32('Y');
    const __m512 vzero = _mm512_setzero_ps();
    const __m512i idx_s1 = _mm512_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
    const __m512i idx_s2 = _mm512_setr_epi32(0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
    const __m512i idx_s4 = _mm512_setr_epi32(0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
    const __m512i idx_s8 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i idx_last = _mm512_set1_epi32(15);
    const __m512i idx_yy = _mm512_setr_epi32(16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
    for (uint32_t i = 1; i <= C1; ++i) {
        const float *prow = post + (uint64_t)(i - 1) * C2;
        uint8_t *trow = tb + (uint64_t)i * stride;
        trow[0] = 'X';
        newr[0] = 0.0f;
        __m512 vcarry = vzero;
        uint32_t j = 1;
        for (; j + 16 <= C2 + 1; j += 16) {
            __m512 bb = _mm512_add_ps(_mm512_loadu_ps(oldr + j - 1), _mm512_loadu_ps(prow + j - 1));
            __m512 xx = _mm512_loadu_ps(oldr + j);
            __mmask16 m_ge = _mm512_cmp_ps_mask(bb, xx, _CMP_GE_OQ);
            __m512 v = _mm512_mask_blend_ps(m_ge, xx, bb);
            __m512i c_bx = _mm512_mask_blend_epi32(m_ge, vX, vB);

            __m512 p = _mm512_max_ps(v, _mm512_maskz_permutexvar_ps(0xFFFEu, idx_s1, v));
            p = _mm512_max_ps(p, _mm512_maskz_permutexvar_ps(0xFFFCu, idx_s2, p));
            p = _mm512_max_ps(p, _mm512_maskz_permutexvar_ps(0xFFF0u, idx_s4, p));
            p = _mm512_max_ps(p, _mm512_maskz_permutexvar_ps(0xFF00u, idx_s8, p));
            __m512 nr = _mm512_max_ps(p, vcarry);
            _mm512_storeu_ps(newr + j, nr);

            __m512 yy = _mm512_permutex2var_ps(nr, idx_yy, vcarry);
            vcarry = _mm512_permutexvar_ps(idx_last, nr);

            __mmask16 m_y = _mm512_cmp_ps_mask(yy, v, _CMP_GT_OQ);
            __m512i c_fin = _mm512_mask_blend_epi32(m_y, c_bx, vY);
            _mm_storeu_si128((__m128i *)(trow + j), _mm512_cvtepi32_epi8(c_fin));
        }
        float yy_sc = newr[j - 1];
        for (; j <= C2; ++j) {
            float bb = oldr[j - 1] + prow[j - 1];
            float xx = oldr[j];
            float v = (bb >= xx) ? bb : xx;
            uint8_t c = (bb >= xx) ? 'B' : 'X';
            if (yy_sc > v) { v = yy_sc; c = 'Y'; }
            newr[j] = v;
            yy_sc = v;
            trow[j] = c;
        }
        float *t = oldr; oldr = newr; newr = t;
    }
#else
    const __m256i vB = _mm256_set1_epi32('B');
    const __m256i vX = _mm256_set1_epi32('X');
    const __m256i vY = _mm256_set1_epi32('Y');
    const __m256 vzero = _mm256_setzero_ps();
    for (uint32_t i = 1; i <= C1; ++i) {
        const float *prow = post + (uint64_t)(i - 1) * C2;
        uint8_t *trow = tb + (uint64_t)i * stride;
        trow[0] = 'X';
        newr[0] = 0.0f;
        __m256 vcarry = vzero;
        uint32_t j = 1;
        for (; j + 8 <= C2 + 1; j += 8) {
            __m256 bb = _mm256_add_ps(_mm256_loadu_ps(oldr + j - 1), _mm256_loadu_ps(prow + j - 1));
            __m256 xx = _mm256_loadu_ps(oldr + j);
            __m256 m_ge = _mm256_cmp_ps(bb, xx, _CMP_GE_OQ);
            __m256 v = _mm256_blendv_ps(xx, bb, m_ge);
            __m256i c_bx = _mm256_blendv_epi8(vX, vB, _mm256_castps_si256(m_ge));

            __m256 p = _mm256_max_ps(v, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(v), 4)));
            p = _mm256_max_ps(p, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(p), 8)));
            __m128 p_lo = _mm256_castps256_ps128(p);
            __m128 p3_bcast = _mm_shuffle_ps(p_lo, p_lo, 0xFF);
            p = _mm256_max_ps(p, _mm256_insertf128_ps(vzero, p3_bcast, 1));
            __m256 nr = _mm256_max_ps(p, vcarry);
            _mm256_storeu_ps(newr + j, nr);

            __m128 nr_lo = _mm256_castps256_ps128(nr);
            __m128 nr_hi = _mm256_extractf128_ps(nr, 1);
            __m128 c_lo = _mm256_castps256_ps128(vcarry);
            __m128 yy_lo = _mm_castsi128_ps(_mm_alignr_epi8(_mm_castps_si128(nr_lo), _mm_castps_si128(c_lo), 12));
            __m128 yy_hi = _mm_castsi128_ps(_mm_alignr_epi8(_mm_castps_si128(nr_hi), _mm_castps_si128(nr_lo), 12));
            __m256 yy = _mm256_set_m128(yy_hi, yy_lo);
            vcarry = _mm256_broadcastss_ps(_mm_shuffle_ps(nr_hi, nr_hi, 0xFF));

            __m256 m_y = _mm256_cmp_ps(yy, v, _CMP_GT_OQ);
            __m256i c_fin = _mm256_blendv_epi8(c_bx, vY, _mm256_castps_si256(m_y));
            __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(c_fin), _mm256_extracti128_si256(c_fin, 1));
            __m128i p8 = _mm_packus_epi16(p16, p16);
            _mm_storel_epi64((__m128i *)(trow + j), p8);
        }
        float yy_sc = newr[j - 1];
        for (; j <= C2; ++j) {
            float bb = oldr[j - 1] + prow[j - 1];
            float xx = oldr[j];
            float v = (bb >= xx) ? bb : xx;
            uint8_t c = (bb >= xx) ? 'B' : 'X';
            if (yy_sc > v) { v = yy_sc; c = 'Y'; }
            newr[j] = v;
            yy_sc = v;
            trow[j] = c;
        }
        float *t = oldr; oldr = newr; newr = t;
    }
#endif
    *score_out = oldr[C2];
    int i = (int)C1, j = (int)C2;
    uint32_t n = 0;
    while (!(i == 0 && j == 0)) {
        if (i < 0 || j < 0) break;
        uint8_t c = tb[(uint64_t)i * stride + j];
        path[n++] = c;
        if (c == 'B') { --i; --j; }
        else if (c == 'X') { --i; }
        else { --j; }
    }
    for (uint32_t a = 0, b = n ? n - 1 : 0; a < b; ++a, --b) {
        uint8_t t = path[a]; path[a] = path[b]; path[b] = t;
    }
    return n;
}

/* tasks must be grouped by identical x pointer (consecutive); groups are
 * split into VW-lane batches.  Callers sort partners by descending ly. */
void MF_SIMD(pair_post_batch)(const mf_hmm_t *h, mf_pair_task_t *t, uint32_t count, float *work,
                              uint64_t work_floats) {
    vconst_t C;
    vconst_init(&C);
    uint32_t a = 0;
    while (a < count) {
        uint32_t b = a + 1;
        while (b < count && b - a < VW && t[b].x == t[a].x && t[b].lx == t[a].lx) ++b;
        mf_pair_task_t *lanes[VW];
        memset(lanes, 0, sizeof(lanes));
        uint32_t nl = b - a;
        if (nl == 1 || t[a].lx == 0) {
            for (uint32_t k = a; k < b; ++k)
                t[k].nnz = MF_SUFFIX(pair_post_scalar)(h, t[k].x, t[k].lx, t[k].y, t[k].ly, work, t[k].offsets,
                                                       t[k].entries, &t[k].ea);
        } else {
            for (uint32_t k = 0; k < nl; ++k) lanes[k] = &t[a + k];
            MF_SIMD(batch_same_x)(h, lanes, nl, work, work_floats, &C);
        }
        a = b;
    }
}

