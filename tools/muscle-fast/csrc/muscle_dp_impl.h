/* muscle_dp_impl.h - scalar exact DP kernels, included by each CPU ISA unit
 * (compiled with different -m flags; arithmetic is identical by construction:
 * -ffp-contract=off + explicit FMA where upstream fuses).
 * Define MF_SUFFIX(name) before including. */
#include <stdlib.h>
#include "muscle_kernels.h"

#define LZ MF_LOG_ZERO

/* ------------------------------------------------------------------ */
/* Reference forward in upstream layout Flat[(i*(LY+1)+j)*5 + s].      */
/* ------------------------------------------------------------------ */
void MF_SUFFIX(fwd_full)(const mf_hmm_t *h, const uint8_t *X, uint32_t LX,
                         const uint8_t *Y, uint32_t LY, float *F) {
    const float tSM = h->start[MF_M], tSI = h->start[MF_IX], tSJ = h->start[MF_JX];
    const float tMM = h->trans[MF_M][MF_M], tMI = h->trans[MF_M][MF_IX], tMJ = h->trans[MF_M][MF_JX];
    const float tII = h->trans[MF_IX][MF_IX], tIM = h->trans[MF_IX][MF_M];
    const float tJJ = h->trans[MF_JX][MF_JX], tJM = h->trans[MF_JX][MF_M];
    const float *Ins = h->ins;
    const uint32_t W = 5 * (LY + 1);
#define FF(i, j, s) F[(uint64_t)(i) * W + 5u * (j) + (s)]
    for (int s = 0; s < 5; ++s) FF(0, 0, s) = LZ;
    FF(1, 1, MF_M) = tSM + h->match[X[0] * 256 + Y[0]];
    FF(1, 0, MF_IX) = tSI + Ins[X[0]];
    FF(1, 0, MF_JX) = tSJ + Ins[X[0]];
    FF(0, 1, MF_IY) = tSI + Ins[Y[0]];
    FF(0, 1, MF_JY) = tSJ + Ins[Y[0]];
    for (uint32_t i = 1; i <= LX; ++i) { FF(i, 0, MF_M) = LZ; FF(i, 0, MF_IY) = LZ; FF(i, 0, MF_JY) = LZ; }
    for (uint32_t j = 1; j <= LY; ++j) { FF(0, j, MF_M) = LZ; FF(0, j, MF_IX) = LZ; FF(0, j, MF_JX) = LZ; }
    /* upstream fast-math build reassociates F + tII + E as (F + E) + tII */
    for (uint32_t i = 1; i < LX; ++i) {
        float e = Ins[X[i]];
        FF(i + 1, 0, MF_IX) = (FF(i, 0, MF_IX) + e) + tII;
        FF(i + 1, 0, MF_JX) = (FF(i, 0, MF_JX) + e) + tJJ;
    }
    for (uint32_t j = 1; j < LY; ++j) {
        float e = Ins[Y[j]];
        FF(0, j + 1, MF_IY) = (FF(0, j, MF_IY) + e) + tII;
        FF(0, j + 1, MF_JY) = (FF(0, j, MF_JY) + e) + tJJ;
    }
    for (uint32_t i = 1; i <= LX; ++i) {
        uint8_t x = X[i - 1];
        float ex = Ins[x];
        const float *mrow = h->match + x * 256;
        for (uint32_t j = 1; j <= LY; ++j) {
            uint8_t y = Y[j - 1];
            float ey = Ins[y];
            if (i == 1 && j == 1) {
                FF(1, 1, MF_M) = tSM + mrow[y];
            } else {
                float a = FF(i - 1, j - 1, MF_M) + tMM;
                float b = FF(i - 1, j - 1, MF_IX) + tIM;
                float c = FF(i - 1, j - 1, MF_JX) + tJM;
                float d = FF(i - 1, j - 1, MF_IY) + tIM;
                float e = FF(i - 1, j - 1, MF_JY) + tJM;
                FF(i, j, MF_M) = mf_log_add5(a, b, c, d, e) + mrow[y];
            }
            float pm_i1j = FF(i - 1, j, MF_M);
            float pm_ij1 = FF(i, j - 1, MF_M);
            FF(i, j, MF_IX) = mf_log_add(FF(i - 1, j, MF_IX) + tII, pm_i1j + tMI) + ex;
            FF(i, j, MF_JX) = mf_log_add(FF(i - 1, j, MF_JX) + tJJ, pm_i1j + tMJ) + ex;
            FF(i, j, MF_IY) = mf_log_add(FF(i, j - 1, MF_IY) + tII, pm_ij1 + tMI) + ey;
            FF(i, j, MF_JY) = mf_log_add(FF(i, j - 1, MF_JY) + tJJ, pm_ij1 + tMJ) + ey;
        }
    }
#undef FF
}

void MF_SUFFIX(bwd_full)(const mf_hmm_t *h, const uint8_t *X, uint32_t LX,
                         const uint8_t *Y, uint32_t LY, float *B) {
    const float tSM = h->start[MF_M], tSI = h->start[MF_IX], tSJ = h->start[MF_JX];
    const float tMM = h->trans[MF_M][MF_M], tMI = h->trans[MF_M][MF_IX], tMJ = h->trans[MF_M][MF_JX];
    const float tII = h->trans[MF_IX][MF_IX], tIM = h->trans[MF_IX][MF_M];
    const float tJJ = h->trans[MF_JX][MF_JX], tJM = h->trans[MF_JX][MF_M];
    const float *Ins = h->ins;
    const uint32_t W = 5 * (LY + 1);
#define BB(i, j, s) B[(uint64_t)(i) * W + 5u * (j) + (s)]
    for (uint32_t i = 0; i < LX; ++i) { BB(i, LY, MF_IY) = LZ; BB(i, LY, MF_JY) = LZ; }
    for (uint32_t j = 0; j < LY; ++j) { BB(LX, j, MF_IX) = LZ; BB(LX, j, MF_JX) = LZ; }
    for (int i = (int)LX; i >= 0; --i) {
        uint8_t x = (i == (int)LX) ? 0 : X[i];
        float ex = Ins[x];
        for (int j = (int)LY; j >= 0; --j) {
            if (i == (int)LX && j == (int)LY) {
                BB(i, j, MF_M) = tSM; BB(i, j, MF_IX) = tSI; BB(i, j, MF_IY) = tSI;
                BB(i, j, MF_JX) = tSJ; BB(i, j, MF_JY) = tSJ;
                continue;
            }
            uint8_t y = (j == (int)LY) ? 0 : Y[j];
            float ey = Ins[y];
            float exy = h->match[x * 256 + y];
            if (i < (int)LX && j < (int)LY) {
                float nM = BB(i + 1, j + 1, MF_M) + exy;
                float nIX = BB(i + 1, j, MF_IX) + ex;
                float nJX = BB(i + 1, j, MF_JX) + ex;
                float nIY = BB(i, j + 1, MF_IY) + ey;
                float nJY = BB(i, j + 1, MF_JY) + ey;
                if (i > 0 && j > 0)
                    BB(i, j, MF_M) = mf_log_add5(tMM + nM, tMI + nIX, tMJ + nJX, tMI + nIY, tMJ + nJY);
                else
                    BB(i, j, MF_M) = LZ;
                if (i > 0) {
                    BB(i, j, MF_IX) = mf_log_add(tII + nIX, tIM + nM);
                    BB(i, j, MF_JX) = mf_log_add(tJJ + nJX, tJM + nM);
                } else {
                    BB(i, j, MF_IX) = LZ;
                    BB(i, j, MF_JX) = LZ;
                }
                if (j > 0) {
                    BB(i, j, MF_IY) = mf_log_add(tII + nIY, tIM + nM);
                    BB(i, j, MF_JY) = mf_log_add(tJJ + nJY, tJM + nM);
                } else {
                    BB(i, j, MF_IY) = LZ;
                    BB(i, j, MF_JY) = LZ;
                }
                continue;
            }
            if (i < (int)LX) {
                if (i > 0) {
                    float nIX = BB(i + 1, j, MF_IX) + ex;
                    float nJX = BB(i + 1, j, MF_JX) + ex;
                    BB(i, j, MF_M) = mf_log_add(tMI + nIX, tMJ + nJX);
                    BB(i, j, MF_IX) = tII + nIX;
                    BB(i, j, MF_JX) = tJJ + nJX;
                } else {
                    BB(i, j, MF_M) = LZ; BB(i, j, MF_IX) = LZ; BB(i, j, MF_JX) = LZ;
                }
            }
            if (j < (int)LY) {
                float nIY = BB(i, j + 1, MF_IY) + ey;
                float nJY = BB(i, j + 1, MF_JY) + ey;
                if (j > 0) {
                    BB(i, j, MF_M) = mf_log_add(tMI + nIY, tMJ + nJY);
                    BB(i, j, MF_IY) = tII + nIY;
                    BB(i, j, MF_JY) = tJJ + nJY;
                } else {
                    BB(i, j, MF_M) = LZ; BB(i, j, MF_IY) = LZ; BB(i, j, MF_JY) = LZ;
                }
            }
        }
    }
#undef BB
}

/* ------------------------------------------------------------------ */
/* Production single-pair posterior: rolling rows, only Fwd M stored.  */
/* work layout: fm[(LX+1)*(LY+1)] | r0[5*(LY+1)] | r1[5*(LY+1)] |     */
/*              post[LX*LY] | dp[LY+1]                                 */
/* ------------------------------------------------------------------ */
static inline uint64_t MF_SUFFIX(work_floats)(uint32_t LX, uint32_t LY) {
    return (uint64_t)(LX + 1) * (LY + 1) + 10ull * (LY + 1) + (uint64_t)LX * LY + (LY + 1) + 16;
}

/* Sparse extraction + EA from dense post. */
static uint32_t MF_SUFFIX(sparse_ea)(const float *post, uint32_t LX, uint32_t LY, float *dp,
                                     uint32_t *offsets, mf_entry_t *entries, float *ea) {
    uint32_t nnz = 0;
    for (uint32_t i = 0; i < LX; ++i) {
        offsets[i] = nnz;
        const float *row = post + (uint64_t)i * LY;
        for (uint32_t j = 0; j < LY; ++j) {
            float p = row[j];
            if (p >= MF_MIN_SPARSE_PROB) {
                entries[nnz].p = p;
                entries[nnz].col = j;
                ++nnz;
            }
        }
    }
    offsets[LX] = nnz;
    /* CalcAlnScoreFlat */
    for (uint32_t j = 0; j <= LY; ++j) dp[j] = 0;
    const float *pp = post;
    for (uint32_t i = 1; i <= LX; ++i) {
        float currj1 = 0;
        float prevj1 = dp[0];
        dp[0] = 0;
        for (uint32_t j = 1; j <= LY; ++j) {
            float prevj = dp[j];
            float p = *pp++;
            float b = prevj1 + p;
            prevj1 = dp[j];
            currj1 = mf_best3(b, prevj, currj1);
            dp[j] = currj1;
        }
    }
    float score = dp[LY];
    uint32_t mn = LX < LY ? LX : LY;
    *ea = score / (float)mn;
    return nnz;
}

static uint32_t MF_SUFFIX(pair_post_scalar)(const mf_hmm_t *h, const uint8_t *X, uint32_t LX,
                                            const uint8_t *Y, uint32_t LY, float *work,
                                            uint32_t *offsets, mf_entry_t *entries, float *ea) {
    const float tSM = h->start[MF_M], tSI = h->start[MF_IX], tSJ = h->start[MF_JX];
    const float tMM = h->trans[MF_M][MF_M], tMI = h->trans[MF_M][MF_IX], tMJ = h->trans[MF_M][MF_JX];
    const float tII = h->trans[MF_IX][MF_IX], tIM = h->trans[MF_IX][MF_M];
    const float tJJ = h->trans[MF_JX][MF_JX], tJM = h->trans[MF_JX][MF_M];
    const float *Ins = h->ins;
    const uint32_t W = LY + 1;
    float *fm = work;
    float *ra = fm + (uint64_t)(LX + 1) * W;
    float *rb = ra + 5 * W;
    float *post = rb + 5 * W;
    float *dp = post + (uint64_t)LX * LY;

    /* ---------------- forward ---------------- */
    float *prv = ra, *cur = rb;
#define P_(s, j) prv[(s) * W + (j)]
#define C_(s, j) cur[(s) * W + (j)]
    /* row 0 */
    for (int s = 0; s < 5; ++s) P_(s, 0) = LZ;
    for (uint32_t j = 1; j <= LY; ++j) { P_(MF_M, j) = LZ; P_(MF_IX, j) = LZ; P_(MF_JX, j) = LZ; }
    if (LY >= 1) {
        P_(MF_IY, 1) = tSI + Ins[Y[0]];
        P_(MF_JY, 1) = tSJ + Ins[Y[0]];
        for (uint32_t j = 1; j < LY; ++j) {
            float e = Ins[Y[j]];
            P_(MF_IY, j + 1) = (P_(MF_IY, j) + e) + tII;
            P_(MF_JY, j + 1) = (P_(MF_JY, j) + e) + tJJ;
        }
    }
    for (uint32_t j = 0; j <= LY; ++j) fm[j] = P_(MF_M, j);
    float colIX = tSI + Ins[X[0]], colJX = tSJ + Ins[X[0]];
    const float emit00 = tSM + h->match[X[0] * 256 + Y[0]];
    for (uint32_t i = 1; i <= LX; ++i) {
        if (i >= 2) {
            float e = Ins[X[i - 1]];
            colIX = (colIX + e) + tII;
            colJX = (colJX + e) + tJJ;
        }
        C_(MF_M, 0) = LZ; C_(MF_IY, 0) = LZ; C_(MF_JY, 0) = LZ;
        C_(MF_IX, 0) = colIX; C_(MF_JX, 0) = colJX;
        uint8_t x = X[i - 1];
        float ex = Ins[x];
        const float *mrow = h->match + x * 256;
        for (uint32_t j = 1; j <= LY; ++j) {
            uint8_t y = Y[j - 1];
            float ey = Ins[y];
            float m;
            if (i == 1 && j == 1) {
                m = emit00;
            } else {
                float a = P_(MF_M, j - 1) + tMM;
                float b = P_(MF_IX, j - 1) + tIM;
                float c = P_(MF_JX, j - 1) + tJM;
                float d = P_(MF_IY, j - 1) + tIM;
                float e = P_(MF_JY, j - 1) + tJM;
                m = mf_log_add5(a, b, c, d, e) + mrow[y];
            }
            C_(MF_M, j) = m;
            float pm_i1j = P_(MF_M, j);
            float pm_ij1 = C_(MF_M, j - 1);
            C_(MF_IX, j) = mf_log_add(P_(MF_IX, j) + tII, pm_i1j + tMI) + ex;
            C_(MF_JX, j) = mf_log_add(P_(MF_JX, j) + tJJ, pm_i1j + tMJ) + ex;
            C_(MF_IY, j) = mf_log_add(C_(MF_IY, j - 1) + tII, pm_ij1 + tMI) + ey;
            C_(MF_JY, j) = mf_log_add(C_(MF_JY, j - 1) + tJJ, pm_ij1 + tMJ) + ey;
        }
        float *frow = fm + (uint64_t)i * W;
        for (uint32_t j = 0; j <= LY; ++j) frow[j] = C_(MF_M, j);
        float *t = prv; prv = cur; cur = t;
    }
    /* total: prv holds row LX */
    float total = LZ;
    {
        const float bend[5] = {tSM, tSI, tSI, tSJ, tSJ};
        for (int s = 0; s < 5; ++s) total = mf_log_add(total, P_(s, LY) + bend[s]);
    }
#undef P_
#undef C_
    /* ---------------- backward + posterior ---------------- */
    float *nxt = ra, *bc = rb; /* nxt = row i+1, bc = row i */
#define N_(s, j) nxt[(s) * W + (j)]
#define B_(s, j) bc[(s) * W + (j)]
    for (int i = (int)LX; i >= 1; --i) {
        uint8_t x = (i == (int)LX) ? 0 : X[i];
        float ex = Ins[x];
        const float *mrow = h->match + x * 256;
        if (i == (int)LX) {
            B_(MF_M, LY) = tSM; B_(MF_IX, LY) = tSI; B_(MF_IY, LY) = tSI;
            B_(MF_JX, LY) = tSJ; B_(MF_JY, LY) = tSJ;
            for (int j = (int)LY - 1; j >= 0; --j) {
                float ey = Ins[Y[j]];
                B_(MF_IX, j) = LZ; B_(MF_JX, j) = LZ;
                float nIY = B_(MF_IY, j + 1) + ey;
                float nJY = B_(MF_JY, j + 1) + ey;
                if (j > 0) {
                    B_(MF_M, j) = mf_log_add(tMI + nIY, tMJ + nJY);
                    B_(MF_IY, j) = tII + nIY;
                    B_(MF_JY, j) = tJJ + nJY;
                } else {
                    B_(MF_M, j) = LZ; B_(MF_IY, j) = LZ; B_(MF_JY, j) = LZ;
                }
            }
        } else {
            /* j == LY */
            {
                float nIX = N_(MF_IX, LY) + ex;
                float nJX = N_(MF_JX, LY) + ex;
                B_(MF_M, LY) = mf_log_add(tMI + nIX, tMJ + nJX);
                B_(MF_IX, LY) = tII + nIX;
                B_(MF_JX, LY) = tJJ + nJX;
                B_(MF_IY, LY) = LZ; B_(MF_JY, LY) = LZ;
            }
            for (int j = (int)LY - 1; j >= 0; --j) {
                uint8_t y = Y[j];
                float ey = Ins[y];
                float exy = mrow[y];
                float nM = N_(MF_M, j + 1) + exy;
                float nIX = N_(MF_IX, j) + ex;
                float nJX = N_(MF_JX, j) + ex;
                float nIY = B_(MF_IY, j + 1) + ey;
                float nJY = B_(MF_JY, j + 1) + ey;
                if (j > 0)
                    B_(MF_M, j) = mf_log_add5(tMM + nM, tMI + nIX, tMJ + nJX, tMI + nIY, tMJ + nJY);
                else
                    B_(MF_M, j) = LZ;
                B_(MF_IX, j) = mf_log_add(tII + nIX, tIM + nM);
                B_(MF_JX, j) = mf_log_add(tJJ + nJX, tJM + nM);
                if (j > 0) {
                    B_(MF_IY, j) = mf_log_add(tII + nIY, tIM + nM);
                    B_(MF_JY, j) = mf_log_add(tJJ + nJY, tJM + nM);
                } else {
                    B_(MF_IY, j) = LZ; B_(MF_JY, j) = LZ;
                }
            }
        }
        /* posterior row i-1 */
        const float *frow = fm + (uint64_t)i * W;
        float *prow = post + (uint64_t)(i - 1) * LY;
        for (uint32_t j = 1; j <= LY; ++j)
            prow[j - 1] = mf_post_value(frow[j], B_(MF_M, j), total);
        float *t = nxt; nxt = bc; bc = t;
    }
#undef N_
#undef B_
    return MF_SUFFIX(sparse_ea)(post, LX, LY, dp, offsets, entries, ea);
}

/* ------------------------------------------------------------------ */
/* Consistency (one pair).                                            */
/* ------------------------------------------------------------------ */
static inline void MF_SUFFIX(cons_tile_step)(
    const uint32_t *oa, const mf_entry_t *ea,
    const uint32_t *ob, const mf_entry_t *eb,
    const uint32_t *act_x, const uint32_t *ylo, const uint32_t *yhi,
    uint32_t nact, uint32_t LY, float *post) {
    for (uint32_t r = 0; r < nact; ++r) {
        const uint32_t x = act_x[r];
        const uint32_t a0 = oa[x], a1 = oa[x + 1];
        if (a0 == a1) continue;
        float *prow = post + (uint64_t)r * LY;
        const uint32_t lo = ylo[r], hi = yhi[r];
        for (uint32_t a = a0; a < a1; ++a) {
            const float p1 = ea[a].p;
            const uint32_t z = ea[a].col;
            const uint32_t b0 = ob[z], b1 = ob[z + 1];
            if (b0 == b1 || eb[b1 - 1].col < lo || eb[b0].col > hi) continue;
            for (uint32_t b = b0; b < b1; ++b)
                prow[eb[b].col] = MF_FMAF(p1, eb[b].p, prow[eb[b].col]);
        }
    }
}

/* Bx=16 row-tiled L1D-resident consistency using CSR + CSC transposes.
 * Accumulates each 16-row strip in exact ascending (Z, z) order with
 * [ylo, yhi] coarse bounding-box skipping, then extracts XY nonzeros. */
void MF_SUFFIX(cons_pair)(const mf_sparse_store_t *s, uint32_t X, uint32_t Y, float inv_n,
                          float *out, float *post) {
    const uint32_t N = s->nseq;
    const uint64_t pxy = mf_pair_index(N, X, Y);
    const uint32_t LX = s->seq_len[X];
    const uint32_t LY = s->seq_len[Y];
    const uint32_t *off_xy = s->offsets + s->row_off[pxy];
    const mf_entry_t *ent_xy = s->entries + s->ent_off[pxy];

    for (uint32_t x0 = 0; x0 < LX; x0 += 16u) {
        const uint32_t x1 = (x0 + 16u < LX) ? (x0 + 16u) : LX;
        uint32_t act_x[16], ylo[16], yhi[16];
        uint32_t nact = 0;
        for (uint32_t x = x0; x < x1; ++x) {
            const uint32_t k0 = off_xy[x], k1 = off_xy[x + 1];
            if (k0 < k1) {
                act_x[nact] = x;
                ylo[nact] = ent_xy[k0].col;
                yhi[nact] = ent_xy[k1 - 1].col;
                ++nact;
            }
        }
        if (nact == 0) continue;

        memset(post, 0, sizeof(float) * (uint64_t)nact * LY);
        for (uint32_t r = 0; r < nact; ++r) {
            const uint32_t x = act_x[r];
            float *prow = post + (uint64_t)r * LY;
            for (uint32_t k = off_xy[x]; k < off_xy[x + 1]; ++k)
                prow[ent_xy[k].col] = ent_xy[k].p * 2.0f;
        }

        for (uint32_t Z = 0; Z < X; ++Z) {
            /* ZX^T (CSC: row=x, col=z strictly ascending) and ZY (CSR: row=z, col=y) */
            const uint64_t pzx = mf_pair_index(N, Z, X);
            const uint64_t pzy = mf_pair_index(N, Z, Y);
            MF_SUFFIX(cons_tile_step)(
                s->toffsets + s->trow_off[pzx], s->tentries + s->ent_off[pzx],
                s->offsets + s->row_off[pzy], s->entries + s->ent_off[pzy],
                act_x, ylo, yhi, nact, LY, post);
        }
        for (uint32_t Z = X + 1; Z < Y; ++Z) {
            /* XZ (CSR: row=x, col=z) and ZY (CSR: row=z, col=y) */
            const uint64_t pxz = mf_pair_index(N, X, Z);
            const uint64_t pzy = mf_pair_index(N, Z, Y);
            MF_SUFFIX(cons_tile_step)(
                s->offsets + s->row_off[pxz], s->entries + s->ent_off[pxz],
                s->offsets + s->row_off[pzy], s->entries + s->ent_off[pzy],
                act_x, ylo, yhi, nact, LY, post);
        }
        for (uint32_t Z = Y + 1; Z < N; ++Z) {
            /* XZ (CSR: row=x, col=z) and YZ^T (CSC: row=z, col=y) */
            const uint64_t pxz = mf_pair_index(N, X, Z);
            const uint64_t pyz = mf_pair_index(N, Y, Z);
            MF_SUFFIX(cons_tile_step)(
                s->offsets + s->row_off[pxz], s->entries + s->ent_off[pxz],
                s->toffsets + s->trow_off[pyz], s->tentries + s->ent_off[pyz],
                act_x, ylo, yhi, nact, LY, post);
        }

        for (uint32_t r = 0; r < nact; ++r) {
            const uint32_t x = act_x[r];
            const float *prow = post + (uint64_t)r * LY;
            for (uint32_t k = off_xy[x]; k < off_xy[x + 1]; ++k)
                out[k] = prow[ent_xy[k].col] * inv_n;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Profile-profile alignment                                          */
/* ------------------------------------------------------------------ */
void MF_SUFFIX(build_post_slice)(const mf_sparse_store_t *s,
                                 uint32_t a_lo, uint32_t a_hi,
                                 const uint32_t *smi1, const uint32_t *p2c1, const uint64_t *p2c1_off,
                                 uint32_t n2, const uint32_t *smi2, const uint32_t *p2c2, const uint64_t *p2c2_off,
                                 uint32_t C1, uint32_t C2, float *post) {
    const uint32_t N = s->nseq;
    memset(post, 0, sizeof(float) * (uint64_t)C1 * C2);
    for (uint32_t a = a_lo; a < a_hi; ++a) {
        const uint32_t S1 = smi1[a];
        const uint32_t *pc1 = p2c1 + p2c1_off[a];
        for (uint32_t b = 0; b < n2; ++b) {
            const uint32_t S2 = smi2[b];
            const uint32_t *pc2 = p2c2 + p2c2_off[b];
            if (S1 < S2) {
                uint64_t p = mf_pair_index(N, S1, S2);
                const uint32_t LX = s->seq_len[S1];
                const uint32_t *off = s->offsets + s->row_off[p];
                const mf_entry_t *ent = s->entries + s->ent_off[p];
                for (uint32_t i = 0; i < LX; ++i) {
                    float *prow = post + (uint64_t)pc1[i] * C2;
                    for (uint32_t k = off[i]; k < off[i + 1]; ++k)
                        prow[pc2[ent[k].col]] += ent[k].p;
                }
            } else {
                uint64_t p = mf_pair_index(N, S2, S1);
                const uint32_t LX = s->seq_len[S2];
                const uint32_t *off = s->offsets + s->row_off[p];
                const mf_entry_t *ent = s->entries + s->ent_off[p];
                for (uint32_t i = 0; i < LX; ++i) {
                    const uint32_t col2 = pc2[i];
                    for (uint32_t k = off[i]; k < off[i + 1]; ++k)
                        post[(uint64_t)pc1[ent[k].col] * C2 + col2] += ent[k].p;
                }
            }
        }
    }
}

void MF_SUFFIX(build_post_rows)(const mf_sparse_store_t *s,
                                uint32_t c1_lo, uint32_t c1_hi,
                                uint32_t n1, const uint32_t *smi1, const uint32_t *p2c1, const uint64_t *p2c1_off,
                                const uint32_t *pos_lo1, const uint32_t *pos_hi1,
                                uint32_t n2, const uint32_t *smi2, const uint32_t *p2c2, const uint64_t *p2c2_off,
                                uint32_t C2, float *post_strip) {
    const uint32_t N = s->nseq;
    const uint32_t nrows = c1_hi - c1_lo;
    memset(post_strip, 0, sizeof(float) * (uint64_t)nrows * C2);
    const int have_csc = (s->trow_off != NULL && s->toffsets != NULL && s->tentries != NULL);
    for (uint32_t a = 0; a < n1; ++a) {
        const uint32_t i0 = pos_lo1[a], i1 = pos_hi1[a];
        if (i0 >= i1) continue;
        const uint32_t S1 = smi1[a];
        const uint32_t *pc1 = p2c1 + p2c1_off[a];
        for (uint32_t b = 0; b < n2; ++b) {
            const uint32_t S2 = smi2[b];
            const uint32_t *pc2 = p2c2 + p2c2_off[b];
            if (S1 < S2) {
                uint64_t p = mf_pair_index(N, S1, S2);
                const uint32_t *off = s->offsets + s->row_off[p];
                const mf_entry_t *ent = s->entries + s->ent_off[p];
                for (uint32_t i = i0; i < i1; ++i) {
                    float *prow = post_strip + (uint64_t)(pc1[i] - c1_lo) * C2;
                    for (uint32_t k = off[i]; k < off[i + 1]; ++k)
                        prow[pc2[ent[k].col]] += ent[k].p;
                }
            } else if (have_csc) {
                uint64_t p = mf_pair_index(N, S2, S1);
                const uint32_t *off = s->toffsets + s->trow_off[p];
                const mf_entry_t *ent = s->tentries + s->ent_off[p];
                for (uint32_t i = i0; i < i1; ++i) {
                    float *prow = post_strip + (uint64_t)(pc1[i] - c1_lo) * C2;
                    for (uint32_t k = off[i]; k < off[i + 1]; ++k)
                        prow[pc2[ent[k].col]] += ent[k].p;
                }
            } else {
                uint64_t p = mf_pair_index(N, S2, S1);
                const uint32_t LX = s->seq_len[S2];
                const uint32_t *off = s->offsets + s->row_off[p];
                const mf_entry_t *ent = s->entries + s->ent_off[p];
                for (uint32_t i = 0; i < LX; ++i) {
                    const uint32_t col2 = pc2[i];
                    for (uint32_t k = off[i]; k < off[i + 1]; ++k) {
                        uint32_t col1 = pc1[ent[k].col];
                        if (col1 >= c1_lo && col1 < c1_hi)
                            post_strip[(uint64_t)(col1 - c1_lo) * C2 + col2] += ent[k].p;
                    }
                }
            }
        }
    }
}

uint32_t MF_SUFFIX(ea_dp_traceback)(const float *post, uint32_t C1, uint32_t C2,
                                    float *dprows, uint8_t *tb, uint8_t *path, float *score_out) {
    float *oldr = dprows, *newr = dprows + (C2 + 1);
    uint8_t *tp = tb;
    for (uint32_t j = 0; j <= C2; ++j) { oldr[j] = 0; *tp++ = 'Y'; }
    const float *pp = post;
    for (uint32_t i = 1; i <= C1; ++i) {
        *tp++ = 'X';
        newr[0] = 0;
        for (uint32_t j = 1; j <= C2; ++j) {
            float bb = oldr[j - 1] + *pp++;
            float xx = oldr[j];
            float yy = newr[j - 1];
            float best;
            uint8_t c;
            if (bb >= xx) {
                if (bb >= yy) { best = bb; c = 'B'; } else { best = yy; c = 'Y'; }
            } else {
                if (xx >= yy) { best = xx; c = 'X'; } else { best = yy; c = 'Y'; }
            }
            newr[j] = best;
            *tp++ = c;
        }
        float *t = oldr; oldr = newr; newr = t;
    }
    *score_out = oldr[C2];
    int i = (int)C1, j = (int)C2;
    uint32_t n = 0;
    while (!(i == 0 && j == 0)) {
        if (i < 0 || j < 0) break;
        uint8_t c = tb[(uint64_t)i * (C2 + 1) + j];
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

uint32_t MF_SUFFIX(align_profiles)(const mf_sparse_store_t *s,
                                   uint32_t n1, const uint32_t *smi1, const uint32_t *p2c1, const uint64_t *p2c1_off,
                                   uint32_t n2, const uint32_t *smi2, const uint32_t *p2c2, const uint64_t *p2c2_off,
                                   uint32_t C1, uint32_t C2, float *post, float *dprows, uint8_t *tb,
                                   uint8_t *path, float *score_out) {
    MF_SUFFIX(build_post_slice)(s, 0, n1, smi1, p2c1, p2c1_off, n2, smi2, p2c2, p2c2_off, C1, C2, post);
    return MF_SUFFIX(ea_dp_traceback)(post, C1, C2, dprows, tb, path, score_out);
}
#undef LZ
