/* Normalised LoLscore and homology probability from the raw alignment outcome (shared by the CPU and CUDA
 * engines, so both report identical numbers). Compiled once, without FMA contraction. */
#include "lol_core.h"
#include "lol_libm.h"
#include "lol_weights.h"
#include <math.h>

static float prob_forward(const float *feat) {
    float x[39];
    for (int i = 0; i < 39; ++i) x[i] = (feat[i] - LOLP_FEAT_MEAN[i]) / LOLP_FEAT_STD[i];
    float h0[32];
    for (int o = 0; o < 32; ++o) {
        float a = LOLP_B0[o];
        const float *wr = &LOLP_W0[(size_t)o * 39];
        /* reference build: products 0..35 rounded separately (SLP-vectorised), last three fused */
        for (int i = 0; i < 36; ++i) a += wr[i] * x[i];
        for (int i = 36; i < 39; ++i) a = __builtin_fmaf(wr[i], x[i], a);
        h0[o] = a > 0.0f ? a : 0.0f;
    }
    float h1[16];
    for (int o = 0; o < 16; ++o) {
        float a = LOLP_B1[o];
        const float *wr = &LOLP_W1[(size_t)o * 32];
        for (int i = 0; i < 32; ++i) a += wr[i] * h0[i];
        h1[o] = a > 0.0f ? a : 0.0f;
    }
    float logit = LOLP_B2;
    for (int i = 0; i < 16; ++i) logit += LOLP_W2[i] * h1[i];
    return 1.0f / (1.0f + lm_expf(-logit));
}

static inline double dsign(double x) { return (x > 0) - (x < 0); }

void lol_finish(const lol_core_out *o, float qq, int qLen, int tLen, int multidomain, lol_result *res) {
    const int al = o->al;
    res->seqid = o->seqIdCnt / (float)al;
    res->qcov = al / (float)qLen;
    res->tcov = al / (float)tLen;
    float raw = (__builtin_fmaf(3.0f, o->maxAA3Di, o->maxLol) * o->normSelf / (float)al) / qq;
    if (multidomain == 0) raw /= pow(qLen * tLen, 0.25);
    res->eval = sqrtf(0.0f < raw ? raw : 0.0f);
    res->qstart = o->qs; res->tstart = o->ts; res->qend = o->qe; res->tend = o->te;
    res->nmatch = al;
    res->alnlen = o->clen;
    res->cigar_len = o->alnN;
    const double bits = __builtin_fma(3.0, (double)o->maxAA3Di, (double)o->maxLol);
    const double evalue = (double)o->normSelf;
    const int alnlen = o->alnlen;
    float feat[39];
    for (int i = 8; i < 39; i++) feat[i] = o->feat[i];
    feat[0] = (float)evalue;
    feat[1] = (float)log(evalue > 1e-300 ? evalue : 1e-300);
    feat[2] = (float)bits;
    feat[3] = (float)(dsign(bits) * log1p(fabs(bits)));
    feat[4] = (float)o->lddt;
    feat[5] = (float)log((double)alnlen + 1.0);
    feat[6] = (float)((double)o->gapopen / (alnlen > 1 ? alnlen : 1));
    feat[7] = (float)((double)o->numGaps / (alnlen > 1 ? alnlen : 1));
    res->score = (int)__builtin_fmaf(prob_forward(feat), 10000.0f, 0.5f);
}

/* ---- tables for the CUDA engine, computed with the CPU arithmetic ---- */
static const int GT_SUBAA[21][21] = {
#include "lol_blosum.inc"
};
static const float GT_M3DI[20][20] = {
#include "lol_m3di.inc"
};

static void fb_params(float go, float ge, float T, float *o) {
    o[0] = lm_expf(go / T);
    o[1] = lm_expf(ge / T);
    const float L1 = 15.0f;
    for (int i = 0; i < 16; i++) {
        float fi = (float)i;
        o[2 + i] = lm_expf(__builtin_fmaf(-fi, ge, __builtin_fmaf(L1, ge, go)) / T);
        o[18 + i] = lm_expf(__builtin_fmaf(L1, ge, -(fi * ge)) / T);
        o[34 + i] = lm_expf(__builtin_fmaf(fi, ge, ge) / T);
    }
}

void lol_gpu_tables(float *ps, float *sd, int sdmax, float *fbpar) {
    for (int qa = 0; qa < 21; qa++)
        for (int qs = 0; qs < 20; qs++)
            for (int ta = 0; ta < 21; ta++)
                for (int ts = 0; ts < 20; ts++)
                    ps[(size_t)(qa * 20 + qs) * 420 + ta * 20 + ts] =
                        (float)__builtin_fma((double)GT_SUBAA[qa][ta], 1.4, (double)GT_M3DI[qs][ts] * 2.1);
    for (int d = -sdmax; d <= sdmax; d++)
        sd[d + sdmax] = (float)(copysign(1.0, (double)d) * (double)lm_logf(1 + fabsf((float)d)));
    fb_params(-6.0f, -3.0f, 2.0f, fbpar);       /* seed search: SA_GO, SA_GE, SA_T */
    fb_params(-1.5f, -0.0f, 4.0f, fbpar + 64);  /* refinement: LOL_GO, LOL_GE, LOL_T */
}
