/* lolalign-fast core engine: probabilistic LoL-align pairwise structure alignment.
 * Algorithm: LoL-align (Reifenrath et al., Nature Methods 2026), as shipped in Foldseek (GPL-3.0).
 * This is an independent C implementation that reproduces the reference arithmetic. */
#ifndef LOL_CORE_H
#define LOL_CORE_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One prepared chain. All arrays have length len (coords are the quantized C-alpha coordinates). */
typedef struct {
    int len;
    const float *x, *y, *z;
    const uint8_t *aa;   /* amino-acid numbers (BLOSUM62 alphabet order ACDEFGHIKLMNPQRSTVWYX) */
    const uint8_t *ss;   /* 3Di state numbers 0..19 */
    const char *seq;     /* amino-acid letters (for sequence identity) */
} lol_chain;

typedef struct {
    float eval;        /* normalised LoLscore */
    int score;         /* homology probability * 10000 (rounded) */
    float seqid;
    float qcov, tcov;
    int qstart, qend, tstart, tend; /* 0-based inclusive */
    int alnlen;        /* length of the compressed CIGAR string (reference semantics) */
    int nmatch;        /* aligned pairs */
    int cigar_len;     /* uncompressed M/I/D ops written to cigar */
} lol_result;

typedef struct lol_ws lol_ws;

/* Workspace sized for chains up to max_len residues. */
lol_ws *lol_ws_new(int max_len);
void lol_ws_free(lol_ws *w);
/* Prepare query-dependent state (distance matrix, self score, LDDT/probability tables).
 * Returns the query self score used to normalise the LoLscore. */
float lol_set_query(lol_ws *w, const lol_chain *q, int multidomain);
/* Align the current query against target t. cigar (may be NULL) receives up to max_len*2 ops. */
void lol_align(lol_ws *w, const lol_chain *t, int multidomain, lol_result *res, char *cigar);
/* Finish an alignment from the best anchor flags (aqb[qLen], atb[tLen]; non-zero = aligned) and the raw
 * LoL / 3Di+AA / self-normalised scores (used by the CUDA path; lol_align calls it internally). */
void lol_post(lol_ws *w, const lol_chain *t, int multidomain, const uint8_t *aqb, const uint8_t *atb, int al,
              float maxLol, float maxAA3Di, float normSelf, lol_result *res, char *cigar);
/* Raw outcome of one alignment, before normalisation and the homology-probability network.
 * Produced by the CPU engine and by the CUDA kernel; turned into a lol_result by lol_finish. */
typedef struct {
    float maxLol, maxAA3Di, normSelf, seqIdCnt;
    int al;                      /* aligned pairs */
    int qs, qe, ts, te;          /* 0-based inclusive */
    int clen;                    /* compressed CIGAR length */
    int alnN;                    /* uncompressed ops from the first match */
    int alnlen, gapopen, numGaps;
    double lddt;
    float feat[39];              /* probability features; entries 8..38 filled by the engine */
} lol_core_out;
void lol_finish(const lol_core_out *o, float qq, int qLen, int tLen, int multidomain, lol_result *res);

/* Tables for the CUDA engine (computed on the host with the CPU arithmetic): pair scores ps[420*420] indexed
 * [(qaa*20+q3di)*420 + taa*20+t3di]; signed log sequence separations sd[d+sdmax] for |d| <= sdmax;
 * forward-backward constants fbpar[128] (seed pass at 0, refinement pass at 64: exp_go, exp_ge, vj[16], wj[16], ege[16]). */
void lol_gpu_tables(float *ps, float *sd, int sdmax, float *fbpar);

/* Identity result (query aligned to itself). */
void lol_identity(const lol_chain *q, lol_result *res, char *cigar);

/* 3Di encoder: states (0..19) from backbone coordinates (double precision, NaN for missing atoms). */
void lol_threedi(int len, const double *ca, const double *n, const double *c, double *cb, uint8_t *states);

/* Select the CPU kernel (call once before anything else). Returns the level or -1 on a bad LOLALIGN_ISA. */
int lol_init(void);
/* CPU feature level in use: 0 scalar, 2 AVX2, 3 AVX-512 */
int lol_isa_level(void);

/* Instrumentation counters (cells of forward-backward, MLP evaluations) */
typedef struct { uint64_t fwbw_cells, mlp_evals, fwbw_calls, iters; } lol_stats;
void lol_get_stats(lol_ws *w, lol_stats *s);

#ifdef __cplusplus
}
#endif
#endif
