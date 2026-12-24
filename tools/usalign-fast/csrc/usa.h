/* usalign-fast: clean-room pure-C11 + SIMD + optional CUDA engine for
 * US-align (Zhang, Shine, Pyle & Zhang, Nature Methods 2022). */
#ifndef USA_H
#define USA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int fast;         /* -fast : reduced search iterations */
    int ave;          /* -a T  : normalized by average length */
    int fix;          /* -u/-L : normalized by user length */
    float l_fix;
    int dfix;         /* -d    : scaled by user d0 */
    float d0_fix;
    int is_rna;       /* 1 = RNA/DNA (C3' + RNA d0 formula), 0 = protein (CA) */
    int se;           /* -se   : no superposition */
    int stick;        /* -I    : fixed user alignment */
    int seed;         /* -i    : user alignment as extra seed */
    float tm_cut;     /* -TMcut (<=0 disabled) */
} usa_opts;

/* One 1-based backbone trace (index 0 unused). */
typedef struct {
    int n;
    const float *x, *y, *z;
    const int *resi;
    int is_rna;
} usa_chain;

typedef struct {
    float tm1, tm2;
    float tm_ave, tm_fix, tm_d0;
    float d0_1, d0_2, d0_ave, d0_fix_out;
    float rmsd;
    int l_ali;
    double u[3][3], t[3];
    int have_matrix;
    /* Caller-allocated buffers of length >= min(n1, n2) + 1 (1-based) */
    int *m1, *m2;
    float *dpair;
} usa_result;

typedef struct usa_ws usa_ws;

usa_ws *usa_ws_new(void);
void usa_ws_free(usa_ws *w);

/* Exact d0(L) for protein or RNA (US-align Nature Methods 2022). */
float usa_d0(float L, int is_rna);

enum {
    USA_P_D0, USA_P_D0MIN, USA_P_D00, USA_P_D002, USA_P_D8, USA_P_ANSEQ,
    USA_P_D0_1, USA_P_D0_2, USA_P_AN_AVE, USA_P_D0_AVE, USA_P_AN_FIX, USA_P_D0_FIX,
    USA_NPARAM
};

void usa_pair_params(int n1, int n2, const usa_opts *o, float *P);

/* Full monomeric alignment (protein or RNA). Optional seed_invmap (1-based, len n2+1). */
int usa_align_monomer(usa_ws *w, const usa_chain *a, const usa_chain *b,
                      const usa_opts *o, const int *seed_invmap, usa_result *r);

/* Fixed alignment scoring (used by -I, -byresi 1/2/5, and multimer final scoring). */
int usa_score_fixed(usa_ws *w, const usa_chain *a, const usa_chain *b,
                    const usa_opts *o, const int *m1_in, const int *m2_in,
                    int n_pairs, usa_result *r);

/* Score a fixed alignment under a GIVEN rigid transform (u, t), no Kabsch search (used by -se). */
int usa_align_se(usa_ws *w, const usa_chain *a, const usa_chain *b,
                 const usa_opts *o, usa_result *r);

/* Run one NW DP pass between chain a and chain b under a fixed rigid transform (u, t)
 * with given d0_search and gap_open; returns TM score contribution (unnormalized sum)
 * and fills invmap_out[1..n2] (1-based, -1 if unaligned). Used by -mm 1 multimer engine. */
float usa_dp_under_rot(usa_ws *w, const usa_chain *a, const usa_chain *b,
                       const double u[3][3], const double t[3],
                       float d0_search, float gap_open, int *invmap_out);

/* Kabsch 3x3 superposition (packed 3*n arrays). */
void usa_u3b(const double *x, const double *y, int n, int mode, double *rms,
             double u[3][3], double t[3]);

/* Active SIMD kernel name ("avx512", "avx2", or "scalar"). */
const char *usa_simd_name(void);

#ifdef __cplusplus
}
#endif
#endif
