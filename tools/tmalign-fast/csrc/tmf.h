/* tmalign-fast: native port of the TM-align (Fortran, version 20190822)
 * structure-alignment engine. Zhang & Skolnick, Nucleic Acids Res 33,
 * 2302-2309 (2005). All numerics follow the reference executable bit-for-bit
 * (single-precision coordinates/scores, double-precision Kabsch). */
#ifndef TMF_H
#define TMF_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Options mirroring the reference command line. */
typedef struct {
    int stick;        /* -I : keep user alignment                    */
    int seed;         /* -i : user alignment used as extra seed       */
    int fast;         /* -fast : fTM-align style reduced search       */
    int need_rot;     /* -m or -o : TMscore calls also rotate (irmx=1)*/
    int ave;          /* -a                                           */
    int fix;          /* -L <int>                                     */
    int l_fix;
    int dfix;         /* -d <float>                                   */
    float d0_fix;
    int ninit_skip;   /* reserved                                     */
} tmf_opts;

/* One structure (CA trace). Arrays are 1-based: index 0 unused. */
typedef struct {
    int n;
    const float *x, *y, *z;
    const int *resi;  /* residue sequence number (for fragment search) */
} tmf_chain;

typedef struct {
    float tm1, tm2;          /* normalized by chain 1 / chain 2          */
    float tm_ave, tm_fix, tm_d0;
    float rmsd, seq_id;
    float d0_out_last;       /* last d0 used (printed in -o REMARK)      */
    float anseq_out_last;    /* last normalization length (-o REMARK)    */
    float tm_ali, rmsd_ali;  /* user alignment (-i/-I)                   */
    int l_ali;
    int n8_al;
    double u[3][3], t[3];    /* rotation chain1 -> chain2 (-m/-o)        */
    int have_matrix;         /* L > 3                                    */
    int *m1, *m2;            /* aligned pairs, 1-based, length n8_al     */
    float *dpair;            /* final distance of each aligned pair      */
    float *xs1, *ys1, *zs1;  /* final superposed coords of pairs (xtm1)  */
} tmf_result;

typedef struct tmf_ws tmf_ws;

tmf_ws *tmf_ws_new(void);
void tmf_ws_free(tmf_ws *w);

/* user alignment strings (already concatenated / trimmed) */
typedef struct {
    const char *seq1, *seq2;
    int len1, len2;
} tmf_user_aln;

int tmf_align(tmf_ws *w, const tmf_chain *a, const tmf_chain *b,
              const tmf_opts *o, const tmf_user_aln *ua, tmf_result *r);

/* Kabsch/u3b exactly as the reference. x,y: 3*n packed (x0,y0,z0,x1..). */
void tmf_u3b(const double *x, const double *y, int n, int mode, double *rms,
             double u[3][3], double t[3]);

/* reference cbrtf / powf(x, 0.3f) on the values needed by parameter setup */
float tmf_cbrt(float x);
float tmf_pow03(float x);

const char *tmf_simd_name(void);

/* Per-pair search parameters (single precision, as the reference derives
 * them); shared with the CUDA back end. */
enum {
    TMF_P_D0, TMF_P_D0MIN, TMF_P_D00, TMF_P_D002, TMF_P_D8, TMF_P_ANSEQ,
    TMF_P_D0_1, TMF_P_D0_2, TMF_P_AN_AVE, TMF_P_D0_AVE, TMF_P_AN_FIX, TMF_P_D0_FIX,
    TMF_NPARAM
};
void tmf_pair_params(int n1, int n2, const tmf_opts *o, float *P);

#ifdef __cplusplus
}
#endif
#endif
