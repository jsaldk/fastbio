/* Differential-test oracle: maps the reference (non-PIE, static) TM-align
 * executable into this process at its link addresses so that its internal
 * Fortran routines can be called directly and compared bit-for-bit with the
 * native port. Development tool only; never linked into the shipped binary. */
#ifndef TM_ORACLE_H
#define TM_ORACLE_H

#include <stdint.h>

typedef struct {
    void (*u3b)(double *w, double *x, double *y, int *n, int *mode,
                double *rms, double *u, double *t, int *ier);
    void (*score_fun8)(void);
    void (*score_fun)(void);
    void (*dp)(int *n1, int *n2);
    void (*get_gl)(float *gl);
    void (*get_score)(void);
    void (*get_score1)(void);
    void (*get_initial1)(void);
    void (*get_initial2)(void);
    void (*get_initial3)(void);
    void (*get_initial4)(void);
    void (*get_initial5)(void);
    void (*tm_align)(void);
    void (*tmscore8_search)(float *dx, int *l1, float *x1, float *y1, float *z1,
                            int *l2, float *x2, float *y2, float *z2,
                            float *tm, float *rcomm, int *lcomm);
    void (*tmscore8)(float *dx, int *l1, float *x1, float *y1, float *z1,
                     int *l2, float *x2, float *y2, float *z2,
                     float *tm, float *rcomm, int *lcomm);
    void (*tmscore)(float *dx, int *l1, float *x1, float *y1, float *z1,
                    int *l2, float *x2, float *y2, float *z2,
                    float *tm, float *rcomm, int *lcomm, int *irmx);
    float (*cbrtf)(float);
    float (*powf)(float, float);
    double (*atan2)(double, double);
    void (*sincos)(double, double *, double *);
    /* common blocks */
    int *length;      /* nseq1, nseq2 */
    float *backbone;  /* XA(3,5000,0:1) */
    float *dpc_score; /* score(5000,5000) */
    float *dpc_gap;   /* gap_open */
    int *dpc_invmap;  /* invmap(5000) */
    int *alignrst;    /* invmap0 */
    int *init;        /* invmap_i */
    float *d0;        /* d0, anseq */
    float *d0min;
    float *d00;       /* d00, d002 */
    float *d8;
    float *tm;        /* TM, TMmax */
    double *ut;       /* u(3,3), t(3) */
    int *sec;         /* isec(5000), jsec(5000) */
    int *initial4;    /* mm(2,5000) */
    int *alignment;   /* m_alignment, sequence(10)*10000, TM_ali, L_ali, rmsd_ali */
    int *alignment1;  /* m_alignment_stick */
    /* TMscore engine commons */
    float *stru;      /* xa,ya,za,xb,yb,zb (5000 each) */
    int *nres;        /* nseqA, nseqB */
    float *para;      /* d, d0 */
    int *align;       /* n_ali, iA(5000), iB(5000) */
    int *nscore;      /* i_ali(5000), n_cut */
    double *scores;   /* score */
} tm_oracle;

int tm_oracle_load(const char *path, tm_oracle *o);

#endif
