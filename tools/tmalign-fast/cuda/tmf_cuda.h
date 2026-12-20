/* C ABI of the tmalign-fast CUDA back end (libtmalign_fast_cuda*.so),
 * loaded at run time with dlopen. */
#ifndef TMF_CUDA_H
#define TMF_CUDA_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float tm1, tm2, tm_ave, tm_fix, tm_d0, rmsd, d0_last, anseq_last;
    int n8_al, pad;
} tmfc_res;

typedef struct {
    int nstruct;
    const float *x, *y, *z;  /* all structures concatenated               */
    const int *resi;
    const long long *soff;   /* structure s: residue i (1-based) at soff[s]+i-1; soff[0] >= 1 */
    const int *slen;
    int npairs;
    const int *pa, *pb;      /* structure index of chain 1 / chain 2     */
    const float *params;     /* TMF_NPARAM floats per pair (tmf_pair_params) */
    const long long *ooff;   /* per pair offset into m1/m2/dpair          */
    const long long *ocap;   /* per pair capacity (min(n1,n2) + 1)        */
    int fast, ave, fix, dfix;
    float d0_fix;
} tmfc_batch;

/* 0 if a usable device exists; desc receives a one-line description */
int tmfc_probe(char *desc, int len);

/* aligns every pair; m1/m2/dpair of pair k are 1-based at ooff[k] */
int tmfc_align(const tmfc_batch *b, tmfc_res *res, int *m1, int *m2, float *dpair,
               char *err, int errlen);

#ifdef __cplusplus
}
#endif
#endif
