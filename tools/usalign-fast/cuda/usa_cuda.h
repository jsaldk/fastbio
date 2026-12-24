/* C ABI for the runtime-loaded (dlopen) CUDA 13 and CUDA 12 backends. */
#ifndef USA_CUDA_H
#define USA_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float tm1, tm2;
    float tm_ave, tm_fix, tm_d0;
    float d0_1, d0_2, d0_ave, d0_fix_out;
    float rmsd;
    int l_ali;
    int have_matrix;
    double u[3][3];
    double t[3];
} usac_res;

typedef struct {
    int nstruct;
    const float *x, *y, *z;
    const int64_t *soff;
    const int *slen;
    const int *srna;
    int npairs;
    const int *pa, *pb;
    const float *params;     /* npairs * 12 floats (USA_NPARAM) */
    const int64_t *ooff;
    const int64_t *ocap;
    int fast, ave, fix, dfix;
    float d0_fix;
} usac_batch;

int usac_probe(char *desc, int cap);
int usac_align(const usac_batch *b, usac_res *res, int *m1, int *m2, float *dpair,
               char *err, int err_cap);

#ifdef __cplusplus
}
#endif
#endif
