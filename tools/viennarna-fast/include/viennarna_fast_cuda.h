#ifndef VIENNARNA_FAST_CUDA_H
#define VIENNARNA_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VRNA_CUDA_ABI_VERSION 1

typedef struct {
    int32_t terminal_au;
    int32_t ml_closing;
    int32_t ml_intern;
    int32_t ml_base;
    int32_t ninio;
    int32_t max_ninio;
    double  lxc;
    double  kt_dcal;
    double  kt_kcal;

    int32_t dangles;
    int32_t no_lp;
    int32_t no_gu;
    int32_t no_closing_gu;
    int32_t no_tetra;
    int32_t circ;
    int32_t max_bp_span;

    int32_t hairpin[31];
    int32_t bulge[31];
    int32_t internal[31];
    int32_t stack[7][7];
    int32_t dangle5[7][5];
    int32_t dangle3[7][5];
    int32_t mismatch_h[7][5][5];
    int32_t mismatch_i[7][5][5];
    int32_t mismatch_1ni[7][5][5];
    int32_t mismatch_23i[7][5][5];
    int32_t mismatch_m[7][5][5];
    int32_t mismatch_ext[7][5][5];
    int32_t size_ninio_rev[32 * 32];

    int32_t int11[576];
    int32_t int21[2304];
    int32_t int22[9216];

    int32_t  num_tri;
    uint32_t tri_keys[8];
    int32_t  tri_e[8];
    int32_t  num_tetra;
    uint32_t tetra_keys[32];
    int32_t  tetra_e[32];
    int32_t  num_hexa;
    uint32_t hexa_keys[16];
    int32_t  hexa_e[16];
} VrnaCudaParams;

/* Probe CUDA runtime and GPU availability. Returns 0 on success. */
int vrna_cuda_probe(int *out_abi, int *out_cuda_version, int *out_device_count,
                    char *name_buf, int name_cap);

/* Batched MFE folding + exact traceback on GPU.
 * seqs_concat: concatenated encoded bases (1=A,2=C,3=G,4=U,0=N)
 * offsets: length (num_seqs + 1), seq s is seqs_concat[offsets[s]..offsets[s+1]]
 * out_energies: length num_seqs, receives exact integer dcal MFE energy
 * out_structs: length offsets[num_seqs], receives exact dot-bracket bytes ('.','(',')')
 * Returns 0 on success, non-zero on failure (caller falls back to CPU).
 */
int vrna_cuda_mfe_batch(const VrnaCudaParams *params,
                        int num_seqs,
                        const uint8_t *seqs_concat,
                        const int32_t *offsets,
                        int32_t *out_energies,
                        uint8_t *out_structs);

/* Batched McCaskill partition function + outside BPP + centroid + diversity on GPU.
 * mfe_energies: input MFE energies (in dcal) for pf_scale calculation.
 * out_ens_kcal: length num_seqs
 * out_centroid_dist: length num_seqs
 * out_diversity: length num_seqs
 * out_prob_summary: length offsets[num_seqs]
 * out_centroid_structs: length offsets[num_seqs]
 * Returns 0 on success, non-zero on failure.
 */
int vrna_cuda_pf_batch(const VrnaCudaParams *params,
                       int num_seqs,
                       const uint8_t *seqs_concat,
                       const int32_t *offsets,
                       const int32_t *mfe_energies,
                       double *out_ens_kcal,
                       double *out_centroid_dist,
                       double *out_diversity,
                       uint8_t *out_prob_summary,
                       uint8_t *out_centroid_structs);

#ifdef __cplusplus
}
#endif

#endif
