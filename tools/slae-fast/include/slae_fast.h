#ifndef SLAE_FAST_H
#define SLAE_FAST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SlaeFastHandle SlaeFastHandle;

typedef struct {
    size_t n_residues;
    size_t n_atoms;
    float avg_neighbors;
    float *residue_embeddings; /* [n_residues * 128] */
    float protein_embedding[128];
    int16_t *codes;            /* [n_residues] or NULL if no codebook */
} SlaeFastResult;

/* use_cuda: 0=cpu only, 1=strict cuda, 2=auto (cuda if available else cpu)
 * precision: -1=auto (CUDA fp16 / CPU auto), 0=bf16, 1=fp32, 2=tf32, 3=fp8, 4=fp16 */
#define SLAE_PREC_AUTO (-1)

void slae_fast_set_num_threads(int n_threads);
const char *slae_fast_backend_name(const SlaeFastHandle *handle);

SlaeFastHandle *slae_fast_create(
    const char *weights_path,
    const char *codebook_path, /* NULL or "" for continuous-only */
    int use_cuda,
    int device_id,
    int precision
);

void slae_fast_destroy(SlaeFastHandle *handle);

/* min_plddt <= 0 disables pLDDT masking */
int slae_fast_encode_pdb(
    SlaeFastHandle *handle,
    const char *pdb_path,
    float radius,
    float min_plddt,
    SlaeFastResult *out
);

void slae_fast_free_result(SlaeFastResult *res);

/* Output modes and continuous dtypes for extended C ABI */
#define SLAE_MODE_CONTINUOUS 0
#define SLAE_MODE_DISCRETE   1
#define SLAE_MODE_BOTH       2

#define SLAE_OUT_FP32 0
#define SLAE_OUT_BF16 1
#define SLAE_OUT_FP16 2

typedef struct {
    size_t n_residues;
    size_t n_atoms;
    float avg_neighbors;
    int out_dtype;
    int output_mode;
    float *residue_embeddings_f32;    /* [n_residues * 128] or NULL */
    uint16_t *residue_embeddings_u16; /* [n_residues * 128] BF16/FP16 bits or NULL */
    float protein_embedding_f32[128];
    uint16_t protein_embedding_u16[128];
    int16_t *codes;                   /* [n_residues] or NULL */
    char *sequence;                   /* NUL-terminated AA sequence */
} SlaeFastResultEx;

int slae_fast_codebook_k(const SlaeFastHandle *handle);

int slae_fast_encode_pdb_ex(
    SlaeFastHandle *handle,
    const char *pdb_path,
    float radius,
    float min_plddt,
    int output_mode,
    int out_dtype,
    SlaeFastResultEx *out
);

void slae_fast_free_result_ex(SlaeFastResultEx *res);

int slae_fast_encode_arrays(
    SlaeFastHandle *handle,
    int n_graphs,
    const int *graph_n_atoms,
    const int *graph_n_residues,
    const float *pos_xyz,
    const uint8_t *atom_type,
    const uint32_t *residue_index,
    const uint32_t *edge_src,      /* optional; NULL builds radius graph */
    const uint32_t *edge_dst,      /* optional; NULL builds radius graph */
    const int *graph_n_edges,      /* optional; required when edge_src != NULL */
    float radius,
    const float *plddt,            /* optional [total_residues] */
    float min_plddt,               /* NaN or <=0 disables pLDDT masking */
    int output_mode,               /* SLAE_MODE_* */
    int out_dtype,                 /* SLAE_OUT_* */
    float *residue_out_f32,        /* optional [total_residues * 128] */
    uint16_t *residue_out_u16,     /* optional [total_residues * 128] */
    int16_t *codes_out             /* optional [total_residues] */
);

#ifdef __cplusplus
}
#endif

#endif
