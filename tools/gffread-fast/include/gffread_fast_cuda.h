#ifndef GFFREAD_FAST_CUDA_H
#define GFFREAD_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GFF_CUDA_OK          0
#define GFF_CUDA_ERR_RUNTIME 1
#define GFF_CUDA_ERR_ARG     2

typedef struct {
    uint64_t genome_off;
    uint64_t dst_off;
    uint32_t seg_len;
    uint32_t is_rev; /* 1 for '-' strand, 0 for '+' */
} GffCudaSeg;

typedef struct {
    uint64_t dna_off;
    uint64_t prot_off;
    uint32_t n_codons;
    uint32_t pad;
} GffCudaCds;

const char *gff_cuda_flavor(void);

int gff_cuda_probe(
    int device_id,
    char *name_out,
    size_t name_cap,
    int *cc_major,
    int *cc_minor
);

int gff_cuda_extract_and_translate(
    int device_id,
    const uint8_t *genome,
    size_t genome_len,
    const GffCudaSeg *segs,
    size_t n_segs,
    uint8_t *dna_out,
    size_t dna_out_len,
    const GffCudaCds *cds,
    size_t n_cds,
    uint8_t *prot_out,
    size_t prot_out_len,
    uint8_t *cds_flags_out /* optional, len n_cds: bit0=internal_stop, bit1=start_M, bit2=end_stop */
);

void gff_cuda_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif
