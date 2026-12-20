/* C ABI of the bwamem-fast CUDA engine (libbwamemfast_cuda.so / _cu12.so),
 * loaded at runtime with dlopen by the bwamem-fast binary. */
#ifndef BMF_CUDA_H
#define BMF_CUDA_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct { uint64_t x0, x1, x2, info; } BmfIntv; /* bwtintv_t */

typedef struct {
    const uint32_t *bwt;  /* .bwt words after the 40-byte header */
    uint64_t bwt_words;
    uint64_t l2[5];
    uint64_t primary;
    uint64_t seq_len;
    const uint64_t *sa;   /* sa[1 .. n_sa) as stored in .sa after its 56-byte header */
    uint64_t n_sa;
    uint64_t sa_intv;
} BmfIndexDesc;

typedef struct {
    int32_t min_seed_len, split_len, split_width, max_occ;
    uint64_t max_mem_intv;
} BmfOpt;

typedef struct {
    const BmfIntv *intv;     /* per read, mem_collect_intv order before its sort */
    const uint32_t *cnt;     /* intervals per read; 0xffffffff = seed on the CPU */
    const uint64_t *off;     /* first interval of each read */
    const uint64_t *sa;      /* SA value of every occurrence mem_chain visits */
    const uint64_t *sa_off;  /* first SA value of each interval (n_intv + 1 entries) */
    uint64_t n_intv, n_sa;
} BmfOut;

const char *bmf_cuda_version(void);
int bmf_cuda_device_count(void);
int bmf_cuda_device_info(int dev, char *name, size_t name_len, uint64_t *free_b, uint64_t *total_b, int *major, int *minor);
void *bmf_cuda_create(int dev, const BmfIndexDesc *idx, char *err, size_t err_len);
uint64_t bmf_cuda_resident_bytes(void *h);
/* seqs: 2-bit codes (0-3, 4 = N) of n_reads reads, read i = seqs[offs[i] .. offs[i+1]).
 * Output buffers belong to the handle and stay valid until the next call. */
int bmf_cuda_seed(void *h, const BmfOpt *opt, const uint8_t *seqs, uint64_t n_bases, const uint64_t *offs, uint32_t n_reads, BmfOut *out);
const char *bmf_cuda_last_error(void *h);
void bmf_cuda_destroy(void *h);

#ifdef __cplusplus
}
#endif
#endif
