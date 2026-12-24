#ifndef FIMO_FAST_CUDA_H
#define FIMO_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t seq_idx;
    uint32_t pos;
    uint16_t motif_idx;
    uint8_t  strand;   /* 0 = '+', 1 = '-' */
    uint8_t  _pad;
    int32_t  score;
} FimoCudaHit;

typedef struct {
    uint32_t seq_idx;     /* local index in current batch (0..n_batch_seqs-1) */
    uint32_t seq_off;     /* byte offset into batch seq_concat */
    uint32_t seq_len;     /* length of this sequence */
    uint32_t tile_start;  /* 0-based position in sequence where tile starts */
    uint32_t tile_len;    /* number of starting positions covered by tile */
} FimoCudaTile;

typedef struct {
    uint32_t pssm_off;    /* offset in int16 elements into pssm_fwd (and pssm_rev) */
    uint32_t width;
    int32_t  min_score;
    uint32_t _pad;
} FimoCudaMotifMeta;

int   fimo_cuda_abi_version(void);
int   fimo_cuda_toolkit_major(void);
int   fimo_cuda_device_count(void);
int   fimo_cuda_device_info(int dev, char *name_buf, int name_cap,
                            int *cc_major, int *cc_minor, uint64_t *vram_bytes);
void *fimo_cuda_create(int dev);
void  fimo_cuda_destroy(void *ctx);

/* Upload motif tables once per run.
 * alen = 4 (DNA, stride=5) or 20 (Protein, stride=21).
 * pssm_rev may be NULL if !scan_rc or alen != 4. */
int fimo_cuda_upload_motifs(
    void                    *ctx,
    uint32_t                 alen,
    uint32_t                 n_motifs,
    const FimoCudaMotifMeta *metas,
    const int16_t           *pssm_fwd,
    const int16_t           *pssm_rev,
    uint32_t                 pssm_total_elems
);

/* Scan a batch of encoded sequences (concatenated with >= 64B tail pad).
 * If track_best != 0:
 *   - out_best_fwd must have n_batch_seqs * n_motifs entries (initialized to INT32_MIN by caller or overwritten here).
 *   - If scan_rc && sep_strands, out_best_rev must also have n_batch_seqs * n_motifs entries.
 * Returns 0 on success, non-zero on CUDA error.
 * Sets *out_total_hits to total hits matched (if > max_hits, caller can re-run with larger buffer). */
int fimo_cuda_scan_batch(
    void               *ctx,
    const uint8_t      *seq_concat,
    uint32_t            seq_concat_len,
    uint32_t            n_batch_seqs,
    const FimoCudaTile *tiles,
    uint32_t            n_tiles,
    int                 scan_rc,
    int                 allow_ambig,
    int                 track_best,
    int                 sep_strands,
    int32_t            *out_best_fwd,
    int32_t            *out_best_rev,
    FimoCudaHit        *out_hits,
    uint32_t            max_hits,
    uint32_t           *out_total_hits
);

#ifdef __cplusplus
}
#endif

#endif /* FIMO_FAST_CUDA_H */
