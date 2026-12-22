#ifndef AF_MT_SCANNER_H
#define AF_MT_SCANNER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int loffset;
    int roffset;
    int discrim;
    int extastem;
    int cloop7;
    int mtxdetect;
    int tvloop;
    int aataildiv;
    double mttarmthresh;
    double mttthresh;
    double mtdthresh;
    double mtdtthresh;
} af_mt_cfg_t;

typedef struct {
    const uint8_t *ps;
    int64_t start;
    int nbase;
    int nbasefext;
    int astem1;
    int astem2;
    int aatail;
    int spacer1;
    int spacer2;
    int dstem;
    int dloop;
    int cstem;
    int cloop;
    int intron;
    int nintron;
    int anticodon;
    int var;
    int varbp;
    int tstem;
    int tloop;
    double energy;
} af_mt_gene_t;

typedef void (*af_mt_emit_fn)(const af_mt_gene_t *g, void *ctx);

void af_find_mt_trna(
    const uint8_t *seq,
    size_t lseq,
    const af_mt_cfg_t *sw,
    af_mt_emit_fn emit,
    void *ctx
);

#ifdef __cplusplus
}
#endif

#endif /* AF_MT_SCANNER_H */
