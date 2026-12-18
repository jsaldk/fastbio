/* kraken2-fast C ABI (libkraken2_fast.so). */
#ifndef KRAKEN2_FAST_H
#define KRAKEN2_FAST_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct K2fDb K2fDb;
/* Open a Kraken 2 database directory (hash.k2d, opts.k2d, taxo.k2d). NULL on error. */
K2fDb *k2f_open(const char *db_dir, int memory_mapping);
/* Classify one read (seq2 == NULL) or a pair; *taxid = external taxid, 0 = unclassified. */
int k2f_classify(const K2fDb *db, const uint8_t *seq, size_t len, const uint8_t *seq2, size_t len2,
                 double confidence, int64_t min_hit_groups, uint64_t *taxid);
void k2f_close(K2fDb *db);
#ifdef __cplusplus
}
#endif
#endif
