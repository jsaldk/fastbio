/*
 *  MEGAHIT-fast CUDA Driver API C ABI
 *  Copyright (C) 2026 fastbio contributors (derived from MEGAHIT v1.2.9)
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#ifndef MEGAHIT_FAST_CUDA_H
#define MEGAHIT_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MEGAHIT_CUDA_ABI_VERSION 2
#define MEGAHIT_SEED_EMPTY_KEY 0xFFFFFFFFFFFFFFFFULL

typedef struct {
  uint64_t key;
  uint64_t val;
} MegahitSeedSlot;

typedef struct {
  uint32_t contig_id;
  int32_t contig_from;
  int32_t contig_to;
  int32_t query_from;
  int32_t query_to;
  uint32_t mismatch;
  uint8_t strand;
  uint8_t valid;
  uint16_t pad;
} MegahitGpuMapResult;

typedef struct {
  double upload_ms;
  double kernel_ms;
  double download_ms;
  uint64_t items_processed;
  uint64_t peak_vram_bytes;
} MegahitGpuStats;

int megahit_cuda_abi_version(void);

int megahit_cuda_init(char *device_name, size_t name_cap, int *cc_major,
                      int *cc_minor, char *err_buf, size_t err_cap);

void megahit_cuda_shutdown(void);

int megahit_cuda_set_map_index(const MegahitSeedSlot *slots, uint64_t slot_cap,
                               int32_t seed_k, int32_t min_mapped_len,
                               double similarity, const uint32_t *ref_words,
                               uint64_t ref_word_count,
                               const uint64_t *contig_starts,
                               const uint32_t *contig_lens,
                               uint32_t num_contigs, MegahitGpuStats *out_stats,
                               char *err_buf, size_t err_cap);

int megahit_cuda_map_reads_batch(const uint32_t *read_words,
                                 uint64_t read_word_count,
                                 uint64_t base_offset_in_words,
                                 uint32_t fixed_read_len,
                                 const uint64_t *read_starts,
                                 const uint32_t *read_lens, uint64_t num_reads,
                                 MegahitGpuMapResult *out_results,
                                 MegahitGpuStats *out_stats, char *err_buf,
                                 size_t err_cap);

int megahit_cuda_radix_sort_u64_kv(uint64_t *keys, uint64_t *vals, uint64_t n,
                                   int start_byte, int num_bytes,
                                   MegahitGpuStats *out_stats, char *err_buf,
                                   size_t err_cap);

int megahit_cuda_iterate_filter(const uint64_t *prefix_slots, uint64_t slot_cap,
                                uint32_t prefix_len, uint32_t k_plus_1,
                                uint32_t min_read_len,
                                const uint32_t *read_words,
                                uint64_t read_word_count,
                                uint64_t base_offset_in_words,
                                uint32_t fixed_read_len,
                                const uint64_t *read_starts,
                                const uint32_t *read_lens, uint64_t num_reads,
                                uint8_t *out_hits, MegahitGpuStats *out_stats,
                                char *err_buf, size_t err_cap);

int megahit_cuda_set_reads(const uint32_t *read_words, uint64_t read_word_count,
                           uint64_t base_offset_in_words,
                           uint32_t fixed_read_len,
                           const uint64_t *read_starts,
                           const uint32_t *read_lens, uint64_t num_reads,
                           MegahitGpuStats *out_stats, char *err_buf,
                           size_t err_cap);

void megahit_cuda_clear_reads(void);

int megahit_cuda_map_reads_resident(MegahitGpuMapResult *out_results,
                                    MegahitGpuStats *out_stats, char *err_buf,
                                    size_t err_cap);

int megahit_cuda_iterate_filter_resident(
    const uint64_t *prefix_slots, uint64_t slot_cap, uint32_t prefix_len,
    uint32_t k_plus_1, uint32_t min_read_len, uint8_t *out_hits,
    MegahitGpuStats *out_stats, char *err_buf, size_t err_cap);

/* Exact 2-pass blocked-Bloom + open-addressed hash solid (k+1)-mer counter
 * (k+1 <= 32, 2 <= solid_threshold <= 15). Returns 0 on success, 2 on table/VRAM
 * overflow (caller should resize or fall back to CPU), -1 on CUDA error. */
int megahit_cuda_count_kmers(
    const uint32_t *read_words, uint64_t read_word_count,
    uint32_t fixed_read_len, const uint64_t *read_starts,
    const uint32_t *read_lens, uint64_t num_reads, uint32_t k,
    uint32_t solid_threshold, uint64_t bloom_words, uint64_t table_cap,
    uint64_t max_solid, uint64_t *out_solid_keys, uint16_t *out_solid_counts,
    uint64_t *out_num_solid, uint64_t *out_total_kmers,
    uint32_t *out_first_0_out, uint32_t *out_last_0_in_p1,
    MegahitGpuStats *out_stats, char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif  // MEGAHIT_FAST_CUDA_H
