#include "local_assemble.h"

#include <omp.h>

#include <algorithm>
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

#include "hash_mapper.h"
#include "idba/compact_hash_graph.h"
#include "idba/contig_graph.h"
#include "idba/hash_graph.h"
#include "idba/sequence.h"
#include "kmlib/kmbit.h"
#include "mapping_result_collector.h"
#include "sequence/io/contig/contig_reader.h"
#include "sequence/io/contig/contig_writer.h"
#include "sequence/io/sequence_lib.h"
#include "utils/cuda_loader.h"
#include "utils/histgram.h"
#include "utils/utils.h"

namespace {

static const int kMaxLocalRange = 650;
using TInsertSize = std::pair<double, double>;

struct LocalIdbaWorkspace {
  CompactHashGraph<1> g1;
  CompactHashGraph<2> g2;
  CompactHashGraph<3> g3;
  CompactHashGraph<4> g4;
  CompactHashGraph<5> g5;
  HashGraph g_big;
  ContigGraph contig_graph;
  std::vector<uint8_t> flat_reads;
  std::vector<uint32_t> read_offsets;
  std::vector<uint32_t> read_lens;
  std::vector<uint8_t> contig_end;
  std::deque<Sequence> out_contigs;
  std::deque<ContigInfo> out_contig_infos;
};

template <int W>
inline void RunCompactIdbaRound(CompactHashGraph<W> &hg, uint32_t kmer_size,
                                const std::vector<uint8_t> &flat_reads,
                                const std::vector<uint32_t> &read_offsets,
                                const std::vector<uint32_t> &read_lens,
                                const std::vector<uint8_t> &contig_end,
                                std::deque<Sequence> &out_contigs,
                                std::deque<ContigInfo> &out_contig_infos,
                                ContigGraph &contig_graph) {
  hg.clear();
  hg.set_kmer_size(kmer_size);

  const uint8_t *base_ptr = flat_reads.data();
  const size_t n_reads = read_lens.size();
  for (size_t i = 0; i < n_reads; ++i) {
    uint32_t rlen = read_lens[i];
    if (rlen < kmer_size) continue;
    hg.template InsertBases2Bit<true>(base_ptr + read_offsets[i], rlen);
  }

  double mean = hg.coverage_percentile(
      1.0 - 1.0 * contig_end.size() / hg.num_vertices());
  double threshold = mean;

  hg.template InsertBases2Bit<true>(contig_end.data(),
                                    static_cast<uint32_t>(contig_end.size()));

  for (const auto &out_contig : out_contigs) {
    hg.template InsertBases<false>(out_contig.raw_bytes(), out_contig.size());
  }

  hg.Assemble(out_contigs, out_contig_infos);

  contig_graph.clear();
  contig_graph.set_kmer_size(kmer_size);
  contig_graph.Initialize(out_contigs, out_contig_infos);
  contig_graph.RemoveDeadEnd(kmer_size * 2);

  contig_graph.RemoveBubble();
  contig_graph.IterateCoverage(kmer_size * 2, 1, threshold);

  contig_graph.Assemble(out_contigs, out_contig_infos);
}

inline void Unpack2BitToBytes(const uint32_t *words, uint32_t base_off,
                              uint32_t len, uint8_t *dst) {
  uint32_t i = 0;
  uint32_t pos = base_off;
  while (i < len && (pos & 15u) != 0) {
    dst[i++] = static_cast<uint8_t>(
        (words[pos >> 4] >> ((15u - (pos & 15u)) * 2u)) & 3u);
    ++pos;
  }
  const uint32_t *wp = words + (pos >> 4);
  while (i + 16u <= len) {
    uint32_t w = *wp++;
    dst[i + 0] = static_cast<uint8_t>((w >> 30) & 3u);
    dst[i + 1] = static_cast<uint8_t>((w >> 28) & 3u);
    dst[i + 2] = static_cast<uint8_t>((w >> 26) & 3u);
    dst[i + 3] = static_cast<uint8_t>((w >> 24) & 3u);
    dst[i + 4] = static_cast<uint8_t>((w >> 22) & 3u);
    dst[i + 5] = static_cast<uint8_t>((w >> 20) & 3u);
    dst[i + 6] = static_cast<uint8_t>((w >> 18) & 3u);
    dst[i + 7] = static_cast<uint8_t>((w >> 16) & 3u);
    dst[i + 8] = static_cast<uint8_t>((w >> 14) & 3u);
    dst[i + 9] = static_cast<uint8_t>((w >> 12) & 3u);
    dst[i + 10] = static_cast<uint8_t>((w >> 10) & 3u);
    dst[i + 11] = static_cast<uint8_t>((w >> 8) & 3u);
    dst[i + 12] = static_cast<uint8_t>((w >> 6) & 3u);
    dst[i + 13] = static_cast<uint8_t>((w >> 4) & 3u);
    dst[i + 14] = static_cast<uint8_t>((w >> 2) & 3u);
    dst[i + 15] = static_cast<uint8_t>(w & 3u);
    i += 16u;
  }
  if (i < len) {
    uint32_t w = *wp;
    uint32_t shift = 30u;
    while (i < len) {
      dst[i++] = static_cast<uint8_t>((w >> shift) & 3u);
      shift -= 2u;
    }
  }
}

void LaunchIDBAFast(LocalIdbaWorkspace &ws, uint32_t max_read_len,
                    uint32_t mink, uint32_t maxk, uint32_t step) {
  ws.out_contigs.clear();
  ws.out_contig_infos.clear();
  const uint32_t limit_k = std::min(maxk, max_read_len);

  for (uint32_t kmer_size = mink; kmer_size <= limit_k; kmer_size += step) {
    if (kmer_size <= 31) {
      RunCompactIdbaRound(ws.g1, kmer_size, ws.flat_reads, ws.read_offsets,
                          ws.read_lens, ws.contig_end, ws.out_contigs,
                          ws.out_contig_infos, ws.contig_graph);
    } else if (kmer_size <= 63) {
      RunCompactIdbaRound(ws.g2, kmer_size, ws.flat_reads, ws.read_offsets,
                          ws.read_lens, ws.contig_end, ws.out_contigs,
                          ws.out_contig_infos, ws.contig_graph);
    } else if (kmer_size <= 95) {
      RunCompactIdbaRound(ws.g3, kmer_size, ws.flat_reads, ws.read_offsets,
                          ws.read_lens, ws.contig_end, ws.out_contigs,
                          ws.out_contig_infos, ws.contig_graph);
    } else if (kmer_size <= 127) {
      RunCompactIdbaRound(ws.g4, kmer_size, ws.flat_reads, ws.read_offsets,
                          ws.read_lens, ws.contig_end, ws.out_contigs,
                          ws.out_contig_infos, ws.contig_graph);
    } else if (kmer_size <= 159) {
      RunCompactIdbaRound(ws.g5, kmer_size, ws.flat_reads, ws.read_offsets,
                          ws.read_lens, ws.contig_end, ws.out_contigs,
                          ws.out_contig_infos, ws.contig_graph);
    } else {
      ws.g_big.clear();
      ws.g_big.set_kmer_size(kmer_size);
      Sequence tmp;
      for (size_t i = 0; i < ws.read_lens.size(); ++i) {
        if (ws.read_lens[i] < kmer_size) continue;
        tmp.resize(ws.read_lens[i]);
        std::memcpy(&tmp[0], ws.flat_reads.data() + ws.read_offsets[i],
                    ws.read_lens[i]);
        ws.g_big.InsertKmers(tmp);
      }
      double mean = ws.g_big.coverage_percentile(
          1.0 - 1.0 * ws.contig_end.size() / ws.g_big.num_vertices());
      double threshold = mean;
      tmp.resize(ws.contig_end.size());
      std::memcpy(&tmp[0], ws.contig_end.data(), ws.contig_end.size());
      ws.g_big.InsertKmers(tmp);
      for (const auto &out_contig : ws.out_contigs) {
        ws.g_big.InsertUncountKmers(out_contig);
      }
      ws.g_big.Assemble(ws.out_contigs, ws.out_contig_infos);
      ws.contig_graph.clear();
      ws.contig_graph.set_kmer_size(kmer_size);
      ws.contig_graph.Initialize(ws.out_contigs, ws.out_contig_infos);
      ws.contig_graph.RemoveDeadEnd(kmer_size * 2);
      ws.contig_graph.RemoveBubble();
      ws.contig_graph.IterateCoverage(kmer_size * 2, 1, threshold);
      ws.contig_graph.Assemble(ws.out_contigs, ws.out_contig_infos);
    }

    if (ws.out_contigs.size() == 1) {
      break;
    }
  }
}

inline MappingRecord FromGpuMapResult(const MegahitGpuMapResult &r,
                                      uint64_t query_id) {
  MappingRecord rec;
  rec.contig_id = r.contig_id;
  rec.contig_from = r.contig_from;
  rec.contig_to = r.contig_to;
  rec.query_id = query_id;
  rec.query_from = r.query_from;
  rec.query_to = r.query_to;
  rec.mismatch = r.mismatch;
  rec.strand = r.strand;
  rec.valid = (r.valid != 0);
  return rec;
}

bool MapAllReadsGpu(const megahit_cuda::CudaApi *cuda, const HashMapper &mapper,
                    const SeqPackage &read_pkg, bool gpu_reads_resident,
                    std::vector<MegahitGpuMapResult> *all_results,
                    std::string *err_out) {
  if (!cuda || !mapper.has_flat_index()) {
    return false;
  }

  const SeqPackage &ref = mapper.refseq();
  const uint32_t num_contigs = static_cast<uint32_t>(ref.seq_count());
  std::vector<uint64_t> contig_starts(num_contigs);
  std::vector<uint32_t> contig_lens(num_contigs);
  for (uint32_t i = 0; i < num_contigs; ++i) {
    contig_starts[i] = ref.seq_start_pos(i);
    contig_lens[i] = ref.seq_length(i);
  }

  char err_buf[512] = {0};
  MegahitGpuStats idx_stats = {0, 0, 0, 0, 0};
  int rc = cuda->set_map_index(
      mapper.flat_slots(), mapper.flat_capacity(), mapper.seed_kmer_size(),
      mapper.min_mapped_len(), mapper.similarity(), ref.raw_words(),
      ref.word_count(), contig_starts.data(), contig_lens.data(), num_contigs,
      &idx_stats, err_buf, sizeof(err_buf));
  if (rc != 0) {
    if (err_out) *err_out = err_buf[0] ? err_buf : "set_map_index failed";
    return false;
  }
  megahit_cuda::LogGpuStats("local:upload_index", idx_stats);

  const uint64_t total_reads = read_pkg.seq_count();
  all_results->resize(total_reads);
  if (total_reads == 0) return true;

  if (gpu_reads_resident && cuda->map_reads_resident != nullptr) {
    MegahitGpuStats res_st = {0, 0, 0, 0, 0};
    rc = cuda->map_reads_resident(all_results->data(), &res_st, err_buf,
                                  sizeof(err_buf));
    if (rc != 0) {
      if (err_out)
        *err_out = err_buf[0] ? err_buf : "map_reads_resident failed";
      return false;
    }
    megahit_cuda::LogGpuStats("local:map_reads_res", res_st);
    return true;
  }

  const uint32_t fixed_len =
      read_pkg.is_fixed_length() ? read_pkg.fixed_length() : 0;
  const uint64_t kChunkReads = 2000000ULL;
  std::vector<uint64_t> chunk_starts;
  std::vector<uint32_t> chunk_lens;
  MegahitGpuStats total_st = {idx_stats.upload_ms, 0.0, 0.0, 0,
                              idx_stats.peak_vram_bytes};

  for (uint64_t begin = 0; begin < total_reads; begin += kChunkReads) {
    uint64_t end = std::min(begin + kChunkReads, total_reads);
    uint64_t count = end - begin;

    uint64_t first_base = read_pkg.seq_start_pos(begin);
    uint64_t last_base =
        read_pkg.seq_start_pos(end - 1) + read_pkg.seq_length(end - 1);
    uint64_t first_word = first_base >> 4;
    uint64_t last_word = (last_base + 15) >> 4;
    uint64_t word_count = last_word - first_word;
    uint64_t base_offset_in_words = first_base - (first_word << 4);

    const uint64_t *starts_ptr = nullptr;
    const uint32_t *lens_ptr = nullptr;
    if (fixed_len == 0) {
      chunk_starts.resize(count);
      chunk_lens.resize(count);
      uint64_t word_base = first_word << 4;
      for (uint64_t i = 0; i < count; ++i) {
        chunk_starts[i] = read_pkg.seq_start_pos(begin + i) - word_base;
        chunk_lens[i] = read_pkg.seq_length(begin + i);
      }
      starts_ptr = chunk_starts.data();
      lens_ptr = chunk_lens.data();
    }

    MegahitGpuStats batch_st = {0, 0, 0, 0, 0};
    rc = cuda->map_reads_batch(
        read_pkg.raw_words() + first_word, word_count, base_offset_in_words,
        fixed_len, starts_ptr, lens_ptr, count, all_results->data() + begin,
        &batch_st, err_buf, sizeof(err_buf));
    if (rc != 0) {
      if (err_out) *err_out = err_buf[0] ? err_buf : "map_reads_batch failed";
      return false;
    }
    total_st.upload_ms += batch_st.upload_ms;
    total_st.kernel_ms += batch_st.kernel_ms;
    total_st.download_ms += batch_st.download_ms;
    total_st.items_processed += batch_st.items_processed;
    total_st.peak_vram_bytes =
        std::max(total_st.peak_vram_bytes, batch_st.peak_vram_bytes);
  }

  megahit_cuda::LogGpuStats("local:map_reads", total_st);
  return true;
}

std::vector<TInsertSize> EstimateInsertSize(
    const HashMapper &mapper, const SequenceLibCollection &lib_collection,
    const std::vector<MegahitGpuMapResult> *gpu_results,
    std::vector<std::vector<MappingRecord>> *cached_maps) {
  std::vector<TInsertSize> insert_sizes(lib_collection.size());
  cached_maps->resize(lib_collection.size());

  for (unsigned lib_id = 0; lib_id < lib_collection.size(); ++lib_id) {
    auto lib = lib_collection.GetLib(lib_id);
    if (!lib.IsPaired()) {
      continue;
    }

    Histgram<int, NullMutex> insert_hist;
    const size_t min_hist_size_for_estimation = 1u << 18;
    size_t processed_reads = 0;
    auto &lib_cache = (*cached_maps)[lib_id];
    if (!gpu_results) {
      lib_cache.reserve(
          std::min<size_t>(lib.seq_count(), min_hist_size_for_estimation * 3));
    }

    while (insert_hist.size() < min_hist_size_for_estimation &&
           processed_reads < lib.seq_count()) {
      size_t start_read_id = processed_reads;
      processed_reads = std::min(min_hist_size_for_estimation + start_read_id,
                                 lib.seq_count());
      if (!gpu_results) {
        lib_cache.resize(processed_reads);
      }

      int max_threads = omp_get_max_threads();
      std::vector<std::vector<int>> local_inserts(max_threads);

#pragma omp parallel
      {
        int tid = omp_get_thread_num();
        auto &my_ins = local_inserts[tid];
#pragma omp for schedule(static)
        for (size_t i = start_read_id; i < processed_reads; i += 2) {
          auto seq1 = lib.GetSequenceView(i);
          auto seq2 = lib.GetSequenceView(i + 1);
          MappingRecord rec1, rec2;
          if (gpu_results) {
            const auto &gr1 = (*gpu_results)[seq1.id()];
            const auto &gr2 = (*gpu_results)[seq2.id()];
            rec1 = (gr1.pad == 1) ? mapper.TryMap(seq1)
                                  : FromGpuMapResult(gr1, seq1.id());
            rec2 = (gr2.pad == 1) ? mapper.TryMap(seq2)
                                  : FromGpuMapResult(gr2, seq2.id());
          } else {
            rec1 = mapper.TryMap(seq1);
            rec2 = mapper.TryMap(seq2);
            lib_cache[i] = rec1;
            lib_cache[i + 1] = rec2;
          }
          if (rec1.valid && rec2.valid) {
            if (rec1.contig_id == rec2.contig_id &&
                rec1.strand != rec2.strand) {
              int insert_size;
              if (rec1.strand == 0) {
                insert_size = rec2.contig_to + seq2.length() - rec2.query_to -
                              (rec1.contig_from - rec1.query_from);
              } else {
                insert_size = rec1.contig_to + seq1.length() - rec1.query_to -
                              (rec2.contig_from - rec2.query_from);
              }
              if (insert_size >= (int)seq1.length() &&
                  insert_size >= (int)seq2.length()) {
                my_ins.push_back(insert_size);
              }
            }
          }
        }
      }

      for (const auto &v : local_inserts) {
        for (int ins : v) {
          insert_hist.insert(ins);
        }
      }
    }

    insert_hist.Trim(0.01);
    insert_sizes[lib_id] = TInsertSize(insert_hist.mean(), insert_hist.sd());

    xinfo("Lib {}, insert size: {.2} sd: {.2}\n", lib_id,
          insert_sizes[lib_id].first, insert_sizes[lib_id].second);
  }

  return insert_sizes;
}

int32_t LocalRange(const SequenceLib &lib, const TInsertSize &insert_size) {
  int32_t local_range = lib.GetMaxLength() - 1;

  if (lib.IsPaired() && insert_size.first >= lib.GetMaxLength()) {
    local_range = std::min(2 * insert_size.first,
                           insert_size.first + 3 * insert_size.second);
  }

  if (local_range > kMaxLocalRange) {
    local_range = kMaxLocalRange;
  }

  return local_range;
}

int32_t GetMaxLocalRange(const SequenceLibCollection &lib_collection,
                         const std::vector<TInsertSize> &insert_sizes) {
  int32_t max_local_range = 0;
  for (unsigned lib_id = 0; lib_id < lib_collection.size(); ++lib_id) {
    auto &lib = lib_collection.GetLib(lib_id);
    max_local_range =
        std::max(max_local_range, LocalRange(lib, insert_sizes[lib_id]));
  }
  return max_local_range;
}

void MapToContigs(const HashMapper &mapper,
                  const SequenceLibCollection &lib_collection,
                  const std::vector<TInsertSize> &insert_sizes,
                  const std::vector<MegahitGpuMapResult> *gpu_results,
                  const std::vector<std::vector<MappingRecord>> &cached_maps,
                  MappingResultCollector *collector) {
  for (unsigned lib_id = 0; lib_id < lib_collection.size(); ++lib_id) {
    auto &lib = lib_collection.GetLib(lib_id);
    int32_t local_range = LocalRange(lib, insert_sizes[lib_id]);
    bool is_paired = lib.IsPaired();
    const auto &lib_cache = cached_maps[lib_id];
    const size_t cache_sz = lib_cache.size();

    size_t num_added = 0, num_mapped = 0;

    if (is_paired) {
#pragma omp parallel for reduction(+ : num_added, num_mapped)
      for (size_t i = 0; i < lib.seq_count(); i += 2) {
        auto seq1 = lib.GetSequenceView(i);
        auto seq2 = lib.GetSequenceView(i + 1);
        MappingRecord rec1, rec2;
        if (gpu_results) {
          const auto &gr1 = (*gpu_results)[seq1.id()];
          const auto &gr2 = (*gpu_results)[seq2.id()];
          rec1 = (gr1.pad == 1) ? mapper.TryMap(seq1)
                                : FromGpuMapResult(gr1, seq1.id());
          rec2 = (gr2.pad == 1) ? mapper.TryMap(seq2)
                                : FromGpuMapResult(gr2, seq2.id());
        } else if (i + 1 < cache_sz) {
          rec1 = lib_cache[i];
          rec2 = lib_cache[i + 1];
        } else {
          rec1 = mapper.TryMap(seq1);
          rec2 = mapper.TryMap(seq2);
        }

        if (rec1.valid) {
          ++num_mapped;
          auto contig_len = mapper.refseq().seq_length(rec1.contig_id);
          num_added += collector->AddSingle(rec1, contig_len, seq1.length(),
                                            local_range);
          num_added += collector->AddMate(rec1, rec2, contig_len, seq2.id(),
                                          local_range);
        }

        if (rec2.valid) {
          ++num_mapped;
          auto contig_len = mapper.refseq().seq_length(rec2.contig_id);
          num_added += collector->AddSingle(rec2, contig_len, seq2.length(),
                                            local_range);
          num_added += collector->AddMate(rec2, rec1, contig_len, seq1.id(),
                                          local_range);
        }
      }
    } else {
#pragma omp parallel for reduction(+ : num_added, num_mapped)
      for (size_t i = 0; i < lib.seq_count(); ++i) {
        auto seq = lib.GetSequenceView(i);
        MappingRecord rec =
            gpu_results
                ? (((*gpu_results)[seq.id()].pad == 1)
                       ? mapper.TryMap(seq)
                       : FromGpuMapResult((*gpu_results)[seq.id()], seq.id()))
                : mapper.TryMap(seq);

        if (rec.valid) {
          ++num_mapped;
          num_added += collector->AddSingle(
              rec, mapper.refseq().seq_length(rec.contig_id), seq.length(),
              local_range);
        }
      }
    }

    xinfo(
        "Lib {}: total {} reads, aligned {}, added {} reads to local "
        "assembly\n",
        lib_id, lib.seq_count(), num_mapped, num_added);
  }
}

void AssembleAndOutput(const HashMapper &mapper, const SeqPackage &read_pkg,
                       MappingResultCollector &result_collector,
                       const std::string &output_file,
                       const int32_t local_range,
                       const LocalAsmOption &opt) {
  const size_t min_num_reads =
      read_pkg.max_length() > 0 ? local_range / read_pkg.max_length() : 1;
  xinfo("Minimum number of reads to do local assembly: {}\n", min_num_reads);

  ContigWriter local_contig_writer(output_file);

  // Build LPT (largest-first) task list over (cid, strand) to eliminate tail stragglers.
  struct LocalTask {
    uint64_t cid;
    uint32_t n_reads;
    uint8_t strand;
  };
  const uint64_t n_contigs = mapper.refseq().seq_count();
  std::vector<LocalTask> tasks;
  tasks.reserve(n_contigs * 2);
  for (uint64_t cid = 0; cid < n_contigs; ++cid) {
    for (uint8_t strand = 0; strand < 2; ++strand) {
      size_t sz = result_collector.GetMappingCount(cid, strand);
      if (sz > min_num_reads) {
        tasks.push_back(LocalTask{cid, static_cast<uint32_t>(sz), strand});
      }
    }
  }
  std::sort(tasks.begin(), tasks.end(),
            [](const LocalTask &a, const LocalTask &b) {
              return a.n_reads > b.n_reads;
            });

#pragma omp parallel
  {
    LocalIdbaWorkspace ws;
    ws.flat_reads.reserve(65536);
    ws.read_offsets.reserve(512);
    ws.read_lens.reserve(512);
    ws.contig_end.reserve(kMaxLocalRange);

#pragma omp for schedule(dynamic, 1)
    for (size_t tidx = 0; tidx < tasks.size(); ++tidx) {
      const uint64_t cid = tasks[tidx].cid;
      const uint8_t strand = tasks[tidx].strand;
      auto contig_view = mapper.refseq().GetSeqView(cid);
      int cl = contig_view.length();
      auto c_addr = contig_view.raw_address();

      auto &mapping_rslts = result_collector.GetMappingResults(cid, strand);
      ws.flat_reads.clear();
      ws.read_offsets.clear();
      ws.read_lens.clear();
      uint32_t max_read_len = 0;
      uint64_t last_mapping_pos = -1;
      int pos_count = 0;

      for (const auto &encoded_rslt : mapping_rslts) {
        uint64_t pos = MappingResultCollector::GetContigAbsPos(encoded_rslt);
        pos_count = pos == last_mapping_pos ? pos_count + 1 : 1;
        last_mapping_pos = pos;

        if (pos_count <= 3) {
          auto read_view = read_pkg.GetSeqView(
              MappingResultCollector::GetReadId(encoded_rslt));
          uint32_t rsz = read_view.length();
          if (rsz > max_read_len) max_read_len = rsz;
          uint32_t off = static_cast<uint32_t>(ws.flat_reads.size());
          ws.flat_reads.resize(off + rsz);
          ws.read_offsets.push_back(off);
          ws.read_lens.push_back(rsz);
          auto r_addr = read_view.raw_address();
          Unpack2BitToBytes(r_addr.first, r_addr.second, rsz,
                            ws.flat_reads.data() + off);
        }
      }

      if (strand == 0) {
        uint32_t e = static_cast<uint32_t>(std::min(local_range, cl));
        ws.contig_end.resize(e);
        Unpack2BitToBytes(c_addr.first, c_addr.second, e,
                          ws.contig_end.data());
      } else {
        int b = std::max(0, cl - local_range);
        uint32_t elen = static_cast<uint32_t>(cl - b);
        ws.contig_end.resize(elen);
        Unpack2BitToBytes(c_addr.first, c_addr.second + static_cast<uint32_t>(b),
                          elen, ws.contig_end.data());
      }

      LaunchIDBAFast(ws, max_read_len, opt.kmin, opt.kmax, opt.step);

      for (uint64_t j = 0; j < ws.out_contigs.size(); ++j) {
        if (ws.out_contigs[j].size() > opt.min_contig_len &&
            ws.out_contigs[j].size() > opt.kmax) {
          auto str = ws.out_contigs[j].str();
          local_contig_writer.WriteLocalContig(str, cid, strand, j);
        }
      }
    }
  }
}

void RunLocalAssemblyCore(const LocalAsmOption &opt, const SeqPackage &read_pkg,
                          const SequenceLibCollection &lib_collection,
                          const megahit_cuda::CudaApi *cuda,
                          megahit_cuda::DeviceMode dev_mode,
                          bool gpu_reads_resident) {
  SimpleTimer timer;
  timer.reset();
  timer.start();
  HashMapper mapper;
  mapper.LoadAndBuild(opt.contig_file, opt.min_contig_len, opt.seed_kmer,
                      opt.sparsity);
  mapper.SetMappingThreshold(opt.min_mapping_len, opt.similarity);
  timer.stop();
  xinfo("Hash mapper construction time elapsed: {}\n", timer.elapsed());

  std::vector<MegahitGpuMapResult> gpu_results;
  const std::vector<MegahitGpuMapResult> *gpu_results_ptr = nullptr;
  if (cuda && mapper.has_flat_index() && mapper.refseq().seq_count() > 0 &&
      read_pkg.seq_count() > 0) {
    timer.reset();
    timer.start();
    std::string gpu_err;
    if (MapAllReadsGpu(cuda, mapper, read_pkg, gpu_reads_resident, &gpu_results,
                       &gpu_err)) {
      gpu_results_ptr = &gpu_results;
      timer.stop();
      xinfo("GPU read mapping time elapsed: {}\n", timer.elapsed());
    } else if (dev_mode == megahit_cuda::DeviceMode::kGpu) {
      xfatal("GPU read mapping failed in --device gpu mode: {s}\n",
             gpu_err.c_str());
    } else {
      xwarn("CUDA fallback to CPU in local mapping: {s}\n", gpu_err.c_str());
    }
  }

  timer.reset();
  timer.start();
  std::vector<std::vector<MappingRecord>> cached_maps;
  auto insert_sizes =
      EstimateInsertSize(mapper, lib_collection, gpu_results_ptr, &cached_maps);
  timer.stop();
  xinfo("Insert size estimation time elapsed: {}\n", timer.elapsed());

  timer.reset();
  timer.start();
  MappingResultCollector collector(mapper.refseq().seq_count());
  MapToContigs(mapper, lib_collection, insert_sizes, gpu_results_ptr,
               cached_maps, &collector);
  timer.stop();
  xinfo("Mapping time elapsed: {}\n", timer.elapsed());

  cached_maps.clear();
  cached_maps.shrink_to_fit();
  gpu_results.clear();
  gpu_results.shrink_to_fit();

  timer.reset();
  timer.start();
  int32_t max_local_range = GetMaxLocalRange(lib_collection, insert_sizes);
  AssembleAndOutput(mapper, read_pkg, collector, opt.output_file,
                    max_local_range, opt);
  timer.stop();
  xinfo("Local assembly time elapsed: {}\n", timer.elapsed());
}

}  // namespace

void RunLocalAssemblyInMemory(const LocalAsmOption &opt,
                              const SeqPackage &read_pkg,
                              const SequenceLibCollection &lib_collection,
                              const megahit_cuda::CudaApi *cuda,
                              bool gpu_reads_resident) {
  if (opt.num_threads > 0) omp_set_num_threads(opt.num_threads);
  megahit_cuda::DeviceMode dev_mode = megahit_cuda::ParseDeviceMode(opt.device);
  RunLocalAssemblyCore(opt, read_pkg, lib_collection, cuda, dev_mode,
                       gpu_reads_resident);
}

void RunLocalAssembly(const LocalAsmOption &opt) {
  megahit_cuda::DeviceMode dev_mode = megahit_cuda::ParseDeviceMode(opt.device);
  const megahit_cuda::CudaApi *cuda =
      megahit_cuda::AcquireCuda(dev_mode, "local");

  SimpleTimer timer;
  timer.reset();
  timer.start();
  SequenceLibCollection lib_collection;
  SeqPackage read_pkg;
  lib_collection.SetPath(opt.lib_file_prefix);
  lib_collection.Read(&read_pkg);
  timer.stop();
  xinfo("Read lib time elapsed: {}\n", timer.elapsed());

  RunLocalAssemblyCore(opt, read_pkg, lib_collection, cuda, dev_mode, false);
}
