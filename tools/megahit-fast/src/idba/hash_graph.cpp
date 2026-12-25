/**
 * @file hash_graph.cpp
 * @brief HashGraph implementation with rolling reverse-complement k-mer tracking.
 * @author Yu Peng (ypeng@cs.hku.hk)
 * @modified 2026 fastbio contributors
 */

#include "idba/hash_graph.h"

#include <algorithm>
#include <deque>
#include <stdexcept>

#include "bit_operation.h"
#include "idba/contig_builder.h"
#include "idba/contig_info.h"
#include "idba/hash_graph_vertex.h"
#include "idba/kmer.h"
#include "idba/sequence.h"
#include "utils/histgram.h"

using namespace std;

namespace {

template <bool kCount>
int64_t InsertKmersImpl(FlatVertexTable &vertex_table, uint32_t kmer_size,
                        uint32_t used_words, const Sequence &seq) {
  const uint32_t seq_len = seq.size();
  if (seq_len < kmer_size) return 0;

  int64_t num_kmers = 0;

  if (kmer_size <= 31) {
    const uint32_t shift_top = (kmer_size - 1) << 1;
    const uint64_t mask = (1ULL << (kmer_size << 1)) - 1ULL;
    uint64_t kf = 0;
    uint64_t kr = 0;
    IdbaKmer key(kmer_size);
    int length = 0;

    for (uint32_t i = 0; i < seq_len; ++i) {
      uint8_t base = seq[i];
      if (base < 4) {
        kf = (kf >> 2) | (static_cast<uint64_t>(base) << shift_top);
        kr = ((kr << 2) | static_cast<uint64_t>(3 - base)) & mask;
        ++length;
        if (length < static_cast<int>(kmer_size)) continue;

        bool is_rev = (kr < kf);
        key.raw_data()[0] = is_rev ? kr : kf;
        HashGraphVertex &vertex = vertex_table.find_or_insert(key);
        if (kCount) {
          vertex.count() += 1;
        }
        HashGraphVertexAdaptor adaptor(&vertex, is_rev);

        if (length > static_cast<int>(kmer_size) && seq[i - kmer_size] < 4)
          adaptor.in_edges().Add(3 - seq[i - kmer_size]);
        if (i + 1 < seq_len && seq[i + 1] < 4)
          adaptor.out_edges().Add(seq[i + 1]);

        ++num_kmers;
      } else {
        kf = 0;
        kr = 0;
        length = 0;
      }
    }
    return num_kmers;
  }

  IdbaKmer kmer(kmer_size);
  IdbaKmer rev_kmer(kmer_size);
  int length = 0;
  for (uint32_t i = 0; i < seq_len; ++i) {
    uint8_t base = seq[i];
    if (base < 4) {
      kmer.ShiftAppend(base);
      rev_kmer.ShiftPreappend(3 - base);
      ++length;
      if (length < static_cast<int>(kmer_size)) continue;

      bool is_rev = rev_kmer.LessWithWords(kmer, used_words);
      const IdbaKmer &key = is_rev ? rev_kmer : kmer;
      HashGraphVertex &vertex = vertex_table.find_or_insert(key);
      if (kCount) {
        vertex.count() += 1;
      }
      HashGraphVertexAdaptor adaptor(&vertex, is_rev);

      if (length > static_cast<int>(kmer_size) && seq[i - kmer_size] < 4)
        adaptor.in_edges().Add(3 - seq[i - kmer_size]);
      if (i + 1 < seq_len && seq[i + 1] < 4)
        adaptor.out_edges().Add(seq[i + 1]);

      ++num_kmers;
    } else {
      length = 0;
    }
  }

  return num_kmers;
}

}  // namespace

int64_t HashGraph::InsertKmers(const Sequence &seq) {
  return InsertKmersImpl<true>(vertex_table_, kmer_size_, used_words_, seq);
}

int64_t HashGraph::InsertUncountKmers(const Sequence &seq) {
  return InsertKmersImpl<false>(vertex_table_, kmer_size_, used_words_, seq);
}

int64_t HashGraph::Assemble(std::deque<Sequence> &contigs,
                            std::deque<ContigInfo> &contig_infos) {
  contigs.clear();
  contig_infos.clear();
  AssembleFunc func(this);
  vertex_table_.for_each(func);
  contigs.swap(func.contigs());
  contig_infos.swap(func.contig_infos());
  ClearStatus();
  return contigs.size();
}

void HashGraph::AssembleFunc::operator()(HashGraphVertex &vertex) {
  if (!vertex.status().Lock(0)) return;

  ContigBuilder contig_builder;
  contig_builder.Append(HashGraphVertexAdaptor(&vertex));

  if (!vertex.kmer().IsPalindrome()) {
    for (int strand = 0; strand < 2; ++strand) {
      HashGraphVertexAdaptor current(&vertex, strand);

      while (true) {
        HashGraphVertexAdaptor next;
        if (!hash_graph_->GetNextVertexAdaptor(current, next)) break;

        if (hash_graph_->IsPalindromeLoop(contig_builder.contig(), next)) break;

        if (hash_graph_->IsLoop(contig_builder.contig(), next)) return;

        if (!next.status().LockPreempt(0)) return;

        contig_builder.Append(next);
        current = next;
      }

      contig_builder.ReverseComplement();
    }
  }

  contigs_.push_back(contig_builder.contig());
  contig_infos_.push_back(contig_builder.contig_info());
}
