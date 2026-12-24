/**
 * @file contig_graph.h
 * @brief ContigGraph Class (accelerated with compact flat begin-kmer index & vector storage).
 * @author Yu Peng (ypeng@cs.hku.hk)
 * @modified 2026 fastbio contributors
 */

#ifndef __GRAPH_CONTIG_GRAPH_H_

#define __GRAPH_CONTIG_GRAPH_H_

#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <vector>

#include "bit_operation.h"
#include "idba/contig_graph_path.h"
#include "idba/contig_graph_vertex.h"
#include "idba/contig_info.h"
#include "idba/hash.h"
#include "idba/hash_graph.h"
#include "idba/kmer.h"
#include "idba/sequence.h"

class ContigGraph {
 public:
  struct BeginSlot {
    uint64_t hash;
    int32_t vid;
  };

  explicit ContigGraph(uint32_t kmer_size = 0)
      : num_edges_(0), kmer_size_(kmer_size), used_words_(1) {
    set_kmer_size(kmer_size);
  }

  ~ContigGraph() { clear(); }

  void Initialize(const std::deque<Sequence> &contigs,
                  const std::deque<ContigInfo> &contig_infos);

  void Refresh();
  void RefreshVertices();
  void RefreshEdges();

  void AddEdge(ContigGraphVertexAdaptor from, ContigGraphVertexAdaptor to) {
    from.out_edges().Add(to.contig()[kmer_size_ - 1]);
    from.ReverseComplement();
    to.ReverseComplement();
    std::swap(from, to);
    from.out_edges().Add(to.contig()[kmer_size_ - 1]);
  }

  void RemoveEdge(ContigGraphVertexAdaptor current, int x) {
    current.out_edges().Remove(x);
    ContigGraphVertexAdaptor next = GetNeighbor(current, x);
    next.ReverseComplement();
    next.out_edges().Remove(3 - current.contig()[0]);
  }

  void ClearStatus();

  void MergeSimplePaths();

  int64_t Trim(int min_length);

  int64_t RemoveDeadEnd(int min_length);
  int64_t RemoveBubble();

  double IterateCoverage(int min_length, double min_cover, double max_cover,
                         double factor = 1.1);

  bool RemoveLowCoverage(double min_cover, int min_length);

  int64_t Assemble(std::deque<Sequence> &contigs,
                   std::deque<ContigInfo> &contig_infos);

  ContigGraphVertexAdaptor GetNeighbor(const ContigGraphVertexAdaptor &current,
                                       int x) {
    IdbaKmer kmer = current.end_kmer(kmer_size_);
    kmer.ShiftAppend(x);
    return FindVertexAdaptorByBeginIdbaKmer(kmer);
  }

  void GetNeighbors(const ContigGraphVertexAdaptor &current,
                    std::deque<ContigGraphVertexAdaptor> &neighbors) {
    neighbors.clear();
    for (int x = 0; x < 4; ++x) {
      if (current.out_edges()[x]) neighbors.push_back(GetNeighbor(current, x));
    }
  }

  void swap(ContigGraph &contig_graph) {
    begin_slots_.swap(contig_graph.begin_slots_);
    vertices_.swap(contig_graph.vertices_);
    std::swap(num_edges_, contig_graph.num_edges_);
    std::swap(kmer_size_, contig_graph.kmer_size_);
    std::swap(used_words_, contig_graph.used_words_);
  }

  uint32_t kmer_size() const { return kmer_size_; }
  void set_kmer_size(uint32_t kmer_size) {
    kmer_size_ = kmer_size;
    used_words_ = (kmer_size + 31) >> 5;
    if (used_words_ == 0) used_words_ = 1;
  }

  void clear() {
    num_edges_ = 0;
    vertices_.clear();
  }

 private:
  ContigGraph(const ContigGraph &);
  const ContigGraph &operator=(const ContigGraph &);

  void BuildBeginIdbaKmerMap();

  bool GetNextVertexAdaptor(ContigGraphVertexAdaptor &current,
                            ContigGraphVertexAdaptor &next) {
    if (current.out_edges().size() != 1) return false;

    next = GetNeighbor(current, bit_operation::BitToIndex(current.out_edges()));
    return next.in_edges().size() == 1 &&
           !(next.contig_size() == kmer_size_ && next.contig().IsPalindrome());
  }

  bool IsLoop(const ContigGraphPath &path,
              const ContigGraphVertexAdaptor &next) {
    return path.front().id() == next.id();
  }

  bool IsPalindromeLoop(const ContigGraphPath &path,
                        const ContigGraphVertexAdaptor &next) {
    return path.back().id() == next.id();
  }

  inline bool MatchesVertexBegin(const ContigGraphVertex &v, bool is_rev,
                                 const IdbaKmer &begin_kmer) const {
    const Sequence &s = v.contig();
    if (!is_rev) {
      for (uint32_t j = 0; j < kmer_size_; ++j) {
        if (s[j] != begin_kmer[j]) return false;
      }
      return true;
    } else {
      uint32_t n = s.size();
      for (uint32_t j = 0; j < kmer_size_; ++j) {
        if (static_cast<uint8_t>(3 - s[n - 1 - j]) != begin_kmer[j])
          return false;
      }
      return true;
    }
  }

  ContigGraphVertexAdaptor FindVertexAdaptorByBeginIdbaKmer(
      const IdbaKmer &begin_kmer) {
    if (begin_slots_.empty()) return ContigGraphVertexAdaptor();
    IdbaKmer key = begin_kmer.unique_format();
    uint64_t h = key.HashWithWords(used_words_);
    uint32_t mask = static_cast<uint32_t>(begin_slots_.size() - 1);
    uint32_t pos = static_cast<uint32_t>(h) & mask;
    while (true) {
      int32_t vid = begin_slots_[pos].vid;
      if (vid < 0) return ContigGraphVertexAdaptor();
      if (begin_slots_[pos].hash == h) {
        ContigGraphVertex &v = vertices_[vid];
        if (MatchesVertexBegin(v, false, begin_kmer)) {
          return ContigGraphVertexAdaptor(&v, false);
        }
        if (MatchesVertexBegin(v, true, begin_kmer)) {
          return ContigGraphVertexAdaptor(&v, true);
        }
      }
      pos = (pos + 1) & mask;
    }
  }

  bool CycleDetect(ContigGraphVertexAdaptor current,
                   std::map<int, int> &status);
  void TopSortDFS(std::deque<ContigGraphVertexAdaptor> &order,
                  ContigGraphVertexAdaptor current, std::map<int, int> &status);
  int GetDepth(ContigGraphVertexAdaptor current, int length, int &maximum,
               int min_length);

  std::vector<BeginSlot> begin_slots_;
  std::vector<ContigGraphVertex> vertices_;
  uint64_t num_edges_;
  uint32_t kmer_size_;
  uint32_t used_words_;
};

#endif
