/**
 * @file hash_graph.h
 * @brief HashGraph Class (accelerated with dense flat open-addressed vertex table).
 * @author Yu Peng (ypeng@cs.hku.hk)
 * @modified 2026 fastbio contributors
 */

#ifndef __GRAPH_HASH_GRAPH_H_

#define __GRAPH_HASH_GRAPH_H_

#include <algorithm>
#include <cstdint>
#include <deque>
#include <istream>
#include <ostream>
#include <vector>

#include "bit_operation.h"
#include "idba/contig_info.h"
#include "idba/hash_graph_vertex.h"
#include "idba/kmer.h"
#include "idba/sequence.h"
#include "utils/histgram.h"

class IdbaKmer;
class Sequence;

/**
 * @brief Compact single-threaded open-addressed table backed by a dense vertex
 * vector for cache-local traversal and O(1) amortized reuse across contigs.
 */
class FlatVertexTable {
 public:
  static constexpr uint32_t kInitialBuckets = 4096;

  FlatVertexTable() : buckets_(kInitialBuckets, -1), used_words_(1) {
    vertices_.reserve(2048);
  }

  void set_used_words(uint32_t used_words) {
    used_words_ = used_words > 0 ? used_words : 1;
  }

  HashGraphVertex *find_ptr(const IdbaKmer &key) {
    uint32_t mask = static_cast<uint32_t>(buckets_.size() - 1);
    uint32_t pos = static_cast<uint32_t>(key.HashWithWords(used_words_)) & mask;
    while (true) {
      int32_t idx = buckets_[pos];
      if (idx < 0) return nullptr;
      if (vertices_[idx].key().EqualWithWords(key, used_words_)) {
        return &vertices_[idx];
      }
      pos = (pos + 1) & mask;
    }
  }

  HashGraphVertex &find_or_insert(const IdbaKmer &key) {
    if ((vertices_.size() + 1) * 2 >= buckets_.size()) {
      rehash(buckets_.size() * 2);
    }
    uint32_t mask = static_cast<uint32_t>(buckets_.size() - 1);
    uint32_t pos = static_cast<uint32_t>(key.HashWithWords(used_words_)) & mask;
    while (true) {
      int32_t idx = buckets_[pos];
      if (idx < 0) {
        int32_t new_idx = static_cast<int32_t>(vertices_.size());
        vertices_.emplace_back(key);
        buckets_[pos] = new_idx;
        return vertices_[new_idx];
      }
      if (vertices_[idx].key().EqualWithWords(key, used_words_)) {
        return vertices_[idx];
      }
      pos = (pos + 1) & mask;
    }
  }

  template <typename UnaryProc>
  UnaryProc &for_each(UnaryProc &op) {
    for (auto &v : vertices_) {
      op(v);
    }
    return op;
  }

  template <typename UnaryProc>
  UnaryProc &for_each(UnaryProc &op) const {
    for (const auto &v : vertices_) {
      op(v);
    }
    return op;
  }

  const std::vector<HashGraphVertex> &vertices() const { return vertices_; }
  std::vector<HashGraphVertex> &vertices() { return vertices_; }

  void reserve(uint64_t capacity) {
    vertices_.reserve(capacity);
    size_t target = buckets_.size();
    while (capacity * 2 >= target) target *= 2;
    if (target > buckets_.size()) {
      rehash(target);
    }
  }

  uint64_t size() const { return vertices_.size(); }

  void clear() {
    if (vertices_.empty()) return;
    vertices_.clear();
    if (buckets_.size() > (1u << 16)) {
      buckets_.assign(static_cast<size_t>(kInitialBuckets), -1);
    } else {
      std::fill(buckets_.begin(), buckets_.end(), -1);
    }
  }

  void swap(FlatVertexTable &other) {
    vertices_.swap(other.vertices_);
    buckets_.swap(other.buckets_);
    std::swap(used_words_, other.used_words_);
  }

 private:
  void rehash(size_t new_buckets) {
    buckets_.assign(new_buckets, -1);
    uint32_t mask = static_cast<uint32_t>(new_buckets - 1);
    for (int32_t i = 0, n = static_cast<int32_t>(vertices_.size()); i < n;
         ++i) {
      uint32_t pos =
          static_cast<uint32_t>(vertices_[i].key().HashWithWords(used_words_)) &
          mask;
      while (buckets_[pos] >= 0) {
        pos = (pos + 1) & mask;
      }
      buckets_[pos] = i;
    }
  }

  std::vector<HashGraphVertex> vertices_;
  std::vector<int32_t> buckets_;
  uint32_t used_words_;
};

/**
 * @brief It is a hash table based de Bruijn graph implementation.
 */
class HashGraph {
 public:
  typedef FlatVertexTable vertex_table_type;

  explicit HashGraph(uint32_t kmer_size = 0) { set_kmer_size(kmer_size); }
  ~HashGraph() {}

  HashGraphVertexAdaptor FindVertexAdaptor(const IdbaKmer &kmer) {
    IdbaKmer key = kmer.unique_format();
    HashGraphVertex *p = vertex_table_.find_ptr(key);
    return (p != nullptr ? HashGraphVertexAdaptor(p, !kmer.EqualWithWords(key, used_words_))
                         : HashGraphVertexAdaptor(NULL));
  }

  int64_t InsertKmers(const Sequence &seq);
  int64_t InsertUncountKmers(const Sequence &seq);

  void ClearStatus() {
    for (auto &v : vertex_table_.vertices()) {
      v.status().clear();
    }
  }

  int64_t Assemble(std::deque<Sequence> &contigs,
                   std::deque<ContigInfo> &contig_infos);

  void reserve(uint64_t capacity) { vertex_table_.reserve(capacity); }

  uint32_t kmer_size() const { return kmer_size_; }
  void set_kmer_size(uint32_t kmer_size) {
    kmer_size_ = kmer_size;
    used_words_ = (kmer_size + 31) >> 5;
    if (used_words_ == 0) used_words_ = 1;
    vertex_table_.set_used_words(used_words_);
  }

  Histgram<int, NullMutex> coverage_histgram() {
    CoverageHistgramFunc func;
    vertex_table_.for_each(func);
    return func.histgram();
  }

  int coverage_percentile(double p) const {
    const auto &verts = vertex_table_.vertices();
    const size_t total = verts.size();
    if (total == 0) return 0;
    const size_t half = static_cast<size_t>(total * p);
    static constexpr int kFastMax = 4096;
    uint32_t bins[kFastMax] = {0};
    std::vector<int> overflow;
    for (const auto &v : verts) {
      int c = v.count();
      if (c >= 0 && c < kFastMax) {
        ++bins[c];
      } else {
        overflow.push_back(c);
      }
    }
    if (!overflow.empty()) {
      std::sort(overflow.begin(), overflow.end());
      size_t sum = 0;
      size_t oi = 0;
      while (oi < overflow.size() && overflow[oi] < 0) {
        sum += 1;
        if (sum > half) return overflow[oi];
        ++oi;
      }
      for (int c = 0; c < kFastMax; ++c) {
        sum += bins[c];
        if (sum > half) return c;
      }
      while (oi < overflow.size()) {
        sum += 1;
        if (sum > half) return overflow[oi];
        ++oi;
      }
      return 0;
    }
    size_t sum = 0;
    for (int c = 0; c < kFastMax; ++c) {
      sum += bins[c];
      if (sum > half) return c;
    }
    return 0;
  }

  void swap(HashGraph &hash_graph) {
    if (this != &hash_graph) {
      vertex_table_.swap(hash_graph.vertex_table_);
      std::swap(kmer_size_, hash_graph.kmer_size_);
      std::swap(used_words_, hash_graph.used_words_);
    }
  }

  uint64_t num_vertices() const { return vertex_table_.size(); }
  void clear() { vertex_table_.clear(); }

 private:
#if __cplusplus >= 201103L
  HashGraph(const HashGraph &) = delete;
  const HashGraph &operator=(const HashGraph &) = delete;
#else
  HashGraph(const HashGraph &);
  const HashGraph &operator=(const HashGraph &);
#endif

  bool GetNextVertexAdaptor(const HashGraphVertexAdaptor &current,
                            HashGraphVertexAdaptor &next) {
    if (current.out_edges().size() != 1) return false;

    IdbaKmer kmer = current.kmer();
    kmer.ShiftAppend(bit_operation::BitToIndex(current.out_edges()));
    next = FindVertexAdaptor(kmer);

    return !kmer.IsPalindrome() && next.in_edges().size() == 1;
  }

  bool IsLoop(const Sequence &contig, HashGraphVertexAdaptor &next) {
    IdbaKmer kmer = next.kmer();
    return contig.GetIdbaKmer(0, kmer_size_).EqualWithWords(kmer, used_words_);
  }

  bool IsPalindromeLoop(const Sequence &contig, HashGraphVertexAdaptor &next) {
    IdbaKmer rev_comp = next.kmer();
    rev_comp.ReverseComplement();

    return contig.GetIdbaKmer(contig.size() - kmer_size_, kmer_size_)
        .EqualWithWords(rev_comp, used_words_);
  }

  class AssembleFunc {
   public:
    AssembleFunc(HashGraph *hash_graph) : hash_graph_(hash_graph) {}
    ~AssembleFunc() {}

    void operator()(HashGraphVertex &vertex);

    std::deque<Sequence> &contigs() { return contigs_; }
    std::deque<ContigInfo> &contig_infos() { return contig_infos_; }

   private:
    HashGraph *hash_graph_;
    std::deque<Sequence> contigs_;
    std::deque<ContigInfo> contig_infos_;
  };

  class CoverageHistgramFunc {
   public:
    void operator()(HashGraphVertex &vertex) {
      histgram_.insert(vertex.count());
    }

    const Histgram<int, NullMutex> &histgram() { return histgram_; }

   private:
    Histgram<int, NullMutex> histgram_;
  };

  vertex_table_type vertex_table_;
  uint32_t kmer_size_{0};
  uint32_t used_words_{1};
};

namespace std {
inline void swap(HashGraph &x, HashGraph &y) { x.swap(y); }
}  // namespace std

#endif
