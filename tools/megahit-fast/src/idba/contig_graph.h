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
#include <cstring>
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
    from.out_edges().Add(to.get_base(kmer_size_ - 1));
    from.ReverseComplement();
    to.ReverseComplement();
    std::swap(from, to);
    from.out_edges().Add(to.get_base(kmer_size_ - 1));
  }

  void RemoveEdge(ContigGraphVertexAdaptor current, int x) {
    current.out_edges().Remove(x);
    ContigGraphVertexAdaptor next = GetNeighbor(current, x);
    next.ReverseComplement();
    next.out_edges().Remove(3 - current.get_base(0));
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
    if (kmer_size_ <= 31) {
      uint64_t end_k = ExtractEnd64(current);
      uint64_t shift_top = (kmer_size_ - 1u) << 1;
      uint64_t next_k = (end_k >> 2) | (static_cast<uint64_t>(x & 3) << shift_top);
      return FindVertexByBegin64(next_k);
    }
    if (kmer_size_ <= 256) {
      uint8_t q[256];
      ExtractEndShiftedBytes(current, static_cast<uint8_t>(x & 3), q);
      return FindVertexByBeginBytes(q);
    }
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

  static inline uint64_t HashU64Fast(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  inline uint64_t RevComp64(uint64_t v) const {
    bit_operation::ReverseComplement(v);
    uint32_t rem = kmer_size_ & 31u;
    if (rem != 0) v >>= ((32u - rem) << 1);
    return v;
  }

  inline uint64_t ExtractBegin64(const ContigGraphVertex &v, bool is_rev) const {
    const uint8_t *b = v.contig().raw_bytes();
    uint64_t val = 0;
    if (!is_rev) {
      for (int j = static_cast<int>(kmer_size_) - 1; j >= 0; --j) {
        val = (val << 2) | (b[j] & 3u);
      }
    } else {
      uint32_t n = v.contig().size();
      for (int j = static_cast<int>(kmer_size_) - 1; j >= 0; --j) {
        val = (val << 2) | ((3u - b[n - 1u - j]) & 3u);
      }
    }
    return val;
  }

  inline uint64_t ExtractEnd64(const ContigGraphVertexAdaptor &current) const {
    const uint8_t *b = current.raw_contig().raw_bytes();
    uint32_t n = current.contig_size();
    uint64_t val = 0;
    if (!current.is_reverse()) {
      const uint8_t *p = b + (n - kmer_size_);
      for (int j = static_cast<int>(kmer_size_) - 1; j >= 0; --j) {
        val = (val << 2) | (p[j] & 3u);
      }
    } else {
      for (int j = static_cast<int>(kmer_size_) - 1; j >= 0; --j) {
        val = (val << 2) | ((3u - b[kmer_size_ - 1u - j]) & 3u);
      }
    }
    return val;
  }

  inline bool MatchesVertexBegin64(const ContigGraphVertex &v, bool is_rev,
                                   uint64_t k64) const {
    return ExtractBegin64(v, is_rev) == k64;
  }

  static inline uint64_t HashBytesCanon(const uint8_t *q, uint32_t k) {
    uint64_t hf = 1469598103934665603ULL;
    uint64_t hr = 1469598103934665603ULL;
    for (uint32_t j = 0; j < k; ++j) {
      hf = (hf ^ q[j]) * 1099511628211ULL;
      hr = (hr ^ (3u - q[k - 1u - j])) * 1099511628211ULL;
    }
    uint64_t lo = hf < hr ? hf : hr;
    uint64_t hi = hf < hr ? hr : hf;
    return HashU64Fast(lo ^ (hi * 0x9E3779B97F4A7C15ULL));
  }

  inline void ExtractBeginBytes(const ContigGraphVertex &v, bool is_rev,
                                uint8_t *dst) const {
    const uint8_t *b = v.contig().raw_bytes();
    if (!is_rev) {
      std::memcpy(dst, b, kmer_size_);
    } else {
      uint32_t n = v.contig().size();
      for (uint32_t j = 0; j < kmer_size_; ++j) {
        dst[j] = static_cast<uint8_t>(3u - b[n - 1u - j]);
      }
    }
  }

  inline void ExtractEndShiftedBytes(const ContigGraphVertexAdaptor &current,
                                     uint8_t x, uint8_t *dst) const {
    const uint8_t *b = current.raw_contig().raw_bytes();
    uint32_t n = current.contig_size();
    uint32_t km1 = kmer_size_ - 1u;
    if (!current.is_reverse()) {
      std::memcpy(dst, b + (n - km1), km1);
    } else {
      for (uint32_t j = 0; j < km1; ++j) {
        dst[j] = static_cast<uint8_t>(3u - b[km1 - 1u - j]);
      }
    }
    dst[km1] = x;
  }

  inline bool MatchesVertexBeginBytes(const ContigGraphVertex &v, bool is_rev,
                                      const uint8_t *q) const {
    const uint8_t *b = v.contig().raw_bytes();
    if (!is_rev) {
      return std::memcmp(b, q, kmer_size_) == 0;
    } else {
      uint32_t n = v.contig().size();
      for (uint32_t j = 0; j < kmer_size_; ++j) {
        if (static_cast<uint8_t>(3u - b[n - 1u - j]) != q[j]) return false;
      }
      return true;
    }
  }

  ContigGraphVertexAdaptor FindVertexByBeginBytes(const uint8_t *q) {
    if (begin_slots_.empty()) return ContigGraphVertexAdaptor();
    uint64_t h = HashBytesCanon(q, kmer_size_);
    uint32_t mask = static_cast<uint32_t>(begin_slots_.size() - 1);
    uint32_t pos = static_cast<uint32_t>(h) & mask;
    while (true) {
      int32_t vid = begin_slots_[pos].vid;
      if (vid < 0) return ContigGraphVertexAdaptor();
      if (begin_slots_[pos].hash == h) {
        ContigGraphVertex &v = vertices_[vid];
        if (MatchesVertexBeginBytes(v, false, q)) {
          return ContigGraphVertexAdaptor(&v, false);
        }
        if (MatchesVertexBeginBytes(v, true, q)) {
          return ContigGraphVertexAdaptor(&v, true);
        }
      }
      pos = (pos + 1) & mask;
    }
  }

  ContigGraphVertexAdaptor FindVertexByBegin64(uint64_t begin_k64) {
    if (begin_slots_.empty()) return ContigGraphVertexAdaptor();
    uint64_t rc = RevComp64(begin_k64);
    uint64_t canon = begin_k64 < rc ? begin_k64 : rc;
    uint64_t h = HashU64Fast(canon);
    uint32_t mask = static_cast<uint32_t>(begin_slots_.size() - 1);
    uint32_t pos = static_cast<uint32_t>(h) & mask;
    while (true) {
      int32_t vid = begin_slots_[pos].vid;
      if (vid < 0) return ContigGraphVertexAdaptor();
      if (begin_slots_[pos].hash == h) {
        ContigGraphVertex &v = vertices_[vid];
        if (MatchesVertexBegin64(v, false, begin_k64)) {
          return ContigGraphVertexAdaptor(&v, false);
        }
        if (MatchesVertexBegin64(v, true, begin_k64)) {
          return ContigGraphVertexAdaptor(&v, true);
        }
      }
      pos = (pos + 1) & mask;
    }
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
