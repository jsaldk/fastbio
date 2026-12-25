/*
 *  Compact direct open-addressed HashGraph for MEGAHIT-fast local assembly.
 *  Copyright (C) 2026 fastbio contributors (derived from MEGAHIT v1.2.9 / IDBA)
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 */

#ifndef MEGAHIT_COMPACT_HASH_GRAPH_H_
#define MEGAHIT_COMPACT_HASH_GRAPH_H_

#include <algorithm>
#include <cstdint>
#include <deque>
#include <vector>

#include "idba/bit_edges.h"
#include "idba/bit_operation.h"
#include "idba/contig_info.h"
#include "idba/sequence.h"

template <int W>
class CompactHashGraph {
 public:
  struct Key {
    uint64_t w[W];
  };

  struct Vertex {
    Key key;
    int32_t count;
    uint8_t status;  // 0xFF = empty, 0 = occupied unvisited, 1 = visited
    uint8_t in_edges;
    uint8_t out_edges;
    uint8_t pad;
  };

  enum : uint32_t {
    kInitialSlots = 2048u,
    kEmptyStatus = 0xFFu
  };

  CompactHashGraph() : k_(0) {
    Vertex empty_v = {};
    empty_v.status = kEmptyStatus;
    slots_.assign(kInitialSlots, empty_v);
    order_.reserve(1024);
  }

  void set_kmer_size(uint32_t k) {
    k_ = k;
    last_shift_ = ((k - 1) & 31u) << 1;
    uint32_t rem = k & 31u;
    top_mask_ = (rem == 0) ? ~0ULL : ((1ULL << (rem << 1)) - 1ULL);
  }

  void clear() {
    if (order_.empty()) return;
    if (slots_.size() > 8192u) {
      Vertex empty_v = {};
      empty_v.status = kEmptyStatus;
      slots_.assign(kInitialSlots, empty_v);
    } else {
      Vertex *sptr = slots_.data();
      for (uint32_t idx : order_) {
        sptr[idx].status = kEmptyStatus;
      }
    }
    order_.clear();
  }

  uint64_t num_vertices() const { return order_.size(); }

  static inline bool KeyEqual(const Key &a, const Key &b) {
    if (W == 1) return a.w[0] == b.w[0];
    if (W == 2) return a.w[0] == b.w[0] && a.w[1] == b.w[1];
    for (int i = 0; i < W; ++i) {
      if (a.w[i] != b.w[i]) return false;
    }
    return true;
  }

  static inline bool KeyLess(const Key &a, const Key &b) {
    if (W == 1) return a.w[0] < b.w[0];
    if (W == 2) {
      return a.w[1] != b.w[1] ? (a.w[1] < b.w[1]) : (a.w[0] < b.w[0]);
    }
    for (int i = W - 1; i >= 0; --i) {
      if (a.w[i] != b.w[i]) return a.w[i] < b.w[i];
    }
    return false;
  }

  static inline uint32_t KeyHash32(const Key &a) {
    uint64_t h = a.w[0];
    if (W >= 2) h ^= a.w[1] * 0x9e3779b97f4a7c15ULL;
    if (W >= 3) h ^= a.w[2] * 0xbf58476d1ce4e5b9ULL;
    if (W >= 4) h ^= a.w[3] * 0x94d049bb133111ebULL;
    if (W >= 5) h ^= a.w[4] * 0xd6e8feb86659fd93ULL;
    h ^= h >> 21;
    h *= 0x9e3779b97f4a7c15ULL;
    return static_cast<uint32_t>(h >> 32);
  }

  inline void ShiftAppend(Key &k, uint8_t ch) const {
    if (W == 1) {
      k.w[0] = (k.w[0] >> 2) | (static_cast<uint64_t>(ch) << last_shift_);
      return;
    }
    for (int i = 0; i + 1 < W; ++i) {
      k.w[i] = (k.w[i] >> 2) | (k.w[i + 1] << 62);
    }
    k.w[W - 1] = (k.w[W - 1] >> 2) | (static_cast<uint64_t>(ch) << last_shift_);
  }

  inline void ShiftPreappend(Key &k, uint8_t ch) const {
    if (W == 1) {
      k.w[0] = ((k.w[0] << 2) | static_cast<uint64_t>(ch)) & top_mask_;
      return;
    }
    for (int i = W - 1; i > 0; --i) {
      k.w[i] = (k.w[i] << 2) | (k.w[i - 1] >> 62);
    }
    k.w[0] = (k.w[0] << 2) | static_cast<uint64_t>(ch);
    k.w[W - 1] &= top_mask_;
  }

  inline Key RevComp(const Key &src) const {
    Key dst;
    if (W == 1) {
      uint64_t v = src.w[0];
      bit_operation::ReverseComplement(v);
      uint32_t rem = k_ & 31u;
      if (rem != 0) v >>= ((32u - rem) << 1);
      dst.w[0] = v;
      return dst;
    }
    for (int i = 0; i < W; ++i) {
      uint64_t v = src.w[W - 1 - i];
      bit_operation::ReverseComplement(v);
      dst.w[i] = v;
    }
    uint32_t rem = k_ & 31u;
    if (rem != 0) {
      unsigned offset = (32u - rem) << 1;
      for (int i = 0; i + 1 < W; ++i) {
        dst.w[i] = (dst.w[i] >> offset) | (dst.w[i + 1] << (64u - offset));
      }
      dst.w[W - 1] >>= offset;
    }
    return dst;
  }

  inline int32_t FindIdx(const Key &key) const {
    uint32_t mask = static_cast<uint32_t>(slots_.size() - 1);
    uint32_t pos = KeyHash32(key) & mask;
    const Vertex *sptr = slots_.data();
    while (true) {
      if (sptr[pos].status == kEmptyStatus) return -1;
      if (KeyEqual(sptr[pos].key, key)) return static_cast<int32_t>(pos);
      pos = (pos + 1) & mask;
    }
  }

  inline Vertex &FindOrInsert(const Key &key) {
    uint32_t mask = static_cast<uint32_t>(slots_.size() - 1);
    uint32_t pos = KeyHash32(key) & mask;
    Vertex *sptr = slots_.data();
    while (true) {
      Vertex &s = sptr[pos];
      if (s.status == kEmptyStatus) {
        if ((order_.size() + 1) * 2 >= slots_.size()) {
          Rehash(slots_.size() * 2);
          mask = static_cast<uint32_t>(slots_.size() - 1);
          sptr = slots_.data();
          pos = KeyHash32(key) & mask;
          while (sptr[pos].status != kEmptyStatus) {
            pos = (pos + 1) & mask;
          }
        }
        Vertex &ns = sptr[pos];
        ns.key = key;
        ns.count = 0;
        ns.status = 0;
        ns.in_edges = 0;
        ns.out_edges = 0;
        ns.pad = 0;
        order_.push_back(pos);
        return ns;
      }
      if (KeyEqual(s.key, key)) {
        return s;
      }
      pos = (pos + 1) & mask;
    }
  }

  template <bool kCount>
  void InsertBases(const uint8_t *bases, uint32_t seq_len) {
    if (seq_len < k_) return;
    Key kf = {};
    Key kr = {};
    uint32_t length = 0;

    for (uint32_t i = 0; i < seq_len; ++i) {
      uint8_t base = bases[i];
      if (base < 4) {
        ShiftAppend(kf, base);
        ShiftPreappend(kr, static_cast<uint8_t>(3u - base));
        ++length;
        if (length < k_) continue;

        bool is_rev = KeyLess(kr, kf);
        Vertex &v = FindOrInsert(is_rev ? kr : kf);
        if (kCount) {
          v.count += 1;
        }
        if (length > k_ && bases[i - k_] < 4) {
          uint8_t bit = static_cast<uint8_t>(1u << (3u - bases[i - k_]));
          if (!is_rev)
            v.in_edges |= bit;
          else
            v.out_edges |= bit;
        }
        if (i + 1 < seq_len && bases[i + 1] < 4) {
          uint8_t bit = static_cast<uint8_t>(1u << bases[i + 1]);
          if (!is_rev)
            v.out_edges |= bit;
          else
            v.in_edges |= bit;
        }
      } else {
        kf = {};
        kr = {};
        length = 0;
      }
    }
  }

  // Direct L1-friendly open-addressed insertion (zero indirection on 99% hit path).
  template <bool kCount>
  void InsertBases2Bit(const uint8_t *bases, uint32_t seq_len) {
    if (seq_len < k_) return;
    Key kf = {};
    Key kr = {};
    for (uint32_t i = 0; i + 1 < k_; ++i) {
      uint8_t base = bases[i];
      ShiftAppend(kf, base);
      ShiftPreappend(kr, static_cast<uint8_t>(3u - base));
    }
    const uint32_t last_i = seq_len - 1u;
    uint32_t mask = static_cast<uint32_t>(slots_.size() - 1);
    Vertex *sptr = slots_.data();
    for (uint32_t i = k_ - 1u; i < seq_len; ++i) {
      uint8_t base = bases[i];
      ShiftAppend(kf, base);
      ShiftPreappend(kr, static_cast<uint8_t>(3u - base));

      bool is_rev = KeyLess(kr, kf);
      const Key &ck = is_rev ? kr : kf;
      uint32_t pos = KeyHash32(ck) & mask;
      Vertex *vp;
      while (true) {
        Vertex &s = sptr[pos];
        if (s.status != kEmptyStatus) {
          if (KeyEqual(s.key, ck)) {
            vp = &s;
            break;
          }
          pos = (pos + 1) & mask;
        } else {
          if ((order_.size() + 1) * 2 >= slots_.size()) {
            Rehash(slots_.size() * 2);
            mask = static_cast<uint32_t>(slots_.size() - 1);
            sptr = slots_.data();
            pos = KeyHash32(ck) & mask;
            while (sptr[pos].status != kEmptyStatus) {
              pos = (pos + 1) & mask;
            }
          }
          Vertex &ns = sptr[pos];
          ns.key = ck;
          ns.count = 0;
          ns.status = 0;
          ns.in_edges = 0;
          ns.out_edges = 0;
          ns.pad = 0;
          order_.push_back(pos);
          vp = &ns;
          break;
        }
      }
      if (kCount) vp->count += 1;
      if (i >= k_) {
        uint8_t bit = static_cast<uint8_t>(1u << (3u - bases[i - k_]));
        if (!is_rev)
          vp->in_edges |= bit;
        else
          vp->out_edges |= bit;
      }
      if (i < last_i) {
        uint8_t bit = static_cast<uint8_t>(1u << bases[i + 1]);
        if (!is_rev)
          vp->out_edges |= bit;
        else
          vp->in_edges |= bit;
      }
    }
  }

  int coverage_percentile(double p) const {
    const size_t total = order_.size();
    if (total == 0) return 0;
    const size_t half = static_cast<size_t>(total * p);
    static constexpr int kFastMax = 4096;
    uint32_t bins[kFastMax] = {0};
    std::vector<int> overflow;
    const Vertex *sptr = slots_.data();
    for (uint32_t idx : order_) {
      int c = sptr[idx].count;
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

  static inline int PopCount4(uint8_t e) {
    static const uint8_t kPop[16] = {0, 1, 1, 2, 1, 2, 2, 3,
                                     1, 2, 2, 3, 2, 3, 3, 4};
    return kPop[e & 15u];
  }

  static inline uint8_t BitToBase(uint8_t e) {
    static const uint8_t kIdx[16] = {0, 0, 1, 0, 2, 0, 1, 0,
                                     3, 0, 1, 0, 2, 0, 1, 0};
    return kIdx[e & 15u];
  }

  int64_t Assemble(std::deque<Sequence> &contigs,
                   std::deque<ContigInfo> &contig_infos) {
    contigs.clear();
    contig_infos.clear();
    const bool odd_k = (k_ & 1u) != 0;
    Vertex *sptr = slots_.data();

    Sequence seq;
    for (uint32_t start_idx : order_) {
      Vertex &sv = sptr[start_idx];
      if (sv.status != 0) continue;
      sv.status = 1;

      seq.resize(k_);
      for (uint32_t j = 0; j < k_; ++j) {
        seq[j] = static_cast<uint8_t>((sv.key.w[j >> 5] >> ((j & 31u) << 1)) &
                                      3u);
      }

      uint8_t in_e = sv.in_edges;
      uint8_t out_e = sv.out_edges;
      uint32_t total_count = static_cast<uint32_t>(sv.count);

      Key start_rc = RevComp(sv.key);
      bool start_pal = (!odd_k && KeyEqual(sv.key, start_rc));

      bool is_loop_discard = false;
      if (!start_pal) {
        int32_t front_idx = static_cast<int32_t>(start_idx);
        bool front_rev = false;
        int32_t end0_idx = static_cast<int32_t>(start_idx);
        bool end0_rev = false;

        for (int strand = 0; strand < 2; ++strand) {
          int32_t cur_idx = static_cast<int32_t>(start_idx);
          bool cur_rev = (strand == 1);
          Key cur_f = (strand == 0) ? sv.key : start_rc;
          Key cur_r = (strand == 0) ? start_rc : sv.key;

          if (strand == 1) {
            front_idx = end0_idx;
            front_rev = !end0_rev;
          }

          while (true) {
            uint8_t cur_out =
                cur_rev ? sptr[cur_idx].in_edges : sptr[cur_idx].out_edges;
            if (PopCount4(cur_out) != 1) break;

            uint8_t b = BitToBase(cur_out);
            ShiftAppend(cur_f, b);
            ShiftPreappend(cur_r, static_cast<uint8_t>(3u - b));

            if (!odd_k && KeyEqual(cur_f, cur_r)) break;

            bool next_rev = KeyLess(cur_r, cur_f);
            int32_t next_idx = FindIdx(next_rev ? cur_r : cur_f);
            if (next_idx < 0) break;

            uint8_t next_in =
                next_rev ? sptr[next_idx].out_edges : sptr[next_idx].in_edges;
            if (PopCount4(next_in) != 1) break;

            if (next_idx == cur_idx && next_rev != cur_rev) break;

            if (next_idx == front_idx && next_rev == front_rev) {
              is_loop_discard = true;
              break;
            }

            if (sptr[next_idx].status != 0) {
              is_loop_discard = true;
              break;
            }
            sptr[next_idx].status = 1;

            seq += b;
            total_count += static_cast<uint32_t>(sptr[next_idx].count);
            out_e =
                next_rev ? sptr[next_idx].in_edges : sptr[next_idx].out_edges;
            cur_idx = next_idx;
            cur_rev = next_rev;
          }

          if (is_loop_discard) break;
          if (strand == 0) {
            end0_idx = cur_idx;
            end0_rev = cur_rev;
          }
          seq.ReverseComplement();
          std::swap(in_e, out_e);
        }
      }

      if (!is_loop_discard) {
        ContigInfo ci;
        ci.in_edges() = in_e;
        ci.out_edges() = out_e;
        ci.set_kmer_size(k_);
        ci.set_kmer_count(total_count);
        contigs.emplace_back();
        contigs.back().swap(seq);
        contig_infos.push_back(ci);
      }
    }

    for (uint32_t idx : order_) {
      sptr[idx].status = 0;
    }
    return static_cast<int64_t>(contigs.size());
  }

 private:
  void Rehash(size_t new_cap) {
    Vertex empty_v = {};
    empty_v.status = kEmptyStatus;
    std::vector<Vertex> new_slots(new_cap, empty_v);
    uint32_t mask = static_cast<uint32_t>(new_cap - 1);
    const Vertex *old_ptr = slots_.data();
    Vertex *new_ptr = new_slots.data();
    for (size_t i = 0; i < order_.size(); ++i) {
      const Vertex &v = old_ptr[order_[i]];
      uint32_t pos = KeyHash32(v.key) & mask;
      while (new_ptr[pos].status != kEmptyStatus) {
        pos = (pos + 1) & mask;
      }
      new_ptr[pos] = v;
      order_[i] = pos;
    }
    slots_.swap(new_slots);
  }

  std::vector<Vertex> slots_;
  std::vector<uint32_t> order_;
  uint32_t k_;
  uint32_t last_shift_{0};
  uint64_t top_mask_{~0ULL};
};

#endif  // MEGAHIT_COMPACT_HASH_GRAPH_H_
