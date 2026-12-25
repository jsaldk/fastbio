/*
 *  MEGAHIT
 *  Copyright (C) 2014 - 2015 The University of Hong Kong & L3 Bioinformatics
 * Limited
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

/* contact: Dinghua Li <dhli@cs.hku.hk> */

#ifndef MEGAHIT_SEQUENCE_PACKAGE_H
#define MEGAHIT_SEQUENCE_PACKAGE_H

#include <cassert>
#include <cstdint>
#include <ostream>
#include <vector>
#include "kmlib/kmbit.h"
#include "kmlib/kmcompactvector.h"
#include "utils/mutex.h"
#include "utils/utils.h"

/**
 * @brief hold a set of sequences
 */
template <class WordType = unsigned long>
class SequencePackage {
 public:
  /**
   * The sequence view of a sequence
   */
  class SeqView {
   public:
    SeqView(const SequencePackage *pkg, size_t seq_id)
        : package_(pkg), seq_id_(seq_id) {
      assert(seq_id < pkg->seq_count());
    }

    unsigned length() const { return package_->GetSeqLength(seq_id_); }

    std::pair<const WordType *, unsigned> raw_address(
        unsigned offset = 0) const {
      assert(offset < length());
      return package_->GetRawAddress(seq_id_, offset);
    }

    size_t base_at(unsigned index) const {
      assert(index < length());
      return package_->GetBase(seq_id_, index);
    }

    size_t id() const { return seq_id_; }

    size_t full_offset_in_pkg() const { return package_->StartPos(seq_id_); }

   private:
    const SequencePackage *package_;
    size_t seq_id_;
  };

  using TWord = WordType;
  using TVector = kmlib::CompactVector<2, TWord, kmlib::kBigEndian>;
  using TAddress = std::pair<const TWord *, unsigned>;
  const static unsigned kBasesPerWord = TVector::kBasesPerWord;

 public:
  SequencePackage() {
    Clear();
    for (int i = 0; i < 10; ++i) {
      dna_map_[static_cast<int>("ACGTNacgtn"[i])] = "0123201232"[i] - '0';
    }
  }

  void Clear() {
    sequences_.clear();
    start_pos_.clear();
    start_pos_.push_back(0);
    pos_to_id_.clear();
    max_len_ = 0;
    fixed_len_ = 0;
    num_fixed_len_ = 0;
  }

  void ReserveBases(size_t num_bases) { sequences_.reserve(num_bases); }

  void ReserveSequences(size_t num_seq) { start_pos_.reserve(num_seq + 1); }

  size_t seq_count() const { return num_fixed_len_ + start_pos_.size() - 1; }

  size_t base_count() const { return start_pos_.back(); }

  size_t size_in_byte() const {
    return sizeof(TWord) * sequences_.word_capacity() +
           sizeof(uint64_t) * start_pos_.capacity() +
           sizeof(uint64_t) * pos_to_id_.capacity();
  }

  size_t word_count() const { return sequences_.word_count(); }

  const TWord *raw_words() const { return sequences_.data(); }

  void ReverseAllSequencesInPlace(int n_threads) {
    const size_t n = seq_count();
    if (n == 0) return;
    TWord *data = const_cast<TWord *>(sequences_.data());
    auto rev_one = [&](size_t sid) {
      uint64_t sp = StartPos(sid);
      unsigned len = GetSeqLength(sid);
      if (len <= 1) return;
      // Fast word-level reversal via 16-base chunks (fits on stack for reads <= 4096 bp)
      if (len <= 4096u) {
        TWord tmp[257];
        unsigned nw = (len + 15u) >> 4;
        unsigned sh = static_cast<unsigned>(sp & 15u) * 2u;
        const TWord *src = data + (sp >> 4);
        if (sh == 0u) {
          for (unsigned i = 0; i < nw; ++i) tmp[i] = src[i];
        } else {
          unsigned rsh = 32u - sh;
          for (unsigned i = 0; i < nw; ++i) {
            tmp[i] = (src[i] << sh) | (src[i + 1] >> rsh);
          }
        }
        // Reverse bases inside tmp[0..nw-1] into rev_w[0..nw-1] (MSB-aligned)
        TWord rev_w[257];
        unsigned rem = len & 15u;
        if (rem == 0u) {
          for (unsigned i = 0; i < nw; ++i) {
            rev_w[i] = kmlib::bit::Reverse<2>(tmp[nw - 1u - i]);
          }
        } else {
          unsigned rem_bits = rem * 2u;
          unsigned pad_bits = 32u - rem_bits;
          TWord prev = kmlib::bit::Reverse<2>(tmp[nw - 1u]) << pad_bits;
          for (unsigned i = 0; i + 1u < nw; ++i) {
            TWord cur = kmlib::bit::Reverse<2>(tmp[nw - 2u - i]);
            rev_w[i] = prev | (cur >> rem_bits);
            prev = cur << pad_bits;
          }
          rev_w[nw - 1u] = prev;
        }
        // Write rev_w[0..nw-1] (len bases) back to data at bit offset sp
        TWord *dst = data + (sp >> 4);
        unsigned rem_bits = (len & 15u) * 2u;
        if (sh == 0u) {
          unsigned full_w = len >> 4;
          for (unsigned i = 0; i < full_w; ++i) dst[i] = rev_w[i];
          if (rem_bits > 0u) {
            TWord mask = ~0u << (32u - rem_bits);
            dst[full_w] = (dst[full_w] & ~mask) | (rev_w[full_w] & mask);
          }
        } else {
          unsigned rsh = 32u - sh;
          TWord first_mask = ~0u >> sh;
          unsigned total_bits = sh + len * 2u;
          if (total_bits <= 32u) {
            TWord mask = ((~0u << (32u - len * 2u)) >> sh);
            dst[0] = (dst[0] & ~mask) | ((rev_w[0] >> sh) & mask);
          } else {
            dst[0] = (dst[0] & ~first_mask) | (rev_w[0] >> sh);
            unsigned full_mid = (total_bits >> 5) - 1u;
            for (unsigned i = 0; i < full_mid; ++i) {
              dst[i + 1u] = (rev_w[i] << rsh) | (rev_w[i + 1u] >> sh);
            }
            unsigned tail_bits = total_bits & 31u;
            if (tail_bits > 0u) {
              TWord tail_val = rev_w[full_mid] << rsh;
              if (full_mid + 1u < nw) tail_val |= (rev_w[full_mid + 1u] >> sh);
              TWord tail_mask = ~0u << (32u - tail_bits);
              dst[full_mid + 1u] =
                  (dst[full_mid + 1u] & ~tail_mask) | (tail_val & tail_mask);
            }
          }
        }
        return;
      }
      unsigned half = len >> 1;
      for (unsigned i = 0; i < half; ++i) {
        uint64_t p1 = sp + i;
        uint64_t p2 = sp + (len - 1u - i);
        unsigned w1 = static_cast<unsigned>(p1 >> 4);
        unsigned s1 = static_cast<unsigned>(15u - (p1 & 15u)) * 2u;
        unsigned w2 = static_cast<unsigned>(p2 >> 4);
        unsigned s2 = static_cast<unsigned>(15u - (p2 & 15u)) * 2u;
        TWord b1 = (data[w1] >> s1) & static_cast<TWord>(3u);
        TWord b2 = (data[w2] >> s2) & static_cast<TWord>(3u);
        if (w1 == w2) {
          TWord mask = ~((static_cast<TWord>(3u) << s1) | (static_cast<TWord>(3u) << s2));
          data[w1] = (data[w1] & mask) | (b2 << s1) | (b1 << s2);
        } else {
          data[w1] = (data[w1] & ~(static_cast<TWord>(3u) << s1)) | (b2 << s1);
          data[w2] = (data[w2] & ~(static_cast<TWord>(3u) << s2)) | (b1 << s2);
        }
      }
    };

    if (n_threads <= 1 || n < 4096) {
      for (size_t i = 0; i < n; ++i) rev_one(i);
      return;
    }

    int nt = n_threads;
    std::vector<size_t> c_beg(nt), c_end(nt);
    std::vector<size_t> boundary;
    boundary.reserve(static_cast<size_t>(nt) * 32);
    for (int t = 0; t < nt; ++t) {
      size_t b = (n * static_cast<size_t>(t)) / static_cast<size_t>(nt);
      size_t e = (n * static_cast<size_t>(t + 1)) / static_cast<size_t>(nt);
      size_t sb = b;
      if (t > 0 && sb > 0 && sb < e) {
        uint64_t prev_end_w = (StartPos(sb - 1) + GetSeqLength(sb - 1) - 1) >> 4;
        while (sb < e && (StartPos(sb) >> 4) == prev_end_w) {
          boundary.push_back(sb);
          ++sb;
        }
      }
      c_beg[t] = sb;
      c_end[t] = e;
    }

#pragma omp parallel for num_threads(nt) schedule(static)
    for (int t = 0; t < nt; ++t) {
      for (size_t i = c_beg[t]; i < c_end[t]; ++i) {
        rev_one(i);
      }
    }
    for (size_t sid : boundary) {
      rev_one(sid);
    }
  }

  bool is_fixed_length() const { return start_pos_.size() == 1; }

  unsigned fixed_length() const { return fixed_len_; }

  uint64_t seq_start_pos(size_t seq_id) const { return StartPos(seq_id); }

  unsigned seq_length(size_t seq_id) const { return GetSeqLength(seq_id); }

  unsigned max_length() const { return max_len_; }

  SeqView GetSeqView(size_t seq_id) const { return SeqView(this, seq_id); }

  SeqView GetSeqViewByOffset(size_t offset) const {
    return SeqView(this, GetSeqID(offset));
  }

 private:
  unsigned GetSeqLength(size_t seq_id) const {
    if (seq_id < num_fixed_len_) {
      return fixed_len_;
    } else {
      return start_pos_[seq_id - num_fixed_len_ + 1] -
             start_pos_[seq_id - num_fixed_len_];
    }
  }

  uint8_t GetBase(size_t seq_id, unsigned offset) const {
    return sequences_[StartPos(seq_id) + offset];
  }

  uint64_t StartPos(size_t seq_id) const {
    if (seq_id < num_fixed_len_) {
      return seq_id * fixed_len_;
    } else {
      return start_pos_[seq_id - num_fixed_len_];
    }
  }

  TAddress GetRawAddress(size_t seq_id, unsigned offset = 0) const {
    size_t index = StartPos(seq_id) + offset;
    return {sequences_.data() + index / kBasesPerWord, index % kBasesPerWord};
  }

  uint64_t GetSeqID(size_t full_offset) const {
    if (full_offset < num_fixed_len_ * fixed_len_) {
      return full_offset / fixed_len_;
    } else {
      size_t look_up_entry =
          (full_offset - num_fixed_len_ * fixed_len_) / kLookupStep;
      size_t l = pos_to_id_[look_up_entry], r = pos_to_id_[look_up_entry + 1];

      while (l < r) {
        size_t mid = (l + r) / 2;
        if (start_pos_[mid - num_fixed_len_] > full_offset) {
          r = mid - 1;
        } else if (start_pos_[mid - num_fixed_len_ + 1] <= full_offset) {
          l = mid + 1;
        } else {
          return mid;
        }
      }
      return l;
    }
  }

 public:
  void AppendStringSequence(const char *s, unsigned len) {
    AppendStringSequence(s, s + len, len);
  }

  void AppendReversedStringSequence(const char *s, unsigned len) {
    AppendStringSequence(s + len - 1, s - 1, len);
  }

  void AppendCompactSequence(const TWord *s, unsigned len) {
    AppendCompactSequence(s, len, false);
  }

  void AppendReversedCompactSequence(const TWord *s, unsigned len) {
    AppendCompactSequence(s, len, true);
  }

  void FetchSequence(size_t seq_id, std::vector<TWord> *s) const {
    TVector cvec(s);
    auto ptr_and_offset = GetRawAddress(seq_id);
    auto ptr = ptr_and_offset.first;
    auto offset = ptr_and_offset.second;
    auto len = GetSeqLength(seq_id);
    if (offset != 0) {
      unsigned remaining_len = std::min(len, kBasesPerWord - offset);
      cvec.push_word(*ptr, offset, remaining_len);
      len -= remaining_len;
      ++ptr;
    }
    unsigned n_full = len / kBasesPerWord;
    for (unsigned i = 0; i < n_full; ++i) {
      cvec.push_word(ptr[i]);
    }
    if (len % kBasesPerWord > 0) {
      cvec.push_word(ptr[n_full], 0, len % kBasesPerWord);
    }
  }

  void BuildIndex() {
    pos_to_id_.clear();
    pos_to_id_.reserve(start_pos_.back() / kLookupStep + 4);
    size_t abs_offset = num_fixed_len_ * fixed_len_;
    size_t cur_id = num_fixed_len_;

    while (abs_offset <= start_pos_.back()) {
      while (cur_id < seq_count() &&
             start_pos_[cur_id - num_fixed_len_ + 1] <= abs_offset) {
        ++cur_id;
      }

      pos_to_id_.push_back(cur_id);
      abs_offset += kLookupStep;
    }

    pos_to_id_.push_back(seq_count());
    pos_to_id_.push_back(seq_count());
  }

  void WriteSequences(std::ostream &os, int64_t from = 0,
                      int64_t to = -1) const {
    if (to == -1) {
      to = seq_count() - 1;
    }

    uint32_t len;
    std::vector<uint32_t> s;

    for (int64_t i = from; i <= to; ++i) {
      len = GetSeqView(i).length();
      FetchSequence(i, &s);
      os.write(reinterpret_cast<const char *>(&len), sizeof(uint32_t));
      os.write(reinterpret_cast<const char *>(s.data()),
               sizeof(uint32_t) * s.size());
    }
  }

 private:
  bool IsFixedLength() const { return start_pos_.size() == 1; }

  void UpdateLength(unsigned len) {
    if (num_fixed_len_ == 0) {
      num_fixed_len_ = 1;
      fixed_len_ = len;
      start_pos_.back() += len;
    } else if (IsFixedLength() && len == fixed_len_) {
      num_fixed_len_++;
      start_pos_.back() += len;
    } else {
      start_pos_.push_back(start_pos_.back() + len);
    }
    if (len > max_len_) {
      max_len_ = len;
    }
  }

  void AppendStringSequence(const char *from, const char *to, unsigned len) {
    if (len == 0) {
      // Fake a sequence whose length is 1, as we need all sequences' length > 0
      // to make `GetSeqID` working
      auto fake_sequence = "A";
      return AppendStringSequence(fake_sequence, fake_sequence + 1, 1);
    }
    UpdateLength(len);
    if (from < to) {
      const char *ptr = from;
      while (ptr + kBasesPerWord <= to) {
        TWord w = 0;
        for (unsigned j = 0; j < kBasesPerWord; ++j) {
          w = (w << 2) | static_cast<TWord>(dna_map_[static_cast<unsigned char>(ptr[j])]);
        }
        sequences_.push_word(w);
        ptr += kBasesPerWord;
      }
      for (; ptr != to; ++ptr) {
        sequences_.push_back(dna_map_[static_cast<unsigned char>(*ptr)]);
      }
    } else {
      const char *ptr = from;
      while (ptr - kBasesPerWord >= to) {
        TWord w = 0;
        for (unsigned j = 0; j < kBasesPerWord; ++j) {
          w = (w << 2) | static_cast<TWord>(dna_map_[static_cast<unsigned char>(ptr[-static_cast<int>(j)])]);
        }
        sequences_.push_word(w);
        ptr -= kBasesPerWord;
      }
      for (; ptr != to; --ptr) {
        sequences_.push_back(dna_map_[static_cast<unsigned char>(*ptr)]);
      }
    }
  }

  void AppendCompactSequence(const TWord *ptr, unsigned len, bool rev) {
    if (len == 0) {
      // Fake a sequence whose length is 1, as we need all sequences' length > 0
      // to make `GetSeqID` working
      TWord fake_sequence = 0;
      return AppendCompactSequence(&fake_sequence, 1, false);
    }
    UpdateLength(len);

    if (rev) {
      auto rptr = ptr + DivCeiling(len, kBasesPerWord) - 1;
      unsigned bases_in_last_word = len % kBasesPerWord;
      if (bases_in_last_word > 0) {
        auto val = kmlib::bit::Reverse<2>(*rptr);
        sequences_.push_word(val, kBasesPerWord - bases_in_last_word,
                             bases_in_last_word);
        --rptr;
      }
      for (auto p = rptr; p >= ptr; --p) {
        sequences_.push_word(kmlib::bit::Reverse<2>(*p));
      }
    } else {
      sequences_.push_words_bulk(ptr, len);
    }
  }

 private:
  TVector sequences_;
  unsigned fixed_len_{0};
  size_t num_fixed_len_{0};
  std::vector<uint64_t>
      start_pos_;  // the index of the starting position of a sequence
  char dna_map_[256]{};
  unsigned max_len_{0};

  // for looking up the seq_id of a full offset
  std::vector<uint64_t> pos_to_id_;
  const static unsigned kLookupStep = 1024;
};

using SeqPackage = SequencePackage<uint32_t>;

#endif
