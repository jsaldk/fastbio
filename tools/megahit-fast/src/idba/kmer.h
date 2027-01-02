/**
 * @file kmer.h
 * @brief IdbaKmer Class.
 * @author Yu Peng (ypeng@cs.hku.hk)
 * @version 1.0.0
 * @date 2011-08-02
 */

#ifndef __BASIC_KMER_H_

#define __BASIC_KMER_H_

#include <stdint.h>

#include <algorithm>
#include <cstring>
#include "xxhash/xxh3.h"

#include "bit_operation.h"
#include "definitions.h"

/**
 * @brief It represents a k-mer. The value of k is limited by the number of
 * uint64 words used. The maximum value can be calculated by max_size().
 */
class IdbaKmer {
 public:
  IdbaKmer() { std::memset(data_, 0, sizeof(uint64_t) * kNumUint64); }

  IdbaKmer(const IdbaKmer &kmer) {
    std::memcpy(data_, kmer.data_, sizeof(uint64_t) * kNumUint64);
  }

  explicit IdbaKmer(uint32_t size) {
    std::memset(data_, 0, sizeof(uint64_t) * kNumUint64);
    resize(size);
  }

  ~IdbaKmer() {}

  const IdbaKmer &operator=(const IdbaKmer &kmer) {
    std::memcpy(data_, kmer.data_, sizeof(uint64_t) * kNumUint64);
    return *this;
  }

  bool operator<(const IdbaKmer &kmer) const {
    if (data_[kNumUint64 - 1] != kmer.data_[kNumUint64 - 1]) {
      return data_[kNumUint64 - 1] < kmer.data_[kNumUint64 - 1];
    }
    uint32_t used_words = (size() + 31) >> 5;
    if (used_words >= kNumUint64) used_words = kNumUint64 - 1;
    for (int i = static_cast<int>(used_words) - 1; i >= 0; --i) {
      if (data_[i] != kmer.data_[i]) return data_[i] < kmer.data_[i];
    }
    return false;
  }

  bool operator>(const IdbaKmer &kmer) const {
    if (data_[kNumUint64 - 1] != kmer.data_[kNumUint64 - 1]) {
      return data_[kNumUint64 - 1] > kmer.data_[kNumUint64 - 1];
    }
    uint32_t used_words = (size() + 31) >> 5;
    if (used_words >= kNumUint64) used_words = kNumUint64 - 1;
    for (int i = static_cast<int>(used_words) - 1; i >= 0; --i) {
      if (data_[i] != kmer.data_[i]) return data_[i] > kmer.data_[i];
    }
    return false;
  }

  bool operator==(const IdbaKmer &kmer) const {
    if (data_[kNumUint64 - 1] != kmer.data_[kNumUint64 - 1]) return false;
    uint32_t used_words = (size() + 31) >> 5;
    if (used_words >= kNumUint64) used_words = kNumUint64 - 1;
    for (unsigned i = 0; i < used_words; ++i) {
      if (data_[i] != kmer.data_[i]) return false;
    }
    return true;
  }

  bool operator!=(const IdbaKmer &kmer) const { return !(*this == kmer); }

  bool EqualWithWords(const IdbaKmer &kmer, uint32_t used_words) const {
    if (used_words == 1) return data_[0] == kmer.data_[0];
    if (used_words == 2) {
      return data_[0] == kmer.data_[0] && data_[1] == kmer.data_[1];
    }
    for (uint32_t i = 0; i < used_words; ++i) {
      if (data_[i] != kmer.data_[i]) return false;
    }
    return true;
  }

  bool LessWithWords(const IdbaKmer &kmer, uint32_t used_words) const {
    if (used_words == 1) return data_[0] < kmer.data_[0];
    if (used_words == 2) {
      return data_[1] != kmer.data_[1] ? data_[1] < kmer.data_[1]
                                       : data_[0] < kmer.data_[0];
    }
    for (int i = static_cast<int>(used_words) - 1; i >= 0; --i) {
      if (data_[i] != kmer.data_[i]) return data_[i] < kmer.data_[i];
    }
    return false;
  }

  uint64_t HashWithWords(uint32_t used_words) const {
    if (used_words == 1) {
      uint64_t x = data_[0];
      x ^= x >> 30;
      x *= 0xbf58476d1ce4e5b9ULL;
      x ^= x >> 27;
      x *= 0x94d049bb133111ebULL;
      return x ^ (x >> 31);
    }
    if (used_words == 2) {
      uint64_t x = data_[0] ^ (data_[1] * 0x9e3779b97f4a7c15ULL);
      x ^= x >> 30;
      x *= 0xbf58476d1ce4e5b9ULL;
      x ^= x >> 27;
      x *= 0x94d049bb133111ebULL;
      return x ^ (x >> 31);
    }
    return XXH3_64bits(data_, sizeof(uint64_t) * used_words);
  }

  uint64_t *raw_data() { return data_; }
  const uint64_t *raw_data() const { return data_; }

  const IdbaKmer &ReverseComplement() {
    uint32_t kmer_size = size();
    uint32_t used_words = (kmer_size + 31) >> 5;

    resize(0);

    for (unsigned i = 0; i < used_words; ++i)
      bit_operation::ReverseComplement(data_[i]);

    for (unsigned i = 0; i < (used_words >> 1); ++i)
      std::swap(data_[i], data_[used_words - 1 - i]);

    if ((kmer_size & 31) != 0) {
      unsigned offset = (32 - (kmer_size & 31)) << 1;
      for (unsigned i = 0; i + 1 < used_words; ++i)
        data_[i] = (data_[i] >> offset) | data_[i + 1] << (64 - offset);
      data_[used_words - 1] >>= offset;
    }

    resize(kmer_size);

    return *this;
  }

  void ShiftAppend(uint8_t ch) {
    ch &= 3;
    uint32_t kmer_size = size();
    uint32_t used_words = (kmer_size + 31) >> 5;

    resize(0);

    for (unsigned i = 0; i + 1 < used_words; ++i)
      data_[i] = (data_[i] >> 2) | (data_[i + 1] << 62);
    data_[used_words - 1] = (data_[used_words - 1] >> 2) |
                            (uint64_t(ch) << (((kmer_size - 1) & 31) << 1));

    resize(kmer_size);
  }

  void ShiftPreappend(uint8_t ch) {
    ch &= 3;
    uint32_t kmer_size = size();
    uint32_t used_words = (kmer_size + 31) >> 5;

    resize(0);

    for (int i = used_words - 1; i > 0; --i)
      data_[i] = (data_[i] << 2) | (data_[i - 1] >> 62);
    data_[0] = (data_[0] << 2) | ch;

    if ((kmer_size & 31) != 0)
      data_[used_words - 1] &= (1ULL << ((kmer_size & 31) << 1)) - 1;

    resize(kmer_size);
  }

  bool IsPalindrome() const {
    if (size() & 1u) return false;
    IdbaKmer kmer(*this);
    return kmer.ReverseComplement() == *this;
  }

  uint64_t hash() const {
    uint32_t used_words = (size() + 31) >> 5;
    return HashWithWords(used_words > 0 ? used_words : 1);
  }

  IdbaKmer unique_format() const {
    IdbaKmer rev_comp = *this;
    rev_comp.ReverseComplement();
    return (*this < rev_comp ? *this : rev_comp);
  }

  uint8_t operator[](uint32_t index) const {
    return (data_[index >> 5] >> ((index & 31) << 1)) & 3;
  }

  uint8_t get_base(uint32_t index) const {
    return (data_[index >> 5] >> ((index & 31) << 1)) & 3;
  }

  void set_base(uint32_t index, uint8_t ch) {
    ch &= 3;
    unsigned offset = (index & 31) << 1;
    data_[index >> 5] =
        (data_[index >> 5] & ~(3ULL << offset)) | (uint64_t(ch) << offset);
  }

  void swap(IdbaKmer &kmer) {
    if (this != &kmer) {
      for (unsigned i = 0; i < kNumUint64; ++i)
        std::swap(data_[i], kmer.data_[i]);
    }
  }

  uint32_t size() const { return data_[kNumUint64 - 1] >> (64 - kBitsForSize); }
  void resize(uint32_t new_size) {
    data_[kNumUint64 - 1] =
        ((data_[kNumUint64 - 1] << kBitsForSize) >> kBitsForSize) |
        (uint64_t(new_size) << (64 - kBitsForSize));
  }

  void clear() {
    uint32_t kmer_size = size();
    memset(data_, 0, sizeof(uint64_t) * kNumUint64);
    resize(kmer_size);
  }

  static uint32_t max_size() { return kMaxSize; }

  static const uint32_t kNumUint64 = kUint64PerIdbaKmerMaxK;
  static const uint32_t kBitsForSize =
      ((kNumUint64 <= 2) ? 6 : ((kNumUint64 <= 8) ? 8 : 16));
  static const uint32_t kBitsForIdbaKmer = (kNumUint64 * 64 - kBitsForSize);
  static const uint32_t kMaxSize = kBitsForIdbaKmer / 2;

 private:
  uint64_t data_[kNumUint64];
};

namespace std {
template <>
inline void swap(IdbaKmer &kmer1, IdbaKmer &kmer2) {
  kmer1.swap(kmer2);
}
}  // namespace std

#endif
