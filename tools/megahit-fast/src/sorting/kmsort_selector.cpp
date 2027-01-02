//
// Created by vout on 12/8/18.
//

#include "kmsort_selector.h"

#include <definitions.h>
#include <utils/utils.h>
#include <cassert>
#include "kmlib/kmsort.h"

namespace {
template <int NWords, int NExtraWord>
struct Substr {
  uint32_t data[NWords + NExtraWord];
  static const int n_bytes =
      sizeof(data[0]) * NWords - 2;  // prefix len = 16 bits = 2 bytes
  bool operator<(const Substr &rhs) const {
    for (int i = 0; i < NWords; ++i) {
      if (data[i] < rhs.data[i]) {
        return true;
      } else if (data[i] > rhs.data[i]) {
        return false;
      }
    }
    return false;
  }
  int kth_byte(int k) const {
    return data[NWords - 1 - k / sizeof(uint32_t)] >>
               (k % sizeof(uint32_t) * 8) &
           0xFF;
  }
} __attribute((packed));

constexpr int kMaxWords =
    (kMaxK * kBitsPerEdgeChar + 3 + 1 + kBitsPerMul + kBitsPerEdgeWord - 1) /
    kBitsPerEdgeWord;

template <int NWords, int NExtraWords>
std::function<void(uint32_t *, int64_t)> SelectSortingFuncHelper(
    int words_per_substr, int extra_words) {
  assert(words_per_substr > 0 && words_per_substr <= NWords);
  assert(extra_words >= 0 && extra_words <= NExtraWords);
  if (words_per_substr < NWords) {
    return SelectSortingFuncHelper<(NWords - 1 > 1 ? NWords - 1 : 1),
                                   NExtraWords>(words_per_substr, extra_words);
  }
  if (extra_words < NExtraWords) {
    return SelectSortingFuncHelper<NWords,
                                   (NExtraWords - 1 > 0 ? NExtraWords - 1 : 0)>(
        words_per_substr, extra_words);
  }
  return [](uint32_t *substr_ptr, int64_t n) {
    auto ptr = reinterpret_cast<Substr<NWords, NExtraWords> *>(substr_ptr);
    kmlib::kmsort(ptr, ptr + n);
  };
}

}  // namespace

#include <vector>

namespace {

void FastRadixSort2x2(uint32_t *substr_ptr, int64_t n) {
  if (n <= 64) {
    auto ptr = reinterpret_cast<Substr<2, 2> *>(substr_ptr);
    kmlib::kmsort(ptr, ptr + n);
    return;
  }
  struct Pair64 {
    uint64_t k;
    uint64_t v;
  };
  thread_local std::vector<Pair64> buf_a;
  thread_local std::vector<Pair64> buf_b;
  if (static_cast<int64_t>(buf_a.size()) < n) {
    buf_a.resize(n);
    buf_b.resize(n);
  }
  uint64_t first_k = (static_cast<uint64_t>(substr_ptr[0]) << 32) | substr_ptr[1];
  uint64_t diff_mask = 0;
  for (int64_t i = 0; i < n; ++i) {
    uint64_t k = (static_cast<uint64_t>(substr_ptr[i * 4]) << 32) |
                 substr_ptr[i * 4 + 1];
    uint64_t v = (static_cast<uint64_t>(substr_ptr[i * 4 + 2]) << 32) |
                 substr_ptr[i * 4 + 3];
    buf_a[i] = {k, v};
    diff_mask |= (k ^ first_k);
  }
  if (diff_mask == 0) return;

  Pair64 *src = buf_a.data();
  Pair64 *dst = buf_b.data();

  // Fast 3-pass 10-bit/10-bit/8-bit LSD radix when differing bits span <= 28 bits
  // (covers the hot k=21 count case where bits [47..20] = 28 bits vary).
  int lo_bit = __builtin_ctzll(diff_mask);
  int hi_bit = 63 - __builtin_clzll(diff_mask);
  int span = hi_bit - lo_bit + 1;

  if (span <= 30) {
    const int shifts[3] = {lo_bit, lo_bit + 10, lo_bit + 20};
    for (int p = 0; p < 3; ++p) {
      int sh = shifts[p];
      if (sh > hi_bit) break;
      int bits = std::min(10, hi_bit - sh + 1);
      uint32_t nb = 1u << bits;
      uint32_t mask = nb - 1u;
      if (((diff_mask >> sh) & mask) == 0ULL) continue;
      uint32_t counts[1024] = {0};
      for (int64_t i = 0; i < n; ++i) {
        counts[(src[i].k >> sh) & mask]++;
      }
      uint32_t offsets[1024];
      uint32_t acc = 0;
      for (uint32_t b = 0; b < nb; ++b) {
        offsets[b] = acc;
        acc += counts[b];
      }
      for (int64_t i = 0; i < n; ++i) {
        dst[offsets[(src[i].k >> sh) & mask]++] = src[i];
      }
      std::swap(src, dst);
    }
  } else {
    for (int shift = 0; shift < 64; shift += 8) {
      if (((diff_mask >> shift) & 0xFFULL) == 0ULL) continue;
      uint32_t counts[256] = {0};
      for (int64_t i = 0; i < n; ++i) {
        counts[(src[i].k >> shift) & 0xFFULL]++;
      }
      uint32_t offsets[256];
      uint32_t acc = 0;
      for (int b = 0; b < 256; ++b) {
        offsets[b] = acc;
        acc += counts[b];
      }
      for (int64_t i = 0; i < n; ++i) {
        dst[offsets[(src[i].k >> shift) & 0xFFULL]++] = src[i];
      }
      std::swap(src, dst);
    }
  }

  for (int64_t i = 0; i < n; ++i) {
    uint64_t k = src[i].k;
    uint64_t v = src[i].v;
    substr_ptr[i * 4] = static_cast<uint32_t>(k >> 32);
    substr_ptr[i * 4 + 1] = static_cast<uint32_t>(k & 0xFFFFFFFFULL);
    substr_ptr[i * 4 + 2] = static_cast<uint32_t>(v >> 32);
    substr_ptr[i * 4 + 3] = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
  }
}

}  // namespace

std::function<void(uint32_t *, int64_t)> SelectSortingFunc(int words_per_substr,
                                                           int extra_words) {
  if (words_per_substr == 2 && extra_words == 2) {
    return FastRadixSort2x2;
  }
  return SelectSortingFuncHelper<kMaxWords, 2>(words_per_substr, extra_words);
}