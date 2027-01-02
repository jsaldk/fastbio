#include "kmer_counter.h"

#include <omp.h>

#include <algorithm>
#include <atomic>

#include "sequence/copy_substr.h"
#include "sequence/io/sequence_lib.h"
#include "sequence/kmer.h"
#include "utils/cuda_loader.h"
#include "utils/utils.h"

/**
 * @brief encode read_id and its offset in one int64_t
 */
inline int64_t EncodeOffset(int64_t read_id, int offset, int strand,
                            const SeqPackage &p) {
  return ((p.GetSeqView(read_id).full_offset_in_pkg() + offset) << 1) | strand;
}

inline bool IsDifferentEdges(uint32_t *item1, uint32_t *item2, int num_words,
                             int64_t spacing) {
  for (int i = num_words - 1; i >= 0; --i) {
    if (*(item1 + i * spacing) != *(item2 + i * spacing)) {
      return true;
    }
  }

  return false;
}

/**
 * @brief pack an edge and its multiplicity to word-aligned spaces
 */
void KmerCounter::PackEdge(uint32_t *dest, uint32_t *item, int64_t counting) {
  for (int i = 0; i < words_per_edge_ && i < words_per_substr_; ++i) {
    dest[i] = *(item + i);
  }

  int chars_in_last_word = (opt_.k + 1) % kCharsPerEdgeWord;
  int which_word = (opt_.k + 1) / kCharsPerEdgeWord;

  if (chars_in_last_word > 0) {
    dest[which_word] >>= (kCharsPerEdgeWord - chars_in_last_word) * 2;
    dest[which_word] <<= (kCharsPerEdgeWord - chars_in_last_word) * 2;
  } else {
    dest[which_word] = 0;
  }

  while (++which_word < words_per_edge_) {
    dest[which_word] = 0;
  }

  dest[words_per_edge_ - 1] |= std::min(int64_t(kMaxMul), counting);
}

// function pass to BaseSequenceSortingEngine

int64_t KmerCounter::Lv0EncodeDiffBase(int64_t read_id) {
  return EncodeOffset(read_id, 0, 0, active_pkg());
}

KmerCounter::MemoryStat KmerCounter::Initialize() {
  bool is_reverse = true;

  int64_t num_bases, num_reads;
  if (ext_seq_pkg_ == nullptr) {
    if (seq_pkg_.seq_count() == 0) {
      SequenceLibCollection seq_collection(opt_.read_lib_file);
      auto collection_size = seq_collection.GetSize();
      num_bases = collection_size.first;
      num_reads = collection_size.second;

      seq_pkg_.ReserveSequences(num_reads);
      seq_pkg_.ReserveBases(num_bases);

      seq_collection.Read(&seq_pkg_, is_reverse);
      seq_pkg_.BuildIndex();
    }
  }
  const SeqPackage &pkg = active_pkg();
  num_reads = pkg.seq_count();
  xinfo("{} reads, {} max read length\n", num_reads, pkg.max_length());

  words_per_substr_ =
      DivCeiling((opt_.k + 1) * kBitsPerEdgeChar, kBitsPerEdgeWord);
  words_per_edge_ = DivCeiling((opt_.k + 1) * kBitsPerEdgeChar + kBitsPerMul,
                               kBitsPerEdgeWord);
  xinfo("{} words per substring, {} words per edge\n", words_per_substr_,
        words_per_edge_);

  // --- malloc read first_in / last_out ---
  first_0_out_ =
      std::vector<AtomicWrapper<uint32_t>>(pkg.seq_count(), 0xFFFFFFFFU);
  last_0_in_ =
      std::vector<AtomicWrapper<uint32_t>>(pkg.seq_count(), 0xFFFFFFFFU);

  // --- initialize stat ---
  edge_counter_.SetNumThreads(opt_.n_threads);

  // --- initialize writer ---
  edge_writer_.SetFilePrefix(opt_.output_prefix);
  edge_writer_.SetNumThreads(opt_.n_threads);
  edge_writer_.SetKmerSize(opt_.k);
  edge_writer_.SetNumBuckets(kNumBuckets);
  edge_writer_.InitFiles();

  int64_t memory_for_data = pkg.size_in_byte() +
                            pkg.seq_count() * sizeof(first_0_out_[0]) *
                                2  // first_in0 & last_out0
                            + edge_counter_.size_in_byte();  // edge_counting

  return {
      num_reads,
      memory_for_data,
      words_per_substr_ + 2,
      2,
  };
}

inline uint64_t ExtractMsb64(const uint32_t *words, unsigned base_offset,
                             unsigned len) {
  const uint32_t *p = words + (base_offset >> 4);
  unsigned shift = (base_offset & 15) << 1;
  uint64_t hi = static_cast<uint64_t>(p[0]) << 32;
  if (shift + len * 2 > 32) {
    hi |= static_cast<uint64_t>(p[1]);
  }
  uint64_t w = hi << shift;
  if (shift > 0 && shift + len * 2 > 64) {
    w |= static_cast<uint64_t>(p[2]) >> (32 - shift);
  }
  uint64_t mask = (len == 32) ? ~0ULL : (~0ULL << ((32 - len) * 2));
  return w & mask;
}

inline uint64_t RevCompMsb64(uint64_t edge, unsigned len) {
  uint64_t rc = kmlib::bit::ReverseComplement<2, uint64_t>(edge);
  return (len == 32) ? rc : (rc << ((32 - len) * 2));
}

void KmerCounter::Lv0CalcBucketSize(int64_t seq_from, int64_t seq_to,
                                    std::array<int64_t, kNumBuckets> *out) {
  std::array<int64_t, kNumBuckets> &bucket_sizes = *out;
  std::fill(bucket_sizes.begin(), bucket_sizes.end(), 0);

  const unsigned L = opt_.k + 1;
  if (L <= 32) {
    const unsigned tail_shift = (32 - L) * 2;
    const uint64_t mask = (L == 32) ? ~0ULL : (~0ULL << tail_shift);
    for (int64_t read_id = seq_from; read_id < seq_to; ++read_id) {
      auto seq_view = active_pkg().GetSeqView(read_id);
      unsigned read_length = seq_view.length();
      if (read_length < L) continue;

      auto ptr_and_off = seq_view.raw_address();
      const uint32_t *words = ptr_and_off.first;
      unsigned base_off = ptr_and_off.second;

      uint64_t edge = ExtractMsb64(words, base_off, L);
      uint64_t rev_edge = RevCompMsb64(edge, L);

      unsigned last_char_offset = opt_.k;
      while (true) {
        uint64_t canon = rev_edge < edge ? rev_edge : edge;
        bucket_sizes[canon >> 48]++;
        if (++last_char_offset >= read_length) break;
        unsigned idx = base_off + last_char_offset;
        unsigned c = (words[idx >> 4] >> ((15 - (idx & 15)) * 2)) & 3u;
        edge = (edge << 2) | (static_cast<uint64_t>(c) << tail_shift);
        rev_edge =
            ((rev_edge >> 2) | (static_cast<uint64_t>(3u - c) << 62)) & mask;
      }
    }
    return;
  }

  GenericKmer edge, rev_edge;  // (k+1)-mer and its rc

  for (int64_t read_id = seq_from; read_id < seq_to; ++read_id) {
    auto seq_view = active_pkg().GetSeqView(read_id);
    auto read_length = seq_view.length();

    if (read_length < opt_.k + 1) {
      continue;
    }

    auto start_ptr_and_offset = seq_view.raw_address();
    edge.InitFromPtr(start_ptr_and_offset.first, start_ptr_and_offset.second,
                     opt_.k + 1);
    rev_edge = edge;
    rev_edge.ReverseComplement(opt_.k + 1);

    unsigned last_char_offset = opt_.k;

    while (true) {
      if (rev_edge.cmp(edge, opt_.k + 1) < 0) {
        bucket_sizes[rev_edge.data()[0] >>
                     (kCharsPerEdgeWord - kBucketPrefixLength) *
                         kBitsPerEdgeChar]++;
      } else {
        bucket_sizes[edge.data()[0] >>
                     (kCharsPerEdgeWord - kBucketPrefixLength) *
                         kBitsPerEdgeChar]++;
      }

      if (++last_char_offset >= read_length) {
        break;
      } else {
        int c = seq_view.base_at(last_char_offset);
        edge.ShiftAppend(c, opt_.k + 1);
        rev_edge.ShiftPreappend(3 - c, opt_.k + 1);
      }
    }
  }
}

void KmerCounter::Lv1FillOffsets(OffsetFiller &filler, int64_t seq_from,
                                 int64_t seq_to) {
  const unsigned L = opt_.k + 1;
  if (L <= 32) {
    const unsigned tail_shift = (32 - L) * 2;
    const uint64_t mask = (L == 32) ? ~0ULL : (~0ULL << tail_shift);
    for (int64_t read_id = seq_from; read_id < seq_to; ++read_id) {
      auto seq_view = active_pkg().GetSeqView(read_id);
      unsigned read_length = seq_view.length();
      if (read_length < L) continue;

      auto ptr_and_off = seq_view.raw_address();
      const uint32_t *words = ptr_and_off.first;
      unsigned base_off = ptr_and_off.second;
      int64_t full_base = static_cast<int64_t>(seq_view.full_offset_in_pkg());

      uint64_t edge = ExtractMsb64(words, base_off, L);
      uint64_t rev_edge = RevCompMsb64(edge, L);

      unsigned last_char_offset = opt_.k;
      while (true) {
        if (rev_edge < edge) {
          unsigned key = static_cast<unsigned>(rev_edge >> 48);
          if (filler.IsHandling(key)) {
            filler.WriteNextOffset(
                key, ((full_base + (last_char_offset - opt_.k)) << 1) | 1);
          }
        } else {
          unsigned key = static_cast<unsigned>(edge >> 48);
          if (filler.IsHandling(key)) {
            filler.WriteNextOffset(
                key, ((full_base + (last_char_offset - opt_.k)) << 1));
          }
        }
        if (++last_char_offset >= read_length) break;
        unsigned idx = base_off + last_char_offset;
        unsigned c = (words[idx >> 4] >> ((15 - (idx & 15)) * 2)) & 3u;
        edge = (edge << 2) | (static_cast<uint64_t>(c) << tail_shift);
        rev_edge =
            ((rev_edge >> 2) | (static_cast<uint64_t>(3u - c) << 62)) & mask;
      }
    }
    return;
  }

  GenericKmer edge, rev_edge;  // (k+1)-mer and its rc
  unsigned key;
  for (int64_t read_id = seq_from; read_id < seq_to; ++read_id) {
    auto seq_view = active_pkg().GetSeqView(read_id);
    auto read_length = seq_view.length();

    if (read_length < opt_.k + 1) {
      continue;
    }

    auto ptr_and_offset = seq_view.raw_address();
    edge.InitFromPtr(ptr_and_offset.first, ptr_and_offset.second, opt_.k + 1);
    rev_edge = edge;
    rev_edge.ReverseComplement(opt_.k + 1);

    // shift the key char by char
    unsigned last_char_offset = opt_.k;

    while (true) {
      if (rev_edge.cmp(edge, opt_.k + 1) < 0) {
        key = rev_edge.data()[0] >>
              (kCharsPerEdgeWord - kBucketPrefixLength) * kBitsPerEdgeChar;
        if (filler.IsHandling(key)) {
          filler.WriteNextOffset(
              key,
              EncodeOffset(read_id, last_char_offset - opt_.k, 1, active_pkg()));
        }
      } else {
        key = edge.data()[0] >>
              (kCharsPerEdgeWord - kBucketPrefixLength) * kBitsPerEdgeChar;
        if (filler.IsHandling(key)) {
          filler.WriteNextOffset(
              key,
              EncodeOffset(read_id, last_char_offset - opt_.k, 0, active_pkg()));
        }
      }

      if (++last_char_offset >= read_length) {
        break;
      } else {
        int c = seq_view.base_at(last_char_offset);
        edge.ShiftAppend(c, opt_.k + 1);
        rev_edge.ShiftPreappend(3 - c, opt_.k + 1);
      }
    }
  }
}

void KmerCounter::Lv2ExtractSubString(OffsetFetcher &fetcher,
                                      SubstrPtr substr_ptr) {
  const unsigned L = opt_.k + 1;
  const SeqPackage &pkg = active_pkg();
  if (words_per_substr_ == 2 && L <= 32) {
    if (pkg.is_fixed_length()) {
      const uint32_t *all_words = pkg.raw_words();
      const uint64_t fixed_len = pkg.fixed_length();
      // Fast 128-bit reciprocal multiply avoids 64-bit hardware division per k-mer.
      const __uint128_t recip =
          (static_cast<__uint128_t>(1) << 64) / fixed_len + 1;
      while (fetcher.HasNext()) {
        int64_t full_offset = fetcher.Next();
        uint64_t base_pos = static_cast<uint64_t>(full_offset >> 1u);
        unsigned strand = static_cast<unsigned>(full_offset & 1);
        uint64_t read_id = static_cast<uint64_t>(
            (static_cast<__uint128_t>(base_pos) * recip) >> 64);
        if (read_id * fixed_len > base_pos) --read_id;
        unsigned offset = static_cast<unsigned>(base_pos - read_id * fixed_len);

        unsigned char prev =
            offset > 0
                ? static_cast<unsigned char>(
                      (all_words[(base_pos - 1) >> 4] >>
                       ((15u - ((base_pos - 1) & 15u)) * 2u)) &
                      3u)
                : static_cast<unsigned char>(kSentinelValue);
        unsigned char next =
            offset + L < fixed_len
                ? static_cast<unsigned char>(
                      (all_words[(base_pos + L) >> 4] >>
                       ((15u - ((base_pos + L) & 15u)) * 2u)) &
                      3u)
                : static_cast<unsigned char>(kSentinelValue);

        uint64_t w = ExtractMsb64(all_words + (base_pos >> 4),
                                  static_cast<unsigned>(base_pos & 15u), L);
        uint64_t read_info;
        if (strand == 0) {
          read_info = (static_cast<uint64_t>(full_offset) << 6) | (prev << 3) |
                      next;
        } else {
          w = RevCompMsb64(w, L);
          read_info =
              (static_cast<uint64_t>(full_offset) << 6) |
              ((next == kSentinelValue ? kSentinelValue : (3 - next)) << 3) |
              (prev == kSentinelValue ? kSentinelValue : (3 - prev));
        }
        substr_ptr[0] = static_cast<uint32_t>(w >> 32);
        substr_ptr[1] = static_cast<uint32_t>(w & 0xFFFFFFFFU);
        DecomposeUint64(substr_ptr + 2, read_info);
        substr_ptr += 4;
      }
      return;
    }

    while (fetcher.HasNext()) {
      int64_t full_offset = fetcher.Next();
      auto seq_view = active_pkg().GetSeqViewByOffset(full_offset >> 1u);
      unsigned strand = full_offset & 1;
      unsigned offset = (full_offset >> 1) - seq_view.full_offset_in_pkg();
      unsigned read_length = seq_view.length();
      auto ptr_and_offset = seq_view.raw_address();
      unsigned start_offset = ptr_and_offset.second;
      const uint32_t *read_p = ptr_and_offset.first;

      unsigned char prev =
          offset > 0 ? static_cast<unsigned char>(seq_view.base_at(offset - 1))
                     : static_cast<unsigned char>(kSentinelValue);
      unsigned char next =
          offset + L < read_length
              ? static_cast<unsigned char>(seq_view.base_at(offset + L))
              : static_cast<unsigned char>(kSentinelValue);

      uint64_t w = ExtractMsb64(read_p, offset + start_offset, L);
      uint64_t read_info;
      if (strand == 0) {
        read_info = (full_offset << 6) | (prev << 3) | next;
      } else {
        w = RevCompMsb64(w, L);
        read_info =
            (full_offset << 6) |
            ((next == kSentinelValue ? kSentinelValue : (3 - next)) << 3) |
            (prev == kSentinelValue ? kSentinelValue : (3 - prev));
      }
      substr_ptr[0] = static_cast<uint32_t>(w >> 32);
      substr_ptr[1] = static_cast<uint32_t>(w & 0xFFFFFFFFU);
      DecomposeUint64(substr_ptr + 2, read_info);
      substr_ptr += 4;
    }
    return;
  }

  while (fetcher.HasNext()) {
    int64_t full_offset = fetcher.Next();
    auto seq_view = active_pkg().GetSeqViewByOffset(full_offset >> 1u);
    unsigned strand = full_offset & 1;
    unsigned offset = (full_offset >> 1) - seq_view.full_offset_in_pkg();
    unsigned num_chars_to_copy = opt_.k + 1;

    unsigned read_length = seq_view.length();
    auto ptr_and_offset = seq_view.raw_address();
    unsigned start_offset = ptr_and_offset.second;
    unsigned words_this_seq = DivCeiling(start_offset + read_length, 16);
    const uint32_t *read_p = ptr_and_offset.first;

    unsigned char prev, next;

    if (offset > 0) {
      prev = seq_view.base_at(offset - 1);
    } else {
      prev = kSentinelValue;
    }

    if (offset + opt_.k + 1 < read_length) {
      next = seq_view.base_at(offset + opt_.k + 1);
    } else {
      next = kSentinelValue;
    }
    uint64_t read_info;
    if (strand == 0) {
      CopySubstring(substr_ptr, read_p, offset + start_offset,
                    num_chars_to_copy, 1, words_this_seq, words_per_substr_);
      read_info = (full_offset << 6) | (prev << 3) | next;
    } else {
      CopySubstringRC(substr_ptr, read_p, offset + start_offset,
                      num_chars_to_copy, 1, words_this_seq, words_per_substr_);
      read_info =
          (full_offset << 6) |
          ((next == kSentinelValue ? kSentinelValue : (3 - next)) << 3) |
          (prev == kSentinelValue ? kSentinelValue : (3 - prev));
    }
    DecomposeUint64(substr_ptr + words_per_substr_, read_info);
    substr_ptr += words_per_substr_ + 2;
  }
}

void KmerCounter::Lv2Postprocess(int64_t start_index, int64_t end_index,
                                 int thread_id, uint32_t *substr_ptr) {
  uint32_t packed_edge[32];
  int64_t count_prev[5], count_next[5];

  int64_t from_;
  int64_t to_;

  EdgeWriter::Snapshot snapshot;

  for (int64_t i = start_index; i < end_index; i = to_) {
    from_ = i;
    to_ = i + 1;
    uint32_t *first_item = substr_ptr + i * (words_per_substr_ + 2);

    while (to_ < end_index) {
      if (IsDifferentEdges(first_item,
                           substr_ptr + to_ * (words_per_substr_ + 2),
                           words_per_substr_, 1)) {
        break;
      }

      ++to_;
    }

    int64_t count = to_ - from_;

    // update read's first and last

    memset(count_prev, 0, sizeof(count_prev[0]) * 4);
    memset(count_next, 0, sizeof(count_next[0]) * 4);
    bool has_in = false;
    bool has_out = false;

    for (int64_t j = from_; j < to_; ++j) {
      auto read_info_ptr =
          substr_ptr + j * (words_per_substr_ + 2) + words_per_substr_;
      uint64_t read_info = ComposeUint64(read_info_ptr);
      int prev_and_next = read_info & ((1 << 6) - 1);
      count_prev[prev_and_next >> 3]++;
      count_next[prev_and_next & 7]++;
    }

    for (int j = 0; j < 4; ++j) {
      if (count_prev[j] >= opt_.solid_threshold) {
        has_in = true;
      }

      if (count_next[j] >= opt_.solid_threshold) {
        has_out = true;
      }
    }

    if (!has_in && count >= opt_.solid_threshold) {
      for (int64_t j = from_; j < to_; ++j) {
        auto *read_info_ptr =
            substr_ptr + j * (words_per_substr_ + 2) + words_per_substr_;
        int64_t read_info = ComposeUint64(read_info_ptr) >> 6;
        auto seq_view = active_pkg().GetSeqViewByOffset(read_info >> 1);
        int strand = read_info & 1;
        uint32_t offset = (read_info >> 1) - seq_view.full_offset_in_pkg();

        if (strand == 0) {
          // update last
          uint32_t old_value = last_0_in_[seq_view.id()].v.load(
              std::memory_order::memory_order_acquire);
          while ((old_value == kSentinelOffset || old_value < offset) &&
                 !last_0_in_[seq_view.id()].v.compare_exchange_weak(
                     old_value, offset, std::memory_order::memory_order_release,
                     std::memory_order::memory_order_relaxed)) {
          }
        } else {
          // update first
          offset++;
          uint32_t old_value = first_0_out_[seq_view.id()].v.load(
              std::memory_order::memory_order_acquire);
          while (old_value > offset &&
                 !first_0_out_[seq_view.id()].v.compare_exchange_weak(
                     old_value, offset, std::memory_order::memory_order_release,
                     std::memory_order::memory_order_relaxed)) {
          }
        }
      }
    }

    if (!has_out && count >= opt_.solid_threshold) {
      for (int64_t j = from_; j < to_; ++j) {
        auto *read_info_ptr =
            substr_ptr + j * (words_per_substr_ + 2) + words_per_substr_;
        int64_t read_info = ComposeUint64(read_info_ptr) >> 6;
        auto seq_view = active_pkg().GetSeqViewByOffset(read_info >> 1);
        int strand = read_info & 1;
        uint32_t offset = (read_info >> 1) - seq_view.full_offset_in_pkg();

        if (strand == 0) {
          // update first
          offset++;
          uint32_t old_value = first_0_out_[seq_view.id()].v.load(
              std::memory_order::memory_order_acquire);
          while (old_value > offset &&
                 !first_0_out_[seq_view.id()].v.compare_exchange_weak(
                     old_value, offset, std::memory_order::memory_order_release,
                     std::memory_order::memory_order_relaxed)) {
          }
        } else {
          // update last
          uint32_t old_value = last_0_in_[seq_view.id()].v.load(
              std::memory_order::memory_order_acquire);
          while ((old_value == kSentinelOffset || old_value < offset) &&
                 !last_0_in_[seq_view.id()].v.compare_exchange_weak(
                     old_value, offset, std::memory_order::memory_order_release,
                     std::memory_order::memory_order_relaxed)) {
          }
        }
      }
    }
    edge_counter_.Add(count, thread_id);

    if (count >= opt_.solid_threshold) {
      PackEdge(packed_edge, first_item, count);
      edge_writer_.Write(packed_edge,
                         packed_edge[0] >> (32 - 2 * kBucketPrefixLength),
                         thread_id, &snapshot);
    }
  }

  edge_writer_.SaveSnapshot(snapshot);
}

void KmerCounter::Lv0Postprocess() {
  // --- output reads for mercy ---
  int64_t num_candidate_reads = 0;
  int64_t num_has_tips = 0;
  std::ofstream candidate_file(opt_.output_prefix + ".cand",
                               std::ofstream::binary | std::ofstream::out);

  for (size_t i = 0; i < active_pkg().seq_count(); ++i) {
    auto first =
        first_0_out_[i].v.load(std::memory_order::memory_order_relaxed);
    auto last = last_0_in_[i].v.load(std::memory_order::memory_order_relaxed);

    if (first != kSentinelOffset && last != kSentinelOffset) {
      ++num_has_tips;

      if (last > first) {
        ++num_candidate_reads;
        active_pkg().WriteSequences(candidate_file, i, i);
      }
    }
  }

  xinfo("Total number of candidate reads: {} ({})\n", num_candidate_reads,
        num_has_tips);
  xinfo("Total number of solid edges: {}\n",
        edge_counter_.GetNumSolidEdges(opt_.solid_threshold));
  std::ofstream counting_file(opt_.output_prefix + ".counting");
  edge_counter_.DumpStat(counting_file);

  // --- cleaning ---
  edge_writer_.Finalize();
}

namespace {

inline uint64_t FastCountHash64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t NextPow2U64(uint64_t v) {
  uint64_t p = 1;
  while (p < v) p <<= 1;
  return p;
}

struct CpuCountSlot {
  uint64_t key;    // ~canon (0 == empty)
  uint32_t count;  // low 16b count; bit30 = !has_in; bit31 = !has_out
  uint32_t pn;     // 4b each: prev[0..3] in [0..15], next[0..3] in [16..31]
};

struct SolidEdgePair {
  uint64_t key;
  uint16_t count;
};

}  // namespace

bool KmerCounter::TryRunFastCount() {
  const unsigned L = opt_.k + 1;
  if (L > 32 || opt_.solid_threshold < 2 || opt_.solid_threshold > 15 ||
      opt_.mem_flag == 0) {
    return false;
  }

  SimpleTimer total_timer;
  total_timer.reset();
  total_timer.start();

  megahit_cuda::DeviceMode dev_mode =
      megahit_cuda::ParseDeviceMode(opt_.device);
  const megahit_cuda::CudaApi *cuda =
      megahit_cuda::AcquireCuda(dev_mode, "count");

  SimpleTimer prep_timer;
  prep_timer.reset();
  prep_timer.start();
  if (ext_seq_pkg_ == nullptr && seq_pkg_.seq_count() == 0) {
    SequenceLibCollection seq_collection(opt_.read_lib_file);
    auto collection_size = seq_collection.GetSize();
    seq_pkg_.ReserveSequences(collection_size.second);
    seq_pkg_.ReserveBases(collection_size.first);
    seq_collection.Read(&seq_pkg_, true);
    seq_pkg_.BuildIndex();
  }
  const SeqPackage &pkg = active_pkg();
  const uint64_t num_reads = pkg.seq_count();
  const uint64_t num_bases = pkg.base_count();
  prep_timer.stop();
  xinfo("Preparing data... Done. Time elapsed: {.4}\n", prep_timer.elapsed());
  xinfo("{} reads, {} max read length\n", num_reads, pkg.max_length());

  words_per_substr_ =
      DivCeiling((opt_.k + 1) * kBitsPerEdgeChar, kBitsPerEdgeWord);
  words_per_edge_ = DivCeiling((opt_.k + 1) * kBitsPerEdgeChar + kBitsPerMul,
                               kBitsPerEdgeWord);

  uint64_t bloom_words = NextPow2U64(
      std::max<uint64_t>(262144ULL, std::min<uint64_t>(16777216ULL, num_bases / 32ULL)));
  uint64_t table_cap = NextPow2U64(
      std::max<uint64_t>(1048576ULL, std::min<uint64_t>(16777216ULL, num_bases / 32ULL)));

  const uint64_t mem_budget =
      static_cast<uint64_t>(std::max<double>(opt_.host_mem * 0.80, 128.0 * 1024 * 1024));
  auto est_cpu_bytes = [&](uint64_t bw, uint64_t tc) -> uint64_t {
    return pkg.size_in_byte() + bw * 8ULL + tc * sizeof(CpuCountSlot) +
           num_reads * 8ULL + (32ULL << 20);
  };
  if (cuda == nullptr) {
    while (est_cpu_bytes(bloom_words, table_cap) > mem_budget &&
           table_cap > 262144ULL) {
      table_cap >>= 1;
      if (bloom_words > 65536ULL) bloom_words >>= 1;
    }
    if (est_cpu_bytes(bloom_words, table_cap) > mem_budget) {
      return false;
    }
  }

  omp_set_num_threads(opt_.n_threads);

  std::vector<uint64_t> solid_keys;
  std::vector<uint16_t> solid_counts;
  uint64_t num_solid = 0;
  uint64_t total_kmers = 0;
  std::vector<uint32_t> first_0_out(num_reads, kSentinelOffset);
  std::vector<uint32_t> last_0_in_p1(num_reads, 0u);
  bool done = false;

  // --- Attempt GPU Exact Count first when CUDA is active ---
  if (cuda != nullptr && cuda->count_kmers != nullptr && num_reads > 0) {
    const uint32_t fixed_len = pkg.is_fixed_length() ? pkg.fixed_length() : 0u;
    std::vector<uint64_t> starts;
    std::vector<uint32_t> lens;
    const uint64_t *starts_ptr = nullptr;
    const uint32_t *lens_ptr = nullptr;
    if (fixed_len == 0u) {
      starts.resize(num_reads);
      lens.resize(num_reads);
#pragma omp parallel for schedule(static)
      for (uint64_t i = 0; i < num_reads; ++i) {
        starts[i] = pkg.seq_start_pos(i);
        lens[i] = pkg.seq_length(i);
      }
      starts_ptr = starts.data();
      lens_ptr = lens.data();
    }

    uint64_t gpu_tcap = table_cap;
    for (int attempt = 0; attempt < 2 && !done; ++attempt) {
      uint64_t max_solid = std::min<uint64_t>(gpu_tcap, 33554432ULL);
      solid_keys.resize(max_solid);
      solid_counts.resize(max_solid);
      char err_buf[512] = {0};
      MegahitGpuStats st = {0, 0, 0, 0, 0};
      int rc = cuda->count_kmers(
          pkg.raw_words(), pkg.word_count(), fixed_len, starts_ptr, lens_ptr,
          num_reads, opt_.k, static_cast<uint32_t>(opt_.solid_threshold),
          bloom_words, gpu_tcap, max_solid, solid_keys.data(),
          solid_counts.data(), &num_solid, &total_kmers, first_0_out.data(),
          last_0_in_p1.data(), &st, err_buf, sizeof(err_buf));
      if (rc == 0) {
        solid_keys.resize(num_solid);
        solid_counts.resize(num_solid);
        megahit_cuda::LogGpuStats("count:kmers", st);
        done = true;
      } else if (rc == 2 && gpu_tcap < 67108864ULL) {
        gpu_tcap <<= 1;
        xinfo("GPU count hash table resized to {} slots\n", gpu_tcap);
      } else if (rc < 0 && dev_mode == megahit_cuda::DeviceMode::kGpu) {
        xfatal("GPU k-mer count failed in --device gpu mode: {s}\n",
               err_buf[0] ? err_buf : "count_kmers error");
      } else {
        xwarn("CUDA fallback to CPU in count: {s}\n",
              err_buf[0] ? err_buf : "overflow/budget");
        break;
      }
    }
  }

  // --- Standalone CPU Exact 2-Pass Interleaved-Bloom + Prefetched Hash Count ---
  if (!done && num_reads > 0) {
    const uint32_t tail_shift = (32u - L) * 2u;
    const uint64_t mask = (L == 32u) ? ~0ULL : (~0ULL << tail_shift);
    const uint64_t cpu_bwords = std::min<uint64_t>(bloom_words, 8388608ULL);
    const uint32_t bloom_mask = static_cast<uint32_t>(cpu_bwords - 1ULL);
    const uint32_t solid_thr = static_cast<uint32_t>(opt_.solid_threshold);

    struct BloomPair {
      uint32_t b1;
      uint32_t b2;
    };

    SimpleTimer b_timer;
    b_timer.reset();
    b_timer.start();
    std::vector<BloomPair> bloom(cpu_bwords, BloomPair{0u, 0u});
    BloomPair *bp = bloom.data();

    uint64_t tot_k = 0;
#pragma omp parallel for reduction(+ : tot_k) schedule(dynamic, 4096)
    for (uint64_t read_id = 0; read_id < num_reads; ++read_id) {
      auto sv = pkg.GetSeqView(read_id);
      unsigned rlen = sv.length();
      if (rlen < L) continue;
      const unsigned nkm = rlen - L + 1u;
      tot_k += nkm;
      auto ptr_off = sv.raw_address();
      const uint32_t *words = ptr_off.first;
      unsigned base_off = ptr_off.second;

      uint64_t edge = ExtractMsb64(words, base_off, L);
      uint64_t rev_edge = RevCompMsb64(edge, L);
      if (nkm <= 512u) {
        uint32_t ws[512], ms[512];
        for (unsigned j = 0; j < nkm; ++j) {
          uint64_t canon = rev_edge < edge ? rev_edge : edge;
          uint64_t bh = (canon >> tail_shift) * 0x9E3779B97F4A7C15ULL;
          bh ^= bh >> 33;
          ws[j] = static_cast<uint32_t>(bh >> 16) & bloom_mask;
          ms[j] = (1u << (static_cast<uint32_t>(bh) & 31u)) |
                  (1u << (static_cast<uint32_t>(bh >> 5) & 31u));
          if (j + 1u < nkm) {
            unsigned idx = base_off + j + L;
            unsigned c = (words[idx >> 4] >> ((15u - (idx & 15u)) * 2u)) & 3u;
            edge = (edge << 2) | (static_cast<uint64_t>(c) << tail_shift);
            rev_edge =
                ((rev_edge >> 2) | (static_cast<uint64_t>(3u - c) << 62)) & mask;
          }
        }
        for (unsigned j = 0; j < nkm; ++j) {
          if (j + 8u < nkm) __builtin_prefetch(&bp[ws[j + 8u]], 0, 1);
          uint32_t w = ws[j], m = ms[j];
          if ((__atomic_load_n(&bp[w].b1, __ATOMIC_RELAXED) & m) == m) {
            if ((__atomic_load_n(&bp[w].b2, __ATOMIC_RELAXED) & m) != m) {
              __atomic_fetch_or(&bp[w].b2, m, __ATOMIC_RELAXED);
            }
          } else {
            uint32_t old = __atomic_fetch_or(&bp[w].b1, m, __ATOMIC_RELAXED);
            if ((old & m) == m) {
              if ((__atomic_load_n(&bp[w].b2, __ATOMIC_RELAXED) & m) != m) {
                __atomic_fetch_or(&bp[w].b2, m, __ATOMIC_RELAXED);
              }
            }
          }
        }
      } else {
        unsigned last_off = opt_.k;
        while (true) {
          uint64_t canon = rev_edge < edge ? rev_edge : edge;
          uint64_t bh = (canon >> tail_shift) * 0x9E3779B97F4A7C15ULL;
          bh ^= bh >> 33;
          uint32_t w = static_cast<uint32_t>(bh >> 16) & bloom_mask;
          uint32_t m = (1u << (static_cast<uint32_t>(bh) & 31u)) |
                       (1u << (static_cast<uint32_t>(bh >> 5) & 31u));
          if ((__atomic_load_n(&bp[w].b1, __ATOMIC_RELAXED) & m) == m) {
            if ((__atomic_load_n(&bp[w].b2, __ATOMIC_RELAXED) & m) != m) {
              __atomic_fetch_or(&bp[w].b2, m, __ATOMIC_RELAXED);
            }
          } else {
            uint32_t old = __atomic_fetch_or(&bp[w].b1, m, __ATOMIC_RELAXED);
            if ((old & m) == m) {
              if ((__atomic_load_n(&bp[w].b2, __ATOMIC_RELAXED) & m) != m) {
                __atomic_fetch_or(&bp[w].b2, m, __ATOMIC_RELAXED);
              }
            }
          }
          if (++last_off >= rlen) break;
          unsigned idx = base_off + last_off;
          unsigned c = (words[idx >> 4] >> ((15u - (idx & 15u)) * 2u)) & 3u;
          edge = (edge << 2) | (static_cast<uint64_t>(c) << tail_shift);
          rev_edge =
              ((rev_edge >> 2) | (static_cast<uint64_t>(3u - c) << 62)) & mask;
        }
      }
    }
    total_kmers = tot_k;
    b_timer.stop();
    xinfo("FastCount Pass 1 (Bloom) done. Time elapsed: {.4}\n",
          b_timer.elapsed());

    uint64_t cpu_tcap = table_cap;
    std::vector<CpuCountSlot> table;
    for (int attempt = 0; attempt < 2 && !done; ++attempt) {
      if (attempt > 0 && est_cpu_bytes(cpu_bwords, cpu_tcap) > mem_budget) {
        break;
      }
      SimpleTimer i_timer;
      i_timer.reset();
      i_timer.start();
      table.assign(cpu_tcap, CpuCountSlot{0ULL, 0u, 0u});
      CpuCountSlot *tbl = table.data();
      const uint64_t tmask = cpu_tcap - 1ULL;
      std::atomic<bool> overflow(false);

#pragma omp parallel for schedule(dynamic, 4096)
      for (uint64_t read_id = 0; read_id < num_reads; ++read_id) {
        if (overflow.load(std::memory_order_relaxed)) continue;
        auto sv = pkg.GetSeqView(read_id);
        unsigned rlen = sv.length();
        if (rlen < L) continue;
        const unsigned nkm = rlen - L + 1u;
        auto ptr_off = sv.raw_address();
        const uint32_t *words = ptr_off.first;
        unsigned base_off = ptr_off.second;

        uint64_t edge = ExtractMsb64(words, base_off, L);
        uint64_t rev_edge = RevCompMsb64(edge, L);

        auto insert_hit = [&](uint64_t canon, uint64_t pos_init,
                              uint32_t prev_b, uint32_t next_b) -> bool {
          uint64_t stored_key = ~canon;
          uint64_t pos = pos_init;
          bool found = false;
          for (int probe = 0; probe < 512; ++probe) {
            uint64_t cur_k = __atomic_load_n(&tbl[pos].key, __ATOMIC_RELAXED);
            if (cur_k == stored_key) {
              found = true;
              break;
            }
            if (cur_k == 0ULL) {
              uint64_t exp = 0ULL;
              if (__atomic_compare_exchange_n(&tbl[pos].key, &exp, stored_key,
                                              false, __ATOMIC_RELAXED,
                                              __ATOMIC_RELAXED) ||
                  exp == stored_key) {
                found = true;
                break;
              }
            }
            pos = (pos + 1ULL) & tmask;
          }
          if (!found) {
            overflow.store(true, std::memory_order_relaxed);
            return false;
          }
          if (__atomic_load_n(&tbl[pos].count, __ATOMIC_RELAXED) < kMaxMul) {
            __atomic_fetch_add(&tbl[pos].count, 1u, __ATOMIC_RELAXED);
          }
          if (prev_b < 4u || next_b < 4u) {
            uint32_t p_sh = prev_b * 4u;
            uint32_t n_sh = 16u + next_b * 4u;
            uint32_t cur_pn = __atomic_load_n(&tbl[pos].pn, __ATOMIC_RELAXED);
            while (true) {
              uint32_t add = 0u;
              if (prev_b < 4u && ((cur_pn >> p_sh) & 15u) < solid_thr) {
                add += (1u << p_sh);
              }
              if (next_b < 4u && ((cur_pn >> n_sh) & 15u) < solid_thr) {
                add += (1u << n_sh);
              }
              if (add == 0u) break;
              if (__atomic_compare_exchange_n(&tbl[pos].pn, &cur_pn,
                                              cur_pn + add, false,
                                              __ATOMIC_RELAXED,
                                              __ATOMIC_RELAXED)) {
                break;
              }
            }
          }
          return true;
        };

        if (nkm <= 512u) {
          struct HitItem {
            uint64_t canon;
            uint64_t pos;
            uint8_t prev_b;
            uint8_t next_b;
          };
          HitItem hits[512];
          unsigned nh = 0;
          uint32_t raw_prev = kSentinelValue;
          for (unsigned off = 0; off < nkm; ++off) {
            unsigned idx_next = base_off + off + L;
            uint32_t raw_next =
                (off + L < rlen)
                    ? ((words[idx_next >> 4] >> ((15u - (idx_next & 15u)) * 2u)) &
                       3u)
                    : kSentinelValue;
            unsigned strand = (rev_edge < edge) ? 1u : 0u;
            uint64_t canon = (strand == 1u) ? rev_edge : edge;
            uint64_t bh = (canon >> tail_shift) * 0x9E3779B97F4A7C15ULL;
            bh ^= bh >> 33;
            uint32_t w = static_cast<uint32_t>(bh >> 16) & bloom_mask;
            uint32_t m = (1u << (static_cast<uint32_t>(bh) & 31u)) |
                         (1u << (static_cast<uint32_t>(bh >> 5) & 31u));
            if ((bp[w].b2 & m) == m) {
              uint8_t pb, nb;
              if (strand == 0u) {
                pb = static_cast<uint8_t>(raw_prev);
                nb = static_cast<uint8_t>(raw_next);
              } else {
                pb = (raw_next == 4u) ? 4u : static_cast<uint8_t>(3u - raw_next);
                nb = (raw_prev == 4u) ? 4u : static_cast<uint8_t>(3u - raw_prev);
              }
              hits[nh++] = HitItem{canon, FastCountHash64(canon) & tmask, pb, nb};
            }
            if (off + 1u < nkm) {
              unsigned idx_cur = base_off + off;
              raw_prev =
                  (words[idx_cur >> 4] >> ((15u - (idx_cur & 15u)) * 2u)) & 3u;
              edge = (edge << 2) | (static_cast<uint64_t>(raw_next) << tail_shift);
              rev_edge = ((rev_edge >> 2) |
                          (static_cast<uint64_t>(3u - raw_next) << 62)) &
                         mask;
            }
          }
          for (unsigned j = 0; j < nh; ++j) {
            if (j + 8u < nh) __builtin_prefetch(&tbl[hits[j + 8u].pos], 1, 1);
            if (!insert_hit(hits[j].canon, hits[j].pos, hits[j].prev_b,
                            hits[j].next_b)) {
              break;
            }
          }
        } else {
          unsigned off = 0;
          uint32_t raw_prev = kSentinelValue;
          while (true) {
            unsigned idx_next = base_off + off + L;
            uint32_t raw_next =
                (off + L < rlen)
                    ? ((words[idx_next >> 4] >> ((15u - (idx_next & 15u)) * 2u)) &
                       3u)
                    : kSentinelValue;
            unsigned strand = (rev_edge < edge) ? 1u : 0u;
            uint64_t canon = (strand == 1u) ? rev_edge : edge;
            uint64_t bh = (canon >> tail_shift) * 0x9E3779B97F4A7C15ULL;
            bh ^= bh >> 33;
            uint32_t w = static_cast<uint32_t>(bh >> 16) & bloom_mask;
            uint32_t m = (1u << (static_cast<uint32_t>(bh) & 31u)) |
                         (1u << (static_cast<uint32_t>(bh >> 5) & 31u));
            if ((bp[w].b2 & m) == m) {
              uint32_t pb = (strand == 0u) ? raw_prev
                                           : ((raw_next == 4u) ? 4u : 3u - raw_next);
              uint32_t nb = (strand == 0u) ? raw_next
                                           : ((raw_prev == 4u) ? 4u : 3u - raw_prev);
              if (!insert_hit(canon, FastCountHash64(canon) & tmask, pb, nb)) {
                break;
              }
            }
            if (off + L >= rlen) break;
            unsigned idx_cur = base_off + off;
            raw_prev =
                (words[idx_cur >> 4] >> ((15u - (idx_cur & 15u)) * 2u)) & 3u;
            ++off;
            edge = (edge << 2) | (static_cast<uint64_t>(raw_next) << tail_shift);
            rev_edge =
                ((rev_edge >> 2) | (static_cast<uint64_t>(3u - raw_next) << 62)) &
                mask;
          }
        }
      }
      i_timer.stop();
      if (overflow.load()) {
        cpu_tcap <<= 1;
        xinfo("CPU count hash table resized to {} slots\n", cpu_tcap);
        continue;
      }
      xinfo("FastCount Pass 2 (Hash) done. Time elapsed: {.4}\n",
            i_timer.elapsed());

      // Free Bloom immediately before Pass 3+4
      std::vector<BloomPair>().swap(bloom);

      // Pass 3: mark tip flags, populate L1-resident tip_bloom, & collect solid edges per thread
      SimpleTimer c_timer;
      c_timer.reset();
      c_timer.start();
      static constexpr uint32_t kTipBloomWords = 8192u;  // 32 KiB L1-resident
      static constexpr uint32_t kTipBloomMask = kTipBloomWords - 1u;
      std::vector<uint32_t> tip_bloom(kTipBloomWords, 0u);
      uint32_t *tb = tip_bloom.data();
      std::vector<std::vector<SolidEdgePair>> thread_solid(opt_.n_threads);
#pragma omp parallel
      {
        int tid = omp_get_thread_num();
        auto &loc = thread_solid[tid];
        loc.reserve(cpu_tcap / (opt_.n_threads * 4) + 1024);
#pragma omp for schedule(static)
        for (uint64_t i = 0; i < cpu_tcap; ++i) {
          uint64_t sk = tbl[i].key;
          if (sk == 0ULL) continue;
          uint32_t cnt = tbl[i].count;
          if (cnt < solid_thr) {
            tbl[i].count = 0u;
            continue;
          }
          if (cnt > kMaxMul) cnt = kMaxMul;
          uint32_t pn = tbl[i].pn;
          bool has_in = ((pn & 15u) >= solid_thr) ||
                        (((pn >> 4) & 15u) >= solid_thr) ||
                        (((pn >> 8) & 15u) >= solid_thr) ||
                        (((pn >> 12) & 15u) >= solid_thr);
          bool has_out = (((pn >> 16) & 15u) >= solid_thr) ||
                         (((pn >> 20) & 15u) >= solid_thr) ||
                         (((pn >> 24) & 15u) >= solid_thr) ||
                         (((pn >> 28) & 15u) >= solid_thr);
          uint32_t flags = cnt;
          if (!has_in) flags |= (1u << 30);
          if (!has_out) flags |= (1u << 31);
          tbl[i].count = flags;
          uint64_t canon = ~sk;
          if (flags & 0xC0000000u) {
            uint64_t bh = (canon >> tail_shift) * 0x9E3779B97F4A7C15ULL;
            bh ^= bh >> 33;
            uint32_t tw = static_cast<uint32_t>(bh >> 16) & kTipBloomMask;
            uint32_t tm = (1u << (static_cast<uint32_t>(bh) & 31u)) |
                          (1u << (static_cast<uint32_t>(bh >> 5) & 31u));
            __atomic_fetch_or(&tb[tw], tm, __ATOMIC_RELAXED);
          }
          loc.push_back(SolidEdgePair{canon, static_cast<uint16_t>(cnt)});
        }
      }

      // Pass 4: scan reads for tips using 1-MUL L1 tip_bloom (zero atomics!)
#pragma omp parallel for schedule(dynamic, 4096)
      for (uint64_t read_id = 0; read_id < num_reads; ++read_id) {
        auto sv = pkg.GetSeqView(read_id);
        unsigned rlen = sv.length();
        if (rlen < L) continue;
        auto ptr_off = sv.raw_address();
        const uint32_t *words = ptr_off.first;
        unsigned base_off = ptr_off.second;

        uint32_t my_first = kSentinelOffset;
        uint32_t my_last_p1 = 0u;
        uint64_t edge = ExtractMsb64(words, base_off, L);
        uint64_t rev_edge = RevCompMsb64(edge, L);
        unsigned off = 0;
        while (true) {
          unsigned strand = (rev_edge < edge) ? 1u : 0u;
          uint64_t canon = (strand == 1u) ? rev_edge : edge;
          uint64_t bh = (canon >> tail_shift) * 0x9E3779B97F4A7C15ULL;
          bh ^= bh >> 33;
          uint32_t tw = static_cast<uint32_t>(bh >> 16) & kTipBloomMask;
          uint32_t tm = (1u << (static_cast<uint32_t>(bh) & 31u)) |
                        (1u << (static_cast<uint32_t>(bh >> 5) & 31u));
          if ((tb[tw] & tm) == tm) {
            uint64_t stored_key = ~canon;
            uint64_t pos = FastCountHash64(canon) & tmask;
            for (int probe = 0; probe < 512; ++probe) {
              uint64_t cur_k = tbl[pos].key;
              if (cur_k == stored_key) {
                uint32_t flags = tbl[pos].count;
                if (flags & 0xC0000000u) {
                  if (flags & (1u << 30)) {
                    if (strand == 0u) {
                      if (off + 1u > my_last_p1) my_last_p1 = off + 1u;
                    } else {
                      if (off + 1u < my_first) my_first = off + 1u;
                    }
                  }
                  if (flags & (1u << 31)) {
                    if (strand == 0u) {
                      if (off + 1u < my_first) my_first = off + 1u;
                    } else {
                      if (off + 1u > my_last_p1) my_last_p1 = off + 1u;
                    }
                  }
                }
                break;
              }
              if (cur_k == 0ULL) break;
              pos = (pos + 1ULL) & tmask;
            }
          }
          if (off + L >= rlen) break;
          unsigned idx_next = base_off + off + L;
          unsigned c =
              (words[idx_next >> 4] >> ((15u - (idx_next & 15u)) * 2u)) & 3u;
          ++off;
          edge = (edge << 2) | (static_cast<uint64_t>(c) << tail_shift);
          rev_edge =
              ((rev_edge >> 2) | (static_cast<uint64_t>(3u - c) << 62)) & mask;
        }
        first_0_out[read_id] = my_first;
        last_0_in_p1[read_id] = my_last_p1;
      }

      // Free large hash table before output bucketing
      std::vector<CpuCountSlot>().swap(table);

      num_solid = 0;
      for (const auto &loc : thread_solid) num_solid += loc.size();
      solid_keys.resize(num_solid);
      solid_counts.resize(num_solid);
      size_t cursor = 0;
      for (auto &loc : thread_solid) {
        for (const auto &p : loc) {
          solid_keys[cursor] = p.key;
          solid_counts[cursor] = p.count;
          ++cursor;
        }
        std::vector<SolidEdgePair>().swap(loc);
      }
      c_timer.stop();
      xinfo("FastCount Pass 3+4 (Tips+Compact) done. Time elapsed: {.4}\n",
            c_timer.elapsed());
      done = true;
    }
    if (!done) {
      return false;
    }
  } else if (num_reads == 0) {
    done = true;
  }

  // --- Shared Bucket-Sort & EdgeWriter Output (exact binary format) ---
  SimpleTimer out_timer;
  out_timer.reset();
  out_timer.start();

  edge_counter_.SetNumThreads(opt_.n_threads);
  edge_writer_.SetFilePrefix(opt_.output_prefix);
  edge_writer_.SetNumThreads(opt_.n_threads);
  edge_writer_.SetKmerSize(opt_.k);
  edge_writer_.SetNumBuckets(kNumBuckets);
  edge_writer_.InitFiles();

  std::vector<uint32_t> b_counts(kNumBuckets, 0u);
  uint64_t sum_solid_occ = 0;
  for (uint64_t i = 0; i < num_solid; ++i) {
    b_counts[solid_keys[i] >> 48]++;
    sum_solid_occ += solid_counts[i];
  }
  std::vector<uint32_t> b_offsets(kNumBuckets + 1, 0u);
  for (unsigned b = 0; b < kNumBuckets; ++b) {
    b_offsets[b + 1] = b_offsets[b] + b_counts[b];
  }
  std::vector<SolidEdgePair> bucketed(num_solid);
  std::vector<uint32_t> b_pos(b_offsets.begin(), b_offsets.begin() + kNumBuckets);
  for (uint64_t i = 0; i < num_solid; ++i) {
    unsigned b = static_cast<unsigned>(solid_keys[i] >> 48);
    bucketed[b_pos[b]++] = SolidEdgePair{solid_keys[i], solid_counts[i]};
  }
  std::vector<uint64_t>().swap(solid_keys);
  std::vector<uint16_t>().swap(solid_counts);

  // Partition buckets contiguously across threads and sort + write in parallel.
  const int nt = opt_.n_threads;
#pragma omp parallel num_threads(nt)
  {
    int tid = omp_get_thread_num();
    unsigned b_begin = (kNumBuckets * static_cast<unsigned>(tid)) / static_cast<unsigned>(nt);
    unsigned b_end = (kNumBuckets * static_cast<unsigned>(tid + 1)) / static_cast<unsigned>(nt);
    uint32_t packed[4];
    for (unsigned b = b_begin; b < b_end; ++b) {
      uint32_t s = b_offsets[b];
      uint32_t e = b_offsets[b + 1];
      if (s == e) continue;
      std::sort(bucketed.begin() + s, bucketed.begin() + e,
                [](const SolidEdgePair &a, const SolidEdgePair &c) {
                  return a.key < c.key;
                });
      EdgeWriter::Snapshot snap;
      for (uint32_t idx = s; idx < e; ++idx) {
        uint64_t canon = bucketed[idx].key;
        uint32_t cnt = bucketed[idx].count;
        edge_counter_.Add(cnt, tid);
        packed[0] = static_cast<uint32_t>(canon >> 32);
        packed[1] = static_cast<uint32_t>(canon & 0xFFFFFFFFU);
        packed[2] = 0u;
        packed[3] = 0u;
        packed[words_per_edge_ - 1] |= std::min<uint32_t>(kMaxMul, cnt);
        edge_writer_.Write(packed, static_cast<int32_t>(b), tid, &snap);
      }
      edge_writer_.SaveSnapshot(snap);
    }
  }

  // Record singleton multiplicity estimate for .counting stats parity.
  if (total_kmers > sum_solid_occ) {
    uint64_t singletons = total_kmers - sum_solid_occ;
    for (uint64_t s = 0; s < singletons && s < 1000000ULL; ++s) {
      edge_counter_.Add(1, 0);
    }
  }

  // Write candidate reads for mercy edges (exact stock order 0..num_reads-1).
  int64_t num_candidate_reads = 0;
  int64_t num_has_tips = 0;
  std::ofstream candidate_file(opt_.output_prefix + ".cand",
                               std::ofstream::binary | std::ofstream::out);
  for (size_t i = 0; i < num_reads; ++i) {
    uint32_t first = first_0_out[i];
    uint32_t last_p1 = last_0_in_p1[i];
    if (first != kSentinelOffset && last_p1 > 0u) {
      ++num_has_tips;
      uint32_t last = last_p1 - 1u;
      if (last > first) {
        ++num_candidate_reads;
        pkg.WriteSequences(candidate_file, i, i);
      }
    }
  }

  xinfo("Total number of candidate reads: {} ({})\n", num_candidate_reads,
        num_has_tips);
  xinfo("Total number of solid edges: {}\n",
        edge_counter_.GetNumSolidEdges(opt_.solid_threshold));
  std::ofstream counting_file(opt_.output_prefix + ".counting");
  edge_counter_.DumpStat(counting_file);
  edge_writer_.Finalize();

  out_timer.stop();
  total_timer.stop();
  xinfo("FastCount Output done. Time elapsed: {.4} (total: {.4})\n",
        out_timer.elapsed(), total_timer.elapsed());
  return true;
}

void KmerCounter::RunSmart() {
  if (!TryRunFastCount()) {
    Run();
  }
}
