//
// Created by vout on 11/23/18.
// Modified 2026 fastbio contributors (L1 prefix Bloom + flat 64-bit prefix table + GPU prefilter).
//

#ifndef MEGAHIT_JUNCION_INDEX_H
#define MEGAHIT_JUNCION_INDEX_H

#include <omp.h>
#include <sdbg/sdbg_def.h>
#include <utils/utils.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "cuda/megahit_cuda.h"
#include "parallel_hashmap/phmap.h"
#include "sequence/kmer_plus.h"
#include "sequence/sequence_package.h"
#include "utils/cuda_loader.h"
#include "utils/mutex.h"

template <class KmerType>
class ContigFlankIndex {
 public:
  struct FlankInfo {
    uint64_t ext_seq : 58;
    unsigned ext_len : 6;
    float mul;
  } __attribute__((packed));
  using Flank = KmerPlus<KmerType, FlankInfo>;
  using HashSet = phmap::flat_hash_set<Flank, KmerHash>;

  static constexpr uint64_t kBloomWords = 1ULL << 12;  // 32 KiB (4096 x 64-bit blocks)
  static constexpr uint64_t kBloomWordMask = kBloomWords - 1;
  static constexpr uint64_t kEmptyPrefix = MEGAHIT_SEED_EMPTY_KEY;

  static inline uint64_t FastBloomHash(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    return x ^ (x >> 33);
  }

  template <class K, class BaseFn>
  static inline void BuildKmerAt(K &dst, uint64_t /*lsb64*/, unsigned cur_pos,
                                 unsigned kp1, BaseFn &&base_fast) {
    dst.clear();
    for (unsigned j = 0; j < kp1; ++j) {
      dst.ShiftAppend(base_fast(cur_pos + j), kp1);
    }
  }

  template <class BaseFn>
  static inline void BuildKmerAt(Kmer<1, uint64_t> &dst, uint64_t lsb64,
                                 unsigned /*cur_pos*/, unsigned kp1,
                                 BaseFn && /*base_fast*/) {
    dst.mutable_data()[0] =
        (kp1 == 32) ? lsb64 : (lsb64 << ((32 - kp1) * 2));
  }

  template <class K, class BaseFn>
  static inline void BuildRevKmerAt(K &dst, const K &fwd, bool fwd_built,
                                    uint64_t /*rev_lsb64*/, unsigned cur_pos,
                                    unsigned kp1, BaseFn &&base_fast) {
    if (fwd_built) {
      dst = fwd;
    } else {
      dst.clear();
      for (unsigned j = 0; j < kp1; ++j) {
        dst.ShiftAppend(base_fast(cur_pos + j), kp1);
      }
    }
    dst.ReverseComplement(kp1);
  }

  template <class BaseFn>
  static inline void BuildRevKmerAt(Kmer<1, uint64_t> &dst,
                                    const Kmer<1, uint64_t> & /*fwd*/,
                                    bool /*fwd_built*/, uint64_t rev_lsb64,
                                    unsigned /*cur_pos*/, unsigned kp1,
                                    BaseFn && /*base_fast*/) {
    dst.mutable_data()[0] =
        (kp1 == 32) ? rev_lsb64 : (rev_lsb64 << ((32 - kp1) * 2));
  }

  static inline uint64_t HashPrefix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  static inline uint64_t ExtractPrefix64(const uint32_t *words,
                                         uint32_t base_offset, unsigned len) {
    const uint32_t *p = words + (base_offset >> 4);
    unsigned shift = (base_offset & 15) << 1;
    uint64_t hi = static_cast<uint64_t>(p[0]) << 32;
    if (shift + len * 2 > 32) {
      hi |= static_cast<uint64_t>(p[1]);
    }
    uint64_t v = hi << shift;
    if (shift > 0 && shift + len * 2 > 64) {
      v |= static_cast<uint64_t>(p[2]) >> (32 - shift);
    }
    return v >> (64 - len * 2);
  }

  static inline uint64_t ReverseComplementPrefix64(uint64_t v, unsigned len) {
    uint64_t rc = kmlib::bit::ReverseComplement<2, uint64_t>(v);
    return rc >> (64 - len * 2);
  }

 public:
  ContigFlankIndex(unsigned k, unsigned step)
      : k_(k),
        step_(step),
        prefix_len_(std::min(k + 1, 31u)),
        bloom_(kBloomWords, 0) {}

  size_t size() const { return hash_index_.size(); }

  void FeedBatchContigs(SeqPackage &seq_pkg, const std::vector<float> &mul) {
    (void)mul;
    int max_threads = omp_get_max_threads();
    std::vector<std::vector<Flank>> local_flanks(max_threads);

#pragma omp parallel
    {
      int tid = omp_get_thread_num();
      auto &my_flanks = local_flanks[tid];
#pragma omp for schedule(dynamic, 64)
      for (size_t i = 0; i < seq_pkg.seq_count(); ++i) {
        auto seq_view = seq_pkg.GetSeqView(i);
        size_t seq_len = seq_view.length();
        if (seq_len < k_ + 1) {
          continue;
        }
        for (int strand = 0; strand < 2; ++strand) {
          auto get_jth_char = [&seq_view, strand,
                               seq_len](unsigned j) -> uint8_t {
            uint8_t c = seq_view.base_at(strand == 0 ? j : (seq_len - 1 - j));
            return strand == 0 ? c : 3u ^ c;
          };

          KmerType kmer;
          for (unsigned j = 0; j < k_ + 1; ++j) {
            kmer.ShiftAppend(get_jth_char(j), k_ + 1);
          }
          if (kmer.IsPalindrome(k_ + 1)) {
            continue;
          }

          unsigned ext_len =
              std::min(static_cast<size_t>(step_ - 1), seq_len - (k_ + 1));
          uint64_t ext_seq = 0;
          for (unsigned j = 0; j < ext_len; ++j) {
            ext_seq |= uint64_t(get_jth_char(k_ + 1 + j)) << (j * 2);
          }
          // Match upstream voutcn/megahit v1.2.9 (FlankInfo{ext_seq, ext_len} value-initializes mul to 0.0f).
          my_flanks.emplace_back(kmer, FlankInfo{ext_seq, ext_len, 0.0f});
          if (seq_len == k_ + 1) {
            break;
          }
        }
      }
    }

    for (const auto &v : local_flanks) {
      for (const auto &item : v) {
        auto res = hash_index_.emplace(item);
        if (!res.second) {
          auto old_len = res.first->aux.ext_len;
          auto old_seq = res.first->aux.ext_seq;
          if (old_len < item.aux.ext_len ||
              (old_len == item.aux.ext_len && old_seq < item.aux.ext_seq)) {
            hash_index_.erase(res.first);
            res = hash_index_.emplace(item);
            assert(res.second);
          }
        }
      }
    }
    prefix_ready_ = false;
  }

  void FinalizePrefixIndex() {
    std::fill(bloom_.begin(), bloom_.end(), 0);
    size_t n = hash_index_.size();
    uint64_t cap = 1024;
    while (cap < n * 4 + 64) cap <<= 1;
    prefix_slots_.assign(cap, static_cast<uint64_t>(MEGAHIT_SEED_EMPTY_KEY));
    prefix_mask_ = cap - 1;

    for (const auto &flank : hash_index_) {
      uint64_t pre = 0;
      for (unsigned j = 0; j < prefix_len_; ++j) {
        pre = (pre << 2) | flank.kmer.GetBase(j);
      }
      uint64_t h = HashPrefix64(pre);
      uint64_t bh = pre * 0x9E3779B97F4A7C15ULL;
      uint64_t bm = (1ULL << (bh & 63ULL)) | (1ULL << ((bh >> 6) & 63ULL));
      bloom_[(bh >> 12) & kBloomWordMask] |= bm;

      uint64_t pos = h & prefix_mask_;
      while (prefix_slots_[pos] != kEmptyPrefix && prefix_slots_[pos] != pre) {
        pos = (pos + 1) & prefix_mask_;
      }
      prefix_slots_[pos] = pre;
    }
    prefix_ready_ = true;
  }

  template <class CollectorType>
  size_t FindNextKmersFromReads(const SeqPackage &seq_pkg, CollectorType *out,
                                const megahit_cuda::CudaApi *cuda = nullptr,
                                megahit_cuda::DeviceMode dev_mode =
                                    megahit_cuda::DeviceMode::kCpu,
                                bool gpu_reads_resident = false) const {
    if (hash_index_.empty() || seq_pkg.seq_count() == 0) {
      return 0;
    }
    assert(prefix_ready_);

    std::vector<uint8_t> gpu_hits;
    bool use_gpu_hits = false;
    if (cuda != nullptr && seq_pkg.seq_count() >= 65536) {
      const uint64_t num_reads = seq_pkg.seq_count();
      gpu_hits.resize(num_reads, 0);
      char err_buf[512] = {0};
      MegahitGpuStats st = {0, 0, 0, 0, 0};
      int rc = -1;
      if (gpu_reads_resident && cuda->iterate_filter_resident != nullptr) {
        rc = cuda->iterate_filter_resident(
            prefix_slots_.data(), prefix_slots_.size(), prefix_len_, k_ + 1,
            k_ + step_ + 1, gpu_hits.data(), &st, err_buf, sizeof(err_buf));
      } else {
        const uint32_t fixed_len =
            seq_pkg.is_fixed_length() ? seq_pkg.fixed_length() : 0;
        std::vector<uint64_t> starts;
        std::vector<uint32_t> lens;
        const uint64_t *starts_ptr = nullptr;
        const uint32_t *lens_ptr = nullptr;
        if (fixed_len == 0) {
          starts.resize(num_reads);
          lens.resize(num_reads);
          for (uint64_t i = 0; i < num_reads; ++i) {
            starts[i] = seq_pkg.seq_start_pos(i);
            lens[i] = seq_pkg.seq_length(i);
          }
          starts_ptr = starts.data();
          lens_ptr = lens.data();
        }
        rc = cuda->iterate_filter(
            prefix_slots_.data(), prefix_slots_.size(), prefix_len_, k_ + 1,
            k_ + step_ + 1, seq_pkg.raw_words(), seq_pkg.word_count(), 0,
            fixed_len, starts_ptr, lens_ptr, num_reads, gpu_hits.data(), &st,
            err_buf, sizeof(err_buf));
      }
      if (rc == 0) {
        use_gpu_hits = true;
        megahit_cuda::LogGpuStats(
            gpu_reads_resident ? "iterate:filter_res" : "iterate:filter", st);
      } else if (dev_mode == megahit_cuda::DeviceMode::kGpu) {
        xfatal("GPU iterate filter failed in --device gpu mode: {s}\n",
               err_buf[0] ? err_buf : "iterate_filter error");
      } else {
        xwarn("CUDA fallback to CPU in iterate filter: {s}\n",
              err_buf[0] ? err_buf : "iterate_filter error");
      }
    }

    const uint64_t *bloom_ptr = bloom_.data();
    const uint64_t pre_mask = (1ULL << (prefix_len_ * 2)) - 1ULL;
    const unsigned rev_shift = (prefix_len_ - 1) * 2;
    const unsigned kp1 = k_ + 1;
    const unsigned p_len = prefix_len_;

    auto bloom_hit = [bloom_ptr](uint64_t pre) -> bool {
      uint64_t bh = pre * 0x9E3779B97F4A7C15ULL;
      uint64_t bm = (1ULL << (bh & 63ULL)) | (1ULL << ((bh >> 6) & 63ULL));
      return (bloom_ptr[(bh >> 12) & kBloomWordMask] & bm) == bm;
    };

    size_t num_aligned_reads = 0;

#pragma omp parallel reduction(+ : num_aligned_reads)
    {
      std::vector<uint8_t> kmer_exist;
      std::vector<float> kmer_mul;
      phmap::flat_hash_set<typename CollectorType::kmer_plus, KmerHash>
          local_set;

#pragma omp for schedule(dynamic, 1024)
      for (unsigned seq_id = 0; seq_id < seq_pkg.seq_count(); ++seq_id) {
      if (use_gpu_hits && gpu_hits[seq_id] == 0) {
        continue;
      }
      auto seq_view = seq_pkg.GetSeqView(seq_id);
      size_t length = seq_view.length();
      if (length < k_ + step_ + 1) {
        continue;
      }

      auto ptr_and_off = seq_view.raw_address();
      const uint32_t *words = ptr_and_off.first;
      uint32_t base_off = ptr_and_off.second;

      auto base_fast = [words, base_off](unsigned idx) -> uint8_t {
        uint32_t bi = base_off + idx;
        return (words[bi >> 4] >> ((15 - (bi & 15)) * 2)) & 3u;
      };

      // Fast prefix pre-scan before touching kmer_exist/kmer_mul or full KmerType.
      uint64_t fwd_pre = ExtractPrefix64(words, base_off, p_len);
      uint64_t rev_tail =
          ExtractPrefix64(words, base_off + kp1 - p_len, p_len);
      uint64_t rev_pre = ReverseComplementPrefix64(rev_tail, p_len);

      bool any_candidate = false;
      if (!use_gpu_hits) {
        uint64_t f = fwd_pre;
        uint64_t r = rev_pre;
        unsigned pos = 0;
        while (true) {
          if (bloom_hit(f) || bloom_hit(r)) {
            any_candidate = true;
            break;
          }
          ++pos;
          if (pos + kp1 > length) break;
          uint8_t cf = base_fast(pos + p_len - 1);
          uint8_t cr = base_fast(pos + k_);
          f = ((f << 2) | cf) & pre_mask;
          r = (r >> 2) | (static_cast<uint64_t>(3u ^ cr) << rev_shift);
        }
        if (!any_candidate) {
          continue;
        }
      }

      bool success = false;
      kmer_exist.assign(length, 0);
      kmer_mul.assign(length, 0.0f);

      Flank flank, rflank;
      unsigned cur_pos = 0;
      while (cur_pos + kp1 <= length) {
        unsigned next_pos = cur_pos + 1;

        if (!kmer_exist[cur_pos]) {
          bool f_hit = bloom_hit(fwd_pre);
          bool r_hit = bloom_hit(rev_pre);
          bool kmer_built = false;

          if (f_hit) {
            BuildKmerAt(flank.kmer, fwd_pre, cur_pos, kp1, base_fast);
            kmer_built = true;
            auto iter = hash_index_.find(flank);
            if (iter != hash_index_.end()) {
              kmer_exist[cur_pos] = 1;
              uint64_t ext_seq = iter->aux.ext_seq;
              unsigned ext_len = iter->aux.ext_len;
              float mul = iter->aux.mul;
              kmer_mul[cur_pos] = mul;

              for (unsigned j = 0; j < ext_len && cur_pos + kp1 + j < length;
                   ++j, ++next_pos) {
                if (base_fast(cur_pos + kp1 + j) == ((ext_seq >> (j * 2u)) & 3u)) {
                  kmer_exist[cur_pos + j + 1] = 1;
                  kmer_mul[cur_pos + j + 1] = mul;
                } else {
                  break;
                }
              }
            }
          }
          if (r_hit) {
            BuildRevKmerAt(rflank.kmer, flank.kmer, kmer_built, rev_pre,
                           cur_pos, kp1, base_fast);
            auto iter = hash_index_.find(rflank);
            if (iter != hash_index_.end()) {
              uint64_t ext_seq = iter->aux.ext_seq;
              unsigned ext_len = iter->aux.ext_len;
              float mul = iter->aux.mul;
              kmer_mul[cur_pos] =
                  kmer_exist[cur_pos] ? (kmer_mul[cur_pos] + mul) / 2 : mul;
              kmer_exist[cur_pos] = 1;

              for (unsigned j = 0; j < ext_len && cur_pos >= j + 1; ++j) {
                if ((3u ^ base_fast(cur_pos - 1 - j)) ==
                    ((ext_seq >> (j * 2u)) & 3u)) {
                  kmer_mul[cur_pos - 1 - j] =
                      kmer_exist[cur_pos - 1 - j]
                          ? (kmer_mul[cur_pos - 1 - j] + mul) / 2
                          : mul;
                  kmer_exist[cur_pos - 1 - j] = 1;
                } else {
                  break;
                }
              }
            }
          }
        }

        if (next_pos + kp1 <= length) {
          while (cur_pos < next_pos) {
            ++cur_pos;
            uint8_t cf = base_fast(cur_pos + p_len - 1);
            uint8_t cr = base_fast(cur_pos + k_);
            fwd_pre = ((fwd_pre << 2) | cf) & pre_mask;
            rev_pre =
                (rev_pre >> 2) | (static_cast<uint64_t>(3u ^ cr) << rev_shift);
          }
        } else {
          break;
        }
      }

      for (unsigned j = 1; j + kp1 <= length; ++j) {
        kmer_mul[j] += kmer_mul[j - 1];
      }

      typename CollectorType::kmer_type new_kmer, new_rkmer;

      for (unsigned accumulated_len = 0, j = 0, end_pos = 0; j + k_ < length;
           ++j) {
        accumulated_len = kmer_exist[j] ? accumulated_len + 1 : 0;
        if (accumulated_len >= step_ + 1) {
          unsigned target_end = j + kp1;
          if (end_pos + 8 < target_end) {
            while (end_pos < target_end) {
              auto c = base_fast(end_pos);
              new_kmer.ShiftAppend(c, k_ + step_ + 1);
              new_rkmer.ShiftPreappend(3u ^ c, k_ + step_ + 1);
              end_pos++;
            }
          } else {
            if (end_pos + k_ + step_ + 1 < target_end) {
              end_pos = target_end - (k_ + step_ + 1);
            }
            while (end_pos < target_end) {
              auto c = base_fast(end_pos);
              new_kmer.ShiftAppend(c, k_ + step_ + 1);
              end_pos++;
            }
            new_rkmer = new_kmer;
            new_rkmer.ReverseComplement(k_ + step_ + 1);
          }
          float mul =
              (kmer_mul[j] - (j >= step_ + 1 ? kmer_mul[j - (step_ + 1)] : 0)) /
              (step_ + 1);
          assert(mul <= kMaxMul + 1);
          local_set.emplace(
              new_kmer < new_rkmer ? new_kmer : new_rkmer,
              static_cast<mul_t>(
                  std::min(kMaxMul, static_cast<int>(mul + 0.5))));
          success = true;
        }
      }
      num_aligned_reads += success;
      }

      for (const auto &item : local_set) {
        out->Insert(item.kmer, item.aux);
      }
    }
    return num_aligned_reads;
  }

 private:
  HashSet hash_index_;
  unsigned k_{};
  unsigned step_{};
  unsigned prefix_len_{};
  std::vector<uint64_t> bloom_;
  std::vector<uint64_t> prefix_slots_;
  uint64_t prefix_mask_{0};
  bool prefix_ready_{false};
};

#endif  // MEGAHIT_JUNCION_INDEX_H
