//
// Created by vout on 7/10/19.
// Modified 2026 fastbio contributors (lock-free flat seed table + 64-bit rolling TryMap).
//

#include "hash_mapper.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <thread>
#include <vector>

#include "sequence/io/contig/contig_reader.h"
#include "utils/utils.h"

namespace {

constexpr uint64_t kEmptyKey = MEGAHIT_SEED_EMPTY_KEY;
constexpr uint64_t kBusyKey = MEGAHIT_SEED_EMPTY_KEY - 1ULL;

inline uint64_t HashSeed64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t EncodeContigOffset(uint32_t contig_id, uint32_t contig_offset,
                                   uint8_t strand) {
  return (uint64_t(contig_id) << 32) | (contig_offset << 1) | strand;
}

inline void DecodeContigOffset(uint64_t code, uint32_t &contig_id,
                               uint32_t &contig_offset, uint8_t &strand) {
  contig_id = code >> 32;
  contig_offset = (code & 0xFFFFFFFFULL) >> 1;
  strand = code & 1ULL;
}

inline uint32_t GetWord(const uint32_t *first_word, uint32_t first_shift,
                        int from, int len, bool strand) {
  int from_word_idx = (first_shift + from) >> 4;
  int from_word_shift = (first_shift + from) & 15;
  uint32_t ret = *(first_word + from_word_idx) << (from_word_shift * 2);
  assert(len <= 16);

  if (16 - from_word_shift < len) {
    ret |= *(first_word + from_word_idx + 1) >> ((16 - from_word_shift) * 2);
  }

  if (len < 16) {
    ret >>= (16 - len) * 2;
    ret <<= (16 - len) * 2;
  }

  if (strand == 1) {
    ret = kmlib::bit::ReverseComplement<2>(ret);
    ret <<= (16 - len) * 2;
  }

  return ret;
}

inline int Mismatch(uint32_t x, uint32_t y) {
  x ^= y;
  x |= x >> 1;
  x &= 0x55555555U;
  return kmlib::bit::Popcount(x);
}

// Extract k <= 31 bases starting at (first_word, bit_base_offset) into low 2*k bits (MSB-first).
inline uint64_t ExtractKmer64(const uint32_t *words, uint32_t base_offset,
                              int k) {
  const uint32_t *p = words + (base_offset >> 4);
  unsigned shift = (base_offset & 15) << 1;  // 0..30
  uint64_t hi = static_cast<uint64_t>(p[0]) << 32;
  if (shift + static_cast<unsigned>(k * 2) > 32) {
    hi |= static_cast<uint64_t>(p[1]);
  }
  uint64_t v = hi << shift;
  if (shift > 0 && shift + static_cast<unsigned>(k * 2) > 64) {
    v |= static_cast<uint64_t>(p[2]) >> (32 - shift);
  }
  return v >> (64 - k * 2);
}

inline uint64_t ReverseComplement64(uint64_t v, int k) {
  uint64_t rc = kmlib::bit::ReverseComplement<2, uint64_t>(v);
  return rc >> (64 - k * 2);
}

inline uint64_t NextPow2(uint64_t v) {
  uint64_t p = 1024;
  while (p < v) p <<= 1;
  return p;
}

}  // namespace

void HashMapper::LoadAndBuild(const std::string &contig_file, int32_t min_len,
                              int32_t seed_kmer_size, int32_t sparsity) {
  seed_kmer_size_ = seed_kmer_size;
  ContigReader reader(contig_file);
  reader.SetMinLen(min_len)->SetDiscardFlag(contig_flag::kLoop);
  auto sizes = reader.GetNumContigsAndBases();
  refseq_.Clear();
  refseq_.ReserveSequences(sizes.first);
  refseq_.ReserveBases(sizes.second);
  bool contig_reverse = false;
  reader.ReadAll(&refseq_, contig_reverse);

  size_t sz = refseq_.seq_count();
  size_t n_kmers = 0;

#pragma omp parallel for reduction(+ : n_kmers)
  for (size_t i = 0; i < sz; ++i) {
    int32_t len = static_cast<int32_t>(refseq_.GetSeqView(i).length());
    if (len >= seed_kmer_size) {
      n_kmers += (len - seed_kmer_size + sparsity) / sparsity;
    }
  }

  if (seed_kmer_size <= 31) {
    use_flat_index_ = true;
    index_.clear();
    uint64_t cap = NextPow2(std::max<uint64_t>(n_kmers * 2 + 64, 1024));
    flat_slots_.assign(cap, MegahitSeedSlot{kEmptyKey, 0});
    flat_mask_ = cap - 1;

    size_t unique_inserted = 0;

#pragma omp parallel reduction(+ : unique_inserted)
    {
      size_t local_inserted = 0;
#pragma omp for schedule(dynamic, 16)
      for (size_t i = 0; i < sz; ++i) {
        auto contig_view = refseq_.GetSeqView(i);
        int32_t len = static_cast<int32_t>(contig_view.length());
        if (len < seed_kmer_size) continue;
        auto base_ptr_off = contig_view.raw_address(0);
        const uint32_t *words = base_ptr_off.first;
        uint32_t base_off = base_ptr_off.second;
        uint32_t cid = static_cast<uint32_t>(contig_view.id());

        for (int32_t j = 0; j + seed_kmer_size <= len; j += sparsity) {
          uint64_t kf = ExtractKmer64(words, base_off + j, seed_kmer_size);
          uint64_t kr = ReverseComplement64(kf, seed_kmer_size);
          uint8_t strand = (kf <= kr) ? 0 : 1;
          uint64_t canon = strand == 0 ? kf : kr;
          uint64_t offset = EncodeContigOffset(cid, j, strand);

          uint64_t pos = HashSeed64(canon) & flat_mask_;
          while (true) {
            uint64_t cur =
                __atomic_load_n(&flat_slots_[pos].key, __ATOMIC_ACQUIRE);
            if (cur == kEmptyKey) {
              uint64_t expected = kEmptyKey;
              if (__atomic_compare_exchange_n(&flat_slots_[pos].key, &expected,
                                              kBusyKey, false, __ATOMIC_ACQ_REL,
                                              __ATOMIC_ACQUIRE)) {
                flat_slots_[pos].val = offset;
                __atomic_store_n(&flat_slots_[pos].key, canon,
                                 __ATOMIC_RELEASE);
                ++local_inserted;
                break;
              }
              cur = expected;
            }
            if (cur == kBusyKey) {
              int spins = 0;
              while ((cur = __atomic_load_n(&flat_slots_[pos].key,
                                            __ATOMIC_ACQUIRE)) == kBusyKey) {
                if (++spins >= 64) {
                  std::this_thread::yield();
                  spins = 0;
                }
              }
            }
            if (cur == canon) {
              __atomic_fetch_or(&flat_slots_[pos].val, 1ULL << 63,
                                __ATOMIC_RELAXED);
              break;
            }
            pos = (pos + 1) & flat_mask_;
          }
        }
      }
      unique_inserted += local_inserted;
    }

    flat_size_ = unique_inserted;

    // Build compact L2-resident 1-word blocked 2-bit Bloom filter (1 cache line per probe).
    uint64_t bloom_words =
        NextPow2(std::max<uint64_t>(unique_inserted / 4ULL, 8192ULL));
    if (bloom_words > (1ULL << 18)) bloom_words = 1ULL << 18;  // cap at 2 MiB
    bloom_.assign(bloom_words, 0ULL);
    bloom_mask_ = bloom_words - 1ULL;
    for (uint64_t pos = 0; pos < cap; ++pos) {
      uint64_t sk = flat_slots_[pos].key;
      if (sk != kEmptyKey && (flat_slots_[pos].val >> 63) == 0) {
        uint64_t bh = sk * 0x9E3779B97F4A7C15ULL;
        uint64_t widx = (bh >> 12) & bloom_mask_;
        uint64_t bmask =
            (1ULL << (bh & 63ULL)) | (1ULL << ((bh >> 6) & 63ULL));
        bloom_[widx] |= bmask;
      }
    }

    xinfo("Number of contigs: {}, index size: {}\n", refseq_.seq_count(),
          flat_size_);
    return;
  }

  use_flat_index_ = false;
  flat_slots_.clear();
  index_.clear();
  index_.reserve(n_kmers);
  SpinLock mapper_lock;

#pragma omp parallel for
  for (size_t i = 0; i < sz; ++i) {
    TKmer key;
    auto contig_view = refseq_.GetSeqView(i);
    for (int j = 0, len = contig_view.length(); j + seed_kmer_size <= len;
         j += sparsity) {
      auto ptr_and_offset = contig_view.raw_address(j);
      key.InitFromPtr(ptr_and_offset.first, ptr_and_offset.second,
                      seed_kmer_size);
      auto kmer = key.unique_format(seed_kmer_size);
      auto offset = EncodeContigOffset(contig_view.id(), j, key != kmer);
      std::lock_guard<SpinLock> lk(mapper_lock);
      auto res = index_.emplace(kmer, offset);
      if (!res.second) {
        res.first->second |= 1ULL << 63;
      }
    }
  }

  xinfo("Number of contigs: {}, index size: {}\n", refseq_.seq_count(),
        index_.size());
}

int32_t HashMapper::Match(const SeqPackage::SeqView &seq_view, int query_from,
                          int query_to, size_t contig_id, int ref_from,
                          int ref_to, bool strand) const {
  auto query_ptr_and_offset = seq_view.raw_address();
  const uint32_t *query_first_word = query_ptr_and_offset.first;
  int query_shift = query_ptr_and_offset.second;

  auto contig_view = refseq_.GetSeqView(contig_id);
  auto ref_ptr_and_offset = contig_view.raw_address();
  const uint32_t *ref_first_word = ref_ptr_and_offset.first;
  int ref_shift = ref_ptr_and_offset.second;

  int match_len = query_to - query_from + 1;
  int threshold = lround(similarity_ * match_len);

  for (int i = query_from; i <= query_to; i += 16) {
    int len = std::min(16, query_to - i + 1);
    uint32_t qw = GetWord(query_first_word, query_shift, i, len, 0);
    int ref_i = strand == 0 ? ref_from + i - query_from
                            : ref_to - (i + len - 1 - query_from);
    uint32_t rw = GetWord(ref_first_word, ref_shift, ref_i, len, strand);

    match_len -= Mismatch(qw, rw);

    if (match_len < threshold) {
      return 0;
    }
  }

  return match_len;
}

MappingRecord HashMapper::TryMap(const SeqPackage::SeqView &seq_view) const {
  if (use_flat_index_) {
    return TryMapFlat(seq_view);
  }
  return TryMapGeneric(seq_view);
}

MappingRecord HashMapper::TryMapFlat(const SeqPackage::SeqView &seq_view) const {
  MappingRecord bad_record;
  bad_record.valid = false;

  int len = static_cast<int>(seq_view.length());
  if (len < seed_kmer_size_ || len < 50) return bad_record;

  static const int kArraySize = 3;
  std::array<MappingRecord, kArraySize> mapping_records;
  int n_mapping_records = 0;
  std::unique_ptr<std::vector<MappingRecord>> v_mapping_records;

  auto ptr_and_offset = seq_view.raw_address();
  const uint32_t *words = ptr_and_offset.first;
  uint32_t base_off = ptr_and_offset.second;

  const int k = seed_kmer_size_;
  const uint64_t k_mask = (1ULL << (k * 2)) - 1ULL;
  const int rev_shift = (k - 1) * 2;

  uint64_t kf = ExtractKmer64(words, base_off, k);
  uint64_t kr = ReverseComplement64(kf, k);

  const MegahitSeedSlot *slots = flat_slots_.data();
  const uint64_t mask = flat_mask_;
  const uint64_t *bloom = bloom_.data();
  const uint64_t bmask = bloom_mask_;
  const uint64_t query_id = static_cast<uint64_t>(seq_view.id());

  for (int i = k - 1; i < len; ++i) {
    if (i >= k) {
      uint32_t idx = base_off + i;
      uint8_t ch = (words[idx >> 4] >> ((15 - (idx & 15)) * 2)) & 3u;
      kf = ((kf << 2) | ch) & k_mask;
      kr = (kr >> 2) | (static_cast<uint64_t>(3u - ch) << rev_shift);
    }

    uint8_t query_strand = (kf <= kr) ? 0 : 1;
    uint64_t canon = query_strand == 0 ? kf : kr;

    uint64_t bh = canon * 0x9E3779B97F4A7C15ULL;
    uint64_t bm = (1ULL << (bh & 63ULL)) | (1ULL << ((bh >> 6) & 63ULL));
    if ((bloom[(bh >> 12) & bmask] & bm) != bm) continue;

    uint64_t pos = HashSeed64(canon) & mask;
    uint64_t val = 0;
    bool found = false;
    while (true) {
      uint64_t sk = slots[pos].key;
      if (sk == kEmptyKey) break;
      if (sk == canon) {
        val = slots[pos].val;
        found = ((val >> 63) == 0);
        break;
      }
      pos = (pos + 1) & mask;
    }

    if (!found) continue;

    uint32_t contig_id, contig_offset;
    uint8_t contig_strand;
    DecodeContigOffset(val, contig_id, contig_offset, contig_strand);

    int32_t contig_len = static_cast<int32_t>(refseq_.seq_length(contig_id));
    assert(static_cast<int32_t>(contig_offset) < contig_len);

    uint8_t mapping_strand = contig_strand ^ query_strand;
    int32_t contig_from = mapping_strand == 0
                              ? static_cast<int32_t>(contig_offset) - (i - k + 1)
                              : static_cast<int32_t>(contig_offset) - (len - 1 - i);
    int32_t contig_to = mapping_strand == 0
                            ? static_cast<int32_t>(contig_offset) + k - 1 + len - 1 - i
                            : static_cast<int32_t>(contig_offset) + i;
    if (contig_from < 0) contig_from = 0;
    if (contig_to > contig_len - 1) contig_to = contig_len - 1;

    if (contig_to - contig_from + 1 < len &&
        contig_to - contig_from + 1 < min_mapped_len_) {
      continue;
    }

    int32_t query_from = mapping_strand == 0
                             ? i - (k - 1) - (static_cast<int32_t>(contig_offset) - contig_from)
                             : i - (contig_to - static_cast<int32_t>(contig_offset));
    int32_t query_to = mapping_strand == 0
                           ? i - (k - 1) + (contig_to - static_cast<int32_t>(contig_offset))
                           : i + (static_cast<int32_t>(contig_offset) - contig_from);

    MappingRecord rec{contig_id, contig_from, contig_to, query_id,
                      query_from, query_to, 0, mapping_strand, true};
    auto end = mapping_records.begin() + n_mapping_records;
    if (std::find(mapping_records.begin(), end, rec) == end) {
      if (n_mapping_records < kArraySize) {
        mapping_records[n_mapping_records++] = rec;
      } else {
        if (!v_mapping_records) {
          v_mapping_records.reset(new std::vector<MappingRecord>(1, rec));
        } else {
          v_mapping_records->push_back(rec);
        }
      }
    }
  }

  if (n_mapping_records == 0) return bad_record;

  MappingRecord *best = &bad_record;
  int32_t max_match = 0;

#define CHECK_BEST_UNIQ(rec)                                              \
  do {                                                                    \
    int32_t match_bases =                                                 \
        Match(seq_view, rec.query_from, rec.query_to, rec.contig_id,      \
              rec.contig_from, rec.contig_to, rec.strand);                \
    if (match_bases == max_match) {                                       \
      best = &bad_record;                                                 \
    } else if (match_bases > max_match) {                                 \
      max_match = match_bases;                                            \
      int32_t mismatch = rec.query_to - rec.query_from + 1 - match_bases; \
      rec.mismatch = mismatch;                                            \
      best = &rec;                                                        \
    }                                                                     \
  } while (0)

  if (v_mapping_records) {
    if (v_mapping_records->size() > 1) {
      std::sort(v_mapping_records->begin(), v_mapping_records->end());
      v_mapping_records->resize(
          std::unique(v_mapping_records->begin(), v_mapping_records->end()) -
          v_mapping_records->begin());
    }
    for (auto &rec : *v_mapping_records) {
      CHECK_BEST_UNIQ(rec);
    }
  }

  for (int i = 0; i < n_mapping_records; ++i) {
    CHECK_BEST_UNIQ(mapping_records[i]);
  }

#undef CHECK_BEST_UNIQ

  return *best;
}

MappingRecord HashMapper::TryMapGeneric(const SeqPackage::SeqView &seq_view) const {
  MappingRecord bad_record;
  bad_record.valid = false;

  int len = seq_view.length();
  if (len < seed_kmer_size_ || len < 50) return bad_record;

  static const int kArraySize = 3;
  std::array<MappingRecord, kArraySize> mapping_records;
  int n_mapping_records = 0;
  std::unique_ptr<std::vector<MappingRecord>> v_mapping_records;

  auto ptr_and_offset = seq_view.raw_address();
  TKmer kmer_f(ptr_and_offset.first, ptr_and_offset.second, seed_kmer_size_);
  TKmer kmer_r = kmer_f;
  kmer_r.ReverseComplement(seed_kmer_size_);

  for (int i = seed_kmer_size_ - 1; i < len; ++i) {
    if (i >= seed_kmer_size_) {
      uint8_t ch = seq_view.base_at(i);
      kmer_f.ShiftAppend(ch, seed_kmer_size_);
      kmer_r.ShiftPreappend(3 - ch, seed_kmer_size_);
    }

    uint8_t query_strand = kmer_f.cmp(kmer_r, seed_kmer_size_) <= 0 ? 0 : 1;

    auto iter = index_.find(query_strand == 0 ? kmer_f : kmer_r);

    if (iter == index_.end() || (iter->second >> 63) != 0) {
      continue;
    }

    uint32_t contig_id, contig_offset;
    uint8_t contig_strand;
    DecodeContigOffset(iter->second, contig_id, contig_offset, contig_strand);

    auto contig_view = refseq_.GetSeqView(contig_id);
    assert(contig_offset < contig_view.length());

    uint8_t mapping_strand = contig_strand ^ query_strand;
    int32_t contig_from = mapping_strand == 0
                              ? contig_offset - (i - seed_kmer_size_ + 1)
                              : contig_offset - (len - 1 - i);
    int32_t contig_to = mapping_strand == 0
                            ? contig_offset + seed_kmer_size_ - 1 + len - 1 - i
                            : contig_offset + i;
    contig_from = std::max(contig_from, 0);
    contig_to =
        std::min(static_cast<int32_t>(contig_view.length() - 1), contig_to);

    if (contig_to - contig_from + 1 < len &&
        contig_to - contig_from + 1 < min_mapped_len_) {
      continue;
    }

    int32_t query_from = mapping_strand == 0 ? i - (seed_kmer_size_ - 1) -
                                                   (contig_offset - contig_from)
                                             : i - (contig_to - contig_offset);
    int32_t query_to = mapping_strand == 0 ? i - (seed_kmer_size_ - 1) +
                                                 (contig_to - contig_offset)
                                           : i + (contig_offset - contig_from);

    auto rec = MappingRecord{contig_id,  contig_from,
                             contig_to,  static_cast<uint64_t>(seq_view.id()),
                             query_from, query_to,
                             0,          mapping_strand,
                             true};
    auto end = mapping_records.begin() + n_mapping_records;
    if (std::find(mapping_records.begin(), end, rec) == end) {
      if (n_mapping_records < kArraySize) {
        mapping_records[n_mapping_records] = rec;
        n_mapping_records++;
      } else {
        if (v_mapping_records.get() == nullptr) {
          v_mapping_records.reset(new std::vector<MappingRecord>(1, rec));
        } else {
          v_mapping_records->push_back(rec);
        }
      }
    }
  }

  if (n_mapping_records == 0) return bad_record;

  MappingRecord *best = &bad_record;
  int32_t max_match = 0;

#define CHECK_BEST_UNIQ(rec)                                              \
  do {                                                                    \
    int32_t match_bases =                                                 \
        Match(seq_view, rec.query_from, rec.query_to, rec.contig_id,      \
              rec.contig_from, rec.contig_to, rec.strand);                \
    if (match_bases == max_match) {                                       \
      best = &bad_record;                                                 \
    } else if (match_bases > max_match) {                                 \
      max_match = match_bases;                                            \
      int32_t mismatch = rec.query_to - rec.query_from + 1 - match_bases; \
      rec.mismatch = mismatch;                                            \
      best = &rec;                                                        \
    }                                                                     \
  } while (0)

  if (v_mapping_records.get() != nullptr) {
    if (v_mapping_records->size() > 1) {
      std::sort(v_mapping_records->begin(), v_mapping_records->end());
      v_mapping_records->resize(
          std::unique(v_mapping_records->begin(), v_mapping_records->end()) -
          v_mapping_records->begin());
    }

    for (auto &rec : *v_mapping_records) {
      CHECK_BEST_UNIQ(rec);
    }
  }

  for (int i = 0; i < n_mapping_records; ++i) {
    auto &rec = mapping_records[i];
    CHECK_BEST_UNIQ(rec);
  }

#undef CHECK_BEST_UNIQ

  return *best;
}
