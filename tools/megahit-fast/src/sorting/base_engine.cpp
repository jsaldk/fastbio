//
// Created by vout on 6/23/19.
//

#include "base_engine.h"
#include <omp.h>
#include <cmath>

namespace {

/**
 * Try to fully use available memory to fit as much lv1 items as possible
 */
static std::pair<int64_t, int64_t> AdjustItemNumbers(int64_t mem_avail,
                                                     int64_t bytes_per_lv2_item,
                                                     int64_t min_lv1_items,
                                                     int64_t min_lv2_items,
                                                     int64_t max_lv2_items) {
  int64_t num_lv1_items = 0;
  int64_t num_lv2_items = max_lv2_items;
  min_lv1_items = std::max(min_lv1_items, min_lv2_items);

  if (mem_avail < min_lv1_items * BaseSequenceSortingEngine::kLv1BytePerItem +
                      min_lv2_items * bytes_per_lv2_item) {
    xfatal("Failed to adjust items number to fit in {} bytes\n", mem_avail);
  }

  while (num_lv1_items < num_lv2_items || num_lv1_items < min_lv1_items ||
         num_lv2_items < min_lv2_items) {
    num_lv2_items = std::max(static_cast<int64_t>(lround(num_lv2_items * 0.95)),
                             min_lv2_items);
    num_lv1_items = (mem_avail - bytes_per_lv2_item * num_lv2_items) /
                    BaseSequenceSortingEngine::kLv1BytePerItem;
    if (num_lv2_items == min_lv2_items && num_lv1_items < min_lv1_items) {
      xfatal("No enough memory during item adjustment. Impossible!\n");
    }
  }

  // --- adjust num_lv2_items to fit more lv1 item ---
  while (num_lv2_items * 4 > num_lv1_items) {
    if (num_lv2_items * 0.95 >= min_lv2_items) {
      num_lv2_items *= 0.95;
      num_lv1_items = (mem_avail - bytes_per_lv2_item * num_lv2_items) /
                      BaseSequenceSortingEngine::kLv1BytePerItem;
    } else {
      break;
    }
  }

  return {num_lv1_items, num_lv2_items};
}
}  // namespace

void BaseSequenceSortingEngine::AdjustMemory() {
  int64_t max_bucket_size =
      *std::max_element(bucket_sizes_.begin(), bucket_sizes_.end());
  int64_t total_bucket_size = 0;
  int num_non_empty = 0;
  for (unsigned i = 0; i < kNumBuckets; ++i) {
    total_bucket_size += bucket_sizes_[i];
    if (bucket_sizes_[i] > 0) {
      num_non_empty++;
    }
  }

  int64_t est_lv2_items =
      std::max(3 * total_bucket_size / std::max(1, num_non_empty) * n_threads_,
               max_bucket_size);

  int64_t mem_remained = host_mem_ - meta_.memory_for_data;
  const int64_t min_lv1_items = std::max(
      static_cast<int64_t>(total_bucket_size / (kMaxLv1ScanTime - 0.5)),
      max_bucket_size);
  const int64_t lv2_bytes_per_item = meta_.words_per_lv2 * sizeof(uint32_t);
  std::pair<int64_t, int64_t> n_items;

  auto min_memory_required = meta_.memory_for_data +
                             min_lv1_items * kLv1BytePerItem +
                             max_bucket_size * +lv2_bytes_per_item;
  xinfo("Minimum memory required: {} bytes\n", min_memory_required);

  if (min_memory_required > host_mem_) {
    xwarn(
        "Memory available in less than memory required ({} < {}), "
        "still trying to perform sorting\n",
        host_mem_, min_memory_required);
    mem_remained = min_memory_required - meta_.memory_for_data;
  }

  if (mem_flag_ == 1) {
    // auto set memory: allow adaptive reduction of Lv1 scan passes up to 512 MiB
    // when ample RAM is available, while strictly staying within host_mem_.
    int64_t default_lv1 = total_bucket_size / (kDefaultLv1ScanTime - 0.5);
    int64_t cap_bytes =
        std::min(mem_remained / 4, static_cast<int64_t>(512LL * 1024 * 1024));
    int64_t adaptive_lv1 =
        std::max(default_lv1, cap_bytes / static_cast<int64_t>(kLv1BytePerItem));
    int64_t est_lv1_items = std::min(total_bucket_size, adaptive_lv1);
    est_lv1_items = std::max(est_lv1_items, max_bucket_size);
    int64_t mem_needed =
        est_lv1_items * kLv1BytePerItem + est_lv2_items * lv2_bytes_per_item;
    if (mem_needed > mem_remained) {
      n_items =
          AdjustItemNumbers(mem_remained, lv2_bytes_per_item, min_lv1_items,
                            max_bucket_size, est_lv2_items);
    } else {
      n_items = {est_lv1_items, est_lv2_items};
    }
  } else if (mem_flag_ == 0) {
    // min memory
    int64_t est_lv1_items = total_bucket_size / (kMaxLv1ScanTime - 0.5);
    est_lv1_items = std::max(est_lv1_items, max_bucket_size);
    int64_t mem_needed =
        est_lv1_items * kLv1BytePerItem + est_lv2_items * lv2_bytes_per_item;

    if (mem_needed > mem_remained) {
      n_items =
          AdjustItemNumbers(mem_remained, lv2_bytes_per_item, min_lv1_items,
                            max_bucket_size, est_lv2_items);
    } else {
      n_items = AdjustItemNumbers(mem_needed, lv2_bytes_per_item, min_lv1_items,
                                  max_bucket_size, est_lv2_items);
    }
  } else {
    // use all
    n_items = AdjustItemNumbers(mem_remained, lv2_bytes_per_item, min_lv1_items,
                                max_bucket_size, est_lv2_items);
  }

  if (n_items.first < min_lv1_items) {
    xfatal("No enough memory");
  }

  if (n_items.first > total_bucket_size) {
    n_items.first = total_bucket_size;
  }

  auto words_required = n_items.first + n_items.second * meta_.words_per_lv2;
  lv1_offsets_.reserve(words_required);
  lv1_offsets_.resize(words_required);
  substr_sort_ = SelectSortingFunc(
      meta_.words_per_lv2 - meta_.aux_words_per_lv2, meta_.aux_words_per_lv2);

  xinfo("Lv1 items: {}, Lv2 items: {}\n", n_items.first, n_items.second);
  xinfo("Memory of derived class: {}, Memory for Lv1+Lv2: {}\n",
        meta_.memory_for_data, words_required * kLv1BytePerItem);
}

void BaseSequenceSortingEngine::Run() {
  cuda_api_ = megahit_cuda::AcquireCuda(device_mode_, "sort");
  SimpleTimer lv0_timer;
  // read input & prepare
  lv0_timer.reset();
  lv0_timer.start();
  xinfo("Preparing data...\n");

  meta_ = Initialize();

  lv0_timer.stop();
  xinfo("Preparing data... Done. Time elapsed: {.4}\n", lv0_timer.elapsed());
  lv0_timer.reset();
  lv0_timer.start();
  xinfo("Preparing partitions and calculating bucket sizes...\n");

  // prepare rp bp and op
  Lv0PrepareThreadPartition();
  // calc bucket size
  Lv0CalcBucketSizeLaunchMt();
  Lv0ReorderBuckets();
  AdjustMemory();
  lv0_timer.stop();
  xinfo(
      "Preparing partitions and calculating bucket sizes... Done. Time "
      "elapsed: {.4}\n",
      lv0_timer.elapsed());

  lv0_timer.reset();
  lv0_timer.start();
  xinfo("Start main loop...\n");
  int lv1_iteration = 0;
  lv1_start_bucket_ = 0;

  while (lv1_start_bucket_ < kNumBuckets) {
    SimpleTimer lv1_timer;
    lv1_iteration++;
    // --- finds the bucket range for this iteration ---
    lv1_end_bucket_ = Lv1FindEndBuckets(lv1_start_bucket_);
    assert(lv1_start_bucket_ < lv1_end_bucket_);

    lv1_timer.reset();
    lv1_timer.start();
    xinfo("Lv1 scanning from bucket {} to {}\n", lv1_start_bucket_,
          lv1_end_bucket_);

    // --- scan to fill offset ---
    Lv1FillOffsetsLaunchMt();

    lv1_timer.stop();
    xinfo("Lv1 scanning done. Large diff: {}. Time elapsed: {.4}\n",
          lv1_special_offsets_.size(), lv1_timer.elapsed());
    lv1_timer.reset();
    lv1_timer.start();
    Lv1FetchAndSortLaunchMt();
    lv1_timer.stop();
    xinfo("Lv1 fetching & sorting done. Time elapsed: {.4}\n",
          lv1_timer.elapsed());
    lv1_start_bucket_ = lv1_end_bucket_;
  }

  lv0_timer.stop();
  xinfo("Main loop done. Time elapsed: {.4}\n", lv0_timer.elapsed());
  lv0_timer.reset();
  lv0_timer.start();
  xinfo("Postprocessing...\n");
  Lv0Postprocess();
  lv0_timer.stop();
  xinfo("Postprocess done. Time elapsed: {.4}\n", lv0_timer.elapsed());
}

void BaseSequenceSortingEngine::Lv0PrepareThreadPartition() {
  thread_meta_.resize(n_threads_);
  for (unsigned t = 0; t < n_threads_; ++t) {
    ThreadMeta &meta = thread_meta_[t];
    // distribute reads to partitions
    int64_t average = meta_.num_sequences / n_threads_;
    meta.seq_from = t * average;
    meta.seq_to = t < n_threads_ - 1 ? (t + 1) * average : meta_.num_sequences;
    meta.offset_base = meta.seq_from < meta_.num_sequences ?
        Lv0EncodeDiffBase(meta.seq_from) : std::numeric_limits<int64_t>::max();
  }

  for (unsigned i = 0; i < kNumBuckets; ++i) {
    bucket_real_id[i] = i;
    bucket_rank_[i] = i;
  }
}

void BaseSequenceSortingEngine::Lv0ReorderBuckets() {
  std::vector<std::pair<int64_t, int>> size_and_id(kNumBuckets);

  for (unsigned i = 0; i < kNumBuckets; ++i) {
    size_and_id[i] = std::make_pair(bucket_sizes_[i], i);
  }

  std::sort(size_and_id.rbegin(), size_and_id.rend());

  for (unsigned i = 0; i < kNumBuckets; ++i) {
    bucket_sizes_[i] = size_and_id[i].first;
    bucket_real_id[i] = size_and_id[i].second;
    bucket_rank_[size_and_id[i].second] = i;
  }

  for (unsigned tid = 0; tid < n_threads_; ++tid) {
    auto old_bucket_sizes = thread_meta_[tid].bucket_sizes;
    for (unsigned i = 0; i < kNumBuckets; ++i) {
      thread_meta_[tid].bucket_sizes[i] = old_bucket_sizes[bucket_real_id[i]];
    }
  }
}

unsigned BaseSequenceSortingEngine::Lv1FindEndBuckets(unsigned start_bucket) {
  unsigned end_bucket = start_bucket;
  unsigned used_threads = 0;
  int64_t num_lv2 = 0;
  lv1_num_items_ = 0;

  cur_lv1_buckets_.resize(kNumBuckets);
  std::fill(cur_lv1_buckets_.begin(), cur_lv1_buckets_.end(), false);

  while (end_bucket < kNumBuckets) {
    if (used_threads < n_threads_) {
      num_lv2 += bucket_sizes_[end_bucket];
      ++used_threads;
    }

    if (num_lv2 * meta_.words_per_lv2 + lv1_num_items_ +
            bucket_sizes_[end_bucket] >
        static_cast<int64_t>(lv1_offsets_.size())) {
      return end_bucket;
    }

    lv1_num_items_ += bucket_sizes_[end_bucket];
    cur_lv1_buckets_[bucket_real_id[end_bucket]] = true;
    ++end_bucket;
  }

  return kNumBuckets;
}

void BaseSequenceSortingEngine::Lv1ComputeThreadBegin() {
  // set the bucket begin for the first thread
  thread_meta_[0].bucket_begin[lv1_start_bucket_] = 0;
  for (unsigned b = lv1_start_bucket_ + 1; b < lv1_end_bucket_; ++b) {
    thread_meta_[0].bucket_begin[b] = thread_meta_[0].bucket_begin[b - 1] +
                                      bucket_sizes_[b - 1];  // accumulate
  }

  // then for the remaining threads
  for (unsigned t = 1; t < n_threads_; ++t) {
    auto &current_thread_begin = thread_meta_[t].bucket_begin;
    auto &prev_thread_begin = thread_meta_[t - 1].bucket_begin;
    auto &prev_thread_sizes = thread_meta_[t - 1].bucket_sizes;
    for (unsigned b = lv1_start_bucket_; b < lv1_end_bucket_; ++b) {
      current_thread_begin[b] = prev_thread_begin[b] + prev_thread_sizes[b];
    }
  }
}

void BaseSequenceSortingEngine::Lv0CalcBucketSizeLaunchMt() {
#pragma omp parallel for
  for (unsigned t = 0; t < n_threads_; ++t) {
    auto &thread_meta = thread_meta_[t];
    Lv0CalcBucketSize(thread_meta.seq_from, thread_meta.seq_to,
                      &thread_meta.bucket_sizes);
  }
  std::fill(bucket_sizes_.begin(), bucket_sizes_.end(), 0);

  for (unsigned t = 0; t < n_threads_; ++t) {
    for (unsigned b = 0; b < kNumBuckets; ++b) {
      bucket_sizes_[b] += thread_meta_[t].bucket_sizes[b];
    }
  }
}

void BaseSequenceSortingEngine::Lv1FetchAndSortLaunchMt() {
  omp_set_num_threads(n_threads_);

  if (cuda_api_ != nullptr && meta_.words_per_lv2 == 4 &&
      meta_.aux_words_per_lv2 == 2) {
    int64_t total_items = 0;
    for (unsigned b = lv1_start_bucket_; b < lv1_end_bucket_; ++b) {
      total_items += bucket_sizes_[b];
    }
    if (total_items >= 262144) {
      const int64_t kMaxBatchItems = 8000000;
      std::vector<uint32_t> batch_raw;
      std::vector<uint64_t> keys;
      std::vector<uint64_t> vals;
      MegahitGpuStats total_st = {0, 0, 0, 0, 0};
      bool gpu_ok = true;
      unsigned b_cur = lv1_start_bucket_;

      while (b_cur < lv1_end_bucket_ && gpu_ok) {
        unsigned b_begin = b_cur;
        int64_t batch_n = 0;
        std::vector<int64_t> bucket_offsets;
        std::vector<std::pair<unsigned, int64_t>> real_id_sizes;

        while (b_cur < lv1_end_bucket_) {
          int64_t sz = bucket_sizes_[b_cur];
          if (sz == 0) {
            ++b_cur;
            continue;
          }
          if (batch_n > 0 && batch_n + sz > kMaxBatchItems) {
            break;
          }
          bucket_offsets.push_back(batch_n);
          real_id_sizes.push_back({bucket_real_id[b_cur], sz});
          batch_n += sz;
          ++b_cur;
        }
        unsigned b_end = b_cur;
        if (batch_n == 0) continue;

        batch_raw.resize(static_cast<size_t>(batch_n) * 4);
        keys.resize(static_cast<size_t>(batch_n));
        vals.resize(static_cast<size_t>(batch_n));

        std::vector<unsigned> active_buckets;
        active_buckets.reserve(bucket_offsets.size());
        for (unsigned b = b_begin; b < b_end; ++b) {
          if (bucket_sizes_[b] > 0) active_buckets.push_back(b);
        }

#pragma omp parallel for schedule(dynamic)
        for (size_t idx = 0; idx < active_buckets.size(); ++idx) {
          unsigned b = active_buckets[idx];
          int64_t off = bucket_offsets[idx];
          int64_t cnt = bucket_sizes_[b];
          OffsetFetcher fetcher(this, b, b + 1);
          Lv2ExtractSubString(fetcher, batch_raw.begin() + off * 4);
          const uint32_t *src = batch_raw.data() + off * 4;
          for (int64_t j = 0; j < cnt; ++j) {
            keys[off + j] = (static_cast<uint64_t>(src[j * 4]) << 32) |
                            static_cast<uint64_t>(src[j * 4 + 1]);
            vals[off + j] = (static_cast<uint64_t>(src[j * 4 + 2]) << 32) |
                            static_cast<uint64_t>(src[j * 4 + 3]);
          }
        }

        char err_buf[512] = {0};
        MegahitGpuStats batch_st = {0, 0, 0, 0, 0};
        int start_b = radix_start_byte_;
        if (start_b < 0 || start_b >= 8) start_b = 0;
        int rc = cuda_api_->radix_sort_u64_kv(
            keys.data(), vals.data(), static_cast<uint64_t>(batch_n), start_b,
            8 - start_b, &batch_st, err_buf, sizeof(err_buf));
        if (rc != 0) {
          if (device_mode_ == megahit_cuda::DeviceMode::kGpu) {
            xfatal("GPU radix sort failed in --device gpu mode: {s}\n",
                   err_buf[0] ? err_buf : "radix_sort_u64_kv error");
          }
          xwarn("CUDA fallback to CPU in Lv2 sort: {s}\n",
                err_buf[0] ? err_buf : "radix_sort_u64_kv error");
          gpu_ok = false;
          // Finish remaining buckets (starting from b_begin) on CPU below.
          b_cur = b_begin;
          break;
        }
        total_st.upload_ms += batch_st.upload_ms;
        total_st.kernel_ms += batch_st.kernel_ms;
        total_st.download_ms += batch_st.download_ms;
        total_st.items_processed += batch_st.items_processed;
        total_st.peak_vram_bytes =
            std::max(total_st.peak_vram_bytes, batch_st.peak_vram_bytes);

        // Unpack sorted (keys, vals) back to 4x uint32_t items in parallel.
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < batch_n; ++j) {
          uint64_t k = keys[j];
          uint64_t v = vals[j];
          uint32_t *dst = batch_raw.data() + j * 4;
          dst[0] = static_cast<uint32_t>(k >> 32);
          dst[1] = static_cast<uint32_t>(k & 0xFFFFFFFFULL);
          dst[2] = static_cast<uint32_t>(v >> 32);
          dst[3] = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
        }

        // After full 64-bit sort, items are grouped by ascending real_id.
        std::sort(real_id_sizes.begin(), real_id_sizes.end());
        std::vector<int64_t> slice_start(real_id_sizes.size());
        int64_t acc = 0;
        for (size_t k = 0; k < real_id_sizes.size(); ++k) {
          slice_start[k] = acc;
          acc += real_id_sizes[k].second;
        }
        assert(acc == batch_n);

#pragma omp parallel for schedule(dynamic)
        for (size_t k = 0; k < real_id_sizes.size(); ++k) {
          Lv2Postprocess(slice_start[k],
                         slice_start[k] + real_id_sizes[k].second,
                         omp_get_thread_num(), batch_raw.data());
        }
      }

      if (gpu_ok) {
        megahit_cuda::LogGpuStats("sort:radix_u64_kv", total_st);
        return;
      }

      // Partial fallback: process [b_cur, lv1_end_bucket_) on CPU.
      Lv2ThreadStatus thread_status{};
      thread_status.thread_offset.resize(n_threads_, -1);
      thread_status.rank.resize(n_threads_, 0);
#pragma omp parallel for schedule(dynamic)
      for (auto i = b_cur; i < lv1_end_bucket_; ++i) {
        Lv2Sort(&thread_status, i, omp_get_thread_num());
      }
      return;
    }
  }

  Lv2ThreadStatus thread_status{};
  thread_status.thread_offset.resize(n_threads_, -1);
  thread_status.rank.resize(n_threads_, 0);
#pragma omp parallel for schedule(dynamic)
  for (auto i = lv1_start_bucket_; i < lv1_end_bucket_; ++i) {
    Lv2Sort(&thread_status, i, omp_get_thread_num());
  }
}

void BaseSequenceSortingEngine::Lv2Sort(
    BaseSequenceSortingEngine::Lv2ThreadStatus *thread_status, unsigned b,
    int tid) {
  if (thread_status->thread_offset[tid] == -1) {
    std::lock_guard<std::mutex> lk(thread_status->mutex);
    thread_status->thread_offset[tid] = thread_status->acc;
    thread_status->acc += bucket_sizes_[b];
    thread_status->rank[tid] = thread_status->seen;
    thread_status->seen++;
  }

  if (bucket_sizes_[b] == 0) {
    return;
  }

  size_t offset =
      lv1_num_items_ + thread_status->thread_offset[tid] * meta_.words_per_lv2;
  auto substr_ptr = lv1_offsets_.data() + offset;
  auto fetcher = OffsetFetcher(this, b, b + 1);
  Lv2ExtractSubString(fetcher, lv1_offsets_.begin() + offset);
  substr_sort_(substr_ptr, bucket_sizes_[b]);
  Lv2Postprocess(0, bucket_sizes_[b], tid, substr_ptr);
}

void BaseSequenceSortingEngine::Lv1FillOffsetsLaunchMt() {
  lv1_special_offsets_.clear();
  Lv1ComputeThreadBegin();

#pragma omp parallel for
  for (unsigned t = 0; t < n_threads_; ++t) {
    OffsetFiller filler(this, lv1_start_bucket_, lv1_end_bucket_,
                        thread_meta_[t]);
    Lv1FillOffsets(filler, thread_meta_[t].seq_from, thread_meta_[t].seq_to);
  }
}
