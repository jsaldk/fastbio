/*
 *  MEGAHIT-fast CUDA Kernels (compiled to fatbin/PTX, loaded via Driver API)
 *  Copyright (C) 2026 fastbio contributors (derived from MEGAHIT v1.2.9)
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

#include <math.h>
#include <stdint.h>

#define MEGAHIT_SEED_EMPTY_KEY 0xFFFFFFFFFFFFFFFFULL

struct MegahitSeedSlot {
  uint64_t key;
  uint64_t val;
};

struct MegahitGpuMapResult {
  uint32_t contig_id;
  int32_t contig_from;
  int32_t contig_to;
  int32_t query_from;
  int32_t query_to;
  uint32_t mismatch;
  uint8_t strand;
  uint8_t valid;
  uint16_t pad;
};

__device__ __forceinline__ uint64_t hash_seed64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ uint32_t revcomp32(uint32_t x) {
  uint32_t r = __brev(x);
  r = ((r & 0x55555555U) << 1) | ((r & 0xAAAAAAAAU) >> 1);
  return ~r;
}

__device__ __forceinline__ uint64_t revcomp64_k(uint64_t v, int k) {
  uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
  uint32_t hi = static_cast<uint32_t>(v >> 32);
  uint64_t rc = (static_cast<uint64_t>(revcomp32(lo)) << 32) |
                static_cast<uint64_t>(revcomp32(hi));
  return rc >> (64 - k * 2);
}

__device__ __forceinline__ uint8_t get_base_2bit(const uint32_t *words,
                                                 uint64_t base_idx) {
  return static_cast<uint8_t>(
      (words[base_idx >> 4] >> ((15u - (base_idx & 15u)) * 2u)) & 3u);
}

__device__ __forceinline__ uint64_t extract_kmer64(const uint32_t *words,
                                                   uint64_t base_offset,
                                                   int k) {
  const uint32_t *p = words + (base_offset >> 4);
  unsigned shift = static_cast<unsigned>(base_offset & 15ULL) << 1;
  uint64_t hi = static_cast<uint64_t>(p[0]) << 32;
  if (shift + static_cast<unsigned>(k * 2) > 32u) {
    hi |= static_cast<uint64_t>(p[1]);
  }
  uint64_t v = hi << shift;
  if (shift > 0u && shift + static_cast<unsigned>(k * 2) > 64u) {
    v |= static_cast<uint64_t>(p[2]) >> (32u - shift);
  }
  return v >> (64 - k * 2);
}

__device__ __forceinline__ uint32_t get_word_2bit(const uint32_t *words,
                                                  uint64_t seq_start_base,
                                                  int from, int len,
                                                  uint8_t strand) {
  uint64_t abs_pos = seq_start_base + static_cast<uint64_t>(from);
  uint64_t word_idx = abs_pos >> 4;
  int word_shift = static_cast<int>(abs_pos & 15ULL);
  uint32_t ret = words[word_idx] << (word_shift * 2);
  if (16 - word_shift < len) {
    ret |= words[word_idx + 1] >> ((16 - word_shift) * 2);
  }
  if (len < 16) {
    ret >>= (16 - len) * 2;
    ret <<= (16 - len) * 2;
  }
  if (strand == 1) {
    ret = revcomp32(ret);
    ret <<= (16 - len) * 2;
  }
  return ret;
}

__device__ __forceinline__ int mismatch_16(uint32_t x, uint32_t y) {
  x ^= y;
  x |= x >> 1;
  x &= 0x55555555U;
  return __popc(x);
}

__device__ __forceinline__ int32_t gpu_match(
    const uint32_t *read_words, uint64_t read_start, int query_from,
    int query_to, const uint32_t *ref_words, uint64_t ref_start, int ref_from,
    int ref_to, uint8_t strand, double similarity) {
  int match_len = query_to - query_from + 1;
  int threshold = static_cast<int>(llround(similarity * static_cast<double>(match_len)));

  for (int i = query_from; i <= query_to; i += 16) {
    int chunk = query_to - i + 1;
    if (chunk > 16) chunk = 16;
    uint32_t qw = get_word_2bit(read_words, read_start, i, chunk, 0);
    int ref_i = (strand == 0) ? (ref_from + i - query_from)
                              : (ref_to - (i + chunk - 1 - query_from));
    uint32_t rw = get_word_2bit(ref_words, ref_start, ref_i, chunk, strand);
    match_len -= mismatch_16(qw, rw);
    if (match_len < threshold) {
      return 0;
    }
  }
  return match_len;
}

struct GpuCand {
  uint32_t contig_id;
  int32_t contig_from;
  int32_t contig_to;
  int32_t query_from;
  int32_t query_to;
  uint8_t strand;
};

extern "C" __global__ void k_map_reads(
    const MegahitSeedSlot *__restrict__ slots, uint64_t slot_mask,
    int32_t seed_k, int32_t min_mapped_len, double similarity,
    const uint32_t *__restrict__ ref_words,
    const uint64_t *__restrict__ contig_starts,
    const uint32_t *__restrict__ contig_lens,
    const uint32_t *__restrict__ read_words, uint64_t base_offset_in_words,
    uint32_t fixed_read_len, const uint64_t *__restrict__ read_starts,
    const uint32_t *__restrict__ read_lens, uint64_t num_reads,
    MegahitGpuMapResult *__restrict__ out_results) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= num_reads) return;

  MegahitGpuMapResult bad;
  bad.contig_id = 0;
  bad.contig_from = 0;
  bad.contig_to = 0;
  bad.query_from = 0;
  bad.query_to = 0;
  bad.mismatch = 0;
  bad.strand = 0;
  bad.valid = 0;
  bad.pad = 0;

  uint64_t r_start =
      (fixed_read_len > 0)
          ? (base_offset_in_words + tid * static_cast<uint64_t>(fixed_read_len))
          : read_starts[tid];
  int len = (fixed_read_len > 0) ? static_cast<int>(fixed_read_len)
                                 : static_cast<int>(read_lens[tid]);

  if (len < seed_k || len < 50) {
    out_results[tid] = bad;
    return;
  }

  const int k = seed_k;
  const uint64_t k_mask = (1ULL << (k * 2)) - 1ULL;
  const int rev_shift = (k - 1) * 2;

  uint64_t kf = extract_kmer64(read_words, r_start, k);
  uint64_t kr = revcomp64_k(kf, k);

  constexpr int kMaxCands = 16;
  GpuCand cands[kMaxCands];
  int n_cands = 0;
  bool overflow = false;

  for (int i = k - 1; i < len; ++i) {
    if (i >= k) {
      uint8_t ch = get_base_2bit(read_words, r_start + static_cast<uint64_t>(i));
      kf = ((kf << 2) | static_cast<uint64_t>(ch)) & k_mask;
      kr = (kr >> 2) | (static_cast<uint64_t>(3u - ch) << rev_shift);
    }

    uint8_t query_strand = (kf <= kr) ? 0u : 1u;
    uint64_t canon = (query_strand == 0u) ? kf : kr;

    uint64_t pos = hash_seed64(canon) & slot_mask;
    uint64_t val = 0;
    bool found = false;
    while (true) {
      uint64_t sk = slots[pos].key;
      if (sk == MEGAHIT_SEED_EMPTY_KEY) break;
      if (sk == canon) {
        val = slots[pos].val;
        found = ((val >> 63) == 0ULL);
        break;
      }
      pos = (pos + 1ULL) & slot_mask;
    }

    if (!found) continue;

    uint32_t contig_id = static_cast<uint32_t>(val >> 32);
    int32_t contig_offset = static_cast<int32_t>((val & 0xFFFFFFFFULL) >> 1);
    uint8_t contig_strand = static_cast<uint8_t>(val & 1ULL);
    int32_t contig_len = static_cast<int32_t>(contig_lens[contig_id]);

    uint8_t mapping_strand = contig_strand ^ query_strand;
    int32_t contig_from = (mapping_strand == 0u)
                              ? (contig_offset - (i - k + 1))
                              : (contig_offset - (len - 1 - i));
    int32_t contig_to = (mapping_strand == 0u)
                            ? (contig_offset + k - 1 + len - 1 - i)
                            : (contig_offset + i);
    if (contig_from < 0) contig_from = 0;
    if (contig_to > contig_len - 1) contig_to = contig_len - 1;

    if (contig_to - contig_from + 1 < len &&
        contig_to - contig_from + 1 < min_mapped_len) {
      continue;
    }

    int32_t query_from = (mapping_strand == 0u)
                             ? (i - (k - 1) - (contig_offset - contig_from))
                             : (i - (contig_to - contig_offset));
    int32_t query_to = (mapping_strand == 0u)
                           ? (i - (k - 1) + (contig_to - contig_offset))
                           : (i + (contig_offset - contig_from));

    bool dup = false;
    for (int c = 0; c < n_cands; ++c) {
      if (cands[c].contig_id == contig_id &&
          cands[c].contig_from == contig_from &&
          cands[c].contig_to == contig_to &&
          cands[c].query_from == query_from &&
          cands[c].query_to == query_to &&
          cands[c].strand == mapping_strand) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      if (n_cands < kMaxCands) {
        cands[n_cands].contig_id = contig_id;
        cands[n_cands].contig_from = contig_from;
        cands[n_cands].contig_to = contig_to;
        cands[n_cands].query_from = query_from;
        cands[n_cands].query_to = query_to;
        cands[n_cands].strand = mapping_strand;
        ++n_cands;
      } else {
        overflow = true;
        break;
      }
    }
  }

  if (overflow) {
    bad.pad = 1;  // signal CPU fallback for this rare read
    out_results[tid] = bad;
    return;
  }

  if (n_cands == 0) {
    out_results[tid] = bad;
    return;
  }

  int best_idx = -1;
  int32_t max_match = 0;
  uint32_t best_mismatch = 0;

  for (int c = 0; c < n_cands; ++c) {
    int32_t mb = gpu_match(
        read_words, r_start, cands[c].query_from, cands[c].query_to, ref_words,
        contig_starts[cands[c].contig_id], cands[c].contig_from,
        cands[c].contig_to, cands[c].strand, similarity);
    if (mb == max_match) {
      best_idx = -1;
    } else if (mb > max_match) {
      max_match = mb;
      best_mismatch =
          static_cast<uint32_t>(cands[c].query_to - cands[c].query_from + 1 - mb);
      best_idx = c;
    }
  }

  if (best_idx < 0) {
    out_results[tid] = bad;
    return;
  }

  MegahitGpuMapResult res;
  res.contig_id = cands[best_idx].contig_id;
  res.contig_from = cands[best_idx].contig_from;
  res.contig_to = cands[best_idx].contig_to;
  res.query_from = cands[best_idx].query_from;
  res.query_to = cands[best_idx].query_to;
  res.mismatch = best_mismatch;
  res.strand = cands[best_idx].strand;
  res.valid = 1;
  res.pad = 0;
  out_results[tid] = res;
}

// =========================================================================
// Kernel 2: Multi-block stable 8-bit LSD Radix Sort for (uint64_t, uint64_t)
// =========================================================================
#define RADIX_BLOCK 256
#define RADIX_ROUNDS 8
#define RADIX_TILE (RADIX_BLOCK * RADIX_ROUNDS)

extern "C" __global__ void k_radix_hist(const uint64_t *__restrict__ keys,
                                        uint64_t n, int shift,
                                        uint32_t num_blocks,
                                        uint32_t *__restrict__ block_hists) {
  __shared__ uint32_t s_hist[256];
  uint32_t t = threadIdx.x;
  s_hist[t] = 0;
  __syncthreads();

  uint64_t tile_start = static_cast<uint64_t>(blockIdx.x) * RADIX_TILE;
#pragma unroll
  for (int r = 0; r < RADIX_ROUNDS; ++r) {
    uint64_t idx = tile_start + static_cast<uint64_t>(r) * RADIX_BLOCK + t;
    if (idx < n) {
      uint32_t d = static_cast<uint32_t>((keys[idx] >> shift) & 0xFFULL);
      atomicAdd(&s_hist[d], 1u);
    }
  }
  __syncthreads();
  block_hists[static_cast<uint64_t>(t) * num_blocks + blockIdx.x] = s_hist[t];
}

// 256 blocks (one per digit), 256 threads per block: exclusive prefix sum over
// all `num_blocks` entries for digit `blockIdx.x`, writing `digit_totals[digit]`.
extern "C" __global__ void k_radix_scan_blocks(
    uint32_t *__restrict__ block_hists, uint32_t num_blocks,
    uint32_t *__restrict__ digit_totals) {
  __shared__ uint32_t s_chunk[256];
  uint32_t d = blockIdx.x;
  uint32_t t = threadIdx.x;
  uint32_t *row = block_hists + static_cast<uint64_t>(d) * num_blocks;

  uint32_t chunk = (num_blocks + 255u) / 256u;
  uint32_t start = t * chunk;
  uint32_t end = start + chunk;
  if (end > num_blocks) end = num_blocks;

  uint32_t local_sum = 0;
  for (uint32_t i = start; i < end; ++i) {
    local_sum += row[i];
  }
  s_chunk[t] = local_sum;
  __syncthreads();

  // Hillis-Steele inclusive scan on 256 elements in shared memory.
  for (uint32_t offset = 1; offset < 256; offset <<= 1) {
    uint32_t val = (t >= offset) ? s_chunk[t - offset] : 0u;
    __syncthreads();
    s_chunk[t] += val;
    __syncthreads();
  }

  uint32_t base = (t == 0) ? 0u : s_chunk[t - 1];
  if (t == 255) {
    digit_totals[d] = s_chunk[255];
  }

  uint32_t running = base;
  for (uint32_t i = start; i < end; ++i) {
    uint32_t c = row[i];
    row[i] = running;
    running += c;
  }
}

// 1 block of 256 threads: exclusive prefix sum of digit_totals[0..255].
extern "C" __global__ void k_radix_scan_digits(
    const uint32_t *__restrict__ digit_totals,
    uint32_t *__restrict__ digit_bases) {
  __shared__ uint32_t s_tot[256];
  uint32_t t = threadIdx.x;
  s_tot[t] = digit_totals[t];
  __syncthreads();

  for (uint32_t offset = 1; offset < 256; offset <<= 1) {
    uint32_t val = (t >= offset) ? s_tot[t - offset] : 0u;
    __syncthreads();
    s_tot[t] += val;
    __syncthreads();
  }
  digit_bases[t] = (t == 0) ? 0u : s_tot[t - 1];
}

// Stable multi-block scatter using warp ballot rank (zero atomics).
extern "C" __global__ void k_radix_scatter(
    const uint64_t *__restrict__ keys_in, const uint64_t *__restrict__ vals_in,
    uint64_t *__restrict__ keys_out, uint64_t *__restrict__ vals_out,
    uint64_t n, int shift, uint32_t num_blocks,
    const uint32_t *__restrict__ block_offsets,
    const uint32_t *__restrict__ digit_bases) {
  __shared__ uint32_t s_base[256];
  __shared__ uint32_t s_warp_hist[8][256];

  uint32_t t = threadIdx.x;
  uint32_t w = t >> 5;
  uint32_t lane = t & 31u;

  s_base[t] = digit_bases[t] +
              block_offsets[static_cast<uint64_t>(t) * num_blocks + blockIdx.x];
#pragma unroll
  for (int ww = 0; ww < 8; ++ww) {
    s_warp_hist[ww][t] = 0u;
  }
  __syncthreads();

  uint64_t tile_start = static_cast<uint64_t>(blockIdx.x) * RADIX_TILE;
  const uint32_t lower_mask = (1u << lane) - 1u;

  for (int r = 0; r < RADIX_ROUNDS; ++r) {
    uint64_t idx = tile_start + static_cast<uint64_t>(r) * RADIX_BLOCK + t;
    bool valid = (idx < n);
    uint64_t key = valid ? keys_in[idx] : 0ULL;
    uint64_t val = valid ? vals_in[idx] : 0ULL;
    uint32_t digit =
        valid ? static_cast<uint32_t>((key >> shift) & 0xFFULL) : 0u;

    unsigned active_mask = __ballot_sync(0xFFFFFFFFu, valid);
    unsigned peer_mask = active_mask;
#pragma unroll
    for (int bit = 0; bit < 8; ++bit) {
      unsigned b = (digit >> bit) & 1u;
      unsigned m = __ballot_sync(0xFFFFFFFFu, b);
      peer_mask &= b ? m : ~m;
    }

    unsigned warp_rank = __popc(peer_mask & lower_mask);
    unsigned warp_cnt = __popc(peer_mask);

    if (valid && warp_rank == 0u) {
      s_warp_hist[w][digit] = warp_cnt;
    }
    __syncthreads();

    uint32_t acc = 0u;
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) {
      uint32_t c = s_warp_hist[ww][t];
      s_warp_hist[ww][t] = acc;
      acc += c;
    }
    uint32_t round_digit_total = acc;
    __syncthreads();

    if (valid) {
      uint32_t dst = s_base[digit] + s_warp_hist[w][digit] + warp_rank;
      keys_out[dst] = key;
      vals_out[dst] = val;
    }
    __syncthreads();

    s_base[t] += round_digit_total;
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) {
      s_warp_hist[ww][t] = 0u;
    }
    __syncthreads();
  }
}

// =========================================================================
// Kernel 3: Iterate Flank Prefix Prefilter
// =========================================================================
__device__ __forceinline__ bool probe_prefix64(
    const uint64_t *__restrict__ slots, uint64_t mask, uint64_t pre) {
  uint64_t pos = hash_seed64(pre) & mask;
  while (true) {
    uint64_t k = slots[pos];
    if (k == MEGAHIT_SEED_EMPTY_KEY) return false;
    if (k == pre) return true;
    pos = (pos + 1ULL) & mask;
  }
}

extern "C" __global__ void k_iterate_filter(
    const uint64_t *__restrict__ prefix_slots, uint64_t slot_mask,
    uint32_t prefix_len, uint32_t k_plus_1, uint32_t min_read_len,
    const uint32_t *__restrict__ read_words, uint64_t base_offset_in_words,
    uint32_t fixed_read_len, const uint64_t *__restrict__ read_starts,
    const uint32_t *__restrict__ read_lens, uint64_t num_reads,
    uint8_t *__restrict__ out_hits) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= num_reads) return;

  uint64_t r_start =
      (fixed_read_len > 0)
          ? (base_offset_in_words + tid * static_cast<uint64_t>(fixed_read_len))
          : read_starts[tid];
  uint32_t len = (fixed_read_len > 0) ? fixed_read_len : read_lens[tid];

  if (len < min_read_len) {
    out_hits[tid] = 0;
    return;
  }

  const uint64_t pre_mask = (1ULL << (prefix_len * 2u)) - 1ULL;
  const uint32_t rev_shift = (prefix_len - 1u) * 2u;

  uint64_t fwd_pre =
      extract_kmer64(read_words, r_start, static_cast<int>(prefix_len));
  uint64_t rev_tail =
      extract_kmer64(read_words, r_start + (k_plus_1 - prefix_len),
                     static_cast<int>(prefix_len));
  uint64_t rev_pre = revcomp64_k(rev_tail, static_cast<int>(prefix_len));

  uint32_t pos = 0;
  while (true) {
    if (probe_prefix64(prefix_slots, slot_mask, fwd_pre) ||
        probe_prefix64(prefix_slots, slot_mask, rev_pre)) {
      out_hits[tid] = 1;
      return;
    }
    ++pos;
    if (pos + k_plus_1 > len) break;
    uint8_t cf = get_base_2bit(read_words, r_start + pos + prefix_len - 1u);
    uint8_t cr = get_base_2bit(read_words, r_start + pos + k_plus_1 - 1u);
    fwd_pre = ((fwd_pre << 2) | static_cast<uint64_t>(cf)) & pre_mask;
    rev_pre = (rev_pre >> 2) | (static_cast<uint64_t>(3u ^ cr) << rev_shift);
  }
  out_hits[tid] = 0;
}

// =========================================================================
// Kernel 4: Exact 2-Pass Blocked-Bloom + Open-Addressed Solid (k+1)-mer Counter
// =========================================================================
struct MegahitCountSlot {
  unsigned long long key;  // MEGAHIT_SEED_EMPTY_KEY = empty
  uint32_t count;          // low 16 bits = count; bit30 = !has_in; bit31 = !has_out
  uint32_t pn;             // 4 bits each: prev[0..3] in [0..15], next[0..3] in [16..31]
};

__device__ __forceinline__ uint64_t extract_msb64_gpu(const uint32_t *words,
                                                      uint64_t base_offset,
                                                      uint32_t len) {
  const uint32_t *p = words + (base_offset >> 4);
  unsigned shift = static_cast<unsigned>(base_offset & 15ULL) << 1;
  uint64_t hi = static_cast<uint64_t>(p[0]) << 32;
  if (shift + len * 2u > 32u) {
    hi |= static_cast<uint64_t>(p[1]);
  }
  uint64_t w = hi << shift;
  if (shift > 0u && shift + len * 2u > 64u) {
    w |= static_cast<uint64_t>(p[2]) >> (32u - shift);
  }
  uint64_t mask = (len == 32u) ? ~0ULL : (~0ULL << ((32u - len) * 2u));
  return w & mask;
}

__device__ __forceinline__ uint64_t revcomp_msb64_gpu(uint64_t edge,
                                                      uint32_t len) {
  uint32_t lo = static_cast<uint32_t>(edge & 0xFFFFFFFFULL);
  uint32_t hi = static_cast<uint32_t>(edge >> 32);
  uint64_t rc = (static_cast<uint64_t>(revcomp32(lo)) << 32) |
                static_cast<uint64_t>(revcomp32(hi));
  return (len == 32u) ? rc : (rc << ((32u - len) * 2u));
}

extern "C" __global__ void k_count_bloom(
    const uint32_t *__restrict__ read_words, uint32_t fixed_read_len,
    const uint64_t *__restrict__ read_starts,
    const uint32_t *__restrict__ read_lens, uint64_t num_reads, uint32_t k,
    uint32_t bloom_word_mask, uint32_t *__restrict__ bloom1,
    uint32_t *__restrict__ bloom2, unsigned long long *__restrict__ d_total_kmers) {
  __shared__ unsigned long long s_block_kmers;
  if (threadIdx.x == 0) s_block_kmers = 0ULL;
  __syncthreads();

  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint32_t L = k + 1u;
  unsigned long long my_kmers = 0ULL;

  if (tid < num_reads) {
    uint64_t r_start =
        (fixed_read_len > 0u)
            ? (tid * static_cast<uint64_t>(fixed_read_len))
            : read_starts[tid];
    uint32_t len = (fixed_read_len > 0u) ? fixed_read_len : read_lens[tid];

    if (len >= L) {
      my_kmers = static_cast<unsigned long long>(len - L + 1u);
      const uint32_t tail_shift = (32u - L) * 2u;
      const uint64_t mask = (L == 32u) ? ~0ULL : (~0ULL << tail_shift);
      uint64_t edge = extract_msb64_gpu(read_words, r_start, L);
      uint64_t rev_edge = revcomp_msb64_gpu(edge, L);

      uint32_t last_off = k;
      while (true) {
        uint64_t canon = (rev_edge < edge) ? rev_edge : edge;
        uint64_t h = hash_seed64(canon);
        uint32_t w = static_cast<uint32_t>(h >> 10) & bloom_word_mask;
        uint32_t m = (1u << (static_cast<uint32_t>(h) & 31u)) |
                     (1u << (static_cast<uint32_t>(h >> 5) & 31u));
        if ((bloom1[w] & m) == m) {
          if ((bloom2[w] & m) != m) atomicOr(&bloom2[w], m);
        } else {
          uint32_t old = atomicOr(&bloom1[w], m);
          if ((old & m) == m) {
            if ((bloom2[w] & m) != m) atomicOr(&bloom2[w], m);
          }
        }
        if (++last_off >= len) break;
        uint8_t c = get_base_2bit(read_words, r_start + last_off);
        edge = (edge << 2) | (static_cast<uint64_t>(c) << tail_shift);
        rev_edge =
            ((rev_edge >> 2) | (static_cast<uint64_t>(3u - c) << 62)) & mask;
      }
    }
  }

  if (my_kmers > 0ULL) atomicAdd(&s_block_kmers, my_kmers);
  __syncthreads();
  if (threadIdx.x == 0 && s_block_kmers > 0ULL) {
    atomicAdd(d_total_kmers, s_block_kmers);
  }
}

extern "C" __global__ void k_count_insert(
    const uint32_t *__restrict__ read_words, uint32_t fixed_read_len,
    const uint64_t *__restrict__ read_starts,
    const uint32_t *__restrict__ read_lens, uint64_t num_reads, uint32_t k,
    uint32_t solid_threshold, uint32_t bloom_word_mask,
    const uint32_t *__restrict__ bloom2, MegahitCountSlot *__restrict__ table,
    uint64_t table_mask, uint32_t *__restrict__ d_overflow) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= num_reads) return;

  const uint32_t L = k + 1u;
  uint64_t r_start =
      (fixed_read_len > 0u) ? (tid * static_cast<uint64_t>(fixed_read_len))
                            : read_starts[tid];
  uint32_t len = (fixed_read_len > 0u) ? fixed_read_len : read_lens[tid];
  if (len < L) return;

  const uint32_t tail_shift = (32u - L) * 2u;
  const uint64_t mask = (L == 32u) ? ~0ULL : (~0ULL << tail_shift);
  uint64_t edge = extract_msb64_gpu(read_words, r_start, L);
  uint64_t rev_edge = revcomp_msb64_gpu(edge, L);

  uint32_t off = 0u;
  uint8_t raw_prev = 4u;
  while (true) {
    uint8_t raw_next =
        (off + L < len) ? get_base_2bit(read_words, r_start + off + L) : 4u;
    uint8_t strand = (rev_edge < edge) ? 1u : 0u;
    uint64_t canon = (strand == 1u) ? rev_edge : edge;

    uint64_t h = hash_seed64(canon);
    uint32_t w = static_cast<uint32_t>(h >> 10) & bloom_word_mask;
    uint32_t m = (1u << (static_cast<uint32_t>(h) & 31u)) |
                 (1u << (static_cast<uint32_t>(h >> 5) & 31u));

    if ((bloom2[w] & m) == m) {
      const unsigned long long stored_key =
          static_cast<unsigned long long>(~canon);
      uint64_t pos = h & table_mask;
      bool found = false;
      for (int probe = 0; probe < 512; ++probe) {
        unsigned long long cur_k = table[pos].key;
        if (cur_k == stored_key) {
          found = true;
          break;
        }
        if (cur_k == 0ULL) {
          unsigned long long old = atomicCAS(&table[pos].key, 0ULL, stored_key);
          if (old == 0ULL || old == stored_key) {
            found = true;
            break;
          }
        }
        pos = (pos + 1ULL) & table_mask;
      }
      if (!found) {
        atomicExch(d_overflow, 1u);
        return;
      }

      if (table[pos].count < 65535u) {
        atomicAdd(&table[pos].count, 1u);
      }

      uint32_t prev_b, next_b;
      if (strand == 0u) {
        prev_b = raw_prev;
        next_b = raw_next;
      } else {
        prev_b = (raw_next == 4u) ? 4u : (3u - raw_next);
        next_b = (raw_prev == 4u) ? 4u : (3u - raw_prev);
      }
      if (prev_b < 4u || next_b < 4u) {
        uint32_t p_sh = prev_b * 4u;
        uint32_t n_sh = 16u + next_b * 4u;
        uint32_t cur_pn = table[pos].pn;
        while (true) {
          uint32_t add = 0u;
          if (prev_b < 4u && ((cur_pn >> p_sh) & 15u) < solid_threshold) {
            add += (1u << p_sh);
          }
          if (next_b < 4u && ((cur_pn >> n_sh) & 15u) < solid_threshold) {
            add += (1u << n_sh);
          }
          if (add == 0u) break;
          uint32_t old_pn = atomicCAS(&table[pos].pn, cur_pn, cur_pn + add);
          if (old_pn == cur_pn) break;
          cur_pn = old_pn;
        }
      }
    }

    if (off + L >= len) break;
    raw_prev = get_base_2bit(read_words, r_start + off);
    ++off;
    edge = (edge << 2) | (static_cast<uint64_t>(raw_next) << tail_shift);
    rev_edge =
        ((rev_edge >> 2) | (static_cast<uint64_t>(3u - raw_next) << 62)) & mask;
  }
}

extern "C" __global__ void k_count_compact(
    MegahitCountSlot *__restrict__ table, uint64_t table_cap,
    uint32_t solid_threshold, uint64_t max_solid,
    uint64_t *__restrict__ out_solid_keys,
    uint16_t *__restrict__ out_solid_counts,
    unsigned long long *__restrict__ d_num_solid,
    uint32_t *__restrict__ d_overflow,
    uint32_t *__restrict__ d_tip_bloom, uint32_t tip_bloom_mask) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= table_cap || *d_overflow != 0u) return;

  unsigned long long k = table[tid].key;
  if (k == 0ULL) return;

  uint32_t cnt = table[tid].count;
  if (cnt < solid_threshold) {
    table[tid].count = 0u;
    return;
  }
  if (cnt > 65535u) cnt = 65535u;

  uint32_t pn = table[tid].pn;
  bool has_in = ((pn & 15u) >= solid_threshold) ||
                (((pn >> 4) & 15u) >= solid_threshold) ||
                (((pn >> 8) & 15u) >= solid_threshold) ||
                (((pn >> 12) & 15u) >= solid_threshold);
  bool has_out = (((pn >> 16) & 15u) >= solid_threshold) ||
                 (((pn >> 20) & 15u) >= solid_threshold) ||
                 (((pn >> 24) & 15u) >= solid_threshold) ||
                 (((pn >> 28) & 15u) >= solid_threshold);

  uint32_t flags = cnt;
  if (!has_in) flags |= (1u << 30);
  if (!has_out) flags |= (1u << 31);
  table[tid].count = flags;

  uint64_t canon = ~static_cast<uint64_t>(k);
  if (flags & 0xC0000000u) {
    uint64_t h = hash_seed64(canon);
    uint32_t tw = static_cast<uint32_t>(h >> 10) & tip_bloom_mask;
    uint32_t tm = (1u << (static_cast<uint32_t>(h) & 31u)) |
                  (1u << (static_cast<uint32_t>(h >> 5) & 31u));
    atomicOr(&d_tip_bloom[tw], tm);
  }

  unsigned long long idx = atomicAdd(d_num_solid, 1ULL);
  if (idx < max_solid) {
    out_solid_keys[idx] = canon;
    out_solid_counts[idx] = static_cast<uint16_t>(cnt);
  } else {
    atomicExch(d_overflow, 1u);
  }
}

extern "C" __global__ void k_count_tips(
    const uint32_t *__restrict__ read_words, uint32_t fixed_read_len,
    const uint64_t *__restrict__ read_starts,
    const uint32_t *__restrict__ read_lens, uint64_t num_reads, uint32_t k,
    uint32_t tip_bloom_mask, const uint32_t *__restrict__ tip_bloom,
    const MegahitCountSlot *__restrict__ table, uint64_t table_mask,
    uint32_t *__restrict__ out_first_0_out,
    uint32_t *__restrict__ out_last_0_in_p1,
    const uint32_t *__restrict__ d_overflow) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= num_reads || *d_overflow != 0u) return;

  uint32_t my_first = 0xFFFFFFFFu;
  uint32_t my_last_p1 = 0u;

  const uint32_t L = k + 1u;
  uint64_t r_start =
      (fixed_read_len > 0u) ? (tid * static_cast<uint64_t>(fixed_read_len))
                            : read_starts[tid];
  uint32_t len = (fixed_read_len > 0u) ? fixed_read_len : read_lens[tid];

  if (len >= L) {
    const uint32_t tail_shift = (32u - L) * 2u;
    const uint64_t mask = (L == 32u) ? ~0ULL : (~0ULL << tail_shift);
    uint64_t edge = extract_msb64_gpu(read_words, r_start, L);
    uint64_t rev_edge = revcomp_msb64_gpu(edge, L);

    uint32_t off = 0u;
    while (true) {
      uint8_t strand = (rev_edge < edge) ? 1u : 0u;
      uint64_t canon = (strand == 1u) ? rev_edge : edge;
      uint64_t h = hash_seed64(canon);
      uint32_t tw = static_cast<uint32_t>(h >> 10) & tip_bloom_mask;
      uint32_t tm = (1u << (static_cast<uint32_t>(h) & 31u)) |
                    (1u << (static_cast<uint32_t>(h >> 5) & 31u));
      if ((tip_bloom[tw] & tm) == tm) {
        const unsigned long long stored_key =
            static_cast<unsigned long long>(~canon);
        uint64_t pos = h & table_mask;
        for (int probe = 0; probe < 512; ++probe) {
          unsigned long long cur_k = table[pos].key;
          if (cur_k == stored_key) {
            uint32_t flags = table[pos].count;
            if (flags & 0xC0000000u) {
              if (flags & (1u << 30)) {  // !has_in
                if (strand == 0u) {
                  if (off + 1u > my_last_p1) my_last_p1 = off + 1u;
                } else {
                  if (off + 1u < my_first) my_first = off + 1u;
                }
              }
              if (flags & (1u << 31)) {  // !has_out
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
          pos = (pos + 1ULL) & table_mask;
        }
      }

      if (off + L >= len) break;
      uint8_t c = get_base_2bit(read_words, r_start + off + L);
      ++off;
      edge = (edge << 2) | (static_cast<uint64_t>(c) << tail_shift);
      rev_edge =
          ((rev_edge >> 2) | (static_cast<uint64_t>(3u - c) << 62)) & mask;
    }
  }

  out_first_0_out[tid] = my_first;
  out_last_0_in_p1[tid] = my_last_p1;
}
