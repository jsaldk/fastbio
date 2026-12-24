// Clean-room CUDA 13 / CUDA 12 GPU backend for bowtie1-fast.
// Mirrors CPU bidirectional pigeonhole FM-index alignment with 100% deterministic parity.

#include "../include/bowtie1_fast_cuda.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

#ifndef BWT1_CUDA_FLAVOR_STR
#define BWT1_CUDA_FLAVOR_STR "cu13"
#endif

namespace {

static constexpr uint32_t MAX_GPU_READ = 256;
static constexpr uint32_t DIRECT_VERIFY_THRESH = 2;
static constexpr int      BT_STACK_CAP = 192;
static constexpr int      PE_ANCHOR_CAP = 32;

struct DevFmHalf {
    uint32_t bwt_len;
    uint32_t off_rate;
    uint32_t off_mask;
    uint32_t fchr[5];
    const Bwt1CudaFmBlock *blocks;
    const uint32_t *sa_samples;
    uint32_t fast_k;
    const uint32_t *fast_lo;
    const uint32_t *fast_hi;
};

struct DevIndex {
    uint32_t len;
    DevFmHalf fwd;
    DevFmHalf rev;
    const uint8_t *ref_packed;
    const Bwt1CudaRStart *rstarts;
    const uint32_t *frag_lens;
    uint32_t n_frag;
    const uint32_t *plen;
    uint32_t n_pat;
};

struct GpuPool {
    // Index allocations
    Bwt1CudaFmBlock *d_fwd_blocks = nullptr;
    uint32_t *d_fwd_sa = nullptr;
    uint32_t *d_fwd_lo = nullptr;
    uint32_t *d_fwd_hi = nullptr;
    Bwt1CudaFmBlock *d_rev_blocks = nullptr;
    uint32_t *d_rev_sa = nullptr;
    uint32_t *d_rev_lo = nullptr;
    uint32_t *d_rev_hi = nullptr;
    uint8_t *d_ref_packed = nullptr;
    Bwt1CudaRStart *d_rstarts = nullptr;
    uint32_t *d_frag_lens = nullptr;
    uint32_t *d_plen = nullptr;
    DevIndex h_idx{};
    bool index_loaded = false;

    // Reusable batch buffers
    uint32_t *d_seqs1 = nullptr;   size_t cap_seqs1 = 0;
    uint8_t  *d_seq1_b = nullptr;  size_t cap_seq1_b = 0;
    uint8_t  *d_quals1 = nullptr;  size_t cap_quals1 = 0;
    uint32_t *d_off1 = nullptr;    size_t cap_off1 = 0;
    uint32_t *d_len1 = nullptr;    size_t cap_len1 = 0;

    uint8_t  *d_seqs2 = nullptr;   size_t cap_seqs2 = 0;
    uint8_t  *d_quals2 = nullptr;  size_t cap_quals2 = 0;
    uint32_t *d_off2 = nullptr;    size_t cap_off2 = 0;
    uint32_t *d_len2 = nullptr;    size_t cap_len2 = 0;

    Bwt1CudaHit *d_hits = nullptr;         size_t cap_hits = 0;
    Bwt1CudaPairHit *d_pairs = nullptr;    size_t cap_pairs = 0;
    int32_t *d_counts = nullptr;           size_t cap_counts = 0;

    template <typename T>
    static bool ensure(T **p, size_t *cap, size_t need) {
        if (need == 0) need = 1;
        if (*cap >= need && *p != nullptr) return true;
        if (*p) { cudaFree(*p); *p = nullptr; *cap = 0; }
        if (cudaMalloc((void **)p, need * sizeof(T)) != cudaSuccess) return false;
        *cap = need;
        return true;
    }

    void free_index() {
        if (d_fwd_blocks) cudaFree(d_fwd_blocks);
        if (d_fwd_sa) cudaFree(d_fwd_sa);
        if (d_fwd_lo) cudaFree(d_fwd_lo);
        if (d_fwd_hi) cudaFree(d_fwd_hi);
        if (d_rev_blocks) cudaFree(d_rev_blocks);
        if (d_rev_sa) cudaFree(d_rev_sa);
        if (d_rev_lo) cudaFree(d_rev_lo);
        if (d_rev_hi) cudaFree(d_rev_hi);
        if (d_ref_packed) cudaFree(d_ref_packed);
        if (d_rstarts) cudaFree(d_rstarts);
        if (d_frag_lens) cudaFree(d_frag_lens);
        if (d_plen) cudaFree(d_plen);
        d_fwd_blocks = nullptr; d_fwd_sa = nullptr; d_fwd_lo = nullptr; d_fwd_hi = nullptr;
        d_rev_blocks = nullptr; d_rev_sa = nullptr; d_rev_lo = nullptr; d_rev_hi = nullptr;
        d_ref_packed = nullptr; d_rstarts = nullptr; d_frag_lens = nullptr; d_plen = nullptr;
        index_loaded = false;
    }

    void free_all() {
        free_index();
        if (d_seqs1) cudaFree(d_seqs1);
        if (d_seq1_b) cudaFree(d_seq1_b);
        if (d_quals1) cudaFree(d_quals1);
        if (d_off1) cudaFree(d_off1);
        if (d_len1) cudaFree(d_len1);
        if (d_seqs2) cudaFree(d_seqs2);
        if (d_quals2) cudaFree(d_quals2);
        if (d_off2) cudaFree(d_off2);
        if (d_len2) cudaFree(d_len2);
        if (d_hits) cudaFree(d_hits);
        if (d_pairs) cudaFree(d_pairs);
        if (d_counts) cudaFree(d_counts);
        *this = GpuPool{};
    }
};

static GpuPool g_pool;

// ==================== DEVICE FM-INDEX PRIMITIVES ====================

__device__ __forceinline__ uint8_t dev_encode_base(uint8_t ch) {
    uint8_t u = ch & 0xDFu;
    if (u == 'A') return 0u;
    if (u == 'C') return 1u;
    if (u == 'G') return 2u;
    if (u == 'T') return 3u;
    return 4u;
}

__device__ __forceinline__ uint8_t dev_ref_base(const uint8_t *packed, uint32_t pos) {
    return (packed[pos >> 2] >> ((pos & 3u) << 1)) & 3u;
}

__device__ __forceinline__ uint32_t dev_occ(const DevFmHalf &fm, uint32_t row, uint8_t c) {
    const Bwt1CudaFmBlock &blk = fm.blocks[row >> 7];
    uint32_t off = row & 127u;
    uint32_t base = blk.occ[c];
    if (off == 0u) return base;
    uint64_t m0 = (c & 1u) ? blk.b0[0] : ~blk.b0[0];
    uint64_t m1 = (c & 2u) ? blk.b1[0] : ~blk.b1[0];
    uint64_t hit0 = m0 & m1 & blk.valid[0];
    if (off <= 64u) {
        uint64_t mask0 = (off == 64u) ? ~0ull : ((1ull << off) - 1ull);
        return base + (uint32_t)__popcll(hit0 & mask0);
    }
    uint32_t n0 = (uint32_t)__popcll(hit0);
    uint64_t m0_1 = (c & 1u) ? blk.b0[1] : ~blk.b0[1];
    uint64_t m1_1 = (c & 2u) ? blk.b1[1] : ~blk.b1[1];
    uint64_t hit1 = m0_1 & m1_1 & blk.valid[1];
    uint64_t mask1 = (1ull << (off - 64u)) - 1ull;
    return base + n0 + (uint32_t)__popcll(hit1 & mask1);
}

__device__ __forceinline__ void dev_occ4(const DevFmHalf &fm, uint32_t row, uint32_t out[4]) {
    const Bwt1CudaFmBlock &blk = fm.blocks[row >> 7];
    uint32_t off = row & 127u;
    if (off == 0u) {
        out[0] = blk.occ[0]; out[1] = blk.occ[1];
        out[2] = blk.occ[2]; out[3] = blk.occ[3];
        return;
    }
    uint64_t mask0 = (off >= 64u) ? ~0ull : ((1ull << off) - 1ull);
    uint64_t v0 = blk.valid[0] & mask0;
    uint64_t b0_0 = blk.b0[0], b1_0 = blk.b1[0];
    uint32_t cA = (uint32_t)__popcll(~b0_0 & ~b1_0 & v0);
    uint32_t cC = (uint32_t)__popcll( b0_0 & ~b1_0 & v0);
    uint32_t cG = (uint32_t)__popcll(~b0_0 &  b1_0 & v0);
    uint32_t cT = (uint32_t)__popcll( b0_0 &  b1_0 & v0);
    if (off > 64u) {
        uint64_t mask1 = (1ull << (off - 64u)) - 1ull;
        uint64_t v1 = blk.valid[1] & mask1;
        uint64_t b0_1 = blk.b0[1], b1_1 = blk.b1[1];
        cA += (uint32_t)__popcll(~b0_1 & ~b1_1 & v1);
        cC += (uint32_t)__popcll( b0_1 & ~b1_1 & v1);
        cG += (uint32_t)__popcll(~b0_1 &  b1_1 & v1);
        cT += (uint32_t)__popcll( b0_1 &  b1_1 & v1);
    }
    out[0] = blk.occ[0] + cA;
    out[1] = blk.occ[1] + cC;
    out[2] = blk.occ[2] + cG;
    out[3] = blk.occ[3] + cT;
}

__device__ __forceinline__ uint32_t dev_locate(const DevFmHalf &fm, uint32_t row) {
    uint32_t steps = 0u;
    while ((row & fm.off_mask) != 0u) {
        const Bwt1CudaFmBlock &blk = fm.blocks[row >> 7];
        uint32_t off = row & 127u;
        uint32_t word = off >> 6;
        uint32_t bit = off & 63u;
        if (((blk.valid[word] >> bit) & 1ull) == 0ull) {
            return steps;
        }
        uint8_t c = (uint8_t)(((blk.b0[word] >> bit) & 1ull) | (((blk.b1[word] >> bit) & 1ull) << 1));
        row = fm.fchr[c] + dev_occ(fm, row, c);
        steps++;
    }
    return fm.sa_samples[row >> fm.off_rate] + steps;
}

__device__ __forceinline__ void dev_exact_range_fast(
    const DevFmHalf &fm, const uint8_t *pat, uint32_t m, uint32_t &out_lo, uint32_t &out_hi, uint32_t &out_mo)
{
    out_mo = 0u;
    if (m == 0u) { out_lo = 0u; out_hi = fm.bwt_len; return; }
    uint32_t k = fm.fast_k;
    uint32_t lo, hi, i;
    if (m >= k && k > 0u) {
        uint32_t code = 0u;
        uint32_t start = m - k;
        for (uint32_t j = start; j < m; ++j) {
            uint8_t b = pat[j];
            if (b >= 4u) { out_lo = 0u; out_hi = 0u; return; }
            code = (code << 2) | (uint32_t)b;
        }
        lo = fm.fast_lo[code];
        hi = fm.fast_hi[code];
        i = start;
    } else {
        lo = 0u;
        hi = fm.bwt_len;
        i = m;
    }
    while (i > 0u && lo < hi) {
        if (hi - lo == 1u && i > 14u) {
            out_lo = lo; out_hi = hi; out_mo = i;
            return;
        }
        i--;
        uint8_t c = pat[i];
        if (c >= 4u) { out_lo = 0u; out_hi = 0u; return; }
        uint32_t f = fm.fchr[c];
        lo = f + dev_occ(fm, lo, c);
        hi = f + dev_occ(fm, hi, c);
    }
    out_lo = lo;
    out_hi = hi;
}

__device__ __forceinline__ void dev_exact_range(
    const DevFmHalf &fm, const uint8_t *pat, uint32_t m, uint32_t &out_lo, uint32_t &out_hi)
{
    if (m == 0u) { out_lo = 0u; out_hi = fm.bwt_len; return; }
    uint32_t k = fm.fast_k;
    uint32_t lo, hi, i;
    if (m >= k && k > 0u) {
        uint32_t code = 0u;
        uint32_t start = m - k;
        for (uint32_t j = start; j < m; ++j) {
            uint8_t b = pat[j];
            if (b >= 4u) { out_lo = 0u; out_hi = 0u; return; }
            code = (code << 2) | (uint32_t)b;
        }
        lo = fm.fast_lo[code];
        hi = fm.fast_hi[code];
        i = start;
    } else {
        lo = 0u;
        hi = fm.bwt_len;
        i = m;
    }
    while (i > 0u && lo < hi) {
        i--;
        uint8_t c = pat[i];
        if (c >= 4u) { out_lo = 0u; out_hi = 0u; return; }
        uint32_t f = fm.fchr[c];
        lo = f + dev_occ(fm, lo, c);
        hi = f + dev_occ(fm, hi, c);
    }
    out_lo = lo;
    out_hi = hi;
}

__device__ __forceinline__ bool dev_joined_to_ref(
    const DevIndex &idx, uint32_t joined_off, uint32_t read_len, uint32_t &ref_idx, uint32_t &ref_off)
{
    if (idx.n_frag == 1u) {
        const Bwt1CudaRStart rs = idx.rstarts[0];
        if (joined_off < rs.joined_off) return false;
        uint32_t intra = joined_off - rs.joined_off;
        if (intra + read_len > idx.frag_lens[0]) return false;
        ref_idx = rs.ref_idx;
        ref_off = rs.ref_off + intra;
        return true;
    }
    uint32_t lo = 0u, hi = idx.n_frag;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (idx.rstarts[mid].joined_off <= joined_off) lo = mid + 1u;
        else hi = mid;
    }
    if (lo == 0u) return false;
    uint32_t fi = lo - 1u;
    const Bwt1CudaRStart rs = idx.rstarts[fi];
    uint32_t intra = joined_off - rs.joined_off;
    if (intra + read_len > idx.frag_lens[fi]) return false;
    ref_idx = rs.ref_idx;
    ref_off = rs.ref_off + intra;
    return true;
}

__device__ __forceinline__ bool dev_rev_to_fwd_joined(
    const DevIndex &idx, uint32_t rev_off, uint32_t match_len, uint32_t &fwd_joined)
{
    if (idx.n_frag == 1u) {
        const Bwt1CudaRStart rs = idx.rstarts[0];
        if (rev_off < rs.joined_off) return false;
        uint32_t intra = rev_off - rs.joined_off;
        uint32_t flen = idx.frag_lens[0];
        if (intra + match_len > flen) return false;
        fwd_joined = rs.joined_off + flen - intra - match_len;
        return true;
    }
    uint32_t lo = 0u, hi = idx.n_frag;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (idx.rstarts[mid].joined_off <= rev_off) lo = mid + 1u;
        else hi = mid;
    }
    if (lo == 0u) return false;
    uint32_t fi = lo - 1u;
    const Bwt1CudaRStart rs = idx.rstarts[fi];
    uint32_t intra = rev_off - rs.joined_off;
    uint32_t flen = idx.frag_lens[fi];
    if (intra + match_len > flen) return false;
    fwd_joined = rs.joined_off + flen - intra - match_len;
    return true;
}

__device__ __forceinline__ bool dev_ref_to_joined(
    const DevIndex &idx, uint32_t ref_idx, uint32_t ref_off, uint32_t len, uint32_t &joined_off)
{
    if (idx.n_frag == 1u) {
        const Bwt1CudaRStart rs = idx.rstarts[0];
        if (rs.ref_idx != ref_idx || ref_off < rs.ref_off) return false;
        uint32_t intra = ref_off - rs.ref_off;
        if (intra + len > idx.frag_lens[0]) return false;
        joined_off = rs.joined_off + intra;
        return true;
    }
    uint32_t lo = 0u, hi = idx.n_frag;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        const Bwt1CudaRStart rs = idx.rstarts[mid];
        if (rs.ref_idx < ref_idx || (rs.ref_idx == ref_idx && rs.ref_off <= ref_off)) lo = mid + 1u;
        else hi = mid;
    }
    if (lo == 0u) return false;
    uint32_t fi = lo - 1u;
    const Bwt1CudaRStart rs = idx.rstarts[fi];
    if (rs.ref_idx != ref_idx) return false;
    uint32_t intra = ref_off - rs.ref_off;
    if (intra + len > idx.frag_lens[fi]) return false;
    joined_off = rs.joined_off + intra;
    return true;
}

__device__ __forceinline__ bool dev_verify_and_push(
    const DevIndex &idx,
    uint32_t joined_off,
    const uint8_t *read_codes,
    const uint8_t *read_quals,
    uint32_t read_len,
    uint8_t is_rc,
    const Bwt1CudaAlignCfg &cfg,
    Bwt1CudaHit *hits,
    uint32_t &hit_cnt,
    uint32_t max_hits,
    bool &overflow)
{
    uint32_t ref_idx = 0u, ref_off = 0u;
    if (!dev_joined_to_ref(idx, joined_off, read_len, ref_idx, ref_off)) return true;

    // Deduplicate against already stored hits so repeated pigeonhole chunks don't waste slots!
    for (uint32_t k = 0u; k < hit_cnt; ++k) {
        if (hits[k].ref_idx == ref_idx && hits[k].ref_off == ref_off && hits[k].is_rc == is_rc) {
            return true;
        }
    }

    uint32_t seed_start, seed_end, max_sm, max_tm, max_qs;
    if (cfg.mode_v) {
        seed_start = 0u; seed_end = read_len;
        max_sm = cfg.max_mm; max_tm = cfg.max_mm; max_qs = 0xFFFFFFFFu;
    } else {
        uint32_t sl = (cfg.seed_len < read_len) ? cfg.seed_len : read_len;
        if (is_rc) { seed_start = read_len - sl; seed_end = read_len; }
        else       { seed_start = 0u; seed_end = sl; }
        max_sm = cfg.max_mm; max_tm = 0xFFFFFFFFu; max_qs = cfg.maq_err;
    }

    uint32_t sm = 0u, tm = 0u, qs = 0u;
    for (uint32_t i = 0u; i < read_len; ++i) {
        uint8_t rb = dev_ref_base(idx.ref_packed, joined_off + i);
        if (read_codes[i] != rb) {
            tm++;
            qs += (uint32_t)read_quals[i];
            if (i >= seed_start && i < seed_end) sm++;
            if (sm > max_sm || tm > max_tm || qs > max_qs) return true;
        }
    }

    if (hit_cnt >= max_hits) {
        overflow = true;
        return false;
    }
    Bwt1CudaHit h;
    h.ref_idx = ref_idx;
    h.ref_off = ref_off;
    h.joined_off = joined_off;
    h.is_rc = is_rc;
    h.seed_mms = (uint8_t)sm;
    h.total_mms = (uint8_t)tm;
    h._pad = 0;
    h.qual_sum = (uint16_t)(qs > 65535u ? 65535u : qs);
    h._pad2 = 0;
    hits[hit_cnt++] = h;
    return true;
}

struct BtFrame {
    uint32_t lo;
    uint32_t hi;
    uint16_t pos;
    uint8_t  rem_mm;
    uint8_t  min_mm;
};

__device__ __noinline__ void dev_bt_fwd(
    const DevIndex &idx,
    const uint8_t *pat,
    uint32_t seg_offset_in_read,
    uint32_t init_pos,
    uint32_t init_lo,
    uint32_t init_hi,
    uint32_t init_rem_mm,
    uint32_t init_min_mm,
    const uint8_t *read_codes,
    const uint8_t *read_quals,
    uint32_t read_len,
    uint8_t is_rc,
    const Bwt1CudaAlignCfg &cfg,
    Bwt1CudaHit *hits,
    uint32_t &hit_cnt,
    uint32_t max_hits,
    uint32_t &bts_left,
    bool &overflow)
{
    if (init_lo >= init_hi || overflow) return;
    BtFrame stack[BT_STACK_CAP];
    int sp = 0;
    stack[sp++] = {init_lo, init_hi, (uint16_t)init_pos, (uint8_t)init_rem_mm, (uint8_t)init_min_mm};

    while (sp > 0 && !overflow) {
        BtFrame fr = stack[--sp];
        if (fr.lo >= fr.hi) continue;
        if ((fr.hi - fr.lo <= DIRECT_VERIFY_THRESH && (fr.pos == 0 || fr.min_mm == 0)) || fr.pos == 0) {
            if (fr.pos == 0 && fr.min_mm > 0) continue;
            uint32_t delta = seg_offset_in_read + (uint32_t)fr.pos;
            for (uint32_t row = fr.lo; row < fr.hi; ++row) {
                uint32_t prev_cnt = hit_cnt;
                uint32_t sa = dev_locate(idx.fwd, row);
                if (sa >= delta) {
                    if (!dev_verify_and_push(idx, sa - delta, read_codes, read_quals, read_len,
                                             is_rc, cfg, hits, hit_cnt, max_hits, overflow)) {
                        return;
                    }
                    if (fr.pos == 0 && hit_cnt == prev_cnt && !cfg.report_all) {
                        if (bts_left == 0u) return;
                        bts_left--;
                    }
                }
            }
            continue;
        }
        if (fr.pos < fr.min_mm) continue;
        uint32_t next_pos = (uint32_t)fr.pos - 1u;
        uint8_t c = pat[next_pos];
        uint32_t o_lo[4], o_hi[4];
        dev_occ4(idx.fwd, fr.lo, o_lo);
        dev_occ4(idx.fwd, fr.hi, o_hi);

        // Push mismatches first (so exact match pops first — LIFO)
        if (fr.rem_mm > 0 && bts_left > 0) {
            for (int alt = 3; alt >= 0; --alt) {
                if ((uint8_t)alt == c) continue;
                uint32_t f = idx.fwd.fchr[alt];
                uint32_t nlo = f + o_lo[alt];
                uint32_t nhi = f + o_hi[alt];
                if (nlo < nhi) {
                    if (bts_left == 0) break;
                    bts_left--;
                    if (sp >= BT_STACK_CAP) { overflow = true; return; }
                    stack[sp++] = {
                        nlo, nhi, (uint16_t)next_pos,
                        (uint8_t)(fr.rem_mm - 1),
                        (uint8_t)(fr.min_mm > 0 ? fr.min_mm - 1 : 0)
                    };
                }
            }
        }
        if (c < 4u && next_pos >= fr.min_mm) {
            uint32_t f = idx.fwd.fchr[c];
            uint32_t nlo = f + o_lo[c];
            uint32_t nhi = f + o_hi[c];
            if (nlo < nhi) {
                if (sp >= BT_STACK_CAP) { overflow = true; return; }
                stack[sp++] = {nlo, nhi, (uint16_t)next_pos, fr.rem_mm, fr.min_mm};
            }
        }
    }
}

__device__ __noinline__ void dev_bt_rev(
    const DevIndex &idx,
    const uint8_t *rev_pat,
    uint32_t rev_pat_len,
    uint32_t fwd_sub_start,
    uint32_t init_pos,
    uint32_t init_lo,
    uint32_t init_hi,
    uint32_t init_rem_mm,
    uint32_t init_min_mm,
    const uint8_t *read_codes,
    const uint8_t *read_quals,
    uint32_t read_len,
    uint8_t is_rc,
    const Bwt1CudaAlignCfg &cfg,
    Bwt1CudaHit *hits,
    uint32_t &hit_cnt,
    uint32_t max_hits,
    uint32_t &bts_left,
    bool &overflow)
{
    if (init_lo >= init_hi || overflow) return;
    BtFrame stack[BT_STACK_CAP];
    int sp = 0;
    stack[sp++] = {init_lo, init_hi, (uint16_t)init_pos, (uint8_t)init_rem_mm, (uint8_t)init_min_mm};

    while (sp > 0 && !overflow) {
        BtFrame fr = stack[--sp];
        if (fr.lo >= fr.hi) continue;
        uint32_t matched_len = rev_pat_len - (uint32_t)fr.pos;
        if ((fr.hi - fr.lo <= DIRECT_VERIFY_THRESH && (fr.pos == 0 || fr.min_mm == 0)) || fr.pos == 0) {
            if (fr.pos == 0 && fr.min_mm > 0) continue;
            for (uint32_t row = fr.lo; row < fr.hi; ++row) {
                uint32_t prev_cnt = hit_cnt;
                uint32_t rev_sa = dev_locate(idx.rev, row);
                uint32_t fwd_sub_joined = 0u;
                if (dev_rev_to_fwd_joined(idx, rev_sa, matched_len, fwd_sub_joined)) {
                    if (fwd_sub_joined >= fwd_sub_start) {
                        if (!dev_verify_and_push(idx, fwd_sub_joined - fwd_sub_start,
                                                 read_codes, read_quals, read_len,
                                                 is_rc, cfg, hits, hit_cnt, max_hits, overflow)) {
                            return;
                        }
                        if (fr.pos == 0 && hit_cnt == prev_cnt && !cfg.report_all) {
                            if (bts_left == 0u) return;
                            bts_left--;
                        }
                    }
                }
            }
            continue;
        }
        if (fr.pos < fr.min_mm) continue;
        uint32_t next_pos = (uint32_t)fr.pos - 1u;
        uint8_t c = rev_pat[next_pos];
        uint32_t o_lo[4], o_hi[4];
        dev_occ4(idx.rev, fr.lo, o_lo);
        dev_occ4(idx.rev, fr.hi, o_hi);

        if (fr.rem_mm > 0 && bts_left > 0) {
            for (int alt = 3; alt >= 0; --alt) {
                if ((uint8_t)alt == c) continue;
                uint32_t f = idx.rev.fchr[alt];
                uint32_t nlo = f + o_lo[alt];
                uint32_t nhi = f + o_hi[alt];
                if (nlo < nhi) {
                    if (bts_left == 0) break;
                    bts_left--;
                    if (sp >= BT_STACK_CAP) { overflow = true; return; }
                    stack[sp++] = {
                        nlo, nhi, (uint16_t)next_pos,
                        (uint8_t)(fr.rem_mm - 1),
                        (uint8_t)(fr.min_mm > 0 ? fr.min_mm - 1 : 0)
                    };
                }
            }
        }
        if (c < 4u && next_pos >= fr.min_mm) {
            uint32_t f = idx.rev.fchr[c];
            uint32_t nlo = f + o_lo[c];
            uint32_t nhi = f + o_hi[c];
            if (nlo < nhi) {
                if (sp >= BT_STACK_CAP) { overflow = true; return; }
                stack[sp++] = {nlo, nhi, (uint16_t)next_pos, fr.rem_mm, fr.min_mm};
            }
        }
    }
}

__device__ __noinline__ void dev_search_1mm_fwd_half(
    const DevIndex &idx,
    const uint8_t *win,
    uint32_t win_start,
    uint32_t seg_start,
    uint32_t seg_end,
    uint32_t left_rem_mm,
    const uint8_t *read_codes,
    const uint8_t *read_quals,
    uint32_t read_len,
    uint8_t is_rc,
    const Bwt1CudaAlignCfg &cfg,
    Bwt1CudaHit *hits,
    uint32_t &hit_cnt,
    uint32_t max_hits,
    uint32_t &bts,
    bool &overflow)
{
    const DevFmHalf &fm = idx.fwd;
    const uint8_t *rpat = win + seg_start;
    uint32_t rlen = seg_end - seg_start;
    if (rlen == 0u || overflow) return;

    uint32_t amb_cnt = 0u, amb_pos = 0u;
    for (uint32_t i = 0u; i < rlen; ++i) {
        if (rpat[i] >= 4u) { amb_cnt++; amb_pos = i; }
    }
    if (amb_cnt > 1u) return;

    auto emit = [&](uint32_t lo, uint32_t hi) {
        if (lo >= hi || overflow) return;
        if (hi - lo <= DIRECT_VERIFY_THRESH || seg_start == 0u) {
            uint32_t delta = win_start + seg_start;
            for (uint32_t row = lo; row < hi && !overflow; ++row) {
                uint32_t sa = dev_locate(fm, row);
                if (sa >= delta) {
                    dev_verify_and_push(idx, sa - delta, read_codes, read_quals, read_len,
                                        is_rc, cfg, hits, hit_cnt, max_hits, overflow);
                }
            }
        } else {
            dev_bt_fwd(idx, win, win_start, seg_start, lo, hi, left_rem_mm, 0u,
                       read_codes, read_quals, read_len, is_rc, cfg, hits, hit_cnt, max_hits, bts, overflow);
        }
    };

    uint32_t k = fm.fast_k;
    if (rlen >= k && k > 0u) {
        uint32_t tail_start = rlen - k;
        uint32_t tail_amb = 0u, tail_amb_pos = 0u, base_code = 0u;
        for (uint32_t j = tail_start; j < rlen; ++j) {
            uint8_t b = rpat[j];
            if (b >= 4u) { tail_amb++; tail_amb_pos = j; base_code <<= 2; }
            else         { base_code = (base_code << 2) | (uint32_t)b; }
        }
        if (amb_cnt == 0u || (amb_cnt == 1u && amb_pos >= tail_start)) {
            uint32_t mp_lo = (tail_amb == 1u) ? tail_amb_pos : tail_start;
            uint32_t mp_hi = (tail_amb == 1u) ? (tail_amb_pos + 1u) : rlen;
            for (uint32_t mp = mp_lo; mp < mp_hi && !overflow; ++mp) {
                uint8_t orig = rpat[mp];
                uint32_t shift = 2u * (rlen - 1u - mp);
                uint32_t cleared = base_code & ~(3u << shift);
                for (uint8_t alt = 0u; alt < 4u && !overflow; ++alt) {
                    if (alt == orig) continue;
                    uint32_t code = cleared | ((uint32_t)alt << shift);
                    uint32_t lo = fm.fast_lo[code];
                    uint32_t hi = fm.fast_hi[code];
                    uint32_t p = tail_start;
                    while (p > 0u && lo < hi) {
                        p--;
                        uint8_t c = rpat[p];
                        uint32_t f = fm.fchr[c];
                        lo = f + dev_occ(fm, lo, c);
                        hi = f + dev_occ(fm, hi, c);
                    }
                    if (lo < hi) emit(lo, hi);
                }
            }
        }
        if (tail_amb == 0u && tail_start > 0u && !overflow) {
            uint32_t cur_lo = fm.fast_lo[base_code];
            uint32_t cur_hi = fm.fast_hi[base_code];
            for (int mp = (int)tail_start - 1; mp >= 0 && cur_lo < cur_hi && !overflow; --mp) {
                uint8_t orig = rpat[mp];
                uint32_t o_lo[4], o_hi[4];
                dev_occ4(fm, cur_lo, o_lo);
                dev_occ4(fm, cur_hi, o_hi);
                if (amb_cnt == 0u || (uint32_t)mp == amb_pos) {
                    for (uint8_t alt = 0u; alt < 4u && !overflow; ++alt) {
                        if (alt == orig) continue;
                        uint32_t f = fm.fchr[alt];
                        uint32_t lo = f + o_lo[alt];
                        uint32_t hi = f + o_hi[alt];
                        int p = mp;
                        while (p > 0 && lo < hi) {
                            p--;
                            uint8_t c = rpat[p];
                            uint32_t f2 = fm.fchr[c];
                            lo = f2 + dev_occ(fm, lo, c);
                            hi = f2 + dev_occ(fm, hi, c);
                        }
                        if (lo < hi) emit(lo, hi);
                    }
                }
                if (orig < 4u) {
                    uint32_t f = fm.fchr[orig];
                    cur_lo = f + o_lo[orig];
                    cur_hi = f + o_hi[orig];
                } else break;
            }
        }
    } else {
        uint32_t cur_lo = 0u, cur_hi = fm.bwt_len;
        for (int mp = (int)rlen - 1; mp >= 0 && cur_lo < cur_hi && !overflow; --mp) {
            uint8_t orig = rpat[mp];
            uint32_t o_lo[4], o_hi[4];
            dev_occ4(fm, cur_lo, o_lo);
            dev_occ4(fm, cur_hi, o_hi);
            if (amb_cnt == 0u || (uint32_t)mp == amb_pos) {
                for (uint8_t alt = 0u; alt < 4u && !overflow; ++alt) {
                    if (alt == orig) continue;
                    uint32_t f = fm.fchr[alt];
                    uint32_t lo = f + o_lo[alt];
                    uint32_t hi = f + o_hi[alt];
                    int p = mp;
                    while (p > 0 && lo < hi) {
                        p--;
                        uint8_t c = rpat[p];
                        uint32_t f2 = fm.fchr[c];
                        lo = f2 + dev_occ(fm, lo, c);
                        hi = f2 + dev_occ(fm, hi, c);
                    }
                    if (lo < hi) emit(lo, hi);
                }
            }
            if (orig < 4u) {
                uint32_t f = fm.fchr[orig];
                cur_lo = f + o_lo[orig];
                cur_hi = f + o_hi[orig];
            } else break;
        }
    }
}

__device__ __noinline__ void dev_search_1mm_rev_half(
    const DevIndex &idx,
    const uint8_t *win,
    uint32_t wlen,
    uint32_t win_start,
    uint32_t seg_end,
    uint32_t right_rem_mm,
    const uint8_t *read_codes,
    const uint8_t *read_quals,
    uint32_t read_len,
    uint8_t is_rc,
    const Bwt1CudaAlignCfg &cfg,
    Bwt1CudaHit *hits,
    uint32_t &hit_cnt,
    uint32_t max_hits,
    uint32_t &bts,
    bool &overflow)
{
    const DevFmHalf &fm = idx.rev;
    if (seg_end == 0u || overflow) return;
    uint8_t rev_pat[MAX_GPU_READ];
    for (uint32_t j = 0u; j < wlen; ++j) rev_pat[j] = win[wlen - 1u - j];
    uint32_t rev_seg_start = wlen - seg_end;
    const uint8_t *rpat = rev_pat + rev_seg_start;
    uint32_t rlen = seg_end;

    uint32_t amb_cnt = 0u, amb_pos = 0u;
    for (uint32_t i = 0u; i < rlen; ++i) {
        if (rpat[i] >= 4u) { amb_cnt++; amb_pos = i; }
    }
    if (amb_cnt > 1u) return;

    auto emit = [&](uint32_t lo, uint32_t hi) {
        if (lo >= hi || overflow) return;
        if (hi - lo <= DIRECT_VERIFY_THRESH || rev_seg_start == 0u) {
            for (uint32_t row = lo; row < hi && !overflow; ++row) {
                uint32_t rev_sa = dev_locate(fm, row);
                uint32_t fwd_sub_joined = 0u;
                if (dev_rev_to_fwd_joined(idx, rev_sa, rlen, fwd_sub_joined)) {
                    if (fwd_sub_joined >= win_start) {
                        dev_verify_and_push(idx, fwd_sub_joined - win_start, read_codes, read_quals, read_len,
                                            is_rc, cfg, hits, hit_cnt, max_hits, overflow);
                    }
                }
            }
        } else {
            dev_bt_rev(idx, rev_pat, wlen, win_start, rev_seg_start, lo, hi, right_rem_mm, 0u,
                       read_codes, read_quals, read_len, is_rc, cfg, hits, hit_cnt, max_hits, bts, overflow);
        }
    };

    uint32_t k = fm.fast_k;
    if (rlen >= k && k > 0u) {
        uint32_t tail_start = rlen - k;
        uint32_t tail_amb = 0u, tail_amb_pos = 0u, base_code = 0u;
        for (uint32_t j = tail_start; j < rlen; ++j) {
            uint8_t b = rpat[j];
            if (b >= 4u) { tail_amb++; tail_amb_pos = j; base_code <<= 2; }
            else         { base_code = (base_code << 2) | (uint32_t)b; }
        }
        if (amb_cnt == 0u || (amb_cnt == 1u && amb_pos >= tail_start)) {
            uint32_t mp_lo = (tail_amb == 1u) ? tail_amb_pos : tail_start;
            uint32_t mp_hi = (tail_amb == 1u) ? (tail_amb_pos + 1u) : rlen;
            for (uint32_t mp = mp_lo; mp < mp_hi && !overflow; ++mp) {
                uint8_t orig = rpat[mp];
                uint32_t shift = 2u * (rlen - 1u - mp);
                uint32_t cleared = base_code & ~(3u << shift);
                for (uint8_t alt = 0u; alt < 4u && !overflow; ++alt) {
                    if (alt == orig) continue;
                    uint32_t code = cleared | ((uint32_t)alt << shift);
                    uint32_t lo = fm.fast_lo[code];
                    uint32_t hi = fm.fast_hi[code];
                    uint32_t p = tail_start;
                    while (p > 0u && lo < hi) {
                        p--;
                        uint8_t c = rpat[p];
                        uint32_t f = fm.fchr[c];
                        lo = f + dev_occ(fm, lo, c);
                        hi = f + dev_occ(fm, hi, c);
                    }
                    if (lo < hi) emit(lo, hi);
                }
            }
        }
        if (tail_amb == 0u && tail_start > 0u && !overflow) {
            uint32_t cur_lo = fm.fast_lo[base_code];
            uint32_t cur_hi = fm.fast_hi[base_code];
            for (int mp = (int)tail_start - 1; mp >= 0 && cur_lo < cur_hi && !overflow; --mp) {
                uint8_t orig = rpat[mp];
                uint32_t o_lo[4], o_hi[4];
                dev_occ4(fm, cur_lo, o_lo);
                dev_occ4(fm, cur_hi, o_hi);
                if (amb_cnt == 0u || (uint32_t)mp == amb_pos) {
                    for (uint8_t alt = 0u; alt < 4u && !overflow; ++alt) {
                        if (alt == orig) continue;
                        uint32_t f = fm.fchr[alt];
                        uint32_t lo = f + o_lo[alt];
                        uint32_t hi = f + o_hi[alt];
                        int p = mp;
                        while (p > 0 && lo < hi) {
                            p--;
                            uint8_t c = rpat[p];
                            uint32_t f2 = fm.fchr[c];
                            lo = f2 + dev_occ(fm, lo, c);
                            hi = f2 + dev_occ(fm, hi, c);
                        }
                        if (lo < hi) emit(lo, hi);
                    }
                }
                if (orig < 4u) {
                    uint32_t f = fm.fchr[orig];
                    cur_lo = f + o_lo[orig];
                    cur_hi = f + o_hi[orig];
                } else break;
            }
        }
    } else {
        uint32_t cur_lo = 0u, cur_hi = fm.bwt_len;
        for (int mp = (int)rlen - 1; mp >= 0 && cur_lo < cur_hi && !overflow; --mp) {
            uint8_t orig = rpat[mp];
            uint32_t o_lo[4], o_hi[4];
            dev_occ4(fm, cur_lo, o_lo);
            dev_occ4(fm, cur_hi, o_hi);
            if (amb_cnt == 0u || (uint32_t)mp == amb_pos) {
                for (uint8_t alt = 0u; alt < 4u && !overflow; ++alt) {
                    if (alt == orig) continue;
                    uint32_t f = fm.fchr[alt];
                    uint32_t lo = f + o_lo[alt];
                    uint32_t hi = f + o_hi[alt];
                    int p = mp;
                    while (p > 0 && lo < hi) {
                        p--;
                        uint8_t c = rpat[p];
                        uint32_t f2 = fm.fchr[c];
                        lo = f2 + dev_occ(fm, lo, c);
                        hi = f2 + dev_occ(fm, hi, c);
                    }
                    if (lo < hi) emit(lo, hi);
                }
            }
            if (orig < 4u) {
                uint32_t f = fm.fchr[orig];
                cur_lo = f + o_lo[orig];
                cur_hi = f + o_hi[orig];
            } else break;
        }
    }
}

__device__ __noinline__ void dev_search_strand_pigeonhole(
    const DevIndex &idx,
    const uint8_t *read_codes,
    const uint8_t *read_quals,
    uint32_t read_len,
    uint8_t is_rc,
    uint32_t win_start,
    uint32_t win_end,
    uint32_t max_mm,
    const Bwt1CudaAlignCfg &cfg,
    Bwt1CudaHit *hits,
    uint32_t &hit_cnt,
    uint32_t max_hits,
    bool &overflow)
{
    const uint8_t *win = read_codes + win_start;
    uint32_t wlen = win_end - win_start;
    if (wlen == 0u || overflow) return;

    // 0-mm exact
    uint32_t lo0 = 0u, hi0 = 0u;
    dev_exact_range(idx.fwd, win, wlen, lo0, hi0);
    if (lo0 < hi0) {
        for (uint32_t row = lo0; row < hi0; ++row) {
            uint32_t sa = dev_locate(idx.fwd, row);
            if (sa >= win_start) {
                if (!dev_verify_and_push(idx, sa - win_start, read_codes, read_quals, read_len,
                                         is_rc, cfg, hits, hit_cnt, max_hits, overflow)) {
                    return;
                }
            }
        }
    }
    if (max_mm == 0u || overflow) return;

    uint32_t bts = cfg.report_all ? 0xFFFFFFFFu : cfg.maxbts;

    // Fast 2-Half Bowtie algorithm for 28bp Maq seeds and short reads!
    if ((max_mm == 2u && wlen < 42u) || (max_mm == 3u && wlen < 56u)) {
        uint32_t mid = wlen >> 1;
        uint32_t lo = 0u, hi = 0u;
        dev_exact_range(idx.fwd, win + mid, wlen - mid, lo, hi);
        if (lo < hi) {
            dev_bt_fwd(idx, win, win_start, mid, lo, hi, max_mm, 0u,
                       read_codes, read_quals, read_len, is_rc, cfg, hits, hit_cnt, max_hits, bts, overflow);
            if (overflow) return;
        }
        uint8_t rev_pat[MAX_GPU_READ];
        for (uint32_t j = 0u; j < wlen; ++j) rev_pat[j] = win[wlen - 1u - j];
        uint32_t rcs = wlen - mid;
        lo = 0u; hi = 0u;
        dev_exact_range(idx.rev, rev_pat + rcs, mid, lo, hi);
        if (lo < hi) {
            dev_bt_rev(idx, rev_pat, wlen, win_start, rcs, lo, hi, max_mm, 0u,
                       read_codes, read_quals, read_len, is_rc, cfg, hits, hit_cnt, max_hits, bts, overflow);
            if (overflow) return;
        }
        dev_search_1mm_fwd_half(idx, win, win_start, mid, wlen, max_mm - 1u,
                                read_codes, read_quals, read_len, is_rc, cfg, hits, hit_cnt, max_hits, bts, overflow);
        if (overflow || max_mm == 2u) return;
        dev_search_1mm_rev_half(idx, win, wlen, win_start, mid, max_mm - 1u,
                                read_codes, read_quals, read_len, is_rc, cfg, hits, hit_cnt, max_hits, bts, overflow);
        return;
    }

    uint32_t parts = max_mm + 1u;
    if (wlen < parts) {
        dev_bt_fwd(idx, win, win_start, wlen, 0u, idx.fwd.bwt_len, max_mm, 0u,
                   read_codes, read_quals, read_len, is_rc, cfg, hits, hit_cnt, max_hits, bts, overflow);
        return;
    }

    uint32_t bounds[5];
    for (uint32_t p = 0u; p <= parts; ++p) bounds[p] = (p * wlen) / parts;

    // 1. Rightmost exact chunk -> forward FM, extend left
    {
        uint32_t cs = bounds[parts - 1u];
        uint32_t lo = 0u, hi = 0u;
        dev_exact_range(idx.fwd, win + cs, wlen - cs, lo, hi);
        if (lo < hi) {
            dev_bt_fwd(idx, win, win_start, cs, lo, hi, max_mm, 0u,
                       read_codes, read_quals, read_len, is_rc, cfg, hits, hit_cnt, max_hits, bts, overflow);
            if (overflow) return;
        }
    }

    // 2. Leftmost exact chunk -> reverse FM, extend right
    uint8_t rev_pat[MAX_GPU_READ];
    {
        uint32_t ce = bounds[1];
        for (uint32_t j = 0u; j < wlen; ++j) rev_pat[j] = win[wlen - 1u - j];
        uint32_t rcs = wlen - ce;
        uint32_t lo = 0u, hi = 0u;
        dev_exact_range(idx.rev, rev_pat + rcs, ce, lo, hi);
        if (lo < hi) {
            dev_bt_rev(idx, rev_pat, wlen, win_start, rcs, lo, hi, max_mm, 0u,
                       read_codes, read_quals, read_len, is_rc, cfg, hits, hit_cnt, max_hits, bts, overflow);
            if (overflow) return;
        }
    }

    // 3. Middle chunks
    for (uint32_t p = 1u; p + 1u < parts; ++p) {
        uint32_t cs = bounds[p];
        uint32_t ce = bounds[p + 1u];
        uint32_t left_len = cs;
        uint32_t right_len = wlen - ce;
        uint32_t side_mm = max_mm - 1u;
        if (left_len >= right_len) {
            uint32_t lo = 0u, hi = 0u;
            dev_exact_range(idx.fwd, win + cs, ce - cs, lo, hi);
            if (lo < hi) {
                dev_bt_fwd(idx, win, win_start, cs, lo, hi, side_mm, 0u,
                           read_codes, read_quals, read_len, is_rc, cfg, hits, hit_cnt, max_hits, bts, overflow);
            }
        } else {
            uint32_t sub_len = wlen - cs;
            for (uint32_t j = 0u; j < sub_len; ++j) rev_pat[j] = win[wlen - 1u - j];
            uint32_t exact_len = ce - cs;
            uint32_t rcs = sub_len - exact_len;
            uint32_t lo = 0u, hi = 0u;
            dev_exact_range(idx.rev, rev_pat + rcs, exact_len, lo, hi);
            if (lo < hi) {
                dev_bt_rev(idx, rev_pat, sub_len, win_start + cs, rcs, lo, hi, side_mm, 0u,
                           read_codes, read_quals, read_len, is_rc, cfg, hits, hit_cnt, max_hits, bts, overflow);
            }
        }
        if (overflow) return;
    }
}

__device__ void dev_align_one_se(
    const DevIndex &idx,
    const uint8_t *raw_seq,
    const uint8_t *raw_qual,
    uint32_t n,
    const Bwt1CudaAlignCfg &cfg,
    Bwt1CudaHit *hits,
    uint32_t max_hits,
    int32_t &out_cnt)
{
    if (n == 0u) { out_cnt = 0; return; }
    if (n > MAX_GPU_READ) { out_cnt = -1; return; }

    uint8_t fwd_c[MAX_GPU_READ], rc_c[MAX_GPU_READ];
    uint8_t fwd_q[MAX_GPU_READ], rc_q[MAX_GPU_READ];
    uint32_t ambig = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        uint8_t c = dev_encode_base(raw_seq[i]);
        if (c >= 4u) ambig++;
        fwd_c[i] = c;
        rc_c[n - 1u - i] = (c < 4u) ? (uint8_t)(c ^ 3u) : 4u;
        uint8_t q = raw_qual[i];
        fwd_q[i] = q;
        rc_q[n - 1u - i] = q;
    }

    uint32_t max_mm = cfg.max_mm;
    uint32_t sl = cfg.mode_v ? n : ((cfg.seed_len < n) ? cfg.seed_len : n);
    if (cfg.mode_v) {
        if (ambig > max_mm) { out_cnt = 0; return; }
    } else {
        uint32_t sa_cnt = 0u;
        for (uint32_t i = 0u; i < sl; ++i) if (fwd_c[i] >= 4u) sa_cnt++;
        if (sa_cnt > max_mm) { out_cnt = 0; return; }
    }

    uint32_t hit_cnt = 0u;
    bool overflow = false;

    // 1. Exact 0-mm fast path on both strands
    uint32_t exact_cap = cfg.report_all ? 0xFFFFFFFFu : ((cfg.maxbts > 256u) ? cfg.maxbts : 256u);
    if (!cfg.nofw) {
        uint32_t lo = 0u, hi = 0u, mo = 0u;
        dev_exact_range_fast(idx.fwd, fwd_c, sl, lo, hi, mo);
        if (lo < hi) {
            if (mo > 0u) {
                uint32_t sa = dev_locate(idx.fwd, lo);
                if (sa >= mo) {
                    dev_verify_and_push(idx, sa - mo, fwd_c, fwd_q, n, 0, cfg, hits, hit_cnt, max_hits, overflow);
                }
            } else {
                uint32_t cap = (hi - lo < exact_cap) ? (hi - lo) : exact_cap;
                for (uint32_t row = lo; row < lo + cap && !overflow; ++row) {
                    uint32_t sa = dev_locate(idx.fwd, row);
                    dev_verify_and_push(idx, sa, fwd_c, fwd_q, n, 0, cfg, hits, hit_cnt, max_hits, overflow);
                }
            }
        }
    }
    if (!cfg.norc && !overflow) {
        uint32_t ws = n - sl;
        uint32_t lo = 0u, hi = 0u, mo = 0u;
        dev_exact_range_fast(idx.fwd, rc_c + ws, sl, lo, hi, mo);
        if (lo < hi) {
            if (mo > 0u) {
                uint32_t delta = ws + mo;
                uint32_t sa = dev_locate(idx.fwd, lo);
                if (sa >= delta) {
                    dev_verify_and_push(idx, sa - delta, rc_c, rc_q, n, 1, cfg, hits, hit_cnt, max_hits, overflow);
                }
            } else {
                uint32_t cap = (hi - lo < exact_cap) ? (hi - lo) : exact_cap;
                for (uint32_t row = lo; row < lo + cap && !overflow; ++row) {
                    uint32_t sa = dev_locate(idx.fwd, row);
                    if (sa >= ws) {
                        dev_verify_and_push(idx, sa - ws, rc_c, rc_q, n, 1, cfg, hits, hit_cnt, max_hits, overflow);
                    }
                }
            }
        }
    }
    if (overflow) { out_cnt = -1; return; }

    bool exact_found = (hit_cnt > 0u);
    bool skip_mm = (max_mm == 0u) ||
        (exact_found && !cfg.report_all && (cfg.strata || !cfg.has_m_cap) &&
         hit_cnt >= cfg.report_k);

    if (!skip_mm) {
        bool progressive = !cfg.report_all && (cfg.strata || !cfg.has_m_cap);
        if (progressive && max_mm == 2u && sl < 42u) {
            uint32_t mid = sl >> 1;
            uint32_t bts = cfg.maxbts;
            uint8_t rev_pat[MAX_GPU_READ];
            if (!cfg.nofw && !overflow) {
                uint32_t lo = 0u, hi = 0u, mo = 0u;
                dev_exact_range_fast(idx.fwd, fwd_c + mid, sl - mid, lo, hi, mo);
                if (lo < hi) {
                    if (mo > 0u) {
                        uint32_t sa = dev_locate(idx.fwd, lo);
                        if (sa >= mid + mo) dev_verify_and_push(idx, sa - (mid + mo), fwd_c, fwd_q, n, 0, cfg, hits, hit_cnt, max_hits, overflow);
                    } else {
                        dev_bt_fwd(idx, fwd_c, 0u, mid, lo, hi, 2u, 0u, fwd_c, fwd_q, n, 0, cfg, hits, hit_cnt, max_hits, bts, overflow);
                    }
                }
                if (!overflow) {
                    for (uint32_t j = 0u; j < sl; ++j) rev_pat[j] = fwd_c[sl - 1u - j];
                    uint32_t rcs = sl - mid;
                    lo = 0u; hi = 0u; mo = 0u;
                    dev_exact_range_fast(idx.rev, rev_pat + rcs, mid, lo, hi, mo);
                    if (lo < hi) {
                        if (mo > 0u) {
                            uint32_t rev_sa = dev_locate(idx.rev, lo);
                            uint32_t fj = 0u;
                            if (dev_rev_to_fwd_joined(idx, rev_sa, mid - mo, fj)) {
                                dev_verify_and_push(idx, fj, fwd_c, fwd_q, n, 0, cfg, hits, hit_cnt, max_hits, overflow);
                            }
                        } else {
                            dev_bt_rev(idx, rev_pat, sl, 0u, rcs, lo, hi, 2u, 0u, fwd_c, fwd_q, n, 0, cfg, hits, hit_cnt, max_hits, bts, overflow);
                        }
                    }
                }
            }
            if (!cfg.norc && !overflow) {
                uint32_t ws = n - sl;
                const uint8_t *win = rc_c + ws;
                uint32_t lo = 0u, hi = 0u, mo = 0u;
                dev_exact_range_fast(idx.fwd, win + mid, sl - mid, lo, hi, mo);
                if (lo < hi) {
                    if (mo > 0u) {
                        uint32_t sa = dev_locate(idx.fwd, lo);
                        uint32_t d = ws + mid + mo;
                        if (sa >= d) dev_verify_and_push(idx, sa - d, rc_c, rc_q, n, 1, cfg, hits, hit_cnt, max_hits, overflow);
                    } else {
                        dev_bt_fwd(idx, win, ws, mid, lo, hi, 2u, 0u, rc_c, rc_q, n, 1, cfg, hits, hit_cnt, max_hits, bts, overflow);
                    }
                }
                if (!overflow) {
                    for (uint32_t j = 0u; j < sl; ++j) rev_pat[j] = win[sl - 1u - j];
                    uint32_t rcs = sl - mid;
                    lo = 0u; hi = 0u; mo = 0u;
                    dev_exact_range_fast(idx.rev, rev_pat + rcs, mid, lo, hi, mo);
                    if (lo < hi) {
                        if (mo > 0u) {
                            uint32_t rev_sa = dev_locate(idx.rev, lo);
                            uint32_t fj = 0u;
                            if (dev_rev_to_fwd_joined(idx, rev_sa, mid - mo, fj) && fj >= ws) {
                                dev_verify_and_push(idx, fj - ws, rc_c, rc_q, n, 1, cfg, hits, hit_cnt, max_hits, overflow);
                            }
                        } else {
                            dev_bt_rev(idx, rev_pat, sl, ws, rcs, lo, hi, 2u, 0u, rc_c, rc_q, n, 1, cfg, hits, hit_cnt, max_hits, bts, overflow);
                        }
                    }
                }
            }
            if (!overflow) {
                uint32_t s1_cnt = 0u;
                for (uint32_t k = 0u; k < hit_cnt; ++k) if (hits[k].seed_mms <= 1u) s1_cnt++;
                bool done = (s1_cnt >= cfg.report_k) || (!cfg.best && hit_cnt >= cfg.report_k);
                if (!done) {
                    if (!cfg.nofw && !overflow) {
                        dev_search_1mm_fwd_half(idx, fwd_c, 0u, mid, sl, 1u, fwd_c, fwd_q, n, 0, cfg, hits, hit_cnt, max_hits, bts, overflow);
                    }
                    if (!cfg.norc && !overflow) {
                        uint32_t ws = n - sl;
                        dev_search_1mm_fwd_half(idx, rc_c + ws, ws, mid, sl, 1u, rc_c, rc_q, n, 1, cfg, hits, hit_cnt, max_hits, bts, overflow);
                    }
                }
            }
        } else if (progressive && max_mm >= 2u) {
            for (uint32_t cur_mm = 1u; cur_mm <= max_mm && !overflow; ++cur_mm) {
                if (!cfg.nofw) {
                    dev_search_strand_pigeonhole(idx, fwd_c, fwd_q, n, 0, 0u, sl, cur_mm,
                                                 cfg, hits, hit_cnt, max_hits, overflow);
                }
                if (!cfg.norc && !overflow) {
                    dev_search_strand_pigeonhole(idx, rc_c, rc_q, n, 1, n - sl, n, cur_mm,
                                                 cfg, hits, hit_cnt, max_hits, overflow);
                }
                uint32_t s_cur = 0u;
                for (uint32_t k = 0u; k < hit_cnt; ++k) if (hits[k].seed_mms <= cur_mm) s_cur++;
                if (s_cur >= cfg.report_k) break;
            }
        } else {
            if (!cfg.nofw) {
                dev_search_strand_pigeonhole(idx, fwd_c, fwd_q, n, 0, 0u, sl, max_mm,
                                             cfg, hits, hit_cnt, max_hits, overflow);
            }
            if (!cfg.norc && !overflow) {
                dev_search_strand_pigeonhole(idx, rc_c, rc_q, n, 1, n - sl, n, max_mm,
                                             cfg, hits, hit_cnt, max_hits, overflow);
            }
        }
    }
    out_cnt = overflow ? -1 : (int32_t)hit_cnt;
}

__global__ void bwt1_align_se_kernel(
    DevIndex idx,
    const uint8_t *seqs,
    const uint8_t *quals,
    const uint32_t *offsets,
    const uint32_t *lengths,
    uint32_t n_reads,
    Bwt1CudaAlignCfg cfg,
    Bwt1CudaHit *out_hits,
    int32_t *out_counts)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_reads) return;
    uint32_t off = offsets[tid];
    uint32_t len = lengths[tid];
    Bwt1CudaHit *slot = out_hits + (size_t)tid * (size_t)cfg.hit_stride;
    int32_t cnt = 0;
    dev_align_one_se(idx, seqs + off, quals + off, len, cfg, slot, cfg.hit_stride, cnt);
    out_counts[tid] = cnt;
}

__global__ void bwt1_align_pe_kernel(
    DevIndex idx,
    const uint8_t *seqs1,
    const uint8_t *quals1,
    const uint32_t *offsets1,
    const uint32_t *lengths1,
    const uint8_t *seqs2,
    const uint8_t *quals2,
    const uint32_t *offsets2,
    const uint32_t *lengths2,
    uint32_t n_pairs,
    Bwt1CudaAlignCfg cfg,
    Bwt1CudaPairHit *out_pairs,
    int32_t *out_counts)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_pairs) return;

    uint32_t n1 = lengths1[tid];
    uint32_t n2 = lengths2[tid];
    if (n1 == 0u || n2 == 0u) { out_counts[tid] = 0; return; }
    if (n1 > MAX_GPU_READ || n2 > MAX_GPU_READ) { out_counts[tid] = -1; return; }

    // 1. Collect all mate1 anchor hits (up to PE_ANCHOR_CAP; overflow falls back to CPU)
    Bwt1CudaAlignCfg m1_cfg = cfg;
    m1_cfg.report_all = 1u;
    m1_cfg.strata = 0u;
    Bwt1CudaHit anchors[PE_ANCHOR_CAP];
    int32_t anc_cnt = 0;
    dev_align_one_se(idx, seqs1 + offsets1[tid], quals1 + offsets1[tid], n1, m1_cfg,
                     anchors, PE_ANCHOR_CAP, anc_cnt);
    if (anc_cnt < 0) { out_counts[tid] = -1; return; }
    if (anc_cnt == 0) { out_counts[tid] = 0; return; }

    // 2. Encode mate2 fwd + rc
    uint8_t m2_fwd[MAX_GPU_READ], m2_rc[MAX_GPU_READ];
    uint8_t m2_fq[MAX_GPU_READ], m2_rq[MAX_GPU_READ];
    const uint8_t *raw2 = seqs2 + offsets2[tid];
    const uint8_t *rawq2 = quals2 + offsets2[tid];
    uint32_t amb2 = 0u;
    for (uint32_t i = 0u; i < n2; ++i) {
        uint8_t c = dev_encode_base(raw2[i]);
        if (c >= 4u) amb2++;
        m2_fwd[i] = c;
        m2_rc[n2 - 1u - i] = (c < 4u) ? (uint8_t)(c ^ 3u) : 4u;
        uint8_t q = rawq2[i];
        m2_fq[i] = q;
        m2_rq[n2 - 1u - i] = q;
    }
    if (cfg.mode_v && amb2 > cfg.max_mm) { out_counts[tid] = 0; return; }

    Bwt1CudaPairHit *slot = out_pairs + (size_t)tid * (size_t)cfg.hit_stride;
    uint32_t pair_cnt = 0u;
    bool overflow = false;

    for (int32_t a = 0; a < anc_cnt && !overflow; ++a) {
        const Bwt1CudaHit &h1 = anchors[a];
        uint32_t ref_len = idx.plen[h1.ref_idx];
        bool mate2_up = false;
        uint8_t expect_rc = 0;
        if (cfg.orient == 0u) { // FR
            mate2_up = (h1.is_rc != 0);
            expect_rc = (uint8_t)(!h1.is_rc);
        } else if (cfg.orient == 1u) { // RF
            mate2_up = (h1.is_rc == 0);
            expect_rc = (uint8_t)(!h1.is_rc);
        } else { // FF
            mate2_up = (h1.is_rc != 0);
            expect_rc = h1.is_rc;
        }
        uint32_t lo2 = 0u, hi2 = 0u;
        if (!mate2_up) {
            if (h1.ref_off + cfg.maxins < n2) continue;
            uint32_t cand_lo = (h1.ref_off + cfg.minins > n2) ? (h1.ref_off + cfg.minins - n2) : 0u;
            lo2 = (h1.ref_off > cand_lo) ? h1.ref_off : cand_lo;
            uint32_t cand_hi = h1.ref_off + cfg.maxins - n2;
            uint32_t max_ref = (ref_len >= n2) ? (ref_len - n2) : 0u;
            hi2 = (cand_hi < max_ref) ? cand_hi : max_ref;
        } else {
            uint32_t aend = h1.ref_off + n1;
            if (aend < cfg.minins) continue;
            lo2 = (aend > cfg.maxins) ? (aend - cfg.maxins) : 0u;
            uint32_t cand_hi = aend - cfg.minins;
            hi2 = (h1.ref_off < cand_hi) ? h1.ref_off : cand_hi;
            if (hi2 + n2 > ref_len) continue;
        }
        if (lo2 > hi2) continue;

        const uint8_t *m2c = expect_rc ? m2_rc : m2_fwd;
        const uint8_t *m2q = expect_rc ? m2_rq : m2_fq;
        uint32_t ss, se, m_sm, m_tm, m_qs;
        if (cfg.mode_v) {
            ss = 0u; se = n2; m_sm = cfg.max_mm; m_tm = cfg.max_mm; m_qs = 0xFFFFFFFFu;
        } else {
            uint32_t sl2 = (cfg.seed_len < n2) ? cfg.seed_len : n2;
            if (expect_rc) { ss = n2 - sl2; se = n2; } else { ss = 0u; se = sl2; }
            m_sm = cfg.max_mm; m_tm = 0xFFFFFFFFu; m_qs = cfg.maq_err;
        }

        for (uint32_t pos2 = lo2; pos2 <= hi2 && !overflow; ++pos2) {
            uint32_t j2 = 0u;
            if (!dev_ref_to_joined(idx, h1.ref_idx, pos2, n2, j2)) continue;
            uint32_t sm = 0u, tm = 0u, qs = 0u;
            bool ok = true;
            for (uint32_t i = 0u; i < n2; ++i) {
                uint8_t rb = dev_ref_base(idx.ref_packed, j2 + i);
                if (m2c[i] != rb) {
                    tm++;
                    qs += (uint32_t)m2q[i];
                    if (i >= ss && i < se) sm++;
                    if (sm > m_sm || tm > m_tm || qs > m_qs) { ok = false; break; }
                }
            }
            if (ok) {
                if (pair_cnt >= cfg.hit_stride) { overflow = true; break; }
                Bwt1CudaHit h2;
                h2.ref_idx = h1.ref_idx;
                h2.ref_off = pos2;
                h2.joined_off = j2;
                h2.is_rc = expect_rc;
                h2.seed_mms = (uint8_t)sm;
                h2.total_mms = (uint8_t)tm;
                h2._pad = 0;
                h2.qual_sum = (uint16_t)(qs > 65535u ? 65535u : qs);
                h2._pad2 = 0;
                slot[pair_cnt].h1 = h1;
                slot[pair_cnt].h2 = h2;
                pair_cnt++;
            }
        }
    }
    out_counts[tid] = overflow ? -1 : (int32_t)pair_cnt;
}

} // namespace

extern "C" {

EXPORT const char *bwt1_cuda_flavor(void) {
    return BWT1_CUDA_FLAVOR_STR;
}

EXPORT int bwt1_cuda_probe(int *out_count, char *name_buf, size_t name_cap, int *cc_major, int *cc_minor) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess || cnt <= 0) {
        if (out_count) *out_count = 0;
        return BWT1_CUDA_ERR_INIT;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        return BWT1_CUDA_ERR_INIT;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return BWT1_CUDA_ERR_INIT;
    }
    if (out_count) *out_count = cnt;
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (name_buf && name_cap > 0) {
        snprintf(name_buf, name_cap, "%s", prop.name);
    }
    return BWT1_CUDA_OK;
}

EXPORT int bwt1_cuda_upload_index(
    uint32_t len,
    uint32_t bwt_len,
    uint32_t fwd_off_rate,
    const uint32_t *fwd_fchr,
    const Bwt1CudaFmBlock *fwd_blocks, size_t fwd_nblocks,
    const uint32_t *fwd_sa, size_t fwd_nsa,
    uint32_t fwd_fast_k, const uint32_t *fwd_fast_lo, const uint32_t *fwd_fast_hi,
    uint32_t rev_off_rate,
    const uint32_t *rev_fchr,
    const Bwt1CudaFmBlock *rev_blocks, size_t rev_nblocks,
    const uint32_t *rev_sa, size_t rev_nsa,
    uint32_t rev_fast_k, const uint32_t *rev_fast_lo, const uint32_t *rev_fast_hi,
    const uint8_t *ref_packed, size_t ref_packed_bytes,
    const Bwt1CudaRStart *rstarts, const uint32_t *frag_lens, uint32_t n_frag,
    const uint32_t *plen, uint32_t n_pat)
{
    g_pool.free_index();

    size_t fwd_ftab_n = (size_t)1u << (2u * fwd_fast_k);
    size_t rev_ftab_n = (size_t)1u << (2u * rev_fast_k);

    auto alloc_copy = [](auto **dst, const auto *src, size_t count) -> bool {
        if (count == 0) count = 1;
        if (cudaMalloc((void **)dst, count * sizeof(*src)) != cudaSuccess) return false;
        if (src && cudaMemcpy(*dst, src, count * sizeof(*src), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        return true;
    };

    bool ok =
        alloc_copy(&g_pool.d_fwd_blocks, fwd_blocks, fwd_nblocks) &&
        alloc_copy(&g_pool.d_fwd_sa, fwd_sa, fwd_nsa) &&
        alloc_copy(&g_pool.d_fwd_lo, fwd_fast_lo, fwd_ftab_n) &&
        alloc_copy(&g_pool.d_fwd_hi, fwd_fast_hi, fwd_ftab_n) &&
        alloc_copy(&g_pool.d_rev_blocks, rev_blocks, rev_nblocks) &&
        alloc_copy(&g_pool.d_rev_sa, rev_sa, rev_nsa) &&
        alloc_copy(&g_pool.d_rev_lo, rev_fast_lo, rev_ftab_n) &&
        alloc_copy(&g_pool.d_rev_hi, rev_fast_hi, rev_ftab_n) &&
        alloc_copy(&g_pool.d_ref_packed, ref_packed, ref_packed_bytes) &&
        alloc_copy(&g_pool.d_rstarts, rstarts, n_frag) &&
        alloc_copy(&g_pool.d_frag_lens, frag_lens, n_frag) &&
        alloc_copy(&g_pool.d_plen, plen, n_pat);

    if (!ok) {
        g_pool.free_index();
        return BWT1_CUDA_ERR_ALLOC;
    }

    DevIndex di{};
    di.len = len;
    di.fwd.bwt_len = bwt_len;
    di.fwd.off_rate = fwd_off_rate;
    di.fwd.off_mask = (1u << fwd_off_rate) - 1u;
    memcpy(di.fwd.fchr, fwd_fchr, 5 * sizeof(uint32_t));
    di.fwd.blocks = g_pool.d_fwd_blocks;
    di.fwd.sa_samples = g_pool.d_fwd_sa;
    di.fwd.fast_k = fwd_fast_k;
    di.fwd.fast_lo = g_pool.d_fwd_lo;
    di.fwd.fast_hi = g_pool.d_fwd_hi;

    di.rev.bwt_len = bwt_len;
    di.rev.off_rate = rev_off_rate;
    di.rev.off_mask = (1u << rev_off_rate) - 1u;
    memcpy(di.rev.fchr, rev_fchr, 5 * sizeof(uint32_t));
    di.rev.blocks = g_pool.d_rev_blocks;
    di.rev.sa_samples = g_pool.d_rev_sa;
    di.rev.fast_k = rev_fast_k;
    di.rev.fast_lo = g_pool.d_rev_lo;
    di.rev.fast_hi = g_pool.d_rev_hi;

    di.ref_packed = g_pool.d_ref_packed;
    di.rstarts = g_pool.d_rstarts;
    di.frag_lens = g_pool.d_frag_lens;
    di.n_frag = n_frag;
    di.plen = g_pool.d_plen;
    di.n_pat = n_pat;

    g_pool.h_idx = di;
    g_pool.index_loaded = true;
    return BWT1_CUDA_OK;
}

EXPORT int bwt1_cuda_align_se_batch(
    const uint8_t *seqs, size_t seqs_bytes,
    const uint8_t *quals,
    const uint32_t *offsets,
    const uint32_t *lengths,
    uint32_t n_reads,
    const Bwt1CudaAlignCfg *cfg,
    Bwt1CudaHit *out_hits,
    int32_t *out_counts)
{
    if (!g_pool.index_loaded || !cfg) return BWT1_CUDA_ERR_ARG;
    if (n_reads == 0u) return BWT1_CUDA_OK;

    size_t need_hits = (size_t)n_reads * (size_t)cfg->hit_stride;
    if (!GpuPool::ensure(&g_pool.d_seq1_b, &g_pool.cap_seq1_b, seqs_bytes) ||
        !GpuPool::ensure(&g_pool.d_quals1, &g_pool.cap_quals1, seqs_bytes) ||
        !GpuPool::ensure(&g_pool.d_off1, &g_pool.cap_off1, n_reads) ||
        !GpuPool::ensure(&g_pool.d_len1, &g_pool.cap_len1, n_reads) ||
        !GpuPool::ensure(&g_pool.d_hits, &g_pool.cap_hits, need_hits) ||
        !GpuPool::ensure(&g_pool.d_counts, &g_pool.cap_counts, n_reads)) {
        return BWT1_CUDA_ERR_ALLOC;
    }

    if (seqs_bytes > 0) {
        if (cudaMemcpy(g_pool.d_seq1_b, seqs, seqs_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;
        if (cudaMemcpy(g_pool.d_quals1, quals, seqs_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;
    }
    if (cudaMemcpy(g_pool.d_off1, offsets, n_reads * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;
    if (cudaMemcpy(g_pool.d_len1, lengths, n_reads * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;

    uint32_t threads = 256u;
    uint32_t blocks = (n_reads + threads - 1u) / threads;
    bwt1_align_se_kernel<<<blocks, threads>>>(
        g_pool.h_idx, g_pool.d_seq1_b, g_pool.d_quals1, g_pool.d_off1, g_pool.d_len1,
        n_reads, *cfg, g_pool.d_hits, g_pool.d_counts);

    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return BWT1_CUDA_ERR_LAUNCH;
    }
    if (cudaMemcpy(out_hits, g_pool.d_hits, need_hits * sizeof(Bwt1CudaHit), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return BWT1_CUDA_ERR_LAUNCH;
    }
    if (cudaMemcpy(out_counts, g_pool.d_counts, n_reads * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return BWT1_CUDA_ERR_LAUNCH;
    }
    return BWT1_CUDA_OK;
}

EXPORT int bwt1_cuda_align_pe_batch(
    const uint8_t *seqs1, size_t seqs1_bytes,
    const uint8_t *quals1,
    const uint32_t *offsets1,
    const uint32_t *lengths1,
    const uint8_t *seqs2, size_t seqs2_bytes,
    const uint8_t *quals2,
    const uint32_t *offsets2,
    const uint32_t *lengths2,
    uint32_t n_pairs,
    const Bwt1CudaAlignCfg *cfg,
    Bwt1CudaPairHit *out_pairs,
    int32_t *out_counts)
{
    if (!g_pool.index_loaded || !cfg) return BWT1_CUDA_ERR_ARG;
    if (n_pairs == 0u) return BWT1_CUDA_OK;

    size_t need_pairs = (size_t)n_pairs * (size_t)cfg->hit_stride;
    if (!GpuPool::ensure(&g_pool.d_seq1_b, &g_pool.cap_seq1_b, seqs1_bytes) ||
        !GpuPool::ensure(&g_pool.d_quals1, &g_pool.cap_quals1, seqs1_bytes) ||
        !GpuPool::ensure(&g_pool.d_off1, &g_pool.cap_off1, n_pairs) ||
        !GpuPool::ensure(&g_pool.d_len1, &g_pool.cap_len1, n_pairs) ||
        !GpuPool::ensure(&g_pool.d_seqs2, &g_pool.cap_seqs2, seqs2_bytes) ||
        !GpuPool::ensure(&g_pool.d_quals2, &g_pool.cap_quals2, seqs2_bytes) ||
        !GpuPool::ensure(&g_pool.d_off2, &g_pool.cap_off2, n_pairs) ||
        !GpuPool::ensure(&g_pool.d_len2, &g_pool.cap_len2, n_pairs) ||
        !GpuPool::ensure(&g_pool.d_pairs, &g_pool.cap_pairs, need_pairs) ||
        !GpuPool::ensure(&g_pool.d_counts, &g_pool.cap_counts, n_pairs)) {
        return BWT1_CUDA_ERR_ALLOC;
    }

    if (seqs1_bytes > 0) {
        if (cudaMemcpy(g_pool.d_seq1_b, seqs1, seqs1_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;
        if (cudaMemcpy(g_pool.d_quals1, quals1, seqs1_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;
    }
    if (seqs2_bytes > 0) {
        if (cudaMemcpy(g_pool.d_seqs2, seqs2, seqs2_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;
        if (cudaMemcpy(g_pool.d_quals2, quals2, seqs2_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;
    }
    if (cudaMemcpy(g_pool.d_off1, offsets1, n_pairs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;
    if (cudaMemcpy(g_pool.d_len1, lengths1, n_pairs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;
    if (cudaMemcpy(g_pool.d_off2, offsets2, n_pairs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;
    if (cudaMemcpy(g_pool.d_len2, lengths2, n_pairs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return BWT1_CUDA_ERR_LAUNCH;

    uint32_t threads = 256u;
    uint32_t blocks = (n_pairs + threads - 1u) / threads;
    bwt1_align_pe_kernel<<<blocks, threads>>>(
        g_pool.h_idx,
        g_pool.d_seq1_b, g_pool.d_quals1, g_pool.d_off1, g_pool.d_len1,
        g_pool.d_seqs2, g_pool.d_quals2, g_pool.d_off2, g_pool.d_len2,
        n_pairs, *cfg, g_pool.d_pairs, g_pool.d_counts);

    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return BWT1_CUDA_ERR_LAUNCH;
    }
    if (cudaMemcpy(out_pairs, g_pool.d_pairs, need_pairs * sizeof(Bwt1CudaPairHit), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return BWT1_CUDA_ERR_LAUNCH;
    }
    if (cudaMemcpy(out_counts, g_pool.d_counts, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return BWT1_CUDA_ERR_LAUNCH;
    }
    return BWT1_CUDA_OK;
}

EXPORT void bwt1_cuda_cleanup(void) {
    g_pool.free_all();
}

} // extern "C"
