#include "../include/blastmask_fast_cuda.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>

#define EXPORT __attribute__((visibility("default")))

static constexpr int SEG_ALPHA = 20;
static constexpr double SEG_LN20 = 2.995732273553991;
static constexpr uint32_t SEG_MAX_BOGUS = 2;
static constexpr int SEG_MAX_TRIM = 50;
static constexpr uint32_t DUST_TILE = 4096;

__constant__ uint8_t  c_aa_lut[256];
__constant__ uint8_t  c_dna_lut[256];
__constant__ double   c_clog2c[65];
__constant__ uint32_t c_clog2c_fx[65];
__constant__ uint32_t c_thresh_lo_fx[65];
__constant__ uint32_t c_thresh_hi_fx[65];
__constant__ int32_t  c_lnfact_micro[101];
__constant__ double   c_lnfact_f64[512];

static bool g_luts_init = false;

static void init_static_luts() {
    if (g_luts_init) return;
    uint8_t aa[256];
    for (int i = 0; i < 256; i++) aa[i] = 20;
    const char *std_aa = "ACDEFGHIKLMNPQRSTVWY";
    for (int k = 0; k < 20; k++) {
        uint8_t u = (uint8_t)std_aa[k];
        aa[u] = (uint8_t)k;
        aa[u + 32] = (uint8_t)k;
    }
    uint8_t dna[256];
    for (int i = 0; i < 256; i++) dna[i] = 0;
    dna['A'] = 0; dna['a'] = 0;
    dna['C'] = 1; dna['c'] = 1;
    dna['G'] = 2; dna['g'] = 2;
    dna['T'] = 3; dna['t'] = 3;
    dna['U'] = 3; dna['u'] = 3;

    int32_t lfm[101];
    double lfd[512];
    lfm[0] = 0;
    lfd[0] = 0.0;
    double acc = 0.0;
    for (int k = 1; k < 512; k++) {
        acc += log((double)k);
        if (k <= 100) {
            int32_t m = (int32_t)llround(acc * 1000000.0);
            lfm[k] = m;
            lfd[k] = (double)m / 1000000.0;
        } else {
            lfd[k] = acc;
        }
    }

    cudaMemcpyToSymbol(c_aa_lut, aa, sizeof(aa));
    cudaMemcpyToSymbol(c_dna_lut, dna, sizeof(dna));
    cudaMemcpyToSymbol(c_lnfact_micro, lfm, sizeof(lfm));
    cudaMemcpyToSymbol(c_lnfact_f64, lfd, sizeof(lfd));
    g_luts_init = true;
}

static void upload_seg_window_tables(uint32_t window, double locut, double hicut) {
    // Scale c*log2(c) by 2^22 (4194304): max value for c=64 is 64*6*2^22 = 1.61e9 < 2^31.
    // Rounding error per term <= 0.5 / 2^22; across <= 20 terms <= 10 / 2^22 < 32 units.
    // Subtract 128 units of slack so fixed-point fast-path NEVER misses any window.
    constexpr double FX_SCALE = 4194304.0;
    double cl[65];
    uint32_t cl_fx[65];
    uint32_t th_lo[65];
    uint32_t th_hi[65];
    cl[0] = 0.0;
    cl_fx[0] = 0;
    th_lo[0] = 0;
    th_hi[0] = 0;
    for (uint32_t c = 1; c <= window && c <= 64; c++) {
        double cf = (double)c;
        double l2 = log2(cf);
        cl[c] = cf * l2;
        cl_fx[c] = (uint32_t)llround(cl[c] * FX_SCALE);
        double tlo = cf * (l2 - locut) * FX_SCALE - 128.0;
        double thi = cf * (l2 - hicut) * FX_SCALE - 128.0;
        th_lo[c] = tlo > 0.0 ? (uint32_t)floor(tlo) : 0u;
        th_hi[c] = thi > 0.0 ? (uint32_t)floor(thi) : 0u;
    }
    cudaMemcpyToSymbol(c_clog2c, cl, (window + 1) * sizeof(double));
    cudaMemcpyToSymbol(c_clog2c_fx, cl_fx, (window + 1) * sizeof(uint32_t));
    cudaMemcpyToSymbol(c_thresh_lo_fx, th_lo, (window + 1) * sizeof(uint32_t));
    cudaMemcpyToSymbol(c_thresh_hi_fx, th_hi, (window + 1) * sizeof(uint32_t));
}

// Grow-only reusable GPU workspace
struct GpuBuffers {
    uint8_t  *d_seq = nullptr;
    size_t    seq_cap = 0;
    uint64_t *d_off = nullptr;
    uint32_t *d_len = nullptr;
    uint32_t *d_order = nullptr;
    size_t    nseq_cap = 0;
    uint32_t *d_out_sid = nullptr;
    uint32_t *d_out_from = nullptr;
    uint32_t *d_out_to = nullptr;
    size_t    hit_cap = 0;
    uint32_t *d_hit_count = nullptr;

    // Dust tile descriptors
    uint32_t *d_tile_sid = nullptr;
    uint32_t *d_tile_start = nullptr;
    uint32_t *d_tile_end = nullptr;
    size_t    tile_cap = 0;

    bool ensure_seq(size_t n) {
        if (n <= seq_cap) return true;
        if (d_seq) cudaFree(d_seq);
        size_t cap = n < 1024 ? 1024 : n;
        if (cudaMalloc(&d_seq, cap) != cudaSuccess) { d_seq = nullptr; seq_cap = 0; return false; }
        seq_cap = cap;
        return true;
    }
    bool ensure_nseq(size_t n) {
        if (n <= nseq_cap) return true;
        if (d_off) cudaFree(d_off);
        if (d_len) cudaFree(d_len);
        if (d_order) cudaFree(d_order);
        size_t cap = n < 256 ? 256 : n;
        if (cudaMalloc(&d_off, cap * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_len, cap * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_order, cap * sizeof(uint32_t)) != cudaSuccess) {
            if (d_off) cudaFree(d_off);
            if (d_len) cudaFree(d_len);
            if (d_order) cudaFree(d_order);
            d_off = nullptr; d_len = nullptr; d_order = nullptr; nseq_cap = 0;
            return false;
        }
        nseq_cap = cap;
        return true;
    }
    bool ensure_hits(size_t n) {
        if (!d_hit_count) {
            if (cudaMalloc(&d_hit_count, sizeof(uint32_t)) != cudaSuccess) return false;
        }
        if (n <= hit_cap) return true;
        if (d_out_sid) cudaFree(d_out_sid);
        if (d_out_from) cudaFree(d_out_from);
        if (d_out_to) cudaFree(d_out_to);
        size_t cap = n < 1024 ? 1024 : n;
        if (cudaMalloc(&d_out_sid, cap * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_out_from, cap * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_out_to, cap * sizeof(uint32_t)) != cudaSuccess) {
            if (d_out_sid) cudaFree(d_out_sid);
            if (d_out_from) cudaFree(d_out_from);
            if (d_out_to) cudaFree(d_out_to);
            d_out_sid = d_out_from = d_out_to = nullptr; hit_cap = 0;
            return false;
        }
        hit_cap = cap;
        return true;
    }
    bool ensure_tiles(size_t n) {
        if (n <= tile_cap) return true;
        if (d_tile_sid) cudaFree(d_tile_sid);
        if (d_tile_start) cudaFree(d_tile_start);
        if (d_tile_end) cudaFree(d_tile_end);
        size_t cap = n < 256 ? 256 : n;
        if (cudaMalloc(&d_tile_sid, cap * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_tile_start, cap * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_tile_end, cap * sizeof(uint32_t)) != cudaSuccess) {
            if (d_tile_sid) cudaFree(d_tile_sid);
            if (d_tile_start) cudaFree(d_tile_start);
            if (d_tile_end) cudaFree(d_tile_end);
            d_tile_sid = d_tile_start = d_tile_end = nullptr; tile_cap = 0;
            return false;
        }
        tile_cap = cap;
        return true;
    }
    void free_all() {
        if (d_seq) cudaFree(d_seq);
        if (d_off) cudaFree(d_off);
        if (d_len) cudaFree(d_len);
        if (d_order) cudaFree(d_order);
        if (d_out_sid) cudaFree(d_out_sid);
        if (d_out_from) cudaFree(d_out_from);
        if (d_out_to) cudaFree(d_out_to);
        if (d_hit_count) cudaFree(d_hit_count);
        if (d_tile_sid) cudaFree(d_tile_sid);
        if (d_tile_start) cudaFree(d_tile_start);
        if (d_tile_end) cudaFree(d_tile_end);
        d_seq = nullptr; d_off = nullptr; d_len = nullptr; d_order = nullptr;
        d_out_sid = d_out_from = d_out_to = nullptr; d_hit_count = nullptr;
        d_tile_sid = d_tile_start = d_tile_end = nullptr;
        seq_cap = nseq_cap = hit_cap = tile_cap = 0;
    }
};

static GpuBuffers g_buf;

// ==================== GPU EXACT SEG KERNEL ====================

__device__ __forceinline__ double gpu_lnfact(int n) {
    if (n < 512) return c_lnfact_f64[n];
    // Stirling + exact accumulation above 511 (extremely rare)
    double acc = c_lnfact_f64[511];
    for (int k = 512; k <= n; k++) acc += log((double)k);
    return acc;
}

__device__ __forceinline__ double gpu_eval_lnp0_large(const uint16_t counts[21], int sub_len) {
    uint16_t sv[SEG_ALPHA];
    int k = 0;
    for (int a = 0; a < SEG_ALPHA; a++) {
        uint16_t c = counts[a];
        if (c > 0) sv[k++] = c;
    }
    for (int i = 1; i < k; i++) {
        uint16_t v = sv[i];
        int j = i;
        while (j > 0 && sv[j - 1] < v) {
            sv[j] = sv[j - 1];
            j--;
        }
        sv[j] = v;
    }
    double lnperm = gpu_lnfact(sub_len);
    for (int i = 0; i < k; i++) lnperm -= gpu_lnfact((int)sv[i]);

    double lnass = c_lnfact_f64[SEG_ALPHA];
    if (k > 0) {
        int run = 1;
        for (int i = 1; i < k; i++) {
            if (sv[i] == sv[i - 1]) run++;
            else { lnass -= c_lnfact_f64[run]; run = 1; }
        }
        lnass -= c_lnfact_f64[run];
        lnass -= c_lnfact_f64[SEG_ALPHA - k];
    } else {
        lnass = 0.0;
    }
    return lnperm + (lnass - (double)sub_len * SEG_LN20);
}

__device__ __forceinline__ double gpu_eval_lnp0_small(const uint8_t counts[21], int sub_len) {
    uint8_t sv[SEG_ALPHA];
    int k = 0;
    for (int a = 0; a < SEG_ALPHA; a++) {
        uint8_t c = counts[a];
        if (c > 0) sv[k++] = c;
    }
    for (int i = 1; i < k; i++) {
        uint8_t v = sv[i];
        int j = i;
        while (j > 0 && sv[j - 1] < v) {
            sv[j] = sv[j - 1];
            j--;
        }
        sv[j] = v;
    }
    double lnperm = c_lnfact_f64[sub_len];
    for (int i = 0; i < k; i++) lnperm -= c_lnfact_f64[sv[i]];

    double lnass = c_lnfact_f64[SEG_ALPHA];
    if (k > 0) {
        int run = 1;
        for (int i = 1; i < k; i++) {
            if (sv[i] == sv[i - 1]) run++;
            else { lnass -= c_lnfact_f64[run]; run = 1; }
        }
        lnass -= c_lnfact_f64[run];
        lnass -= c_lnfact_f64[SEG_ALPHA - k];
    } else {
        lnass = 0.0;
    }
    return lnperm + (lnass - (double)sub_len * SEG_LN20);
}

__device__ void gpu_trim_segment(
    const uint8_t *seq,
    int raw_left,
    int raw_right,
    int *out_l,
    int *out_r
) {
    const uint8_t *seg = seq + raw_left;
    int seg_len = raw_right - raw_left + 1;
    if (seg_len <= 1) {
        *out_l = raw_left;
        *out_r = raw_right;
        return;
    }

    if (seg_len <= 100) {
        int min_len = seg_len > SEG_MAX_TRIM ? (seg_len - SEG_MAX_TRIM + 1) : 1;
        int best_l = 0;
        int best_r = seg_len - 1;
        double min_prob = 1e300;
        int32_t lf20 = c_lnfact_micro[SEG_ALPHA];
        uint8_t mult[101];

        for (int l = seg_len; l >= min_len; l--) {
            uint8_t counts[21];
            for (int a = 0; a < 21; a++) counts[a] = 0;
            for (int m = 0; m <= l; m++) mult[m] = 0;
            mult[0] = (uint8_t)SEG_ALPHA;

            int32_t perm_denom = 0;
            int32_t ass_denom = lf20;

            for (int j = 0; j < l; j++) {
                uint8_t idx = c_aa_lut[seg[j]];
                uint8_t old_c = counts[idx];
                counts[idx] = old_c + 1;
                if (idx < SEG_ALPHA) {
                    uint8_t new_c = old_c + 1;
                    perm_denom += c_lnfact_micro[new_c] - c_lnfact_micro[old_c];
                    uint8_t mo = mult[old_c];
                    mult[old_c] = mo - 1;
                    ass_denom += c_lnfact_micro[mo - 1] - c_lnfact_micro[mo];
                    uint8_t mn = mult[new_c];
                    mult[new_c] = mn + 1;
                    ass_denom += c_lnfact_micro[mn + 1] - c_lnfact_micro[mn];
                }
            }

            int32_t best_denom = perm_denom + ass_denom;
            uint8_t best_counts[21];
            for (int a = 0; a < 21; a++) best_counts[a] = counts[a];
            double best_p_tie = 1e300;
            int best_start = 0;

            for (int start = 1; start <= seg_len - l; start++) {
                uint8_t out_a = c_aa_lut[seg[start - 1]];
                uint8_t in_a  = c_aa_lut[seg[start + l - 1]];
                if (out_a != in_a) {
                    uint8_t old_c = counts[out_a];
                    counts[out_a] = old_c - 1;
                    if (out_a < SEG_ALPHA) {
                        uint8_t new_c = old_c - 1;
                        perm_denom += c_lnfact_micro[new_c] - c_lnfact_micro[old_c];
                        uint8_t mo = mult[old_c];
                        mult[old_c] = mo - 1;
                        ass_denom += c_lnfact_micro[mo - 1] - c_lnfact_micro[mo];
                        uint8_t mn = mult[new_c];
                        mult[new_c] = mn + 1;
                        ass_denom += c_lnfact_micro[mn + 1] - c_lnfact_micro[mn];
                    }
                    old_c = counts[in_a];
                    counts[in_a] = old_c + 1;
                    if (in_a < SEG_ALPHA) {
                        uint8_t new_c = old_c + 1;
                        perm_denom += c_lnfact_micro[new_c] - c_lnfact_micro[old_c];
                        uint8_t mo = mult[old_c];
                        mult[old_c] = mo - 1;
                        ass_denom += c_lnfact_micro[mo - 1] - c_lnfact_micro[mo];
                        uint8_t mn = mult[new_c];
                        mult[new_c] = mn + 1;
                        ass_denom += c_lnfact_micro[mn + 1] - c_lnfact_micro[mn];
                    }
                }
                int32_t denom = perm_denom + ass_denom;
                if (denom > best_denom) {
                    best_denom = denom;
                    for (int a = 0; a < 21; a++) best_counts[a] = counts[a];
                    best_p_tie = 1e300;
                    best_start = start;
                } else if (denom == best_denom) {
                    if (best_p_tie == 1e300) {
                        best_p_tie = gpu_eval_lnp0_small(best_counts, l);
                    }
                    double p_cur = gpu_eval_lnp0_small(counts, l);
                    if (p_cur < best_p_tie) {
                        best_p_tie = p_cur;
                        for (int a = 0; a < 21; a++) best_counts[a] = counts[a];
                        best_start = start;
                    }
                }
            }

            double p = (best_p_tie != 1e300) ? best_p_tie : gpu_eval_lnp0_small(best_counts, l);
            if (p < min_prob) {
                min_prob = p;
                best_l = best_start;
                best_r = best_start + l - 1;
            }
        }
        *out_l = raw_left + best_l;
        *out_r = raw_left + best_r;
        return;
    }

    int min_len = seg_len - SEG_MAX_TRIM + 1;
    int best_l = 0;
    int best_r = seg_len - 1;
    double min_prob = 1e300;
    for (int l = seg_len; l >= min_len; l--) {
        uint16_t counts[21];
        for (int a = 0; a < 21; a++) counts[a] = 0;
        for (int j = 0; j < l; j++) counts[c_aa_lut[seg[j]]]++;
        double best_p_len = gpu_eval_lnp0_large(counts, l);
        int best_start_len = 0;
        for (int start = 1; start <= seg_len - l; start++) {
            uint8_t out_a = c_aa_lut[seg[start - 1]];
            uint8_t in_a  = c_aa_lut[seg[start + l - 1]];
            if (out_a != in_a) {
                counts[out_a]--;
                counts[in_a]++;
            }
            double p = gpu_eval_lnp0_large(counts, l);
            if (p < best_p_len) {
                best_p_len = p;
                best_start_len = start;
            }
        }
        if (best_p_len < min_prob) {
            min_prob = best_p_len;
            best_l = best_start_len;
            best_r = best_start_len + l - 1;
        }
    }
    *out_l = raw_left + best_l;
    *out_r = raw_left + best_r;
}

__device__ __forceinline__ double gpu_window_entropy_exact(const uint8_t counts[21], int w) {
    uint32_t bogus = counts[20];
    if (bogus > SEG_MAX_BOGUS || w <= (int)bogus) return -1.0;
    int valid = w - (int)bogus;
    double sum_cl = 0.0;
    for (int a = 0; a < SEG_ALPHA; a++) {
        uint8_t c = counts[a];
        if (c > 1) sum_cl += c_clog2c[c];
    }
    double h = (c_clog2c[valid] - sum_cl) / (double)valid;
    return h < 0.0 ? 0.0 : h;
}

__device__ void gpu_segseq_region(
    const uint8_t *base_seq,
    int init_len,
    int w,
    double locut,
    double hicut,
    uint32_t sid,
    uint32_t *out_sid,
    uint32_t *out_from,
    uint32_t *out_to,
    uint32_t max_hits,
    uint32_t *d_hit_count
) {
    // Explicit stack eliminates device recursion while preserving exact depth-first order.
    struct Frame {
        int base_offset;
        int len;
        int lowlim;
        int i;
        int emit_l;
        int emit_r;
        bool has_pending_emit;
    };
    Frame stack[8];
    int sp = 0;
    stack[sp++] = Frame{0, init_len, 0, 0, 0, 0, false};

    while (sp > 0) {
        Frame &fr = stack[sp - 1];
        if (fr.has_pending_emit) {
            uint32_t slot = atomicAdd(d_hit_count, 1u);
            if (slot < max_hits) {
                out_sid[slot] = sid;
                out_from[slot] = (uint32_t)fr.emit_l;
                out_to[slot] = (uint32_t)fr.emit_r;
            }
            fr.has_pending_emit = false;
        }

        int base_offset = fr.base_offset;
        int len = fr.len;
        if (len < w) { sp--; continue; }
        const uint8_t *seq = base_seq + base_offset;
        const int n_win = len - w + 1;
        const int downset = (w + 1) / 2 - 1;

        // Pure INT32 fixed-point fast-path: skips ~50%+ of proteins with ZERO FP64 ops!
        if (fr.i == 0 && fr.lowlim == 0) {
            uint8_t counts[21];
            for (int a = 0; a < 21; a++) counts[a] = 0;
            uint32_t sum_fx = 0;
            for (int j = 0; j < w; j++) {
                uint8_t a = c_aa_lut[seq[j]];
                uint8_t c = counts[a];
                counts[a] = c + 1;
                if (a < SEG_ALPHA) sum_fx += c_clog2c_fx[c + 1] - c_clog2c_fx[c];
            }
            bool found = false;
            if (counts[20] <= SEG_MAX_BOGUS && w > (int)counts[20]) {
                if (sum_fx >= c_thresh_lo_fx[w - counts[20]]) found = true;
            }
            for (int k = 1; !found && k < n_win; k++) {
                uint8_t out_a = c_aa_lut[seq[k - 1]];
                uint8_t in_a  = c_aa_lut[seq[k + w - 1]];
                if (out_a != in_a) {
                    uint8_t co = counts[out_a];
                    counts[out_a] = co - 1;
                    if (out_a < SEG_ALPHA) sum_fx += c_clog2c_fx[co - 1] - c_clog2c_fx[co];
                    uint8_t ci = counts[in_a];
                    counts[in_a] = ci + 1;
                    if (in_a < SEG_ALPHA) sum_fx += c_clog2c_fx[ci + 1] - c_clog2c_fx[ci];
                }
                if (counts[20] <= SEG_MAX_BOGUS && w > (int)counts[20]) {
                    if (sum_fx >= c_thresh_lo_fx[w - counts[20]]) found = true;
                }
            }
            if (!found) { sp--; continue; }
        }

        // Streaming SEG with INT32 fixed-point filter + exact FP64 check ONLY when sum_fx >= thresh_hi_fx!
        int lowlim = fr.lowlim;
        int i = fr.i;
        uint8_t counts[21];
        uint32_t sum_fx = 0;
        int run_lo = -1;
        bool win_valid = false;
        bool pushed_child = false;

        while (i < n_win) {
            if (!win_valid) {
                for (int a = 0; a < 21; a++) counts[a] = 0;
                sum_fx = 0;
                for (int j = 0; j < w; j++) {
                    uint8_t a = c_aa_lut[seq[i + j]];
                    uint8_t c = counts[a];
                    counts[a] = c + 1;
                    if (a < SEG_ALPHA) sum_fx += c_clog2c_fx[c + 1] - c_clog2c_fx[c];
                }
                run_lo = -1;
                win_valid = true;
            } else {
                uint8_t out_a = c_aa_lut[seq[i - 1]];
                uint8_t in_a  = c_aa_lut[seq[i + w - 1]];
                if (out_a != in_a) {
                    uint8_t co = counts[out_a];
                    counts[out_a] = co - 1;
                    if (out_a < SEG_ALPHA) sum_fx += c_clog2c_fx[co - 1] - c_clog2c_fx[co];
                    uint8_t ci = counts[in_a];
                    counts[in_a] = ci + 1;
                    if (in_a < SEG_ALPHA) sum_fx += c_clog2c_fx[ci + 1] - c_clog2c_fx[ci];
                }
            }

            uint32_t bogus = counts[20];
            if (bogus > SEG_MAX_BOGUS || w <= (int)bogus || sum_fx < c_thresh_hi_fx[w - bogus]) {
                run_lo = -1;
                i++;
                continue;
            }
            double h = gpu_window_entropy_exact(counts, w);
            if (h < 0.0 || h > hicut) {
                run_lo = -1;
                i++;
                continue;
            }
            if (run_lo < 0) run_lo = i;

            if (h <= locut) {
                int loi = run_lo < lowlim ? lowlim : run_lo;
                int hii = i;
                while (hii + 1 < n_win) {
                    int nxt = hii + 1;
                    uint8_t out_a = c_aa_lut[seq[nxt - 1]];
                    uint8_t in_a  = c_aa_lut[seq[nxt + w - 1]];
                    if (out_a != in_a) {
                        uint8_t co = counts[out_a];
                        counts[out_a] = co - 1;
                        if (out_a < SEG_ALPHA) sum_fx += c_clog2c_fx[co - 1] - c_clog2c_fx[co];
                        uint8_t ci = counts[in_a];
                        counts[in_a] = ci + 1;
                        if (in_a < SEG_ALPHA) sum_fx += c_clog2c_fx[ci + 1] - c_clog2c_fx[ci];
                    }
                    uint32_t b2 = counts[20];
                    if (b2 > SEG_MAX_BOGUS || w <= (int)b2 || sum_fx < c_thresh_hi_fx[w - b2]) break;
                    double hn = gpu_window_entropy_exact(counts, w);
                    if (hn < 0.0 || hn > hicut) break;
                    hii = nxt;
                }

                int raw_left = loi;
                int raw_right = hii + w - 1;
                int trim_l = raw_left, trim_r = raw_right;
                gpu_trim_segment(seq, raw_left, raw_right, &trim_l, &trim_r);

                int next_pos = (hii < trim_r ? hii : trim_r) + 1;
                if (sp < 8 && trim_l > raw_left && trim_l > lowlim + downset && (trim_l - lowlim) >= w) {
                    fr.lowlim = next_pos;
                    fr.i = next_pos;
                    fr.emit_l = base_offset + trim_l;
                    fr.emit_r = base_offset + trim_r;
                    fr.has_pending_emit = true;
                    stack[sp++] = Frame{base_offset + lowlim, trim_l - lowlim, 0, 0, 0, 0, false};
                    pushed_child = true;
                    break;
                }

                uint32_t slot = atomicAdd(d_hit_count, 1u);
                if (slot < max_hits) {
                    out_sid[slot] = sid;
                    out_from[slot] = (uint32_t)(base_offset + trim_l);
                    out_to[slot] = (uint32_t)(base_offset + trim_r);
                }

                lowlim = next_pos;
                i = next_pos;
                win_valid = false;
            } else {
                i++;
            }
        }
        if (!pushed_child) sp--;
    }
}

__global__ void seg_batch_kernel(
    const uint8_t *flat_ascii,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    const uint32_t *seq_order,
    uint32_t num_seqs,
    int window,
    double locut,
    double hicut,
    uint32_t *out_sid,
    uint32_t *out_from,
    uint32_t *out_to,
    uint32_t max_hits,
    uint32_t *d_hit_count
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_seqs) return;
    uint32_t sid = seq_order[tid];
    int len = (int)seq_lens[sid];
    if (len < window) return;
    const uint8_t *seq = flat_ascii + seq_offsets[sid];
    gpu_segseq_region(
        seq, len, window, locut, hicut, sid,
        out_sid, out_from, out_to, max_hits, d_hit_count
    );
}

// ==================== GPU EXACT SDUST KERNEL ====================

struct GpuPerfect {
    uint32_t start;
    uint32_t finish;
    uint32_t r;
    uint32_t l;
};

__device__ __forceinline__ uint8_t gpu_triplet_at(const uint8_t *seq, uint32_t idx) {
    uint8_t b0 = c_dna_lut[seq[idx]];
    uint8_t b1 = c_dna_lut[seq[idx + 1]];
    uint8_t b2 = c_dna_lut[seq[idx + 2]];
    return (uint8_t)((b0 << 4) | (b1 << 2) | b2);
}

__global__ void dust_tiles_kernel(
    const uint8_t *flat_ascii,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    const uint32_t *tile_sid,
    const uint32_t *tile_start,
    const uint32_t *tile_end,
    uint32_t num_tiles,
    uint32_t window,
    uint32_t level,
    uint32_t r_min,
    uint32_t *out_sid,
    uint32_t *out_from,
    uint32_t *out_to,
    uint32_t max_hits,
    uint32_t *d_hit_count
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_tiles) return;

    uint32_t sid = tile_sid[tid];
    uint32_t emit_start = tile_start[tid];
    uint32_t emit_end = tile_end[tid];
    uint32_t seq_len = seq_lens[sid];
    if (seq_len < 3 || emit_start >= emit_end) return;

    const uint8_t *seq = flat_ascii + seq_offsets[sid];
    uint32_t n_tri = seq_len - 2;
    uint32_t w_tri = window - 2; // <= 126

    uint32_t run_start = emit_start > w_tri ? emit_start - w_tri : 0;
    uint32_t run_end = emit_end + w_tri;
    if (run_end > n_tri) run_end = n_tri;

    uint16_t c_w[64];
    uint16_t c_v[64];
    for (int k = 0; k < 64; k++) { c_w[k] = 0; c_v[k] = 0; }
    uint32_t r_w = 0, r_v = 0;
    uint32_t w_start = run_start;
    uint32_t l_pos = run_start;

    // Ring buffer of last `w_tri` triplets (size 128 power-of-2 mask)
    uint8_t tri_ring[128];
    GpuPerfect p_list[128];
    GpuPerfect p_scratch[128];
    p_list[0] = GpuPerfect{0, 0, 0, 0};
    int p_len = 0;

    auto save_at = [&](uint32_t target_start) {
        if (p_len > 0 && p_list[p_len - 1].start == target_start) {
            uint32_t max_fin = p_list[p_len - 1].finish;
            p_len--;
            while (p_len > 0 && p_list[p_len - 1].start == target_start) {
                if (p_list[p_len - 1].finish > max_fin) max_fin = p_list[p_len - 1].finish;
                p_len--;
            }
            if (target_start >= emit_start && target_start < emit_end) {
                uint32_t slot = atomicAdd(d_hit_count, 1u);
                if (slot < max_hits) {
                    out_sid[slot] = sid;
                    out_from[slot] = target_start;
                    out_to[slot] = max_fin + 2;
                }
            }
        }
    };

    for (uint32_t t = run_start; t < run_end; t++) {
        if (t - w_start >= w_tri) {
            save_at(w_start);
            uint8_t old_tri = tri_ring[w_start & 127];
            uint16_t cw = c_w[old_tri] - 1;
            c_w[old_tri] = cw;
            r_w -= (uint32_t)cw;
            if (l_pos == w_start) {
                uint16_t cv = c_v[old_tri] - 1;
                c_v[old_tri] = cv;
                r_v -= (uint32_t)cv;
                l_pos++;
            }
            w_start++;
        }

        uint8_t cur = gpu_triplet_at(seq, t);
        tri_ring[t & 127] = cur;

        uint16_t prev_cw = c_w[cur];
        r_w += (uint32_t)prev_cw;
        c_w[cur] = prev_cw + 1;

        uint16_t prev_cv = c_v[cur];
        r_v += (uint32_t)prev_cv;
        c_v[cur] = prev_cv + 1;

        while (r_v >= r_min && l_pos <= t) {
            uint8_t rem = tri_ring[l_pos & 127];
            uint16_t cv = c_v[rem] - 1;
            c_v[rem] = cv;
            r_v -= (uint32_t)cv;
            l_pos++;
        }

        if (prev_cw == 0 || l_pos <= w_start) continue;
        uint32_t min_l = t - (l_pos - 1);
        if (10u * r_w <= level * min_l) continue;

        uint16_t cc[64];
        for (int k = 0; k < 64; k++) cc[k] = c_v[k];
        uint32_t r = r_v;

        int p_idx = 0;
        uint32_t max_r = level;
        uint32_t max_l = 10u;

        while (p_idx < p_len && p_list[p_idx].start >= l_pos) {
            GpuPerfect p = p_list[p_idx];
            if ((uint64_t)p.r * (uint64_t)max_l > (uint64_t)max_r * (uint64_t)p.l) {
                max_r = p.r;
                max_l = p.l;
            }
            p_idx++;
        }

        int s_len = 0;
        int prev_emit = 0;
        bool inserted = false;

        uint32_t j = l_pos;
        while (j > w_start) {
            j--;
            uint8_t tj = tri_ring[j & 127];
            uint16_t c = cc[tj];
            r += (uint32_t)c;
            cc[tj] = c + 1;

            while (p_idx < p_len && p_list[p_idx].start >= j) {
                GpuPerfect p = p_list[p_idx];
                if ((uint64_t)p.r * (uint64_t)max_l > (uint64_t)max_r * (uint64_t)p.l) {
                    max_r = p.r;
                    max_l = p.l;
                }
                p_idx++;
            }

            uint32_t l = t - j;
            uint64_t lhs = (uint64_t)r * (uint64_t)max_l;
            uint64_t rhs = (uint64_t)max_r * (uint64_t)l;
            bool is_perf = (max_l == 10u && max_r == level) ? (lhs > rhs) : (lhs >= rhs);
            if (is_perf) {
                max_r = r;
                max_l = l;
                // Copy entries strictly before any existing entry with start == j,
                // replacing any dominated entry at start == j (guarantees p_len <= w_tri < 128!).
                int copy_end = p_idx;
                while (copy_end > prev_emit && p_list[copy_end - 1].start == j) {
                    copy_end--;
                }
                for (int q = prev_emit; q < copy_end; q++) p_scratch[s_len++] = p_list[q];
                p_scratch[s_len++] = GpuPerfect{j, t, r, l};
                prev_emit = p_idx;
                inserted = true;
            }
        }

        if (inserted) {
            for (int q = prev_emit; q < p_len; q++) p_scratch[s_len++] = p_list[q];
            for (int q = 0; q < s_len; q++) p_list[q] = p_scratch[q];
            p_len = s_len;
        }
    }

    while (p_len > 0) {
        save_at(p_list[p_len - 1].start);
    }
}

// ==================== EXPORTED C ABI ====================

extern "C" {

EXPORT int blastmask_cuda_probe(
    int *dev_count,
    char *name_buf,
    size_t name_cap,
    int *cc_major,
    int *cc_minor
) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        if (dev_count) *dev_count = 0;
        return BLASTMASK_CUDA_ERR_NO_DEV;
    }
    if (dev_count) *dev_count = count;
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) return BLASTMASK_CUDA_ERR_RUNTIME;
    if (name_buf && name_cap > 0) {
        snprintf(name_buf, name_cap, "%s", prop.name);
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return BLASTMASK_CUDA_OK;
}

EXPORT const char *blastmask_cuda_flavor(void) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    return "cuda13";
#elif defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    return "cuda12";
#else
    return "cuda";
#endif
}

EXPORT int blastmask_cuda_seg_batch(
    const uint8_t *flat_ascii,
    size_t flat_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t num_seqs,
    uint32_t window,
    double locut,
    double hicut,
    uint32_t *out_sid,
    uint32_t *out_from,
    uint32_t *out_to,
    uint32_t max_hits,
    uint32_t *hit_count
) {
    if (num_seqs == 0 || flat_len == 0) {
        if (hit_count) *hit_count = 0;
        return BLASTMASK_CUDA_OK;
    }
    if (window == 0 || window > 64) return BLASTMASK_CUDA_ERR_RUNTIME;

    init_static_luts();
    upload_seg_window_tables(window, locut, hicut);

    if (!g_buf.ensure_seq(flat_len) ||
        !g_buf.ensure_nseq(num_seqs) ||
        !g_buf.ensure_hits(max_hits)) {
        return BLASTMASK_CUDA_ERR_RUNTIME;
    }

    // Group similar-length proteins into warps (descending length) to eliminate
    // warp divergence and tail stragglers on ultra-long proteins like Titin.
    std::vector<uint32_t> h_order(num_seqs);
    for (uint32_t i = 0; i < num_seqs; i++) h_order[i] = i;
    std::sort(h_order.begin(), h_order.end(), [&](uint32_t a, uint32_t b) {
        return seq_lens[a] > seq_lens[b];
    });

    if (cudaMemcpy(g_buf.d_seq, flat_ascii, flat_len, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_buf.d_off, seq_offsets, num_seqs * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_buf.d_len, seq_lens, num_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_buf.d_order, h_order.data(), num_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_buf.d_hit_count, 0, sizeof(uint32_t)) != cudaSuccess) {
        return BLASTMASK_CUDA_ERR_RUNTIME;
    }

    const int block = 256;
    const int grid = (int)((num_seqs + block - 1) / block);
    seg_batch_kernel<<<grid, block>>>(
        g_buf.d_seq, g_buf.d_off, g_buf.d_len, g_buf.d_order, num_seqs,
        (int)window, locut, hicut,
        g_buf.d_out_sid, g_buf.d_out_from, g_buf.d_out_to,
        max_hits, g_buf.d_hit_count
    );
    cudaError_t kerr = cudaGetLastError();
    if (kerr != cudaSuccess) {
        fprintf(stderr, "blastmask_cuda_dust_batch launch error: %s\n", cudaGetErrorString(kerr));
        return BLASTMASK_CUDA_ERR_RUNTIME;
    }
    kerr = cudaDeviceSynchronize();
    if (kerr != cudaSuccess) {
        fprintf(stderr, "blastmask_cuda_dust_batch sync error: %s\n", cudaGetErrorString(kerr));
        return BLASTMASK_CUDA_ERR_RUNTIME;
    }

    uint32_t total = 0;
    if (cudaMemcpy(&total, g_buf.d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return BLASTMASK_CUDA_ERR_RUNTIME;
    }
    if (hit_count) *hit_count = total;
    if (total > max_hits) {
        return BLASTMASK_CUDA_ERR_OVERFLOW;
    }
    if (total > 0) {
        if (cudaMemcpy(out_sid, g_buf.d_out_sid, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_from, g_buf.d_out_from, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_to, g_buf.d_out_to, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return BLASTMASK_CUDA_ERR_RUNTIME;
        }
    }
    return BLASTMASK_CUDA_OK;
}

EXPORT int blastmask_cuda_dust_batch(
    const uint8_t *flat_ascii,
    size_t flat_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t num_seqs,
    uint32_t window,
    uint32_t level,
    uint32_t *out_sid,
    uint32_t *out_from,
    uint32_t *out_to,
    uint32_t max_hits,
    uint32_t *hit_count
) {
    if (num_seqs == 0 || flat_len == 0) {
        if (hit_count) *hit_count = 0;
        return BLASTMASK_CUDA_OK;
    }
    if (window < 3 || window > 128) return BLASTMASK_CUDA_ERR_RUNTIME;

    init_static_luts();

    std::vector<uint32_t> h_tsid, h_tstart, h_tend;
    h_tsid.reserve((flat_len / DUST_TILE) + num_seqs);
    h_tstart.reserve((flat_len / DUST_TILE) + num_seqs);
    h_tend.reserve((flat_len / DUST_TILE) + num_seqs);

    for (uint32_t s = 0; s < num_seqs; s++) {
        uint32_t slen = seq_lens[s];
        if (slen < 3) continue;
        uint32_t n_tri = slen - 2;
        for (uint32_t pos = 0; pos < n_tri; pos += DUST_TILE) {
            uint32_t end = pos + DUST_TILE;
            if (end > n_tri) end = n_tri;
            h_tsid.push_back(s);
            h_tstart.push_back(pos);
            h_tend.push_back(end);
        }
    }
    uint32_t num_tiles = (uint32_t)h_tsid.size();
    if (num_tiles == 0) {
        if (hit_count) *hit_count = 0;
        return BLASTMASK_CUDA_OK;
    }

    if (!g_buf.ensure_seq(flat_len) ||
        !g_buf.ensure_nseq(num_seqs) ||
        !g_buf.ensure_tiles(num_tiles) ||
        !g_buf.ensure_hits(max_hits)) {
        return BLASTMASK_CUDA_ERR_RUNTIME;
    }

    if (cudaMemcpy(g_buf.d_seq, flat_ascii, flat_len, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_buf.d_off, seq_offsets, num_seqs * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_buf.d_len, seq_lens, num_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_buf.d_tile_sid, h_tsid.data(), num_tiles * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_buf.d_tile_start, h_tstart.data(), num_tiles * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_buf.d_tile_end, h_tend.data(), num_tiles * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_buf.d_hit_count, 0, sizeof(uint32_t)) != cudaSuccess) {
        return BLASTMASK_CUDA_ERR_RUNTIME;
    }

    uint32_t l_min = level / 5u;
    uint32_t r_min = (level * l_min) / 10u + 1u;

    const int block = 128;
    const int grid = (int)((num_tiles + block - 1) / block);
    dust_tiles_kernel<<<grid, block>>>(
        g_buf.d_seq, g_buf.d_off, g_buf.d_len,
        g_buf.d_tile_sid, g_buf.d_tile_start, g_buf.d_tile_end,
        num_tiles, window, level, r_min,
        g_buf.d_out_sid, g_buf.d_out_from, g_buf.d_out_to,
        max_hits, g_buf.d_hit_count
    );
    cudaError_t kerr = cudaGetLastError();
    if (kerr != cudaSuccess) {
        fprintf(stderr, "blastmask_cuda_dust_batch launch error: %s\n", cudaGetErrorString(kerr));
        return BLASTMASK_CUDA_ERR_RUNTIME;
    }
    kerr = cudaDeviceSynchronize();
    if (kerr != cudaSuccess) {
        fprintf(stderr, "blastmask_cuda_dust_batch sync error: %s\n", cudaGetErrorString(kerr));
        return BLASTMASK_CUDA_ERR_RUNTIME;
    }

    uint32_t total = 0;
    if (cudaMemcpy(&total, g_buf.d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return BLASTMASK_CUDA_ERR_RUNTIME;
    }
    if (hit_count) *hit_count = total;
    if (total > max_hits) {
        return BLASTMASK_CUDA_ERR_OVERFLOW;
    }
    if (total > 0) {
        if (cudaMemcpy(out_sid, g_buf.d_out_sid, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_from, g_buf.d_out_from, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_to, g_buf.d_out_to, total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return BLASTMASK_CUDA_ERR_RUNTIME;
        }
    }
    return BLASTMASK_CUDA_OK;
}

EXPORT void blastmask_cuda_cleanup(void) {
    g_buf.free_all();
    g_luts_init = false;
}

} // extern "C"
