#include "enzymm_cuda.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WARP_SIZE 32
#define WARPS_PER_BLOCK 4
#define THREADS_PER_BLOCK (WARP_SIZE * WARPS_PER_BLOCK)

struct GpuCand {
    uint32_t mol_idx;
    uint32_t tpl_idx;
    uint32_t atom_idx[ENZYMM_MAX_TPL_ATOMS];
};

__device__ __forceinline__ int upper_pair_offset(int dim, int r1, int r2) {
    return (r1 * (2 * dim - r1 - 1)) / 2 + (r2 - r1 - 1);
}

__device__ __forceinline__ int upper_pair_any(int dim, int ra, int rb) {
    int r1 = ra < rb ? ra : rb;
    int r2 = ra < rb ? rb : ra;
    return upper_pair_offset(dim, r1, r2);
}

__device__ __forceinline__ bool passes_intra(
    const GpuTripCold &c,
    const float lo[3],
    const float hi[3]
) {
    return c.d01 >= lo[0] && c.d01 <= hi[0] &&
           c.d02 >= lo[1] && c.d02 <= hi[1] &&
           c.d12 >= lo[2] && c.d12 <= hi[2];
}

__device__ __forceinline__ float d2_f32(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x1 - x2;
    float dy = y1 - y2;
    float dz = z1 - z2;
    return dx * dx + dy * dy + dz * dz;
}

/* Load 16-byte hot triplet in ONE 128-bit vectorized instruction! */
__device__ __forceinline__ GpuTripHot load_hot(const GpuTripHot * __restrict__ ptr, uint32_t idx) {
    float4 v = __ldg(reinterpret_cast<const float4 *>(ptr + idx));
    GpuTripHot h;
    h.x0 = v.x;
    h.y0 = v.y;
    h.z0 = v.z;
    h.res_seq = __float_as_int(v.w);
    return h;
}

/* Fast HOT-only prefilter: checks ONLY res_seq (in ignore_residues mode) and atom-(0,0) squared distance! */
__device__ __forceinline__ bool check_hot_pair(
    const GpuTripHot &ha,
    const GpuTripHot &hb,
    float lo0,
    float hi0,
    int ignore_chain_mode
) {
    if (ignore_chain_mode == 0 && ha.res_seq == hb.res_seq) return false;
    float d2 = d2_f32(ha.x0, ha.y0, ha.z0, hb.x0, hb.y0, hb.z0);
    return (d2 >= lo0 && d2 <= hi0);
}

/* Complete COLD check of remaining 8 atom pairs + chain constraint (only called on ~3% passing hot check!). */
__device__ __forceinline__ bool check_cold_pair(
    const GpuGeomTpl &tpl,
    const float * __restrict__ lo2_upper,
    const float * __restrict__ hi2_upper,
    int r_a, const GpuTripHot &ha, const GpuTripCold &ca,
    int r_b, const GpuTripHot &hb, const GpuTripCold &cb,
    int ignore_chain_mode
) {
    if (ignore_chain_mode != 0) {
        bool tpl_same = (tpl.res_chain[r_a] == tpl.res_chain[r_b]);
        bool q_same   = (ca.chain_id == cb.chain_id);
        if (tpl_same != q_same) return false;
        if (q_same && ha.res_seq == hb.res_seq) return false;
    }

    int dim = (int)tpl.dim;
    int r1 = r_a < r_b ? r_a : r_b;
    int r2 = r_a < r_b ? r_b : r_a;
    int poff = (int)tpl.upper_pair_base + upper_pair_offset(dim, r1, r2);
    const float *lo = lo2_upper + poff * 9;
    const float *hi = hi2_upper + poff * 9;

    const GpuTripHot  &h1 = (r_a < r_b) ? ha : hb;
    const GpuTripCold &c1 = (r_a < r_b) ? ca : cb;
    const GpuTripHot  &h2 = (r_a < r_b) ? hb : ha;
    const GpuTripCold &c2 = (r_a < r_b) ? cb : ca;

    float d2 = d2_f32(c1.x1, c1.y1, c1.z1, c2.x1, c2.y1, c2.z1);
    if (d2 < lo[4] || d2 > hi[4]) return false;
    d2 = d2_f32(c1.x2, c1.y2, c1.z2, c2.x2, c2.y2, c2.z2);
    if (d2 < lo[8] || d2 > hi[8]) return false;

    d2 = d2_f32(h1.x0, h1.y0, h1.z0, c2.x1, c2.y1, c2.z1);
    if (d2 < lo[1] || d2 > hi[1]) return false;
    d2 = d2_f32(h1.x0, h1.y0, h1.z0, c2.x2, c2.y2, c2.z2);
    if (d2 < lo[2] || d2 > hi[2]) return false;
    d2 = d2_f32(c1.x1, c1.y1, c1.z1, h2.x0, h2.y0, h2.z0);
    if (d2 < lo[3] || d2 > hi[3]) return false;
    d2 = d2_f32(c1.x1, c1.y1, c1.z1, c2.x2, c2.y2, c2.z2);
    if (d2 < lo[5] || d2 > hi[5]) return false;
    d2 = d2_f32(c1.x2, c1.y2, c1.z2, h2.x0, h2.y0, h2.z0);
    if (d2 < lo[6] || d2 > hi[6]) return false;
    d2 = d2_f32(c1.x2, c1.y2, c1.z2, c2.x1, c2.y1, c2.z1);
    if (d2 < lo[7] || d2 > hi[7]) return false;

    return true;
}

__device__ __forceinline__ bool check_full_pair(
    const GpuGeomTpl &tpl,
    const float * __restrict__ lo2_upper,
    const float * __restrict__ hi2_upper,
    int r_a, const GpuTripHot &ha, const GpuTripCold &ca,
    int r_b, const GpuTripHot &hb, const GpuTripCold &cb,
    int ignore_chain_mode
) {
    int poff = (int)tpl.upper_pair_base + upper_pair_any((int)tpl.dim, r_a, r_b);
    if (!check_hot_pair(ha, hb, lo2_upper[poff * 9], hi2_upper[poff * 9], ignore_chain_mode)) {
        return false;
    }
    return check_cold_pair(tpl, lo2_upper, hi2_upper, r_a, ha, ca, r_b, hb, cb, ignore_chain_mode);
}

__device__ __forceinline__ uint32_t lower_bound_x0(
    const GpuTripHot * __restrict__ hot,
    uint32_t beg,
    uint32_t end,
    float x_val
) {
    uint32_t lo = beg, hi = end;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (__ldg(&hot[mid].x0) < x_val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ uint32_t upper_bound_x0(
    const GpuTripHot * __restrict__ hot,
    uint32_t beg,
    uint32_t end,
    float x_val
) {
    uint32_t lo = beg, hi = end;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (__ldg(&hot[mid].x0) <= x_val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/* =========================================================================
 * STAGE 1A: dim in 2..4 — 100% COALESCED cooperative warp scan over hot[i1]!
 * All 32 lanes share t0 -> uniform binary search wb1..we1 -> contiguous float4 loads!
 * ========================================================================= */
__global__ void enzymm_geom_dim24_kernel(
    int n_work,
    const GpuWorkItem * __restrict__ work,
    int n_specs,
    const uint32_t * __restrict__ spec_off,
    const GpuTripHot * __restrict__ hot_trips,
    const GpuTripCold * __restrict__ cold_trips,
    const GpuGeomTpl * __restrict__ tpls,
    const float * __restrict__ lo2_upper,
    const float * __restrict__ hi2_upper,
    const float * __restrict__ dmax00_upper,
    int ignore_chain_mode,
    int max_cands_cap,
    GpuCand * __restrict__ cands_out,
    int * __restrict__ n_cands_out
) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int w_idx       = blockIdx.x * WARPS_PER_BLOCK + warp_in_blk;
    if (w_idx >= n_work) return;

    const GpuWorkItem wi = work[w_idx];
    const GpuGeomTpl tpl = tpls[wi.tpl_idx];
    const int dim = (int)tpl.dim;
    const int mol_base = (int)wi.mol_idx * n_specs;

    const int r0 = (int)wi.ro[0];
    const int r1 = (int)wi.ro[1];
    const uint32_t b0 = spec_off[mol_base + (int)tpl.res_spec_id[r0]];
    const uint32_t b1 = spec_off[mol_base + (int)tpl.res_spec_id[r1]];
    const uint32_t e1 = spec_off[mol_base + (int)tpl.res_spec_id[r1] + 1];

    const uint32_t b2 = (dim >= 3) ? spec_off[mol_base + (int)tpl.res_spec_id[(int)wi.ro[2]]] : 0;
    const uint32_t e2 = (dim >= 3) ? spec_off[mol_base + (int)tpl.res_spec_id[(int)wi.ro[2]] + 1] : 0;
    const uint32_t b3 = (dim == 4) ? spec_off[mol_base + (int)tpl.res_spec_id[(int)wi.ro[3]]] : 0;
    const uint32_t e3 = (dim == 4) ? spec_off[mol_base + (int)tpl.res_spec_id[(int)wi.ro[3]] + 1] : 0;

    const int p01 = (int)tpl.upper_pair_base + upper_pair_any(dim, r0, r1);
    const float d01 = dmax00_upper[p01];
    const float lo01_0 = lo2_upper[p01 * 9];
    const float hi01_0 = hi2_upper[p01 * 9];

    const int r2 = (dim >= 3) ? (int)wi.ro[2] : 0;
    const int p02 = (dim >= 3) ? ((int)tpl.upper_pair_base + upper_pair_any(dim, r0, r2)) : 0;
    const int p12 = (dim >= 3) ? ((int)tpl.upper_pair_base + upper_pair_any(dim, r1, r2)) : 0;
    const float d02 = (dim >= 3) ? dmax00_upper[p02] : 0.0f;
    const float d12 = (dim >= 3) ? dmax00_upper[p12] : 0.0f;
    const float lo02_0 = (dim >= 3) ? lo2_upper[p02 * 9] : 0.0f;
    const float hi02_0 = (dim >= 3) ? hi2_upper[p02 * 9] : 0.0f;
    const float lo12_0 = (dim >= 3) ? lo2_upper[p12 * 9] : 0.0f;
    const float hi12_0 = (dim >= 3) ? hi2_upper[p12 * 9] : 0.0f;

    const int r3 = (dim == 4) ? (int)wi.ro[3] : 0;
    const int p03 = (dim == 4) ? ((int)tpl.upper_pair_base + upper_pair_any(dim, r0, r3)) : 0;
    const int p13 = (dim == 4) ? ((int)tpl.upper_pair_base + upper_pair_any(dim, r1, r3)) : 0;
    const int p23 = (dim == 4) ? ((int)tpl.upper_pair_base + upper_pair_any(dim, r2, r3)) : 0;
    const float d03 = (dim == 4) ? dmax00_upper[p03] : 0.0f;
    const float d13 = (dim == 4) ? dmax00_upper[p13] : 0.0f;
    const float d23 = (dim == 4) ? dmax00_upper[p23] : 0.0f;
    const float lo03_0 = (dim == 4) ? lo2_upper[p03 * 9] : 0.0f;
    const float hi03_0 = (dim == 4) ? hi2_upper[p03 * 9] : 0.0f;
    const float lo13_0 = (dim == 4) ? lo2_upper[p13 * 9] : 0.0f;
    const float hi13_0 = (dim == 4) ? hi2_upper[p13 * 9] : 0.0f;
    const float lo23_0 = (dim == 4) ? lo2_upper[p23 * 9] : 0.0f;
    const float hi23_0 = (dim == 4) ? hi2_upper[p23 * 9] : 0.0f;

    /* All 32 lanes iterate i0 in lockstep -> 6-lane parallel binary search + coalesced hot[i1] + lazy cold! */
    uint32_t cur_wb1 = b1;
    uint32_t cur_wb2 = b2;
    uint32_t cur_wb3 = b3;
    for (uint32_t i0 = wi.i0_beg; i0 < wi.i0_end; ++i0) {
        const GpuTripHot h0 = load_hot(hot_trips, b0 + i0);

        /* Run up to 6 binary searches IN PARALLEL on lanes 0..5! */
        uint32_t bres = 0u;
        if (lane == 0) {
            bres = (e1 - cur_wb1 <= 32u) ? cur_wb1 : lower_bound_x0(hot_trips, cur_wb1, e1, h0.x0 - d01);
        } else if (lane == 1) {
            bres = (e1 - cur_wb1 <= 32u) ? e1 : upper_bound_x0(hot_trips, cur_wb1, e1, h0.x0 + d01);
        } else if (lane == 2 && dim >= 3) {
            bres = (e2 - cur_wb2 <= 16u) ? cur_wb2 : lower_bound_x0(hot_trips, cur_wb2, e2, h0.x0 - d02);
        } else if (lane == 3 && dim >= 3) {
            bres = (e2 - cur_wb2 <= 16u) ? e2 : upper_bound_x0(hot_trips, cur_wb2, e2, h0.x0 + d02);
        } else if (lane == 4 && dim == 4) {
            bres = (e3 - cur_wb3 <= 16u) ? cur_wb3 : lower_bound_x0(hot_trips, cur_wb3, e3, h0.x0 - d03);
        } else if (lane == 5 && dim == 4) {
            bres = (e3 - cur_wb3 <= 16u) ? e3 : upper_bound_x0(hot_trips, cur_wb3, e3, h0.x0 + d03);
        }
        uint32_t wb1 = __shfl_sync(0xffffffffu, bres, 0);
        uint32_t we1 = __shfl_sync(0xffffffffu, bres, 1);
        cur_wb1 = wb1;
        if (wb1 >= we1) continue;

        uint32_t wb2_0 = 0u, we2_0 = 0u;
        if (dim >= 3) {
            wb2_0 = __shfl_sync(0xffffffffu, bres, 2);
            we2_0 = __shfl_sync(0xffffffffu, bres, 3);
            cur_wb2 = wb2_0;
            if (wb2_0 >= we2_0) continue;
        }
        uint32_t wb3_0 = 0u, we3_0 = 0u;
        if (dim == 4) {
            wb3_0 = __shfl_sync(0xffffffffu, bres, 4);
            we3_0 = __shfl_sync(0xffffffffu, bres, 5);
            cur_wb3 = wb3_0;
            if (wb3_0 >= we3_0) continue;
        }

        bool c0_loaded = false;
        GpuTripCold c0;

        /* 100% coalesced 16-byte float4 reads across all 32 lanes; skip cold loads if warp finds no hot hit! */
        for (uint32_t i1_base = wb1; i1_base < we1; i1_base += WARP_SIZE) {
            uint32_t i1 = i1_base + (uint32_t)lane;
            GpuTripHot h1;
            bool hot_ok = false;
            if (i1 < we1) {
                h1 = load_hot(hot_trips, i1);
                hot_ok = check_hot_pair(h0, h1, lo01_0, hi01_0, ignore_chain_mode);
            }
            if (!__any_sync(0xffffffffu, hot_ok)) continue;

            if (!c0_loaded) {
                c0 = cold_trips[b0 + i0];
                if (!passes_intra(c0, tpl.lo2_intra[r0], tpl.hi2_intra[r0])) break;
                c0_loaded = true;
            }
            if (!hot_ok) continue;

            const GpuTripCold c1 = cold_trips[i1];
            if (!passes_intra(c1, tpl.lo2_intra[r1], tpl.hi2_intra[r1])) continue;
            if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r0, h0, c0, r1, h1, c1, ignore_chain_mode)) continue;

            if (dim == 2) {
                int slot = atomicAdd(n_cands_out, 1);
                if (slot < max_cands_cap) {
                    GpuCand &c = cands_out[slot];
                    c.mol_idx = wi.mol_idx;
                    c.tpl_idx = wi.tpl_idx;
                    c.atom_idx[3 * r0 + 0] = c0.a0; c.atom_idx[3 * r0 + 1] = c0.a1; c.atom_idx[3 * r0 + 2] = c0.a2;
                    c.atom_idx[3 * r1 + 0] = c1.a0; c.atom_idx[3 * r1 + 1] = c1.a1; c.atom_idx[3 * r1 + 2] = c1.a2;
                }
                continue;
            }

            float xlo2 = fmaxf(h0.x0 - d02, h1.x0 - d12);
            float xhi2 = fminf(h0.x0 + d02, h1.x0 + d12);
            if (xlo2 > xhi2) continue;
            uint32_t wb2 = (we2_0 - wb2_0 <= 16u) ? wb2_0 : lower_bound_x0(hot_trips, wb2_0, we2_0, xlo2);
            uint32_t we2 = (we2_0 - wb2_0 <= 16u) ? we2_0 : upper_bound_x0(hot_trips, wb2, we2_0, xhi2);
            if (wb2 >= we2) continue;

            if (dim == 3) {
                for (uint32_t i2 = wb2; i2 < we2; ++i2) {
                    const GpuTripHot h2 = load_hot(hot_trips, i2);
                    if (!check_hot_pair(h0, h2, lo02_0, hi02_0, ignore_chain_mode)) continue;
                    if (!check_hot_pair(h1, h2, lo12_0, hi12_0, ignore_chain_mode)) continue;
                    const GpuTripCold c2 = cold_trips[i2];
                    if (!passes_intra(c2, tpl.lo2_intra[r2], tpl.hi2_intra[r2])) continue;
                    if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r0, h0, c0, r2, h2, c2, ignore_chain_mode)) continue;
                    if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r1, h1, c1, r2, h2, c2, ignore_chain_mode)) continue;
                    int slot = atomicAdd(n_cands_out, 1);
                    if (slot < max_cands_cap) {
                        GpuCand &c = cands_out[slot];
                        c.mol_idx = wi.mol_idx;
                        c.tpl_idx = wi.tpl_idx;
                        c.atom_idx[3 * r0 + 0] = c0.a0; c.atom_idx[3 * r0 + 1] = c0.a1; c.atom_idx[3 * r0 + 2] = c0.a2;
                        c.atom_idx[3 * r1 + 0] = c1.a0; c.atom_idx[3 * r1 + 1] = c1.a1; c.atom_idx[3 * r1 + 2] = c1.a2;
                        c.atom_idx[3 * r2 + 0] = c2.a0; c.atom_idx[3 * r2 + 1] = c2.a1; c.atom_idx[3 * r2 + 2] = c2.a2;
                    }
                }
            } else {
                float xlo3_01 = fmaxf(h0.x0 - d03, h1.x0 - d13);
                float xhi3_01 = fminf(h0.x0 + d03, h1.x0 + d13);
                if (xlo3_01 > xhi3_01) continue;
                uint32_t wb3_01 = (we3_0 - wb3_0 <= 16u) ? wb3_0 : lower_bound_x0(hot_trips, wb3_0, we3_0, xlo3_01);
                uint32_t we3_01 = (we3_0 - wb3_0 <= 16u) ? we3_0 : upper_bound_x0(hot_trips, wb3_01, we3_0, xhi3_01);
                if (wb3_01 >= we3_01) continue;

                for (uint32_t i2 = wb2; i2 < we2; ++i2) {
                    const GpuTripHot h2 = load_hot(hot_trips, i2);
                    if (!check_hot_pair(h0, h2, lo02_0, hi02_0, ignore_chain_mode)) continue;
                    if (!check_hot_pair(h1, h2, lo12_0, hi12_0, ignore_chain_mode)) continue;
                    const GpuTripCold c2 = cold_trips[i2];
                    if (!passes_intra(c2, tpl.lo2_intra[r2], tpl.hi2_intra[r2])) continue;
                    if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r0, h0, c0, r2, h2, c2, ignore_chain_mode)) continue;
                    if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r1, h1, c1, r2, h2, c2, ignore_chain_mode)) continue;

                    float xlo3 = fmaxf(xlo3_01, h2.x0 - d23);
                    float xhi3 = fminf(xhi3_01, h2.x0 + d23);
                    if (xlo3 > xhi3) continue;
                    uint32_t wb3 = (we3_01 - wb3_01 <= 16u) ? wb3_01 : lower_bound_x0(hot_trips, wb3_01, we3_01, xlo3);
                    uint32_t we3 = (we3_01 - wb3_01 <= 16u) ? we3_01 : upper_bound_x0(hot_trips, wb3, we3_01, xhi3);
                    for (uint32_t i3 = wb3; i3 < we3; ++i3) {
                        const GpuTripHot h3 = load_hot(hot_trips, i3);
                        if (!check_hot_pair(h0, h3, lo03_0, hi03_0, ignore_chain_mode)) continue;
                        if (!check_hot_pair(h1, h3, lo13_0, hi13_0, ignore_chain_mode)) continue;
                        if (!check_hot_pair(h2, h3, lo23_0, hi23_0, ignore_chain_mode)) continue;
                        const GpuTripCold c3 = cold_trips[i3];
                        if (!passes_intra(c3, tpl.lo2_intra[r3], tpl.hi2_intra[r3])) continue;
                        if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r0, h0, c0, r3, h3, c3, ignore_chain_mode)) continue;
                        if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r1, h1, c1, r3, h3, c3, ignore_chain_mode)) continue;
                        if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r2, h2, c2, r3, h3, c3, ignore_chain_mode)) continue;
                        int slot = atomicAdd(n_cands_out, 1);
                        if (slot < max_cands_cap) {
                            GpuCand &c = cands_out[slot];
                            c.mol_idx = wi.mol_idx;
                            c.tpl_idx = wi.tpl_idx;
                            c.atom_idx[3 * r0 + 0] = c0.a0; c.atom_idx[3 * r0 + 1] = c0.a1; c.atom_idx[3 * r0 + 2] = c0.a2;
                            c.atom_idx[3 * r1 + 0] = c1.a0; c.atom_idx[3 * r1 + 1] = c1.a1; c.atom_idx[3 * r1 + 2] = c1.a2;
                            c.atom_idx[3 * r2 + 0] = c2.a0; c.atom_idx[3 * r2 + 1] = c2.a1; c.atom_idx[3 * r2 + 2] = c2.a2;
                            c.atom_idx[3 * r3 + 0] = c3.a0; c.atom_idx[3 * r3 + 1] = c3.a1; c.atom_idx[3 * r3 + 2] = c3.a2;
                        }
                    }
                }
            }
        }
    }
}

/* =========================================================================
 * STAGE 1B: dim in 5..8 — 100% COALESCED cooperative warp scan + Hot/Cold!
 * ========================================================================= */
__global__ void enzymm_geom_dim58_kernel(
    int n_work,
    const GpuWorkItem * __restrict__ work,
    int n_specs,
    const uint32_t * __restrict__ spec_off,
    const GpuTripHot * __restrict__ hot_trips,
    const GpuTripCold * __restrict__ cold_trips,
    const GpuGeomTpl * __restrict__ tpls,
    const float * __restrict__ lo2_upper,
    const float * __restrict__ hi2_upper,
    const float * __restrict__ dmax00_upper,
    int ignore_chain_mode,
    int max_cands_cap,
    GpuCand * __restrict__ cands_out,
    int * __restrict__ n_cands_out,
    int max_overflow_cap,
    GpuOverflowPair * __restrict__ overflow_out,
    int * __restrict__ n_overflow_out
) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int w_idx       = blockIdx.x * WARPS_PER_BLOCK + warp_in_blk;
    if (w_idx >= n_work) return;

    const GpuWorkItem wi = work[w_idx];
    const GpuGeomTpl tpl = tpls[wi.tpl_idx];
    const int dim = (int)tpl.dim;
    const int mol_base = (int)wi.mol_idx * n_specs;

    uint32_t bo[ENZYMM_MAX_TPL_RES], eo[ENZYMM_MAX_TPL_RES];
    for (int d = 0; d < dim; ++d) {
        int sid = (int)tpl.res_spec_id[(int)wi.ro[d]];
        bo[d] = spec_off[mol_base + sid];
        eo[d] = spec_off[mol_base + sid + 1];
    }

    const int r0 = (int)wi.ro[0];
    const int r1 = (int)wi.ro[1];
    const int r2 = (int)wi.ro[2];
    const int p01 = (int)tpl.upper_pair_base + upper_pair_any(dim, r0, r1);
    const int p02 = (int)tpl.upper_pair_base + upper_pair_any(dim, r0, r2);
    const int p12 = (int)tpl.upper_pair_base + upper_pair_any(dim, r1, r2);
    const float d01 = dmax00_upper[p01];
    const float d02 = dmax00_upper[p02];
    const float d12 = dmax00_upper[p12];
    const float lo01_0 = lo2_upper[p01 * 9], hi01_0 = hi2_upper[p01 * 9];
    const float lo02_0 = lo2_upper[p02 * 9], hi02_0 = hi2_upper[p02 * 9];
    const float lo12_0 = lo2_upper[p12 * 9], hi12_0 = hi2_upper[p12 * 9];

    bool lane_ov = false;

    uint32_t cur_wb1 = bo[1];
    for (uint32_t i0 = wi.i0_beg; i0 < wi.i0_end; ++i0) {
        const GpuTripHot h0 = load_hot(hot_trips, bo[0] + i0);

        uint32_t wb1 = cur_wb1, we1 = eo[1];
        if (eo[1] - cur_wb1 > 32u) {
            if (lane == 0) {
                wb1 = lower_bound_x0(hot_trips, cur_wb1, eo[1], h0.x0 - d01);
            } else if (lane == 1) {
                we1 = upper_bound_x0(hot_trips, cur_wb1, eo[1], h0.x0 + d01);
            }
            wb1 = __shfl_sync(0xffffffffu, wb1, 0);
            we1 = __shfl_sync(0xffffffffu, we1, 1);
            cur_wb1 = wb1;
        }
        if (wb1 >= we1) continue;

        bool c0_loaded = false;
        GpuTripCold c0;

        /* 100% coalesced 16-byte float4 reads on hot[i1]; defer cold & d>=2 searches until (h0,h1) passes! */
        for (uint32_t i1_base = wb1; i1_base < we1; i1_base += WARP_SIZE) {
            uint32_t i1 = i1_base + (uint32_t)lane;
            GpuTripHot h1;
            bool hot_ok = false;
            if (i1 < we1) {
                h1 = load_hot(hot_trips, i1);
                hot_ok = check_hot_pair(h0, h1, lo01_0, hi01_0, ignore_chain_mode);
            }
            if (!__any_sync(0xffffffffu, hot_ok)) continue;

            if (!c0_loaded) {
                c0 = cold_trips[bo[0] + i0];
                if (!passes_intra(c0, tpl.lo2_intra[r0], tpl.hi2_intra[r0])) break;
                c0_loaded = true;
            }
            if (!hot_ok) continue;

            const GpuTripCold c1 = cold_trips[i1];
            if (!passes_intra(c1, tpl.lo2_intra[r1], tpl.hi2_intra[r1])) continue;
            if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r0, h0, c0, r1, h1, c1, ignore_chain_mode)) continue;

            float xlo2 = fmaxf(h0.x0 - d02, h1.x0 - d12);
            float xhi2 = fminf(h0.x0 + d02, h1.x0 + d12);
            if (xlo2 > xhi2) continue;
            uint32_t wb2 = (eo[2] - bo[2] <= 16u) ? bo[2] : lower_bound_x0(hot_trips, bo[2], eo[2], xlo2);
            uint32_t we2 = (eo[2] - bo[2] <= 16u) ? eo[2] : upper_bound_x0(hot_trips, wb2, eo[2], xhi2);
            if (wb2 >= we2) continue;

            for (uint32_t i2 = wb2; i2 < we2; ++i2) {
                const GpuTripHot h2 = load_hot(hot_trips, i2);
                if (!check_hot_pair(h0, h2, lo02_0, hi02_0, ignore_chain_mode)) continue;
                if (!check_hot_pair(h1, h2, lo12_0, hi12_0, ignore_chain_mode)) continue;
                const GpuTripCold c2 = cold_trips[i2];
                if (!passes_intra(c2, tpl.lo2_intra[r2], tpl.hi2_intra[r2])) continue;
                if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r0, h0, c0, r2, h2, c2, ignore_chain_mode)) continue;
                if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r1, h1, c1, r2, h2, c2, ignore_chain_mode)) continue;

                uint32_t cands[5][16];
                uint8_t ccnt[5];
                bool dead = false;
                for (int d = 3; d < dim; ++d) {
                    int rd = (int)wi.ro[d];
                    int p0d = (int)tpl.upper_pair_base + upper_pair_any(dim, r0, rd);
                    int p1d = (int)tpl.upper_pair_base + upper_pair_any(dim, r1, rd);
                    int p2d = (int)tpl.upper_pair_base + upper_pair_any(dim, r2, rd);
                    float d0d = dmax00_upper[p0d];
                    float d1d = dmax00_upper[p1d];
                    float d2d = dmax00_upper[p2d];
                    float xl = fmaxf(fmaxf(h0.x0 - d0d, h1.x0 - d1d), h2.x0 - d2d);
                    float xh = fminf(fminf(h0.x0 + d0d, h1.x0 + d1d), h2.x0 + d2d);
                    if (xl > xh) { dead = true; break; }
                    uint32_t wb = (eo[d] - bo[d] <= 16u) ? bo[d] : lower_bound_x0(hot_trips, bo[d], eo[d], xl);
                    uint32_t we = (eo[d] - bo[d] <= 16u) ? eo[d] : upper_bound_x0(hot_trips, wb, eo[d], xh);
                    int cc = 0;
                    for (uint32_t k = wb; k < we; ++k) {
                        const GpuTripHot hd = load_hot(hot_trips, k);
                        if (!check_hot_pair(h0, hd, lo2_upper[p0d * 9], hi2_upper[p0d * 9], ignore_chain_mode)) continue;
                        if (!check_hot_pair(h1, hd, lo2_upper[p1d * 9], hi2_upper[p1d * 9], ignore_chain_mode)) continue;
                        if (!check_hot_pair(h2, hd, lo2_upper[p2d * 9], hi2_upper[p2d * 9], ignore_chain_mode)) continue;
                        const GpuTripCold cd = cold_trips[k];
                        if (!passes_intra(cd, tpl.lo2_intra[rd], tpl.hi2_intra[rd])) continue;
                        if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r0, h0, c0, rd, hd, cd, ignore_chain_mode)) continue;
                        if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r1, h1, c1, rd, hd, cd, ignore_chain_mode)) continue;
                        if (!check_cold_pair(tpl, lo2_upper, hi2_upper, r2, h2, c2, rd, hd, cd, ignore_chain_mode)) continue;
                        if (cc < 16) {
                            cands[d - 3][cc++] = k;
                        } else {
                            lane_ov = true;
                            dead = true;
                            break;
                        }
                    }
                    if (dead || cc == 0) { dead = true; break; }
                    ccnt[d - 3] = (uint8_t)cc;
                }
                if (dead) continue;

                uint32_t placed_idx[5];
                uint8_t pos[5];
                int d_rel = 0;
                int n_rem = dim - 3;
                pos[0] = 0;
                while (d_rel >= 0) {
                    if (pos[d_rel] >= ccnt[d_rel]) {
                        --d_rel;
                        continue;
                    }
                    uint32_t k_idx = cands[d_rel][pos[d_rel]++];
                    const GpuTripHot hd = load_hot(hot_trips, k_idx);
                    const GpuTripCold cd = cold_trips[k_idx];
                    int rd = (int)wi.ro[d_rel + 3];
                    bool ok = true;
                    for (int p = 0; p < d_rel; ++p) {
                        uint32_t pidx = placed_idx[p];
                        const GpuTripHot hp = load_hot(hot_trips, pidx);
                        const GpuTripCold cp = cold_trips[pidx];
                        if (!check_full_pair(tpl, lo2_upper, hi2_upper, (int)wi.ro[p + 3], hp, cp, rd, hd, cd, ignore_chain_mode)) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) continue;
                    placed_idx[d_rel] = k_idx;
                    if (d_rel == n_rem - 1) {
                        int slot = atomicAdd(n_cands_out, 1);
                        if (slot < max_cands_cap) {
                            GpuCand &c = cands_out[slot];
                            c.mol_idx = wi.mol_idx;
                            c.tpl_idx = wi.tpl_idx;
                            c.atom_idx[3 * r0 + 0] = c0.a0; c.atom_idx[3 * r0 + 1] = c0.a1; c.atom_idx[3 * r0 + 2] = c0.a2;
                            c.atom_idx[3 * r1 + 0] = c1.a0; c.atom_idx[3 * r1 + 1] = c1.a1; c.atom_idx[3 * r1 + 2] = c1.a2;
                            c.atom_idx[3 * r2 + 0] = c2.a0; c.atom_idx[3 * r2 + 1] = c2.a1; c.atom_idx[3 * r2 + 2] = c2.a2;
                            for (int p = 0; p < n_rem; ++p) {
                                int rp = (int)wi.ro[p + 3];
                                const GpuTripCold cp = cold_trips[placed_idx[p]];
                                c.atom_idx[3 * rp + 0] = cp.a0;
                                c.atom_idx[3 * rp + 1] = cp.a1;
                                c.atom_idx[3 * rp + 2] = cp.a2;
                            }
                        }
                    } else {
                        ++d_rel;
                        pos[d_rel] = 0;
                    }
                }
            }
        }
    }

    if (__any_sync(0xffffffffu, lane_ov)) {
        if (lane == 0) {
            int slot = atomicAdd(n_overflow_out, 1);
            if (slot < max_overflow_cap) {
                overflow_out[slot] = {wi.mol_idx, wi.tpl_idx};
            }
        }
    }
}

/* =========================================================================
 * STAGE 2: Batched exact FP64 pairwise distance verification +
 *          exact FP64 Horn-Kabsch 4x4 Jacobi eigensolver (det = +1)
 * ========================================================================= */
__global__ void enzymm_kabsch_score_kernel(
    int n_cands,
    const GpuCand * __restrict__ cands,
    const GpuAtomCoord * __restrict__ atoms,
    const GpuScoreTpl * __restrict__ score_tpls,
    int max_hits_cap,
    GpuHitOut * __restrict__ hits_out,
    int * __restrict__ n_hits_out
) {
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= n_cands) return;

    const GpuCand cand = cands[cid];
    const GpuScoreTpl *tpl = &score_tpls[cand.tpl_idx];
    const int m = (int)tpl->dim * 3;
    const double dc = tpl->distance_cutoff;
    const double mdd = tpl->max_dynamic_distance;

    for (int i = 0; i < m; ++i) {
        const GpuAtomCoord ai = atoms[cand.atom_idx[i]];
        double wi = tpl->dist_weight[i];
        double tx_i = tpl->coords[i][0], ty_i = tpl->coords[i][1], tz_i = tpl->coords[i][2];
        for (int j = i + 1; j < m; ++j) {
            const GpuAtomCoord aj = atoms[cand.atom_idx[j]];
            double tol = dc + wi + tpl->dist_weight[j];
            if (tol > mdd) tol = mdd;
            double dtx = tx_i - tpl->coords[j][0];
            double dty = ty_i - tpl->coords[j][1];
            double dtz = tz_i - tpl->coords[j][2];
            double dt  = sqrt(dtx * dtx + dty * dty + dtz * dtz);
            double dlo = dt - tol;
            if (dlo < 0.0) dlo = 0.0;
            double dhi = dt + tol;

            double dqx = ai.x - aj.x;
            double dqy = ai.y - aj.y;
            double dqz = ai.z - aj.z;
            double dq2 = dqx * dqx + dqy * dqy + dqz * dqz;
            if (dq2 < dlo * dlo || dq2 > dhi * dhi) {
                return;
            }
        }
    }

    double cq0 = 0.0, cq1 = 0.0, cq2 = 0.0;
    double ct0 = 0.0, ct1 = 0.0, ct2 = 0.0;
    for (int i = 0; i < m; ++i) {
        const GpuAtomCoord a = atoms[cand.atom_idx[i]];
        cq0 += a.x; cq1 += a.y; cq2 += a.z;
        ct0 += tpl->coords[i][0];
        ct1 += tpl->coords[i][1];
        ct2 += tpl->coords[i][2];
    }
    double inv_m = 1.0 / (double)m;
    cq0 *= inv_m; cq1 *= inv_m; cq2 *= inv_m;
    ct0 *= inv_m; ct1 *= inv_m; ct2 *= inv_m;

    double sxx = 0.0, sxy = 0.0, sxz = 0.0;
    double syx = 0.0, syy = 0.0, syz = 0.0;
    double szx = 0.0, szy = 0.0, szz = 0.0;
    double norm_sum = 0.0;

    for (int i = 0; i < m; ++i) {
        const GpuAtomCoord a = atoms[cand.atom_idx[i]];
        double x0 = a.x - cq0, x1 = a.y - cq1, x2 = a.z - cq2;
        double y0 = tpl->coords[i][0] - ct0;
        double y1 = tpl->coords[i][1] - ct1;
        double y2 = tpl->coords[i][2] - ct2;
        norm_sum += x0 * x0 + x1 * x1 + x2 * x2 + y0 * y0 + y1 * y1 + y2 * y2;
        sxx += x0 * y0; sxy += x0 * y1; sxz += x0 * y2;
        syx += x1 * y0; syy += x1 * y1; syz += x1 * y2;
        szx += x2 * y0; szy += x2 * y1; szz += x2 * y2;
    }

    double K[4][4];
    K[0][0] =  sxx + syy + szz;
    K[0][1] =  syz - szy;
    K[0][2] =  szx - sxz;
    K[0][3] =  sxy - syx;
    K[1][0] =  K[0][1];
    K[1][1] =  sxx - syy - szz;
    K[1][2] =  sxy + syx;
    K[1][3] =  szx + sxz;
    K[2][0] =  K[0][2];
    K[2][1] =  K[1][2];
    K[2][2] = -sxx + syy - szz;
    K[2][3] =  syz + szy;
    K[3][0] =  K[0][3];
    K[3][1] =  K[1][3];
    K[3][2] =  K[2][3];
    K[3][3] = -sxx - syy + szz;

    for (int sweep = 0; sweep < 32; ++sweep) {
        double off = fabs(K[0][1]) + fabs(K[0][2]) + fabs(K[0][3]) +
                     fabs(K[1][2]) + fabs(K[1][3]) + fabs(K[2][3]);
        if (off < 1e-15) break;
        for (int p = 0; p < 3; ++p) {
            for (int q = p + 1; q < 4; ++q) {
                double apq = K[p][q];
                if (fabs(apq) < 1e-16) continue;
                double app = K[p][p];
                double aqq = K[q][q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                K[p][p] = app - t * apq;
                K[q][q] = aqq + t * apq;
                K[p][q] = 0.0;
                K[q][p] = 0.0;

                for (int k = 0; k < 4; ++k) {
                    if (k == p || k == q) continue;
                    double akp = K[k][p];
                    double akq = K[k][q];
                    K[k][p] = c * akp - s * akq;
                    K[p][k] = K[k][p];
                    K[k][q] = s * akp + c * akq;
                    K[q][k] = K[k][q];
                }
            }
        }
    }

    double lmax = K[0][0];
    if (K[1][1] > lmax) lmax = K[1][1];
    if (K[2][2] > lmax) lmax = K[2][2];
    if (K[3][3] > lmax) lmax = K[3][3];

    double ssd = norm_sum - 2.0 * lmax;
    if (ssd < 0.0) ssd = 0.0;
    double rmsd = sqrt(ssd * inv_m);

    if (rmsd <= tpl->rmsd_threshold) {
        int slot = atomicAdd(n_hits_out, 1);
        if (slot < max_hits_cap) {
            GpuHitOut &out = hits_out[slot];
            out.mol_idx = cand.mol_idx;
            out.tpl_idx = cand.tpl_idx;
            out.rmsd    = rmsd;
            for (int k = 0; k < m; ++k) {
                out.atom_orig_idx[k] = atoms[cand.atom_idx[k]].orig_idx;
            }
            for (int k = m; k < ENZYMM_MAX_TPL_ATOMS; ++k) {
                out.atom_orig_idx[k] = 0;
            }
        }
    }
}

struct EnzymmCudaCtx {
    int device_id;
    char device_name[256];
    size_t vram_bytes;
    int n_templates;
    int n_specs;
    cudaStream_t stream;

    GpuGeomTpl  *d_geom_tpls;
    GpuScoreTpl *d_score_tpls;
    float *d_lo2_upper;
    float *d_hi2_upper;
    float *d_dmax00_upper;

    uint32_t *d_spec_off;
    int cap_spec_off;
    GpuTripHot *d_hot;
    int cap_hot;
    GpuTripCold *d_cold;
    int cap_cold;
    GpuAtomCoord *d_atoms;
    int cap_atoms;
    GpuWorkItem *d_work24;
    int cap_work24;
    GpuWorkItem *d_work58;
    int cap_work58;
    GpuCand *d_cands;
    int cap_cands;
    int *d_n_cands;
    GpuHitOut *d_hits;
    int cap_hits;
    int *d_n_hits;
    GpuOverflowPair *d_overflow;
    int cap_overflow;
    int *d_n_overflow;
};

static void set_err(char *buf, size_t len, const char *msg, cudaError_t err) {
    if (!buf || len == 0) return;
    snprintf(buf, len, "%s: %s", msg, cudaGetErrorString(err));
}

template <typename T>
static cudaError_t ensure_cap(T **ptr, int *cap, int need) {
    if (need <= *cap) return cudaSuccess;
    if (*ptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
    }
    int new_cap = need + (need >> 2) + 256;
    cudaError_t err = cudaMalloc(ptr, (size_t)new_cap * sizeof(T));
    if (err == cudaSuccess) *cap = new_cap;
    else *cap = 0;
    return err;
}

extern "C" void *enzymm_cuda_create(
    int device_id,
    int n_templates,
    int n_specs,
    const GpuGeomTpl *geom_tpls,
    const GpuScoreTpl *score_tpls,
    int n_upper_pairs,
    const float *lo2_upper_9,
    const float *hi2_upper_9,
    const float *dmax00_upper,
    char *err_buf,
    size_t err_buf_len
) {
    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count <= 0) {
        set_err(err_buf, err_buf_len, "no CUDA device available", err);
        return nullptr;
    }
    if (device_id < 0 || device_id >= dev_count) {
        if (err_buf && err_buf_len) {
            snprintf(err_buf, err_buf_len, "invalid device_id %d (count=%d)", device_id, dev_count);
        }
        return nullptr;
    }
    err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        set_err(err_buf, err_buf_len, "cudaSetDevice failed", err);
        return nullptr;
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) {
        set_err(err_buf, err_buf_len, "cudaGetDeviceProperties failed", err);
        return nullptr;
    }

    EnzymmCudaCtx *ctx = (EnzymmCudaCtx *)calloc(1, sizeof(EnzymmCudaCtx));
    if (!ctx) return nullptr;
    ctx->device_id = device_id;
    snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", prop.name);
    ctx->vram_bytes = prop.totalGlobalMem;
    ctx->n_templates = n_templates;
    ctx->n_specs = n_specs;

    err = cudaStreamCreate(&ctx->stream);
    if (err != cudaSuccess) {
        set_err(err_buf, err_buf_len, "cudaStreamCreate failed", err);
        free(ctx);
        return nullptr;
    }

    if (n_templates > 0) {
        size_t g_bytes = (size_t)n_templates * sizeof(GpuGeomTpl);
        size_t s_bytes = (size_t)n_templates * sizeof(GpuScoreTpl);
        if ((err = cudaMalloc(&ctx->d_geom_tpls, g_bytes)) != cudaSuccess ||
            (err = cudaMalloc(&ctx->d_score_tpls, s_bytes)) != cudaSuccess) {
            set_err(err_buf, err_buf_len, "cudaMalloc templates failed", err);
            enzymm_cuda_destroy(ctx);
            return nullptr;
        }
        cudaMemcpyAsync(ctx->d_geom_tpls, geom_tpls, g_bytes, cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(ctx->d_score_tpls, score_tpls, s_bytes, cudaMemcpyHostToDevice, ctx->stream);
    }
    if (n_upper_pairs > 0) {
        size_t p9_bytes = (size_t)n_upper_pairs * 9 * sizeof(float);
        size_t p1_bytes = (size_t)n_upper_pairs * sizeof(float);
        if ((err = cudaMalloc(&ctx->d_lo2_upper, p9_bytes)) != cudaSuccess ||
            (err = cudaMalloc(&ctx->d_hi2_upper, p9_bytes)) != cudaSuccess ||
            (err = cudaMalloc(&ctx->d_dmax00_upper, p1_bytes)) != cudaSuccess) {
            set_err(err_buf, err_buf_len, "cudaMalloc pair tables failed", err);
            enzymm_cuda_destroy(ctx);
            return nullptr;
        }
        cudaMemcpyAsync(ctx->d_lo2_upper, lo2_upper_9, p9_bytes, cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(ctx->d_hi2_upper, hi2_upper_9, p9_bytes, cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(ctx->d_dmax00_upper, dmax00_upper, p1_bytes, cudaMemcpyHostToDevice, ctx->stream);
    }

    if ((err = cudaMalloc(&ctx->d_n_cands, sizeof(int))) != cudaSuccess ||
        (err = cudaMalloc(&ctx->d_n_hits, sizeof(int))) != cudaSuccess ||
        (err = cudaMalloc(&ctx->d_n_overflow, sizeof(int))) != cudaSuccess) {
        set_err(err_buf, err_buf_len, "cudaMalloc counters failed", err);
        enzymm_cuda_destroy(ctx);
        return nullptr;
    }

    cudaStreamSynchronize(ctx->stream);
    return ctx;
}

extern "C" void enzymm_cuda_destroy(void *handle) {
    if (!handle) return;
    EnzymmCudaCtx *ctx = (EnzymmCudaCtx *)handle;
    cudaSetDevice(ctx->device_id);
    if (ctx->d_geom_tpls) cudaFree(ctx->d_geom_tpls);
    if (ctx->d_score_tpls) cudaFree(ctx->d_score_tpls);
    if (ctx->d_lo2_upper) cudaFree(ctx->d_lo2_upper);
    if (ctx->d_hi2_upper) cudaFree(ctx->d_hi2_upper);
    if (ctx->d_dmax00_upper) cudaFree(ctx->d_dmax00_upper);
    if (ctx->d_spec_off) cudaFree(ctx->d_spec_off);
    if (ctx->d_hot) cudaFree(ctx->d_hot);
    if (ctx->d_cold) cudaFree(ctx->d_cold);
    if (ctx->d_atoms) cudaFree(ctx->d_atoms);
    if (ctx->d_work24) cudaFree(ctx->d_work24);
    if (ctx->d_work58) cudaFree(ctx->d_work58);
    if (ctx->d_cands) cudaFree(ctx->d_cands);
    if (ctx->d_n_cands) cudaFree(ctx->d_n_cands);
    if (ctx->d_hits) cudaFree(ctx->d_hits);
    if (ctx->d_n_hits) cudaFree(ctx->d_n_hits);
    if (ctx->d_overflow) cudaFree(ctx->d_overflow);
    if (ctx->d_n_overflow) cudaFree(ctx->d_n_overflow);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}

extern "C" const char *enzymm_cuda_device_name(const void *handle) {
    if (!handle) return "unknown";
    return ((const EnzymmCudaCtx *)handle)->device_name;
}

extern "C" size_t enzymm_cuda_vram_bytes(const void *handle) {
    if (!handle) return 0;
    return ((const EnzymmCudaCtx *)handle)->vram_bytes;
}

extern "C" int enzymm_cuda_search_batch(
    void *handle,
    int n_mols,
    const uint32_t *spec_off,
    int n_triplets,
    const GpuTripHot *hot_trips,
    const GpuTripCold *cold_trips,
    int n_atoms,
    const GpuAtomCoord *atoms,
    int n_work_dim24,
    const GpuWorkItem *work_dim24,
    int n_work_dim58,
    const GpuWorkItem *work_dim58,
    int ignore_chain_mode,
    int max_cands_cap,
    int max_hits_cap,
    GpuHitOut *hits_out,
    int *n_hits_out,
    int *n_cands_total_out,
    int max_overflow_cap,
    GpuOverflowPair *overflow_out,
    int *n_overflow_out
) {
    if (!handle || n_mols <= 0 || n_triplets <= 0 || n_atoms <= 0 ||
        (n_work_dim24 <= 0 && n_work_dim58 <= 0)) {
        if (n_hits_out) *n_hits_out = 0;
        if (n_cands_total_out) *n_cands_total_out = 0;
        if (n_overflow_out) *n_overflow_out = 0;
        return 0;
    }

    EnzymmCudaCtx *ctx = (EnzymmCudaCtx *)handle;
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) return (int)err;

    int n_off = n_mols * ctx->n_specs + 1;
    if ((err = ensure_cap(&ctx->d_spec_off, &ctx->cap_spec_off, n_off)) != cudaSuccess) return (int)err;
    if ((err = ensure_cap(&ctx->d_hot, &ctx->cap_hot, n_triplets)) != cudaSuccess) return (int)err;
    if ((err = ensure_cap(&ctx->d_cold, &ctx->cap_cold, n_triplets)) != cudaSuccess) return (int)err;
    if ((err = ensure_cap(&ctx->d_atoms, &ctx->cap_atoms, n_atoms)) != cudaSuccess) return (int)err;
    if (n_work_dim24 > 0 && (err = ensure_cap(&ctx->d_work24, &ctx->cap_work24, n_work_dim24)) != cudaSuccess) return (int)err;
    if (n_work_dim58 > 0 && (err = ensure_cap(&ctx->d_work58, &ctx->cap_work58, n_work_dim58)) != cudaSuccess) return (int)err;
    if ((err = ensure_cap(&ctx->d_cands, &ctx->cap_cands, max_cands_cap)) != cudaSuccess) return (int)err;
    if ((err = ensure_cap(&ctx->d_hits, &ctx->cap_hits, max_hits_cap)) != cudaSuccess) return (int)err;
    if ((err = ensure_cap(&ctx->d_overflow, &ctx->cap_overflow, max_overflow_cap)) != cudaSuccess) return (int)err;

    bool prof = (getenv("ENZYMM_PROFILE") != nullptr);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr, ev4 = nullptr;
    if (prof) {
        cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
        cudaEventCreate(&ev3); cudaEventCreate(&ev4);
        cudaEventRecord(ev0, ctx->stream);
    }

    cudaMemcpyAsync(ctx->d_spec_off, spec_off, (size_t)n_off * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_hot, hot_trips, (size_t)n_triplets * sizeof(GpuTripHot), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_cold, cold_trips, (size_t)n_triplets * sizeof(GpuTripCold), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_atoms, atoms, (size_t)n_atoms * sizeof(GpuAtomCoord), cudaMemcpyHostToDevice, ctx->stream);
    if (n_work_dim24 > 0) {
        cudaMemcpyAsync(ctx->d_work24, work_dim24, (size_t)n_work_dim24 * sizeof(GpuWorkItem), cudaMemcpyHostToDevice, ctx->stream);
    }
    if (n_work_dim58 > 0) {
        cudaMemcpyAsync(ctx->d_work58, work_dim58, (size_t)n_work_dim58 * sizeof(GpuWorkItem), cudaMemcpyHostToDevice, ctx->stream);
    }

    cudaMemsetAsync(ctx->d_n_cands, 0, sizeof(int), ctx->stream);
    cudaMemsetAsync(ctx->d_n_hits, 0, sizeof(int), ctx->stream);
    cudaMemsetAsync(ctx->d_n_overflow, 0, sizeof(int), ctx->stream);
    if (prof) cudaEventRecord(ev1, ctx->stream);

    if (n_work_dim24 > 0) {
        int grid24 = (n_work_dim24 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        enzymm_geom_dim24_kernel<<<grid24, THREADS_PER_BLOCK, 0, ctx->stream>>>(
            n_work_dim24, ctx->d_work24, ctx->n_specs, ctx->d_spec_off, ctx->d_hot, ctx->d_cold,
            ctx->d_geom_tpls, ctx->d_lo2_upper, ctx->d_hi2_upper, ctx->d_dmax00_upper,
            ignore_chain_mode, max_cands_cap, ctx->d_cands, ctx->d_n_cands
        );
    }
    if (prof) cudaEventRecord(ev2, ctx->stream);
    if (n_work_dim58 > 0) {
        int grid58 = (n_work_dim58 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        enzymm_geom_dim58_kernel<<<grid58, THREADS_PER_BLOCK, 0, ctx->stream>>>(
            n_work_dim58, ctx->d_work58, ctx->n_specs, ctx->d_spec_off, ctx->d_hot, ctx->d_cold,
            ctx->d_geom_tpls, ctx->d_lo2_upper, ctx->d_hi2_upper, ctx->d_dmax00_upper,
            ignore_chain_mode, max_cands_cap, ctx->d_cands, ctx->d_n_cands,
            max_overflow_cap, ctx->d_overflow, ctx->d_n_overflow
        );
    }
    if (prof) cudaEventRecord(ev3, ctx->stream);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    int h_n_cands = 0;
    int h_n_overflow = 0;
    cudaMemcpyAsync(&h_n_cands, ctx->d_n_cands, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
    cudaMemcpyAsync(&h_n_overflow, ctx->d_n_overflow, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
    err = cudaStreamSynchronize(ctx->stream);
    if (err != cudaSuccess) return (int)err;

    if (n_cands_total_out) *n_cands_total_out = h_n_cands;
    if (n_overflow_out) *n_overflow_out = h_n_overflow;

    if (h_n_cands > max_cands_cap) {
        if (prof) {
            cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
            cudaEventDestroy(ev3); cudaEventDestroy(ev4);
        }
        if (n_hits_out) *n_hits_out = 0;
        return 0;
    }

    int h_n_hits = 0;
    if (h_n_cands > 0) {
        int grid_s2 = (h_n_cands + 255) / 256;
        enzymm_kabsch_score_kernel<<<grid_s2, 256, 0, ctx->stream>>>(
            h_n_cands, ctx->d_cands, ctx->d_atoms, ctx->d_score_tpls,
            max_hits_cap, ctx->d_hits, ctx->d_n_hits
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
        if (prof) cudaEventRecord(ev4, ctx->stream);
        cudaMemcpyAsync(&h_n_hits, ctx->d_n_hits, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
        err = cudaStreamSynchronize(ctx->stream);
        if (err != cudaSuccess) return (int)err;

        int copy_hits = h_n_hits < max_hits_cap ? h_n_hits : max_hits_cap;
        if (copy_hits > 0) {
            cudaMemcpyAsync(hits_out, ctx->d_hits, (size_t)copy_hits * sizeof(GpuHitOut), cudaMemcpyDeviceToHost, ctx->stream);
        }
    } else if (prof) {
        cudaEventRecord(ev4, ctx->stream);
    }

    int copy_ov = h_n_overflow < max_overflow_cap ? h_n_overflow : max_overflow_cap;
    if (copy_ov > 0) {
        cudaMemcpyAsync(overflow_out, ctx->d_overflow, (size_t)copy_ov * sizeof(GpuOverflowPair), cudaMemcpyDeviceToHost, ctx->stream);
    }
    err = cudaStreamSynchronize(ctx->stream);
    if (err != cudaSuccess) return (int)err;

    if (prof) {
        float t_h2d=0, t_s1a=0, t_s1b=0, t_s2=0;
        cudaEventElapsedTime(&t_h2d, ev0, ev1);
        cudaEventElapsedTime(&t_s1a, ev1, ev2);
        cudaEventElapsedTime(&t_s1b, ev2, ev3);
        cudaEventElapsedTime(&t_s2,  ev3, ev4);
        fprintf(stderr, "[CUDA_KERN] cands=%d hits=%d ov=%d | h2d=%.2fms s1a=%.2fms s1b=%.2fms s2=%.2fms\n",
                h_n_cands, h_n_hits, h_n_overflow, t_h2d, t_s1a, t_s1b, t_s2);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
        cudaEventDestroy(ev3); cudaEventDestroy(ev4);
    }

    if (n_hits_out) *n_hits_out = h_n_hits;
    return 0;
}
