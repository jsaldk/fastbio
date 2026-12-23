// Clean-room CUDA 13/12 kernels for foldmason-fast:
// 1. fmf_sw_allpairs: 4-rows-per-lane (128 rows/strip) warp-cooperative exact int32
//    dual-alphabet 3Di+AA Gotoh Smith-Waterman for all-vs-all pairwise distance matrix.
// 2. fmf_msa_lddt: exact IEEE-754 C-alpha MSA LDDT column scorer for iterative refinement.
#include <stdint.h>
#include <math.h>

#define ALPH 21
#define SW_WARPS 8
#define SW_NEG_INF (-1000000000)

// ==================== 1. Exact Dual-Alphabet 3Di+AA Gotoh SW ====================

struct SwAllPairsArgs {
    const uint8_t *seq_aa;      // flat encoded AA (0..20)
    const uint8_t *seq_3di;     // flat encoded 3Di (0..20)
    const int16_t *seq_bias;    // flat per-residue comp bias (or nullptr)
    const uint64_t *seq_off;    // per-sequence offset in flat arrays
    const uint32_t *seq_len;    // per-sequence length
    const int16_t *mat_aa;      // 21 * 21 scaled BLOSUM62
    const int16_t *mat_3di;     // 21 * 21 scaled 3Di matrix
    const uint32_t *pair_i;     // query index per pair
    const uint32_t *pair_j;     // target index per pair
    const uint32_t *pair_out;   // destination index in out_score
    uint32_t n_pairs;
    int32_t gap_open;
    int32_t gap_extend;
    int2 *bnd_he;               // per-warp boundary buffer [total_warps * bnd_stride]
    uint32_t bnd_stride;        // >= max sequence length
    int32_t *out_score;         // output scores indexed by pair_out[p]
};

extern "C" __global__ void __launch_bounds__(SW_WARPS * 32) fmf_sw_allpairs(SwAllPairsArgs a) {
    __shared__ int16_t s_aa[ALPH * ALPH];
    __shared__ int16_t s_3di[ALPH * ALPH];
    for (int i = threadIdx.x; i < ALPH * ALPH; i += blockDim.x) {
        s_aa[i] = a.mat_aa[i];
        s_3di[i] = a.mat_3di[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const uint32_t gw = blockIdx.x * SW_WARPS + warp;
    const uint32_t nw = gridDim.x * SW_WARPS;
    const int32_t go = a.gap_open;
    const int32_t ge = a.gap_extend;
    int2 *wbnd = a.bnd_he + (size_t)gw * a.bnd_stride;

    for (uint32_t p = gw; p < a.n_pairs; p += nw) {
        const uint32_t qi = a.pair_i[p];
        const uint32_t tj = a.pair_j[p];
        const int32_t qlen = (int32_t)a.seq_len[qi];
        const int32_t tlen = (int32_t)a.seq_len[tj];
        if (qlen <= 0 || tlen <= 0) {
            if (lane == 0) a.out_score[a.pair_out[p]] = 0;
            continue;
        }
        const uint64_t qoff = a.seq_off[qi];
        const uint64_t toff = a.seq_off[tj];
        const uint8_t *qaa = a.seq_aa + qoff;
        const uint8_t *q3d = a.seq_3di + qoff;
        const int16_t *qcb = a.seq_bias ? (a.seq_bias + qoff) : nullptr;
        const uint8_t *taa = a.seq_aa + toff;
        const uint8_t *t3d = a.seq_3di + toff;

        int32_t best_s = 0;
        const int32_t steps = tlen + 31;

        for (int32_t q0 = 0; q0 < qlen; q0 += 128) {
            const int32_t base_q = q0 + (lane << 2);
            const bool act0 = (base_q + 0) < qlen;
            const bool act1 = (base_q + 1) < qlen;
            const bool act2 = (base_q + 2) < qlen;
            const bool act3 = (base_q + 3) < qlen;

            const int32_t qa0 = act0 ? (int32_t)qaa[base_q + 0] : 20;
            const int32_t qa1 = act1 ? (int32_t)qaa[base_q + 1] : 20;
            const int32_t qa2 = act2 ? (int32_t)qaa[base_q + 2] : 20;
            const int32_t qa3 = act3 ? (int32_t)qaa[base_q + 3] : 20;

            const int32_t q30 = act0 ? (int32_t)q3d[base_q + 0] : 20;
            const int32_t q31 = act1 ? (int32_t)q3d[base_q + 1] : 20;
            const int32_t q32 = act2 ? (int32_t)q3d[base_q + 2] : 20;
            const int32_t q33 = act3 ? (int32_t)q3d[base_q + 3] : 20;

            const int32_t cb0 = (act0 && qcb) ? (int32_t)qcb[base_q + 0] : 0;
            const int32_t cb1 = (act1 && qcb) ? (int32_t)qcb[base_q + 1] : 0;
            const int32_t cb2 = (act2 && qcb) ? (int32_t)qcb[base_q + 2] : 0;
            const int32_t cb3 = (act3 && qcb) ? (int32_t)qcb[base_q + 3] : 0;

            const int16_t *raa0 = s_aa + (qa0 < ALPH ? qa0 : 20) * ALPH;
            const int16_t *raa1 = s_aa + (qa1 < ALPH ? qa1 : 20) * ALPH;
            const int16_t *raa2 = s_aa + (qa2 < ALPH ? qa2 : 20) * ALPH;
            const int16_t *raa3 = s_aa + (qa3 < ALPH ? qa3 : 20) * ALPH;

            const int16_t *r3d0 = s_3di + (q30 < ALPH ? q30 : 20) * ALPH;
            const int16_t *r3d1 = s_3di + (q31 < ALPH ? q31 : 20) * ALPH;
            const int16_t *r3d2 = s_3di + (q32 < ALPH ? q32 : 20) * ALPH;
            const int16_t *r3d3 = s_3di + (q33 < ALPH ? q33 : 20) * ALPH;

            int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            int32_t f0 = SW_NEG_INF, f1 = SW_NEG_INF, f2 = SW_NEG_INF, f3 = SW_NEG_INF;
            int32_t e_last = 0;
            int32_t h_diag0 = 0;

            const bool has_next_strip = (q0 + 128) < qlen;

            for (int32_t s = 0; s < steps; s++) {
                const int32_t j = s - lane;
                int32_t h_up = __shfl_up_sync(0xffffffffu, h3, 1);
                int32_t e_up = __shfl_up_sync(0xffffffffu, e_last, 1);
                if (lane == 0) {
                    if (q0 == 0 || j < 0 || j >= tlen) {
                        h_up = 0;
                        e_up = 0;
                    } else {
                        int2 b = wbnd[j];
                        h_up = b.x;
                        e_up = b.y;
                    }
                }

                if (act0 && j >= 0 && j < tlen) {
                    uint8_t ta_u = __ldg(taa + j);
                    uint8_t t3_u = __ldg(t3d + j);
                    const int32_t ta = (ta_u < ALPH) ? (int32_t)ta_u : 20;
                    const int32_t t3 = (t3_u < ALPH) ? (int32_t)t3_u : 20;

                    // Row 0
                    const int32_t prev_h0 = h0;
                    const int32_t e0 = max(e_up - ge, h_up - go);
                    f0 = max(f0 - ge, prev_h0 - go);
                    const int32_t s0 = h_diag0 + (int32_t)raa0[ta] + (int32_t)r3d0[t3] + cb0;
                    h0 = max(0, max(s0, max(e0, f0)));
                    if (h0 > best_s) best_s = h0;
                    h_diag0 = h_up;

                    // Row 1
                    if (act1) {
                        const int32_t prev_h1 = h1;
                        const int32_t e1 = max(e0 - ge, h0 - go);
                        f1 = max(f1 - ge, prev_h1 - go);
                        const int32_t s1 = prev_h0 + (int32_t)raa1[ta] + (int32_t)r3d1[t3] + cb1;
                        h1 = max(0, max(s1, max(e1, f1)));
                        if (h1 > best_s) best_s = h1;

                        // Row 2
                        if (act2) {
                            const int32_t prev_h2 = h2;
                            const int32_t e2 = max(e1 - ge, h1 - go);
                            f2 = max(f2 - ge, prev_h2 - go);
                            const int32_t s2 = prev_h1 + (int32_t)raa2[ta] + (int32_t)r3d2[t3] + cb2;
                            h2 = max(0, max(s2, max(e2, f2)));
                            if (h2 > best_s) best_s = h2;

                            // Row 3
                            if (act3) {
                                const int32_t prev_h3 = h3;
                                const int32_t e3 = max(e2 - ge, h2 - go);
                                f3 = max(f3 - ge, prev_h3 - go);
                                const int32_t s3 = prev_h2 + (int32_t)raa3[ta] + (int32_t)r3d3[t3] + cb3;
                                h3 = max(0, max(s3, max(e3, f3)));
                                if (h3 > best_s) best_s = h3;
                                e_last = e3;
                            } else {
                                h3 = 0;
                                e_last = 0;
                            }
                        } else {
                            h2 = 0; h3 = 0; e_last = 0;
                        }
                    } else {
                        h1 = 0; h2 = 0; h3 = 0; e_last = 0;
                    }
                } else {
                    h_diag0 = 0;
                    h0 = 0; h1 = 0; h2 = 0; h3 = 0;
                    f0 = SW_NEG_INF; f1 = SW_NEG_INF; f2 = SW_NEG_INF; f3 = SW_NEG_INF;
                    e_last = 0;
                }

                if (has_next_strip && lane == 31 && j >= 0 && j < tlen) {
                    wbnd[j] = make_int2(h3, e_last);
                }
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            best_s = max(best_s, __shfl_xor_sync(0xffffffffu, best_s, off));
        }
        if (lane == 0) {
            a.out_score[a.pair_out[p]] = best_s;
        }
    }
}

// ==================== 2. Exact IEEE-754 C-alpha MSA LDDT ====================

struct MsaLddtArgs {
    const float4 *coords;       // [k * aln_len], .xyz = C-alpha, .w = 1.0f if valid else 0.0f
    const uint8_t *occ_flag;    // [aln_len * k], 1 if occupied (aa != GAP), 2 if occupied & valid CA
    uint32_t k;
    uint32_t aln_len;
    uint32_t stride;
    uint64_t *out_preserved;    // [aln_len]
    uint64_t *out_total;        // [aln_len]
    uint8_t *out_used;          // [aln_len]
};

#define LDDT_THREADS 256

extern "C" __global__ void __launch_bounds__(LDDT_THREADS) fmf_msa_lddt(MsaLddtArgs a) {
    const uint32_t c = blockIdx.x;
    if (c >= a.aln_len) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t k = a.k;
    const uint32_t aln_len = a.aln_len;
    const uint32_t stride = a.stride;
    const uint8_t *flags = a.occ_flag + (size_t)c * k;

    // Count occupied rows in column c; exact match to CPU `occupied.len() < 2`.
    __shared__ uint32_t s_occ_cnt;
    __shared__ uint64_t s_pres[LDDT_THREADS];
    __shared__ uint64_t s_tot[LDDT_THREADS];

    if (tid == 0) {
        uint32_t cnt = 0;
        for (uint32_t r = 0; r < k; r++) {
            if (flags[r] != 0) cnt++;
        }
        s_occ_cnt = cnt;
    }
    __syncthreads();

    const uint32_t n_occ = s_occ_cnt;
    if (n_occ < 2) {
        if (tid == 0) {
            a.out_preserved[c] = 0;
            a.out_total[c] = 0;
            a.out_used[c] = 0;
        }
        return;
    }

    // Build compact occupied list in shared memory if n_occ <= 4096; else iterate directly.
    // All threads iterate exact (a, b) sampled pairs matching CPU pair_idx % stride == 0,
    // processing pairs where kept_idx % LDDT_THREADS == tid.
    __shared__ uint16_t s_rows[4096];
    __shared__ uint8_t s_val[4096];
    const bool use_smem = (n_occ <= 4096);
    if (use_smem && tid == 0) {
        uint32_t pos = 0;
        for (uint32_t r = 0; r < k; r++) {
            uint8_t fl = flags[r];
            if (fl != 0) {
                s_rows[pos] = (uint16_t)r;
                s_val[pos] = (uint8_t)(fl == 2);
                pos++;
            }
        }
    }
    __syncthreads();

    uint64_t loc_pres = 0;
    uint64_t loc_tot = 0;
    uint64_t pair_base = 0;
    uint64_t kept_idx = 0;

    if (use_smem) {
        for (uint32_t ai = 0; ai < n_occ; ai++) {
            if (!s_val[ai]) continue;
            const uint32_t rem = n_occ - 1 - ai;
            if (rem == 0) continue;
            uint32_t first_off = (stride == 1) ? 1u : (uint32_t)(stride - (pair_base % stride));
            if (first_off == 0) first_off = stride;
            const uint32_t ra = (uint32_t)s_rows[ai];
            const float4 *row_a = a.coords + (size_t)ra * aln_len;
            const float4 pa = row_a[c];

            for (uint32_t off = first_off; off <= rem; off += stride) {
                const uint64_t my_idx = kept_idx++;
                if ((my_idx & (LDDT_THREADS - 1)) != tid) continue;
                const uint32_t bi = ai + off;
                if (!s_val[bi]) continue;
                const uint32_t rb = (uint32_t)s_rows[bi];
                const float4 *row_b = a.coords + (size_t)rb * aln_len;
                const float4 pb = row_b[c];

                for (uint32_t c2 = 0; c2 < aln_len; c2++) {
                    if (c2 == c) continue;
                    const float4 qa = row_a[c2];
                    if (qa.w == 0.0f) continue;
                    const float4 qb = row_b[c2];
                    if (qb.w == 0.0f) continue;

                    const float dx_a = __fsub_rn(pa.x, qa.x);
                    const float dy_a = __fsub_rn(pa.y, qa.y);
                    const float dz_a = __fsub_rn(pa.z, qa.z);
                    const float d2_a = __fadd_rn(__fadd_rn(__fmul_rn(dx_a, dx_a), __fmul_rn(dy_a, dy_a)), __fmul_rn(dz_a, dz_a));
                    if (d2_a >= 225.0f) continue;

                    const float dx_b = __fsub_rn(pb.x, qb.x);
                    const float dy_b = __fsub_rn(pb.y, qb.y);
                    const float dz_b = __fsub_rn(pb.z, qb.z);
                    const float d2_b = __fadd_rn(__fadd_rn(__fmul_rn(dx_b, dx_b), __fmul_rn(dy_b, dy_b)), __fmul_rn(dz_b, dz_b));
                    const float d_a = __fsqrt_rn(d2_a);
                    const float d_b = __fsqrt_rn(d2_b);
                    const float diff = fabsf(__fsub_rn(d_a, d_b));
                    loc_tot += 4;
                    if (diff < 0.5f) {
                        loc_pres += 4;
                    } else if (diff < 1.0f) {
                        loc_pres += 3;
                    } else if (diff < 2.0f) {
                        loc_pres += 2;
                    } else if (diff < 4.0f) {
                        loc_pres += 1;
                    }
                }
            }
            pair_base += rem;
        }
    } else {
        // Fallback path for huge k > 4096 (no shared memory limit).
        uint32_t occ_seen = 0;
        for (uint32_t ra = 0; ra < k; ra++) {
            uint8_t fla = flags[ra];
            if (fla == 0) continue;
            uint32_t ai = occ_seen++;
            if (fla != 2) continue;
            const uint32_t rem = n_occ - 1 - ai;
            if (rem == 0) continue;
            uint32_t first_off = (stride == 1) ? 1u : (uint32_t)(stride - (pair_base % stride));
            if (first_off == 0) first_off = stride;
            const float4 *row_a = a.coords + (size_t)ra * aln_len;
            const float4 pa = row_a[c];

            uint32_t b_off = 0;
            uint32_t next_off = first_off;
            for (uint32_t rb = ra + 1; rb < k && next_off <= rem; rb++) {
                uint8_t flb = flags[rb];
                if (flb == 0) continue;
                b_off++;
                if (b_off != next_off) continue;
                next_off += stride;
                const uint64_t my_idx = kept_idx++;
                if ((my_idx & (LDDT_THREADS - 1)) != tid) continue;
                if (flb != 2) continue;
                const float4 *row_b = a.coords + (size_t)rb * aln_len;
                const float4 pb = row_b[c];

                for (uint32_t c2 = 0; c2 < aln_len; c2++) {
                    if (c2 == c) continue;
                    const float4 qa = row_a[c2];
                    if (qa.w == 0.0f) continue;
                    const float4 qb = row_b[c2];
                    if (qb.w == 0.0f) continue;

                    const float dx_a = __fsub_rn(pa.x, qa.x);
                    const float dy_a = __fsub_rn(pa.y, qa.y);
                    const float dz_a = __fsub_rn(pa.z, qa.z);
                    const float d2_a = __fadd_rn(__fadd_rn(__fmul_rn(dx_a, dx_a), __fmul_rn(dy_a, dy_a)), __fmul_rn(dz_a, dz_a));
                    if (d2_a >= 225.0f) continue;

                    const float dx_b = __fsub_rn(pb.x, qb.x);
                    const float dy_b = __fsub_rn(pb.y, qb.y);
                    const float dz_b = __fsub_rn(pb.z, qb.z);
                    const float d2_b = __fadd_rn(__fadd_rn(__fmul_rn(dx_b, dx_b), __fmul_rn(dy_b, dy_b)), __fmul_rn(dz_b, dz_b));
                    const float d_a = __fsqrt_rn(d2_a);
                    const float d_b = __fsqrt_rn(d2_b);
                    const float diff = fabsf(__fsub_rn(d_a, d_b));
                    loc_tot += 4;
                    if (diff < 0.5f) {
                        loc_pres += 4;
                    } else if (diff < 1.0f) {
                        loc_pres += 3;
                    } else if (diff < 2.0f) {
                        loc_pres += 2;
                    } else if (diff < 4.0f) {
                        loc_pres += 1;
                    }
                }
            }
            pair_base += rem;
        }
    }

    s_pres[tid] = loc_pres;
    s_tot[tid] = loc_tot;
    __syncthreads();
    for (uint32_t s = LDDT_THREADS >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_pres[tid] += s_pres[tid + s];
            s_tot[tid] += s_tot[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        a.out_preserved[c] = s_pres[0];
        a.out_total[c] = s_tot[0];
        a.out_used[c] = 1;
    }
}
