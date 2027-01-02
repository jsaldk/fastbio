#include "famsa_kernels.h"
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
static inline uint64_t read_xcr0(void) {
    uint32_t eax, edx;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}
#endif

static int g_cached_isa = -1;

int famsa_cpu_detect_isa(void) {
    if (g_cached_isa >= 0) return g_cached_isa;
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    int isa = FAMSA_ISA_SCALAR;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        int has_osxsave = (ecx >> 27) & 1;
        int has_avx     = (ecx >> 28) & 1;
        int has_popcnt  = (ecx >> 23) & 1;
        if (has_osxsave && has_avx && has_popcnt) {
            uint64_t xcr0 = read_xcr0();
            int ymm_ok = ((xcr0 & 0x6) == 0x6);
            int zmm_ok = ((xcr0 & 0xE6) == 0xE6);
            if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
                int has_avx2 = (ebx >> 5) & 1;
                if (ymm_ok && has_avx2) {
                    isa = FAMSA_ISA_AVX2;
                }
                int has_avx512f  = (ebx >> 16) & 1;
                int has_avx512dq = (ebx >> 17) & 1;
                int has_avx512vl = (ebx >> 31) & 1;
                int has_vpopcnt  = (ecx >> 14) & 1;
                if (zmm_ok && has_avx512f && has_avx512dq && has_avx512vl && has_vpopcnt) {
                    isa = FAMSA_ISA_AVX512;
                }
            }
        }
    }
    const char* force_isa = getenv("FAMSA_CPU_ISA");
    if (force_isa != NULL && force_isa[0] != '\0') {
        if (strcmp(force_isa, "scalar") == 0 || strcmp(force_isa, "0") == 0) {
            isa = FAMSA_ISA_SCALAR;
        } else if (strcmp(force_isa, "avx2") == 0 || strcmp(force_isa, "1") == 0) {
            if (isa > FAMSA_ISA_AVX2) isa = FAMSA_ISA_AVX2;
        } else if (strcmp(force_isa, "avx512") == 0 || strcmp(force_isa, "2") == 0) {
            // Never exceed hardware capability
        }
    }
    g_cached_isa = isa;
    return isa;
#else
    g_cached_isa = FAMSA_ISA_SCALAR;
    return FAMSA_ISA_SCALAR;
#endif
}

void famsa_cpu_build_bitmasks_u64(
    const uint8_t* query_seq,
    uint32_t query_len,
    uint64_t* out_u,
    uint32_t W)
{
    memset(out_u, 0, (size_t)25 * W * sizeof(uint64_t));
    for (uint32_t i = 0; i < query_len; ++i) {
        uint8_t sym = query_seq[i];
        if (sym < 20) {
            out_u[(size_t)sym * W + (i >> 6)] |= (1ULL << (i & 63));
        }
    }
}

void famsa_cpu_build_pair_masks_u128(
    const uint64_t* U,
    uint32_t W,
    uint64_t* out_pair_u)
{
    if (W <= 10 && famsa_cpu_detect_isa() >= FAMSA_ISA_AVX2) {
        famsa_cpu_build_pair_masks_u128_avx2(U, W, out_pair_u);
        return;
    }
    for (uint32_t c0 = 0; c0 < 24; ++c0) {
        const uint64_t* u0 = U + (size_t)c0 * W;
        for (uint32_t c1 = 0; c1 < 24; ++c1) {
            const uint64_t* u1 = U + (size_t)c1 * W;
            uint64_t* dst = out_pair_u + ((size_t)(c0 * 24 + c1) * W) * 2;
            for (uint32_t w = 0; w < W; ++w) {
                dst[2 * w]     = u0[w];
                dst[2 * w + 1] = u1[w];
            }
        }
    }
}

uint32_t famsa_cpu_filter_prim_u8_scalar(
    const uint8_t* q_hist32,
    uint32_t q_len,
    const uint8_t* part_hists32,
    const uint32_t* part_lens,
    const uint8_t* const* part_ptrs,
    const double* part_d,
    uint32_t n_part,
    const double* pow075_lut,
    uint32_t* out_idx,
    const uint8_t** out_ptrs,
    uint32_t* out_lens,
    uint64_t* out_pass_len)
{
    union { uint64_t u; double d; } max_m1;
    max_m1.u = 0x7feffffffffffffeULL;
    const double kMaxMinus1 = max_m1.d;

    uint32_t prev_l = UINT32_MAX;
    double lb = 0.0;
    uint32_t kept = 0;
    uint64_t pass_len = 0;

    for (uint32_t pos = 0; pos < n_part; ++pos) {
        uint32_t l_u = part_lens[pos];
        if (l_u == UINT32_MAX) continue;
        if (l_u != prev_l) {
            prev_l = l_u;
            uint32_t min_l = q_len < l_u ? q_len : l_u;
            uint32_t max_l = q_len > l_u ? q_len : l_u;
            if (min_l == 0) {
                lb = kMaxMinus1;
            } else {
                uint32_t diff = max_l - min_l;
                lb = pow075_lut ? (pow075_lut[diff] / (double)min_l)
                                : ((double)diff / (double)min_l);
            }
        }
        double cur_d = part_d[pos];
        if (lb > cur_d) continue;
        pass_len++;

        if (cur_d < 1e300) {
            const uint8_t* th = part_hists32 + (size_t)pos * 32u;
            uint32_t u_lcs = 0;
            for (int c = 0; c < 20; ++c) {
                uint8_t a = q_hist32[c];
                uint8_t b = th[c];
                u_lcs += (a < b) ? a : b;
            }
            if (u_lcs == 0) {
                if (kMaxMinus1 > cur_d) continue;
            } else {
                uint32_t indel = q_len + l_u - 2u * u_lcs;
                double lb_comp = pow075_lut ? (pow075_lut[indel] / (double)u_lcs)
                                            : ((double)indel / (double)u_lcs);
                if (lb_comp > cur_d) continue;
            }
        }

        out_idx[kept] = pos;
        out_ptrs[kept] = part_ptrs[pos];
        out_lens[kept] = l_u;
        kept++;
    }
    if (out_pass_len) *out_pass_len = pass_len;
    return kept;
}

uint32_t famsa_cpu_filter_prim_u8(
    const uint8_t* q_hist32,
    uint32_t q_len,
    const uint8_t* part_hists32,
    const uint32_t* part_lens,
    const uint8_t* const* part_ptrs,
    const double* part_d,
    uint32_t n_part,
    const double* pow075_lut,
    uint32_t* out_idx,
    const uint8_t** out_ptrs,
    uint32_t* out_lens,
    uint64_t* out_pass_len)
{
    int isa = famsa_cpu_detect_isa();
    if (isa >= FAMSA_ISA_AVX2) {
        return famsa_cpu_filter_prim_u8_avx2(
            q_hist32, q_len, part_hists32, part_lens, part_ptrs, part_d,
            n_part, pow075_lut, out_idx, out_ptrs, out_lens, out_pass_len);
    }
    return famsa_cpu_filter_prim_u8_scalar(
        q_hist32, q_len, part_hists32, part_lens, part_ptrs, part_d,
        n_part, pow075_lut, out_idx, out_ptrs, out_lens, out_pass_len);
}

void famsa_cpu_lcs_scalar(
    const uint64_t* U,
    uint32_t W,
    const uint8_t* const* target_seqs,
    const uint32_t* target_lens,
    uint32_t n_targets,
    uint32_t* out_lcs)
{
    if (W == 0) {
        memset(out_lcs, 0, n_targets * sizeof(uint32_t));
        return;
    }
    uint64_t V_stack[64];
    uint64_t* V = (W <= 64) ? V_stack : (uint64_t*)__builtin_alloca(W * sizeof(uint64_t));

    for (uint32_t t = 0; t < n_targets; ++t) {
        const uint8_t* seq = target_seqs[t];
        uint32_t len = target_lens[t];
        for (uint32_t w = 0; w < W; ++w) V[w] = ~0ULL;

        for (uint32_t p = 0; p < len; ++p) {
            uint8_t c = seq[p];
            if (c >= 20) continue;
            const uint64_t* u_row = U + (size_t)c * W;
            uint64_t carry = 0;
            for (uint32_t w = 0; w < W; ++w) {
                uint64_t v = V[w];
                uint64_t u = u_row[w];
                uint64_t t_val = v & u;
                uint64_t s1 = v + t_val;
                uint64_t c1 = (s1 < v) ? 1ULL : 0ULL;
                uint64_t v2 = s1 + carry;
                uint64_t c2 = (v2 < s1) ? 1ULL : 0ULL;
                carry = c1 | c2;
                V[w] = v2 | (v & ~u);
            }
        }
        uint32_t lcs = 0;
        for (uint32_t w = 0; w < W; ++w) {
            lcs += (uint32_t)__builtin_popcountll(~V[w]);
        }
        out_lcs[t] = lcs;
    }
}

void famsa_cpu_lcs_one_vs_many(
    const uint64_t* U,
    uint32_t W,
    const uint8_t* const* target_seqs,
    const uint32_t* target_lens,
    uint32_t n_targets,
    uint32_t* out_lcs)
{
    int isa = famsa_cpu_detect_isa();
    if (isa == FAMSA_ISA_AVX512) {
        famsa_cpu_lcs_avx512(U, W, target_seqs, target_lens, n_targets, out_lcs);
    } else if (isa == FAMSA_ISA_AVX2) {
        famsa_cpu_lcs_avx2(U, W, target_seqs, target_lens, n_targets, out_lcs);
    } else {
        famsa_cpu_lcs_scalar(U, W, target_seqs, target_lens, n_targets, out_lcs);
    }
}

void famsa_cpu_lcs_one_vs_many_pm(
    const uint64_t* U,
    const uint64_t* pair_u,
    uint32_t W,
    const uint8_t* const* target_seqs,
    const uint32_t* target_lens,
    uint32_t n_targets,
    uint32_t* out_lcs)
{
    int isa = famsa_cpu_detect_isa();
    if (isa == FAMSA_ISA_AVX512) {
        famsa_cpu_lcs_avx512(U, W, target_seqs, target_lens, n_targets, out_lcs);
    } else if (isa == FAMSA_ISA_AVX2) {
        if (pair_u != NULL) {
            famsa_cpu_lcs_avx2_pm(U, pair_u, W, target_seqs, target_lens, n_targets, out_lcs);
        } else {
            famsa_cpu_lcs_avx2(U, W, target_seqs, target_lens, n_targets, out_lcs);
        }
    } else {
        famsa_cpu_lcs_scalar(U, W, target_seqs, target_lens, n_targets, out_lcs);
    }
}

void famsa_cpu_merge_seqprof_h_run_scalar(
    int32_t* counters32,
    int64_t* scores32,
    uint32_t j_lo,
    uint32_t j_hi,
    uint32_t gap_slot,
    int64_t gc)
{
    for (uint32_t j = j_lo; j <= j_hi; ++j) {
        int32_t* c = counters32 + (size_t)j * 32u;
        c[gap_slot] += 1;
        c[30] += 1;
        if (gc != 0) {
            int64_t* s = scores32 + (size_t)j * 32u;
            for (int k = 0; k < 24; ++k) s[k] += gc;
        }
    }
}

void famsa_cpu_merge_seqprof_h_run(
    int32_t* counters32,
    int64_t* scores32,
    uint32_t j_lo,
    uint32_t j_hi,
    uint32_t gap_slot,
    int64_t gc)
{
    if (j_lo > j_hi) return;
    if (famsa_cpu_detect_isa() >= FAMSA_ISA_AVX2) {
        famsa_cpu_merge_seqprof_h_run_avx2(counters32, scores32, j_lo, j_hi, gap_slot, gc);
    } else {
        famsa_cpu_merge_seqprof_h_run_scalar(counters32, scores32, j_lo, j_hi, gap_slot, gc);
    }
}

void famsa_cpu_merge_col_d_scalar(
    int32_t* dst_c32,
    const int32_t* src_c32,
    int64_t* dst_s32,
    const int64_t* src_s32)
{
    for (int k = 0; k < 32; ++k) {
        dst_c32[k] += src_c32[k];
        dst_s32[k] += src_s32[k];
    }
}

void famsa_cpu_merge_col_d(
    int32_t* dst_c32,
    const int32_t* src_c32,
    int64_t* dst_s32,
    const int64_t* src_s32)
{
    if (famsa_cpu_detect_isa() >= FAMSA_ISA_AVX2) {
        famsa_cpu_merge_col_d_avx2(dst_c32, src_c32, dst_s32, src_s32);
    } else {
        famsa_cpu_merge_col_d_scalar(dst_c32, src_c32, dst_s32, src_s32);
    }
}

void famsa_cpu_add_gc_24_scalar(int64_t* dst_s32, int64_t gc) {
    for (int k = 0; k < 24; ++k) dst_s32[k] += gc;
}

void famsa_cpu_add_gc_24(int64_t* dst_s32, int64_t gc) {
    if (famsa_cpu_detect_isa() >= FAMSA_ISA_AVX2) {
        famsa_cpu_add_gc_24_avx2(dst_s32, gc);
    } else {
        famsa_cpu_add_gc_24_scalar(dst_s32, gc);
    }
}

void famsa_cpu_dp_dot_row_scalar(
    const int64_t* s2_soa, uint32_t stride_j,
    const uint32_t* col1_syms, const int64_t* col1_cnts, uint32_t col1_size,
    uint32_t j_start, uint32_t j_end, int64_t* out_t)
{
    if (j_start > j_end) return;
    if (col1_size == 0) {
        memset(out_t + j_start, 0, (size_t)(j_end - j_start + 1u) * sizeof(int64_t));
        return;
    }
    const int64_t* r0 = s2_soa + (size_t)col1_syms[0] * stride_j;
    int64_t c0 = col1_cnts[0];
    if (c0 == 1) {
        memcpy(out_t + j_start, r0 + j_start, (size_t)(j_end - j_start + 1u) * sizeof(int64_t));
    } else {
        for (uint32_t j = j_start; j <= j_end; ++j) out_t[j] = c0 * r0[j];
    }
    for (uint32_t k = 1; k < col1_size; ++k) {
        const int64_t* rk = s2_soa + (size_t)col1_syms[k] * stride_j;
        int64_t ck = col1_cnts[k];
        if (ck == 1) {
            for (uint32_t j = j_start; j <= j_end; ++j) out_t[j] += rk[j];
        } else {
            for (uint32_t j = j_start; j <= j_end; ++j) out_t[j] += ck * rk[j];
        }
    }
}

void famsa_cpu_dp_dot_row(
    const int64_t* s2_soa, uint32_t stride_j,
    const uint32_t* col1_syms, const int64_t* col1_cnts, uint32_t col1_size,
    uint32_t j_start, uint32_t j_end, int64_t* out_t)
{
    int isa = famsa_cpu_detect_isa();
    if (isa == FAMSA_ISA_AVX512) {
        famsa_cpu_dp_dot_row_avx512(s2_soa, stride_j, col1_syms, col1_cnts, col1_size, j_start, j_end, out_t);
    } else if (isa == FAMSA_ISA_AVX2) {
        famsa_cpu_dp_dot_row_avx2(s2_soa, stride_j, col1_syms, col1_cnts, col1_size, j_start, j_end, out_t);
    } else {
        famsa_cpu_dp_dot_row_scalar(s2_soa, stride_j, col1_syms, col1_cnts, col1_size, j_start, j_end, out_t);
    }
}

void famsa_cpu_dp_row_seqseq_scalar(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* score_row,
    const uint8_t* seq2_syms,
    int64_t h_go, int64_t h_ge,
    int64_t v_go, int64_t v_ge,
    uint32_t j_start, uint32_t j_end,
    uint8_t* dp_row)
{
    if (j_start > j_end) return;
    int64_t ld = curr_d[j_start - 1];
    int64_t lh = curr_h[j_start - 1];
    int64_t pd = prev_d[j_start - 1];
    int64_t ph = prev_h[j_start - 1];
    int64_t pv = prev_v[j_start - 1];

    for (uint32_t j = j_start; j <= j_end; ++j) {
        int64_t t = score_row[seq2_syms[j - 1]];
        int64_t best_d;
        uint8_t dir_d;
        if (pd > ph && pd > pv) {
            best_d = pd + t;
            dir_d = 0;
        } else if (ph >= pv) {
            best_d = ph + t;
            dir_d = 1;
        } else {
            best_d = pv + t;
            dir_d = 2;
        }

        int64_t hd = ld + h_go;
        int64_t hh = lh + h_ge;
        int64_t best_h;
        uint8_t dir_h;
        if (hd > hh) {
            best_h = hd;
            dir_h = 0;
        } else {
            best_h = hh;
            dir_h = 1;
        }

        int64_t ud = prev_d[j];
        int64_t uh = prev_h[j];
        int64_t uv = prev_v[j];
        int64_t vd = ud + v_go;
        int64_t vv = uv + v_ge;
        int64_t best_v;
        uint8_t dir_v;
        if (vd > vv) {
            best_v = vd;
            dir_v = 0;
        } else {
            best_v = vv;
            dir_v = 2;
        }

        curr_d[j] = best_d;
        curr_h[j] = best_h;
        curr_v[j] = best_v;
        dp_row[j] = (uint8_t)(dir_d | (dir_h << 2) | (dir_v << 4));

        ld = best_d;
        lh = best_h;
        pd = ud;
        ph = uh;
        pv = uv;
    }
}

void famsa_cpu_dp_row_seqseq(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* score_row,
    const uint8_t* seq2_syms,
    int64_t h_go, int64_t h_ge,
    int64_t v_go, int64_t v_ge,
    uint32_t j_start, uint32_t j_end,
    uint8_t* dp_row)
{
    int isa = famsa_cpu_detect_isa();
    if (isa == FAMSA_ISA_AVX512) {
        famsa_cpu_dp_row_seqseq_avx512(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            score_row, seq2_syms, h_go, h_ge, v_go, v_ge, j_start, j_end, dp_row);
    } else if (isa == FAMSA_ISA_AVX2) {
        famsa_cpu_dp_row_seqseq_avx2(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            score_row, seq2_syms, h_go, h_ge, v_go, v_ge, j_start, j_end, dp_row);
    } else {
        famsa_cpu_dp_row_seqseq_scalar(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            score_row, seq2_syms, h_go, h_ge, v_go, v_ge, j_start, j_end, dp_row);
    }
}

void famsa_cpu_dp_row_seqprof_scalar(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* h_start,
    const int64_t* h_cont,
    const int64_t* v_start,
    const int64_t* v_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row)
{
    if (j_start > j_end) return;
    int64_t ld = curr_d[j_start - 1];
    int64_t lh = curr_h[j_start - 1];
    int64_t lv = curr_v[j_start - 1];
    int64_t pd = prev_d[j_start - 1];
    int64_t ph = prev_h[j_start - 1];
    int64_t pv = prev_v[j_start - 1];

    for (uint32_t j = j_start; j <= j_end; ++j) {
        int64_t tv = pv + gaps_p2_change[j];
        int64_t best_d;
        uint8_t dir_d;
        if (pd > ph && pd > tv) {
            best_d = pd;
            dir_d = 0;
        } else if (ph > tv) {
            best_d = ph;
            dir_d = 1;
        } else {
            best_d = tv;
            dir_d = 2;
        }
        best_d += t_row[j];

        int64_t gh = h_start[j];
        int64_t h_dv = (ld > lv ? ld : lv) + gh;
        uint8_t h_dv_dir = (ld > lv) ? 0 : 2;
        int64_t hh = lh + h_cont[j];
        int64_t best_h;
        uint8_t dir_h;
        if (h_dv > hh) {
            best_h = h_dv;
            dir_h = h_dv_dir;
        } else {
            best_h = hh;
            dir_h = 1;
        }

        int64_t ud = prev_d[j];
        int64_t uh = prev_h[j];
        int64_t uv = prev_v[j];
        int64_t v_dh = (ud > uh ? ud : uh) + v_start[j];
        uint8_t v_dh_dir = (ud > uh) ? 0 : 1;
        int64_t vv = uv + v_cont[j];
        int64_t best_v;
        uint8_t dir_v;
        if (v_dh > vv) {
            best_v = v_dh;
            dir_v = v_dh_dir;
        } else {
            best_v = vv;
            dir_v = 2;
        }

        curr_d[j] = best_d;
        curr_h[j] = best_h;
        curr_v[j] = best_v;
        dp_row[j] = (uint8_t)(dir_d | (dir_h << 2) | (dir_v << 4));

        ld = best_d;
        lh = best_h;
        lv = best_v;
        pd = ud;
        ph = uh;
        pv = uv;
    }
}

void famsa_cpu_dp_row_profprof_scalar(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* p2_n_sym,
    const int64_t* v_gap_start,
    const int64_t* v_gap_cont,
    int64_t col1_n_non_gaps,
    int64_t row_delta_t,
    int64_t row_h_start,
    int64_t row_h_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row)
{
    if (j_start > j_end) return;
    int64_t ld = curr_d[j_start - 1];
    int64_t lh = curr_h[j_start - 1];
    int64_t lv = curr_v[j_start - 1];
    int64_t pd = prev_d[j_start - 1];
    int64_t ph = prev_h[j_start - 1];
    int64_t pv = prev_v[j_start - 1];

    for (uint32_t j = j_start; j <= j_end; ++j) {
        int64_t n2 = p2_n_sym[j];
        int64_t th = ph + n2 * row_delta_t;
        int64_t tv = pv + gaps_p2_change[j] * col1_n_non_gaps;
        int64_t best_d;
        uint8_t dir_d;
        if (pd > th && pd > tv) {
            best_d = pd;
            dir_d = 0;
        } else if (th > tv) {
            best_d = th;
            dir_d = 1;
        } else {
            best_d = tv;
            dir_d = 2;
        }
        best_d += t_row[j];

        int64_t gh = n2 * row_h_start;
        int64_t h_dv = (ld > lv ? ld : lv) + gh;
        uint8_t h_dv_dir = (ld > lv) ? 0 : 2;
        int64_t hh = lh + n2 * row_h_cont;
        int64_t best_h;
        uint8_t dir_h;
        if (h_dv > hh) {
            best_h = h_dv;
            dir_h = h_dv_dir;
        } else {
            best_h = hh;
            dir_h = 1;
        }

        int64_t ud = prev_d[j];
        int64_t uh = prev_h[j];
        int64_t uv = prev_v[j];
        int64_t v_dh = (ud > uh ? ud : uh) + v_gap_start[j] * col1_n_non_gaps;
        uint8_t v_dh_dir = (ud > uh) ? 0 : 1;
        int64_t vv = uv + v_gap_cont[j] * col1_n_non_gaps;
        int64_t best_v;
        uint8_t dir_v;
        if (v_dh > vv) {
            best_v = v_dh;
            dir_v = v_dh_dir;
        } else {
            best_v = vv;
            dir_v = 2;
        }

        curr_d[j] = best_d;
        curr_h[j] = best_h;
        curr_v[j] = best_v;
        dp_row[j] = (uint8_t)(dir_d | (dir_h << 2) | (dir_v << 4));

        ld = best_d;
        lh = best_h;
        lv = best_v;
        pd = ud;
        ph = uh;
        pv = uv;
    }
}

void famsa_cpu_dp_row_seqprof(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* h_start,
    const int64_t* h_cont,
    const int64_t* v_start,
    const int64_t* v_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row)
{
    int isa = famsa_cpu_detect_isa();
    if (isa == FAMSA_ISA_AVX512) {
        famsa_cpu_dp_row_seqprof_avx512(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            t_row, gaps_p2_change, h_start, h_cont, v_start, v_cont,
            j_start, j_end, dp_row);
    } else if (isa == FAMSA_ISA_AVX2) {
        famsa_cpu_dp_row_seqprof_avx2(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            t_row, gaps_p2_change, h_start, h_cont, v_start, v_cont,
            j_start, j_end, dp_row);
    } else {
        famsa_cpu_dp_row_seqprof_scalar(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            t_row, gaps_p2_change, h_start, h_cont, v_start, v_cont,
            j_start, j_end, dp_row);
    }
}

void famsa_cpu_dp_row_profprof(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* p2_n_sym,
    const int64_t* v_gap_start,
    const int64_t* v_gap_cont,
    int64_t col1_n_non_gaps,
    int64_t row_delta_t,
    int64_t row_h_start,
    int64_t row_h_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row)
{
    int isa = famsa_cpu_detect_isa();
    if (isa == FAMSA_ISA_AVX512) {
        famsa_cpu_dp_row_profprof_avx512(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            t_row, gaps_p2_change, p2_n_sym, v_gap_start, v_gap_cont,
            col1_n_non_gaps, row_delta_t, row_h_start, row_h_cont,
            j_start, j_end, dp_row);
    } else if (isa == FAMSA_ISA_AVX2) {
        famsa_cpu_dp_row_profprof_avx2(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            t_row, gaps_p2_change, p2_n_sym, v_gap_start, v_gap_cont,
            col1_n_non_gaps, row_delta_t, row_h_start, row_h_cont,
            j_start, j_end, dp_row);
    } else {
        famsa_cpu_dp_row_profprof_scalar(
            prev_d, prev_h, prev_v, curr_d, curr_h, curr_v,
            t_row, gaps_p2_change, p2_n_sym, v_gap_start, v_gap_cont,
            col1_n_non_gaps, row_delta_t, row_h_start, row_h_cont,
            j_start, j_end, dp_row);
    }
}
