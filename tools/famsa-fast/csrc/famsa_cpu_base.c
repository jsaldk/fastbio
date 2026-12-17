#include "famsa_kernels.h"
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
