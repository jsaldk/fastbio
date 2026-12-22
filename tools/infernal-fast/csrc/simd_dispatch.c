#include "simd_kernels.h"

#ifdef INFERNAL_FAST_X86_64
#include <cpuid.h>

static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}
#endif

int ifast_detect_isa(void) {
#ifdef INFERNAL_FAST_X86_64
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf < 7) {
        return IFAST_ISA_SCALAR;
    }
    __cpuid(1, eax, ebx, ecx, edx);
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx = (ecx & (1u << 28)) != 0;
    int has_fma = (ecx & (1u << 12)) != 0;
    if (!has_osxsave || !has_avx || !has_fma) {
        return IFAST_ISA_SCALAR;
    }
    uint64_t xcr0 = read_xcr0();
    int ymm_ok = (xcr0 & 0x6u) == 0x6u;
    int zmm_ok = (xcr0 & 0xe6u) == 0xe6u;

    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx2 = (ebx & (1u << 5)) != 0;
    int has_avx512f = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;

    if (zmm_ok && has_avx512f && has_avx512bw && has_avx512vl) {
        return IFAST_ISA_AVX512;
    }
    if (ymm_ok && has_avx2) {
        return IFAST_ISA_AVX2;
    }
#endif
    return IFAST_ISA_SCALAR;
}

const char* ifast_isa_name(int isa) {
    switch (isa) {
        case IFAST_ISA_AVX512: return "AVX-512 (64-wide u8 SSV / 16-wide f32 HMM & CM)";
        case IFAST_ISA_AVX2:   return "AVX2+FMA (32-wide u8 SSV / 8-wide f32 HMM & CM)";
        default:               return "Scalar (portable C11 fallback)";
    }
}

size_t ifast_ssv_scan(
    int isa,
    const uint8_t* seq,
    size_t seq_len,
    const uint8_t* rbv,
    int32_t m_states,
    int32_t q_vecs,
    uint8_t bias_b,
    uint8_t thresh_u8,
    int32_t win_pad_left,
    int32_t win_pad_right,
    ifast_ssv_hit_t* out_hits,
    size_t max_hits
) {
#ifdef INFERNAL_FAST_X86_64
    if (isa == IFAST_ISA_AVX512) {
        return ifast_ssv_scan_avx512(seq, seq_len, rbv, m_states, q_vecs, bias_b, thresh_u8, win_pad_left, win_pad_right, out_hits, max_hits);
    }
    if (isa == IFAST_ISA_AVX2) {
        return ifast_ssv_scan_avx2(seq, seq_len, rbv, m_states, q_vecs, bias_b, thresh_u8, win_pad_left, win_pad_right, out_hits, max_hits);
    }
#endif
    return ifast_ssv_scan_scalar(seq, seq_len, rbv, m_states, q_vecs, bias_b, thresh_u8, win_pad_left, win_pad_right, out_hits, max_hits);
}

float ifast_p7_forward(
    int isa,
    const ifast_p7_f32_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len,
    float* out_m_rows,
    float* out_i_rows,
    float* out_d_rows,
    float* out_scales,
    float* out_x_rows
) {
#ifdef INFERNAL_FAST_X86_64
    if (isa == IFAST_ISA_AVX512) {
        return ifast_p7_forward_avx512(prof, seq, seq_len, out_m_rows, out_i_rows, out_d_rows, out_scales, out_x_rows);
    }
    if (isa == IFAST_ISA_AVX2) {
        return ifast_p7_forward_avx2(prof, seq, seq_len, out_m_rows, out_i_rows, out_d_rows, out_scales, out_x_rows);
    }
#endif
    return ifast_p7_forward_scalar(prof, seq, seq_len, out_m_rows, out_i_rows, out_d_rows, out_scales, out_x_rows);
}

void ifast_p7_backward_posterior(
    int isa,
    const ifast_p7_f32_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len,
    const float* fwd_m_rows,
    const float* fwd_i_rows,
    const float* fwd_d_rows,
    const float* fwd_scales,
    const float* fwd_x_rows,
    float* out_post_m,
    float* out_post_i,
    float* out_post_b,
    float* out_post_e,
    float* out_compo_counts
) {
#ifdef INFERNAL_FAST_X86_64
    if (isa == IFAST_ISA_AVX512) {
        ifast_p7_backward_posterior_avx512(prof, seq, seq_len, fwd_m_rows, fwd_i_rows, fwd_d_rows, fwd_scales, fwd_x_rows,
                                           out_post_m, out_post_i, out_post_b, out_post_e, out_compo_counts);
        return;
    }
    if (isa == IFAST_ISA_AVX2) {
        ifast_p7_backward_posterior_avx2(prof, seq, seq_len, fwd_m_rows, fwd_i_rows, fwd_d_rows, fwd_scales, fwd_x_rows,
                                         out_post_m, out_post_i, out_post_b, out_post_e, out_compo_counts);
        return;
    }
#endif
    ifast_p7_backward_posterior_scalar(prof, seq, seq_len, fwd_m_rows, fwd_i_rows, fwd_d_rows, fwd_scales, fwd_x_rows,
                                       out_post_m, out_post_i, out_post_b, out_post_e, out_compo_counts);
}

float ifast_p7_viterbi(int isa, const ifast_p7_f32_prof_t* prof, const uint8_t* seq, size_t seq_len) {
#ifdef INFERNAL_FAST_X86_64
    if (isa == IFAST_ISA_AVX512) {
        return ifast_p7_viterbi_avx512(prof, seq, seq_len);
    }
    if (isa == IFAST_ISA_AVX2) {
        return ifast_p7_viterbi_avx2(prof, seq, seq_len);
    }
#endif
    return ifast_p7_viterbi_scalar(prof, seq, seq_len);
}

float ifast_p7_viterbi_i16(int isa, const ifast_p7_i16_prof_t* prof, const uint8_t* seq, size_t seq_len) {
#ifdef INFERNAL_FAST_X86_64
    if (isa == IFAST_ISA_AVX512) {
        return ifast_p7_viterbi_i16_avx512(prof, seq, seq_len);
    }
    if (isa == IFAST_ISA_AVX2) {
        return ifast_p7_viterbi_i16_avx2(prof, seq, seq_len);
    }
#endif
    return ifast_p7_viterbi_i16_scalar(prof, seq, seq_len);
}

float ifast_cm_dp(
    int isa,
    const ifast_cm_dp_model_t* cm,
    const ifast_cm_bands_t* bands,
    const uint8_t* seq,
    int32_t env_len,
    int32_t glocal,
    int32_t is_inside,
    float* alpha,
    int32_t* out_best_i,
    int32_t* out_best_j
) {
#ifdef INFERNAL_FAST_X86_64
    if (isa == IFAST_ISA_AVX512) {
        return ifast_cm_dp_avx512(cm, bands, seq, env_len, glocal, is_inside, alpha, out_best_i, out_best_j);
    }
    if (isa == IFAST_ISA_AVX2) {
        return ifast_cm_dp_avx2(cm, bands, seq, env_len, glocal, is_inside, alpha, out_best_i, out_best_j);
    }
#endif
    return ifast_cm_dp_scalar(cm, bands, seq, env_len, glocal, is_inside, alpha, out_best_i, out_best_j);
}

void ifast_cm_cyk_relax(int isa, float* dst, const float* src, float add_val, size_t n) {
#ifdef INFERNAL_FAST_X86_64
    if (isa == IFAST_ISA_AVX512) {
        ifast_cm_cyk_relax_avx512(dst, src, add_val, n);
        return;
    }
    if (isa == IFAST_ISA_AVX2) {
        ifast_cm_cyk_relax_avx2(dst, src, add_val, n);
        return;
    }
#endif
    ifast_cm_cyk_relax_scalar(dst, src, add_val, n);
}

void ifast_cm_inside_relax(int isa, float* dst, const float* src, float add_val, size_t n) {
#ifdef INFERNAL_FAST_X86_64
    if (isa == IFAST_ISA_AVX512) {
        ifast_cm_inside_relax_avx512(dst, src, add_val, n);
        return;
    }
    if (isa == IFAST_ISA_AVX2) {
        ifast_cm_inside_relax_avx2(dst, src, add_val, n);
        return;
    }
#endif
    ifast_cm_inside_relax_scalar(dst, src, add_val, n);
}

void ifast_cm_add_emit_vec(int isa, float* dst, const float* emit_vec, size_t n) {
#ifdef INFERNAL_FAST_X86_64
    if (isa == IFAST_ISA_AVX512) {
        ifast_cm_add_emit_vec_avx512(dst, emit_vec, n);
        return;
    }
    if (isa == IFAST_ISA_AVX2) {
        ifast_cm_add_emit_vec_avx2(dst, emit_vec, n);
        return;
    }
#endif
    ifast_cm_add_emit_vec_scalar(dst, emit_vec, n);
}

void ifast_cm_add_const(int isa, float* dst, float val, size_t n) {
    (void)isa;
    for (size_t i = 0; i < n; ++i) {
        dst[i] += val;
    }
}
