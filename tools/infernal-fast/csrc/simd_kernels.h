#ifndef INFERNAL_FAST_SIMD_KERNELS_H
#define INFERNAL_FAST_SIMD_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Active CPU SIMD backend level */
#define IFAST_ISA_SCALAR  0
#define IFAST_ISA_AVX2    1
#define IFAST_ISA_AVX512  2

int ifast_detect_isa(void);
const char* ifast_isa_name(int isa);

/* -------------------------------------------------------------------------
 * SSV / MSV striped unsigned 8-bit nucleotide scan
 *
 * `rbv` layout for stripe width W (1=scalar, 32=AVX2, 64=AVX-512):
 *   Q = (M + W - 1) / W
 *   5 symbols (0=A, 1=C, 2=G, 3=U, 4=N), each symbol occupies Q * W bytes:
 *     rbv[sym * (Q * W) + q * W + lane] = cost for state k = lane * Q + q + 1
 *   Unused padding states (k > M) have cost = 255.
 *
 * Returns number of merged hit windows written into (out_starts, out_ends),
 * each representing 0-based inclusive sequence coordinates [start, end]
 * expanded by `win_pad` around triggered positions and merged if overlapping.
 * ------------------------------------------------------------------------- */
typedef struct {
    int32_t start;
    int32_t end;
    uint8_t max_u8;
} ifast_ssv_hit_t;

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
);

/* Direct ISA entrypoints (for unit parity tests) */
size_t ifast_ssv_scan_scalar(
    const uint8_t* seq, size_t seq_len, const uint8_t* rbv,
    int32_t m_states, int32_t q_vecs, uint8_t bias_b, uint8_t thresh_u8,
    int32_t win_pad_left, int32_t win_pad_right, ifast_ssv_hit_t* out_hits, size_t max_hits);

size_t ifast_ssv_scan_avx2(
    const uint8_t* seq, size_t seq_len, const uint8_t* rbv,
    int32_t m_states, int32_t q_vecs, uint8_t bias_b, uint8_t thresh_u8,
    int32_t win_pad_left, int32_t win_pad_right, ifast_ssv_hit_t* out_hits, size_t max_hits);

size_t ifast_ssv_scan_avx512(
    const uint8_t* seq, size_t seq_len, const uint8_t* rbv,
    int32_t m_states, int32_t q_vecs, uint8_t bias_b, uint8_t thresh_u8,
    int32_t win_pad_left, int32_t win_pad_right, ifast_ssv_hit_t* out_hits, size_t max_hits);

/* -------------------------------------------------------------------------
 * Plan-7 HMM striped kernels (Viterbi i16, Forward f32, Backward f32)
 *
 * Striped f32 profile for width Wf (1=scalar, 8=AVX2, 16=AVX-512):
 *   Qf = (M + Wf - 1) / Wf
 *   Transitions per q (in stripe order, state k = lane * Qf + q + 1):
 *     tp_mm[q*Wf+lane] = t[k-1][MM] (for k=1: 0)
 *     tp_im[q*Wf+lane] = t[k-1][IM] (for k=1: 0)
 *     tp_dm[q*Wf+lane] = t[k-1][DM] (for k=1: 0)
 *     tp_bm[q*Wf+lane] = t_BM(k)    (local entry or glocal 1.0 at k=1)
 *     tp_mi[q*Wf+lane] = t[k][MI]
 *     tp_ii[q*Wf+lane] = t[k][II]
 *     tp_md[q*Wf+lane] = t[k-1][MD] (for k=1: 0)
 *     tp_dd[q*Wf+lane] = t[k-1][DD] (for k=1: 0)
 *     tp_me[q*Wf+lane] = t_ME(k)    (local 1.0 or glocal 1.0 at k=M)
 *   Emissions per symbol a in 0..5:
 *     em[a * Qf * Wf + q * Wf + lane] = match odds ratio e_m(k, a) / f(a)
 *     ei[a * Qf * Wf + q * Wf + lane] = insert odds ratio e_i(k, a) / f(a)
 *
 * Note: For glocal Forward/Backward, `glocal = 1` sets B->M_1 = 1, M_M->E = 1,
 * D_M->E = 1 (and N/C flanking transitions still apply with length scaling).
 * ------------------------------------------------------------------------- */
typedef struct {
    int32_t m_states;
    int32_t q_vecs;
    int32_t width;
    int32_t glocal;
    /* Flanking special transitions (probabilities) */
    float x_nn; /* N->N */
    float x_nb; /* N->B */
    float x_ec; /* E->C */
    float x_ej; /* E->J (0 in unihit) */
    float x_cc; /* C->C */
    float x_ct; /* C->T */
    float x_jj; /* J->J */
    float x_jb; /* J->B */
    /* Striped transition arrays (each q_vecs * width floats) */
    const float* tp_mm;
    const float* tp_im;
    const float* tp_dm;
    const float* tp_bm;
    const float* tp_mi;
    const float* tp_ii;
    const float* tp_md;
    const float* tp_dd;
    const float* tp_me;
    /* Striped emission odds arrays (each 5 * q_vecs * width floats) */
    const float* em;
    const float* ei;
    /* Backward-indexed transitions for state k -> k+1 (each q_vecs * width floats) */
    const float* bp_mm; /* t[k][MM] (for k=M: 0) */
    const float* bp_im; /* t[k][IM] (for k=M: 0) */
    const float* bp_dm; /* t[k][DM] (for k=M: 0) */
    const float* bp_md; /* t[k][MD] (for k=M: 0) */
    const float* bp_dd; /* t[k][DD] (for k=M: 0) */
    /* Mask: 1.0 for valid k <= M, 0.0 for padding k > M */
    const float* valid_mask;
} ifast_p7_f32_prof_t;

/* Forward: returns log-odds score in nats (raw Forward - Null1).
 * If `out_m_rows`, `out_i_rows`, `out_d_rows`, `out_scales`, `out_x` are non-NULL,
 * stores the full DP matrix (rows 0..=L, each row `q_vecs * width` floats) for Backward/posterior. */
float ifast_p7_forward(
    int isa,
    const ifast_p7_f32_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len,
    float* out_m_rows,
    float* out_i_rows,
    float* out_d_rows,
    float* out_scales,
    float* out_x_rows /* (seq_len+1) * 5 floats: [E, N, J, B, C] */
);

/* Backward + posterior match/insert accumulation:
 * Computes per-position posterior probability matrix `post_m[i * (M+1) + k]` (for i=1..=L, k=1..=M)
 * and `post_n[i]` / `post_c[i]` / `post_e[i]` / `post_b[i]`, plus optional nucleotide
 * emission posterior counts `emit_post[4]` for null2 bias. */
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
    float* out_post_m,      /* (seq_len + 1) * (M + 1), row-major [i][k] */
    float* out_post_i,      /* (seq_len + 1) * (M + 1), optional */
    float* out_post_b,      /* (seq_len + 1), optional */
    float* out_post_e,      /* (seq_len + 1), optional */
    float* out_compo_counts /* 4 floats, optional */
);

/* Local Viterbi (f32 log-odds in nats) */
float ifast_p7_viterbi(
    int isa,
    const ifast_p7_f32_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len
);

/* Striped 16-bit integer Local Viterbi filter (16-wide AVX2 / 32-wide AVX-512, 2x wider than f32) */
typedef struct {
    int32_t m_states;
    int32_t q_vecs;
    int32_t width;
    float scale_nats;
    /* Flanking special transitions in scaled float units (no per-step quantization drift) */
    float l_nn;
    float l_nb;
    float l_ec;
    float l_ej;
    float l_cc;
    float l_ct;
    float l_jj;
    float l_jb;
    /* Striped i16 log-odds transition arrays (each q_vecs * width int16_t) */
    const int16_t* tp_mm;
    const int16_t* tp_im;
    const int16_t* tp_dm;
    const int16_t* tp_bm;
    const int16_t* tp_mi;
    const int16_t* tp_ii;
    const int16_t* tp_md;
    const int16_t* tp_dd;
    /* Striped i16 log-odds emission arrays (each 5 * q_vecs * width int16_t) */
    const int16_t* em;
    const int16_t* ei;
} ifast_p7_i16_prof_t;

float ifast_p7_viterbi_i16(
    int isa,
    const ifast_p7_i16_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len
);

float ifast_p7_viterbi_i16_scalar(const ifast_p7_i16_prof_t* prof, const uint8_t* seq, size_t seq_len);
float ifast_p7_viterbi_i16_avx2(const ifast_p7_i16_prof_t* prof, const uint8_t* seq, size_t seq_len);
float ifast_p7_viterbi_i16_avx512(const ifast_p7_i16_prof_t* prof, const uint8_t* seq, size_t seq_len);

/* Direct ISA entrypoints for HMM Forward/Backward/Viterbi */
float ifast_p7_forward_scalar(const ifast_p7_f32_prof_t* prof, const uint8_t* seq, size_t seq_len,
    float* out_m, float* out_i, float* out_d, float* out_scales, float* out_x);
float ifast_p7_forward_avx2(const ifast_p7_f32_prof_t* prof, const uint8_t* seq, size_t seq_len,
    float* out_m, float* out_i, float* out_d, float* out_scales, float* out_x);
float ifast_p7_forward_avx512(const ifast_p7_f32_prof_t* prof, const uint8_t* seq, size_t seq_len,
    float* out_m, float* out_i, float* out_d, float* out_scales, float* out_x);

void ifast_p7_backward_posterior_scalar(const ifast_p7_f32_prof_t* prof, const uint8_t* seq, size_t seq_len,
    const float* fwd_m, const float* fwd_i, const float* fwd_d, const float* fwd_scales, const float* fwd_x,
    float* out_post_m, float* out_post_i, float* out_post_b, float* out_post_e, float* out_compo);
void ifast_p7_backward_posterior_avx2(const ifast_p7_f32_prof_t* prof, const uint8_t* seq, size_t seq_len,
    const float* fwd_m, const float* fwd_i, const float* fwd_d, const float* fwd_scales, const float* fwd_x,
    float* out_post_m, float* out_post_i, float* out_post_b, float* out_post_e, float* out_compo);
void ifast_p7_backward_posterior_avx512(const ifast_p7_f32_prof_t* prof, const uint8_t* seq, size_t seq_len,
    const float* fwd_m, const float* fwd_i, const float* fwd_d, const float* fwd_scales, const float* fwd_x,
    float* out_post_m, float* out_post_i, float* out_post_b, float* out_post_e, float* out_compo);

float ifast_p7_viterbi_scalar(const ifast_p7_f32_prof_t* prof, const uint8_t* seq, size_t seq_len);
float ifast_p7_viterbi_avx2(const ifast_p7_f32_prof_t* prof, const uint8_t* seq, size_t seq_len);
float ifast_p7_viterbi_avx512(const ifast_p7_f32_prof_t* prof, const uint8_t* seq, size_t seq_len);

/* -------------------------------------------------------------------------
 * Banded CM CYK and Inside vectorized inner-loop & whole-envelope kernels
 *
 * Operates over contiguous `d` slices of length `n`:
 *   CYK:    dst[i] = max(dst[i], src[i] + add_val)
 *   Inside: dst[i] = log2_sum_exp(dst[i], src[i] + add_val)
 *   Add:    dst[i] += emit_vec[i]
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t off;
    uint16_t dlo;
    uint16_t dhi;
} ifast_row_band_t;

typedef struct {
    const int32_t* jmin;
    const int32_t* jmax;
    const uint32_t* state_row_base;
    const ifast_row_band_t* rows;
} ifast_cm_bands_t;

typedef struct {
    int32_t m;
    const uint8_t* sttype;
    const int32_t* cfirst;
    const int32_t* cnum;
    const float* tsc;          /* m * 6 */
    const float* esc_singlet;  /* m * 5 */
    const float* esc_pair_r;   /* m * 25, indexed [v*25 + sym_r*5 + sym_l] */
    const float* endsc;        /* m */
    const int32_t* begin_v;    /* n_begin */
    const float* begin_sc;     /* n_begin */
    int32_t n_begin;
    float el_selfsc;
    float root_scale;
} ifast_cm_dp_model_t;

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
);

float ifast_cm_dp_scalar(
    const ifast_cm_dp_model_t* cm, const ifast_cm_bands_t* bands, const uint8_t* seq,
    int32_t env_len, int32_t glocal, int32_t is_inside, float* alpha, int32_t* out_best_i, int32_t* out_best_j);
float ifast_cm_dp_avx2(
    const ifast_cm_dp_model_t* cm, const ifast_cm_bands_t* bands, const uint8_t* seq,
    int32_t env_len, int32_t glocal, int32_t is_inside, float* alpha, int32_t* out_best_i, int32_t* out_best_j);
float ifast_cm_dp_avx512(
    const ifast_cm_dp_model_t* cm, const ifast_cm_bands_t* bands, const uint8_t* seq,
    int32_t env_len, int32_t glocal, int32_t is_inside, float* alpha, int32_t* out_best_i, int32_t* out_best_j);

void ifast_cm_cyk_relax(int isa, float* dst, const float* src, float add_val, size_t n);
void ifast_cm_inside_relax(int isa, float* dst, const float* src, float add_val, size_t n);
void ifast_cm_add_emit_vec(int isa, float* dst, const float* emit_vec, size_t n);
void ifast_cm_add_const(int isa, float* dst, float val, size_t n);

void ifast_cm_cyk_relax_scalar(float* dst, const float* src, float add_val, size_t n);
void ifast_cm_cyk_relax_avx2(float* dst, const float* src, float add_val, size_t n);
void ifast_cm_cyk_relax_avx512(float* dst, const float* src, float add_val, size_t n);

void ifast_cm_inside_relax_scalar(float* dst, const float* src, float add_val, size_t n);
void ifast_cm_inside_relax_avx2(float* dst, const float* src, float add_val, size_t n);
void ifast_cm_inside_relax_avx512(float* dst, const float* src, float add_val, size_t n);

void ifast_cm_add_emit_vec_scalar(float* dst, const float* emit_vec, size_t n);
void ifast_cm_add_emit_vec_avx2(float* dst, const float* emit_vec, size_t n);
void ifast_cm_add_emit_vec_avx512(float* dst, const float* emit_vec, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* INFERNAL_FAST_SIMD_KERNELS_H */
