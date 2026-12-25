#include "trimal_kernels.h"

#include <immintrin.h>

void trimal_identity_row_avx512(
    const uint8_t *enc,
    size_t n_seqs,
    size_t stride,
    size_t row_i,
    float *ident_out,
    float *weight_out)
{
    const uint8_t *a = enc + row_i * stride;
    const __m512i vzero = _mm512_setzero_si512();
    size_t j = row_i + 1;

    for (; j + 4 <= n_seqs; j += 4) {
        const uint8_t *b0 = enc + (j + 0) * stride;
        const uint8_t *b1 = enc + (j + 1) * stride;
        const uint8_t *b2 = enc + (j + 2) * stride;
        const uint8_t *b3 = enc + (j + 3) * stride;

        uint64_t h0 = 0, z0 = 0;
        uint64_t h1 = 0, z1 = 0;
        uint64_t h2 = 0, z2 = 0;
        uint64_t h3 = 0, z3 = 0;

        for (size_t c = 0; c < stride; c += 64) {
            __m512i va = _mm512_loadu_si512((const void *)(a + c));

            __m512i vb0 = _mm512_loadu_si512((const void *)(b0 + c));
            __mmask64 bz0 = _mm512_cmpeq_epi8_mask(_mm512_or_si512(va, vb0), vzero);
            __mmask64 eq0 = _mm512_cmpeq_epi8_mask(va, vb0);
            z0 += (uint64_t)__builtin_popcountll((unsigned long long)bz0);
            h0 += (uint64_t)__builtin_popcountll((unsigned long long)(eq0 & ~bz0));

            __m512i vb1 = _mm512_loadu_si512((const void *)(b1 + c));
            __mmask64 bz1 = _mm512_cmpeq_epi8_mask(_mm512_or_si512(va, vb1), vzero);
            __mmask64 eq1 = _mm512_cmpeq_epi8_mask(va, vb1);
            z1 += (uint64_t)__builtin_popcountll((unsigned long long)bz1);
            h1 += (uint64_t)__builtin_popcountll((unsigned long long)(eq1 & ~bz1));

            __m512i vb2 = _mm512_loadu_si512((const void *)(b2 + c));
            __mmask64 bz2 = _mm512_cmpeq_epi8_mask(_mm512_or_si512(va, vb2), vzero);
            __mmask64 eq2 = _mm512_cmpeq_epi8_mask(va, vb2);
            z2 += (uint64_t)__builtin_popcountll((unsigned long long)bz2);
            h2 += (uint64_t)__builtin_popcountll((unsigned long long)(eq2 & ~bz2));

            __m512i vb3 = _mm512_loadu_si512((const void *)(b3 + c));
            __mmask64 bz3 = _mm512_cmpeq_epi8_mask(_mm512_or_si512(va, vb3), vzero);
            __mmask64 eq3 = _mm512_cmpeq_epi8_mask(va, vb3);
            z3 += (uint64_t)__builtin_popcountll((unsigned long long)bz3);
            h3 += (uint64_t)__builtin_popcountll((unsigned long long)(eq3 & ~bz3));
        }

        uint64_t hits[4] = {h0, h1, h2, h3};
        uint64_t zeros[4] = {z0, z1, z2, z3};
        for (size_t u = 0; u < 4; u++) {
            uint64_t dst = (uint64_t)stride - zeros[u];
            float id = (float)hits[u] / (float)dst;
            if (ident_out != NULL) ident_out[j + u] = id;
            weight_out[j + u] = 100.0f - id * 100.0f;
        }
    }

    for (; j < n_seqs; j++) {
        const uint8_t *b = enc + j * stride;
        uint64_t hit = 0, bz_cnt = 0;
        for (size_t c = 0; c < stride; c += 64) {
            __m512i va = _mm512_loadu_si512((const void *)(a + c));
            __m512i vb = _mm512_loadu_si512((const void *)(b + c));
            __mmask64 bz = _mm512_cmpeq_epi8_mask(_mm512_or_si512(va, vb), vzero);
            __mmask64 eq = _mm512_cmpeq_epi8_mask(va, vb);
            bz_cnt += (uint64_t)__builtin_popcountll((unsigned long long)bz);
            hit += (uint64_t)__builtin_popcountll((unsigned long long)(eq & ~bz));
        }
        uint64_t dst = (uint64_t)stride - bz_cnt;
        float id = (float)hit / (float)dst;
        if (ident_out != NULL) ident_out[j] = id;
        weight_out[j] = 100.0f - id * 100.0f;
    }
}

void trimal_accum_rows_f64_avx512(
    const float *w_mat,
    size_t n_seqs,
    const uint32_t *row_ids,
    size_t n_rows,
    double *acc_out)
{
    size_t r = 0;
    for (; r + 4 <= n_rows; r += 4) {
        const float *p0 = w_mat + (size_t)row_ids[r + 0] * n_seqs;
        const float *p1 = w_mat + (size_t)row_ids[r + 1] * n_seqs;
        const float *p2 = w_mat + (size_t)row_ids[r + 2] * n_seqs;
        const float *p3 = w_mat + (size_t)row_ids[r + 3] * n_seqs;
        size_t k = 0;
        for (; k + 8 <= n_seqs; k += 8) {
            __m512d acc = _mm512_loadu_pd(acc_out + k);
            acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm256_loadu_ps(p0 + k)));
            acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm256_loadu_ps(p1 + k)));
            acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm256_loadu_ps(p2 + k)));
            acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm256_loadu_ps(p3 + k)));
            _mm512_storeu_pd(acc_out + k, acc);
        }
        for (; k < n_seqs; k++) {
            acc_out[k] += (double)p0[k] + (double)p1[k] + (double)p2[k] + (double)p3[k];
        }
    }
    for (; r < n_rows; r++) {
        const float *p0 = w_mat + (size_t)row_ids[r] * n_seqs;
        size_t k = 0;
        for (; k + 8 <= n_seqs; k += 8) {
            __m512d acc = _mm512_loadu_pd(acc_out + k);
            acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_mm256_loadu_ps(p0 + k)));
            _mm512_storeu_pd(acc_out + k, acc);
        }
        for (; k < n_seqs; k++) {
            acc_out[k] += (double)p0[k];
        }
    }
}

void trimal_accum_rows_f32_avx512(
    const float *w_mat,
    size_t row_stride,
    size_t col_len,
    const uint32_t *row_ids,
    size_t n_rows,
    float *acc_out,
    int overwrite)
{
    size_t r = 0;
    int first = overwrite;

    for (; r + 8 <= n_rows; r += 8) {
        const float *p0 = w_mat + (size_t)row_ids[r + 0] * row_stride;
        const float *p1 = w_mat + (size_t)row_ids[r + 1] * row_stride;
        const float *p2 = w_mat + (size_t)row_ids[r + 2] * row_stride;
        const float *p3 = w_mat + (size_t)row_ids[r + 3] * row_stride;
        const float *p4 = w_mat + (size_t)row_ids[r + 4] * row_stride;
        const float *p5 = w_mat + (size_t)row_ids[r + 5] * row_stride;
        const float *p6 = w_mat + (size_t)row_ids[r + 6] * row_stride;
        const float *p7 = w_mat + (size_t)row_ids[r + 7] * row_stride;
        size_t k = 0;
        if (first) {
            for (; k + 16 <= col_len; k += 16) {
                __m512 a0 = _mm512_add_ps(_mm512_loadu_ps(p0 + k), _mm512_loadu_ps(p1 + k));
                __m512 a1 = _mm512_add_ps(_mm512_loadu_ps(p2 + k), _mm512_loadu_ps(p3 + k));
                __m512 a2 = _mm512_add_ps(_mm512_loadu_ps(p4 + k), _mm512_loadu_ps(p5 + k));
                __m512 a3 = _mm512_add_ps(_mm512_loadu_ps(p6 + k), _mm512_loadu_ps(p7 + k));
                __m512 s01 = _mm512_add_ps(a0, a1);
                __m512 s23 = _mm512_add_ps(a2, a3);
                _mm512_storeu_ps(acc_out + k, _mm512_add_ps(s01, s23));
            }
            for (; k < col_len; k++) {
                acc_out[k] = (p0[k] + p1[k]) + (p2[k] + p3[k]) + (p4[k] + p5[k]) + (p6[k] + p7[k]);
            }
            first = 0;
        } else {
            for (; k + 16 <= col_len; k += 16) {
                __m512 acc = _mm512_loadu_ps(acc_out + k);
                __m512 a0 = _mm512_add_ps(_mm512_loadu_ps(p0 + k), _mm512_loadu_ps(p1 + k));
                __m512 a1 = _mm512_add_ps(_mm512_loadu_ps(p2 + k), _mm512_loadu_ps(p3 + k));
                __m512 a2 = _mm512_add_ps(_mm512_loadu_ps(p4 + k), _mm512_loadu_ps(p5 + k));
                __m512 a3 = _mm512_add_ps(_mm512_loadu_ps(p6 + k), _mm512_loadu_ps(p7 + k));
                __m512 s01 = _mm512_add_ps(a0, a1);
                __m512 s23 = _mm512_add_ps(a2, a3);
                _mm512_storeu_ps(acc_out + k, _mm512_add_ps(acc, _mm512_add_ps(s01, s23)));
            }
            for (; k < col_len; k++) {
                acc_out[k] += (p0[k] + p1[k]) + (p2[k] + p3[k]) + (p4[k] + p5[k]) + (p6[k] + p7[k]);
            }
        }
    }

    for (; r + 4 <= n_rows; r += 4) {
        const float *p0 = w_mat + (size_t)row_ids[r + 0] * row_stride;
        const float *p1 = w_mat + (size_t)row_ids[r + 1] * row_stride;
        const float *p2 = w_mat + (size_t)row_ids[r + 2] * row_stride;
        const float *p3 = w_mat + (size_t)row_ids[r + 3] * row_stride;
        size_t k = 0;
        if (first) {
            for (; k + 16 <= col_len; k += 16) {
                __m512 a0 = _mm512_add_ps(_mm512_loadu_ps(p0 + k), _mm512_loadu_ps(p1 + k));
                __m512 a1 = _mm512_add_ps(_mm512_loadu_ps(p2 + k), _mm512_loadu_ps(p3 + k));
                _mm512_storeu_ps(acc_out + k, _mm512_add_ps(a0, a1));
            }
            for (; k < col_len; k++) {
                acc_out[k] = (p0[k] + p1[k]) + (p2[k] + p3[k]);
            }
            first = 0;
        } else {
            for (; k + 16 <= col_len; k += 16) {
                __m512 acc = _mm512_loadu_ps(acc_out + k);
                __m512 a0 = _mm512_add_ps(_mm512_loadu_ps(p0 + k), _mm512_loadu_ps(p1 + k));
                __m512 a1 = _mm512_add_ps(_mm512_loadu_ps(p2 + k), _mm512_loadu_ps(p3 + k));
                _mm512_storeu_ps(acc_out + k, _mm512_add_ps(acc, _mm512_add_ps(a0, a1)));
            }
            for (; k < col_len; k++) {
                acc_out[k] += (p0[k] + p1[k]) + (p2[k] + p3[k]);
            }
        }
    }

    for (; r < n_rows; r++) {
        const float *p0 = w_mat + (size_t)row_ids[r] * row_stride;
        size_t k = 0;
        if (first) {
            for (; k + 16 <= col_len; k += 16) {
                _mm512_storeu_ps(acc_out + k, _mm512_loadu_ps(p0 + k));
            }
            for (; k < col_len; k++) {
                acc_out[k] = p0[k];
            }
            first = 0;
        } else {
            for (; k + 16 <= col_len; k += 16) {
                __m512 acc = _mm512_loadu_ps(acc_out + k);
                acc = _mm512_add_ps(acc, _mm512_loadu_ps(p0 + k));
                _mm512_storeu_ps(acc_out + k, acc);
            }
            for (; k < col_len; k++) {
                acc_out[k] += p0[k];
            }
        }
    }

    if (first) {
        for (size_t k = 0; k < col_len; k++) {
            acc_out[k] = 0.0f;
        }
    }
}
