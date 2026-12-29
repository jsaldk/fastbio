#include "trimal_kernels.h"

#include <immintrin.h>

void trimal_identity_range_avx512(
    const TrimalEncoded *enc,
    size_t row_i,
    size_t j_begin,
    size_t j_end,
    float *ident_out,
    float *weight_out)
{
    if (j_begin >= j_end) {
        return;
    }
    const uint8_t *dense = enc->dense;
    const size_t stride = enc->dense_stride;
    const uint32_t *nz = enc->nz;
    const uint32_t *sp_off = enc->sparse_offsets;
    const uint32_t *sp_ent = enc->sparse_entries;
    const uint64_t *sp_sig = enc->sparse_sigs;

    const uint8_t *a = dense + row_i * stride;
    const uint64_t nz_a = (uint64_t)nz[row_i];
    const int has_sparse = (sp_off != NULL);
    const uint64_t sig_a = has_sparse ? sp_sig[row_i] : 0ULL;
    const uint32_t *ea = has_sparse ? (sp_ent + sp_off[row_i]) : NULL;
    const size_t na = has_sparse ? (size_t)(sp_off[row_i + 1] - sp_off[row_i]) : 0;

    const __m512i vzero = _mm512_setzero_si512();
    size_t j = j_begin;

    for (; j + 4 <= j_end; j += 4) {
        uint64_t hits[4] = {0, 0, 0, 0};
        uint64_t bnzs[4] = {0, 0, 0, 0};

        if (stride > 0) {
            const uint8_t *b0 = dense + (j + 0) * stride;
            const uint8_t *b1 = dense + (j + 1) * stride;
            const uint8_t *b2 = dense + (j + 2) * stride;
            const uint8_t *b3 = dense + (j + 3) * stride;

            uint64_t h0 = 0, n0 = 0;
            uint64_t h1 = 0, n1 = 0;
            uint64_t h2 = 0, n2 = 0;
            uint64_t h3 = 0, n3 = 0;

            for (size_t c = 0; c < stride; c += 64) {
                __m512i va = _mm512_loadu_si512((const void *)(a + c));
                __mmask64 a_nz = _mm512_cmpneq_epi8_mask(va, vzero);

                __m512i vb0 = _mm512_loadu_si512((const void *)(b0 + c));
                __mmask64 bnz0 = _mm512_mask_cmpneq_epi8_mask(a_nz, vb0, vzero);
                __mmask64 hit0 = _mm512_mask_cmpeq_epi8_mask(a_nz, va, vb0);
                n0 += (uint64_t)__builtin_popcountll((unsigned long long)bnz0);
                h0 += (uint64_t)__builtin_popcountll((unsigned long long)hit0);

                __m512i vb1 = _mm512_loadu_si512((const void *)(b1 + c));
                __mmask64 bnz1 = _mm512_mask_cmpneq_epi8_mask(a_nz, vb1, vzero);
                __mmask64 hit1 = _mm512_mask_cmpeq_epi8_mask(a_nz, va, vb1);
                n1 += (uint64_t)__builtin_popcountll((unsigned long long)bnz1);
                h1 += (uint64_t)__builtin_popcountll((unsigned long long)hit1);

                __m512i vb2 = _mm512_loadu_si512((const void *)(b2 + c));
                __mmask64 bnz2 = _mm512_mask_cmpneq_epi8_mask(a_nz, vb2, vzero);
                __mmask64 hit2 = _mm512_mask_cmpeq_epi8_mask(a_nz, va, vb2);
                n2 += (uint64_t)__builtin_popcountll((unsigned long long)bnz2);
                h2 += (uint64_t)__builtin_popcountll((unsigned long long)hit2);

                __m512i vb3 = _mm512_loadu_si512((const void *)(b3 + c));
                __mmask64 bnz3 = _mm512_mask_cmpneq_epi8_mask(a_nz, vb3, vzero);
                __mmask64 hit3 = _mm512_mask_cmpeq_epi8_mask(a_nz, va, vb3);
                n3 += (uint64_t)__builtin_popcountll((unsigned long long)bnz3);
                h3 += (uint64_t)__builtin_popcountll((unsigned long long)hit3);
            }

            hits[0] = h0; hits[1] = h1; hits[2] = h2; hits[3] = h3;
            bnzs[0] = n0; bnzs[1] = n1; bnzs[2] = n2; bnzs[3] = n3;
        }

        if (sig_a != 0) {
            for (size_t u = 0; u < 4; u++) {
                size_t ju = j + u;
                if ((sig_a & sp_sig[ju]) != 0) {
                    const uint32_t *eb = sp_ent + sp_off[ju];
                    size_t nb = (size_t)(sp_off[ju + 1] - sp_off[ju]);
                    trimal_sparse_merge(ea, na, eb, nb, &hits[u], &bnzs[u]);
                }
            }
        }

        size_t out_base = j - j_begin;
        for (size_t u = 0; u < 4; u++) {
            uint64_t dst = nz_a + (uint64_t)nz[j + u] - bnzs[u];
            float id = (float)hits[u] / (float)dst;
            if (ident_out != NULL) ident_out[out_base + u] = id;
            if (weight_out != NULL) weight_out[out_base + u] = 100.0f - id * 100.0f;
        }
    }

    for (; j < j_end; j++) {
        uint64_t hit = 0;
        uint64_t bnz = 0;
        if (stride > 0) {
            const uint8_t *b = dense + j * stride;
            for (size_t c = 0; c < stride; c += 64) {
                __m512i va = _mm512_loadu_si512((const void *)(a + c));
                __mmask64 a_nz = _mm512_cmpneq_epi8_mask(va, vzero);
                __m512i vb = _mm512_loadu_si512((const void *)(b + c));
                __mmask64 bnz_m = _mm512_mask_cmpneq_epi8_mask(a_nz, vb, vzero);
                __mmask64 hit_m = _mm512_mask_cmpeq_epi8_mask(a_nz, va, vb);
                bnz += (uint64_t)__builtin_popcountll((unsigned long long)bnz_m);
                hit += (uint64_t)__builtin_popcountll((unsigned long long)hit_m);
            }
        }
        if (sig_a != 0 && (sig_a & sp_sig[j]) != 0) {
            const uint32_t *eb = sp_ent + sp_off[j];
            size_t nb = (size_t)(sp_off[j + 1] - sp_off[j]);
            trimal_sparse_merge(ea, na, eb, nb, &hit, &bnz);
        }
        uint64_t dst = nz_a + (uint64_t)nz[j] - bnz;
        float id = (float)hit / (float)dst;
        size_t out_idx = j - j_begin;
        if (ident_out != NULL) ident_out[out_idx] = id;
        if (weight_out != NULL) weight_out[out_idx] = 100.0f - id * 100.0f;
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
