#include "trimal_kernels.h"

#include <immintrin.h>

static inline uint64_t hsum_epi64_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi64(lo, hi);
    __m128i shuf = _mm_unpackhi_epi64(s, s);
    s = _mm_add_epi64(s, shuf);
    return (uint64_t)_mm_cvtsi128_si64(s);
}

void trimal_identity_range_avx2(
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

    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vff = _mm256_set1_epi8(-1);
    size_t j = j_begin;

    for (; j + 4 <= j_end; j += 4) {
        uint64_t hits[4] = {0, 0, 0, 0};
        uint64_t bnzs[4] = {0, 0, 0, 0};

        if (stride > 0) {
            const uint8_t *b0 = dense + (j + 0) * stride;
            const uint8_t *b1 = dense + (j + 1) * stride;
            const uint8_t *b2 = dense + (j + 2) * stride;
            const uint8_t *b3 = dense + (j + 3) * stride;

            __m256i htot0 = vzero, ntot0 = vzero;
            __m256i htot1 = vzero, ntot1 = vzero;
            __m256i htot2 = vzero, ntot2 = vzero;
            __m256i htot3 = vzero, ntot3 = vzero;

            size_t c = 0;
            while (c < stride) {
                size_t chunk_end = c + 255 * 32;
                if (chunk_end > stride) chunk_end = stride;

                __m256i h0 = vzero, n0 = vzero;
                __m256i h1 = vzero, n1 = vzero;
                __m256i h2 = vzero, n2 = vzero;
                __m256i h3 = vzero, n3 = vzero;

                for (; c < chunk_end; c += 32) {
                    __m256i va = _mm256_loadu_si256((const __m256i *)(a + c));
                    __m256i a_nz = _mm256_andnot_si256(_mm256_cmpeq_epi8(va, vzero), vff);

                    __m256i vb0 = _mm256_loadu_si256((const __m256i *)(b0 + c));
                    __m256i bz0 = _mm256_cmpeq_epi8(vb0, vzero);
                    __m256i eq0 = _mm256_cmpeq_epi8(va, vb0);
                    n0 = _mm256_sub_epi8(n0, _mm256_andnot_si256(bz0, a_nz));
                    h0 = _mm256_sub_epi8(h0, _mm256_and_si256(a_nz, eq0));

                    __m256i vb1 = _mm256_loadu_si256((const __m256i *)(b1 + c));
                    __m256i bz1 = _mm256_cmpeq_epi8(vb1, vzero);
                    __m256i eq1 = _mm256_cmpeq_epi8(va, vb1);
                    n1 = _mm256_sub_epi8(n1, _mm256_andnot_si256(bz1, a_nz));
                    h1 = _mm256_sub_epi8(h1, _mm256_and_si256(a_nz, eq1));

                    __m256i vb2 = _mm256_loadu_si256((const __m256i *)(b2 + c));
                    __m256i bz2 = _mm256_cmpeq_epi8(vb2, vzero);
                    __m256i eq2 = _mm256_cmpeq_epi8(va, vb2);
                    n2 = _mm256_sub_epi8(n2, _mm256_andnot_si256(bz2, a_nz));
                    h2 = _mm256_sub_epi8(h2, _mm256_and_si256(a_nz, eq2));

                    __m256i vb3 = _mm256_loadu_si256((const __m256i *)(b3 + c));
                    __m256i bz3 = _mm256_cmpeq_epi8(vb3, vzero);
                    __m256i eq3 = _mm256_cmpeq_epi8(va, vb3);
                    n3 = _mm256_sub_epi8(n3, _mm256_andnot_si256(bz3, a_nz));
                    h3 = _mm256_sub_epi8(h3, _mm256_and_si256(a_nz, eq3));
                }

                htot0 = _mm256_add_epi64(htot0, _mm256_sad_epu8(h0, vzero));
                ntot0 = _mm256_add_epi64(ntot0, _mm256_sad_epu8(n0, vzero));
                htot1 = _mm256_add_epi64(htot1, _mm256_sad_epu8(h1, vzero));
                ntot1 = _mm256_add_epi64(ntot1, _mm256_sad_epu8(n1, vzero));
                htot2 = _mm256_add_epi64(htot2, _mm256_sad_epu8(h2, vzero));
                ntot2 = _mm256_add_epi64(ntot2, _mm256_sad_epu8(n2, vzero));
                htot3 = _mm256_add_epi64(htot3, _mm256_sad_epu8(h3, vzero));
                ntot3 = _mm256_add_epi64(ntot3, _mm256_sad_epu8(n3, vzero));
            }

            hits[0] = hsum_epi64_avx2(htot0);
            hits[1] = hsum_epi64_avx2(htot1);
            hits[2] = hsum_epi64_avx2(htot2);
            hits[3] = hsum_epi64_avx2(htot3);
            bnzs[0] = hsum_epi64_avx2(ntot0);
            bnzs[1] = hsum_epi64_avx2(ntot1);
            bnzs[2] = hsum_epi64_avx2(ntot2);
            bnzs[3] = hsum_epi64_avx2(ntot3);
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
            __m256i htot = vzero, ntot = vzero;
            size_t c = 0;
            while (c < stride) {
                size_t chunk_end = c + 255 * 32;
                if (chunk_end > stride) chunk_end = stride;
                __m256i h = vzero, n = vzero;
                for (; c < chunk_end; c += 32) {
                    __m256i va = _mm256_loadu_si256((const __m256i *)(a + c));
                    __m256i a_nz = _mm256_andnot_si256(_mm256_cmpeq_epi8(va, vzero), vff);
                    __m256i vb = _mm256_loadu_si256((const __m256i *)(b + c));
                    __m256i bz = _mm256_cmpeq_epi8(vb, vzero);
                    __m256i eq = _mm256_cmpeq_epi8(va, vb);
                    n = _mm256_sub_epi8(n, _mm256_andnot_si256(bz, a_nz));
                    h = _mm256_sub_epi8(h, _mm256_and_si256(a_nz, eq));
                }
                htot = _mm256_add_epi64(htot, _mm256_sad_epu8(h, vzero));
                ntot = _mm256_add_epi64(ntot, _mm256_sad_epu8(n, vzero));
            }
            hit = hsum_epi64_avx2(htot);
            bnz = hsum_epi64_avx2(ntot);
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

void trimal_accum_rows_f64_avx2(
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
        for (; k + 4 <= n_seqs; k += 4) {
            __m256d acc = _mm256_loadu_pd(acc_out + k);
            acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm_loadu_ps(p0 + k)));
            acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm_loadu_ps(p1 + k)));
            acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm_loadu_ps(p2 + k)));
            acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm_loadu_ps(p3 + k)));
            _mm256_storeu_pd(acc_out + k, acc);
        }
        for (; k < n_seqs; k++) {
            acc_out[k] += (double)p0[k] + (double)p1[k] + (double)p2[k] + (double)p3[k];
        }
    }
    for (; r < n_rows; r++) {
        const float *p0 = w_mat + (size_t)row_ids[r] * n_seqs;
        size_t k = 0;
        for (; k + 4 <= n_seqs; k += 4) {
            __m256d acc = _mm256_loadu_pd(acc_out + k);
            acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm_loadu_ps(p0 + k)));
            _mm256_storeu_pd(acc_out + k, acc);
        }
        for (; k < n_seqs; k++) {
            acc_out[k] += (double)p0[k];
        }
    }
}

void trimal_accum_rows_f32_avx2(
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
            for (; k + 8 <= col_len; k += 8) {
                __m256 a0 = _mm256_add_ps(_mm256_loadu_ps(p0 + k), _mm256_loadu_ps(p1 + k));
                __m256 a1 = _mm256_add_ps(_mm256_loadu_ps(p2 + k), _mm256_loadu_ps(p3 + k));
                __m256 a2 = _mm256_add_ps(_mm256_loadu_ps(p4 + k), _mm256_loadu_ps(p5 + k));
                __m256 a3 = _mm256_add_ps(_mm256_loadu_ps(p6 + k), _mm256_loadu_ps(p7 + k));
                __m256 s01 = _mm256_add_ps(a0, a1);
                __m256 s23 = _mm256_add_ps(a2, a3);
                _mm256_storeu_ps(acc_out + k, _mm256_add_ps(s01, s23));
            }
            for (; k < col_len; k++) {
                acc_out[k] = (p0[k] + p1[k]) + (p2[k] + p3[k]) + (p4[k] + p5[k]) + (p6[k] + p7[k]);
            }
            first = 0;
        } else {
            for (; k + 8 <= col_len; k += 8) {
                __m256 acc = _mm256_loadu_ps(acc_out + k);
                __m256 a0 = _mm256_add_ps(_mm256_loadu_ps(p0 + k), _mm256_loadu_ps(p1 + k));
                __m256 a1 = _mm256_add_ps(_mm256_loadu_ps(p2 + k), _mm256_loadu_ps(p3 + k));
                __m256 a2 = _mm256_add_ps(_mm256_loadu_ps(p4 + k), _mm256_loadu_ps(p5 + k));
                __m256 a3 = _mm256_add_ps(_mm256_loadu_ps(p6 + k), _mm256_loadu_ps(p7 + k));
                __m256 s01 = _mm256_add_ps(a0, a1);
                __m256 s23 = _mm256_add_ps(a2, a3);
                _mm256_storeu_ps(acc_out + k, _mm256_add_ps(acc, _mm256_add_ps(s01, s23)));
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
            for (; k + 8 <= col_len; k += 8) {
                __m256 a0 = _mm256_add_ps(_mm256_loadu_ps(p0 + k), _mm256_loadu_ps(p1 + k));
                __m256 a1 = _mm256_add_ps(_mm256_loadu_ps(p2 + k), _mm256_loadu_ps(p3 + k));
                _mm256_storeu_ps(acc_out + k, _mm256_add_ps(a0, a1));
            }
            for (; k < col_len; k++) {
                acc_out[k] = (p0[k] + p1[k]) + (p2[k] + p3[k]);
            }
            first = 0;
        } else {
            for (; k + 8 <= col_len; k += 8) {
                __m256 acc = _mm256_loadu_ps(acc_out + k);
                __m256 a0 = _mm256_add_ps(_mm256_loadu_ps(p0 + k), _mm256_loadu_ps(p1 + k));
                __m256 a1 = _mm256_add_ps(_mm256_loadu_ps(p2 + k), _mm256_loadu_ps(p3 + k));
                _mm256_storeu_ps(acc_out + k, _mm256_add_ps(acc, _mm256_add_ps(a0, a1)));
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
            for (; k + 8 <= col_len; k += 8) {
                _mm256_storeu_ps(acc_out + k, _mm256_loadu_ps(p0 + k));
            }
            for (; k < col_len; k++) {
                acc_out[k] = p0[k];
            }
            first = 0;
        } else {
            for (; k + 8 <= col_len; k += 8) {
                __m256 acc = _mm256_loadu_ps(acc_out + k);
                acc = _mm256_add_ps(acc, _mm256_loadu_ps(p0 + k));
                _mm256_storeu_ps(acc_out + k, acc);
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
