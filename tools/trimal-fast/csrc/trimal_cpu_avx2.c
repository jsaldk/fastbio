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

void trimal_identity_row_avx2(
    const uint8_t *enc,
    size_t n_seqs,
    size_t stride,
    size_t row_i,
    float *ident_out,
    float *weight_out)
{
    const uint8_t *a = enc + row_i * stride;
    const __m256i vzero = _mm256_setzero_si256();
    size_t j = row_i + 1;

    /* 4-way unroll across target sequences j..j+3 to reuse loads of row `a`. */
    for (; j + 4 <= n_seqs; j += 4) {
        const uint8_t *b0 = enc + (j + 0) * stride;
        const uint8_t *b1 = enc + (j + 1) * stride;
        const uint8_t *b2 = enc + (j + 2) * stride;
        const uint8_t *b3 = enc + (j + 3) * stride;

        __m256i htot0 = vzero, ztot0 = vzero;
        __m256i htot1 = vzero, ztot1 = vzero;
        __m256i htot2 = vzero, ztot2 = vzero;
        __m256i htot3 = vzero, ztot3 = vzero;

        size_t c = 0;
        while (c < stride) {
            /* Flush 8-bit lane counters every 255 chunks (8160 bytes) before overflow. */
            size_t chunk_end = c + 255 * 32;
            if (chunk_end > stride) chunk_end = stride;

            __m256i h0 = vzero, z0 = vzero;
            __m256i h1 = vzero, z1 = vzero;
            __m256i h2 = vzero, z2 = vzero;
            __m256i h3 = vzero, z3 = vzero;

            for (; c < chunk_end; c += 32) {
                __m256i va = _mm256_loadu_si256((const __m256i *)(a + c));

                __m256i vb0 = _mm256_loadu_si256((const __m256i *)(b0 + c));
                __m256i bz0 = _mm256_cmpeq_epi8(_mm256_or_si256(va, vb0), vzero);
                __m256i eq0 = _mm256_cmpeq_epi8(va, vb0);
                z0 = _mm256_sub_epi8(z0, bz0);
                h0 = _mm256_sub_epi8(h0, _mm256_andnot_si256(bz0, eq0));

                __m256i vb1 = _mm256_loadu_si256((const __m256i *)(b1 + c));
                __m256i bz1 = _mm256_cmpeq_epi8(_mm256_or_si256(va, vb1), vzero);
                __m256i eq1 = _mm256_cmpeq_epi8(va, vb1);
                z1 = _mm256_sub_epi8(z1, bz1);
                h1 = _mm256_sub_epi8(h1, _mm256_andnot_si256(bz1, eq1));

                __m256i vb2 = _mm256_loadu_si256((const __m256i *)(b2 + c));
                __m256i bz2 = _mm256_cmpeq_epi8(_mm256_or_si256(va, vb2), vzero);
                __m256i eq2 = _mm256_cmpeq_epi8(va, vb2);
                z2 = _mm256_sub_epi8(z2, bz2);
                h2 = _mm256_sub_epi8(h2, _mm256_andnot_si256(bz2, eq2));

                __m256i vb3 = _mm256_loadu_si256((const __m256i *)(b3 + c));
                __m256i bz3 = _mm256_cmpeq_epi8(_mm256_or_si256(va, vb3), vzero);
                __m256i eq3 = _mm256_cmpeq_epi8(va, vb3);
                z3 = _mm256_sub_epi8(z3, bz3);
                h3 = _mm256_sub_epi8(h3, _mm256_andnot_si256(bz3, eq3));
            }

            htot0 = _mm256_add_epi64(htot0, _mm256_sad_epu8(h0, vzero));
            ztot0 = _mm256_add_epi64(ztot0, _mm256_sad_epu8(z0, vzero));
            htot1 = _mm256_add_epi64(htot1, _mm256_sad_epu8(h1, vzero));
            ztot1 = _mm256_add_epi64(ztot1, _mm256_sad_epu8(z1, vzero));
            htot2 = _mm256_add_epi64(htot2, _mm256_sad_epu8(h2, vzero));
            ztot2 = _mm256_add_epi64(ztot2, _mm256_sad_epu8(z2, vzero));
            htot3 = _mm256_add_epi64(htot3, _mm256_sad_epu8(h3, vzero));
            ztot3 = _mm256_add_epi64(ztot3, _mm256_sad_epu8(z3, vzero));
        }

        uint64_t hits[4] = {
            hsum_epi64_avx2(htot0), hsum_epi64_avx2(htot1),
            hsum_epi64_avx2(htot2), hsum_epi64_avx2(htot3)
        };
        uint64_t zeros[4] = {
            hsum_epi64_avx2(ztot0), hsum_epi64_avx2(ztot1),
            hsum_epi64_avx2(ztot2), hsum_epi64_avx2(ztot3)
        };
        for (size_t u = 0; u < 4; u++) {
            uint64_t dst = (uint64_t)stride - zeros[u];
            float id = (float)hits[u] / (float)dst;
            if (ident_out != NULL) ident_out[j + u] = id;
            weight_out[j + u] = 100.0f - id * 100.0f;
        }
    }

    for (; j < n_seqs; j++) {
        const uint8_t *b = enc + j * stride;
        __m256i htot = vzero, ztot = vzero;
        size_t c = 0;
        while (c < stride) {
            size_t chunk_end = c + 255 * 32;
            if (chunk_end > stride) chunk_end = stride;
            __m256i h = vzero, z = vzero;
            for (; c < chunk_end; c += 32) {
                __m256i va = _mm256_loadu_si256((const __m256i *)(a + c));
                __m256i vb = _mm256_loadu_si256((const __m256i *)(b + c));
                __m256i bz = _mm256_cmpeq_epi8(_mm256_or_si256(va, vb), vzero);
                __m256i eq = _mm256_cmpeq_epi8(va, vb);
                z = _mm256_sub_epi8(z, bz);
                h = _mm256_sub_epi8(h, _mm256_andnot_si256(bz, eq));
            }
            htot = _mm256_add_epi64(htot, _mm256_sad_epu8(h, vzero));
            ztot = _mm256_add_epi64(ztot, _mm256_sad_epu8(z, vzero));
        }
        uint64_t hit = hsum_epi64_avx2(htot);
        uint64_t dst = (uint64_t)stride - hsum_epi64_avx2(ztot);
        float id = (float)hit / (float)dst;
        if (ident_out != NULL) ident_out[j] = id;
        weight_out[j] = 100.0f - id * 100.0f;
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
