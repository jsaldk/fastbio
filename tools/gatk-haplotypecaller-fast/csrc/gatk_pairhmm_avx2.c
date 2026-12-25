#include "gatk_pairhmm_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

static void avx2_group8(
    const gatk_phmm_read_t *read,
    const uint8_t *const *haps,
    const size_t *hap_lens,
    float *out_raw,
    uint8_t *out_fallback,
    float *scratch_f32,
    uint8_t *scratch_hap
) {
    size_t max_hlen = 0;
    for (size_t lane = 0; lane < 8; ++lane) {
        if (hap_lens[lane] == 0) {
            gatk_phmm_scalar_batch(read, haps, hap_lens, 8, out_raw, out_fallback);
            return;
        }
        if (hap_lens[lane] > max_hlen) {
            max_hlen = hap_lens[lane];
        }
    }
    if (read->len == 0 || max_hlen == 0) {
        for (size_t lane = 0; lane < 8; ++lane) {
            out_raw[lane] = 0.0f;
            out_fallback[lane] = 1;
        }
        return;
    }

    size_t cols = max_hlen + 1;
    float *pm = scratch_f32;
    float *pi = pm + cols * 8;
    float *pd = pi + cols * 8;

    float init_d_arr[8];
    for (size_t lane = 0; lane < 8; ++lane) {
        init_d_arr[lane] = GATK_PHMM_INITIAL_CONSTANT_F32 / (float)hap_lens[lane];
    }
    __m256 v_zero = _mm256_setzero_ps();
    __m256 v_init_d = _mm256_loadu_ps(init_d_arr);
    __m256 v_one = _mm256_set1_ps(1.0f);
    __m256i v_n = _mm256_set1_epi32((int)'N');

    for (size_t j = 0; j < cols; ++j) {
        _mm256_storeu_ps(pm + j * 8, v_zero);
        _mm256_storeu_ps(pi + j * 8, v_zero);
        _mm256_storeu_ps(pd + j * 8, v_init_d);
    }

    /* Transpose 8 haplotypes into SoA uint8_t[max_hlen * 8] */
    for (size_t h = 0; h < max_hlen; ++h) {
        uint8_t *dst = scratch_hap + h * 8;
        for (size_t lane = 0; lane < 8; ++lane) {
            dst[lane] = (h < hap_lens[lane]) ? haps[lane][h] : (uint8_t)'A';
        }
    }

    size_t rlen = read->len;
    for (size_t r = 0; r < rlen; ++r) {
        uint8_t rb = read->bases[r];
        int r_is_n = (rb == 'N');
        __m256i v_rb = _mm256_set1_epi32((int)rb);
        __m256 v_me = _mm256_set1_ps(read->match_emit[r]);
        __m256 v_mm = _mm256_set1_ps(read->mismatch_emit[r]);
        __m256 v_m2m = _mm256_set1_ps(read->m2m[r]);
        __m256 v_m2i = _mm256_set1_ps(read->m2i[r]);
        __m256 v_m2d = _mm256_set1_ps(read->m2d[r]);
        __m256 v_i2m = _mm256_set1_ps(read->i2m[r]);
        __m256 v_i2i = _mm256_set1_ps(read->i2i[r]);
        __m256 v_d2m = _mm256_set1_ps(read->d2m[r]);
        __m256 v_d2d = _mm256_set1_ps(read->d2d[r]);

        __m256 diag_m = _mm256_loadu_ps(pm);
        __m256 diag_i = _mm256_loadu_ps(pi);
        __m256 diag_d = _mm256_loadu_ps(pd);
        _mm256_storeu_ps(pm, v_zero);
        _mm256_storeu_ps(pi, v_zero);
        _mm256_storeu_ps(pd, v_zero);

        __m256 left_m = v_zero;
        __m256 left_d = v_zero;

        for (size_t j = 1; j <= max_hlen; ++j) {
            __m256 v_prior;
            if (r_is_n) {
                v_prior = v_one;
            } else {
                const uint8_t *hp = scratch_hap + (j - 1) * 8;
                __m128i hb8 = _mm_loadl_epi64((const __m128i *)hp);
                __m256i v_hb = _mm256_cvtepu8_epi32(hb8);
                __m256i eq_m = _mm256_cmpeq_epi32(v_hb, v_rb);
                __m256i is_n = _mm256_cmpeq_epi32(v_hb, v_n);
                v_prior = _mm256_blendv_ps(v_mm, v_me, _mm256_castsi256_ps(eq_m));
                v_prior = _mm256_blendv_ps(v_prior, v_one, _mm256_castsi256_ps(is_n));
            }

            size_t off = j * 8;
            __m256 up_m = _mm256_loadu_ps(pm + off);
            __m256 up_i = _mm256_loadu_ps(pi + off);
            __m256 up_d = _mm256_loadu_ps(pd + off);

            __m256 sum_m = _mm256_mul_ps(diag_m, v_m2m);
            sum_m = _mm256_fmadd_ps(diag_i, v_i2m, sum_m);
            sum_m = _mm256_fmadd_ps(diag_d, v_d2m, sum_m);
            __m256 cm = _mm256_mul_ps(v_prior, sum_m);

            __m256 ci = _mm256_fmadd_ps(up_i, v_i2i, _mm256_mul_ps(up_m, v_m2i));
            __m256 cd = _mm256_fmadd_ps(left_d, v_d2d, _mm256_mul_ps(left_m, v_m2d));

            diag_m = up_m;
            diag_i = up_i;
            diag_d = up_d;

            _mm256_storeu_ps(pm + off, cm);
            _mm256_storeu_ps(pi + off, ci);
            _mm256_storeu_ps(pd + off, cd);

            left_m = cm;
            left_d = cd;
        }
    }

    int all_same = 1;
    for (size_t lane = 1; lane < 8; ++lane) {
        if (hap_lens[lane] != max_hlen) {
            all_same = 0;
            break;
        }
    }

    float acc_arr[8];
    if (all_same) {
        __m256 v_acc = v_zero;
        for (size_t j = 1; j <= max_hlen; ++j) {
            size_t off = j * 8;
            v_acc = _mm256_add_ps(v_acc, _mm256_loadu_ps(pm + off));
            v_acc = _mm256_add_ps(v_acc, _mm256_loadu_ps(pi + off));
        }
        _mm256_storeu_ps(acc_arr, v_acc);
    } else {
        for (size_t lane = 0; lane < 8; ++lane) {
            float s = 0.0f;
            size_t hlen = hap_lens[lane];
            for (size_t j = 1; j <= hlen; ++j) {
                size_t off = j * 8 + lane;
                s += pm[off] + pi[off];
            }
            acc_arr[lane] = s;
        }
    }

    for (size_t lane = 0; lane < 8; ++lane) {
        float acc = acc_arr[lane];
        if (acc >= GATK_PHMM_MIN_ACCEPTED_F32 && acc <= GATK_PHMM_MAX_ACCEPTED_F32) {
            out_raw[lane] = acc;
            out_fallback[lane] = 0;
        } else {
            out_raw[lane] = 0.0f;
            out_fallback[lane] = 1;
        }
    }
}

void gatk_phmm_avx2_batch(
    const gatk_phmm_read_t *read,
    const uint8_t *const *haps,
    const size_t *hap_lens,
    size_t num_haps,
    float *out_raw,
    uint8_t *out_fallback,
    float *scratch_f32,
    uint8_t *scratch_hap
) {
    size_t i = 0;
    for (; i + 8 <= num_haps; i += 8) {
        avx2_group8(
            read, haps + i, hap_lens + i, out_raw + i, out_fallback + i, scratch_f32, scratch_hap
        );
    }
    if (i < num_haps) {
        gatk_phmm_scalar_batch(
            read, haps + i, hap_lens + i, num_haps - i, out_raw + i, out_fallback + i
        );
    }
}

#else
void gatk_phmm_avx2_batch(
    const gatk_phmm_read_t *read,
    const uint8_t *const *haps,
    const size_t *hap_lens,
    size_t num_haps,
    float *out_raw,
    uint8_t *out_fallback,
    float *scratch_f32,
    uint8_t *scratch_hap
) {
    (void)scratch_f32;
    (void)scratch_hap;
    gatk_phmm_scalar_batch(read, haps, hap_lens, num_haps, out_raw, out_fallback);
}
#endif
