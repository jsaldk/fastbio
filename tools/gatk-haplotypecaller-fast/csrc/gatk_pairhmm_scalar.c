#include "gatk_pairhmm_simd.h"
#include <stdlib.h>

static void scalar_one_pair(
    const gatk_phmm_read_t *read,
    const uint8_t *hap,
    size_t hap_len,
    float *out_raw,
    uint8_t *out_fallback
) {
    if (read->len == 0 || hap_len == 0) {
        *out_raw = 0.0f;
        *out_fallback = 1;
        return;
    }

    size_t cols = hap_len + 1;
    float stack_buf[3 * 513];
    float *buf = (cols <= 513) ? stack_buf : (float *)malloc(3 * cols * sizeof(float));
    if (!buf) {
        *out_raw = 0.0f;
        *out_fallback = 1;
        return;
    }

    float *pm = buf;
    float *pi = buf + cols;
    float *pd = buf + 2 * cols;

    float init_d = GATK_PHMM_INITIAL_CONSTANT_F32 / (float)hap_len;
    for (size_t j = 0; j < cols; ++j) {
        pm[j] = 0.0f;
        pi[j] = 0.0f;
        pd[j] = init_d;
    }

    size_t rlen = read->len;
    for (size_t r = 0; r < rlen; ++r) {
        uint8_t rb = read->bases[r];
        int r_is_n = (rb == 'N');
        float me = read->match_emit[r];
        float mm = read->mismatch_emit[r];
        float m2m = read->m2m[r];
        float m2i = read->m2i[r];
        float m2d = read->m2d[r];
        float i2m = read->i2m[r];
        float i2i = read->i2i[r];
        float d2m = read->d2m[r];
        float d2d = read->d2d[r];

        float diag_m = pm[0];
        float diag_i = pi[0];
        float diag_d = pd[0];
        pm[0] = 0.0f;
        pi[0] = 0.0f;
        pd[0] = 0.0f;

        float left_m = 0.0f;
        float left_d = 0.0f;

        for (size_t j = 1; j <= hap_len; ++j) {
            uint8_t hb = hap[j - 1];
            float prior;
            if (r_is_n || hb == 'N') {
                prior = 1.0f;
            } else if (rb == hb) {
                prior = me;
            } else {
                prior = mm;
            }

            float up_m = pm[j];
            float up_i = pi[j];
            float up_d = pd[j];

            float cm = prior * (diag_m * m2m + diag_i * i2m + diag_d * d2m);
            float ci = up_m * m2i + up_i * i2i;
            float cd = left_m * m2d + left_d * d2d;

            diag_m = up_m;
            diag_i = up_i;
            diag_d = up_d;

            pm[j] = cm;
            pi[j] = ci;
            pd[j] = cd;

            left_m = cm;
            left_d = cd;
        }
    }

    float acc = 0.0f;
    for (size_t j = 1; j <= hap_len; ++j) {
        acc += pm[j] + pi[j];
    }

    if (buf != stack_buf) {
        free(buf);
    }

    if (acc >= GATK_PHMM_MIN_ACCEPTED_F32 && acc <= GATK_PHMM_MAX_ACCEPTED_F32) {
        *out_raw = acc;
        *out_fallback = 0;
    } else {
        *out_raw = 0.0f;
        *out_fallback = 1;
    }
}

void gatk_phmm_scalar_batch(
    const gatk_phmm_read_t *read,
    const uint8_t *const *haps,
    const size_t *hap_lens,
    size_t num_haps,
    float *out_raw,
    uint8_t *out_fallback
) {
    for (size_t k = 0; k < num_haps; ++k) {
        scalar_one_pair(read, haps[k], hap_lens[k], &out_raw[k], &out_fallback[k]);
    }
}
