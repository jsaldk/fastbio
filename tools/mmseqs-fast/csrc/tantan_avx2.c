/* Exact AVX2+FMA tantan repeat probabilities (Frith 2010 / MMseqs2 18-8cc5c).
 * Reproduces the 4-lane partial-sum reduction (s0+s2)+(s1+s3) and FMA transitions bit-for-bit. */
#include <immintrin.h>
#include <stdint.h>

#define ALPH 21
#define MAX_OFFSET 50
#define SCALE_STEP 16

void mmsf_tantan_probs_avx2(
    const uint8_t *seq,
    int32_t n,
    const double *lr,      /* [ALPH][ALPH] */
    const double *b2f,     /* [MAX_OFFSET] */
    double b2b,
    double f2b,
    double f2f0,
    double *scale,         /* len >= n / SCALE_STEP + 1 */
    float *out             /* len >= n */
) {
    double fp[52] __attribute__((aligned(32)));
    for (int i = 0; i < 52; i++) fp[i] = 0.0;

    const __m256d vF2f0 = _mm256_set1_pd(f2f0);
    double bg = 1.0;

    for (int32_t pos = 0; pos < n; pos++) {
        const double *row = lr + (size_t)seq[pos] * ALPH;
        const int max_off = pos < MAX_OFFSET ? pos : MAX_OFFSET;
        __m256d vS = _mm256_setzero_pd();
        const __m256d vBg = _mm256_set1_pd(bg);
        int i = 0;
        for (; i + 4 <= max_off; i += 4) {
            __m256d vF = _mm256_load_pd(fp + i);
            __m256d vB2f = _mm256_loadu_pd(b2f + i);
            vS = _mm256_add_pd(vS, vF);
            __m256d vR = _mm256_set_pd(
                row[seq[pos - i - 4]],
                row[seq[pos - i - 3]],
                row[seq[pos - i - 2]],
                row[seq[pos - i - 1]]
            );
            __m256d vNext = _mm256_mul_pd(_mm256_fmadd_pd(vBg, vB2f, _mm256_mul_pd(vF, vF2f0)), vR);
            _mm256_store_pd(fp + i, vNext);
        }
        /* Exact (s0 + s2) + (s1 + s3) reduction matching upstream AVX2 */
        __m128d lo = _mm256_castpd256_pd128(vS);
        __m128d hi = _mm256_extractf128_pd(vS, 1);
        __m128d sum2 = _mm_add_pd(lo, hi); /* [s0+s2, s1+s3] */
        double from_fg = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));
        for (; i < max_off; i++) {
            double f = fp[i];
            from_fg += f;
            fp[i] = __builtin_fma(bg, b2f[i], f * f2f0) * row[seq[pos - i - 1]];
        }
        bg = __builtin_fma(bg, b2b, from_fg * f2b);
        if ((pos & (SCALE_STEP - 1)) == (SCALE_STEP - 1)) {
            double sc = 1.0 / bg;
            scale[pos >> 4] = sc;
            bg *= sc;
            __m256d vSc = _mm256_set1_pd(sc);
            for (int k = 0; k < 48; k += 4) {
                _mm256_store_pd(fp + k, _mm256_mul_pd(_mm256_load_pd(fp + k), vSc));
            }
            fp[48] *= sc;
            fp[49] *= sc;
        }
        out[pos] = (float)bg;
    }

    double ff = 0.0;
    for (int i = 0; i < MAX_OFFSET; i++) ff += fp[i];
    double z = __builtin_fma(ff, f2b, bg * b2b);

    bg = b2b;
    for (int i = 0; i < MAX_OFFSET; i++) fp[i] = f2b;

    for (int32_t pos = n - 1; pos >= 0; pos--) {
        double non_repeat = ((double)out[pos] * bg) / z;
        out[pos] = 1.0f - (float)non_repeat;
        if ((pos & (SCALE_STEP - 1)) == (SCALE_STEP - 1)) {
            double sc = scale[pos >> 4];
            bg *= sc;
            __m256d vSc = _mm256_set1_pd(sc);
            for (int k = 0; k < 48; k += 4) {
                _mm256_store_pd(fp + k, _mm256_mul_pd(_mm256_load_pd(fp + k), vSc));
            }
            fp[48] *= sc;
            fp[49] *= sc;
        }
        const double *row = lr + (size_t)seq[pos] * ALPH;
        const double to_bg = f2b * bg;
        const int max_off = pos < MAX_OFFSET ? pos : MAX_OFFSET;
        __m256d vS = _mm256_setzero_pd();
        const __m256d vToBg = _mm256_set1_pd(to_bg);
        int i = 0;
        for (; i + 4 <= max_off; i += 4) {
            __m256d vF = _mm256_load_pd(fp + i);
            __m256d vB2f = _mm256_loadu_pd(b2f + i);
            __m256d vR = _mm256_set_pd(
                row[seq[pos - i - 4]],
                row[seq[pos - i - 3]],
                row[seq[pos - i - 2]],
                row[seq[pos - i - 1]]
            );
            __m256d vRF = _mm256_mul_pd(vR, vF);
            vS = _mm256_fmadd_pd(vRF, vB2f, vS);
            _mm256_store_pd(fp + i, _mm256_fmadd_pd(vRF, vF2f0, vToBg));
        }
        __m128d lo = _mm256_castpd256_pd128(vS);
        __m128d hi = _mm256_extractf128_pd(vS, 1);
        __m128d sum2 = _mm_add_pd(lo, hi);
        double to_fg = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));
        for (; i < max_off; i++) {
            double f = row[seq[pos - i - 1]] * fp[i];
            to_fg = __builtin_fma(f, b2f[i], to_fg);
            fp[i] = __builtin_fma(f, f2f0, to_bg);
        }
        bg = __builtin_fma(bg, b2b, to_fg);
    }
}
