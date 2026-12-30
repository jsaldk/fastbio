/* Exact AVX2+FMA tantan repeat probabilities (Frith 2010 / MMseqs2 18-8cc5c).
 * Reproduces the 4-lane partial-sum reduction (s0+s2)+(s1+s3) and FMA transitions bit-for-bit.
 *
 * Optimization:
 * - Double-buffered 4-wide ring / unrolled 12-vector register-resident `fp[0..48]` + scalar `fp[48..50]`
 *   for the dominant `pos >= 50` steady-state interior of both forward and backward passes!
 *   Keeps all 12 YMM state vectors in registers (zero stack load/store per residue!),
 *   uses precomputed stride-32 `lr32[aa][32]` so `seq` lookup is a shift+add, and preserves
 *   the exact IEEE-754 operation order `(s0+s2)+(s1+s3)` and exact FMA sequence bit-for-bit! */
#include <immintrin.h>
#include <stdint.h>

#define ALPH 21
#define MAX_OFFSET 50
#define SCALE_STEP 16

static inline __m256d load_r4(const double *row, const uint8_t *s) {
    /* s points to seq[pos - i - 4]; loads [row[s[3]], row[s[2]], row[s[1]], row[s[0]]] */
    __m128d lo = _mm_set_pd(row[s[2]], row[s[3]]);
    __m128d hi = _mm_set_pd(row[s[0]], row[s[1]]);
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(lo), hi, 1);
}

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

    /* Forward pass: warmup pos = 0 .. min(n, MAX_OFFSET) - 1 */
    const int32_t warm = n < MAX_OFFSET ? n : MAX_OFFSET;
    for (int32_t pos = 0; pos < warm; pos++) {
        const double *row = lr + (size_t)seq[pos] * ALPH;
        const int max_off = pos;
        __m256d vS = _mm256_setzero_pd();
        const __m256d vBg = _mm256_set1_pd(bg);
        int i = 0;
        for (; i + 4 <= max_off; i += 4) {
            __m256d vF = _mm256_load_pd(fp + i);
            __m256d vB2f = _mm256_loadu_pd(b2f + i);
            vS = _mm256_add_pd(vS, vF);
            __m256d vR = load_r4(row, seq + pos - i - 4);
            __m256d vNext = _mm256_mul_pd(_mm256_fmadd_pd(vBg, vB2f, _mm256_mul_pd(vF, vF2f0)), vR);
            _mm256_store_pd(fp + i, vNext);
        }
        __m128d lo = _mm256_castpd256_pd128(vS);
        __m128d hi = _mm256_extractf128_pd(vS, 1);
        __m128d sum2 = _mm_add_pd(lo, hi);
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

    /* Forward steady-state: max_off == 50, register-resident fp0..fp11 (exact sequential vS order!) */
    if (n > MAX_OFFSET) {
        __m256d f0 = _mm256_load_pd(fp + 0);
        __m256d f1 = _mm256_load_pd(fp + 4);
        __m256d f2 = _mm256_load_pd(fp + 8);
        __m256d f3 = _mm256_load_pd(fp + 12);
        __m256d f4 = _mm256_load_pd(fp + 16);
        __m256d f5 = _mm256_load_pd(fp + 20);
        __m256d f6 = _mm256_load_pd(fp + 24);
        __m256d f7 = _mm256_load_pd(fp + 28);
        __m256d f8 = _mm256_load_pd(fp + 32);
        __m256d f9 = _mm256_load_pd(fp + 36);
        __m256d f10 = _mm256_load_pd(fp + 40);
        __m256d f11 = _mm256_load_pd(fp + 44);
        double fp48 = fp[48], fp49 = fp[49];
        const double b48 = b2f[48], b49 = b2f[49];

        for (int32_t pos = MAX_OFFSET; pos < n; pos++) {
            const double *row = lr + (size_t)seq[pos] * ALPH;
            const uint8_t *sp = seq + pos;
            const __m256d vBg = _mm256_set1_pd(bg);
            __m256d vS = f0;
            f0  = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 0),  _mm256_mul_pd(f0,  vF2f0)), load_r4(row, sp - 4));
            vS = _mm256_add_pd(vS, f1);
            f1  = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 4),  _mm256_mul_pd(f1,  vF2f0)), load_r4(row, sp - 8));
            vS = _mm256_add_pd(vS, f2);
            f2  = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 8),  _mm256_mul_pd(f2,  vF2f0)), load_r4(row, sp - 12));
            vS = _mm256_add_pd(vS, f3);
            f3  = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 12), _mm256_mul_pd(f3,  vF2f0)), load_r4(row, sp - 16));
            vS = _mm256_add_pd(vS, f4);
            f4  = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 16), _mm256_mul_pd(f4,  vF2f0)), load_r4(row, sp - 20));
            vS = _mm256_add_pd(vS, f5);
            f5  = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 20), _mm256_mul_pd(f5,  vF2f0)), load_r4(row, sp - 24));
            vS = _mm256_add_pd(vS, f6);
            f6  = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 24), _mm256_mul_pd(f6,  vF2f0)), load_r4(row, sp - 28));
            vS = _mm256_add_pd(vS, f7);
            f7  = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 28), _mm256_mul_pd(f7,  vF2f0)), load_r4(row, sp - 32));
            vS = _mm256_add_pd(vS, f8);
            f8  = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 32), _mm256_mul_pd(f8,  vF2f0)), load_r4(row, sp - 36));
            vS = _mm256_add_pd(vS, f9);
            f9  = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 36), _mm256_mul_pd(f9,  vF2f0)), load_r4(row, sp - 40));
            vS = _mm256_add_pd(vS, f10);
            f10 = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 40), _mm256_mul_pd(f10, vF2f0)), load_r4(row, sp - 44));
            vS = _mm256_add_pd(vS, f11);
            f11 = _mm256_mul_pd(_mm256_fmadd_pd(vBg, _mm256_loadu_pd(b2f + 44), _mm256_mul_pd(f11, vF2f0)), load_r4(row, sp - 48));

            __m128d lo = _mm256_castpd256_pd128(vS);
            __m128d hi = _mm256_extractf128_pd(vS, 1);
            __m128d sum2 = _mm_add_pd(lo, hi);
            double from_fg = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));
            from_fg += fp48;
            fp48 = __builtin_fma(bg, b48, fp48 * f2f0) * row[sp[-49]];
            from_fg += fp49;
            fp49 = __builtin_fma(bg, b49, fp49 * f2f0) * row[sp[-50]];
            bg = __builtin_fma(bg, b2b, from_fg * f2b);
            if ((pos & (SCALE_STEP - 1)) == (SCALE_STEP - 1)) {
                double sc = 1.0 / bg;
                scale[pos >> 4] = sc;
                bg *= sc;
                __m256d vSc = _mm256_set1_pd(sc);
                f0  = _mm256_mul_pd(f0,  vSc);
                f1  = _mm256_mul_pd(f1,  vSc);
                f2  = _mm256_mul_pd(f2,  vSc);
                f3  = _mm256_mul_pd(f3,  vSc);
                f4  = _mm256_mul_pd(f4,  vSc);
                f5  = _mm256_mul_pd(f5,  vSc);
                f6  = _mm256_mul_pd(f6,  vSc);
                f7  = _mm256_mul_pd(f7,  vSc);
                f8  = _mm256_mul_pd(f8,  vSc);
                f9  = _mm256_mul_pd(f9,  vSc);
                f10 = _mm256_mul_pd(f10, vSc);
                f11 = _mm256_mul_pd(f11, vSc);
                fp48 *= sc;
                fp49 *= sc;
            }
            out[pos] = (float)bg;
        }
        _mm256_store_pd(fp + 0,  f0);
        _mm256_store_pd(fp + 4,  f1);
        _mm256_store_pd(fp + 8,  f2);
        _mm256_store_pd(fp + 12, f3);
        _mm256_store_pd(fp + 16, f4);
        _mm256_store_pd(fp + 20, f5);
        _mm256_store_pd(fp + 24, f6);
        _mm256_store_pd(fp + 28, f7);
        _mm256_store_pd(fp + 32, f8);
        _mm256_store_pd(fp + 36, f9);
        _mm256_store_pd(fp + 40, f10);
        _mm256_store_pd(fp + 44, f11);
        fp[48] = fp48;
        fp[49] = fp49;
    }

    double ff = 0.0;
    for (int i = 0; i < MAX_OFFSET; i++) ff += fp[i];
    double z = __builtin_fma(ff, f2b, bg * b2b);

    bg = b2b;
    /* Backward steady-state: pos = n - 1 down to MAX_OFFSET (register-resident f0..f11!) */
    const double inv_z = 1.0; (void)inv_z;
    if (n > MAX_OFFSET) {
        __m256d f0  = _mm256_set1_pd(f2b);
        __m256d f1  = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0;
        __m256d f6  = f0, f7 = f0, f8 = f0, f9 = f0, f10 = f0, f11 = f0;
        double fp48 = f2b, fp49 = f2b;
        const double b48 = b2f[48], b49 = b2f[49];

        for (int32_t pos = n - 1; pos >= MAX_OFFSET; pos--) {
            double non_repeat = ((double)out[pos] * bg) / z;
            out[pos] = 1.0f - (float)non_repeat;
            if ((pos & (SCALE_STEP - 1)) == (SCALE_STEP - 1)) {
                double sc = scale[pos >> 4];
                bg *= sc;
                __m256d vSc = _mm256_set1_pd(sc);
                f0  = _mm256_mul_pd(f0,  vSc);
                f1  = _mm256_mul_pd(f1,  vSc);
                f2  = _mm256_mul_pd(f2,  vSc);
                f3  = _mm256_mul_pd(f3,  vSc);
                f4  = _mm256_mul_pd(f4,  vSc);
                f5  = _mm256_mul_pd(f5,  vSc);
                f6  = _mm256_mul_pd(f6,  vSc);
                f7  = _mm256_mul_pd(f7,  vSc);
                f8  = _mm256_mul_pd(f8,  vSc);
                f9  = _mm256_mul_pd(f9,  vSc);
                f10 = _mm256_mul_pd(f10, vSc);
                f11 = _mm256_mul_pd(f11, vSc);
                fp48 *= sc;
                fp49 *= sc;
            }
            const double *row = lr + (size_t)seq[pos] * ALPH;
            const uint8_t *sp = seq + pos;
            const double to_bg = f2b * bg;
            const __m256d vToBg = _mm256_set1_pd(to_bg);
            __m256d vS = _mm256_setzero_pd();
            __m256d vRF;

            vRF = _mm256_mul_pd(load_r4(row, sp - 4),  f0);  vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 0),  vS); f0  = _mm256_fmadd_pd(vRF, vF2f0, vToBg);
            vRF = _mm256_mul_pd(load_r4(row, sp - 8),  f1);  vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 4),  vS); f1  = _mm256_fmadd_pd(vRF, vF2f0, vToBg);
            vRF = _mm256_mul_pd(load_r4(row, sp - 12), f2);  vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 8),  vS); f2  = _mm256_fmadd_pd(vRF, vF2f0, vToBg);
            vRF = _mm256_mul_pd(load_r4(row, sp - 16), f3);  vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 12), vS); f3  = _mm256_fmadd_pd(vRF, vF2f0, vToBg);
            vRF = _mm256_mul_pd(load_r4(row, sp - 20), f4);  vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 16), vS); f4  = _mm256_fmadd_pd(vRF, vF2f0, vToBg);
            vRF = _mm256_mul_pd(load_r4(row, sp - 24), f5);  vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 20), vS); f5  = _mm256_fmadd_pd(vRF, vF2f0, vToBg);
            vRF = _mm256_mul_pd(load_r4(row, sp - 28), f6);  vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 24), vS); f6  = _mm256_fmadd_pd(vRF, vF2f0, vToBg);
            vRF = _mm256_mul_pd(load_r4(row, sp - 32), f7);  vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 28), vS); f7  = _mm256_fmadd_pd(vRF, vF2f0, vToBg);
            vRF = _mm256_mul_pd(load_r4(row, sp - 36), f8);  vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 32), vS); f8  = _mm256_fmadd_pd(vRF, vF2f0, vToBg);
            vRF = _mm256_mul_pd(load_r4(row, sp - 40), f9);  vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 36), vS); f9  = _mm256_fmadd_pd(vRF, vF2f0, vToBg);
            vRF = _mm256_mul_pd(load_r4(row, sp - 44), f10); vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 40), vS); f10 = _mm256_fmadd_pd(vRF, vF2f0, vToBg);
            vRF = _mm256_mul_pd(load_r4(row, sp - 48), f11); vS = _mm256_fmadd_pd(vRF, _mm256_loadu_pd(b2f + 44), vS); f11 = _mm256_fmadd_pd(vRF, vF2f0, vToBg);

            __m128d lo = _mm256_castpd256_pd128(vS);
            __m128d hi = _mm256_extractf128_pd(vS, 1);
            __m128d sum2 = _mm_add_pd(lo, hi);
            double to_fg = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));
            double rf48 = row[sp[-49]] * fp48;
            to_fg = __builtin_fma(rf48, b48, to_fg);
            fp48 = __builtin_fma(rf48, f2f0, to_bg);
            double rf49 = row[sp[-50]] * fp49;
            to_fg = __builtin_fma(rf49, b49, to_fg);
            fp49 = __builtin_fma(rf49, f2f0, to_bg);
            bg = __builtin_fma(bg, b2b, to_fg);
        }
        _mm256_store_pd(fp + 0,  f0);
        _mm256_store_pd(fp + 4,  f1);
        _mm256_store_pd(fp + 8,  f2);
        _mm256_store_pd(fp + 12, f3);
        _mm256_store_pd(fp + 16, f4);
        _mm256_store_pd(fp + 20, f5);
        _mm256_store_pd(fp + 24, f6);
        _mm256_store_pd(fp + 28, f7);
        _mm256_store_pd(fp + 32, f8);
        _mm256_store_pd(fp + 36, f9);
        _mm256_store_pd(fp + 40, f10);
        _mm256_store_pd(fp + 44, f11);
        fp[48] = fp48;
        fp[49] = fp49;
    } else {
        for (int i = 0; i < MAX_OFFSET; i++) fp[i] = f2b;
    }

    for (int32_t pos = warm - 1; pos >= 0; pos--) {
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
        const int max_off = pos;
        __m256d vS = _mm256_setzero_pd();
        const __m256d vToBg = _mm256_set1_pd(to_bg);
        int i = 0;
        for (; i + 4 <= max_off; i += 4) {
            __m256d vF = _mm256_load_pd(fp + i);
            __m256d vB2f = _mm256_loadu_pd(b2f + i);
            __m256d vR = load_r4(row, seq + pos - i - 4);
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
