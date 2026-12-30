/* AVX-512F non-FMA exact IEEE-754 f64 TM-score evaluation kernels.
 * Compiled with -mavx512f -mavx512vl -mavx2 -mno-fma -ffp-contract=off -fno-fast-math
 * so every operation and sequential lane sum is 0-ULP identical to scalar Rust f64. */
#include <immintrin.h>
#include <stdint.h>

double fs_tm_score_sub_avx512(
    int32_t n,
    const double *px,
    const double *py,
    const double *pz,
    const double *qx,
    const double *qy,
    const double *qz,
    const double *rot,
    const double *trans,
    double inv_d02,
    double cut2,
    int32_t need_ss,
    double *out_ss,
    double *sub_px,
    double *sub_py,
    double *sub_pz,
    double *sub_qx,
    double *sub_qy,
    double *sub_qz,
    int32_t *out_sub_n
) {
    const double r00 = rot[0], r01 = rot[1], r02 = rot[2];
    const double r10 = rot[3], r11 = rot[4], r12 = rot[5];
    const double r20 = rot[6], r21 = rot[7], r22 = rot[8];
    const double t0 = trans[0], t1 = trans[1], t2 = trans[2];

    const __m512d vr00 = _mm512_set1_pd(r00), vr01 = _mm512_set1_pd(r01), vr02 = _mm512_set1_pd(r02);
    const __m512d vr10 = _mm512_set1_pd(r10), vr11 = _mm512_set1_pd(r11), vr12 = _mm512_set1_pd(r12);
    const __m512d vr20 = _mm512_set1_pd(r20), vr21 = _mm512_set1_pd(r21), vr22 = _mm512_set1_pd(r22);
    const __m512d vt0 = _mm512_set1_pd(t0), vt1 = _mm512_set1_pd(t1), vt2 = _mm512_set1_pd(t2);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vinv = _mm512_set1_pd(inv_d02);
    const __m512d vcut2 = _mm512_set1_pd(cut2);

    double tm_sum = 0.0;
    double ss = 0.0;
    int32_t sub_n = 0;
    int32_t i = 0;

    for (; i + 8 <= n; i += 8) {
        __m512d vpx = _mm512_loadu_pd(px + i);
        __m512d vpy = _mm512_loadu_pd(py + i);
        __m512d vpz = _mm512_loadu_pd(pz + i);
        __m512d vqx = _mm512_loadu_pd(qx + i);
        __m512d vqy = _mm512_loadu_pd(qy + i);
        __m512d vqz = _mm512_loadu_pd(qz + i);

        __m512d ax = _mm512_add_pd(
            _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr00, vpx), _mm512_mul_pd(vr01, vpy)), _mm512_mul_pd(vr02, vpz)),
            vt0);
        __m512d ay = _mm512_add_pd(
            _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr10, vpx), _mm512_mul_pd(vr11, vpy)), _mm512_mul_pd(vr12, vpz)),
            vt1);
        __m512d az = _mm512_add_pd(
            _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr20, vpx), _mm512_mul_pd(vr21, vpy)), _mm512_mul_pd(vr22, vpz)),
            vt2);

        __m512d dx = _mm512_sub_pd(ax, vqx);
        __m512d dy = _mm512_sub_pd(ay, vqy);
        __m512d dz = _mm512_sub_pd(az, vqz);

        __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
        __m512d term = _mm512_div_pd(vone, _mm512_add_pd(vone, _mm512_mul_pd(d2, vinv)));

        double tbuf[8];
        _mm512_storeu_pd(tbuf, term);
        for (int k = 0; k < 8; k++) tm_sum += tbuf[k];

        if (need_ss) {
            double dbuf[8];
            _mm512_storeu_pd(dbuf, d2);
            for (int k = 0; k < 8; k++) ss += dbuf[k];
        }

        unsigned int mask = (unsigned int)_mm512_cmp_pd_mask(d2, vcut2, _CMP_LE_OQ);
        if (mask == 0xFFu) {
            _mm512_storeu_pd(sub_px + sub_n, vpx);
            _mm512_storeu_pd(sub_py + sub_n, vpy);
            _mm512_storeu_pd(sub_pz + sub_n, vpz);
            _mm512_storeu_pd(sub_qx + sub_n, vqx);
            _mm512_storeu_pd(sub_qy + sub_n, vqy);
            _mm512_storeu_pd(sub_qz + sub_n, vqz);
            sub_n += 8;
        } else {
            while (mask) {
                int lane = __builtin_ctz(mask);
                int32_t idx = i + lane;
                sub_px[sub_n] = px[idx];
                sub_py[sub_n] = py[idx];
                sub_pz[sub_n] = pz[idx];
                sub_qx[sub_n] = qx[idx];
                sub_qy[sub_n] = qy[idx];
                sub_qz[sub_n] = qz[idx];
                sub_n++;
                mask &= mask - 1;
            }
        }
    }

    for (; i < n; i++) {
        double ax = ((r00 * px[i] + r01 * py[i]) + r02 * pz[i]) + t0;
        double ay = ((r10 * px[i] + r11 * py[i]) + r12 * pz[i]) + t1;
        double az = ((r20 * px[i] + r21 * py[i]) + r22 * pz[i]) + t2;
        double dx = ax - qx[i];
        double dy = ay - qy[i];
        double dz = az - qz[i];
        double d2 = (dx * dx + dy * dy) + dz * dz;
        tm_sum += 1.0 / (1.0 + d2 * inv_d02);
        if (need_ss) ss += d2;
        if (d2 <= cut2) {
            sub_px[sub_n] = px[i];
            sub_py[sub_n] = py[i];
            sub_pz[sub_n] = pz[i];
            sub_qx[sub_n] = qx[i];
            sub_qy[sub_n] = qy[i];
            sub_qz[sub_n] = qz[i];
            sub_n++;
        }
    }

    if (need_ss && out_ss) *out_ss = ss;
    *out_sub_n = sub_n;
    return tm_sum;
}

double fs_tm_score_only_avx512(
    int32_t n,
    const double *px,
    const double *py,
    const double *pz,
    const double *qx,
    const double *qy,
    const double *qz,
    const double *rot,
    const double *trans,
    double inv_d02
) {
    const double r00 = rot[0], r01 = rot[1], r02 = rot[2];
    const double r10 = rot[3], r11 = rot[4], r12 = rot[5];
    const double r20 = rot[6], r21 = rot[7], r22 = rot[8];
    const double t0 = trans[0], t1 = trans[1], t2 = trans[2];

    const __m512d vr00 = _mm512_set1_pd(r00), vr01 = _mm512_set1_pd(r01), vr02 = _mm512_set1_pd(r02);
    const __m512d vr10 = _mm512_set1_pd(r10), vr11 = _mm512_set1_pd(r11), vr12 = _mm512_set1_pd(r12);
    const __m512d vr20 = _mm512_set1_pd(r20), vr21 = _mm512_set1_pd(r21), vr22 = _mm512_set1_pd(r22);
    const __m512d vt0 = _mm512_set1_pd(t0), vt1 = _mm512_set1_pd(t1), vt2 = _mm512_set1_pd(t2);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vinv = _mm512_set1_pd(inv_d02);

    double tm_sum = 0.0;
    int32_t i = 0;

    for (; i + 8 <= n; i += 8) {
        __m512d vpx = _mm512_loadu_pd(px + i);
        __m512d vpy = _mm512_loadu_pd(py + i);
        __m512d vpz = _mm512_loadu_pd(pz + i);
        __m512d vqx = _mm512_loadu_pd(qx + i);
        __m512d vqy = _mm512_loadu_pd(qy + i);
        __m512d vqz = _mm512_loadu_pd(qz + i);

        __m512d ax = _mm512_add_pd(
            _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr00, vpx), _mm512_mul_pd(vr01, vpy)), _mm512_mul_pd(vr02, vpz)),
            vt0);
        __m512d ay = _mm512_add_pd(
            _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr10, vpx), _mm512_mul_pd(vr11, vpy)), _mm512_mul_pd(vr12, vpz)),
            vt1);
        __m512d az = _mm512_add_pd(
            _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr20, vpx), _mm512_mul_pd(vr21, vpy)), _mm512_mul_pd(vr22, vpz)),
            vt2);

        __m512d dx = _mm512_sub_pd(ax, vqx);
        __m512d dy = _mm512_sub_pd(ay, vqy);
        __m512d dz = _mm512_sub_pd(az, vqz);

        __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
        __m512d term = _mm512_div_pd(vone, _mm512_add_pd(vone, _mm512_mul_pd(d2, vinv)));

        double tbuf[8];
        _mm512_storeu_pd(tbuf, term);
        for (int k = 0; k < 8; k++) tm_sum += tbuf[k];
    }

    for (; i < n; i++) {
        double ax = ((r00 * px[i] + r01 * py[i]) + r02 * pz[i]) + t0;
        double ay = ((r10 * px[i] + r11 * py[i]) + r12 * pz[i]) + t1;
        double az = ((r20 * px[i] + r21 * py[i]) + r22 * pz[i]) + t2;
        double dx = ax - qx[i];
        double dy = ay - qy[i];
        double dz = az - qz[i];
        double d2 = (dx * dx + dy * dy) + dz * dz;
        tm_sum += 1.0 / (1.0 + d2 * inv_d02);
    }

    return tm_sum;
}

void fs_tm_score_qt_avx512(
    int32_t n,
    const double *px,
    const double *py,
    const double *pz,
    const double *qx,
    const double *qy,
    const double *qz,
    const double *rot,
    const double *trans,
    double inv_d0_q2,
    double inv_d0_t2,
    int32_t need_q,
    int32_t need_t,
    double *out_qsum,
    double *out_tsum
) {
    const double r00 = rot[0], r01 = rot[1], r02 = rot[2];
    const double r10 = rot[3], r11 = rot[4], r12 = rot[5];
    const double r20 = rot[6], r21 = rot[7], r22 = rot[8];
    const double t0 = trans[0], t1 = trans[1], t2 = trans[2];

    const __m512d vr00 = _mm512_set1_pd(r00), vr01 = _mm512_set1_pd(r01), vr02 = _mm512_set1_pd(r02);
    const __m512d vr10 = _mm512_set1_pd(r10), vr11 = _mm512_set1_pd(r11), vr12 = _mm512_set1_pd(r12);
    const __m512d vr20 = _mm512_set1_pd(r20), vr21 = _mm512_set1_pd(r21), vr22 = _mm512_set1_pd(r22);
    const __m512d vt0 = _mm512_set1_pd(t0), vt1 = _mm512_set1_pd(t1), vt2 = _mm512_set1_pd(t2);
    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d vinv_q = _mm512_set1_pd(inv_d0_q2);
    const __m512d vinv_t = _mm512_set1_pd(inv_d0_t2);

    double q_sum = 0.0, t_sum = 0.0;
    int32_t i = 0;

    for (; i + 8 <= n; i += 8) {
        __m512d vpx = _mm512_loadu_pd(px + i);
        __m512d vpy = _mm512_loadu_pd(py + i);
        __m512d vpz = _mm512_loadu_pd(pz + i);
        __m512d vqx = _mm512_loadu_pd(qx + i);
        __m512d vqy = _mm512_loadu_pd(qy + i);
        __m512d vqz = _mm512_loadu_pd(qz + i);

        __m512d ax = _mm512_add_pd(
            _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr00, vpx), _mm512_mul_pd(vr01, vpy)), _mm512_mul_pd(vr02, vpz)),
            vt0);
        __m512d ay = _mm512_add_pd(
            _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr10, vpx), _mm512_mul_pd(vr11, vpy)), _mm512_mul_pd(vr12, vpz)),
            vt1);
        __m512d az = _mm512_add_pd(
            _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr20, vpx), _mm512_mul_pd(vr21, vpy)), _mm512_mul_pd(vr22, vpz)),
            vt2);

        __m512d dx = _mm512_sub_pd(ax, vqx);
        __m512d dy = _mm512_sub_pd(ay, vqy);
        __m512d dz = _mm512_sub_pd(az, vqz);
        __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));

        if (need_q) {
            __m512d tq = _mm512_div_pd(vone, _mm512_add_pd(vone, _mm512_mul_pd(d2, vinv_q)));
            double buf[8];
            _mm512_storeu_pd(buf, tq);
            for (int k = 0; k < 8; k++) q_sum += buf[k];
        }
        if (need_t) {
            __m512d tt = _mm512_div_pd(vone, _mm512_add_pd(vone, _mm512_mul_pd(d2, vinv_t)));
            double buf[8];
            _mm512_storeu_pd(buf, tt);
            for (int k = 0; k < 8; k++) t_sum += buf[k];
        }
    }

    for (; i < n; i++) {
        double ax = ((r00 * px[i] + r01 * py[i]) + r02 * pz[i]) + t0;
        double ay = ((r10 * px[i] + r11 * py[i]) + r12 * pz[i]) + t1;
        double az = ((r20 * px[i] + r21 * py[i]) + r22 * pz[i]) + t2;
        double dx = ax - qx[i];
        double dy = ay - qy[i];
        double dz = az - qz[i];
        double d2 = (dx * dx + dy * dy) + dz * dz;
        if (need_q) q_sum += 1.0 / (1.0 + d2 * inv_d0_q2);
        if (need_t) t_sum += 1.0 / (1.0 + d2 * inv_d0_t2);
    }

    *out_qsum = q_sum;
    *out_tsum = t_sum;
}
