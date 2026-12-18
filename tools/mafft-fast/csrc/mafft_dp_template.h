/*
 * Lane-interleaved integer DP template for the pairwise L-INS-i / G-INS-i
 * stage. Included by mafft_cpu_{base,avx2,avx512}.c with
 *   MF_LANES  lanes per vector (8 or 16)
 *   MF_NAME(x) symbol suffixing macro
 * and compiled with the matching -m flags, so GCC lowers the generic vector
 * operations to SSE2 / AVX2 / AVX-512 instructions. Every lane runs the
 * scalar recurrence of `local.rs::local_dp_row` / `global.rs::global_align`
 * operation for operation (exact integer arithmetic).
 */
#include <stdint.h>
#include <string.h>
#include "mafft_kernels.h"

typedef int32_t MF_VI __attribute__((vector_size(MF_LANES * 4)));
typedef int16_t MF_VS __attribute__((vector_size(MF_LANES * 2)));
#define MF_LD(p) MF_NAME(ld)(p)
#define MF_ST(p, v) MF_NAME(st)((p), (v))
#define MF_STS(p, v) MF_NAME(sts)((p), (v))

static inline MF_VI MF_NAME(ld)(const int32_t *p) {
    MF_VI v;
    memcpy(&v, p, sizeof v);
    return v;
}
static inline void MF_NAME(st)(int32_t *p, MF_VI v) { memcpy(p, &v, sizeof v); }
static inline void MF_NAME(sts)(int16_t *p, MF_VS v) { memcpy(p, &v, sizeof v); }
#define MF_SEL(m, x, y) (((x) & (m)) | ((y) & ~(m)))

static inline MF_VI MF_NAME(splat)(int32_t x) {
    MF_VI v;
    for (int l = 0; l < MF_LANES; l++) v[l] = x;
    return v;
}

void MF_NAME(mafft_local_batch)(int n, int M, const int32_t *a, const int32_t *sp,
                                const int32_t *mlen, int32_t open, int32_t ext,
                                int32_t thr, int16_t *ijp, int32_t *work,
                                int32_t *out_maxwm, int32_t *out_endi,
                                int32_t *out_endj) {
    const int L = MF_LANES;
    const long W = (long)(M + 1) * L; /* one DP row of all lanes */
    int32_t *cur = work, *prev = work + W, *marr = work + 2 * W, *mp = work + 3 * W;
    const MF_VI vopen = MF_NAME(splat)(open), vext = MF_NAME(splat)(ext);
    const MF_VI vthr = MF_NAME(splat)(thr);
    const MF_VI vstop = MF_NAME(splat)(MAFFT_LOCALSTOP16);
    const MF_VI vml = MF_LD(mlen);
    MF_VI maxwm = MF_NAME(splat)(INT32_MIN), endi = MF_NAME(splat)(0), endj = MF_NAME(splat)(0);

    /* Row 0: currentw[k] = match(seq1[0], seq2[k]) (0 at k >= m_l). */
    const int32_t *sp0 = sp + (long)a[0] * W;
    memcpy(cur, sp0, sizeof(int32_t) * W);
    /* m[j] = currentw[j-1], mp[j] = 0 for j = 1..M. */
    for (int j = 1; j <= M; j++) MF_ST(marr + (long)j * L, MF_LD(cur + (long)(j - 1) * L));
    memset(mp, 0, sizeof(int32_t) * W);
    /* ijp row 0 and column 0 = localstop. */
    for (long k = 0; k < W; k++) ijp[k] = MAFFT_LOCALSTOP16;
    for (int i = 1; i <= n; i++)
        for (int l = 0; l < L; l++) ijp[(long)i * W + l] = MAFFT_LOCALSTOP16;

    for (int i = 1; i <= n; i++) {
        int32_t *t = prev; prev = cur; cur = t;
        const int32_t *spi = sp + (long)a[i] * W; /* a[n] = Z -> zero row */
        MF_ST(cur, MF_LD(spi));                    /* currentw[0] = initverticalw[i] */
        MF_VI mi = MF_LD(prev);
        MF_VI mpi = MF_NAME(splat)(0);
        const MF_VI vi = MF_NAME(splat)(i), vim1 = MF_NAME(splat)(i - 1);
        int16_t *ijrow = ijp + (long)i * W;
        MF_VI pd = MF_LD(prev); /* prev[j-1] for j = 1 */
        for (int j = 1; j <= M; j++) {
            const long o = (long)j * L;
            const MF_VI vj = MF_NAME(splat)(j), vjm1 = MF_NAME(splat)(j - 1);
            MF_VI wm = pd;
            MF_VI tr = MF_NAME(splat)(0);
            MF_VI g = mi + vopen;
            MF_VI c = g > wm;
            wm = MF_SEL(c, g, wm);
            tr = MF_SEL(c, mpi - vj, tr);
            c = pd > mi;
            mi = MF_SEL(c, pd, mi);
            mpi = MF_SEL(c, vjm1, mpi);
            mi = mi + vext;

            MF_VI mj = MF_LD(marr + o);
            MF_VI mpj = MF_LD(mp + o);
            g = mj + vopen;
            c = g > wm;
            wm = MF_SEL(c, g, wm);
            tr = MF_SEL(c, vi - mpj, tr);
            c = pd > mj;
            MF_ST(marr + o, MF_SEL(c, pd, mj) + vext);
            MF_ST(mp + o, MF_SEL(c, vim1, mpj));

            c = (maxwm < wm) & (vj <= vml);
            maxwm = MF_SEL(c, wm, maxwm);
            endi = MF_SEL(c, vi, endi);
            endj = MF_SEL(c, vj, endj);
            c = wm < vthr;
            tr = MF_SEL(c, vstop, tr);
            wm = MF_SEL(c, vthr, wm);
            MF_STS(ijrow + o, __builtin_convertvector(tr, MF_VS));
            pd = MF_LD(prev + o); /* prev[j] becomes prev_diag of j+1 */
            MF_ST(cur + o, MF_LD(spi + o) + wm);
        }
    }
    MF_ST(out_maxwm, maxwm);
    MF_ST(out_endi, endi);
    MF_ST(out_endj, endj);
}

void MF_NAME(mafft_global_batch)(int n, int M, const int32_t *a, const int32_t *sp,
                                 const int32_t *mlen, int32_t open, int32_t ext,
                                 int head_gap, int tail_gap, int16_t *ijp,
                                 int32_t *work, int32_t *out_wm) {
    const int L = MF_LANES;
    const long W = (long)(M + 1) * L;
    int32_t *cur = work, *prev = work + W, *marr = work + 2 * W, *mp = work + 3 * W;
    /* initverticalw lives in the ijp row-0 slack? No: keep a dedicated
     * column buffer at the end of work (n + 1 vectors). */
    int32_t *iv = work + 4 * W;
    const MF_VI vopen = MF_NAME(splat)(open), vext = MF_NAME(splat)(ext);
    const MF_VI vml = MF_LD(mlen);
    const MF_VI zero = MF_NAME(splat)(0);
    MF_VI wm = zero;

    /* initverticalw[k] = match(seq1[k], seq2[0]) (k < n), 0 at k = n;
     * head gap: += open for k = 1..n (TERMGAPFAC terms are +0 otherwise). */
    for (int k = 0; k <= n; k++) {
        MF_VI v = MF_LD(sp + (long)a[k] * W);
        if (head_gap && k >= 1) v = v + vopen;
        MF_ST(iv + (long)k * L, v);
    }
    /* Row 0 currentw[k] = match(seq1[0], seq2[k]); head gap: += open for
     * k = 1..m_l (cells beyond m_l never feed a valid cell). */
    const int32_t *sp0 = sp + (long)a[0] * W;
    for (int k = 0; k <= M; k++) {
        MF_VI v = MF_LD(sp0 + (long)k * L);
        if (head_gap && k >= 1) v = v + vopen;
        MF_ST(cur + (long)k * L, v);
    }
    for (int j = 1; j <= M; j++) MF_ST(marr + (long)j * L, MF_LD(cur + (long)(j - 1) * L));
    memset(mp, 0, sizeof(int32_t) * W);
    /* The scalar path traces back from a zero-filled matrix: rows/columns
     * the DP does not write must read 0. */
    memset(ijp, 0, sizeof(int16_t) * W);
    for (int i = 1; i <= n; i++)
        for (int l = 0; l < L; l++) ijp[(long)i * W + l] = 0;
    if (!tail_gap) memset(ijp + (long)n * W, 0, sizeof(int16_t) * W);

    const int last_i = tail_gap ? n + 1 : n;
    for (int i = 1; i < last_i; i++) {
        int32_t *t = prev; prev = cur; cur = t;
        MF_ST(prev, MF_LD(iv + (long)(i - 1) * L));
        const int32_t *spi = sp + (long)a[i] * W; /* a[n] = Z -> zeros */
        /* currentw[0] = initverticalw[i] (i < n) else 0. */
        MF_ST(cur, (i < n) ? MF_LD(iv + (long)i * L) : zero);
        MF_VI mi = MF_LD(prev);
        MF_VI mpi = zero;
        const MF_VI exi = (i < n) ? vext : zero;
        const MF_VI vi = MF_NAME(splat)(i), vim1 = MF_NAME(splat)(i - 1);
        int16_t *ijrow = ijp + (long)i * W;
        const int lastrow = (i == last_i - 1);
        MF_VI pd = MF_LD(prev);
        for (int j = 1; j <= M; j++) {
            const long o = (long)j * L;
            const MF_VI vj = MF_NAME(splat)(j), vjm1 = MF_NAME(splat)(j - 1);
            MF_VI w = pd;
            MF_VI tr = zero;
            MF_VI g = mi + vopen;
            MF_VI c = g > w;
            w = MF_SEL(c, g, w);
            tr = MF_SEL(c, mpi - vj, tr);
            c = (pd > mi) | (pd == mi); /* >= tie-break */
            mi = MF_SEL(c, pd, mi);
            mpi = MF_SEL(c, vjm1, mpi);
            mi = mi + exi;

            MF_VI mj = MF_LD(marr + o);
            MF_VI mpj = MF_LD(mp + o);
            g = mj + vopen;
            c = g > w;
            w = MF_SEL(c, g, w);
            tr = MF_SEL(c, vi - mpj, tr);
            c = (pd > mj) | (pd == mj);
            mj = MF_SEL(c, pd, mj);
            mj = mj + (vext & (vj < vml)); /* if (j < m) m[j] += ext */
            MF_ST(marr + o, mj);
            MF_ST(mp + o, MF_SEL(c, vim1, mpj));
            MF_STS(ijrow + o, __builtin_convertvector(tr, MF_VS));
            if (lastrow) wm = MF_SEL(vj == vml, w, wm);
            pd = MF_LD(prev + o);
            MF_ST(cur + o, MF_LD(spi + o) + w);
        }
    }
    MF_ST(out_wm, wm);
}
