/* Bit-exact differential tests of the native engine against the reference
 * executable's internal routines.  usage: oracle_test REF_BINARY a.pdb b.pdb ... */
#include "oracle.h"
#include "../../csrc/tmf_core.c"

#include <stdio.h>

#define NMAX 5000

typedef struct { int n; float *x, *y, *z; int *resi; } chainf;

static int read_ca(const char *fn, chainf *c)
{
    FILE *f = fopen(fn, "r");
    if (!f) return -1;
    char line[512];
    c->x = calloc(NMAX + 2, 4); c->y = calloc(NMAX + 2, 4); c->z = calloc(NMAX + 2, 4);
    c->resi = calloc(NMAX + 2, 4);
    c->n = 0;
    while (fgets(line, sizeof line, f)) {
        if (c->n > 0 && (!strncmp(line, "TER", 3) || !strncmp(line, "END", 3) || !strncmp(line, "MOD", 3))) break;
        if (strncmp(line, "ATOM", 4)) continue;
        if (strncmp(line + 12, " CA ", 4)) continue;
        int n = ++c->n;
        char b[9];
        memcpy(b, line + 30, 8); b[8] = 0; c->x[n] = strtof(b, 0);
        memcpy(b, line + 38, 8); b[8] = 0; c->y[n] = strtof(b, 0);
        memcpy(b, line + 46, 8); b[8] = 0; c->z[n] = strtof(b, 0);
        memcpy(b, line + 22, 4); b[4] = 0; c->resi[n] = atoi(b);
        if (n >= NMAX) break;
    }
    fclose(f);
    return 0;
}

static tm_oracle O;
static long nfail = 0, ntest = 0;

static int feq(float a, float b) { return memcmp(&a, &b, 4) == 0; }
static int deq(double a, double b) { return memcmp(&a, &b, 8) == 0; }

static unsigned long long rng = 88172645463325252ULL;
static unsigned rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (unsigned)rng; }

static void test_u3b(chainf *A, chainf *B)
{
    for (int rep = 0; rep < 400; rep++) {
        int n = 1 + rnd() % (A->n < B->n ? A->n : B->n);
        int mode = rnd() % 3;
        double x[3 * NMAX], y[3 * NMAX], w[NMAX];
        int oa = rnd() % (A->n - n + 1), ob = rnd() % (B->n - n + 1);
        for (int k = 0; k < n; k++) {
            x[3 * k] = A->x[1 + oa + k]; x[3 * k + 1] = A->y[1 + oa + k]; x[3 * k + 2] = A->z[1 + oa + k];
            y[3 * k] = B->x[1 + ob + k]; y[3 * k + 1] = B->y[1 + ob + k]; y[3 * k + 2] = B->z[1 + ob + k];
            w[k] = 1.0;
        }
        double ur[9], tr[3], rmsr; int ier;
        O.u3b(w, x, y, &n, &mode, &rmsr, ur, tr, &ier);
        double u[3][3], t[3], rms;
        tmf_u3b(x, y, n, mode, &rms, u, t);
        int ok = deq(rms, rmsr) || mode == 1;
        for (int i = 0; i < 3; i++) {
            ok &= deq(t[i], tr[i]);
            for (int j = 0; j < 3; j++) ok &= deq(u[i][j], ur[j * 3 + i]);
        }
        ntest++;
        if (!ok) {
            nfail++;
            if (nfail < 10)
                fprintf(stderr, "u3b mismatch n=%d mode=%d rms %.17g/%.17g t0 %.17g/%.17g u00 %.17g/%.17g\n",
                        n, mode, rms, rmsr, t[0], tr[0], u[0][0], ur[0]);
        }
    }
}

/* load both chains into oracle commons and our workspace */
static void setup(tmf_ws *w, chainf *A, chainf *B)
{
    O.length[0] = A->n; O.length[1] = B->n;
    for (int i = 1; i <= A->n; i++) {
        O.backbone[(i - 1) * 3] = A->x[i]; O.backbone[(i - 1) * 3 + 1] = A->y[i]; O.backbone[(i - 1) * 3 + 2] = A->z[i];
        O.initial4[(i - 1) * 2] = A->resi[i];
    }
    for (int i = 1; i <= B->n; i++) {
        O.backbone[(NMAX + i - 1) * 3] = B->x[i]; O.backbone[(NMAX + i - 1) * 3 + 1] = B->y[i];
        O.backbone[(NMAX + i - 1) * 3 + 2] = B->z[i];
        O.initial4[(i - 1) * 2 + 1] = B->resi[i];
    }
    ws_reserve(w, A->n, B->n);
    w->n1 = A->n; w->n2 = B->n;
    w->x1 = A->x; w->y1 = A->y; w->z1 = A->z; w->mm1 = A->resi;
    w->x2 = B->x; w->y2 = B->y; w->z2 = B->z; w->mm2 = B->resi;
    float anseq_min = (float)(A->n < B->n ? A->n : B->n);
    w->anseq = anseq_min;
    w->d8 = 1.5f * tmf_pow03(anseq_min) + 3.5f;
    if (w->anseq > 19.0f) w->d0 = 1.24f * tmf_cbrt(w->anseq - 15.0f) - 1.8f;
    else w->d0 = 0.168f;
    w->d0_min = w->d0 + 0.8f;
    if (w->d0 < w->d0_min) w->d0 = w->d0_min;
    w->d00 = w->d0;
    if (w->d00 > 8.0f) w->d00 = 8.0f;
    if (w->d00 < 4.5f) w->d00 = 4.5f;
    w->d002 = w->d00 * w->d00;
    O.d0[0] = w->d0; O.d0[1] = w->anseq; O.d0min[0] = w->d0_min;
    O.d00[0] = w->d00; O.d00[1] = w->d002; O.d8[0] = w->d8;
    O.alignment[0] = -1; O.alignment1[0] = -1;
}

static void rand_invmap(tmf_ws *w, int n1, int n2)
{
    int shift = (int)(rnd() % (unsigned)(n1 + n2)) - n2;
    for (int j = 1; j <= n2; j++) {
        int i = j + shift;
        int v = (i >= 1 && i <= n1 && (rnd() % 8)) ? i : -1;
        w->invmap[j] = v;
        O.dpc_invmap[j - 1] = v;
    }
}

static void test_gl(tmf_ws *w, chainf *A, chainf *B)
{
    for (int rep = 0; rep < 60; rep++) {
        rand_invmap(w, A->n, B->n);
        float glr;
        O.get_gl(&glr);
        float gl = get_GL(w);
        ntest++;
        if (!feq(gl, glr)) {
            nfail++;
            if (nfail < 20) fprintf(stderr, "get_GL mismatch %.9g vs %.9g (n1=%d n2=%d)\n", gl, glr, A->n, B->n);
        }
    }
}

static void dp_check(tmf_ws *w, chainf *A, chainf *B, const char *what)
{
    float gaps[3] = {-0.6f, 0.0f, -1.0f};
    for (int g = 0; g < 3; g++) {
        w->gap_open = gaps[g]; *O.dpc_gap = gaps[g];
        int n1 = A->n, n2 = B->n;
        O.dp(&n1, &n2);
        dp(w);
        int okd = 1;
        for (int j = 1; j <= n2; j++) okd &= (w->invmap[j] == O.dpc_invmap[j - 1]);
        ntest++;
        if (!okd) { nfail++; if (nfail < 20) fprintf(stderr, "dp mismatch (%s) gap %g\n", what, gaps[g]); }
    }
}

static void test_get_score(tmf_ws *w, chainf *A, chainf *B)
{
    for (int rep = 0; rep < 10; rep++) {
        rand_invmap(w, A->n, B->n);
        O.get_score();
        get_score(w);
        ntest++;
        int ok = feq(w->TM, O.tm[0]);
        dp_check(w, A, B, "implicit");
        materialize_score(w);
        int bad = 0;
        for (int j = 1; j <= B->n && !bad; j++)
            for (int i = 1; i <= A->n; i++)
                if (!feq(SC(w, i, j), O.dpc_score[(size_t)(j - 1) * NMAX + (i - 1)])) { bad = 1; break; }
        if (!ok || bad) {
            nfail++;
            if (nfail < 20) fprintf(stderr, "get_score mismatch TM %.9g vs %.9g matrix_bad=%d\n", w->TM, O.tm[0], bad);
        }
        dp_check(w, A, B, "explicit");
    }
}

static void test_tm_align(tmf_ws *w, chainf *A, chainf *B, int verbose)
{
    memset(O.alignrst, 0, 4 * NMAX);
    memset(O.init, 0, 4 * NMAX);
    O.tm_align();
    memset(w->invmap0, 0, sizeof(int) * ((size_t)w->capn + 1));
    memset(w->invmap_i, 0, sizeof(int) * ((size_t)w->capn + 1));
    tmf_opts o; memset(&o, 0, sizeof o);
    float a, c; int b;
    tm_align_search(w, &o, NULL, &a, &b, &c);
    int ok = feq(w->TMmax, O.tm[1]);
    for (int j = 1; j <= B->n; j++) ok &= (w->invmap0[j] == O.alignrst[j - 1]);
    ntest++;
    if (!ok) {
        nfail++;
        fprintf(stderr, "tm_align mismatch TMmax %.9g vs %.9g (n1=%d n2=%d)\n", w->TMmax, O.tm[1], A->n, B->n);
    } else if (verbose) fprintf(stderr, "tm_align ok TMmax %.6f\n", w->TMmax);
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: oracle_test REF a.pdb b.pdb [...]\n"); return 2; }
    if (tm_oracle_load(argv[1], &O)) return 1;
    const char *only = getenv("ORACLE_ONLY");
    int nf = argc - 2;
    chainf *C = calloc(nf, sizeof(chainf));
    for (int i = 0; i < nf; i++) read_ca(argv[2 + i], &C[i]);
    tmf_ws *w = tmf_ws_new();
    for (int p = 0; p + 1 < nf; p += 2) {
        chainf *A = &C[p], *B = &C[p + 1];
        if (A->n < 5 || B->n < 5) continue;
        if (!only || strstr(only, "u3b")) test_u3b(A, B);
        setup(w, A, B);
        if (!only || strstr(only, "gl")) test_gl(w, A, B);
        if (!only || strstr(only, "score")) test_get_score(w, A, B);
        if (!only || strstr(only, "align")) test_tm_align(w, A, B, 0);
    }
    printf("oracle tests: %ld run, %ld failed\n", ntest, nfail);
    return nfail != 0;
}
