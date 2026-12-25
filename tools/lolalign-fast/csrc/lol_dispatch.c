/* Runtime CPU dispatch: AVX-512 -> AVX2+FMA -> scalar. Override with LOLALIGN_ISA=scalar|avx2|avx512. */
#include "lol_core.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define DECL(sfx)                                                                        \
    lol_ws *lol_ws_new_##sfx(int);                                                       \
    void lol_ws_free_##sfx(lol_ws *);                                                    \
    float lol_set_query_##sfx(lol_ws *, const lol_chain *, int);                         \
    void lol_align_##sfx(lol_ws *, const lol_chain *, int, lol_result *, char *);        \
    void lol_identity_##sfx(const lol_chain *, lol_result *, char *);                    \
    void lol_post_##sfx(lol_ws *, const lol_chain *, int, const uint8_t *, const uint8_t *, int, float, float,  \
                        float, lol_result *, char *);                                    \
    int lol_isa_level_##sfx(void);                                                       \
    void lol_get_stats_##sfx(lol_ws *, lol_stats *);
DECL(scalar)
DECL(avx2)
DECL(avx512)

typedef struct {
    lol_ws *(*ws_new)(int);
    void (*ws_free)(lol_ws *);
    float (*set_query)(lol_ws *, const lol_chain *, int);
    void (*align)(lol_ws *, const lol_chain *, int, lol_result *, char *);
    void (*identity)(const lol_chain *, lol_result *, char *);
    int (*isa)(void);
    void (*stats)(lol_ws *, lol_stats *);
    void (*post)(lol_ws *, const lol_chain *, int, const uint8_t *, const uint8_t *, int, float, float, float,
                 lol_result *, char *);
} lol_vtable;

#define VT(sfx) {lol_ws_new_##sfx, lol_ws_free_##sfx, lol_set_query_##sfx, lol_align_##sfx, \
                 lol_identity_##sfx, lol_isa_level_##sfx, lol_get_stats_##sfx, lol_post_##sfx}
static const lol_vtable VT_SCALAR = VT(scalar), VT_AVX2 = VT(avx2), VT_AVX512 = VT(avx512);
static _Atomic(const lol_vtable *) vt = NULL;

static int cpu_avx512(void) {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
static int cpu_avx2(void) { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }

static const lol_vtable *pick(void) {
    __builtin_cpu_init();
    const char *e = getenv("LOLALIGN_ISA");
    if (e && *e) {
        if (!strcmp(e, "scalar")) return &VT_SCALAR;
        if (!strcmp(e, "avx2") && cpu_avx2()) return &VT_AVX2;
        if (!strcmp(e, "avx512") && cpu_avx512()) return &VT_AVX512;
        return NULL;
    }
    if (cpu_avx512()) return &VT_AVX512;
    if (cpu_avx2()) return &VT_AVX2;
    return &VT_SCALAR;
}

/* Returns the selected level, or -1 if LOLALIGN_ISA requested an unknown/unsupported level. */
int lol_init(void) {
    const lol_vtable *v = atomic_load_explicit(&vt, memory_order_acquire);
    if (!v) {
        v = pick();
        atomic_store_explicit(&vt, v, memory_order_release);
    }
    return v ? v->isa() : -1;
}
static inline const lol_vtable *get_vt(void) { return atomic_load_explicit(&vt, memory_order_acquire); }
lol_ws *lol_ws_new(int n) { return get_vt()->ws_new(n); }
void lol_ws_free(lol_ws *w) { get_vt()->ws_free(w); }
float lol_set_query(lol_ws *w, const lol_chain *q, int md) { return get_vt()->set_query(w, q, md); }
void lol_align(lol_ws *w, const lol_chain *t, int md, lol_result *r, char *c) { get_vt()->align(w, t, md, r, c); }
void lol_identity(const lol_chain *q, lol_result *r, char *c) { get_vt()->identity(q, r, c); }
void lol_threedi_fma(int, const double *, const double *, const double *, double *, uint8_t *);
void lol_threedi_nofma(int, const double *, const double *, const double *, double *, uint8_t *);
void lol_threedi(int len, const double *ca, const double *n, const double *c, double *cb, uint8_t *s) {
    if (get_vt() != &VT_SCALAR) lol_threedi_fma(len, ca, n, c, cb, s);
    else lol_threedi_nofma(len, ca, n, c, cb, s);
}
int lol_isa_level(void) { return get_vt()->isa(); }
void lol_get_stats(lol_ws *w, lol_stats *s) { get_vt()->stats(w, s); }
void lol_post(lol_ws *w, const lol_chain *t, int md, const uint8_t *aqb, const uint8_t *atb, int al, float maxLol,
              float maxAA3Di, float normSelf, lol_result *r, char *c) {
    get_vt()->post(w, t, md, aqb, atb, al, maxLol, maxAA3Di, normSelf, r, c);
}
