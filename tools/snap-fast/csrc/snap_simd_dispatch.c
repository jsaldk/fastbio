#define _GNU_SOURCE
#include "snap_simd.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_active_mode = SNAP_SIMD_SCALAR;
static uint32_t (*g_hamming_fn)(const uint8_t *, const uint8_t *, size_t, uint32_t) = snap_hamming_scalar;
static uint32_t (*g_banded_fn)(const uint8_t *, size_t, const uint8_t *, size_t, uint32_t, uint32_t *) = snap_banded_scalar;

#if defined(__x86_64__) || defined(_M_X64)
static void cpuid_ex(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
    __asm__ volatile("cpuid"
                     : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])
                     : "a"(leaf), "c"(subleaf));
}

static uint64_t xgetbv0(void) {
    uint32_t eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static int cpu_has_avx2(void) {
    uint32_t r[4];
    cpuid_ex(0, 0, r);
    if (r[0] < 7) return 0;
    cpuid_ex(1, 0, r);
    int osxsave = (r[2] >> 27) & 1;
    int avx     = (r[2] >> 28) & 1;
    if (!osxsave || !avx) return 0;
    if ((xgetbv0() & 0x6) != 0x6) return 0;
    cpuid_ex(7, 0, r);
    return ((r[1] >> 5) & 1) && ((r[1] >> 8) & 1); /* AVX2 + BMI2 */
}

static int cpu_has_avx512bw(void) {
    if (!cpu_has_avx2()) return 0;
    if ((xgetbv0() & 0xE6) != 0xE6) return 0; /* XMM, YMM, opmask, ZMM */
    uint32_t r[4];
    cpuid_ex(7, 0, r);
    int f  = (r[1] >> 16) & 1;
    int bw = (r[1] >> 30) & 1;
    int vl = (r[1] >> 31) & 1;
    return f && bw && vl;
}
#endif

int snap_simd_init(int requested_mode) {
    int chosen = SNAP_SIMD_SCALAR;
#if defined(__x86_64__) || defined(_M_X64)
    if (requested_mode == SNAP_SIMD_AVX512 && cpu_has_avx512bw()) {
        chosen = SNAP_SIMD_AVX512;
    } else if (requested_mode == SNAP_SIMD_AVX2 && cpu_has_avx2()) {
        chosen = SNAP_SIMD_AVX2;
    } else if (requested_mode == SNAP_SIMD_SCALAR) {
        chosen = SNAP_SIMD_SCALAR;
    } else if (requested_mode == SNAP_SIMD_AUTO) {
        if (cpu_has_avx512bw()) chosen = SNAP_SIMD_AVX512;
        else if (cpu_has_avx2()) chosen = SNAP_SIMD_AVX2;
        else chosen = SNAP_SIMD_SCALAR;
    } else {
        /* Requested SIMD not available on this CPU; fall back safely. */
        if (cpu_has_avx512bw()) chosen = SNAP_SIMD_AVX512;
        else if (cpu_has_avx2()) chosen = SNAP_SIMD_AVX2;
        else chosen = SNAP_SIMD_SCALAR;
    }

    switch (chosen) {
    case SNAP_SIMD_AVX512:
        g_hamming_fn = snap_hamming_avx512;
        g_banded_fn  = snap_banded_avx512;
        break;
    case SNAP_SIMD_AVX2:
        g_hamming_fn = snap_hamming_avx2;
        g_banded_fn  = snap_banded_avx2;
        break;
    default:
        g_hamming_fn = snap_hamming_scalar;
        g_banded_fn  = snap_banded_scalar;
        break;
    }
#else
    (void)requested_mode;
    g_hamming_fn = snap_hamming_scalar;
    g_banded_fn  = snap_banded_scalar;
#endif
    g_active_mode = chosen;
    return chosen;
}

int snap_simd_active_mode(void) { return g_active_mode; }

const char *snap_simd_mode_name(int mode) {
    switch (mode) {
    case SNAP_SIMD_AUTO:   return "auto";
    case SNAP_SIMD_SCALAR: return "scalar";
    case SNAP_SIMD_AVX2:   return "avx2";
    case SNAP_SIMD_AVX512: return "avx512";
    default:               return "unknown";
    }
}

uint32_t snap_hamming_dist_capped(const uint8_t *ref, const uint8_t *read,
                                  size_t len, uint32_t limit) {
    return g_hamming_fn(ref, read, len, limit);
}

uint32_t snap_banded_edit_dist(const uint8_t *ref, size_t ref_len,
                               const uint8_t *read, size_t read_len,
                               uint32_t max_dist, uint32_t *out_end_pos) {
    return g_banded_fn(ref, ref_len, read, read_len, max_dist, out_end_pos);
}

void snap_eval_candidates(const uint8_t *genome, uint64_t genome_len,
                          const uint8_t *read_fwd, const uint8_t *read_rc,
                          uint32_t read_len,
                          const uint64_t *cand_pos,
                          const uint8_t *cand_rc,
                          uint32_t n_cands,
                          uint32_t max_dist,
                          uint32_t *out_dists,
                          uint32_t *out_ends) {
    for (uint32_t i = 0; i < n_cands; i++) {
        uint64_t pos = cand_pos[i];
        const uint8_t *r = cand_rc[i] ? read_rc : read_fwd;
        uint64_t win_start = (pos > max_dist) ? (pos - max_dist) : 0;
        uint64_t win_end = pos + read_len + max_dist;
        if (win_end > genome_len) win_end = genome_len;
        if (win_end <= win_start) {
            out_dists[i] = max_dist + 1;
            out_ends[i] = 0;
            continue;
        }
        uint32_t end_off = 0;
        uint32_t d = g_banded_fn(genome + win_start, (size_t)(win_end - win_start),
                                 r, (size_t)read_len, max_dist, &end_off);
        out_dists[i] = d;
        out_ends[i] = end_off;
    }
}

/* ---- Optional dynamic CUDA driver-API plugin loader ---- */

typedef int (*fn_cuda_init_t)(void);
typedef const char *(*fn_cuda_info_t)(void);
typedef int (*fn_cuda_upload_index_t)(const uint8_t *, uint64_t,
                                      const uint64_t *, const uint64_t *, uint64_t,
                                      const uint64_t *, uint64_t, uint32_t);
typedef int (*fn_cuda_eval_batch_t)(const uint8_t *, const uint8_t *,
                                    const uint32_t *, const uint32_t *, uint32_t,
                                    const uint64_t *, const uint8_t *,
                                    const uint32_t *, const uint32_t *, uint32_t,
                                    uint32_t, uint32_t *, uint32_t *);
typedef void (*fn_cuda_free_t)(void);

static void *g_cuda_dl = NULL;
static fn_cuda_init_t g_cu_init = NULL;
static fn_cuda_info_t g_cu_info = NULL;
static fn_cuda_upload_index_t g_cu_upload = NULL;
static fn_cuda_eval_batch_t g_cu_eval = NULL;
static fn_cuda_free_t g_cu_free = NULL;

static int try_load_so(const char *path) {
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) return 0;
    fn_cuda_init_t fi = (fn_cuda_init_t)dlsym(h, "snap_cu_init");
    fn_cuda_info_t finfo = (fn_cuda_info_t)dlsym(h, "snap_cu_info");
    fn_cuda_upload_index_t fup = (fn_cuda_upload_index_t)dlsym(h, "snap_cu_upload_index");
    fn_cuda_eval_batch_t fev = (fn_cuda_eval_batch_t)dlsym(h, "snap_cu_eval_batch");
    fn_cuda_free_t ffr = (fn_cuda_free_t)dlsym(h, "snap_cu_free");
    if (!fi || !finfo || !fup || !fev || !ffr) {
        dlclose(h);
        return 0;
    }
    if (fi() != 0) {
        dlclose(h);
        return 0;
    }
    g_cuda_dl = h;
    g_cu_init = fi;
    g_cu_info = finfo;
    g_cu_upload = fup;
    g_cu_eval = fev;
    g_cu_free = ffr;
    return 1;
}

int snap_cuda_load(const char *so_dir) {
    if (g_cuda_dl) return 1;
    const char *names[2] = {
        "libsnap_fast_cuda.so",
        "libsnap_fast_cuda_cu12.so"
    };
    char buf[4096];
    if (so_dir && so_dir[0]) {
        for (int i = 0; i < 2; i++) {
            snprintf(buf, sizeof(buf), "%s/%s", so_dir, names[i]);
            if (try_load_so(buf)) return 1;
        }
    }
    for (int i = 0; i < 2; i++) {
        if (try_load_so(names[i])) return 1;
    }
    return 0;
}

int snap_cuda_is_loaded(void) { return g_cuda_dl != NULL; }

const char *snap_cuda_info(void) {
    return (g_cuda_dl && g_cu_info) ? g_cu_info() : "none";
}

int snap_cuda_upload_index(const uint8_t *genome, uint64_t genome_len,
                           const uint64_t *slot_keys, const uint64_t *slot_vals,
                           uint64_t table_mask,
                           const uint64_t *overflow, uint64_t overflow_len,
                           uint32_t seed_size) {
    if (!g_cu_upload) return -1;
    return g_cu_upload(genome, genome_len, slot_keys, slot_vals, table_mask,
                       overflow, overflow_len, seed_size);
}

int snap_cuda_eval_batch(const uint8_t *reads_fwd, const uint8_t *reads_rc,
                         const uint32_t *read_lens, const uint32_t *read_offs,
                         uint32_t n_reads,
                         const uint64_t *cand_pos, const uint8_t *cand_rc,
                         const uint32_t *cand_offs, const uint32_t *cand_counts,
                         uint32_t total_cands,
                         uint32_t max_dist,
                         uint32_t *out_dists, uint32_t *out_ends) {
    if (!g_cu_eval) return -1;
    return g_cu_eval(reads_fwd, reads_rc, read_lens, read_offs, n_reads,
                     cand_pos, cand_rc, cand_offs, cand_counts, total_cands,
                     max_dist, out_dists, out_ends);
}

void snap_cuda_free(void) {
    if (g_cu_free) g_cu_free();
    if (g_cuda_dl) {
        dlclose(g_cuda_dl);
        g_cuda_dl = NULL;
    }
    g_cu_init = NULL;
    g_cu_info = NULL;
    g_cu_upload = NULL;
    g_cu_eval = NULL;
    g_cu_free = NULL;
}

const uint8_t *snap_mmap_ro(const char *path, size_t *out_len) {
    if (!path || !out_len) return NULL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return NULL;
    }
    size_t len = (size_t)st.st_size;
    void *p = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return NULL;
    *out_len = len;
    return (const uint8_t *)p;
}

void snap_munmap(const uint8_t *ptr, size_t len) {
    if (ptr && len > 0) {
        munmap((void *)ptr, len);
    }
}

size_t snap_find_byte(const uint8_t *ptr, size_t len, uint8_t needle) {
    if (len == 0) return len;
    const void *p = memchr(ptr, (int)needle, len);
    return p ? (size_t)((const uint8_t *)p - ptr) : len;
}
