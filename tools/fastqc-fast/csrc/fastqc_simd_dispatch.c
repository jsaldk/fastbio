#include "fastqc_simd.h"
#include <stdatomic.h>

typedef uint32_t (*accum_seq_fn)(
    const uint8_t *, size_t, size_t,
    uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *
);
typedef void (*flush_u8_fn)(uint8_t *, uint64_t *, size_t);
typedef void (*scan_qual_fn)(const uint8_t *, size_t, uint16_t *, size_t, uint8_t *, uint8_t *, uint64_t *);
typedef void (*scan_def_adapters_fn)(const uint8_t *, size_t, int32_t[3]);
typedef int32_t (*find_adapter_fn)(const uint8_t *, size_t, const uint8_t *, size_t);

static atomic_int g_isa = 0; /* 0=uninit, 1=scalar, 2=avx2, 3=avx512 */
static accum_seq_fn g_accum_seq = fastqc_accum_seq_u8_scalar;
static flush_u8_fn g_flush_u8 = fastqc_flush_u8_to_u64_scalar;
static scan_qual_fn g_scan_qual = fastqc_scan_qual_scalar;
static scan_def_adapters_fn g_scan_def_adapters = fastqc_scan_default_adapters_scalar;
static find_adapter_fn g_find_adapter = fastqc_find_adapter_scalar;

static void init_dispatch(void) {
    int cur = atomic_load_explicit(&g_isa, memory_order_acquire);
    if (cur != 0) return;

    int chosen = 1;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        g_accum_seq = fastqc_accum_seq_u8_avx512;
        g_flush_u8 = fastqc_flush_u8_to_u64_avx512;
        g_scan_qual = fastqc_scan_qual_avx512;
        g_scan_def_adapters = fastqc_scan_default_adapters_avx512;
        g_find_adapter = fastqc_find_adapter_avx512;
        chosen = 3;
    } else if (__builtin_cpu_supports("avx2")) {
        g_accum_seq = fastqc_accum_seq_u8_avx2;
        g_flush_u8 = fastqc_flush_u8_to_u64_avx2;
        g_scan_qual = fastqc_scan_qual_avx2;
        g_scan_def_adapters = fastqc_scan_default_adapters_avx2;
        g_find_adapter = fastqc_find_adapter_avx2;
        chosen = 2;
    }
#endif
    atomic_store_explicit(&g_isa, chosen, memory_order_release);
}

const char *fastqc_simd_isa_name(void) {
    init_dispatch();
    switch (atomic_load_explicit(&g_isa, memory_order_relaxed)) {
        case 3: return "avx512";
        case 2: return "avx2";
        default: return "scalar";
    }
}

uint32_t fastqc_accum_seq_u8(
    const uint8_t *seq, size_t len, size_t gc_trunc_len,
    uint8_t *acc_a, uint8_t *acc_c, uint8_t *acc_g, uint8_t *acc_t, uint8_t *acc_n
) {
    init_dispatch();
    return g_accum_seq(seq, len, gc_trunc_len, acc_a, acc_c, acc_g, acc_t, acc_n);
}

void fastqc_flush_u8_to_u64(uint8_t *src, uint64_t *dst, size_t len) {
    init_dispatch();
    g_flush_u8(src, dst, len);
}

void fastqc_scan_qual(
    const uint8_t *qual, size_t len, uint16_t *qual_hist_qpos, size_t stride,
    uint8_t *out_min, uint8_t *out_max, uint64_t *out_sum
) {
    init_dispatch();
    g_scan_qual(qual, len, qual_hist_qpos, stride, out_min, out_max, out_sum);
}

void fastqc_scan_default_adapters(const uint8_t *seq, size_t len, int32_t out_pos[3]) {
    init_dispatch();
    g_scan_def_adapters(seq, len, out_pos);
}

int32_t fastqc_find_adapter(
    const uint8_t *seq, size_t len, const uint8_t *adapter, size_t adapter_len
) {
    init_dispatch();
    return g_find_adapter(seq, len, adapter, adapter_len);
}
