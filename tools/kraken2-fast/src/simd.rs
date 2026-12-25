//! Runtime-dispatched C SIMD kernels (csrc/k2f_simd.c).

use std::sync::OnceLock;

extern "C" {
    fn k2f_simd_level() -> i32;
    fn k2f_probe_scalar(table: *const u32, cap: u64, vb: u32, hc: *const u64, idx: *const u64, out: *mut u32, n: usize);
    fn k2f_probe_avx2(table: *const u32, cap: u64, vb: u32, hc: *const u64, idx: *const u64, out: *mut u32, n: usize);
    fn k2f_probe_avx2_nomask(table: *const u32, cap: u64, vb: u32, hc: *const u64, idx: *const u64, out: *mut u32, n: usize);
    fn k2f_probe_avx512(table: *const u32, cap: u64, vb: u32, hc: *const u64, idx: *const u64, out: *mut u32, n: usize);
}

/// Resolve a batch of hash probes (`idx == u64::MAX` = skipped, yields 0).
/// When `nomask` is true, callers guarantee no entry of `idx` equals `u64::MAX`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn probe_batch(table: *const u32, capacity: u64, value_bits: u32, hc: &[u64], idx: &[u64], out: &mut [u32], nomask: bool) {
    assert!(hc.len() == idx.len() && idx.len() == out.len());
    let n = hc.len();
    unsafe {
        match level() {
            Level::Avx512 => k2f_probe_avx512(table, capacity, value_bits, hc.as_ptr(), idx.as_ptr(), out.as_mut_ptr(), n),
            Level::Avx2 if nomask => k2f_probe_avx2_nomask(table, capacity, value_bits, hc.as_ptr(), idx.as_ptr(), out.as_mut_ptr(), n),
            Level::Avx2 => k2f_probe_avx2(table, capacity, value_bits, hc.as_ptr(), idx.as_ptr(), out.as_mut_ptr(), n),
            Level::Scalar => k2f_probe_scalar(table, capacity, value_bits, hc.as_ptr(), idx.as_ptr(), out.as_mut_ptr(), n),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Scalar = 0,
    Avx2 = 1,
    Avx512 = 2,
}

/// Highest SIMD level supported by this CPU (overridable with
/// `KRAKEN2_FAST_SIMD=scalar|avx2|avx512`, never above what CPUID reports).
pub fn level() -> Level {
    static L: OnceLock<Level> = OnceLock::new();
    *L.get_or_init(|| {
        let hw = match unsafe { k2f_simd_level() } {
            2 => Level::Avx512,
            1 => Level::Avx2,
            _ => Level::Scalar,
        };
        let req = match std::env::var("KRAKEN2_FAST_SIMD").as_deref() {
            Ok("scalar") => Level::Scalar,
            Ok("avx2") => Level::Avx2,
            Ok("avx512") => Level::Avx512,
            _ => hw,
        };
        req.min(hw)
    })
}

pub fn level_name() -> &'static str {
    match level() {
        Level::Scalar => "scalar",
        Level::Avx2 => "AVX2",
        Level::Avx512 => "AVX-512",
    }
}
