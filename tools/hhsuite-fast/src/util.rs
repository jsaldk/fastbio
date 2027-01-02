//! Numeric helpers ported bit-for-bit from HH-suite `util-inl.h`.
//!
//! Upstream is compiled without `-ffast-math` and without FMA contraction, so plain
//! Rust `f32`/`f64` arithmetic in the same order reproduces it exactly. Watch the C
//! promotion rules when porting: `float x = 1.0 / sum;` divides in double and rounds.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// `flog2`: 5th-order polynomial log2 (max dev 2.1e-5). Returns -128 for x <= 0.
#[inline(always)]
pub fn flog2(x: f32) -> f32 {
    if x <= 0.0 {
        return -128.0;
    }
    let bits = x.to_bits() as i32;
    let e = (((bits & 0x7F80_0000) >> 23) - 0x7f) as f32;
    let mut m = f32::from_bits(((bits & 0x007F_FFFF) | 0x3f80_0000) as u32);
    m -= 1.0;
    // the C literals are doubles: the polynomial runs in double, rounded to float once
    let xd = m as f64;
    m = (xd * (1.441740f64 + xd * (-0.7077702 + xd * (0.4123442 + xd * (-0.1903190 + xd * 0.0440047))))) as f32;
    m + e
}

/// `fpow2`: polynomial 2^x (rel dev < 4.6e-6).
#[inline(always)]
pub fn fpow2(x: f32) -> f32 {
    // FLT_MAX_EXP = 128, FLT_MIN_EXP = -125
    if x >= 128.0 {
        return f32::MAX;
    }
    if x <= -125.0 {
        return 0.0;
    }
    let tx = (x - 0.5f32) + (3u32 << 22) as f32;
    let lx = (tx.to_bits() as i32).wrapping_sub(0x4b40_0000);
    let dx = x - lx as f32;
    let y = 1.0f32 + dx * (0.693019f32 + dx * (0.241404f32 + dx * (0.0520749f32 + dx * 0.0134929f32)));
    f32::from_bits((y.to_bits() as i32).wrapping_add(lx << 23) as u32)
}

pub(crate) struct Log2Tables {
    lg2: [f32; 1025],
    diff: [f32; 1025],
}

/// Which upstream translation unit built the process-global `fast_log2` table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Log2Site {
    Alignment,
    Hhm,
}

/// Which upstream binary the `fast_log2` table reproduces.
///
/// Both translation units fill it with `log(float(1024 + i)) * 1.442695041 - 10.0f`. The
/// official 3.3.0 AVX2 release (GCC 5.4) resolves that `log` to double `log` in both, so its
/// table never depends on the call site. A build of the same source with a current GCC/libstdc++
/// resolves it to `logf` in hhalignment.cpp; that table differs in 960 of 1024 entries and moves
/// e.g. the `.hhr` `Neff` of some queries by one unit in the 6th digit. The release is the
/// reference; the instrumented harness dumps come from a source build (`SourceBuild`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Log2Reference {
    Release,
    SourceBuild,
}

static LOG2: OnceLock<(Log2Site, Log2Tables)> = OnceLock::new();
static LOG2_REFERENCE: AtomicBool = AtomicBool::new(false); // true: SourceBuild

/// Select the upstream binary the table follows. Call before anything builds the table.
pub fn set_log2_reference(r: Log2Reference) {
    assert!(LOG2.get().is_none(), "set_log2_reference after the fast_log2 table was built");
    LOG2_REFERENCE.store(r == Log2Reference::SourceBuild, Ordering::Relaxed);
}

#[allow(clippy::approx_constant)] // upstream HH-suite literal constant; exact table hash tested
fn build_log2(site: Log2Site) -> Log2Tables {
    let logf = site == Log2Site::Alignment && LOG2_REFERENCE.load(Ordering::Relaxed);
    let mut lg2 = [0f32; 1025];
    let mut diff = [0f32; 1025];
    let mut prev = 0.0f32;
    for i in 1..=1024usize {
        let l = if logf {
            ((1024 + i) as f32).ln() as f64 * 1.442695041f64 - 10.0f64
        } else {
            ((1024 + i) as f32 as f64).ln() * 1.442695041f64 - 10.0f64
        };
        lg2[i] = l as f32;
        diff[i - 1] = ((lg2[i] - prev) as f64 * 1.2352E-4f64) as f32;
        prev = lg2[i];
    }
    Log2Tables { lg2, diff }
}

/// First caller wins (upstream semantics). Returns the site whose table is active.
pub fn fast_log2_init(site: Log2Site) -> Log2Site {
    LOG2.get_or_init(|| (site, build_log2(site))).0
}

/// The active table's site, if any code path has initialised it.
pub fn fast_log2_site() -> Option<Log2Site> {
    LOG2.get().map(|t| t.0)
}

#[inline]
fn log2_tables() -> &'static Log2Tables {
    match LOG2.get() {
        Some(t) => &t.1,
        None => panic!("fast_log2 used before fast_log2_init: the upstream table depends on which code path runs first"),
    }
}

#[inline]
pub(crate) fn log2_tables_at(site: Log2Site) -> &'static Log2Tables {
    &LOG2.get_or_init(|| (site, build_log2(site))).1
}

#[inline(always)]
pub(crate) fn fast_log2_with(t: &Log2Tables, x: f32) -> f32 {
    if x <= 0.0 {
        return -100000.0;
    }
    let bits = x.to_bits() as i32;
    let a = ((bits & 0x7F80_0000) >> 23) - 0x7f;
    let b = ((bits & 0x007F_E000) >> 13) as usize;
    let c = bits & 0x0000_1FFF;
    a as f32 + t.lg2[b] + t.diff[b] * c as f32
}

/// `fast_log2` evaluated from an upstream call site in `site`'s translation unit: if no
/// table exists yet, this call builds it with that unit's variant (upstream's inline static).
#[inline]
pub fn fast_log2_at(site: Log2Site, x: f32) -> f32 {
    fast_log2_with(log2_tables_at(site), x)
}

/// `fast_log2`: table-interpolated log2 (max dev 1.5e-5). Returns -100000 for x <= 0.
#[inline]
pub fn fast_log2(x: f32) -> f32 {
    fast_log2_with(log2_tables(), x)
}

/// `safe_log2`: `1.442695041 * log(x)` in double precision from a float argument (`logf`).
#[inline]
#[allow(clippy::approx_constant)] // upstream HH-suite literal constant
pub fn safe_log2(x: f32) -> f32 {
    if x <= 0.0 {
        -100000.0
    } else {
        (1.442695041f64 * x.ln() as f64) as f32
    }
}

/// `NormalizeTo1` on a float slice; returns the pre-normalisation sum.
#[inline]
pub fn normalize_to_1(array: &mut [f32], def_array: Option<&[f32]>) -> f32 {
    let mut sum = 0.0f32;
    for &v in array.iter() {
        sum += v;
    }
    if sum != 0.0 {
        let fac = (1.0f64 / sum as f64) as f32;
        for v in array.iter_mut() {
            *v *= fac;
        }
    } else if let Some(d) = def_array {
        array.copy_from_slice(&d[..array.len()]);
    }
    sum
}

/// `NormalizeToX` on a float slice.
#[inline]
pub fn normalize_to_x(array: &mut [f32], x: f32, def_array: Option<&[f32]>) -> f32 {
    let mut sum = 0.0f32;
    for &v in array.iter() {
        sum += v;
    }
    if sum != 0.0 {
        let fac = x / sum;
        for v in array.iter_mut() {
            *v *= fac;
        }
    } else if let Some(d) = def_array {
        array.copy_from_slice(&d[..array.len()]);
    }
    sum
}

#[inline]
pub fn iround(x: f64) -> i32 {
    (x + 0.5).floor() as i32
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;
    #[test]
    fn release_log2_table_matches_official_binary() {
        // `fast_log2(float)::lg2`/`::diff` read with gdb from the official 3.3.0 AVX2 release
        // `hhsearch` (read on an Intel host) after a search with an a3m query
        for site in [Log2Site::Alignment, Log2Site::Hhm] {
            let t = build_log2(site);
            assert_eq!(t.lg2[1].to_bits(), 0x3ab89330);
            assert_eq!(t.lg2[2].to_bits(), 0x3b387c23);
            assert_eq!(t.lg2[1023].to_bits(), 0x3f7fd1d3);
            assert_eq!(t.diff[0].to_bits(), 0x343ac456);
            let mut h = 0xcbf29ce484222325u64;
            for i in 0..1025 {
                for w in [t.lg2[i].to_bits(), t.diff[i].to_bits()] {
                    h = (h ^ w as u64).wrapping_mul(0x100000001b3);
                }
            }
            assert_eq!(h, 0x50c83e34efe5f0a9, "{site:?}");
        }
    }
    #[test]
    fn flog2_fpow2_roundtrip_close() {
        for &x in &[0.001f32, 0.5, 1.0, 3.7, 1000.0] {
            assert!((fpow2(flog2(x)) / x - 1.0).abs() < 1e-4);
        }
        assert_eq!(flog2(0.0), -128.0);
        assert_eq!(fpow2(-200.0), 0.0);
    }
}

static WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

/// Set the process-wide worker count (`-cpu`), clamped to [1, available cores].
pub fn set_workers(n: usize) -> usize {
    let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let w = n.clamp(1, avail.max(1));
    WORKERS.store(w, std::sync::atomic::Ordering::Relaxed);
    w
}

/// The process-wide worker count.
pub fn workers() -> usize {
    WORKERS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Run `f(chunk_index, chunk)` over `data` split into contiguous chunks on up to
/// `workers()` scoped threads (no spinning: plain join). Each element is processed by
/// exactly one thread, so results never depend on the worker count.
pub fn par_chunks_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(data: &mut [T], min_chunk: usize, f: F) {
    let n = data.len();
    let w = workers().min(n.div_ceil(min_chunk.max(1))).max(1);
    if w == 1 {
        f(0, data);
        return;
    }
    let chunk = n.div_ceil(w);
    std::thread::scope(|sc| {
        for (k, c) in data.chunks_mut(chunk).enumerate() {
            let f = &f;
            sc.spawn(move || f(k * chunk, c));
        }
    });
}

/// `f(i)` for every `i < n` on up to `workers()` scoped threads with dynamic scheduling
/// (threads claim `grain` consecutive indices at a time from an atomic counter; no spinning).
/// Results come back in index order, so they never depend on the worker count.
pub fn par_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, grain: usize, f: F) -> Vec<T> {
    let grain = grain.max(1);
    let w = workers().min(n.div_ceil(grain)).max(1);
    if w == 1 {
        return (0..n).map(f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..w)
            .map(|_| {
                sc.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let s = next.fetch_add(grain, std::sync::atomic::Ordering::Relaxed);
                        if s >= n {
                            break;
                        }
                        for i in s..(s + grain).min(n) {
                            out.push((i, f(i)));
                        }
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker thread panicked")).collect()
    });
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for p in parts {
        for (i, v) in p {
            slots[i] = Some(v);
        }
    }
    slots.into_iter().map(|v| v.expect("par_map: index not produced")).collect()
}
