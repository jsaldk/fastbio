//! Optional stage profiler (BWAMEM_FAST_PROF=1). Near-zero cost when disabled.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub static ON: AtomicBool = AtomicBool::new(false);
pub const NAMES: [&str; 10] = ["smem", "sal", "chain", "flt", "extend", "dedup", "matesw", "cigar", "sam", "other"];
pub static NS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

pub fn init() {
    if std::env::var("BWAMEM_FAST_PROF").map(|v| v == "1").unwrap_or(false) {
        ON.store(true, Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

pub struct Timer(u64, usize);

#[inline(always)]
fn tsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}
impl Timer {
    #[inline(always)]
    pub fn new(stage: usize) -> Timer {
        Timer(if on() { tsc() } else { 0 }, stage)
    }
}
impl Drop for Timer {
    #[inline(always)]
    fn drop(&mut self) {
        if self.0 != 0 {
            NS[self.1].fetch_add(tsc() - self.0, Ordering::Relaxed);
        }
    }
}

/// Event counters (profiling only): 0 batched jobs, 1 memo misses, 2 batched cells, 3 real rescue calls.
pub static CNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[inline(always)]
pub fn count(i: usize, v: u64) {
    if on() {
        CNT[i].fetch_add(v, Ordering::Relaxed);
    }
}

pub fn report() {
    if !on() {
        return;
    }
    let c: Vec<u64> = CNT.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    eprintln!("[prof] mate rescue: batched {} misses {} cells {} real {}", c[0], c[1], c[2], c[3]);
    let tot: u64 = NS.iter().map(|x| x.load(Ordering::Relaxed)).sum();
    for (i, n) in NAMES.iter().enumerate() {
        let v = NS[i].load(Ordering::Relaxed);
        eprintln!("[prof] {:8} {:10.3} Gcycles {:5.1}%", n, v as f64 * 1e-9, 100.0 * v as f64 / tot.max(1) as f64);
    }
}
