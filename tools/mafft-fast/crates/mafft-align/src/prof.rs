//! Lightweight phase profiler (enabled by `MAFFT_FAST_PROFILE`).
//! Accumulates wall-nanoseconds per phase across all threads.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

pub const NPHASE: usize = 12;
pub const NAMES: [&str; NPHASE] = [
    "refine.split_score", "refine.impmatch_diag", "refine.profiles", "refine.segments",
    "refine.imp_matrix", "refine.dp", "refine.rows", "refine.other",
    "pair.dp", "pair.regions", "prog.merge", "misc",
];
static ACC: [AtomicU64; NPHASE] = [const { AtomicU64::new(0) }; NPHASE];
static CNT: [AtomicU64; NPHASE] = [const { AtomicU64::new(0) }; NPHASE];

#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MAFFT_FAST_PROFILE").is_some())
}

pub struct Span { phase: usize, t: Option<std::time::Instant> }
#[inline]
pub fn span(phase: usize) -> Span {
    Span { phase, t: if enabled() { Some(std::time::Instant::now()) } else { None } }
}
impl Drop for Span {
    fn drop(&mut self) {
        if let Some(t) = self.t {
            ACC[self.phase].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            CNT[self.phase].fetch_add(1, Ordering::Relaxed);
        }
    }
}
pub fn report() {
    if !enabled() { return; }
    for i in 0..NPHASE {
        let ns = ACC[i].load(Ordering::Relaxed);
        if ns > 0 {
            eprintln!("[mafft-fast profile]   {:<22} {:>9.3}s  calls={}", NAMES[i], ns as f64 * 1e-9, CNT[i].load(Ordering::Relaxed));
        }
    }
}
