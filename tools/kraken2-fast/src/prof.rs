//! Opt-in stage timers (`KRAKEN2_FAST_PROFILE=1`): cumulative nanoseconds per
//! pipeline stage, summed over all threads and printed at exit.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

pub const STAGES: [&str; 12] = [
    "read", "parse", "scan", "probe", "assemble", "post+format", "write", "probe_kernel", "gpu_wait", "gpu_pack", "gpu_call",
    "gpu_unpack",
];
pub const READ: usize = 0;
pub const PARSE: usize = 1;
pub const SCAN: usize = 2;
pub const PROBE: usize = 3;
pub const ASSEMBLE: usize = 4;
pub const POST: usize = 5;
pub const WRITE: usize = 6;
pub const PROBE_KERNEL: usize = 7;
pub const GPU_WAIT: usize = 8;
pub const GPU_PACK: usize = 9;
pub const GPU_CALL: usize = 10;
pub const GPU_UNPACK: usize = 11;

static TOTALS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static ON: OnceLock<bool> = OnceLock::new();
static PRINTED: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn enabled() -> bool {
    *ON.get_or_init(|| std::env::var_os("KRAKEN2_FAST_PROFILE").is_some())
}

pub struct Timer(Option<Instant>);

#[inline]
pub fn start() -> Timer {
    Timer(if enabled() { Some(Instant::now()) } else { None })
}

impl Timer {
    #[inline]
    pub fn stop(self, stage: usize) {
        if let Some(t) = self.0 {
            TOTALS[stage].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

pub fn report() {
    if !enabled() || PRINTED.swap(true, Ordering::Relaxed) {
        return;
    }
    let mut s = String::from("kraken2-fast profile (thread-seconds):");
    for (i, n) in STAGES.iter().enumerate() {
        s.push_str(&format!(" {}={:.3}", n, TOTALS[i].load(Ordering::Relaxed) as f64 / 1e9));
    }
    eprintln!("{}", s);
}
