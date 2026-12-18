//! Runtime acceleration layer: CPU feature dispatch, worker threads, optional CUDA.
use crate::cli::Device;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static FAST: AtomicBool = AtomicBool::new(true);

/// Use the accelerated kernels (default). FT_REFERENCE=1 selects the plain scalar port.
#[inline(always)]
pub fn fast_paths() -> bool {
    FAST.load(Ordering::Relaxed)
}

/// Select accelerated (true) or reference scalar (false) paths (tests/debug).
pub fn set_fast_paths(on: bool) {
    FAST.store(on, Ordering::Relaxed);
}

#[derive(Debug)]
pub struct AccelState {
    pub device: Device,
    pub threads: usize,
}

static STATE: OnceLock<AccelState> = OnceLock::new();

pub fn init(device: Device, threads: usize) {
    if std::env::var("FT_REFERENCE").map(|v| v == "1").unwrap_or(false) {
        FAST.store(false, Ordering::Relaxed);
    }
    let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let eff = threads.max(1).min(avail);
    crate::pool::init_global(eff);
    crate::gpu::init(device);
    let _ = STATE.set(AccelState { device, threads: eff });
}

pub fn info_string() -> String {
    let s = STATE.get();
    format!("fasttree-fast {}: device={:?} threads={}\ncpu simd: {}\n{}", env!("CARGO_PKG_VERSION"),
            s.map(|x| x.device), s.map(|x| x.threads).unwrap_or(1),
            crate::kernels::simd_name(crate::kernels::simd_level()), crate::gpu::info_string())
}
