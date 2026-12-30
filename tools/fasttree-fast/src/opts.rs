//! Global options (the C global variables of FastTree.c) and operation counters.
//!
//! Options are set once by the CLI before any tree building and are then
//! read-only. `opts()` is a single atomic pointer load so it is cheap enough
//! to call from inner loops (hot loops should still hoist it).

use std::sync::atomic::{AtomicI64, AtomicPtr, Ordering};

#[derive(Clone, Debug)]
pub struct Opts {
    pub verbose: i32,
    pub show_progress: bool,
    pub slow: bool,
    pub fastest: bool,
    pub use_top_hits_2nd: bool,
    pub bionj: bool,
    pub tophits_mult: f64,
    pub tophits_close: f64,
    pub topvisible_mult: f64,
    pub tophits_refresh: f64,
    pub tophits2_mult: f64,
    pub tophits2_safety: i32,
    pub tophits2_refresh: f64,
    pub stale_out_limit: f64,
    pub f_reset_out_profile: f64,
    pub n_reset_out_profile: i32,
    /// 20 if protein, 4 if nucleotide
    pub n_codes: usize,
    pub use_matrix: bool,
    pub logdist: bool,
    pub pseudo_weight: f64,
    pub constraint_weight: f64,
    pub me_min_delta: f64,
    pub fast_nni: bool,
    pub gamma_log_lk: bool,
    pub ml_accuracy: i32,
    pub close_log_lk_limit: f64,
    pub tree_log_lk_delta: f64,
    pub exact_ml: bool,
    pub approx_ml_minf: f64,
    pub approx_ml_minratio: f64,
    pub approx_ml_near_t: f64,
    /// "ARNDCQEGHILKMFPSTWYV" or "ACGT"
    pub codes_string: &'static [u8],
    /// Worker threads for the accelerated kernels (1 = fully serial)
    pub threads: usize,
}

pub const CODES_STRING_AA: &[u8] = b"ARNDCQEGHILKMFPSTWYV";
pub const CODES_STRING_NT: &[u8] = b"ACGT";

impl Default for Opts {
    fn default() -> Self {
        Opts {
            verbose: 1,
            show_progress: true,
            slow: false,
            fastest: false,
            use_top_hits_2nd: false,
            bionj: false,
            tophits_mult: 1.0,
            tophits_close: -1.0,
            topvisible_mult: 1.5,
            tophits_refresh: 0.8,
            tophits2_mult: 1.0,
            tophits2_safety: 3,
            tophits2_refresh: 0.6,
            stale_out_limit: 0.01,
            f_reset_out_profile: 0.02,
            n_reset_out_profile: 200,
            n_codes: 20,
            use_matrix: true,
            logdist: true,
            pseudo_weight: 0.0,
            constraint_weight: 100.0,
            me_min_delta: 1.0e-4,
            fast_nni: true,
            gamma_log_lk: false,
            ml_accuracy: 1,
            close_log_lk_limit: 5.0,
            tree_log_lk_delta: 0.1,
            exact_ml: true,
            approx_ml_minf: 0.95,
            approx_ml_minratio: 2.0 / 3.0,
            approx_ml_near_t: 0.2,
            codes_string: CODES_STRING_AA,
            threads: 1,
        }
    }
}

static OPTS: AtomicPtr<Opts> = AtomicPtr::new(std::ptr::null_mut());

/// Read the global options (defaults if never set).
#[inline]
pub fn opts() -> &'static Opts {
    let p = OPTS.load(Ordering::Acquire);
    if !p.is_null() {
        // SAFETY: pointers stored in OPTS come from Box::leak and are never freed.
        return unsafe { &*p };
    }
    set_opts(Opts::default());
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe { &*OPTS.load(Ordering::Acquire) }
}

/// Install a new global option set (leaks the previous one; called once per run).
pub fn set_opts(o: Opts) {
    let b = Box::leak(Box::new(o));
    OPTS.store(b as *mut Opts, Ordering::Release);
}

/// Tests that install global options serialise on this lock.
#[cfg(test)]
pub fn test_guard() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

/// Operation counters (only reported with -verbose 2 or in the log file).
pub mod counters {
    use super::*;
    macro_rules! counters {
        ($($name:ident),*) => {
            $(pub static $name: AtomicI64 = AtomicI64::new(0);)*
            pub fn reset_all() { $($name.store(0, Ordering::Relaxed);)* }
        };
    }
    counters!(
        PROFILE_OPS, OUTPROFILE_OPS, SEQ_OPS, PROFILE_AVG_OPS, N_HILL_BETTER, N_CLOSE_USED,
        N_CLOSE2_USED, N_REFRESH_TOP_HITS, N_VISIBLE_UPDATE, N_NNI, N_SPR, N_ML_NNI,
        N_SUBOPTIMAL_SPLITS, N_SUBOPTIMAL_CONSTRAINED, N_CONSTRAINT_VIOLATIONS,
        N_PROFILE_FREQ_ALLOC, N_PROFILE_FREQ_AVOID, N_LK_COMPUTE, N_POSTERIOR_COMPUTE,
        N_AA_POSTERIOR_EXACT, N_AA_POSTERIOR_ROUGH, N_STAR_TESTS
    );
    /// Pending increments of a speculative computation (see `capture`).
    pub type Deltas = Vec<(&'static AtomicI64, i64)>;

    thread_local! {
        static CAPTURE: std::cell::Cell<*mut Deltas> = const { std::cell::Cell::new(std::ptr::null_mut()) };
    }

    #[inline]
    pub fn inc(c: &'static AtomicI64) {
        add(c, 1)
    }
    #[inline]
    pub fn add(c: &'static AtomicI64, v: i64) {
        let p = CAPTURE.with(|x| x.get());
        if p.is_null() {
            c.fetch_add(v, Ordering::Relaxed);
        } else {
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe { (*p).push((c, v)) };
        }
    }
    /// Run `f` on this thread with its counter increments held back; the caller
    /// commits them (if the speculative result is used) with `commit`.
    pub fn capture<R>(f: impl FnOnce() -> R) -> (R, Deltas) {
        let mut d: Deltas = Vec::new();
        let prev = CAPTURE.with(|x| x.replace(&mut d as *mut Deltas));
        let r = f();
        CAPTURE.with(|x| x.set(prev));
        (r, d)
    }
    pub fn commit(d: Deltas) {
        for (c, v) in d {
            add(c, v);
        }
    }
    #[inline]
    pub fn get(c: &AtomicI64) -> i64 {
        c.load(Ordering::Relaxed)
    }
}
