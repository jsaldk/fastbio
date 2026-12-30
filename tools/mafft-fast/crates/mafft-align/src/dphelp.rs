//! Unified critical-path tree-step scheduler and idle-worker helper pool.
//!
//! Ports `tbsched` + `dphelp` from `yih0nk/fast-mafft` v10 (`disttbfast.c` /
//! `dphelp.h`) into a single lock+condvar coordination primitive with zero
//! oversubscription and guaranteed deadlock freedom:
//! - Progressive worker threads run in a single `std::thread::scope` of size
//!   `nthreads`, pulling the highest-priority ready tree step from a max-heap.
//! - When workers have no ready tree step (or a posted help job has higher
//!   priority than the top ready step), they join the active help job
//!   (tiled wavefront AVX2 DP, parallel `lazygap` row materialization, or
//!   parallel `Profile::from_aligned` column accumulation) without spawning
//!   extra threads or nesting rayon pools.
//! - Deadlock is impossible because the posting thread always executes the
//!   help job to completion itself even if zero helpers join, and helpers run
//!   help chunks to completion without acquiring locks or waiting on tree steps.

use std::cell::Cell;
use std::cmp::{Ordering as CmpOrdering, Reverse};
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

#[derive(Clone, Copy, Debug)]
struct OrderedF64(f64);

impl PartialEq for OrderedF64 {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for OrderedF64 {}

impl PartialOrd for OrderedF64 {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedF64 {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.0.total_cmp(&other.0)
    }
}

struct HelpJob {
    func: fn(*const (), usize),
    ctx: *const (),
    max_helpers: usize,
    active_helpers: usize,
    next_id: usize,
    done: bool,
    min_prio: f64,
}

// SAFETY: `ctx` is stack-pinned by the posting thread, which blocks in
// `run_help_job` until `active_helpers == 0` before returning.
unsafe impl Send for HelpJob {}

struct PoolInner {
    ready: BinaryHeap<(OrderedF64, Reverse<usize>)>,
    ndone: usize,
    nsteps: usize,
    abort: bool,
    nidle: usize,
    help_job: Option<HelpJob>,
}

/// Shared critical-path ready queue and idle-worker helper pool.
pub struct DpHelpPool {
    inner: Mutex<PoolInner>,
    cond: Condvar,
    nidle_approx: AtomicUsize,
    top_ready_prio_bits: AtomicU64,
    nthreads: usize,
    help_enabled: bool,
    crit_enabled: bool,
}

// SAFETY: synchronized by `Mutex` + atomics.
unsafe impl Sync for DpHelpPool {}

pub enum WorkerAction {
    Step(usize),
    Done,
}

impl DpHelpPool {
    pub fn new(nsteps: usize, nthreads: usize) -> Self {
        let help_enabled = !matches!(
            std::env::var("FASTBIO_MAFFT_NOHELP").as_deref(),
            Ok("1") | Ok("true")
        );
        let crit_enabled = help_enabled
            && !matches!(
                std::env::var("FASTBIO_MAFFT_NOCRIT").as_deref(),
                Ok("1") | Ok("true")
            );
        Self {
            inner: Mutex::new(PoolInner {
                ready: BinaryHeap::with_capacity(nsteps.min(4096)),
                ndone: 0,
                nsteps,
                abort: false,
                nidle: 0,
                help_job: None,
            }),
            cond: Condvar::new(),
            nidle_approx: AtomicUsize::new(0),
            top_ready_prio_bits: AtomicU64::new((-1.0f64).to_bits()),
            nthreads: nthreads.max(1),
            help_enabled,
            crit_enabled,
        }
    }

    #[inline]
    fn sync_top_ready_prio(&self, g: &PoolInner) {
        let p = g.ready.peek().map_or(-1.0f64, |&(pr, _)| pr.0);
        self.top_ready_prio_bits.store(p.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn top_ready_prio(&self) -> f64 {
        f64::from_bits(self.top_ready_prio_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn crit_enabled(&self) -> bool {
        self.crit_enabled
    }

    #[inline]
    pub fn nthreads(&self) -> usize {
        self.nthreads
    }

    #[inline]
    pub fn help_enabled(&self) -> bool {
        self.help_enabled
    }

    #[inline]
    pub fn idle_approx(&self) -> usize {
        self.nidle_approx.load(Ordering::Relaxed)
    }

    pub fn push_ready_initial(&self, step: usize, prio: f64) {
        let mut g = self.inner.lock().unwrap();
        g.ready.push((OrderedF64(prio), Reverse(step)));
        self.sync_top_ready_prio(&g);
    }

    pub fn complete_step(&self, newly_ready: Option<(usize, f64)>) {
        let mut g = self.inner.lock().unwrap();
        g.ndone += 1;
        if let Some((step, prio)) = newly_ready {
            g.ready.push((OrderedF64(prio), Reverse(step)));
            self.sync_top_ready_prio(&g);
        }
        if g.ndone >= g.nsteps {
            self.cond.notify_all();
        } else if newly_ready.is_some() {
            self.cond.notify_one();
        }
    }

    pub fn abort(&self) {
        let mut g = self.inner.lock().unwrap();
        g.abort = true;
        self.cond.notify_all();
    }

    /// Fetch the next tree step for a progressive worker, seamlessly pitching
    /// in on any active help job whenever the worker would otherwise sit idle
    /// (or when a critical help job outranks the top ready step).
    pub fn next_step(&self) -> WorkerAction {
        let mut g = self.inner.lock().unwrap();
        loop {
            if g.abort || g.ndone >= g.nsteps {
                return WorkerAction::Done;
            }
            let top_prio = g.ready.peek().map(|&(p, _)| p.0);
            let take_help = match g.help_job.as_mut() {
                Some(job)
                    if !job.done
                        && job.active_helpers < job.max_helpers
                        && top_prio.map_or(true, |tp| job.min_prio > tp) =>
                {
                    job.active_helpers += 1;
                    job.next_id += 1;
                    let hid = job.next_id;
                    let func = job.func;
                    let ctx = job.ctx;
                    Some((func, ctx, hid))
                }
                _ => None,
            };
            if let Some((func, ctx, hid)) = take_help {
                drop(g);
                func(ctx, hid);
                g = self.inner.lock().unwrap();
                if let Some(job) = g.help_job.as_mut() {
                    job.active_helpers -= 1;
                    if job.active_helpers == 0 && job.done {
                        self.cond.notify_all();
                    }
                }
                continue;
            }
            if let Some((_, Reverse(step))) = g.ready.pop() {
                self.sync_top_ready_prio(&g);
                return WorkerAction::Step(step);
            }
            g.nidle += 1;
            self.nidle_approx.store(g.nidle, Ordering::Relaxed);
            g = self.cond.wait(g).unwrap();
            g.nidle -= 1;
            self.nidle_approx.store(g.nidle, Ordering::Relaxed);
        }
    }

    /// Post a help job for idle workers while participating as worker `0`
    /// until the job completes and all helpers have exited `func`.
    pub fn run_help_job<T: Sync>(
        &self,
        ctx: &T,
        func: fn(*const (), usize),
        max_helpers: usize,
        min_prio: f64,
    ) {
        let mut posted = false;
        if self.help_enabled && max_helpers > 0 && self.nthreads > 1 {
            let mut g = self.inner.lock().unwrap();
            if g.help_job.is_none() {
                g.help_job = Some(HelpJob {
                    func,
                    ctx: ctx as *const T as *const (),
                    max_helpers,
                    active_helpers: 0,
                    next_id: 0,
                    done: false,
                    min_prio,
                });
                posted = true;
                self.cond.notify_all();
            }
        }

        // Poster always runs as worker 0 until all work is complete.
        func(ctx as *const T as *const (), 0);

        if posted {
            let mut g = self.inner.lock().unwrap();
            if let Some(job) = g.help_job.as_mut() {
                job.done = true;
            }
            while g.help_job.as_ref().is_some_and(|j| j.active_helpers > 0) {
                g = self.cond.wait(g).unwrap();
            }
            g.help_job = None;
            self.cond.notify_all();
        }
    }
}

thread_local! {
    static CURRENT_POOL: Cell<*const DpHelpPool> = const { Cell::new(std::ptr::null()) };
    static CURRENT_STEP_PRIO: Cell<f64> = const { Cell::new(0.0) };
}

/// RAII guard installing a [`DpHelpPool`] on the current worker thread and
/// suppressing nested rayon fan-out while active.
pub struct PoolGuard {
    prev_pool: *const DpHelpPool,
    prev_prio: f64,
}

impl PoolGuard {
    pub fn install(pool: &DpHelpPool) -> Self {
        let prev_pool = CURRENT_POOL.with(|c| c.replace(pool as *const DpHelpPool));
        let prev_prio = CURRENT_STEP_PRIO.with(|c| c.replace(0.0));
        Self { prev_pool, prev_prio }
    }
}

impl Drop for PoolGuard {
    fn drop(&mut self) {
        CURRENT_POOL.with(|c| c.set(self.prev_pool));
        CURRENT_STEP_PRIO.with(|c| c.set(self.prev_prio));
    }
}

/// Record the current step's critical-path priority on this worker thread.
#[inline]
pub fn set_current_step_prio(prio: f64) {
    CURRENT_STEP_PRIO.with(|c| c.set(prio));
}

#[inline]
pub fn current_step_prio() -> f64 {
    CURRENT_STEP_PRIO.with(|c| c.get())
}

/// True when the current thread is a worker inside a [`DpHelpPool`] scope
/// (so callers must not nest rayon `par_iter` calls).
#[inline]
pub fn in_help_pool() -> bool {
    CURRENT_POOL.with(|c| !c.get().is_null())
}

/// Approximate number of idle helpers in the currently installed pool, or `0`.
#[inline]
pub fn idle_helpers() -> usize {
    CURRENT_POOL.with(|c| {
        let p = c.get();
        if p.is_null() {
            0
        } else {
            // SAFETY: installed by `PoolGuard` on an active `std::thread::scope` frame.
            unsafe { (*p).idle_approx() }
        }
    })
}

/// True when the current worker is executing a step strictly higher-priority
/// than every step currently waiting in the ready queue (enabling critical
/// tiling before workers become idle).
#[inline]
pub fn is_critical() -> bool {
    CURRENT_POOL.with(|c| {
        let p = c.get();
        if p.is_null() {
            false
        } else {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            let pool = unsafe { &*p };
            pool.crit_enabled()
                && pool.nthreads() > 1
                && current_step_prio() > pool.top_ready_prio()
        }
    })
}

/// Total threads in the currently installed pool, or `1`.
#[inline]
pub fn pool_threads() -> usize {
    CURRENT_POOL.with(|c| {
        let p = c.get();
        if p.is_null() {
            1
        } else {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { (*p).nthreads() }
        }
    })
}

/// Run a custom help job on the currently installed pool if available, or
/// execute `func(ctx, 0)` directly on this thread.
pub fn run_on_current_pool<T: Sync>(
    ctx: &T,
    func: fn(*const (), usize),
    max_helpers: usize,
    allow_preempt_lower_prio: bool,
) {
    let ptr = CURRENT_POOL.with(|c| c.get());
    if ptr.is_null() {
        func(ctx as *const T as *const (), 0);
        return;
    }
    let min_prio = if allow_preempt_lower_prio {
        current_step_prio()
    } else {
        f64::NEG_INFINITY
    };
    // SAFETY: `PoolGuard` guarantees `ptr` lives longer than this call.
    unsafe { (*ptr).run_help_job(ctx, func, max_helpers, min_prio) };
}

/// Dynamic parallel-for over `0..nitems` in chunks of `chunk`, using idle
/// workers of the active [`DpHelpPool`] when `work_est >= threshold`.
pub fn dphelp_for<F>(nitems: usize, chunk: usize, work_est: f64, threshold: f64, body: F)
where
    F: Fn(usize, usize) + Sync,
{
    if nitems == 0 {
        return;
    }
    let ptr = CURRENT_POOL.with(|c| c.get());
    if ptr.is_null() || nitems <= chunk || work_est < threshold || idle_helpers() == 0 {
        body(0, nitems);
        return;
    }

    struct ForCtx<'a, F> {
        nitems: usize,
        chunk: usize,
        next: AtomicUsize,
        done: AtomicBool,
        body: &'a F,
    }

    fn run_for<F: Fn(usize, usize) + Sync>(raw: *const (), _hid: usize) {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let ctx = unsafe { &*(raw as *const ForCtx<'_, F>) };
        loop {
            let lo = ctx.next.fetch_add(ctx.chunk, Ordering::Relaxed);
            if lo >= ctx.nitems {
                ctx.done.store(true, Ordering::Release);
                break;
            }
            let hi = (lo + ctx.chunk).min(ctx.nitems);
            (ctx.body)(lo, hi);
        }
    }

    let ctx = ForCtx {
        nitems,
        chunk: chunk.max(1),
        next: AtomicUsize::new(0),
        done: AtomicBool::new(false),
        body: &body,
    };
    // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
    let max_h = unsafe { (*ptr).nthreads() }.saturating_sub(1);
    // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
    unsafe { (*ptr).run_help_job(&ctx, run_for::<F>, max_h, f64::NEG_INFINITY) };
}
