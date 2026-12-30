//! A tiny fork-join worker pool tuned for very short parallel sections
//! (a few microseconds), with deterministic chunk -> output mapping.
//!
//! Design:
//! * Jobs live on the forking thread's stack and are published in one of a
//!   few lock-free slots. Several jobs may be live at once: a chunk running
//!   on a worker may itself fork (e.g. three quartet topologies, each of which
//!   splits its alignment positions into chunks). Idle workers serve any live
//!   job.
//! * The forking thread (master) always participates, grabbing chunks from
//!   the job's atomic counter, so a job completes even if no worker ever gets
//!   CPU time (e.g. `taskset -c 0 ... -threads 8`): no livelock under
//!   cgroup/affinity oversubscription. The master only waits for chunks that
//!   another thread has already claimed and is executing.
//! * Lifetime: a worker announces itself in the slot's `inside` counter
//!   before loading the job pointer; the master clears the pointer and waits
//!   for `inside == 0` before its stack frame (the job) goes away.
//! * Workers spin briefly on an epoch counter, then park.
//! * Results never depend on which thread ran which chunk: callers write
//!   chunk outputs to disjoint slots and reduce them in chunk order.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, Thread};


struct Job<'a> {
    f: &'a (dyn Fn(usize) + Sync + 'a),
    n: usize,
    child_avail: usize,
    next: AtomicUsize,
    done: AtomicUsize,
}

impl Job<'_> {
    #[inline]
    fn work(&self) {
        let prev_avail = AVAIL.with(|c| c.replace(self.child_avail));
        loop {
            let c = self.next.fetch_add(1, Ordering::AcqRel);
            if c >= self.n {
                break;
            }
            (self.f)(c);
            self.done.fetch_add(1, Ordering::Release);
        }
        AVAIL.with(|c| c.set(prev_avail));
    }
}

const N_SLOTS: usize = 32;

#[repr(align(128))]
struct Slot {
    job: AtomicPtr<Job<'static>>,
    inside: AtomicUsize,
    owned: AtomicBool,
}

struct Shared {
    slots: Vec<Slot>,
    active_mask: AtomicU32,
    epoch: AtomicUsize,
    shutdown: AtomicBool,
    threads: OnceLock<Vec<Thread>>,
    sleeping: Vec<AtomicBool>,
}

impl Shared {
    /// Help with any live job; returns true if some work was attempted.
    #[inline]
    fn help(&self) -> bool {
        self.help_at(1)
    }

    /// As `help`, running the helped chunks at nesting depth `depth`.
    #[inline]
    fn help_at(&self, depth: u32) -> bool {
        let mut mask = self.active_mask.load(Ordering::Acquire);
        if mask == 0 {
            return false;
        }
        let mut any = false;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let s = &self.slots[idx];
            if s.job.load(Ordering::Relaxed).is_null() {
                continue;
            }
            s.inside.fetch_add(1, Ordering::SeqCst);
            let j = s.job.load(Ordering::SeqCst);
            if !j.is_null() {
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                let job = unsafe { &*j };
                if job.next.load(Ordering::Relaxed) < job.n {
                    let prev = DEPTH.with(|c| c.replace(depth));
                    job.work();
                    DEPTH.with(|c| c.set(prev));
                    any = true;
                }
            }
            s.inside.fetch_sub(1, Ordering::SeqCst);
        }
        any
    }
}

pub struct Pool {
    shared: Arc<Shared>,
    n_workers: usize,
}

thread_local! {
    /// Nesting depth of the job chunk this thread is executing.
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Thread budget available to this thread (0 = top-level, use pool.threads()).
    static AVAIL: Cell<usize> = const { Cell::new(0) };
}

/// Jobs forked from inside a job at this depth or deeper run serially.
const MAX_DEPTH: u32 = 2;
const SPIN_WORKER: u32 = 16_000;
const SPIN_MASTER: u32 = 16_000;

impl Pool {
    pub fn new(n_threads: usize) -> Pool {
        let n_workers = n_threads.saturating_sub(1);
        let shared = Arc::new(Shared {
            slots: (0..N_SLOTS)
                .map(|_| Slot {
                    job: AtomicPtr::new(std::ptr::null_mut()),
                    inside: AtomicUsize::new(0),
                    owned: AtomicBool::new(false),
                })
                .collect(),
            active_mask: AtomicU32::new(0),
            epoch: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            threads: OnceLock::new(),
            sleeping: (0..n_workers).map(|_| AtomicBool::new(false)).collect(),
        });
        let mut threads = Vec::with_capacity(n_workers);
        for w in 0..n_workers {
            let sh = shared.clone();
            let h = thread::Builder::new()
                .name(format!("ft-worker-{}", w))
                .spawn(move || worker_loop(sh, w))
                .expect("cannot spawn worker thread");
            threads.push(h.thread().clone());
        }
        let _ = shared.threads.set(threads);
        Pool { shared, n_workers }
    }

    pub fn threads(&self) -> usize {
        self.n_workers + 1
    }

    /// Run `f(chunk)` for chunk in 0..n_chunks, in parallel. Returns when all are done.
    pub fn run(&self, n_chunks: usize, f: &(dyn Fn(usize) + Sync)) {
        if n_chunks == 0 {
            return;
        }
        let depth = DEPTH.with(|c| c.get());
        let avail = {
            let a = AVAIL.with(|c| c.get());
            if a == 0 { self.threads() } else { a }
        };
        let sh = &*self.shared;
        let slot_idx = if self.n_workers == 0 || n_chunks == 1 || depth >= MAX_DEPTH || avail <= 1 {
            None
        } else {
            sh.slots.iter().enumerate().find_map(|(idx, s)| {
                if !s.owned.load(Ordering::Relaxed)
                    && s.owned.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok()
                {
                    Some(idx)
                } else {
                    None
                }
            })
        };
        let slot_idx = match slot_idx {
            Some(idx) => idx,
            None => {
                for c in 0..n_chunks {
                    f(c);
                }
                return;
            }
        };
        let slot = &sh.slots[slot_idx];
        let child_avail = (avail / n_chunks).max(1);
        let job = Job { f, n: n_chunks, child_avail, next: AtomicUsize::new(0), done: AtomicUsize::new(0) };
        // The job outlives every access: we clear the slot and wait for
        // `inside == 0` before returning.
        let jp = &job as *const Job as *mut Job<'static>;
        slot.job.store(jp, Ordering::SeqCst);
        sh.active_mask.fetch_or(1u32 << slot_idx, Ordering::Release);
        sh.epoch.fetch_add(1, Ordering::SeqCst);
        let threads = sh.threads.get();
        let mut want = (n_chunks - 1).min(self.n_workers);
        if let Some(threads) = threads {
            for w in 0..self.n_workers {
                if want == 0 {
                    break;
                }
                if sh.sleeping[w].load(Ordering::Relaxed) {
                    threads[w].unpark();
                    want -= 1;
                }
            }
        }
        DEPTH.with(|c| c.set(depth + 1));
        job.work();
        DEPTH.with(|c| c.set(depth));
        let mut spins = 0u32;
        while job.done.load(Ordering::Acquire) < n_chunks {
            /* our chunks are all claimed: help with chunks forked by the threads we wait on */
            if depth + 1 < MAX_DEPTH && sh.help_at(depth + 1) {
                spins = 0;
                continue;
            }
            if spins < SPIN_MASTER {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
                spins = SPIN_MASTER / 2;
            }
        }
        slot.job.store(std::ptr::null_mut(), Ordering::SeqCst);
        sh.active_mask.fetch_and(!(1u32 << slot_idx), Ordering::Release);
        while slot.inside.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
        slot.owned.store(false, Ordering::Release);
    }
}

fn worker_loop(sh: Arc<Shared>, w: usize) {
    let mut seen = sh.epoch.load(Ordering::Acquire);
    loop {
        if sh.help() {
            continue;
        }
        let mut spins = 0u32;
        loop {
            if sh.shutdown.load(Ordering::Relaxed) {
                return;
            }
            let e = sh.epoch.load(Ordering::Acquire);
            if e != seen {
                seen = e;
                break;
            }
            if spins < SPIN_WORKER {
                std::hint::spin_loop();
                spins += 1;
            } else {
                sh.sleeping[w].store(true, Ordering::SeqCst);
                if sh.epoch.load(Ordering::SeqCst) == seen {
                    thread::park_timeout(std::time::Duration::from_millis(20));
                }
                sh.sleeping[w].store(false, Ordering::Release);
                spins = SPIN_WORKER / 2;
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        if let Some(threads) = self.shared.threads.get() {
            for t in threads.iter() {
                t.unpark();
            }
        }
    }
}

static POOL: OnceLock<Pool> = OnceLock::new();

/// Initialise the global pool (idempotent; first call wins).
pub fn init_global(n_threads: usize) {
    let _ = POOL.get_or_init(|| Pool::new(n_threads.max(1)));
}

pub fn global() -> &'static Pool {
    POOL.get_or_init(|| Pool::new(1))
}

/// Number of threads in the global pool.
pub fn n_threads() -> usize {
    global().threads()
}

/// Number of threads still available for nested parallel work on this thread.
#[inline]
pub fn avail_threads() -> usize {
    let a = AVAIL.with(|c| c.get());
    if a == 0 { n_threads() } else { a }
}

/// Parallel for over `n_blocks` small blocks, grouped into about one task per
/// thread (fewer contended chunk claims than one task per block).
#[inline]
pub fn par_blocks(n_blocks: usize, f: &(dyn Fn(usize) + Sync)) {
    let p = global();
    let n_tasks = n_blocks.min(avail_threads());
    if n_tasks <= 1 {
        for b in 0..n_blocks {
            f(b);
        }
        return;
    }
    let per = (n_blocks + n_tasks - 1) / n_tasks;
    p.run(n_tasks, &|t| {
        for b in t * per..((t + 1) * per).min(n_blocks) {
            f(b);
        }
    });
}

/// Disjoint-slot pointer wrapper for parallel writes across chunks.
#[derive(Clone, Copy)]
pub struct SyncMut<T>(*mut T);
unsafe impl<T> Send for SyncMut<T> {}
unsafe impl<T> Sync for SyncMut<T> {}
impl<T> SyncMut<T> {
    #[inline(always)]
    pub fn new(p: *mut T) -> Self {
        SyncMut(p)
    }
    #[inline(always)]
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    pub unsafe fn at(&self, i: usize) -> *mut T {
        self.0.add(i)
    }
}

/// Convenience: parallel for over `n_chunks` chunks.
#[inline]
pub fn par_chunks(n_chunks: usize, f: &(dyn Fn(usize) + Sync)) {
    global().run(n_chunks, f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn runs_every_chunk_once() {
        let p = Pool::new(4);
        for n in [1usize, 2, 3, 7, 64, 1000] {
            let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            p.run(n, &|c| {
                hits[c].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn nested_jobs_complete() {
        let p = Pool::new(3);
        let total = AtomicU64::new(0);
        for _ in 0..200 {
            p.run(3, &|_| {
                p.run(8, &|_| {
                    p.run(2, &|_| {
                        total.fetch_add(1, Ordering::Relaxed);
                    });
                });
            });
        }
        assert_eq!(total.load(Ordering::Relaxed), 200 * 3 * 8 * 2);
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    #[test]
    #[ignore]
    fn fork_join_overhead() {
        for nt in [2usize, 4, 8] {
            let p = Pool::new(nt);
            let data: Vec<std::sync::atomic::AtomicU64> = (0..64).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
            let iters = 20000;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                p.run(8, &|c| {
                    let mut x = 0u64;
                    for i in 0..20000u64 {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(i);
                    }
                    data[c].fetch_add(x & 1, Ordering::Relaxed);
                });
            }
            let par = t0.elapsed().as_secs_f64() / iters as f64;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                for c in 0..8 {
                    let mut x = 0u64;
                    for i in 0..20000u64 {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(i);
                    }
                    data[c].fetch_add(x & 1, Ordering::Relaxed);
                }
            }
            let ser = t0.elapsed().as_secs_f64() / iters as f64;
            eprintln!("threads {} : parallel {:.2} us  serial {:.2} us", nt, par * 1e6, ser * 1e6);
        }
    }
}
