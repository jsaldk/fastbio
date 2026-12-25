//! Zero-dependency low-latency adaptive-spin persistent worker thread pool.
//! Uses atomic generation dispatch with a short spin (~5 us) before sleeping on Condvar:
//! - Eliminates futex wakeup overhead during tight inner sweeps (10x+ 16-core scaling)
//! - Never livelocks under cgroup oversubscription (`taskset -c 0 -nt 8`)

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type JobFn = fn(*const (), usize, usize);

struct PoolInner {
    generation: AtomicU64,
    shutdown: AtomicBool,
    active_workers: AtomicUsize,
    total_items: AtomicUsize,
    done_workers: AtomicUsize,
    job_ctx: AtomicUsize,
    job_fn: AtomicUsize,
    sleepers: AtomicUsize,
    mu: Mutex<()>,
    cv_start: Condvar,
    cv_done: Condvar,
}

pub struct ThreadPool {
    n_threads: usize,
    inner: Arc<PoolInner>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    pub fn new(n_threads: usize) -> Self {
        let n = n_threads.max(1);
        let inner = Arc::new(PoolInner {
            generation: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            active_workers: AtomicUsize::new(1),
            total_items: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(0),
            job_ctx: AtomicUsize::new(0),
            job_fn: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            mu: Mutex::new(()),
            cv_start: Condvar::new(),
            cv_done: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(n.saturating_sub(1));
        for tid in 1..n {
            let sh = Arc::clone(&inner);
            workers.push(thread::spawn(move || {
                let mut seen_gen = 0u64;
                loop {
                    // Brief adaptive spin before parking on Condvar
                    let mut spins = 0u32;
                    let mut cur_gen = sh.generation.load(Ordering::Acquire);
                    while cur_gen == seen_gen {
                        if sh.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        if spins < 1024 {
                            spins += 1;
                            std::hint::spin_loop();
                        } else {
                            let guard = sh.mu.lock().unwrap();
                            sh.sleepers.fetch_add(1, Ordering::AcqRel);
                            cur_gen = sh.generation.load(Ordering::Acquire);
                            if cur_gen == seen_gen && !sh.shutdown.load(Ordering::Acquire) {
                                drop(sh.cv_start.wait(guard).unwrap());
                            }
                            sh.sleepers.fetch_sub(1, Ordering::AcqRel);
                            spins = 0;
                        }
                        cur_gen = sh.generation.load(Ordering::Acquire);
                    }
                    seen_gen = cur_gen;

                    let nw = sh.active_workers.load(Ordering::Relaxed);
                    if tid < nw {
                        let total = sh.total_items.load(Ordering::Relaxed);
                        let chunk = (total + nw - 1) / nw;
                        let s0 = tid * chunk;
                        let s1 = ((tid + 1) * chunk).min(total);
                        if s0 < s1 {
                            let fn_addr = sh.job_fn.load(Ordering::Relaxed);
                            let ctx_addr = sh.job_ctx.load(Ordering::Relaxed);
                            let func: JobFn = unsafe { std::mem::transmute(fn_addr) };
                            func(ctx_addr as *const (), s0, s1);
                        }
                        let prev = sh.done_workers.fetch_add(1, Ordering::AcqRel);
                        if prev + 2 >= nw {
                            let _g = sh.mu.lock().unwrap();
                            sh.cv_done.notify_one();
                        }
                    }
                }
            }));
        }

        Self {
            n_threads: n,
            inner,
            workers,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    pub fn parallel_for<T: Sync>(
        &self,
        total_items: usize,
        min_per_thread: usize,
        ctx: &T,
        func: fn(&T, usize, usize),
    ) {
        if total_items == 0 {
            return;
        }
        let max_nw = (total_items + min_per_thread.max(1) - 1) / min_per_thread.max(1);
        let nw = self.n_threads.min(max_nw).max(1);
        if nw <= 1 {
            func(ctx, 0, total_items);
            return;
        }

        fn trampoline<T>(ptr: *const (), s0: usize, s1: usize) {
            unsafe {
                let pair = &*(ptr as *const (*const T, fn(&T, usize, usize)));
                (pair.1)(&*pair.0, s0, s1);
            }
        }

        let pair: (*const T, fn(&T, usize, usize)) = (ctx as *const T, func);
        let pair_addr = (&pair as *const (*const T, fn(&T, usize, usize))) as usize;
        let fn_addr = trampoline::<T> as JobFn as usize;

        self.inner.job_fn.store(fn_addr, Ordering::Relaxed);
        self.inner.job_ctx.store(pair_addr, Ordering::Relaxed);
        self.inner.total_items.store(total_items, Ordering::Relaxed);
        self.inner.active_workers.store(nw, Ordering::Relaxed);
        self.inner.done_workers.store(0, Ordering::Relaxed);
        self.inner.generation.fetch_add(1, Ordering::Release);

        if self.inner.sleepers.load(Ordering::Acquire) > 0 {
            let _g = self.inner.mu.lock().unwrap();
            self.inner.cv_start.notify_all();
        }

        // Main thread runs chunk 0
        let chunk = (total_items + nw - 1) / nw;
        let s1 = chunk.min(total_items);
        if s1 > 0 {
            func(ctx, 0, s1);
        }

        // Brief spin then Condvar wait for remaining nw - 1 workers
        let target = nw - 1;
        let mut spins = 0u32;
        while self.inner.done_workers.load(Ordering::Acquire) < target {
            if spins < 1024 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                let guard = self.inner.mu.lock().unwrap();
                if self.inner.done_workers.load(Ordering::Acquire) < target {
                    drop(self.inner.cv_done.wait(guard).unwrap());
                }
                spins = 0;
            }
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Release);
        {
            let _g = self.inner.mu.lock().unwrap();
            self.inner.cv_start.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
