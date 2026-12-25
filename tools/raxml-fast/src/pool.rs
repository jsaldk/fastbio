//! Std-only zero-allocation scoped thread pool with condvar synchronization
//! (zero heap allocations per dispatch, zero busy-spinning -> safe under `taskset -c 0 -T 8`).

use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

struct JobSlot {
    gen: usize,
    shutdown: bool,
    n_tasks: usize,
    n_chunks: usize,
    fn_ptr: usize,
    ctx_ptr: usize,
    done_count: usize,
}

pub struct ThreadPool {
    n_threads: usize,
    shared: Arc<(Mutex<JobSlot>, Condvar, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    pub fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.max(1);
        let shared = Arc::new((
            Mutex::new(JobSlot {
                gen: 0,
                shutdown: false,
                n_tasks: 0,
                n_chunks: 0,
                fn_ptr: 0,
                ctx_ptr: 0,
                done_count: 0,
            }),
            Condvar::new(), // worker wakeup
            Condvar::new(), // caller completion
        ));
        let mut workers = Vec::new();
        if n_threads > 1 {
            // Spawn `n_threads - 1` background workers; main thread executes chunk 0 itself!
            for worker_id in 1..n_threads {
                let s = Arc::clone(&shared);
                let h = thread::spawn(move || {
                    let mut last_gen = 0usize;
                    loop {
                        let (n_tasks, n_chunks, fn_ptr, ctx_ptr) = {
                            let (lock, cv_work, _) = &*s;
                            let mut st = lock.lock().unwrap();
                            while st.gen == last_gen && !st.shutdown {
                                st = cv_work.wait(st).unwrap();
                            }
                            if st.shutdown {
                                return;
                            }
                            last_gen = st.gen;
                            (st.n_tasks, st.n_chunks, st.fn_ptr, st.ctx_ptr)
                        };

                        if worker_id < n_chunks {
                            let start = (worker_id * n_tasks) / n_chunks;
                            let end = ((worker_id + 1) * n_tasks) / n_chunks;
                            let call: fn(usize, usize, usize) =
                                unsafe { std::mem::transmute(fn_ptr) };
                            call(ctx_ptr, start, end);

                            let (lock, _, cv_done) = &*s;
                            let mut st = lock.lock().unwrap();
                            st.done_count += 1;
                            if st.done_count == n_chunks - 1 {
                                cv_done.notify_one();
                            }
                        }
                    }
                });
                workers.push(h);
            }
        }
        Self {
            n_threads,
            shared,
            workers,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Execute `f(idx)` for `idx in 0..n_tasks` in parallel with ZERO heap allocations.
    /// Caps active workers by `min_per_thread` so tiny dispatches never wake idle workers.
    #[inline]
    pub fn run_indexed<F>(&self, n_tasks: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        self.run_indexed_min(n_tasks, 1, f);
    }

    /// Execute `f(idx)` for `idx in 0..n_tasks` using at most `n_tasks / min_per_thread` threads.
    /// Caller thread executes chunk 0 while `n_chunks - 1` workers run chunks `1..n_chunks`.
    pub fn run_indexed_min<F>(&self, n_tasks: usize, min_per_thread: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if n_tasks == 0 {
            return;
        }
        let min_pt = min_per_thread.max(1);
        let max_chunks = (n_tasks / min_pt).max(1);
        let n_chunks = self.n_threads.min(n_tasks).min(max_chunks);
        if n_chunks <= 1 {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }

        fn trampoline<F: Fn(usize) + Sync>(ctx_ptr: usize, start: usize, end: usize) {
            let f = unsafe { &*(ctx_ptr as *const F) };
            for i in start..end {
                f(i);
            }
        }

        let fn_ptr = trampoline::<F> as *const () as usize;
        let ctx_ptr = (&f as *const F) as usize;

        {
            let (lock, cv_work, _) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.n_tasks = n_tasks;
            st.n_chunks = n_chunks;
            st.fn_ptr = fn_ptr;
            st.ctx_ptr = ctx_ptr;
            st.done_count = 0;
            st.gen = st.gen.wrapping_add(1);
            cv_work.notify_all();
        }

        // Main thread runs chunk 0 directly
        let end0 = n_tasks / n_chunks;
        for i in 0..end0 {
            f(i);
        }

        // Wait for remaining `n_chunks - 1` workers via condvar
        let (lock, _, cv_done) = &*self.shared;
        let mut st = lock.lock().unwrap();
        while st.done_count < n_chunks - 1 {
            st = cv_done.wait(st).unwrap();
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        {
            let (lock, cv_work, _) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            cv_work.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
