//! Cgroup-aware parallel_for using std::thread::scope + atomic work stealing.
//! Always clamps worker count to std::thread::available_parallelism() so
//! `taskset -c 0 muscle-fast -threads 8 ...` never oversubscribes or livelocks.

use std::sync::atomic::{AtomicUsize, Ordering};

pub fn effective_threads(requested: usize) -> usize {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let req = if requested == 0 { avail } else { requested };
    req.min(avail).max(1)
}

pub fn parallel_for_chunks<F>(total: usize, chunk: usize, threads: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    parallel_for_chunks_with_init(total, chunk, threads, || (), |_, lo, hi| f(lo, hi));
}

pub fn parallel_for_chunks_with_init<S, Init, F>(
    total: usize,
    chunk: usize,
    threads: usize,
    init: Init,
    f: F,
) where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, usize) + Sync,
{
    if total == 0 {
        return;
    }
    let nt = effective_threads(threads).min(total.div_ceil(chunk)).max(1);
    if nt <= 1 {
        let mut state = init();
        f(&mut state, 0, total);
        return;
    }
    let next = AtomicUsize::new(0);
    let init_ref = &init;
    let f_ref = &f;
    let next_ref = &next;
    std::thread::scope(|s| {
        for _ in 0..nt {
            s.spawn(move || {
                let mut state = init_ref();
                loop {
                    let start = next_ref.fetch_add(chunk, Ordering::Relaxed);
                    if start >= total {
                        break;
                    }
                    let end = (start + chunk).min(total);
                    f_ref(&mut state, start, end);
                }
            });
        }
    });
}
