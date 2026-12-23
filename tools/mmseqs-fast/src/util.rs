//! Small shared helpers: work-stealing parallel for over an index range (no spin barriers).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

pub fn prof_enabled() -> bool {
    static PROF: OnceLock<bool> = OnceLock::new();
    *PROF.get_or_init(|| std::env::var_os("MMSF_PROFILE").is_some())
}

/// Clamp a requested thread count to what the process may actually run on.
pub fn effective_threads(requested: usize) -> usize {
    let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    requested.max(1).min(avail.max(1)).max(1)
}

/// Run `f(thread_idx, item)` for items 0..n using dynamic chunking across `threads` workers.
/// Workers block only in `join`; there is no spinning.
pub fn par_for<F>(n: usize, threads: usize, chunk: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    let threads = threads.max(1).min(n.max(1));
    if threads <= 1 {
        for i in 0..n {
            f(0, i);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    let chunk = chunk.max(1);
    std::thread::scope(|s| {
        for t in 0..threads {
            let next = &next;
            let f = &f;
            s.spawn(move || loop {
                let start = next.fetch_add(chunk, Ordering::Relaxed);
                if start >= n {
                    break;
                }
                for i in start..(start + chunk).min(n) {
                    f(t, i);
                }
            });
        }
    });
}

/// Map items 0..n in parallel, preserving order.
pub fn par_map<T: Send, F>(n: usize, threads: usize, chunk: usize, f: F) -> Vec<T>
where
    F: Fn(usize, usize) -> T + Sync,
{
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    {
        let ptr = SendPtr(out.as_mut_ptr());
        par_for(n, threads, chunk, |t, i| {
            let p = &ptr;
            // SAFETY: each index i is written by exactly one worker.
            unsafe { *p.0.add(i) = Some(f(t, i)) };
        });
    }
    out.into_iter().map(|o| o.unwrap()).collect()
}

pub struct SendPtr<T>(pub *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
