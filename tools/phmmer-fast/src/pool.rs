/// Minimal deterministic parallel-for built on `std::thread::scope`.
/// Single-thread mode (`threads <= 1`) executes directly without spawning.
use std::sync::atomic::{AtomicUsize, Ordering};

pub fn parallel_for<F>(n: usize, threads: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if n == 0 {
        return;
    }
    let t = threads.max(1).min(n);
    if t <= 1 {
        for i in 0..n {
            f(i);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..t {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                f(i);
            });
        }
    });
}

pub fn parallel_map<T, F>(n: usize, threads: usize, f: F) -> Vec<T>
where
    T: Send + Default + Clone,
    F: Fn(usize) -> T + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    let t = threads.max(1).min(n);
    if t <= 1 {
        return (0..n).map(f).collect();
    }
    let mut out = vec![T::default(); n];
    let chunk = (n + t - 1) / t;
    std::thread::scope(|s| {
        for (ti, slice) in out.chunks_mut(chunk).enumerate() {
            let start = ti * chunk;
            let f_ref = &f;
            s.spawn(move || {
                for (k, slot) in slice.iter_mut().enumerate() {
                    *slot = f_ref(start + k);
                }
            });
        }
    });
    out
}
