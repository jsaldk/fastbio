//! Shared helpers: runtime ISA detection and work-stealing parallel loops.

use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Avx512,
    Avx2,
    Scalar,
}

pub fn detect_isa() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
        {
            return Isa::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return Isa::Avx2;
        }
    }
    Isa::Scalar
}

pub fn has_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        return is_x86_feature_detected!("fma") && is_x86_feature_detected!("avx2");
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub fn effective_threads(requested: usize) -> usize {
    let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    if requested == 0 {
        avail.max(1)
    } else {
        requested.min(avail.max(1)).max(1)
    }
}

pub fn par_for<F>(n: usize, threads: usize, chunk: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    let threads = threads.max(1).min(n.max(1));
    if threads <= 1 || n <= 1 {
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
                let end = (start + chunk).min(n);
                for i in start..end {
                    f(t, i);
                }
            });
        }
    });
}

pub fn par_map<T: Send, F>(n: usize, threads: usize, chunk: usize, f: F) -> Vec<T>
where
    F: Fn(usize, usize) -> T + Sync,
{
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    {
        let ptr = SendPtr(out.as_mut_ptr());
        par_for(n, threads, chunk, |t, i| {
            let p = &ptr;
            // SAFETY: each index i is written by at most one worker thread.
            unsafe { *p.0.add(i) = Some(f(t, i)) };
        });
    }
    out.into_iter().map(|o| o.unwrap()).collect()
}

pub struct SendPtr<T>(pub *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

pub fn prof_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("FOLDSEEK_FAST_PROFILE").is_some_and(|v| !v.is_empty() && v != "0"))
}
