/// Minimal pure-std parallel map preserving exact output ordering.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

pub fn parallel_map<T, R, F>(items: &[T], n_threads: usize, f: F) -> Vec<R>
where
    T: Sync,
    R: Send + Default + Clone,
    F: Fn(&T) -> R + Sync,
{
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let workers = n_threads.max(1).min(n);
    if workers <= 1 {
        return items.iter().map(f).collect();
    }

    let next = AtomicUsize::new(0);
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();

    thread::scope(|s| {
        let out_ptr = out.as_mut_ptr() as usize;
        let next_ref = &next;
        let f_ref = &f;
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(move || {
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= n {
                        break;
                    }
                    let val = f_ref(&items[idx]);
                    // SAFETY: each index `idx` is claimed uniquely via fetch_add.
                    unsafe {
                        let slot = (out_ptr as *mut Option<R>).add(idx);
                        *slot = Some(val);
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }
    });

    out.into_iter().map(|v| v.expect("missing parallel slot")).collect()
}

pub fn parallel_map_with_state<T, S, R, Init, F>(
    items: &[T],
    n_threads: usize,
    init: Init,
    f: F,
) -> Vec<R>
where
    T: Sync,
    R: Send,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, &T) -> R + Sync,
{
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let workers = n_threads.max(1).min(n);
    if workers <= 1 {
        let mut state = init();
        return items.iter().map(|item| f(&mut state, item)).collect();
    }

    let next = AtomicUsize::new(0);
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();

    thread::scope(|s| {
        let out_ptr = out.as_mut_ptr() as usize;
        let next_ref = &next;
        let init_ref = &init;
        let f_ref = &f;
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(move || {
                let mut state = init_ref();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= n {
                        break;
                    }
                    let val = f_ref(&mut state, &items[idx]);
                    // SAFETY: each index `idx` is claimed uniquely via fetch_add.
                    unsafe {
                        let slot = (out_ptr as *mut Option<R>).add(idx);
                        *slot = Some(val);
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }
    });

    out.into_iter().map(|v| v.expect("missing parallel slot")).collect()
}

pub fn parallel_for_range<F>(len: usize, n_threads: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if len == 0 {
        return;
    }
    let workers = n_threads.max(1).min(len);
    if workers <= 1 {
        for i in 0..len {
            f(i);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    thread::scope(|s| {
        let next_ref = &next;
        let f_ref = &f;
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(move || loop {
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= len {
                    break;
                }
                f_ref(idx);
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }
    });
}
