//! Cgroup-safe deterministic parallel utilities (std-only, zero spin barriers).

use std::sync::atomic::{AtomicUsize, Ordering};

pub fn effective_threads(requested: usize) -> usize {
    if requested > 0 {
        return requested;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Execute `f(idx)` for every `idx` in `0..len` across `n_threads` OS threads,
/// claiming chunks dynamically via a single `AtomicUsize` (zero busy-wait livelock
/// even under `taskset -c 0 -t 8`).
pub fn par_for<F>(len: usize, chunk_size: usize, n_threads: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if len == 0 {
        return;
    }
    let t = n_threads.max(1).min(len);
    if t == 1 {
        for i in 0..len {
            f(i);
        }
        return;
    }
    let chunk = chunk_size.max(1);
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..t {
            s.spawn(|| loop {
                let start = next.fetch_add(chunk, Ordering::Relaxed);
                if start >= len {
                    break;
                }
                let end = (start + chunk).min(len);
                for i in start..end {
                    f(i);
                }
            });
        }
    });
}

/// Deterministic parallel map preserving exact index order `0..items.len()`.
pub fn par_map<T, R, F>(items: &[T], chunk_size: usize, n_threads: usize, f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    let len = items.len();
    if len == 0 {
        return Vec::new();
    }
    let t = n_threads.max(1).min(len);
    if t == 1 {
        return items.iter().enumerate().map(|(i, x)| f(i, x)).collect();
    }
    let chunk = chunk_size.max(1);
    let next = AtomicUsize::new(0);
    let mut slots: Vec<Option<R>> = (0..len).map(|_| None).collect();
    // Safe per-index disjoint writes via raw pointer wrapper
    struct SyncPtr<R>(*mut Option<R>);
    unsafe impl<R: Send> Sync for SyncPtr<R> {}
    let ptr = SyncPtr(slots.as_mut_ptr());

    let f_ref = &f;
    let next_ref = &next;
    std::thread::scope(|s| {
        for _ in 0..t {
            let p = &ptr;
            s.spawn(move || loop {
                let start = next_ref.fetch_add(chunk, Ordering::Relaxed);
                if start >= len {
                    break;
                }
                let end = (start + chunk).min(len);
                for (i, item) in items.iter().enumerate().take(end).skip(start) {
                    let val = f_ref(i, item);
                    unsafe {
                        *p.0.add(i) = Some(val);
                    }
                }
            });
        }
    });
    slots.into_iter().map(|o| o.unwrap()).collect()
}

/// Parse minimap2-style integer suffix (`k`/`K`, `m`/`M`, `g`/`G`).
pub fn parse_si_u64(s: &str) -> Result<u64, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("empty numeric value".into());
    }
    let bytes = s.as_bytes();
    let last = bytes[bytes.len() - 1];
    let (num_str, mult) = match last {
        b'k' | b'K' => (&s[..s.len() - 1], 1_000u64),
        b'm' | b'M' => (&s[..s.len() - 1], 1_000_000u64),
        b'g' | b'G' => (&s[..s.len() - 1], 1_000_000_000u64),
        _ => (s, 1u64),
    };
    if num_str.contains('.') {
        let f: f64 = num_str
            .parse()
            .map_err(|_| format!("invalid numeric value '{s}'"))?;
        if !f.is_finite() || f < 0.0 {
            return Err(format!("invalid numeric value '{s}'"));
        }
        Ok((f * mult as f64).round() as u64)
    } else {
        let v: u64 = num_str
            .parse()
            .map_err(|_| format!("invalid integer '{s}'"))?;
        v.checked_mul(mult)
            .ok_or_else(|| format!("numeric overflow '{s}'"))
    }
}
