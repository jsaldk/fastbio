//! Parallel sort: sort chunks on worker threads, then merge pairs of runs in parallel rounds.
//! Callers use total orders (ties only between identical elements), so stability is irrelevant.

use crate::util::{par_for, SendPtr};

#[allow(clippy::uninit_vec)]
pub fn par_sort_by_key<T, K, F>(v: &mut Vec<T>, threads: usize, key: F)
where
    T: Copy + Send + Sync,
    K: Ord,
    F: Fn(&T) -> K + Sync,
{
    let n = v.len();
    let threads = threads.max(1);
    if threads == 1 || n < 1 << 16 {
        v.sort_unstable_by_key(|e| key(e));
        return;
    }
    let nrun = (threads * 2).min(n / 4096).max(2);
    let run = n.div_ceil(nrun);
    let mut bounds: Vec<usize> = (0..=nrun).map(|i| (i * run).min(n)).collect();
    bounds.dedup();
    {
        let ptr = SendPtr(v.as_mut_ptr());
        let b = &bounds;
        let key = &key;
        par_for(b.len() - 1, threads, 1, |_, i| {
            let p = &ptr;
            // SAFETY: runs are disjoint.
            let s = unsafe { std::slice::from_raw_parts_mut(p.0.add(b[i]), b[i + 1] - b[i]) };
            s.sort_unstable_by_key(|e| key(e));
        });
    }
    let mut src = std::mem::take(v);
    let mut dst: Vec<T> = Vec::with_capacity(n);
    // SAFETY: every slot of dst is written by exactly one merge below before it is read.
    unsafe { dst.set_len(n) };
    while bounds.len() > 2 {
        let pairs = (bounds.len() - 1).div_ceil(2);
        {
            let sp = SendPtr(src.as_mut_ptr());
            let dp = SendPtr(dst.as_mut_ptr());
            let b = &bounds;
            let key = &key;
            par_for(pairs, threads, 1, |_, pi| {
                let (s, d) = (&sp, &dp);
                let lo = b[2 * pi];
                let mid = b[(2 * pi + 1).min(b.len() - 1)];
                let hi = b[(2 * pi + 2).min(b.len() - 1)];
                // SAFETY: pair ranges are disjoint.
                unsafe {
                    let a = std::slice::from_raw_parts(s.0.add(lo), mid - lo);
                    let c = std::slice::from_raw_parts(s.0.add(mid), hi - mid);
                    let out = std::slice::from_raw_parts_mut(d.0.add(lo), hi - lo);
                    let (mut i, mut j, mut k) = (0, 0, 0);
                    while i < a.len() && j < c.len() {
                        if key(&c[j]) < key(&a[i]) {
                            out[k] = c[j];
                            j += 1;
                        } else {
                            out[k] = a[i];
                            i += 1;
                        }
                        k += 1;
                    }
                    out[k..k + a.len() - i].copy_from_slice(&a[i..]);
                    k += a.len() - i;
                    out[k..].copy_from_slice(&c[j..]);
                }
            });
        }
        bounds = bounds.iter().step_by(2).copied().chain(std::iter::once(n)).collect();
        bounds.dedup();
        std::mem::swap(&mut src, &mut dst);
    }
    *v = src;
}

#[cfg(test)]
mod tests {
    #[test]
    fn sorts_like_std() {
        let mut x: Vec<u64> = (0..300_000u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20).collect();
        let mut y = x.clone();
        super::par_sort_by_key(&mut x, 7, |e| *e);
        y.sort_unstable();
        assert_eq!(x, y);
    }
}
