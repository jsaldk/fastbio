//! Shared reservation step for both parallel readers. The ordered writer only
//! advances its cursor, so a stale writer snapshot can only narrow the window.
use std::sync::atomic::{AtomicUsize, Ordering};

#[inline]
pub(crate) fn reserve(next: &AtomicUsize, observed: usize, written: usize, window: usize) -> bool {
    observed < written.saturating_add(window)
        && next
            .compare_exchange(observed, observed + 1, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_last_slot() {
        // Two workers observe the same final free slot while the writer stalls.
        let next = AtomicUsize::new(7);
        let a = next.load(Ordering::Relaxed);
        let b = next.load(Ordering::Relaxed);
        assert!(reserve(&next, a, 0, 8));
        assert!(!reserve(&next, b, 0, 8));
        assert_eq!(next.load(Ordering::Relaxed), 8);
        assert!(!reserve(&next, 8, 0, 8));
        assert!(reserve(&next, 8, 1, 8));
    }
}
