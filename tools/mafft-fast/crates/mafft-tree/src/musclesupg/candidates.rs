//! Opt-in exact shortlist for nearest-neighbor rescans. Inspired by the
//! guide-tree section of https://github.com/yih0nk/fast-mafft/blob/main/CHANGES.md.
//! Only the complete scan establishes a new bound. Updates maintain the
//! invariant that no unlisted, active neighbor precedes that bound.

use crate::distance::DistanceMatrix;

const K: usize = 16;

#[derive(Clone, Copy)]
struct Entry {
    distance: f64,
    id: usize,
}

impl Entry {
    const NONE: Self = Self { distance: f64::MAX, id: 0 };

    #[inline]
    fn precedes(self, other: Self, pos: usize) -> bool {
        // Strict < skips NaN, +inf and the initial MAX sentinel. Equal
        // distances (including signed zeros) follow the original walk:
        // higher indices first, then lower indices, each ascending.
        self.distance < other.distance
            || (self.distance == other.distance && self.distance < f64::MAX
                && (self.id < pos, self.id) < (other.id < pos, other.id))
    }
}

#[derive(Clone)]
pub(super) struct Candidates {
    ids: [usize; K],
    len: usize,
    bound: Entry,
}

impl Default for Candidates {
    fn default() -> Self {
        Self { ids: [0; K], len: 0, bound: Entry::NONE }
    }
}

impl Candidates {
    pub(super) fn invalidate(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub(super) fn changed(
        &mut self, pos: usize, merged: usize, removed: usize, distance: f64, active: &[bool],
    ) {
        // Only this edge changed. A listed neighbor is always read fresh.
        let edge = Entry { distance, id: merged };
        if self.len == 0 || !edge.precedes(self.bound, pos) {
            return;
        }
        if self.ids[..self.len].contains(&merged) {
            return;
        }
        if self.len < K {
            self.ids[self.len] = merged;
            self.len += 1;
        } else if let Some(slot) = self.ids.iter_mut().find(|j| **j == removed || !active[**j]) {
            *slot = merged;
        } else {
            // No free slot. Tighten the certificate to include the new
            // outsider. If this could change the winner we will rescan.
            self.bound = edge;
        }
    }

    fn certified(
        &self, pos: usize, dist: &DistanceMatrix, active: &[bool],
    ) -> Option<Entry> {
        let mut best = Entry::NONE;
        for &id in &self.ids[..self.len] {
            if active[id] {
                let edge = Entry { distance: dist.get(pos, id), id };
                if edge.precedes(best, pos) {
                    best = edge;
                }
            }
        }
        best.precedes(self.bound, pos).then_some(best)
    }

    pub(super) fn nearest(
        &mut self, pos: usize, dist: &DistanceMatrix, active: &[bool],
    ) -> (f64, usize) {
        if let Some(best) = self.certified(pos, dist, active) {
            return (best.distance, best.id);
        }

        // Stable insertion in visitation order. An incoming tie always
        // ranks after previous equal keys, so distance alone is sufficient.
        let mut top = [Entry::NONE; K];
        self.bound = Entry::NONE;
        self.len = 0;
        let mut consider = |id: usize, distance: f64| {
            if distance < self.bound.distance {
                let entry = Entry { distance, id };
                if distance < top[K - 1].distance {
                    self.bound = top[K - 1];
                    let mut k = K - 1;
                    while k > 0 && distance < top[k - 1].distance {
                        top[k] = top[k - 1];
                        k -= 1;
                    }
                    top[k] = entry;
                    self.len = (self.len + 1).min(K);
                } else {
                    self.bound = entry;
                }
            }
        };
        // Forward: pos+1 .. n-1 (contiguous slice read)
        let row = dist.row(pos);
        for (off, &distance) in row.iter().enumerate() {
            let id = pos + 1 + off;
            if active[id] {
                consider(id, distance);
            }
        }
        // Backward: 0 .. pos-1
        let data = dist.as_slice();
        let offsets = dist.row_offsets();
        for id in 0..pos {
            if active[id] {
                consider(id, data[offsets[id] + (pos - id - 1)]);
            }
        }
        for (slot, entry) in self.ids.iter_mut().zip(top.iter()) {
            *slot = entry.id;
        }
        (top[0].distance, top[0].id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::find_nearest;

    fn check(
        cache: &mut Candidates, pos: usize, dist: &DistanceMatrix, active: &[bool],
    ) {
        let (mut expected, mut index) = (0.0, 0);
        find_nearest(pos, dist, active, active.len(), &mut expected, &mut index);
        let (distance, id) = cache.nearest(pos, dist, active);
        assert_eq!((distance.to_bits(), id), (expected.to_bits(), index));
    }

    #[test]
    fn top16_tie_rank_exhaustive_active_masks() {
        let n = 9;
        let mut dist = DistanceMatrix::new(n);
        for pos in 0..n {
            for id in 0..n {
                if id != pos {
                    let d = if id % 2 == 0 { -0.0 } else { 0.0 };
                    dist.set(pos, id, d);
                }
            }
            for mask in 0..(1usize << n) {
                let active: Vec<_> = (0..n).map(|id| id == pos || (mask >> id) & 1 != 0).collect();
                let mut cache = Candidates::default();
                check(&mut cache, pos, &dist, &active);
                // Reverse storage order to force explicit tie comparison.
                cache.ids[..cache.len].reverse();
                check(&mut cache, pos, &dist, &active);
            }
        }
    }

    #[test]
    fn top16_overflow_deleted_slots_and_rebuild() {
        let n = 21;
        let mut active = vec![true; n];
        let mut dist = DistanceMatrix::new(n);
        let mut cache = Candidates::default();
        for j in 1..n {
            dist.set(0, j, j as f64);
        }
        check(&mut cache, 0, &dist, &active);
        assert_eq!(cache.bound.id, K + 1);
        assert_eq!(cache.certified(0, &dist, &active).unwrap().id, 1);
        // No slot frees up. The new outsider is best, so fallback is mandatory.
        dist.set(0, 18, 0.25);
        cache.changed(0, 18, 20, 0.25, &active);
        active[20] = false;
        assert!(cache.certified(0, &dist, &active).is_none());
        check(&mut cache, 0, &dist, &active);
        // The retiring neighbor is listed. Its slot can be reused.
        dist.set(0, 16, 0.125);
        cache.changed(0, 16, 18, 0.125, &active);
        active[18] = false;
        assert_eq!(cache.certified(0, &dist, &active).unwrap().id, 16);
        check(&mut cache, 0, &dist, &active);
        cache.invalidate();
        assert!(cache.certified(0, &dist, &active).is_none());
        check(&mut cache, 0, &dist, &active);
    }

    #[test]
    fn top16_nonfinite_and_empty_scans_follow_strict_less_than() {
        let mut dist = DistanceMatrix::new(6);
        let mut active = vec![true; 6];
        let mut cache = Candidates::default();
        for (i, d) in [f64::NAN, f64::MAX, f64::INFINITY, f64::NEG_INFINITY, 0.5]
            .iter().copied().enumerate()
        {
            dist.set(0, i + 1, d);
        }
        check(&mut cache, 0, &dist, &active);
        active[4] = false;
        check(&mut cache, 0, &dist, &active);
        active[5] = false;
        check(&mut cache, 0, &dist, &active);
    }
}
