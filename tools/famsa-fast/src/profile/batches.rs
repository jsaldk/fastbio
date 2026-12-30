//! CPU experiment inspired by fast-mafft's critical-path scheduling.
//! Select a bounded batch before expanding any leaf to a full profile.
//! A completed child may unblock an ancestor before the old wave drains.

use super::TreeStructure;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub(super) struct CriticalBatches {
    depth: Vec<usize>,
    pending: BinaryHeap<(usize, Reverse<usize>)>,
    width: usize,
}

/// Number of dependent merges above each internal node, independent of node IDs.
/// Traverses iteratively for long, unbalanced single-linkage trees.
pub(super) fn compute_node_depths(tree: &TreeStructure, leaves: usize) -> Vec<usize> {
    let root = tree.len() - 1;
    let mut depth = vec![usize::MAX; tree.len()];
    depth[root] = 0;
    let mut stack = vec![root];
    while let Some(u) = stack.pop() {
        for child in [tree[u].0 as usize, tree[u].1 as usize] {
            if child >= leaves {
                assert_eq!(depth[child], usize::MAX, "repeated internal guide node");
                depth[child] = depth[u] + 1;
                stack.push(child);
            }
        }
    }
    depth
}

impl CriticalBatches {
    pub(super) fn new(tree: &TreeStructure, leaves: usize, width: usize) -> Self {
        assert!(width > 0);
        Self {
            depth: compute_node_depths(tree, leaves),
            pending: BinaryHeap::new(),
            width,
        }
    }

    /// Keep postponed nodes in the heap even when a batch unlocks no parent.
    /// Node ID breaks equal-depth scheduling ties. Child order never changes.
    pub(super) fn select(&mut self, ready: &mut Vec<usize>) {
        for u in ready.drain(..) {
            self.pending.push((self.depth[u], Reverse(u)));
        }
        for _ in 0..self.width {
            let Some((_, Reverse(u))) = self.pending.pop() else {
                break;
            };
            ready.push(u);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Params;
    use crate::profile::run_progressive_impl;
    use crate::sequence::Sequence;

    fn uneven_tree() -> TreeStructure {
        let mut tree = vec![(-1, -1); 9];
        tree.extend([
            (0, 1), (2, 3), (4, 5), (6, 7), (11, 8), (13, 12), (14, 10), (9, 15),
        ]);
        tree
    }

    #[test]
    fn newly_ready_ancestor_precedes_shallow_work() {
        let mut queue = CriticalBatches::new(&uneven_tree(), 9, 2);
        let mut ready = vec![9, 10, 11, 12];
        queue.select(&mut ready);
        assert_eq!(ready, [11, 12]);
        ready = vec![13];
        queue.select(&mut ready);
        assert_eq!(ready, [13, 10]);
        ready.clear();
        queue.select(&mut ready);
        assert_eq!(ready, [9]);
        ready.clear();
        queue.select(&mut ready);
        assert!(ready.is_empty());
    }

    #[test]
    fn different_batches_preserve_column_maps_and_root_profile() {
        let tree = uneven_tree();
        let seqs: Vec<Sequence> = (0..9)
            .map(|i| {
                let len = 12 + i % 4;
                Sequence {
                    id: format!(">s{i}"),
                    original_no: i,
                    sequence_no: i,
                    data: (0..len).map(|j| ((i + j) % 5) as u8).collect(),
                    uppercase: vec![true; len],
                    extra_symbols: Vec::new(),
                }
            })
            .collect();
        let refs: Vec<_> = seqs.iter().collect();
        let mut params = Params::default();
        params.adjust_for_n_seqs(refs.len());
        let (width, maps, root, _) = run_progressive_impl(&refs, &tree, &params, None, None);
        for size in [1, 2, 3, 32] {
            let (w, m, p, _) = run_progressive_impl(&refs, &tree, &params, None, Some(size));
            assert_eq!(w, width);
            assert_eq!(m, maps);
            assert_eq!(p.n_seqs, root.n_seqs);
            assert_eq!(p.counters, root.counters);
            assert_eq!(p.scores, root.scores);
            assert_eq!(p.total_score, root.total_score);
        }
    }
}
