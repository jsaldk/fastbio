/// Tree topology representation.
///
/// Replaces the C `int ***topol` + `double **len` + `Treedep` structures
/// with a flat list of join steps.

/// A single join step in the tree construction.
///
/// Each step merges two clusters into one. The clusters are represented
/// as lists of sequence indices.
#[derive(Debug, Clone)]
pub struct JoinStep {
    /// Sequence indices in the first (left) cluster.
    pub left: Vec<usize>,
    /// Sequence indices in the second (right) cluster.
    pub right: Vec<usize>,
    /// Branch length to the left cluster.
    pub left_length: f64,
    /// Branch length to the right cluster.
    pub right_length: f64,
}

/// A guide tree represented as a sequence of join steps.
///
/// For `n` sequences, there are `n-1` join steps. Step `i` can reference
/// sequences from any earlier step's clusters.
///
/// This replaces the C `topol[step][0/1][]` + `len[step][0/1]` arrays.
#[derive(Debug, Clone)]
pub struct Topology {
    pub steps: Vec<JoinStep>,
    pub nseq: usize,
}

impl Topology {
    pub fn new(nseq: usize) -> Self {
        Self {
            steps: Vec::with_capacity(nseq.saturating_sub(1)),
            nseq,
        }
    }

    /// Build a comb-tree topology — sequence 0 joins 1, then that
    /// pair joins 2, then 3, etc. Mirrors C MAFFT's `--pileup`
    /// (`mltaln9.c::createchain` with `shuffle=0`) which writes
    /// "pileup" to the `_guidetree` file and `disttbfast` consumes
    /// it via `createchain(..., shuffle=0, ...)`.
    ///
    /// Branch lengths follow C exactly: every "chain side" branch
    /// length is `l = 2.0 / nseq`; the new-singleton branch grows
    /// linearly with the step index (`ll = l, 2l, 3l, ...`).
    /// Empty for `nseq < 2`.
    pub fn pileup_chain(nseq: usize) -> Self {
        let mut topo = Self::new(nseq);
        if nseq < 2 {
            return topo;
        }
        let l = 2.0 / nseq as f64;
        // Step 0: join sequences 0 and 1 with equal lengths.
        topo.steps.push(JoinStep {
            left: vec![0],
            right: vec![1],
            left_length: l,
            right_length: l,
        });
        let mut ll = 2.0 * l;
        // Each subsequent step adds the next input sequence to the
        // accumulated chain. `mm = 0` always in the no-shuffle case
        // since the accumulated cluster's representative stays at
        // index 0 (mm = min(mm, jm) and 0 <= every new jm), so the
        // accumulated side is always `left` and the new singleton
        // is always `right`. `len[i][0] = l` (chain branch),
        // `len[i][1] = ll` (new-singleton full depth).
        for i in 1..(nseq - 1) {
            let accumulated: Vec<usize> = (0..=i).collect();
            topo.steps.push(JoinStep {
                left: accumulated,
                right: vec![i + 1],
                left_length: l,
                right_length: ll,
            });
            ll += l;
        }
        topo
    }

    /// Number of join steps (= nseq - 1 for a complete tree).
    pub fn num_steps(&self) -> usize {
        self.steps.len()
    }

    /// Check if the topology is complete (all sequences joined).
    pub fn is_complete(&self) -> bool {
        self.steps.len() + 1 == self.nseq
    }

    /// Sequence indices in tree-DFS order, mirroring C's `topolorderz`
    /// (`mltaln9.c:1928`). Each merge step's accumulated `left` / `right`
    /// vectors are already in subtree DFS order, so the root step's
    /// `left ++ right` is the full leaf order. For `nseq <= 1`, returns
    /// `[0]` / `[]` accordingly.
    pub fn dfs_order(&self) -> Vec<usize> {
        if self.nseq <= 1 {
            return (0..self.nseq).collect();
        }
        let last = self.steps.last().expect("complete topology");
        let mut order = Vec::with_capacity(self.nseq);
        order.extend_from_slice(&last.left);
        order.extend_from_slice(&last.right);
        order
    }
}

/// Compact child reference in a guide tree: either a leaf sequence or an
/// earlier internal merge step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeChild {
    Leaf(u32),
    Node(u32),
}

/// One merge step stored in O(1) space without duplicating member lists.
#[derive(Debug, Clone, Copy)]
pub struct CompactStep {
    pub left_child: TreeChild,
    pub right_child: TreeChild,
    /// First leaf in the left subtree (`left[0]` in [`JoinStep`]).
    pub left_rep: u32,
    /// First leaf in the right subtree (`right[0]` in [`JoinStep`]).
    pub right_rep: u32,
    pub left_size: u32,
    pub right_size: u32,
    pub left_length: f64,
    pub right_length: f64,
}

/// O(N) guide-tree representation replacing per-step member list copies.
#[derive(Debug, Clone)]
pub struct CompactTree {
    pub steps: Vec<CompactStep>,
    pub nseq: usize,
}

impl CompactTree {
    pub fn new(nseq: usize) -> Self {
        Self {
            steps: Vec::with_capacity(nseq.saturating_sub(1)),
            nseq,
        }
    }

    pub fn num_steps(&self) -> usize {
        self.steps.len()
    }

    pub fn is_complete(&self) -> bool {
        self.steps.len() + 1 == self.nseq
    }

    /// Compute the DFS leaf order and contiguous leaf slice ranges `(lo, hi)`
    /// for each step's left and right subtrees in O(N) time and space.
    ///
    /// For every step `s`, `&dfs_leaves[left_ranges[s].0..left_ranges[s].1]`
    /// is element-for-element identical to `JoinStep::left`, and likewise for
    /// `right_ranges[s]`.
    pub fn dfs_leaves_and_ranges(&self) -> (Vec<usize>, Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let nsteps = self.steps.len();
        if self.nseq <= 1 || nsteps == 0 {
            return ((0..self.nseq).collect(), Vec::new(), Vec::new());
        }
        let mut leaves = vec![0usize; self.nseq];
        let mut left_ranges = vec![(0usize, 0usize); nsteps];
        let mut right_ranges = vec![(0usize, 0usize); nsteps];
        let mut stack: Vec<(TreeChild, usize)> = Vec::with_capacity(64);
        stack.push((TreeChild::Node((nsteps - 1) as u32), 0));
        while let Some((child, start)) = stack.pop() {
            match child {
                TreeChild::Leaf(id) => {
                    leaves[start] = id as usize;
                }
                TreeChild::Node(idx) => {
                    let s = idx as usize;
                    let step = &self.steps[s];
                    let lsize = step.left_size as usize;
                    let rsize = step.right_size as usize;
                    left_ranges[s] = (start, start + lsize);
                    right_ranges[s] = (start + lsize, start + lsize + rsize);
                    stack.push((step.right_child, start + lsize));
                    stack.push((step.left_child, start));
                }
            }
        }
        (leaves, left_ranges, right_ranges)
    }

    /// Sequence indices in tree-DFS order, matching [`Topology::dfs_order`].
    pub fn dfs_order(&self) -> Vec<usize> {
        self.dfs_leaves_and_ranges().0
    }

    /// Materialize the legacy [`Topology`] with explicit member vectors.
    pub fn to_topology(&self) -> Topology {
        if self.nseq <= 1 || self.steps.is_empty() {
            return Topology::new(self.nseq);
        }
        let (leaves, left_ranges, right_ranges) = self.dfs_leaves_and_ranges();
        let mut topo = Topology::new(self.nseq);
        for (s, step) in self.steps.iter().enumerate() {
            let (l0, l1) = left_ranges[s];
            let (r0, r1) = right_ranges[s];
            topo.steps.push(JoinStep {
                left: leaves[l0..l1].to_vec(),
                right: leaves[r0..r1].to_vec(),
                left_length: step.left_length,
                right_length: step.right_length,
            });
        }
        topo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_tree_matches_topology_dfs_and_members() {
        let mut ct = CompactTree::new(4);
        ct.steps.push(CompactStep {
            left_child: TreeChild::Leaf(0),
            right_child: TreeChild::Leaf(2),
            left_rep: 0,
            right_rep: 2,
            left_size: 1,
            right_size: 1,
            left_length: 0.1,
            right_length: 0.2,
        });
        ct.steps.push(CompactStep {
            left_child: TreeChild::Leaf(1),
            right_child: TreeChild::Leaf(3),
            left_rep: 1,
            right_rep: 3,
            left_size: 1,
            right_size: 1,
            left_length: 0.3,
            right_length: 0.4,
        });
        ct.steps.push(CompactStep {
            left_child: TreeChild::Node(0),
            right_child: TreeChild::Node(1),
            left_rep: 0,
            right_rep: 1,
            left_size: 2,
            right_size: 2,
            left_length: 0.5,
            right_length: 0.6,
        });
        assert!(ct.is_complete());
        assert_eq!(ct.dfs_order(), vec![0, 2, 1, 3]);
        let topo = ct.to_topology();
        assert_eq!(topo.dfs_order(), vec![0, 2, 1, 3]);
        assert_eq!(topo.steps[2].left, vec![0, 2]);
        assert_eq!(topo.steps[2].right, vec![1, 3]);
        assert_eq!(topo.steps[2].left_length, 0.5);
        assert_eq!(topo.steps[2].right_length, 0.6);
    }

    #[test]
    fn empty_topology() {
        let t = Topology::new(5);
        assert_eq!(t.num_steps(), 0);
        assert!(!t.is_complete());
    }

    #[test]
    fn complete_topology() {
        let mut t = Topology::new(3);
        t.steps.push(JoinStep {
            left: vec![0],
            right: vec![1],
            left_length: 0.1,
            right_length: 0.2,
        });
        t.steps.push(JoinStep {
            left: vec![0, 1],
            right: vec![2],
            left_length: 0.3,
            right_length: 0.4,
        });
        assert!(t.is_complete());
    }

    #[test]
    fn dfs_order_simple() {
        let mut t = Topology::new(4);
        // Tree: ((0,2), (1,3)) — left ++ right gives DFS order.
        t.steps.push(JoinStep {
            left: vec![0], right: vec![2],
            left_length: 0.0, right_length: 0.0,
        });
        t.steps.push(JoinStep {
            left: vec![1], right: vec![3],
            left_length: 0.0, right_length: 0.0,
        });
        t.steps.push(JoinStep {
            left: vec![0, 2], right: vec![1, 3],
            left_length: 0.0, right_length: 0.0,
        });
        assert_eq!(t.dfs_order(), vec![0, 2, 1, 3]);
    }
}
