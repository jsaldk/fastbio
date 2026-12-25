//! Guide tree: exact port of MUSCLE 5.3 `Tree` semantics needed by the
//! PPP (-align) and Super5 pipelines.  OWNED BY @muscle-tree.
//!
//! Required public interface (used by src/mpc.rs; keep these signatures):
//!
//! ```ignore
//! pub struct Tree { .. }
//! impl Tree {
//!     /// Equivalent of upstream Tree::Create(LeafCount, Root, Left, Right,
//!     /// LeftLength, RightLength, Ids, Names) as called at the end of
//!     /// UPGMA5::Run (root = leaf_count - 2 internal index).
//!     pub fn from_upgma(leaf_count: usize, root: u32, left: &[u32], right: &[u32],
//!                       left_len: &[f32], right_len: &[f32], ids: &[u32],
//!                       names: &[String]) -> Tree;
//!     /// Upstream PermTree(Tree&, TREEPERM) (no-op for None or < 10 leaves).
//!     pub fn perm(&mut self, tp: TreePerm);
//!     /// Upstream GetGuideTreeJoinOrder: returns (Indexes1, Indexes2).
//!     pub fn join_order(&self, label_to_index: &std::collections::HashMap<String, u32>)
//!         -> (Vec<u32>, Vec<u32>);
//!     /// Leaf labels in upstream FirstDepthFirstNode/NextDepthFirstNode order
//!     /// (used by MPCFlat::SortMSA_ByGuideTree).
//!     pub fn depth_first_leaf_labels(&self) -> Vec<String>;
//!     /// Newick text identical to upstream Tree::ToFile (for -guidetreeout).
//!     pub fn to_newick(&self) -> String;
//! }
//! ```
//!
//! Port notes (upstream files: tree.h, tree.cpp, treetofile.cpp,
//! permutetree.cpp, dividetree.cpp, jointrees.cpp, treesubsetnodes.cpp,
//! guidetreejoinorder.cpp):
//! * Only rooted trees exist here.  Node layout is upstream's: for every
//!   node `n1` = parent (NULL for root), `n2` = left, `n3` = right (NULL for
//!   leaves).  Node indexes are preserved exactly (Create: leaves 0..N-1,
//!   internal N..2N-2; FromVectors: leaves first in vector order, then
//!   internal nodes in vector order).
//! * Edge lengths are stored child-side only (upstream m_dEdgeLength1 /
//!   m_bHasEdgeLength1).  Upstream Ladderize swaps neighbors 2/3 but NOT the
//!   parent-side lengths 2/3; every path used by MUSCLE (ToFile, ToVectors,
//!   GetDistance) reads the child side, so this quirk is unobservable and the
//!   parent-side copies are not kept.
//! * Ladderize tie-break (equal subtree sizes): rotate iff
//!   max(left labels) > max(right labels) (byte-wise std::string compare),
//!   independent of the MoreRight flag.
//! * Subtree sizes / max labels are computed once in O(N) instead of the
//!   upstream O(N^2) AppendLeaves per node; rotations never change either, so
//!   the result is identical.
//! * Traversals are iterative (no recursion depth limit on chain trees).

use std::collections::{BTreeMap, BTreeSet, HashMap};

const NULL: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreePerm {
    None = 0,
    Abc = 1,
    Acb = 2,
    Bca = 3,
    All = 4,
}

impl TreePerm {
    pub fn parse(s: &str) -> Option<TreePerm> {
        match s {
            "none" => Some(TreePerm::None),
            "abc" => Some(TreePerm::Abc),
            "acb" => Some(TreePerm::Acb),
            "bca" => Some(TreePerm::Bca),
            "all" => Some(TreePerm::All),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            TreePerm::None => "none",
            TreePerm::Abc => "abc",
            TreePerm::Acb => "acb",
            TreePerm::Bca => "bca",
            TreePerm::All => "all",
        }
    }
    pub fn from_index(i: u32) -> TreePerm {
        match i % 4 {
            0 => TreePerm::None,
            1 => TreePerm::Abc,
            2 => TreePerm::Acb,
            _ => TreePerm::Bca,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Tree {
    /// Parent (upstream m_uNeighbor1).
    n1: Vec<u32>,
    /// Left child (upstream m_uNeighbor2).
    n2: Vec<u32>,
    /// Right child (upstream m_uNeighbor3).
    n3: Vec<u32>,
    /// Length of edge to parent (upstream m_dEdgeLength1).
    len1: Vec<f64>,
    /// upstream m_bHasEdgeLength1.
    has1: Vec<bool>,
    /// Leaf names; None for internal nodes (upstream m_ptrName == 0).
    names: Vec<Option<String>>,
    /// upstream m_Ids.
    ids: Vec<u32>,
    root: u32,
}

impl Tree {
    fn with_nodes(node_count: usize) -> Tree {
        Tree {
            n1: vec![NULL; node_count],
            n2: vec![NULL; node_count],
            n3: vec![NULL; node_count],
            len1: vec![f64::MAX; node_count],
            has1: vec![false; node_count],
            names: vec![None; node_count],
            ids: vec![NULL; node_count],
            root: NULL,
        }
    }

    /// Upstream Tree::Create (as called at the end of UPGMA5::Run and by
    /// MakeGuideTreeFromJoinOrder).  `left[v]`/`right[v]` are node indexes of
    /// the children of internal node `leaf_count + v`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_upgma(
        leaf_count: usize,
        root: u32,
        left: &[u32],
        right: &[u32],
        left_len: &[f32],
        right_len: &[f32],
        ids: &[u32],
        names: &[String],
    ) -> Tree {
        assert!(leaf_count >= 1, "Tree::Create: zero leaves");
        let node_count = 2 * leaf_count - 1;
        let mut t = Tree::with_nodes(node_count);
        for i in 0..leaf_count {
            t.ids[i] = ids[i];
            t.names[i] = Some(names[i].clone());
        }
        for node in leaf_count..node_count {
            let v = node - leaf_count;
            let (l, r) = (left[v], right[v]);
            t.n2[node] = l;
            t.n3[node] = r;
            t.n1[l as usize] = node as u32;
            t.n1[r as usize] = node as u32;
            t.len1[l as usize] = left_len[v] as f64;
            t.len1[r as usize] = right_len[v] as f64;
            t.has1[l as usize] = true;
            t.has1[r as usize] = true;
        }
        // uRoot + uLeafCount in uint arithmetic (wraps to 0 for 1 leaf).
        t.root = root.wrapping_add(leaf_count as u32);
        t.validate();
        t
    }

    fn validate(&self) {
        let n = self.node_count();
        assert!((self.root as usize) < n, "Tree: bad root");
        assert_eq!(self.n1[self.root as usize], NULL, "Tree: root has parent");
        for node in 0..n {
            let (l, r) = (self.n2[node], self.n3[node]);
            assert_eq!(l == NULL, r == NULL, "Tree::ValidateNode: half-internal node {node}");
            if l != NULL {
                assert!(l != r, "Tree::ValidateNode, duplicate neighbors in node {node}");
                assert_eq!(self.n1[l as usize], node as u32, "Tree: parent/child mismatch");
                assert_eq!(self.n1[r as usize], node as u32, "Tree: parent/child mismatch");
            }
            if node as u32 != self.root {
                assert!(self.n1[node] != NULL, "Tree::ValidateNode({node}), no parent");
            }
        }
    }

    // ---------------------------------------------------------------- access

    pub fn node_count(&self) -> usize {
        self.n1.len()
    }
    pub fn leaf_count(&self) -> usize {
        self.node_count().div_ceil(2)
    }
    pub fn root(&self) -> u32 {
        self.root
    }
    pub fn is_root(&self, node: u32) -> bool {
        node == self.root
    }
    pub fn is_leaf(&self, node: u32) -> bool {
        let n = node as usize;
        if self.node_count() == 1 {
            return true;
        }
        let c = (self.n1[n] != NULL) as u32 + (self.n2[n] != NULL) as u32 + (self.n3[n] != NULL) as u32;
        c == 1
    }
    pub fn parent(&self, node: u32) -> u32 {
        self.n1[node as usize]
    }
    pub fn left(&self, node: u32) -> u32 {
        self.n2[node as usize]
    }
    pub fn right(&self, node: u32) -> u32 {
        self.n3[node as usize]
    }
    pub fn leaf_id(&self, node: u32) -> u32 {
        self.ids[node as usize]
    }
    /// Upstream GetLabel: leaf name or "" for internal nodes.
    pub fn label(&self, node: u32) -> &str {
        self.names[node as usize].as_deref().unwrap_or("")
    }
    /// Upstream GetEdgeLength(Node, Parent) (child-side length).
    pub fn edge_length_to_parent(&self, node: u32) -> Option<f64> {
        let n = node as usize;
        if self.has1[n] { Some(self.len1[n]) } else { None }
    }

    /// Upstream AppendLeaves order (left subtree before right subtree).
    pub fn subtree_leaf_nodes(&self, node: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut stack = vec![node];
        while let Some(n) = stack.pop() {
            if self.is_leaf(n) {
                out.push(n);
            } else {
                stack.push(self.n3[n as usize]);
                stack.push(self.n2[n as usize]);
            }
        }
        out
    }

    /// Upstream GetSubtreeLeafCount (UINT_MAX -> 0).
    pub fn subtree_leaf_count(&self, node: u32) -> usize {
        if node == NULL {
            return 0;
        }
        self.subtree_sizes()[node as usize] as usize
    }

    /// Upstream GetLeafLabels: leaf labels in node-index order.
    pub fn leaf_labels(&self) -> Vec<String> {
        (0..self.node_count() as u32)
            .filter(|&n| self.is_leaf(n))
            .map(|n| self.label(n).to_string())
            .collect()
    }

    /// Upstream GetPathToRoot.
    pub fn path_to_root(&self, mut node: u32) -> Vec<u32> {
        let n = self.node_count();
        let mut path = Vec::new();
        loop {
            assert!((node as usize) < n);
            path.push(node);
            assert!(path.len() <= n);
            if self.is_root(node) {
                return path;
            }
            node = self.n1[node as usize];
        }
    }

    /// Upstream GetDistance(Node, AncNode).
    pub fn distance(&self, node: u32, anc: u32) -> f64 {
        if node == self.root && anc == NULL {
            return 0.0;
        }
        let mut d = 0.0f64;
        for p in self.path_to_root(node) {
            if p == anc {
                return d;
            }
            if self.has1[p as usize] {
                d += self.len1[p as usize];
            }
        }
        panic!("GetDistance, not ancestor");
    }

    // ------------------------------------------------------------ traversal

    /// Upstream FirstDepthFirstNode.
    pub fn first_depth_first_node(&self) -> u32 {
        let mut n = self.root;
        while !self.is_leaf(n) {
            n = self.n2[n as usize];
        }
        n
    }

    /// Upstream NextDepthFirstNode (post-order; NULL after the root).
    pub fn next_depth_first_node(&self, node: u32) -> u32 {
        if self.is_root(node) {
            return NULL;
        }
        let parent = self.n1[node as usize];
        if self.n3[parent as usize] == node {
            return parent;
        }
        let mut n = self.n3[parent as usize];
        while !self.is_leaf(n) {
            n = self.n2[n as usize];
        }
        n
    }

    /// All nodes in upstream depth-first order.
    pub fn depth_first_nodes(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.node_count());
        let mut n = self.first_depth_first_node();
        while n != NULL {
            out.push(n);
            n = self.next_depth_first_node(n);
        }
        out
    }

    pub fn depth_first_leaf_labels(&self) -> Vec<String> {
        self.depth_first_nodes()
            .into_iter()
            .filter(|&n| self.is_leaf(n))
            .map(|n| self.label(n).to_string())
            .collect()
    }

    /// Upstream GetSubtreeSizes (leaf counts per node).
    pub fn subtree_sizes(&self) -> Vec<u32> {
        let mut sizes = vec![NULL; self.node_count()];
        for n in self.depth_first_nodes() {
            let i = n as usize;
            sizes[i] = if self.is_leaf(n) {
                1
            } else {
                sizes[self.n2[i] as usize] + sizes[self.n3[i] as usize]
            };
        }
        sizes
    }

    /// Upstream GetGuideTreeJoinOrder.
    pub fn join_order(&self, label_to_index: &HashMap<String, u32>) -> (Vec<u32>, Vec<u32>) {
        let leaf_count = self.leaf_count() as u32;
        let mut used = vec![false; leaf_count as usize];
        let mut idx1 = Vec::with_capacity(leaf_count as usize);
        let mut idx2 = Vec::with_capacity(leaf_count as usize);
        let mut join_index = leaf_count;
        let mut stack: Vec<u32> = Vec::new();
        for node in self.depth_first_nodes() {
            if self.is_leaf(node) {
                let label = self.label(node);
                let index = *label_to_index
                    .get(label)
                    .unwrap_or_else(|| panic!("Label not found >{label}"));
                assert!(index < leaf_count);
                assert!(!used[index as usize]);
                used[index as usize] = true;
                stack.push(index);
            } else {
                assert!(stack.len() >= 2);
                let left = stack.pop().unwrap();
                let right = stack.pop().unwrap();
                idx1.push(right);
                idx2.push(left);
                stack.push(join_index);
                join_index += 1;
            }
        }
        (idx1, idx2)
    }

    // --------------------------------------------------------------- output

    /// Upstream Tree::ToFile for a rooted tree (ToFileNodeRooted + ";\n").
    pub fn to_newick(&self) -> String {
        enum F {
            Enter(u32),
            Comma,
            Exit(u32),
        }
        let mut s = String::new();
        let mut stack = vec![F::Enter(self.root)];
        while let Some(f) = stack.pop() {
            match f {
                F::Enter(n) => {
                    let group = !self.is_leaf(n) || self.is_root(n);
                    if group {
                        s.push_str("(\n");
                    }
                    stack.push(F::Exit(n));
                    if self.is_leaf(n) {
                        s.push_str(self.names[n as usize].as_deref().unwrap_or(""));
                    } else {
                        stack.push(F::Enter(self.n3[n as usize]));
                        stack.push(F::Comma);
                        stack.push(F::Enter(self.n2[n as usize]));
                    }
                }
                F::Comma => s.push_str(",\n"),
                F::Exit(n) => {
                    if !self.is_leaf(n) || self.is_root(n) {
                        s.push(')');
                    }
                    if !self.is_root(n) && self.has1[n as usize] {
                        s.push(':');
                        s.push_str(&fmt_g(self.len1[n as usize]));
                    }
                    s.push('\n');
                }
            }
        }
        s.push_str(";\n");
        s
    }

    // ------------------------------------------------------- vectors / edit

    /// Upstream Tree::ToVectors: (labels, parents, lengths) per node.
    pub fn to_vectors(&self) -> (Vec<String>, Vec<u32>, Vec<f32>) {
        let n = self.node_count();
        let mut labels = Vec::with_capacity(n);
        let mut parents = Vec::with_capacity(n);
        let mut lengths = Vec::with_capacity(n);
        for node in 0..n {
            labels.push(self.label(node as u32).to_string());
            let p = self.n1[node];
            let mut len = 0.0f32;
            if p != NULL {
                assert!(self.has1[node], "Missing edge length in tree {node}-{p}");
                len = self.len1[node] as f32;
            }
            parents.push(p);
            lengths.push(len);
        }
        (labels, parents, lengths)
    }

    /// Upstream Tree::FromVectors.
    pub fn from_vectors(labels: &[String], parents: &[u32], lengths: &[f32]) -> Tree {
        let node_count = labels.len();
        assert_eq!(parents.len(), node_count);
        assert_eq!(lengths.len(), node_count);
        let mut lefts = vec![NULL; node_count];
        let mut rights = vec![NULL; node_count];
        let mut root = NULL;
        for (node, &p) in parents.iter().enumerate().take(node_count) {
            if p == NULL {
                assert_eq!(root, NULL);
                root = node as u32;
                continue;
            }
            let p = p as usize;
            assert!(p < node_count);
            if lefts[p] == NULL {
                lefts[p] = node as u32;
            } else if rights[p] == NULL {
                rights[p] = node as u32;
            } else {
                panic!("Tree::FromVectors(), invalid vector topology");
            }
        }
        assert_ne!(root, NULL);
        let mut leaf_nodes = Vec::new();
        let mut int_nodes = Vec::new();
        let mut node_to_leaf = vec![NULL; node_count];
        let mut node_to_int = vec![NULL; node_count];
        for node in 0..node_count {
            if lefts[node] == NULL {
                assert_eq!(rights[node], NULL);
                node_to_leaf[node] = leaf_nodes.len() as u32;
                leaf_nodes.push(node);
            } else {
                assert_ne!(rights[node], NULL);
                node_to_int[node] = int_nodes.len() as u32;
                int_nodes.push(node);
            }
        }
        let leaf_count = leaf_nodes.len();
        assert_eq!(leaf_count, node_count.div_ceil(2));
        let mut t = Tree::with_nodes(node_count);
        for (i, &node) in leaf_nodes.iter().enumerate() {
            assert!(!labels[node].is_empty());
            t.ids[i] = i as u32;
            t.names[i] = Some(labels[node].clone());
        }
        let new_index = |old: u32| -> usize {
            let o = old as usize;
            if node_to_int[o] == NULL {
                node_to_leaf[o] as usize
            } else {
                leaf_count + node_to_int[o] as usize
            }
        };
        for (i, &node) in int_nodes.iter().enumerate() {
            let new_node = leaf_count + i;
            let (l, r) = (lefts[node], rights[node]);
            let (nl, nr) = (new_index(l), new_index(r));
            t.n2[new_node] = nl as u32;
            t.n3[new_node] = nr as u32;
            t.n1[nl] = new_node as u32;
            t.n1[nr] = new_node as u32;
            // Upstream: float != MISSING_LENGTH (DBL_MAX) is always true.
            t.has1[nl] = true;
            t.len1[nl] = lengths[l as usize] as f64;
            t.has1[nr] = true;
            t.len1[nr] = lengths[r as usize] as f64;
        }
        assert_ne!(node_to_int[root as usize], NULL);
        t.root = (leaf_count as u32) + node_to_int[root as usize];
        t.validate();
        t
    }

    /// Upstream Tree::Ladderize(MoreRight); returns rotation count.
    pub fn ladderize(&mut self, more_right: bool) -> u32 {
        let n = self.node_count();
        // Subtree leaf counts and max leaf label (node index of a leaf
        // carrying the lexicographically largest label) per node.
        let mut size = vec![0u32; n];
        let mut maxl = vec![NULL; n];
        for node in self.depth_first_nodes() {
            let i = node as usize;
            if self.is_leaf(node) {
                size[i] = 1;
                maxl[i] = node;
            } else {
                let (l, r) = (self.n2[i] as usize, self.n3[i] as usize);
                size[i] = size[l] + size[r];
                maxl[i] = if self.label(maxl[r]) > self.label(maxl[l]) { maxl[r] } else { maxl[l] };
            }
        }
        let mut rotated = 0;
        for node in 0..n {
            if self.is_leaf(node as u32) {
                continue;
            }
            let (l, r) = (self.n2[node], self.n3[node]);
            let (nl, nr) = (size[l as usize], size[r as usize]);
            let mut rotate = if more_right { nr < nl } else { nl < nr };
            if nl == nr {
                rotate = self.label(maxl[l as usize]) > self.label(maxl[r as usize]);
            }
            if rotate {
                rotated += 1;
                self.n2[node] = r;
                self.n3[node] = l;
            }
        }
        rotated
    }

    // ------------------------------------------------- permutation helpers

    /// Upstream MakeSubsetNodes (treesubsetnodes.cpp).
    pub fn make_subset_nodes(&self, subset_nodes: &[u32], subset_labels: &[String]) -> Tree {
        let count = subset_nodes.len();
        if count < 2 {
            panic!("Need at least two nodes");
        }
        assert_eq!(subset_labels.len(), count);
        let node_count = self.node_count();
        let mut old_to_label: BTreeMap<u32, String> = BTreeMap::new();
        let mut subset_set: BTreeSet<u32> = BTreeSet::new();
        for i in 0..count {
            subset_set.insert(subset_nodes[i]);
            old_to_label.insert(subset_nodes[i], subset_labels[i].clone());
        }
        let mut parent_set: BTreeSet<u32> = BTreeSet::new();
        for &sn in subset_nodes {
            let path = self.path_to_root(sn);
            for &p in &path[1..] {
                if subset_set.contains(&p) {
                    parent_set.insert(p);
                }
            }
        }
        let new_tips: BTreeSet<u32> =
            subset_set.iter().copied().filter(|n| !parent_set.contains(n)).collect();
        if new_tips.len() == 1 {
            panic!("One tip in subset tree");
        }
        assert_eq!(new_tips.len() + parent_set.len(), count);

        let mut path_count = vec![0u32; node_count];
        for &tip in &new_tips {
            for p in self.path_to_root(tip) {
                path_count[p as usize] += 1;
            }
        }

        let mut old_to_new_parent = vec![NULL; node_count];
        let mut pending: BTreeSet<u32> = new_tips.clone();
        let mut done: BTreeSet<u32> = BTreeSet::new();
        while let Some(node) = pending.pop_first() {
            assert!(done.insert(node));
            if self.is_root(node) {
                continue;
            }
            let path = self.path_to_root(node);
            let mut new_parent = NULL;
            for &n2 in &path[1..] {
                let (l, r) = (self.n2[n2 as usize], self.n3[n2 as usize]);
                assert!(l != NULL && r != NULL);
                if path_count[l as usize] > 0 && path_count[r as usize] > 0 {
                    new_parent = n2;
                    break;
                }
            }
            assert_eq!(old_to_new_parent[node as usize], NULL);
            old_to_new_parent[node as usize] = new_parent;
            if new_parent != NULL && !done.contains(&new_parent) {
                pending.insert(new_parent);
            }
        }

        let mut old_to_new = vec![NULL; node_count];
        for (i, &old) in done.iter().enumerate() {
            old_to_new[old as usize] = i as u32;
        }
        let mut new_parents = Vec::with_capacity(done.len());
        let mut new_labels = Vec::with_capacity(done.len());
        let mut new_lengths = Vec::with_capacity(done.len());
        for &old in &done {
            let parent = old_to_new_parent[old as usize];
            let np = if parent != NULL { old_to_new[parent as usize] } else { NULL };
            let label = match old_to_label.get(&old) {
                Some(l) => l.clone(),
                None => self.label(old).to_string(),
            };
            let dist = if parent == NULL { 0.0f32 } else { self.distance(old, parent) as f32 };
            new_parents.push(np);
            new_labels.push(label);
            new_lengths.push(dist);
        }
        Tree::from_vectors(&new_labels, &new_parents, &new_lengths)
    }

    /// Upstream DivideTree: returns (Subtree, Supertree).
    pub fn divide(&self, node: u32) -> (Tree, Tree) {
        let n = self.node_count();
        assert!((node as usize) < n);
        assert!(!self.is_root(node));
        let sub_nodes = self.subtree_leaf_nodes(node);
        assert!(!sub_nodes.is_empty());
        let sub_set: BTreeSet<u32> = sub_nodes.iter().copied().collect();
        let sub_labels: Vec<String> = sub_nodes.iter().map(|&x| self.label(x).to_string()).collect();
        let mut sup_nodes = Vec::new();
        let mut sup_labels = Vec::new();
        for n2 in 0..n as u32 {
            if self.is_leaf(n2) && !sub_set.contains(&n2) {
                sup_nodes.push(n2);
                sup_labels.push(self.label(n2).to_string());
            }
        }
        assert!(!sup_nodes.is_empty());
        assert_eq!(sub_nodes.len() + sup_nodes.len(), self.leaf_count());
        let sub = self.make_subset_nodes(&sub_nodes, &sub_labels);
        let sup = self.make_subset_nodes(&sup_nodes, &sup_labels);
        (sub, sup)
    }

    /// Upstream DivideTreeFraction: returns (Tree1, Tree2).
    pub fn divide_fraction(&self, fract: f64) -> (Tree, Tree) {
        assert!(fract > 0.0 && fract < 1.0);
        let leaf_count = self.leaf_count();
        assert!(leaf_count >= 3);
        let sizes = self.subtree_sizes();
        let mut target = (leaf_count as f64 * fract + 0.5) as u32;
        if target == 0 {
            target = 1;
        }
        let mut best = NULL;
        let mut best_diff = NULL;
        for (node, &c) in sizes.iter().enumerate().take(self.node_count()) {
            let diff = c.abs_diff(target);
            if best == NULL || diff < best_diff {
                best = node as u32;
                best_diff = diff;
            }
        }
        self.divide(best)
    }

    /// Upstream JoinTrees(Tree1, Tree2, OutputTree, NewEdgeLength).
    pub fn join(t1: &Tree, t2: &Tree, new_edge_length: f32) -> Tree {
        let (l1, p1, len1) = t1.to_vectors();
        let (l2, p2, len2) = t2.to_vectors();
        let nc1 = t1.node_count() as u32;
        let root = nc1 + t2.node_count() as u32;
        let mut labels = Vec::with_capacity(root as usize + 1);
        let mut parents = Vec::with_capacity(root as usize + 1);
        let mut lengths = Vec::with_capacity(root as usize + 1);
        let mut found = false;
        for i in 0..l1.len() {
            let (mut p, mut len) = (p1[i], len1[i]);
            if p == NULL {
                assert!(!found);
                found = true;
                p = root;
                len = new_edge_length;
            }
            labels.push(l1[i].clone());
            parents.push(p);
            lengths.push(len);
        }
        assert!(found);
        found = false;
        for i in 0..l2.len() {
            let mut len = len2[i];
            let p = if p2[i] == NULL {
                assert!(!found);
                found = true;
                len = new_edge_length;
                root
            } else {
                p2[i] + nc1
            };
            labels.push(l2[i].clone());
            parents.push(p);
            lengths.push(len);
        }
        assert!(found);
        labels.push("ROOT".to_string());
        parents.push(NULL);
        lengths.push(0.0);
        Tree::from_vectors(&labels, &parents, &lengths)
    }

    /// Upstream PermuteTree: returns (TreeABC, TreeACB, TreeBCA, LabelsA,
    /// LabelsB, LabelsC).  Trees with < 6 leaves are copied unchanged and
    /// the label vectors are empty.
    pub fn permute(&self) -> (Tree, Tree, Tree, Vec<String>, Vec<String>, Vec<String>) {
        if self.leaf_count() < 6 {
            return (self.clone(), self.clone(), self.clone(), Vec::new(), Vec::new(), Vec::new());
        }
        let e = 0.1f32;
        let (ta, tbc) = self.divide_fraction(0.33);
        let (tb, tc) = tbc.divide_fraction(0.5);
        let (la, lb, lc) = (ta.leaf_labels(), tb.leaf_labels(), tc.leaf_labels());
        let mut abc = Tree::join(&Tree::join(&ta, &tb, e), &tc, e);
        let mut acb = Tree::join(&Tree::join(&ta, &tc, e), &tb, e);
        let mut bca = Tree::join(&Tree::join(&tb, &tc, e), &ta, e);
        abc.ladderize(true);
        acb.ladderize(true);
        bca.ladderize(true);
        (abc, acb, bca, la, lb, lc)
    }

    /// Upstream PermTree(Tree&, TREEPERM).
    pub fn perm(&mut self, tp: TreePerm) {
        if tp == TreePerm::None || self.leaf_count() < 10 {
            return;
        }
        let (abc, acb, bca, _, _, _) = self.permute();
        *self = match tp {
            TreePerm::Abc => abc,
            TreePerm::Acb => acb,
            TreePerm::Bca => bca,
            _ => panic!("PermTree: invalid TREEPERM {}", tp.as_str()),
        };
    }
}

/// C printf("%g") for a double (precision 6), glibc semantics.
pub fn fmt_g(x: f64) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    const P: i32 = 6;
    let e = format!("{:.*e}", (P - 1) as usize, x);
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if (-4..P).contains(&exp) {
        strip(&format!("{:.*}", (P - 1 - exp) as usize, x))
    } else {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", strip(mant), sign, exp.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt_g_matches_glibc() {
        let cases: &[(f64, &str)] = &[
            (0.1f32 as f64, "0.1"),
            (0.0009765625, "0.000976562"),
            (1234565.0, "1.23456e+06"),
            (2.5e-5, "2.5e-05"),
            (0.0001, "0.0001"),
            (123456.0, "123456"),
            (9.9999996, "10"),
            (-0.5, "-0.5"),
            (0.0, "0"),
        ];
        for &(x, want) in cases {
            assert_eq!(fmt_g(x), want, "x={x}");
        }
    }

    fn chain(n: usize) -> Tree {
        // ((((0,1),2),3)...) built as UPGMA5 would index it.
        let names: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        let ids: Vec<u32> = (0..n as u32).collect();
        let mut left = Vec::new();
        let mut right = Vec::new();
        for v in 0..n - 1 {
            left.push(if v == 0 { 0 } else { (n + v - 1) as u32 });
            right.push((v + 1) as u32);
        }
        let lens = vec![0.5f32; n - 1];
        Tree::from_upgma(n, (n - 2) as u32, &left, &right, &lens, &lens, &ids, &names)
    }

    #[test]
    fn chain_join_order_and_perm() {
        let t = chain(4);
        let l2i: HashMap<String, u32> = (0..4).map(|i| (format!("s{i}"), i)).collect();
        let (a, b) = t.join_order(&l2i);
        assert_eq!(a, vec![0, 4, 5]);
        assert_eq!(b, vec![1, 2, 3]);
        assert_eq!(t.depth_first_leaf_labels(), vec!["s0", "s1", "s2", "s3"]);
        assert_eq!(t.to_newick(), "(\n(\n(\ns0:0.5\n,\ns1:0.5\n):0.5\n,\ns2:0.5\n):0.5\n,\ns3:0.5\n)\n;\n");
        let mut big = chain(20);
        big.perm(TreePerm::Bca);
        assert_eq!(big.leaf_count(), 20);
        assert_eq!(big.depth_first_leaf_labels().len(), 20);
    }
}
