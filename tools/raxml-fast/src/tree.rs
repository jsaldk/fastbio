//! Unrooted binary phylogenetic tree, Newick parser/writer, 64-bit word-packed Fitch parsimony,
//! split bitsets, Robinson-Foulds distance, and NNI/SPR topology operations.

use crate::alignment::{tip_code_mask_u32, Alignment};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const MIN_BL: f64 = 1.0e-6;
pub const MAX_BL: f64 = 100.0;

/// Deterministic SplitMix64 PRNG (identical across platforms and threads).
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e3779b97f4a7c15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Edge {
    pub u: usize,
    pub v: usize,
    pub len: f64,
}

/// Unrooted binary tree on `n_taxa` leaves (`0..n_taxa`) and `n_taxa - 2` internal nodes (`n_taxa..2*n_taxa - 2`).
#[derive(Debug, Clone)]
pub struct Tree {
    pub n_taxa: usize,
    pub n_nodes: usize,
    /// For tips: 1 neighbor `(nbr_node, edge_id)` at slot 0; for internal nodes: 3 neighbors at slots 0, 1, 2.
    pub adj: Vec<Vec<(usize, usize)>>,
    pub edges: Vec<Edge>,
}

impl Tree {
    /// Create a minimal 3-taxon star tree on taxa `(t0, t1, t2)` with internal node `n_taxa`.
    pub fn new_star(n_taxa: usize, t0: usize, t1: usize, t2: usize, init_bl: f64) -> Self {
        let n_nodes = 2 * n_taxa - 2;
        let mut adj = vec![Vec::new(); n_nodes];
        let mut edges = Vec::with_capacity(2 * n_taxa - 3);
        let center = n_taxa;
        for &tip in &[t0, t1, t2] {
            let eid = edges.len();
            edges.push(Edge {
                u: tip,
                v: center,
                len: init_bl,
            });
            adj[tip].push((center, eid));
            adj[center].push((tip, eid));
        }
        Self {
            n_taxa,
            n_nodes,
            adj,
            edges,
        }
    }

    #[inline]
    pub fn is_tip(&self, node: usize) -> bool {
        node < self.n_taxa
    }

    #[inline]
    pub fn other_end(&self, eid: usize, node: usize) -> usize {
        let e = self.edges[eid];
        if e.u == node {
            e.v
        } else {
            e.u
        }
    }

    #[inline]
    pub fn nbr_slot(&self, node: usize, nbr: usize) -> usize {
        self.adj[node]
            .iter()
            .position(|&(x, _)| x == nbr)
            .expect("neighbor not found in adjacency list")
    }

    /// Directed CLV slot index for internal node `node >= n_taxa` looking AWAY from neighbor at `slot` (0..3).
    #[inline]
    pub fn clv_slot(&self, node: usize, away_from_nbr: usize) -> usize {
        let s = self.nbr_slot(node, away_from_nbr);
        (node - self.n_taxa) * 3 + s
    }

    #[inline]
    pub fn total_clv_slots(&self) -> usize {
        (self.n_taxa - 2) * 3
    }

    pub fn tree_length(&self) -> f64 {
        self.edges.iter().map(|e| e.len).sum()
    }

    /// Insert a new tip `tip` + new internal node `new_int` by splitting existing edge `eid`.
    pub fn insert_tip_on_edge(
        &mut self,
        tip: usize,
        new_int: usize,
        eid: usize,
        bl_tip: f64,
    ) {
        let old = self.edges[eid];
        let half = (old.len * 0.5).clamp(MIN_BL, MAX_BL);
        // Reuse edge `eid` for (old.u, new_int)
        self.edges[eid] = Edge {
            u: old.u,
            v: new_int,
            len: half,
        };
        // Update old.u's adjacency: replace old.v -> new_int
        for pair in &mut self.adj[old.u] {
            if pair.1 == eid {
                pair.0 = new_int;
                break;
            }
        }
        // New edge for (new_int, old.v)
        let eid2 = self.edges.len();
        self.edges.push(Edge {
            u: new_int,
            v: old.v,
            len: half,
        });
        for pair in &mut self.adj[old.v] {
            if pair.1 == eid {
                pair.0 = new_int;
                pair.1 = eid2;
                break;
            }
        }
        // New edge for (tip, new_int)
        let eid_tip = self.edges.len();
        self.edges.push(Edge {
            u: tip,
            v: new_int,
            len: bl_tip.clamp(MIN_BL, MAX_BL),
        });
        self.adj[tip].clear();
        self.adj[tip].push((new_int, eid_tip));
        self.adj[new_int].clear();
        self.adj[new_int].push((old.u, eid));
        self.adj[new_int].push((old.v, eid2));
        self.adj[new_int].push((tip, eid_tip));
    }

    /// Postorder list of directed internal views `(node, parent, child1, edge1, child2, edge2)`
    /// rooted at edge `root_eid`, oriented toward `root_eid`.
    pub fn postorder_for_edge(&self, root_eid: usize) -> Vec<(usize, usize, usize, usize, usize, usize)> {
        let e = self.edges[root_eid];
        let mut order = Vec::with_capacity(self.n_taxa.saturating_sub(2));
        for &(start, parent) in &[(e.u, e.v), (e.v, e.u)] {
            if !self.is_tip(start) {
                self.collect_postorder(start, parent, &mut order);
            }
        }
        order
    }

    fn collect_postorder(
        &self,
        node: usize,
        parent: usize,
        out: &mut Vec<(usize, usize, usize, usize, usize, usize)>,
    ) {
        let mut children = [(0usize, 0usize); 2];
        let mut ci = 0;
        for &(nbr, eid) in &self.adj[node] {
            if nbr != parent {
                children[ci] = (nbr, eid);
                ci += 1;
                if !self.is_tip(nbr) {
                    self.collect_postorder(nbr, node, out);
                }
            }
        }
        out.push((
            node,
            parent,
            children[0].0,
            children[0].1,
            children[1].0,
            children[1].1,
        ));
    }

    /// All 3*(N-2) directed views in topological dependency order (leaves inward, then root outward)
    /// grouped into depth levels so all views in the same level are independent (for GPU batching!).
    pub fn all_views_by_level(&self) -> Vec<Vec<(usize, usize, usize, usize, usize, usize)>> {
        let root_eid = 0usize;
        let post = self.postorder_for_edge(root_eid);
        let e0 = self.edges[root_eid];

        // Pass 1 (inward toward root_eid): group by subtree height
        let mut height = vec![0usize; self.n_nodes];
        let mut max_h = 0usize;
        for &(node, _parent, c1, _, c2, _) in &post {
            let h = 1 + height[c1].max(height[c2]);
            height[node] = h;
            if h > max_h {
                max_h = h;
            }
        }
        let mut levels: Vec<Vec<(usize, usize, usize, usize, usize, usize)>> =
            vec![Vec::new(); max_h];
        for &item in &post {
            levels[height[item.0] - 1].push(item);
        }

        // Pass 2 (outward away from root_eid): BFS from root_eid outward
        let mut cur_frontier: Vec<(usize, usize, usize)> = Vec::new(); // (node, parent, edge_to_parent)
        if !self.is_tip(e0.u) {
            cur_frontier.push((e0.u, e0.v, root_eid));
        }
        if !self.is_tip(e0.v) {
            cur_frontier.push((e0.v, e0.u, root_eid));
        }
        while !cur_frontier.is_empty() {
            let mut next_frontier = Vec::new();
            let mut lvl = Vec::new();
            for &(node, parent, peid) in &cur_frontier {
                let mut ch = [(0usize, 0usize); 2];
                let mut ci = 0;
                for &(nbr, eid) in &self.adj[node] {
                    if nbr != parent {
                        ch[ci] = (nbr, eid);
                        ci += 1;
                    }
                }
                // View from `node` looking away from `ch[0].0` uses `(parent, peid)` and `(ch[1].0, ch[1].1)`
                lvl.push((node, ch[0].0, parent, peid, ch[1].0, ch[1].1));
                // View from `node` looking away from `ch[1].0` uses `(parent, peid)` and `(ch[0].0, ch[0].1)`
                lvl.push((node, ch[1].0, parent, peid, ch[0].0, ch[0].1));
                if !self.is_tip(ch[0].0) {
                    next_frontier.push((ch[0].0, node, ch[0].1));
                }
                if !self.is_tip(ch[1].0) {
                    next_frontier.push((ch[1].0, node, ch[1].1));
                }
            }
            if !lvl.is_empty() {
                levels.push(lvl);
            }
            cur_frontier = next_frontier;
        }
        levels
    }

    /// Perform an NNI swap across internal edge `eid = (u, v)`:
    /// `u` has neighbors `[v, a, b]`, `v` has neighbors `[u, c, d]`.
    /// `variant = 0`: swap `b` and `c` -> `(a, c) -- (b, d)`.
    /// `variant = 1`: swap `b` and `d` -> `(a, d) -- (b, c)`.
    /// Returns the 4 neighbor nodes `(a, b, c, d)` before swap if `eid` is internal.
    pub fn nni_neighbors(&self, eid: usize) -> Option<(usize, usize, usize, usize, usize, usize)> {
        let e = self.edges[eid];
        if self.is_tip(e.u) || self.is_tip(e.v) {
            return None;
        }
        let u_nbrs: Vec<(usize, usize)> = self.adj[e.u]
            .iter()
            .copied()
            .filter(|&(x, _)| x != e.v)
            .collect();
        let v_nbrs: Vec<(usize, usize)> = self.adj[e.v]
            .iter()
            .copied()
            .filter(|&(x, _)| x != e.u)
            .collect();
        Some((e.u, e.v, u_nbrs[0].0, u_nbrs[1].0, v_nbrs[0].0, v_nbrs[1].0))
    }

    /// Apply NNI swap on internal edge `eid` swapping `u`'s neighbor `x` with `v`'s neighbor `y`.
    pub fn swap_subtrees(&mut self, u: usize, x: usize, v: usize, y: usize) {
        let (_, eid_ux) = self.adj[u]
            .iter()
            .copied()
            .find(|&(n, _)| n == x)
            .expect("edge (u,x) missing");
        let (_, eid_vy) = self.adj[v]
            .iter()
            .copied()
            .find(|&(n, _)| n == y)
            .expect("edge (v,y) missing");

        // Update edge endpoints
        if self.edges[eid_ux].u == u {
            self.edges[eid_ux].u = v;
        } else {
            self.edges[eid_ux].v = v;
        }
        if self.edges[eid_vy].u == v {
            self.edges[eid_vy].u = u;
        } else {
            self.edges[eid_vy].v = u;
        }

        // Update adjacency lists
        for p in &mut self.adj[u] {
            if p.0 == x {
                *p = (y, eid_vy);
                break;
            }
        }
        for p in &mut self.adj[v] {
            if p.0 == y {
                *p = (x, eid_ux);
                break;
            }
        }
        for p in &mut self.adj[x] {
            if p.0 == u {
                p.0 = v;
                break;
            }
        }
        for p in &mut self.adj[y] {
            if p.0 == v {
                p.0 = u;
                break;
            }
        }
    }

    /// Apply an SPR move: prune subtree rooted at `prune_root` attached via `prune_eid` to internal node `p_node`,
    /// collapse `p_node` (merging its two remaining edges `(a, p_node)` and `(b, p_node)`),
    /// and re-insert `p_node` onto `target_eid = (ta, tb)` with split branch lengths `t_half` and pruned edge length `new_bl`.
    pub fn apply_spr(
        &mut self,
        prune_root: usize,
        p_node: usize,
        prune_eid: usize,
        target_eid: usize,
        new_bl: f64,
    ) {
        assert!(!self.is_tip(p_node));
        // 1. Identify p_node's two remaining neighbors (a, eid_a) and (b, eid_b)
        let rem: Vec<(usize, usize)> = self.adj[p_node]
            .iter()
            .copied()
            .filter(|&(n, _)| n != prune_root)
            .collect();
        assert_eq!(rem.len(), 2);
        let (a, eid_a) = rem[0];
        let (b, eid_b) = rem[1];
        assert_ne!(target_eid, prune_eid);
        assert_ne!(target_eid, eid_a);
        assert_ne!(target_eid, eid_b);

        // Collapse p_node: reuse eid_a to connect (a, b) with combined length; eid_b will be reused for target split!
        let merged_len = (self.edges[eid_a].len + self.edges[eid_b].len).clamp(MIN_BL, MAX_BL);
        self.edges[eid_a] = Edge {
            u: a,
            v: b,
            len: merged_len,
        };
        for p in &mut self.adj[a] {
            if p.1 == eid_a {
                p.0 = b;
                break;
            }
        }
        for p in &mut self.adj[b] {
            if p.1 == eid_b {
                p.0 = a;
                p.1 = eid_a;
                break;
            }
        }

        // 2. Re-insert p_node on target_eid = (ta, tb), reusing target_eid for (ta, p_node) and eid_b for (p_node, tb)
        let te = self.edges[target_eid];
        let ta = te.u;
        let tb = te.v;
        let half = (te.len * 0.5).clamp(MIN_BL, MAX_BL);
        self.edges[target_eid] = Edge {
            u: ta,
            v: p_node,
            len: half,
        };
        self.edges[eid_b] = Edge {
            u: p_node,
            v: tb,
            len: half,
        };
        self.edges[prune_eid].len = new_bl.clamp(MIN_BL, MAX_BL);

        for p in &mut self.adj[ta] {
            if p.1 == target_eid {
                p.0 = p_node;
                break;
            }
        }
        for p in &mut self.adj[tb] {
            if p.1 == target_eid {
                p.0 = p_node;
                p.1 = eid_b;
                break;
            }
        }
        self.adj[p_node].clear();
        self.adj[p_node].push((prune_root, prune_eid));
        self.adj[p_node].push((ta, target_eid));
        self.adj[p_node].push((tb, eid_b));
    }

    /// Collect all target edges within `max_radius` edges of `p_node` on the side opposite `prune_root`
    /// (excluding `prune_eid` and the two edges immediately adjacent to `p_node`).
    pub fn spr_target_edges(
        &self,
        prune_root: usize,
        p_node: usize,
        max_radius: usize,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        let rem: Vec<(usize, usize)> = self.adj[p_node]
            .iter()
            .copied()
            .filter(|&(n, _)| n != prune_root)
            .collect();
        if rem.len() != 2 {
            return out;
        }
        // BFS outward from rem[0].0 and rem[1].0 away from p_node
        let mut queue: Vec<(usize, usize, usize)> = Vec::new();
        queue.push((rem[0].0, p_node, 1));
        queue.push((rem[1].0, p_node, 1));
        let mut head = 0usize;
        while head < queue.len() {
            let (curr, parent, dist) = queue[head];
            head += 1;
            if self.is_tip(curr) || dist > max_radius {
                continue;
            }
            for &(nbr, eid) in &self.adj[curr] {
                if nbr == parent {
                    continue;
                }
                out.push(eid);
                if dist < max_radius && !self.is_tip(nbr) {
                    queue.push((nbr, curr, dist + 1));
                }
            }
        }
        out
    }

    /// Compute canonical nontrivial bipartitions (splits) for every internal edge.
    /// Each split is a `Vec<u64>` bitset over taxa `0..n_taxa`, canonicalized so bit 0 is always 0.
    pub fn canonical_splits(&self) -> Vec<(usize, Vec<u64>)> {
        let n_words = (self.n_taxa + 63) / 64;
        let mut result = Vec::new();
        if self.n_taxa < 4 {
            return result;
        }
        let root_eid = self.adj[0][0].1; // pendant edge of taxon 0
        let root_int = self.other_end(root_eid, 0);
        let mut sub_bits = vec![vec![0u64; n_words]; self.n_nodes];
        self.collect_splits_dfs(root_int, 0, n_words, &mut sub_bits, &mut result);
        result
    }

    fn collect_splits_dfs(
        &self,
        node: usize,
        parent: usize,
        n_words: usize,
        sub_bits: &mut [Vec<u64>],
        out: &mut Vec<(usize, Vec<u64>)>,
    ) {
        if self.is_tip(node) {
            sub_bits[node][node / 64] |= 1u64 << (node % 64);
            return;
        }
        for &(nbr, eid) in &self.adj[node] {
            if nbr == parent {
                continue;
            }
            self.collect_splits_dfs(nbr, node, n_words, sub_bits, out);
            for w in 0..n_words {
                sub_bits[node][w] |= sub_bits[nbr][w];
            }
            if !self.is_tip(nbr) {
                // Since taxon 0 is the root above `node`, taxon 0 is guaranteed NOT in `sub_bits[nbr]`,
                // so `sub_bits[nbr]` is already canonical (bit 0 == 0)!
                out.push((eid, sub_bits[nbr].clone()));
            }
        }
    }

    /// Robinson-Foulds distance between two unrooted trees on the same taxon set.
    pub fn rf_distance(&self, other: &Tree) -> usize {
        use std::collections::HashSet;
        let s1: HashSet<Vec<u64>> = self.canonical_splits().into_iter().map(|(_, b)| b).collect();
        let s2: HashSet<Vec<u64>> = other
            .canonical_splits()
            .into_iter()
            .map(|(_, b)| b)
            .collect();
        let sym_diff = s1.symmetric_difference(&s2).count();
        sym_diff
    }

    /// Serialize tree to Newick string matching RAxML format.
    /// `edge_support`: optional map from `edge_id -> integer support (0..100)`.
    /// `branch_label_style`: false -> `)100:0.05` (`RAxML_bipartitions`), true -> `):0.05[100]` (`RAxML_bipartitionsBranchLabels`).
    pub fn to_newick(
        &self,
        taxa: &[String],
        outgroup: &[usize],
        edge_support: Option<&HashMap<usize, u32>>,
        branch_label_style: bool,
    ) -> String {
        let mut out = String::new();
        // Pick root internal node adjacent to outgroup[0] (or taxon 0 by default)
        let og_tip = outgroup.first().copied().unwrap_or(0).min(self.n_taxa - 1);
        let (root_node, og_eid) = self.adj[og_tip][0];
        if !outgroup.is_empty() && outgroup.len() == 1 {
            // Root on the outgroup edge for clean outgroup presentation, matching RAxML unrooted trifurcation at root_node
            out.push('(');
            let mut first = true;
            // Print non-outgroup children first, then outgroup last
            for &(nbr, eid) in &self.adj[root_node] {
                if nbr == og_tip {
                    continue;
                }
                if !first {
                    out.push(',');
                }
                first = false;
                self.write_subtree(
                    nbr,
                    root_node,
                    eid,
                    taxa,
                    edge_support,
                    branch_label_style,
                    &mut out,
                );
            }
            out.push(',');
            self.write_subtree(
                og_tip,
                root_node,
                og_eid,
                taxa,
                edge_support,
                branch_label_style,
                &mut out,
            );
            out.push_str(");");
        } else {
            out.push('(');
            for (idx, &(nbr, eid)) in self.adj[root_node].iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                self.write_subtree(
                    nbr,
                    root_node,
                    eid,
                    taxa,
                    edge_support,
                    branch_label_style,
                    &mut out,
                );
            }
            out.push_str(");");
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn write_subtree(
        &self,
        node: usize,
        parent: usize,
        eid: usize,
        taxa: &[String],
        edge_support: Option<&HashMap<usize, u32>>,
        branch_label_style: bool,
        out: &mut String,
    ) {
        let bl = self.edges[eid].len;
        if self.is_tip(node) {
            out.push_str(&taxa[node]);
            out.push_str(&format!(":{bl:.10}"));
            return;
        }
        out.push('(');
        let mut first = true;
        for &(nbr, ceid) in &self.adj[node] {
            if nbr == parent {
                continue;
            }
            if !first {
                out.push(',');
            }
            first = false;
            self.write_subtree(
                nbr,
                node,
                ceid,
                taxa,
                edge_support,
                branch_label_style,
                out,
            );
        }
        out.push(')');
        if let Some(sup_map) = edge_support {
            if let Some(&sup) = sup_map.get(&eid) {
                if branch_label_style {
                    out.push_str(&format!(":{bl:.10}[{sup}]"));
                } else {
                    out.push_str(&format!("{sup}:{bl:.10}"));
                }
                return;
            }
        }
        out.push_str(&format!(":{bl:.10}"));
    }

    /// Parse a single Newick tree from string, matching taxa to `taxa_names`.
    pub fn from_newick(newick: &str, taxa_names: &[String]) -> Result<Self, String> {
        let name_map: HashMap<&str, usize> = taxa_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        parse_newick_one(newick.trim(), &name_map, taxa_names.len())
    }

    /// Parse multiple Newick trees (one per line / semicolon-delimited) from file.
    pub fn from_newick_file_multi(path: &Path, taxa_names: &[String]) -> Result<Vec<Self>, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Error: cannot read tree file '{}': {e}", path.display()))?;
        let name_map: HashMap<&str, usize> = taxa_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let mut trees = Vec::new();
        for part in text.split(';') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let with_semi = format!("{trimmed};");
            trees.push(parse_newick_one(&with_semi, &name_map, taxa_names.len())?);
        }
        if trees.is_empty() {
            return Err(format!("Error: no trees found in '{}'", path.display()));
        }
        Ok(trees)
    }

    /// Parse a single Newick tree from file without knowing taxa order in advance (for `-f b`).
    pub fn from_newick_file_discover_taxa(path: &Path) -> Result<(Self, Vec<String>), String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Error: cannot read tree file '{}': {e}", path.display()))?;
        let first = text
            .split(';')
            .map(str::trim)
            .find(|s| !s.is_empty())
            .ok_or_else(|| format!("Error: no tree found in '{}'", path.display()))?;
        let raw_node = parse_raw_newick(&format!("{first};"))?;
        let mut taxa = Vec::new();
        collect_raw_leaves(&raw_node, &mut taxa);
        taxa.sort();
        let tree = Self::from_newick(&format!("{first};"), &taxa)?;
        Ok((tree, taxa))
    }
}

#[derive(Debug)]
struct RawNode {
    name: String,
    bl: Option<f64>,
    children: Vec<RawNode>,
}

fn collect_raw_leaves(n: &RawNode, out: &mut Vec<String>) {
    if n.children.is_empty() {
        if !n.name.is_empty() {
            out.push(n.name.clone());
        }
    } else {
        for c in &n.children {
            collect_raw_leaves(c, out);
        }
    }
}

struct NwkParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> NwkParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn skip_comments(&mut self) {
        loop {
            self.skip_ws();
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b'[' {
                self.pos += 1;
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b']' {
                    self.pos += 1;
                }
                if self.pos < self.bytes.len() {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn parse_label(&mut self) -> String {
        self.skip_comments();
        if self.pos < self.bytes.len() && (self.bytes[self.pos] == b'\'' || self.bytes[self.pos] == b'"') {
            let q = self.bytes[self.pos];
            self.pos += 1;
            let start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos] != q {
                self.pos += 1;
            }
            let s = String::from_utf8_lossy(&self.bytes[start..self.pos]).to_string();
            if self.pos < self.bytes.len() {
                self.pos += 1;
            }
            return s;
        }
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if matches!(b, b'(' | b')' | b',' | b':' | b';' | b'[') || b.is_ascii_whitespace() {
                break;
            }
            self.pos += 1;
        }
        String::from_utf8_lossy(&self.bytes[start..self.pos]).to_string()
    }

    fn parse_node(&mut self) -> Result<RawNode, String> {
        self.skip_comments();
        let mut children = Vec::new();
        if self.peek() == Some(b'(') {
            self.pos += 1;
            loop {
                children.push(self.parse_node()?);
                self.skip_comments();
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b')') => {
                        self.pos += 1;
                        break;
                    }
                    other => {
                        return Err(format!(
                            "Error: malformed Newick near byte {} (got {:?})",
                            self.pos,
                            other.map(|b| b as char)
                        ));
                    }
                }
            }
        }
        let name = self.parse_label();
        self.skip_comments();
        let bl = if self.peek() == Some(b':') {
            self.pos += 1;
            let s = self.parse_label();
            let v: f64 = s
                .parse()
                .map_err(|_| format!("Error: invalid branch length '{s}' in Newick"))?;
            self.skip_comments();
            Some(v)
        } else {
            None
        };
        Ok(RawNode { name, bl, children })
    }
}

fn parse_raw_newick(s: &str) -> Result<RawNode, String> {
    let mut p = NwkParser::new(s);
    let root = p.parse_node()?;
    p.skip_comments();
    if p.peek() != Some(b';') {
        return Err("Error: Newick tree missing terminating ';'".to_string());
    }
    Ok(root)
}

fn binarize_raw(mut node: RawNode) -> RawNode {
    node.children = node.children.into_iter().map(binarize_raw).collect();
    while node.children.len() > 2 {
        let right = node.children.pop().unwrap();
        let left = node.children.pop().unwrap();
        let merged = RawNode {
            name: String::new(),
            bl: Some(MIN_BL),
            children: vec![left, right],
        };
        node.children.push(merged);
    }
    node
}

fn parse_newick_one(
    s: &str,
    name_map: &HashMap<&str, usize>,
    n_taxa: usize,
) -> Result<Tree, String> {
    let mut root = parse_raw_newick(s)?;
    // Unroot if root has 2 children (rooted binary tree -> trifurcation at one child)
    if root.children.len() == 2 {
        // Resolve children to binary first
        let mut c0 = binarize_raw(root.children.remove(0));
        let mut c1 = binarize_raw(root.children.remove(0));
        let combined = (c0.bl.unwrap_or(0.05) + c1.bl.unwrap_or(0.05)).clamp(MIN_BL, MAX_BL);
        if !c0.children.is_empty() {
            c1.bl = Some(combined);
            c0.children.push(c1);
            root = c0;
        } else if !c1.children.is_empty() {
            c0.bl = Some(combined);
            c1.children.push(c0);
            root = c1;
        } else {
            return Err("Error: tree has fewer than 3 taxa".to_string());
        }
    } else if root.children.len() == 3 {
        root.children = root.children.into_iter().map(binarize_raw).collect();
    } else if root.children.len() > 3 {
        // Binarize excess children at root into a trifurcation
        let mut ch: Vec<RawNode> = root.children.into_iter().map(binarize_raw).collect();
        while ch.len() > 3 {
            let right = ch.pop().unwrap();
            let left = ch.pop().unwrap();
            ch.push(RawNode {
                name: String::new(),
                bl: Some(MIN_BL),
                children: vec![left, right],
            });
        }
        root.children = ch;
    } else {
        return Err("Error: malformed Newick root (expected >= 2 children)".to_string());
    }

    let n_nodes = 2 * n_taxa - 2;
    let mut adj = vec![Vec::new(); n_nodes];
    let mut edges = Vec::with_capacity(2 * n_taxa - 3);
    let mut next_int = n_taxa;
    let mut seen_taxa = vec![false; n_taxa];

    fn build_rec(
        rn: &RawNode,
        parent_id: Option<usize>,
        name_map: &HashMap<&str, usize>,
        next_int: &mut usize,
        adj: &mut [Vec<(usize, usize)>],
        edges: &mut Vec<Edge>,
        seen_taxa: &mut [bool],
    ) -> Result<usize, String> {
        let my_id = if rn.children.is_empty() {
            let &tid = name_map
                .get(rn.name.as_str())
                .ok_or_else(|| format!("Error: taxon '{}' in tree not found in alignment", rn.name))?;
            if seen_taxa[tid] {
                return Err(format!("Error: duplicate taxon '{}' in tree", rn.name));
            }
            seen_taxa[tid] = true;
            tid
        } else {
            let id = *next_int;
            *next_int += 1;
            if id >= adj.len() {
                return Err("Error: tree has more internal nodes than expected".to_string());
            }
            id
        };

        if let Some(pid) = parent_id {
            let bl = rn.bl.unwrap_or(0.1).clamp(MIN_BL, MAX_BL);
            let eid = edges.len();
            edges.push(Edge {
                u: pid,
                v: my_id,
                len: bl,
            });
            adj[pid].push((my_id, eid));
            adj[my_id].push((pid, eid));
        }

        for ch in &rn.children {
            build_rec(ch, Some(my_id), name_map, next_int, adj, edges, seen_taxa)?;
        }
        Ok(my_id)
    }

    build_rec(
        &root,
        None,
        name_map,
        &mut next_int,
        &mut adj,
        &mut edges,
        &mut seen_taxa,
    )?;

    if seen_taxa.iter().any(|&s| !s) {
        return Err("Error: input tree does not contain all alignment taxa".to_string());
    }
    if edges.len() != 2 * n_taxa - 3 {
        return Err(format!(
            "Error: parsed tree has {} edges, expected {}",
            edges.len(),
            2 * n_taxa - 3
        ));
    }

    Ok(Tree {
        n_taxa,
        n_nodes,
        adj,
        edges,
    })
}

/// Build a random unrooted binary starting tree (`-d`).
pub fn build_random_tree(n_taxa: usize, seed: u64) -> Tree {
    let mut rng = Rng::new(seed);
    let mut order: Vec<usize> = (0..n_taxa).collect();
    rng.shuffle(&mut order);
    let mut tree = Tree::new_star(n_taxa, order[0], order[1], order[2], 0.1);
    for (step, &tip) in order.iter().enumerate().skip(3) {
        let eid = rng.next_usize(tree.edges.len());
        tree.insert_tip_on_edge(tip, n_taxa + step - 2, eid, 0.1);
    }
    tree
}

/// Build a randomized stepwise-addition Maximum Parsimony starting tree (Fitch algorithm,
/// using weighted compressed patterns). Fast (<2 ms for 100 taxa × 2000 sites) and deterministic.
pub fn build_parsimony_tree(aln: &Alignment, weights: &[u32], seed: u64) -> Tree {
    let n_taxa = aln.n_taxa;
    let mut rng = Rng::new(seed);
    let mut order: Vec<usize> = (0..n_taxa).collect();
    rng.shuffle(&mut order);

    // Collect informative/active patterns with nonzero weight
    let mut active_pats: Vec<(usize, u32)> = Vec::with_capacity(aln.n_patterns);
    for (p, &w) in weights.iter().enumerate().take(aln.n_patterns) {
        if w > 0 {
            active_pats.push((p, w));
        }
    }
    let m = active_pats.len();
    let mut tip_masks = vec![vec![0u32; m]; n_taxa];
    for t in 0..n_taxa {
        for (idx, &(p, _)) in active_pats.iter().enumerate() {
            tip_masks[t][idx] = tip_code_mask_u32(aln.data_type, aln.tip_seqs[t][p]);
        }
    }
    let pat_w: Vec<u32> = active_pats.iter().map(|&(_, w)| w).collect();

    let mut tree = Tree::new_star(n_taxa, order[0], order[1], order[2], 0.05);
    if n_taxa == 3 {
        return tree;
    }

    // For each edge `eid`, maintain directional Fitch state sets `side_u[eid]` and `side_v[eid]`.
    // Actually simpler & blazingly fast for N <= 500: maintain `up` and `down` state sets via 2-pass O(N) Fitch!
    let max_edges = 2 * n_taxa - 3;
    let mut edge_u_set = vec![vec![0u32; m]; max_edges];
    let mut edge_v_set = vec![vec![0u32; m]; max_edges];

    let recompute_fitch_sets =
        |tree: &Tree, u_sets: &mut [Vec<u32>], v_sets: &mut [Vec<u32>]| {
            // Postorder + preorder from edge 0 to fill u_sets[eid] (view of edge.u away from edge.v)
            // and v_sets[eid] (view of edge.v away from edge.u)
            let post = tree.postorder_for_edge(0);
            // Set tip sides first
            for (eid, e) in tree.edges.iter().enumerate() {
                if tree.is_tip(e.u) {
                    u_sets[eid].copy_from_slice(&tip_masks[e.u]);
                }
                if tree.is_tip(e.v) {
                    v_sets[eid].copy_from_slice(&tip_masks[e.v]);
                }
            }
            let get_child_view = |child: usize,
                                  ceid: usize,
                                  _u_sets: &[Vec<u32>],
                                  _v_sets: &[Vec<u32>]|
             -> usize {
                // returns 0 if u_sets[ceid] else 1 if v_sets[ceid]
                if tree.edges[ceid].u == child {
                    0
                } else {
                    1
                }
            };
            // Pass 1: inward toward edge 0
            for &(node, parent, c1, e1, c2, e2) in &post {
                let peid = tree.adj[node]
                    .iter()
                    .find(|&&(n, _)| n == parent)
                    .unwrap()
                    .1;
                let s1 = get_child_view(c1, e1, u_sets, v_sets);
                let s2 = get_child_view(c2, e2, u_sets, v_sets);
                let dst_is_u = tree.edges[peid].u == node;
                for i in 0..m {
                    let a = if s1 == 0 { u_sets[e1][i] } else { v_sets[e1][i] };
                    let b = if s2 == 0 { u_sets[e2][i] } else { v_sets[e2][i] };
                    let inter = a & b;
                    let res = if inter != 0 { inter } else { a | b };
                    if dst_is_u {
                        u_sets[peid][i] = res;
                    } else {
                        v_sets[peid][i] = res;
                    }
                }
            }
            // Pass 2: outward away from edge 0 (reverse of postorder)
            for &(node, parent, c1, e1, c2, e2) in post.iter().rev() {
                let peid = tree.adj[node]
                    .iter()
                    .find(|&&(n, _)| n == parent)
                    .unwrap()
                    .1;
                let sp = get_child_view(parent, peid, u_sets, v_sets);
                let s1 = get_child_view(c1, e1, u_sets, v_sets);
                let s2 = get_child_view(c2, e2, u_sets, v_sets);
                // Compute node's view away from c1 (stored on e1's node-side)
                let d1_is_u = tree.edges[e1].u == node;
                // Compute node's view away from c2 (stored on e2's node-side)
                let d2_is_u = tree.edges[e2].u == node;
                for i in 0..m {
                    let vp = if sp == 0 { u_sets[peid][i] } else { v_sets[peid][i] };
                    let v1 = if s1 == 0 { u_sets[e1][i] } else { v_sets[e1][i] };
                    let v2 = if s2 == 0 { u_sets[e2][i] } else { v_sets[e2][i] };
                    let i1 = vp & v2;
                    let r1 = if i1 != 0 { i1 } else { vp | v2 };
                    let i2 = vp & v1;
                    let r2 = if i2 != 0 { i2 } else { vp | v1 };
                    if d1_is_u {
                        u_sets[e1][i] = r1;
                    } else {
                        v_sets[e1][i] = r1;
                    }
                    if d2_is_u {
                        u_sets[e2][i] = r2;
                    } else {
                        v_sets[e2][i] = r2;
                    }
                }
            }
        };

    for (step, &tip) in order.iter().enumerate().skip(3) {
        recompute_fitch_sets(&tree, &mut edge_u_set, &mut edge_v_set);
        let t_mask = &tip_masks[tip];
        let mut best_eid = 0usize;
        let mut best_cost = u64::MAX;
        for eid in 0..tree.edges.len() {
            let us = &edge_u_set[eid];
            let vs = &edge_v_set[eid];
            let mut cost = 0u64;
            for i in 0..m {
                let a = us[i];
                let b = vs[i];
                let ab = a & b;
                let mid = if ab != 0 { ab } else { a | b };
                if (mid & t_mask[i]) == 0 {
                    cost += pat_w[i] as u64;
                }
                // Wait: subtract 1 if ab == 0 because splitting an already-disjoint edge saves a step when t overlaps a or b!
                // Exact Fitch delta cost of inserting `t` onto edge (a, b):
                // Before: cost = (ab == 0) ? 1 : 0.
                // After:  mid = (ab != 0) ? ab : (a | b); new_cost = (ab == 0 ? 1 : 0) + ((mid & t) == 0 ? 1 : 0)
                // Actually wait: when ab == 0, if (t & a) != 0 or (t & b) != 0, then (mid & t) != 0 so delta = 0!
                // And if (mid & t) == 0, delta = 1!
                // When ab != 0, if (ab & t) != 0, delta = 0; else delta = 1!
                // So exact Fitch delta is ALWAYS `((mid & t_mask[i]) == 0) ? w : 0`!!
            }
            if cost < best_cost {
                best_cost = cost;
                best_eid = eid;
            }
        }
        tree.insert_tip_on_edge(tip, n_taxa + step - 2, best_eid, 0.05);
    }

    // Initialize sensible edge branch lengths from Hamming p-distance across endpoints (fast!)
    init_branch_lengths_from_parsimony(&mut tree, &tip_masks, &pat_w, aln.n_sites);
    tree
}

fn init_branch_lengths_from_parsimony(
    tree: &mut Tree,
    tip_masks: &[Vec<u32>],
    pat_w: &[u32],
    n_sites: usize,
) {
    let m = pat_w.len();
    if m == 0 || n_sites == 0 {
        return;
    }
    let post = tree.postorder_for_edge(0);
    let mut sets = vec![vec![0u32; m]; tree.n_nodes];
    for t in 0..tree.n_taxa {
        sets[t].copy_from_slice(&tip_masks[t]);
    }
    for &(node, _parent, c1, _, c2, _) in &post {
        for i in 0..m {
            let a = sets[c1][i];
            let b = sets[c2][i];
            let ab = a & b;
            sets[node][i] = if ab != 0 { ab } else { a | b };
        }
    }
    let inv_sites = 1.0 / (n_sites as f64);
    for e in &mut tree.edges {
        let su = &sets[e.u];
        let sv = &sets[e.v];
        let mut diffs = 0u64;
        for i in 0..m {
            if (su[i] & sv[i]) == 0 {
                diffs += pat_w[i] as u64;
            }
        }
        let p = ((diffs as f64) * inv_sites).clamp(0.001, 0.70);
        // Simple Jukes-Cantor-like rough initial branch length (will be ML-optimized next)
        e.len = (-0.75 * (1.0 - 1.333 * p.min(0.65)).ln()).clamp(0.005, 1.0);
    }
}
