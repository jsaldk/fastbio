use crate::alignment::{Alignment, SeqType};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Edge {
    pub to: usize,
    pub length: f64,
    pub support: Option<String>,
}

/// Unrooted binary phylogenetic tree with `n_tips` tips (`0..n_tips-1`)
/// and `n_tips - 2` internal nodes (`n_tips..2*n_tips-3`).
#[derive(Debug, Clone)]
pub struct UnrootedTree {
    pub n_tips: usize,
    pub names: Vec<String>,
    pub adj: Vec<Vec<Edge>>,
}

impl UnrootedTree {
    pub fn n_nodes(&self) -> usize {
        self.adj.len()
    }

    pub fn is_tip(&self, u: usize) -> bool {
        u < self.n_tips
    }

    pub fn internal_slot(&self, u: usize) -> usize {
        debug_assert!(u >= self.n_tips);
        u - self.n_tips
    }

    pub fn n_internal(&self) -> usize {
        self.n_tips.saturating_sub(2)
    }

    pub fn get_edge_len(&self, u: usize, v: usize) -> f64 {
        for e in &self.adj[u] {
            if e.to == v {
                return e.length;
            }
        }
        panic!("Edge ({}, {}) not found in tree", u, v);
    }

    pub fn set_edge_len(&mut self, u: usize, v: usize, len: f64) {
        let mut found = 0;
        for e in &mut self.adj[u] {
            if e.to == v {
                e.length = len;
                found += 1;
                break;
            }
        }
        for e in &mut self.adj[v] {
            if e.to == u {
                e.length = len;
                found += 1;
                break;
            }
        }
        debug_assert_eq!(found, 2);
    }

    pub fn set_edge_support(&mut self, u: usize, v: usize, sup: String) {
        for e in &mut self.adj[u] {
            if e.to == v {
                e.support = Some(sup.clone());
                break;
            }
        }
        for e in &mut self.adj[v] {
            if e.to == u {
                e.support = Some(sup);
                break;
            }
        }
    }

    /// Return the other 2 neighbors of internal node `u` excluding `parent`.
    pub fn other_two(&self, u: usize, parent: usize) -> [(usize, f64); 2] {
        let mut out = [(0usize, 0.0f64); 2];
        let mut idx = 0;
        for e in &self.adj[u] {
            if e.to != parent {
                out[idx] = (e.to, e.length);
                idx += 1;
            }
        }
        debug_assert_eq!(idx, 2);
        out
    }

    pub fn all_edges(&self) -> Vec<(usize, usize)> {
        let mut edges = Vec::with_capacity(2 * self.n_tips.saturating_sub(3));
        for u in 0..self.adj.len() {
            for e in &self.adj[u] {
                if u < e.to {
                    edges.push((u, e.to));
                }
            }
        }
        edges
    }

    pub fn internal_edges(&self) -> Vec<(usize, usize)> {
        let mut edges = Vec::with_capacity(self.n_tips.saturating_sub(3));
        for u in self.n_tips..self.adj.len() {
            for e in &self.adj[u] {
                if e.to >= self.n_tips && u < e.to {
                    edges.push((u, e.to));
                }
            }
        }
        edges
    }

    pub fn total_length(&self) -> f64 {
        let mut sum = 0.0;
        for (u, v) in self.all_edges() {
            sum += self.get_edge_len(u, v);
        }
        sum
    }

    pub fn internal_length(&self) -> f64 {
        let mut sum = 0.0;
        for (u, v) in self.internal_edges() {
            sum += self.get_edge_len(u, v);
        }
        sum
    }

    /// Perform an NNI swap across internal edge `(u, v)`:
    /// `u` currently connects to `(v, a, b)` and `v` connects to `(u, c, d)`.
    /// Swaps `b` (on `u`) with `swap_v` (`c` or `d`, on `v`).
    pub fn apply_nni(&mut self, u: usize, v: usize, b: usize, w: usize) {
        let lb = self.get_edge_len(u, b);
        let lw = self.get_edge_len(v, w);
        // Replace b with w in adj[u]
        for e in &mut self.adj[u] {
            if e.to == b {
                e.to = w;
                e.length = lw;
                e.support = None;
                break;
            }
        }
        // Replace w with b in adj[v]
        for e in &mut self.adj[v] {
            if e.to == w {
                e.to = b;
                e.length = lb;
                e.support = None;
                break;
            }
        }
        // Update parent pointers on b and w
        for e in &mut self.adj[b] {
            if e.to == u {
                e.to = v;
                e.length = lb;
                break;
            }
        }
        for e in &mut self.adj[w] {
            if e.to == v {
                e.to = u;
                e.length = lw;
                break;
            }
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_tips < 3 {
            return Err("Tree has fewer than 3 tips".to_string());
        }
        let expected_nodes = 2 * self.n_tips - 2;
        if self.adj.len() != expected_nodes {
            return Err(format!(
                "Tree has {} nodes, expected {} for {} tips",
                self.adj.len(),
                expected_nodes,
                self.n_tips
            ));
        }
        for t in 0..self.n_tips {
            if self.adj[t].len() != 1 {
                return Err(format!("Tip {} has degree {} != 1", t, self.adj[t].len()));
            }
        }
        for u in self.n_tips..expected_nodes {
            if self.adj[u].len() != 3 {
                return Err(format!(
                    "Internal node {} has degree {} != 3",
                    u,
                    self.adj[u].len()
                ));
            }
        }
        // Check connectivity via DFS
        let mut vis = vec![false; expected_nodes];
        let mut stack = vec![0usize];
        vis[0] = true;
        let mut count = 0;
        while let Some(u) = stack.pop() {
            count += 1;
            for e in &self.adj[u] {
                if !vis[e.to] {
                    vis[e.to] = true;
                    stack.push(e.to);
                }
            }
        }
        if count != expected_nodes {
            return Err("Tree is disconnected".to_string());
        }
        Ok(())
    }

    /// Format as standard Newick string, optionally rooted at `outgroup` taxon name.
    pub fn to_newick(&self, outgroup: Option<&str>) -> String {
        let root_tip = if let Some(og) = outgroup {
            self.names.iter().position(|n| n == og).unwrap_or(0)
        } else {
            0
        };
        let root_internal = self.adj[root_tip][0].to;
        let mut out = String::new();
        out.push('(');
        let mut first = true;
        // Emit root_tip first, then the other two subtrees of root_internal
        for e in &self.adj[root_internal] {
            if e.to == root_tip {
                if !first {
                    out.push(',');
                }
                first = false;
                out.push_str(&format_label(&self.names[root_tip]));
                out.push_str(&format!(":{:.10}", e.length));
            }
        }
        for e in &self.adj[root_internal] {
            if e.to != root_tip {
                if !first {
                    out.push(',');
                }
                first = false;
                self.write_subtree(e.to, root_internal, e.length, e.support.as_deref(), &mut out);
            }
        }
        out.push_str(");");
        out
    }

    fn write_subtree(
        &self,
        u: usize,
        parent: usize,
        edge_len: f64,
        support: Option<&str>,
        out: &mut String,
    ) {
        if self.is_tip(u) {
            out.push_str(&format_label(&self.names[u]));
            out.push_str(&format!(":{:.10}", edge_len));
            return;
        }
        out.push('(');
        let mut first = true;
        for e in &self.adj[u] {
            if e.to != parent {
                if !first {
                    out.push(',');
                }
                first = false;
                self.write_subtree(e.to, u, e.length, e.support.as_deref(), out);
            }
        }
        out.push(')');
        if let Some(sup) = support {
            out.push_str(sup);
        }
        out.push_str(&format!(":{:.10}", edge_len));
    }

    pub fn from_newick_file(path: &Path, taxon_names: &[String]) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read tree file '{}': {}", path.display(), e))?;
        Self::from_newick(&text, taxon_names)
    }

    pub fn from_newick(text: &str, taxon_names: &[String]) -> Result<Self, String> {
        let mut parser = NwkParser::new(text);
        let root = parser.parse_tree()?;

        let n_tips = taxon_names.len();
        let name_to_id: HashMap<&str, usize> = taxon_names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();

        // Build raw adjacency list first
        let mut raw_adj: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut raw_tip_id: Vec<Option<usize>> = Vec::new();
        let mut seen_tips = vec![false; n_tips];

        fn build_raw(
            node: &NwkNode,
            parent: Option<(usize, f64)>,
            name_to_id: &HashMap<&str, usize>,
            seen_tips: &mut [bool],
            raw_adj: &mut Vec<Vec<(usize, f64)>>,
            raw_tip_id: &mut Vec<Option<usize>>,
        ) -> Result<usize, String> {
            let my_id = raw_adj.len();
            raw_adj.push(Vec::new());
            if node.children.is_empty() {
                let Some(&tid) = name_to_id.get(node.name.as_str()) else {
                    return Err(format!("Tree taxon '{}' not found in alignment", node.name));
                };
                if seen_tips[tid] {
                    return Err(format!("Duplicate taxon '{}' in tree", node.name));
                }
                seen_tips[tid] = true;
                raw_tip_id.push(Some(tid));
            } else {
                raw_tip_id.push(None);
            }
            if let Some((p, len)) = parent {
                raw_adj[my_id].push((p, len));
                raw_adj[p].push((my_id, len));
            }
            for ch in &node.children {
                let len = ch.length.unwrap_or(0.1).max(1e-6);
                build_raw(ch, Some((my_id, len)), name_to_id, seen_tips, raw_adj, raw_tip_id)?;
            }
            Ok(my_id)
        }

        build_raw(
            &root,
            None,
            &name_to_id,
            &mut seen_tips,
            &mut raw_adj,
            &mut raw_tip_id,
        )?;

        for (i, &seen) in seen_tips.iter().enumerate() {
            if !seen {
                return Err(format!(
                    "Alignment taxon '{}' missing from tree",
                    taxon_names[i]
                ));
            }
        }

        // Collapse degree-2 nodes (e.g. bifurcating root) by merging incident edges
        let mut alive = vec![true; raw_adj.len()];
        loop {
            let mut collapsed = false;
            for u in 0..raw_adj.len() {
                if alive[u] && raw_tip_id[u].is_none() && raw_adj[u].len() == 2 {
                    let (a, la) = raw_adj[u][0];
                    let (b, lb) = raw_adj[u][1];
                    let merged = (la + lb).max(1e-6);
                    for e in &mut raw_adj[a] {
                        if e.0 == u {
                            *e = (b, merged);
                            break;
                        }
                    }
                    for e in &mut raw_adj[b] {
                        if e.0 == u {
                            *e = (a, merged);
                            break;
                        }
                    }
                    raw_adj[u].clear();
                    alive[u] = false;
                    collapsed = true;
                    break;
                }
            }
            if !collapsed {
                break;
            }
        }

        // Resolve any polytomy (degree > 3) deterministically with tiny 1e-6 branches
        loop {
            let mut split = false;
            for u in 0..raw_adj.len() {
                if alive[u] && raw_tip_id[u].is_none() && raw_adj[u].len() > 3 {
                    let last = raw_adj[u].pop().unwrap();
                    let prev = raw_adj[u].pop().unwrap();
                    let w = raw_adj.len();
                    raw_adj.push(vec![(u, 1e-6), prev, last]);
                    raw_tip_id.push(None);
                    alive.push(true);
                    raw_adj[u].push((w, 1e-6));
                    for &(ch, _) in &[prev, last] {
                        for e in &mut raw_adj[ch] {
                            if e.0 == u {
                                e.0 = w;
                                break;
                            }
                        }
                    }
                    split = true;
                    break;
                }
            }
            if !split {
                break;
            }
        }

        // Remap nodes so tips are 0..n_tips-1 and internals are n_tips..2*n_tips-3
        let mut remap = vec![usize::MAX; raw_adj.len()];
        let mut next_int = n_tips;
        for u in 0..raw_adj.len() {
            if !alive[u] {
                continue;
            }
            if let Some(tid) = raw_tip_id[u] {
                remap[u] = tid;
            } else {
                remap[u] = next_int;
                next_int += 1;
            }
        }
        let expected_nodes = 2 * n_tips - 2;
        if next_int != expected_nodes {
            return Err(format!(
                "Malformed tree topology: got {} nodes after unrooting, expected {}",
                next_int, expected_nodes
            ));
        }

        let mut adj = vec![Vec::new(); expected_nodes];
        for u in 0..raw_adj.len() {
            if !alive[u] {
                continue;
            }
            let ru = remap[u];
            for &(v, len) in &raw_adj[u] {
                adj[ru].push(Edge {
                    to: remap[v],
                    length: len.clamp(1e-6, 100.0),
                    support: None,
                });
            }
        }

        let tree = Self {
            n_tips,
            names: taxon_names.to_vec(),
            adj,
        };
        tree.validate()?;
        Ok(tree)
    }

    /// Build a fast, high-quality BioNJ starting tree (Gascuel 1997) from pairwise distances.
    pub fn build_bionj(aln: &Alignment) -> Self {
        let n = aln.n_taxa;
        if n == 3 {
            let d = pairwise_distances(aln);
            let l0 = (0.5 * (d[1] + d[2] - d[5])).clamp(1e-6, 10.0);
            let l1 = (0.5 * (d[1] + d[5] - d[2])).clamp(1e-6, 10.0);
            let l2 = (0.5 * (d[2] + d[5] - d[1])).clamp(1e-6, 10.0);
            let mut adj = vec![Vec::new(); 4];
            adj[0].push(Edge { to: 3, length: l0, support: None });
            adj[1].push(Edge { to: 3, length: l1, support: None });
            adj[2].push(Edge { to: 3, length: l2, support: None });
            adj[3].push(Edge { to: 0, length: l0, support: None });
            adj[3].push(Edge { to: 1, length: l1, support: None });
            adj[3].push(Edge { to: 2, length: l2, support: None });
            return Self {
                n_tips: 3,
                names: aln.names.clone(),
                adj,
            };
        }
        Self::build_bionj_clean(aln)
    }

    fn build_bionj_clean(aln: &Alignment) -> Self {
        let n = aln.n_taxa;
        let mut dist = pairwise_distances(aln);
        let mut var = dist.clone();
        // (tree_node_id, dist_matrix_row)
        let mut active: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
        let mut adj = vec![Vec::new(); 2 * n - 2];
        let mut next_node = n;

        while active.len() > 3 {
            let r = active.len();
            let mut row_sum = vec![0.0f64; r];
            for i in 0..r {
                let si = active[i].1;
                let mut s = 0.0;
                for j in 0..r {
                    if i != j {
                        s += dist[si * n + active[j].1];
                    }
                }
                row_sum[i] = s;
            }

            let mut best_q = f64::INFINITY;
            let mut bi = 0usize;
            let mut bj = 1usize;
            let rf = (r - 2) as f64;
            for i in 0..r {
                let si = active[i].1;
                for j in (i + 1)..r {
                    let sj = active[j].1;
                    let q = rf * dist[si * n + sj] - row_sum[i] - row_sum[j];
                    if q < best_q {
                        best_q = q;
                        bi = i;
                        bj = j;
                    }
                }
            }

            let (nu, su) = active[bi];
            let (nv, sv) = active[bj];
            let duv = dist[su * n + sv];
            let vuv = var[su * n + sv];
            let mut lu = 0.5 * duv + (row_sum[bi] - row_sum[bj]) / (2.0 * rf);
            let mut lv = duv - lu;
            if lu < 0.0 {
                lv = (lv + lu).max(1e-6);
                lu = 1e-6;
            }
            if lv < 0.0 {
                lu = (lu + lv).max(1e-6);
                lv = 1e-6;
            }
            lu = lu.clamp(1e-6, 10.0);
            lv = lv.clamp(1e-6, 10.0);

            let nw = next_node;
            next_node += 1;
            adj[nw].push(Edge { to: nu, length: lu, support: None });
            adj[nu].push(Edge { to: nw, length: lu, support: None });
            adj[nw].push(Edge { to: nv, length: lv, support: None });
            adj[nv].push(Edge { to: nw, length: lv, support: None });

            let lambda = if vuv <= 1e-12 {
                0.5
            } else {
                let mut diff_sum = 0.0;
                for (k, &(_, sk)) in active.iter().enumerate() {
                    if k != bi && k != bj {
                        diff_sum += var[sv * n + sk] - var[su * n + sk];
                    }
                }
                (0.5 + diff_sum / (2.0 * rf * vuv)).clamp(0.0, 1.0)
            };

            // Update matrix row `su` to represent the merged node `nw`
            for (k, &(_, sk)) in active.iter().enumerate() {
                if k != bi && k != bj {
                    let duk = dist[su * n + sk];
                    let dvk = dist[sv * n + sk];
                    let dwk = (lambda * (duk - lu) + (1.0 - lambda) * (dvk - lv)).max(0.0);
                    let vuk = var[su * n + sk];
                    let vvk = var[sv * n + sk];
                    let vwk = (lambda * vuk + (1.0 - lambda) * vvk
                        - lambda * (1.0 - lambda) * vuv)
                        .max(0.0);
                    dist[su * n + sk] = dwk;
                    dist[sk * n + su] = dwk;
                    var[su * n + sk] = vwk;
                    var[sk * n + su] = vwk;
                }
            }
            active[bi] = (nw, su);
            active.remove(bj);
        }

        // Join final 3 active nodes at the last internal node
        let (n0, s0) = active[0];
        let (n1, s1) = active[1];
        let (n2, s2) = active[2];
        let d01 = dist[s0 * n + s1];
        let d02 = dist[s0 * n + s2];
        let d12 = dist[s1 * n + s2];
        let l0 = (0.5 * (d01 + d02 - d12)).clamp(1e-6, 10.0);
        let l1 = (0.5 * (d01 + d12 - d02)).clamp(1e-6, 10.0);
        let l2 = (0.5 * (d02 + d12 - d01)).clamp(1e-6, 10.0);

        let root = next_node;
        for &(c, len) in &[(n0, l0), (n1, l1), (n2, l2)] {
            adj[root].push(Edge { to: c, length: len, support: None });
            adj[c].push(Edge { to: root, length: len, support: None });
        }

        Self {
            n_tips: n,
            names: aln.names.clone(),
            adj,
        }
    }

    pub fn build_random(aln: &Alignment, seed: u64) -> Self {
        let n = aln.n_taxa;
        let mut rng = seed ^ 0x9E3779B97F4A7C15;
        let mut next_u64 = || {
            rng = rng.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        };
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }

        let mut adj = vec![Vec::new(); 2 * n - 2];
        let r0 = n;
        for k in 0..3 {
            let t = perm[k];
            adj[r0].push(Edge { to: t, length: 0.1, support: None });
            adj[t].push(Edge { to: r0, length: 0.1, support: None });
        }
        let mut edges = vec![(r0, perm[0]), (r0, perm[1]), (r0, perm[2])];
        let mut next_int = n + 1;
        for &t in &perm[3..] {
            let ei = (next_u64() as usize) % edges.len();
            let (u, v) = edges[ei];
            let w = next_int;
            next_int += 1;
            // Split edge (u, v) by inserting w and attaching tip t
            for e in &mut adj[u] {
                if e.to == v {
                    e.to = w;
                    e.length = 0.05;
                    break;
                }
            }
            for e in &mut adj[v] {
                if e.to == u {
                    e.to = w;
                    e.length = 0.05;
                    break;
                }
            }
            adj[w].push(Edge { to: u, length: 0.05, support: None });
            adj[w].push(Edge { to: v, length: 0.05, support: None });
            adj[w].push(Edge { to: t, length: 0.1, support: None });
            adj[t].push(Edge { to: w, length: 0.1, support: None });
            edges[ei] = (u, w);
            edges.push((w, v));
            edges.push((w, t));
        }

        Self {
            n_tips: n,
            names: aln.names.clone(),
            adj,
        }
    }

    /// Canonical nontrivial bipartitions (each split represented as sorted bitset containing tip 0).
    pub fn bipartitions(&self) -> HashSet<Vec<u64>> {
        let words = (self.n_tips + 63) / 64;
        let mut splits = HashSet::new();
        for (u, v) in self.internal_edges() {
            let mut bits = vec![0u64; words];
            let mut stack = vec![(u, v)];
            while let Some((cur, par)) = stack.pop() {
                if self.is_tip(cur) {
                    bits[cur / 64] |= 1u64 << (cur % 64);
                } else {
                    for e in &self.adj[cur] {
                        if e.to != par {
                            stack.push((e.to, cur));
                        }
                    }
                }
            }
            // Canonicalize so tip 0 is always in the set
            if (bits[0] & 1) == 0 {
                for w in 0..words {
                    bits[w] = !bits[w];
                }
                let rem = self.n_tips % 64;
                if rem != 0 {
                    bits[words - 1] &= (1u64 << rem) - 1;
                }
            }
            splits.insert(bits);
        }
        splits
    }

    /// Symmetric Robinson-Foulds distance between two unrooted trees on identical taxa.
    pub fn rf_distance(&self, other: &Self) -> usize {
        let a = self.bipartitions();
        let b = other.bipartitions();
        a.symmetric_difference(&b).count()
    }
}

fn pairwise_distances(aln: &Alignment) -> Vec<f64> {
    let n = aln.n_taxa;
    let s = aln.n_patterns;
    let m = aln.seq_type.num_states() as u8;
    let mut dist = vec![0.0f64; n * n];
    let factor = match aln.seq_type {
        SeqType::Dna => 0.75,
        SeqType::Aa => 19.0 / 20.0,
    };

    for i in 0..n {
        let si = &aln.tip_states[i];
        for j in (i + 1)..n {
            let sj = &aln.tip_states[j];
            let mut diff = 0.0f64;
            let mut valid = 0.0f64;
            for p in 0..s {
                let a = si[p];
                let b = sj[p];
                if a < m && b < m {
                    let w = aln.pat_weights[p];
                    valid += w;
                    if a != b {
                        diff += w;
                    }
                }
            }
            let p_diff = if valid > 0.0 { diff / valid } else { 0.5 };
            let d = if p_diff < factor * 0.98 {
                -factor * (1.0 - p_diff / factor).ln()
            } else {
                3.0
            };
            dist[i * n + j] = d;
            dist[j * n + i] = d;
        }
    }
    dist
}

fn format_label(name: &str) -> String {
    if name
        .bytes()
        .any(|b| matches!(b, b' ' | b'(' | b')' | b',' | b':' | b';' | b'[' | b']'))
    {
        format!("'{}'", name.replace('\'', "''"))
    } else {
        name.to_string()
    }
}

#[derive(Debug)]
struct NwkNode {
    name: String,
    length: Option<f64>,
    children: Vec<NwkNode>,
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

    fn skip_ws_and_comments(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else if b == b'[' {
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

    fn parse_tree(&mut self) -> Result<NwkNode, String> {
        self.skip_ws_and_comments();
        let node = self.parse_subtree()?;
        self.skip_ws_and_comments();
        if self.pos >= self.bytes.len() || self.bytes[self.pos] != b';' {
            return Err("Malformed Newick tree: missing trailing ';'".to_string());
        }
        Ok(node)
    }

    fn parse_subtree(&mut self) -> Result<NwkNode, String> {
        self.skip_ws_and_comments();
        let mut children = Vec::new();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'(' {
            self.pos += 1;
            loop {
                children.push(self.parse_subtree()?);
                self.skip_ws_and_comments();
                if self.pos >= self.bytes.len() {
                    return Err("Malformed Newick tree: unexpected EOF inside '('".to_string());
                }
                if self.bytes[self.pos] == b',' {
                    self.pos += 1;
                } else if self.bytes[self.pos] == b')' {
                    self.pos += 1;
                    break;
                } else {
                    return Err(format!(
                        "Malformed Newick tree: expected ',' or ')' at byte {}",
                        self.pos
                    ));
                }
            }
        }
        self.skip_ws_and_comments();
        let name = self.parse_label()?;
        self.skip_ws_and_comments();
        let length = if self.pos < self.bytes.len() && self.bytes[self.pos] == b':' {
            self.pos += 1;
            self.skip_ws_and_comments();
            Some(self.parse_number()?)
        } else {
            None
        };
        Ok(NwkNode {
            name,
            length,
            children,
        })
    }

    fn parse_label(&mut self) -> Result<String, String> {
        if self.pos >= self.bytes.len() {
            return Ok(String::new());
        }
        if self.bytes[self.pos] == b'\'' {
            self.pos += 1;
            let mut out = String::new();
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                self.pos += 1;
                if b == b'\'' {
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b'\'' {
                        out.push('\'');
                        self.pos += 1;
                    } else {
                        return Ok(out);
                    }
                } else {
                    out.push(b as char);
                }
            }
            return Err("Malformed Newick tree: unterminated quoted label".to_string());
        }
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if matches!(b, b'(' | b')' | b',' | b':' | b';' | b'[') || b.is_ascii_whitespace() {
                break;
            }
            self.pos += 1;
        }
        Ok(String::from_utf8_lossy(&self.bytes[start..self.pos]).to_string())
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if matches!(b, b'(' | b')' | b',' | b':' | b';' | b'[') || b.is_ascii_whitespace() {
                break;
            }
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "Invalid UTF-8 in branch length".to_string())?;
        s.parse::<f64>()
            .map_err(|_| format!("Invalid Newick branch length '{}'", s))
    }
}
