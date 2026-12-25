use crate::knn::exact_knn;
use crate::metric::MetricSpace;
use std::cmp::Ordering;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct HdbscanResult {
    pub n: usize,
    pub n_clusters: usize,
    pub n_noise: usize,
    pub mst_total_weight: f64,
    pub core_distances: Vec<f64>,
    pub labels: Vec<i32>,
    pub probabilities: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
struct MstEdge {
    u: u32,
    v: u32,
    weight: f64,
}

#[derive(Clone, Copy, Debug)]
struct LinkageRow {
    left: usize,
    right: usize,
    dist: f64,
    size: usize,
}

#[derive(Clone, Debug)]
struct CondensedEntry {
    parent: usize,
    child: usize,
    lambda_val: f64,
    child_size: usize,
}

struct UnionFind {
    parent: Vec<usize>,
    size: Vec<usize>,
    cluster_id: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
            cluster_id: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize, new_cluster_id: usize) -> (usize, usize, usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        let ca = self.cluster_id[ra];
        let cb = self.cluster_id[rb];
        let new_size = self.size[ra] + self.size[rb];
        if self.size[ra] < self.size[rb] {
            self.parent[ra] = rb;
            self.size[rb] = new_size;
            self.cluster_id[rb] = new_cluster_id;
        } else {
            self.parent[rb] = ra;
            self.size[ra] = new_size;
            self.cluster_id[ra] = new_cluster_id;
        }
        let (left, right) = if ca < cb { (ca, cb) } else { (cb, ca) };
        (left, right, new_size)
    }
}

#[inline]
fn cmp_f64_idx(w1: f64, i1: usize, w2: f64, i2: usize) -> Ordering {
    let a = if w1 == 0.0 { 0.0 } else { w1 };
    let b = if w2 == 0.0 { 0.0 } else { w2 };
    a.total_cmp(&b).then_with(|| i1.cmp(&i2))
}

fn prim_mst(space: &MetricSpace, core: &[f64]) -> (Vec<MstEdge>, f64) {
    let n = space.rows;
    let mut in_tree = vec![false; n];
    let mut best_weight = vec![f64::INFINITY; n];
    let mut best_parent = vec![0u32; n];
    let mut edges = Vec::with_capacity(n.saturating_sub(1));
    let mut total_weight = 0.0f64;

    in_tree[0] = true;
    let mut current = 0usize;

    for _step in 1..n {
        let mut next_node = usize::MAX;
        let mut next_w = f64::INFINITY;
        let core_cur = core[current];
        for j in 0..n {
            if in_tree[j] {
                continue;
            }
            let d = space.distance(current, j) as f64;
            let c = core_cur.max(core[j]);
            let mrd = if d > c { d } else { c };
            if mrd < best_weight[j] {
                best_weight[j] = mrd;
                best_parent[j] = current as u32;
            }
            let cand = best_weight[j];
            if next_node == usize::MAX
                || cmp_f64_idx(cand, j, next_w, next_node) == Ordering::Less
            {
                next_w = cand;
                next_node = j;
            }
        }
        in_tree[next_node] = true;
        let u = best_parent[next_node];
        let v = next_node as u32;
        let (lo, hi) = if u < v { (u, v) } else { (v, u) };
        edges.push(MstEdge {
            u: lo,
            v: hi,
            weight: next_w,
        });
        total_weight += next_w;
        current = next_node;
    }

    (edges, total_weight)
}

fn build_single_linkage(n: usize, mst_edges: &mut [MstEdge]) -> Vec<LinkageRow> {
    mst_edges.sort_unstable_by(|a, b| {
        let wa = if a.weight == 0.0 { 0.0 } else { a.weight };
        let wb = if b.weight == 0.0 { 0.0 } else { b.weight };
        wa.total_cmp(&wb)
            .then_with(|| a.u.cmp(&b.u))
            .then_with(|| a.v.cmp(&b.v))
    });

    let mut uf = UnionFind::new(n);
    let mut linkage = Vec::with_capacity(mst_edges.len());
    for (idx, edge) in mst_edges.iter().enumerate() {
        let (left, right, size) = uf.union(edge.u as usize, edge.v as usize, n + idx);
        linkage.push(LinkageRow {
            left,
            right,
            dist: edge.weight,
            size,
        });
    }
    linkage
}

fn subtree_leaves(linkage: &[LinkageRow], n: usize, node: usize, out: &mut Vec<usize>) {
    let mut stack = vec![node];
    while let Some(cur) = stack.pop() {
        if cur < n {
            out.push(cur);
        } else {
            let row = linkage[cur - n];
            stack.push(row.left);
            stack.push(row.right);
        }
    }
}

fn node_size(linkage: &[LinkageRow], n: usize, node: usize) -> usize {
    if node < n {
        1
    } else {
        linkage[node - n].size
    }
}

fn condense_tree(
    linkage: &[LinkageRow],
    n: usize,
    min_cluster_size: usize,
) -> (Vec<CondensedEntry>, usize) {
    let root = n + linkage.len() - 1;
    let mut entries: Vec<CondensedEntry> = Vec::new();
    let mut relabel: HashMap<usize, usize> = HashMap::new();
    let mut next_cluster_id = n;
    relabel.insert(root, next_cluster_id);
    next_cluster_id += 1;

    let mut stack: Vec<usize> = vec![root];
    let mut leaves_buf: Vec<usize> = Vec::new();
    let mut ignore: HashMap<usize, bool> = HashMap::new();

    while let Some(node) = stack.pop() {
        if node < n || ignore.contains_key(&node) {
            continue;
        }
        let parent_id = relabel[&node];
        let row = linkage[node - n];
        let left = row.left;
        let right = row.right;
        let lambda_val = if row.dist > 0.0 {
            1.0 / row.dist
        } else {
            f64::INFINITY
        };

        let left_count = node_size(linkage, n, left);
        let right_count = node_size(linkage, n, right);

        if left_count >= min_cluster_size && right_count >= min_cluster_size {
            let left_id = next_cluster_id;
            next_cluster_id += 1;
            let right_id = next_cluster_id;
            next_cluster_id += 1;
            relabel.insert(left, left_id);
            relabel.insert(right, right_id);
            entries.push(CondensedEntry {
                parent: parent_id,
                child: left_id,
                lambda_val,
                child_size: left_count,
            });
            entries.push(CondensedEntry {
                parent: parent_id,
                child: right_id,
                lambda_val,
                child_size: right_count,
            });
            stack.push(right);
            stack.push(left);
        } else if left_count < min_cluster_size && right_count < min_cluster_size {
            leaves_buf.clear();
            subtree_leaves(linkage, n, left, &mut leaves_buf);
            for &leaf in &leaves_buf {
                entries.push(CondensedEntry {
                    parent: parent_id,
                    child: leaf,
                    lambda_val,
                    child_size: 1,
                });
                ignore.insert(leaf, true);
            }
            leaves_buf.clear();
            subtree_leaves(linkage, n, right, &mut leaves_buf);
            for &leaf in &leaves_buf {
                entries.push(CondensedEntry {
                    parent: parent_id,
                    child: leaf,
                    lambda_val,
                    child_size: 1,
                });
                ignore.insert(leaf, true);
            }
        } else if left_count < min_cluster_size {
            relabel.insert(right, parent_id);
            stack.push(right);
            leaves_buf.clear();
            subtree_leaves(linkage, n, left, &mut leaves_buf);
            for &leaf in &leaves_buf {
                entries.push(CondensedEntry {
                    parent: parent_id,
                    child: leaf,
                    lambda_val,
                    child_size: 1,
                });
                ignore.insert(leaf, true);
            }
        } else {
            relabel.insert(left, parent_id);
            stack.push(left);
            leaves_buf.clear();
            subtree_leaves(linkage, n, right, &mut leaves_buf);
            for &leaf in &leaves_buf {
                entries.push(CondensedEntry {
                    parent: parent_id,
                    child: leaf,
                    lambda_val,
                    child_size: 1,
                });
                ignore.insert(leaf, true);
            }
        }
    }

    (entries, next_cluster_id - n)
}

fn extract_eom(
    entries: &[CondensedEntry],
    n: usize,
    n_condensed: usize,
) -> (Vec<i32>, Vec<f32>, usize) {
    let root_id = n;
    let mut labels = vec![-1i32; n];
    let mut probs = vec![0.0f32; n];
    if n_condensed == 0 || entries.is_empty() {
        return (labels, probs, 0);
    }

    let mut birth_lambda = vec![0.0f64; n_condensed];
    let mut children_clusters: Vec<Vec<usize>> = vec![Vec::new(); n_condensed];
    let mut children_points: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_condensed];
    let mut stability = vec![0.0f64; n_condensed];

    for e in entries {
        let pid = e.parent - n;
        if e.child_size > 1 {
            let cid = e.child - n;
            birth_lambda[cid] = e.lambda_val;
            children_clusters[pid].push(cid);
        } else {
            children_points[pid].push((e.child, e.lambda_val));
        }
    }

    // Compute per-cluster stability: sum_{child} (min(lambda_child, inf) - birth_lambda(parent)).
    for c in 0..n_condensed {
        let b = birth_lambda[c];
        let mut s = 0.0f64;
        for &cid in &children_clusters[c] {
            let death = birth_lambda[cid];
            let sz = entries
                .iter()
                .find(|e| e.child == n + cid)
                .map(|e| e.child_size)
                .unwrap_or(0) as f64;
            if death.is_finite() && b.is_finite() {
                s += (death - b) * sz;
            }
        }
        for &(_, lp) in &children_points[c] {
            if lp.is_finite() && b.is_finite() {
                s += lp - b;
            }
        }
        stability[c] = s;
    }

    // Reverse topological order (children always have strictly higher IDs than parents).
    let mut selected = vec![false; n_condensed];
    for c in (1..n_condensed).rev() {
        if children_clusters[c].is_empty() {
            selected[c] = true;
            continue;
        }
        let child_sum: f64 = children_clusters[c].iter().map(|&cid| stability[cid]).sum();
        if child_sum > stability[c] {
            stability[c] = child_sum;
            selected[c] = false;
        } else {
            selected[c] = true;
            let mut stack = children_clusters[c].clone();
            while let Some(desc) = stack.pop() {
                selected[desc] = false;
                stack.extend_from_slice(&children_clusters[desc]);
            }
        }
    }
    selected[root_id - n] = false;

    // Collect members for each selected cluster and assign canonical labels sorted by min member.
    let mut selected_clusters: Vec<(usize, Vec<(usize, f64)>)> = Vec::new();
    for (cid, &is_sel) in selected.iter().enumerate() {
        if !is_sel {
            continue;
        }
        let mut members: Vec<(usize, f64)> = Vec::new();
        let mut stack = vec![cid];
        while let Some(cur) = stack.pop() {
            members.extend_from_slice(&children_points[cur]);
            stack.extend_from_slice(&children_clusters[cur]);
        }
        if !members.is_empty() {
            let min_pt = members.iter().map(|&(p, _)| p).min().unwrap_or(0);
            selected_clusters.push((min_pt, members));
        }
    }
    selected_clusters.sort_unstable_by_key(|(min_pt, _)| *min_pt);

    for (label_idx, (_, members)) in selected_clusters.iter().enumerate() {
        let label = label_idx as i32;
        let max_lambda = members
            .iter()
            .map(|&(_, lp)| lp)
            .filter(|lp| lp.is_finite())
            .fold(0.0f64, f64::max);
        for &(pt, lp) in members {
            labels[pt] = label;
            let p = if !lp.is_finite() {
                1.0
            } else if max_lambda > 0.0 {
                (lp / max_lambda).clamp(0.0, 1.0)
            } else {
                1.0
            };
            probs[pt] = p as f32;
        }
    }

    (labels, probs, selected_clusters.len())
}

pub fn run_hdbscan(
    space: &MetricSpace,
    min_samples: usize,
    min_cluster_size: usize,
    threads: usize,
) -> Result<HdbscanResult, String> {
    let n = space.rows;
    if min_samples == 0 {
        return Err("min_samples must be >= 1".to_string());
    }
    if min_cluster_size < 2 {
        return Err("min_cluster_size must be >= 2".to_string());
    }
    if n < 2 {
        return Err("hdbscan requires at least 2 points".to_string());
    }

    // Match hdbscan 0.8.x convention: core distance is the min_samples-th nearest neighbor
    // excluding self (i.e. k = min_samples + 1 when self is included).
    let k_core = min_samples.min(n - 1);
    let knn = exact_knn(space, k_core, threads)?;
    let core_distances: Vec<f64> = (0..n)
        .map(|i| knn.row_distances(i)[k_core - 1] as f64)
        .collect();

    let (mut mst_edges, mst_total_weight) = prim_mst(space, &core_distances);
    let linkage = build_single_linkage(n, &mut mst_edges);
    let (condensed, n_condensed) = condense_tree(&linkage, n, min_cluster_size);
    let (labels, probabilities, n_clusters) = extract_eom(&condensed, n, n_condensed);
    let n_noise = labels.iter().filter(|&&l| l < 0).count();

    Ok(HdbscanResult {
        n,
        n_clusters,
        n_noise,
        mst_total_weight,
        core_distances,
        labels,
        probabilities,
    })
}
