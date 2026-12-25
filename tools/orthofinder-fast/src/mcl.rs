//! Clean-room pure-Rust sparse Markov Cluster Algorithm (MCL) fallback.
//! Used when external `mcl` / `mcl-fast` is absent or `--builtin-mcl` is set.

use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct MclParams {
    pub inflation: f64,
    pub max_iters: usize,
    pub prune_eps: f64,
    pub conv_eps: f64,
}

impl Default for MclParams {
    fn default() -> Self {
        Self {
            inflation: 1.5,
            max_iters: 100,
            prune_eps: 1e-4,
            conv_eps: 1e-5,
        }
    }
}

/// Cluster an undirected weighted graph with `num_nodes` vertices and `(u, v, w)` edges.
/// Returns clusters as sorted lists of node indices, sorted by descending size then first node.
pub fn cluster_mcl(
    num_nodes: usize,
    edges: &[(u32, u32, f64)],
    params: MclParams,
) -> Vec<Vec<u32>> {
    if num_nodes == 0 {
        return Vec::new();
    }

    let mut cols: Vec<Vec<(u32, f64)>> = vec![Vec::new(); num_nodes];
    for &(u, v, w) in edges {
        if w <= 0.0 || !w.is_finite() {
            continue;
        }
        let ui = u as usize;
        let vi = v as usize;
        if ui >= num_nodes || vi >= num_nodes {
            continue;
        }
        cols[ui].push((v, w));
        if u != v {
            cols[vi].push((u, w));
        }
    }

    // Add self-loops equal to max incident edge weight (or 1.0 for isolated nodes)
    // and column-normalize.
    for (i, col) in cols.iter_mut().enumerate() {
        let max_w = col.iter().map(|&(_, w)| w).fold(0.0f64, f64::max);
        let loop_w = if max_w > 0.0 { max_w } else { 1.0 };
        let mut merged = BTreeMap::<u32, f64>::new();
        for &(r, w) in col.iter() {
            let entry = merged.entry(r).or_insert(0.0);
            if w > *entry {
                *entry = w;
            }
        }
        merged.entry(i as u32).or_insert(loop_w);
        let sum: f64 = merged.values().sum();
        col.clear();
        if sum > 0.0 {
            for (r, w) in merged {
                col.push((r, w / sum));
            }
        }
    }

    let inflation = params.inflation.max(1.01);
    let mut acc = vec![0.0f64; num_nodes];
    let mut touched = Vec::<u32>::new();
    let mut next_cols: Vec<Vec<(u32, f64)>> = vec![Vec::new(); num_nodes];

    for _iter in 0..params.max_iters {
        let mut max_diff = 0.0f64;

        for j in 0..num_nodes {
            // Expansion: M[:, j] = sum_k M[:, k] * M[k, j]
            for &(k, w_kj) in &cols[j] {
                for &(i, w_ik) in &cols[k as usize] {
                    let idx = i as usize;
                    if acc[idx] == 0.0 {
                        touched.push(i);
                    }
                    acc[idx] += w_ik * w_kj;
                }
            }

            // Inflation + pruning + normalization
            let mut sum = 0.0f64;
            let mut out = Vec::with_capacity(touched.len());
            for &i in &touched {
                let v = acc[i as usize];
                acc[i as usize] = 0.0;
                if v > 0.0 {
                    let inf = v.powf(inflation);
                    if inf >= params.prune_eps {
                        out.push((i, inf));
                        sum += inf;
                    }
                }
            }
            touched.clear();

            if sum <= 0.0 {
                // Keep dominant entry if pruning removed everything
                out.push((j as u32, 1.0));
                sum = 1.0;
            }

            out.sort_unstable_by_key(|&(i, _)| i);
            let inv = 1.0 / sum;
            for entry in &mut out {
                entry.1 *= inv;
            }

            // Track convergence (max absolute difference on column j)
            let diff = col_l_inf_diff(&cols[j], &out);
            if diff > max_diff {
                max_diff = diff;
            }
            next_cols[j] = out;
        }

        std::mem::swap(&mut cols, &mut next_cols);
        if max_diff < params.conv_eps {
            break;
        }
    }

    extract_clusters(&cols)
}

fn col_l_inf_diff(a: &[(u32, f64)], b: &[(u32, f64)]) -> f64 {
    let mut i = 0;
    let mut j = 0;
    let mut max_d = 0.0f64;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Equal => {
                max_d = max_d.max((a[i].1 - b[j].1).abs());
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                max_d = max_d.max(a[i].1.abs());
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                max_d = max_d.max(b[j].1.abs());
                j += 1;
            }
        }
    }
    while i < a.len() {
        max_d = max_d.max(a[i].1.abs());
        i += 1;
    }
    while j < b.len() {
        max_d = max_d.max(b[j].1.abs());
        j += 1;
    }
    max_d
}

fn extract_clusters(cols: &[Vec<(u32, f64)>]) -> Vec<Vec<u32>> {
    let n = cols.len();
    let mut parent: Vec<usize> = (0..n).collect();

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    fn union(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    }

    // Assign each node to its strongest attractor row(s) with weight >= 0.99 * max.
    for (j, col) in cols.iter().enumerate() {
        let max_w = col.iter().map(|&(_, w)| w).fold(0.0f64, f64::max);
        if max_w <= 0.0 {
            continue;
        }
        let thresh = max_w * 0.99;
        for &(row, w) in col {
            if w >= thresh {
                union(&mut parent, j, row as usize);
            }
        }
    }

    let mut groups: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(i as u32);
    }

    let mut clusters: Vec<Vec<u32>> = groups.into_values().collect();
    for c in &mut clusters {
        c.sort_unstable();
    }
    clusters.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));
    clusters
}
