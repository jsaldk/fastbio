use crate::cuda_loader::CudaBackend;
use crate::lcs::{
    calc_dist_f64, calc_pid_f32, cpu_lcs_one_vs_targets, min_possible_dist_f64, pack_seqs_flat,
};
use crate::params::{DistanceMeasure, GuideTreeHeuristic, GuideTreeMethod, MedoidParams};
use crate::rng::Mt19937;
use crate::sequence::Sequence;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};

/// Guide tree node: (-1, -1) for leaves 0..N-1, (left, right) for internal nodes N..2N-2.
pub type TreeNode = (i32, i32);
pub type TreeStructure = Vec<TreeNode>;

#[derive(Clone, Copy)]
pub struct MstEdge {
    pub u: u32,
    pub v: u32,
    pub dist: f64,
}

#[inline]
fn pack_pair_key(u: u32, v: u32) -> u64 {
    let a = u.min(v);
    let b = u.max(v);
    ((a as u64) << 32) | (b as u64)
}

#[inline]
pub fn tri_idx(i: usize, j: usize) -> usize {
    if i >= j {
        j + (i * (i - 1)) / 2
    } else {
        i + (j * (j - 1)) / 2
    }
}

struct Dsu {
    parent: Vec<u32>,
    sz: Vec<u32>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            sz: vec![1u32; n],
        }
    }
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = self.parent[x as usize];
        }
        x
    }
    fn unite(&mut self, a: u32, b: u32) -> bool {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return false;
        }
        if self.sz[ra as usize] < self.sz[rb as usize] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb as usize] = ra;
        self.sz[ra as usize] += self.sz[rb as usize];
        true
    }
}

/// Convert N-1 MST edges into exact Kruskal single-linkage binary guide tree of length 2N-1.
pub fn mst_edges_to_tree(n_seqs: usize, mut edges: Vec<MstEdge>) -> TreeStructure {
    edges.sort_by(|a, b| {
        a.dist
            .total_cmp(&b.dist)
            .then_with(|| pack_pair_key(a.u, a.v).cmp(&pack_pair_key(b.u, b.v)))
    });

    let mut dsu = Dsu::new(n_seqs);
    let mut comp_node: Vec<i32> = (0..n_seqs as i32).collect();
    let mut tree: TreeStructure = vec![(-1, -1); n_seqs];
    tree.reserve(n_seqs);

    for e in edges {
        let ra = dsu.find(e.u);
        let rb = dsu.find(e.v);
        if ra == rb {
            continue;
        }
        let na = comp_node[ra as usize];
        let nb = comp_node[rb as usize];
        let new_id = tree.len() as i32;
        tree.push((na, nb));
        dsu.unite(ra, rb);
        let new_r = dsu.find(ra);
        comp_node[new_r as usize] = new_id;
    }
    tree
}

/// Exact CPU Parallel Boruvka MST with AVX-512/AVX2 bit-parallel LCS + length-bound pruning.
/// Produces mathematically identical MST edges and total weight to GPU Boruvka MST!
pub fn cpu_boruvka_mst(seqs: &[&Sequence], measure: DistanceMeasure) -> Vec<MstEdge> {
    let n = seqs.len();
    if n < 2 {
        return Vec::new();
    }
    let lens: Vec<u32> = seqs.iter().map(|s| s.data.len() as u32).collect();
    let mut dsu = Dsu::new(n);
    let mut edges: Vec<MstEdge> = Vec::with_capacity(n - 1);
    let mut comp = vec![0u32; n];
    let mut round = 0usize;

    while edges.len() < n - 1 {
        let mut largest_comp = u32::MAX;
        let mut largest_sz = 0u32;
        for i in 0..n {
            let r = dsu.find(i as u32);
            comp[i] = r;
            if dsu.sz[r as usize] > largest_sz {
                largest_sz = dsu.sz[r as usize];
                largest_comp = r;
            }
        }

        let active: Vec<u32> = (0..n as u32)
            .filter(|&i| round == 0 || comp[i as usize] != largest_comp)
            .collect();
        if active.is_empty() {
            break;
        }

        // Parallel per-vertex best outgoing edge search with batched SIMD LCS + length-bound pruning
        let per_vertex: Vec<(f64, u32)> = active
            .par_iter()
            .map_init(
                || (Vec::<u64>::new(), Vec::<*const u8>::new(), Vec::<u32>::new(), Vec::<u32>::new(), Vec::<u32>::new()),
                |(u_buf, ptrs_buf, lens_buf, lcs_buf, idx_buf), &qi| {
                    let qi_u = qi as usize;
                    let q_seq = seqs[qi_u].data.as_slice();
                    let q_len = lens[qi_u];
                    let q_comp = comp[qi_u];
                    let w = ((q_len + 63) / 64).max(1);
                    u_buf.resize(25 * w as usize, 0);
                    unsafe {
                        crate::lcs::famsa_cpu_build_bitmasks_u64(
                            q_seq.as_ptr(),
                            q_len,
                            u_buf.as_mut_ptr(),
                            w,
                        );
                    }

                    let mut best_d = f64::MAX;
                    let mut best_j = u32::MAX;
                    let mut best_key = u64::MAX;

                    const BATCH: usize = 64;

                    // Scan outward: first j > qi (monotonically decreasing length)
                    let mut j = qi_u + 1;
                    while j < n {
                        if min_possible_dist_f64(q_len, lens[j], measure) > best_d {
                            break;
                        }
                        idx_buf.clear();
                        ptrs_buf.clear();
                        lens_buf.clear();
                        while j < n && idx_buf.len() < BATCH {
                            if min_possible_dist_f64(q_len, lens[j], measure) > best_d {
                                j = n;
                                break;
                            }
                            if comp[j] != q_comp {
                                idx_buf.push(j as u32);
                                ptrs_buf.push(seqs[j].data.as_ptr());
                                lens_buf.push(lens[j]);
                            }
                            j += 1;
                        }
                        if !idx_buf.is_empty() {
                            lcs_buf.resize(idx_buf.len(), 0);
                            unsafe {
                                crate::lcs::famsa_cpu_lcs_one_vs_many(
                                    u_buf.as_ptr(),
                                    w,
                                    ptrs_buf.as_ptr(),
                                    lens_buf.as_ptr(),
                                    idx_buf.len() as u32,
                                    lcs_buf.as_mut_ptr(),
                                );
                            }
                            for k in 0..idx_buf.len() {
                                let tj = idx_buf[k];
                                let d = calc_dist_f64(lcs_buf[k], q_len, lens_buf[k], measure);
                                let key = pack_pair_key(qi, tj);
                                if d < best_d || (d == best_d && key < best_key) {
                                    best_d = d;
                                    best_j = tj;
                                    best_key = key;
                                }
                            }
                        }
                    }

                    // Scan outward: j < qi (monotonically increasing length)
                    let mut j_rev = qi_u;
                    while j_rev > 0 {
                        let cand = j_rev - 1;
                        if min_possible_dist_f64(q_len, lens[cand], measure) > best_d {
                            break;
                        }
                        idx_buf.clear();
                        ptrs_buf.clear();
                        lens_buf.clear();
                        while j_rev > 0 && idx_buf.len() < BATCH {
                            j_rev -= 1;
                            if min_possible_dist_f64(q_len, lens[j_rev], measure) > best_d {
                                j_rev = 0;
                                break;
                            }
                            if comp[j_rev] != q_comp {
                                idx_buf.push(j_rev as u32);
                                ptrs_buf.push(seqs[j_rev].data.as_ptr());
                                lens_buf.push(lens[j_rev]);
                            }
                        }
                        if !idx_buf.is_empty() {
                            lcs_buf.resize(idx_buf.len(), 0);
                            unsafe {
                                crate::lcs::famsa_cpu_lcs_one_vs_many(
                                    u_buf.as_ptr(),
                                    w,
                                    ptrs_buf.as_ptr(),
                                    lens_buf.as_ptr(),
                                    idx_buf.len() as u32,
                                    lcs_buf.as_mut_ptr(),
                                );
                            }
                            for k in 0..idx_buf.len() {
                                let tj = idx_buf[k];
                                let d = calc_dist_f64(lcs_buf[k], q_len, lens_buf[k], measure);
                                let key = pack_pair_key(qi, tj);
                                if d < best_d || (d == best_d && key < best_key) {
                                    best_d = d;
                                    best_j = tj;
                                    best_key = key;
                                }
                            }
                        }
                    }

                    (best_d, best_j)
                },
            )
            .collect();

        // Reduce per-vertex best edges to per-component best edges
        let mut comp_best: HashMap<u32, (f64, u32, u32, u64)> = HashMap::new();
        for (&u, &(d, v)) in active.iter().zip(per_vertex.iter()) {
            if v == u32::MAX {
                continue;
            }
            let c = comp[u as usize];
            let a = u.min(v);
            let b = u.max(v);
            let key = ((a as u64) << 32) | (b as u64);
            comp_best
                .entry(c)
                .and_modify(|cur| {
                    if d < cur.0 || (d == cur.0 && key < cur.3) {
                        *cur = (d, a, b, key);
                    }
                })
                .or_insert((d, a, b, key));
        }

        // Deterministic order of component merging
        let mut chosen: Vec<(f64, u32, u32, u64)> = comp_best.into_values().collect();
        chosen.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.3.cmp(&y.3)));

        let mut added = 0usize;
        for (d, u, v, _) in chosen {
            if dsu.unite(u, v) {
                edges.push(MstEdge { u, v, dist: d });
                added += 1;
            }
        }
        if added == 0 {
            break;
        }
        round += 1;
    }

    edges
}

/// Compute pairwise distance / PID matrix (f32), using GPU when available and profitable, else CPU SIMD.
pub fn compute_dist_matrix_f32(
    seqs: &[&Sequence],
    measure: DistanceMeasure,
    pid: bool,
    square: bool,
    cuda: Option<&CudaBackend>,
) -> Vec<f32> {
    let n = seqs.len();
    if n == 0 {
        return Vec::new();
    }
    let max_len = seqs.iter().map(|s| s.data.len()).max().unwrap_or(0);
    if let Some(gpu) = cuda {
        if n >= 64 && max_len <= 1024 {
            let (flat, offsets, lens) = pack_seqs_flat(seqs);
            let mode = if pid { 2 } else { measure.c_mode() };
            if let Ok(mat) = gpu.dist_matrix_f32(n as u32, &flat, &offsets, &lens, mode, square) {
                return mat;
            }
        }
    }

    let targets_all: Vec<&[u8]> = seqs.iter().map(|s| s.data.as_slice()).collect();
    if square {
        let mut mat = vec![0.0f32; n * n];
        mat.par_chunks_mut(n)
            .enumerate()
            .for_each_init(
                || (Vec::<u64>::new(), Vec::<*const u8>::new(), Vec::<u32>::new(), Vec::<u32>::new()),
                |(u_buf, ptrs_buf, lens_buf, lcs_buf), (i, row)| {
                    cpu_lcs_one_vs_targets(
                        seqs[i].data.as_slice(),
                        &targets_all,
                        u_buf,
                        ptrs_buf,
                        lens_buf,
                        lcs_buf,
                    );
                    let len_i = seqs[i].data.len() as u32;
                    for j in 0..n {
                        let len_j = seqs[j].data.len() as u32;
                        row[j] = if pid {
                            calc_pid_f32(lcs_buf[j], len_i, len_j)
                        } else {
                            calc_dist_f64(lcs_buf[j], len_i, len_j, measure) as f32
                        };
                    }
                },
            );
        mat
    } else {
        let rows: Vec<Vec<f32>> = (0..n)
            .into_par_iter()
            .map_init(
                || (Vec::<u64>::new(), Vec::<*const u8>::new(), Vec::<u32>::new(), Vec::<u32>::new()),
                |(u_buf, ptrs_buf, lens_buf, lcs_buf), i| {
                    if i == 0 {
                        return Vec::new();
                    }
                    cpu_lcs_one_vs_targets(
                        seqs[i].data.as_slice(),
                        &targets_all[..i],
                        u_buf,
                        ptrs_buf,
                        lens_buf,
                        lcs_buf,
                    );
                    let len_i = seqs[i].data.len() as u32;
                    let mut r = Vec::with_capacity(i);
                    for j in 0..i {
                        let len_j = seqs[j].data.len() as u32;
                        let v = if pid {
                            calc_pid_f32(lcs_buf[j], len_i, len_j)
                        } else {
                            calc_dist_f64(lcs_buf[j], len_i, len_j, measure) as f32
                        };
                        r.push(v);
                    }
                    r
                },
            )
            .collect();
        let mut mat = Vec::with_capacity(n * (n.saturating_sub(1)) / 2);
        for r in rows {
            mat.extend_from_slice(&r);
        }
        mat
    }
}

/// Export distance / PID matrix in exact FAMSA2 CSV format.
pub fn export_distance_matrix_csv(
    output_path: &str,
    seqs: &[&Sequence],
    measure: DistanceMeasure,
    pid: bool,
    square: bool,
    cuda: Option<&CudaBackend>,
) -> io::Result<()> {
    let mat = compute_dist_matrix_f32(seqs, measure, pid, square, cuda);
    let n = seqs.len();

    let write_to = |w: &mut dyn Write| -> io::Result<()> {
        if square {
            for s in seqs {
                let id = s.id.strip_prefix('>').unwrap_or(&s.id);
                write!(w, ",{}", id)?;
            }
            writeln!(w)?;
        }
        for i in 0..n {
            let id = seqs[i].id.strip_prefix('>').unwrap_or(&seqs[i].id);
            write!(w, "{}", id)?;
            if square {
                for j in 0..n {
                    write!(w, ",{}", format_f32_famsa(mat[i * n + j]))?;
                }
            } else {
                let base = (i * i.saturating_sub(1)) / 2;
                for j in 0..i {
                    write!(w, ",{}", format_f32_famsa(mat[base + j]))?;
                }
            }
            writeln!(w)?;
        }
        Ok(())
    };

    if output_path == "STDOUT" {
        let stdout = io::stdout();
        let mut bw = BufWriter::with_capacity(1 << 20, stdout.lock());
        write_to(&mut bw)?;
        bw.flush()?;
    } else {
        let f = File::create(output_path)?;
        let mut bw = BufWriter::with_capacity(1 << 20, f);
        write_to(&mut bw)?;
        bw.flush()?;
    }
    Ok(())
}

fn format_f32_famsa(v: f32) -> String {
    if v == 0.0 {
        "0".to_string()
    } else {
        // Match FAMSA2 NumericConversions::Double2PChar fixed 6-decimal rounding
        let scaled = ((v as f64) * 1_000_000.0 + 0.5).floor() as u64;
        let int_part = scaled / 1_000_000;
        let frac_part = scaled % 1_000_000;
        format!("{}.{:06}", int_part, frac_part)
    }
}

/// Exact UPGMA / UPGMA-modified guide tree from lower-triangle f32 distances.
pub fn build_upgma_tree_from_dist(mut dist: Vec<f32>, n_seq: usize, modified: bool) -> TreeStructure {
    const BIG: f32 = 1e29;
    const NONE: usize = 0x7FFFFFFF;
    let n_int = n_seq - 1;
    let mut node_index: Vec<usize> = (0..n_seq).collect();
    let mut nearest: Vec<usize> = vec![NONE; n_seq];
    let mut min_dist: Vec<f32> = vec![BIG; n_seq];

    for i in 1..n_seq {
        let row_off = (i * (i - 1)) / 2;
        for j in 0..i {
            let d = dist[row_off + j];
            if d < min_dist[i] {
                min_dist[i] = d;
                nearest[i] = j;
            }
            if d < min_dist[j] {
                min_dist[j] = d;
                nearest[j] = i;
            }
        }
    }

    let mut tree: TreeStructure = vec![(-1, -1); n_seq];
    tree.reserve(n_int);

    for int_idx in 0..n_int {
        let mut l_min = NONE;
        let mut r_min = NONE;
        let mut best_d = BIG;
        for j in 0..n_seq {
            if node_index[j] == NONE {
                continue;
            }
            if min_dist[j] < best_d {
                best_d = min_dist[j];
                l_min = j;
                r_min = nearest[j];
            }
        }

        let mut new_min_d = BIG;
        let mut new_nn = NONE;
        for j in 0..n_seq {
            if j == l_min || j == r_min || node_index[j] == NONE {
                continue;
            }
            let vl = tri_idx(l_min, j);
            let vr = tri_idx(r_min, j);
            let dl = dist[vl];
            let dr = dist[vr];
            let new_d = if modified {
                0.05 * (dl + dr) + 0.9 * dl.min(dr)
            } else {
                0.5 * (dl + dr)
            };
            if nearest[j] == r_min {
                nearest[j] = l_min;
            }
            dist[vl] = new_d;
            if new_d < new_min_d {
                new_min_d = new_d;
                new_nn = j;
            }
        }

        let new_node_id = n_seq + int_idx;
        tree.push((node_index[l_min] as i32, node_index[r_min] as i32));
        node_index[l_min] = new_node_id;
        node_index[r_min] = NONE;
        min_dist[l_min] = new_min_d;
        nearest[l_min] = new_nn;
    }
    tree
}

/// Exact Neighbor Joining guide tree from lower-triangle f32 distances.
pub fn build_nj_tree_from_dist(mut dist: Vec<f32>, n_seq: usize) -> TreeStructure {
    struct Cluster {
        sum_d: f32,
        row_id: usize,
        node_id: i32,
    }
    let mut clusters: Vec<Cluster> = (0..n_seq)
        .map(|i| {
            let mut s = 0.0f32;
            for j in 0..n_seq {
                if i != j {
                    s += dist[tri_idx(i, j)];
                }
            }
            Cluster {
                sum_d: s,
                row_id: i,
                node_id: i as i32,
            }
        })
        .collect();

    let mut tree: TreeStructure = vec![(-1, -1); n_seq];
    tree.reserve(n_seq - 1);
    let mut iter = 0usize;

    while clusters.len() > 2 {
        let nc = clusters.len();
        let factor = (nc - 2) as f32;
        let mut min_q = f32::MAX;
        let mut min_i = 0usize;
        let mut min_j = 1usize;

        for i in 0..nc {
            for j in (i + 1)..nc {
                let q = factor * dist[tri_idx(clusters[i].row_id, clusters[j].row_id)]
                    - clusters[i].sum_d
                    - clusters[j].sum_d;
                if q < min_q {
                    min_q = q;
                    min_i = i;
                    min_j = j;
                }
            }
        }

        let row_i = clusters[min_i].row_id;
        let row_j = clusters[min_j].row_id;
        let dij = dist[tri_idx(row_i, row_j)];

        tree.push((clusters[min_i].node_id, clusters[min_j].node_id));
        clusters[min_i].sum_d = 0.0;
        clusters[min_i].node_id = (n_seq + iter) as i32;
        iter += 1;

        for k in 0..nc {
            if k != min_i && k != min_j {
                let row_k = clusters[k].row_id;
                let dik = dist[tri_idx(row_i, row_k)];
                let djk = dist[tri_idx(row_j, row_k)];
                clusters[k].sum_d -= dik + djk;
                let new_d = (dik + djk - dij) * 0.5;
                clusters[k].sum_d += new_d;
                clusters[min_i].sum_d += new_d;
                dist[tri_idx(row_i, row_k)] = new_d;
            }
        }
        clusters.remove(min_j);
    }

    if clusters.len() == 2 {
        tree.push((clusters[0].node_id, clusters[1].node_id));
    }
    tree
}

/// Build a partial guide tree for a subset of sequences (returns only the internal nodes, 0-based relative to `sub`).
fn build_partial_tree(
    sub: &[&Sequence],
    method: GuideTreeMethod,
    measure: DistanceMeasure,
    cuda: Option<&CudaBackend>,
) -> Vec<TreeNode> {
    let n = sub.len();
    if n < 2 {
        return Vec::new();
    }
    let full = match method {
        GuideTreeMethod::Sl | GuideTreeMethod::Slink => {
            let edges = if let Some(gpu) = cuda {
                if n >= 512 {
                    let (flat, offsets, lens) = pack_seqs_flat(sub);
                    gpu.boruvka_mst(n as u32, &flat, &offsets, &lens, measure.c_mode())
                        .map(|(us, vs, ds)| {
                            us.into_iter()
                                .zip(vs)
                                .zip(ds)
                                .map(|((u, v), dist)| MstEdge { u, v, dist })
                                .collect()
                        })
                        .unwrap_or_else(|_| cpu_boruvka_mst(sub, measure))
                } else {
                    cpu_boruvka_mst(sub, measure)
                }
            } else {
                cpu_boruvka_mst(sub, measure)
            };
            mst_edges_to_tree(n, edges)
        }
        GuideTreeMethod::Upgma => {
            let d = compute_dist_matrix_f32(sub, measure, false, false, cuda);
            build_upgma_tree_from_dist(d, n, false)
        }
        GuideTreeMethod::UpgmaModified => {
            let d = compute_dist_matrix_f32(sub, measure, false, false, cuda);
            build_upgma_tree_from_dist(d, n, true)
        }
        GuideTreeMethod::Nj => {
            let d = compute_dist_matrix_f32(sub, measure, false, false, cuda);
            build_nj_tree_from_dist(d, n)
        }
        GuideTreeMethod::Imported => unreachable!(),
    };
    full[n..].to_vec()
}

/// FastCLARANS medoid clustering on lower-triangle f32 distance matrix.
fn clarans_cluster(
    dist: &[f32],
    n_elems: usize,
    n_medoids: usize,
    explore_fraction: f32,
    num_local: usize,
) -> Vec<usize> {
    let min_max_neighbor = 250usize;
    let n_swaps = (n_elems - n_medoids) * n_medoids;
    let max_neighbor = if n_swaps < min_max_neighbor {
        n_swaps
    } else {
        ((explore_fraction * n_swaps as f32) as usize).max(min_max_neighbor)
    };
    let corrected_max = (max_neighbor / n_medoids).max(1);

    let mut best_cost = f32::MAX;
    let mut best_medoids = (0..n_medoids).collect::<Vec<usize>>();

    let mut gen_nodes = Mt19937::new(5489);
    let mut gen_pos = Mt19937::new(5489);

    let mut candidate: Vec<usize> = (0..n_elems).collect();
    let mut dists_nearest = vec![0.0f32; n_elems];
    let mut dists_second = vec![0.0f32; n_elems];
    let mut assign_nearest = vec![0usize; n_elems];
    let mut deltas = vec![0.0f32; n_medoids];

    let update_assign = |x: usize,
                         cand: &[usize],
                         dn: &mut [f32],
                         ds: &mut [f32],
                         an: &mut [usize]| {
        let mut best1 = f32::MAX;
        let mut best2 = f32::MAX;
        let mut idx1 = 0usize;
        for mm in 0..n_medoids {
            let m = cand[mm];
            let d = if x == m { 0.0 } else { dist[tri_idx(x, m)] };
            if d < best1 {
                best2 = best1;
                best1 = d;
                idx1 = mm;
            } else if d < best2 {
                best2 = d;
            }
        }
        dn[x] = best1;
        ds[x] = best2;
        an[x] = idx1;
    };

    for _iter in 0..num_local {
        // Fisher-Yates shuffle keeping index 0 (longest sequence) fixed as medoid 0
        for i in 1..n_elems {
            let j = gen_nodes.uniform_inclusive(i, n_elems - 1);
            candidate.swap(i, j);
        }

        let mut cur_cost = 0.0f32;
        for mm in 0..n_medoids {
            let m = candidate[mm];
            dists_nearest[m] = 0.0;
            dists_second[m] = -1.0;
            assign_nearest[m] = mm;
        }
        for xx in n_medoids..n_elems {
            let x = candidate[xx];
            update_assign(x, &candidate, &mut dists_nearest, &mut dists_second, &mut assign_nearest);
            cur_cost += dists_nearest[x];
        }

        for _step in 0..corrected_max {
            let xx = gen_pos.uniform_inclusive(n_medoids, n_elems - 1);
            let x = candidate[xx];
            deltas.fill(0.0);

            for yy in n_medoids..n_elems {
                if yy == xx {
                    continue;
                }
                let y = candidate[yy];
                let dxy = dist[tri_idx(x, y)];
                let nn = assign_nearest[y];
                let dn = dists_nearest[y];
                let ds = dists_second[y];
                deltas[nn] += dxy.min(ds) - dn;
                let change = dxy - dn;
                if change < 0.0 {
                    for kk in 0..nn {
                        deltas[kk] += change;
                    }
                    for kk in (nn + 1)..n_medoids {
                        deltas[kk] += change;
                    }
                }
            }

            let mut mm_new = 1usize.min(n_medoids - 1);
            let mut best_delta = deltas[mm_new];
            for mm in (mm_new + 1)..n_medoids {
                if deltas[mm] < best_delta {
                    best_delta = deltas[mm];
                    mm_new = mm;
                }
            }

            if best_delta < 0.0 {
                candidate.swap(mm_new, xx);
                let m_new = candidate[mm_new];
                cur_cost -= dists_nearest[m_new];
                dists_nearest[m_new] = 0.0;
                dists_second[m_new] = -1.0;
                assign_nearest[m_new] = mm_new;

                for yy in n_medoids..n_elems {
                    let y = candidate[yy];
                    if yy == xx {
                        update_assign(y, &candidate, &mut dists_nearest, &mut dists_second, &mut assign_nearest);
                        cur_cost += dists_nearest[y];
                        continue;
                    }
                    let d_new = dist[tri_idx(m_new, y)];
                    let dn = dists_nearest[y];
                    let an = assign_nearest[y];
                    if an == mm_new {
                        let ds = dists_second[y];
                        if d_new < ds {
                            dists_nearest[y] = d_new;
                            assign_nearest[y] = mm_new;
                            cur_cost += d_new - dn;
                        } else {
                            update_assign(y, &candidate, &mut dists_nearest, &mut dists_second, &mut assign_nearest);
                            cur_cost += dists_nearest[y] - dn;
                        }
                    } else if d_new < dn {
                        dists_second[y] = dn;
                        dists_nearest[y] = d_new;
                        assign_nearest[y] = mm_new;
                        cur_cost += d_new - dn;
                    } else if d_new < dists_second[y] {
                        dists_second[y] = d_new;
                    }
                }
            }
        }

        if cur_cost < best_cost {
            best_cost = cur_cost;
            best_medoids.copy_from_slice(&candidate[..n_medoids]);
        }
    }
    best_medoids
}

/// MedoidTree / PartTree recursive guide tree builder with GPU batched k-seed LCS acceleration.
fn build_medoid_step(
    seqs: &[&Sequence],
    method: GuideTreeMethod,
    measure: DistanceMeasure,
    use_clarans: bool,
    mp: &MedoidParams,
    previous_top: usize,
    cuda: Option<&CudaBackend>,
) -> Vec<TreeNode> {
    let n = seqs.len();
    let thresh = mp.threshold.max(mp.num_seeds);
    if (!use_clarans && n <= mp.num_seeds) || (use_clarans && n <= thresh) {
        let mut local = build_partial_tree(seqs, method, measure, cuda);
        for node in &mut local {
            node.0 = if (node.0 as usize) < n {
                seqs[node.0 as usize].sequence_no as i32
            } else {
                node.0 + previous_top as i32 - n as i32
            };
            node.1 = if (node.1 as usize) < n {
                seqs[node.1 as usize].sequence_no as i32
            } else {
                node.1 + previous_top as i32 - n as i32
            };
        }
        return local;
    }

    let k = mp.num_seeds.min(n);
    let sample_n = mp.sample_size.max(k).min(n);

    // Select sample indices (deterministic: 0 = longest, then uniform sample)
    let mut sample_ids: Vec<usize> = (0..n).collect();
    if sample_n < n {
        let mut rng = Mt19937::new(5489);
        for i in 1..sample_n {
            let j = rng.uniform_inclusive(i, n - 1);
            sample_ids.swap(i, j);
        }
        sample_ids.truncate(sample_n);
    }

    let seed_ids: Vec<usize> = if use_clarans {
        let sample_seqs: Vec<&Sequence> = sample_ids.iter().map(|&i| seqs[i]).collect();
        let sample_dist = compute_dist_matrix_f32(&sample_seqs, measure, false, false, cuda);
        let med_local = clarans_cluster(
            &sample_dist,
            sample_n,
            k,
            mp.cluster_fraction,
            mp.cluster_iters,
        );
        med_local.into_iter().map(|m| sample_ids[m]).collect()
    } else {
        sample_ids[..k].to_vec()
    };

    // Assign every sequence in `seqs` to its nearest seed (GPU batched k-seed LCS or CPU SIMD)
    let mut assignments = vec![0usize; n];
    let max_len = seqs.iter().map(|s| s.data.len()).max().unwrap_or(0);
    let gpu_lcs = if let Some(gpu) = cuda {
        if n >= 256 && max_len <= 1024 {
            let (flat, offsets, lens) = pack_seqs_flat(seqs);
            let qids: Vec<u32> = seed_ids.iter().map(|&s| s as u32).collect();
            gpu.lcs_queries_vs_all(n as u32, &flat, &offsets, &lens, &qids).ok()
        } else {
            None
        }
    } else {
        None
    };

    if let Some(lcs_mat) = gpu_lcs {
        assignments.par_iter_mut().enumerate().for_each(|(j, asgn)| {
            let len_j = seqs[j].data.len() as u32;
            let mut best_d = f64::MAX;
            let mut best_s = 0usize;
            for s_idx in 0..k {
                let len_s = seqs[seed_ids[s_idx]].data.len() as u32;
                let d = calc_dist_f64(lcs_mat[s_idx * n + j], len_s, len_j, measure);
                if d < best_d {
                    best_d = d;
                    best_s = s_idx;
                }
            }
            *asgn = best_s;
        });
    } else {
        let all_slices: Vec<&[u8]> = seqs.iter().map(|s| s.data.as_slice()).collect();
        let seed_lcs: Vec<Vec<u32>> = seed_ids
            .par_iter()
            .map(|&sid| {
                let mut u_buf = Vec::new();
                let mut ptrs = Vec::new();
                let mut lens = Vec::new();
                let mut out = Vec::new();
                cpu_lcs_one_vs_targets(seqs[sid].data.as_slice(), &all_slices, &mut u_buf, &mut ptrs, &mut lens, &mut out);
                out
            })
            .collect();
        assignments.par_iter_mut().enumerate().for_each(|(j, asgn)| {
            let len_j = seqs[j].data.len() as u32;
            let mut best_d = f64::MAX;
            let mut best_s = 0usize;
            for s_idx in 0..k {
                let len_s = seqs[seed_ids[s_idx]].data.len() as u32;
                let d = calc_dist_f64(seed_lcs[s_idx][j], len_s, len_j, measure);
                if d < best_d {
                    best_d = d;
                    best_s = s_idx;
                }
            }
            *asgn = best_s;
        });
    }

    for (s_idx, &sid) in seed_ids.iter().enumerate() {
        assignments[sid] = s_idx;
    }

    let mut subgroups: Vec<Vec<&Sequence>> = vec![Vec::new(); k];
    for (j, &s_idx) in assignments.iter().enumerate() {
        subgroups[s_idx].push(seqs[j]);
    }

    // Compute subtree node-id offsets and recurse
    let mut sub_tops = vec![0usize; k];
    let mut subroots = vec![-1i32; k];
    let mut cur_top = previous_top;
    for s_idx in 0..k {
        if subgroups[s_idx].len() > 1 {
            sub_tops[s_idx] = cur_top;
            cur_top += subgroups[s_idx].len() - 1;
            subroots[s_idx] = (cur_top - 1) as i32;
        }
    }

    let sub_trees: Vec<Vec<TreeNode>> = (0..k)
        .into_par_iter()
        .map(|s_idx| {
            if subgroups[s_idx].len() > 1 {
                build_medoid_step(&subgroups[s_idx], method, measure, use_clarans, mp, sub_tops[s_idx], cuda)
            } else {
                Vec::new()
            }
        })
        .collect();

    let mut result = Vec::with_capacity(n - 1);
    for st in sub_trees {
        result.extend(st);
    }

    let seed_seqs: Vec<&Sequence> = seed_ids.iter().map(|&sid| seqs[sid]).collect();
    let mut top_tree = build_partial_tree(&seed_seqs, method, measure, cuda);
    for node in &mut top_tree {
        node.0 = if (node.0 as usize) < k {
            let s_idx = node.0 as usize;
            if subgroups[s_idx].len() > 1 {
                subroots[s_idx]
            } else {
                seed_seqs[s_idx].sequence_no as i32
            }
        } else {
            node.0 + cur_top as i32 - k as i32
        };
        node.1 = if (node.1 as usize) < k {
            let s_idx = node.1 as usize;
            if subgroups[s_idx].len() > 1 {
                subroots[s_idx]
            } else {
                seed_seqs[s_idx].sequence_no as i32
            }
        } else {
            node.1 + cur_top as i32 - k as i32
        };
    }
    result.extend(top_tree);
    result
}

/// Top-level guide tree builder for unique sequences (returns tree of length 2*n_unique - 1).
/// Also returns Option<f64> MST total edge weight when SL/Boruvka is used.
pub fn build_guide_tree(
    unique_seqs: &[&Sequence],
    method: GuideTreeMethod,
    heuristic: GuideTreeHeuristic,
    measure: DistanceMeasure,
    medoid: &MedoidParams,
    cuda: Option<&CudaBackend>,
) -> (TreeStructure, Option<f64>) {
    let n = unique_seqs.len();
    if n < 2 {
        return (vec![(-1, -1); n], Some(0.0));
    }

    if heuristic != GuideTreeHeuristic::None && n >= medoid.threshold {
        let use_clarans = heuristic == GuideTreeHeuristic::MedoidTree;
        let internal = build_medoid_step(unique_seqs, method, measure, use_clarans, medoid, n, cuda);
        let mut tree = vec![(-1, -1); n];
        tree.extend(internal);
        return (tree, None);
    }

    match method {
        GuideTreeMethod::Sl | GuideTreeMethod::Slink => {
            let edges = if let Some(gpu) = cuda {
                let (flat, offsets, lens) = pack_seqs_flat(unique_seqs);
                gpu.boruvka_mst(n as u32, &flat, &offsets, &lens, measure.c_mode())
                    .map(|(us, vs, ds)| {
                        us.into_iter()
                            .zip(vs)
                            .zip(ds)
                            .map(|((u, v), dist)| MstEdge { u, v, dist })
                            .collect()
                    })
                    .unwrap_or_else(|_| cpu_boruvka_mst(unique_seqs, measure))
            } else {
                cpu_boruvka_mst(unique_seqs, measure)
            };
            let total_w: f64 = edges.iter().map(|e| e.dist).sum();
            (mst_edges_to_tree(n, edges), Some(total_w))
        }
        GuideTreeMethod::Upgma => {
            let d = compute_dist_matrix_f32(unique_seqs, measure, false, false, cuda);
            (build_upgma_tree_from_dist(d, n, false), None)
        }
        GuideTreeMethod::UpgmaModified => {
            let d = compute_dist_matrix_f32(unique_seqs, measure, false, false, cuda);
            (build_upgma_tree_from_dist(d, n, true), None)
        }
        GuideTreeMethod::Nj => {
            let d = compute_dist_matrix_f32(unique_seqs, measure, false, false, cuda);
            (build_nj_tree_from_dist(d, n), None)
        }
        GuideTreeMethod::Imported => unreachable!(),
    }
}

/// Parse Newick tree file into TreeStructure indexed by `sorted_seqs`.
pub fn load_newick(path: &str, sorted_seqs: &[Sequence]) -> Result<TreeStructure, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("Unable to open Newick file {}: {}", path, e))?;
    let desc_raw: String = raw.chars().filter(|&c| c != '\r' && c != '\n').collect();
    let desc = desc_raw.trim_end_matches(';');
    if desc.is_empty() {
        return Err("Empty Newick description".to_string());
    }

    let mut name_to_id: HashMap<&str, i32> = HashMap::with_capacity(sorted_seqs.len());
    for (i, s) in sorted_seqs.iter().enumerate() {
        let name = s.id.strip_prefix('>').unwrap_or(&s.id);
        name_to_id.insert(name, i as i32);
    }

    let n = sorted_seqs.len();
    let mut tree = vec![(-1i32, -1i32); 2 * n];
    let mut prevs = vec![-1i32; 2 * n + 1];
    let mut cur_pos = (2 * n - 1) as i32;
    let mut free_pos = cur_pos - 1;
    let mut second_branch = false;

    let bytes = desc.as_bytes();
    let mut p = 0usize;
    while p < bytes.len() {
        let b = bytes[p];
        match b {
            b'(' => {
                if second_branch {
                    tree[cur_pos as usize].1 = free_pos;
                } else {
                    tree[cur_pos as usize].0 = free_pos;
                }
                prevs[free_pos as usize] = cur_pos;
                cur_pos = free_pos;
                free_pos -= 1;
                second_branch = false;
                p += 1;
            }
            b',' => {
                second_branch = true;
                p += 1;
            }
            b')' => {
                cur_pos = prevs[cur_pos as usize];
                p += 1;
            }
            b':' => {
                p += 1;
                while p < bytes.len()
                    && !matches!(bytes[p], b',' | b')' | b'(')
                {
                    p += 1;
                }
            }
            c if c.is_ascii_whitespace() => {
                p += 1;
            }
            _ => {
                let start = p;
                while p < bytes.len() && !matches!(bytes[p], b')' | b',' | b':' | b'(') {
                    p += 1;
                }
                let name = &desc[start..p];
                let id = *name_to_id
                    .get(name)
                    .ok_or_else(|| format!("Sequence '{}' in Newick tree not found in FASTA", name))?;
                if second_branch {
                    tree[cur_pos as usize].1 = id;
                } else {
                    tree[cur_pos as usize].0 = id;
                }
            }
        }
    }
    tree.pop();
    Ok(tree)
}

/// Collapse an imported full tree onto unique representatives (matches FAMSA2 GuideTree::toUnique).
pub fn tree_to_unique(tree: &mut TreeStructure, orig2unique: &[usize], n_uniques: usize) {
    let n_total = orig2unique.len();
    if n_total == n_uniques {
        return;
    }
    let offset = n_total - n_uniques;
    tree.drain(n_uniques..n_total);

    let mut out_ids = vec![0i32; tree.len()];
    for i in 0..n_uniques {
        out_ids[i] = i as i32;
    }
    let mut n_dups = 0usize;

    for i in n_uniques..tree.len() {
        let mut a = tree[i].0 as usize;
        let mut b = tree[i].1 as usize;
        a = if a < n_total { orig2unique[a] } else { a - offset };
        b = if b < n_total { orig2unique[b] } else { b - offset };
        tree[i] = (a as i32, b as i32);

        let a_is_dup = (out_ids[a] as usize) < n_uniques;
        let b_is_dup = (out_ids[b] as usize) < n_uniques;

        if a == b {
            n_dups += 1;
            out_ids[i] = b as i32;
        } else if a_is_dup && b as i32 == out_ids[a] {
            n_dups += 1;
            out_ids[i] = b as i32;
        } else if b_is_dup && a as i32 == out_ids[b] {
            n_dups += 1;
            out_ids[i] = a as i32;
        } else {
            tree[i] = (out_ids[a], out_ids[b]);
            out_ids[i] = (i - n_dups) as i32;
        }
    }

    for i in n_uniques..tree.len() {
        if (out_ids[i] as usize) >= n_uniques {
            let dst = out_ids[i] as usize;
            tree[dst] = tree[i];
        }
    }
    let new_len = tree.len() - n_dups;
    tree.truncate(new_len);
}

/// Expand a unique-sequence guide tree back to include duplicates for Newick export.
pub fn tree_from_unique(tree: &mut TreeStructure, orig2unique: &[usize]) {
    let n_total = orig2unique.len();
    let n_uniques = (tree.len() + 1) / 2;
    let n_dups = n_total - n_uniques;
    if n_dups == 0 {
        return;
    }

    let mut u2o: Vec<Vec<usize>> = vec![Vec::new(); n_uniques];
    for (i, &u) in orig2unique.iter().enumerate() {
        u2o[u].push(i);
    }

    let mut new_tree = vec![(-1i32, -1i32); 2 * n_total - 1];
    let mut out_ids = vec![0i32; n_uniques];
    let mut node_id = n_total;

    for iu in 0..n_uniques {
        let occs = &u2o[iu];
        for i in 1..occs.len() {
            if i == 1 {
                new_tree[node_id] = (occs[0] as i32, occs[1] as i32);
            } else {
                new_tree[node_id] = (occs[i] as i32, (node_id - 1) as i32);
            }
            node_id += 1;
        }
        out_ids[iu] = if occs.len() > 1 {
            (node_id - 1) as i32
        } else {
            occs[0] as i32
        };
    }

    for i in n_uniques..tree.len() {
        let (a, b) = tree[i];
        let na = if (a as usize) < n_uniques {
            out_ids[a as usize]
        } else {
            a + (2 * n_dups) as i32
        };
        let nb = if (b as usize) < n_uniques {
            out_ids[b as usize]
        } else {
            b + (2 * n_dups) as i32
        };
        new_tree[node_id] = (na, nb);
        node_id += 1;
    }
    *tree = new_tree;
}

/// Save guide tree in exact FAMSA2 Newick format.
pub fn save_newick(output_path: &str, sorted_seqs: &[Sequence], tree: &TreeStructure) -> io::Result<()> {
    let mut out = String::new();
    let n = sorted_seqs.len();
    if tree.is_empty() {
        return Ok(());
    }
    let last_pos = tree.len() - 1;
    let mut prevs = vec![-1i32; tree.len() + 1];
    let mut visits = vec![0u8; tree.len() + 1];
    let mut cur = last_pos;

    loop {
        if cur < n {
            let id = sorted_seqs[cur].id.strip_prefix('>').unwrap_or(&sorted_seqs[cur].id);
            out.push_str(id);
            out.push_str(":1.0");
            cur = prevs[cur] as usize;
        } else if visits[cur] == 0 {
            out.push('(');
            let dest = tree[cur].0 as usize;
            visits[cur] = 1;
            prevs[dest] = cur as i32;
            cur = dest;
        } else if visits[cur] == 1 {
            out.push(',');
            let dest = tree[cur].1 as usize;
            visits[cur] = 2;
            prevs[dest] = cur as i32;
            cur = dest;
        } else {
            if cur == last_pos {
                out.push_str(");");
                break;
            }
            out.push_str("):1.0");
            visits[cur] = 3;
            cur = prevs[cur] as usize;
        }
    }

    if output_path == "STDOUT" {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        lock.write_all(out.as_bytes())?;
        lock.flush()?;
    } else {
        std::fs::write(output_path, out.as_bytes())?;
    }
    Ok(())
}
