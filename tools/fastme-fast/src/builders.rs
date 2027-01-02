//! Initial distance-based tree builders:
//! - BioNJ (Gascuel 1997, default) with AVX-512/AVX2 row-min scan
//! - NJ (Saitou & Nei 1987) with AVX-512/AVX2 row-min scan
//! - UNJ (Gascuel 1997) with AVX-512/AVX2 row-min scan
//! - TaxAdd_BalME (Desper & Gascuel 2002) O(N^2)-O(N^3) greedy BME taxon addition
//! - TaxAdd_OLSME (Desper & Gascuel 2002) greedy OLSME taxon addition

use rayon::prelude::*;

use crate::io::DistanceMatrix;
use crate::simd::{detect_simd, nj_row_min_f64_with_level};
use crate::tree::{AdjEntry, Tree};

/// Build a BioNJ tree (Gascuel 1997) using flat row-major contiguous active matrices
/// and runtime-dispatched AVX-512 / AVX2 row-min scan.
pub fn build_bionj(dm: &DistanceMatrix) -> Tree {
    build_nj_family(dm.clone(), NjKind::BioNj)
}

/// Build a Saitou-Nei NJ tree (1987).
pub fn build_nj(dm: &DistanceMatrix) -> Tree {
    build_nj_family(dm.clone(), NjKind::Nj)
}

/// Build a Gascuel (1997) Unweighted NJ (UNJ) tree.
pub fn build_unj(dm: &DistanceMatrix) -> Tree {
    build_nj_family(dm.clone(), NjKind::Unj)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum NjKind {
    BioNj,
    Nj,
    Unj,
}

/// Consume the input as the mutable distance workspace. Callers retaining
/// distances for output, search or length re-fitting use the borrowed wrappers.
pub(crate) fn build_nj_family(dm: DistanceMatrix, kind: NjKind) -> Tree {
    let n = dm.n();
    if n == 2 {
        let distance = dm.get(0, 1);
        return Tree::two_leaf(dm.names, distance);
    }

    let mut tree = Tree::with_leaves(dm.names);
    // Contiguous active matrix of stride `n`, active indices in `0..m`
    let mut d = dm.data;
    let mut v = if kind == NjKind::BioNj {
        d.clone()
    } else {
        Vec::new()
    };

    // Row sums of D (and V for BioNJ), plus cluster leaf counts for UNJ
    let mut r_sum = vec![0.0f64; n];
    let mut v_sum = if kind == NjKind::BioNj {
        vec![0.0f64; n]
    } else {
        Vec::new()
    };
    for i in 0..n {
        let mut s = 0.0;
        let row = &d[i * n..(i + 1) * n];
        for &val in row {
            s += val;
        }
        r_sum[i] = s;
        if kind == NjKind::BioNj {
            v_sum[i] = s;
        }
    }

    let simd = detect_simd();
    let mut r_scaled = vec![0.0f64; n];
    let mut node_id: Vec<usize> = (0..n).collect();
    let mut cluster_size: Vec<usize> = vec![1; n];
    let mut next_internal = n;
    let mut m = n;

    while m > 3 {
        let inv_m2 = 1.0 / ((m - 2) as f64);
        for i in 0..m {
            r_scaled[i] = r_sum[i] * inv_m2;
        }

        // Find (best_a, best_b) minimizing d[i,j] - r_scaled[i] - r_scaled[j] = Q[i,j]/(m-2).
        // Parallelized with Rayon for large m with exact deterministic `(val, a, b)` reduction.
        let (best_a, best_b) = if m >= 192 {
            let d_ref = &d;
            let rs_ref = &r_scaled[..m];
            let (_, ba, bb) = (0..(m - 1))
                .into_par_iter()
                .with_min_len(16)
                .map(|i| {
                    let row = &d_ref[i * n..i * n + m];
                    let (row_min, j_min) = nj_row_min_f64_with_level(simd, row, rs_ref, i + 1, m);
                    (row_min - rs_ref[i], i, j_min)
                })
                .reduce(
                    || (f64::INFINITY, usize::MAX, usize::MAX),
                    |a, b| {
                        if b.0 < a.0 || (b.0 == a.0 && (b.1, b.2) < (a.1, a.2)) {
                            b
                        } else {
                            a
                        }
                    },
                );
            (ba, bb)
        } else {
            let mut best_val = f64::INFINITY;
            let mut best_a = 0usize;
            let mut best_b = 1usize;
            let rs_ref = &r_scaled[..m];
            for i in 0..(m - 1) {
                let row = &d[i * n..i * n + m];
                let (row_min, j_min) = nj_row_min_f64_with_level(simd, row, rs_ref, i + 1, m);
                let cand = row_min - rs_ref[i];
                if cand < best_val {
                    best_val = cand;
                    best_a = i;
                    best_b = j_min;
                }
            }
            (best_a, best_b)
        };

        let dab = d[best_a * n + best_b];

        // Branch lengths l_a, l_b
        let (la, lb) = match kind {
            NjKind::BioNj | NjKind::Nj => {
                let la = 0.5 * (dab + r_scaled[best_a] - r_scaled[best_b]);
                let lb = dab - la;
                (la, lb)
            }
            NjKind::Unj => {
                // Gascuel (1997) UNJ branch lengths weighted by outside cluster sizes
                let mut sum_w = 0.0;
                let mut diff_w = 0.0;
                let row_a = &d[best_a * n..best_a * n + m];
                let row_b = &d[best_b * n..best_b * n + m];
                for k in 0..m {
                    if k != best_a && k != best_b {
                        let wk = cluster_size[k] as f64;
                        sum_w += wk;
                        diff_w += wk * (row_a[k] - row_b[k]);
                    }
                }
                let la = 0.5 * (dab + diff_w / sum_w);
                let lb = dab - la;
                (la, lb)
            }
        };

        let u_node = next_internal;
        next_internal += 1;
        tree.add_edge(u_node, node_id[best_a], la);
        tree.add_edge(u_node, node_id[best_b], lb);

        // Compute reduction weight lambda
        let lam = match kind {
            NjKind::Nj => 0.5,
            NjKind::Unj => {
                let sa = cluster_size[best_a] as f64;
                let sb = cluster_size[best_b] as f64;
                sa / (sa + sb)
            }
            NjKind::BioNj => {
                let vab = v[best_a * n + best_b];
                if vab.abs() <= 1e-15 {
                    0.5
                } else {
                    let raw = 0.5 + (v_sum[best_b] - v_sum[best_a]) / (2.0 * (m - 2) as f64 * vab);
                    raw.clamp(0.0, 1.0)
                }
            }
        };
        let one_minus_lam = 1.0 - lam;
        let vab = if kind == NjKind::BioNj {
            v[best_a * n + best_b]
        } else {
            0.0
        };

        // Update distances & variances into slot `best_a`, then swap-remove `best_b` with `last = m - 1`
        let a_off = best_a * n;
        let b_off = best_b * n;
        let mut new_r_sum = 0.0;
        let mut new_v_sum = 0.0;
        let lam_prod = lam * one_minus_lam * vab;
        if kind == NjKind::BioNj {
            for k in 0..m {
                if k == best_a || k == best_b {
                    continue;
                }
                let dak = d[a_off + k];
                let dbk = d[b_off + k];
                let duk = lam * (dak - la) + one_minus_lam * (dbk - lb);
                r_sum[k] = r_sum[k] - dak - dbk + duk;
                new_r_sum += duk;
                d[a_off + k] = duk;
                d[k * n + best_a] = duk;

                let vak = v[a_off + k];
                let vbk = v[b_off + k];
                let vuk = lam * vak + one_minus_lam * vbk - lam_prod;
                v_sum[k] = v_sum[k] - vak - vbk + vuk;
                new_v_sum += vuk;
                v[a_off + k] = vuk;
                v[k * n + best_a] = vuk;
            }
        } else if kind == NjKind::Nj {
            for k in 0..m {
                if k == best_a || k == best_b {
                    continue;
                }
                let dak = d[a_off + k];
                let dbk = d[b_off + k];
                let duk = 0.5 * (dak + dbk - dab);
                r_sum[k] = r_sum[k] - dak - dbk + duk;
                new_r_sum += duk;
                d[a_off + k] = duk;
                d[k * n + best_a] = duk;
            }
        } else {
            for k in 0..m {
                if k == best_a || k == best_b {
                    continue;
                }
                let dak = d[a_off + k];
                let dbk = d[b_off + k];
                let duk = lam * (dak - la) + one_minus_lam * (dbk - lb);
                r_sum[k] = r_sum[k] - dak - dbk + duk;
                new_r_sum += duk;
                d[a_off + k] = duk;
                d[k * n + best_a] = duk;
            }
        }
        d[a_off + best_a] = 0.0;
        r_sum[best_a] = new_r_sum;
        if kind == NjKind::BioNj {
            v[a_off + best_a] = 0.0;
            v_sum[best_a] = new_v_sum;
        }
        node_id[best_a] = u_node;
        cluster_size[best_a] += cluster_size[best_b];

        // Swap-remove `best_b` with `last = m - 1` to keep active rows contiguous in `0..(m-1)`
        let last = m - 1;
        if best_b != last {
            node_id[best_b] = node_id[last];
            cluster_size[best_b] = cluster_size[last];
            r_sum[best_b] = r_sum[last];
            if kind == NjKind::BioNj {
                v_sum[best_b] = v_sum[last];
            }
            for k in 0..last {
                if k != best_b {
                    let dk = d[last * n + k];
                    d[best_b * n + k] = dk;
                    d[k * n + best_b] = dk;
                    if kind == NjKind::BioNj {
                        let vk = v[last * n + k];
                        v[best_b * n + k] = vk;
                        v[k * n + best_b] = vk;
                    }
                }
            }
            d[best_b * n + best_b] = 0.0;
            if kind == NjKind::BioNj {
                v[best_b * n + best_b] = 0.0;
            }
        }
        m -= 1;
    }

    // Final 3-star join on active indices 0, 1, 2
    let d01 = d[1];
    let d02 = d[2];
    let d12 = d[n + 2];
    let l0 = 0.5 * (d01 + d02 - d12);
    let l1 = 0.5 * (d01 + d12 - d02);
    let l2 = 0.5 * (d02 + d12 - d01);

    let center = next_internal;
    tree.add_edge(center, node_id[0], l0);
    tree.add_edge(center, node_id[1], l1);
    tree.add_edge(center, node_id[2], l2);

    tree
}

/// Build a greedy TaxAdd_BalME tree (Desper & Gascuel 2002).
pub fn build_taxadd_balme(dm: &DistanceMatrix) -> Tree {
    build_taxadd(dm, true)
}

/// Build a greedy TaxAdd_OLSME tree (Desper & Gascuel 2002).
pub fn build_taxadd_olsme(dm: &DistanceMatrix) -> Tree {
    build_taxadd(dm, false)
}

/// Exact greedy stepwise taxon addition for BalME (`balanced = true`) or OLSME (`balanced = false`).
///
/// Uses Desper & Gascuel (2002) O(k) edge-insertion scoring recurrence per added taxon `k`
/// maintaining ONLY `3 * E` local edge-quartet averages `(d_sib, d_up_l, d_up_r)` (L1-resident!)
/// plus contiguous row-major `dn_leaf[e][0..=k]` (`D(down(e), leaf j)`), reducing total work
/// from O(N^3) to O(N^2 log N) with contiguous memory access!
fn build_taxadd(dm: &DistanceMatrix, balanced: bool) -> Tree {
    let n = dm.n();
    if n == 2 {
        return Tree::two_leaf(dm.names.clone(), dm.get(0, 1));
    }

    let max_e = 2 * n - 3;
    let mut tree = Tree::with_leaves(dm.names.clone());
    let root_int = n;
    let e0 = tree.add_edge(0, root_int, 0.0);
    let e1 = tree.add_edge(root_int, 1, 0.0);
    let e2 = tree.add_edge(root_int, 2, 0.0);

    // Rooted-at-leaf-0 metadata per edge
    let mut bot = vec![0usize; max_e];
    let mut top = vec![0usize; max_e];
    let mut parent_e = vec![usize::MAX; max_e];
    let mut child_l = vec![usize::MAX; max_e];
    let mut child_r = vec![usize::MAX; max_e];
    let mut down_size = vec![0usize; max_e];

    top[e0] = 0;
    bot[e0] = root_int;
    child_l[e0] = e1;
    child_r[e0] = e2;
    down_size[e0] = 2;

    top[e1] = root_int;
    bot[e1] = 1;
    parent_e[e1] = e0;
    down_size[e1] = 1;

    top[e2] = root_int;
    bot[e2] = 2;
    parent_e[e2] = e0;
    down_size[e2] = 1;

    // L1-resident local quartet averages per internal edge `e`:
    // d_sib[e]  = D(down(child_l[e]), down(child_r[e]))
    // d_up_l[e] = D(up(e), down(child_l[e]))
    // d_up_r[e] = D(up(e), down(child_r[e]))
    let mut d_sib = vec![0.0f64; max_e];
    let mut d_up_l = vec![0.0f64; max_e];
    let mut d_up_r = vec![0.0f64; max_e];
    d_sib[e0] = dm.get(1, 2);
    d_up_l[e0] = dm.get(0, 1);
    d_up_r[e0] = dm.get(0, 2);

    // Contiguous row-major `dn_leaf[e * n + j] = D(down(e), leaf j)` for `j <= k`
    let mut dn_leaf = vec![0.0f64; max_e * n];
    for j in 0..3 {
        dn_leaf[e1 * n + j] = dm.get(1, j);
        dn_leaf[e2 * n + j] = dm.get(2, j);
        dn_leaf[e0 * n + j] = 0.5 * (dm.get(1, j) + dm.get(2, j));
    }

    let mut next_int = n + 1;
    let mut dk_down = vec![0.0f64; max_e];
    let mut dk_up = vec![0.0f64; max_e];
    let mut d_old_down = vec![0.0f64; max_e];
    let mut d_old_up = vec![0.0f64; max_e];
    let mut up_best_leaf = vec![0.0f64; n];
    let mut pre = Vec::with_capacity(max_e);
    let mut tin = vec![0usize; max_e];
    let mut tout = vec![0usize; max_e];
    let mut dfs_stack: Vec<(usize, bool)> = Vec::with_capacity(max_e * 2);
    let mut eval_stack: Vec<(usize, f64)> = Vec::with_capacity(max_e);
    let mut is_below = vec![false; max_e];
    let mut is_anc = vec![false; max_e];
    let mut anc_path: Vec<(usize, usize)> = Vec::with_capacity(max_e);
    let mut edge_dist = vec![usize::MAX; max_e];
    let mut q: Vec<(usize, usize)> = Vec::with_capacity(max_e);

    for k in 3..n {
        let cur_e = tree.edges.len();
        // 1. Pre-order traversal from e0 with Euler tour [tin, tout)
        pre.clear();
        dfs_stack.clear();
        dfs_stack.push((e0, false));
        while let Some((e, exit)) = dfs_stack.pop() {
            if exit {
                tout[e] = pre.len();
                continue;
            }
            tin[e] = pre.len();
            pre.push(e);
            dfs_stack.push((e, true));
            let cl = child_l[e];
            if cl != usize::MAX {
                dfs_stack.push((child_r[e], false));
                dfs_stack.push((cl, false));
            }
        }

        // 2. Bottom-up: D(k, down(e)) and store into dn_leaf[e][k]
        for &e in pre.iter().rev() {
            let cl = child_l[e];
            let val = if cl == usize::MAX {
                dm.get(k, bot[e])
            } else {
                let cr = child_r[e];
                if balanced {
                    0.5 * (dk_down[cl] + dk_down[cr])
                } else {
                    let s1 = down_size[cl] as f64;
                    let s2 = down_size[cr] as f64;
                    (s1 * dk_down[cl] + s2 * dk_down[cr]) / (s1 + s2)
                }
            };
            dk_down[e] = val;
            dn_leaf[e * n + k] = val;
        }

        // 3. Top-down: D(k, up(e)) and exact insertion delta L(e) using ONLY L1-resident (d_sib, d_up_l, d_up_r)!
        dk_up[e0] = dm.get(k, 0);
        let mut best_edge = e0;
        let mut best_delta = 0.0f64;

        eval_stack.clear();
        eval_stack.push((e0, 0.0));
        while let Some((e, cur_delta)) = eval_stack.pop() {
            if cur_delta < best_delta {
                best_delta = cur_delta;
                best_edge = e;
            }
            let el = child_l[e];
            if el != usize::MAX {
                let er = child_r[e];
                if balanced {
                    dk_up[el] = 0.5 * (dk_up[e] + dk_down[er]);
                    dk_up[er] = 0.5 * (dk_up[e] + dk_down[el]);

                    let step_l = 0.25 * ((dk_down[el] + d_up_r[e]) - (dk_up[e] + d_sib[e]));
                    let step_r = 0.25 * ((dk_down[er] + d_up_l[e]) - (dk_up[e] + d_sib[e]));
                    eval_stack.push((er, cur_delta + step_r));
                    eval_stack.push((el, cur_delta + step_l));
                } else {
                    let sp = (k - down_size[e]) as f64;
                    let sl = down_size[el] as f64;
                    let sr = down_size[er] as f64;
                    dk_up[el] = (sp * dk_up[e] + sr * dk_down[er]) / (sp + sr);
                    dk_up[er] = (sp * dk_up[e] + sl * dk_down[el]) / (sp + sl);

                    let step_l = ols_taxadd_step(
                        dk_up[e],
                        dk_down[el],
                        dk_down[er],
                        d_up_l[e],
                        d_up_r[e],
                        d_sib[e],
                        sp,
                        sl,
                        sr,
                    );
                    let step_r = ols_taxadd_step(
                        dk_up[e],
                        dk_down[er],
                        dk_down[el],
                        d_up_r[e],
                        d_up_l[e],
                        d_sib[e],
                        sp,
                        sr,
                        sl,
                    );
                    eval_stack.push((er, cur_delta + step_r));
                    eval_stack.push((el, cur_delta + step_l));
                }
            }
        }

        // 4. Collect ancestor chain from best_edge up to e0 (BEFORE mutating tree structure!)
        is_anc[..cur_e + 2].fill(false);
        anc_path.clear();
        {
            let mut cur = best_edge;
            let mut depth = 0usize;
            loop {
                is_anc[cur] = true;
                anc_path.push((cur, depth));
                let pe = parent_e[cur];
                if pe == usize::MAX {
                    break;
                }
                cur = pe;
                depth += 1;
            }
        }

        // Mark edges strictly below best_edge using pre[tin+1..tout]
        is_below[..cur_e + 2].fill(false);
        for &e in &pre[tin[best_edge] + 1..tout[best_edge]] {
            is_below[e] = true;
        }

        // 5. Compute `d_old_down[x] = D(old_down(best_edge), down(x))` for ALL old edges x in O(k) bottom-up!
        let old_dn_row_off = best_edge * n;
        for &x in pre.iter().rev() {
            let cl = child_l[x];
            if cl == usize::MAX {
                d_old_down[x] = dn_leaf[old_dn_row_off + bot[x]];
            } else {
                let cr = child_r[x];
                if balanced {
                    d_old_down[x] = 0.5 * (d_old_down[cl] + d_old_down[cr]);
                } else {
                    let s1 = down_size[cl] as f64;
                    let s2 = down_size[cr] as f64;
                    d_old_down[x] = (s1 * d_old_down[cl] + s2 * d_old_down[cr]) / (s1 + s2);
                }
            }
        }

        // 6. If best_edge has internal descendants, compute `up_best_leaf[0..=k] = D(up(best_edge), leaf j)`
        //    by walking DOWN `anc_path` from e0 to best_edge (O(depth * k)), then O(|sub|) bottom-up `d_old_up[x]`!
        let has_internal_below = child_l[best_edge] != usize::MAX
            && (child_l[child_l[best_edge]] != usize::MAX
                || child_l[child_r[best_edge]] != usize::MAX);
        if has_internal_below {
            // Base at e0: up(e0) = {leaf 0}
            for (j, slot) in up_best_leaf.iter_mut().enumerate().take(k + 1) {
                *slot = dm.get(0, j);
            }
            // Walk from root e0 down to best_edge
            for idx in (1..anc_path.len()).rev() {
                let p = anc_path[idx].0;
                let ch = anc_path[idx - 1].0;
                let sib = if child_l[p] == ch {
                    child_r[p]
                } else {
                    child_l[p]
                };
                let sib_row = &dn_leaf[sib * n..sib * n + k + 1];
                if balanced {
                    for j in 0..=k {
                        up_best_leaf[j] = 0.5 * (up_best_leaf[j] + sib_row[j]);
                    }
                } else {
                    let sz_up_p = (k - down_size[p]) as f64;
                    let sz_sib = down_size[sib] as f64;
                    let inv = 1.0 / (sz_up_p + sz_sib);
                    for j in 0..=k {
                        up_best_leaf[j] = (sz_up_p * up_best_leaf[j] + sz_sib * sib_row[j]) * inv;
                    }
                }
            }
            // Bottom-up over strictly-below edges `pre[tin[best_edge]+1..tout[best_edge]]`
            for &x in pre[tin[best_edge] + 1..tout[best_edge]].iter().rev() {
                let cl = child_l[x];
                if cl == usize::MAX {
                    d_old_up[x] = up_best_leaf[bot[x]];
                } else {
                    let cr = child_r[x];
                    if balanced {
                        d_old_up[x] = 0.5 * (d_old_up[cl] + d_old_up[cr]);
                    } else {
                        let s1 = down_size[cl] as f64;
                        let s2 = down_size[cr] as f64;
                        d_old_up[x] = (s1 * d_old_up[cl] + s2 * d_old_up[cr]) / (s1 + s2);
                    }
                }
            }
        }

        // Compute `D(up(p), old_down(best_edge))` walking down from e0 along anc_path (O(depth) scalars!)
        // Needed to update `d_up_l[p]` / `d_up_r[p]` for ancestors p of best_edge!
        let mut up_p_vs_old_dn = vec![0.0f64; anc_path.len()];
        {
            let mut cur_val = dn_leaf[old_dn_row_off + 0]; // D(up(e0), old_down) = D(leaf 0, old_down)
            up_p_vs_old_dn[anc_path.len() - 1] = cur_val;
            for idx in (1..anc_path.len()).rev() {
                let p = anc_path[idx].0;
                let ch = anc_path[idx - 1].0;
                let sib = if child_l[p] == ch {
                    child_r[p]
                } else {
                    child_l[p]
                };
                if balanced {
                    cur_val = 0.5 * (cur_val + d_old_down[sib]);
                } else {
                    let sz_up_p = (k - down_size[p]) as f64;
                    let sz_sib = down_size[sib] as f64;
                    cur_val = (sz_up_p * cur_val + sz_sib * d_old_down[sib]) / (sz_up_p + sz_sib);
                }
                up_p_vs_old_dn[idx - 1] = cur_val;
            }
        }

        // 7. Split `best_edge` by inserting node `w` -> creates `e_down` (`w -> c_node`) and `e_leaf` (`w -> k`).
        let w = next_int;
        next_int += 1;
        let p_node = top[best_edge];
        let c_node = bot[best_edge];
        let old_cl = child_l[best_edge];
        let old_cr = child_r[best_edge];
        let old_dn_sz = down_size[best_edge];
        let old_d_sib_best = d_sib[best_edge];
        let old_d_upl_best = d_up_l[best_edge];
        let old_d_upr_best = d_up_r[best_edge];

        let e_down = tree.edges.len();
        tree.edges.push(crate::tree::Edge {
            u: w,
            v: c_node,
            length: 0.0,
            support: None,
        });
        let e_leaf = tree.edges.len();
        tree.edges.push(crate::tree::Edge {
            u: w,
            v: k,
            length: 0.0,
            support: None,
        });

        if tree.edges[best_edge].u == c_node {
            tree.edges[best_edge].u = w;
        } else {
            tree.edges[best_edge].v = w;
        }
        for slot in 0..(tree.deg[p_node] as usize) {
            if tree.adj[p_node][slot].edge == best_edge {
                tree.adj[p_node][slot].to = w;
                break;
            }
        }
        for slot in 0..(tree.deg[c_node] as usize) {
            if tree.adj[c_node][slot].edge == best_edge {
                tree.adj[c_node][slot] = AdjEntry { to: w, edge: e_down };
                break;
            }
        }
        tree.adj[w][0] = AdjEntry {
            to: p_node,
            edge: best_edge,
        };
        tree.adj[w][1] = AdjEntry {
            to: c_node,
            edge: e_down,
        };
        tree.adj[w][2] = AdjEntry {
            to: k,
            edge: e_leaf,
        };
        tree.deg[w] = 3;
        tree.adj[k][0] = AdjEntry {
            to: w,
            edge: e_leaf,
        };
        tree.deg[k] = 1;

        // Update tree metadata for best_edge, e_down, e_leaf
        top[e_down] = w;
        bot[e_down] = c_node;
        parent_e[e_down] = best_edge;
        child_l[e_down] = old_cl;
        child_r[e_down] = old_cr;
        down_size[e_down] = old_dn_sz;
        if old_cl != usize::MAX {
            parent_e[old_cl] = e_down;
            parent_e[old_cr] = e_down;
        }

        top[e_leaf] = w;
        bot[e_leaf] = k;
        parent_e[e_leaf] = best_edge;
        child_l[e_leaf] = usize::MAX;
        child_r[e_leaf] = usize::MAX;
        down_size[e_leaf] = 1;

        bot[best_edge] = w;
        child_l[best_edge] = e_down;
        child_r[best_edge] = e_leaf;

        // Initialize dn_leaf for e_down (copy old best_edge) and e_leaf (copy dm[k])
        let e_down_off = e_down * n;
        let e_leaf_off = e_leaf * n;
        for j in 0..=k {
            dn_leaf[e_down_off + j] = dn_leaf[old_dn_row_off + j];
            dn_leaf[e_leaf_off + j] = dm.get(k, j);
        }

        // Set local quartet averages for `best_edge` and `e_down`
        d_sib[best_edge] = dk_down[best_edge];
        d_up_l[best_edge] = up_p_vs_old_dn[0]; // D(up(best_edge), old_down(best_edge))
        d_up_r[best_edge] = dk_up[best_edge];

        if old_cl != usize::MAX {
            let old_up_best_sz = (k - old_dn_sz) as f64;
            d_sib[e_down] = old_d_sib_best;
            if balanced {
                d_up_l[e_down] = 0.5 * (old_d_upl_best + dk_down[old_cl]);
                d_up_r[e_down] = 0.5 * (old_d_upr_best + dk_down[old_cr]);
            } else {
                let inv = 1.0 / (old_up_best_sz + 1.0);
                d_up_l[e_down] = (old_up_best_sz * old_d_upl_best + dk_down[old_cl]) * inv;
                d_up_r[e_down] = (old_up_best_sz * old_d_upr_best + dk_down[old_cr]) * inv;
            }
        }

        // 8. BFS `edge_dist` from w (O(k))
        edge_dist[..cur_e + 2].fill(usize::MAX);
        edge_dist[best_edge] = 0;
        edge_dist[e_down] = 0;
        edge_dist[e_leaf] = 0;
        q.clear();
        q.push((best_edge, p_node));
        q.push((e_down, c_node));
        let mut head = 0;
        while head < q.len() {
            let (pe, node) = q[head];
            head += 1;
            let pd = edge_dist[pe];
            if tree.deg[node] == 3 {
                let (a, b) = tree.other_two(node, pe);
                if edge_dist[a.edge] == usize::MAX {
                    edge_dist[a.edge] = pd + 1;
                    q.push((a.edge, a.to));
                }
                if edge_dist[b.edge] == usize::MAX {
                    edge_dist[b.edge] = pd + 1;
                    q.push((b.edge, b.to));
                }
            }
        }

        // 9. Update ONLY `(d_up_l[y], d_up_r[y])` for every internal edge `y` NOT in `anc_path` (O(k) TOTAL!!)
        for y in 0..cur_e {
            if is_anc[y] || child_l[y] == usize::MAX {
                continue;
            }
            let d = edge_dist[y];
            if balanced && d > 53 {
                continue;
            }
            let cl = child_l[y];
            let cr = child_r[y];
            if balanced {
                let factor = 0.5f64.powi((d + 1) as i32);
                if is_below[y] {
                    d_up_l[y] += factor * (dk_down[cl] - d_old_up[cl]);
                    d_up_r[y] += factor * (dk_down[cr] - d_old_up[cr]);
                } else {
                    d_up_l[y] += factor * (dk_down[cl] - d_old_down[cl]);
                    d_up_r[y] += factor * (dk_down[cr] - d_old_down[cr]);
                }
            } else {
                let old_up_y = (k - down_size[y]) as f64;
                let inv = 1.0 / (old_up_y + 1.0);
                d_up_l[y] = (old_up_y * d_up_l[y] + dk_down[cl]) * inv;
                d_up_r[y] = (old_up_y * d_up_r[y] + dk_down[cr]) * inv;
            }
        }

        // 10. Update `dn_leaf[a][0..=k]` and parent's `(d_sib[p], d_up_l/r[p])` along `anc_path`!
        for idx in 0..anc_path.len() {
            let (a, d) = anc_path[idx];
            let old_dn_a = down_size[a] as f64;
            if !balanced || d <= 53 {
                let factor = 0.5f64.powi((d + 1) as i32);
                let inv_new_dn = 1.0 / (old_dn_a + 1.0);
                // Update contiguous row dn_leaf[a][0..=k]
                let a_off = a * n;
                if balanced {
                    for j in 0..=k {
                        let old_v = dn_leaf[a_off + j];
                        dn_leaf[a_off + j] =
                            old_v + factor * (dn_leaf[e_leaf_off + j] - dn_leaf[e_down_off + j]);
                    }
                } else {
                    for j in 0..=k {
                        dn_leaf[a_off + j] =
                            (old_dn_a * dn_leaf[a_off + j] + dn_leaf[e_leaf_off + j]) * inv_new_dn;
                    }
                }

                // If `a` has a parent edge `p`, update `d_sib[p]` and `d_up_l/r[p]` in O(1)!
                if idx + 1 < anc_path.len() {
                    let p = anc_path[idx + 1].0;
                    let is_left = child_l[p] == a;
                    let sib = if is_left { child_r[p] } else { child_l[p] };
                    let d_up_p_old = up_p_vs_old_dn[idx + 1];
                    if balanced {
                        d_sib[p] += factor * (dk_down[sib] - d_old_down[sib]);
                        if is_left {
                            d_up_l[p] += factor * (dk_up[p] - d_up_p_old);
                        } else {
                            d_up_r[p] += factor * (dk_up[p] - d_up_p_old);
                        }
                    } else {
                        d_sib[p] = (old_dn_a * d_sib[p] + dk_down[sib]) * inv_new_dn;
                        if is_left {
                            d_up_l[p] = (old_dn_a * d_up_l[p] + dk_up[p]) * inv_new_dn;
                        } else {
                            d_up_r[p] = (old_dn_a * d_up_r[p] + dk_up[p]) * inv_new_dn;
                        }
                    }
                }
            }
            down_size[a] += 1;
        }
    }

    if balanced {
        tree.assign_balls_lengths(dm);
    } else {
        tree.assign_ols_lengths(dm);
    }
    tree
}

/// Exact OLS tree-length change when sliding newly added taxon `k` (size 1) across an internal node
/// from parent edge `e` (separating `P` of size `sp` from `(L, R)` of sizes `sl, sr`)
/// onto child edge `el` (separating `(P, R)` from `L`).
///
/// Desper & Gascuel (2002) Theorem 2 / Eq. (6) for OLS NNI with sizes `(a=1, b=sp, c=sl, d=sr)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn ols_taxadd_step(
    d_kp: f64,
    d_kl: f64,
    d_kr: f64,
    d_pl: f64,
    d_pr: f64,
    d_lr: f64,
    sp: f64,
    sl: f64,
    sr: f64,
) -> f64 {
    // Before: (k, P) | (L, R), sizes (1, sp) | (sl, sr)
    // After:  (k, L) | (P, R), sizes (1, sl) | (sp, sr)
    // Exact OLS tree length contribution of the 4-subtree star (excluding internal subtree lengths):
    // L_star((A,B)|(C,D)) = 0.5*(D(A,B)+D(C,D)) + 0.5*(lam*(D(A,C)+D(B,D)) + (1-lam)*(D(A,D)+D(B,C)))
    // Wait: let's compute the exact difference of the 5 branch lengths of the quartet (l_A + l_B + l_C + l_D + l_e):
    // In OLS, for any quartet (A,B)|(C,D):
    // l_A = 0.5*(D(A,B) + D(A, CD) - D(B, CD))
    // l_B = 0.5*(D(A,B) + D(B, CD) - D(A, CD))
    // => l_A + l_B = D(A, B) !!
    // Similarly l_C + l_D = D(C, D) !!
    // And l_e = 0.5 * (lam*(D(A,C)+D(B,D)) + (1-lam)*(D(A,D)+D(B,C)) - D(A,B) - D(C,D)) !!
    // SUM OF ALL 5 EDGES = l_A + l_B + l_C + l_D + l_e
    //   = 0.5*(D(A,B) + D(C,D)) + 0.5*(lam*(D(A,C)+D(B,D)) + (1-lam)*(D(A,D)+D(B,C))) !!
    // (Every other edge in the tree is unaffected by an NNI swap on e under OLS!)
    let lam_before = (1.0 * sr + sp * sl) / ((1.0 + sp) * (sl + sr));
    let len_before = 0.5 * (d_kp + d_lr)
        + 0.5 * (lam_before * (d_kl + d_pr) + (1.0 - lam_before) * (d_kr + d_pl));

    let lam_after = (1.0 * sr + sl * sp) / ((1.0 + sl) * (sp + sr));
    let len_after = 0.5 * (d_kl + d_pr)
        + 0.5 * (lam_after * (d_kp + d_lr) + (1.0 - lam_after) * (d_kr + d_pl));

    len_after - len_before
}
