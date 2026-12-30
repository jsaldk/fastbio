//! Experimental CPU guide only. Reference: steineggerlab/foldmason dd3c235.
//! Progressive profiles and refinement deliberately stay on the Rust path.
use super::{pairwise_sw_scores_cpu, GuideTree, MsaOpts, StructDb, ALPH};
use crate::matrix::BLOSUM62_OUT;
use std::cmp::Reverse;

type Matrix = [[i16; ALPH]; ALPH];
type Edge = (Reverse<i32>, usize, usize);

// MMseqs reconstructs joint probabilities before re-estimating the marginals.
// Never round the text scores before applying bit factor and bias.
fn matrix(text: &str, factor: f64, bias: f32) -> (Matrix, [f64; ALPH]) {
    let mut lines = text.lines().skip(1);
    let mut bg = [0.; ALPH];
    for (p, x) in bg
        .iter_mut()
        .zip(lines.next().unwrap().split_whitespace().skip(4))
    {
        *p = x.parse::<f64>().unwrap();
    }
    let lambda: f64 = lines
        .next()
        .unwrap()
        .split_whitespace()
        .last()
        .unwrap()
        .parse()
        .unwrap();
    for i in 0..ALPH - 1 {
        bg[i] *= 1. - bg[ALPH - 1];
    }
    let mut joint = [[0.; ALPH]; ALPH];
    let mut marginal = [0.; ALPH];
    for (i, line) in lines.skip(1).enumerate() {
        for (j, x) in line.split_whitespace().skip(1).enumerate() {
            let v = (lambda * x.parse::<f64>().unwrap()).exp() * bg[i] * bg[j];
            joint[i][j] = v;
            marginal[i] += v;
        }
    }
    marginal[ALPH - 1] = 1e-5;
    let mut sub = [[0; ALPH]; ALPH];
    for i in 0..ALPH {
        for j in 0..ALPH {
            let bits = (joint[i][j] / (marginal[i] * marginal[j])).log2();
            sub[i][j] = (factor as f32 as f64 * bits + bias as f64).round() as i16;
        }
    }
    (sub, bg)
}

// ssw_init receives the AA matrix for BOTH local corrections.
// Reproduce its f32 accumulator and round each channel independently.
fn bias(seq: &[u8], i: usize, aa: &Matrix, bg: &[f64; ALPH]) -> i16 {
    let row = &aa[seq[i] as usize];
    let window = &seq[i.saturating_sub(20)..(i + 20).min(seq.len())];
    let sum =
        window.iter().map(|&x| row[x as usize] as i32).sum::<i32>() - row[seq[i] as usize] as i32;
    let mut delta = -(sum as f32) / window.len() as f32;
    for j in 0..ALPH {
        delta = (delta as f64 + bg[j] * row[j] as f64) as f32;
    }
    delta.round() as i16
}

pub fn scores(db: &StructDb, o: &MsaOpts) -> Result<(Matrix, Matrix, Vec<Vec<i32>>), String> {
    if o.fast
        || o.bitfactor_aa != 1.1
        || o.bitfactor_3di != 2.1
        || o.score_bias != 4.6
        || o.sw_gap_open != 9
        || o.sw_gap_extend != 8
    {
        return Err("experimental stock guide requires standard non-fast SW settings".into());
    }
    let (a, bg) = matrix(BLOSUM62_OUT, o.bitfactor_aa, o.score_bias);
    let (t, _) = matrix(
        include_str!("../../data/stock-dd3c235.out"),
        o.bitfactor_3di,
        o.score_bias,
    );
    let mut correction = Vec::new();
    if o.comp_bias_corr {
        correction.reserve(db.total_residues());
        for i in 0..db.n() {
            let (q, s) = (db.aa(i), db.ss(i));
            for k in 0..q.len() {
                correction.push(bias(q, k, &a, &bg) + bias(s, k, &a, &bg));
            }
        }
    }
    // One i32 upper triangle. No f64 distances, square matrix or full edge list.
    let rows = pairwise_sw_scores_cpu(
        db,
        o.comp_bias_corr.then_some(&correction[..]),
        a.as_flattened().try_into().unwrap(),
        t.as_flattened().try_into().unwrap(),
        o.sw_gap_open,
        o.sw_gap_extend,
        o.threads,
    );
    Ok((a, t, rows))
}

// A strict (descending score, ascending query, ascending target) order makes
// the spanning tree unique. Prim selects the same edges as sorted Kruskal,
// with O(n) auxiliary memory. Sort only the n-1 accepted edges.
fn spanning(rows: &[Vec<i32>]) -> Vec<Edge> {
    let n = rows.len();
    let mut seen = vec![false; n];
    let mut best = vec![(Reverse(i32::MIN), usize::MAX, usize::MAX); n];
    let mut edges = Vec::with_capacity(n - 1);
    let mut u = 0;
    for _ in 1..n {
        seen[u] = true;
        let mut next = None;
        for v in 0..n {
            if seen[v] {
                continue;
            }
            let (i, j) = (u.min(v), u.max(v));
            best[v] = best[v].min((Reverse(rows[i][j - i]), i, j));
            if next.is_none_or(|w| best[v] < best[w]) {
                next = Some(v);
            }
        }
        u = next.unwrap();
        edges.push(best[u]);
    }
    edges.sort_unstable();
    edges
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

pub(super) fn tree(rows: &[Vec<i32>]) -> GuideTree {
    let n = rows.len();
    let mut edges = spanning(rows);
    let mut parent: Vec<_> = (0..n).collect();
    let mut trees: Vec<_> = (0..n).map(|i| Some(GuideTree::Leaf(i))).collect();
    let mut used = vec![false; n];
    let mut start = 0;
    while start < edges.len() {
        used.fill(false);
        // balanceTree uses a stateful, bidirectional std::partition. The
        // right-to-left scan matters when two remaining edges conflict.
        let mut accept = |(_, i, j): Edge| {
            let a = root(&mut parent, i);
            let b = root(&mut parent, j);
            if used[a] || used[b] {
                return false;
            }
            used[a] = true;
            used[b] = true;
            parent[b] = a;
            let left = trees[a].take().unwrap();
            let right = trees[b].take().unwrap();
            trees[a] = Some(GuideTree::Node(Box::new(left), Box::new(right)));
            true
        };
        let mut end = edges.len();
        while start < end {
            if accept(edges[start]) {
                start += 1;
                continue;
            }
            end -= 1;
            while end > start && !accept(edges[end]) {
                end -= 1;
            }
            if end > start {
                edges.swap(start, end);
                start += 1;
            }
        }
    }
    trees[root(&mut parent, 0)].take().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stock_matrix_and_globin_tree() {
        let (a, _) = matrix(BLOSUM62_OUT, 1.1, 4.6);
        let (t, _) = matrix(include_str!("../../data/stock-dd3c235.out"), 2.1, 4.6);
        assert_eq!((a[0][0], t[0][0]), (7, 11));
        // Upper off-diagonals from the dd3c235 regression/data domains in
        // filename order. Diagonals are irrelevant and set to zero.
        let rows = vec![
            vec![0, 1592, 1593, 1691, 1561],
            vec![0, 1707, 1930, 1806],
            vec![0, 1815, 1716],
            vec![0, 1847],
            vec![0],
        ];
        let names = (0..5).map(|i| i.to_string()).collect::<Vec<_>>();
        assert_eq!(tree(&rows).to_newick(&names), "(0,(2,((1,3),4)));");
    }
    #[test]
    fn tied_edges_match_sorted_kruskal() {
        for n in 2..32 {
            for seed in 0..8 {
                let rows: Vec<Vec<i32>> = (0..n)
                    .map(|i| {
                        (i..n)
                            .map(|j| ((i * 17 + j * 31 + i * j * seed) % (seed + 1)) as i32)
                            .collect()
                    })
                    .collect();
                let mut all = vec![];
                for i in 0..n {
                    for j in i + 1..n {
                        all.push((Reverse(rows[i][j - i]), i, j));
                    }
                }
                all.sort_unstable();
                let mut parent: Vec<_> = (0..n).collect();
                all.retain(|&(_, i, j)| {
                    let a = root(&mut parent, i);
                    let b = root(&mut parent, j);
                    parent[b] = a;
                    a != b
                });
                assert_eq!(spanning(&rows), all);
            }
        }
    }
}

// structuremsa.cpp uses the profile as query when just one side is a
// profile. For profile/profile the reference compares sums of 3Di Neff.
// Rust does not have those Neff arrays. Retain tree order at those forks.
fn member_order(t: &GuideTree, ids: &mut Vec<usize>) {
    match t {
        GuideTree::Leaf(i) => ids.push(*i),
        GuideTree::Node(l, r) => {
            let swap = matches!((&**l, &**r), (GuideTree::Leaf(_), GuideTree::Node(..)));
            let (q, target) = if swap { (r, l) } else { (l, r) };
            member_order(q, ids);
            member_order(target, ids);
        }
    }
}

// Apply the permutation only after refinement. Never change DP direction,
// floating-point accumulation, or the random split order to reorder FASTA.
pub(super) fn order_rows(t: &GuideTree, p: &mut super::Profile, n: usize) {
    let mut ids = Vec::with_capacity(n);
    member_order(t, &mut ids);
    let mut pos = vec![usize::MAX; n];
    for (i, &id) in p.seq_ids.iter().enumerate() {
        if pos[id] != usize::MAX {
            return; // A user-supplied tree can repeat IDs.
        }
        pos[id] = i;
    }
    for (i, id) in ids.into_iter().enumerate() {
        let j = pos[id];
        pos[p.seq_ids[i]] = j;
        pos[id] = i;
        p.seq_ids.swap(i, j);
        p.aa_rows.swap(i, j);
        p.s3di_rows.swap(i, j);
    }
}

#[test]
fn profile_precedes_singleton_without_reversing_leaf_pairs() {
    use GuideTree::{Leaf, Node};
    let mut ids = vec![];
    let pair = |i, j| Node(Box::new(Leaf(i)), Box::new(Leaf(j)));
    let right = Node(Box::new(Leaf(2)), Box::new(pair(3, 4)));
    member_order(&Node(Box::new(pair(0, 1)), Box::new(right)), &mut ids);
    assert_eq!(ids, [0, 1, 3, 4, 2]);
}
