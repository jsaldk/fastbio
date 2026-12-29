/// Production UPGMA tree builder with nearest-neighbor heuristic.
///
/// Ports the C `fixed_musclesupg_double_realloc_nobk_halfmtx()` from mltaln9.c.
///
/// This is the tree builder used in practice by MAFFT. It uses a
/// nearest-neighbor cache for O(n²) performance, a doubly-linked list
/// for efficient cluster removal, and configurable distance update functions.

mod candidates;
mod v9;
use candidates::Candidates;
use mafft_types::fp::fmadd;
use crate::distance::DistanceMatrix;
use crate::topology::{CompactStep, CompactTree, Topology, TreeChild};

/// Cluster distance update strategy.
#[derive(Debug, Clone, Copy)]
pub enum ClusterMethod {
    /// Average linkage (UPGMA): `(d1 + d2) / 2`
    Average,
    /// Single linkage: `min(d1, d2)`
    Minimum,
    /// Mixed: weighted combination of min and average.
    /// `min(d1,d2) * (1-sueff) + (d1+d2)/2 * sueff`
    Mix { sueff: f64 },
}

impl ClusterMethod {
    fn compute(&self, d1: f64, d2: f64) -> f64 {
        match self {
            Self::Average => (d1 + d2) * 0.5,
            Self::Minimum => d1.min(d2),
            Self::Mix { sueff } => {
                // Match C `mltaln9.c::cluster_mix_double`:
                //   return MIN(d1,d2) * sueff1 + (d1 + d2) * sueff05;
                // Apple clang at -O3 with FP_CONTRACT=on fuses the second product
                // into the add: `fma(d1+d2, sueff05, MIN*sueff1)`. Plain Rust
                // `a*b + c*d` does NOT auto-contract, producing 1-ULP drift in
                // the result. The explicit `fmadd` matches clang's choice on
                // arm64 and restores bit-identical tree lengths (BB20027
                // §B-class fix); under the no-FMA policy (baseline x86-64 gcc
                // emits no FMA) it collapses to the plain mul+add gcc emits.
                // See `mafft_types::fp`.
                let sueff1 = 1.0 - sueff;
                let sueff05 = sueff * 0.5;
                let p = (d1 + d2) * sueff05;
                fmadd(d1.min(d2), sueff1, p)
            }
        }
    }
}

impl Default for ClusterMethod {
    fn default() -> Self {
        Self::Mix { sueff: 0.1 } // MAFFT default: SUEFF = 0.1
    }
}

/// Build a guide tree using the production MUSCLE-style UPGMA with
/// nearest-neighbor heuristic.
///
/// This is significantly faster than textbook NJ for large inputs
/// because it caches each cluster's nearest neighbor and only recomputes
/// when necessary.
pub fn musclesupg(dist: &DistanceMatrix, method: ClusterMethod) -> Topology {
    musclesupg_compact_owned(dist.clone(), method).to_topology()
}

/// Build the same topology while consuming the matrix in-place.
pub fn musclesupg_owned(dist: DistanceMatrix, method: ClusterMethod) -> Topology {
    musclesupg_compact_owned(dist, method).to_topology()
}

/// Build an O(N)-space [`CompactTree`] without cloning per-step member lists.
pub fn musclesupg_compact(dist: &DistanceMatrix, method: ClusterMethod) -> CompactTree {
    musclesupg_compact_owned(dist.clone(), method)
}

/// Build an O(N)-space [`CompactTree`] while mutating `dist` in-place.
///
/// Uses the parallel v9 top-16 shortlist algorithm by default (matching C
/// `fast-mafft` v10 bit-for-bit). Set `FASTBIO_MAFFT_TOP16=0` or
/// `FASTBIO_MAFFT_UPG=old` to force the serial uncached fallback for A/B
/// benchmarking, or `FASTBIO_MAFFT_UPG_CHECK=1` to assert bitwise identity.
pub fn musclesupg_compact_owned(dist: DistanceMatrix, method: ClusterMethod) -> CompactTree {
    let disable_v9 = matches!(std::env::var("FASTBIO_MAFFT_TOP16").as_deref(), Ok("0"))
        || matches!(std::env::var("FASTBIO_MAFFT_UPG").as_deref(), Ok("old"));
    if disable_v9 {
        return build_compact::<false>(dist, method);
    }
    if dist.nseq >= 2 && (dist.nseq as u64) * 2 < u32::MAX as u64 {
        if matches!(std::env::var("FASTBIO_MAFFT_UPG_CHECK").as_deref(), Ok("1")) {
            let reference = build_compact::<false>(dist.clone(), method);
            let fast = v9::build_v9(dist, method);
            assert_eq!(reference.steps.len(), fast.steps.len(), "UPGMA v9 step count mismatch");
            for (k, (r, f)) in reference.steps.iter().zip(&fast.steps).enumerate() {
                assert_eq!(r.left_child, f.left_child, "UPGMA v9 left_child mismatch at step {k}");
                assert_eq!(r.right_child, f.right_child, "UPGMA v9 right_child mismatch at step {k}");
                assert_eq!(r.left_length.to_bits(), f.left_length.to_bits(), "UPGMA v9 left_len mismatch at step {k}");
                assert_eq!(r.right_length.to_bits(), f.right_length.to_bits(), "UPGMA v9 right_len mismatch at step {k}");
            }
            return fast;
        }
        return v9::build_v9(dist, method);
    }
    build_compact::<true>(dist, method)
}

fn build_compact<const CACHE: bool>(mut dist: DistanceMatrix, method: ClusterMethod) -> CompactTree {
    let n = dist.nseq;
    if n <= 1 {
        return CompactTree::new(n);
    }
    if n == 2 {
        let d = dist.get(0, 1);
        let mut tree = CompactTree::new(2);
        tree.steps.push(CompactStep {
            left_child: TreeChild::Leaf(0),
            right_child: TreeChild::Leaf(1),
            left_rep: 0,
            right_rep: 1,
            left_size: 1,
            right_size: 1,
            left_length: d * 0.5,
            right_length: d * 0.5,
        });
        return tree;
    }

    // Active cluster chain (simulates Bchain doubly-linked list)
    let mut active: Vec<bool> = vec![true; n];
    let mut next: Vec<Option<usize>> = (0..n).map(|i| if i + 1 < n { Some(i + 1) } else { None }).collect();
    let mut prev: Vec<Option<usize>> = (0..n).map(|i| if i > 0 { Some(i - 1) } else { None }).collect();
    let first_active = 0usize;

    // Nearest-neighbor cache
    let mut mindisfrom = vec![f64::MAX; n];
    let mut nearest = vec![0usize; n];

    let mut candidates = if CACHE { vec![Candidates::default(); n] } else { Vec::new() };
    // Initialize nearest neighbors
    for i in 0..n {
        rescan::<CACHE>(i, &dist, &active, &mut candidates, &mut mindisfrom[i], &mut nearest[i]);
    }

    // O(N) cluster tracking (no per-step member list copies)
    let mut node: Vec<TreeChild> = (0..n).map(|i| TreeChild::Leaf(i as u32)).collect();
    let rep: Vec<u32> = (0..n).map(|i| i as u32).collect();
    let mut size: Vec<u32> = vec![1u32; n];
    let mut tmplen = vec![0.0f64; n];

    let mut tree = CompactTree::new(n);

    let mut steps_done = 0;
    while steps_done < n - 1 {
        // Find cluster with minimum distance to its nearest neighbor.
        // C's loop: for(acpti=ac; acpti->next!=NULL; ...) — skips the
        // last node in the chain. We match this by checking next[i].is_some().
        let mut min_score = f64::MAX;
        let mut im = 0;

        let mut idx = Some(first_active);
        while let Some(i) = idx {
            if next[i].is_some() && active[i] && mindisfrom[i] < min_score {
                min_score = mindisfrom[i];
                im = i;
            }
            idx = next[i];
        }

        if min_score == f64::MAX {
            break; // no valid pairs left
        }

        let jm = nearest[im];
        if !active[jm] {
            // Nearest was invalidated, recompute and retry (don't count as a step)
            rescan::<CACHE>(im, &dist, &active, &mut candidates, &mut mindisfrom[im], &mut nearest[im]);
            continue;
        }

        // Ensure im < jm for consistent half-matrix access
        let (im, jm) = if im < jm { (im, jm) } else { (jm, im) };

        // Branch lengths (UPGMA-style)
        let node_height = min_score * 0.5;
        let left_len = node_height - tmplen[im];
        let right_len = node_height - tmplen[jm];
        if let Ok(f) = std::env::var("RS_UPGMA_TRACE") {
            use std::io::Write;
            if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
                let _ = writeln!(fp, "step={} im={} jm={} min_score={:.18e} node_height={:.18e} left_len={:.18e} right_len={:.18e} tmplen_im={:.18e} tmplen_jm={:.18e}",
                    steps_done, im, jm, min_score, node_height, left_len, right_len, tmplen[im], tmplen[jm]);
            }
        }

        tree.steps.push(CompactStep {
            left_child: node[im],
            right_child: node[jm],
            left_rep: rep[im],
            right_rep: rep[jm],
            left_size: size[im],
            right_size: size[jm],
            left_length: left_len,
            right_length: right_len,
        });

        // All of im's edges change. Its next rescan must rebuild the bound.
        if CACHE {
            candidates[im].invalidate();
        }
        // Update distances: merge jm into im  (C lines 8248-8298)
        mindisfrom[im] = 999.9; // C uses 999.9 (mltaln9.c:8249)

        let mut idx = Some(first_active);
        while let Some(i) = idx {
            if !active[i] || i == im || i == jm {
                idx = next[i];
                continue;
            }

            let d_im = dist.get(i, im);
            let d_jm = dist.get(i, jm);
            let new_dist = method.compute(d_im, d_jm);

            dist.set(i, im, new_dist);
            if CACHE {
                candidates[i].changed(i, im, jm, new_dist, &active);
            }

            // C lines 8283-8296: update nearest cache
            if new_dist < mindisfrom[i] {
                mindisfrom[i] = new_dist;
                nearest[i] = im;
            }
            if new_dist < mindisfrom[im] {
                mindisfrom[im] = new_dist;
                nearest[im] = i;
            }
            // C line 8293: if nearest was jm, just redirect to im (no recompute)
            if nearest[i] == jm {
                nearest[i] = im;
            }

            idx = next[i];
        }

        // Remove jm from chain BEFORE revalidation (matching C lines 8301-8305)
        active[jm] = false;
        if let Some(p) = prev[jm] {
            next[p] = next[jm];
        }
        if let Some(nx) = next[jm] {
            prev[nx] = prev[jm];
        }

        // Revalidation pass (C lines 8311-8330):
        // For any cluster whose nearest is im, check if the cached distance
        // is stale and recompute if needed.
        let mut idx = Some(first_active);
        while let Some(i) = idx {
            if active[i] && nearest[i] == im {
                let d = dist.get(i, im);
                if d > mindisfrom[i] {
                    rescan::<CACHE>(i, &dist, &active, &mut candidates, &mut mindisfrom[i], &mut nearest[i]);
                }
            }
            idx = next[i];
        }

        // Merge cluster metadata in O(1)
        node[im] = TreeChild::Node(steps_done as u32);
        size[im] += size[jm];
        tmplen[im] = node_height;
        steps_done += 1;
    }

    tree
}

#[inline]
fn rescan<const CACHE: bool>(
    pos: usize,
    dist: &DistanceMatrix,
    active: &[bool],
    candidates: &mut [Candidates],
    distance: &mut f64,
    nearest: &mut usize,
) {
    if CACHE {
        (*distance, *nearest) = candidates[pos].nearest(pos, dist, active);
    } else {
        find_nearest(pos, dist, active, active.len(), distance, nearest);
    }
}

/// Find nearest active neighbor for cluster `pos`.
///
/// Matches C's `setnearest()` traversal order: forward from pos first
/// (pos+1, pos+2, ..., n-1), then backward (0, 1, ..., pos-1).
/// With strict `<` comparison, this means for tied distances, the first
/// encountered in forward direction wins, matching C's tie-breaking.
fn find_nearest(
    pos: usize,
    dist: &DistanceMatrix,
    active: &[bool],
    n: usize,
    out_mindis: &mut f64,
    out_nearest: &mut usize,
) {
    let mut best_dist = f64::MAX;
    let mut best_idx = 0;

    // Forward: pos+1 .. n-1 (contiguous slice read)
    let row = dist.row(pos);
    for (off, &d) in row.iter().enumerate() {
        let j = pos + 1 + off;
        if active[j] && d < best_dist {
            best_dist = d;
            best_idx = j;
        }
    }

    // Backward: 0 .. pos-1
    let data = dist.as_slice();
    let offsets = dist.row_offsets();
    for j in 0..pos {
        if !active[j] {
            continue;
        }
        let d = data[offsets[j] + (pos - j - 1)];
        if d < best_dist {
            best_dist = d;
            best_idx = j;
        }
    }
    let _ = n;

    *out_mindis = best_dist;
    *out_nearest = best_idx;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare_top16(dm: &DistanceMatrix) {
        for method in [ClusterMethod::Minimum, ClusterMethod::Average, ClusterMethod::default()] {
            let plain = build_compact::<false>(dm.clone(), method).to_topology();
            let cached = build_compact::<true>(dm.clone(), method).to_topology();
            let fast_v9 = v9::build_v9(dm.clone(), method).to_topology();
            for other in [&cached, &fast_v9] {
                assert_eq!(plain.nseq, other.nseq);
                assert_eq!(plain.steps.len(), other.steps.len());
                for (p, c) in plain.steps.iter().zip(&other.steps) {
                    assert_eq!(p.left, c.left);
                    assert_eq!(p.right, c.right);
                    assert_eq!(p.left_length.to_bits(), c.left_length.to_bits());
                    assert_eq!(p.right_length.to_bits(), c.right_length.to_bits());
                }
            }
        }
    }

    #[test]
    fn v9_parallel_matches_serial_with_ties_and_nonfinite() {
        // Test parallel threshold (N=2200 > PARMIN=2048) with heavy ties.
        let n = 2200usize;
        let mut dm = DistanceMatrix::new(n);
        let mut state = 0x9e3779b97f4a7c15u64;
        for i in 0..n {
            let row = dm.row_mut(i);
            for slot in row.iter_mut() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *slot = (state % 23) as f64 / 23.0;
            }
        }
        let plain = build_compact::<false>(dm.clone(), ClusterMethod::default());
        let fast = v9::build_v9(dm, ClusterMethod::default());
        assert_eq!(plain.steps.len(), fast.steps.len());
        for (k, (p, f)) in plain.steps.iter().zip(&fast.steps).enumerate() {
            assert_eq!(p.left_child, f.left_child, "step {k} left_child");
            assert_eq!(p.right_child, f.right_child, "step {k} right_child");
            assert_eq!(p.left_length.to_bits(), f.left_length.to_bits(), "step {k} left_len");
            assert_eq!(p.right_length.to_bits(), f.right_length.to_bits(), "step {k} right_len");
        }

        // Also check non-finite and signed-zero distances.
        let mut nf = DistanceMatrix::new(7);
        let vals = [f64::NAN, f64::MAX, f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.0, 0.5];
        let mut k = 0;
        for i in 0..7 {
            for j in (i + 1)..7 {
                nf.set(i, j, vals[k % vals.len()]);
                k += 1;
            }
        }
        compare_top16(&nf);
    }

    #[test]
    fn top16_exhaustive_small_trees() {
        for n in 0usize..=5 {
            let pairs = n * n.saturating_sub(1) / 2;
            for mut bits in 0..(1usize << pairs) {
                let mut dm = DistanceMatrix::new(n);
                for i in 0..n {
                    for j in i + 1..n {
                        dm.set(i, j, if bits & 1 == 0 { 0.125 } else { 0.75 });
                        bits >>= 1;
                    }
                }
                compare_top16(&dm);
            }
        }
    }

    #[test]
    fn top16_over_capacity_tree_bits() {
        let mut state = 0xcef80d621b2a9087u64;
        for n in [16, 17, 18, 19, 32, 63, 96] {
            for levels in [1, 2, 5, 37, 1 << 20] {
                let mut dm = DistanceMatrix::new(n);
                for i in 0..n {
                    for j in i + 1..n {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        dm.set(i, j, (state % levels) as f64 / levels as f64);
                    }
                }
                compare_top16(&dm);
            }
        }
    }

    #[test]
    fn musclesupg_two_sequences() {
        let mut dm = DistanceMatrix::new(2);
        dm.set(0, 1, 0.4);
        let topo = musclesupg(&dm, ClusterMethod::Average);
        assert_eq!(topo.num_steps(), 1);
        assert!((topo.steps[0].left_length - 0.2).abs() < 1e-10);
    }

    #[test]
    fn musclesupg_joins_closest() {
        let mut dm = DistanceMatrix::new(4);
        dm.set(0, 1, 0.1); // closest
        dm.set(0, 2, 0.5);
        dm.set(0, 3, 0.6);
        dm.set(1, 2, 0.5);
        dm.set(1, 3, 0.6);
        dm.set(2, 3, 0.2); // second closest

        let topo = musclesupg(&dm, ClusterMethod::Average);
        assert!(topo.is_complete());

        // First join should be 0+1 (distance 0.1)
        let first = &topo.steps[0];
        let mut joined: Vec<usize> = first.left.iter().chain(first.right.iter()).copied().collect();
        joined.sort();
        assert_eq!(joined, vec![0, 1]);
    }

    #[test]
    fn musclesupg_preserves_all() {
        let mut dm = DistanceMatrix::new(5);
        for i in 0..5 {
            for j in (i + 1)..5 {
                dm.set(i, j, (i + j + 1) as f64 * 0.1);
            }
        }
        let topo = musclesupg(&dm, ClusterMethod::default());
        let last = topo.steps.last().unwrap();
        let mut all: Vec<usize> = last.left.iter().chain(last.right.iter()).copied().collect();
        all.sort();
        assert_eq!(all, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn mix_method() {
        let m = ClusterMethod::Mix { sueff: 0.1 };
        // min(2,3) * 0.9 + (2+3)/2 * 0.1 = 1.8 + 0.25 = 2.05
        let result = m.compute(2.0, 3.0);
        assert!((result - 2.05).abs() < 1e-10);
    }
}
