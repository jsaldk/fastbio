//! Exact O(N^2) Balanced Minimum Evolution SPR topology search (Hordijk & Gascuel 2005 /
//! Lefort, Desper & Gascuel 2015), using:
//! - Zero-allocation pre-order contiguous AVX2/AVX-512 `AvgWorkspace`
//! - Precomputed L2-resident directed internal-node table (`DirStep`, eliminates all
//!   non-local `A[er, ep]` / `A[el, er]` L3 cache misses during the O(N^2) SPR scan!)
//! - Rayon parallel search across all directed subtrees with exact deterministic tie-breaking.

use rayon::prelude::*;

use crate::io::DistanceMatrix;
use crate::nni::SearchReport;
use crate::tree::{AvgWorkspace, Tree};

#[derive(Clone, Copy, Debug)]
struct SprCandidate {
    delta: f64,
    e_prune: usize,
    prune_child: usize,
    e_target: usize,
}

impl SprCandidate {
    #[inline]
    fn better_than(&self, other: &Self) -> bool {
        let eps = 1e-12;
        if self.delta < other.delta - eps {
            true
        } else if (self.delta - other.delta).abs() <= eps {
            (self.e_prune, self.prune_child, self.e_target)
                < (other.e_prune, other.prune_child, other.e_target)
        } else {
            false
        }
    }
}

/// Precomputed per-directed-edge step record (for directed edge `de = 2*p + dir`,
/// entering node `w` along pre-order edge position `p`).
/// 40 bytes (zero padding), fits in L2 cache, and encodes leaf child stops directly
/// via `next_l/next_r == u32::MAX` (eliminating 2 random `steps[]` loads per DFS node!).
#[derive(Clone, Copy)]
pub(crate) struct DirStep {
    /// Precomputed `A[pl, pr]`, `A[pr, p]`, `A[pl, p]`.
    d_lr: f64,
    d_rp: f64,
    d_lp: f64,
    /// Pre-order positions of the two outgoing child edges `(pl, pr)`; `u32::MAX` if leaf.
    pl: u32,
    pr: u32,
    /// Directed-edge indices (`2*p + dir`) for recursing into internal children, or `u32::MAX` if child is a leaf.
    next_l: u32,
    next_r: u32,
}

impl Default for DirStep {
    fn default() -> Self {
        DirStep {
            d_lr: 0.0,
            d_rp: 0.0,
            d_lp: 0.0,
            pl: u32::MAX,
            pr: u32::MAX,
            next_l: u32::MAX,
            next_r: u32::MAX,
        }
    }
}

/// Build the `2 * E` `DirStep` table indexed by `de = (pos << 1) | dir`, where:
/// - `dir = 0`: traversing edge `eid = pos_to_edge[pos]` toward `edges[eid].u`
/// - `dir = 1`: traversing edge `eid = pos_to_edge[pos]` toward `edges[eid].v`
fn build_dir_steps(tree: &Tree, ws: &AvgWorkspace, steps: &mut Vec<DirStep>) {
    let e_cnt = ws.n_edges;
    steps.clear();
    steps.resize(2 * e_cnt, DirStep::default());

    for p in 0..e_cnt {
        let eid = ws.pos_to_edge[p];
        let edge = tree.edges[eid];
        for dir in 0..2usize {
            let dest = if dir == 0 { edge.u } else { edge.v };
            if tree.deg[dest] != 3 {
                continue;
            }
            let (c1, c2) = tree.other_two(dest, eid);
            let pl = ws.edge_to_pos[c1.edge];
            let pr = ws.edge_to_pos[c2.edge];
            let next_l = if tree.deg[c1.to] == 3 {
                let dir_l = if tree.edges[c1.edge].u == c1.to { 0 } else { 1 };
                ((pl << 1) | dir_l) as u32
            } else {
                u32::MAX
            };
            let next_r = if tree.deg[c2.to] == 3 {
                let dir_r = if tree.edges[c2.edge].u == c2.to { 0 } else { 1 };
                ((pr << 1) | dir_r) as u32
            } else {
                u32::MAX
            };
            steps[(p << 1) | dir] = DirStep {
                d_lr: ws.get_by_pos(pl, pr),
                d_rp: ws.get_by_pos(pr, p),
                d_lp: ws.get_by_pos(pl, p),
                pl: pl as u32,
                pr: pr as u32,
                next_l,
                next_r,
            };
        }
    }
}

/// Evaluate all valid regraft edges for directed pruned subtree `(p_prune, dir)`,
/// where `dir = 0` means pruning the `u`-side (attachment node is `v`), `dir = 1` means pruning
/// the `v`-side (attachment node is `u`).
///
/// Inner loop uses a register tail-call DFS loop, `u32::MAX` leaf sentinels (zero child-lookup
/// misses), and a single rare-taken cutoff branch.
#[inline]
fn eval_pruned_subtree(
    tree: &Tree,
    ws: &AvgWorkspace,
    steps: &[DirStep],
    p_prune: usize,
    dir: usize,
    stack: &mut Vec<(u32, f64, f64, f64)>,
) -> Option<SprCandidate> {
    let e_prune = ws.pos_to_edge[p_prune];
    let edge = tree.edges[e_prune];
    let (prune_child, attach_node) = if dir == 0 {
        (edge.u, edge.v)
    } else {
        (edge.v, edge.u)
    };
    if tree.deg[attach_node] != 3 {
        return None;
    }

    // Incoming directed edge to `attach_node` along `e_prune` is `(p_prune << 1) | (1 - dir)`.
    let attach_step = steps[(p_prune << 1) | (1 - dir)];
    let pa = attach_step.pl as usize;
    let pb = attach_step.pr as usize;
    let start_a = attach_step.next_l;
    let start_b = attach_step.next_r;

    let e_cnt = ws.n_edges;
    let row_x = &ws.data[p_prune * e_cnt..(p_prune + 1) * e_cnt];
    let pos_to_edge = &ws.pos_to_edge;

    let mut best_delta = -1e-12f64;
    let mut cutoff = -1e-12f64;
    let mut best_target_pos = usize::MAX;
    let mut best_target_e = usize::MAX;

    for &(start_de, pq) in &[(start_b, pa), (start_a, pb)] {
        if start_de == u32::MAX {
            continue;
        }
        let row_q = &ws.data[pq * e_cnt..(pq + 1) * e_cnt];
        let d_x_q = row_x[pq];

        stack.clear();
        let mut de = start_de;
        let mut cur_delta = 0.0f64;
        let mut d_x_p = d_x_q;
        let mut inv_pow2 = 0.5f64;

        loop {
            // SAFETY: de < steps.len() by construction.
            let st = unsafe { *steps.get_unchecked(de as usize) };
            let pl = st.pl as usize;
            let pr = st.pr as usize;

            let d_xl = unsafe { *row_x.get_unchecked(pl) };
            let d_xr = unsafe { *row_x.get_unchecked(pr) };
            let d_rq = unsafe { *row_q.get_unchecked(pr) };
            let d_lq = unsafe { *row_q.get_unchecked(pl) };

            let base_minus = d_x_p + st.d_lr;

            // Slide X onto pl
            let d_r_pprime = st.d_rp + inv_pow2 * (d_rq - d_xr);
            let delta_l = cur_delta + 0.25 * ((d_xl + d_r_pprime) - base_minus);
            if delta_l <= cutoff {
                if delta_l < -1e-12 && delta_l <= best_delta + 1e-12 {
                    let target_e = unsafe { *pos_to_edge.get_unchecked(pl) };
                    if delta_l < best_delta - 1e-12
                        || best_target_pos == usize::MAX
                        || target_e < best_target_e
                    {
                        best_delta = delta_l;
                        best_target_pos = pl;
                        best_target_e = target_e;
                        cutoff = (best_delta + 1e-12).min(-1e-12);
                    }
                }
            }

            // Slide X onto pr
            let d_l_pprime = st.d_lp + inv_pow2 * (d_lq - d_xl);
            let delta_r = cur_delta + 0.25 * ((d_xr + d_l_pprime) - base_minus);
            if delta_r <= cutoff {
                if delta_r < -1e-12 && delta_r <= best_delta + 1e-12 {
                    let target_e = unsafe { *pos_to_edge.get_unchecked(pr) };
                    if delta_r < best_delta - 1e-12
                        || best_target_pos == usize::MAX
                        || target_e < best_target_e
                    {
                        best_delta = delta_r;
                        best_target_pos = pr;
                        best_target_e = target_e;
                        cutoff = (best_delta + 1e-12).min(-1e-12);
                    }
                }
            }

            let nl = st.next_l;
            let nr = st.next_r;
            let next_pow2 = 0.5 * inv_pow2;
            if nl != u32::MAX {
                if nr != u32::MAX {
                    stack.push((nr, delta_r, 0.5 * (d_x_p + d_xl), next_pow2));
                }
                de = nl;
                cur_delta = delta_l;
                d_x_p = 0.5 * (d_x_p + d_xr);
                inv_pow2 = next_pow2;
            } else if nr != u32::MAX {
                de = nr;
                cur_delta = delta_r;
                d_x_p = 0.5 * (d_x_p + d_xl);
                inv_pow2 = next_pow2;
            } else if let Some((nde, ndelta, ndxp, npow)) = stack.pop() {
                de = nde;
                cur_delta = ndelta;
                d_x_p = ndxp;
                inv_pow2 = npow;
            } else {
                break;
            }
        }
    }

    if best_target_pos != usize::MAX {
        Some(SprCandidate {
            delta: best_delta,
            e_prune,
            prune_child,
            e_target: best_target_e,
        })
    } else {
        None
    }
}

fn find_best_spr(tree: &Tree, ws: &AvgWorkspace, steps: &[DirStep]) -> Option<SprCandidate> {
    let e_cnt = ws.n_edges;

    let reduce_opt = |a: Option<SprCandidate>, b: Option<SprCandidate>| match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) => {
            if x.better_than(&y) {
                Some(x)
            } else {
                Some(y)
            }
        }
    };

    if e_cnt >= 64 {
        (0..e_cnt)
            .into_par_iter()
            .fold(
                || (None::<SprCandidate>, Vec::with_capacity(64)),
                |(mut best, mut stack), p| {
                    // Pairing dir=0 and dir=1 for edge `p` keeps `row_x` hot in L1 cache.
                    if let Some(c) = eval_pruned_subtree(tree, ws, steps, p, 0, &mut stack) {
                        best = reduce_opt(best, Some(c));
                    }
                    if let Some(c) = eval_pruned_subtree(tree, ws, steps, p, 1, &mut stack) {
                        best = reduce_opt(best, Some(c));
                    }
                    (best, stack)
                },
            )
            .map(|(best, _)| best)
            .reduce(|| None, reduce_opt)
    } else {
        let mut stack = Vec::with_capacity(64);
        let mut best = None;
        for p in 0..e_cnt {
            if let Some(c) = eval_pruned_subtree(tree, ws, steps, p, 0, &mut stack) {
                best = reduce_opt(best, Some(c));
            }
            if let Some(c) = eval_pruned_subtree(tree, ws, steps, p, 1, &mut stack) {
                best = reduce_opt(best, Some(c));
            }
        }
        best
    }
}

/// Run steepest-descent exact BME SPR search until a local optimum is reached,
/// reusing a single pre-allocated `AvgWorkspace` and `DirStep` table.
pub fn run_spr_balme(tree: &mut Tree, dm: &DistanceMatrix) -> SearchReport {
    if tree.n_leaves <= 3 {
        let len = tree.assign_balls_lengths(dm);
        return SearchReport {
            initial_length: len,
            final_length: len,
            moves: 0,
            step_lengths: Vec::new(),
        };
    }

    let mut ws = AvgWorkspace::new(tree.n_leaves);
    let mut steps = Vec::with_capacity(2 * ws.n_edges);
    run_spr_balme_with_ws(tree, dm, &mut ws, &mut steps)
}

pub(crate) fn run_spr_balme_with_ws(
    tree: &mut Tree,
    dm: &DistanceMatrix,
    ws: &mut AvgWorkspace,
    steps: &mut Vec<DirStep>,
) -> SearchReport {
    if tree.n_leaves <= 3 {
        let len = tree.assign_balls_lengths(dm);
        return SearchReport {
            initial_length: len,
            final_length: len,
            moves: 0,
            step_lengths: Vec::new(),
        };
    }

    ws.recompute(tree, dm, true);
    let initial_length = tree.bme_length_from_ws(ws);
    let mut cur_len = initial_length;
    let mut moves = 0usize;
    let mut step_lengths = Vec::new();
    let max_iters = (tree.n_leaves * 4).max(64);
    let eps = 1e-10;

    for _ in 0..max_iters {
        build_dir_steps(tree, ws, steps);
        let best = find_best_spr(tree, ws, steps);
        match best {
            Some(cand) if cand.delta < -eps => {
                tree.apply_spr(cand.e_prune, cand.prune_child, cand.e_target);
                ws.recompute(tree, dm, true);
                let new_len = cur_len + cand.delta;
                if new_len >= cur_len - 1e-12 {
                    break;
                }
                cur_len = new_len;
                moves += 1;
                step_lengths.push(cur_len);
            }
            _ => break,
        }
    }

    let final_length = tree.assign_balls_from_ws(ws);

    SearchReport {
        initial_length,
        final_length,
        moves,
        step_lengths,
    }
}
