//! Balanced Minimum Evolution (NNI_BalME) and OLS Minimum Evolution (NNI_OLSME)
//! Nearest-Neighbor Interchange topology optimization with exact O(N)/O(N log N)
//! incremental AvgWorkspace updates.

use crate::io::DistanceMatrix;
use crate::tree::{AvgWorkspace, Tree};

#[derive(Clone, Debug, Default)]
pub struct SearchReport {
    pub initial_length: f64,
    pub final_length: f64,
    pub moves: usize,
    pub step_lengths: Vec<f64>,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ols_nni_delta(
    d_ab: f64,
    d_cd: f64,
    d_ac: f64,
    d_bd: f64,
    d_ad: f64,
    d_bc: f64,
    sa: f64,
    sb: f64,
    sc: f64,
    sd: f64,
) -> f64 {
    let lam_before = (sa * sd + sb * sc) / ((sa + sb) * (sc + sd));
    let lam_after = (sa * sd + sc * sb) / ((sa + sc) * (sb + sd));
    let before = 0.5 * (d_ab + d_cd)
        + 0.5 * (lam_before * (d_ac + d_bd) + (1.0 - lam_before) * (d_ad + d_bc));
    let after = 0.5 * (d_ac + d_bd)
        + 0.5 * (lam_after * (d_ab + d_cd) + (1.0 - lam_after) * (d_ad + d_bc));
    after - before
}

/// Run steepest-descent BalME NNI (`balanced = true`) or OLSME NNI (`balanced = false`)
/// using exact in-place incremental matrix updates (ZERO per-move O(N^2) rebuilds!).
pub fn run_nni(tree: &mut Tree, dm: &DistanceMatrix, balanced: bool) -> SearchReport {
    if tree.n_leaves <= 3 {
        let len = if balanced {
            tree.assign_balls_lengths(dm)
        } else {
            tree.assign_ols_lengths(dm)
        };
        return SearchReport {
            initial_length: len,
            final_length: len,
            moves: 0,
            step_lengths: Vec::new(),
        };
    }

    let mut ws = AvgWorkspace::new(tree.n_leaves);
    run_nni_with_ws(tree, dm, balanced, &mut ws)
}

pub(crate) fn run_nni_with_ws(
    tree: &mut Tree,
    dm: &DistanceMatrix,
    balanced: bool,
    ws: &mut AvgWorkspace,
) -> SearchReport {
    if tree.n_leaves <= 3 {
        let len = if balanced {
            tree.assign_balls_lengths(dm)
        } else {
            tree.assign_ols_lengths(dm)
        };
        return SearchReport {
            initial_length: len,
            final_length: len,
            moves: 0,
            step_lengths: Vec::new(),
        };
    }

    ws.recompute(tree, dm, balanced);
    let initial_length = if balanced {
        tree.assign_balls_from_ws(ws)
    } else {
        tree.assign_ols_from_ws(ws)
    };

    let mut cur_len = initial_length;
    let mut moves = 0usize;
    let mut step_lengths = Vec::new();
    let max_iters = (tree.n_leaves * 4).max(64);
    let eps = 1e-10;

    for _ in 0..max_iters {
        let best = find_best_nni(tree, ws, balanced);
        match best {
            Some((delta, eid, ea, eb, ec, ed)) if delta < -eps => {
                tree.apply_nni(eid, eb, ec);
                ws.update_after_nni(tree, eid, ea, eb, ec, ed, balanced);
                cur_len += delta;
                moves += 1;
                step_lengths.push(cur_len);
            }
            _ => break,
        }
    }

    // Assign exact final branch lengths from the maintained workspace (O(N)!)
    let final_length = if balanced {
        tree.assign_balls_from_ws(ws)
    } else {
        tree.assign_ols_from_ws(ws)
    };

    SearchReport {
        initial_length,
        final_length,
        moves,
        step_lengths,
    }
}

/// Evaluate all `2 * (N - 3)` NNI swaps across all internal edges and return the best
/// `(delta, internal_edge, ea, eb, ec, ed)` with deterministic tie-breaking.
fn find_best_nni(
    tree: &Tree,
    ws: &AvgWorkspace,
    balanced: bool,
) -> Option<(f64, usize, usize, usize, usize, usize)> {
    let n = tree.n_leaves;
    let mut best_delta = 0.0f64;
    let mut best_move: Option<(usize, usize, usize, usize, usize)> = None;

    for eid in 0..tree.edges.len() {
        let u = tree.edges[eid].u;
        let v = tree.edges[eid].v;
        if tree.deg[u] != 3 || tree.deg[v] != 3 {
            continue;
        }
        let (a, b) = tree.other_two(u, eid);
        let (c, d) = tree.other_two(v, eid);

        let d_ab = ws.get_by_edge(a.edge, b.edge);
        let d_cd = ws.get_by_edge(c.edge, d.edge);
        let d_ac = ws.get_by_edge(a.edge, c.edge);
        let d_bd = ws.get_by_edge(b.edge, d.edge);
        let d_ad = ws.get_by_edge(a.edge, d.edge);
        let d_bc = ws.get_by_edge(b.edge, c.edge);

        let (delta1, delta2) = if balanced {
            let base = d_ab + d_cd;
            (0.25 * ((d_ac + d_bd) - base), 0.25 * ((d_ad + d_bc) - base))
        } else {
            let sa = ws.subtree_size_by_edge(a.edge, a.to, n) as f64;
            let sb = ws.subtree_size_by_edge(b.edge, b.to, n) as f64;
            let sc = ws.subtree_size_by_edge(c.edge, c.to, n) as f64;
            let sd = ws.subtree_size_by_edge(d.edge, d.to, n) as f64;
            (
                ols_nni_delta(d_ab, d_cd, d_ac, d_bd, d_ad, d_bc, sa, sb, sc, sd),
                ols_nni_delta(d_ab, d_cd, d_ad, d_bc, d_ac, d_bd, sa, sb, sd, sc),
            )
        };

        if delta1 < best_delta - 1e-13 {
            best_delta = delta1;
            best_move = Some((eid, a.edge, b.edge, c.edge, d.edge));
        }
        if delta2 < best_delta - 1e-13 {
            best_delta = delta2;
            best_move = Some((eid, a.edge, b.edge, d.edge, c.edge));
        }
    }

    best_move.map(|(eid, ea, eb, ec, ed)| (best_delta, eid, ea, eb, ec, ed))
}
