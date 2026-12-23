use crate::alignment::Alignment;
use crate::likelihood::{NodeSlot, TreeEvaluator};
use crate::model::SubstModel;
use crate::search::{CandidateTree, Rng64};
use crate::tree::UnrootedTree;
use std::collections::HashMap;

/// Compute SH-aLRT branch supports (`0.0..100.0`) for all internal edges of `tree`.
pub fn compute_sh_alrt(
    tree: &UnrootedTree,
    model: &SubstModel,
    eval: &mut TreeEvaluator,
    replicates: usize,
    blmin: f64,
    blmax: f64,
    seed: u64,
) -> Result<HashMap<(usize, usize), f64>, String> {
    let mut supports = HashMap::new();
    let internal_edges = tree.internal_edges();
    if internal_edges.is_empty() {
        return Ok(supports);
    }

    let aln = eval.aln;
    let n_sites = aln.n_sites;
    let n_pat = aln.n_patterns;
    let site_to_pat = &aln.site_to_pattern;
    let mut rng = Rng64::new(seed ^ 0xA5A5_5A5A_1234_5678);

    // Pre-generate bootstrap site-pattern weight vectors if replicates > 0
    let mut boot_weights: Vec<Vec<f64>> = Vec::with_capacity(replicates);
    for _ in 0..replicates {
        let mut w = vec![0.0f64; n_pat];
        for _ in 0..n_sites {
            let s = rng.next_usize(n_sites);
            w[site_to_pat[s]] += 1.0;
        }
        boot_weights.push(w);
    }

    for (u, v) in internal_edges {
        eval.ensure_edge(tree, model, u, v)?;
        let l_uv = tree.get_edge_len(u, v);
        let su = eval.node_to_slot(u);
        let sv = eval.node_to_slot(v);
        let (lh0, lnl0) = eval.site_lnl_slots(model, su, sv, l_uv)?;

        let [(a, la), (b, lb)] = tree.other_two(u, v);
        let [(c, lc), (d, ld)] = tree.other_two(v, u);
        eval.ensure_subtree(tree, model, a, u)?;
        eval.ensure_subtree(tree, model, b, u)?;
        eval.ensure_subtree(tree, model, c, v)?;
        eval.ensure_subtree(tree, model, d, v)?;

        let sa = eval.node_to_slot(a);
        let sb = eval.node_to_slot(b);
        let sc = eval.node_to_slot(c);
        let sd = eval.node_to_slot(d);
        let s0 = eval.scratch0;
        let s1 = eval.scratch1;

        // NNI-1
        eval.prune_into(model, s0, sa, la, sc, lc)?;
        eval.prune_into(model, s1, sb, lb, sd, ld)?;
        let (t1, _) = eval.opt_slots_branch(
            model,
            NodeSlot::Clv(s0),
            NodeSlot::Clv(s1),
            l_uv,
            blmin,
            blmax,
            1e-4,
            5,
        )?;
        let (lh1, lnl1) = eval.site_lnl_slots(model, NodeSlot::Clv(s0), NodeSlot::Clv(s1), t1)?;

        // NNI-2
        eval.prune_into(model, s0, sa, la, sd, ld)?;
        eval.prune_into(model, s1, sb, lb, sc, lc)?;
        let (t2, _) = eval.opt_slots_branch(
            model,
            NodeSlot::Clv(s0),
            NodeSlot::Clv(s1),
            l_uv,
            blmin,
            blmax,
            1e-4,
            5,
        )?;
        let (lh2, lnl2) = eval.site_lnl_slots(model, NodeSlot::Clv(s0), NodeSlot::Clv(s1), t2)?;

        let t_obs = lnl0 - lnl1.max(lnl2);
        let sup = if replicates == 0 {
            // Parametric aLRT (Anisimova & Gascuel 2006)
            if t_obs <= 0.0 {
                0.0
            } else {
                // 0.5 + 0.5 * chi2_cdf_1(2 * t_obs) = 0.5 * (1 + erf(sqrt(t_obs)))
                let p = 0.5 * (1.0 + erf_approx(t_obs.sqrt()));
                (p * 100.0).clamp(0.0, 100.0)
            }
        } else if t_obs <= 0.0 {
            0.0
        } else {
            let mut wins = 0usize;
            for bw in &boot_weights {
                let mut b0 = 0.0;
                let mut b1 = 0.0;
                let mut b2 = 0.0;
                for p in 0..n_pat {
                    let wp = bw[p];
                    if wp > 0.0 {
                        b0 += wp * lh0[p];
                        b1 += wp * lh1[p];
                        b2 += wp * lh2[p];
                    }
                }
                // SH centering
                let c0 = b0 - lnl0;
                let c1 = b1 - lnl1;
                let c2 = b2 - lnl2;
                let t_null = (c1.max(c2) - c0).max(0.0);
                if t_obs > t_null {
                    wins += 1;
                }
            }
            (100.0 * (wins as f64) / (replicates as f64)).clamp(0.0, 100.0)
        };

        let key = if u < v { (u, v) } else { (v, u) };
        supports.insert(key, sup);
    }

    Ok(supports)
}

/// Compute RELL ultrafast bootstrap split supports (`0..100`) on internal edges of `ml_tree`.
pub fn compute_rell_bootstrap(
    aln: &Alignment,
    ml_tree: &UnrootedTree,
    candidates: &[CandidateTree],
    replicates: usize,
    seed: u64,
) -> HashMap<(usize, usize), f64> {
    let mut out = HashMap::new();
    let internal_edges = ml_tree.internal_edges();
    if internal_edges.is_empty() || candidates.is_empty() || replicates == 0 {
        return out;
    }

    // Precompute bipartitions for each candidate tree
    let cand_splits: Vec<_> = candidates.iter().map(|c| c.tree.bipartitions()).collect();

    // Precompute bipartition of each internal edge of ml_tree
    let words = (ml_tree.n_tips + 63) / 64;
    let mut edge_splits: Vec<((usize, usize), Vec<u64>)> = Vec::with_capacity(internal_edges.len());
    for &(u, v) in &internal_edges {
        let mut bits = vec![0u64; words];
        let mut stack = vec![(u, v)];
        while let Some((cur, par)) = stack.pop() {
            if ml_tree.is_tip(cur) {
                bits[cur / 64] |= 1u64 << (cur % 64);
            } else {
                for e in &ml_tree.adj[cur] {
                    if e.to != par {
                        stack.push((e.to, cur));
                    }
                }
            }
        }
        if (bits[0] & 1) == 0 {
            for w in 0..words {
                bits[w] = !bits[w];
            }
            let rem = ml_tree.n_tips % 64;
            if rem != 0 {
                bits[words - 1] &= (1u64 << rem) - 1;
            }
        }
        edge_splits.push(((u.min(v), u.max(v)), bits));
    }

    let n_sites = aln.n_sites;
    let n_pat = aln.n_patterns;
    let site_to_pat = &aln.site_to_pattern;
    let mut rng = Rng64::new(seed ^ 0x55AA_F00D_CAFE_BABEu64);
    let mut edge_hits = vec![0usize; edge_splits.len()];
    let mut w = vec![0.0f64; n_pat];

    for _ in 0..replicates {
        for x in &mut w {
            *x = 0.0;
        }
        for _ in 0..n_sites {
            let s = rng.next_usize(n_sites);
            w[site_to_pat[s]] += 1.0;
        }

        let mut best_c = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (ci, cand) in candidates.iter().enumerate() {
            let mut sc = 0.0;
            for p in 0..n_pat {
                let wp = w[p];
                if wp > 0.0 {
                    sc += wp * cand.site_lnl[p];
                }
            }
            if sc > best_score {
                best_score = sc;
                best_c = ci;
            }
        }

        let win_splits = &cand_splits[best_c];
        for (ei, (_, sp)) in edge_splits.iter().enumerate() {
            if win_splits.contains(sp) {
                edge_hits[ei] += 1;
            }
        }
    }

    for (ei, (key, _)) in edge_splits.into_iter().enumerate() {
        let pct = (100.0 * (edge_hits[ei] as f64) / (replicates as f64)).clamp(0.0, 100.0);
        out.insert(key, pct);
    }
    out
}

fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max error 1.5e-7)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}
