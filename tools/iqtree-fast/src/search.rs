use crate::alignment::{Alignment, SeqType};
use crate::cli::DeviceArg;
use crate::likelihood::{NodeSlot, TreeEvaluator};
use crate::model::{BaseModel, FreqMode, ModelSpec, SubstModel};
use crate::optimize::{optimize_all_branches, optimize_branches_pass, optimize_tree_and_model};
use crate::tree::UnrootedTree;

/// Simple deterministic SplitMix64 PRNG so CPU 1t/Nt and GPU CU13/CU12 match identically.
#[derive(Debug, Clone)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E3779B97F4A7C15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

/// Candidate tree snapshot with per-pattern log-likelihoods for RELL ultrafast bootstrap.
#[derive(Debug, Clone)]
pub struct CandidateTree {
    pub tree: UnrootedTree,
    pub lnl: f64,
    pub site_lnl: Vec<f64>,
}

/// Perform one full NNI hill-climbing sweep over all internal edges of `tree`.
/// Returns `(n_swaps_accepted, current_lnl)`.
pub fn nni_sweep(
    tree: &mut UnrootedTree,
    model: &SubstModel,
    eval: &mut TreeEvaluator,
    blmin: f64,
    blmax: f64,
    record_candidates: Option<&mut Vec<CandidateTree>>,
) -> Result<(usize, f64), String> {
    let internal_edges = tree.internal_edges();
    let mut swaps = 0usize;
    let mut best_tree_lnl = eval.tree_lnl(tree, model)?;
    let mut cands = record_candidates;

    for (u, v) in internal_edges {
        // Verify (u, v) is still an internal edge after earlier swaps in this sweep
        if !tree.adj[u].iter().any(|e| e.to == v) {
            continue;
        }
        eval.ensure_edge(tree, model, u, v)?;
        let l_uv = tree.get_edge_len(u, v);
        let su = eval.node_to_slot(u);
        let sv = eval.node_to_slot(v);
        let (cur_t, cur_lnl) =
            eval.opt_slots_branch(model, su, sv, l_uv, blmin, blmax, 1e-4, 5)?;
        tree.set_edge_len(u, v, cur_t);
        best_tree_lnl = cur_lnl;

        let [(a, la), (b, lb)] = tree.other_two(u, v);
        let [(c, lc), (d, ld)] = tree.other_two(v, u);
        // Ensure all 4 surrounding subtrees are valid looking toward u/v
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

        // NNI-1: swap b <-> c  => (a, c) | (b, d)
        eval.prune_into(model, s0, sa, la, sc, lc)?;
        eval.prune_into(model, s1, sb, lb, sd, ld)?;
        let (t1, lnl1) = eval.opt_slots_branch(
            model,
            NodeSlot::Clv(s0),
            NodeSlot::Clv(s1),
            cur_t,
            blmin,
            blmax,
            1e-3,
            4,
        )?;

        // Optional candidate recording for RELL bootstrap
        if let Some(ref mut list) = cands {
            if list.len() < 256 && lnl1 > cur_lnl - 50.0 {
                let (sl, _) = eval.site_lnl_slots(model, NodeSlot::Clv(s0), NodeSlot::Clv(s1), t1)?;
                let mut t_copy = tree.clone();
                t_copy.apply_nni(u, v, b, c);
                t_copy.set_edge_len(u, v, t1);
                list.push(CandidateTree {
                    tree: t_copy,
                    lnl: lnl1,
                    site_lnl: sl,
                });
            }
        }

        // NNI-2: swap b <-> d  => (a, d) | (b, c)
        eval.prune_into(model, s0, sa, la, sd, ld)?;
        eval.prune_into(model, s1, sb, lb, sc, lc)?;
        let (t2, lnl2) = eval.opt_slots_branch(
            model,
            NodeSlot::Clv(s0),
            NodeSlot::Clv(s1),
            cur_t,
            blmin,
            blmax,
            1e-3,
            4,
        )?;

        if let Some(ref mut list) = cands {
            if list.len() < 256 && lnl2 > cur_lnl - 50.0 {
                let (sl, _) = eval.site_lnl_slots(model, NodeSlot::Clv(s0), NodeSlot::Clv(s1), t2)?;
                let mut t_copy = tree.clone();
                t_copy.apply_nni(u, v, b, d);
                t_copy.set_edge_len(u, v, t2);
                list.push(CandidateTree {
                    tree: t_copy,
                    lnl: lnl2,
                    site_lnl: sl,
                });
            }
        }

        if lnl1 > cur_lnl + 1e-5 && lnl1 >= lnl2 {
            // Recompute NNI-1 into slot(u) and slot(v)
            let slot_u = tree.internal_slot(u);
            let slot_v = tree.internal_slot(v);
            tree.apply_nni(u, v, b, c);
            tree.set_edge_len(u, v, t1);
            eval.prune_into(model, slot_u, sa, la, sc, lc)?;
            eval.prune_into(model, slot_v, sb, lb, sd, ld)?;
            eval.set_oriented(u, v);
            eval.set_oriented(v, u);
            swaps += 1;
            best_tree_lnl = lnl1;
        } else if lnl2 > cur_lnl + 1e-5 {
            // Scratch0/Scratch1 already hold NNI-2!
            let slot_u = tree.internal_slot(u);
            let slot_v = tree.internal_slot(v);
            tree.apply_nni(u, v, b, d);
            tree.set_edge_len(u, v, t2);
            eval.copy_clv_slot(slot_u, s0)?;
            eval.copy_clv_slot(slot_v, s1)?;
            eval.set_oriented(u, v);
            eval.set_oriented(v, u);
            swaps += 1;
            best_tree_lnl = lnl2;
        }
    }

    Ok((swaps, best_tree_lnl))
}

fn perturb_tree(tree: &mut UnrootedTree, rng: &mut Rng64, n_moves: usize) {
    let edges = tree.internal_edges();
    if edges.is_empty() {
        return;
    }
    for _ in 0..n_moves {
        let (u, v) = edges[rng.next_usize(edges.len())];
        if !tree.adj[u].iter().any(|e| e.to == v) {
            continue;
        }
        let [(_, _), (b, _)] = tree.other_two(u, v);
        let [(c, _), (d, _)] = tree.other_two(v, u);
        let w = if rng.next_u64() & 1 == 0 { c } else { d };
        tree.apply_nni(u, v, b, w);
    }
}

/// Full ML tree topology search with NNI hill-climbing + stochastic NNI perturbations.
#[allow(clippy::too_many_arguments)]
pub fn search_ml_tree(
    start_tree: UnrootedTree,
    model: &mut SubstModel,
    eval: &mut TreeEvaluator,
    blmin: f64,
    blmax: f64,
    eps: f64,
    seed: u64,
    fast_mode: bool,
    collect_rell: bool,
) -> Result<(UnrootedTree, f64, Vec<CandidateTree>), String> {
    let mut tree = start_tree;
    let mut rng = Rng64::new(seed);
    let mut candidates: Vec<CandidateTree> = Vec::new();

    // 1. Initial branch & model optimization on starting tree
    let _ = optimize_tree_and_model(
        &mut tree,
        model,
        eval,
        false,
        blmin,
        blmax,
        eps.max(1e-3),
        3,
    )?;

    // 2. Greedy NNI hill-climbing until local optimum
    let max_nni_rounds = if fast_mode { 10 } else { 25 };
    for round in 0..max_nni_rounds {
        let (swaps, _) = nni_sweep(&mut tree, model, eval, blmin, blmax, None)?;
        if swaps == 0 {
            break;
        }
        let _ = optimize_branches_pass(&mut tree, model, eval, blmin, blmax, 1e-4, 5)?;
        if round % 3 == 2 {
            let _ = optimize_tree_and_model(
                &mut tree,
                model,
                eval,
                false,
                blmin,
                blmax,
                eps.max(1e-3),
                2,
            )?;
        }
    }

    let mut best_tree = tree.clone();
    let mut best_lnl =
        optimize_tree_and_model(&mut best_tree, model, eval, false, blmin, blmax, eps, 3)?;

    // 3. Stochastic NNI perturbations to escape local optima (unless fast_mode or tiny tree)
    let n_int_edges = best_tree.internal_edges().len();
    let n_perturb_rounds = if fast_mode || n_int_edges < 2 {
        0
    } else if best_tree.n_tips <= 30 {
        6
    } else {
        4
    };

    for _pr in 0..n_perturb_rounds {
        let mut cand = best_tree.clone();
        let moves = ((n_int_edges / 3).max(1)).min(6);
        perturb_tree(&mut cand, &mut rng, moves);
        eval.invalidate_all();
        let _ = optimize_branches_pass(&mut cand, model, eval, blmin, blmax, 1e-3, 4)?;
        for _ in 0..12 {
            let (swaps, _) = nni_sweep(&mut cand, model, eval, blmin, blmax, None)?;
            if swaps == 0 {
                break;
            }
            let _ = optimize_branches_pass(&mut cand, model, eval, blmin, blmax, 1e-4, 4)?;
        }
        let cand_lnl = optimize_all_branches(&mut cand, model, eval, blmin, blmax, eps, 3)?;
        if cand_lnl > best_lnl + 1e-4 {
            best_lnl = cand_lnl;
            best_tree = cand;
        }
    }

    // 4. Final polish of model + branch lengths on best tree
    eval.invalidate_all();
    best_lnl = optimize_tree_and_model(&mut best_tree, model, eval, false, blmin, blmax, eps, 4)?;

    // 5. If RELL bootstrap requested, collect ML tree + its 1-NNI neighbor site log-likelihoods
    if collect_rell {
        let root_tip = 0usize;
        let root_int = best_tree.adj[0][0].to;
        eval.ensure_edge(&best_tree, model, root_tip, root_int)?;
        let (sl, tot) = eval.site_lnl_slots(
            model,
            eval.node_to_slot(root_tip),
            eval.node_to_slot(root_int),
            best_tree.adj[0][0].length,
        )?;
        candidates.push(CandidateTree {
            tree: best_tree.clone(),
            lnl: tot,
            site_lnl: sl,
        });
        let mut probe = best_tree.clone();
        let _ = nni_sweep(
            &mut probe,
            model,
            eval,
            blmin,
            blmax,
            Some(&mut candidates),
        )?;
        eval.invalidate_all();
    }

    Ok((best_tree, best_lnl, candidates))
}

#[derive(Debug, Clone)]
pub struct ModelFinderEntry {
    pub spec: ModelSpec,
    pub lnl: f64,
    pub k_params: usize,
    pub aic: f64,
    pub bic: f64,
}

/// Core ModelFinder (`MFP` / `MF` / `TEST` / `TESTONLY`): ranks core models by BIC on a BioNJ tree.
pub fn run_model_finder(
    aln: &Alignment,
    base_tree: &UnrootedTree,
    device: DeviceArg,
    gpu_index: Option<i32>,
    threads: usize,
    blmin: f64,
    blmax: f64,
) -> Result<(ModelSpec, Vec<ModelFinderEntry>), String> {
    let mut specs: Vec<ModelSpec> = Vec::new();
    match aln.seq_type {
        SeqType::Dna => {
            let bases = [
                (BaseModel::Jc, FreqMode::Equal),
                (BaseModel::K2p, FreqMode::Equal),
                (BaseModel::F81, FreqMode::Empirical),
                (BaseModel::Hky, FreqMode::Empirical),
                (BaseModel::Tn, FreqMode::Empirical),
                (BaseModel::Gtr, FreqMode::Empirical),
            ];
            for (b, fm) in bases {
                for &(has_i, g_k) in &[(false, 1), (true, 1), (false, 4), (true, 4)] {
                    specs.push(ModelSpec {
                        base: b,
                        freq_mode: fm,
                        has_invar: has_i,
                        gamma_cats: g_k,
                    });
                }
            }
        }
        SeqType::Aa => {
            let bases = [
                BaseModel::Lg,
                BaseModel::Wag,
                BaseModel::Jtt,
                BaseModel::Dayhoff,
                BaseModel::Blosum62,
                BaseModel::Poisson,
            ];
            for b in bases {
                let fm = b.default_freq_mode();
                for &(has_i, g_k) in &[(false, 1), (false, 4), (true, 4)] {
                    specs.push(ModelSpec {
                        base: b,
                        freq_mode: fm,
                        has_invar: has_i,
                        gamma_cats: g_k,
                    });
                }
            }
        }
    }

    let n_branches = 2 * aln.n_taxa - 3;
    let ln_n = (aln.n_sites.max(1) as f64).ln();
    let mut results = Vec::with_capacity(specs.len());

    for spec in specs {
        let mut model = SubstModel::new(spec.clone(), aln);
        let mut tree = base_tree.clone();
        let mut eval = TreeEvaluator::new(aln, &model, device, gpu_index, threads)?;
        let lnl = optimize_tree_and_model(&mut tree, &mut model, &mut eval, false, blmin, blmax, 1e-2, 2)?;
        let k_params = n_branches + spec.num_free_params();
        let aic = -2.0 * lnl + 2.0 * (k_params as f64);
        let bic = -2.0 * lnl + (k_params as f64) * ln_n;
        results.push(ModelFinderEntry {
            spec,
            lnl,
            k_params,
            aic,
            bic,
        });
    }

    results.sort_by(|a, b| a.bic.total_cmp(&b.bic));
    let best = results[0].spec.clone();
    Ok((best, results))
}
