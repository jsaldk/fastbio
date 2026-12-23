use crate::likelihood::TreeEvaluator;
use crate::model::{BaseModel, FreqMode, SubstModel};
use crate::tree::UnrootedTree;

/// Optimize all branch lengths of `tree` via Euler-tour DFS (O(N) CLV updates per sweep!).
pub fn optimize_branches_pass(
    tree: &mut UnrootedTree,
    model: &SubstModel,
    eval: &mut TreeEvaluator,
    blmin: f64,
    blmax: f64,
    tol: f64,
    max_nr_iter: usize,
) -> Result<f64, String> {
    let root_tip = 0usize;
    let root_int = tree.adj[root_tip][0].to;
    // Initialize all CLVs pointing toward root_tip's incident edge
    eval.ensure_edge(tree, model, root_tip, root_int)?;

    let mut cur_lnl = f64::NEG_INFINITY;

    fn dfs_opt(
        u: usize,
        parent: usize,
        tree: &mut UnrootedTree,
        model: &SubstModel,
        eval: &mut TreeEvaluator,
        blmin: f64,
        blmax: f64,
        tol: f64,
        max_nr_iter: usize,
        last_lnl: &mut f64,
    ) -> Result<(), String> {
        // Optimize edge (parent, u)
        eval.ensure_edge(tree, model, parent, u)?;
        let old_len = tree.get_edge_len(parent, u);
        let sl = eval.node_to_slot(parent);
        let sr = eval.node_to_slot(u);
        let (new_len, lnl) =
            eval.opt_slots_branch(model, sl, sr, old_len, blmin, blmax, tol, max_nr_iter)?;
        tree.set_edge_len(parent, u, new_len);
        *last_lnl = lnl;

        if tree.is_tip(u) {
            return Ok(());
        }

        // Visit the two children of u: moving root to (u, child) updates ONLY u's CLV!
        let [(c1, _), (c2, _)] = tree.other_two(u, parent);
        dfs_opt(c1, u, tree, model, eval, blmin, blmax, tol, max_nr_iter, last_lnl)?;
        dfs_opt(c2, u, tree, model, eval, blmin, blmax, tol, max_nr_iter, last_lnl)?;

        // Recompute u's CLV looking back toward parent before returning up the tree
        eval.invalidate_node(u);
        eval.ensure_subtree(tree, model, u, parent)?;
        Ok(())
    }

    dfs_opt(
        root_int,
        root_tip,
        tree,
        model,
        eval,
        blmin,
        blmax,
        tol,
        max_nr_iter,
        &mut cur_lnl,
    )?;
    Ok(cur_lnl)
}

/// Optimize branch lengths to convergence (`|delta lnL| < eps`).
pub fn optimize_all_branches(
    tree: &mut UnrootedTree,
    model: &SubstModel,
    eval: &mut TreeEvaluator,
    blmin: f64,
    blmax: f64,
    eps: f64,
    max_rounds: usize,
) -> Result<f64, String> {
    let mut prev = eval.tree_lnl(tree, model)?;
    for round in 0..max_rounds {
        let nr_iters = if round == 0 { 8 } else { 6 };
        let tol = if round == 0 { 1e-5 } else { 1e-6 };
        let cur = optimize_branches_pass(tree, model, eval, blmin, blmax, tol, nr_iters)?;
        if (cur - prev).abs() < eps {
            return Ok(cur);
        }
        prev = cur;
    }
    Ok(prev)
}

/// 1D Brent maximization on `[lo, hi]` with initial point `x0` and known value `f0`.
fn brent_1d<F>(mut f: F, lo: f64, hi: f64, x0: f64, f0: f64, tol: f64, max_iter: usize) -> Result<(f64, f64), String>
where
    F: FnMut(f64) -> Result<f64, String>,
{
    const CGOLD: f64 = 0.3819660112501051;
    let mut a = lo;
    let mut b = hi;
    let mut x = x0.clamp(lo, hi);
    let mut w = x;
    let mut v = x;
    let mut fx = f0;
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0f64;
    let mut e = 0.0f64;

    for _ in 0..max_iter {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-10;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= (tol2 - 0.5 * (b - a)) {
            break;
        }
        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u_try = x + d;
                if (u_try - a) < tol2 || (b - u_try) < tol2 {
                    d = if xm - x >= 0.0 { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = (if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        })
        .clamp(lo, hi);
        let fu = f(u)?;
        if fu >= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu >= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu >= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    Ok((x, fx))
}

/// Optimize substitution model parameters (DNA rates, +FO frequencies, Gamma alpha, +I p_inv).
pub fn optimize_model_params(
    tree: &UnrootedTree,
    model: &mut SubstModel,
    eval: &mut TreeEvaluator,
    eps: f64,
    max_cycles: usize,
) -> Result<f64, String> {
    let has_rate_params = model.spec.base.free_rate_params() > 0;
    let has_opt_freq = model.spec.freq_mode == FreqMode::Optimized;
    let has_gamma = model.k > 1;
    let has_invar = model.spec.has_invar;

    let mut cur_lnl = eval.tree_lnl(tree, model)?;
    if !has_rate_params && !has_opt_freq && !has_gamma && !has_invar {
        return Ok(cur_lnl);
    }

    let n_groups = (has_rate_params as usize)
        + (has_opt_freq as usize)
        + ((has_gamma || has_invar) as usize);
    let eff_cycles = if n_groups <= 1 { 1 } else { max_cycles };

    for _cycle in 0..eff_cycles {
        let start_lnl = cur_lnl;

        // 1. Optimize rate matrix parameters in log-space
        match model.spec.base {
            BaseModel::K2p | BaseModel::Hky => {
                let x0 = model.rates[0].ln();
                let (best_x, best_f) = brent_1d(
                    |lx| {
                        model.rates[0] = lx.exp();
                        model.rebuild_q_and_eigen();
                        eval.update_model(model)?;
                        eval.tree_lnl(tree, model)
                    },
                    (1e-3_f64).ln(),
                    (200.0_f64).ln(),
                    x0,
                    cur_lnl,
                    1e-4,
                    24,
                )?;
                model.rates[0] = best_x.exp();
                model.rebuild_q_and_eigen();
                eval.update_model(model)?;
                cur_lnl = best_f;
            }
            BaseModel::Tn => {
                for p in 0..2 {
                    let x0 = model.rates[p].ln();
                    let (best_x, best_f) = brent_1d(
                        |lx| {
                            model.rates[p] = lx.exp();
                            model.rebuild_q_and_eigen();
                            eval.update_model(model)?;
                            eval.tree_lnl(tree, model)
                        },
                        (1e-3_f64).ln(),
                        (200.0_f64).ln(),
                        x0,
                        cur_lnl,
                        1e-4,
                        20,
                    )?;
                    model.rates[p] = best_x.exp();
                    model.rebuild_q_and_eigen();
                    eval.update_model(model)?;
                    cur_lnl = best_f;
                }
            }
            BaseModel::Gtr => {
                // Optimize all 6 GTR exchangeabilities cyclically (index 5 optimizes rGT by
                // scaling r0..4 inversely, eliminating ridge correlation with fixed rGT=1.0).
                for _sub in 0..3 {
                    let sub_start = cur_lnl;
                    for p in 0..6 {
                        if p < 5 {
                            let x0 = model.rates[p].ln();
                            let (best_x, best_f) = brent_1d(
                                |lx| {
                                    model.rates[p] = lx.exp();
                                    model.rebuild_q_and_eigen();
                                    eval.update_model(model)?;
                                    eval.tree_lnl(tree, model)
                                },
                                (1e-4_f64).ln(),
                                (1000.0_f64).ln(),
                                x0,
                                cur_lnl,
                                1e-4,
                                20,
                            )?;
                            model.rates[p] = best_x.exp();
                            model.rebuild_q_and_eigen();
                            eval.update_model(model)?;
                            cur_lnl = best_f;
                        } else {
                            let base_r = model.rates;
                            let (best_ls, best_f) = brent_1d(
                                |ls| {
                                    let sc = ls.exp();
                                    for k in 0..5 {
                                        model.rates[k] = (base_r[k] * sc).clamp(1e-4, 1000.0);
                                    }
                                    model.rebuild_q_and_eigen();
                                    eval.update_model(model)?;
                                    eval.tree_lnl(tree, model)
                                },
                                -5.0_f64,
                                5.0_f64,
                                0.0,
                                cur_lnl,
                                1e-4,
                                20,
                            )?;
                            let sc = best_ls.exp();
                            for k in 0..5 {
                                model.rates[k] = (base_r[k] * sc).clamp(1e-4, 1000.0);
                            }
                            model.rebuild_q_and_eigen();
                            eval.update_model(model)?;
                            cur_lnl = best_f;
                        }
                    }
                    if (cur_lnl - sub_start).abs() < eps * 0.5 {
                        break;
                    }
                }
            }
            _ => {}
        }

        // 2. Optimize +FO state frequencies (simplex coordinate ascent via log-weights)
        if has_opt_freq {
            let m = model.m;
            for i in 0..m {
                let base_pi = model.pi.clone();
                let x0 = base_pi[i].ln();
                let (best_x, best_f) = brent_1d(
                    |lx| {
                        let w = lx.exp();
                        let mut sum = w;
                        for j in 0..m {
                            if j != i {
                                sum += base_pi[j];
                            }
                        }
                        for j in 0..m {
                            model.pi[j] = if j == i { w / sum } else { base_pi[j] / sum };
                        }
                        model.rebuild_q_and_eigen();
                        eval.update_model(model)?;
                        eval.tree_lnl(tree, model)
                    },
                    (1e-4_f64).ln(),
                    (10.0_f64).ln(),
                    x0,
                    cur_lnl,
                    1e-4,
                    16,
                )?;
                let w = best_x.exp();
                let mut sum = w;
                for j in 0..m {
                    if j != i {
                        sum += base_pi[j];
                    }
                }
                for j in 0..m {
                    model.pi[j] = if j == i { w / sum } else { base_pi[j] / sum };
                }
                model.rebuild_q_and_eigen();
                eval.update_model(model)?;
                cur_lnl = best_f;
            }
        }

        // 3 & 4. Optimize +I proportion and +G alpha jointly (resolves p_inv <-> alpha ridge!)
        let rh_iters = if has_invar && has_gamma { 5 } else { 1 };
        for _rh in 0..rh_iters {
            let rh_start = cur_lnl;
            if has_invar {
                let f_invar = (eval.aln.n_invar_sites as f64) / (eval.aln.n_sites.max(1) as f64);
                let p_hi = (f_invar * 0.999).clamp(1e-4, 0.99);
                let p0 = model.p_inv.clamp(1e-5, p_hi);
                let (best_p, best_f) = brent_1d(
                    |p| {
                        model.p_inv = p;
                        model.rebuild_rates();
                        eval.update_model(model)?;
                        eval.tree_lnl(tree, model)
                    },
                    1e-5,
                    p_hi,
                    p0,
                    cur_lnl,
                    1e-4,
                    20,
                )?;
                model.p_inv = best_p;
                model.rebuild_rates();
                eval.update_model(model)?;
                cur_lnl = best_f;
            }

            if has_gamma {
                let x0 = model.alpha.clamp(0.02, 1000.0).ln();
                let lo = (0.02_f64).ln();
                let hi = (1000.0_f64).ln();
                let (blo, bhi, tol_a, max_it) = if max_cycles <= 1 && !has_invar {
                    ((x0 - 1.0).max(lo), (x0 + 1.0).min(hi), 5e-4, 10)
                } else if has_invar {
                    (lo, hi, 2e-4, 20)
                } else {
                    (lo, hi, 5e-4, 14)
                };
                let (best_x, best_f) = brent_1d(
                    |la| {
                        model.alpha = la.exp();
                        model.rebuild_rates();
                        eval.update_model(model)?;
                        eval.tree_lnl(tree, model)
                    },
                    blo,
                    bhi,
                    x0,
                    cur_lnl,
                    tol_a,
                    max_it,
                )?;
                model.alpha = best_x.exp();
                model.rebuild_rates();
                eval.update_model(model)?;
                cur_lnl = best_f;
            }
            if (cur_lnl - rh_start).abs() < eps * 0.5 {
                break;
            }
        }

        if (cur_lnl - start_lnl).abs() < eps {
            break;
        }
    }

    Ok(cur_lnl)
}

/// Jointly optimize branch lengths and model parameters to convergence.
pub fn optimize_tree_and_model(
    tree: &mut UnrootedTree,
    model: &mut SubstModel,
    eval: &mut TreeEvaluator,
    blfix: bool,
    blmin: f64,
    blmax: f64,
    eps: f64,
    max_outer: usize,
) -> Result<f64, String> {
    if blfix {
        return optimize_model_params(tree, model, eval, eps, 4);
    }
    let mut cur_lnl = optimize_all_branches(tree, model, eval, blmin, blmax, eps.max(1e-3), 2)?;
    let has_model_params = model.spec.base.free_rate_params() > 0
        || model.spec.freq_mode == FreqMode::Optimized
        || model.k > 1
        || model.spec.has_invar;
    if !has_model_params {
        cur_lnl = optimize_all_branches(tree, model, eval, blmin, blmax, eps, 4)?;
        return Ok(cur_lnl);
    }

    let eff_outer = max_outer.min(4);
    for outer in 0..eff_outer {
        let prev = cur_lnl;
        let _ = optimize_model_params(tree, model, eval, eps, if outer == 0 { 2 } else { 1 })?;
        cur_lnl = optimize_all_branches(
            tree,
            model,
            eval,
            blmin,
            blmax,
            if outer == 0 { eps.max(1e-3) } else { eps },
            if outer == 0 { 2 } else { 2 },
        )?;
        if (cur_lnl - prev).abs() < eps {
            break;
        }
    }
    Ok(cur_lnl)
}
