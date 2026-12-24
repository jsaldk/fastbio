//! Model parameter and full-tree branch-length optimization:
//! - Euler-tour branch-length passes (O(N) CLV updates per full sweep)
//! - Brent 1D optimization for alpha & pinv
//! - BFGS (and --no-bfgs coordinate Brent) for DNA GTR rates (and AA GTR)

use crate::alignment::DataType;
use crate::likelihood::LikelihoodEngine;
use crate::model::{AaMatrix, SubstModel};
use crate::pool::ThreadPool;
use crate::tree::{Tree, MAX_BL, MIN_BL};

/// Perform `n_sweeps` full-tree branch-length optimization passes using Euler tour order.
/// Stops early if total lnL improvement in a sweep is `< tol`.
pub fn optimize_branches(
    tree: &mut Tree,
    model: &SubstModel,
    eng: &mut LikelihoodEngine<'_>,
    pool: &ThreadPool,
    n_sweeps: usize,
    nr_iters: usize,
    tol: f64,
) -> Result<f64, String> {
    let mut cur_lnl = eng.tree_lnl(tree, model, pool, 0)?;
    // Build a deterministic Euler-tour edge visiting order so consecutive edges share a node
    // -> each step only needs at most 1 CLV update!
    let edge_order = euler_edge_order(tree);

    for _sweep in 0..n_sweeps {
        let start_lnl = cur_lnl;
        for &eid in &edge_order {
            let old_bl = tree.edges[eid].len;
            let (new_bl, new_lnl) = eng.optimize_edge(tree, model, pool, eid, nr_iters)?;
            if new_lnl > cur_lnl && (new_bl - old_bl).abs() > 1e-10 {
                tree.edges[eid].len = new_bl.clamp(MIN_BL, MAX_BL);
                eng.invalidate_across_edge(tree, eid);
                cur_lnl = new_lnl;
            }
        }
        if cur_lnl - start_lnl < tol {
            break;
        }
    }
    Ok(cur_lnl)
}

fn euler_edge_order(tree: &Tree) -> Vec<usize> {
    let mut order = Vec::with_capacity(tree.edges.len());
    let mut visited = vec![false; tree.edges.len()];
    fn dfs(tree: &Tree, u: usize, visited: &mut [bool], out: &mut Vec<usize>) {
        for &(v, eid) in &tree.adj[u] {
            if !visited[eid] {
                visited[eid] = true;
                out.push(eid);
                if !tree.is_tip(v) {
                    dfs(tree, v, visited, out);
                }
            }
        }
    }
    dfs(tree, tree.n_taxa, &mut visited, &mut order);
    for eid in 0..tree.edges.len() {
        if !visited[eid] {
            order.push(eid);
        }
    }
    order
}

/// 1D Brent maximization of `f(x)` on `[ax, cx]` with initial interior point `bx`.
pub fn brent_maximize<F>(
    mut a: f64,
    mut b: f64,
    x_init: f64,
    tol: f64,
    max_iter: usize,
    mut f: F,
) -> Result<(f64, f64), String>
where
    F: FnMut(f64) -> Result<f64, String>,
{
    const CGOLD: f64 = 0.3819660112501051;
    let mut x = x_init.clamp(a + 1e-9 * (b - a), b - 1e-9 * (b - a));
    let mut w = x;
    let mut v = x;
    let mut fx = f(x)?;
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0f64;
    let mut e = 0.0f64;

    for _ in 0..max_iter {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-10;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            break;
        }
        let mut use_golden = true;
        if e.abs() > tol1 {
            // Parabolic interpolation (for maximization, negate signs)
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
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if xm >= x { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };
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
            if fu >= fw || (w - x).abs() < 1e-15 {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu >= fv || (v - x).abs() < 1e-15 || (v - w).abs() < 1e-15 {
                v = u;
                fv = fu;
            }
        }
    }
    Ok((x, fx))
}

/// Optimize Gamma shape parameter `alpha` via Brent on `ln(alpha)`.
pub fn optimize_alpha(
    tree: &Tree,
    model: &mut SubstModel,
    eng: &mut LikelihoodEngine<'_>,
    pool: &ThreadPool,
    tol: f64,
) -> Result<f64, String> {
    if model.n_rates <= 1 {
        return eng.tree_lnl(tree, model, pool, 0);
    }
    let init_log = model.alpha.clamp(0.02, 500.0).ln();
    let lo = 0.02f64.ln();
    let hi = 500.0f64.ln();
    let (best_log, best_lnl) = brent_maximize(lo, hi, init_log, tol, 30, |la| {
        model.alpha = la.exp();
        model.update_rates();
        eng.sync_model(model)?;
        eng.tree_lnl(tree, model, pool, 0)
    })?;
    model.alpha = best_log.exp();
    model.update_rates();
    eng.sync_model(model)?;
    Ok(best_lnl)
}

/// Optimize proportion of invariant sites `pinv` via Brent on `[1e-5, max_pinv]`.
pub fn optimize_pinv(
    tree: &Tree,
    model: &mut SubstModel,
    eng: &mut LikelihoodEngine<'_>,
    pool: &ThreadPool,
    tol: f64,
) -> Result<f64, String> {
    if !model.spec.invar {
        return eng.tree_lnl(tree, model, pool, 0);
    }
    let obs_invar = (eng.aln.n_invar_cols as f64) / (eng.aln.n_sites as f64);
    let max_pinv = (obs_invar - 1e-4).clamp(1e-4, 0.99);
    let init_p = model.pinv.clamp(1e-4, max_pinv * 0.9);
    let (best_p, best_lnl) = brent_maximize(1e-5, max_pinv, init_p, tol, 25, |pv| {
        model.pinv = pv;
        model.update_rates();
        eng.sync_model(model)?;
        eng.tree_lnl(tree, model, pool, 0)
    })?;
    model.pinv = best_p;
    model.update_rates();
    eng.sync_model(model)?;
    Ok(best_lnl)
}

/// Optimize DNA GTR rates `[r_AC, r_AG, r_AT, r_CG, r_CT]` (with `r_GT = 1.0`)
/// using BFGS on log-rates (or coordinate Brent when `no_bfgs == true`).
pub fn optimize_dna_rates(
    tree: &Tree,
    model: &mut SubstModel,
    eng: &mut LikelihoodEngine<'_>,
    pool: &ThreadPool,
    no_bfgs: bool,
    tol: f64,
) -> Result<f64, String> {
    if model.spec.data_type != DataType::Dna {
        return eng.tree_lnl(tree, model, pool, 0);
    }
    match model.spec.dna_constraint.as_deref() {
        Some("JC69") => {
            model.gtr_rates = [1.0; 6];
            model.update_eigen();
            eng.sync_model(model)?;
            return eng.tree_lnl(tree, model, pool, 0);
        }
        Some("K80") | Some("HKY85") => {
            // Single transition/transversion ratio kappa: AG = CT = kappa, others = 1.0
            let init_k = model.gtr_rates[1].clamp(0.05, 50.0).ln();
            let (bk, best_lnl) =
                brent_maximize(0.05f64.ln(), 50.0f64.ln(), init_k, tol, 25, |lk| {
                    let k = lk.exp();
                    model.gtr_rates = [1.0, k, 1.0, 1.0, k, 1.0];
                    model.update_eigen();
                    eng.sync_model(model)?;
                    eng.tree_lnl(tree, model, pool, 0)
                })?;
            let k = bk.exp();
            model.gtr_rates = [1.0, k, 1.0, 1.0, k, 1.0];
            model.update_eigen();
            eng.sync_model(model)?;
            return Ok(best_lnl);
        }
        _ => {}
    }

    if no_bfgs {
        let mut best_lnl = eng.tree_lnl(tree, model, pool, 0)?;
        for idx in 0..5 {
            let init_lr = model.gtr_rates[idx].clamp(1e-3, 100.0).ln();
            let (blr, lnl) =
                brent_maximize(1e-3f64.ln(), 100.0f64.ln(), init_lr, tol, 20, |lr| {
                    model.gtr_rates[idx] = lr.exp();
                    model.update_eigen();
                    eng.sync_model(model)?;
                    eng.tree_lnl(tree, model, pool, 0)
                })?;
            model.gtr_rates[idx] = blr.exp();
            model.update_eigen();
            eng.sync_model(model)?;
            best_lnl = lnl;
        }
        return Ok(best_lnl);
    }

    // BFGS on x = [ln(r_AC), ln(r_AG), ln(r_AT), ln(r_CG), ln(r_CT)] maximizing lnL
    const D: usize = 5;
    let lo = 1e-3f64.ln();
    let hi = 100.0f64.ln();
    let mut x = [0.0f64; D];
    for i in 0..D {
        x[i] = model.gtr_rates[i].clamp(1e-3, 100.0).ln();
    }

    let eval_x = |xv: &[f64; D],
                  model: &mut SubstModel,
                  eng: &mut LikelihoodEngine<'_>|
     -> Result<f64, String> {
        for i in 0..D {
            model.gtr_rates[i] = xv[i].clamp(lo, hi).exp();
        }
        model.gtr_rates[5] = 1.0;
        model.update_eigen();
        eng.sync_model(model)?;
        eng.tree_lnl(tree, model, pool, 0)
    };

    let grad_x = |xv: &[f64; D],
                  fx_base: f64,
                  model: &mut SubstModel,
                  eng: &mut LikelihoodEngine<'_>|
     -> Result<[f64; D], String> {
        let h = 1e-4;
        let mut g = [0.0f64; D];
        for i in 0..D {
            let mut xp = *xv;
            if xv[i] + h <= hi {
                xp[i] = xv[i] + h;
                let fp = eval_x(&xp, model, eng)?;
                g[i] = (fp - fx_base) / h;
            } else {
                xp[i] = (xv[i] - h).max(lo);
                let fm = eval_x(&xp, model, eng)?;
                let denom = xv[i] - xp[i];
                g[i] = if denom > 0.0 { (fx_base - fm) / denom } else { 0.0 };
            }
        }
        Ok(g)
    };

    let mut fx = eval_x(&x, model, eng)?;
    let mut g = grad_x(&x, fx, model, eng)?;
    // Inverse Hessian approximation H (for minimizing -lnL, initialized to I)
    let mut h_inv = [[0.0f64; D]; D];
    for i in 0..D {
        h_inv[i][i] = 1.0;
    }

    for _iter in 0..8 {
        let gnorm: f64 = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        if gnorm < 1e-4 {
            break;
        }
        // Ascent direction p = H * g
        let mut p = [0.0f64; D];
        let mut pg = 0.0;
        for i in 0..D {
            let mut s = 0.0;
            for j in 0..D {
                s += h_inv[i][j] * g[j];
            }
            p[i] = s;
            pg += s * g[i];
        }
        if pg <= 0.0 {
            // Reset H to identity
            h_inv = [[0.0; D]; D];
            for i in 0..D {
                h_inv[i][i] = 1.0;
                p[i] = g[i];
            }
            pg = gnorm * gnorm;
        }
        // Clamp step norm
        let pnorm: f64 = p.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut alpha = if pnorm > 1.5 { 1.5 / pnorm } else { 1.0 };

        let mut x_new = x;
        let mut fx_new = fx;
        let mut improved = false;
        for _ls in 0..10 {
            let mut cand = x;
            for i in 0..D {
                cand[i] = (x[i] + alpha * p[i]).clamp(lo, hi);
            }
            let fc = eval_x(&cand, model, eng)?;
            if fc > fx + 1e-4 * alpha * pg.max(0.0) || fc > fx + 1e-9 {
                x_new = cand;
                fx_new = fc;
                improved = true;
                break;
            }
            alpha *= 0.4;
        }
        if !improved {
            break;
        }
        let g_new = grad_x(&x_new, fx_new, model, eng)?;
        let mut s_vec = [0.0f64; D];
        let mut y_vec = [0.0f64; D]; // gradient of -lnL = -(g_new - g) = g - g_new
        let mut sy = 0.0;
        for i in 0..D {
            s_vec[i] = x_new[i] - x[i];
            y_vec[i] = g[i] - g_new[i];
            sy += s_vec[i] * y_vec[i];
        }
        let df = fx_new - fx;
        x = x_new;
        fx = fx_new;
        g = g_new;
        if df < tol * 0.1 {
            break;
        }
        if sy > 1e-12 {
            let rho = 1.0 / sy;
            let mut hy = [0.0f64; D];
            let mut yhy = 0.0;
            for i in 0..D {
                for j in 0..D {
                    hy[i] += h_inv[i][j] * y_vec[j];
                }
                yhy += y_vec[i] * hy[i];
            }
            let coeff = (1.0 + rho * yhy) * rho;
            for i in 0..D {
                for j in 0..D {
                    h_inv[i][j] += coeff * s_vec[i] * s_vec[j]
                        - rho * (s_vec[i] * hy[j] + hy[i] * s_vec[j]);
                }
            }
        }
    }

    let final_lnl = eval_x(&x, model, eng)?;
    Ok(final_lnl)
}

/// Optimize AA GTR (190 rates) with bounded coordinate steps if PROTGAMMAGTR is requested.
fn optimize_aa_gtr_rates(
    tree: &Tree,
    model: &mut SubstModel,
    eng: &mut LikelihoodEngine<'_>,
    pool: &ThreadPool,
) -> Result<f64, String> {
    let mut cur_lnl = eng.tree_lnl(tree, model, pool, 0)?;
    // Coordinate ascent on the top-20 most impactful exchangeabilities or cyclic sweeps
    for idx in 0..model.aa_exchange.len() {
        let orig = model.aa_exchange[idx];
        let mut best_v = orig;
        for &mult in &[0.5, 2.0] {
            let cand = (orig * mult).clamp(1e-3, 100.0);
            model.aa_exchange[idx] = cand;
            model.update_eigen();
            eng.sync_model(model)?;
            let lnl = eng.tree_lnl(tree, model, pool, 0)?;
            if lnl > cur_lnl + 1e-5 {
                cur_lnl = lnl;
                best_v = cand;
            }
        }
        model.aa_exchange[idx] = best_v;
    }
    model.update_eigen();
    eng.sync_model(model)?;
    Ok(cur_lnl)
}

/// Joint 2D Nelder-Mead optimization of `(ln(alpha), pinv)` when both `+G` and `+I` are active,
/// avoiding slow coordinate zig-zagging along the steep `(alpha, pinv)` correlation ridge.
pub fn optimize_alpha_pinv_joint(
    tree: &Tree,
    model: &mut SubstModel,
    eng: &mut LikelihoodEngine<'_>,
    pool: &ThreadPool,
) -> Result<f64, String> {
    let obs_invar = (eng.aln.n_invar_cols as f64) / (eng.aln.n_sites as f64);
    let max_pinv = (obs_invar - 1e-4).clamp(1e-4, 0.99);
    let lo_a = 0.02f64.ln();
    let hi_a = 500.0f64.ln();
    let lo_p = 1e-5;
    let hi_p = max_pinv;

    // Transform pinv in (lo_p, hi_p) via unconstrained z = ln((p - lo) / (hi - p))
    let p_to_z = |p: f64| -> f64 {
        let u = ((p - lo_p) / (hi_p - lo_p)).clamp(1e-6, 1.0 - 1e-6);
        (u / (1.0 - u)).ln()
    };
    let z_to_p = |z: f64| -> f64 {
        let s = 1.0 / (1.0 + (-z.clamp(-20.0, 20.0)).exp());
        (lo_p + s * (hi_p - lo_p)).clamp(lo_p, hi_p)
    };

    let eval = |la: f64, zp: f64, model: &mut SubstModel, eng: &mut LikelihoodEngine<'_>| -> Result<f64, String> {
        model.alpha = la.clamp(lo_a, hi_a).exp();
        model.pinv = z_to_p(zp);
        model.update_rates();
        eng.sync_model(model)?;
        eng.tree_lnl(tree, model, pool, 0)
    };

    let x0 = [model.alpha.clamp(0.02, 500.0).ln(), p_to_z(model.pinv.clamp(lo_p, hi_p))];
    let mut simplex = [
        x0,
        [(x0[0] + 0.35).clamp(lo_a, hi_a), x0[1]],
        [x0[0], (x0[1] + 0.5).clamp(-10.0, 10.0)],
    ];
    let mut vals = [0.0f64; 3];
    for i in 0..3 {
        vals[i] = eval(simplex[i][0], simplex[i][1], model, eng)?;
    }

    // Standard Nelder-Mead maximization (up to 60 steps)
    for _ in 0..60 {
        // Sort descending: 0 = best, 1 = mid, 2 = worst
        let mut ord = [0usize, 1, 2];
        ord.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
        simplex = [simplex[ord[0]], simplex[ord[1]], simplex[ord[2]]];
        vals = [vals[ord[0]], vals[ord[1]], vals[ord[2]]];

        if (vals[0] - vals[2]).abs() < 1e-6
            && (simplex[0][0] - simplex[2][0]).abs() < 1e-4
            && (simplex[0][1] - simplex[2][1]).abs() < 1e-4
        {
            break;
        }

        let c = [
            0.5 * (simplex[0][0] + simplex[1][0]),
            0.5 * (simplex[0][1] + simplex[1][1]),
        ];
        // Reflection
        let xr = [
            (c[0] + (c[0] - simplex[2][0])).clamp(lo_a, hi_a),
            (c[1] + (c[1] - simplex[2][1])).clamp(-14.0, 14.0),
        ];
        let fr = eval(xr[0], xr[1], model, eng)?;
        if fr > vals[0] {
            // Expansion
            let xe = [
                (c[0] + 2.0 * (xr[0] - c[0])).clamp(lo_a, hi_a),
                (c[1] + 2.0 * (xr[1] - c[1])).clamp(-14.0, 14.0),
            ];
            let fe = eval(xe[0], xe[1], model, eng)?;
            if fe > fr {
                simplex[2] = xe;
                vals[2] = fe;
            } else {
                simplex[2] = xr;
                vals[2] = fr;
            }
        } else if fr > vals[1] {
            simplex[2] = xr;
            vals[2] = fr;
        } else {
            // Contraction
            let xc = if fr > vals[2] {
                [
                    (c[0] + 0.5 * (xr[0] - c[0])).clamp(lo_a, hi_a),
                    (c[1] + 0.5 * (xr[1] - c[1])).clamp(-14.0, 14.0),
                ]
            } else {
                [
                    (c[0] + 0.5 * (simplex[2][0] - c[0])).clamp(lo_a, hi_a),
                    (c[1] + 0.5 * (simplex[2][1] - c[1])).clamp(-14.0, 14.0),
                ]
            };
            let fc = eval(xc[0], xc[1], model, eng)?;
            if fc > vals[2].max(fr) {
                simplex[2] = xc;
                vals[2] = fc;
            } else {
                // Shrink toward best
                for i in 1..3 {
                    simplex[i] = [
                        0.5 * (simplex[0][0] + simplex[i][0]),
                        0.5 * (simplex[0][1] + simplex[i][1]),
                    ];
                    vals[i] = eval(simplex[i][0], simplex[i][1], model, eng)?;
                }
            }
        }
    }

    let best_i = if vals[0] >= vals[1] && vals[0] >= vals[2] {
        0
    } else if vals[1] >= vals[2] {
        1
    } else {
        2
    };
    let final_lnl = eval(simplex[best_i][0], simplex[best_i][1], model, eng)?;
    Ok(final_lnl)
}

/// Full alternating optimization of branch lengths + substitution model parameters (`Q`, `alpha`, `pinv`)
/// on a fixed tree topology until convergence within `eps` log-likelihood units.
pub fn optimize_model_and_branches(
    tree: &mut Tree,
    model: &mut SubstModel,
    eng: &mut LikelihoodEngine<'_>,
    pool: &ThreadPool,
    no_bfgs: bool,
    eps: f64,
    max_rounds: usize,
) -> Result<f64, String> {
    let mut lnl = optimize_branches(tree, model, eng, pool, 2, 5, (eps * 5.0).max(0.05))?;
    for round in 0..max_rounds {
        let prev = lnl;
        let m_tol = if round == 0 {
            1e-2
        } else if round == 1 {
            2e-3
        } else {
            5e-4
        };
        if model.spec.data_type == DataType::Dna {
            let _ = optimize_dna_rates(tree, model, eng, pool, no_bfgs, m_tol)?;
        } else if model.spec.aa_matrix == Some(AaMatrix::Gtr) && round < 2 {
            let _ = optimize_aa_gtr_rates(tree, model, eng, pool)?;
        }
        if model.spec.invar && model.n_rates > 1 {
            let _ = optimize_alpha_pinv_joint(tree, model, eng, pool)?;
        } else {
            if model.n_rates > 1 {
                let _ = optimize_alpha(tree, model, eng, pool, m_tol)?;
            }
            if model.spec.invar {
                let _ = optimize_pinv(tree, model, eng, pool, m_tol)?;
            }
        }
        lnl = optimize_branches(tree, model, eng, pool, 2, 5, (eps * 0.5).max(1e-4))?;
        if (lnl - prev).abs() < eps && round >= 1 {
            break;
        }
    }
    // Final tight branch-length polish
    lnl = optimize_branches(tree, model, eng, pool, 3, 7, (eps * 0.1).min(1e-4))?;
    Ok(lnl)
}
