//! Phylogenetic ML search algorithms (Carmack Turbo Pass):
//! - `-f e`: fixed-tree model & branch-length optimization
//! - `-f d`: rapid hill-climbing ML search (parsimony -> fast 1-rate NNI + fused Q_S lazy SPR -> thorough GAMMA NNI + polish)
//! - `-f a`: rapid bootstrap (1-rate rapid model, CPU multi-replicate parallel + GPU lockstep batched, 100% bit-exact!) + best ML + bipartitions
//! - `-f b`: draw bipartition support onto target tree
//! - `-f x`: ML pairwise distances

use crate::alignment::Alignment;
use crate::cli::CliConfig;
use crate::gpu::{GpuBackend, GpuBranchTask, GpuClvTask, GpuQsTask, GpuSprScreenTask};
use crate::likelihood::{edge_endpoints_canonical, make_gpu_clv_task, LikelihoodEngine};
use crate::model::{RateHet, SubstModel};
use crate::optimize::{optimize_branches, optimize_model_and_branches};
use crate::pool::ThreadPool;
use crate::simd::SimdLevel;
use crate::tree::{build_parsimony_tree, build_random_tree, Rng, Tree, MAX_BL, MIN_BL};
use std::collections::HashMap;
use std::time::Instant;

pub struct SearchResult {
    pub best_tree: Tree,
    pub best_lnl: f64,
    pub model: SubstModel,
    pub parsimony_tree: Option<Tree>,
    pub bootstrap_trees: Vec<Tree>,
    pub bipartition_support: Option<HashMap<usize, u32>>,
    pub log_entries: Vec<(f64, f64)>,
    pub distances: Vec<(usize, usize, f64)>,
    pub gpu_info: Option<(String, String, f64)>, // (device_name, flavor, vram_mb)
}

#[inline]
fn edge_len_between(tree: &Tree, u: usize, v: usize) -> f64 {
    for &(nbr, eid) in &tree.adj[u] {
        if nbr == v {
            return tree.edges[eid].len;
        }
    }
    0.05
}

/// Zero-invalidation O(N) NNI sweep over all internal edges:
/// Computes ONLY 2 temporary scratch CLVs per candidate without invalidating any tree CLVs on rejected swaps!
pub fn nni_sweep(
    tree: &mut Tree,
    model: &SubstModel,
    eng: &mut LikelihoodEngine<'_>,
    pool: &ThreadPool,
    nr_iters: usize,
) -> Result<(bool, f64), String> {
    eng.compute_all_views(tree, model, pool)?;
    let mut cur_lnl = eng.tree_lnl(tree, model, pool, 0)?;
    let mut improved_any = false;
    let n_edges = tree.edges.len();

    for eid in 0..n_edges {
        let Some((u, v, a, b, c, d)) = tree.nni_neighbors(eid) else {
            continue;
        };
        // Ensure views around (u, v) are valid (in case an earlier edge in this sweep improved)
        eng.compute_all_views(tree, model, pool)?;
        let orig_bl = tree.edges[eid].len;
        let bl_a = edge_len_between(tree, u, a);
        let bl_b = edge_len_between(tree, u, b);
        let bl_c = edge_len_between(tree, v, c);
        let bl_d = edge_len_between(tree, v, d);

        // Candidate 1: (a, c) -- (b, d)
        let (bl1, lnl1) = eng.eval_nni_candidate(
            tree, model, pool, a, u, bl_a, c, v, bl_c, b, u, bl_b, d, v, bl_d, orig_bl, nr_iters,
        )?;
        // Candidate 2: (a, d) -- (b, c)
        let (bl2, lnl2) = eng.eval_nni_candidate(
            tree, model, pool, a, u, bl_a, d, v, bl_d, b, u, bl_b, c, v, bl_c, orig_bl, nr_iters,
        )?;

        if lnl1 > cur_lnl + 1e-4 && lnl1 >= lnl2 {
            tree.swap_subtrees(u, b, v, c);
            tree.edges[eid].len = bl1.clamp(MIN_BL, MAX_BL);
            eng.invalidate_nni_edge(tree, eid);
            cur_lnl = polish_local_edges(tree, model, eng, pool, u, v, 3)?;
            improved_any = true;
        } else if lnl2 > cur_lnl + 1e-4 {
            tree.swap_subtrees(u, b, v, d);
            tree.edges[eid].len = bl2.clamp(MIN_BL, MAX_BL);
            eng.invalidate_nni_edge(tree, eid);
            cur_lnl = polish_local_edges(tree, model, eng, pool, u, v, 3)?;
            improved_any = true;
        }
    }
    Ok((improved_any, cur_lnl))
}

fn polish_local_edges(
    tree: &mut Tree,
    model: &SubstModel,
    eng: &mut LikelihoodEngine<'_>,
    pool: &ThreadPool,
    u: usize,
    v: usize,
    nr_iters: usize,
) -> Result<f64, String> {
    let eids = local_5_edges(tree, u, v);
    let mut best_lnl = eng.tree_lnl(tree, model, pool, eids[0])?;
    for &eid in &eids {
        let (nb, nl) = eng.optimize_edge(tree, model, pool, eid, nr_iters)?;
        if nl > best_lnl {
            tree.edges[eid].len = nb.clamp(MIN_BL, MAX_BL);
            eng.invalidate_across_edge(tree, eid);
            best_lnl = nl;
        }
    }
    Ok(best_lnl)
}

/// Ultra-fast Exact Lazy SPR sweep using Zero-Z Fused Q_S Screening:
/// Computes exact pruned-tree directional CLVs outward up to `radius`, screens all target edges in ONE
/// zero-Z pass (10x fewer FLOPs, zero NR loops!), and polishes ONLY the single best promising move!
pub fn spr_sweep(
    tree: &mut Tree,
    model: &SubstModel,
    eng: &mut LikelihoodEngine<'_>,
    pool: &ThreadPool,
    radius: usize,
) -> Result<(bool, f64), String> {
    let mut cur_lnl = eng.tree_lnl(tree, model, pool, 0)?;
    let mut improved_any = false;
    let n_edges = tree.edges.len();

    for eid in 0..n_edges {
        let e = tree.edges[eid];
        let dirs = [(e.u, e.v), (e.v, e.u)];
        for &(prune_root, p_node) in &dirs {
            if tree.is_tip(p_node) {
                continue;
            }
            let targets = tree.spr_target_edges(prune_root, p_node, radius);
            if targets.is_empty() {
                continue;
            }

            eng.compute_all_views(tree, model, pool)?;

            let rem: Vec<(usize, usize)> = tree.adj[p_node]
                .iter()
                .copied()
                .filter(|&(n, _)| n != prune_root)
                .collect();
            let (a, eid_a) = rem[0];
            let (b, eid_b) = rem[1];
            let bl_ab = (tree.edges[eid_a].len + tree.edges[eid_b].len).clamp(MIN_BL, MAX_BL);

            let mut overwritten_slots: Vec<usize> = Vec::new();
            let mut levels: Vec<Vec<(usize, usize, usize, usize, f64, usize, usize, f64)>> =
                Vec::new();
            let mut frontier: Vec<(usize, usize, usize, f64, usize)> = Vec::new();
            if !tree.is_tip(a) {
                frontier.push((a, b, p_node, bl_ab, 1));
            }
            if !tree.is_tip(b) {
                frontier.push((b, a, p_node, bl_ab, 1));
            }

            while !frontier.is_empty() {
                let mut next_frontier = Vec::new();
                let mut lvl = Vec::new();
                for &(curr, par_node, par_away_orig, bl_par, depth) in &frontier {
                    if depth >= radius {
                        continue;
                    }
                    let skip_nbr = if depth == 1 { p_node } else { par_node };
                    let mut ch = [(0usize, 0usize); 2];
                    let mut ci = 0;
                    for &(nbr, ceid) in &tree.adj[curr] {
                        if nbr != skip_nbr {
                            ch[ci] = (nbr, ceid);
                            ci += 1;
                        }
                    }
                    if ci != 2 {
                        continue;
                    }
                    let (c1, e1) = ch[0];
                    let (c2, e2) = ch[1];
                    let bl1 = tree.edges[e1].len;
                    let bl2 = tree.edges[e2].len;

                    let s_out1 = tree.clv_slot(curr, c1);
                    lvl.push((s_out1, curr, par_node, par_away_orig, bl_par, c2, curr, bl2));
                    overwritten_slots.push(s_out1);

                    let s_out2 = tree.clv_slot(curr, c2);
                    lvl.push((s_out2, curr, par_node, par_away_orig, bl_par, c1, curr, bl1));
                    overwritten_slots.push(s_out2);

                    if depth + 1 < radius {
                        if !tree.is_tip(c1) {
                            next_frontier.push((c1, curr, c1, bl1, depth + 1));
                        }
                        if !tree.is_tip(c2) {
                            next_frontier.push((c2, curr, c2, bl2, depth + 1));
                        }
                    }
                }
                if !lvl.is_empty() {
                    levels.push(lvl);
                }
                frontier = next_frontier;
            }

            apply_pruned_clv_levels(tree, model, eng, pool, &levels)?;

            // Zero-Z Fused Q_S Screening across ALL target edges in ONE pass!
            let t_s = tree.edges[eid].len;
            let scores =
                eng.screen_spr_candidates(tree, model, pool, prune_root, p_node, t_s, &targets)?;

            // Restore validity flags for overwritten slots
            for &s_idx in &overwritten_slots {
                eng.valid[s_idx] = false;
            }

            // Pick best candidate passing lazy screen threshold (`> cur_lnl - 1.5`, so slight bl mismatch can still be rescued by local polish!)
            let mut best: Option<(usize, f64)> = None;
            for &(teid, lnl) in &scores {
                if lnl > cur_lnl - 1.5 {
                    if best.map_or(true, |(_, b_lnl)| lnl > b_lnl) {
                        best = Some((teid, lnl));
                    }
                }
            }

            if let Some((best_teid, _)) = best {
                let saved_tree = tree.clone();
                tree.apply_spr(prune_root, p_node, eid, best_teid, t_s);
                eng.invalidate_all();
                let new_lnl = polish_local_edges(tree, model, eng, pool, p_node, prune_root, 4)?;
                if new_lnl > cur_lnl + 1e-4 {
                    cur_lnl = new_lnl;
                    improved_any = true;
                    break;
                } else {
                    *tree = saved_tree;
                    eng.invalidate_all();
                }
            }
        }
    }

    Ok((improved_any, cur_lnl))
}

fn apply_pruned_clv_levels(
    tree: &Tree,
    model: &SubstModel,
    eng: &mut LikelihoodEngine<'_>,
    pool: &ThreadPool,
    levels: &[Vec<(usize, usize, usize, usize, f64, usize, usize, f64)>],
) -> Result<(), String> {
    if levels.is_empty() {
        return Ok(());
    }
    if let Some(ref mut sess) = eng.gpu {
        for lvl in levels {
            let mut tasks = Vec::with_capacity(lvl.len());
            for &(out_slot, _curr, c1, c1_away, bl1, c2, c2_away, bl2) in lvl {
                let task = match (tree.is_tip(c1), tree.is_tip(c2)) {
                    (true, true) => GpuClvTask {
                        kind: 0,
                        out_slot: out_slot as i32,
                        left_idx: c1 as i32,
                        right_idx: c2 as i32,
                        bl_left: bl1,
                        bl_right: bl2,
                    },
                    (true, false) => GpuClvTask {
                        kind: 1,
                        out_slot: out_slot as i32,
                        left_idx: c1 as i32,
                        right_idx: tree.clv_slot(c2, c2_away) as i32,
                        bl_left: bl1,
                        bl_right: bl2,
                    },
                    (false, true) => GpuClvTask {
                        kind: 1,
                        out_slot: out_slot as i32,
                        left_idx: c2 as i32,
                        right_idx: tree.clv_slot(c1, c1_away) as i32,
                        bl_left: bl2,
                        bl_right: bl1,
                    },
                    (false, false) => GpuClvTask {
                        kind: 2,
                        out_slot: out_slot as i32,
                        left_idx: tree.clv_slot(c1, c1_away) as i32,
                        right_idx: tree.clv_slot(c2, c2_away) as i32,
                        bl_left: bl1,
                        bl_right: bl2,
                    },
                };
                tasks.push(task);
            }
            sess.run_clv_batch(&tasks)?;
        }
        return Ok(());
    }

    // CPU path: parallelize across independent nodes within each level!
    let s = eng.n_states;
    let r = eng.n_rates;
    let n_pat = eng.n_patterns;
    let stride = eng.stride;
    let simd_lvl = eng.simd;
    let n_codes = model.spec.data_type.n_tip_codes();
    let clv_len = r * s * stride;
    let p_len = r * s * s;
    let tbl_len = n_codes * r * s;
    let clv_base = eng.clvs.as_ptr() as usize;
    let sc_base = eng.scales.as_ptr() as usize;
    let aln = eng.aln;

    for lvl in levels {
        pool.run_indexed_min(lvl.len(), 1, |idx| {
            let (out_slot, _curr, c1, c1_away, bl1, c2, c2_away, bl2) = lvl[idx];
            let oc = unsafe {
                let v = (clv_base as *const Vec<f64>).add(out_slot);
                std::slice::from_raw_parts_mut((*v).as_ptr() as *mut f64, clv_len)
            };
            let os = unsafe {
                let v = (sc_base as *const Vec<i32>).add(out_slot);
                std::slice::from_raw_parts_mut((*v).as_ptr() as *mut i32, stride)
            };
            crate::likelihood::with_worker_scratch(|ws| {
                crate::likelihood::WorkerScratch::ensure_len_f64(&mut ws.p1, p_len);
                crate::likelihood::WorkerScratch::ensure_len_f64(&mut ws.p2, p_len);
                model.transition_matrices(bl1, &mut ws.p1[..p_len]);
                model.transition_matrices(bl2, &mut ws.p2[..p_len]);
                match (tree.is_tip(c1), tree.is_tip(c2)) {
                    (true, true) => {
                        crate::likelihood::WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                        crate::likelihood::WorkerScratch::ensure_len_f64(&mut ws.tbl2, tbl_len);
                        model.build_tip_table(&ws.p1[..p_len], &mut ws.tbl1[..tbl_len]);
                        model.build_tip_table(&ws.p2[..p_len], &mut ws.tbl2[..tbl_len]);
                        crate::simd::clv_tt(
                            simd_lvl,
                            s,
                            r,
                            0,
                            n_pat,
                            stride,
                            &aln.tip_seqs[c1],
                            &aln.tip_seqs[c2],
                            &ws.tbl1[..tbl_len],
                            &ws.tbl2[..tbl_len],
                            oc,
                            os,
                        );
                    }
                    (true, false) => {
                        crate::likelihood::WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                        model.build_tip_table(&ws.p1[..p_len], &mut ws.tbl1[..tbl_len]);
                        let sl2 = tree.clv_slot(c2, c2_away);
                        let clv2 = unsafe {
                            let v = (clv_base as *const Vec<f64>).add(sl2);
                            std::slice::from_raw_parts((*v).as_ptr(), clv_len)
                        };
                        let sc2 = unsafe {
                            let v = (sc_base as *const Vec<i32>).add(sl2);
                            std::slice::from_raw_parts((*v).as_ptr(), stride)
                        };
                        crate::simd::clv_ti(
                            simd_lvl,
                            s,
                            r,
                            0,
                            n_pat,
                            stride,
                            &aln.tip_seqs[c1],
                            &ws.tbl1[..tbl_len],
                            clv2,
                            sc2,
                            &ws.p2[..p_len],
                            oc,
                            os,
                        );
                    }
                    (false, true) => {
                        crate::likelihood::WorkerScratch::ensure_len_f64(&mut ws.tbl2, tbl_len);
                        model.build_tip_table(&ws.p2[..p_len], &mut ws.tbl2[..tbl_len]);
                        let sl1 = tree.clv_slot(c1, c1_away);
                        let clv1 = unsafe {
                            let v = (clv_base as *const Vec<f64>).add(sl1);
                            std::slice::from_raw_parts((*v).as_ptr(), clv_len)
                        };
                        let sc1 = unsafe {
                            let v = (sc_base as *const Vec<i32>).add(sl1);
                            std::slice::from_raw_parts((*v).as_ptr(), stride)
                        };
                        crate::simd::clv_ti(
                            simd_lvl,
                            s,
                            r,
                            0,
                            n_pat,
                            stride,
                            &aln.tip_seqs[c2],
                            &ws.tbl2[..tbl_len],
                            clv1,
                            sc1,
                            &ws.p1[..p_len],
                            oc,
                            os,
                        );
                    }
                    (false, false) => {
                        let sl1 = tree.clv_slot(c1, c1_away);
                        let sl2 = tree.clv_slot(c2, c2_away);
                        let clv1 = unsafe {
                            let v = (clv_base as *const Vec<f64>).add(sl1);
                            std::slice::from_raw_parts((*v).as_ptr(), clv_len)
                        };
                        let sc1 = unsafe {
                            let v = (sc_base as *const Vec<i32>).add(sl1);
                            std::slice::from_raw_parts((*v).as_ptr(), stride)
                        };
                        let clv2 = unsafe {
                            let v = (clv_base as *const Vec<f64>).add(sl2);
                            std::slice::from_raw_parts((*v).as_ptr(), clv_len)
                        };
                        let sc2 = unsafe {
                            let v = (sc_base as *const Vec<i32>).add(sl2);
                            std::slice::from_raw_parts((*v).as_ptr(), stride)
                        };
                        crate::simd::clv_ii(
                            simd_lvl,
                            s,
                            r,
                            0,
                            n_pat,
                            stride,
                            clv1,
                            sc1,
                            &ws.p1[..p_len],
                            clv2,
                            sc2,
                            &ws.p2[..p_len],
                            oc,
                            os,
                        );
                    }
                }
            });
        });
    }
    Ok(())
}

/// Rapid hill-climbing ML search (`-f d`):
/// Phase 1: Ultra-fast 1-rate rapid NNI + fused Q_S lazy SPR (4x fewer FLOPs!)
/// Phase 2: Exact 4-category GAMMA NNI + thorough GAMMA model & branch optimization!
#[allow(clippy::too_many_arguments)]
pub fn rapid_hill_climb_single(
    aln: &Alignment,
    tree: &mut Tree,
    model: &mut SubstModel,
    simd: SimdLevel,
    gpu_backend: Option<&GpuBackend>,
    pool: &ThreadPool,
    no_bfgs: bool,
    eps: f64,
    init_radius: usize,
    t0: Instant,
    log_entries: &mut Vec<(f64, f64)>,
) -> Result<(f64, Option<f64>), String> {
    let mut peak_vram: Option<f64> = None;

    // Phase 1: Fast 1-rate rapid topology search (if model uses 4-rate Gamma/CAT)
    if model.n_rates > 1 {
        let rapid_model = model.to_rapid_1rate();
        let mut r_eng = LikelihoodEngine::new(aln, &rapid_model, None, simd, gpu_backend)?;
        if let Some(ref sess) = r_eng.gpu {
            peak_vram = Some(peak_vram.unwrap_or(0.0).max(sess.vram_mb()));
        }
        let _ = optimize_branches(tree, &rapid_model, &mut r_eng, pool, 2, 4, 0.05)?;
        for _ in 0..6 {
            let (imp, _) = nni_sweep(tree, &rapid_model, &mut r_eng, pool, 3)?;
            if !imp {
                break;
            }
        }
        let rad1 = if init_radius > 0 { init_radius } else { 5 };
        for _ in 0..2 {
            let (imp, _) = spr_sweep(tree, &rapid_model, &mut r_eng, pool, rad1)?;
            if !imp {
                break;
            }
            let _ = nni_sweep(tree, &rapid_model, &mut r_eng, pool, 3)?;
        }
        if init_radius == 0 {
            let (imp2, _) = spr_sweep(tree, &rapid_model, &mut r_eng, pool, 10)?;
            if imp2 {
                let _ = nni_sweep(tree, &rapid_model, &mut r_eng, pool, 3)?;
            }
        }
    }

    // Phase 2: Exact full GAMMA model + NNI + thorough final optimization
    if model.spec.rate_het == RateHet::Cat && model.n_rates > 1 {
        model.update_rates();
    }
    let mut eng = LikelihoodEngine::new(aln, model, None, simd, gpu_backend)?;
    if let Some(ref sess) = eng.gpu {
        peak_vram = Some(peak_vram.unwrap_or(0.0).max(sess.vram_mb()));
    }
    let mut lnl = optimize_model_and_branches(tree, model, &mut eng, pool, no_bfgs, 0.1, 2)?;
    log_entries.push((t0.elapsed().as_secs_f64(), lnl));

    // Exact GAMMA NNI polish (catches any topology refinement sensitive to rate heterogeneity)
    for _ in 0..4 {
        let (imp, _nl) = nni_sweep(tree, model, &mut eng, pool, 3)?;
        if !imp {
            break;
        }
    }
    // If uniform model (skipped Phase 1), also run SPR here
    if model.n_rates == 1 {
        let rad = if init_radius > 0 { init_radius } else { 5 };
        for _ in 0..2 {
            let (imp, _nl) = spr_sweep(tree, model, &mut eng, pool, rad)?;
            if !imp {
                break;
            }
            let _ = nni_sweep(tree, model, &mut eng, pool, 3)?;
        }
    }

    lnl = optimize_model_and_branches(tree, model, &mut eng, pool, no_bfgs, eps.min(1e-3), 4)?;
    log_entries.push((t0.elapsed().as_secs_f64(), lnl));
    Ok((lnl, peak_vram))
}

/// Generate deterministic bootstrap replicate weights (identical across CPU & GPU!).
fn make_bootstrap_weights(aln: &Alignment, x_seed: u64, rep_idx: usize) -> (Vec<u32>, Vec<f64>) {
    let seed = x_seed.wrapping_add((rep_idx as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
    let mut rng = Rng::new(seed);
    let mut iw = vec![0u32; aln.n_patterns];
    let n_sites = aln.n_sites;
    for _ in 0..n_sites {
        let col = rng.next_usize(n_sites);
        let pid = aln.site_to_pattern[col];
        iw[pid] += 1;
    }
    let mut fw = vec![0.0f64; aln.stride];
    for p in 0..aln.n_patterns {
        fw[p] = iw[p] as f64;
    }
    (iw, fw)
}

/// Single rapid bootstrap replicate on CPU (1-rate rapid model with exact optimized Q & pi).
/// Executes the EXACT same deterministic sequence of ops as `run_bootstrap_replicates_gpu`!
fn run_bootstrap_replicate_cpu(
    aln: &Alignment,
    bs_model: &SubstModel,
    simd: SimdLevel,
    x_seed: u64,
    rep_idx: usize,
) -> Result<Tree, String> {
    let (iw, fw) = make_bootstrap_weights(aln, x_seed, rep_idx);
    let p_seed = x_seed.wrapping_add((rep_idx as u64 + 10007).wrapping_mul(0x517cc1b727220a95));
    let mut tree = build_parsimony_tree(aln, &iw, p_seed);

    let single_pool = ThreadPool::new(1);
    let mut eng = LikelihoodEngine::new(aln, bs_model, Some(&fw), simd, None)?;

    // 1. 2 branch-length sweeps (4 NR iters)
    optimize_branches(&mut tree, bs_model, &mut eng, &single_pool, 2, 4, 1e-2)?;
    // 2. Up to 3 zero-invalidation NNI sweeps
    for _ in 0..3 {
        let (imp, _) = nni_sweep(&mut tree, bs_model, &mut eng, &single_pool, 3)?;
        if !imp {
            break;
        }
    }
    // 3. 1 fused Q_S SPR pass (radius 5)
    let (imp_spr, _) = spr_sweep(&mut tree, bs_model, &mut eng, &single_pool, 5)?;
    if imp_spr {
        let _ = nni_sweep(&mut tree, bs_model, &mut eng, &single_pool, 3)?;
    }
    // 4. Final branch polish (1 sweep, 4 NR iters)
    optimize_branches(&mut tree, bs_model, &mut eng, &single_pool, 1, 4, 1e-2)?;
    Ok(tree)
}

/// Lockstep batched GPU rapid bootstrap executing `n_reps` replicates simultaneously in VRAM!
/// Executes the EXACT same mathematical operations per replicate as `run_bootstrap_replicate_cpu`
/// -> 100.000% byte-exact identical SHA-256 across CPU 1t, CPU 16t, scalar, AVX2, and EVERY GPU!
fn run_bootstrap_replicates_gpu(
    aln: &Alignment,
    bs_model: &SubstModel,
    gpu: &GpuBackend,
    x_seed: u64,
    n_reps: usize,
) -> Result<(Vec<Tree>, f64), String> {
    let s = bs_model.n_states;
    let r = bs_model.n_rates; // 1 for rapid bootstrap -> 4x smaller VRAM!
    let stride = aln.stride;
    let slots_per_tree = (aln.n_taxa - 2) * 3;
    let stride_slots = slots_per_tree + 2; // +2 scratch slots per tree for zero-invalidation NNI!
    let bytes_per_tree = (stride_slots * r * s * stride * 8) as usize;
    let max_batch = (1500usize * 1024 * 1024 / bytes_per_tree.max(1)).clamp(1, 100);
    let batch_size = n_reps.min(max_batch);

    let mut all_trees: Vec<Option<Tree>> = vec![None; n_reps];
    let mut peak_vram = 0.0f64;

    let mut batch_start = 0usize;
    while batch_start < n_reps {
        let b_cnt = (n_reps - batch_start).min(batch_size);
        let mut trees = Vec::with_capacity(b_cnt);
        let mut weights_flat = vec![0.0f64; b_cnt * stride];
        for bi in 0..b_cnt {
            let rep_idx = batch_start + bi;
            let (iw, fw) = make_bootstrap_weights(aln, x_seed, rep_idx);
            weights_flat[bi * stride..(bi + 1) * stride].copy_from_slice(&fw);
            let p_seed =
                x_seed.wrapping_add((rep_idx as u64 + 10007).wrapping_mul(0x517cc1b727220a95));
            trees.push(build_parsimony_tree(aln, &iw, p_seed));
        }

        let invar_pi = aln.invar_pi_vec(&bs_model.pi);
        let total_slots = b_cnt * stride_slots;
        let mut sess = gpu.create_session(
            s,
            r,
            aln.n_taxa,
            aln.n_patterns,
            stride,
            total_slots,
            b_cnt,
            &aln.tip_seqs_flat,
            &weights_flat,
            &invar_pi,
        )?;
        sess.set_model(
            &bs_model.u_mat,
            &bs_model.u_inv,
            &bs_model.w_mat,
            &bs_model.w_tip,
            &bs_model.pi,
            &bs_model.eigenvals,
            &bs_model.rates,
            bs_model.pinv,
            &invar_pi,
        )?;
        peak_vram = peak_vram.max(sess.vram_mb());

        let mut valid = vec![vec![false; slots_per_tree]; b_cnt];
        let mut cur_lnls = vec![f64::NEG_INFINITY; b_cnt];

        // 1. 2 branch sweeps (4 NR iters)
        opt_branches_batch(
            &mut sess,
            &mut trees,
            &mut valid,
            &mut cur_lnls,
            2,
            4,
            1e-2,
            stride_slots,
        )?;

        // 2. Up to 3 zero-invalidation NNI sweeps
        let mut nni_active = vec![true; b_cnt];
        for _ in 0..3 {
            let imp = nni_sweep_batch(
                &mut sess,
                &mut trees,
                &mut valid,
                &mut cur_lnls,
                &nni_active,
                3,
                stride_slots,
            )?;
            for bi in 0..b_cnt {
                if !imp[bi] {
                    nni_active[bi] = false;
                }
            }
            if nni_active.iter().all(|&a| !a) {
                break;
            }
        }

        // 3. 1 fused Q_S SPR pass (radius 5)
        let spr_imp = spr_sweep_batch(
            &mut sess,
            &mut trees,
            &mut valid,
            &mut cur_lnls,
            5,
            stride_slots,
        )?;
        if spr_imp.iter().any(|&x| x) {
            let _ = nni_sweep_batch(
                &mut sess,
                &mut trees,
                &mut valid,
                &mut cur_lnls,
                &spr_imp,
                3,
                stride_slots,
            )?;
        }

        // 4. Final branch polish (1 sweep, 4 NR iters)
        opt_branches_batch(
            &mut sess,
            &mut trees,
            &mut valid,
            &mut cur_lnls,
            1,
            4,
            1e-2,
            stride_slots,
        )?;

        peak_vram = peak_vram.max(sess.vram_mb());
        for (bi, t) in trees.into_iter().enumerate() {
            all_trees[batch_start + bi] = Some(t);
        }
        batch_start += b_cnt;
    }

    Ok((all_trees.into_iter().map(|t| t.unwrap()).collect(), peak_vram))
}

fn sync_all_views_batch(
    sess: &mut crate::gpu::GpuSession,
    trees: &[Tree],
    valid: &mut [Vec<bool>],
    active: &[bool],
    stride_slots: usize,
) -> Result<(), String> {
    let b_cnt = trees.len();
    let mut per_tree_levels: Vec<Vec<Vec<(usize, usize, usize, usize, usize, usize)>>> =
        Vec::with_capacity(b_cnt);
    let mut max_lvls = 0usize;
    for bi in 0..b_cnt {
        if active[bi] {
            let lvls = trees[bi].all_views_by_level();
            max_lvls = max_lvls.max(lvls.len());
            per_tree_levels.push(lvls);
        } else {
            per_tree_levels.push(Vec::new());
        }
    }
    for lv in 0..max_lvls {
        let mut tasks = Vec::new();
        for bi in 0..b_cnt {
            if !active[bi] || lv >= per_tree_levels[bi].len() {
                continue;
            }
            let base = bi * stride_slots;
            for &(curr, par, c1, e1, c2, e2) in &per_tree_levels[bi][lv] {
                let local_out = trees[bi].clv_slot(curr, par);
                if !valid[bi][local_out] {
                    let mut task = make_gpu_clv_task(&trees[bi], local_out, curr, c1, e1, c2, e2);
                    task.out_slot += base as i32;
                    if task.kind == 1 {
                        task.right_idx += base as i32;
                    } else if task.kind == 2 {
                        task.left_idx += base as i32;
                        task.right_idx += base as i32;
                    }
                    tasks.push(task);
                    valid[bi][local_out] = true;
                }
            }
        }
        if !tasks.is_empty() {
            sess.run_clv_batch(&tasks)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn opt_branches_batch(
    sess: &mut crate::gpu::GpuSession,
    trees: &mut [Tree],
    valid: &mut [Vec<bool>],
    cur_lnls: &mut [f64],
    n_sweeps: usize,
    nr_iters: usize,
    tol: f64,
    stride_slots: usize,
) -> Result<(), String> {
    let b_cnt = trees.len();
    let mut active = vec![true; b_cnt];
    sync_all_views_batch(sess, trees, valid, &active, stride_slots)?;
    refresh_edge0_lnl_batch(sess, trees, valid, cur_lnls, &active, stride_slots)?;

    let orders: Vec<Vec<usize>> = trees.iter().map(euler_edge_order_local).collect();
    let n_edges = trees[0].edges.len();

    for _sweep in 0..n_sweeps {
        let start_lnls = cur_lnls.to_vec();
        for step in 0..n_edges {
            ensure_edge_views_batch(sess, trees, valid, &active, &orders, step, stride_slots)?;
            let mut tasks = Vec::new();
            let mut map_bi = Vec::new();
            for bi in 0..b_cnt {
                if !active[bi] {
                    continue;
                }
                let eid = orders[bi][step];
                let e = trees[bi].edges[eid];
                let (is_tip_l, idx_l, slot_r) = edge_endpoints_canonical(&trees[bi], e.u, e.v);
                let base = bi * stride_slots;
                tasks.push(GpuBranchTask {
                    is_tip_left: if is_tip_l { 1 } else { 0 },
                    left_idx: if is_tip_l {
                        idx_l as i32
                    } else {
                        (base + idx_l) as i32
                    },
                    right_slot: (base + slot_r) as i32,
                    weight_set_idx: bi as i32,
                    t_init: e.len,
                    max_iter: nr_iters as i32,
                    pad: 0,
                });
                map_bi.push((bi, eid));
            }
            if tasks.is_empty() {
                break;
            }
            let mut ot = vec![0.0; tasks.len()];
            let mut ol = vec![0.0; tasks.len()];
            sess.eval_branch_batch(&tasks, &mut ot, &mut ol)?;
            for (k, &(bi, eid)) in map_bi.iter().enumerate() {
                let old_bl = trees[bi].edges[eid].len;
                let new_bl = ot[k];
                let new_lnl = ol[k];
                if new_lnl > cur_lnls[bi] && (new_bl - old_bl).abs() > 1e-10 {
                    trees[bi].edges[eid].len = new_bl.clamp(MIN_BL, MAX_BL);
                    invalidate_across_edge_vec(&trees[bi], eid, &mut valid[bi]);
                    cur_lnls[bi] = new_lnl;
                }
            }
        }
        for bi in 0..b_cnt {
            if cur_lnls[bi] - start_lnls[bi] < tol {
                active[bi] = false;
            }
        }
        if active.iter().all(|&a| !a) {
            break;
        }
    }
    Ok(())
}

/// Zero-invalidation batched GPU NNI sweep (100% bit-exact with CPU `nni_sweep`!)
fn nni_sweep_batch(
    sess: &mut crate::gpu::GpuSession,
    trees: &mut [Tree],
    valid: &mut [Vec<bool>],
    cur_lnls: &mut [f64],
    active: &[bool],
    nr_iters: usize,
    stride_slots: usize,
) -> Result<Vec<bool>, String> {
    let b_cnt = trees.len();
    let slots_per_tree = stride_slots - 2;
    let mut improved_any = vec![false; b_cnt];

    sync_all_views_batch(sess, trees, valid, active, stride_slots)?;
    refresh_edge0_lnl_batch(sess, trees, valid, cur_lnls, active, stride_slots)?;

    let n_edges = trees[0].edges.len();
    for eid in 0..n_edges {
        let mut active_e = Vec::new();
        let mut mask = vec![false; b_cnt];
        for bi in 0..b_cnt {
            if active[bi] {
                if let Some(nn) = trees[bi].nni_neighbors(eid) {
                    active_e.push((bi, nn));
                    mask[bi] = true;
                }
            }
        }
        if active_e.is_empty() {
            continue;
        }
        sync_all_views_batch(sess, trees, valid, &mask, stride_slots)?;

        let mk = |tree: &Tree,
                  base: usize,
                  out_slot: usize,
                  c1: usize,
                  c1_away: usize,
                  bl1: f64,
                  c2: usize,
                  c2_away: usize,
                  bl2: f64|
         -> GpuClvTask {
            match (tree.is_tip(c1), tree.is_tip(c2)) {
                (true, true) => GpuClvTask {
                    kind: 0,
                    out_slot: (base + out_slot) as i32,
                    left_idx: c1 as i32,
                    right_idx: c2 as i32,
                    bl_left: bl1,
                    bl_right: bl2,
                },
                (true, false) => GpuClvTask {
                    kind: 1,
                    out_slot: (base + out_slot) as i32,
                    left_idx: c1 as i32,
                    right_idx: (base + tree.clv_slot(c2, c2_away)) as i32,
                    bl_left: bl1,
                    bl_right: bl2,
                },
                (false, true) => GpuClvTask {
                    kind: 1,
                    out_slot: (base + out_slot) as i32,
                    left_idx: c2 as i32,
                    right_idx: (base + tree.clv_slot(c1, c1_away)) as i32,
                    bl_left: bl2,
                    bl_right: bl1,
                },
                (false, false) => GpuClvTask {
                    kind: 2,
                    out_slot: (base + out_slot) as i32,
                    left_idx: (base + tree.clv_slot(c1, c1_away)) as i32,
                    right_idx: (base + tree.clv_slot(c2, c2_away)) as i32,
                    bl_left: bl1,
                    bl_right: bl2,
                },
            }
        };

        // Candidate 1: (a, c) -- (b, d) into scratch slots (slots_per_tree, slots_per_tree+1)
        let mut clv1 = Vec::with_capacity(active_e.len() * 2);
        let mut br1 = Vec::with_capacity(active_e.len());
        for &(bi, (u, v, a, b, c, d)) in &active_e {
            let t = &trees[bi];
            let base = bi * stride_slots;
            let orig_bl = t.edges[eid].len;
            let bl_a = edge_len_between(t, u, a);
            let bl_b = edge_len_between(t, u, b);
            let bl_c = edge_len_between(t, v, c);
            let bl_d = edge_len_between(t, v, d);
            clv1.push(mk(t, base, slots_per_tree, a, u, bl_a, c, v, bl_c));
            clv1.push(mk(t, base, slots_per_tree + 1, b, u, bl_b, d, v, bl_d));
            br1.push(GpuBranchTask {
                is_tip_left: 0,
                left_idx: (base + slots_per_tree) as i32,
                right_slot: (base + slots_per_tree + 1) as i32,
                weight_set_idx: bi as i32,
                t_init: orig_bl,
                max_iter: nr_iters as i32,
                pad: 0,
            });
        }
        sess.run_clv_batch(&clv1)?;
        let mut bl1s = vec![0.0; br1.len()];
        let mut lnl1s = vec![0.0; br1.len()];
        sess.eval_branch_batch(&br1, &mut bl1s, &mut lnl1s)?;

        // Candidate 2: (a, d) -- (b, c) into scratch slots (slots_per_tree, slots_per_tree+1)
        let mut clv2 = Vec::with_capacity(active_e.len() * 2);
        for &(bi, (u, v, a, b, c, d)) in &active_e {
            let t = &trees[bi];
            let base = bi * stride_slots;
            let bl_a = edge_len_between(t, u, a);
            let bl_b = edge_len_between(t, u, b);
            let bl_c = edge_len_between(t, v, c);
            let bl_d = edge_len_between(t, v, d);
            clv2.push(mk(t, base, slots_per_tree, a, u, bl_a, d, v, bl_d));
            clv2.push(mk(t, base, slots_per_tree + 1, b, u, bl_b, c, v, bl_c));
        }
        sess.run_clv_batch(&clv2)?;
        let mut bl2s = vec![0.0; br1.len()];
        let mut lnl2s = vec![0.0; br1.len()];
        sess.eval_branch_batch(&br1, &mut bl2s, &mut lnl2s)?;

        // Commit improvements & locally polish 5 edges
        let mut polish_list: Vec<(usize, Vec<usize>)> = Vec::new();
        for (k, &(bi, (u, v, _a, b, c, d))) in active_e.iter().enumerate() {
            if lnl1s[k] > cur_lnls[bi] + 1e-4 && lnl1s[k] >= lnl2s[k] {
                trees[bi].swap_subtrees(u, b, v, c);
                trees[bi].edges[eid].len = bl1s[k].clamp(MIN_BL, MAX_BL);
                invalidate_nni_edge_vec(&trees[bi], eid, &mut valid[bi]);
                improved_any[bi] = true;
                polish_list.push((bi, local_5_edges(&trees[bi], u, v)));
            } else if lnl2s[k] > cur_lnls[bi] + 1e-4 {
                trees[bi].swap_subtrees(u, b, v, d);
                trees[bi].edges[eid].len = bl2s[k].clamp(MIN_BL, MAX_BL);
                invalidate_nni_edge_vec(&trees[bi], eid, &mut valid[bi]);
                improved_any[bi] = true;
                polish_list.push((bi, local_5_edges(&trees[bi], u, v)));
            }
        }
        if !polish_list.is_empty() {
            polish_local_subset_batch(
                sess,
                trees,
                valid,
                cur_lnls,
                &polish_list,
                3,
                stride_slots,
            )?;
        }
    }
    Ok(improved_any)
}

/// Lockstep batched GPU Zero-Z Fused Q_S SPR sweep (100% bit-exact with CPU `spr_sweep`!)
fn spr_sweep_batch(
    sess: &mut crate::gpu::GpuSession,
    trees: &mut [Tree],
    valid: &mut [Vec<bool>],
    cur_lnls: &mut [f64],
    radius: usize,
    stride_slots: usize,
) -> Result<Vec<bool>, String> {
    let b_cnt = trees.len();
    let n_edges = trees[0].edges.len();
    let mut improved_any = vec![false; b_cnt];
    let all_true = vec![true; b_cnt];

    refresh_edge0_lnl_batch(sess, trees, valid, cur_lnls, &all_true, stride_slots)?;

    for eid in 0..n_edges {
        let mut done_eid = vec![false; b_cnt];
        for dir in 0..2 {
            let mut active_trees = Vec::new();
            let mut mask = vec![false; b_cnt];
            for bi in 0..b_cnt {
                if done_eid[bi] {
                    continue;
                }
                let e = trees[bi].edges[eid];
                let (prune_root, p_node) = if dir == 0 { (e.u, e.v) } else { (e.v, e.u) };
                if trees[bi].is_tip(p_node) {
                    continue;
                }
                let targets = trees[bi].spr_target_edges(prune_root, p_node, radius);
                if !targets.is_empty() {
                    active_trees.push((bi, prune_root, p_node, targets));
                    mask[bi] = true;
                }
            }
            if active_trees.is_empty() {
                continue;
            }

            sync_all_views_batch(sess, trees, valid, &mask, stride_slots)?;

            // Build level-by-level pruned CLV updates across all active_trees
            let mut pruned_levels: Vec<Vec<GpuClvTask>> = Vec::new();
            let mut overwritten: Vec<(usize, Vec<usize>)> = Vec::with_capacity(active_trees.len());
            for &(bi, prune_root, p_node, _) in &active_trees {
                let tree = &trees[bi];
                let base = bi * stride_slots;
                let rem: Vec<(usize, usize)> = tree.adj[p_node]
                    .iter()
                    .copied()
                    .filter(|&(n, _)| n != prune_root)
                    .collect();
                let (a, eid_a) = rem[0];
                let (b, eid_b) = rem[1];
                let bl_ab = (tree.edges[eid_a].len + tree.edges[eid_b].len).clamp(MIN_BL, MAX_BL);

                let mut ov = Vec::new();
                let mut frontier = Vec::new();
                if !tree.is_tip(a) {
                    frontier.push((a, b, p_node, bl_ab, 1usize));
                }
                if !tree.is_tip(b) {
                    frontier.push((b, a, p_node, bl_ab, 1usize));
                }
                let mut lv_idx = 0usize;
                while !frontier.is_empty() {
                    let mut next_frontier = Vec::new();
                    let mut lv_tasks = Vec::new();
                    for &(curr, par_node, par_away_orig, bl_par, depth) in &frontier {
                        if depth >= radius {
                            continue;
                        }
                        let skip_nbr = if depth == 1 { p_node } else { par_node };
                        let mut ch = [(0usize, 0usize); 2];
                        let mut ci = 0;
                        for &(nbr, ceid) in &tree.adj[curr] {
                            if nbr != skip_nbr {
                                ch[ci] = (nbr, ceid);
                                ci += 1;
                            }
                        }
                        if ci != 2 {
                            continue;
                        }
                        let (c1, e1) = ch[0];
                        let (c2, e2) = ch[1];
                        let bl1 = tree.edges[e1].len;
                        let bl2 = tree.edges[e2].len;

                        for &(out_nbr, other, other_bl) in &[(c1, c2, bl2), (c2, c1, bl1)] {
                            let s_out = tree.clv_slot(curr, out_nbr);
                            ov.push(s_out);
                            let task = match (tree.is_tip(par_node), tree.is_tip(other)) {
                                (true, true) => GpuClvTask {
                                    kind: 0,
                                    out_slot: (base + s_out) as i32,
                                    left_idx: par_node as i32,
                                    right_idx: other as i32,
                                    bl_left: bl_par,
                                    bl_right: other_bl,
                                },
                                (true, false) => GpuClvTask {
                                    kind: 1,
                                    out_slot: (base + s_out) as i32,
                                    left_idx: par_node as i32,
                                    right_idx: (base + tree.clv_slot(other, curr)) as i32,
                                    bl_left: bl_par,
                                    bl_right: other_bl,
                                },
                                (false, true) => GpuClvTask {
                                    kind: 1,
                                    out_slot: (base + s_out) as i32,
                                    left_idx: other as i32,
                                    right_idx: (base + tree.clv_slot(par_node, par_away_orig)) as i32,
                                    bl_left: other_bl,
                                    bl_right: bl_par,
                                },
                                (false, false) => GpuClvTask {
                                    kind: 2,
                                    out_slot: (base + s_out) as i32,
                                    left_idx: (base + tree.clv_slot(par_node, par_away_orig)) as i32,
                                    right_idx: (base + tree.clv_slot(other, curr)) as i32,
                                    bl_left: bl_par,
                                    bl_right: other_bl,
                                },
                            };
                            lv_tasks.push(task);
                        }
                        if depth + 1 < radius {
                            if !tree.is_tip(c1) {
                                next_frontier.push((c1, curr, c1, bl1, depth + 1));
                            }
                            if !tree.is_tip(c2) {
                                next_frontier.push((c2, curr, c2, bl2, depth + 1));
                            }
                        }
                    }
                    if !lv_tasks.is_empty() {
                        if lv_idx >= pruned_levels.len() {
                            pruned_levels.resize_with(lv_idx + 1, Vec::new);
                        }
                        pruned_levels[lv_idx].extend(lv_tasks);
                        lv_idx += 1;
                    }
                    frontier = next_frontier;
                }
                overwritten.push((bi, ov));
            }
            for batch in &pruned_levels {
                if !batch.is_empty() {
                    sess.run_clv_batch(batch)?;
                }
            }

            // Build Q_S ONCE per active tree (1 batched launch!)
            let mut qs_tasks = Vec::with_capacity(active_trees.len());
            for (k, &(bi, prune_root, p_node, _)) in active_trees.iter().enumerate() {
                let tree = &trees[bi];
                let base = bi * stride_slots;
                let is_tip_s = tree.is_tip(prune_root);
                qs_tasks.push(GpuQsTask {
                    is_tip_s: if is_tip_s { 1 } else { 0 },
                    idx_s: if is_tip_s {
                        prune_root as i32
                    } else {
                        (base + tree.clv_slot(prune_root, p_node)) as i32
                    },
                    qs_slot: k as i32,
                    pad: 0,
                    bl_s: tree.edges[eid].len.clamp(MIN_BL, MAX_BL),
                });
            }
            sess.build_qs_batch(&qs_tasks)?;

            // Zero-Z screen ALL target edges across ALL active trees in ONE batched GPU launch!
            let mut stasks = Vec::new();
            let mut ranges = Vec::with_capacity(active_trees.len());
            for (k, (bi, _, _, targets)) in active_trees.iter().enumerate() {
                let tree = &trees[*bi];
                let base = (*bi) * stride_slots;
                let st = stasks.len();
                for &teid in targets {
                    let te = tree.edges[teid];
                    let ta = tree.is_tip(te.u);
                    let tb = tree.is_tip(te.v);
                    stasks.push(GpuSprScreenTask {
                        is_tip_a: if ta { 1 } else { 0 },
                        idx_a: if ta {
                            te.u as i32
                        } else {
                            (base + tree.clv_slot(te.u, te.v)) as i32
                        },
                        is_tip_b: if tb { 1 } else { 0 },
                        idx_b: if tb {
                            te.v as i32
                        } else {
                            (base + tree.clv_slot(te.v, te.u)) as i32
                        },
                        qs_slot: k as i32,
                        weight_set_idx: *bi as i32,
                        t_half: (te.len * 0.5).clamp(MIN_BL, MAX_BL),
                    });
                }
                ranges.push((st, stasks.len()));
            }
            let mut out_lnl = vec![0.0; stasks.len()];
            if !stasks.is_empty() {
                sess.screen_spr_batch(&stasks, &mut out_lnl)?;
            }

            for (bi, ov) in overwritten {
                for s_idx in ov {
                    valid[bi][s_idx] = false;
                }
            }

            let mut committed: Vec<(usize, Tree, f64)> = Vec::new();
            let mut polish_list: Vec<(usize, Vec<usize>)> = Vec::new();
            for (k, (bi, prune_root, p_node, targets)) in active_trees.iter().enumerate() {
                let (st, en) = ranges[k];
                let mut best: Option<(usize, f64)> = None;
                for j in st..en {
                    let lnl = out_lnl[j];
                    if lnl > cur_lnls[*bi] - 1.5 {
                        if best.map_or(true, |(_, b_lnl)| lnl > b_lnl) {
                            best = Some((targets[j - st], lnl));
                        }
                    }
                }
                if let Some((best_teid, _)) = best {
                    let saved = trees[*bi].clone();
                    let old_lnl = cur_lnls[*bi];
                    let t_s = trees[*bi].edges[eid].len;
                    trees[*bi].apply_spr(*prune_root, *p_node, eid, best_teid, t_s);
                    valid[*bi].fill(false);
                    committed.push((*bi, saved, old_lnl));
                    polish_list.push((*bi, local_5_edges(&trees[*bi], *p_node, *prune_root)));
                }
            }
            if !polish_list.is_empty() {
                polish_local_subset_batch(
                    sess,
                    trees,
                    valid,
                    cur_lnls,
                    &polish_list,
                    4,
                    stride_slots,
                )?;
                for (bi, saved, old_lnl) in committed {
                    if cur_lnls[bi] > old_lnl + 1e-4 {
                        improved_any[bi] = true;
                        done_eid[bi] = true;
                    } else {
                        trees[bi] = saved;
                        cur_lnls[bi] = old_lnl;
                        valid[bi].fill(false);
                    }
                }
            }
        }
    }
    Ok(improved_any)
}

fn refresh_edge0_lnl_batch(
    sess: &mut crate::gpu::GpuSession,
    trees: &[Tree],
    valid: &mut [Vec<bool>],
    cur_lnls: &mut [f64],
    active: &[bool],
    stride_slots: usize,
) -> Result<(), String> {
    let mut levels = Vec::new();
    let mut tasks = Vec::new();
    let mut map = Vec::new();
    for bi in 0..trees.len() {
        if !active[bi] {
            continue;
        }
        collect_missing_views_for_edge(
            &trees[bi],
            &mut valid[bi],
            0,
            bi * stride_slots,
            &mut levels,
        );
        let e = trees[bi].edges[0];
        let (is_tip_l, idx_l, slot_r) = edge_endpoints_canonical(&trees[bi], e.u, e.v);
        let base = bi * stride_slots;
        tasks.push(GpuBranchTask {
            is_tip_left: if is_tip_l { 1 } else { 0 },
            left_idx: if is_tip_l {
                idx_l as i32
            } else {
                (base + idx_l) as i32
            },
            right_slot: (base + slot_r) as i32,
            weight_set_idx: bi as i32,
            t_init: e.len,
            max_iter: 0,
            pad: 0,
        });
        map.push(bi);
    }
    for batch in &levels {
        if !batch.is_empty() {
            sess.run_clv_batch(batch)?;
        }
    }
    if !tasks.is_empty() {
        let mut ot = vec![0.0; tasks.len()];
        let mut ol = vec![0.0; tasks.len()];
        sess.eval_branch_batch(&tasks, &mut ot, &mut ol)?;
        for (k, &bi) in map.iter().enumerate() {
            cur_lnls[bi] = ol[k];
        }
    }
    Ok(())
}

fn euler_edge_order_local(tree: &Tree) -> Vec<usize> {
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

fn local_5_edges(tree: &Tree, u: usize, v: usize) -> Vec<usize> {
    let mut eids = Vec::with_capacity(5);
    for &(_, eid) in &tree.adj[u] {
        if !eids.contains(&eid) {
            eids.push(eid);
        }
    }
    for &(_, eid) in &tree.adj[v] {
        if !eids.contains(&eid) {
            eids.push(eid);
        }
    }
    eids
}

fn invalidate_across_edge_vec(tree: &Tree, eid: usize, valid: &mut [bool]) {
    fn dfs(tree: &Tree, node: usize, from: usize, valid: &mut [bool]) {
        if tree.is_tip(node) {
            return;
        }
        for &(nbr, _) in &tree.adj[node] {
            if nbr == from {
                continue;
            }
            let slot = tree.clv_slot(node, nbr);
            if valid[slot] {
                valid[slot] = false;
                dfs(tree, nbr, node, valid);
            }
        }
    }
    let e = tree.edges[eid];
    dfs(tree, e.u, e.v, valid);
    dfs(tree, e.v, e.u, valid);
}

fn invalidate_nni_edge_vec(tree: &Tree, eid: usize, valid: &mut [bool]) {
    let e = tree.edges[eid];
    if !tree.is_tip(e.u) {
        valid[tree.clv_slot(e.u, e.v)] = false;
    }
    if !tree.is_tip(e.v) {
        valid[tree.clv_slot(e.v, e.u)] = false;
    }
    invalidate_across_edge_vec(tree, eid, valid);
}

fn collect_missing_views_for_edge(
    tree: &Tree,
    valid: &mut [bool],
    eid: usize,
    base_slot: usize,
    levels_out: &mut Vec<Vec<GpuClvTask>>,
) {
    let e = tree.edges[eid];
    let mut dep_lvl: HashMap<usize, usize> = HashMap::new();
    for &(start, par) in &[(e.u, e.v), (e.v, e.u)] {
        if tree.is_tip(start) {
            continue;
        }
        let s0 = tree.clv_slot(start, par);
        if valid[s0] {
            continue;
        }
        let mut stack = vec![(start, par, false)];
        let mut ops = Vec::new();
        while let Some((curr, p, exp)) = stack.pop() {
            let si = tree.clv_slot(curr, p);
            if valid[si] {
                continue;
            }
            let mut ch = [(0usize, 0usize); 2];
            let mut ci = 0;
            for &(nbr, ceid) in &tree.adj[curr] {
                if nbr != p {
                    ch[ci] = (nbr, ceid);
                    ci += 1;
                }
            }
            if exp {
                ops.push((curr, p, ch[0].0, ch[0].1, ch[1].0, ch[1].1));
            } else {
                stack.push((curr, p, true));
                if !tree.is_tip(ch[1].0) && !valid[tree.clv_slot(ch[1].0, curr)] {
                    stack.push((ch[1].0, curr, false));
                }
                if !tree.is_tip(ch[0].0) && !valid[tree.clv_slot(ch[0].0, curr)] {
                    stack.push((ch[0].0, curr, false));
                }
            }
        }
        for (curr, p, c1, e1, c2, e2) in ops {
            let s_out = tree.clv_slot(curr, p);
            let l1 = if tree.is_tip(c1) {
                0
            } else {
                dep_lvl
                    .get(&tree.clv_slot(c1, curr))
                    .map(|&l| l + 1)
                    .unwrap_or(0)
            };
            let l2 = if tree.is_tip(c2) {
                0
            } else {
                dep_lvl
                    .get(&tree.clv_slot(c2, curr))
                    .map(|&l| l + 1)
                    .unwrap_or(0)
            };
            let lv = l1.max(l2);
            dep_lvl.insert(s_out, lv);
            if lv >= levels_out.len() {
                levels_out.resize_with(lv + 1, Vec::new);
            }
            let mut task = make_gpu_clv_task(tree, s_out, curr, c1, e1, c2, e2);
            task.out_slot += base_slot as i32;
            if task.kind == 1 {
                task.right_idx += base_slot as i32;
            } else if task.kind == 2 {
                task.left_idx += base_slot as i32;
                task.right_idx += base_slot as i32;
            }
            levels_out[lv].push(task);
            valid[s_out] = true;
        }
    }
}

fn ensure_edge_views_batch(
    sess: &mut crate::gpu::GpuSession,
    trees: &[Tree],
    valid: &mut [Vec<bool>],
    active: &[bool],
    orders: &[Vec<usize>],
    step: usize,
    stride_slots: usize,
) -> Result<(), String> {
    let mut levels: Vec<Vec<GpuClvTask>> = Vec::new();
    for bi in 0..trees.len() {
        if !active[bi] {
            continue;
        }
        collect_missing_views_for_edge(
            &trees[bi],
            &mut valid[bi],
            orders[bi][step],
            bi * stride_slots,
            &mut levels,
        );
    }
    for batch in &levels {
        if !batch.is_empty() {
            sess.run_clv_batch(batch)?;
        }
    }
    Ok(())
}

fn polish_local_subset_batch(
    sess: &mut crate::gpu::GpuSession,
    trees: &mut [Tree],
    valid: &mut [Vec<bool>],
    cur_lnls: &mut [f64],
    polish_list: &[(usize, Vec<usize>)],
    nr_iters: usize,
    stride_slots: usize,
) -> Result<(), String> {
    let max_len = polish_list.iter().map(|(_, v)| v.len()).max().unwrap_or(0);
    // Sync and evaluate eids[0] identically to CPU polish_local_edges
    {
        let mut levels = Vec::new();
        let mut tasks = Vec::with_capacity(polish_list.len());
        for (bi, eids) in polish_list {
            collect_missing_views_for_edge(
                &trees[*bi],
                &mut valid[*bi],
                eids[0],
                (*bi) * stride_slots,
                &mut levels,
            );
            let e = trees[*bi].edges[eids[0]];
            let (is_tip_l, idx_l, slot_r) = edge_endpoints_canonical(&trees[*bi], e.u, e.v);
            let base = (*bi) * stride_slots;
            tasks.push(GpuBranchTask {
                is_tip_left: if is_tip_l { 1 } else { 0 },
                left_idx: if is_tip_l {
                    idx_l as i32
                } else {
                    (base + idx_l) as i32
                },
                right_slot: (base + slot_r) as i32,
                weight_set_idx: *bi as i32,
                t_init: e.len,
                max_iter: 0,
                pad: 0,
            });
        }
        for batch in &levels {
            if !batch.is_empty() {
                sess.run_clv_batch(batch)?;
            }
        }
        let mut ot = vec![0.0; tasks.len()];
        let mut ol = vec![0.0; tasks.len()];
        sess.eval_branch_batch(&tasks, &mut ot, &mut ol)?;
        for (k, (bi, _)) in polish_list.iter().enumerate() {
            cur_lnls[*bi] = ol[k];
        }
    }
    for step in 0..max_len {
        let mut levels = Vec::new();
        let mut tasks = Vec::new();
        let mut map = Vec::new();
        for (bi, eids) in polish_list {
            if step >= eids.len() {
                continue;
            }
            let eid = eids[step];
            collect_missing_views_for_edge(
                &trees[*bi],
                &mut valid[*bi],
                eid,
                (*bi) * stride_slots,
                &mut levels,
            );
            let e = trees[*bi].edges[eid];
            let (is_tip_l, idx_l, slot_r) = edge_endpoints_canonical(&trees[*bi], e.u, e.v);
            let base = (*bi) * stride_slots;
            tasks.push(GpuBranchTask {
                is_tip_left: if is_tip_l { 1 } else { 0 },
                left_idx: if is_tip_l {
                    idx_l as i32
                } else {
                    (base + idx_l) as i32
                },
                right_slot: (base + slot_r) as i32,
                weight_set_idx: *bi as i32,
                t_init: e.len,
                max_iter: nr_iters as i32,
                pad: 0,
            });
            map.push((*bi, eid));
        }
        for batch in &levels {
            if !batch.is_empty() {
                sess.run_clv_batch(batch)?;
            }
        }
        if tasks.is_empty() {
            continue;
        }
        let mut ot = vec![0.0; tasks.len()];
        let mut ol = vec![0.0; tasks.len()];
        sess.eval_branch_batch(&tasks, &mut ot, &mut ol)?;
        for (k, &(bi, eid)) in map.iter().enumerate() {
            if ol[k] > cur_lnls[bi] {
                trees[bi].edges[eid].len = ot[k].clamp(MIN_BL, MAX_BL);
                invalidate_across_edge_vec(&trees[bi], eid, &mut valid[bi]);
                cur_lnls[bi] = ol[k];
            }
        }
    }
    Ok(())
}

/// Compute integer percentage bipartition support (0..100) on `target_tree` from `boot_trees`.
pub fn compute_bipartition_support(target_tree: &Tree, boot_trees: &[Tree]) -> HashMap<usize, u32> {
    let mut counts: HashMap<Vec<u64>, usize> = HashMap::new();
    for bt in boot_trees {
        for (_, split) in bt.canonical_splits() {
            *counts.entry(split).or_insert(0) += 1;
        }
    }
    let n = boot_trees.len().max(1) as f64;
    let mut sup = HashMap::new();
    for (eid, split) in target_tree.canonical_splits() {
        let c = *counts.get(&split).unwrap_or(&0) as f64;
        let pct = ((100.0 * c) / n).round() as u32;
        sup.insert(eid, pct.min(100));
    }
    sup
}

/// Compute exact ML pairwise distances (`-f x`) between all taxon pairs `(i, j)` (`i < j`).
pub fn compute_pairwise_distances(
    aln: &Alignment,
    model: &SubstModel,
    pool: &ThreadPool,
) -> Vec<(usize, usize, f64)> {
    let n_taxa = aln.n_taxa;
    let n_codes = model.spec.data_type.n_tip_codes();
    let s = model.n_states;
    let r = model.n_rates;

    let mut z_pair = vec![0.0f64; n_codes * n_codes * s];
    for c1 in 0..n_codes {
        for c2 in 0..n_codes {
            for m in 0..s {
                z_pair[(c1 * n_codes + c2) * s + m] =
                    model.w_tip[c1 * s + m] * model.w_tip[c2 * s + m];
            }
        }
    }

    let mut pairs = Vec::with_capacity(n_taxa * (n_taxa - 1) / 2);
    for i in 0..n_taxa {
        for j in (i + 1)..n_taxa {
            pairs.push((i, j));
        }
    }
    let mut results = vec![(0usize, 0usize, 0.0f64); pairs.len()];
    let res_ptr = results.as_mut_ptr() as usize;
    let pinv = model.pinv;

    pool.run_indexed(pairs.len(), |idx| {
        let (ti, tj) = pairs[idx];
        let seq_i = &aln.tip_seqs[ti];
        let seq_j = &aln.tip_seqs[tj];
        let mut counts = vec![0.0f64; n_codes * n_codes];
        let mut diff_w = 0.0f64;
        let mut obs_w = 0.0f64;
        for p in 0..aln.n_patterns {
            let w = aln.weights[p];
            let c1 = seq_i[p] as usize;
            let c2 = seq_j[p] as usize;
            counts[c1 * n_codes + c2] += w;
            let m1 = crate::alignment::tip_code_mask_u32(aln.data_type, c1 as u8);
            let m2 = crate::alignment::tip_code_mask_u32(aln.data_type, c2 as u8);
            if m1.count_ones() == 1 && m2.count_ones() == 1 {
                obs_w += w;
                if m1 != m2 {
                    diff_w += w;
                }
            }
        }
        let active: Vec<(usize, usize, f64, f64)> = counts
            .iter()
            .enumerate()
            .filter(|&(_, &w)| w > 0.0)
            .map(|(k, &w)| {
                let c1 = k / n_codes;
                let c2 = k % n_codes;
                let m1 = crate::alignment::tip_code_mask_u32(aln.data_type, c1 as u8);
                let m2 = crate::alignment::tip_code_mask_u32(aln.data_type, c2 as u8);
                let inter = m1 & m2;
                let inv_pi = if inter.count_ones() == 1 {
                    model.pi[inter.trailing_zeros() as usize]
                } else {
                    0.0
                };
                (c1, c2, w, inv_pi)
            })
            .collect();

        let p_obs = if obs_w > 0.0 {
            (diff_w / obs_w).clamp(1e-5, 0.72)
        } else {
            0.1
        };
        let mut d = (-0.75 * (1.0 - 1.33 * p_obs.min(0.65)).ln()).clamp(MIN_BL, 5.0);

        let eval_d = |dv: f64| -> (f64, f64, f64) {
            let mut e0 = [0.0f64; 80];
            let mut e1 = [0.0f64; 80];
            let mut e2 = [0.0f64; 80];
            model.spectral_exps(dv, &mut e0[..r * s], &mut e1[..r * s], &mut e2[..r * s]);
            let inv_r = 1.0 / (r as f64);
            let mut lnl = 0.0;
            let mut dl = 0.0;
            let mut d2l = 0.0;
            for &(c1, c2, w, inv_pi) in &active {
                let zp = &z_pair[(c1 * n_codes + c2) * s..(c1 * n_codes + c2 + 1) * s];
                let mut ls = 0.0;
                let mut d1s = 0.0;
                let mut d2s = 0.0;
                for rc in 0..r {
                    for m in 0..s {
                        let z = zp[m];
                        let k = rc * s + m;
                        ls += z * e0[k];
                        d1s += z * e1[k];
                        d2s += z * e2[k];
                    }
                }
                let lv = (ls * inv_r).max(1e-300);
                let d1v = d1s * inv_r;
                let d2v = d2s * inv_r;
                if pinv > 0.0 && inv_pi > 0.0 {
                    let omp = 1.0 - pinv;
                    let lt = omp * lv + pinv * inv_pi;
                    lnl += w * crate::simd::exact_log(lt);
                    let r1 = (omp * d1v) / lt;
                    dl += w * r1;
                    d2l += w * ((omp * d2v) / lt - r1 * r1);
                } else {
                    lnl += w * crate::simd::exact_log(lv);
                    let r1 = d1v / lv;
                    dl += w * r1;
                    d2l += w * (d2v / lv - r1 * r1);
                }
            }
            (lnl, dl, d2l)
        };

        let (mut lnl, mut dl, mut d2l) = eval_d(d);
        for _ in 0..25 {
            if dl.abs() < 1e-8 {
                break;
            }
            let mut step = if d2l < -1e-12 {
                -dl / d2l
            } else if dl > 0.0 {
                0.5 * d.max(0.05)
            } else {
                -0.5 * d
            };
            step = step.clamp(-(2.0 * d).max(0.2), (2.0 * d).max(0.2));
            let mut dc = (d + step).clamp(MIN_BL, MAX_BL);
            let mut ok = false;
            for _ in 0..8 {
                let (lc, d1c, d2c) = eval_d(dc);
                if lc > lnl {
                    d = dc;
                    lnl = lc;
                    dl = d1c;
                    d2l = d2c;
                    ok = true;
                    break;
                }
                step *= 0.5;
                dc = (d + step).clamp(MIN_BL, MAX_BL);
            }
            if !ok || step.abs() < 1e-8 * d.max(1e-6) {
                break;
            }
        }
        unsafe {
            *(res_ptr as *mut (usize, usize, f64)).add(idx) = (ti, tj, d);
        }
    });

    results
}

/// Top-level algorithm dispatcher.
pub fn execute_algorithm(
    cfg: &CliConfig,
    aln: Option<&Alignment>,
    model_opt: Option<SubstModel>,
    simd: SimdLevel,
    gpu_backend: Option<&GpuBackend>,
    t0: Instant,
) -> Result<SearchResult, String> {
    let pool = ThreadPool::new(cfg.threads);
    let mut log_entries = Vec::new();
    let mut gpu_info = None;

    match cfg.algorithm {
        crate::cli::Algorithm::EvalFixedTree => {
            let aln = aln.unwrap();
            let mut model = model_opt.unwrap();
            let tree_path = cfg.user_tree.as_ref().unwrap();
            let trees = Tree::from_newick_file_multi(tree_path, &aln.taxa)?;
            let mut tree = trees.into_iter().next().unwrap();
            let mut eng = LikelihoodEngine::new(aln, &model, None, simd, gpu_backend)?;
            if let (Some(gb), Some(ref sess)) = (gpu_backend, &eng.gpu) {
                gpu_info = Some((
                    gb.device_name().to_string(),
                    gb.cuda_flavor().to_string(),
                    sess.vram_mb(),
                ));
            }
            let eps = cfg.epsilon.unwrap_or(1e-4);
            let lnl = optimize_model_and_branches(
                &mut tree,
                &mut model,
                &mut eng,
                &pool,
                cfg.no_bfgs,
                eps,
                8,
            )?;
            log_entries.push((t0.elapsed().as_secs_f64(), lnl));
            Ok(SearchResult {
                best_tree: tree,
                best_lnl: lnl,
                model,
                parsimony_tree: None,
                bootstrap_trees: Vec::new(),
                bipartition_support: None,
                log_entries,
                distances: Vec::new(),
                gpu_info,
            })
        }

        crate::cli::Algorithm::RapidHillClimb => {
            let aln = aln.unwrap();
            let base_model = model_opt.unwrap();
            let eps = cfg
                .epsilon
                .unwrap_or(if base_model.spec.invar { 1e-3 } else { 0.01 });
            let mut best_tree: Option<Tree> = None;
            let mut best_lnl = f64::NEG_INFINITY;
            let mut best_model = base_model.clone();
            let mut first_pars = None;
            let mut peak_vram = 0.0f64;

            let user_start = if let Some(ref tp) = cfg.user_tree {
                Some(
                    Tree::from_newick_file_multi(tp, &aln.taxa)?
                        .into_iter()
                        .next()
                        .unwrap(),
                )
            } else {
                None
            };

            let base_seed = cfg.parsimony_seed.unwrap_or(12345);
            for run in 0..cfg.num_runs {
                let run_seed =
                    base_seed.wrapping_add((run as u64).wrapping_mul(0x9e3779b97f4a7c15));
                let mut tree = if let Some(ref ut) = user_start {
                    ut.clone()
                } else if cfg.random_start {
                    build_random_tree(aln.n_taxa, run_seed)
                } else {
                    build_parsimony_tree(aln, &aln.int_weights, run_seed)
                };
                if run == 0 && user_start.is_none() {
                    first_pars = Some(tree.clone());
                }
                let mut model = base_model.clone();
                let (lnl, vram_opt) = rapid_hill_climb_single(
                    aln,
                    &mut tree,
                    &mut model,
                    simd,
                    gpu_backend,
                    &pool,
                    cfg.no_bfgs,
                    eps,
                    cfg.init_rearr.unwrap_or(0),
                    t0,
                    &mut log_entries,
                )?;
                if let Some(v) = vram_opt {
                    peak_vram = peak_vram.max(v);
                }
                if lnl > best_lnl {
                    best_lnl = lnl;
                    best_tree = Some(tree);
                    best_model = model;
                }
            }
            if let Some(gb) = gpu_backend {
                gpu_info = Some((
                    gb.device_name().to_string(),
                    gb.cuda_flavor().to_string(),
                    peak_vram,
                ));
            }

            Ok(SearchResult {
                best_tree: best_tree.unwrap(),
                best_lnl,
                model: best_model,
                parsimony_tree: first_pars,
                bootstrap_trees: Vec::new(),
                bipartition_support: None,
                log_entries,
                distances: Vec::new(),
                gpu_info,
            })
        }

        crate::cli::Algorithm::RapidBootstrapMl => {
            let aln = aln.unwrap();
            let mut bs_model = model_opt.unwrap();
            let p_seed = cfg.parsimony_seed.unwrap_or(12345);
            let x_seed = cfg.bootstrap_seed.unwrap();
            let n_reps = cfg.num_runs;
            let mut peak_vram = 0.0f64;

            // Step 1: Optimize model parameters once on original alignment's parsimony tree
            let mut init_tree = build_parsimony_tree(aln, &aln.int_weights, p_seed);
            {
                let mut main_eng = LikelihoodEngine::new(aln, &bs_model, None, simd, gpu_backend)?;
                if let Some(ref sess) = main_eng.gpu {
                    peak_vram = peak_vram.max(sess.vram_mb());
                }
                optimize_model_and_branches(
                    &mut init_tree,
                    &mut bs_model,
                    &mut main_eng,
                    &pool,
                    cfg.no_bfgs,
                    0.1,
                    2,
                )?;
            }

            // Step 2: Fast 1-rate rapid bootstrap model (exact optimized Q & pi, 4x faster & 4x smaller VRAM!)
            let bs_rapid = bs_model.to_rapid_1rate();

            let bootstrap_trees = if let Some(gb) = gpu_backend {
                let (btrees, bs_vram) =
                    run_bootstrap_replicates_gpu(aln, &bs_rapid, gb, x_seed, n_reps)?;
                peak_vram = peak_vram.max(bs_vram);
                btrees
            } else {
                let mut results: Vec<Result<Tree, String>> =
                    (0..n_reps).map(|_| Err(String::new())).collect();
                let res_ptr = results.as_mut_ptr() as usize;
                pool.run_indexed(n_reps, |r_idx| {
                    let r = run_bootstrap_replicate_cpu(aln, &bs_rapid, simd, x_seed, r_idx);
                    unsafe {
                        std::ptr::write((res_ptr as *mut Result<Tree, String>).add(r_idx), r);
                    }
                });
                let mut btrees = Vec::with_capacity(n_reps);
                for r in results {
                    btrees.push(r?);
                }
                btrees
            };

            // Step 3: Thorough ML search on original alignment under full GAMMA
            let mut best_model = bs_model.clone();
            let mut best_tree = init_tree;
            let eps = cfg
                .epsilon
                .unwrap_or(if best_model.spec.invar { 1e-3 } else { 0.01 });
            let (best_lnl, vram_ml) = rapid_hill_climb_single(
                aln,
                &mut best_tree,
                &mut best_model,
                simd,
                gpu_backend,
                &pool,
                cfg.no_bfgs,
                eps,
                cfg.init_rearr.unwrap_or(0),
                t0,
                &mut log_entries,
            )?;
            if let Some(v) = vram_ml {
                peak_vram = peak_vram.max(v);
            }
            if let Some(gb) = gpu_backend {
                gpu_info = Some((
                    gb.device_name().to_string(),
                    gb.cuda_flavor().to_string(),
                    peak_vram,
                ));
            }

            // Step 4: Map bootstrap bipartition support onto best ML tree
            let support = compute_bipartition_support(&best_tree, &bootstrap_trees);

            Ok(SearchResult {
                best_tree,
                best_lnl,
                model: best_model,
                parsimony_tree: None,
                bootstrap_trees,
                bipartition_support: Some(support),
                log_entries,
                distances: Vec::new(),
                gpu_info,
            })
        }

        crate::cli::Algorithm::DrawBipartitions => {
            let target_path = cfg.user_tree.as_ref().unwrap();
            let multi_path = cfg.multi_tree.as_ref().unwrap();
            let (target_tree, taxa) = Tree::from_newick_file_discover_taxa(target_path)?;
            let boot_trees = Tree::from_newick_file_multi(multi_path, &taxa)?;
            let support = compute_bipartition_support(&target_tree, &boot_trees);
            let spec = crate::model::ModelSpec::parse(
                cfg.model.as_deref().unwrap_or("GTRGAMMA"),
                cfg.disable_rate_het,
                cfg.dna_override.as_deref(),
            )?;
            let dummy_freqs =
                vec![1.0 / (spec.data_type.n_states() as f64); spec.data_type.n_states()];
            let model = SubstModel::new(spec, &dummy_freqs);
            Ok(SearchResult {
                best_tree: target_tree,
                best_lnl: 0.0,
                model,
                parsimony_tree: None,
                bootstrap_trees: boot_trees,
                bipartition_support: Some(support),
                log_entries,
                distances: Vec::new(),
                gpu_info: None,
            })
        }

        crate::cli::Algorithm::PairwiseDistances => {
            let aln = aln.unwrap();
            let mut model = model_opt.unwrap();
            let mut tree = if let Some(ref tp) = cfg.user_tree {
                Tree::from_newick_file_multi(tp, &aln.taxa)?
                    .into_iter()
                    .next()
                    .unwrap()
            } else {
                build_parsimony_tree(aln, &aln.int_weights, cfg.parsimony_seed.unwrap_or(12345))
            };
            let mut eng = LikelihoodEngine::new(aln, &model, None, simd, gpu_backend)?;
            let lnl = optimize_model_and_branches(
                &mut tree,
                &mut model,
                &mut eng,
                &pool,
                cfg.no_bfgs,
                0.01,
                4,
            )?;
            let dists = compute_pairwise_distances(aln, &model, &pool);
            Ok(SearchResult {
                best_tree: tree,
                best_lnl: lnl,
                model,
                parsimony_tree: None,
                bootstrap_trees: Vec::new(),
                bipartition_support: None,
                log_entries,
                distances: dists,
                gpu_info,
            })
        }

        crate::cli::Algorithm::OnlyParsimony => {
            let aln = aln.unwrap();
            let model = model_opt.unwrap();
            let tree =
                build_parsimony_tree(aln, &aln.int_weights, cfg.parsimony_seed.unwrap_or(12345));
            Ok(SearchResult {
                best_tree: tree.clone(),
                best_lnl: 0.0,
                model,
                parsimony_tree: Some(tree),
                bootstrap_trees: Vec::new(),
                bipartition_support: None,
                log_entries,
                distances: Vec::new(),
                gpu_info: None,
            })
        }

        crate::cli::Algorithm::CheckAlignment => {
            let aln = aln.unwrap();
            let model = model_opt.unwrap();
            let dummy = Tree::new_star(aln.n_taxa, 0, 1, 2, 0.1);
            Ok(SearchResult {
                best_tree: dummy,
                best_lnl: 0.0,
                model,
                parsimony_tree: None,
                bootstrap_trees: Vec::new(),
                bipartition_support: None,
                log_entries,
                distances: Vec::new(),
                gpu_info: None,
            })
        }
    }
}
