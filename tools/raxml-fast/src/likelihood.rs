//! Exact Felsenstein pruning, directional CLVs, spectral branch Newton-Raphson derivatives,
//! and bit-exact CPU (scalar/AVX2/AVX-512, 1t/Nt) + optional GPU offload engine.

use std::cell::RefCell;

use crate::alignment::Alignment;
use crate::gpu::{
    GpuBackend, GpuBranchTask, GpuClvTask, GpuQsTask, GpuSession, GpuSprCand, GpuSprScreenTask,
};
use crate::model::SubstModel;
use crate::pool::ThreadPool;
use crate::simd::{self, SimdLevel};
use crate::tree::{Tree, MAX_BL, MIN_BL};

pub const CHUNK_SIZE: usize = 64;

/// Reusable per-thread workspace eliminating hot-loop heap allocations across CLV, NNI, and SPR paths.
#[derive(Default)]
pub(crate) struct WorkerScratch {
    pub p1: Vec<f64>,
    pub p2: Vec<f64>,
    pub tbl1: Vec<f64>,
    pub tbl2: Vec<f64>,
    pub mid_clv: Vec<f64>,
    pub mid_sc: Vec<i32>,
    pub z_loc: Vec<f64>,
    pub zs_loc: Vec<i32>,
    pub c_lnl: Vec<f64>,
    pub c_dl: Vec<f64>,
    pub c_d2l: Vec<f64>,
}

impl WorkerScratch {
    #[inline]
    pub fn ensure_len_f64(v: &mut Vec<f64>, len: usize) {
        if v.len() < len {
            v.resize(len, 0.0);
        }
    }

    #[inline]
    pub fn ensure_len_i32(v: &mut Vec<i32>, len: usize) {
        if v.len() < len {
            v.resize(len, 0);
        }
    }
}

thread_local! {
    static WORKER_SCRATCH: RefCell<WorkerScratch> = RefCell::new(WorkerScratch::default());
}

#[inline]
pub(crate) fn with_worker_scratch<R, F: FnOnce(&mut WorkerScratch) -> R>(f: F) -> R {
    WORKER_SCRATCH.with(|cell| {
        let mut ws = cell.borrow_mut();
        f(&mut ws)
    })
}

/// Holds pre-allocated directional CLVs (`3*(N-2)` slots + 1 scratch slot) and spectral workspace
/// for a single tree evaluation on CPU, with optional GPU mirror session.
pub struct LikelihoodEngine<'a> {
    pub aln: &'a Alignment,
    pub simd: SimdLevel,
    pub n_states: usize,
    pub n_rates: usize,
    pub n_patterns: usize,
    pub stride: usize,
    pub n_chunks: usize,
    pub weights: Vec<f64>,
    pub invar_pi: Vec<f64>,
    /// Directional CLVs: `clvs[slot]` has length `R * S * stride`
    pub clvs: Vec<Vec<f64>>,
    pub scales: Vec<Vec<i32>>,
    pub valid: Vec<bool>,
    /// Scratch CLV for SPR midpoint evaluation (1 extra slot)
    pub scratch_clv: Vec<f64>,
    pub scratch_scale: Vec<i32>,
    /// Scratch spectral product Z (`R * S * stride`) and scale (`stride`)
    pub z_buf: Vec<f64>,
    pub z_scale: Vec<i32>,
    /// Chunk reduction buffers (length `n_chunks`)
    pub chunk_lnl: Vec<f64>,
    pub chunk_dl: Vec<f64>,
    pub chunk_d2l: Vec<f64>,
    /// Optional GPU session (None in default `--device cpu` mode!)
    pub gpu: Option<GpuSession>,
}

impl<'a> LikelihoodEngine<'a> {
    pub fn new(
        aln: &'a Alignment,
        model: &SubstModel,
        weights: Option<&[f64]>,
        simd: SimdLevel,
        gpu_backend: Option<&GpuBackend>,
    ) -> Result<Self, String> {
        let s = model.n_states;
        let r = model.n_rates;
        let n_patterns = aln.n_patterns;
        let stride = aln.stride;
        let n_chunks = (n_patterns + CHUNK_SIZE - 1) / CHUNK_SIZE;
        let n_slots = (aln.n_taxa - 2) * 3;
        let clv_len = r * s * stride;

        let w_vec = match weights {
            Some(w) => {
                let mut v = vec![0.0f64; stride];
                v[..n_patterns].copy_from_slice(&w[..n_patterns]);
                v
            }
            None => aln.weights.clone(),
        };
        let invar_pi = aln.invar_pi_vec(&model.pi);

        let gpu = if let Some(gb) = gpu_backend {
            let mut sess = gb.create_session(
                s,
                r,
                aln.n_taxa,
                n_patterns,
                stride,
                n_slots + 2, // +2 scratch slots
                1,
                &aln.tip_seqs_flat,
                &w_vec,
                &invar_pi,
            )?;
            sess.set_model(
                &model.u_mat,
                &model.u_inv,
                &model.w_mat,
                &model.w_tip,
                &model.pi,
                &model.eigenvals,
                &model.rates,
                model.pinv,
                &invar_pi,
            )?;
            Some(sess)
        } else {
            None
        };

        Ok(Self {
            aln,
            simd,
            n_states: s,
            n_rates: r,
            n_patterns,
            stride,
            n_chunks,
            weights: w_vec,
            invar_pi,
            clvs: if gpu.is_some() {
                Vec::new()
            } else {
                // Allocate n_slots + 2 scratch slots (S0 = n_slots, S1 = n_slots+1 for zero-invalidation NNI!)
                vec![vec![0.0f64; clv_len]; n_slots + 2]
            },
            scales: if gpu.is_some() {
                Vec::new()
            } else {
                vec![vec![0i32; stride]; n_slots + 2]
            },
            valid: vec![false; n_slots],
            scratch_clv: if gpu.is_some() {
                Vec::new()
            } else {
                vec![0.0f64; clv_len]
            },
            scratch_scale: if gpu.is_some() {
                Vec::new()
            } else {
                vec![0i32; stride]
            },
            z_buf: if gpu.is_some() {
                Vec::new()
            } else {
                vec![0.0f64; clv_len]
            },
            z_scale: if gpu.is_some() {
                Vec::new()
            } else {
                vec![0i32; stride]
            },
            chunk_lnl: vec![0.0f64; n_chunks],
            chunk_dl: vec![0.0f64; n_chunks],
            chunk_d2l: vec![0.0f64; n_chunks],
            gpu,
        })
    }

    pub fn invalidate_all(&mut self) {
        self.valid.fill(false);
    }

    pub fn sync_model(&mut self, model: &SubstModel) -> Result<(), String> {
        self.invar_pi = self.aln.invar_pi_vec(&model.pi);
        self.invalidate_all();
        if let Some(ref mut sess) = self.gpu {
            sess.set_model(
                &model.u_mat,
                &model.u_inv,
                &model.w_mat,
                &model.w_tip,
                &model.pi,
                &model.eigenvals,
                &model.rates,
                model.pinv,
                &self.invar_pi,
            )?;
        }
        Ok(())
    }

    /// Invalidate all directional CLV views that depend on edge `eid` (including endpoints' own views when topology swapped).
    pub fn invalidate_across_edge(&mut self, tree: &Tree, eid: usize) {
        let e = tree.edges[eid];
        self.invalidate_subtree_outward(tree, e.u, e.v);
        self.invalidate_subtree_outward(tree, e.v, e.u);
    }

    pub fn invalidate_nni_edge(&mut self, tree: &Tree, eid: usize) {
        let e = tree.edges[eid];
        if !tree.is_tip(e.u) {
            self.valid[tree.clv_slot(e.u, e.v)] = false;
        }
        if !tree.is_tip(e.v) {
            self.valid[tree.clv_slot(e.v, e.u)] = false;
        }
        self.invalidate_across_edge(tree, eid);
    }

    fn invalidate_subtree_outward(&mut self, tree: &Tree, node: usize, from: usize) {
        if tree.is_tip(node) {
            return;
        }
        for &(nbr, _) in &tree.adj[node] {
            if nbr == from {
                continue;
            }
            let slot = tree.clv_slot(node, nbr);
            if self.valid[slot] {
                self.valid[slot] = false;
                self.invalidate_subtree_outward(tree, nbr, node);
            }
        }
    }

    /// Ensure the directional CLV for `node` looking away from `parent` is valid (postorder).
    pub fn ensure_view(
        &mut self,
        tree: &Tree,
        model: &SubstModel,
        pool: &ThreadPool,
        node: usize,
        parent: usize,
    ) -> Result<(), String> {
        if tree.is_tip(node) {
            return Ok(());
        }
        let slot = tree.clv_slot(node, parent);
        if self.valid[slot] {
            return Ok(());
        }

        // Collect all invalid views in postorder (or level-by-level for GPU!)
        let mut stack: Vec<(usize, usize, bool)> = vec![(node, parent, false)];
        let mut ops: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::new();
        while let Some((curr, par, expanded)) = stack.pop() {
            let s_idx = tree.clv_slot(curr, par);
            if self.valid[s_idx] {
                continue;
            }
            let mut ch = [(0usize, 0usize); 2];
            let mut ci = 0;
            for &(nbr, eid) in &tree.adj[curr] {
                if nbr != par {
                    ch[ci] = (nbr, eid);
                    ci += 1;
                }
            }
            if expanded {
                ops.push((curr, par, ch[0].0, ch[0].1, ch[1].0, ch[1].1));
            } else {
                stack.push((curr, par, true));
                if !tree.is_tip(ch[1].0) && !self.valid[tree.clv_slot(ch[1].0, curr)] {
                    stack.push((ch[1].0, curr, false));
                }
                if !tree.is_tip(ch[0].0) && !self.valid[tree.clv_slot(ch[0].0, curr)] {
                    stack.push((ch[0].0, curr, false));
                }
            }
        }

        if ops.is_empty() {
            return Ok(());
        }

        if self.gpu.is_some() {
            // Group ops into dependency levels so GPU executes each level in 1 batched launch!
            let mut dep_lvl: std::collections::HashMap<usize, usize> =
                std::collections::HashMap::with_capacity(ops.len());
            let mut levels: Vec<Vec<GpuClvTask>> = Vec::new();
            for &(curr, par, c1, e1, c2, e2) in &ops {
                let s_out = tree.clv_slot(curr, par);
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
                if lv >= levels.len() {
                    levels.resize_with(lv + 1, Vec::new);
                }
                levels[lv].push(make_gpu_clv_task(tree, s_out, curr, c1, e1, c2, e2));
                self.valid[s_out] = true;
            }
            let sess = self.gpu.as_mut().unwrap();
            for batch in &levels {
                sess.run_clv_batch(batch)?;
            }
        } else if pool.num_threads() > 1 && ops.len() >= 4 {
            // Group ops into dependency levels and parallelize ACROSS independent nodes per level!
            let mut dep_lvl: std::collections::HashMap<usize, usize> =
                std::collections::HashMap::with_capacity(ops.len());
            let mut levels: Vec<Vec<(usize, usize, usize, usize, usize, usize)>> = Vec::new();
            for &(curr, par, c1, e1, c2, e2) in &ops {
                let s_out = tree.clv_slot(curr, par);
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
                if lv >= levels.len() {
                    levels.resize_with(lv + 1, Vec::new);
                }
                levels[lv].push((curr, par, c1, e1, c2, e2));
            }
            for lvl in &levels {
                self.compute_level_cpu(tree, model, pool, lvl);
                for &(curr, par, _, _, _, _) in lvl {
                    self.valid[tree.clv_slot(curr, par)] = true;
                }
            }
        } else {
            for &(curr, par, c1, e1, c2, e2) in &ops {
                let s_out = tree.clv_slot(curr, par);
                self.compute_clv_cpu(tree, model, pool, s_out, curr, c1, e1, c2, e2);
                self.valid[s_out] = true;
            }
        }
        Ok(())
    }

    /// Populate all `3*(N-2)` directional CLV views (used before NNI/SPR sweeps).
    pub fn compute_all_views(
        &mut self,
        tree: &Tree,
        model: &SubstModel,
        pool: &ThreadPool,
    ) -> Result<(), String> {
        let levels = tree.all_views_by_level();
        if self.gpu.is_some() {
            for lvl in &levels {
                let mut batch = Vec::with_capacity(lvl.len());
                for &(curr, par, c1, e1, c2, e2) in lvl {
                    let s_out = tree.clv_slot(curr, par);
                    if !self.valid[s_out] {
                        batch.push(make_gpu_clv_task(tree, s_out, curr, c1, e1, c2, e2));
                        self.valid[s_out] = true;
                    }
                }
                if !batch.is_empty() {
                    self.gpu.as_mut().unwrap().run_clv_batch(&batch)?;
                }
            }
        } else {
            for lvl in &levels {
                let todo: Vec<(usize, usize, usize, usize, usize, usize)> = lvl
                    .iter()
                    .copied()
                    .filter(|&(curr, par, _, _, _, _)| !self.valid[tree.clv_slot(curr, par)])
                    .collect();
                if todo.is_empty() {
                    continue;
                }
                self.compute_level_cpu(tree, model, pool, &todo);
                for &(curr, par, _, _, _, _) in &todo {
                    self.valid[tree.clv_slot(curr, par)] = true;
                }
            }
        }
        Ok(())
    }

    fn compute_level_cpu(
        &mut self,
        tree: &Tree,
        model: &SubstModel,
        pool: &ThreadPool,
        lvl: &[(usize, usize, usize, usize, usize, usize)],
    ) {
        if pool.num_threads() <= 1 || lvl.len() < 2 {
            for &(curr, par, c1, e1, c2, e2) in lvl {
                let s_out = tree.clv_slot(curr, par);
                self.compute_clv_cpu(tree, model, pool, s_out, curr, c1, e1, c2, e2);
            }
            return;
        }
        // All nodes in `lvl` write to disjoint `out_slot`s and read only already-valid slots!
        let s = self.n_states;
        let r = self.n_rates;
        let n_pat = self.n_patterns;
        let stride = self.stride;
        let simd_lvl = self.simd;
        let n_codes = model.spec.data_type.n_tip_codes();
        let clv_len = r * s * stride;
        let p_len = r * s * s;
        let tbl_len = n_codes * r * s;
        let clv_base = self.clvs.as_ptr() as usize;
        let sc_base = self.scales.as_ptr() as usize;
        let aln = self.aln;

        pool.run_indexed_min(lvl.len(), 1, |idx| {
            let (curr, par, c1, e1, c2, e2) = lvl[idx];
            let out_slot = tree.clv_slot(curr, par);
            let bl1 = tree.edges[e1].len;
            let bl2 = tree.edges[e2].len;
            let clvs_ref = unsafe { &*(clv_base as *const Vec<f64>) };
            let _ = clvs_ref;
            let out_clv = unsafe {
                let v = (clv_base as *const Vec<f64>).add(out_slot);
                std::slice::from_raw_parts_mut((*v).as_ptr() as *mut f64, clv_len)
            };
            let out_sc = unsafe {
                let v = (sc_base as *const Vec<i32>).add(out_slot);
                std::slice::from_raw_parts_mut((*v).as_ptr() as *mut i32, stride)
            };
            with_worker_scratch(|ws| {
                WorkerScratch::ensure_len_f64(&mut ws.p1, p_len);
                WorkerScratch::ensure_len_f64(&mut ws.p2, p_len);
                model.transition_matrices(bl1, &mut ws.p1[..p_len]);
                model.transition_matrices(bl2, &mut ws.p2[..p_len]);
                match (tree.is_tip(c1), tree.is_tip(c2)) {
                    (true, true) => {
                        WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                        WorkerScratch::ensure_len_f64(&mut ws.tbl2, tbl_len);
                        model.build_tip_table(&ws.p1[..p_len], &mut ws.tbl1[..tbl_len]);
                        model.build_tip_table(&ws.p2[..p_len], &mut ws.tbl2[..tbl_len]);
                        simd::clv_tt(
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
                            out_clv,
                            out_sc,
                        );
                    }
                    (true, false) => {
                        WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                        model.build_tip_table(&ws.p1[..p_len], &mut ws.tbl1[..tbl_len]);
                        let slot2 = tree.clv_slot(c2, curr);
                        let clv2 = unsafe {
                            let v = (clv_base as *const Vec<f64>).add(slot2);
                            std::slice::from_raw_parts((*v).as_ptr(), clv_len)
                        };
                        let sc2 = unsafe {
                            let v = (sc_base as *const Vec<i32>).add(slot2);
                            std::slice::from_raw_parts((*v).as_ptr(), stride)
                        };
                        simd::clv_ti(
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
                            out_clv,
                            out_sc,
                        );
                    }
                    (false, true) => {
                        WorkerScratch::ensure_len_f64(&mut ws.tbl2, tbl_len);
                        model.build_tip_table(&ws.p2[..p_len], &mut ws.tbl2[..tbl_len]);
                        let slot1 = tree.clv_slot(c1, curr);
                        let clv1 = unsafe {
                            let v = (clv_base as *const Vec<f64>).add(slot1);
                            std::slice::from_raw_parts((*v).as_ptr(), clv_len)
                        };
                        let sc1 = unsafe {
                            let v = (sc_base as *const Vec<i32>).add(slot1);
                            std::slice::from_raw_parts((*v).as_ptr(), stride)
                        };
                        simd::clv_ti(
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
                            out_clv,
                            out_sc,
                        );
                    }
                    (false, false) => {
                        let slot1 = tree.clv_slot(c1, curr);
                        let slot2 = tree.clv_slot(c2, curr);
                        let clv1 = unsafe {
                            let v = (clv_base as *const Vec<f64>).add(slot1);
                            std::slice::from_raw_parts((*v).as_ptr(), clv_len)
                        };
                        let sc1 = unsafe {
                            let v = (sc_base as *const Vec<i32>).add(slot1);
                            std::slice::from_raw_parts((*v).as_ptr(), stride)
                        };
                        let clv2 = unsafe {
                            let v = (clv_base as *const Vec<f64>).add(slot2);
                            std::slice::from_raw_parts((*v).as_ptr(), clv_len)
                        };
                        let sc2 = unsafe {
                            let v = (sc_base as *const Vec<i32>).add(slot2);
                            std::slice::from_raw_parts((*v).as_ptr(), stride)
                        };
                        simd::clv_ii(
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
                            out_clv,
                            out_sc,
                        );
                    }
                }
            });
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_clv_cpu(
        &mut self,
        tree: &Tree,
        model: &SubstModel,
        pool: &ThreadPool,
        out_slot: usize,
        curr: usize,
        c1: usize,
        e1: usize,
        c2: usize,
        e2: usize,
    ) {
        let s = self.n_states;
        let r = self.n_rates;
        let n_pat = self.n_patterns;
        let stride = self.stride;
        let simd_lvl = self.simd;

        let t1 = tree.is_tip(c1);
        let t2 = tree.is_tip(c2);
        let bl1 = tree.edges[e1].len;
        let bl2 = tree.edges[e2].len;

        let p_len = r * s * s;
        let tbl_len = model.spec.data_type.n_tip_codes() * r * s;
        let n_chunks = self.n_chunks;
        // Work-aware chunk threshold: avoid waking idle workers for small DNA/AA nodes
        let min_chunks_per_thread = if s <= 4 {
            (16 / r).max(4)
        } else {
            (4 / r).max(1)
        };

        // Disjoint raw pointers for `out_clv` and `out_scale` vs read-only child CLVs
        let out_clv_ptr = self.clvs[out_slot].as_mut_ptr() as usize;
        let out_sc_ptr = self.scales[out_slot].as_mut_ptr() as usize;
        let clv_len = r * s * stride;

        with_worker_scratch(|ws| {
            WorkerScratch::ensure_len_f64(&mut ws.p1, p_len);
            WorkerScratch::ensure_len_f64(&mut ws.p2, p_len);
            model.transition_matrices(bl1, &mut ws.p1[..p_len]);
            model.transition_matrices(bl2, &mut ws.p2[..p_len]);
            let p1 = &ws.p1[..p_len];
            let p2 = &ws.p2[..p_len];

            match (t1, t2) {
                (true, true) => {
                    WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                    WorkerScratch::ensure_len_f64(&mut ws.tbl2, tbl_len);
                    model.build_tip_table(p1, &mut ws.tbl1[..tbl_len]);
                    model.build_tip_table(p2, &mut ws.tbl2[..tbl_len]);
                    let tbl1 = &ws.tbl1[..tbl_len];
                    let tbl2 = &ws.tbl2[..tbl_len];
                    let tip1 = &self.aln.tip_seqs[c1];
                    let tip2 = &self.aln.tip_seqs[c2];
                    pool.run_indexed_min(n_chunks, min_chunks_per_thread, |c| {
                        let ps = c * CHUNK_SIZE;
                        let pe = (ps + CHUNK_SIZE).min(n_pat);
                        let out_clv = unsafe {
                            std::slice::from_raw_parts_mut(out_clv_ptr as *mut f64, clv_len)
                        };
                        let out_sc = unsafe {
                            std::slice::from_raw_parts_mut(out_sc_ptr as *mut i32, stride)
                        };
                        simd::clv_tt(
                            simd_lvl, s, r, ps, pe, stride, tip1, tip2, tbl1, tbl2, out_clv, out_sc,
                        );
                    });
                }
                (true, false) => {
                    WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                    model.build_tip_table(p1, &mut ws.tbl1[..tbl_len]);
                    let tbl1 = &ws.tbl1[..tbl_len];
                    let tip1 = &self.aln.tip_seqs[c1];
                    let slot2 = tree.clv_slot(c2, curr);
                    debug_assert_ne!(slot2, out_slot);
                    let clv2_ptr = self.clvs[slot2].as_ptr() as usize;
                    let sc2_ptr = self.scales[slot2].as_ptr() as usize;
                    pool.run_indexed_min(n_chunks, min_chunks_per_thread, |c| {
                        let ps = c * CHUNK_SIZE;
                        let pe = (ps + CHUNK_SIZE).min(n_pat);
                        let clv2 =
                            unsafe { std::slice::from_raw_parts(clv2_ptr as *const f64, clv_len) };
                        let sc2 =
                            unsafe { std::slice::from_raw_parts(sc2_ptr as *const i32, stride) };
                        let out_clv = unsafe {
                            std::slice::from_raw_parts_mut(out_clv_ptr as *mut f64, clv_len)
                        };
                        let out_sc = unsafe {
                            std::slice::from_raw_parts_mut(out_sc_ptr as *mut i32, stride)
                        };
                        simd::clv_ti(
                            simd_lvl, s, r, ps, pe, stride, tip1, tbl1, clv2, sc2, p2, out_clv,
                            out_sc,
                        );
                    });
                }
                (false, true) => {
                    WorkerScratch::ensure_len_f64(&mut ws.tbl2, tbl_len);
                    model.build_tip_table(p2, &mut ws.tbl2[..tbl_len]);
                    let tbl2 = &ws.tbl2[..tbl_len];
                    let tip2 = &self.aln.tip_seqs[c2];
                    let slot1 = tree.clv_slot(c1, curr);
                    debug_assert_ne!(slot1, out_slot);
                    let clv1_ptr = self.clvs[slot1].as_ptr() as usize;
                    let sc1_ptr = self.scales[slot1].as_ptr() as usize;
                    pool.run_indexed_min(n_chunks, min_chunks_per_thread, |c| {
                        let ps = c * CHUNK_SIZE;
                        let pe = (ps + CHUNK_SIZE).min(n_pat);
                        let clv1 =
                            unsafe { std::slice::from_raw_parts(clv1_ptr as *const f64, clv_len) };
                        let sc1 =
                            unsafe { std::slice::from_raw_parts(sc1_ptr as *const i32, stride) };
                        let out_clv = unsafe {
                            std::slice::from_raw_parts_mut(out_clv_ptr as *mut f64, clv_len)
                        };
                        let out_sc = unsafe {
                            std::slice::from_raw_parts_mut(out_sc_ptr as *mut i32, stride)
                        };
                        simd::clv_ti(
                            simd_lvl, s, r, ps, pe, stride, tip2, tbl2, clv1, sc1, p1, out_clv,
                            out_sc,
                        );
                    });
                }
                (false, false) => {
                    let slot1 = tree.clv_slot(c1, curr);
                    let slot2 = tree.clv_slot(c2, curr);
                    debug_assert_ne!(slot1, out_slot);
                    debug_assert_ne!(slot2, out_slot);
                    let clv1_ptr = self.clvs[slot1].as_ptr() as usize;
                    let sc1_ptr = self.scales[slot1].as_ptr() as usize;
                    let clv2_ptr = self.clvs[slot2].as_ptr() as usize;
                    let sc2_ptr = self.scales[slot2].as_ptr() as usize;
                    pool.run_indexed_min(n_chunks, min_chunks_per_thread, |c| {
                        let ps = c * CHUNK_SIZE;
                        let pe = (ps + CHUNK_SIZE).min(n_pat);
                        let clv1 =
                            unsafe { std::slice::from_raw_parts(clv1_ptr as *const f64, clv_len) };
                        let sc1 =
                            unsafe { std::slice::from_raw_parts(sc1_ptr as *const i32, stride) };
                        let clv2 =
                            unsafe { std::slice::from_raw_parts(clv2_ptr as *const f64, clv_len) };
                        let sc2 =
                            unsafe { std::slice::from_raw_parts(sc2_ptr as *const i32, stride) };
                        let out_clv = unsafe {
                            std::slice::from_raw_parts_mut(out_clv_ptr as *mut f64, clv_len)
                        };
                        let out_sc = unsafe {
                            std::slice::from_raw_parts_mut(out_sc_ptr as *mut i32, stride)
                        };
                        simd::clv_ii(
                            simd_lvl, s, r, ps, pe, stride, clv1, sc1, p1, clv2, sc2, p2, out_clv,
                            out_sc,
                        );
                    });
                }
            }
        });
    }

    /// Evaluate exact tree log-likelihood at edge `eid` (updating required directional views).
    pub fn tree_lnl(
        &mut self,
        tree: &Tree,
        model: &SubstModel,
        pool: &ThreadPool,
        eid: usize,
    ) -> Result<f64, String> {
        let e = tree.edges[eid];
        self.ensure_view(tree, model, pool, e.u, e.v)?;
        self.ensure_view(tree, model, pool, e.v, e.u)?;

        if self.gpu.is_some() {
            let (is_tip_l, idx_l, slot_r) = edge_endpoints_canonical(tree, e.u, e.v);
            let task = GpuBranchTask {
                is_tip_left: if is_tip_l { 1 } else { 0 },
                left_idx: idx_l as i32,
                right_slot: slot_r as i32,
                weight_set_idx: 0,
                t_init: e.len,
                max_iter: 0, // evaluate only
                pad: 0,
            };
            let mut out_t = [0.0f64; 1];
            let mut out_lnl = [0.0f64; 1];
            self.gpu
                .as_mut()
                .unwrap()
                .eval_branch_batch(&[task], &mut out_t, &mut out_lnl)?;
            return Ok(out_lnl[0]);
        }

        self.build_spectral_edge_cpu(tree, model, pool, e.u, e.v);
        let (lnl, _, _) = self.eval_spectral_cpu(model, pool, e.len, false);
        Ok(lnl)
    }

    /// Optimize branch length of edge `eid` via damped Newton-Raphson (identical algorithm on CPU & GPU!).
    /// Returns `(new_len, new_lnl)`. Does NOT mutate `tree.edges[eid].len` (caller applies and invalidates).
    pub fn optimize_edge(
        &mut self,
        tree: &Tree,
        model: &SubstModel,
        pool: &ThreadPool,
        eid: usize,
        max_iter: usize,
    ) -> Result<(f64, f64), String> {
        let e = tree.edges[eid];
        self.ensure_view(tree, model, pool, e.u, e.v)?;
        self.ensure_view(tree, model, pool, e.v, e.u)?;

        if self.gpu.is_some() {
            let (is_tip_l, idx_l, slot_r) = edge_endpoints_canonical(tree, e.u, e.v);
            let task = GpuBranchTask {
                is_tip_left: if is_tip_l { 1 } else { 0 },
                left_idx: idx_l as i32,
                right_slot: slot_r as i32,
                weight_set_idx: 0,
                t_init: e.len,
                max_iter: max_iter as i32,
                pad: 0,
            };
            let mut out_t = [0.0f64; 1];
            let mut out_lnl = [0.0f64; 1];
            self.gpu
                .as_mut()
                .unwrap()
                .eval_branch_batch(&[task], &mut out_t, &mut out_lnl)?;
            return Ok((out_t[0], out_lnl[0]));
        }

        self.build_spectral_edge_cpu(tree, model, pool, e.u, e.v);
        Ok(self.nr_optimize_spectral_cpu(model, pool, e.len, max_iter))
    }

    fn build_spectral_edge_cpu(
        &mut self,
        tree: &Tree,
        model: &SubstModel,
        pool: &ThreadPool,
        u: usize,
        v: usize,
    ) {
        let (is_tip_l, idx_l, slot_r) = edge_endpoints_canonical(tree, u, v);
        let s = self.n_states;
        let r = self.n_rates;
        let n_pat = self.n_patterns;
        let stride = self.stride;
        let simd_lvl = self.simd;
        let n_chunks = self.n_chunks;
        let clv_len = r * s * stride;
        let z_ptr = self.z_buf.as_mut_ptr() as usize;
        let zs_ptr = self.z_scale.as_mut_ptr() as usize;

        let min_chunks = if s <= 4 {
            (16 / r).max(4)
        } else {
            1
        };
        let use_mt = pool.num_threads() > 1 && n_chunks >= min_chunks;
        if is_tip_l {
            let tip = &self.aln.tip_seqs[idx_l];
            let clv_r = &self.clvs[slot_r];
            let sc_r = &self.scales[slot_r];
            if use_mt {
                pool.run_indexed_min(n_chunks, min_chunks, |c| {
                    let ps = c * CHUNK_SIZE;
                    let pe = (ps + CHUNK_SIZE).min(n_pat);
                    let out_z =
                        unsafe { std::slice::from_raw_parts_mut(z_ptr as *mut f64, clv_len) };
                    let out_sc =
                        unsafe { std::slice::from_raw_parts_mut(zs_ptr as *mut i32, stride) };
                    simd::spec_ti(
                        simd_lvl,
                        s,
                        r,
                        ps,
                        pe,
                        stride,
                        tip,
                        &model.w_tip,
                        clv_r,
                        sc_r,
                        &model.w_mat,
                        out_z,
                        out_sc,
                    );
                });
            } else {
                simd::spec_ti(
                    simd_lvl,
                    s,
                    r,
                    0,
                    n_pat,
                    stride,
                    tip,
                    &model.w_tip,
                    clv_r,
                    sc_r,
                    &model.w_mat,
                    &mut self.z_buf,
                    &mut self.z_scale,
                );
            }
        } else {
            let clv_l = &self.clvs[idx_l];
            let sc_l = &self.scales[idx_l];
            let clv_r = &self.clvs[slot_r];
            let sc_r = &self.scales[slot_r];
            if use_mt {
                pool.run_indexed_min(n_chunks, min_chunks, |c| {
                    let ps = c * CHUNK_SIZE;
                    let pe = (ps + CHUNK_SIZE).min(n_pat);
                    let out_z =
                        unsafe { std::slice::from_raw_parts_mut(z_ptr as *mut f64, clv_len) };
                    let out_sc =
                        unsafe { std::slice::from_raw_parts_mut(zs_ptr as *mut i32, stride) };
                    simd::spec_ii(
                        simd_lvl,
                        s,
                        r,
                        ps,
                        pe,
                        stride,
                        clv_l,
                        sc_l,
                        clv_r,
                        sc_r,
                        &model.w_mat,
                        out_z,
                        out_sc,
                    );
                });
            } else {
                simd::spec_ii(
                    simd_lvl,
                    s,
                    r,
                    0,
                    n_pat,
                    stride,
                    clv_l,
                    sc_l,
                    clv_r,
                    sc_r,
                    &model.w_mat,
                    &mut self.z_buf,
                    &mut self.z_scale,
                );
            }
        }
    }

    pub fn eval_spectral_cpu(
        &mut self,
        model: &SubstModel,
        pool: &ThreadPool,
        t: f64,
        compute_derivs: bool,
    ) -> (f64, f64, f64) {
        let s = self.n_states;
        let r = self.n_rates;
        let n_pat = self.n_patterns;
        let stride = self.stride;
        let simd_lvl = self.simd;
        let n_chunks = self.n_chunks;

        let mut e0 = [0.0f64; 80];
        let mut e1 = [0.0f64; 80];
        let mut e2 = [0.0f64; 80];
        model.spectral_exps(t, &mut e0[..r * s], &mut e1[..r * s], &mut e2[..r * s]);

        let c_lnl_ptr = self.chunk_lnl.as_mut_ptr() as usize;
        let c_dl_ptr = self.chunk_dl.as_mut_ptr() as usize;
        let c_d2l_ptr = self.chunk_d2l.as_mut_ptr() as usize;
        let z_buf = &self.z_buf;
        let z_scale = &self.z_scale;
        let weights = &self.weights;
        let invar_pi = &self.invar_pi;
        let pinv = model.pinv;

        let min_chunks = if s <= 4 { 16 } else { 2 };
        if pool.num_threads() <= 1 || n_chunks < min_chunks {
            simd::spec_eval(
                simd_lvl,
                s,
                r,
                0,
                n_pat,
                stride,
                z_buf,
                z_scale,
                weights,
                invar_pi,
                pinv,
                &e0[..r * s],
                &e1[..r * s],
                &e2[..r * s],
                compute_derivs,
                &mut self.chunk_lnl,
                &mut self.chunk_dl,
                &mut self.chunk_d2l,
            );
        } else {
            pool.run_indexed_min(n_chunks, min_chunks, |c| {
                let ps = c * CHUNK_SIZE;
                let pe = (ps + CHUNK_SIZE).min(n_pat);
                let clnl =
                    unsafe { std::slice::from_raw_parts_mut(c_lnl_ptr as *mut f64, n_chunks) };
                let cdl =
                    unsafe { std::slice::from_raw_parts_mut(c_dl_ptr as *mut f64, n_chunks) };
                let cd2l =
                    unsafe { std::slice::from_raw_parts_mut(c_d2l_ptr as *mut f64, n_chunks) };
                simd::spec_eval(
                    simd_lvl,
                    s,
                    r,
                    ps,
                    pe,
                    stride,
                    z_buf,
                    z_scale,
                    weights,
                    invar_pi,
                    pinv,
                    &e0[..r * s],
                    &e1[..r * s],
                    &e2[..r * s],
                    compute_derivs,
                    clnl,
                    cdl,
                    cd2l,
                );
            });
        }

        let mut lnl = 0.0;
        let mut dl = 0.0;
        let mut d2l = 0.0;
        for c in 0..n_chunks {
            lnl += self.chunk_lnl[c];
            if compute_derivs {
                dl += self.chunk_dl[c];
                d2l += self.chunk_d2l[c];
            }
        }
        (lnl, dl, d2l)
    }

    /// Exact deterministic damped Newton-Raphson on precomputed spectral `z_buf` (matches CUDA byte-for-byte!).
    pub fn nr_optimize_spectral_cpu(
        &mut self,
        model: &SubstModel,
        pool: &ThreadPool,
        t_init: f64,
        max_iter: usize,
    ) -> (f64, f64) {
        let mut t = t_init.clamp(MIN_BL, MAX_BL);
        if max_iter == 0 {
            let (lnl, _, _) = self.eval_spectral_cpu(model, pool, t, false);
            return (t, lnl);
        }
        let (mut lnl, mut dl, mut d2l) = self.eval_spectral_cpu(model, pool, t, true);
        for _ in 0..max_iter {
            if dl.abs() < 1.0e-7 {
                break;
            }
            let mut step = if d2l < -1.0e-12 {
                -dl / d2l
            } else if dl > 0.0 {
                0.5 * t.max(0.05)
            } else {
                -0.5 * t
            };
            let max_step = (2.0 * t).max(0.2);
            if step > max_step {
                step = max_step;
            } else if step < -max_step {
                step = -max_step;
            }
            let mut t_cand = (t + step).clamp(MIN_BL, MAX_BL);
            if (t_cand - t).abs() <= 1.0e-8 * t.max(1.0e-6) {
                break;
            }
            let mut accepted = false;
            for _bt in 0..6 {
                let (lnl_c, dl_c, d2l_c) = self.eval_spectral_cpu(model, pool, t_cand, true);
                if lnl_c > lnl {
                    t = t_cand;
                    lnl = lnl_c;
                    dl = dl_c;
                    d2l = d2l_c;
                    accepted = true;
                    break;
                }
                step *= 0.5;
                t_cand = (t + step).clamp(MIN_BL, MAX_BL);
                if (t_cand - t).abs() <= 1.0e-10 {
                    break;
                }
            }
            if !accepted {
                break;
            }
            if step.abs() <= 1.0e-7 * t.max(1.0e-5) {
                break;
            }
        }
        (t, lnl)
    }

    /// Batch-evaluate SPR re-insertion of subtree `prune_root` (detached from `p_node` with length `t_s_init`)
    /// onto every candidate edge in `target_eids`.
    /// Requires all directional CLVs of `tree` to be valid (caller calls `compute_all_views`).
    /// Returns `Vec<(target_eid, opt_bl, lnl)>` in exact `target_eids` order (bit-exact CPU == GPU!).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_spr_candidates(
        &mut self,
        tree: &Tree,
        model: &SubstModel,
        pool: &ThreadPool,
        prune_root: usize,
        p_node: usize,
        t_s_init: f64,
        target_eids: &[usize],
        nr_iters: usize,
    ) -> Result<Vec<(usize, f64, f64)>, String> {
        if target_eids.is_empty() {
            return Ok(Vec::new());
        }
        let is_tip_s = tree.is_tip(prune_root);
        let idx_s = if is_tip_s {
            prune_root
        } else {
            tree.clv_slot(prune_root, p_node)
        };

        if let Some(ref mut sess) = self.gpu {
            let mut cands = Vec::with_capacity(target_eids.len());
            for &teid in target_eids {
                let te = tree.edges[teid];
                let is_tip_a = tree.is_tip(te.u);
                let is_tip_b = tree.is_tip(te.v);
                let idx_a = if is_tip_a {
                    te.u
                } else {
                    tree.clv_slot(te.u, te.v)
                };
                let idx_b = if is_tip_b {
                    te.v
                } else {
                    tree.clv_slot(te.v, te.u)
                };
                cands.push(GpuSprCand {
                    is_tip_a: if is_tip_a { 1 } else { 0 },
                    idx_a: idx_a as i32,
                    is_tip_b: if is_tip_b { 1 } else { 0 },
                    idx_b: idx_b as i32,
                    is_tip_s: if is_tip_s { 1 } else { 0 },
                    idx_s: idx_s as i32,
                    weight_set_idx: 0,
                    max_iter: nr_iters as i32,
                    t_half: (te.len * 0.5).clamp(MIN_BL, MAX_BL),
                    t_s_init: t_s_init.clamp(MIN_BL, MAX_BL),
                });
            }
            let mut out_t = vec![0.0f64; target_eids.len()];
            let mut out_lnl = vec![0.0f64; target_eids.len()];
            sess.eval_spr_batch(&cands, &mut out_t, &mut out_lnl)?;
            let mut res = Vec::with_capacity(target_eids.len());
            for i in 0..target_eids.len() {
                res.push((target_eids[i], out_t[i], out_lnl[i]));
            }
            return Ok(res);
        }

        // CPU path: evaluate each candidate using exact same midpoint CLV + spectral NR!
        // Note: when pool has multiple threads and target_eids.len() >= 4, parallelize across chunks inside each candidate
        // OR even better: parallelize across candidates when target_eids.len() >= 2*threads, using thread-local scratch?
        // Actually, chunk-parallel inside each candidate uses zero extra memory and is already super cache-hot!
        // Even better: for multi-thread CPU, let's check both — if n_patterns < 512, candidate-level parallelism avoids barrier overhead!
        let s = self.n_states;
        let r = self.n_rates;
        let n_pat = self.n_patterns;
        let stride = self.stride;
        let simd_lvl = self.simd;
        let n_codes = model.spec.data_type.n_tip_codes();
        let n_chunks = self.n_chunks;
        let clv_len = r * s * stride;

        if pool.num_threads() > 1 && target_eids.len() >= 2 {
            // Candidate-level parallelism: zero barrier overhead per candidate, 100% bit-exact!
            let mut results = vec![(0usize, 0.0f64, 0.0f64); target_eids.len()];
            let res_ptr = results.as_mut_ptr() as usize;
            let clvs = &self.clvs;
            let scales = &self.scales;
            let aln = self.aln;
            let weights = &self.weights;
            let invar_pi = &self.invar_pi;
            let pinv = model.pinv;
            let p_len = r * s * s;
            let tbl_len = n_codes * r * s;

            let min_cand = if s <= 4 { 4 } else { 1 };
        pool.run_indexed_min(target_eids.len(), min_cand, |ci| {
                let teid = target_eids[ci];
                let te = tree.edges[teid];
                let t_half = (te.len * 0.5).clamp(MIN_BL, MAX_BL);
                let (opt_t, opt_lnl) = with_worker_scratch(|ws| {
                    WorkerScratch::ensure_len_f64(&mut ws.p1, p_len);
                    WorkerScratch::ensure_len_f64(&mut ws.mid_clv, clv_len);
                    WorkerScratch::ensure_len_i32(&mut ws.mid_sc, stride);
                    WorkerScratch::ensure_len_f64(&mut ws.z_loc, clv_len);
                    WorkerScratch::ensure_len_i32(&mut ws.zs_loc, stride);
                    WorkerScratch::ensure_len_f64(&mut ws.c_lnl, n_chunks);
                    WorkerScratch::ensure_len_f64(&mut ws.c_dl, n_chunks);
                    WorkerScratch::ensure_len_f64(&mut ws.c_d2l, n_chunks);

                    let p_half = &mut ws.p1[..p_len];
                    model.transition_matrices(t_half, p_half);
                    let mid_clv = &mut ws.mid_clv[..clv_len];
                    let mid_sc = &mut ws.mid_sc[..stride];

                    let ta = tree.is_tip(te.u);
                    let tb = tree.is_tip(te.v);
                    match (ta, tb) {
                        (true, true) => {
                            WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                            let tbl = &mut ws.tbl1[..tbl_len];
                            model.build_tip_table(p_half, tbl);
                            simd::clv_tt(
                                simd_lvl,
                                s,
                                r,
                                0,
                                n_pat,
                                stride,
                                &aln.tip_seqs[te.u],
                                &aln.tip_seqs[te.v],
                                tbl,
                                tbl,
                                mid_clv,
                                mid_sc,
                            );
                        }
                        (true, false) => {
                            WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                            let tbl = &mut ws.tbl1[..tbl_len];
                            model.build_tip_table(p_half, tbl);
                            let sb = tree.clv_slot(te.v, te.u);
                            simd::clv_ti(
                                simd_lvl,
                                s,
                                r,
                                0,
                                n_pat,
                                stride,
                                &aln.tip_seqs[te.u],
                                tbl,
                                &clvs[sb],
                                &scales[sb],
                                p_half,
                                mid_clv,
                                mid_sc,
                            );
                        }
                        (false, true) => {
                            WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                            let tbl = &mut ws.tbl1[..tbl_len];
                            model.build_tip_table(p_half, tbl);
                            let sa = tree.clv_slot(te.u, te.v);
                            simd::clv_ti(
                                simd_lvl,
                                s,
                                r,
                                0,
                                n_pat,
                                stride,
                                &aln.tip_seqs[te.v],
                                tbl,
                                &clvs[sa],
                                &scales[sa],
                                p_half,
                                mid_clv,
                                mid_sc,
                            );
                        }
                        (false, false) => {
                            let sa = tree.clv_slot(te.u, te.v);
                            let sb = tree.clv_slot(te.v, te.u);
                            simd::clv_ii(
                                simd_lvl,
                                s,
                                r,
                                0,
                                n_pat,
                                stride,
                                &clvs[sa],
                                &scales[sa],
                                p_half,
                                &clvs[sb],
                                &scales[sb],
                                p_half,
                                mid_clv,
                                mid_sc,
                            );
                        }
                    }

                    let z_loc = &mut ws.z_loc[..clv_len];
                    let zs_loc = &mut ws.zs_loc[..stride];
                    if is_tip_s {
                        simd::spec_ti(
                            simd_lvl,
                            s,
                            r,
                            0,
                            n_pat,
                            stride,
                            &aln.tip_seqs[idx_s],
                            &model.w_tip,
                            mid_clv,
                            mid_sc,
                            &model.w_mat,
                            z_loc,
                            zs_loc,
                        );
                    } else {
                        simd::spec_ii(
                            simd_lvl,
                            s,
                            r,
                            0,
                            n_pat,
                            stride,
                            &clvs[idx_s],
                            &scales[idx_s],
                            mid_clv,
                            mid_sc,
                            &model.w_mat,
                            z_loc,
                            zs_loc,
                        );
                    }

                    nr_optimize_local(
                        simd_lvl,
                        model,
                        n_pat,
                        stride,
                        n_chunks,
                        z_loc,
                        zs_loc,
                        weights,
                        invar_pi,
                        pinv,
                        t_s_init,
                        nr_iters,
                        &mut ws.c_lnl[..n_chunks],
                        &mut ws.c_dl[..n_chunks],
                        &mut ws.c_d2l[..n_chunks],
                    )
                });
                unsafe {
                    *(res_ptr as *mut (usize, f64, f64)).add(ci) = (teid, opt_t, opt_lnl);
                }
            });
            return Ok(results);
        }

        // Single-threaded CPU path (reuses engine scratch buffers -> zero heap allocs!)
        let mut results = Vec::with_capacity(target_eids.len());
        let mut p_half = vec![0.0f64; r * s * s];
        let mut tbl = vec![0.0f64; n_codes * r * s];
        for &teid in target_eids {
            let te = tree.edges[teid];
            let t_half = (te.len * 0.5).clamp(MIN_BL, MAX_BL);
            model.transition_matrices(t_half, &mut p_half);
            let ta = tree.is_tip(te.u);
            let tb = tree.is_tip(te.v);
            match (ta, tb) {
                (true, true) => {
                    model.build_tip_table(&p_half, &mut tbl);
                    simd::clv_tt(
                        simd_lvl,
                        s,
                        r,
                        0,
                        n_pat,
                        stride,
                        &self.aln.tip_seqs[te.u],
                        &self.aln.tip_seqs[te.v],
                        &tbl,
                        &tbl,
                        &mut self.scratch_clv,
                        &mut self.scratch_scale,
                    );
                }
                (true, false) => {
                    model.build_tip_table(&p_half, &mut tbl);
                    let sb = tree.clv_slot(te.v, te.u);
                    simd::clv_ti(
                        simd_lvl,
                        s,
                        r,
                        0,
                        n_pat,
                        stride,
                        &self.aln.tip_seqs[te.u],
                        &tbl,
                        &self.clvs[sb],
                        &self.scales[sb],
                        &p_half,
                        &mut self.scratch_clv,
                        &mut self.scratch_scale,
                    );
                }
                (false, true) => {
                    model.build_tip_table(&p_half, &mut tbl);
                    let sa = tree.clv_slot(te.u, te.v);
                    simd::clv_ti(
                        simd_lvl,
                        s,
                        r,
                        0,
                        n_pat,
                        stride,
                        &self.aln.tip_seqs[te.v],
                        &tbl,
                        &self.clvs[sa],
                        &self.scales[sa],
                        &p_half,
                        &mut self.scratch_clv,
                        &mut self.scratch_scale,
                    );
                }
                (false, false) => {
                    let sa = tree.clv_slot(te.u, te.v);
                    let sb = tree.clv_slot(te.v, te.u);
                    simd::clv_ii(
                        simd_lvl,
                        s,
                        r,
                        0,
                        n_pat,
                        stride,
                        &self.clvs[sa],
                        &self.scales[sa],
                        &p_half,
                        &self.clvs[sb],
                        &self.scales[sb],
                        &p_half,
                        &mut self.scratch_clv,
                        &mut self.scratch_scale,
                    );
                }
            }
            if is_tip_s {
                simd::spec_ti(
                    simd_lvl,
                    s,
                    r,
                    0,
                    n_pat,
                    stride,
                    &self.aln.tip_seqs[idx_s],
                    &model.w_tip,
                    &self.scratch_clv,
                    &self.scratch_scale,
                    &model.w_mat,
                    &mut self.z_buf,
                    &mut self.z_scale,
                );
            } else {
                simd::spec_ii(
                    simd_lvl,
                    s,
                    r,
                    0,
                    n_pat,
                    stride,
                    &self.clvs[idx_s],
                    &self.scales[idx_s],
                    &self.scratch_clv,
                    &self.scratch_scale,
                    &model.w_mat,
                    &mut self.z_buf,
                    &mut self.z_scale,
                );
            }
            let (opt_t, opt_lnl) = nr_optimize_local(
                simd_lvl,
                model,
                n_pat,
                stride,
                n_chunks,
                &self.z_buf,
                &self.z_scale,
                &self.weights,
                &self.invar_pi,
                model.pinv,
                t_s_init,
                nr_iters,
                &mut self.chunk_lnl,
                &mut self.chunk_dl,
                &mut self.chunk_d2l,
            );
        results.push((teid, opt_t, opt_lnl));
        }
        Ok(results)
    }

    /// Zero-invalidation NNI candidate evaluator: computes the 2 temporary CLVs `(x1, x2)` into scratch
    /// slot `s0` and `(y1, y2)` into scratch slot `s1`, then runs `nr_iters` spectral NR on `(s0, s1)`.
    /// Does NOT touch or invalidate ANY tree CLV slot! (Bit-exact CPU == GPU!)
    #[allow(clippy::too_many_arguments)]
    pub fn eval_nni_candidate(
        &mut self,
        tree: &Tree,
        model: &SubstModel,
        pool: &ThreadPool,
        x1: usize,
        x1_away: usize,
        bl_x1: f64,
        x2: usize,
        x2_away: usize,
        bl_x2: f64,
        y1: usize,
        y1_away: usize,
        bl_y1: f64,
        y2: usize,
        y2_away: usize,
        bl_y2: f64,
        t_init: f64,
        nr_iters: usize,
    ) -> Result<(f64, f64), String> {
        let s0 = tree.total_clv_slots();
        let s1 = s0 + 1;

        if let Some(ref mut sess) = self.gpu {
            let mk = |out_slot: usize,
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
                }
            };
            let t0 = mk(s0, x1, x1_away, bl_x1, x2, x2_away, bl_x2);
            let t1 = mk(s1, y1, y1_away, bl_y1, y2, y2_away, bl_y2);
            sess.run_clv_batch(&[t0, t1])?;
            let btask = GpuBranchTask {
                is_tip_left: 0,
                left_idx: s0 as i32,
                right_slot: s1 as i32,
                weight_set_idx: 0,
                t_init,
                max_iter: nr_iters as i32,
                pad: 0,
            };
            let mut ot = [0.0f64; 1];
            let mut ol = [0.0f64; 1];
            sess.eval_branch_batch(&[btask], &mut ot, &mut ol)?;
            return Ok((ot[0], ol[0]));
        }

        // CPU path: compute s0 and s1 (in parallel if 2+ threads), then spectral NR on (s0, s1)
        let s = self.n_states;
        let r = self.n_rates;
        let n_pat = self.n_patterns;
        let stride = self.stride;
        let simd_lvl = self.simd;
        let n_codes = model.spec.data_type.n_tip_codes();
        let clv_len = r * s * stride;
        let p_len = r * s * s;
        let tbl_len = n_codes * r * s;
        let clv_base = self.clvs.as_ptr() as usize;
        let sc_base = self.scales.as_ptr() as usize;
        let aln = self.aln;

        let pair_specs = [
            (s0, x1, x1_away, bl_x1, x2, x2_away, bl_x2),
            (s1, y1, y1_away, bl_y1, y2, y2_away, bl_y2),
        ];
        pool.run_indexed_min(2, 1, |pi| {
            let (out_slot, c1, c1_away, bl1, c2, c2_away, bl2) = pair_specs[pi];
            let out_clv = unsafe {
                let v = (clv_base as *const Vec<f64>).add(out_slot);
                std::slice::from_raw_parts_mut((*v).as_ptr() as *mut f64, clv_len)
            };
            let out_sc = unsafe {
                let v = (sc_base as *const Vec<i32>).add(out_slot);
                std::slice::from_raw_parts_mut((*v).as_ptr() as *mut i32, stride)
            };
            with_worker_scratch(|ws| {
                WorkerScratch::ensure_len_f64(&mut ws.p1, p_len);
                WorkerScratch::ensure_len_f64(&mut ws.p2, p_len);
                model.transition_matrices(bl1, &mut ws.p1[..p_len]);
                model.transition_matrices(bl2, &mut ws.p2[..p_len]);
                match (tree.is_tip(c1), tree.is_tip(c2)) {
                    (true, true) => {
                        WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                        WorkerScratch::ensure_len_f64(&mut ws.tbl2, tbl_len);
                        model.build_tip_table(&ws.p1[..p_len], &mut ws.tbl1[..tbl_len]);
                        model.build_tip_table(&ws.p2[..p_len], &mut ws.tbl2[..tbl_len]);
                        simd::clv_tt(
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
                            out_clv,
                            out_sc,
                        );
                    }
                    (true, false) => {
                        WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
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
                        simd::clv_ti(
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
                            out_clv,
                            out_sc,
                        );
                    }
                    (false, true) => {
                        WorkerScratch::ensure_len_f64(&mut ws.tbl2, tbl_len);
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
                        simd::clv_ti(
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
                            out_clv,
                            out_sc,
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
                        simd::clv_ii(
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
                            out_clv,
                            out_sc,
                        );
                    }
                }
            });
        });

        let z_ptr = self.z_buf.as_mut_ptr() as usize;
        let zs_ptr = self.z_scale.as_mut_ptr() as usize;
        let n_chunks = self.n_chunks;
        let min_chunks = if s <= 4 {
            (16 / r).max(4)
        } else {
            1
        };
        let clv_l = &self.clvs[s0];
        let sc_l = &self.scales[s0];
        let clv_r = &self.clvs[s1];
        let sc_r = &self.scales[s1];
        pool.run_indexed_min(n_chunks, min_chunks, |c| {
            let ps = c * CHUNK_SIZE;
            let pe = (ps + CHUNK_SIZE).min(n_pat);
            let out_z = unsafe { std::slice::from_raw_parts_mut(z_ptr as *mut f64, clv_len) };
            let out_sc = unsafe { std::slice::from_raw_parts_mut(zs_ptr as *mut i32, stride) };
            simd::spec_ii(
                simd_lvl,
                s,
                r,
                ps,
                pe,
                stride,
                clv_l,
                sc_l,
                clv_r,
                sc_r,
                &model.w_mat,
                out_z,
                out_sc,
            );
        });
        Ok(self.nr_optimize_spectral_cpu(model, pool, t_init, nr_iters))
    }

    /// Ultra-fast Zero-Z Fused Q_S SPR screening: computes `Q_S` ONCE for `prune_root` at fixed `t_s`,
    /// then screens all `target_eids` in ONE parallel pass (CPU) or ONE kernel launch (GPU)!
    /// Returns `Vec<(target_eid, screen_lnl)>` (100% bit-exact CPU == GPU!).
    #[allow(clippy::too_many_arguments)]
    pub fn screen_spr_candidates(
        &mut self,
        tree: &Tree,
        model: &SubstModel,
        pool: &ThreadPool,
        prune_root: usize,
        p_node: usize,
        t_s: f64,
        target_eids: &[usize],
    ) -> Result<Vec<(usize, f64)>, String> {
        if target_eids.is_empty() {
            return Ok(Vec::new());
        }
        let is_tip_s = tree.is_tip(prune_root);
        let idx_s = if is_tip_s {
            prune_root
        } else {
            tree.clv_slot(prune_root, p_node)
        };
        let t_s = t_s.clamp(MIN_BL, MAX_BL);

        if let Some(ref mut sess) = self.gpu {
            let qs_task = GpuQsTask {
                is_tip_s: if is_tip_s { 1 } else { 0 },
                idx_s: idx_s as i32,
                qs_slot: 0,
                pad: 0,
                bl_s: t_s,
            };
            sess.build_qs_batch(&[qs_task])?;
            let mut stasks = Vec::with_capacity(target_eids.len());
            for &teid in target_eids {
                let te = tree.edges[teid];
                let ta = tree.is_tip(te.u);
                let tb = tree.is_tip(te.v);
                stasks.push(GpuSprScreenTask {
                    is_tip_a: if ta { 1 } else { 0 },
                    idx_a: if ta {
                        te.u as i32
                    } else {
                        tree.clv_slot(te.u, te.v) as i32
                    },
                    is_tip_b: if tb { 1 } else { 0 },
                    idx_b: if tb {
                        te.v as i32
                    } else {
                        tree.clv_slot(te.v, te.u) as i32
                    },
                    qs_slot: 0,
                    weight_set_idx: 0,
                    t_half: (te.len * 0.5).clamp(MIN_BL, MAX_BL),
                });
            }
            let mut out_lnl = vec![0.0f64; target_eids.len()];
            sess.screen_spr_batch(&stasks, &mut out_lnl)?;
            let mut res = Vec::with_capacity(target_eids.len());
            for i in 0..target_eids.len() {
                res.push((target_eids[i], out_lnl[i]));
            }
            return Ok(res);
        }

        // CPU path: build Q_S ONCE into scratch_clv / scratch_scale!
        let s = self.n_states;
        let r = self.n_rates;
        let n_pat = self.n_patterns;
        let stride = self.stride;
        let simd_lvl = self.simd;
        let n_codes = model.spec.data_type.n_tip_codes();
        let n_chunks = self.n_chunks;
        let clv_len = r * s * stride;

        let p_len = r * s * s;
        let tbl_len = n_codes * r * s;
        let min_chunks = if s <= 4 {
            (16 / r).max(4)
        } else {
            1
        };

        with_worker_scratch(|ws| {
            WorkerScratch::ensure_len_f64(&mut ws.p1, p_len);
            let p_s = &mut ws.p1[..p_len];
            model.transition_matrices(t_s, p_s);
            if is_tip_s {
                WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                let tbl_s = &mut ws.tbl1[..tbl_len];
                model.build_tip_table(p_s, tbl_s);
                simd::build_qs_tip(
                    s,
                    r,
                    0,
                    n_pat,
                    stride,
                    &self.aln.tip_seqs[idx_s],
                    tbl_s,
                    &model.pi,
                    &mut self.scratch_clv,
                    &mut self.scratch_scale,
                );
            } else {
                let qs_ptr = self.scratch_clv.as_mut_ptr() as usize;
                let qsc_ptr = self.scratch_scale.as_mut_ptr() as usize;
                let clv_s = &self.clvs[idx_s];
                let sc_s = &self.scales[idx_s];
                pool.run_indexed_min(n_chunks, min_chunks, |c| {
                    let ps = c * CHUNK_SIZE;
                    let pe = (ps + CHUNK_SIZE).min(n_pat);
                    let oqs = unsafe { std::slice::from_raw_parts_mut(qs_ptr as *mut f64, clv_len) };
                    let osc = unsafe { std::slice::from_raw_parts_mut(qsc_ptr as *mut i32, stride) };
                    simd::build_qs_inn(
                        simd_lvl, s, r, ps, pe, stride, clv_s, sc_s, p_s, &model.pi, oqs, osc,
                    );
                });
            }
        });

        let mut results = vec![(0usize, 0.0f64); target_eids.len()];
        let res_ptr = results.as_mut_ptr() as usize;
        let clvs = &self.clvs;
        let scales = &self.scales;
        let aln = self.aln;
        let qs_buf = &self.scratch_clv;
        let qs_sc = &self.scratch_scale;
        let weights = &self.weights;
        let invar_pi = &self.invar_pi;
        let pinv = model.pinv;

        let dummy_u8: &[u8] = &[];
        let dummy_f64: &[f64] = &[];
        let dummy_i32: &[i32] = &[];

        let min_cand = if s <= 4 { 4 } else { 1 };
        pool.run_indexed_min(target_eids.len(), min_cand, |ci| {
            let teid = target_eids[ci];
            let te = tree.edges[teid];
            let t_half = (te.len * 0.5).clamp(MIN_BL, MAX_BL);
            let total = with_worker_scratch(|ws| {
                WorkerScratch::ensure_len_f64(&mut ws.p1, p_len);
                WorkerScratch::ensure_len_f64(&mut ws.c_lnl, n_chunks);
                let p_half = &mut ws.p1[..p_len];
                model.transition_matrices(t_half, p_half);
                let ta = tree.is_tip(te.u);
                let tb = tree.is_tip(te.v);
                let tbl_half: &[f64] = if ta || tb {
                    WorkerScratch::ensure_len_f64(&mut ws.tbl1, tbl_len);
                    model.build_tip_table(p_half, &mut ws.tbl1[..tbl_len]);
                    &ws.tbl1[..tbl_len]
                } else {
                    dummy_f64
                };
                let (tip_a, clv_a, sc_a) = if ta {
                    (aln.tip_seqs[te.u].as_slice(), dummy_f64, dummy_i32)
                } else {
                    let sl = tree.clv_slot(te.u, te.v);
                    (dummy_u8, clvs[sl].as_slice(), scales[sl].as_slice())
                };
                let (tip_b, clv_b, sc_b) = if tb {
                    (aln.tip_seqs[te.v].as_slice(), dummy_f64, dummy_i32)
                } else {
                    let sl = tree.clv_slot(te.v, te.u);
                    (dummy_u8, clvs[sl].as_slice(), scales[sl].as_slice())
                };
                let c_lnl = &mut ws.c_lnl[..n_chunks];
                simd::spr_screen(
                    simd_lvl,
                    s,
                    r,
                    0,
                    n_pat,
                    stride,
                    ta,
                    tip_a,
                    clv_a,
                    sc_a,
                    tb,
                    tip_b,
                    clv_b,
                    sc_b,
                    p_half,
                    tbl_half,
                    qs_buf,
                    qs_sc,
                    weights,
                    invar_pi,
                    pinv,
                    c_lnl,
                );
                let mut sum = 0.0;
                for c in 0..n_chunks {
                    sum += c_lnl[c];
                }
                sum
            });
            unsafe {
                *(res_ptr as *mut (usize, f64)).add(ci) = (teid, total);
            }
        });
        Ok(results)
    }
}

#[allow(clippy::too_many_arguments)]
fn nr_optimize_local(
    simd_lvl: SimdLevel,
    model: &SubstModel,
    n_pat: usize,
    stride: usize,
    n_chunks: usize,
    z_buf: &[f64],
    z_scale: &[i32],
    weights: &[f64],
    invar_pi: &[f64],
    pinv: f64,
    t_init: f64,
    max_iter: usize,
    c_lnl: &mut [f64],
    c_dl: &mut [f64],
    c_d2l: &mut [f64],
) -> (f64, f64) {
    let s = model.n_states;
    let r = model.n_rates;
    let mut e0 = [0.0f64; 80];
    let mut e1 = [0.0f64; 80];
    let mut e2 = [0.0f64; 80];

    let mut eval = |tv: f64, derivs: bool| -> (f64, f64, f64) {
        model.spectral_exps(tv, &mut e0[..r * s], &mut e1[..r * s], &mut e2[..r * s]);
        simd::spec_eval(
            simd_lvl,
            s,
            r,
            0,
            n_pat,
            stride,
            z_buf,
            z_scale,
            weights,
            invar_pi,
            pinv,
            &e0[..r * s],
            &e1[..r * s],
            &e2[..r * s],
            derivs,
            c_lnl,
            c_dl,
            c_d2l,
        );
        let mut lnl = 0.0;
        let mut dl = 0.0;
        let mut d2l = 0.0;
        for c in 0..n_chunks {
            lnl += c_lnl[c];
            if derivs {
                dl += c_dl[c];
                d2l += c_d2l[c];
            }
        }
        (lnl, dl, d2l)
    };

    let mut t = t_init.clamp(MIN_BL, MAX_BL);
    if max_iter == 0 {
        let (lnl, _, _) = eval(t, false);
        return (t, lnl);
    }
    let (mut lnl, mut dl, mut d2l) = eval(t, true);
    for _ in 0..max_iter {
        if dl.abs() < 1.0e-7 {
            break;
        }
        let mut step = if d2l < -1.0e-12 {
            -dl / d2l
        } else if dl > 0.0 {
            0.5 * t.max(0.05)
        } else {
            -0.5 * t
        };
        let max_step = (2.0 * t).max(0.2);
        if step > max_step {
            step = max_step;
        } else if step < -max_step {
            step = -max_step;
        }
        let mut t_cand = (t + step).clamp(MIN_BL, MAX_BL);
        if (t_cand - t).abs() <= 1.0e-8 * t.max(1.0e-6) {
            break;
        }
        let mut accepted = false;
        for _bt in 0..6 {
            let (lnl_c, dl_c, d2l_c) = eval(t_cand, true);
            if lnl_c > lnl {
                t = t_cand;
                lnl = lnl_c;
                dl = dl_c;
                d2l = d2l_c;
                accepted = true;
                break;
            }
            step *= 0.5;
            t_cand = (t + step).clamp(MIN_BL, MAX_BL);
            if (t_cand - t).abs() <= 1.0e-10 {
                break;
            }
        }
        if !accepted {
            break;
        }
        if step.abs() <= 1.0e-7 * t.max(1.0e-5) {
            break;
        }
    }
    (t, lnl)
}

#[inline]
pub fn edge_endpoints_canonical(tree: &Tree, u: usize, v: usize) -> (bool, usize, usize) {
    if tree.is_tip(u) {
        (true, u, tree.clv_slot(v, u))
    } else if tree.is_tip(v) {
        (true, v, tree.clv_slot(u, v))
    } else {
        (false, tree.clv_slot(u, v), tree.clv_slot(v, u))
    }
}

#[inline]
pub fn make_gpu_clv_task(
    tree: &Tree,
    out_slot: usize,
    curr: usize,
    c1: usize,
    e1: usize,
    c2: usize,
    e2: usize,
) -> GpuClvTask {
    let t1 = tree.is_tip(c1);
    let t2 = tree.is_tip(c2);
    let bl1 = tree.edges[e1].len;
    let bl2 = tree.edges[e2].len;
    match (t1, t2) {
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
            right_idx: tree.clv_slot(c2, curr) as i32,
            bl_left: bl1,
            bl_right: bl2,
        },
        (false, true) => GpuClvTask {
            kind: 1,
            out_slot: out_slot as i32,
            left_idx: c2 as i32,
            right_idx: tree.clv_slot(c1, curr) as i32,
            bl_left: bl2,
            bl_right: bl1,
        },
        (false, false) => GpuClvTask {
            kind: 2,
            out_slot: out_slot as i32,
            left_idx: tree.clv_slot(c1, curr) as i32,
            right_idx: tree.clv_slot(c2, curr) as i32,
            bl_left: bl1,
            bl_right: bl2,
        },
    }
}
