use crate::alignment::Alignment;
use crate::cli::DeviceArg;
use crate::gpu::{load_cuda_api, GpuContext};
use crate::model::SubstModel;
use crate::pool::ThreadPool;
use crate::simd::{
    dispatch_branch_eval, dispatch_branch_eval_eigen, dispatch_branch_prep, dispatch_prune,
    SimdKind,
};
use crate::tree::UnrootedTree;

#[derive(Debug, Clone)]
pub struct BackendInfo {
    pub is_gpu: bool,
    pub label: String,
    pub simd: SimdKind,
    pub threads: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum NodeSlot {
    Tip(usize),
    Clv(usize),
}

struct PruneCtx {
    simd: SimdKind,
    m: i32,
    k: i32,
    s_total: i32,
    pt_l: usize,
    clv_l: usize,
    exp_l: usize,
    st_l: usize,
    mk_l: usize,
    pt_r: usize,
    clv_r: usize,
    exp_r: usize,
    st_r: usize,
    mk_r: usize,
    out_clv: usize,
    out_exp: usize,
}

struct EvalCtx {
    simd: SimdKind,
    m: i32,
    k: i32,
    s_total: i32,
    pt0: usize,
    pt1: usize,
    pt2: usize,
    pi: usize,
    cw: usize,
    p_inv: f64,
    inv: usize,
    clv_l: usize,
    exp_l: usize,
    st_l: usize,
    mk_l: usize,
    clv_r: usize,
    exp_r: usize,
    st_r: usize,
    mk_r: usize,
    cd: i32,
    out_l: usize,
    out_d1: usize,
    out_d2: usize,
}

struct PrepCtx {
    simd: SimdKind,
    m: i32,
    k: i32,
    s_total: i32,
    pi_u: usize,
    uinv_t: usize,
    clv_l: usize,
    exp_l: usize,
    st_l: usize,
    mk_l: usize,
    clv_r: usize,
    exp_r: usize,
    st_r: usize,
    mk_r: usize,
    eigen_c: usize,
    edge_exp: usize,
}

struct EigenEvalCtx {
    simd: SimdKind,
    km: i32,
    eigen_c: usize,
    edge_exp: usize,
    e0: usize,
    e1: usize,
    e2: usize,
    p_inv: f64,
    inv: usize,
    cd: i32,
    out_l: usize,
    out_d1: usize,
    out_d2: usize,
}

pub struct TreeEvaluator<'a> {
    pub aln: &'a Alignment,
    pub m: usize,
    pub k: usize,
    pub s: usize,
    pub n_internal: usize,
    pub scratch0: usize,
    pub scratch1: usize,
    pub simd: SimdKind,
    pub threads: usize,
    pub backend: BackendInfo,

    oriented_toward: Vec<Option<usize>>,

    invar_lh: Vec<f64>,
    cached_pi: Vec<f64>,
    pt_l: Vec<f64>,
    pt_r: Vec<f64>,
    pt0: Vec<f64>,
    pt1: Vec<f64>,
    pt2: Vec<f64>,

    // CPU CLV, eigen-space branch cache, scratch buffers & persistent thread pool
    cpu_clv: Vec<Vec<f64>>,
    cpu_exp: Vec<Vec<i32>>,
    eigen_c: Vec<f64>,
    edge_exp: Vec<i32>,
    e0_buf: Vec<f64>,
    e1_buf: Vec<f64>,
    e2_buf: Vec<f64>,
    site_lnl_buf: Vec<f64>,
    site_d1_buf: Vec<f64>,
    site_d2_buf: Vec<f64>,
    pool: Option<ThreadPool>,

    // GPU persistent context
    gpu: Option<GpuContext>,
}

impl<'a> TreeEvaluator<'a> {
    pub fn new(
        aln: &'a Alignment,
        model: &SubstModel,
        device_arg: DeviceArg,
        gpu_index: Option<i32>,
        threads: usize,
    ) -> Result<Self, String> {
        let m = model.m;
        let k = model.k;
        let s = aln.n_patterns;
        let n_internal = aln.n_taxa.saturating_sub(2);
        let n_slots = n_internal + 2;
        let scratch0 = n_internal;
        let scratch1 = n_internal + 1;
        let simd = SimdKind::detect();
        let invar_lh = aln.invar_likelihoods(&model.pi);
        let eff_threads = threads.max(1);

        let mut gpu_ctx: Option<GpuContext> = None;
        let req_gpu = device_arg == DeviceArg::Gpu || gpu_index.is_some();
        if device_arg != DeviceArg::Cpu {
            if let Some(api) = load_cuda_api() {
                let dev = gpu_index.unwrap_or(0);
                let tip_st_flat = aln.tip_states_flat();
                let tip_mk_flat = aln.tip_masks_flat();
                match GpuContext::new(
                    api,
                    dev,
                    m,
                    k,
                    s,
                    aln.n_taxa,
                    n_slots,
                    &tip_st_flat,
                    &tip_mk_flat,
                    &aln.pat_weights,
                    &invar_lh,
                ) {
                    Ok(mut ctx) => {
                        ctx.set_model(
                            &model.u,
                            &model.uinv,
                            &model.eval,
                            &model.pi,
                            &model.cat_rates,
                            &model.cat_weights,
                            model.p_inv,
                            &invar_lh,
                        )?;
                        gpu_ctx = Some(ctx);
                    }
                    Err(e) => {
                        if req_gpu {
                            return Err(e);
                        }
                    }
                }
            } else if req_gpu {
                return Err(
                    "GPU execution requested (--device gpu / --gpu), but no CUDA device or libiqtree_fast_cuda*.so library is available"
                        .to_string(),
                );
            }
        }

        let backend = if let Some(ref g) = gpu_ctx {
            BackendInfo {
                is_gpu: true,
                label: format!("CUDA ({}, GPU {}: {})", g.flavor, g.device, g.device_name),
                simd,
                threads: eff_threads,
            }
        } else {
            BackendInfo {
                is_gpu: false,
                label: format!("CPU ({}, {} threads)", simd.name(), eff_threads),
                simd,
                threads: eff_threads,
            }
        };

        let clv_len = k * s * m;
        let (cpu_clv, cpu_exp, eigen_c, edge_exp, pool) = if gpu_ctx.is_none() {
            let p = if eff_threads > 1 {
                Some(ThreadPool::new(eff_threads))
            } else {
                None
            };
            (
                vec![vec![0.0f64; clv_len]; n_slots],
                vec![vec![0i32; s]; n_slots],
                vec![0.0f64; s * k * m],
                vec![0i32; s],
                p,
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), None)
        };

        let kmm = k * m * m;
        let km = k * m;
        Ok(Self {
            aln,
            m,
            k,
            s,
            n_internal,
            scratch0,
            scratch1,
            simd,
            threads: eff_threads,
            backend,
            oriented_toward: vec![None; n_internal],
            invar_lh,
            cached_pi: model.pi.clone(),
            pt_l: vec![0.0; kmm],
            pt_r: vec![0.0; kmm],
            pt0: vec![0.0; kmm],
            pt1: vec![0.0; kmm],
            pt2: vec![0.0; kmm],
            cpu_clv,
            cpu_exp,
            eigen_c,
            edge_exp,
            e0_buf: vec![0.0; km],
            e1_buf: vec![0.0; km],
            e2_buf: vec![0.0; km],
            site_lnl_buf: vec![0.0; s],
            site_d1_buf: vec![0.0; s],
            site_d2_buf: vec![0.0; s],
            pool,
            gpu: gpu_ctx,
        })
    }

    pub fn update_model(&mut self, model: &SubstModel) -> Result<(), String> {
        if model.spec.has_invar && self.cached_pi != model.pi {
            self.invar_lh = self.aln.invar_likelihoods(&model.pi);
            self.cached_pi.copy_from_slice(&model.pi);
        }
        if let Some(ref mut g) = self.gpu {
            g.set_model(
                &model.u,
                &model.uinv,
                &model.eval,
                &model.pi,
                &model.cat_rates,
                &model.cat_weights,
                model.p_inv,
                &self.invar_lh,
            )?;
        }
        self.invalidate_all();
        Ok(())
    }

    pub fn invalidate_all(&mut self) {
        for o in &mut self.oriented_toward {
            *o = None;
        }
    }

    pub fn invalidate_node(&mut self, u: usize) {
        if u >= self.aln.n_taxa {
            self.oriented_toward[u - self.aln.n_taxa] = None;
        }
    }

    pub fn set_oriented(&mut self, u: usize, parent: usize) {
        if u >= self.aln.n_taxa {
            self.oriented_toward[u - self.aln.n_taxa] = Some(parent);
        }
    }

    #[inline]
    pub fn node_to_slot(&self, u: usize) -> NodeSlot {
        if u < self.aln.n_taxa {
            NodeSlot::Tip(u)
        } else {
            NodeSlot::Clv(u - self.aln.n_taxa)
        }
    }

    pub fn ensure_subtree(
        &mut self,
        tree: &UnrootedTree,
        model: &SubstModel,
        u: usize,
        parent: usize,
    ) -> Result<(), String> {
        if tree.is_tip(u) {
            return Ok(());
        }
        let slot = tree.internal_slot(u);
        if self.oriented_toward[slot] == Some(parent) {
            return Ok(());
        }
        let [(c1, l1), (c2, l2)] = tree.other_two(u, parent);
        self.ensure_subtree(tree, model, c1, u)?;
        self.ensure_subtree(tree, model, c2, u)?;
        let s1 = self.node_to_slot(c1);
        let s2 = self.node_to_slot(c2);
        self.prune_into(model, slot, s1, l1, s2, l2)?;
        self.oriented_toward[slot] = Some(parent);
        Ok(())
    }

    pub fn ensure_edge(
        &mut self,
        tree: &UnrootedTree,
        model: &SubstModel,
        u: usize,
        v: usize,
    ) -> Result<(), String> {
        self.ensure_subtree(tree, model, u, v)?;
        self.ensure_subtree(tree, model, v, u)?;
        Ok(())
    }

    pub fn copy_clv_slot(&mut self, dst: usize, src: usize) -> Result<(), String> {
        if dst == src {
            return Ok(());
        }
        if let Some(ref mut g) = self.gpu {
            g.copy_slot(dst, src)?;
        } else if dst < src {
            let (lo, hi) = self.cpu_clv.split_at_mut(src);
            lo[dst].copy_from_slice(&hi[0]);
            let (lo_e, hi_e) = self.cpu_exp.split_at_mut(src);
            lo_e[dst].copy_from_slice(&hi_e[0]);
        } else {
            let (lo, hi) = self.cpu_clv.split_at_mut(dst);
            hi[0].copy_from_slice(&lo[src]);
            let (lo_e, hi_e) = self.cpu_exp.split_at_mut(dst);
            hi_e[0].copy_from_slice(&lo_e[src]);
        }
        Ok(())
    }

    pub fn swap_clv_slot(&mut self, a: usize, b: usize) -> Result<(), String> {
        if a == b {
            return Ok(());
        }
        if let Some(ref mut g) = self.gpu {
            g.copy_slot(a, b)?;
        } else {
            self.cpu_clv.swap(a, b);
            self.cpu_exp.swap(a, b);
        }
        Ok(())
    }

    #[inline]
    fn heavy_min_per_thread(&self) -> usize {
        let work_per_site = (self.k * self.m * self.m).max(1);
        (131_072 / work_per_site).max(128)
    }

    #[inline]
    fn eigen_min_per_thread(&self) -> usize {
        let work_per_site = (self.k * self.m).max(1);
        (65_536 / work_per_site).max(512)
    }

    fn slot_ptrs(&self, slot: NodeSlot) -> (usize, usize, usize, usize) {
        match slot {
            NodeSlot::Clv(id) => (
                self.cpu_clv[id].as_ptr() as usize,
                self.cpu_exp[id].as_ptr() as usize,
                0usize,
                0usize,
            ),
            NodeSlot::Tip(id) => (
                0usize,
                0usize,
                self.aln.tip_states[id].as_ptr() as usize,
                self.aln.tip_masks[id].as_ptr() as usize,
            ),
        }
    }

    pub fn prune_into(
        &mut self,
        model: &SubstModel,
        out_slot: usize,
        left: NodeSlot,
        t_l: f64,
        right: NodeSlot,
        t_r: f64,
    ) -> Result<(), String> {
        if let Some(ref mut g) = self.gpu {
            let (l_tip, l_id) = match left {
                NodeSlot::Tip(id) => (true, id),
                NodeSlot::Clv(id) => (false, id),
            };
            let (r_tip, r_id) = match right {
                NodeSlot::Tip(id) => (true, id),
                NodeSlot::Clv(id) => (false, id),
            };
            return g.prune(out_slot, l_tip, l_id, t_l, r_tip, r_id, t_r);
        }

        model.build_pt(t_l, &mut self.pt_l);
        model.build_pt(t_r, &mut self.pt_r);

        let (clv_l, exp_l, st_l, mk_l) = self.slot_ptrs(left);
        let (clv_r, exp_r, st_r, mk_r) = self.slot_ptrs(right);
        let ctx = PruneCtx {
            simd: self.simd,
            m: self.m as i32,
            k: self.k as i32,
            s_total: self.s as i32,
            pt_l: self.pt_l.as_ptr() as usize,
            clv_l,
            exp_l,
            st_l,
            mk_l,
            pt_r: self.pt_r.as_ptr() as usize,
            clv_r,
            exp_r,
            st_r,
            mk_r,
            out_clv: self.cpu_clv[out_slot].as_mut_ptr() as usize,
            out_exp: self.cpu_exp[out_slot].as_mut_ptr() as usize,
        };

        fn worker(c: &PruneCtx, s0: usize, s1: usize) {
            unsafe {
                dispatch_prune(
                    c.simd,
                    c.m,
                    c.k,
                    c.s_total,
                    s0 as i32,
                    s1 as i32,
                    c.pt_l as *const f64,
                    c.clv_l as *const f64,
                    c.exp_l as *const i32,
                    c.st_l as *const u8,
                    c.mk_l as *const u32,
                    c.pt_r as *const f64,
                    c.clv_r as *const f64,
                    c.exp_r as *const i32,
                    c.st_r as *const u8,
                    c.mk_r as *const u32,
                    c.out_clv as *mut f64,
                    c.out_exp as *mut i32,
                );
            }
        }

        if let Some(ref pool) = self.pool {
            pool.parallel_for(self.s, self.heavy_min_per_thread(), &ctx, worker);
        } else {
            worker(&ctx, 0, self.s);
        }
        Ok(())
    }

    pub fn eval_slots(
        &mut self,
        model: &SubstModel,
        left: NodeSlot,
        right: NodeSlot,
        t: f64,
        compute_derivs: bool,
    ) -> Result<(f64, f64, f64), String> {
        if let Some(ref mut g) = self.gpu {
            let (l_tip, l_id) = match left {
                NodeSlot::Tip(id) => (true, id),
                NodeSlot::Clv(id) => (false, id),
            };
            let (r_tip, r_id) = match right {
                NodeSlot::Tip(id) => (true, id),
                NodeSlot::Clv(id) => (false, id),
            };
            return g.branch_eval(l_tip, l_id, r_tip, r_id, t, compute_derivs);
        }

        model.build_pt012(t, compute_derivs, &mut self.pt0, &mut self.pt1, &mut self.pt2);
        self.cpu_eval_slots_with_pt(model, left, right, compute_derivs);

        let mut lnl = 0.0f64;
        let mut d1 = 0.0f64;
        let mut d2 = 0.0f64;
        for s in 0..self.s {
            let w = self.aln.pat_weights[s];
            lnl += w * self.site_lnl_buf[s];
            if compute_derivs {
                d1 += w * self.site_d1_buf[s];
                d2 += w * self.site_d2_buf[s];
            }
        }
        Ok((lnl, d1, d2))
    }

    fn cpu_eval_slots_with_pt(
        &mut self,
        model: &SubstModel,
        left: NodeSlot,
        right: NodeSlot,
        compute_derivs: bool,
    ) {
        let (clv_l, exp_l, st_l, mk_l) = self.slot_ptrs(left);
        let (clv_r, exp_r, st_r, mk_r) = self.slot_ptrs(right);
        let ctx = EvalCtx {
            simd: self.simd,
            m: self.m as i32,
            k: self.k as i32,
            s_total: self.s as i32,
            pt0: self.pt0.as_ptr() as usize,
            pt1: self.pt1.as_ptr() as usize,
            pt2: self.pt2.as_ptr() as usize,
            pi: model.pi.as_ptr() as usize,
            cw: model.cat_weights.as_ptr() as usize,
            p_inv: model.p_inv,
            inv: self.invar_lh.as_ptr() as usize,
            clv_l,
            exp_l,
            st_l,
            mk_l,
            clv_r,
            exp_r,
            st_r,
            mk_r,
            cd: if compute_derivs { 1 } else { 0 },
            out_l: self.site_lnl_buf.as_mut_ptr() as usize,
            out_d1: self.site_d1_buf.as_mut_ptr() as usize,
            out_d2: self.site_d2_buf.as_mut_ptr() as usize,
        };

        fn worker(c: &EvalCtx, s0: usize, s1: usize) {
            unsafe {
                dispatch_branch_eval(
                    c.simd,
                    c.m,
                    c.k,
                    c.s_total,
                    s0 as i32,
                    s1 as i32,
                    c.pt0 as *const f64,
                    c.pt1 as *const f64,
                    c.pt2 as *const f64,
                    c.pi as *const f64,
                    c.cw as *const f64,
                    c.p_inv,
                    c.inv as *const f64,
                    c.clv_l as *const f64,
                    c.exp_l as *const i32,
                    c.st_l as *const u8,
                    c.mk_l as *const u32,
                    c.clv_r as *const f64,
                    c.exp_r as *const i32,
                    c.st_r as *const u8,
                    c.mk_r as *const u32,
                    c.cd,
                    c.out_l as *mut f64,
                    c.out_d1 as *mut f64,
                    c.out_d2 as *mut f64,
                );
            }
        }

        if let Some(ref pool) = self.pool {
            pool.parallel_for(self.s, self.heavy_min_per_thread(), &ctx, worker);
        } else {
            worker(&ctx, 0, self.s);
        }
    }

    fn cpu_prep_eigen(&mut self, model: &SubstModel, left: NodeSlot, right: NodeSlot) {
        let (clv_l, exp_l, st_l, mk_l) = self.slot_ptrs(left);
        let (clv_r, exp_r, st_r, mk_r) = self.slot_ptrs(right);
        let ctx = PrepCtx {
            simd: self.simd,
            m: self.m as i32,
            k: self.k as i32,
            s_total: self.s as i32,
            pi_u: model.pi_u.as_ptr() as usize,
            uinv_t: model.uinv_t.as_ptr() as usize,
            clv_l,
            exp_l,
            st_l,
            mk_l,
            clv_r,
            exp_r,
            st_r,
            mk_r,
            eigen_c: self.eigen_c.as_mut_ptr() as usize,
            edge_exp: self.edge_exp.as_mut_ptr() as usize,
        };

        fn worker(c: &PrepCtx, s0: usize, s1: usize) {
            unsafe {
                dispatch_branch_prep(
                    c.simd,
                    c.m,
                    c.k,
                    c.s_total,
                    s0 as i32,
                    s1 as i32,
                    c.pi_u as *const f64,
                    c.uinv_t as *const f64,
                    c.clv_l as *const f64,
                    c.exp_l as *const i32,
                    c.st_l as *const u8,
                    c.mk_l as *const u32,
                    c.clv_r as *const f64,
                    c.exp_r as *const i32,
                    c.st_r as *const u8,
                    c.mk_r as *const u32,
                    c.eigen_c as *mut f64,
                    c.edge_exp as *mut i32,
                );
            }
        }

        if let Some(ref pool) = self.pool {
            pool.parallel_for(self.s, self.heavy_min_per_thread(), &ctx, worker);
        } else {
            worker(&ctx, 0, self.s);
        }
    }

    fn cpu_eval_eigen(&mut self, model: &SubstModel, t: f64, compute_derivs: bool) -> (f64, f64, f64) {
        let m = self.m;
        let k = self.k;
        for c in 0..k {
            let r = model.cat_rates[c];
            let cw = model.cat_weights[c];
            let base = c * m;
            for l in 0..m {
                let lam = model.eval[l] * r;
                let e0 = cw * (lam * t).exp();
                self.e0_buf[base + l] = e0;
                if compute_derivs {
                    let e1 = e0 * lam;
                    self.e1_buf[base + l] = e1;
                    self.e2_buf[base + l] = e1 * lam;
                }
            }
        }

        let ctx = EigenEvalCtx {
            simd: self.simd,
            km: (k * m) as i32,
            eigen_c: self.eigen_c.as_ptr() as usize,
            edge_exp: self.edge_exp.as_ptr() as usize,
            e0: self.e0_buf.as_ptr() as usize,
            e1: self.e1_buf.as_ptr() as usize,
            e2: self.e2_buf.as_ptr() as usize,
            p_inv: model.p_inv,
            inv: self.invar_lh.as_ptr() as usize,
            cd: if compute_derivs { 1 } else { 0 },
            out_l: self.site_lnl_buf.as_mut_ptr() as usize,
            out_d1: self.site_d1_buf.as_mut_ptr() as usize,
            out_d2: self.site_d2_buf.as_mut_ptr() as usize,
        };

        fn worker(c: &EigenEvalCtx, s0: usize, s1: usize) {
            unsafe {
                dispatch_branch_eval_eigen(
                    c.simd,
                    c.km,
                    s0 as i32,
                    s1 as i32,
                    c.eigen_c as *const f64,
                    c.edge_exp as *const i32,
                    c.e0 as *const f64,
                    c.e1 as *const f64,
                    c.e2 as *const f64,
                    c.p_inv,
                    c.inv as *const f64,
                    c.cd,
                    c.out_l as *mut f64,
                    c.out_d1 as *mut f64,
                    c.out_d2 as *mut f64,
                );
            }
        }

        if let Some(ref pool) = self.pool {
            pool.parallel_for(self.s, self.eigen_min_per_thread(), &ctx, worker);
        } else {
            worker(&ctx, 0, self.s);
        }

        let mut lnl = 0.0f64;
        let mut d1 = 0.0f64;
        let mut d2 = 0.0f64;
        for s in 0..self.s {
            let w = self.aln.pat_weights[s];
            lnl += w * self.site_lnl_buf[s];
            if compute_derivs {
                d1 += w * self.site_d1_buf[s];
                d2 += w * self.site_d2_buf[s];
            }
        }
        (lnl, d1, d2)
    }

    pub fn tree_lnl(&mut self, tree: &UnrootedTree, model: &SubstModel) -> Result<f64, String> {
        let u = 0usize;
        let v = tree.adj[0][0].to;
        let len = tree.adj[0][0].length;
        self.ensure_edge(tree, model, u, v)?;
        let sl = self.node_to_slot(u);
        let sr = self.node_to_slot(v);
        let (lnl, _, _) = self.eval_slots(model, sl, sr, len, false)?;
        Ok(lnl)
    }

    /// Optimize branch length between `left` and `right` using eigen-space precomputation
    /// + analytical Newton-Raphson (both CPU SIMD & GPU!) with Brent fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn opt_slots_branch(
        &mut self,
        model: &SubstModel,
        left: NodeSlot,
        right: NodeSlot,
        t_init: f64,
        blmin: f64,
        blmax: f64,
        tol: f64,
        max_nr_iter: usize,
    ) -> Result<(f64, f64), String> {
        let t0 = t_init.clamp(blmin, blmax);
        if let Some(ref mut g) = self.gpu {
            let (l_tip, l_id) = match left {
                NodeSlot::Tip(id) => (true, id),
                NodeSlot::Clv(id) => (false, id),
            };
            let (r_tip, r_id) = match right {
                NodeSlot::Tip(id) => (true, id),
                NodeSlot::Clv(id) => (false, id),
            };
            let (t_nr, lnl_nr, needs_brent) = g.opt_branch(
                l_tip,
                l_id,
                r_tip,
                r_id,
                t0,
                blmin,
                blmax,
                tol,
                max_nr_iter as i32,
            )?;
            if !needs_brent && lnl_nr.is_finite() {
                return Ok((t_nr, lnl_nr));
            }
            return self.brent_slots_gpu(model, left, right, t_nr, lnl_nr, blmin, blmax, tol);
        }

        // CPU eigen-space precomputation ONCE, then O(K*M) per NR/Brent evaluation!
        self.cpu_prep_eigen(model, left, right);
        let mut t = t0;
        let mut best_t = t;
        let mut best_lnl = f64::NEG_INFINITY;
        let mut prev_lnl = f64::NEG_INFINITY;
        let mut needs_brent = false;

        for it in 0..max_nr_iter {
            let (lnl, d1, d2) = self.cpu_eval_eigen(model, t, true);
            if lnl > best_lnl {
                best_lnl = lnl;
                best_t = t;
            }
            if t <= blmin * 1.0001 && d1 <= 0.0 {
                break;
            }
            if t >= blmax * 0.9999 && d1 >= 0.0 {
                break;
            }
            if it > 0 && (lnl - prev_lnl).abs() < tol * 0.1 && d1.abs() * t < tol {
                break;
            }
            prev_lnl = lnl;

            if d2 < -1e-12 {
                let mut step = -d1 / d2;
                let max_step = (0.5 * t).max(0.25);
                if step > max_step {
                    step = max_step;
                }
                if step < -0.5 * t {
                    step = -0.5 * t;
                }
                let next_t = (t + step).clamp(blmin, blmax);
                if (next_t - t).abs() <= tol * t.max(1.0) {
                    t = next_t;
                    let (flnl, _, _) = self.cpu_eval_eigen(model, t, false);
                    if flnl > best_lnl {
                        best_lnl = flnl;
                        best_t = t;
                    }
                    break;
                }
                t = next_t;
            } else {
                needs_brent = true;
                break;
            }
        }

        if needs_brent {
            return Ok(self.brent_eigen_cpu(model, best_t, best_lnl, blmin, blmax, tol));
        }
        Ok((best_t, best_lnl))
    }

    fn brent_eigen_cpu(
        &mut self,
        model: &SubstModel,
        t_start: f64,
        lnl_start: f64,
        blmin: f64,
        blmax: f64,
        tol: f64,
    ) -> (f64, f64) {
        let log_min = blmin.ln();
        let log_max = blmax.ln();
        let mut best_t = t_start.clamp(blmin, blmax);
        let mut best_lnl = lnl_start;
        for &probe in &[blmin, (t_start * 0.25).clamp(blmin, blmax), (t_start * 4.0).clamp(blmin, blmax)] {
            let fl = self.cpu_eval_eigen(model, probe, false).0;
            if fl > best_lnl {
                best_lnl = fl;
                best_t = probe;
            }
        }
        let lc = best_t.ln();
        let mut a = (lc - 2.0).max(log_min);
        let mut b = (lc + 2.0).min(log_max);

        const INV_PHI: f64 = 0.6180339887498949;
        let mut x1 = b - INV_PHI * (b - a);
        let mut x2 = a + INV_PHI * (b - a);
        let mut f1 = self.cpu_eval_eigen(model, x1.exp(), false).0;
        let mut f2 = self.cpu_eval_eigen(model, x2.exp(), false).0;
        if f1 > best_lnl {
            best_lnl = f1;
            best_t = x1.exp();
        }
        if f2 > best_lnl {
            best_lnl = f2;
            best_t = x2.exp();
        }

        for _ in 0..24 {
            if (b - a).abs() < tol.max(1e-5) {
                break;
            }
            if f1 > f2 {
                b = x2;
                x2 = x1;
                f2 = f1;
                x1 = b - INV_PHI * (b - a);
                f1 = self.cpu_eval_eigen(model, x1.exp(), false).0;
                if f1 > best_lnl {
                    best_lnl = f1;
                    best_t = x1.exp();
                }
            } else {
                a = x1;
                x1 = x2;
                f1 = f2;
                x2 = a + INV_PHI * (b - a);
                f2 = self.cpu_eval_eigen(model, x2.exp(), false).0;
                if f2 > best_lnl {
                    best_lnl = f2;
                    best_t = x2.exp();
                }
            }
        }
        (best_t, best_lnl)
    }

    #[allow(clippy::too_many_arguments)]
    fn brent_slots_gpu(
        &mut self,
        model: &SubstModel,
        left: NodeSlot,
        right: NodeSlot,
        t_start: f64,
        lnl_start: f64,
        blmin: f64,
        blmax: f64,
        tol: f64,
    ) -> Result<(f64, f64), String> {
        let log_min = blmin.ln();
        let log_max = blmax.ln();
        let mut best_t = t_start.clamp(blmin, blmax);
        let mut best_lnl = lnl_start;
        for &probe in &[blmin, (t_start * 0.25).clamp(blmin, blmax), (t_start * 4.0).clamp(blmin, blmax)] {
            let (fl, _, _) = self.eval_slots(model, left, right, probe, false)?;
            if fl > best_lnl {
                best_lnl = fl;
                best_t = probe;
            }
        }
        let lc = best_t.ln();
        let mut a = (lc - 2.0).max(log_min);
        let mut b = (lc + 2.0).min(log_max);

        const INV_PHI: f64 = 0.6180339887498949;
        let mut x1 = b - INV_PHI * (b - a);
        let mut x2 = a + INV_PHI * (b - a);
        let mut f1 = self.eval_slots(model, left, right, x1.exp(), false)?.0;
        let mut f2 = self.eval_slots(model, left, right, x2.exp(), false)?.0;
        if f1 > best_lnl {
            best_lnl = f1;
            best_t = x1.exp();
        }
        if f2 > best_lnl {
            best_lnl = f2;
            best_t = x2.exp();
        }

        for _ in 0..24 {
            if (b - a).abs() < tol.max(1e-5) {
                break;
            }
            if f1 > f2 {
                b = x2;
                x2 = x1;
                f2 = f1;
                x1 = b - INV_PHI * (b - a);
                f1 = self.eval_slots(model, left, right, x1.exp(), false)?.0;
                if f1 > best_lnl {
                    best_lnl = f1;
                    best_t = x1.exp();
                }
            } else {
                a = x1;
                x1 = x2;
                f1 = f2;
                x2 = a + INV_PHI * (b - a);
                f2 = self.eval_slots(model, left, right, x2.exp(), false)?.0;
                if f2 > best_lnl {
                    best_lnl = f2;
                    best_t = x2.exp();
                }
            }
        }
        Ok((best_t, best_lnl))
    }

    pub fn site_lnl_slots(
        &mut self,
        model: &SubstModel,
        left: NodeSlot,
        right: NodeSlot,
        t: f64,
    ) -> Result<(Vec<f64>, f64), String> {
        if let Some(ref mut g) = self.gpu {
            let (l_tip, l_id) = match left {
                NodeSlot::Tip(id) => (true, id),
                NodeSlot::Clv(id) => (false, id),
            };
            let (r_tip, r_id) = match right {
                NodeSlot::Tip(id) => (true, id),
                NodeSlot::Clv(id) => (false, id),
            };
            let mut out = vec![0.0f64; self.s];
            let tot = g.site_lnl(l_tip, l_id, r_tip, r_id, t, &mut out)?;
            return Ok((out, tot));
        }

        model.build_pt012(t, false, &mut self.pt0, &mut self.pt1, &mut self.pt2);
        self.cpu_eval_slots_with_pt(model, left, right, false);
        let mut tot = 0.0;
        for s in 0..self.s {
            tot += self.aln.pat_weights[s] * self.site_lnl_buf[s];
        }
        Ok((self.site_lnl_buf.clone(), tot))
    }
}
