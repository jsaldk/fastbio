//! Flat-array unrooted binary tree, O(N^2) balanced/OLS subtree average-distance
//! matrix (pre-order contiguous AVX2/AVX-512 + Rayon + reusable workspace), exact
//! incremental NNI matrix update, exact BalLS/OLS branch lengths, canonical
//! bipartitions, and Newick I/O.

use std::collections::HashMap;
use std::fmt::Write as _;
use rayon::prelude::*;

use crate::io::{build_name_index, DistanceMatrix, NewickNode};
use crate::simd::{avg_half_f64_with_level, detect_simd, weighted_avg_f64_with_level};

#[derive(Clone, Copy, Debug, Default)]
pub struct AdjEntry {
    pub to: usize,
    pub edge: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub u: usize,
    pub v: usize,
    pub length: f64,
    pub support: Option<usize>,
}

impl Edge {
    #[inline]
    pub fn other(&self, node: usize) -> usize {
        if self.u == node {
            self.v
        } else {
            self.u
        }
    }
}

/// Unrooted binary tree on `n` leaves (`0..n`) and `n-2` internal nodes (`n..2n-2`),
/// with `2n-3` undirected edges (for `n >= 3`; for `n == 2`, 2 leaves and 1 edge).
#[derive(Clone, Debug)]
pub struct Tree {
    pub n_leaves: usize,
    pub names: Vec<String>,
    pub deg: Vec<u8>,
    pub adj: Vec<[AdjEntry; 3]>,
    pub edges: Vec<Edge>,
}

/// Reusable workspace for zero-allocation O(N^2) `AvgMatrix` computation across SPR/NNI iterations.
pub struct AvgWorkspace {
    pub n_edges: usize,
    /// Full `E x E` symmetric matrix indexed in DFS pre-order (`pos = edge_to_pos[eid]`).
    pub data: Vec<f64>,
    /// Mapping: `edge_to_pos[eid] -> pos in 0..E` and `pos_to_edge[pos] -> eid`.
    pub edge_to_pos: Vec<usize>,
    pub pos_to_edge: Vec<usize>,
    /// Pre-order tree structure indexed by `pos in 0..E`.
    pub bot_node: Vec<usize>,
    pub child_l: Vec<usize>,
    pub child_r: Vec<usize>,
    pub parent_pos: Vec<usize>,
    pub tout: Vec<usize>,
    pub down_size: Vec<usize>,
    /// Reusable scratch buffers for zero-allocation tiled `recompute()` calls.
    dfs_stack: Vec<(usize, usize, bool)>,
    parent_edge_for_eid: Vec<usize>,
    leaf_row_pos: Vec<usize>,
    leaf_taxon_id: Vec<usize>,
    ltin: Vec<usize>,
    ltout: Vec<usize>,
}

impl AvgWorkspace {
    pub fn new(n_leaves: usize) -> Self {
        let e_cnt = if n_leaves >= 3 { 2 * n_leaves - 3 } else { 1 };
        AvgWorkspace {
            n_edges: e_cnt,
            data: vec![0.0; e_cnt * e_cnt],
            edge_to_pos: vec![0; e_cnt],
            pos_to_edge: vec![0; e_cnt],
            bot_node: vec![0; e_cnt],
            child_l: vec![usize::MAX; e_cnt],
            child_r: vec![usize::MAX; e_cnt],
            parent_pos: vec![usize::MAX; e_cnt],
            tout: vec![0; e_cnt],
            down_size: vec![0; e_cnt],
            dfs_stack: Vec::with_capacity(e_cnt * 2),
            parent_edge_for_eid: vec![usize::MAX; e_cnt],
            leaf_row_pos: Vec::with_capacity(n_leaves),
            leaf_taxon_id: Vec::with_capacity(n_leaves),
            ltin: vec![0; e_cnt],
            ltout: vec![0; e_cnt],
        }
    }

    #[inline]
    pub fn get_by_edge(&self, e1: usize, e2: usize) -> f64 {
        let p1 = self.edge_to_pos[e1];
        let p2 = self.edge_to_pos[e2];
        self.data[p1 * self.n_edges + p2]
    }

    #[inline]
    pub fn get_by_pos(&self, p1: usize, p2: usize) -> f64 {
        self.data[p1 * self.n_edges + p2]
    }

    #[inline]
    pub fn subtree_size_by_edge(&self, eid: usize, side_node: usize, n_leaves: usize) -> usize {
        let p = self.edge_to_pos[eid];
        if side_node == self.bot_node[p] {
            self.down_size[p]
        } else {
            n_leaves - self.down_size[p]
        }
    }

    /// Recompute the entire `E x E` balanced (`balanced = true`) or OLS (`balanced = false`)
    /// average distance matrix in-place using contiguous AVX2/AVX-512 streaming merges.
    pub fn recompute(&mut self, tree: &Tree, dm: &DistanceMatrix, balanced: bool) {
        let n = tree.n_leaves;
        let e_cnt = tree.edges.len();
        debug_assert_eq!(e_cnt, self.n_edges);
        debug_assert!(n >= 3);

        // 1. Iterative DFS from leaf 0 to assign contiguous pre-order positions `0..e_cnt`.
        let e_root = tree.adj[0][0].edge;
        let root_int = tree.adj[0][0].to;

        self.dfs_stack.clear();
        // (edge_id, bot_node_of_edge, is_exit_marker)
        // Store parent_pos in a side field or set when pushing!
        self.child_l.fill(usize::MAX);
        self.child_r.fill(usize::MAX);
        self.parent_pos.fill(usize::MAX);

        let simd = detect_simd();
        let mut timer = 0usize;
        self.parent_edge_for_eid.fill(usize::MAX);
        self.dfs_stack.push((e_root, root_int, false));

        while let Some((eid, bnode, visited)) = self.dfs_stack.pop() {
            if visited {
                let p = self.edge_to_pos[eid];
                self.tout[p] = timer;
                continue;
            }
            let p = timer;
            timer += 1;
            self.edge_to_pos[eid] = p;
            self.pos_to_edge[p] = eid;
            self.bot_node[p] = bnode;

            let pe = self.parent_edge_for_eid[eid];
            if pe != usize::MAX {
                let pp = self.edge_to_pos[pe];
                self.parent_pos[p] = pp;
                if self.child_l[pp] == usize::MAX {
                    self.child_l[pp] = p;
                } else {
                    self.child_r[pp] = p;
                }
            }

            self.dfs_stack.push((eid, bnode, true));
            if tree.deg[bnode] == 3 {
                let (c1, c2) = tree.other_two(bnode, eid);
                self.parent_edge_for_eid[c1.edge] = eid;
                self.parent_edge_for_eid[c2.edge] = eid;
                self.dfs_stack.push((c2.edge, c2.to, false));
                self.dfs_stack.push((c1.edge, c1.to, false));
            }
        }

        // 2. Build DFS-leaf order `[leaf_row_pos, leaf_taxon_id]` and leaf intervals `[ltin, ltout)`
        //    plus `down_size[p]`. Leaf index 0 is root leaf 0 (edge pos 0); indices 1..n are leaves
        //    in ascending DFS pre-order.
        self.leaf_row_pos.clear();
        self.leaf_taxon_id.clear();
        self.leaf_row_pos.push(0);
        self.leaf_taxon_id.push(0);
        for p in 1..e_cnt {
            if self.child_l[p] == usize::MAX {
                let t = self.leaf_row_pos.len();
                self.leaf_row_pos.push(p);
                self.leaf_taxon_id.push(self.bot_node[p]);
                self.ltin[p] = t;
                self.ltout[p] = t + 1;
                self.down_size[p] = 1;
            }
        }
        for p in (0..e_cnt).rev() {
            let cl = self.child_l[p];
            if cl != usize::MAX {
                let cr = self.child_r[p];
                self.ltin[p] = self.ltin[cl];
                self.ltout[p] = self.ltout[cr];
                self.down_size[p] = self.down_size[cl] + self.down_size[cr];
            }
        }

        // Raw pointer wrapper safe for disjoint row writes (Steps 2-4) and disjoint column-band
        // writes (Steps 5-6) across Rayon worker threads.
        #[derive(Clone, Copy)]
        struct SendPtr(*mut f64);
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}

        let base_ptr = SendPtr(self.data.as_mut_ptr());
        let child_l_ref = &self.child_l;
        let child_r_ref = &self.child_r;
        let bot_node_ref = &self.bot_node;
        let tout_ref = &self.tout;
        let down_size_ref = &self.down_size;
        let ltin_ref = &self.ltin;
        let ltout_ref = &self.ltout;
        let leaf_row_pos_ref = &self.leaf_row_pos;
        let leaf_taxon_id_ref = &self.leaf_taxon_id;

        // 3. Tiled parallel zero-scratch computation of ALL leaf rows (row 0 and every leaf edge
        //    row `p_leaf`) directly into `self.data`!
        //    Each tile of `TILE_W = 32` consecutive DFS leaves fits in L2 cache (`E * 32 * 8B`),
        //    eliminates persistent `down_vs_leaf` and `up_vs_leaf` (`32 N^2` bytes saved), halves
        //    FLOPs (`1*E*N` vs `2*E*N`), and writes strictly disjoint rows of `self.data`.
        const TILE_W: usize = 32;
        let n_tiles = n.div_ceil(TILE_W);

        let process_leaf_tile = |tile_idx: usize, tile_buf: &mut Vec<f64>| {
            let t0 = tile_idx * TILE_W;
            let t1 = (t0 + TILE_W).min(n);
            let w = t1 - t0;
            let need = e_cnt * w;
            if tile_buf.len() < need {
                tile_buf.resize(need, 0.0);
            }
            let buf = &mut tile_buf[..need];
            let tile_taxa = &leaf_taxon_id_ref[t0..t1];
            let tile_rows = &leaf_row_pos_ref[t0..t1];

            // Pass 3a (bottom-up): compute `D(down(p), leaf(t))` ONLY for `t in [t0..t1) \ [ltin[p]..ltout[p])`.
            let bptr = buf.as_mut_ptr();
            for p in (1..e_cnt).rev() {
                let cl = child_l_ref[p];
                if cl == usize::MAX {
                    let lp = bot_node_ref[p];
                    let dst = &mut buf[p * w..(p + 1) * w];
                    for k in 0..w {
                        dst[k] = dm.get_unchecked_pair(lp, tile_taxa[k]);
                    }
                } else {
                    let pin = ltin_ref[p];
                    let pout = ltout_ref[p];
                    let l_end = pin.clamp(t0, t1) - t0;
                    let r_start = pout.clamp(t0, t1) - t0;
                    if l_end == 0 && r_start == w {
                        continue;
                    }
                    let cr = child_r_ref[p];
                    unsafe {
                        let scl = bptr.add(cl * w);
                        let scr = bptr.add(cr * w);
                        let dp = bptr.add(p * w);
                        if l_end > 0 {
                            let sl = std::slice::from_raw_parts(scl, l_end);
                            let sr = std::slice::from_raw_parts(scr, l_end);
                            let dst = std::slice::from_raw_parts_mut(dp, l_end);
                            if balanced {
                                avg_half_f64_with_level(simd, sl, sr, dst);
                            } else {
                                let tot = down_size_ref[p] as f64;
                                weighted_avg_f64_with_level(
                                    simd,
                                    sl,
                                    sr,
                                    down_size_ref[cl] as f64 / tot,
                                    down_size_ref[cr] as f64 / tot,
                                    dst,
                                );
                            }
                        }
                        if r_start < w {
                            let len = w - r_start;
                            let sl = std::slice::from_raw_parts(scl.add(r_start), len);
                            let sr = std::slice::from_raw_parts(scr.add(r_start), len);
                            let dst = std::slice::from_raw_parts_mut(dp.add(r_start), len);
                            if balanced {
                                avg_half_f64_with_level(simd, sl, sr, dst);
                            } else {
                                let tot = down_size_ref[p] as f64;
                                weighted_avg_f64_with_level(
                                    simd,
                                    sl,
                                    sr,
                                    down_size_ref[cl] as f64 / tot,
                                    down_size_ref[cr] as f64 / tot,
                                    dst,
                                );
                            }
                        }
                    }
                }
            }

            // Initialize root edge row `p = 0`: `up(0) = {leaf 0}` for `t >= 1`, and `0.0` for `t = 0`.
            for k in 0..w {
                buf[k] = dm.get_unchecked_pair(0, tile_taxa[k]);
            }

            // Pass 3b (top-down): compute `D(up(ch), leaf(t))` ONLY for internal children `ch` and
            // `t in [ltin[ch]..ltout[ch]) ∩ [t0..t1)`. Leaf children keep their `0.0` diagonal untouched.
            let mut p = 0usize;
            while p < e_cnt {
                if ltout_ref[p] <= t0 || ltin_ref[p] >= t1 {
                    p = tout_ref[p];
                    continue;
                }
                let cl = child_l_ref[p];
                if cl != usize::MAX {
                    let cr = child_r_ref[p];
                    let sz_up_p = n - down_size_ref[p];
                    unsafe {
                        let sp = bptr.add(p * w);
                        let scl = bptr.add(cl * w);
                        let scr = bptr.add(cr * w);
                        if child_l_ref[cl] != usize::MAX {
                            let a = ltin_ref[cl].max(t0);
                            let b = ltout_ref[cl].min(t1);
                            if a < b {
                                let off = a - t0;
                                let len = b - a;
                                let up_p = std::slice::from_raw_parts(sp.add(off), len);
                                let dn_r = std::slice::from_raw_parts(scr.add(off), len);
                                let dst_l = std::slice::from_raw_parts_mut(scl.add(off), len);
                                if balanced {
                                    avg_half_f64_with_level(simd, up_p, dn_r, dst_l);
                                } else {
                                    let tot_l = (sz_up_p + down_size_ref[cr]) as f64;
                                    weighted_avg_f64_with_level(
                                        simd,
                                        up_p,
                                        dn_r,
                                        sz_up_p as f64 / tot_l,
                                        down_size_ref[cr] as f64 / tot_l,
                                        dst_l,
                                    );
                                }
                            }
                        }
                        if child_l_ref[cr] != usize::MAX {
                            let a = ltin_ref[cr].max(t0);
                            let b = ltout_ref[cr].min(t1);
                            if a < b {
                                let off = a - t0;
                                let len = b - a;
                                let up_p = std::slice::from_raw_parts(sp.add(off), len);
                                let dn_l = std::slice::from_raw_parts(scl.add(off), len);
                                let dst_r = std::slice::from_raw_parts_mut(scr.add(off), len);
                                if balanced {
                                    avg_half_f64_with_level(simd, up_p, dn_l, dst_r);
                                } else {
                                    let tot_r = (sz_up_p + down_size_ref[cl]) as f64;
                                    weighted_avg_f64_with_level(
                                        simd,
                                        up_p,
                                        dn_l,
                                        sz_up_p as f64 / tot_r,
                                        down_size_ref[cl] as f64 / tot_r,
                                        dst_r,
                                    );
                                }
                            }
                        }
                    }
                }
                p += 1;
            }

            // Pass 3c: cache-blocked transpose from `tile_buf[E][w]` into disjoint leaf rows of `self.data`.
            let bp = base_ptr;
            let dptr = bp.0;
            const PBLK: usize = 32;
            let mut p0 = 0usize;
            while p0 < e_cnt {
                let p1 = (p0 + PBLK).min(e_cnt);
                for k in 0..w {
                    let dst_row = unsafe { dptr.add(tile_rows[k] * e_cnt) };
                    for p in p0..p1 {
                        unsafe {
                            *dst_row.add(p) = *bptr.add(p * w + k);
                        }
                    }
                }
                p0 = p1;
            }
        };

        if n_tiles >= 2 && e_cnt >= 256 {
            (0..n_tiles).into_par_iter().for_each_init(
                || Vec::<f64>::with_capacity(e_cnt * TILE_W),
                |tile_buf, tile_idx| process_leaf_tile(tile_idx, tile_buf),
            );
        } else {
            let mut tile_buf = Vec::with_capacity(e_cnt * TILE_W);
            for tile_idx in 0..n_tiles {
                process_leaf_tile(tile_idx, &mut tile_buf);
            }
        }

        // 4, 5: Parallel column-banded (cache-line-aligned, zero false sharing) construction of
        // all internal rows of the E x E AvgMatrix!
        let n_threads = rayon::current_num_threads().max(1);
        let raw_band = e_cnt.div_ceil(n_threads * 2);
        let band_size = (raw_band.div_ceil(16) * 16).clamp(32, 128);
        let n_bands = e_cnt.div_ceil(band_size);

        let process_band = |band_idx: usize| {
            let c0 = band_idx * band_size;
            let c1 = (c0 + band_size).min(e_cnt);
            let bp = base_ptr;
            let dptr = bp.0;

            unsafe {
                // Step 5: Bottom-up AVX2/AVX-512 streaming merge for internal rows `p in (1..e_cnt).rev()`,
                // restricted to `[c0..c1) \ [p..tout[p])`!
                for p in (1..e_cnt).rev() {
                    let cl = *child_l_ref.get_unchecked(p);
                    if cl == usize::MAX {
                        continue;
                    }
                    let cr = *child_r_ref.get_unchecked(p);
                    let te = *tout_ref.get_unchecked(p);
                    let r_cl = dptr.add(cl * e_cnt);
                    let r_cr = dptr.add(cr * e_cnt);
                    let r_p = dptr.add(p * e_cnt);

                    // Left part: [c0 .. min(c1, p))
                    let l_end = c1.min(p);
                    if c0 < l_end {
                        let len = l_end - c0;
                        let sl = std::slice::from_raw_parts(r_cl.add(c0), len);
                        let sr = std::slice::from_raw_parts(r_cr.add(c0), len);
                        let dst = std::slice::from_raw_parts_mut(r_p.add(c0), len);
                        if balanced {
                            avg_half_f64_with_level(simd, sl, sr, dst);
                        } else {
                            let tot = down_size_ref[p] as f64;
                            weighted_avg_f64_with_level(
                                simd,
                                sl,
                                sr,
                                down_size_ref[cl] as f64 / tot,
                                down_size_ref[cr] as f64 / tot,
                                dst,
                            );
                        }
                    }

                    // Right part: [max(c0, te) .. c1)
                    let r_start = c0.max(te);
                    if r_start < c1 {
                        let len = c1 - r_start;
                        let sl = std::slice::from_raw_parts(r_cl.add(r_start), len);
                        let sr = std::slice::from_raw_parts(r_cr.add(r_start), len);
                        let dst = std::slice::from_raw_parts_mut(r_p.add(r_start), len);
                        if balanced {
                            avg_half_f64_with_level(simd, sl, sr, dst);
                        } else {
                            let tot = down_size_ref[p] as f64;
                            weighted_avg_f64_with_level(
                                simd,
                                sl,
                                sr,
                                down_size_ref[cl] as f64 / tot,
                                down_size_ref[cr] as f64 / tot,
                                dst,
                            );
                        }
                    }

                    if p >= c0 && p < c1 {
                        *r_p.add(p) = 0.0;
                    }
                }

                // Step 6: Top-down AVX2/AVX-512 streaming merge for descendant slices `[cl+1..tout[cl]) ∩ [c0..c1)`!
                for p in 0..e_cnt {
                    let cl = *child_l_ref.get_unchecked(p);
                    if cl == usize::MAX {
                        continue;
                    }
                    let cr = *child_r_ref.get_unchecked(p);
                    let sz_up_p = n - down_size_ref[p];
                    let r_p = dptr.add(p * e_cnt);
                    let r_cl = dptr.add(cl * e_cnt);
                    let r_cr = dptr.add(cr * e_cnt);

                    let sl_start = (cl + 1).max(c0);
                    let sl_end = tout_ref[cl].min(c1);
                    if sl_start < sl_end {
                        let len = sl_end - sl_start;
                        let sp = std::slice::from_raw_parts(r_p.add(sl_start), len);
                        let sr = std::slice::from_raw_parts(r_cr.add(sl_start), len);
                        let dst = std::slice::from_raw_parts_mut(r_cl.add(sl_start), len);
                        if balanced {
                            avg_half_f64_with_level(simd, sp, sr, dst);
                        } else {
                            let tot_l = (sz_up_p + down_size_ref[cr]) as f64;
                            weighted_avg_f64_with_level(
                                simd,
                                sp,
                                sr,
                                sz_up_p as f64 / tot_l,
                                down_size_ref[cr] as f64 / tot_l,
                                dst,
                            );
                        }
                    }

                    let sr_start = (cr + 1).max(c0);
                    let sr_end = tout_ref[cr].min(c1);
                    if sr_start < sr_end {
                        let len = sr_end - sr_start;
                        let sp = std::slice::from_raw_parts(r_p.add(sr_start), len);
                        let sl = std::slice::from_raw_parts(r_cl.add(sr_start), len);
                        let dst = std::slice::from_raw_parts_mut(r_cr.add(sr_start), len);
                        if balanced {
                            avg_half_f64_with_level(simd, sp, sl, dst);
                        } else {
                            let tot_r = (sz_up_p + down_size_ref[cl]) as f64;
                            weighted_avg_f64_with_level(
                                simd,
                                sp,
                                sl,
                                sz_up_p as f64 / tot_r,
                                down_size_ref[cl] as f64 / tot_r,
                                dst,
                            );
                        }
                    }
                }
            }
        };

        if n_bands >= 2 && e_cnt >= 256 {
            (0..n_bands).into_par_iter().for_each(process_band);
        } else {
            for b in 0..n_bands {
                process_band(b);
            }
        }
    }

    /// Exact in-place incremental update after an NNI swap on internal edge `eid = (u, v)`
    /// that swapped `eb` (formerly at `u`, sibling `ea`) with `ec` (formerly at `v`, sibling `ed`).
    ///
    /// Called AFTER `tree.apply_nni(eid, eb, ec)` has already mutated `tree` so now:
    /// - `u` is incident to `(eid, ea, ec)`
    /// - `v` is incident to `(eid, eb, ed)`
    ///
    /// Complexity:
    /// - OLS (`balanced = false`): **O(N)** exact (only row/col of `eid` changes!).
    /// - BalME (`balanced = true`): **O(N log N)** average exact (row/col of `eid` +
    ///   ancestor-descendant pairs inside each of the 4 subtrees A, B, C, D).
    pub fn update_after_nni(
        &mut self,
        tree: &Tree,
        eid: usize,
        ea: usize,
        eb: usize,
        ec: usize,
        ed: usize,
        balanced: bool,
    ) {
        let e_cnt = self.n_edges;
        let u = tree.edges[eid].u;
        let v = tree.edges[eid].v;
        let pe = self.edge_to_pos[eid];
        let pa = self.edge_to_pos[ea];
        let pb = self.edge_to_pos[eb];
        let pc = self.edge_to_pos[ec];
        let pd = self.edge_to_pos[ed];

        // Collect all edges in each of the 4 subtrees A, B, C, D (along with their distances from u/v)
        let mut sub_edges: [Vec<(usize, usize, usize)>; 4] = [
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ]; // (edge_id, pos, depth >= 1 where ea/eb/ec/ed has depth 1)
        let starts = [
            (ea, tree.edges[ea].other(u)),
            (eb, tree.edges[eb].other(v)),
            (ec, tree.edges[ec].other(u)),
            (ed, tree.edges[ed].other(v)),
        ];

        // For each subtree, collect DFS pre-order with `(eid, pos, depth, subtree_end_in_vec)`!
        let mut sub_ranges: [Vec<(usize, usize, usize)>; 4] = [
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ]; // (pos, depth, end_idx_exclusive in sub_edges[s])

        let mut dfs: Vec<(usize, usize, usize, usize, bool)> = Vec::with_capacity(e_cnt);
        for s in 0..4 {
            let (se, snode) = starts[s];
            dfs.clear();
            dfs.push((se, snode, 1, 0, false));
            while let Some((ce, cnode, depth, entry_idx, exit)) = dfs.pop() {
                if exit {
                    sub_ranges[s][entry_idx].2 = sub_edges[s].len();
                    continue;
                }
                let idx = sub_edges[s].len();
                let cp = self.edge_to_pos[ce];
                sub_edges[s].push((ce, cp, depth));
                sub_ranges[s].push((cp, depth, 0));
                dfs.push((ce, cnode, depth, idx, true));
                if tree.deg[cnode] == 3 {
                    let (c1, c2) = tree.other_two(cnode, ce);
                    dfs.push((c2.edge, c2.to, depth + 1, 0, false));
                    dfs.push((c1.edge, c1.to, depth + 1, 0, false));
                }
            }
        }

        // Keep `bot_node` endpoints valid for `eb` (moved u -> v) and `ec` (moved v -> u)!
        if self.bot_node[pb] == u {
            self.bot_node[pb] = v;
        }
        if self.bot_node[pc] == v {
            self.bot_node[pc] = u;
        }

        // Update down_size & bot_node for edge `eid` (the only edge whose bipartition changed!)
        // Wait: which side of `eid` contains leaf 0?
        let leaf0_in_ac = sub_edges[0].iter().any(|&(e, _, _)| tree.edges[e].u == 0 || tree.edges[e].v == 0)
            || sub_edges[2].iter().any(|&(e, _, _)| tree.edges[e].u == 0 || tree.edges[e].v == 0);
        // Count leaves in each of the 4 subtrees:
        let leaf_cnt = |v_edges: &[(usize, usize, usize)]| -> usize {
            let mut c = 0;
            for &(e, _, _) in v_edges {
                if tree.deg[tree.edges[e].u] == 1 || tree.deg[tree.edges[e].v] == 1 {
                    c += 1;
                }
            }
            c
        };
        let sa = leaf_cnt(&sub_edges[0]) as f64;
        let sb = leaf_cnt(&sub_edges[1]) as f64;
        let sc = leaf_cnt(&sub_edges[2]) as f64;
        let sd = leaf_cnt(&sub_edges[3]) as f64;
        if leaf0_in_ac {
            self.bot_node[pe] = v;
            self.down_size[pe] = (sb + sd) as usize;
        } else {
            self.bot_node[pe] = u;
            self.down_size[pe] = (sa + sc) as usize;
        }

        // 1. Update row & col of `pe` for every edge in A, C (vs B+D) and B, D (vs A+C):
        let wb_bd = if balanced { 0.5 } else { sb / (sb + sd) };
        let wd_bd = if balanced { 0.5 } else { sd / (sb + sd) };
        let wa_ac = if balanced { 0.5 } else { sa / (sa + sc) };
        let wc_ac = if balanced { 0.5 } else { sc / (sa + sc) };

        for s in [0usize, 2usize] {
            for &(_, px, _) in &sub_edges[s] {
                let val = wb_bd * self.data[pb * e_cnt + px] + wd_bd * self.data[pd * e_cnt + px];
                self.data[pe * e_cnt + px] = val;
                self.data[px * e_cnt + pe] = val;
            }
        }
        for s in [1usize, 3usize] {
            for &(_, px, _) in &sub_edges[s] {
                let val = wa_ac * self.data[pa * e_cnt + px] + wc_ac * self.data[pc * e_cnt + px];
                self.data[pe * e_cnt + px] = val;
                self.data[px * e_cnt + pe] = val;
            }
        }
        self.data[pe * e_cnt + pe] = 0.0;

        // 2. For OLS, NO other entries in the entire E x E matrix change!
        if !balanced {
            return;
        }

        // 3. For BalME, update ancestor-descendant pairs `(px, py)` strictly inside each subtree s in 0..4:
        //    - A (0): C rises, B drops -> delta = 2^{-(d+1)} * (A[pc, py] - A[pb, py])
        //    - B (1): D rises, A drops -> delta = 2^{-(d+1)} * (A[pd, py] - A[pa, py])
        //    - C (2): A rises, D drops -> delta = 2^{-(d+1)} * (A[pa, py] - A[pd, py])
        //    - D (3): B rises, C drops -> delta = 2^{-(d+1)} * (A[pb, py] - A[pc, py])
        let rise_drop = [(pc, pb), (pd, pa), (pa, pd), (pb, pc)];
        for s in 0..4 {
            let (p_rise, p_drop) = rise_drop[s];
            let edges_s = &sub_edges[s];
            let ranges_s = &sub_ranges[s];
            let rise_off = p_rise * e_cnt;
            let drop_off = p_drop * e_cnt;
            for i in 0..ranges_s.len() {
                let (px, depth, end_idx) = ranges_s[i];
                if i + 1 >= end_idx || depth > 53 {
                    continue;
                }
                let factor = 0.5f64.powi((depth + 1) as i32);
                let x_off = px * e_cnt;
                for j in (i + 1)..end_idx {
                    let py = edges_s[j].1;
                    let delta = factor * (self.data[rise_off + py] - self.data[drop_off + py]);
                    let nv = self.data[x_off + py] + delta;
                    self.data[x_off + py] = nv;
                    self.data[py * e_cnt + px] = nv;
                }
            }
        }
    }
}

impl Tree {
    /// Create a 2-leaf tree connected by one edge.
    pub fn two_leaf(names: Vec<String>, dist: f64) -> Self {
        let mut tree = Tree {
            n_leaves: 2,
            names,
            deg: vec![1, 1],
            adj: vec![[AdjEntry::default(); 3]; 2],
            edges: vec![Edge {
                u: 0,
                v: 1,
                length: dist,
                support: None,
            }],
        };
        tree.adj[0][0] = AdjEntry { to: 1, edge: 0 };
        tree.adj[1][0] = AdjEntry { to: 0, edge: 0 };
        tree
    }

    /// Create an empty tree scaffold for `n >= 3` leaves (2n-2 nodes, edges added via `add_edge`).
    pub fn with_leaves(names: Vec<String>) -> Self {
        let n = names.len();
        let n_nodes = if n >= 3 { 2 * n - 2 } else { n };
        Tree {
            n_leaves: n,
            names,
            deg: vec![0; n_nodes],
            adj: vec![[AdjEntry::default(); 3]; n_nodes],
            edges: Vec::with_capacity(if n >= 3 { 2 * n - 3 } else { 1 }),
        }
    }

    pub fn add_edge(&mut self, u: usize, v: usize, length: f64) -> usize {
        let eid = self.edges.len();
        self.edges.push(Edge {
            u,
            v,
            length,
            support: None,
        });
        let du = self.deg[u] as usize;
        self.adj[u][du] = AdjEntry { to: v, edge: eid };
        self.deg[u] += 1;
        let dv = self.deg[v] as usize;
        self.adj[v][dv] = AdjEntry { to: u, edge: eid };
        self.deg[v] += 1;
        eid
    }

    #[inline]
    pub fn other_two(&self, node: usize, exclude_edge: usize) -> (AdjEntry, AdjEntry) {
        debug_assert_eq!(self.deg[node], 3);
        let a = self.adj[node];
        if a[0].edge == exclude_edge {
            (a[1], a[2])
        } else if a[1].edge == exclude_edge {
            (a[0], a[2])
        } else {
            debug_assert_eq!(a[2].edge, exclude_edge);
            (a[0], a[1])
        }
    }

    #[inline]
    fn replace_adj(&mut self, node: usize, old_edge: usize, new_entry: AdjEntry) {
        let d = self.deg[node] as usize;
        for k in 0..d {
            if self.adj[node][k].edge == old_edge {
                self.adj[node][k] = new_entry;
                return;
            }
        }
        panic!("replace_adj: edge {} not found at node {}", old_edge, node);
    }

    #[inline]
    fn replace_edge_endpoint(&mut self, edge_id: usize, old_node: usize, new_node: usize) {
        let e = &mut self.edges[edge_id];
        if e.u == old_node {
            e.u = new_node;
        } else {
            debug_assert_eq!(e.v, old_node);
            e.v = new_node;
        }
    }

    pub fn apply_nni(&mut self, e_id: usize, eb: usize, ec: usize) {
        let u = self.edges[e_id].u;
        let v = self.edges[e_id].v;
        let nb = self.edges[eb].other(u);
        let nc = self.edges[ec].other(v);

        self.replace_adj(u, eb, AdjEntry { to: nc, edge: ec });
        self.replace_adj(v, ec, AdjEntry { to: nb, edge: eb });
        self.replace_adj(nb, eb, AdjEntry { to: v, edge: eb });
        self.replace_adj(nc, ec, AdjEntry { to: u, edge: ec });
        self.replace_edge_endpoint(eb, u, v);
        self.replace_edge_endpoint(ec, v, u);
    }

    pub fn apply_spr(&mut self, e_prune: usize, prune_child: usize, e_target: usize) {
        let u = self.edges[e_prune].other(prune_child);
        debug_assert_eq!(self.deg[u], 3);
        let (a1, a2) = self.other_two(u, e_prune);
        let e1 = a1.edge;
        let n1 = a1.to;
        let e2 = a2.edge;
        let n2 = a2.to;

        debug_assert!(e_target != e_prune && e_target != e1 && e_target != e2);

        self.replace_adj(n1, e1, AdjEntry { to: n2, edge: e1 });
        self.replace_adj(n2, e2, AdjEntry { to: n1, edge: e1 });
        self.edges[e1].u = n1;
        self.edges[e1].v = n2;

        let t1 = self.edges[e_target].u;
        let t2 = self.edges[e_target].v;

        self.edges[e_target].u = t1;
        self.edges[e_target].v = u;
        self.edges[e2].u = u;
        self.edges[e2].v = t2;

        self.replace_adj(t1, e_target, AdjEntry { to: u, edge: e_target });
        self.replace_adj(t2, e_target, AdjEntry { to: u, edge: e2 });

        self.adj[u][0] = AdjEntry {
            to: prune_child,
            edge: e_prune,
        };
        self.adj[u][1] = AdjEntry {
            to: t1,
            edge: e_target,
        };
        self.adj[u][2] = AdjEntry { to: t2, edge: e2 };
        self.deg[u] = 3;
    }

    pub fn compute_avg_workspace(&self, dm: &DistanceMatrix, balanced: bool) -> AvgWorkspace {
        let mut ws = AvgWorkspace::new(self.n_leaves);
        ws.recompute(self, dm, balanced);
        ws
    }

    pub fn assign_balls_lengths(&mut self, dm: &DistanceMatrix) -> f64 {
        if self.n_leaves == 2 {
            let d = dm.get(0, 1);
            self.edges[0].length = d;
            return d;
        }
        let ws = self.compute_avg_workspace(dm, true);
        self.assign_balls_from_ws(&ws)
    }

    pub fn assign_balls_from_ws(&mut self, ws: &AvgWorkspace) -> f64 {
        let mut total = 0.0;
        for eid in 0..self.edges.len() {
            let u = self.edges[eid].u;
            let v = self.edges[eid].v;
            let len = if self.deg[u] == 1 {
                let (a, b) = self.other_two(v, eid);
                0.5 * (ws.get_by_edge(eid, a.edge)
                    + ws.get_by_edge(eid, b.edge)
                    - ws.get_by_edge(a.edge, b.edge))
            } else if self.deg[v] == 1 {
                let (a, b) = self.other_two(u, eid);
                0.5 * (ws.get_by_edge(eid, a.edge)
                    + ws.get_by_edge(eid, b.edge)
                    - ws.get_by_edge(a.edge, b.edge))
            } else {
                let (a, b) = self.other_two(u, eid);
                let (c, d) = self.other_two(v, eid);
                0.25 * (ws.get_by_edge(a.edge, c.edge)
                    + ws.get_by_edge(b.edge, d.edge)
                    + ws.get_by_edge(a.edge, d.edge)
                    + ws.get_by_edge(b.edge, c.edge))
                    - 0.5 * (ws.get_by_edge(a.edge, b.edge) + ws.get_by_edge(c.edge, d.edge))
            };
            self.edges[eid].length = len;
            total += len;
        }
        total
    }

    pub fn assign_ols_lengths(&mut self, dm: &DistanceMatrix) -> f64 {
        if self.n_leaves == 2 {
            let d = dm.get(0, 1);
            self.edges[0].length = d;
            return d;
        }
        let ws = self.compute_avg_workspace(dm, false);
        self.assign_ols_from_ws(&ws)
    }

    pub fn assign_ols_from_ws(&mut self, ws: &AvgWorkspace) -> f64 {
        let n = self.n_leaves;
        let mut total = 0.0;
        for eid in 0..self.edges.len() {
            let u = self.edges[eid].u;
            let v = self.edges[eid].v;
            let len = if self.deg[u] == 1 {
                let (a, b) = self.other_two(v, eid);
                0.5 * (ws.get_by_edge(eid, a.edge)
                    + ws.get_by_edge(eid, b.edge)
                    - ws.get_by_edge(a.edge, b.edge))
            } else if self.deg[v] == 1 {
                let (a, b) = self.other_two(u, eid);
                0.5 * (ws.get_by_edge(eid, a.edge)
                    + ws.get_by_edge(eid, b.edge)
                    - ws.get_by_edge(a.edge, b.edge))
            } else {
                let (a, b) = self.other_two(u, eid);
                let (c, d) = self.other_two(v, eid);
                let sa = ws.subtree_size_by_edge(a.edge, a.to, n) as f64;
                let sb = ws.subtree_size_by_edge(b.edge, b.to, n) as f64;
                let sc = ws.subtree_size_by_edge(c.edge, c.to, n) as f64;
                let sd = ws.subtree_size_by_edge(d.edge, d.to, n) as f64;
                let lam = (sa * sd + sb * sc) / ((sa + sb) * (sc + sd));
                0.5 * (lam * (ws.get_by_edge(a.edge, c.edge) + ws.get_by_edge(b.edge, d.edge))
                    + (1.0 - lam)
                        * (ws.get_by_edge(a.edge, d.edge) + ws.get_by_edge(b.edge, c.edge))
                    - (ws.get_by_edge(a.edge, b.edge) + ws.get_by_edge(c.edge, d.edge)))
            };
            self.edges[eid].length = len;
            total += len;
        }
        total
    }

    #[allow(dead_code)]
    pub fn total_length(&self) -> f64 {
        self.edges.iter().map(|e| e.length).sum()
    }

    pub fn bme_length_from_ws(&self, ws: &AvgWorkspace) -> f64 {
        let mut total = 0.0;
        for eid in 0..self.edges.len() {
            let u = self.edges[eid].u;
            let v = self.edges[eid].v;
            let len = if self.deg[u] == 1 {
                let (a, b) = self.other_two(v, eid);
                0.5 * (ws.get_by_edge(eid, a.edge)
                    + ws.get_by_edge(eid, b.edge)
                    - ws.get_by_edge(a.edge, b.edge))
            } else if self.deg[v] == 1 {
                let (a, b) = self.other_two(u, eid);
                0.5 * (ws.get_by_edge(eid, a.edge)
                    + ws.get_by_edge(eid, b.edge)
                    - ws.get_by_edge(a.edge, b.edge))
            } else {
                let (a, b) = self.other_two(u, eid);
                let (c, d) = self.other_two(v, eid);
                0.25 * (ws.get_by_edge(a.edge, c.edge)
                    + ws.get_by_edge(b.edge, d.edge)
                    + ws.get_by_edge(a.edge, d.edge)
                    + ws.get_by_edge(b.edge, c.edge))
                    - 0.5 * (ws.get_by_edge(a.edge, b.edge) + ws.get_by_edge(c.edge, d.edge))
            };
            total += len;
        }
        total
    }

    pub fn internal_bipartitions(&self) -> Vec<(usize, Vec<u64>)> {
        let mut order = Vec::new();
        let mut stack = Vec::new();
        let mut bitsets = Vec::new();
        let mut res = Vec::with_capacity(self.n_leaves.saturating_sub(3));
        self.visit_internal_bipartitions(&mut order, &mut stack, &mut bitsets, |e, bs| {
            res.push((e, bs.to_vec()));
        });
        res
    }

    /// Zero-allocation traversal of internal bipartitions using caller-owned scratch buffers.
    pub fn visit_internal_bipartitions<F: FnMut(usize, &[u64])>(
        &self,
        order: &mut Vec<(usize, usize)>,
        stack: &mut Vec<(usize, usize)>,
        bitsets: &mut Vec<u64>,
        mut f: F,
    ) {
        let n = self.n_leaves;
        if n <= 3 {
            return;
        }
        let words = n.div_ceil(64);
        let e_root = self.adj[0][0].edge;
        let root_int = self.adj[0][0].to;
        let e_cnt = self.edges.len();

        order.clear();
        stack.clear();
        stack.push((e_root, root_int));
        while let Some((e, node)) = stack.pop() {
            order.push((e, node));
            if self.deg[node] == 3 {
                let (c1, c2) = self.other_two(node, e);
                stack.push((c1.edge, c1.to));
                stack.push((c2.edge, c2.to));
            }
        }

        let need = e_cnt * words;
        bitsets.clear();
        bitsets.resize(need, 0u64);

        for &(e, node) in order.iter().rev() {
            let e_off = e * words;
            if self.deg[node] == 1 {
                bitsets[e_off + (node >> 6)] |= 1u64 << (node & 63);
            } else {
                let (c1, c2) = self.other_two(node, e);
                let c1_off = c1.edge * words;
                let c2_off = c2.edge * words;
                for w in 0..words {
                    bitsets[e_off + w] = bitsets[c1_off + w] | bitsets[c2_off + w];
                }
                if e != e_root {
                    f(e, &bitsets[e_off..e_off + words]);
                }
            }
        }
    }

    pub fn to_newick(&self, precision: usize, abs_bl_for_boot: bool) -> String {
        self.newick_at_leaf(0, precision, abs_bl_for_boot)
    }

    /// Stock BioNJ orders each join by decreasing surviving input slot and
    /// keeps the larger slot. The final three slots are printed in ascending
    /// order, then rerooted along the left spine of the last subtree.
    /// Only call on a native, unmodified BioNJ builder result. Internal node
    /// IDs are chronological and each node's first two edges are its children.
    pub fn into_bionj_newick(mut self, precision: usize) -> String {
        if self.n_leaves < 3 {
            return self.to_newick(precision, false);
        }
        let last = self.n_leaves - 1;
        let center = self.adj.len() - 1;
        let mut slot: Vec<_> = (0..self.adj.len()).collect();
        for node in self.n_leaves..center {
            let edges = &mut self.adj[node];
            debug_assert!(edges[0].to < node && edges[1].to < node && edges[2].to > node);
            if slot[edges[0].to] < slot[edges[1].to] {
                edges.swap(0, 1);
            }
            slot[node] = slot[edges[0].to];
            if slot[node] == last {
                // On rerooting, the old parent replaces the left child.
                edges.swap(0, 2);
            }
        }
        self.adj[center].sort_unstable_by_key(|edge| slot[edge.to]);
        self.newick_at_leaf(last, precision, false)
    }

    fn newick_at_leaf(&self, leaf: usize, precision: usize, abs_bl_for_boot: bool) -> String {
        let mut out = String::with_capacity(self.n_leaves * 24);
        if self.n_leaves == 2 {
            out.push('(');
            out.push_str(&self.names[0]);
            out.push_str(":0,");
            out.push_str(&self.names[1]);
            out.push(':');
            write_fmt_bl(&mut out, self.edges[0].length, precision, abs_bl_for_boot);
            out.push_str(");");
            return out;
        }

        let e0 = self.adj[leaf][0].edge;
        let r = self.adj[leaf][0].to;
        let (c1, c2) = self.other_two(r, e0);

        out.push('(');
        self.write_subtree(c1.to, c1.edge, precision, abs_bl_for_boot, &mut out);
        out.push(',');
        self.write_subtree(c2.to, c2.edge, precision, abs_bl_for_boot, &mut out);
        out.push(',');
        out.push_str(&self.names[leaf]);
        out.push(':');
        write_fmt_bl(&mut out, self.edges[e0].length, precision, abs_bl_for_boot);
        out.push_str(");");
        out
    }

    fn write_subtree(
        &self,
        node: usize,
        in_edge: usize,
        precision: usize,
        abs_bl_for_boot: bool,
        out: &mut String,
    ) {
        if self.deg[node] == 1 {
            out.push_str(&self.names[node]);
        } else {
            let (c1, c2) = self.other_two(node, in_edge);
            out.push('(');
            self.write_subtree(c1.to, c1.edge, precision, abs_bl_for_boot, out);
            out.push(',');
            self.write_subtree(c2.to, c2.edge, precision, abs_bl_for_boot, out);
            out.push(')');
            if let Some(sup) = self.edges[in_edge].support {
                let _ = write!(out, "{}", sup);
            }
        }
        out.push(':');
        write_fmt_bl(out, self.edges[in_edge].length, precision, abs_bl_for_boot);
    }

    pub fn from_newick(root: &NewickNode, names: &[String]) -> Result<Self, String> {
        let n = names.len();
        let name_map = build_name_index(names)?;

        if n == 2 {
            let mut leaves = Vec::new();
            collect_newick_leaves(root, &name_map, &mut leaves)?;
            if leaves.len() != 2 {
                return Err(format!(
                    "User tree has {} leaves, expected 2.",
                    leaves.len()
                ));
            }
            return Ok(Tree::two_leaf(names.to_vec(), 0.0));
        }

        let mut raw_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut seen_leaf = vec![false; n];
        let mut next_int = n;

        fn build_rec(
            nd: &NewickNode,
            name_map: &HashMap<String, usize>,
            seen_leaf: &mut [bool],
            raw_adj: &mut Vec<Vec<(usize, f64)>>,
            next_int: &mut usize,
        ) -> Result<usize, String> {
            if nd.children.is_empty() {
                let lbl = nd
                    .label
                    .as_deref()
                    .ok_or_else(|| "User tree contains an unlabeled leaf.".to_string())?;
                let &idx = name_map
                    .get(lbl)
                    .ok_or_else(|| format!("User tree taxon '{}' not found in dataset.", lbl))?;
                if seen_leaf[idx] {
                    return Err(format!("Duplicate taxon '{}' in user tree.", lbl));
                }
                seen_leaf[idx] = true;
                return Ok(idx);
            }
            if nd.children.len() == 1 {
                return build_rec(&nd.children[0], name_map, seen_leaf, raw_adj, next_int);
            }

            let mut child_ids = Vec::with_capacity(nd.children.len());
            for ch in &nd.children {
                let cid = build_rec(ch, name_map, seen_leaf, raw_adj, next_int)?;
                child_ids.push((cid, ch.length.unwrap_or(0.0)));
            }

            let cur = *next_int;
            *next_int += 1;
            raw_adj.push(Vec::new());
            if child_ids.len() <= 3 {
                for (cid, bl) in child_ids {
                    raw_adj[cur].push((cid, bl));
                    raw_adj[cid].push((cur, bl));
                }
                Ok(cur)
            } else {
                let mut prev = cur;
                raw_adj[prev].push(child_ids[0]);
                raw_adj[child_ids[0].0].push((prev, child_ids[0].1));
                for k in 1..(child_ids.len() - 2) {
                    let mid = *next_int;
                    *next_int += 1;
                    raw_adj.push(Vec::new());
                    raw_adj[prev].push((mid, 0.0));
                    raw_adj[mid].push((prev, 0.0));
                    raw_adj[mid].push(child_ids[k]);
                    raw_adj[child_ids[k].0].push((mid, child_ids[k].1));
                    prev = mid;
                }
                for &(cid, bl) in &child_ids[child_ids.len() - 2..] {
                    raw_adj[prev].push((cid, bl));
                    raw_adj[cid].push((prev, bl));
                }
                Ok(cur)
            }
        }

        let root_id = build_rec(root, &name_map, &mut seen_leaf, &mut raw_adj, &mut next_int)?;
        for (i, &s) in seen_leaf.iter().enumerate() {
            if !s {
                return Err(format!("Dataset taxon '{}' missing from user tree.", names[i]));
            }
        }

        let mut suppressed = vec![false; raw_adj.len()];
        if raw_adj[root_id].len() == 2 {
            let (a, la) = raw_adj[root_id][0];
            let (b, lb) = raw_adj[root_id][1];
            let lab = la + lb;
            for entry in &mut raw_adj[a] {
                if entry.0 == root_id {
                    *entry = (b, lab);
                }
            }
            for entry in &mut raw_adj[b] {
                if entry.0 == root_id {
                    *entry = (a, lab);
                }
            }
            raw_adj[root_id].clear();
            suppressed[root_id] = true;
        }

        let mut idx = n;
        while idx < raw_adj.len() {
            while raw_adj[idx].len() > 3 {
                let (c1, l1) = raw_adj[idx].pop().unwrap();
                let (c2, l2) = raw_adj[idx].pop().unwrap();
                let mid = raw_adj.len();
                raw_adj.push(vec![(idx, 0.0), (c1, l1), (c2, l2)]);
                suppressed.push(false);
                raw_adj[idx].push((mid, 0.0));
                for e in &mut raw_adj[c1] {
                    if e.0 == idx {
                        e.0 = mid;
                    }
                }
                for e in &mut raw_adj[c2] {
                    if e.0 == idx {
                        e.0 = mid;
                    }
                }
            }
            idx += 1;
        }

        let mut remap = vec![usize::MAX; raw_adj.len()];
        for (i, slot) in remap.iter_mut().enumerate().take(n) {
            *slot = i;
        }
        let mut cur_id = n;
        for i in n..raw_adj.len() {
            if !suppressed[i] && !raw_adj[i].is_empty() {
                if raw_adj[i].len() != 3 {
                    return Err(format!(
                        "User tree internal node has degree {} (expected 3).",
                        raw_adj[i].len()
                    ));
                }
                remap[i] = cur_id;
                cur_id += 1;
            }
        }
        if cur_id != 2 * n - 2 {
            return Err(format!(
                "User tree has {} nodes after unrooting, expected {}.",
                cur_id,
                2 * n - 2
            ));
        }

        let mut tree = Tree::with_leaves(names.to_vec());
        for u in 0..raw_adj.len() {
            if remap[u] == usize::MAX {
                continue;
            }
            for &(v, bl) in &raw_adj[u] {
                if u < v && remap[v] != usize::MAX {
                    tree.add_edge(remap[u], remap[v], bl);
                }
            }
        }
        Ok(tree)
    }
}

fn collect_newick_leaves(
    nd: &NewickNode,
    name_map: &HashMap<String, usize>,
    out: &mut Vec<usize>,
) -> Result<(), String> {
    if nd.children.is_empty() {
        let lbl = nd
            .label
            .as_deref()
            .ok_or_else(|| "Unlabeled leaf in user tree.".to_string())?;
        let &id = name_map
            .get(lbl)
            .ok_or_else(|| format!("Unknown taxon '{}' in user tree.", lbl))?;
        out.push(id);
    } else {
        for ch in &nd.children {
            collect_newick_leaves(ch, name_map, out)?;
        }
    }
    Ok(())
}

#[inline]
fn write_fmt_bl(out: &mut String, val: f64, precision: usize, abs_val: bool) {
    let mut v = if abs_val { val.abs() } else { val };
    if v.abs() < 1e-15 {
        v = 0.0;
    }
    let _ = write!(out, "{:.*}", precision, v);
}
