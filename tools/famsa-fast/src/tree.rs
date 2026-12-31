use crate::cuda_loader::CudaBackend;
use crate::lcs::{
    calc_dist_f64, calc_pid_f32, cpu_lcs_one_vs_targets, pack_seqs_flat,
};
use crate::params::{DistanceMeasure, GuideTreeHeuristic, GuideTreeMethod, MedoidParams};
use crate::rng::Mt19937;
use crate::sequence::Sequence;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};

/// Guide tree node: (-1, -1) for leaves 0..N-1, (left, right) for internal nodes N..2N-2.
pub type TreeNode = (i32, i32);
pub type TreeStructure = Vec<TreeNode>;

#[derive(Clone, Copy)]
pub struct MstEdge {
    pub u: u32,
    pub v: u32,
    pub dist: f64,
}

#[inline]
fn pack_pair_key(u: u32, v: u32) -> u64 {
    let a = u.min(v);
    let b = u.max(v);
    // FAMSA 2.5.2 prefers the larger canonical pair at equal distance.
    // Invert the packed ID so every CPU and GPU minimum uses the same order.
    !(((a as u64) << 32) | (b as u64))
}

#[inline]
pub fn tri_idx(i: usize, j: usize) -> usize {
    if i >= j {
        j + (i * (i - 1)) / 2
    } else {
        i + (j * (j - 1)) / 2
    }
}

struct Dsu {
    parent: Vec<u32>,
    sz: Vec<u32>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            sz: vec![1u32; n],
        }
    }
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = self.parent[x as usize];
        }
        x
    }
    fn unite(&mut self, a: u32, b: u32) -> bool {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return false;
        }
        if self.sz[ra as usize] < self.sz[rb as usize] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb as usize] = ra;
        self.sz[ra as usize] += self.sz[rb as usize];
        true
    }
}

/// Convert N-1 MST edges into exact Kruskal single-linkage binary guide tree of length 2N-1.
pub fn mst_edges_to_tree(n_seqs: usize, edges: Vec<MstEdge>) -> TreeStructure {
    linkage_tree(n_seqs, edges, false)
}

// Root the unoriented MST at Prim's starting leaf (0). This works for
// unordered GPU edges too. Peel non-root leaves in O(n) time and space:
// the XOR of a leaf's remaining neighbours is its single parent.
fn rooted_parents(n: usize, edges: &[MstEdge]) -> Vec<u32> {
    let mut degree = vec![0u32; n];
    let mut neighbour = vec![0u32; n];
    for e in edges {
        degree[e.u as usize] += 1;
        degree[e.v as usize] += 1;
        neighbour[e.u as usize] ^= e.v;
        neighbour[e.v as usize] ^= e.u;
    }
    let mut leaves: Vec<_> = (1..n).filter(|&i| degree[i] == 1).collect();
    while let Some(i) = leaves.pop() {
        let p = neighbour[i] as usize;
        neighbour[p] ^= i as u32;
        degree[p] -= 1;
        if p != 0 && degree[p] == 1 {
            leaves.push(p);
        }
    }
    neighbour
}

fn linkage_tree(n_seqs: usize, mut edges: Vec<MstEdge>, slink: bool) -> TreeStructure {
    // The undirected hierarchy agrees, but progressive DP can distinguish
    // left from right. Prim enters a component through its root-facing edge.
    // SLINK retains the largest sorted leaf ID as the surviving pointer.
    let mut order = if slink {
        (0..n_seqs as u32).collect::<Vec<_>>()
    } else {
        rooted_parents(n_seqs, &edges)
    };
    edges.sort_by(|a, b| {
        a.dist
            .total_cmp(&b.dist)
            .then_with(|| pack_pair_key(a.u, a.v).cmp(&pack_pair_key(b.u, b.v)))
    });

    let mut dsu = Dsu::new(n_seqs);
    let mut comp_node: Vec<i32> = (0..n_seqs as i32).collect();
    let mut tree: TreeStructure = vec![(-1, -1); n_seqs];
    tree.reserve(n_seqs);

    for e in edges {
        let ra = dsu.find(e.u);
        let rb = dsu.find(e.v);
        if ra == rb {
            continue;
        }
        let na = comp_node[ra as usize];
        let nb = comp_node[rb as usize];
        let new_id = tree.len() as i32;
        let reverse = if slink {
            order[ra as usize] > order[rb as usize]
        } else {
            order[e.u as usize] == e.v
        };
        tree.push(if reverse { (nb, na) } else { (na, nb) });
        dsu.unite(ra, rb);
        let new_r = dsu.find(ra);
        if slink {
            order[new_r as usize] = order[ra as usize].max(order[rb as usize]);
        }
        comp_node[new_r as usize] = new_id;
    }
    tree
}

/// Exact CPU Parallel Length-Pruned Prim MST with precomputed pow075 LUT and AVX-512/AVX2 SIMD LCS.
/// Evaluates each pair at most once (with exact length-bound pruning) and produces mathematically
/// identical MST edges and total weight to GPU Boruvka MST (0.0 diff).
pub fn cpu_boruvka_mst(seqs: &[&Sequence], measure: DistanceMeasure) -> Vec<MstEdge> {
    let n = seqs.len();
    if n < 2 {
        return Vec::new();
    }
    let lens: Vec<u32> = seqs.iter().map(|s| s.data.len() as u32).collect();
    let max_len = lens.iter().copied().max().unwrap_or(0) as usize;

    // Precompute pow(indel, 0.75) LUT once (eliminates all libm pow() calls in inner loop!)
    let pow075_lut: Vec<f64> = if measure == DistanceMeasure::Indel075DivLcs {
        (0..=(2 * max_len + 1)).map(|k| (k as f64).powf(0.75)).collect()
    } else {
        Vec::new()
    };

    #[inline(always)]
    fn dist_lut(lcs: u32, l1: u32, l2: u32, measure: DistanceMeasure, lut: &[f64]) -> f64 {
        if lcs == 0 {
            return f64::from_bits(f64::MAX.to_bits() - 1);
        }
        let indel = (l1 + l2 - 2 * lcs) as usize;
        match measure {
            DistanceMeasure::Indel075DivLcs => lut[indel] / (lcs as f64),
            DistanceMeasure::IndelDivLcs => (indel as f64) / (lcs as f64),
        }
    }

    #[inline(always)]
    fn min_dist_lut(l1: u32, l2: u32, measure: DistanceMeasure, lut: &[f64]) -> f64 {
        let min_l = l1.min(l2);
        let max_l = l1.max(l2);
        if min_l == 0 {
            return f64::from_bits(f64::MAX.to_bits() - 1);
        }
        let diff = (max_l - min_l) as usize;
        match measure {
            DistanceMeasure::Indel075DivLcs => lut[diff] / (min_l as f64),
            DistanceMeasure::IndelDivLcs => (diff as f64) / (min_l as f64),
        }
    }

    // Group adjacent identical sequences (seqs is sorted by length desc, then lexicographically).
    // Duplicate-skip theorem: if x > cur has identical data and was already relaxed, then for
    // every remaining u, dist(x, u) == dist(cur, u) and pack_pair_key(x, u) < pack_pair_key(cur, u),
    // so relaxing cur cannot update any distance or tie-break key.
    let mut dup_group = vec![0u32; n];
    let mut n_groups = 1usize;
    for i in 1..n {
        if seqs[i].data != seqs[i - 1].data {
            n_groups += 1;
        }
        dup_group[i] = (n_groups - 1) as u32;
    }
    let mut group_max_visited = vec![-1i32; n_groups];

    let mut edges: Vec<MstEdge> = Vec::with_capacity(n - 1);

    let avail_cpus = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1);
    let n_threads = rayon::current_num_threads().min(avail_cpus).max(1);
    let max_w = max_len.div_ceil(64).max(1);
    let work_est = (n as u64) * (n as u64) * (max_w as u64);
    let use_pm_isa = unsafe { crate::lcs::famsa_cpu_detect_isa() == 1 };
    let pm_max_w: usize = if use_pm_isa {
        std::env::var("FAMSA_CPU_PM_MAX_W")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .min(10)
    } else {
        0
    };
    let disable_comp_filter = std::env::var("FAMSA_CPU_NO_COMP_FILTER")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let prof_cpu = std::env::var("FAMSA_CPU_PROF")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    // Precompute exact 20-AA histograms (symbols 0..19, matching famsa_cpu_build_bitmasks_u64)
    // for exact L1 LCS upper-bound pruning: LCS(A,B) <= sum_{c<20} min(cnt_A[c], cnt_B[c]).
    let (all_hist, use_comp_filter): (Vec<[u8; 32]>, bool) = if !disable_comp_filter {
        let mut hists = vec![[0u8; 32]; n];
        let mut ok = true;
        for (i, s) in seqs.iter().enumerate() {
            let mut cnt = [0u32; 20];
            for &sym in &s.data {
                if sym < 20 {
                    cnt[sym as usize] += 1;
                }
            }
            for c in 0..20 {
                if cnt[c] > 255 {
                    ok = false;
                    break;
                }
                hists[i][c] = cnt[c] as u8;
            }
            if !ok {
                break;
            }
        }
        if ok {
            (hists, true)
        } else {
            (Vec::new(), false)
        }
    } else {
        (Vec::new(), false)
    };
    let lut_c_ptr: *const f64 = if measure == DistanceMeasure::Indel075DivLcs {
        pow075_lut.as_ptr()
    } else {
        std::ptr::null()
    };

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn compact_partition(
        my_u: &mut Vec<u32>,
        my_len: &mut Vec<u32>,
        my_ptr: &mut Vec<*const u8>,
        my_hist: &mut Vec<[u8; 32]>,
        my_d: &mut Vec<f64>,
        my_k: &mut Vec<u64>,
        my_p: &mut Vec<u32>,
        removed: &mut usize,
    ) {
        if *removed * 4 < my_len.len() || *removed < 32 {
            return;
        }
        let has_hist = !my_hist.is_empty();
        let mut dst = 0usize;
        for src in 0..my_len.len() {
            if my_len[src] != u32::MAX {
                my_u[dst] = my_u[src];
                my_len[dst] = my_len[src];
                my_ptr[dst] = my_ptr[src];
                if has_hist {
                    my_hist[dst] = my_hist[src];
                }
                my_d[dst] = my_d[src];
                my_k[dst] = my_k[src];
                my_p[dst] = my_p[src];
                dst += 1;
            }
        }
        my_u.truncate(dst);
        my_len.truncate(dst);
        my_ptr.truncate(dst);
        if has_hist {
            my_hist.truncate(dst);
        }
        my_d.truncate(dst);
        my_k.truncate(dst);
        my_p.truncate(dst);
        *removed = 0;
    }

    #[inline(always)]
    fn rescan_best(
        my_u: &[u32],
        my_d: &[f64],
        my_k: &[u64],
        my_p: &[u32],
    ) -> (f64, u64, usize, u32, u32) {
        let mut best_d = f64::MAX;
        let mut best_k = u64::MAX;
        let mut best_pos = 0usize;
        let mut found = false;
        for (pos, &du) in my_d.iter().enumerate() {
            if du <= best_d && (du < best_d || my_k[pos] < best_k) {
                best_d = du;
                best_k = my_k[pos];
                best_pos = pos;
                found = true;
            }
        }
        if found {
            (best_d, best_k, best_pos, my_u[best_pos], my_p[best_pos])
        } else {
            (f64::MAX, u64::MAX, 0, 0, 0)
        }
    }

    // Single-threaded fast path (skip thread-spawn overhead on tiny work)
    if n_threads == 1 || n < 256 || work_est < 4_000_000 {
        let mut rem_u: Vec<u32> = (1..n as u32).collect();
        let mut rem_len: Vec<u32> = (1..n).map(|i| lens[i]).collect();
        let mut rem_ptr: Vec<*const u8> = (1..n).map(|i| seqs[i].data.as_ptr()).collect();
        let mut rem_hist: Vec<[u8; 32]> = if use_comp_filter {
            (1..n).map(|i| all_hist[i]).collect()
        } else {
            Vec::new()
        };
        let mut rem_d: Vec<f64> = vec![f64::MAX; n - 1];
        let mut rem_k: Vec<u64> = vec![u64::MAX; n - 1];
        let mut rem_p: Vec<u32> = vec![0u32; n - 1];
        let mut removed = 0usize;

        let mut cur: usize = 0;
        let mut u_buf = Vec::<u64>::new();
        let mut pair_buf = Vec::<u64>::new();
        let mut ptrs_buf = vec![std::ptr::null::<u8>(); n - 1];
        let mut lens_buf = vec![0u32; n - 1];
        let mut lcs_buf = Vec::<u32>::new();
        let mut idx_buf = vec![0u32; n - 1];
        let mut tot_pass_len = 0u64;
        let mut tot_pass_comp = 0u64;
        let mut pm_steps = 0u64;
        let mut non_noop_steps = 0usize;
        let mut probe_steps = 0usize;
        let mut probe_pass_len = 0u64;
        let mut probe_pass_comp = 0u64;
        let mut comp_active = false;
        let mut comp_probing = use_comp_filter;

        for _step in 0..(n - 1) {
            let gid = dup_group[cur] as usize;
            let is_noop = group_max_visited[gid] > cur as i32;
            if !is_noop {
                group_max_visited[gid] = cur as i32;
                let q_seq = seqs[cur].data.as_slice();
                let q_len = lens[cur];
                let w = q_len.div_ceil(64).max(1);
                u_buf.resize(25 * w as usize, 0);
                unsafe {
                    crate::lcs::famsa_cpu_build_bitmasks_u64(q_seq.as_ptr(), q_len, u_buf.as_mut_ptr(), w);
                }

                non_noop_steps += 1;
                if use_comp_filter
                    && !comp_active
                    && !comp_probing
                    && (non_noop_steps == 256 || (non_noop_steps > 256 && (non_noop_steps & 2047) == 0))
                {
                    comp_probing = true;
                    probe_steps = 0;
                    probe_pass_len = 0;
                    probe_pass_comp = 0;
                }
                let step_use_comp = comp_active || comp_probing;

                let kept: usize = if step_use_comp {
                    let mut plen = 0u64;
                    let k = unsafe {
                        crate::lcs::famsa_cpu_filter_prim_u8(
                            all_hist[cur].as_ptr(),
                            q_len,
                            rem_hist.as_ptr() as *const u8,
                            rem_len.as_ptr(),
                            rem_ptr.as_ptr(),
                            rem_d.as_ptr(),
                            rem_len.len() as u32,
                            lut_c_ptr,
                            idx_buf.as_mut_ptr(),
                            ptrs_buf.as_mut_ptr(),
                            lens_buf.as_mut_ptr(),
                            &mut plen,
                        ) as usize
                    };
                    tot_pass_len += plen;
                    tot_pass_comp += k as u64;
                    if comp_probing {
                        probe_steps += 1;
                        probe_pass_len += plen;
                        probe_pass_comp += k as u64;
                        if probe_steps >= 16 {
                            comp_probing = false;
                            if probe_pass_len > 0 {
                                let pruned_pct =
                                    100.0 * (1.0 - (probe_pass_comp as f64) / (probe_pass_len as f64));
                                comp_active = pruned_pct >= 12.0;
                            }
                        }
                    }
                    k
                } else {
                    let mut k = 0usize;
                    let mut prev_l = u32::MAX;
                    let mut lb = 0.0f64;
                    for pos in 0..rem_len.len() {
                        let l_u = rem_len[pos];
                        if l_u == u32::MAX {
                            continue;
                        }
                        if l_u != prev_l {
                            prev_l = l_u;
                            lb = min_dist_lut(q_len, l_u, measure, &pow075_lut);
                        }
                        if lb <= rem_d[pos] {
                            idx_buf[k] = pos as u32;
                            ptrs_buf[k] = rem_ptr[pos];
                            lens_buf[k] = l_u;
                            k += 1;
                        }
                    }
                    tot_pass_len += k as u64;
                    tot_pass_comp += k as u64;
                    k
                };
                if kept > 0 {
                    let pm_ptr = if (w as usize) <= pm_max_w && kept >= 512 {
                        pair_buf.resize(24 * 24 * (w as usize) * 2, 0);
                        unsafe {
                            crate::lcs::famsa_cpu_build_pair_masks_u128(
                                u_buf.as_ptr(),
                                w,
                                pair_buf.as_mut_ptr(),
                            );
                        }
                        pm_steps += 1;
                        pair_buf.as_ptr()
                    } else {
                        std::ptr::null()
                    };
                    lcs_buf.resize(kept, 0);
                    unsafe {
                        crate::lcs::famsa_cpu_lcs_one_vs_many_pm(
                            u_buf.as_ptr(),
                            pm_ptr,
                            w,
                            ptrs_buf.as_ptr(),
                            lens_buf.as_ptr(),
                            kept as u32,
                            lcs_buf.as_mut_ptr(),
                        );
                    }
                    for k in 0..kept {
                        let pos = idx_buf[k] as usize;
                        let u = rem_u[pos];
                        let d = dist_lut(lcs_buf[k], q_len, lens_buf[k], measure, &pow075_lut);
                        let key = pack_pair_key(cur as u32, u);
                        if d < rem_d[pos] || (d == rem_d[pos] && key < rem_k[pos]) {
                            rem_d[pos] = d;
                            rem_k[pos] = key;
                            rem_p[pos] = cur as u32;
                        }
                    }
                }
            }

            let (d_edge, _, best_pos, next_u, par) = rescan_best(&rem_u, &rem_d, &rem_k, &rem_p);
            rem_len[best_pos] = u32::MAX;
            rem_d[best_pos] = f64::INFINITY;
            removed += 1;
            compact_partition(&mut rem_u, &mut rem_len, &mut rem_ptr, &mut rem_hist, &mut rem_d, &mut rem_k, &mut rem_p, &mut removed);
            edges.push(MstEdge { u: par.min(next_u), v: par.max(next_u), dist: d_edge });
            cur = next_u as usize;
        }
        if prof_cpu {
            let pct = if tot_pass_len > 0 {
                100.0 * (1.0 - (tot_pass_comp as f64) / (tot_pass_len as f64))
            } else {
                0.0
            };
            eprintln!(
                "[famsa_cpu_prof] mode=1t n={} pass_len={} pass_comp={} comp_pruned={:.2}% pm_steps={}",
                n, tot_pass_len, tot_pass_comp, pct, pm_steps
            );
        }
        return edges;
    }

    // Hybrid spin-yield persistent parallel Prim MST:
    // Main thread owns partition 0 and (n_workers - 1) helper threads own partitions 1..n_workers,
    // so total active threads <= n_workers <= available_parallelism (never oversubscribed).
    // Preserves descending length order via tombstone compaction so SIMD blocks have uniform lengths
    // and length-pruning lower bounds can be cached across equal-length runs with zero serial work.
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let n_workers = n_threads.min(n / 64).max(1);
    let mut part_u: Vec<Vec<u32>> = vec![Vec::new(); n_workers];
    let mut part_len: Vec<Vec<u32>> = vec![Vec::new(); n_workers];
    let mut part_hist: Vec<Vec<[u8; 32]>> = vec![Vec::new(); n_workers];
    let mut part_d: Vec<Vec<f64>> = vec![Vec::new(); n_workers];
    let mut part_k: Vec<Vec<u64>> = vec![Vec::new(); n_workers];
    let mut part_p: Vec<Vec<u32>> = vec![Vec::new(); n_workers];
    for i in 1..n {
        let w_id = (i - 1) % n_workers;
        part_u[w_id].push(i as u32);
        part_len[w_id].push(lens[i]);
        if use_comp_filter {
            part_hist[w_id].push(all_hist[i]);
        }
        part_d[w_id].push(f64::MAX);
        part_k[w_id].push(u64::MAX);
        part_p[w_id].push(0u32);
    }

    let shared_u_buf = vec![0u64; 25 * max_w];
    let pm_words = max_w.min(pm_max_w);
    let shared_pm_buf = vec![0u64; 24 * 24 * pm_words * 2];
    let shared_cur = AtomicUsize::new(0);
    let shared_w = AtomicUsize::new(1);
    let shared_has_pm = AtomicBool::new(false);
    let shared_use_comp = AtomicBool::new(use_comp_filter);
    let shared_noop = AtomicBool::new(false);
    let shared_epoch = AtomicUsize::new(0);
    let shared_stop = AtomicBool::new(false);
    let shared_remove_worker = AtomicUsize::new(usize::MAX);
    let shared_remove_pos = AtomicUsize::new(0);

    // Per-worker completion flag + best candidate in one private 64-byte cache line
    // (eliminates multi-socket atomic fetch_add contention on every Prim iteration).
    #[repr(align(64))]
    struct WorkerBest {
        done_epoch: AtomicUsize,
        d: f64,
        k: u64,
        pos: usize,
        u: u32,
        par: u32,
    }
    let mut worker_bests: Vec<WorkerBest> = (0..n_workers)
        .map(|_| WorkerBest {
            done_epoch: AtomicUsize::new(0),
            d: f64::MAX,
            k: u64::MAX,
            pos: 0,
            u: 0,
            par: 0,
        })
        .collect();

    let u_buf_ptr = shared_u_buf.as_ptr() as usize;
    let pm_buf_ptr = shared_pm_buf.as_ptr() as usize;
    let bests_ptr = worker_bests.as_mut_ptr() as usize;
    let lut_ref = pow075_lut.as_slice();
    let lut_ptr_usize = lut_c_ptr as usize;
    let all_hist_ref = all_hist.as_slice();
    let lens_ref = lens.as_slice();

    let mut main_u = std::mem::take(&mut part_u[0]);
    let mut main_len = std::mem::take(&mut part_len[0]);
    let mut main_hist = std::mem::take(&mut part_hist[0]);
    let mut main_ptr: Vec<*const u8> = main_u.iter().map(|&u| seqs[u as usize].data.as_ptr()).collect();
    let mut main_d = std::mem::take(&mut part_d[0]);
    let mut main_k = std::mem::take(&mut part_k[0]);
    let mut main_p = std::mem::take(&mut part_p[0]);
    let mut main_removed = 0usize;

    let prof_pass_len: Vec<std::sync::atomic::AtomicU64> =
        (0..n_workers).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
    let prof_pass_comp: Vec<std::sync::atomic::AtomicU64> =
        (0..n_workers).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
    let prof_work_ns: Vec<std::sync::atomic::AtomicU64> =
        (0..n_workers).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
    let mut prof_pm_steps = 0u64;

    std::thread::scope(|s| {
        for wid in 1..n_workers {
            let mut my_u = std::mem::take(&mut part_u[wid]);
            let mut my_len = std::mem::take(&mut part_len[wid]);
            let mut my_hist = std::mem::take(&mut part_hist[wid]);
            let mut my_d = std::mem::take(&mut part_d[wid]);
            let mut my_k = std::mem::take(&mut part_k[wid]);
            let mut my_p = std::mem::take(&mut part_p[wid]);
            let shared_cur = &shared_cur;
            let shared_w = &shared_w;
            let shared_has_pm = &shared_has_pm;
            let shared_use_comp = &shared_use_comp;
            let shared_noop = &shared_noop;
            let shared_epoch = &shared_epoch;
            let shared_stop = &shared_stop;
            let shared_remove_worker = &shared_remove_worker;
            let shared_remove_pos = &shared_remove_pos;
            let prof_pl = &prof_pass_len[wid];
            let prof_pc = &prof_pass_comp[wid];
            let prof_ns = &prof_work_ns[wid];

            s.spawn(move || {
                let mut my_ptr: Vec<*const u8> = my_u.iter().map(|&u| seqs[u as usize].data.as_ptr()).collect();
                let mut removed = 0usize;
                let cap = my_u.len();
                let mut ptrs_buf = vec![std::ptr::null::<u8>(); cap];
                let mut lens_buf = vec![0u32; cap];
                let mut lcs_buf = Vec::<u32>::with_capacity(cap);
                let mut idx_buf = vec![0u32; cap];
                let mut local_epoch = 0usize;
                let mut cached_best = (f64::MAX, u64::MAX, 0usize, 0u32, 0u32);
                let mut w_pass_len = 0u64;
                let mut w_pass_comp = 0u64;
                let mut w_work_ns = 0u64;

                loop {
                    let mut spins = 0u32;
                    while shared_epoch.load(Ordering::Acquire) == local_epoch {
                        if shared_stop.load(Ordering::Relaxed) {
                            if prof_cpu {
                                prof_pl.store(w_pass_len, Ordering::Relaxed);
                                prof_pc.store(w_pass_comp, Ordering::Relaxed);
                                prof_ns.store(w_work_ns, Ordering::Relaxed);
                            }
                            return;
                        }
                        spins = spins.wrapping_add(1);
                        if (spins & 255) == 0 {
                            std::thread::yield_now();
                        } else {
                            std::hint::spin_loop();
                        }
                    }
                    let t_step = if prof_cpu { Some(std::time::Instant::now()) } else { None };
                    local_epoch += 1;

                    let is_remove_me = shared_remove_worker.load(Ordering::Relaxed) == wid;
                    if is_remove_me {
                        let rpos = shared_remove_pos.load(Ordering::Relaxed);
                        my_len[rpos] = u32::MAX;
                        my_d[rpos] = f64::INFINITY;
                        removed += 1;
                        compact_partition(&mut my_u, &mut my_len, &mut my_ptr, &mut my_hist, &mut my_d, &mut my_k, &mut my_p, &mut removed);
                    }

                    if shared_noop.load(Ordering::Relaxed) {
                        if is_remove_me {
                            cached_best = rescan_best(&my_u, &my_d, &my_k, &my_p);
                            unsafe {
                                let slot = (bests_ptr as *mut WorkerBest).add(wid);
                                (*slot).d = cached_best.0;
                                (*slot).k = cached_best.1;
                                (*slot).pos = cached_best.2;
                                (*slot).u = cached_best.3;
                                (*slot).par = cached_best.4;
                            }
                        }
                        if let Some(ts) = t_step {
                            w_work_ns += ts.elapsed().as_nanos() as u64;
                        }
                        unsafe {
                            let slot = (bests_ptr as *const WorkerBest).add(wid);
                            (*slot).done_epoch.store(local_epoch, Ordering::Release);
                        }
                        continue;
                    }

                    let cur = shared_cur.load(Ordering::Relaxed);
                    let w = shared_w.load(Ordering::Relaxed) as u32;
                    let q_len = lens_ref[cur];
                    let u_ptr = u_buf_ptr as *const u64;
                    let pm_ptr = if shared_has_pm.load(Ordering::Relaxed) {
                        pm_buf_ptr as *const u64
                    } else {
                        std::ptr::null()
                    };

                    let kept: usize = if shared_use_comp.load(Ordering::Relaxed) {
                        let mut plen = 0u64;
                        let k = unsafe {
                            crate::lcs::famsa_cpu_filter_prim_u8(
                                all_hist_ref[cur].as_ptr(),
                                q_len,
                                my_hist.as_ptr() as *const u8,
                                my_len.as_ptr(),
                                my_ptr.as_ptr(),
                                my_d.as_ptr(),
                                my_len.len() as u32,
                                lut_ptr_usize as *const f64,
                                idx_buf.as_mut_ptr(),
                                ptrs_buf.as_mut_ptr(),
                                lens_buf.as_mut_ptr(),
                                &mut plen,
                            ) as usize
                        };
                        w_pass_len += plen;
                        w_pass_comp += k as u64;
                        k
                    } else {
                        let mut k = 0usize;
                        let mut prev_l = u32::MAX;
                        let mut lb = 0.0f64;
                        for pos in 0..my_len.len() {
                            let l_u = my_len[pos];
                            if l_u == u32::MAX {
                                continue;
                            }
                            if l_u != prev_l {
                                prev_l = l_u;
                                lb = min_dist_lut(q_len, l_u, measure, lut_ref);
                            }
                            if lb <= my_d[pos] {
                                idx_buf[k] = pos as u32;
                                ptrs_buf[k] = my_ptr[pos];
                                lens_buf[k] = l_u;
                                k += 1;
                            }
                        }
                        w_pass_len += k as u64;
                        w_pass_comp += k as u64;
                        k
                    };

                    let mut best_dirty = false;
                    if kept > 0 {
                        lcs_buf.resize(kept, 0);
                        unsafe {
                            crate::lcs::famsa_cpu_lcs_one_vs_many_pm(
                                u_ptr,
                                pm_ptr,
                                w,
                                ptrs_buf.as_ptr(),
                                lens_buf.as_ptr(),
                                kept as u32,
                                lcs_buf.as_mut_ptr(),
                            );
                        }
                        if !is_remove_me {
                            for k in 0..kept {
                                let pos = idx_buf[k] as usize;
                                let u = my_u[pos];
                                let d = dist_lut(lcs_buf[k], q_len, lens_buf[k], measure, lut_ref);
                                let key = pack_pair_key(cur as u32, u);
                                if d < my_d[pos] || (d == my_d[pos] && key < my_k[pos]) {
                                    my_d[pos] = d;
                                    my_k[pos] = key;
                                    my_p[pos] = cur as u32;
                                    if d < cached_best.0 || (d == cached_best.0 && key < cached_best.1) {
                                        cached_best = (d, key, pos, u, cur as u32);
                                        best_dirty = true;
                                    }
                                }
                            }
                        } else {
                            for k in 0..kept {
                                let pos = idx_buf[k] as usize;
                                let u = my_u[pos];
                                let d = dist_lut(lcs_buf[k], q_len, lens_buf[k], measure, lut_ref);
                                let key = pack_pair_key(cur as u32, u);
                                if d < my_d[pos] || (d == my_d[pos] && key < my_k[pos]) {
                                    my_d[pos] = d;
                                    my_k[pos] = key;
                                    my_p[pos] = cur as u32;
                                }
                            }
                        }
                    }

                    if is_remove_me {
                        cached_best = rescan_best(&my_u, &my_d, &my_k, &my_p);
                        best_dirty = true;
                    }
                    if let Some(ts) = t_step {
                        w_work_ns += ts.elapsed().as_nanos() as u64;
                    }
                    unsafe {
                        let slot = (bests_ptr as *mut WorkerBest).add(wid);
                        if best_dirty {
                            (*slot).d = cached_best.0;
                            (*slot).k = cached_best.1;
                            (*slot).pos = cached_best.2;
                            (*slot).u = cached_best.3;
                            (*slot).par = cached_best.4;
                        }
                        (*slot).done_epoch.store(local_epoch, Ordering::Release);
                    }
                }
            });
        }

        // Coordinator + partition 0 on main thread
        let main_cap = main_u.len();
        let mut ptrs_buf = vec![std::ptr::null::<u8>(); main_cap];
        let mut lens_buf = vec![0u32; main_cap];
        let mut lcs_buf = Vec::<u32>::with_capacity(main_cap);
        let mut idx_buf = vec![0u32; main_cap];
        let mut main_cached_best = (f64::MAX, u64::MAX, 0usize, 0u32, 0u32);
        let mut m_pass_len = 0u64;
        let mut m_pass_comp = 0u64;
        let mut m_work_ns = 0u64;
        let mut non_noop_steps = 0usize;
        let mut probe_steps = 0usize;
        let mut probe_pass_len = 0u64;
        let mut probe_pass_comp = 0u64;
        let mut comp_active = false;
        let mut comp_probing = use_comp_filter;

        let mut cur: usize = 0;
        let mut epoch: usize = 0;
        let mut prev_best_w: usize = usize::MAX;
        let mut prev_best_pos: usize = 0;

        for step in 0..(n - 1) {
            let gid = dup_group[cur] as usize;
            let is_noop = group_max_visited[gid] > cur as i32;

            if is_noop {
                if prev_best_w == 0 {
                    main_len[prev_best_pos] = u32::MAX;
                    main_d[prev_best_pos] = f64::INFINITY;
                    main_removed += 1;
                    compact_partition(
                        &mut main_u, &mut main_len, &mut main_ptr, &mut main_hist,
                        &mut main_d, &mut main_k, &mut main_p, &mut main_removed,
                    );
                    main_cached_best = rescan_best(&main_u, &main_d, &main_k, &main_p);
                    unsafe {
                        let slot = bests_ptr as *mut WorkerBest;
                        (*slot).d = main_cached_best.0;
                        (*slot).k = main_cached_best.1;
                        (*slot).pos = main_cached_best.2;
                        (*slot).u = main_cached_best.3;
                        (*slot).par = main_cached_best.4;
                    }
                } else {
                    shared_remove_worker.store(prev_best_w, Ordering::Relaxed);
                    shared_remove_pos.store(prev_best_pos, Ordering::Relaxed);
                    shared_noop.store(true, Ordering::Relaxed);
                    epoch += 1;
                    shared_epoch.store(epoch, Ordering::Release);

                    for wid in 1..n_workers {
                        let wb = unsafe { &*(bests_ptr as *const WorkerBest).add(wid) };
                        let mut spins = 0u32;
                        while wb.done_epoch.load(Ordering::Acquire) != epoch {
                            spins = spins.wrapping_add(1);
                            if (spins & 255) == 0 {
                                std::thread::yield_now();
                            } else {
                                std::hint::spin_loop();
                            }
                        }
                    }
                }
            } else {
                group_max_visited[gid] = cur as i32;
                let q_seq = seqs[cur].data.as_slice();
                let q_len = lens_ref[cur];
                let w = q_len.div_ceil(64).max(1);
                unsafe {
                    crate::lcs::famsa_cpu_build_bitmasks_u64(
                        q_seq.as_ptr(),
                        q_len,
                        u_buf_ptr as *mut u64,
                        w,
                    );
                }
                let rem_active = (n - 1).saturating_sub(step);
                let has_pm = (w as usize) <= pm_words && rem_active >= 8192;
                if has_pm {
                    unsafe {
                        crate::lcs::famsa_cpu_build_pair_masks_u128(
                            u_buf_ptr as *const u64,
                            w,
                            pm_buf_ptr as *mut u64,
                        );
                    }
                    prof_pm_steps += 1;
                }

                non_noop_steps += 1;
                // Periodically probe the 20-AA composition filter for 16 steps (initial, at 256,
                // then every 2048 non-noop steps when inactive). Keeps ~2.2x speedup on tight
                // families like rvp while keeping probe cost <0.8% on divergent families.
                if use_comp_filter
                    && !comp_active
                    && !comp_probing
                    && (non_noop_steps == 256 || (non_noop_steps > 256 && (non_noop_steps & 2047) == 0))
                {
                    comp_probing = true;
                    probe_steps = 0;
                    probe_pass_len = 0;
                    probe_pass_comp = 0;
                }
                let step_use_comp = comp_active || comp_probing;

                shared_remove_worker.store(prev_best_w, Ordering::Relaxed);
                shared_remove_pos.store(prev_best_pos, Ordering::Relaxed);
                shared_noop.store(false, Ordering::Relaxed);
                shared_cur.store(cur, Ordering::Relaxed);
                shared_w.store(w as usize, Ordering::Relaxed);
                shared_has_pm.store(has_pm, Ordering::Relaxed);
                shared_use_comp.store(step_use_comp, Ordering::Relaxed);
                epoch += 1;
                shared_epoch.store(epoch, Ordering::Release);

                // Process partition 0 on the main thread while helpers process 1..n_workers
                let t_step = if prof_cpu { Some(std::time::Instant::now()) } else { None };
                let is_remove_me = prev_best_w == 0;
                if is_remove_me {
                    main_len[prev_best_pos] = u32::MAX;
                    main_d[prev_best_pos] = f64::INFINITY;
                    main_removed += 1;
                    compact_partition(
                        &mut main_u, &mut main_len, &mut main_ptr, &mut main_hist,
                        &mut main_d, &mut main_k, &mut main_p, &mut main_removed,
                    );
                }
                let kept: usize = if step_use_comp {
                    let mut plen = 0u64;
                    let k = unsafe {
                        crate::lcs::famsa_cpu_filter_prim_u8(
                            all_hist_ref[cur].as_ptr(),
                            q_len,
                            main_hist.as_ptr() as *const u8,
                            main_len.as_ptr(),
                            main_ptr.as_ptr(),
                            main_d.as_ptr(),
                            main_len.len() as u32,
                            lut_ptr_usize as *const f64,
                            idx_buf.as_mut_ptr(),
                            ptrs_buf.as_mut_ptr(),
                            lens_buf.as_mut_ptr(),
                            &mut plen,
                        ) as usize
                    };
                    m_pass_len += plen;
                    m_pass_comp += k as u64;
                    if comp_probing {
                        probe_steps += 1;
                        probe_pass_len += plen;
                        probe_pass_comp += k as u64;
                        if probe_steps >= 16 {
                            comp_probing = false;
                            if probe_pass_len > 0 {
                                let pruned_pct = 100.0 * (1.0 - (probe_pass_comp as f64) / (probe_pass_len as f64));
                                comp_active = pruned_pct >= 12.0;
                            }
                        }
                    }
                    k
                } else {
                    let mut k = 0usize;
                    let mut prev_l = u32::MAX;
                    let mut lb = 0.0f64;
                    for pos in 0..main_len.len() {
                        let l_u = main_len[pos];
                        if l_u == u32::MAX {
                            continue;
                        }
                        if l_u != prev_l {
                            prev_l = l_u;
                            lb = min_dist_lut(q_len, l_u, measure, lut_ref);
                        }
                        if lb <= main_d[pos] {
                            idx_buf[k] = pos as u32;
                            ptrs_buf[k] = main_ptr[pos];
                            lens_buf[k] = l_u;
                            k += 1;
                        }
                    }
                    m_pass_len += k as u64;
                    m_pass_comp += k as u64;
                    k
                };
                let mut main_dirty = false;
                if kept > 0 {
                    let pm_ptr = if has_pm {
                        pm_buf_ptr as *const u64
                    } else {
                        std::ptr::null()
                    };
                    lcs_buf.resize(kept, 0);
                    unsafe {
                        crate::lcs::famsa_cpu_lcs_one_vs_many_pm(
                            u_buf_ptr as *const u64,
                            pm_ptr,
                            w,
                            ptrs_buf.as_ptr(),
                            lens_buf.as_ptr(),
                            kept as u32,
                            lcs_buf.as_mut_ptr(),
                        );
                    }
                    if !is_remove_me {
                        for k in 0..kept {
                            let pos = idx_buf[k] as usize;
                            let u = main_u[pos];
                            let d = dist_lut(lcs_buf[k], q_len, lens_buf[k], measure, lut_ref);
                            let key = pack_pair_key(cur as u32, u);
                            if d < main_d[pos] || (d == main_d[pos] && key < main_k[pos]) {
                                main_d[pos] = d;
                                main_k[pos] = key;
                                main_p[pos] = cur as u32;
                                if d < main_cached_best.0 || (d == main_cached_best.0 && key < main_cached_best.1) {
                                    main_cached_best = (d, key, pos, u, cur as u32);
                                    main_dirty = true;
                                }
                            }
                        }
                    } else {
                        for k in 0..kept {
                            let pos = idx_buf[k] as usize;
                            let u = main_u[pos];
                            let d = dist_lut(lcs_buf[k], q_len, lens_buf[k], measure, lut_ref);
                            let key = pack_pair_key(cur as u32, u);
                            if d < main_d[pos] || (d == main_d[pos] && key < main_k[pos]) {
                                main_d[pos] = d;
                                main_k[pos] = key;
                                main_p[pos] = cur as u32;
                            }
                        }
                    }
                }
                if is_remove_me {
                    main_cached_best = rescan_best(&main_u, &main_d, &main_k, &main_p);
                    main_dirty = true;
                }
                if let Some(ts) = t_step {
                    m_work_ns += ts.elapsed().as_nanos() as u64;
                }
                if main_dirty {
                    unsafe {
                        let slot = bests_ptr as *mut WorkerBest;
                        (*slot).d = main_cached_best.0;
                        (*slot).k = main_cached_best.1;
                        (*slot).pos = main_cached_best.2;
                        (*slot).u = main_cached_best.3;
                        (*slot).par = main_cached_best.4;
                    }
                }

                for wid in 1..n_workers {
                    let wb = unsafe { &*(bests_ptr as *const WorkerBest).add(wid) };
                    let mut spins = 0u32;
                    while wb.done_epoch.load(Ordering::Acquire) != epoch {
                        spins = spins.wrapping_add(1);
                        if (spins & 255) == 0 {
                            std::thread::yield_now();
                        } else {
                            std::hint::spin_loop();
                        }
                    }
                }
            }

            let mut best_w = 0usize;
            let mut best_d = f64::MAX;
            let mut best_k = u64::MAX;
            let mut best_pos = 0usize;
            let mut best_u = 0u32;
            let mut best_par = 0u32;
            for wid in 0..n_workers {
                let wb = unsafe { &*(bests_ptr as *const WorkerBest).add(wid) };
                if wb.d < best_d || (wb.d == best_d && wb.k < best_k) {
                    best_d = wb.d;
                    best_k = wb.k;
                    best_w = wid;
                    best_pos = wb.pos;
                    best_u = wb.u;
                    best_par = wb.par;
                }
            }

            edges.push(MstEdge {
                u: best_par.min(best_u),
                v: best_par.max(best_u),
                dist: best_d,
            });
            prev_best_w = best_w;
            prev_best_pos = best_pos;
            cur = best_u as usize;
        }

        shared_stop.store(true, Ordering::Release);
        if prof_cpu {
            prof_pass_len[0].store(m_pass_len, Ordering::Relaxed);
            prof_pass_comp[0].store(m_pass_comp, Ordering::Relaxed);
            prof_work_ns[0].store(m_work_ns, Ordering::Relaxed);
        }
    });

    if prof_cpu {
        let mut tot_pl = 0u64;
        let mut tot_pc = 0u64;
        let mut min_ms = f64::INFINITY;
        let mut max_ms = 0.0f64;
        for w in 0..n_workers {
            tot_pl += prof_pass_len[w].load(Ordering::Relaxed);
            tot_pc += prof_pass_comp[w].load(Ordering::Relaxed);
            let ms = (prof_work_ns[w].load(Ordering::Relaxed) as f64) * 1e-6;
            if ms < min_ms { min_ms = ms; }
            if ms > max_ms { max_ms = ms; }
        }
        let pct = if tot_pl > 0 {
            100.0 * (1.0 - (tot_pc as f64) / (tot_pl as f64))
        } else {
            0.0
        };
        let imb = if min_ms > 0.0 { max_ms / min_ms } else { 1.0 };
        eprintln!(
            "[famsa_cpu_prof] mode={}t n={} pass_len={} pass_comp={} comp_pruned={:.2}% pm_steps={} worker_ms_min={:.1} worker_ms_max={:.1} imbalance={:.3}x",
            n_workers, n, tot_pl, tot_pc, pct, prof_pm_steps, min_ms, max_ms, imb
        );
    }

    edges
}

/// Compute pairwise distance / PID matrix (f32), using GPU when available and profitable, else CPU SIMD.
pub fn compute_dist_matrix_f32_with_backend(
    seqs: &[&Sequence],
    measure: DistanceMeasure,
    pid: bool,
    square: bool,
    cuda: Option<&CudaBackend>,
) -> (Vec<f32>, bool) {
    let n = seqs.len();
    if n == 0 {
        return (Vec::new(), false);
    }
    let max_len = seqs.iter().map(|s| s.data.len()).max().unwrap_or(0);
    if let Some(gpu) = cuda {
        if n >= 64 && max_len <= 1024 {
            let (flat, offsets, lens) = pack_seqs_flat(seqs);
            let mode = if pid { 2 } else { measure.c_mode() };
            if let Ok(mat) = gpu.dist_matrix_f32(n as u32, &flat, &offsets, &lens, mode, square) {
                return (mat, true);
            }
        }
    }

    let pow075_lut: Vec<f64> = if !pid && measure == DistanceMeasure::Indel075DivLcs {
        (0..=(2 * max_len + 1)).map(|k| (k as f64).powf(0.75)).collect()
    } else {
        Vec::new()
    };

    #[inline(always)]
    fn dist_lut_f32(lcs: u32, l1: u32, l2: u32, measure: DistanceMeasure, lut: &[f64]) -> f32 {
        if lcs == 0 {
            return f64::from_bits(f64::MAX.to_bits() - 1) as f32;
        }
        let indel = (l1 + l2 - 2 * lcs) as usize;
        match measure {
            DistanceMeasure::Indel075DivLcs => (lut[indel] / (lcs as f64)) as f32,
            DistanceMeasure::IndelDivLcs => ((indel as f64) / (lcs as f64)) as f32,
        }
    }

    let targets_all: Vec<&[u8]> = seqs.iter().map(|s| s.data.as_slice()).collect();
    if square {
        let mut mat = vec![0.0f32; n * n];
        mat.par_chunks_mut(n)
            .enumerate()
            .for_each_init(
                || (Vec::<u64>::new(), Vec::<*const u8>::new(), Vec::<u32>::new(), Vec::<u32>::new()),
                |(u_buf, ptrs_buf, lens_buf, lcs_buf), (i, row)| {
                    cpu_lcs_one_vs_targets(
                        seqs[i].data.as_slice(),
                        &targets_all,
                        u_buf,
                        ptrs_buf,
                        lens_buf,
                        lcs_buf,
                    );
                    let len_i = seqs[i].data.len() as u32;
                    for j in 0..n {
                        let len_j = seqs[j].data.len() as u32;
                        row[j] = if pid {
                            calc_pid_f32(lcs_buf[j], len_i, len_j)
                        } else {
                            dist_lut_f32(lcs_buf[j], len_i, len_j, measure, &pow075_lut)
                        };
                    }
                },
            );
        (mat, false)
    } else {
        let rows: Vec<Vec<f32>> = (0..n)
            .into_par_iter()
            .map_init(
                || (Vec::<u64>::new(), Vec::<*const u8>::new(), Vec::<u32>::new(), Vec::<u32>::new()),
                |(u_buf, ptrs_buf, lens_buf, lcs_buf), i| {
                    if i == 0 {
                        return Vec::new();
                    }
                    cpu_lcs_one_vs_targets(
                        seqs[i].data.as_slice(),
                        &targets_all[..i],
                        u_buf,
                        ptrs_buf,
                        lens_buf,
                        lcs_buf,
                    );
                    let len_i = seqs[i].data.len() as u32;
                    let mut r = Vec::with_capacity(i);
                    for j in 0..i {
                        let len_j = seqs[j].data.len() as u32;
                        let v = if pid {
                            calc_pid_f32(lcs_buf[j], len_i, len_j)
                        } else {
                            dist_lut_f32(lcs_buf[j], len_i, len_j, measure, &pow075_lut)
                        };
                        r.push(v);
                    }
                    r
                },
            )
            .collect();
        let mut mat = Vec::with_capacity(n * (n.saturating_sub(1)) / 2);
        for r in rows {
            mat.extend_from_slice(&r);
        }
        (mat, false)
    }
}

fn compute_dist_matrix_f32(
    seqs: &[&Sequence],
    measure: DistanceMeasure,
    pid: bool,
    square: bool,
    cuda: Option<&CudaBackend>,
) -> Vec<f32> {
    compute_dist_matrix_f32_with_backend(seqs, measure, pid, square, cuda).0
}

/// Export distance / PID matrix in exact FAMSA2 CSV format.
pub fn export_distance_matrix_csv(
    output_path: &str,
    seqs: &[&Sequence],
    measure: DistanceMeasure,
    pid: bool,
    square: bool,
    cuda: Option<&CudaBackend>,
) -> io::Result<()> {
    let mat = compute_dist_matrix_f32(seqs, measure, pid, square, cuda);
    let n = seqs.len();

    let write_to = |w: &mut dyn Write| -> io::Result<()> {
        if square {
            for s in seqs {
                let id = s.id.strip_prefix('>').unwrap_or(&s.id);
                write!(w, ",{}", id)?;
            }
            writeln!(w)?;
        }
        for i in 0..n {
            let id = seqs[i].id.strip_prefix('>').unwrap_or(&seqs[i].id);
            write!(w, "{}", id)?;
            if square {
                for j in 0..n {
                    write!(w, ",{}", format_f32_famsa(mat[i * n + j]))?;
                }
            } else {
                let base = (i * i.saturating_sub(1)) / 2;
                for j in 0..i {
                    write!(w, ",{}", format_f32_famsa(mat[base + j]))?;
                }
            }
            writeln!(w)?;
        }
        Ok(())
    };

    if output_path == "STDOUT" {
        let stdout = io::stdout();
        let mut bw = BufWriter::with_capacity(1 << 20, stdout.lock());
        write_to(&mut bw)?;
        bw.flush()?;
    } else {
        let f = File::create(output_path)?;
        let mut bw = BufWriter::with_capacity(1 << 20, f);
        write_to(&mut bw)?;
        bw.flush()?;
    }
    Ok(())
}

fn format_f32_famsa(v: f32) -> String {
    if v == 0.0 {
        "0".to_string()
    } else {
        // Match FAMSA2 NumericConversions::Double2PChar fixed 6-decimal rounding
        let scaled = ((v as f64) * 1_000_000.0 + 0.5).floor() as u64;
        let int_part = scaled / 1_000_000;
        let frac_part = scaled % 1_000_000;
        format!("{}.{:06}", int_part, frac_part)
    }
}

/// Exact UPGMA / UPGMA-modified guide tree from lower-triangle f32 distances.
pub fn build_upgma_tree_from_dist(mut dist: Vec<f32>, n_seq: usize, modified: bool) -> TreeStructure {
    const BIG: f32 = 1e29;
    const NONE: usize = 0x7FFFFFFF;
    let n_int = n_seq - 1;
    let mut node_index: Vec<usize> = (0..n_seq).collect();
    let mut nearest: Vec<usize> = vec![NONE; n_seq];
    let mut min_dist: Vec<f32> = vec![BIG; n_seq];

    for i in 1..n_seq {
        let row_off = (i * (i - 1)) / 2;
        for j in 0..i {
            let d = dist[row_off + j];
            if d < min_dist[i] {
                min_dist[i] = d;
                nearest[i] = j;
            }
            if d < min_dist[j] {
                min_dist[j] = d;
                nearest[j] = i;
            }
        }
    }

    let mut tree: TreeStructure = vec![(-1, -1); n_seq];
    tree.reserve(n_int);

    for int_idx in 0..n_int {
        let mut l_min = NONE;
        let mut r_min = NONE;
        let mut best_d = BIG;
        for j in 0..n_seq {
            if node_index[j] == NONE {
                continue;
            }
            if min_dist[j] < best_d {
                best_d = min_dist[j];
                l_min = j;
                r_min = nearest[j];
            }
        }

        let mut new_min_d = BIG;
        let mut new_nn = NONE;
        for j in 0..n_seq {
            if j == l_min || j == r_min || node_index[j] == NONE {
                continue;
            }
            let vl = tri_idx(l_min, j);
            let vr = tri_idx(r_min, j);
            let dl = dist[vl];
            let dr = dist[vr];
            let new_d = if modified {
                0.05 * (dl + dr) + 0.9 * dl.min(dr)
            } else {
                0.5 * (dl + dr)
            };
            if nearest[j] == r_min {
                nearest[j] = l_min;
            }
            dist[vl] = new_d;
            if new_d < new_min_d {
                new_min_d = new_d;
                new_nn = j;
            }
        }

        let new_node_id = n_seq + int_idx;
        tree.push((node_index[l_min] as i32, node_index[r_min] as i32));
        node_index[l_min] = new_node_id;
        node_index[r_min] = NONE;
        min_dist[l_min] = new_min_d;
        nearest[l_min] = new_nn;
    }
    tree
}

/// Exact Neighbor Joining guide tree from lower-triangle f32 distances.
pub fn build_nj_tree_from_dist(mut dist: Vec<f32>, n_seq: usize) -> TreeStructure {
    struct Cluster {
        sum_d: f32,
        row_id: usize,
        node_id: i32,
    }
    let mut clusters: Vec<Cluster> = (0..n_seq)
        .map(|i| {
            let mut s = 0.0f32;
            for j in 0..n_seq {
                if i != j {
                    s += dist[tri_idx(i, j)];
                }
            }
            Cluster {
                sum_d: s,
                row_id: i,
                node_id: i as i32,
            }
        })
        .collect();

    let mut tree: TreeStructure = vec![(-1, -1); n_seq];
    tree.reserve(n_seq - 1);
    let mut iter = 0usize;

    while clusters.len() > 2 {
        let nc = clusters.len();
        let factor = (nc - 2) as f32;
        let mut min_q = f32::MAX;
        let mut min_i = 0usize;
        let mut min_j = 1usize;

        for i in 0..nc {
            for j in (i + 1)..nc {
                let q = factor * dist[tri_idx(clusters[i].row_id, clusters[j].row_id)]
                    - clusters[i].sum_d
                    - clusters[j].sum_d;
                if q < min_q {
                    min_q = q;
                    min_i = i;
                    min_j = j;
                }
            }
        }

        let row_i = clusters[min_i].row_id;
        let row_j = clusters[min_j].row_id;
        let dij = dist[tri_idx(row_i, row_j)];

        tree.push((clusters[min_i].node_id, clusters[min_j].node_id));
        clusters[min_i].sum_d = 0.0;
        clusters[min_i].node_id = (n_seq + iter) as i32;
        iter += 1;

        for k in 0..nc {
            if k != min_i && k != min_j {
                let row_k = clusters[k].row_id;
                let dik = dist[tri_idx(row_i, row_k)];
                let djk = dist[tri_idx(row_j, row_k)];
                clusters[k].sum_d -= dik + djk;
                let new_d = (dik + djk - dij) * 0.5;
                clusters[k].sum_d += new_d;
                clusters[min_i].sum_d += new_d;
                dist[tri_idx(row_i, row_k)] = new_d;
            }
        }
        clusters.remove(min_j);
    }

    if clusters.len() == 2 {
        tree.push((clusters[0].node_id, clusters[1].node_id));
    }
    tree
}

/// Build a partial guide tree for a subset of sequences (returns only the internal nodes, 0-based relative to `sub`).
fn run_sl_mst_checked(
    seqs: &[&Sequence],
    measure: DistanceMeasure,
    cuda: Option<&CudaBackend>,
    allow_small_cpu: bool,
) -> Result<(Vec<MstEdge>, MstBackendInfo), String> {
    let n = seqs.len();
    let pref = parse_mst_preference()?;
    if cuda.is_none() && pref != MstPreference::Auto {
        return Err(
            "FAMSA_CUDA_MST=prim|boruvka was explicitly requested, but CUDA backend is unavailable"
                .to_string(),
        );
    }
    if let Some(gpu) = cuda {
        if allow_small_cpu && n < 512 && pref == MstPreference::Auto {
            return Ok((
                cpu_boruvka_mst(seqs, measure),
                MstBackendInfo {
                    backend: "cpu".to_string(),
                    fallback_reason: None,
                },
            ));
        }
        let (flat, offsets, lens) = pack_seqs_flat(seqs);
        match gpu.mst_with_info(n as u32, &flat, &offsets, &lens, measure.c_mode()) {
            Ok(((us, vs, ds), actual_backend, reason)) => {
                if pref == MstPreference::ForcedPrim && actual_backend != "cuda_prim" {
                    return Err(format!(
                        "FAMSA_CUDA_MST=prim was forced, but executed backend reported '{actual_backend}' (reason='{reason}')"
                    ));
                }
                if pref == MstPreference::ForcedBoruvka && actual_backend != "cuda_boruvka" {
                    return Err(format!(
                        "FAMSA_CUDA_MST=boruvka was forced, but executed backend reported '{actual_backend}' (reason='{reason}')"
                    ));
                }
                let edges = us
                    .into_iter()
                    .zip(vs)
                    .zip(ds)
                    .map(|((u, v), dist)| MstEdge { u, v, dist })
                    .collect();
                let fallback_reason = if reason.is_empty() || reason == "forced_boruvka" {
                    None
                } else {
                    Some(reason)
                };
                Ok((
                    edges,
                    MstBackendInfo {
                        backend: actual_backend,
                        fallback_reason,
                    },
                ))
            }
            Err((rc, reason)) => {
                if pref != MstPreference::Auto || rc == -11 || rc == -23 {
                    return Err(format!(
                        "CUDA MST failed (rc={rc}, reason='{reason}'); refusing silent CPU fallback"
                    ));
                }
                let edges = cpu_boruvka_mst(seqs, measure);
                let fb = if reason.is_empty() {
                    format!("cuda_mst_rc={rc}")
                } else {
                    format!("cuda_mst_rc={rc} ({reason})")
                };
                Ok((
                    edges,
                    MstBackendInfo {
                        backend: "cpu".to_string(),
                        fallback_reason: Some(fb),
                    },
                ))
            }
        }
    } else {
        Ok((
            cpu_boruvka_mst(seqs, measure),
            MstBackendInfo {
                backend: "cpu".to_string(),
                fallback_reason: None,
            },
        ))
    }
}

fn build_partial_tree(
    sub: &[&Sequence],
    method: GuideTreeMethod,
    measure: DistanceMeasure,
    cuda: Option<&CudaBackend>,
) -> Result<(Vec<TreeNode>, MstBackendInfo), String> {
    let n = sub.len();
    if n < 2 {
        return Ok((
            Vec::new(),
            MstBackendInfo {
                backend: "trivial".to_string(),
                fallback_reason: None,
            },
        ));
    }
    let (full, info) = match method {
        GuideTreeMethod::Sl | GuideTreeMethod::Slink => {
            let (edges, info) = run_sl_mst_checked(sub, measure, cuda, true)?;
            // FAMSA uses SLINK as the partial generator even for -gt sl.
            (linkage_tree(n, edges, true), info)
        }
        GuideTreeMethod::Upgma => {
            let (d, used_cuda) = compute_dist_matrix_f32_with_backend(sub, measure, false, false, cuda);
            let backend = if used_cuda { "cuda_upgma" } else { "cpu_upgma" }.to_string();
            (
                build_upgma_tree_from_dist(d, n, false),
                MstBackendInfo { backend, fallback_reason: None },
            )
        }
        GuideTreeMethod::UpgmaModified => {
            let (d, used_cuda) = compute_dist_matrix_f32_with_backend(sub, measure, false, false, cuda);
            let backend = if used_cuda { "cuda_upgma_mod" } else { "cpu_upgma_mod" }.to_string();
            (
                build_upgma_tree_from_dist(d, n, true),
                MstBackendInfo { backend, fallback_reason: None },
            )
        }
        GuideTreeMethod::Nj => {
            let (d, used_cuda) = compute_dist_matrix_f32_with_backend(sub, measure, false, false, cuda);
            let backend = if used_cuda { "cuda_nj" } else { "cpu_nj" }.to_string();
            (
                build_nj_tree_from_dist(d, n),
                MstBackendInfo { backend, fallback_reason: None },
            )
        }
        GuideTreeMethod::Imported => unreachable!(),
    };
    Ok((full[n..].to_vec(), info))
}

/// FastCLARANS medoid clustering on lower-triangle f32 distance matrix.
fn clarans_cluster(
    dist: &[f32],
    n_elems: usize,
    n_medoids: usize,
    explore_fraction: f32,
    num_local: usize,
) -> Vec<usize> {
    let min_max_neighbor = 250usize;
    let n_swaps = (n_elems - n_medoids) * n_medoids;
    let max_neighbor = if n_swaps < min_max_neighbor {
        n_swaps
    } else {
        ((explore_fraction * n_swaps as f32) as usize).max(min_max_neighbor)
    };
    let corrected_max = (max_neighbor / n_medoids).max(1);

    let mut best_cost = f32::MAX;
    let mut best_medoids = (0..n_medoids).collect::<Vec<usize>>();

    let mut gen_nodes = Mt19937::new(5489);
    let mut gen_pos = Mt19937::new(5489);

    let mut candidate: Vec<usize> = (0..n_elems).collect();
    let mut dists_nearest = vec![0.0f32; n_elems];
    let mut dists_second = vec![0.0f32; n_elems];
    let mut assign_nearest = vec![0usize; n_elems];
    let mut deltas = vec![0.0f32; n_medoids];

    let update_assign = |x: usize,
                         cand: &[usize],
                         dn: &mut [f32],
                         ds: &mut [f32],
                         an: &mut [usize]| {
        let mut best1 = f32::MAX;
        let mut best2 = f32::MAX;
        let mut idx1 = 0usize;
        for (mm, &m) in cand.iter().enumerate().take(n_medoids) {
            let d = if x == m { 0.0 } else { dist[tri_idx(x, m)] };
            if d < best1 {
                best2 = best1;
                best1 = d;
                idx1 = mm;
            } else if d < best2 {
                best2 = d;
            }
        }
        dn[x] = best1;
        ds[x] = best2;
        an[x] = idx1;
    };

    for _iter in 0..num_local {
        // Fisher-Yates shuffle keeping index 0 (longest sequence) fixed as medoid 0
        for i in 1..n_elems {
            let j = gen_nodes.uniform_inclusive(i, n_elems - 1);
            candidate.swap(i, j);
        }

        let mut cur_cost = 0.0f32;
        for (mm, &m) in candidate.iter().enumerate().take(n_medoids) {
            dists_nearest[m] = 0.0;
            dists_second[m] = -1.0;
            assign_nearest[m] = mm;
        }
        for xx in n_medoids..n_elems {
            let x = candidate[xx];
            update_assign(x, &candidate, &mut dists_nearest, &mut dists_second, &mut assign_nearest);
            cur_cost += dists_nearest[x];
        }

        for _step in 0..corrected_max {
            let xx = gen_pos.uniform_inclusive(n_medoids, n_elems - 1);
            let x = candidate[xx];
            deltas.fill(0.0);

            for (yy, &y) in candidate.iter().enumerate().take(n_elems).skip(n_medoids) {
                if yy == xx {
                    continue;
                }
                let dxy = dist[tri_idx(x, y)];
                let nn = assign_nearest[y];
                let dn = dists_nearest[y];
                let ds = dists_second[y];
                deltas[nn] += dxy.min(ds) - dn;
                let change = dxy - dn;
                if change < 0.0 {
                    for d in deltas.iter_mut().take(nn) {
                        *d += change;
                    }
                    for d in deltas.iter_mut().take(n_medoids).skip(nn + 1) {
                        *d += change;
                    }
                }
            }

            let mut mm_new = 1usize.min(n_medoids - 1);
            let mut best_delta = deltas[mm_new];
            for (mm, &d) in deltas.iter().enumerate().take(n_medoids).skip(mm_new + 1) {
                if d < best_delta {
                    best_delta = d;
                    mm_new = mm;
                }
            }

            if best_delta < 0.0 {
                candidate.swap(mm_new, xx);
                let m_new = candidate[mm_new];
                cur_cost -= dists_nearest[m_new];
                dists_nearest[m_new] = 0.0;
                dists_second[m_new] = -1.0;
                assign_nearest[m_new] = mm_new;

                for yy in n_medoids..n_elems {
                    let y = candidate[yy];
                    if yy == xx {
                        update_assign(y, &candidate, &mut dists_nearest, &mut dists_second, &mut assign_nearest);
                        cur_cost += dists_nearest[y];
                        continue;
                    }
                    let d_new = dist[tri_idx(m_new, y)];
                    let dn = dists_nearest[y];
                    let an = assign_nearest[y];
                    if an == mm_new {
                        let ds = dists_second[y];
                        if d_new < ds {
                            dists_nearest[y] = d_new;
                            assign_nearest[y] = mm_new;
                            cur_cost += d_new - dn;
                        } else {
                            update_assign(y, &candidate, &mut dists_nearest, &mut dists_second, &mut assign_nearest);
                            cur_cost += dists_nearest[y] - dn;
                        }
                    } else if d_new < dn {
                        dists_second[y] = dn;
                        dists_nearest[y] = d_new;
                        assign_nearest[y] = mm_new;
                        cur_cost += d_new - dn;
                    } else if d_new < dists_second[y] {
                        dists_second[y] = d_new;
                    }
                }
            }
        }

        if cur_cost < best_cost {
            best_cost = cur_cost;
            best_medoids.copy_from_slice(&candidate[..n_medoids]);
        }
    }
    best_medoids
}

/// MedoidTree / PartTree recursive guide tree builder with GPU batched k-seed LCS acceleration.
fn build_medoid_step(
    seqs: &[&Sequence],
    method: GuideTreeMethod,
    measure: DistanceMeasure,
    use_clarans: bool,
    mp: &MedoidParams,
    previous_top: usize,
    cuda: Option<&CudaBackend>,
) -> Result<(Vec<TreeNode>, MstBackendInfo), String> {
    let n = seqs.len();
    let thresh = mp.threshold.max(mp.num_seeds);
    if (!use_clarans && n <= mp.num_seeds) || (use_clarans && n <= thresh) {
        let (mut local, info) = build_partial_tree(seqs, method, measure, cuda)?;
        for node in &mut local {
            node.0 = if (node.0 as usize) < n {
                seqs[node.0 as usize].sequence_no as i32
            } else {
                node.0 + previous_top as i32 - n as i32
            };
            node.1 = if (node.1 as usize) < n {
                seqs[node.1 as usize].sequence_no as i32
            } else {
                node.1 + previous_top as i32 - n as i32
            };
        }
        return Ok((local, info));
    }

    let k = mp.num_seeds.min(n);
    let sample_n = mp.sample_size.max(k).min(n);

    // Select sample indices (deterministic: 0 = longest, then uniform sample)
    let mut sample_ids: Vec<usize> = (0..n).collect();
    if sample_n < n {
        let mut rng = Mt19937::new(5489);
        for i in 1..sample_n {
            let j = rng.uniform_inclusive(i, n - 1);
            sample_ids.swap(i, j);
        }
        sample_ids.truncate(sample_n);
    }

    let seed_ids: Vec<usize> = if use_clarans {
        let sample_seqs: Vec<&Sequence> = sample_ids.iter().map(|&i| seqs[i]).collect();
        let sample_dist = compute_dist_matrix_f32(&sample_seqs, measure, false, false, cuda);
        let med_local = clarans_cluster(
            &sample_dist,
            sample_n,
            k,
            mp.cluster_fraction,
            mp.cluster_iters,
        );
        med_local.into_iter().map(|m| sample_ids[m]).collect()
    } else {
        sample_ids[..k].to_vec()
    };

    // Assign every sequence in `seqs` to its nearest seed (GPU batched k-seed LCS or CPU SIMD)
    let mut assignments = vec![0usize; n];
    let max_len = seqs.iter().map(|s| s.data.len()).max().unwrap_or(0);
    let gpu_lcs = if let Some(gpu) = cuda {
        if n >= 256 && max_len <= 1024 {
            let (flat, offsets, lens) = pack_seqs_flat(seqs);
            let qids: Vec<u32> = seed_ids.iter().map(|&s| s as u32).collect();
            gpu.lcs_queries_vs_all(n as u32, &flat, &offsets, &lens, &qids).ok()
        } else {
            None
        }
    } else {
        None
    };

    if let Some(lcs_mat) = gpu_lcs {
        assignments.par_iter_mut().enumerate().for_each(|(j, asgn)| {
            let len_j = seqs[j].data.len() as u32;
            let mut best_d = f64::MAX;
            let mut best_s = 0usize;
            for s_idx in 0..k {
                let len_s = seqs[seed_ids[s_idx]].data.len() as u32;
                let d = calc_dist_f64(lcs_mat[s_idx * n + j], len_s, len_j, measure);
                if d < best_d {
                    best_d = d;
                    best_s = s_idx;
                }
            }
            *asgn = best_s;
        });
    } else {
        let all_slices: Vec<&[u8]> = seqs.iter().map(|s| s.data.as_slice()).collect();
        let seed_lcs: Vec<Vec<u32>> = seed_ids
            .par_iter()
            .map(|&sid| {
                let mut u_buf = Vec::new();
                let mut ptrs = Vec::new();
                let mut lens = Vec::new();
                let mut out = Vec::new();
                cpu_lcs_one_vs_targets(seqs[sid].data.as_slice(), &all_slices, &mut u_buf, &mut ptrs, &mut lens, &mut out);
                out
            })
            .collect();
        assignments.par_iter_mut().enumerate().for_each(|(j, asgn)| {
            let len_j = seqs[j].data.len() as u32;
            let mut best_d = f64::MAX;
            let mut best_s = 0usize;
            for s_idx in 0..k {
                let len_s = seqs[seed_ids[s_idx]].data.len() as u32;
                let d = calc_dist_f64(seed_lcs[s_idx][j], len_s, len_j, measure);
                if d < best_d {
                    best_d = d;
                    best_s = s_idx;
                }
            }
            *asgn = best_s;
        });
    }

    for (s_idx, &sid) in seed_ids.iter().enumerate() {
        assignments[sid] = s_idx;
    }

    let mut subgroups: Vec<Vec<&Sequence>> = vec![Vec::new(); k];
    for (j, &s_idx) in assignments.iter().enumerate() {
        subgroups[s_idx].push(seqs[j]);
    }

    // Compute subtree node-id offsets and recurse
    let mut sub_tops = vec![0usize; k];
    let mut subroots = vec![-1i32; k];
    let mut cur_top = previous_top;
    for s_idx in 0..k {
        if subgroups[s_idx].len() > 1 {
            sub_tops[s_idx] = cur_top;
            cur_top += subgroups[s_idx].len() - 1;
            subroots[s_idx] = (cur_top - 1) as i32;
        }
    }

    let sub_results: Vec<(Vec<TreeNode>, Option<MstBackendInfo>)> = (0..k)
        .into_par_iter()
        .map(|s_idx| -> Result<(Vec<TreeNode>, Option<MstBackendInfo>), String> {
            if subgroups[s_idx].len() > 1 {
                let (st, info) = build_medoid_step(
                    &subgroups[s_idx],
                    method,
                    measure,
                    use_clarans,
                    mp,
                    sub_tops[s_idx],
                    cuda,
                )?;
                Ok((st, Some(info)))
            } else {
                Ok((Vec::new(), None))
            }
        })
        .collect::<Result<Vec<_>, String>>()?;

    let mut result = Vec::with_capacity(n - 1);
    let mut observed_fb: Option<String> = None;
    let mut used_cuda_sub = false;
    for (st, maybe_info) in sub_results {
        result.extend(st);
        if let Some(info) = maybe_info {
            if info.backend.starts_with("cuda") {
                used_cuda_sub = true;
            }
            if observed_fb.is_none() && info.fallback_reason.is_some() {
                observed_fb = info.fallback_reason;
            }
        }
    }

    let seed_seqs: Vec<&Sequence> = seed_ids.iter().map(|&sid| seqs[sid]).collect();
    let (mut top_tree, top_info) = build_partial_tree(&seed_seqs, method, measure, cuda)?;
    if top_info.backend.starts_with("cuda") {
        used_cuda_sub = true;
    }
    if observed_fb.is_none() && top_info.fallback_reason.is_some() {
        observed_fb = top_info.fallback_reason;
    }
    for node in &mut top_tree {
        node.0 = if (node.0 as usize) < k {
            let s_idx = node.0 as usize;
            if subgroups[s_idx].len() > 1 {
                subroots[s_idx]
            } else {
                seed_seqs[s_idx].sequence_no as i32
            }
        } else {
            node.0 + cur_top as i32 - k as i32
        };
        node.1 = if (node.1 as usize) < k {
            let s_idx = node.1 as usize;
            if subgroups[s_idx].len() > 1 {
                subroots[s_idx]
            } else {
                seed_seqs[s_idx].sequence_no as i32
            }
        } else {
            node.1 + cur_top as i32 - k as i32
        };
    }
    result.extend(top_tree);
    let backend = if cuda.is_some() && used_cuda_sub {
        "cuda_medoid"
    } else if cuda.is_some() {
        "cuda_medoid_cpu_leaves"
    } else {
        "cpu_medoid"
    }
    .to_string();
    Ok((
        result,
        MstBackendInfo {
            backend,
            fallback_reason: observed_fb,
        },
    ))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MstBackendInfo {
    pub backend: String,
    pub fallback_reason: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MstPreference {
    Auto,
    ForcedPrim,
    ForcedBoruvka,
}

fn parse_mst_preference() -> Result<MstPreference, String> {
    match std::env::var("FAMSA_CUDA_MST") {
        Err(_) => Ok(MstPreference::Auto),
        Ok(val) => {
            let v = val.trim();
            if v.is_empty() || v == "auto" {
                Ok(MstPreference::Auto)
            } else if v == "prim" {
                Ok(MstPreference::ForcedPrim)
            } else if v == "boruvka" {
                Ok(MstPreference::ForcedBoruvka)
            } else {
                Err(format!(
                    "Invalid FAMSA_CUDA_MST='{v}' (expected auto, prim, or boruvka)"
                ))
            }
        }
    }
}

/// Top-level guide tree builder for unique sequences (returns tree of length 2*n_unique - 1),
/// optional MST total weight, and actual executed Stage 1 backend + fallback reason.
/// Fails closed if `FAMSA_CUDA_MST=prim|boruvka` is explicitly forced and cannot run, or if
/// the GPU Prim kernel reports an invariant violation (`rc == -11`).
pub fn build_guide_tree_checked(
    unique_seqs: &[&Sequence],
    method: GuideTreeMethod,
    heuristic: GuideTreeHeuristic,
    measure: DistanceMeasure,
    medoid: &MedoidParams,
    cuda: Option<&CudaBackend>,
) -> Result<(TreeStructure, Option<f64>, MstBackendInfo), String> {
    let n = unique_seqs.len();
    if n < 2 {
        return Ok((
            vec![(-1, -1); n],
            Some(0.0),
            MstBackendInfo {
                backend: "trivial".to_string(),
                fallback_reason: None,
            },
        ));
    }

    if heuristic != GuideTreeHeuristic::None && n >= medoid.threshold {
        if matches!(method, GuideTreeMethod::Sl | GuideTreeMethod::Slink) {
            let pref = parse_mst_preference()?;
            if cuda.is_none() && pref != MstPreference::Auto {
                return Err(
                    "FAMSA_CUDA_MST=prim|boruvka was explicitly requested, but CUDA backend is unavailable"
                        .to_string(),
                );
            }
        }
        let use_clarans = heuristic == GuideTreeHeuristic::MedoidTree;
        let (internal, info) =
            build_medoid_step(unique_seqs, method, measure, use_clarans, medoid, n, cuda)?;
        let mut tree = vec![(-1, -1); n];
        tree.extend(internal);
        return Ok((tree, None, info));
    }

    match method {
        GuideTreeMethod::Sl | GuideTreeMethod::Slink => {
            let (edges, info) = run_sl_mst_checked(unique_seqs, measure, cuda, false)?;
            let total_w: f64 = edges.iter().map(|e| e.dist).sum();
            Ok((
                linkage_tree(n, edges, method == GuideTreeMethod::Slink),
                Some(total_w),
                info,
            ))
        }
        GuideTreeMethod::Upgma => {
            let (d, used_cuda) = compute_dist_matrix_f32_with_backend(unique_seqs, measure, false, false, cuda);
            let backend = if used_cuda { "cuda_upgma" } else { "cpu_upgma" }.to_string();
            Ok((
                build_upgma_tree_from_dist(d, n, false),
                None,
                MstBackendInfo { backend, fallback_reason: None },
            ))
        }
        GuideTreeMethod::UpgmaModified => {
            let (d, used_cuda) = compute_dist_matrix_f32_with_backend(unique_seqs, measure, false, false, cuda);
            let backend = if used_cuda { "cuda_upgma_mod" } else { "cpu_upgma_mod" }.to_string();
            Ok((
                build_upgma_tree_from_dist(d, n, true),
                None,
                MstBackendInfo { backend, fallback_reason: None },
            ))
        }
        GuideTreeMethod::Nj => {
            let (d, used_cuda) = compute_dist_matrix_f32_with_backend(unique_seqs, measure, false, false, cuda);
            let backend = if used_cuda { "cuda_nj" } else { "cpu_nj" }.to_string();
            Ok((
                build_nj_tree_from_dist(d, n),
                None,
                MstBackendInfo { backend, fallback_reason: None },
            ))
        }
        GuideTreeMethod::Imported => unreachable!(),
    }
}

/// Top-level guide tree builder for unique sequences (returns tree of length 2*n_unique - 1).
/// Also returns Option<f64> MST total edge weight when SL/Boruvka is used.
pub fn build_guide_tree(
    unique_seqs: &[&Sequence],
    method: GuideTreeMethod,
    heuristic: GuideTreeHeuristic,
    measure: DistanceMeasure,
    medoid: &MedoidParams,
    cuda: Option<&CudaBackend>,
) -> (TreeStructure, Option<f64>) {
    let (tree, w, _) =
        build_guide_tree_checked(unique_seqs, method, heuristic, measure, medoid, cuda)
            .expect("guide tree build failed");
    (tree, w)
}

/// Parse Newick tree file into TreeStructure indexed by `sorted_seqs`.
pub fn load_newick(path: &str, sorted_seqs: &[Sequence]) -> Result<TreeStructure, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("Unable to open Newick file {}: {}", path, e))?;
    let desc_raw: String = raw.chars().filter(|&c| c != '\r' && c != '\n').collect();
    let desc = desc_raw.trim_end_matches(';');
    if desc.is_empty() {
        return Err("Empty Newick description".to_string());
    }

    let mut name_to_id: HashMap<&str, i32> = HashMap::with_capacity(sorted_seqs.len());
    for (i, s) in sorted_seqs.iter().enumerate() {
        let name = s.id.strip_prefix('>').unwrap_or(&s.id);
        name_to_id.insert(name, i as i32);
    }

    let n = sorted_seqs.len();
    let mut tree = vec![(-1i32, -1i32); 2 * n];
    let mut prevs = vec![-1i32; 2 * n + 1];
    let mut cur_pos = (2 * n - 1) as i32;
    let mut free_pos = cur_pos - 1;
    let mut second_branch = false;

    let bytes = desc.as_bytes();
    let mut p = 0usize;
    while p < bytes.len() {
        let b = bytes[p];
        match b {
            b'(' => {
                if second_branch {
                    tree[cur_pos as usize].1 = free_pos;
                } else {
                    tree[cur_pos as usize].0 = free_pos;
                }
                prevs[free_pos as usize] = cur_pos;
                cur_pos = free_pos;
                free_pos -= 1;
                second_branch = false;
                p += 1;
            }
            b',' => {
                second_branch = true;
                p += 1;
            }
            b')' => {
                cur_pos = prevs[cur_pos as usize];
                p += 1;
            }
            b':' => {
                p += 1;
                while p < bytes.len()
                    && !matches!(bytes[p], b',' | b')' | b'(')
                {
                    p += 1;
                }
            }
            c if c.is_ascii_whitespace() => {
                p += 1;
            }
            _ => {
                let start = p;
                while p < bytes.len() && !matches!(bytes[p], b')' | b',' | b':' | b'(') {
                    p += 1;
                }
                let name = &desc[start..p];
                let id = *name_to_id
                    .get(name)
                    .ok_or_else(|| format!("Sequence '{}' in Newick tree not found in FASTA", name))?;
                if second_branch {
                    tree[cur_pos as usize].1 = id;
                } else {
                    tree[cur_pos as usize].0 = id;
                }
            }
        }
    }
    tree.pop();
    Ok(tree)
}

/// Collapse an imported full tree onto unique representatives (matches FAMSA2 GuideTree::toUnique).
pub fn tree_to_unique(tree: &mut TreeStructure, orig2unique: &[usize], n_uniques: usize) {
    let n_total = orig2unique.len();
    if n_total == n_uniques {
        return;
    }
    let offset = n_total - n_uniques;
    tree.drain(n_uniques..n_total);

    let mut out_ids = vec![0i32; tree.len()];
    for (i, slot) in out_ids.iter_mut().enumerate().take(n_uniques) {
        *slot = i as i32;
    }
    let mut n_dups = 0usize;

    for i in n_uniques..tree.len() {
        let mut a = tree[i].0 as usize;
        let mut b = tree[i].1 as usize;
        a = if a < n_total { orig2unique[a] } else { a - offset };
        b = if b < n_total { orig2unique[b] } else { b - offset };
        tree[i] = (a as i32, b as i32);

        let a_is_dup = (out_ids[a] as usize) < n_uniques;
        let b_is_dup = (out_ids[b] as usize) < n_uniques;

        if a == b || (a_is_dup && b as i32 == out_ids[a]) {
            n_dups += 1;
            out_ids[i] = b as i32;
        } else if b_is_dup && a as i32 == out_ids[b] {
            n_dups += 1;
            out_ids[i] = a as i32;
        } else {
            tree[i] = (out_ids[a], out_ids[b]);
            out_ids[i] = (i - n_dups) as i32;
        }
    }

    for i in n_uniques..tree.len() {
        if (out_ids[i] as usize) >= n_uniques {
            let dst = out_ids[i] as usize;
            tree[dst] = tree[i];
        }
    }
    let new_len = tree.len() - n_dups;
    tree.truncate(new_len);
}

/// Expand a unique-sequence guide tree back to include duplicates for Newick export.
pub fn tree_from_unique(tree: &mut TreeStructure, orig2unique: &[usize]) {
    let n_total = orig2unique.len();
    let n_uniques = tree.len().div_ceil(2);
    let n_dups = n_total - n_uniques;
    if n_dups == 0 {
        return;
    }

    let mut u2o: Vec<Vec<usize>> = vec![Vec::new(); n_uniques];
    for (i, &u) in orig2unique.iter().enumerate() {
        u2o[u].push(i);
    }

    let mut new_tree = vec![(-1i32, -1i32); 2 * n_total - 1];
    let mut out_ids = vec![0i32; n_uniques];
    let mut node_id = n_total;

    for iu in 0..n_uniques {
        let occs = &u2o[iu];
        for i in 1..occs.len() {
            if i == 1 {
                new_tree[node_id] = (occs[0] as i32, occs[1] as i32);
            } else {
                new_tree[node_id] = (occs[i] as i32, (node_id - 1) as i32);
            }
            node_id += 1;
        }
        out_ids[iu] = if occs.len() > 1 {
            (node_id - 1) as i32
        } else {
            occs[0] as i32
        };
    }

    for &(a, b) in tree.iter().skip(n_uniques) {
        let na = if (a as usize) < n_uniques {
            out_ids[a as usize]
        } else {
            a + (2 * n_dups) as i32
        };
        let nb = if (b as usize) < n_uniques {
            out_ids[b as usize]
        } else {
            b + (2 * n_dups) as i32
        };
        new_tree[node_id] = (na, nb);
        node_id += 1;
    }
    *tree = new_tree;
}

/// Save guide tree in exact FAMSA2 Newick format.
pub fn save_newick(output_path: &str, sorted_seqs: &[Sequence], tree: &TreeStructure) -> io::Result<()> {
    let mut out = String::new();
    let n = sorted_seqs.len();
    if tree.is_empty() {
        return Ok(());
    }
    let last_pos = tree.len() - 1;
    let mut prevs = vec![-1i32; tree.len() + 1];
    let mut visits = vec![0u8; tree.len() + 1];
    let mut cur = last_pos;

    loop {
        if cur < n {
            let id = sorted_seqs[cur].id.strip_prefix('>').unwrap_or(&sorted_seqs[cur].id);
            out.push_str(id);
            out.push_str(":1.0");
            cur = prevs[cur] as usize;
        } else if visits[cur] == 0 {
            out.push('(');
            let dest = tree[cur].0 as usize;
            visits[cur] = 1;
            prevs[dest] = cur as i32;
            cur = dest;
        } else if visits[cur] == 1 {
            out.push(',');
            let dest = tree[cur].1 as usize;
            visits[cur] = 2;
            prevs[dest] = cur as i32;
            cur = dest;
        } else {
            if cur == last_pos {
                out.push_str(");");
                break;
            }
            out.push_str("):1.0");
            visits[cur] = 3;
            cur = prevs[cur] as usize;
        }
    }

    if output_path == "STDOUT" {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        lock.write_all(out.as_bytes())?;
        lock.flush()?;
    } else {
        std::fs::write(output_path, out.as_bytes())?;
    }
    Ok(())
}
