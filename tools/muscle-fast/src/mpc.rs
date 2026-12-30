//! MPCFlat: MUSCLE 5.3 PPP (`-align`) pipeline driver.
//! Orchestrates Pair-HMM posteriors (GPU or CPU SIMD), UPGMA5 biased guide tree,
//! ProbCons sparse consistency (GPU or CPU), progressive EA alignment,
//! iterative refinement, guide-tree/input sorting, and duplicate re-insertion.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::cuda_loader::CudaBackend;
use crate::fasta::{derep, SeqRecord};
use crate::ffi::{
    mf_build_post_rows, mf_cons_pair, mf_ea_dp_traceback, mf_pair_batch_work_floats,
    mf_pair_post_batch, mf_pair_work_floats, MfEntry, MfPairTask, MfSparseStore,
};
use crate::hmm::MfHmm;
use crate::pool::{effective_threads, parallel_for_chunks, parallel_for_chunks_with_init};
use crate::tree::TreePerm;
use crate::upgma::{build_upgma5_biased, tri_sub};

#[derive(Clone, Debug)]
pub struct AlignConfig {
    pub cons_iters: u32,
    pub refine_iters: u32,
    pub tree_perm: TreePerm,
    pub input_order: bool,
    pub threads: usize,
    pub verbose: bool,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            cons_iters: 2,
            refine_iters: 100,
            tree_perm: TreePerm::None,
            input_order: false,
            threads: 0,
            verbose: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct StageTimings {
    pub posteriors_s: f64,
    pub tree_s: f64,
    pub consistency_s: f64,
    pub progressive_s: f64,
    pub refine_s: f64,
    pub total_s: f64,
}

#[inline]
pub fn pair_index(n: usize, i: usize, j: usize) -> usize {
    debug_assert!(i < j);
    i * n - (i * (i + 1)) / 2 + (j - i - 1)
}

pub struct SparseMatrices {
    pub nseq: usize,
    pub seq_len: Vec<u32>,
    pub row_off: Vec<u64>,
    pub ent_off: Vec<u64>,
    pub offsets: Vec<u32>,
    pub entries: Vec<MfEntry>,
    pub trow_off: Vec<u64>,
    pub toffsets: Vec<u32>,
    pub tentries: Vec<MfEntry>,
    /// Mapping from CSR entry index -> CSC entry index (for O(nnz) p-value refresh).
    pub csr_to_csc: Vec<u32>,
}

impl SparseMatrices {
    pub fn build_transposes(&mut self, threads: usize) {
        let n = self.nseq;
        let npairs = self.row_off.len();
        let mut trow_off = vec![0u64; npairs];
        let mut total_toff: u64 = 0;
        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(npairs);
        let mut p = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                pairs.push((i as u32, j as u32));
                trow_off[p] = total_toff;
                total_toff += (self.seq_len[j] as u64) + 1;
                p += 1;
            }
        }
        let mut toffsets = vec![0u32; total_toff as usize];
        let mut tentries = vec![MfEntry { p: 0.0, col: 0 }; self.entries.len()];
        let mut csr_to_csc = vec![0u32; self.entries.len()];

        let toff_ptr = toffsets.as_mut_ptr() as usize;
        let tent_ptr = tentries.as_mut_ptr() as usize;
        let map_ptr = csr_to_csc.as_mut_ptr() as usize;

        parallel_for_chunks_with_init(npairs, 32, threads, Vec::<u32>::new, |counts, lo, hi| {
            for pidx in lo..hi {
                let (xi, yi) = pairs[pidx];
                let lx = self.seq_len[xi as usize] as usize;
                let ly = self.seq_len[yi as usize] as usize;
                let ro = self.row_off[pidx] as usize;
                let eo = self.ent_off[pidx] as usize;
                let tro = trow_off[pidx] as usize;
                let off = &self.offsets[ro..ro + lx + 1];
                let nnz = off[lx] as usize;
                let ent = &self.entries[eo..eo + nnz];

                counts.clear();
                counts.resize(ly + 1, 0);
                for e in ent {
                    counts[e.col as usize + 1] += 1;
                }
                for c in 0..ly {
                    counts[c + 1] += counts[c];
                }
                unsafe {
                    let dst_toff = (toff_ptr as *mut u32).add(tro);
                    std::ptr::copy_nonoverlapping(counts.as_ptr(), dst_toff, ly + 1);
                    let dst_tent = (tent_ptr as *mut MfEntry).add(eo);
                    let dst_map = (map_ptr as *mut u32).add(eo);
                    for r in 0..lx {
                        let a = off[r] as usize;
                        let b = off[r + 1] as usize;
                        for (k, e) in ent.iter().enumerate().take(b).skip(a) {
                            let c = e.col as usize;
                            let pos = counts[c] as usize;
                            counts[c] += 1;
                            *dst_tent.add(pos) = MfEntry { p: e.p, col: r as u32 };
                            *dst_map.add(k) = pos as u32;
                        }
                    }
                }
            }
        });

        self.trow_off = trow_off;
        self.toffsets = toffsets;
        self.tentries = tentries;
        self.csr_to_csc = csr_to_csc;
    }

    pub fn refresh_transpose_probs(&mut self, threads: usize) {
        let npairs = self.ent_off.len();
        let total = self.entries.len();
        let tent_ptr = self.tentries.as_mut_ptr() as usize;
        parallel_for_chunks(npairs, 64, threads, |lo, hi| {
            for pidx in lo..hi {
                let eo = self.ent_off[pidx] as usize;
                let eo_end = if pidx + 1 < npairs {
                    self.ent_off[pidx + 1] as usize
                } else {
                    total
                };
                unsafe {
                    let dst_tent = (tent_ptr as *mut MfEntry).add(eo);
                    for k in eo..eo_end {
                        let pos = self.csr_to_csc[k] as usize;
                        (*dst_tent.add(pos)).p = self.entries[k].p;
                    }
                }
            }
        });
    }

    pub fn as_ffi(&self) -> MfSparseStore {
        let have_csc = !self.trow_off.is_empty() && !self.toffsets.is_empty();
        MfSparseStore {
            nseq: self.nseq as u32,
            npairs: self.row_off.len() as u64,
            seq_len: self.seq_len.as_ptr(),
            row_off: self.row_off.as_ptr(),
            ent_off: self.ent_off.as_ptr(),
            offsets: self.offsets.as_ptr(),
            entries: self.entries.as_ptr(),
            trow_off: if have_csc { self.trow_off.as_ptr() } else { std::ptr::null() },
            toffsets: if have_csc { self.toffsets.as_ptr() } else { std::ptr::null() },
            tentries: if have_csc { self.tentries.as_ptr() } else { std::ptr::null() },
        }
    }
}

/// Compute all pairwise posteriors + EA similarity matrix on CPU using SIMD batches.
pub fn calc_posteriors_cpu(
    hmm: &MfHmm,
    unique: &[SeqRecord],
    threads: usize,
) -> (Vec<f32>, SparseMatrices) {
    let n = unique.len();
    let npairs = (n * (n - 1)) / 2;
    let seq_len: Vec<u32> = unique.iter().map(|s| s.seq.len() as u32).collect();

    // Deterministic CSR row_off and pre-allocated flat offsets (eliminates npairs small Vec allocs).
    let mut row_off = vec![0u64; npairs];
    let mut total_off = 0usize;
    let mut p_idx = 0usize;
    for i in 0..n {
        let stride = seq_len[i] as usize + 1;
        for _ in (i + 1)..n {
            row_off[p_idx] = total_off as u64;
            total_off += stride;
            p_idx += 1;
        }
    }
    let mut offsets = vec![0u32; total_off];
    let mut ea_tri = vec![0.0f32; npairs];
    let mut pair_nnz = vec![0u32; npairs];

    // Group pairs by row i (same X), sorting partners j > i by descending LY
    // so SIMD lanes have nearly identical lengths, then sort groups by descending
    // work (LPT) to avoid tail stragglers and process outlier-length batches first.
    let batch_w = if unsafe { crate::ffi::mf_cpu_isa() } >= 3 { 16 } else { 8 };
    let mut row_groups: Vec<(usize, Vec<usize>)> = Vec::with_capacity(n.saturating_sub(1));
    for i in 0..n.saturating_sub(1) {
        let mut js: Vec<usize> = ((i + 1)..n).collect();
        js.sort_unstable_by(|&a, &b| seq_len[b].cmp(&seq_len[a]).then(a.cmp(&b)));
        for chunk in js.chunks(batch_w) {
            row_groups.push((i, chunk.to_vec()));
        }
    }
    row_groups.sort_unstable_by(|a, b| {
        let wa = (seq_len[a.0] as u64) * (seq_len[a.1[0]] as u64) * (a.1.len() as u64);
        let wb = (seq_len[b.0] as u64) * (seq_len[b.1[0]] as u64) * (b.1.len() as u64);
        wb.cmp(&wa).then_with(|| a.0.cmp(&b.0))
    });

    let off_ptr = offsets.as_mut_ptr() as usize;
    let row_off_ref = &row_off;
    let ea_ptr = ea_tri.as_mut_ptr() as usize;
    let nnz_ptr = pair_nnz.as_mut_ptr() as usize;

    let nt = effective_threads(threads).min(row_groups.len().max(1));
    let next_grp = AtomicUsize::new(0);
    let ngroups = row_groups.len();
    let mut worker_slabs: Vec<(Vec<MfEntry>, Vec<(usize, u32, u32)>)> =
        (0..nt).map(|_| (Vec::new(), Vec::new())).collect();

    std::thread::scope(|s| {
        for (slab, meta) in &mut worker_slabs {
            s.spawn(|| {
                let mut work: Vec<f32> = Vec::new();
                let mut tasks: Vec<MfPairTask> = Vec::with_capacity(16);
                let mut tmp_ents: Vec<MfEntry> = Vec::new();
                let mut ent_starts: [usize; 16] = [0; 16];
                loop {
                    let gidx = next_grp.fetch_add(1, Ordering::Relaxed);
                    if gidx >= ngroups {
                        break;
                    }
                    let (i, ref js) = row_groups[gidx];
                    let lx = seq_len[i];
                    let lx_usize = lx as usize;
                    let xptr = unique[i].seq.as_ptr();

                    let mut total_ent_need = 0usize;
                    for (k, &j) in js.iter().enumerate() {
                        ent_starts[k] = total_ent_need;
                        total_ent_need += lx_usize * (seq_len[j] as usize);
                    }
                    // Each lane needs capacity for a dense result, but only
                    // nnz entries are written. Leave the holes uninitialized.
                    tmp_ents.reserve(total_ent_need);

                    tasks.clear();
                    let ents_base = tmp_ents.as_mut_ptr();
                    for (k, &j) in js.iter().enumerate() {
                        let pidx = pair_index(n, i, j);
                        let ro = row_off_ref[pidx] as usize;
                        tasks.push(MfPairTask {
                            x: xptr,
                            y: unique[j].seq.as_ptr(),
                            lx,
                            ly: seq_len[j],
                            offsets: unsafe { (off_ptr as *mut u32).add(ro) },
                            entries: unsafe { ents_base.add(ent_starts[k]) },
                            nnz: 0,
                            ea: 0.0,
                        });
                    }
                    let need = unsafe {
                        let b = mf_pair_batch_work_floats(tasks.as_ptr(), tasks.len() as u32);
                        let mut mx = b;
                        for t in &tasks {
                            let sw = mf_pair_work_floats(t.lx, t.ly);
                            if sw > mx {
                                mx = sw;
                            }
                        }
                        mx as usize
                    };
                    if work.len() < need {
                        work.resize(need, 0.0);
                    }
                    unsafe {
                        mf_pair_post_batch(
                            hmm as *const MfHmm,
                            tasks.as_mut_ptr(),
                            tasks.len() as u32,
                            work.as_mut_ptr(),
                            work.len() as u64,
                        );
                    }
                    for (k, &j) in js.iter().enumerate() {
                        let pidx = pair_index(n, i, j);
                        let nnz = tasks[k].nnz as usize;
                        assert!(nnz <= lx_usize * seq_len[j] as usize);
                        let start = slab.len() as u32;
                        // SAFETY: both scalar and SIMD extraction initialize p
                        // and col for every entry in this lane's [0, nnz).
                        let slice = unsafe { std::slice::from_raw_parts(tasks[k].entries, nnz) };
                        slab.extend_from_slice(slice);
                        meta.push((pidx, start, nnz as u32));
                        unsafe {
                            *(nnz_ptr as *mut u32).add(pidx) = nnz as u32;
                            *(ea_ptr as *mut f32).add(tri_sub(j, i)) = tasks[k].ea;
                        }
                    }
                    // Release oversized outlier DP scratch before slabs grow large.
                    if work.capacity() > 4 * 1024 * 1024 && need * 4 < work.capacity() {
                        work = Vec::new();
                    }
                }
            });
        }
    });

    drop(row_groups);

    // Build ent_off and scatter worker slabs directly into flat `entries`, dropping
    // each worker slab immediately after copying (peak overhead +1/T vs +100%).
    let mut ent_off = vec![0u64; npairs];
    let mut total_ent: usize = 0;
    for p in 0..npairs {
        ent_off[p] = total_ent as u64;
        total_ent += pair_nnz[p] as usize;
    }
    drop(pair_nnz);
    let mut entries = vec![MfEntry { p: 0.0, col: 0 }; total_ent];
    for (slab, meta) in worker_slabs {
        for (pidx, start, nnz) in meta {
            let dst = ent_off[pidx] as usize;
            let s = start as usize;
            let len = nnz as usize;
            entries[dst..dst + len].copy_from_slice(&slab[s..s + len]);
        }
        drop(slab);
    }

    let mut sm = SparseMatrices {
        nseq: n,
        seq_len,
        row_off,
        ent_off,
        offsets,
        entries,
        trow_off: Vec::new(),
        toffsets: Vec::new(),
        tentries: Vec::new(),
        csr_to_csc: Vec::new(),
    };
    sm.build_transposes(threads);
    (ea_tri, sm)
}

/// Run `iters` iterations of ProbCons sparse consistency on CPU.
pub fn run_consistency_cpu(sm: &mut SparseMatrices, iters: u32, threads: usize) {
    let n = sm.nseq;
    if n < 3 || iters == 0 {
        return;
    }
    let npairs = sm.row_off.len();
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(npairs);
    for i in 0..n {
        for j in (i + 1)..n {
            pairs.push((i as u32, j as u32));
        }
    }
    let inv_n = 1.0f32 / (n as f32);
    let total_ent = sm.entries.len();
    let mut new_probs = vec![0.0f32; total_ent];

    for _iter in 0..iters {
        let store = sm.as_ffi();
        let out_ptr = new_probs.as_mut_ptr() as usize;
        let ent_off_ref = &sm.ent_off;
        let pairs_ref = &pairs;
        let lengths = &sm.seq_len;
        let store_ptr = &store as *const MfSparseStore as usize;

        parallel_for_chunks_with_init(npairs, 8, threads, Vec::<f32>::new, |acc, lo, hi| {
            let st = unsafe { &*(store_ptr as *const MfSparseStore) };
            for pidx in lo..hi {
                let (x, y) = pairs_ref[pidx];
                let need = (lengths[x as usize].min(16) as usize * lengths[y as usize] as usize).max(64);
                if acc.len() < need {
                    acc.resize(need, 0.0);
                }
                let eo = ent_off_ref[pidx] as usize;
                unsafe {
                    let dst = (out_ptr as *mut f32).add(eo);
                    mf_cons_pair(st, x, y, inv_n, dst, acc.as_mut_ptr());
                }
            }
        });

        for (dst, &p) in sm.entries.iter_mut().zip(new_probs.iter()) {
            dst.p = p;
        }
        sm.refresh_transpose_probs(threads);
    }
}

/// Compact MSA representation for progressive alignment and refinement.
#[derive(Clone)]
struct AlignedGroup {
    /// Unique-sequence indices (SMI).
    smis: Vec<u32>,
    /// Aligned character rows (all of equal length `ncols`).
    rows: Vec<Vec<u8>>,
    ncols: usize,
}

impl AlignedGroup {
    fn single(smi: u32, seq: &[u8]) -> Self {
        Self {
            smis: vec![smi],
            rows: vec![seq.to_vec()],
            ncols: seq.len(),
        }
    }

    fn build_pos_to_col(&self, p2c: &mut Vec<u32>, offs: &mut Vec<u64>) {
        p2c.clear();
        offs.clear();
        for row in &self.rows {
            offs.push(p2c.len() as u64);
            for (col, &ch) in row.iter().enumerate() {
                if ch != b'-' {
                    p2c.push(col as u32);
                }
            }
        }
    }

    fn project(&self, indices: &[usize]) -> Self {
        let m = indices.len();
        let mut smis = Vec::with_capacity(m);
        let ncols_in = self.ncols;
        let mut keep = vec![0u8; ncols_in];
        for &idx in indices {
            smis.push(self.smis[idx]);
            for (dst, &b) in keep.iter_mut().zip(self.rows[idx].iter()) {
                *dst |= (b != b'-') as u8;
            }
        }
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut kept_cols = 0usize;
        let mut c = 0usize;
        while c < ncols_in {
            if keep[c] != 0 {
                let start = c;
                while c < ncols_in && keep[c] != 0 {
                    c += 1;
                }
                kept_cols += c - start;
                runs.push((start, c));
            } else {
                c += 1;
            }
        }
        let mut rows = Vec::with_capacity(m);
        for &idx in indices {
            let src = &self.rows[idx];
            let mut out = Vec::with_capacity(kept_cols);
            for &(s, e) in &runs {
                out.extend_from_slice(&src[s..e]);
            }
            rows.push(out);
        }
        Self { smis, rows, ncols: kept_cols }
    }
}

struct AlignScratch {
    p2c1: Vec<u32>,
    p2c1_off: Vec<u64>,
    p2c2: Vec<u32>,
    p2c2_off: Vec<u64>,
    post: Vec<f32>,
    dprows: Vec<f32>,
    tb: Vec<u8>,
    path: Vec<u8>,
}

impl AlignScratch {
    fn new() -> Self {
        Self {
            p2c1: Vec::new(),
            p2c1_off: Vec::new(),
            p2c2: Vec::new(),
            p2c2_off: Vec::new(),
            post: Vec::new(),
            dprows: Vec::new(),
            tb: Vec::new(),
            path: Vec::new(),
        }
    }

    fn align_groups(
        &mut self,
        store: &MfSparseStore,
        g1: &AlignedGroup,
        g2: &AlignedGroup,
        threads: usize,
        cuda: Option<&CudaBackend>,
    ) -> AlignedGroup {
        let c1 = g1.ncols;
        let c2 = g2.ncols;
        g1.build_pos_to_col(&mut self.p2c1, &mut self.p2c1_off);
        g2.build_pos_to_col(&mut self.p2c2, &mut self.p2c2_off);

        let need_post = c1 * c2;
        if self.post.len() < need_post {
            self.post.resize(need_post, 0.0);
        }
        let need_dp = 2 * (c2 + 1);
        if self.dprows.len() < need_dp {
            self.dprows.resize(need_dp, 0.0);
        }
        let need_tb = (c1 + 1) * (c2 + 1);
        if self.tb.len() < need_tb {
            self.tb.resize(need_tb, 0);
        }
        let need_path = c1 + c2;
        if self.path.len() < need_path {
            self.path.resize(need_path, 0);
        }

        let n1 = g1.smis.len();
        let n2 = g2.smis.len();
        let nt = effective_threads(threads).min(16);
        let mut score = 0.0f32;
        let gpu_ok = if n1 * n2 >= 256 {
            if let Some(gpu) = cuda {
                gpu.build_post(
                    &g1.smis,
                    &self.p2c1,
                    &self.p2c1_off,
                    &g2.smis,
                    &self.p2c2,
                    &self.p2c2_off,
                    c1,
                    c2,
                    &mut self.post[..need_post],
                )
            } else {
                false
            }
        } else {
            false
        };
        if !gpu_ok {
            let total_p2c1 = self.p2c1.len();
            if nt > 1 && n1 * n2 >= 256 && c1 >= 64 {
                // Row-partitioned exact BuildPost: disjoint row strips of `self.post`
                // eliminate per-thread partial copies while preserving exact (a, b) f32 order.
                let strip_rows = c1.div_ceil(nt).max(16);
                let store_addr = store as *const MfSparseStore as usize;
                let smi1_ref = &g1.smis;
                let p2c1_ref = &self.p2c1;
                let p2c1_off_ref = &self.p2c1_off;
                let smi2_ref = &g2.smis;
                let p2c2_ref = &self.p2c2;
                let p2c2_off_ref = &self.p2c2_off;
                std::thread::scope(|s| {
                    for (tid, strip) in self.post[..need_post]
                        .chunks_mut(strip_rows * c2)
                        .enumerate()
                    {
                        let c1_lo = tid * strip_rows;
                        let c1_hi = (c1_lo + strip_rows).min(c1);
                        s.spawn(move || {
                            let mut pos_lo1 = Vec::with_capacity(n1);
                            let mut pos_hi1 = Vec::with_capacity(n1);
                            for a in 0..n1 {
                                let off = p2c1_off_ref[a] as usize;
                                let end = if a + 1 < n1 {
                                    p2c1_off_ref[a + 1] as usize
                                } else {
                                    total_p2c1
                                };
                                let slice = &p2c1_ref[off..end];
                                let lo = slice.partition_point(|&col| (col as usize) < c1_lo);
                                let hi = lo
                                    + slice[lo..]
                                        .partition_point(|&col| (col as usize) < c1_hi);
                                pos_lo1.push(lo as u32);
                                pos_hi1.push(hi as u32);
                            }
                            unsafe {
                                mf_build_post_rows(
                                    store_addr as *const MfSparseStore,
                                    c1_lo as u32,
                                    c1_hi as u32,
                                    n1 as u32,
                                    smi1_ref.as_ptr(),
                                    p2c1_ref.as_ptr(),
                                    p2c1_off_ref.as_ptr(),
                                    pos_lo1.as_ptr(),
                                    pos_hi1.as_ptr(),
                                    n2 as u32,
                                    smi2_ref.as_ptr(),
                                    p2c2_ref.as_ptr(),
                                    p2c2_off_ref.as_ptr(),
                                    c2 as u32,
                                    strip.as_mut_ptr(),
                                );
                            }
                        });
                    }
                });
            } else {
                let pos_lo1 = vec![0u32; n1];
                let mut pos_hi1 = Vec::with_capacity(n1);
                for a in 0..n1 {
                    let off = self.p2c1_off[a] as usize;
                    let end = if a + 1 < n1 {
                        self.p2c1_off[a + 1] as usize
                    } else {
                        total_p2c1
                    };
                    pos_hi1.push((end - off) as u32);
                }
                unsafe {
                    mf_build_post_rows(
                        store as *const MfSparseStore,
                        0,
                        c1 as u32,
                        n1 as u32,
                        g1.smis.as_ptr(),
                        self.p2c1.as_ptr(),
                        self.p2c1_off.as_ptr(),
                        pos_lo1.as_ptr(),
                        pos_hi1.as_ptr(),
                        n2 as u32,
                        g2.smis.as_ptr(),
                        self.p2c2.as_ptr(),
                        self.p2c2_off.as_ptr(),
                        c2 as u32,
                        self.post.as_mut_ptr(),
                    );
                }
            }
        }
        let path_len = unsafe {
            mf_ea_dp_traceback(
                self.post.as_ptr(),
                c1 as u32,
                c2 as u32,
                self.dprows.as_mut_ptr(),
                self.tb.as_mut_ptr(),
                self.path.as_mut_ptr(),
                &mut score,
            ) as usize
        };
        let path = &self.path[..path_len];

        // Precompute copy/gap run-length scripts once for g1 and g2.
        let mut ops1: Vec<(usize, usize)> = Vec::new(); // (src_start, len) if len>0 else gap_len in src_start
        let mut ops1_is_gap: Vec<bool> = Vec::new();
        {
            let mut src_pos = 0usize;
            let mut p = 0usize;
            while p < path_len {
                if path[p] == b'B' || path[p] == b'X' {
                    let s0 = src_pos;
                    while p < path_len && (path[p] == b'B' || path[p] == b'X') {
                        src_pos += 1;
                        p += 1;
                    }
                    ops1.push((s0, src_pos - s0));
                    ops1_is_gap.push(false);
                } else {
                    let p0 = p;
                    while p < path_len && path[p] == b'Y' {
                        p += 1;
                    }
                    ops1.push((p - p0, 0));
                    ops1_is_gap.push(true);
                }
            }
        }
        let mut ops2: Vec<(usize, usize)> = Vec::new();
        let mut ops2_is_gap: Vec<bool> = Vec::new();
        {
            let mut src_pos = 0usize;
            let mut p = 0usize;
            while p < path_len {
                if path[p] == b'B' || path[p] == b'Y' {
                    let s0 = src_pos;
                    while p < path_len && (path[p] == b'B' || path[p] == b'Y') {
                        src_pos += 1;
                        p += 1;
                    }
                    ops2.push((s0, src_pos - s0));
                    ops2_is_gap.push(false);
                } else {
                    let p0 = p;
                    while p < path_len && path[p] == b'X' {
                        p += 1;
                    }
                    ops2.push((p - p0, 0));
                    ops2_is_gap.push(true);
                }
            }
        }

        let mut smis = Vec::with_capacity(g1.smis.len() + g2.smis.len());
        smis.extend_from_slice(&g1.smis);
        smis.extend_from_slice(&g2.smis);
        let mut rows = Vec::with_capacity(smis.len());
        for r in &g1.rows {
            let mut out = Vec::with_capacity(path_len);
            for (&(a, b), &is_gap) in ops1.iter().zip(ops1_is_gap.iter()) {
                if is_gap {
                    out.resize(out.len() + a, b'-');
                } else {
                    out.extend_from_slice(&r[a..a + b]);
                }
            }
            rows.push(out);
        }
        for r in &g2.rows {
            let mut out = Vec::with_capacity(path_len);
            for (&(a, b), &is_gap) in ops2.iter().zip(ops2_is_gap.iter()) {
                if is_gap {
                    out.resize(out.len() + a, b'-');
                } else {
                    out.extend_from_slice(&r[a..a + b]);
                }
            }
            rows.push(out);
        }
        AlignedGroup { smis, rows, ncols: path_len }
    }
}

/// Run the complete MUSCLE 5.3 PPP (`-align`) pipeline on `input_seqs`.
pub fn run_mpc_align(
    input_seqs: &[SeqRecord],
    hmm: &MfHmm,
    cfg: &AlignConfig,
    cuda: Option<&CudaBackend>,
) -> Result<(Vec<SeqRecord>, StageTimings), String> {
    let t_all = Instant::now();
    let mut timings = StageTimings::default();

    let dr = derep(input_seqs);
    let unique = dr.unique;
    let n = unique.len();
    if n <= 1 {
        timings.total_s = t_all.elapsed().as_secs_f64();
        return Ok((input_seqs.to_vec(), timings));
    }

    let labels: Vec<String> = unique.iter().map(|s| s.label.clone()).collect();
    let mut label_to_idx: HashMap<String, u32> = HashMap::with_capacity(n);
    for (i, l) in labels.iter().enumerate() {
        label_to_idx.insert(l.clone(), i as u32);
    }

    // 1. Pairwise posteriors + EA lower triangle
    let t0 = Instant::now();
    let (ea_tri, mut sm) = if let Some(gpu) = cuda {
        let mut seqs_flat: Vec<u8> = Vec::new();
        let mut seq_off: Vec<u64> = Vec::with_capacity(n);
        let mut seq_len: Vec<u32> = Vec::with_capacity(n);
        for s in unique.iter().take(n) {
            seq_off.push(seqs_flat.len() as u64);
            seq_len.push(s.seq.len() as u32);
            seqs_flat.extend_from_slice(&s.seq);
        }
        let (ea_mat, row_off, ent_off, offsets, entries) =
            gpu.calc_posteriors(hmm, &seqs_flat, &seq_off, &seq_len)?;
        let mut ea_tri = Vec::with_capacity((n * (n - 1)) / 2);
        for i in 1..n {
            for j in 0..i {
                ea_tri.push(ea_mat[i * n + j]);
            }
        }
        let sm = SparseMatrices {
            nseq: n,
            seq_len,
            row_off,
            ent_off,
            offsets,
            entries,
            trow_off: Vec::new(),
            toffsets: Vec::new(),
            tentries: Vec::new(),
            csr_to_csc: Vec::new(),
        };
        (ea_tri, sm)
    } else {
        calc_posteriors_cpu(hmm, &unique, cfg.threads)
    };
    timings.posteriors_s = t0.elapsed().as_secs_f64();

    // 2. Guide tree (UPGMA5 biased + permutation)
    let t0 = Instant::now();
    let mut guide_tree = build_upgma5_biased(&labels, ea_tri);
    guide_tree.perm(cfg.tree_perm);
    let (join1, join2) = guide_tree.join_order(&label_to_idx);
    timings.tree_s = t0.elapsed().as_secs_f64();

    // 3. Consistency
    let t0 = Instant::now();
    if let Some(gpu) = cuda {
        if n >= 3 && cfg.cons_iters > 0 {
            gpu.run_consistency(
                n,
                &sm.seq_len,
                cfg.cons_iters,
                &sm.row_off,
                &sm.ent_off,
                &sm.offsets,
                &mut sm.entries,
            )?;
        }
    } else {
        run_consistency_cpu(&mut sm, cfg.cons_iters, cfg.threads);
        // Drop csr_to_csc mapping immediately; retain CSC transposes for exact
        // row-partitioned sequential BuildPost without per-thread partial copies.
        sm.csr_to_csc = Vec::new();
    }
    timings.consistency_s = t0.elapsed().as_secs_f64();

    // 4. Progressive alignment
    let t0 = Instant::now();
    let store = sm.as_ffi();
    let join_count = n - 1;
    let node_count = n + join_count;
    let mut prog: Vec<Option<AlignedGroup>> = Vec::with_capacity(node_count);
    for (i, u) in unique.iter().enumerate().take(n) {
        prog.push(Some(AlignedGroup::single(i as u32, &u.seq)));
    }
    let mut scratch = AlignScratch::new();
    for k in 0..join_count {
        let i1 = join1[k] as usize;
        let i2 = join2[k] as usize;
        let g1 = prog[i1].take().expect("prog node 1 missing");
        let g2 = prog[i2].take().expect("prog node 2 missing");
        let g12 = scratch.align_groups(&store, &g1, &g2, cfg.threads, cuda);
        prog.push(Some(g12));
    }
    let mut msa = prog[node_count - 1].take().expect("root MSA missing");
    timings.progressive_s = t0.elapsed().as_secs_f64();

    // 5. Iterative refinement (exact glibc rand() % 2 partition matching upstream)
    let t0 = Instant::now();
    if n >= 3 && cfg.refine_iters > 0 {
        let mut idx1: Vec<usize> = Vec::with_capacity(n);
        let mut idx2: Vec<usize> = Vec::with_capacity(n);
        for _ in 0..cfg.refine_iters {
            idx1.clear();
            idx2.clear();
            for seq_idx in 0..n {
                let r = unsafe { libc::rand() };
                if r % 2 == 0 {
                    idx1.push(seq_idx);
                } else {
                    idx2.push(seq_idx);
                }
            }
            if idx1.is_empty() || idx2.is_empty() {
                continue;
            }
            let g1 = msa.project(&idx1);
            let g2 = msa.project(&idx2);
            msa = scratch.align_groups(&store, &g1, &g2, cfg.threads, cuda);
        }
    }
    drop(scratch);
    drop(sm);
    timings.refine_s = t0.elapsed().as_secs_f64();

    // 6. Sort MSA (guide tree DFS order by default, or input order)
    let mut smi_to_pos = vec![0usize; n];
    for (pos, &smi) in msa.smis.iter().enumerate() {
        smi_to_pos[smi as usize] = pos;
    }
    let order_smis: Vec<usize> = if cfg.input_order {
        (0..n).collect()
    } else {
        guide_tree
            .depth_first_leaf_labels()
            .into_iter()
            .map(|lbl| label_to_idx[&lbl] as usize)
            .collect()
    };

    // 7. Insert duplicates immediately after their representative (exact MPCFlat::InsertDupes)
    let mut out_recs: Vec<SeqRecord> = Vec::with_capacity(input_seqs.len());
    for smi in order_smis {
        let pos = smi_to_pos[smi];
        let lbl = &labels[smi];
        let row = &msa.rows[pos];
        out_recs.push(SeqRecord { label: lbl.clone(), seq: row.clone() });
        if let Some(dupes) = dr.rep_to_dupes.get(lbl) {
            for dl in dupes {
                out_recs.push(SeqRecord { label: dl.clone(), seq: row.clone() });
            }
        }
    }

    timings.total_s = t_all.elapsed().as_secs_f64();
    Ok((out_recs, timings))
}
