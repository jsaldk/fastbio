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
    mf_align_profiles, mf_build_post_slice, mf_cons_pair, mf_ea_dp_traceback,
    mf_pair_batch_work_floats, mf_pair_post_batch, mf_pair_work_floats, MfEntry, MfPairTask,
    MfSparseStore,
};
use crate::hmm::MfHmm;
use crate::pool::{effective_threads, parallel_for_chunks};
use crate::tree::TreePerm;
use crate::upgma::build_upgma5_biased;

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

        parallel_for_chunks(npairs, 32, threads, |lo, hi| {
            let mut counts: Vec<u32> = Vec::new();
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
        MfSparseStore {
            nseq: self.nseq as u32,
            npairs: self.row_off.len() as u64,
            seq_len: self.seq_len.as_ptr(),
            row_off: self.row_off.as_ptr(),
            ent_off: self.ent_off.as_ptr(),
            offsets: self.offsets.as_ptr(),
            entries: self.entries.as_ptr(),
            trow_off: self.trow_off.as_ptr(),
            toffsets: self.toffsets.as_ptr(),
            tentries: self.tentries.as_ptr(),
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

    // Per-pair results: (offsets, entries, ea)
    let mut pair_offsets: Vec<Vec<u32>> = vec![Vec::new(); npairs];
    let mut pair_entries: Vec<Vec<MfEntry>> = vec![Vec::new(); npairs];
    let mut ea_mat = vec![0.0f32; n * n];

    // Group pairs by row i (same X), sorting partners j > i by descending LY
    // so SIMD lanes in each batch have nearly identical lengths (minimal padding).
    let batch_w = if unsafe { crate::ffi::mf_cpu_isa() } >= 3 { 16 } else { 8 };
    let mut row_groups: Vec<(usize, Vec<usize>)> = Vec::with_capacity(n.saturating_sub(1));
    for i in 0..n.saturating_sub(1) {
        let mut js: Vec<usize> = ((i + 1)..n).collect();
        js.sort_unstable_by(|&a, &b| seq_len[b].cmp(&seq_len[a]).then(a.cmp(&b)));
        for chunk in js.chunks(batch_w) {
            row_groups.push((i, chunk.to_vec()));
        }
    }

    let po_ptr = pair_offsets.as_mut_ptr() as usize;
    let pe_ptr = pair_entries.as_mut_ptr() as usize;
    let ea_ptr = ea_mat.as_mut_ptr() as usize;

    let nt = effective_threads(threads).min(row_groups.len().max(1));
    let next_grp = AtomicUsize::new(0);
    let ngroups = row_groups.len();

    std::thread::scope(|s| {
        for _ in 0..nt {
            s.spawn(|| {
                let mut work: Vec<f32> = Vec::new();
                let mut tasks: Vec<MfPairTask> = Vec::with_capacity(16);
                let mut tmp_offs: Vec<u32> = Vec::new();
                let mut tmp_ents: Vec<MfEntry> = Vec::new();
                let mut off_starts: [usize; 16] = [0; 16];
                let mut ent_starts: [usize; 16] = [0; 16];
                loop {
                    let gidx = next_grp.fetch_add(1, Ordering::Relaxed);
                    if gidx >= ngroups {
                        break;
                    }
                    let (i, ref js) = row_groups[gidx];
                    let lx = seq_len[i];
                    let lx_usize = lx as usize;
                    let off_stride = lx_usize + 1;
                    let xptr = unique[i].seq.as_ptr();

                    let mut total_off_need = 0usize;
                    let mut total_ent_need = 0usize;
                    for (k, &j) in js.iter().enumerate() {
                        off_starts[k] = total_off_need;
                        ent_starts[k] = total_ent_need;
                        total_off_need += off_stride;
                        total_ent_need += lx_usize * (seq_len[j] as usize);
                    }
                    if tmp_offs.len() < total_off_need {
                        tmp_offs.resize(total_off_need, 0);
                    }
                    // Each lane needs capacity for a dense result, but only
                    // nnz entries are written. Leave the holes uninitialized.
                    // len stays zero across batches, even when capacity grows.
                    tmp_ents.reserve(total_ent_need);

                    tasks.clear();
                    let offs_base = tmp_offs.as_mut_ptr();
                    let ents_base = tmp_ents.as_mut_ptr();
                    for (k, &j) in js.iter().enumerate() {
                        tasks.push(MfPairTask {
                            x: xptr,
                            y: unique[j].seq.as_ptr(),
                            lx,
                            ly: seq_len[j],
                            offsets: unsafe { offs_base.add(off_starts[k]) },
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
                        let os = off_starts[k];
                        let off_v = tmp_offs[os..os + off_stride].to_vec();
                        assert!(nnz <= lx_usize * seq_len[j] as usize);
                        // SAFETY: both scalar and SIMD extraction initialize p
                        // and col for every entry in this lane's [0, nnz).
                        // The allocation is unchanged until the copy completes.
                        let ent_v = unsafe {
                            std::slice::from_raw_parts(tasks[k].entries, nnz).to_vec()
                        };
                        unsafe {
                            *(po_ptr as *mut Vec<u32>).add(pidx) = off_v;
                            *(pe_ptr as *mut Vec<MfEntry>).add(pidx) = ent_v;
                            *(ea_ptr as *mut f32).add(i * n + j) = tasks[k].ea;
                            *(ea_ptr as *mut f32).add(j * n + i) = tasks[k].ea;
                        }
                    }
                }
            });
        }
    });

    drop(row_groups);

    // Concatenate into flat CSR arrays
    let mut row_off = vec![0u64; npairs];
    let mut ent_off = vec![0u64; npairs];
    let mut total_off: usize = 0;
    let mut total_ent: usize = 0;
    for p in 0..npairs {
        row_off[p] = total_off as u64;
        ent_off[p] = total_ent as u64;
        total_off += pair_offsets[p].len();
        total_ent += pair_entries[p].len();
    }
    let mut offsets = Vec::with_capacity(total_off);
    let mut entries = Vec::with_capacity(total_ent);
    for p in 0..npairs {
        offsets.extend_from_slice(&pair_offsets[p]);
        entries.extend_from_slice(&pair_entries[p]);
        pair_offsets[p] = Vec::new();
        pair_entries[p] = Vec::new();
    }

    drop(pair_offsets);
    drop(pair_entries);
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
    (ea_mat, sm)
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

        parallel_for_chunks(npairs, 8, threads, |lo, hi| {
            // The C kernel clears exactly LX * LY cells before reading.
            // A single long outlier should not inflate every worker's scratch.
            let cells = pairs_ref[lo..hi].iter()
                .map(|&(x, y)| lengths[x as usize] as usize * lengths[y as usize] as usize)
                .max()
                .unwrap_or(0);
            let mut acc = vec![0.0f32; cells.max(64)];
            let st = unsafe { &*(store_ptr as *const MfSparseStore) };
            for pidx in lo..hi {
                let (x, y) = pairs_ref[pidx];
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
        let mut rows = vec![Vec::with_capacity(self.ncols); m];
        for &idx in indices {
            smis.push(self.smis[idx]);
        }
        for col in 0..self.ncols {
            let mut all_gaps = true;
            for &idx in indices {
                if self.rows[idx][col] != b'-' {
                    all_gaps = false;
                    break;
                }
            }
            if all_gaps {
                continue;
            }
            for (k, &idx) in indices.iter().enumerate() {
                rows[k].push(self.rows[idx][col]);
            }
        }
        let ncols = if m > 0 { rows[0].len() } else { 0 };
        Self { smis, rows, ncols }
    }
}

struct AlignScratch {
    p2c1: Vec<u32>,
    p2c1_off: Vec<u64>,
    p2c2: Vec<u32>,
    p2c2_off: Vec<u64>,
    post: Vec<f32>,
    partials: Vec<Vec<f32>>,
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
            partials: Vec::new(),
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
        let nt = effective_threads(threads).min(n1).min(16);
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
        let path_len = if gpu_ok {
            unsafe {
                mf_ea_dp_traceback(
                    self.post.as_ptr(),
                    c1 as u32,
                    c2 as u32,
                    self.dprows.as_mut_ptr(),
                    self.tb.as_mut_ptr(),
                    self.path.as_mut_ptr(),
                    &mut score,
                ) as usize
            }
        } else if nt > 1 && n1 * n2 >= 512 {
            let chunk = n1.div_ceil(nt);
            let active_nt = n1.div_ceil(chunk);
            if self.partials.len() < active_nt {
                self.partials.resize_with(active_nt, Vec::new);
            }
            for buf in self.partials.iter_mut().take(active_nt) {
                if buf.len() < need_post {
                    buf.resize(need_post, 0.0);
                }
            }
            let store_addr = store as *const MfSparseStore as usize;
            let smi1_ref = &g1.smis;
            let p2c1_ref = &self.p2c1;
            let p2c1_off_ref = &self.p2c1_off;
            let smi2_ref = &g2.smis;
            let p2c2_ref = &self.p2c2;
            let p2c2_off_ref = &self.p2c2_off;
            std::thread::scope(|s| {
                for (tid, buf) in self.partials.iter_mut().take(active_nt).enumerate() {
                    let a_lo = tid * chunk;
                    let a_hi = (a_lo + chunk).min(n1);
                    s.spawn(move || unsafe {
                        mf_build_post_slice(
                            store_addr as *const MfSparseStore,
                            a_lo as u32,
                            a_hi as u32,
                            smi1_ref.as_ptr(),
                            p2c1_ref.as_ptr(),
                            p2c1_off_ref.as_ptr(),
                            n2 as u32,
                            smi2_ref.as_ptr(),
                            p2c2_ref.as_ptr(),
                            p2c2_off_ref.as_ptr(),
                            c1 as u32,
                            c2 as u32,
                            buf.as_mut_ptr(),
                        );
                    });
                }
            });
            self.post[..need_post].copy_from_slice(&self.partials[0][..need_post]);
            for p in self.partials.iter().take(active_nt).skip(1) {
                for (dst, &src) in self.post[..need_post].iter_mut().zip(p[..need_post].iter()) {
                    *dst += src;
                }
            }
            unsafe {
                mf_ea_dp_traceback(
                    self.post.as_ptr(),
                    c1 as u32,
                    c2 as u32,
                    self.dprows.as_mut_ptr(),
                    self.tb.as_mut_ptr(),
                    self.path.as_mut_ptr(),
                    &mut score,
                ) as usize
            }
        } else {
            unsafe {
                mf_align_profiles(
                    store as *const MfSparseStore,
                    n1 as u32,
                    g1.smis.as_ptr(),
                    self.p2c1.as_ptr(),
                    self.p2c1_off.as_ptr(),
                    n2 as u32,
                    g2.smis.as_ptr(),
                    self.p2c2.as_ptr(),
                    self.p2c2_off.as_ptr(),
                    c1 as u32,
                    c2 as u32,
                    self.post.as_mut_ptr(),
                    self.dprows.as_mut_ptr(),
                    self.tb.as_mut_ptr(),
                    self.path.as_mut_ptr(),
                    &mut score,
                ) as usize
            }
        };
        let path = &self.path[..path_len];

        let mut smis = Vec::with_capacity(g1.smis.len() + g2.smis.len());
        smis.extend_from_slice(&g1.smis);
        smis.extend_from_slice(&g2.smis);
        let mut rows = Vec::with_capacity(smis.len());
        for r in &g1.rows {
            let mut out = Vec::with_capacity(path_len);
            let mut idx = 0usize;
            for &op in path {
                if op == b'B' || op == b'X' {
                    out.push(r[idx]);
                    idx += 1;
                } else {
                    out.push(b'-');
                }
            }
            rows.push(out);
        }
        for r in &g2.rows {
            let mut out = Vec::with_capacity(path_len);
            let mut idx = 0usize;
            for &op in path {
                if op == b'B' || op == b'Y' {
                    out.push(r[idx]);
                    idx += 1;
                } else {
                    out.push(b'-');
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

    // 1. Pairwise posteriors + EA matrix
    let t0 = Instant::now();
    let (ea_mat, mut sm) = if let Some(gpu) = cuda {
        let mut seqs_flat: Vec<u8> = Vec::new();
        let mut seq_off: Vec<u64> = Vec::with_capacity(n);
        let mut seq_len: Vec<u32> = Vec::with_capacity(n);
        for s in unique.iter().take(n) {
            seq_off.push(seqs_flat.len() as u64);
            seq_len.push(s.seq.len() as u32);
            seqs_flat.extend_from_slice(&s.seq);
        }
        let (ea, row_off, ent_off, offsets, entries) =
            gpu.calc_posteriors(hmm, &seqs_flat, &seq_off, &seq_len)?;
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
        (ea, sm)
    } else {
        calc_posteriors_cpu(hmm, &unique, cfg.threads)
    };
    timings.posteriors_s = t0.elapsed().as_secs_f64();

    // 2. Guide tree (UPGMA5 biased + permutation)
    let t0 = Instant::now();
    let mut guide_tree = build_upgma5_biased(&labels, &ea_mat);
    drop(ea_mat);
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
        // Profile alignment reads only CSR in both sequence orientations.
        sm.trow_off = Vec::new();
        sm.toffsets = Vec::new();
        sm.tentries = Vec::new();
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
