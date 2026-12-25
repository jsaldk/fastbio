//! Fast parallel clean-room genome index (`genomeGenerate` + binary `star_fast.idx`).
//!
//! Forward-only encoded genome (0=A, 1=C, 2=G, 3=T, 4=N, 5=chromosome sentinel) +
//! 2-level parallel radix Suffix Array (`u32`) + direct `k`-mer SA-index bucket table +
//! annotated splice junction DB (`sjdb`) + gene exon intervals for `--quantMode GeneCounts`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::cli::Config;
use crate::cuda::CudaSeed;
use crate::gtf::{self, AnnotatedSj, GeneModel};
use crate::seq;
use crate::simd;

pub const SENTINEL: u8 = 5;
const IDX_MAGIC: &[u8; 8] = b"STARF01\0";
const MAX_CMP_DEPTH: usize = 256;

#[derive(Clone, Debug)]
pub struct ChromInfo {
    pub name: String,
    pub len: u32,
    pub offset: u32, // 0-based start offset in concatenated `genome`
}

#[derive(Clone, Copy, Debug)]
pub struct SjEntry {
    pub start: u32, // 0-based chr coord
    pub end: u32,   // 0-based chr coord (exclusive)
    pub strand: u8, // 0, 1 (+), 2 (-)
    pub annotated: bool,
}

pub struct GenomeIndex {
    pub chroms: Vec<ChromInfo>,
    pub chr_to_idx: HashMap<String, u32>,
    /// Concatenated forward chromosomes separated by SENTINEL (5), plus trailing sentinel.
    pub genome: Vec<u8>,
    /// Sorted suffix start offsets into `genome` (only suffixes whose first `k_bases` are A/C/G/T).
    pub sa: Vec<u32>,
    /// Bucket boundaries of length `4^k_bases + 1`.
    pub sa_index: Vec<u32>,
    pub k_bases: u32,
    pub sjdb_overhang: u32,

    /// Annotated (+ optional 2-pass novel) splice junctions.
    pub sjs: Vec<AnnotatedSj>,
    /// Fast exact lookup: (chr_idx, intron_start0, intron_end0) -> (strand, is_annotated).
    pub sj_map: HashMap<(u32, u32, u32), (u8, bool)>,
    /// Per-chromosome junctions sorted by `start` (donor) for 3' short-overhang rescue.
    pub sj_by_donor: Vec<Vec<SjEntry>>,
    /// Per-chromosome junctions sorted by `end` (acceptor) for 5' short-overhang rescue.
    pub sj_by_acceptor: Vec<Vec<SjEntry>>,

    /// Gene models in GTF appearance order for `--quantMode GeneCounts`.
    pub genes: Vec<GeneModel>,
    /// Per-chromosome sorted exon-interval index: `(start0, end0, gene_idx)` for fast overlap queries.
    pub chr_gene_exons: Vec<Vec<(u32, u32, u32)>>,
    /// Prefix maximum of exon `end0` for O(log N + k) early termination in `record_gene_count`.
    pub chr_gene_max_end: Vec<Vec<u32>>,
}

impl GenomeIndex {
    /// Locate `(chr_idx, pos_on_chr)` for a global 0-based genome offset.
    #[inline]
    pub fn global_to_chr(&self, gpos: u32) -> Option<(u32, u32)> {
        let idx = self
            .chroms
            .partition_point(|c| c.offset <= gpos)
            .saturating_sub(1);
        let c = self.chroms.get(idx)?;
        if gpos >= c.offset && gpos < c.offset + c.len {
            Some((idx as u32, gpos - c.offset))
        } else {
            None
        }
    }

    /// Build runtime SJ & gene lookup tables from `self.sjs` and `self.genes`.
    pub fn rebuild_aux_tables(&mut self) {
        let n_chr = self.chroms.len();
        self.sj_map.clear();
        self.sj_by_donor = vec![Vec::new(); n_chr];
        self.sj_by_acceptor = vec![Vec::new(); n_chr];

        for sj in &self.sjs {
            let entry = SjEntry {
                start: sj.start,
                end: sj.end,
                strand: sj.strand,
                annotated: true,
            };
            self.sj_map
                .insert((sj.chr_idx, sj.start, sj.end), (sj.strand, true));
            if (sj.chr_idx as usize) < n_chr {
                self.sj_by_donor[sj.chr_idx as usize].push(entry);
                self.sj_by_acceptor[sj.chr_idx as usize].push(entry);
            }
        }
        for v in &mut self.sj_by_donor {
            v.sort_unstable_by_key(|e| (e.start, e.end));
        }
        for v in &mut self.sj_by_acceptor {
            v.sort_unstable_by_key(|e| (e.end, e.start));
        }

        self.chr_gene_exons = vec![Vec::new(); n_chr];
        for (gidx, gm) in self.genes.iter().enumerate() {
            if (gm.chr_idx as usize) < n_chr {
                for &(s, e) in &gm.exons {
                    self.chr_gene_exons[gm.chr_idx as usize].push((s, e, gidx as u32));
                }
            }
        }
        for v in &mut self.chr_gene_exons {
            v.sort_unstable_by_key(|&(s, e, g)| (s, e, g));
        }
        self.chr_gene_max_end = self
            .chr_gene_exons
            .iter()
            .map(|v| {
                let mut m = 0u32;
                let mut pref = Vec::with_capacity(v.len());
                for &(_, e, _) in v {
                    if e > m {
                        m = e;
                    }
                    pref.push(m);
                }
                pref
            })
            .collect();
    }

    /// Insert 2-pass discovered junctions (marked `annotated = false` if not already in SJDB).
    pub fn insert_twopass_junctions(&mut self, novel: &[AnnotatedSj]) {
        let n_chr = self.chroms.len();
        let mut added = false;
        for sj in novel {
            let key = (sj.chr_idx, sj.start, sj.end);
            if self.sj_map.contains_key(&key) {
                continue;
            }
            self.sj_map.insert(key, (sj.strand, false));
            if (sj.chr_idx as usize) < n_chr {
                let entry = SjEntry {
                    start: sj.start,
                    end: sj.end,
                    strand: sj.strand,
                    annotated: false,
                };
                self.sj_by_donor[sj.chr_idx as usize].push(entry);
                self.sj_by_acceptor[sj.chr_idx as usize].push(entry);
                added = true;
            }
        }
        if added {
            for v in &mut self.sj_by_donor {
                v.sort_unstable_by_key(|e| (e.start, e.end));
            }
            for v in &mut self.sj_by_acceptor {
                v.sort_unstable_by_key(|e| (e.end, e.start));
            }
        }
    }

    /// Exact Maximal Mappable Prefix (MMP) lookup on forward genome.
    /// Identical semantics and tie-breaking to GPU `gpu_find_mmp` in `cuda/star_fast_cuda.cu`.
    #[inline]
    pub fn find_mmp(&self, q: &[u8]) -> (usize, u32, u32) {
        let k = self.k_bases as usize;
        if q.len() < k {
            return (0, 0, 0);
        }
        let mut code = 0usize;
        for &b in &q[..k] {
            if b >= 4 {
                return (0, 0, 0);
            }
            code = (code << 2) | (b as usize);
        }
        let lo = self.sa_index[code];
        let hi = self.sa_index[code + 1];
        if lo >= hi {
            return (0, 0, 0);
        }

        let genome = &self.genome;
        let sa = &self.sa;
        let q_rem = q.len();

        // Fast path: unique k-mer bucket (single suffix -> 1 SIMD LCP call, zero binary search!)
        if hi - lo == 1 {
            let suf = sa[lo as usize] as usize;
            let best_len = k + simd::lcp_len(&genome[suf + k..], &q[k..]);
            return (best_len, lo, hi);
        }

        // Lower bound for full query q[k..]
        let mut l = lo;
        let mut r = hi;
        while l < r {
            let mid = l + ((r - l) >> 1);
            let suf = sa[mid as usize] as usize;
            let c = cmp_suffix_at_depth(genome, suf, q, q_rem, k);
            if c < 0 {
                l = mid + 1;
            } else {
                r = mid;
            }
        }

        let lcp_r = if l < hi {
            let suf = sa[l as usize] as usize;
            k + simd::lcp_len(&genome[suf + k..], &q[k..])
        } else {
            0
        };
        let lcp_l = if l > lo {
            let suf = sa[(l - 1) as usize] as usize;
            k + simd::lcp_len(&genome[suf + k..], &q[k..])
        } else {
            0
        };

        let best_len = lcp_r.max(lcp_l).max(k);
        if best_len == k {
            return (k, lo, hi);
        }

        // Fast local scan for small buckets (<= 12) instead of 2 extra binary searches
        if hi - lo <= 12 {
            let anchor_idx = if lcp_r >= lcp_l { l } else { l - 1 };
            let mut best_lo = anchor_idx;
            while best_lo > lo {
                let suf = sa[(best_lo - 1) as usize] as usize;
                let max_d = (best_len - k).min(genome.len().saturating_sub(suf + k));
                if max_d == best_len - k
                    && simd::lcp_len(&genome[suf + k..suf + best_len], &q[k..best_len]) == best_len - k
                {
                    best_lo -= 1;
                } else {
                    break;
                }
            }
            let mut best_hi = anchor_idx + 1;
            while best_hi < hi {
                let suf = sa[best_hi as usize] as usize;
                let max_d = (best_len - k).min(genome.len().saturating_sub(suf + k));
                if max_d == best_len - k
                    && simd::lcp_len(&genome[suf + k..suf + best_len], &q[k..best_len]) == best_len - k
                {
                    best_hi += 1;
                } else {
                    break;
                }
            }
            return (best_len, best_lo, best_hi);
        }

        // Exact lower & upper bounds for q[..best_len]
        let mut a = lo;
        let mut b = hi;
        while a < b {
            let mid = a + ((b - a) >> 1);
            let suf = sa[mid as usize] as usize;
            if cmp_suffix_at_depth(genome, suf, q, best_len, k) < 0 {
                a = mid + 1;
            } else {
                b = mid;
            }
        }
        let best_lo = a;
        b = hi;
        while a < b {
            let mid = a + ((b - a) >> 1);
            let suf = sa[mid as usize] as usize;
            if cmp_suffix_at_depth(genome, suf, q, best_len, k) <= 0 {
                a = mid + 1;
            } else {
                b = mid;
            }
        }
        let best_hi = a;
        (best_len, best_lo, best_hi)
    }

    /// Collect MMP seeds on both forward and RC strands with the exact same stepping
    /// schedule as GPU `kernel_seed_batch` in `cuda/star_fast_cuda.cu`.
    #[allow(clippy::too_many_arguments)]
    pub fn collect_mmp_seeds(
        &self,
        q_fwd: &[u8],
        q_rc: &[u8],
        seed_split_min: u32,
        seed_multimap_nmax: u32,
        seed_search_start_lmax: u32,
        max_seeds: usize,
        out: &mut Vec<CudaSeed>,
    ) {
        out.clear();
        let rlen = q_fwd.len();
        let k = self.k_bases as usize;
        let min_seed = (seed_split_min as usize).max(k);
        let step_max = if seed_search_start_lmax > 0 {
            seed_search_start_lmax as usize
        } else {
            50
        };

        // Fast probe at pos=0 on both strands first: if exact full-read match exists,
        // emit exact match(es) immediately and skip all noisy short-seed slicing!
        let (mlen0, slo0, shi0) = if rlen >= k && q_fwd[0] < 4 {
            self.find_mmp(q_fwd)
        } else {
            (0, 0, 0)
        };
        let (mlen1, slo1, shi1) = if rlen >= k && q_rc[0] < 4 {
            self.find_mmp(q_rc)
        } else {
            (0, 0, 0)
        };
        let cnt0 = shi0.saturating_sub(slo0);
        let cnt1 = shi1.saturating_sub(slo1);
        let exact0 = mlen0 == rlen && cnt0 > 0 && cnt0 <= seed_multimap_nmax;
        let exact1 = mlen1 == rlen && cnt1 > 0 && cnt1 <= seed_multimap_nmax;
        if exact0 || exact1 {
            if exact0 && out.len() < max_seeds {
                out.push(CudaSeed {
                    sa_lo: slo0,
                    sa_hi: shi0,
                    q_pos: 0,
                    mmp_len: mlen0 as u16,
                    strand: 0,
                    _pad0: 0,
                    _pad1: 0,
                });
            }
            if exact1 && out.len() < max_seeds {
                out.push(CudaSeed {
                    sa_lo: slo1,
                    sa_hi: shi1,
                    q_pos: 0,
                    mmp_len: mlen1 as u16,
                    strand: 1,
                    _pad0: 0,
                    _pad1: 0,
                });
            }
            return;
        }

        for strand in 0u8..2u8 {
            let q = if strand == 0 { q_fwd } else { q_rc };
            let mut pos = 0usize;
            while pos + k <= rlen && out.len() < max_seeds {
                if q[pos] >= 4 {
                    pos += 1;
                    continue;
                }
                let (mlen, slo, shi) = if pos == 0 {
                    if strand == 0 {
                        (mlen0, slo0, shi0)
                    } else {
                        (mlen1, slo1, shi1)
                    }
                } else {
                    self.find_mmp(&q[pos..])
                };
                let cnt = shi.saturating_sub(slo);
                if mlen >= min_seed && cnt > 0 && cnt <= seed_multimap_nmax {
                    out.push(CudaSeed {
                        sa_lo: slo,
                        sa_hi: shi,
                        q_pos: pos as u16,
                        mmp_len: mlen as u16,
                        strand,
                        _pad0: 0,
                        _pad1: 0,
                    });
                }
                let mut adv = mlen;
                if adv == 0 {
                    adv = 1;
                } else if adv > step_max {
                    adv = step_max;
                }
                if pos + mlen == rlen && pos > 0 {
                    break;
                }
                pos += adv;
            }
        }
    }
}

#[inline]
fn cmp_suffix_at_depth(genome: &[u8], suf: usize, q: &[u8], q_rem: usize, start_d: usize) -> i32 {
    let rem_g = genome.len().saturating_sub(suf);
    let max_d = q_rem.min(rem_g);
    if start_d >= max_d {
        return if max_d == q_rem { 0 } else { -1 };
    }
    // Fast inline compare for first bytes before invoking SIMD LCP FFI.
    let g_slice = &genome[suf + start_d..suf + max_d];
    let q_slice = &q[start_d..max_d];
    let fast_lim = g_slice.len().min(16);
    for i in 0..fast_lim {
        let gb = g_slice[i];
        let qb = q_slice[i];
        if gb != qb || gb >= 4 {
            return if gb < qb { -1 } else { 1 };
        }
    }
    if fast_lim == max_d - start_d {
        return if max_d == q_rem { 0 } else { -1 };
    }
    let lcp = simd::lcp_len(&g_slice[fast_lim..], &q_slice[fast_lim..]);
    let d = start_d + fast_lim + lcp;
    if d < max_d {
        let gb = genome[suf + d];
        let qb = q[d];
        if gb < qb {
            -1
        } else {
            // gb > qb, or both >= 4 (N or sentinel): matches GPU `gb != qb || gb >= 4` -> returns 1
            1
        }
    } else if d == q_rem {
        0
    } else {
        -1
    }
}

#[inline]
fn cmp_suffixes(genome: &[u8], a: u32, b: u32, start_d: usize) -> std::cmp::Ordering {
    if a == b {
        return std::cmp::Ordering::Equal;
    }
    let sa = a as usize + start_d;
    let sb = b as usize + start_d;
    let rem_a = genome.len().saturating_sub(sa);
    let rem_b = genome.len().saturating_sub(sb);
    let max_d = rem_a.min(rem_b).min(MAX_CMP_DEPTH.saturating_sub(start_d));
    if max_d > 0 {
        let lcp = simd::lcp_len(&genome[sa..sa + max_d], &genome[sb..sb + max_d]);
        if lcp < max_d {
            let ca = genome[sa + lcp];
            let cb = genome[sb + lcp];
            if ca != cb {
                return ca.cmp(&cb);
            }
        }
    }
    a.cmp(&b)
}

/// Fast 3-way radix quicksort on suffixes sharing a prefix of length `depth`.
fn sort_bucket(genome: &[u8], slice: &mut [u32], depth: usize) {
    let n = slice.len();
    if n <= 1 {
        return;
    }
    if n <= 24 || depth >= MAX_CMP_DEPTH {
        slice.sort_unstable_by(|&a, &b| cmp_suffixes(genome, a, b, depth));
        return;
    }

    // Pack up to 8 bytes (u64) at `depth` for 1-instruction pivot partitioning!
    #[inline]
    fn key_u64(genome: &[u8], pos: u32, depth: usize) -> u64 {
        let idx = pos as usize + depth;
        let rem = genome.len().saturating_sub(idx);
        if rem >= 8 {
            u64::from_be_bytes([
                genome[idx],
                genome[idx + 1],
                genome[idx + 2],
                genome[idx + 3],
                genome[idx + 4],
                genome[idx + 5],
                genome[idx + 6],
                genome[idx + 7],
            ])
        } else {
            let mut arr = [SENTINEL; 8];
            arr[..rem].copy_from_slice(&genome[idx..idx + rem]);
            u64::from_be_bytes(arr)
        }
    }

    let mid = n / 2;
    let k0 = key_u64(genome, slice[0], depth);
    let km = key_u64(genome, slice[mid], depth);
    let kn = key_u64(genome, slice[n - 1], depth);
    // Median-of-three pivot
    let pivot = if (k0 <= km && km <= kn) || (kn <= km && km <= k0) {
        km
    } else if (km <= k0 && k0 <= kn) || (kn <= k0 && k0 <= km) {
        k0
    } else {
        kn
    };

    let mut lt = 0usize;
    let mut i = 0usize;
    let mut gt = n;
    while i < gt {
        let kv = key_u64(genome, slice[i], depth);
        if kv < pivot {
            slice.swap(lt, i);
            lt += 1;
            i += 1;
        } else if kv > pivot {
            gt -= 1;
            slice.swap(i, gt);
        } else {
            i += 1;
        }
    }

    if lt > 1 {
        sort_bucket(genome, &mut slice[..lt], depth);
    }
    if gt - lt > 1 {
        sort_bucket(genome, &mut slice[lt..gt], depth + 8);
    }
    if n - gt > 1 {
        sort_bucket(genome, &mut slice[gt..], depth);
    }
}

/// Build genome index (`--runMode genomeGenerate`) and save to `cfg.genome_dir`.
pub fn build_and_save_index(cfg: &Config) -> Result<GenomeIndex, String> {
    let mut chroms = Vec::new();
    let mut chr_to_idx = HashMap::new();
    let mut genome: Vec<u8> = Vec::new();

    for path_str in &cfg.genome_fasta_files {
        let parsed = seq::read_fasta_chroms(Path::new(path_str))?;
        for (name, seq_enc) in parsed {
            let offset = genome.len();
            if offset + seq_enc.len() + 2 > u32::MAX as usize {
                return Err("genome length exceeds 4 Gbp u32 limit".into());
            }
            let cidx = chroms.len() as u32;
            chr_to_idx.insert(name.clone(), cidx);
            let len = seq_enc.len() as u32;
            chroms.push(ChromInfo {
                name,
                len,
                offset: offset as u32,
            });
            genome.extend_from_slice(&seq_enc);
            genome.push(SENTINEL);
        }
    }
    if genome.is_empty() {
        return Err("empty genome FASTA input".into());
    }

    let total_bases: usize = chroms.iter().map(|c| c.len as usize).sum();
    let auto_k = ((total_bases.max(16) as f64).log2() / 2.0 - 1.0).floor() as i32;
    let k_bases = (cfg.genome_sa_index_nbases as i32)
        .min(auto_k.max(4))
        .clamp(4, 12) as u32;
    let k = k_bases as usize;
    let n_buckets = 1usize << (2 * k);
    let mask = n_buckets - 1;
    let sparse_d = cfg.genome_sa_sparse_d as usize;

    // 2-level parallel radix SA construction:
    // Level 1: 256 coarse buckets (first 4 bases of k-mer).
    let coarse_shift = 2 * (k - 4);
    let fine_per_coarse = 1usize << coarse_shift;
    let n_threads = cfg.run_thread_n.max(1);

    // Parallel count of coarse buckets over genome chunks
    let g_len = genome.len();
    let chunk_size = g_len.div_ceil(n_threads);
    let mut thread_coarse_counts: Vec<[u32; 256]> = vec![[0u32; 256]; n_threads];

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let start = tid * chunk_size;
            let end = (start + chunk_size).min(g_len);
            let g_ref = &genome;
            handles.push(s.spawn(move || {
                let mut counts = [0u32; 256];
                if start >= end || end < k {
                    return counts;
                }
                let scan_end = end.min(g_len.saturating_sub(k - 1));
                let mut valid_run = 0usize;
                let mut code = 0usize;
                // Warm up k-1 bases before `start`? Better: scan from `start` through `scan_end + k - 1`
                let limit = (scan_end + k - 1).min(g_len);
                for (pos, &b) in g_ref.iter().enumerate().take(limit).skip(start) {
                    if b < 4 {
                        code = ((code << 2) | (b as usize)) & mask;
                        valid_run += 1;
                        if valid_run >= k {
                            let suf = pos + 1 - k;
                            if suf >= start && suf < scan_end && (sparse_d == 1 || suf.is_multiple_of(sparse_d)) {
                                counts[code >> coarse_shift] += 1;
                            }
                        }
                    } else {
                        valid_run = 0;
                        code = 0;
                    }
                }
                counts
            }));
        }
        for (tid, h) in handles.into_iter().enumerate() {
            thread_coarse_counts[tid] = h.join().unwrap();
        }
    });

    // Prefix sums for 256 coarse buckets
    let mut coarse_total = [0u32; 256];
    let mut coarse_offsets = [0u32; 257];
    let mut total_sa = 0u32;
    for c in 0..256 {
        let mut sum = 0u32;
        for tc in thread_coarse_counts.iter().take(n_threads) {
            sum += tc[c];
        }
        coarse_total[c] = sum;
        coarse_offsets[c] = total_sa;
        total_sa += sum;
    }
    coarse_offsets[256] = total_sa;

    // Scatter (pos, fine_code) into per-coarse vectors (each thread writes disjoint slices!)
    let mut coarse_pos: Vec<Vec<u32>> = (0..256)
        .map(|c| vec![0u32; coarse_total[c] as usize])
        .collect();
    let mut coarse_fine: Vec<Vec<u16>> = (0..256)
        .map(|c| vec![0u16; coarse_total[c] as usize])
        .collect();

    // Compute per-thread write offsets into each coarse bucket
    let mut thread_write_off = vec![[0usize; 256]; n_threads];
    for c in 0..256 {
        let mut off = 0usize;
        for (tid, two) in thread_write_off.iter_mut().enumerate().take(n_threads) {
            two[c] = off;
            off += thread_coarse_counts[tid][c] as usize;
        }
    }

    // Parallel scatter into coarse buckets via raw slice pointers (disjoint ranges per thread!)
    let pos_ptrs: Vec<usize> = coarse_pos.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let fine_ptrs: Vec<usize> = coarse_fine.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let fine_mask = fine_per_coarse - 1;

    std::thread::scope(|s| {
        for (tid, two) in thread_write_off.iter().enumerate().take(n_threads) {
            let start = tid * chunk_size;
            let end = (start + chunk_size).min(g_len);
            let mut w_off = *two;
            let g_ref = &genome;
            let p_ptrs = &pos_ptrs;
            let f_ptrs = &fine_ptrs;
            s.spawn(move || {
                if start >= end || end < k {
                    return;
                }
                let scan_end = end.min(g_len.saturating_sub(k - 1));
                let limit = (scan_end + k - 1).min(g_len);
                let mut valid_run = 0usize;
                let mut code = 0usize;
                for (pos, &b) in g_ref.iter().enumerate().take(limit).skip(start) {
                    if b < 4 {
                        code = ((code << 2) | (b as usize)) & mask;
                        valid_run += 1;
                        if valid_run >= k {
                            let suf = pos + 1 - k;
                            if suf >= start && suf < scan_end && (sparse_d == 1 || suf.is_multiple_of(sparse_d)) {
                                let c = code >> coarse_shift;
                                let idx = w_off[c];
                                w_off[c] = idx + 1;
                                unsafe {
                                    *(p_ptrs[c] as *mut u32).add(idx) = suf as u32;
                                    *(f_ptrs[c] as *mut u16).add(idx) = (code & fine_mask) as u16;
                                }
                            }
                        }
                    } else {
                        valid_run = 0;
                        code = 0;
                    }
                }
            });
        }
    });

    // Level 2: Process all 256 coarse buckets in parallel (fine count + scatter + suffix sort)!
    let mut sa = vec![0u32; total_sa as usize];
    let mut sa_index = vec![0u32; n_buckets + 1];
    sa_index[n_buckets] = total_sa;

    let sa_ptr = sa.as_mut_ptr() as usize;
    let sai_ptr = sa_index.as_mut_ptr() as usize;
    let next_coarse = AtomicUsize::new(0);

    std::thread::scope(|s| {
        for _ in 0..n_threads.min(256) {
            let g_ref = &genome;
            let cp_ref = &coarse_pos;
            let cf_ref = &coarse_fine;
            let nc_ref = &next_coarse;
            s.spawn(move || {
                let mut fine_counts = vec![0u32; fine_per_coarse];
                let mut fine_write = vec![0u32; fine_per_coarse];
                loop {
                    let c = nc_ref.fetch_add(1, Ordering::Relaxed);
                    if c >= 256 {
                        break;
                    }
                    let base_sa = coarse_offsets[c];
                    let base_bucket = c * fine_per_coarse;
                    let c_pos = &cp_ref[c];
                    let c_fine = &cf_ref[c];

                    fine_counts.fill(0);
                    for &fc in c_fine {
                        fine_counts[fc as usize] += 1;
                    }

                    let mut acc = base_sa;
                    for f in 0..fine_per_coarse {
                        fine_write[f] = acc;
                        unsafe {
                            *(sai_ptr as *mut u32).add(base_bucket + f) = acc;
                        }
                        acc += fine_counts[f];
                    }

                    for idx in 0..c_pos.len() {
                        let fc = c_fine[idx] as usize;
                        let dst = fine_write[fc] as usize;
                        fine_write[fc] += 1;
                        unsafe {
                            *(sa_ptr as *mut u32).add(dst) = c_pos[idx];
                        }
                    }

                    // Sort each fine bucket deterministically
                    let mut cur = base_sa as usize;
                    for &cnt_u32 in fine_counts.iter().take(fine_per_coarse) {
                        let cnt = cnt_u32 as usize;
                        if cnt > 1 {
                            let sl = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (sa_ptr as *mut u32).add(cur),
                                    cnt,
                                )
                            };
                            sort_bucket(g_ref, sl, k);
                        }
                        cur += cnt;
                    }
                }
            });
        }
    });
    drop(coarse_pos);
    drop(coarse_fine);

    // Parse GTF and/or sjdbFileChrStartEnd annotations
    let mut sjs: Vec<AnnotatedSj> = Vec::new();
    let mut genes: Vec<GeneModel> = Vec::new();
    if let Some(gtf_path) = &cfg.sjdb_gtf_file {
        let (gtf_sjs, gtf_genes) = gtf::parse_gtf_annotations(
            Path::new(gtf_path),
            &chr_to_idx,
            &cfg.sjdb_gtf_feature_exon,
            &cfg.sjdb_gtf_tag_tx,
            &cfg.sjdb_gtf_tag_gene,
        )?;
        sjs.extend(gtf_sjs);
        genes = gtf_genes;
    }
    if !cfg.sjdb_file_chr_start_end.is_empty() {
        let tab_sjs = gtf::parse_sjdb_tab_files(&cfg.sjdb_file_chr_start_end, &chr_to_idx)?;
        sjs.extend(tab_sjs);
    }
    sjs.sort_unstable();
    sjs.dedup_by(|a, b| a.chr_idx == b.chr_idx && a.start == b.start && a.end == b.end);

    let mut idx = GenomeIndex {
        chroms,
        chr_to_idx,
        genome,
        sa,
        sa_index,
        k_bases,
        sjdb_overhang: cfg.sjdb_overhang,
        sjs,
        sj_map: HashMap::new(),
        sj_by_donor: Vec::new(),
        sj_by_acceptor: Vec::new(),
        genes,
        chr_gene_exons: Vec::new(),
        chr_gene_max_end: Vec::new(),
    };
    idx.rebuild_aux_tables();

    save_index(&idx, Path::new(&cfg.genome_dir))?;
    Ok(idx)
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_str<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    write_u32(w, s.len() as u32)?;
    w.write_all(s.as_bytes())
}

fn save_index(idx: &GenomeIndex, dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create --genomeDir '{}': {e}", dir.display()))?;

    // Write compact binary index `star_fast.idx`
    let idx_path = dir.join("star_fast.idx");
    let f = File::create(&idx_path)
        .map_err(|e| format!("failed to create '{}': {e}", idx_path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);

    let res: std::io::Result<()> = (|| {
        w.write_all(IDX_MAGIC)?;
        write_u32(&mut w, 1)?; // format version
        write_u32(&mut w, idx.k_bases)?;
        write_u32(&mut w, idx.sjdb_overhang)?;
        write_u32(&mut w, idx.chroms.len() as u32)?;
        for c in &idx.chroms {
            write_str(&mut w, &c.name)?;
            write_u32(&mut w, c.len)?;
            write_u32(&mut w, c.offset)?;
        }
        write_u64(&mut w, idx.genome.len() as u64)?;
        w.write_all(&idx.genome)?;

        write_u64(&mut w, idx.sa.len() as u64)?;
        let sa_bytes = unsafe {
            std::slice::from_raw_parts(idx.sa.as_ptr() as *const u8, idx.sa.len() * 4)
        };
        w.write_all(sa_bytes)?;

        write_u64(&mut w, idx.sa_index.len() as u64)?;
        let sai_bytes = unsafe {
            std::slice::from_raw_parts(idx.sa_index.as_ptr() as *const u8, idx.sa_index.len() * 4)
        };
        w.write_all(sai_bytes)?;

        write_u32(&mut w, idx.sjs.len() as u32)?;
        for sj in &idx.sjs {
            write_u32(&mut w, sj.chr_idx)?;
            write_u32(&mut w, sj.start)?;
            write_u32(&mut w, sj.end)?;
            w.write_all(&[sj.strand])?;
        }

        write_u32(&mut w, idx.genes.len() as u32)?;
        for g in &idx.genes {
            write_str(&mut w, &g.gene_id)?;
            write_u32(&mut w, g.chr_idx)?;
            w.write_all(&[g.strand])?;
            write_u32(&mut w, g.exons.len() as u32)?;
            for &(s, e) in &g.exons {
                write_u32(&mut w, s)?;
                write_u32(&mut w, e)?;
            }
        }
        w.flush()
    })();
    res.map_err(|e| format!("failed to write '{}': {e}", idx_path.display()))?;

    // Write lightweight STAR-compatible metadata files
    let mut cn = String::new();
    let mut cl = String::new();
    let mut cnl = String::new();
    for c in &idx.chroms {
        cn.push_str(&c.name);
        cn.push('\n');
        cl.push_str(&format!("{}\n", c.len));
        cnl.push_str(&format!("{}\t{}\n", c.name, c.len));
    }
    let _ = fs::write(dir.join("chrName.txt"), cn);
    let _ = fs::write(dir.join("chrLength.txt"), cl);
    let _ = fs::write(dir.join("chrNameLength.txt"), cnl);
    let gp = format!(
        "versionGenome\t2.7.1a\ngenomeSAindexNbases\t{}\nsjdbOverhang\t{}\n",
        idx.k_bases, idx.sjdb_overhang
    );
    let _ = fs::write(dir.join("genomeParameters.txt"), gp);
    Ok(())
}

struct BinReader<R: Read> {
    r: R,
}

impl<R: Read> BinReader<R> {
    fn read_exact_buf(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.r
            .read_exact(buf)
            .map_err(|e| format!("corrupt or truncated star_fast.idx file: {e}"))
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let mut b = [0u8; 1];
        self.read_exact_buf(&mut b)?;
        Ok(b[0])
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact_buf(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact_buf(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_u32()? as usize;
        let mut b = vec![0u8; len];
        self.read_exact_buf(&mut b)?;
        String::from_utf8(b).map_err(|_| "corrupt UTF-8 string in star_fast.idx".into())
    }
}

pub fn load_index(dir: &Path) -> Result<GenomeIndex, String> {
    let idx_path = dir.join("star_fast.idx");
    if !idx_path.exists() {
        return Err(format!(
            "genome index not found at '{}' (run --runMode genomeGenerate first)",
            idx_path.display()
        ));
    }
    let f = File::open(&idx_path)
        .map_err(|e| format!("failed to open '{}': {e}", idx_path.display()))?;
    let mut r = BinReader {
        r: BufReader::with_capacity(1 << 20, f),
    };
    let mut magic = [0u8; 8];
    r.read_exact_buf(&mut magic)?;
    if &magic != IDX_MAGIC {
        return Err(format!("invalid index magic in '{}'", idx_path.display()));
    }
    let version = r.read_u32()?;
    if version != 1 {
        return Err(format!("unsupported index format version {version}"));
    }
    let k_bases = r.read_u32()?;
    let sjdb_overhang = r.read_u32()?;
    let n_chroms = r.read_u32()? as usize;
    let mut chroms = Vec::with_capacity(n_chroms);
    let mut chr_to_idx = HashMap::with_capacity(n_chroms);
    for i in 0..n_chroms {
        let name = r.read_str()?;
        let len = r.read_u32()?;
        let offset = r.read_u32()?;
        chr_to_idx.insert(name.clone(), i as u32);
        chroms.push(ChromInfo { name, len, offset });
    }

    let g_len = r.read_u64()? as usize;
    let mut genome = vec![0u8; g_len];
    r.read_exact_buf(&mut genome)?;

    let sa_len = r.read_u64()? as usize;
    let mut sa = vec![0u32; sa_len];
    unsafe {
        let dst = std::slice::from_raw_parts_mut(sa.as_mut_ptr() as *mut u8, sa_len * 4);
        r.read_exact_buf(dst)?;
    }

    let sai_len = r.read_u64()? as usize;
    let mut sa_index = vec![0u32; sai_len];
    unsafe {
        let dst = std::slice::from_raw_parts_mut(sa_index.as_mut_ptr() as *mut u8, sai_len * 4);
        r.read_exact_buf(dst)?;
    }

    let n_sjs = r.read_u32()? as usize;
    let mut sjs = Vec::with_capacity(n_sjs);
    for _ in 0..n_sjs {
        let chr_idx = r.read_u32()?;
        let start = r.read_u32()?;
        let end = r.read_u32()?;
        let strand = r.read_u8()?;
        sjs.push(AnnotatedSj {
            chr_idx,
            start,
            end,
            strand,
        });
    }

    let n_genes = r.read_u32()? as usize;
    let mut genes = Vec::with_capacity(n_genes);
    for _ in 0..n_genes {
        let gene_id = r.read_str()?;
        let chr_idx = r.read_u32()?;
        let strand = r.read_u8()?;
        let n_ex = r.read_u32()? as usize;
        let mut exons = Vec::with_capacity(n_ex);
        for _ in 0..n_ex {
            let s = r.read_u32()?;
            let e = r.read_u32()?;
            exons.push((s, e));
        }
        genes.push(GeneModel {
            gene_id,
            chr_idx,
            strand,
            exons,
        });
    }

    let mut idx = GenomeIndex {
        chroms,
        chr_to_idx,
        genome,
        sa,
        sa_index,
        k_bases,
        sjdb_overhang,
        sjs,
        sj_map: HashMap::new(),
        sj_by_donor: Vec::new(),
        sj_by_acceptor: Vec::new(),
        genes,
        chr_gene_exons: Vec::new(),
        chr_gene_max_end: Vec::new(),
    };
    idx.rebuild_aux_tables();
    Ok(idx)
}
