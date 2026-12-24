use std::collections::HashMap;
use std::sync::Arc;
use std::thread;

use crate::cli::{DeviceMode, SimdMode};
use crate::cuda::CudaBackend;
use crate::seq::{extract_minhash_sketch, extract_minimizers, Minimizer, Read};
use crate::simd;

#[derive(Clone, Copy, Debug)]
pub struct Overlap {
    pub a: u32,
    pub b: u32,
    pub a_len: u32,
    pub b_len: u32,
    pub a_bgn: u32,
    pub a_end: u32,
    pub b_bgn: u32, // in forward coords of read b
    pub b_end: u32, // in forward coords of read b
    pub same_strand: bool,
    pub num_anchors: u32,
    pub approx_erate: f32,
}

impl Overlap {
    pub fn overlap_len(&self) -> u32 {
        let la = self.a_end.saturating_sub(self.a_bgn);
        let lb = self.b_end.saturating_sub(self.b_bgn);
        la.min(lb)
    }

    pub fn flipped(&self) -> Self {
        Self {
            a: self.b,
            b: self.a,
            a_len: self.b_len,
            b_len: self.a_len,
            a_bgn: self.b_bgn,
            a_end: self.b_end,
            b_bgn: self.a_bgn,
            b_end: self.a_end,
            same_strand: self.same_strand,
            num_anchors: self.num_anchors,
            approx_erate: self.approx_erate,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OverlapParams {
    pub k: usize,
    pub w: usize,
    pub min_anchors: u32,
    pub min_ovl_len: u32,
    pub max_occ: usize,
    pub diag_bin_shift: i32,
    pub max_overhang: u32,
    pub max_hits_per_read: usize,
    pub minhash_sketch_len: usize,
    pub minhash_min_shared: u32,
}

impl OverlapParams {
    pub fn for_correction(is_nanopore: bool, min_ovl_len: usize) -> Self {
        Self {
            k: if is_nanopore { 12 } else { 13 },
            w: 4,
            min_anchors: 5,
            min_ovl_len: min_ovl_len.min(500) as u32,
            max_occ: 250,
            diag_bin_shift: 7, // 128 bp bins to absorb raw indel drift
            max_overhang: 800,
            max_hits_per_read: 40,
            minhash_sketch_len: 256,
            minhash_min_shared: 3,
        }
    }

    pub fn for_trimming(min_ovl_len: usize) -> Self {
        Self {
            k: 15,
            w: 5,
            min_anchors: 8,
            min_ovl_len: min_ovl_len.min(500) as u32,
            max_occ: 200,
            diag_bin_shift: 6, // 64 bp bins
            max_overhang: 400,
            max_hits_per_read: 50,
            minhash_sketch_len: 256,
            minhash_min_shared: 5,
        }
    }

    pub fn for_assembly(min_ovl_len: usize) -> Self {
        Self {
            k: 15,
            w: 5,
            min_anchors: 10,
            min_ovl_len: min_ovl_len.max(400) as u32,
            max_occ: 200,
            diag_bin_shift: 6,
            max_overhang: 250,
            max_hits_per_read: 80,
            minhash_sketch_len: 256,
            minhash_min_shared: 6,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct IndexEntry {
    read_id: u32,
    pos: u32,
    strand: u8,
}

#[derive(Clone, Debug)]
pub struct OverlapStats {
    pub num_reads: usize,
    pub num_overlaps: usize,
    pub cuda_used: bool,
    pub cuda_device: Option<String>,
    pub cuda_candidates: usize,
    pub cuda_vram_used_mib: Option<usize>,
    pub cuda_vram_total_mib: Option<usize>,
}

pub fn find_overlaps(
    reads: &[Read],
    params: OverlapParams,
    threads: usize,
    simd_mode: SimdMode,
    device: DeviceMode,
) -> (Vec<Overlap>, OverlapStats) {
    let n = reads.len();
    let threads = threads.max(1).min(64);
    let mut stats = OverlapStats {
        num_reads: n,
        num_overlaps: 0,
        cuda_used: false,
        cuda_device: None,
        cuda_candidates: 0,
        cuda_vram_used_mib: None,
        cuda_vram_total_mib: None,
    };

    if n < 2 {
        return (Vec::new(), stats);
    }

    // Extract minimizers in parallel.
    let minimizers: Vec<Vec<Minimizer>> = parallel_map(n, threads, |i| {
        extract_minimizers(&reads[i].seq, params.k, params.w)
    });

    if device == DeviceMode::Cuda {
        match find_overlaps_cuda(reads, &minimizers, params, threads, simd_mode) {
            Ok((ovls, mut st)) => {
                st.num_overlaps = ovls.len();
                return (ovls, st);
            }
            Err(e) => {
                eprintln!("[canu-fast] CUDA unavailable ({e}), falling back to CPU");
            }
        }
    }

    let ovls = find_overlaps_cpu(reads, &minimizers, params, threads);
    stats.num_overlaps = ovls.len();
    (ovls, stats)
}

fn find_overlaps_cpu(
    reads: &[Read],
    minimizers: &[Vec<Minimizer>],
    params: OverlapParams,
    threads: usize,
) -> Vec<Overlap> {
    let n = reads.len();
    let mut index: HashMap<u64, Vec<IndexEntry>> = HashMap::with_capacity(n * 32);
    for (rid, mins) in minimizers.iter().enumerate() {
        for m in mins {
            index.entry(m.hash).or_default().push(IndexEntry {
                read_id: rid as u32,
                pos: m.pos,
                strand: m.strand,
            });
        }
    }
    // Remove overly repetitive minimizers to prevent quadratic blowup.
    index.retain(|_, v| v.len() >= 2 && v.len() <= params.max_occ);

    let index_arc = Arc::new(index);
    let mins_arc = Arc::new(minimizers);

    let per_read: Vec<Vec<Overlap>> = parallel_map(n, threads, |a| {
        let a_len = reads[a].len() as u32;
        let a_mins = &mins_arc[a];
        let mut hits: Vec<(u32, bool, u32, u32)> = Vec::new(); // (b, same_strand, a_pos, b_pos_oriented)
        for m in a_mins {
            if let Some(entries) = index_arc.get(&m.hash) {
                for e in entries {
                    if e.read_id <= a as u32 {
                        continue;
                    }
                    let same = e.strand == m.strand;
                    let b_len = reads[e.read_id as usize].len() as u32;
                    let b_pos_ori = if same {
                        e.pos
                    } else {
                        b_len.saturating_sub(params.k as u32 + e.pos)
                    };
                    hits.push((e.read_id, same, m.pos, b_pos_ori));
                }
            }
        }
        if hits.is_empty() {
            return Vec::new();
        }
        hits.sort_unstable_by_key(|h| (h.0, !h.1, h.2, h.3));

        let mut out: Vec<Overlap> = Vec::new();
        let mut i = 0;
        while i < hits.len() {
            let b = hits[i].0;
            let same = hits[i].1;
            let start = i;
            while i < hits.len() && hits[i].0 == b && hits[i].1 == same {
                i += 1;
            }
            let slice = &hits[start..i];
            if slice.len() < params.min_anchors as usize {
                continue;
            }
            let b_len = reads[b as usize].len() as u32;
            if let Some(ovl) = chain_hits(a as u32, b, a_len, b_len, same, slice, params) {
                out.push(ovl);
            }
        }
        // Keep top hits per query read for bounded memory & speed.
        if out.len() > params.max_hits_per_read {
            out.sort_unstable_by(|x, y| {
                y.num_anchors
                    .cmp(&x.num_anchors)
                    .then_with(|| y.overlap_len().cmp(&x.overlap_len()))
            });
            out.truncate(params.max_hits_per_read);
        }
        out
    });

    let mut all = Vec::new();
    for v in per_read {
        all.extend(v);
    }
    // Deduplicate (a, b) keeping strongest overlap across strands.
    all.sort_unstable_by(|x, y| {
        (x.a, x.b)
            .cmp(&(y.a, y.b))
            .then_with(|| y.num_anchors.cmp(&x.num_anchors))
            .then_with(|| y.overlap_len().cmp(&x.overlap_len()))
            .then_with(|| x.same_strand.cmp(&y.same_strand))
    });
    all.dedup_by(|x, y| x.a == y.a && x.b == y.b);
    all
}

/// Find overlaps from `queries` (b) onto `targets` (a) for read-to-contig polishing.
pub fn find_cross_overlaps(
    targets: &[Read],
    queries: &[Read],
    params: OverlapParams,
    threads: usize,
) -> Vec<Overlap> {
    let nt = targets.len();
    let nq = queries.len();
    if nt == 0 || nq == 0 {
        return Vec::new();
    }
    let t_mins: Vec<Vec<Minimizer>> = parallel_map(nt, threads, |i| {
        extract_minimizers(&targets[i].seq, params.k, params.w)
    });
    let q_mins: Vec<Vec<Minimizer>> = parallel_map(nq, threads, |i| {
        extract_minimizers(&queries[i].seq, params.k, params.w)
    });

    let mut index: HashMap<u64, Vec<IndexEntry>> = HashMap::with_capacity(nt * 64);
    for (tid, mins) in t_mins.iter().enumerate() {
        for m in mins {
            index.entry(m.hash).or_default().push(IndexEntry {
                read_id: tid as u32,
                pos: m.pos,
                strand: m.strand,
            });
        }
    }
    index.retain(|_, v| !v.is_empty() && v.len() <= params.max_occ);

    let index_arc = Arc::new(index);
    let q_arc = Arc::new(q_mins);

    let per_q: Vec<Vec<Overlap>> = parallel_map(nq, threads, |q| {
        let q_len = queries[q].len() as u32;
        let qm = &q_arc[q];
        let mut hits: Vec<(u32, bool, u32, u32)> = Vec::new(); // (target, same, target_pos, q_pos_ori)
        for m in qm {
            if let Some(entries) = index_arc.get(&m.hash) {
                for e in entries {
                    let same = e.strand == m.strand;
                    let q_pos_ori = if same {
                        m.pos
                    } else {
                        q_len.saturating_sub(params.k as u32 + m.pos)
                    };
                    hits.push((e.read_id, same, e.pos, q_pos_ori));
                }
            }
        }
        if hits.is_empty() {
            return Vec::new();
        }
        hits.sort_unstable_by_key(|h| (h.0, !h.1, h.2, h.3));

        let mut out: Vec<Overlap> = Vec::new();
        let mut i = 0;
        while i < hits.len() {
            let t = hits[i].0;
            let same = hits[i].1;
            let start = i;
            while i < hits.len() && hits[i].0 == t && hits[i].1 == same {
                i += 1;
            }
            let slice = &hits[start..i];
            if slice.len() < params.min_anchors as usize {
                continue;
            }
            let t_len = targets[t as usize].len() as u32;
            if let Some(ovl) = chain_hits(t, q as u32, t_len, q_len, same, slice, params) {
                out.push(ovl);
            }
        }
        out.sort_unstable_by(|x, y| {
            y.num_anchors
                .cmp(&x.num_anchors)
                .then_with(|| y.overlap_len().cmp(&x.overlap_len()))
                .then_with(|| x.a.cmp(&y.a))
        });
        out.truncate(2);
        out
    });

    let mut all = Vec::new();
    for v in per_q {
        all.extend(v);
    }
    all.sort_unstable_by(|x, y| {
        (x.a, x.b)
            .cmp(&(y.a, y.b))
            .then_with(|| y.num_anchors.cmp(&x.num_anchors))
            .then_with(|| y.overlap_len().cmp(&x.overlap_len()))
            .then_with(|| x.same_strand.cmp(&y.same_strand))
    });
    all.dedup_by(|x, y| x.a == y.a && x.b == y.b);
    all
}

fn find_overlaps_cuda(
    reads: &[Read],
    minimizers: &[Vec<Minimizer>],
    params: OverlapParams,
    threads: usize,
    simd_mode: SimdMode,
) -> Result<(Vec<Overlap>, OverlapStats), String> {
    let cuda = CudaBackend::try_load()?;
    let n = reads.len();
    let s_len = params.minhash_sketch_len;

    // Build flat bottom-S sorted MinHash sketches for GPU all-vs-all discovery.
    let sketches_per_read: Vec<Vec<u64>> = parallel_map(n, threads, |i| {
        extract_minhash_sketch(&reads[i].seq, params.k, s_len)
    });

    let mut flat = vec![u64::MAX; n * s_len];
    let mut lens = vec![0u32; n];
    for (i, sk) in sketches_per_read.iter().enumerate() {
        let len = sk.len().min(s_len);
        lens[i] = len as u32;
        flat[i * s_len..i * s_len + len].copy_from_slice(&sk[..len]);
    }

    let max_pairs = ((n * 120).max(50_000)).min(4_000_000) as u32;
    let (cand_pairs, _ovf) = cuda.minhash_all_pairs(
        &flat,
        &lens,
        n as u32,
        s_len as u32,
        params.minhash_min_shared,
        max_pairs,
    )?;
    let mem = cuda.mem_info_mib();

    // Verify exact minimizer diagonal chains for GPU-discovered candidate pairs.
    let mut min_maps: Vec<Vec<(u64, u32, u8)>> = Vec::with_capacity(n);
    for mins in minimizers {
        let mut v: Vec<(u64, u32, u8)> = mins.iter().map(|m| (m.hash, m.pos, m.strand)).collect();
        v.sort_unstable_by_key(|x| x.0);
        min_maps.push(v);
    }

    // Use SIMD check on a fast verification path to ensure consistent backend usage.
    let _ = simd::backend_name(simd_mode);

    let chunk_size = (cand_pairs.len() / threads.max(1)).max(64);
    let chunks: Vec<&[crate::cuda::CfCandPair]> = cand_pairs.chunks(chunk_size).collect();
    let per_chunk: Vec<Vec<Overlap>> = thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|ch| {
                let mm = &min_maps;
                scope.spawn(move || {
                    let mut out = Vec::new();
                    let mut fwd_hits: Vec<(u32, bool, u32, u32)> = Vec::new();
                    let mut rev_hits: Vec<(u32, bool, u32, u32)> = Vec::new();
                    for p in ch {
                        let a = p.a as usize;
                        let b = p.b as usize;
                        let ma = &mm[a];
                        let mb = &mm[b];
                        let b_len = reads[b].len() as u32;
                        let a_len = reads[a].len() as u32;
                        fwd_hits.clear();
                        rev_hits.clear();
                        let (mut ia, mut ib) = (0usize, 0usize);
                        while ia < ma.len() && ib < mb.len() {
                            let ha = ma[ia].0;
                            let hb = mb[ib].0;
                            if ha == hb {
                                let ha_end = {
                                    let mut k = ia + 1;
                                    while k < ma.len() && ma[k].0 == ha { k += 1; }
                                    k
                                };
                                let hb_end = {
                                    let mut k = ib + 1;
                                    while k < mb.len() && mb[k].0 == hb { k += 1; }
                                    k
                                };
                                if (ha_end - ia) * (hb_end - ib) <= 16 {
                                    for x in &ma[ia..ha_end] {
                                        for y in &mb[ib..hb_end] {
                                            if x.2 == y.2 {
                                                fwd_hits.push((p.b, true, x.1, y.1));
                                            } else {
                                                let bp = b_len.saturating_sub(params.k as u32 + y.1);
                                                rev_hits.push((p.b, false, x.1, bp));
                                            }
                                        }
                                    }
                                }
                                ia = ha_end;
                                ib = hb_end;
                            } else if ha < hb {
                                ia += 1;
                            } else {
                                ib += 1;
                            }
                        }
                        let mut best: Option<Overlap> = None;
                        if fwd_hits.len() >= params.min_anchors as usize {
                            best = chain_hits(p.a, p.b, a_len, b_len, true, &fwd_hits, params);
                        }
                        if rev_hits.len() >= params.min_anchors as usize {
                            if let Some(rv) = chain_hits(p.a, p.b, a_len, b_len, false, &rev_hits, params) {
                                if best.map_or(true, |f| rv.num_anchors > f.num_anchors) {
                                    best = Some(rv);
                                }
                            }
                        }
                        if let Some(ovl) = best {
                            out.push(ovl);
                        }
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut all = Vec::new();
    for v in per_chunk {
        all.extend(v);
    }
    all.sort_unstable_by(|x, y| {
        (x.a, x.b)
            .cmp(&(y.a, y.b))
            .then_with(|| y.num_anchors.cmp(&x.num_anchors))
            .then_with(|| y.overlap_len().cmp(&x.overlap_len()))
    });
    all.dedup_by(|x, y| x.a == y.a && x.b == y.b);

    let st = OverlapStats {
        num_reads: n,
        num_overlaps: all.len(),
        cuda_used: true,
        cuda_device: Some(cuda.device_name.clone()),
        cuda_candidates: cand_pairs.len(),
        cuda_vram_used_mib: mem.map(|m| m.0),
        cuda_vram_total_mib: mem.map(|m| m.1),
    };
    Ok((all, st))
}

/// Find the dominant diagonal cluster and monotonic anchor endpoints.
fn chain_hits(
    a: u32,
    b: u32,
    a_len: u32,
    b_len: u32,
    same_strand: bool,
    hits: &[(u32, bool, u32, u32)],
    params: OverlapParams,
) -> Option<Overlap> {
    let shift = params.diag_bin_shift;
    let mut bins: HashMap<i32, u32> = HashMap::new();
    for h in hits {
        let diag = h.2 as i32 - h.3 as i32;
        let bin = diag >> shift;
        *bins.entry(bin).or_insert(0) += 1;
    }

    let mut best_bin = 0i32;
    let mut best_score = 0u32;
    for (&bin, _) in &bins {
        let s = bins.get(&(bin - 1)).copied().unwrap_or(0)
            + bins.get(&bin).copied().unwrap_or(0)
            + bins.get(&(bin + 1)).copied().unwrap_or(0);
        if s > best_score || (s == best_score && bin < best_bin) {
            best_score = s;
            best_bin = bin;
        }
    }
    if best_score < params.min_anchors {
        return None;
    }

    let mut chain: Vec<(u32, u32)> = Vec::with_capacity(best_score as usize);
    for h in hits {
        let diag = h.2 as i32 - h.3 as i32;
        let bin = diag >> shift;
        if (bin - best_bin).abs() <= 2 {
            chain.push((h.2, h.3));
        }
    }
    if chain.len() < params.min_anchors as usize {
        return None;
    }
    chain.sort_unstable();

    // Enforce strict monotonicity on b_pos_ori using greedy chain filter from anchor median.
    let mut mono: Vec<(u32, u32)> = Vec::with_capacity(chain.len());
    for &(pa, pb) in &chain {
        if let Some(&(la, lb)) = mono.last() {
            if pa > la && pb > lb {
                mono.push((pa, pb));
            }
        } else {
            mono.push((pa, pb));
        }
    }
    if mono.len() < params.min_anchors as usize {
        return None;
    }

    let k = params.k as u32;
    let a_bgn = mono.first().unwrap().0;
    let a_end = (mono.last().unwrap().0 + k).min(a_len);
    let b_ori_bgn = mono.first().unwrap().1;
    let b_ori_end = (mono.last().unwrap().1 + k).min(b_len);

    let ovl_a = a_end.saturating_sub(a_bgn);
    let ovl_b = b_ori_end.saturating_sub(b_ori_bgn);
    let ovl_len = ovl_a.min(ovl_b);
    if ovl_len < params.min_ovl_len {
        return None;
    }

    // Reject wild length skew between aligned intervals.
    let max_span = ovl_a.max(ovl_b);
    if (max_span - ovl_len) as f32 > (max_span as f32) * 0.22 + 80.0 {
        return None;
    }

    // Extend overlap coordinates to nearest end if close (for clean dovetail/containment).
    let (a_bgn_ext, a_end_ext, b_ori_bgn_ext, b_ori_end_ext) =
        extend_to_ends(a_bgn, a_end, a_len, b_ori_bgn, b_ori_end, b_len, params.max_overhang);

    let (b_bgn, b_end) = if same_strand {
        (b_ori_bgn_ext, b_ori_end_ext)
    } else {
        (
            b_len.saturating_sub(b_ori_end_ext),
            b_len.saturating_sub(b_ori_bgn_ext),
        )
    };

    // Estimate approximate error rate from anchor density.
    let expected_min = (ovl_len as f32 / (params.w as f32 + 1.0)).max(1.0);
    let frac = (mono.len() as f32 / expected_min).clamp(0.01, 1.0);
    let approx_erate = (1.0 - frac.powf(1.0 / params.k as f32)).clamp(0.0, 0.30);

    Some(Overlap {
        a,
        b,
        a_len,
        b_len,
        a_bgn: a_bgn_ext,
        a_end: a_end_ext,
        b_bgn,
        b_end,
        same_strand,
        num_anchors: mono.len() as u32,
        approx_erate,
    })
}

fn extend_to_ends(
    a_bgn: u32,
    a_end: u32,
    a_len: u32,
    b_bgn: u32,
    b_end: u32,
    b_len: u32,
    max_ext: u32,
) -> (u32, u32, u32, u32) {
    let left_ext = a_bgn.min(b_bgn);
    let (mut ab, mut bb) = (a_bgn, b_bgn);
    if left_ext <= max_ext {
        ab -= left_ext;
        bb -= left_ext;
    }
    let right_ext = (a_len - a_end).min(b_len - b_end);
    let (mut ae, mut be) = (a_end, b_end);
    if right_ext <= max_ext {
        ae += right_ext;
        be += right_ext;
    }
    (ab, ae, bb, be)
}

/// Extract monotonic matching minimizer anchors using precomputed minimizers.
pub fn pairwise_anchors_from_minimizers(
    a_mins: &[Minimizer],
    b_mins: &[Minimizer],
    b_len: usize,
    same_strand: bool,
    k: usize,
    diag_bin_shift: i32,
) -> Vec<(usize, usize)> {
    if a_mins.is_empty() || b_mins.is_empty() {
        return Vec::new();
    }
    let mut b_map: HashMap<u64, Vec<(u32, u8)>> = HashMap::with_capacity(b_mins.len());
    for m in b_mins {
        b_map.entry(m.hash).or_default().push((m.pos, m.strand));
    }
    let mut hits: Vec<(u32, u32)> = Vec::new();
    let k32 = k as u32;
    let blen32 = b_len as u32;
    for m in a_mins {
        if let Some(ps) = b_map.get(&m.hash) {
            if ps.len() <= 4 {
                for &(pb, b_strand) in ps {
                    if (m.strand == b_strand) == same_strand {
                        let pb_ori = if same_strand {
                            pb
                        } else {
                            blen32.saturating_sub(k32 + pb)
                        };
                        hits.push((m.pos, pb_ori));
                    }
                }
            }
        }
    }
    if hits.is_empty() {
        return Vec::new();
    }
    let mut bins: HashMap<i32, u32> = HashMap::new();
    for &(pa, pb) in &hits {
        let bin = (pa as i32 - pb as i32) >> diag_bin_shift;
        *bins.entry(bin).or_insert(0) += 1;
    }
    let mut best_bin = 0i32;
    let mut best_s = 0u32;
    for &bin in bins.keys() {
        let s = bins.get(&(bin - 1)).copied().unwrap_or(0)
            + bins.get(&bin).copied().unwrap_or(0)
            + bins.get(&(bin + 1)).copied().unwrap_or(0);
        if s > best_s || (s == best_s && bin < best_bin) {
            best_s = s;
            best_bin = bin;
        }
    }
    let mut filt: Vec<(usize, usize)> = hits
        .into_iter()
        .filter(|&(pa, pb)| {
            let bin = (pa as i32 - pb as i32) >> diag_bin_shift;
            (bin - best_bin).abs() <= 2
        })
        .map(|(pa, pb)| (pa as usize, pb as usize))
        .collect();
    filt.sort_unstable();
    let mut mono: Vec<(usize, usize)> = Vec::with_capacity(filt.len());
    for (pa, pb) in filt {
        if let Some(&(la, lb)) = mono.last() {
            if pa >= la + k && pb >= lb + k {
                mono.push((pa, pb));
            }
        } else {
            mono.push((pa, pb));
        }
    }
    mono
}

/// Extract monotonic matching minimizer anchors between two oriented sequences.
pub fn pairwise_anchors(
    a_seq: &[u8],
    b_ori_seq: &[u8],
    k: usize,
    w: usize,
    diag_bin_shift: i32,
) -> Vec<(usize, usize)> {
    let ma = extract_minimizers(a_seq, k, w);
    let mb = extract_minimizers(b_ori_seq, k, w);
    pairwise_anchors_from_minimizers(&ma, &mb, b_ori_seq.len(), true, k, diag_bin_shift)
}

pub fn parallel_map<T, F>(n: usize, threads: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    let t = threads.max(1).min(n);
    if t == 1 {
        return (0..n).map(f).collect();
    }
    let chunk = (n + t - 1) / t;
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(t);
        for tid in 0..t {
            let lo = tid * chunk;
            if lo >= n {
                break;
            }
            let hi = (lo + chunk).min(n);
            let f_ref = &f;
            handles.push(scope.spawn(move || {
                let mut v = Vec::with_capacity(hi - lo);
                for i in lo..hi {
                    v.push(f_ref(i));
                }
                v
            }));
        }
        let mut out = Vec::with_capacity(n);
        for h in handles {
            out.extend(h.join().unwrap());
        }
        out
    })
}
