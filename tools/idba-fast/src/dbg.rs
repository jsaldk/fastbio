use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;

use crate::cli::DeviceMode;
use crate::gpu::GpuCtx;
use crate::kmer::{base_to_ascii, revcomp_base, FastMap, Kmer};
use crate::scaffold;
use crate::seqio::{self, ReadLib};
use crate::simd;

const NUM_SHARDS: usize = 32;

#[derive(Clone, Debug)]
pub struct IdbaConfig {
    pub read_path: String,
    pub long_read_path: Option<String>,
    pub out_dir: String,
    pub mink: usize,
    pub maxk: usize,
    pub step: usize,
    pub min_count: u32,
    pub min_support: u32,
    pub seed_kmer: usize,
    pub min_contig: usize,
    pub similar: f64,
    pub min_pairs: usize,
    pub no_bubble: bool,
    pub no_coverage: bool,
    pub num_threads: usize,
    pub device: DeviceMode,
}

#[derive(Clone)]
struct AssembledUnitig {
    seq: Vec<u8>,
    cov_sum: u64,
}

#[derive(Clone, Copy, Default)]
struct DbgNode {
    kmer: Kmer,
    out_cnt: [u32; 4],
    in_cnt: [u32; 4],
    out_id: [u32; 4],
    in_id: [u32; 4],
}

impl DbgNode {
    #[inline]
    fn out_deg(&self) -> u8 {
        ((self.out_cnt[0] > 0) as u8)
            + ((self.out_cnt[1] > 0) as u8)
            + ((self.out_cnt[2] > 0) as u8)
            + ((self.out_cnt[3] > 0) as u8)
    }

    #[inline]
    fn in_deg(&self) -> u8 {
        ((self.in_cnt[0] > 0) as u8)
            + ((self.in_cnt[1] > 0) as u8)
            + ((self.in_cnt[2] > 0) as u8)
            + ((self.in_cnt[3] > 0) as u8)
    }
}

pub fn run_idba_ud(cfg: &IdbaConfig) -> Result<(), String> {
    fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("failed to create output dir {}: {}", cfg.out_dir, e))?;

    let mut reads = seqio::load_reads_fastx(Path::new(&cfg.read_path))?;
    let pe_count = reads.num_reads();
    if pe_count == 0 {
        return Err(format!("no reads found in {}", cfg.read_path));
    }

    // Optional long reads appended after PE reads (so PE scaffolding uses only the original reads).
    if let Some(ref lp) = cfg.long_read_path {
        let long_reads = seqio::load_reads_fastx(Path::new(lp))?;
        let base = reads.data.len();
        reads.data.extend_from_slice(&long_reads.data);
        for &off in &long_reads.offsets[1..] {
            reads.offsets.push(base + off);
        }
    }

    // Optionally initialize GPU ONLY when requested (--device gpu or --device auto).
    let gpu_ctx: Option<GpuCtx> = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => {
            let ctx = GpuCtx::try_init().map_err(|e| {
                format!("--device gpu requested but GPU init failed: {}", e)
            })?;
            ctx.upload_reads(&reads.data, &reads.offsets)?;
            eprintln!("idba-fast: GPU backend active ({})", ctx.shim_name);
            Some(ctx)
        }
        DeviceMode::Auto => match GpuCtx::try_init() {
            Ok(ctx) => {
                if ctx.upload_reads(&reads.data, &reads.offsets).is_ok() {
                    eprintln!("idba-fast: GPU backend auto-selected ({})", ctx.shim_name);
                    Some(ctx)
                } else {
                    None
                }
            }
            Err(_) => None,
        },
    };

    eprintln!(
        "idba-fast: reads={} bases={} simd={} threads={} k={}..{} step={}",
        reads.num_reads(),
        reads.total_bases(),
        simd::active_name(),
        cfg.num_threads,
        cfg.mink,
        cfg.maxk,
        cfg.step
    );

    let mut ks = Vec::new();
    let mut k = cfg.mink;
    while k < cfg.maxk {
        ks.push(k);
        k += cfg.step;
    }
    ks.push(cfg.maxk);

    let mut prev_contigs: Vec<Vec<u8>> = Vec::new();
    let mut final_unitigs: Vec<AssembledUnitig> = Vec::new();

    for (round_idx, &cur_k) in ks.iter().enumerate() {
        let mut edges = if let Some(ref gpu) = gpu_ctx {
            gpu.count_edges(cur_k, cfg.min_count)?
        } else {
            count_edges_cpu(&reads, &[], cur_k, cfg.min_count, cfg.num_threads)
        };

        // Seed edges from previous-k contigs (guarantees low-depth connectivity across k steps).
        if !prev_contigs.is_empty() {
            let seed_weight = cfg.min_count.max(cfg.min_support).max(2);
            let seed_edges = count_seed_edges(&prev_contigs, cur_k, seed_weight);
            if !seed_edges.is_empty() {
                edges = merge_sorted_edges(edges, seed_edges);
            }
        }

        let unitigs = assemble_round(cur_k, &edges, cfg);
        let contig_k_path = Path::new(&cfg.out_dir).join(format!("contig-{}.fa", cur_k));
        write_contigs(&contig_k_path, &format!("contig-{}", cur_k), &unitigs, cfg.min_contig)?;

        prev_contigs = unitigs
            .iter()
            .filter(|u| u.seq.len() > cur_k)
            .map(|u| u.seq.clone())
            .collect();

        let n_out = final_unitigs_count(&unitigs, cfg.min_contig);
        if round_idx + 1 == ks.len() {
            final_unitigs = unitigs;
        }

        eprintln!(
            "idba-fast: k={} edges={} contigs(>={}bp)={}",
            cur_k,
            edges.len(),
            cfg.min_contig,
            n_out
        );
    }

    let contig_path = Path::new(&cfg.out_dir).join("contig.fa");
    write_contigs(
        &contig_path,
        &format!("contig-{}", cfg.maxk),
        &final_unitigs,
        cfg.min_contig,
    )?;

    // Build scaffolds directly from the original short-read library slice (no copy).
    let final_seqs: Vec<Vec<u8>> = final_unitigs
        .iter()
        .filter(|u| u.seq.len() >= cfg.min_contig)
        .map(|u| u.seq.clone())
        .collect();
    let scaffolds = scaffold::build_scaffolds(
        &final_seqs,
        &reads,
        pe_count,
        cfg.seed_kmer,
        cfg.min_pairs,
        cfg.min_contig,
    );
    let scaf_path = Path::new(&cfg.out_dir).join("scaffold.fa");
    write_scaffolds(&scaf_path, &scaffolds)?;

    Ok(())
}

#[inline]
fn final_unitigs_count(unitigs: &[AssembledUnitig], min_contig: usize) -> usize {
    unitigs.iter().filter(|u| u.seq.len() >= min_contig).count()
}

pub fn count_edges_cpu(
    reads: &ReadLib,
    extra: &[Vec<u8>],
    k: usize,
    min_count: u32,
    num_threads: usize,
) -> Vec<(Kmer, u32)> {
    let ek = k + 1;
    let n_reads = reads.num_reads();
    let n_threads = num_threads.clamp(1, 64);

    if ek <= 32 {
        let shards: Vec<Mutex<FastMap<u64, u32>>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(FastMap::default()))
            .collect();
        if n_threads <= 1 || n_reads < 4096 {
            let mut local: Vec<FastMap<u64, u32>> =
                (0..NUM_SHARDS).map(|_| FastMap::default()).collect();
            for ri in 0..n_reads {
                insert_read_edges_u64(reads.read_slice(ri), ek, &mut local);
            }
            for s in extra {
                insert_read_edges_u64(s, ek, &mut local);
            }
            return finalize_shards_u64(local, min_count);
        }
        let chunk = n_reads.div_ceil(n_threads);
        std::thread::scope(|sc| {
            for t in 0..n_threads {
                let start = t * chunk;
                let end = (start + chunk).min(n_reads);
                if start >= end {
                    continue;
                }
                let shards_ref = &shards;
                sc.spawn(move || {
                    let mut bufs: Vec<Vec<u64>> =
                        (0..NUM_SHARDS).map(|_| Vec::with_capacity(1024)).collect();
                    for ri in start..end {
                        push_read_edges_u64(reads.read_slice(ri), ek, &mut bufs, shards_ref);
                    }
                    for (si, buf) in bufs.iter_mut().enumerate() {
                        if !buf.is_empty() {
                            flush_buf_u64(&shards_ref[si], buf);
                        }
                    }
                });
            }
        });
        let mut owned: Vec<FastMap<u64, u32>> =
            shards.into_iter().map(|m| m.into_inner().unwrap()).collect();
        for s in extra {
            insert_read_edges_u64(s, ek, &mut owned);
        }
        finalize_shards_u64(owned, min_count)
    } else if ek <= 64 {
        let shards: Vec<Mutex<FastMap<u128, u32>>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(FastMap::default()))
            .collect();
        if n_threads <= 1 || n_reads < 4096 {
            let mut local: Vec<FastMap<u128, u32>> =
                (0..NUM_SHARDS).map(|_| FastMap::default()).collect();
            for ri in 0..n_reads {
                insert_read_edges_u128(reads.read_slice(ri), ek, &mut local);
            }
            for s in extra {
                insert_read_edges_u128(s, ek, &mut local);
            }
            return finalize_shards_u128(local, min_count);
        }
        let chunk = n_reads.div_ceil(n_threads);
        std::thread::scope(|sc| {
            for t in 0..n_threads {
                let start = t * chunk;
                let end = (start + chunk).min(n_reads);
                if start >= end {
                    continue;
                }
                let shards_ref = &shards;
                sc.spawn(move || {
                    let mut bufs: Vec<Vec<u128>> =
                        (0..NUM_SHARDS).map(|_| Vec::with_capacity(512)).collect();
                    for ri in start..end {
                        push_read_edges_u128(reads.read_slice(ri), ek, &mut bufs, shards_ref);
                    }
                    for (si, buf) in bufs.iter_mut().enumerate() {
                        if !buf.is_empty() {
                            flush_buf_u128(&shards_ref[si], buf);
                        }
                    }
                });
            }
        });
        let mut owned: Vec<FastMap<u128, u32>> =
            shards.into_iter().map(|m| m.into_inner().unwrap()).collect();
        for s in extra {
            insert_read_edges_u128(s, ek, &mut owned);
        }
        finalize_shards_u128(owned, min_count)
    } else {
        let shards: Vec<Mutex<FastMap<Kmer, u32>>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(FastMap::default()))
            .collect();
        if n_threads <= 1 || n_reads < 4096 {
            let mut local: Vec<FastMap<Kmer, u32>> =
                (0..NUM_SHARDS).map(|_| FastMap::default()).collect();
            for ri in 0..n_reads {
                insert_read_edges_kmer(reads.read_slice(ri), ek, &mut local);
            }
            for s in extra {
                insert_read_edges_kmer(s, ek, &mut local);
            }
            return finalize_shards_kmer(local, min_count);
        }
        let chunk = n_reads.div_ceil(n_threads);
        std::thread::scope(|sc| {
            for t in 0..n_threads {
                let start = t * chunk;
                let end = (start + chunk).min(n_reads);
                if start >= end {
                    continue;
                }
                let shards_ref = &shards;
                sc.spawn(move || {
                    let mut bufs: Vec<Vec<Kmer>> =
                        (0..NUM_SHARDS).map(|_| Vec::with_capacity(256)).collect();
                    for ri in start..end {
                        push_read_edges_kmer(reads.read_slice(ri), ek, &mut bufs, shards_ref);
                    }
                    for (si, buf) in bufs.iter_mut().enumerate() {
                        if !buf.is_empty() {
                            flush_buf_kmer(&shards_ref[si], buf);
                        }
                    }
                });
            }
        });
        let mut owned: Vec<FastMap<Kmer, u32>> =
            shards.into_iter().map(|m| m.into_inner().unwrap()).collect();
        for s in extra {
            insert_read_edges_kmer(s, ek, &mut owned);
        }
        finalize_shards_kmer(owned, min_count)
    }
}

#[inline]
fn flush_buf_u64(shard: &Mutex<FastMap<u64, u32>>, buf: &mut Vec<u64>) {
    let mut m = shard.lock().unwrap();
    for key in buf.drain(..) {
        let e = m.entry(key).or_insert(0);
        *e = e.saturating_add(1);
    }
}

#[inline]
fn push_read_edges_u64(
    seq: &[u8],
    ek: usize,
    bufs: &mut [Vec<u64>],
    shards: &[Mutex<FastMap<u64, u32>>],
) {
    if seq.len() < ek {
        return;
    }
    let mask = if ek == 32 { u64::MAX } else { (1u64 << (ek * 2)) - 1 };
    let rc_shift = (ek - 1) * 2;
    let mut fwd = 0u64;
    let mut rc = 0u64;
    let mut valid = 0usize;
    for &b in seq {
        if b >= 4 {
            fwd = 0;
            rc = 0;
            valid = 0;
            continue;
        }
        fwd = ((fwd << 2) | b as u64) & mask;
        rc = (rc >> 2) | ((3u64 - b as u64) << rc_shift);
        valid += 1;
        if valid >= ek {
            let can = fwd.min(rc);
            let si = ((can >> 5) as usize) & (NUM_SHARDS - 1);
            let buf = &mut bufs[si];
            buf.push(can);
            if buf.len() == buf.capacity() {
                flush_buf_u64(&shards[si], buf);
            }
        }
    }
}

fn finalize_shards_u64(shards: Vec<FastMap<u64, u32>>, min_count: u32) -> Vec<(Kmer, u32)> {
    let total: usize = shards.iter().map(|m| m.len()).sum();
    let mut out = Vec::with_capacity(total / 2 + 16);
    for m in shards {
        for (key, cnt) in m {
            if cnt >= min_count {
                out.push((Kmer { w: [key, 0, 0, 0] }, cnt));
            }
        }
    }
    out.sort_unstable_by(|a, b| a.0.cmp_words(&b.0));
    out
}

#[inline]
fn flush_buf_u128(shard: &Mutex<FastMap<u128, u32>>, buf: &mut Vec<u128>) {
    let mut m = shard.lock().unwrap();
    for key in buf.drain(..) {
        let e = m.entry(key).or_insert(0);
        *e = e.saturating_add(1);
    }
}

#[inline]
fn push_read_edges_u128(
    seq: &[u8],
    ek: usize,
    bufs: &mut [Vec<u128>],
    shards: &[Mutex<FastMap<u128, u32>>],
) {
    if seq.len() < ek {
        return;
    }
    let mask = if ek == 64 { u128::MAX } else { (1u128 << (ek * 2)) - 1 };
    let rc_shift = (ek - 1) * 2;
    let mut fwd = 0u128;
    let mut rc = 0u128;
    let mut valid = 0usize;
    for &b in seq {
        if b >= 4 {
            fwd = 0;
            rc = 0;
            valid = 0;
            continue;
        }
        fwd = ((fwd << 2) | b as u128) & mask;
        rc = (rc >> 2) | ((3u128 - b as u128) << rc_shift);
        valid += 1;
        if valid >= ek {
            let can = fwd.min(rc);
            let si = (((can as u64) >> 5) as usize) & (NUM_SHARDS - 1);
            let buf = &mut bufs[si];
            buf.push(can);
            if buf.len() == buf.capacity() {
                flush_buf_u128(&shards[si], buf);
            }
        }
    }
}

fn finalize_shards_u128(shards: Vec<FastMap<u128, u32>>, min_count: u32) -> Vec<(Kmer, u32)> {
    let total: usize = shards.iter().map(|m| m.len()).sum();
    let mut out = Vec::with_capacity(total / 2 + 16);
    for m in shards {
        for (key, cnt) in m {
            if cnt >= min_count {
                out.push((
                    Kmer {
                        w: [key as u64, (key >> 64) as u64, 0, 0],
                    },
                    cnt,
                ));
            }
        }
    }
    out.sort_unstable_by(|a, b| a.0.cmp_words(&b.0));
    out
}

#[inline]
fn flush_buf_kmer(shard: &Mutex<FastMap<Kmer, u32>>, buf: &mut Vec<Kmer>) {
    let mut m = shard.lock().unwrap();
    for key in buf.drain(..) {
        let e = m.entry(key).or_insert(0);
        *e = e.saturating_add(1);
    }
}

#[inline]
fn push_read_edges_kmer(
    seq: &[u8],
    ek: usize,
    bufs: &mut [Vec<Kmer>],
    shards: &[Mutex<FastMap<Kmer, u32>>],
) {
    if seq.len() < ek {
        return;
    }
    let mut fwd = Kmer::zero();
    let mut rc = Kmer::zero();
    let mut valid = 0usize;
    for &b in seq {
        if b >= 4 {
            fwd = Kmer::zero();
            rc = Kmer::zero();
            valid = 0;
            continue;
        }
        fwd = fwd.push_right_masked(b, ek);
        rc = rc.push_left_masked(3u8 - b, ek);
        valid += 1;
        if valid >= ek {
            let (can, _) = fwd.canonical_with_rc(&rc);
            let si = ((can.w[0] >> 5) as usize) & (NUM_SHARDS - 1);
            let buf = &mut bufs[si];
            buf.push(can);
            if buf.len() == buf.capacity() {
                flush_buf_kmer(&shards[si], buf);
            }
        }
    }
}

fn finalize_shards_kmer(shards: Vec<FastMap<Kmer, u32>>, min_count: u32) -> Vec<(Kmer, u32)> {
    let total: usize = shards.iter().map(|m| m.len()).sum();
    let mut out = Vec::with_capacity(total / 2 + 16);
    for m in shards {
        for (key, cnt) in m {
            if cnt >= min_count {
                out.push((key, cnt));
            }
        }
    }
    out.sort_unstable_by(|a, b| a.0.cmp_words(&b.0));
    out
}

#[inline]
fn insert_read_edges_u64(seq: &[u8], ek: usize, shards: &mut [FastMap<u64, u32>]) {
    if seq.len() < ek {
        return;
    }
    let mask = if ek == 32 { u64::MAX } else { (1u64 << (ek * 2)) - 1 };
    let rc_shift = (ek - 1) * 2;
    let mut fwd = 0u64;
    let mut rc = 0u64;
    let mut valid = 0usize;
    for &b in seq {
        if b >= 4 {
            fwd = 0;
            rc = 0;
            valid = 0;
            continue;
        }
        fwd = ((fwd << 2) | b as u64) & mask;
        rc = (rc >> 2) | ((3u64 - b as u64) << rc_shift);
        valid += 1;
        if valid >= ek {
            let can = fwd.min(rc);
            let si = ((can >> 5) as usize) & (NUM_SHARDS - 1);
            let e = shards[si].entry(can).or_insert(0);
            *e = e.saturating_add(1);
        }
    }
}

#[inline]
fn insert_read_edges_u128(seq: &[u8], ek: usize, shards: &mut [FastMap<u128, u32>]) {
    if seq.len() < ek {
        return;
    }
    let mask = if ek == 64 { u128::MAX } else { (1u128 << (ek * 2)) - 1 };
    let rc_shift = (ek - 1) * 2;
    let mut fwd = 0u128;
    let mut rc = 0u128;
    let mut valid = 0usize;
    for &b in seq {
        if b >= 4 {
            fwd = 0;
            rc = 0;
            valid = 0;
            continue;
        }
        fwd = ((fwd << 2) | b as u128) & mask;
        rc = (rc >> 2) | ((3u128 - b as u128) << rc_shift);
        valid += 1;
        if valid >= ek {
            let can = fwd.min(rc);
            let si = (((can as u64) >> 5) as usize) & (NUM_SHARDS - 1);
            let e = shards[si].entry(can).or_insert(0);
            *e = e.saturating_add(1);
        }
    }
}

#[inline]
fn insert_read_edges_kmer(seq: &[u8], ek: usize, shards: &mut [FastMap<Kmer, u32>]) {
    if seq.len() < ek {
        return;
    }
    let mut fwd = Kmer::zero();
    let mut rc = Kmer::zero();
    let mut valid = 0usize;
    for &b in seq {
        if b >= 4 {
            fwd = Kmer::zero();
            rc = Kmer::zero();
            valid = 0;
            continue;
        }
        fwd = fwd.push_right_masked(b, ek);
        rc = rc.push_left_masked(3u8 - b, ek);
        valid += 1;
        if valid >= ek {
            let (can, _) = fwd.canonical_with_rc(&rc);
            let si = ((can.w[0] >> 5) as usize) & (NUM_SHARDS - 1);
            let e = shards[si].entry(can).or_insert(0);
            *e = e.saturating_add(1);
        }
    }
}

fn count_seed_edges(seqs: &[Vec<u8>], k: usize, weight: u32) -> Vec<(Kmer, u32)> {
    let ek = k + 1;
    let mut map: FastMap<Kmer, u32> = FastMap::default();
    for seq in seqs {
        if seq.len() < ek {
            continue;
        }
        let mut fwd = Kmer::zero();
        let mut rc = Kmer::zero();
        let mut valid = 0usize;
        for &b in seq {
            if b >= 4 {
                fwd = Kmer::zero();
                rc = Kmer::zero();
                valid = 0;
                continue;
            }
            fwd = fwd.push_right_masked(b, ek);
            rc = rc.push_left_masked(3u8 - b, ek);
            valid += 1;
            if valid >= ek {
                let (can, _) = fwd.canonical_with_rc(&rc);
                map.entry(can).or_insert(weight);
            }
        }
    }
    let mut out: Vec<(Kmer, u32)> = map.into_iter().collect();
    out.sort_unstable_by(|a, b| a.0.cmp_words(&b.0));
    out
}

fn merge_sorted_edges(a: Vec<(Kmer, u32)>, b: Vec<(Kmer, u32)>) -> Vec<(Kmer, u32)> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].0.cmp_words(&b[j].0) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push((a[i].0, a[i].1.max(b[j].1)));
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

fn assemble_round(k: usize, edges: &[(Kmer, u32)], cfg: &IdbaConfig) -> Vec<AssembledUnitig> {
    if edges.is_empty() {
        return Vec::new();
    }

    let mut nodes: Vec<DbgNode> = Vec::with_capacity(edges.len() * 2);
    let mut id_map: FastMap<Kmer, u32> = FastMap::default();
    id_map.reserve(edges.len() * 2);
    let get_or_add = |km: Kmer, nodes: &mut Vec<DbgNode>, id_map: &mut FastMap<Kmer, u32>| -> u32 {
        if let Some(&id) = id_map.get(&km) {
            return id;
        }
        let id = nodes.len() as u32;
        nodes.push(DbgNode {
            kmer: km,
            ..Default::default()
        });
        id_map.insert(km, id);
        id
    };

    for &(can, cnt) in edges {
        let rc = can.revcomp(k + 1);
        add_directed_edge(k, can, cnt, &mut nodes, &mut id_map, &get_or_add);
        if rc != can {
            add_directed_edge(k, rc, cnt, &mut nodes, &mut id_map, &get_or_add);
        }
    }

    // Iterative graph simplification.
    let tip_len = (2 * k + 10).max(100);
    for _pass in 0..6 {
        let mut changed = false;
        if !cfg.no_coverage {
            changed |= prune_relative_coverage(k, &mut nodes, &id_map, cfg.min_count);
        }
        changed |= clip_tips(k, &mut nodes, &id_map, tip_len, cfg.min_count);
        if !cfg.no_bubble {
            changed |= merge_bubbles(k, &mut nodes, &id_map, tip_len * 2, cfg.similar);
        }
        if !changed {
            break;
        }
    }

    extract_canonical_unitigs(k, &nodes)
}

#[inline]
fn add_directed_edge<F>(
    k: usize,
    edge: Kmer,
    cnt: u32,
    nodes: &mut Vec<DbgNode>,
    id_map: &mut FastMap<Kmer, u32>,
    get_or_add: &F,
) where
    F: Fn(Kmer, &mut Vec<DbgNode>, &mut FastMap<Kmer, u32>) -> u32,
{
    let u_km = edge.edge_prefix();
    let v_km = edge.edge_suffix(k);
    let out_b = edge.last_base() as usize;
    let in_b = edge.first_base(k + 1) as usize;
    let u = get_or_add(u_km, nodes, id_map);
    let v = get_or_add(v_km, nodes, id_map);
    nodes[u as usize].out_cnt[out_b] = nodes[u as usize].out_cnt[out_b].saturating_add(cnt);
    nodes[u as usize].out_id[out_b] = v;
    nodes[v as usize].in_cnt[in_b] = nodes[v as usize].in_cnt[in_b].saturating_add(cnt);
    nodes[v as usize].in_id[in_b] = u;
}

#[inline]
fn remove_directed_edge_sym(k: usize, nodes: &mut [DbgNode], id_map: &FastMap<Kmer, u32>, u: u32, b: usize) {
    let cnt = nodes[u as usize].out_cnt[b];
    if cnt == 0 {
        return;
    }
    let v = nodes[u as usize].out_id[b];
    let in_b = nodes[u as usize].kmer.first_base(k) as usize;
    nodes[u as usize].out_cnt[b] = 0;
    nodes[v as usize].in_cnt[in_b] = 0;

    // Symmetrically remove reverse-complement edge.
    let rc_v_km = nodes[v as usize].kmer.revcomp(k);
    let rc_b = revcomp_base(in_b as u8) as usize;
    if let Some(&rc_v) = id_map.get(&rc_v_km) {
        if nodes[rc_v as usize].out_cnt[rc_b] > 0 {
            let rc_u = nodes[rc_v as usize].out_id[rc_b];
            let rc_in_b = nodes[rc_v as usize].kmer.first_base(k) as usize;
            nodes[rc_v as usize].out_cnt[rc_b] = 0;
            nodes[rc_u as usize].in_cnt[rc_in_b] = 0;
        }
    }
}

fn prune_relative_coverage(
    k: usize,
    nodes: &mut [DbgNode],
    id_map: &FastMap<Kmer, u32>,
    min_count: u32,
) -> bool {
    let mut to_remove: Vec<(u32, usize)> = Vec::new();
    for (u, node) in nodes.iter().enumerate() {
        if node.out_deg() < 2 {
            continue;
        }
        let max_c = *node.out_cnt.iter().max().unwrap_or(&0);
        if max_c < 8 {
            continue;
        }
        let thresh = (max_c / 8).max(min_count);
        for (b, &c) in node.out_cnt.iter().enumerate() {
            if c > 0 && c < thresh && c <= 16 {
                to_remove.push((u as u32, b));
            }
        }
    }
    if to_remove.is_empty() {
        return false;
    }
    for (u, b) in to_remove {
        remove_directed_edge_sym(k, nodes, id_map, u, b);
    }
    true
}

fn clip_tips(
    k: usize,
    nodes: &mut [DbgNode],
    id_map: &FastMap<Kmer, u32>,
    max_tip_len: usize,
    min_count: u32,
) -> bool {
    let mut to_remove: Vec<(u32, usize)> = Vec::new();
    for u in 0..nodes.len() {
        if nodes[u].out_deg() < 2 {
            continue;
        }
        let max_out = *nodes[u].out_cnt.iter().max().unwrap_or(&0);
        for b in 0..4 {
            let c = nodes[u].out_cnt[b];
            if c == 0 {
                continue;
            }
            let mut cur = nodes[u].out_id[b];
            let mut len = 1usize;
            let mut sum_c = c as u64;
            let mut is_tip = false;
            while len < max_tip_len {
                let od = nodes[cur as usize].out_deg();
                let id = nodes[cur as usize].in_deg();
                if od == 0 && id == 1 {
                    is_tip = true;
                    break;
                }
                if od != 1 || id != 1 {
                    break;
                }
                let nb = (0..4).find(|&x| nodes[cur as usize].out_cnt[x] > 0).unwrap();
                sum_c += nodes[cur as usize].out_cnt[nb] as u64;
                cur = nodes[cur as usize].out_id[nb];
                len += 1;
            }
            if is_tip {
                let avg_c = (sum_c as f64) / (len as f64);
                if avg_c <= (min_count as f64 * 2.5) || avg_c < (max_out as f64 * 0.25) {
                    to_remove.push((u as u32, b));
                }
            }
        }
    }
    if to_remove.is_empty() {
        return false;
    }
    for (u, b) in to_remove {
        remove_directed_edge_sym(k, nodes, id_map, u, b);
    }
    true
}

fn merge_bubbles(
    k: usize,
    nodes: &mut [DbgNode],
    id_map: &FastMap<Kmer, u32>,
    max_len: usize,
    similar: f64,
) -> bool {
    let mut to_remove: Vec<(u32, usize)> = Vec::new();
    for u in 0..nodes.len() {
        if nodes[u].out_deg() < 2 {
            continue;
        }
        let mut paths: Vec<(usize, u32, Vec<u8>, f64)> = Vec::new();
        for b in 0..4 {
            let c = nodes[u].out_cnt[b];
            if c == 0 {
                continue;
            }
            let mut cur = nodes[u].out_id[b];
            let mut seq = vec![b as u8];
            let mut sum_c = c as u64;
            while seq.len() < max_len {
                if nodes[cur as usize].in_deg() >= 2 {
                    let avg_c = sum_c as f64 / (seq.len().max(1) as f64);
                    paths.push((b, cur, seq, avg_c));
                    break;
                }
                if nodes[cur as usize].out_deg() != 1 || nodes[cur as usize].in_deg() != 1 {
                    break;
                }
                let nb = (0..4).find(|&x| nodes[cur as usize].out_cnt[x] > 0).unwrap();
                sum_c += nodes[cur as usize].out_cnt[nb] as u64;
                seq.push(nb as u8);
                cur = nodes[cur as usize].out_id[nb];
            }
        }
        if paths.len() < 2 {
            continue;
        }
        for i in 0..paths.len() {
            for j in (i + 1)..paths.len() {
                let (b1, end1, ref s1, cov1) = paths[i];
                let (b2, end2, ref s2, cov2) = paths[j];
                if end1 != end2 {
                    continue;
                }
                let min_l = s1.len().min(s2.len());
                let max_l = s1.len().max(s2.len());
                if max_l == 0 || (min_l as f64) / (max_l as f64) < similar {
                    continue;
                }
                let matches = s1.iter().zip(s2.iter()).filter(|(a, b)| a == b).count();
                if (matches as f64) / (max_l as f64) >= similar {
                    if cov1 < cov2 {
                        to_remove.push((u as u32, b1));
                    } else {
                        to_remove.push((u as u32, b2));
                    }
                }
            }
        }
    }
    if to_remove.is_empty() {
        return false;
    }
    for (u, b) in to_remove {
        remove_directed_edge_sym(k, nodes, id_map, u, b);
    }
    true
}

fn extract_canonical_unitigs(k: usize, nodes: &[DbgNode]) -> Vec<AssembledUnitig> {
    let mut visited = vec![0u8; nodes.len()]; // bitmask of visited out edges b=0..3
    let mut raw: Vec<AssembledUnitig> = Vec::new();

    // Pass 1: start from branching or terminal nodes.
    for u in 0..nodes.len() {
        let od = nodes[u].out_deg();
        let id = nodes[u].in_deg();
        if od == 0 {
            continue;
        }
        if id == 1 && od == 1 {
            continue;
        }
        for b in 0..4 {
            if nodes[u].out_cnt[b] > 0 && (visited[u] & (1 << b)) == 0 {
                let utg = trace_unitig(k, nodes, &mut visited, u as u32, b);
                raw.push(utg);
            }
        }
    }

    // Pass 2: isolated cycles.
    for u in 0..nodes.len() {
        for b in 0..4 {
            if nodes[u].out_cnt[b] > 0 && (visited[u] & (1 << b)) == 0 {
                let utg = trace_unitig(k, nodes, &mut visited, u as u32, b);
                raw.push(utg);
            }
        }
    }

    // Canonical deduplication via sort + dedup (avoids BTreeSet heap clones).
    let mut out: Vec<AssembledUnitig> = raw
        .into_iter()
        .map(|u| {
            let rc = simd::revcomp_2bit(&u.seq);
            let can = if u.seq <= rc { u.seq } else { rc };
            AssembledUnitig {
                seq: can,
                cov_sum: u.cov_sum,
            }
        })
        .collect();
    out.sort_unstable_by(|a, b| b.seq.len().cmp(&a.seq.len()).then_with(|| a.seq.cmp(&b.seq)));
    out.dedup_by(|a, b| a.seq == b.seq);
    out
}

fn trace_unitig(
    k: usize,
    nodes: &[DbgNode],
    visited: &mut [u8],
    start: u32,
    first_b: usize,
) -> AssembledUnitig {
    let mut seq = nodes[start as usize].kmer.to_2bit_vec(k);
    let mut cov_sum = nodes[start as usize].out_cnt[first_b] as u64;
    visited[start as usize] |= 1 << first_b;
    seq.push(first_b as u8);
    let mut cur = nodes[start as usize].out_id[first_b];

    loop {
        if nodes[cur as usize].in_deg() != 1 || nodes[cur as usize].out_deg() != 1 {
            break;
        }
        let nb = (0..4).find(|&x| nodes[cur as usize].out_cnt[x] > 0).unwrap();
        if (visited[cur as usize] & (1 << nb)) != 0 {
            break;
        }
        visited[cur as usize] |= 1 << nb;
        cov_sum += nodes[cur as usize].out_cnt[nb] as u64;
        seq.push(nb as u8);
        cur = nodes[cur as usize].out_id[nb];
    }

    AssembledUnitig { seq, cov_sum }
}

fn write_contigs(
    path: &Path,
    prefix: &str,
    unitigs: &[AssembledUnitig],
    min_contig: usize,
) -> Result<(), String> {
    let f = File::create(path)
        .map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    let mut w = BufWriter::with_capacity(1 << 18, f);
    let mut idx = 0usize;
    let mut ascii = Vec::new();
    for u in unitigs {
        if u.seq.len() < min_contig {
            continue;
        }
        ascii.clear();
        ascii.extend(u.seq.iter().map(|&b| base_to_ascii(b)));
        writeln!(w, ">{}_{} length_{} read_count_{}", prefix, idx, u.seq.len(), u.cov_sum)
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&ascii).map_err(|e| format!("write error: {}", e))?;
        w.write_all(b"\n").map_err(|e| format!("write error: {}", e))?;
        idx += 1;
    }
    w.flush().map_err(|e| format!("write error: {}", e))?;
    Ok(())
}

fn write_scaffolds(path: &Path, scaffolds: &[Vec<u8>]) -> Result<(), String> {
    let f = File::create(path)
        .map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    let mut w = BufWriter::with_capacity(1 << 18, f);
    for (idx, s) in scaffolds.iter().enumerate() {
        let ascii = scaffold::format_fasta_2bit(s);
        writeln!(w, ">scaffold_{} length_{}", idx, s.len())
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&ascii).map_err(|e| format!("write error: {}", e))?;
        w.write_all(b"\n").map_err(|e| format!("write error: {}", e))?;
    }
    w.flush().map_err(|e| format!("write error: {}", e))?;
    Ok(())
}
