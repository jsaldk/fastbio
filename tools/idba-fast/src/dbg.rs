use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::cli::DeviceMode;
use crate::gpu::GpuCtx;
use crate::kmer::{base_to_ascii, revcomp_base, Kmer, Kmer3, KmerKey};
use crate::scaffold;
use crate::seqio::{self, ReadLib};
use crate::simd;

const NUM_SHARDS: usize = 64;
const EMPTY: u32 = u32::MAX;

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

/// Compact SoA open-addressing hash table for edge counting (`counts[i] == 0` marks empty).
struct FlatCountTable<K: KmerKey> {
    keys: Vec<K>,
    counts: Vec<u32>,
    len: usize,
    mask: usize,
}

impl<K: KmerKey> FlatCountTable<K> {
    fn with_capacity(cap_pow2: usize) -> Self {
        let cap = cap_pow2.next_power_of_two().max(64);
        Self {
            keys: vec![K::zero(); cap],
            counts: vec![0u32; cap],
            len: 0,
            mask: cap - 1,
        }
    }

    #[inline]
    fn grow(&mut self) {
        let new_cap = (self.keys.len() << 1).max(64);
        let new_mask = new_cap - 1;
        let mut new_keys = vec![K::zero(); new_cap];
        let mut new_counts = vec![0u32; new_cap];
        for i in 0..self.keys.len() {
            let c = self.counts[i];
            if c == 0 {
                continue;
            }
            let k = self.keys[i];
            let mut slot = (k.fast_hash() as usize) & new_mask;
            while new_counts[slot] != 0 {
                slot = (slot + 1) & new_mask;
            }
            new_keys[slot] = k;
            new_counts[slot] = c;
        }
        self.keys = new_keys;
        self.counts = new_counts;
        self.mask = new_mask;
    }

    #[inline(always)]
    fn add_one(&mut self, key: K) {
        if self.len * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut slot = (key.fast_hash() as usize) & self.mask;
        loop {
            let c = self.counts[slot];
            if c == 0 {
                self.keys[slot] = key;
                self.counts[slot] = 1;
                self.len += 1;
                return;
            }
            if self.keys[slot] == key {
                self.counts[slot] = c.saturating_add(1);
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn insert_max(&mut self, key: K, weight: u32) {
        if weight == 0 {
            return;
        }
        if self.len * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut slot = (key.fast_hash() as usize) & self.mask;
        loop {
            let c = self.counts[slot];
            if c == 0 {
                self.keys[slot] = key;
                self.counts[slot] = weight;
                self.len += 1;
                return;
            }
            if self.keys[slot] == key {
                if weight > c {
                    self.counts[slot] = weight;
                }
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn drain_filtered(self, min_count: u32) -> Vec<(K, u32)> {
        let mut out = Vec::with_capacity(self.len);
        for (k, c) in self.keys.into_iter().zip(self.counts.into_iter()) {
            if c > 0 && c >= min_count {
                out.push((k, c));
            }
        }
        out
    }
}

/// Race-free 2-pass exact multiplicity>=2 pre-filter using independent per-bit promotion.
struct SeenFilter {
    seen1: Vec<AtomicU64>,
    seen2: Vec<AtomicU64>,
    bit_mask: usize,
}

impl SeenFilter {
    fn new(total_bases: usize) -> Self {
        let num_bits = (total_bases.saturating_mul(2))
            .next_power_of_two()
            .clamp(1 << 20, 1 << 26);
        let words = num_bits >> 6;
        let mut seen1 = Vec::with_capacity(words);
        let mut seen2 = Vec::with_capacity(words);
        for _ in 0..words {
            seen1.push(AtomicU64::new(0));
            seen2.push(AtomicU64::new(0));
        }
        Self {
            seen1,
            seen2,
            bit_mask: num_bits - 1,
        }
    }

    #[inline(always)]
    fn hashes(&self, h: u64) -> (usize, usize) {
        let b1 = (h as usize) & self.bit_mask;
        let h2 = h.rotate_right(29) ^ 0x9E37_79B9_7F4A_7C15;
        let b2 = (h2 as usize) & self.bit_mask;
        (b1, b2)
    }

    #[inline(always)]
    fn record(&self, h: u64) {
        let (b1, b2) = self.hashes(h);
        let w1 = b1 >> 6;
        let m1 = 1u64 << (b1 & 63);
        let w2 = b2 >> 6;
        let m2 = 1u64 << (b2 & 63);

        if (self.seen2[w1].load(Ordering::Relaxed) & m1) != 0
            && (self.seen2[w2].load(Ordering::Relaxed) & m2) != 0
        {
            return;
        }
        if (self.seen1[w1].fetch_or(m1, Ordering::Relaxed) & m1) != 0
            && (self.seen2[w1].load(Ordering::Relaxed) & m1) == 0
        {
            self.seen2[w1].fetch_or(m1, Ordering::Relaxed);
        }
        if (self.seen1[w2].fetch_or(m2, Ordering::Relaxed) & m2) != 0
            && (self.seen2[w2].load(Ordering::Relaxed) & m2) == 0
        {
            self.seen2[w2].fetch_or(m2, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    fn may_repeat(&self, h: u64) -> bool {
        let (b1, b2) = self.hashes(h);
        let w1 = b1 >> 6;
        let m1 = 1u64 << (b1 & 63);
        let w2 = b2 >> 6;
        let m2 = 1u64 << (b2 & 63);
        (self.seen2[w1].load(Ordering::Relaxed) & m1) != 0
            && (self.seen2[w2].load(Ordering::Relaxed) & m2) != 0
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

    if let Some(ref lp) = cfg.long_read_path {
        let long_reads = seqio::load_reads_fastx(Path::new(lp))?;
        let base = reads.data.len();
        reads.data.extend_from_slice(&long_reads.data);
        for &off in &long_reads.offsets[1..] {
            reads.offsets.push(base + off);
        }
    }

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
        let ek = cur_k + 1;
        let (unitigs, n_edges) = if let Some(ref gpu) = gpu_ctx {
            let mut edges = gpu.count_edges(cur_k, cfg.min_count)?;
            if !prev_contigs.is_empty() {
                let seed_weight = cfg.min_count.max(cfg.min_support).max(2);
                let seed_edges = count_seed_edges_typed::<Kmer>(&prev_contigs, cur_k, seed_weight);
                if !seed_edges.is_empty() {
                    edges = merge_sorted_edges_typed(edges, seed_edges);
                }
            }
            let n_edges = edges.len();
            let dbg = ShardedDbg::from_edge_vec(cur_k, edges, cfg.num_threads);
            let u = assemble_from_sharded_dbg(dbg, cfg);
            (u, n_edges)
        } else if ek <= 32 {
            run_cpu_round::<u64>(&reads, &prev_contigs, cur_k, cfg)
        } else if ek <= 64 {
            run_cpu_round::<u128>(&reads, &prev_contigs, cur_k, cfg)
        } else if ek <= 96 {
            run_cpu_round::<Kmer3>(&reads, &prev_contigs, cur_k, cfg)
        } else {
            run_cpu_round::<Kmer>(&reads, &prev_contigs, cur_k, cfg)
        };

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
            cur_k, n_edges, cfg.min_contig, n_out
        );
    }

    let contig_path = Path::new(&cfg.out_dir).join("contig.fa");
    write_contigs(
        &contig_path,
        &format!("contig-{}", cfg.maxk),
        &final_unitigs,
        cfg.min_contig,
    )?;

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
        cfg.num_threads,
    );
    let scaf_path = Path::new(&cfg.out_dir).join("scaffold.fa");
    write_scaffolds(&scaf_path, &scaffolds)?;

    Ok(())
}

fn run_cpu_round<K: KmerKey>(
    reads: &ReadLib,
    prev_contigs: &[Vec<u8>],
    cur_k: usize,
    cfg: &IdbaConfig,
) -> (Vec<AssembledUnitig>, usize) {
    let seed_weight = if prev_contigs.is_empty() {
        0
    } else {
        cfg.min_count.max(cfg.min_support).max(2)
    };
    let count_shards = count_edge_shards_typed::<K>(
        reads,
        prev_contigs,
        seed_weight,
        cur_k,
        cfg.min_count,
        cfg.num_threads,
    );
    let (dbg, n_edges) = ShardedDbg::from_count_shards(cur_k, count_shards, cfg.min_count, cfg.num_threads);
    let unitigs = assemble_from_sharded_dbg(dbg, cfg);
    (unitigs, n_edges)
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
    if ek <= 32 {
        let shards = count_edge_shards_typed::<u64>(reads, extra, 0, k, min_count, num_threads);
        drain_sorted_kmers(shards, min_count)
    } else if ek <= 64 {
        let shards = count_edge_shards_typed::<u128>(reads, extra, 0, k, min_count, num_threads);
        drain_sorted_kmers(shards, min_count)
    } else if ek <= 96 {
        let shards = count_edge_shards_typed::<Kmer3>(reads, extra, 0, k, min_count, num_threads);
        drain_sorted_kmers(shards, min_count)
    } else {
        let shards = count_edge_shards_typed::<Kmer>(reads, extra, 0, k, min_count, num_threads);
        drain_sorted_kmers(shards, min_count)
    }
}

fn drain_sorted_kmers<K: KmerKey>(shards: Vec<FlatCountTable<K>>, min_count: u32) -> Vec<(Kmer, u32)> {
    let mut out = Vec::new();
    for s in shards {
        for (k, c) in s.drain_filtered(min_count) {
            out.push((k.to_kmer(), c));
        }
    }
    out.sort_unstable_by(|a, b| a.0.cmp_words(&b.0));
    out
}

#[inline(always)]
fn shard_of_hash(h: u64) -> usize {
    ((h >> 50) as usize) & (NUM_SHARDS - 1)
}

fn count_edge_shards_typed<K: KmerKey>(
    reads: &ReadLib,
    extra: &[Vec<u8>],
    seed_weight: u32,
    k: usize,
    min_count: u32,
    num_threads: usize,
) -> Vec<FlatCountTable<K>> {
    let ek = k + 1;
    let n_reads = reads.num_reads();
    let n_threads = num_threads.clamp(1, 64);

    let use_filter = min_count >= 2 && reads.total_bases() >= 200_000;
    let filter = if use_filter {
        let f = SeenFilter::new(reads.total_bases());
        if n_threads <= 1 || n_reads < 4096 {
            for ri in 0..n_reads {
                record_read_edges::<K>(reads.read_slice(ri), ek, &f);
            }
        } else {
            let chunk = n_reads.div_ceil(n_threads);
            let f_ref = &f;
            std::thread::scope(|sc| {
                for t in 0..n_threads {
                    let start = t * chunk;
                    let end = (start + chunk).min(n_reads);
                    if start >= end {
                        continue;
                    }
                    sc.spawn(move || {
                        for ri in start..end {
                            record_read_edges::<K>(reads.read_slice(ri), ek, f_ref);
                        }
                    });
                }
            });
        }
        if seed_weight == 0 && !extra.is_empty() {
            for seq in extra {
                record_read_edges::<K>(seq, ek, &f);
            }
        }
        Some(f)
    } else {
        None
    };

    let init_cap = if use_filter { 1024 } else { 256 };
    let shards: Vec<Mutex<FlatCountTable<K>>> = (0..NUM_SHARDS)
        .map(|_| Mutex::new(FlatCountTable::with_capacity(init_cap)))
        .collect();

    if n_threads <= 1 || n_reads < 4096 {
        let mut owned: Vec<FlatCountTable<K>> = shards
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        for ri in 0..n_reads {
            insert_read_edges_direct::<K>(reads.read_slice(ri), ek, filter.as_ref(), &mut owned);
        }
        drop(filter);
        add_extra_edges::<K>(extra, seed_weight, ek, &mut owned);
        return owned;
    }

    let chunk = n_reads.div_ceil(n_threads);
    let filter_ref = filter.as_ref();
    std::thread::scope(|sc| {
        for t in 0..n_threads {
            let start = t * chunk;
            let end = (start + chunk).min(n_reads);
            if start >= end {
                continue;
            }
            let shards_ref = &shards;
            sc.spawn(move || {
                let mut bufs: Vec<Vec<K>> = (0..NUM_SHARDS)
                    .map(|_| Vec::with_capacity(1024))
                    .collect();
                for ri in start..end {
                    push_read_edges_typed::<K>(
                        reads.read_slice(ri),
                        ek,
                        filter_ref,
                        &mut bufs,
                        shards_ref,
                    );
                }
                for (si, buf) in bufs.iter_mut().enumerate() {
                    if !buf.is_empty() {
                        flush_buf_typed(&shards_ref[si], buf);
                    }
                }
            });
        }
    });
    drop(filter);

    let mut owned: Vec<FlatCountTable<K>> = shards
        .into_iter()
        .map(|m| m.into_inner().unwrap())
        .collect();
    add_extra_edges::<K>(extra, seed_weight, ek, &mut owned);
    owned
}

fn add_extra_edges<K: KmerKey>(
    extra: &[Vec<u8>],
    seed_weight: u32,
    ek: usize,
    owned: &mut [FlatCountTable<K>],
) {
    if extra.is_empty() {
        return;
    }
    if seed_weight > 0 {
        for s in extra {
            insert_seed_edges_direct::<K>(s, ek, seed_weight, owned);
        }
    } else {
        for s in extra {
            insert_read_edges_direct::<K>(s, ek, None, owned);
        }
    }
}

#[inline]
fn record_read_edges<K: KmerKey>(seq: &[u8], ek: usize, filter: &SeenFilter) {
    if seq.len() < ek {
        return;
    }
    let mut fwd = K::zero();
    let mut rc = K::zero();
    let mut valid = 0usize;
    for &b in seq {
        if b >= 4 {
            fwd = K::zero();
            rc = K::zero();
            valid = 0;
            continue;
        }
        fwd = fwd.push_right_masked(b, ek);
        rc = rc.push_left_masked(3u8 - b, ek);
        valid += 1;
        if valid >= ek {
            let (can, _) = fwd.canonical_with_rc(rc);
            filter.record(can.fast_hash());
        }
    }
}

#[inline]
fn flush_buf_typed<K: KmerKey>(shard: &Mutex<FlatCountTable<K>>, buf: &mut Vec<K>) {
    let mut tbl = shard.lock().unwrap();
    for key in buf.drain(..) {
        tbl.add_one(key);
    }
}

#[inline]
fn push_read_edges_typed<K: KmerKey>(
    seq: &[u8],
    ek: usize,
    filter: Option<&SeenFilter>,
    bufs: &mut [Vec<K>],
    shards: &[Mutex<FlatCountTable<K>>],
) {
    if seq.len() < ek {
        return;
    }
    let mut fwd = K::zero();
    let mut rc = K::zero();
    let mut valid = 0usize;
    for &b in seq {
        if b >= 4 {
            fwd = K::zero();
            rc = K::zero();
            valid = 0;
            continue;
        }
        fwd = fwd.push_right_masked(b, ek);
        rc = rc.push_left_masked(3u8 - b, ek);
        valid += 1;
        if valid >= ek {
            let (can, _) = fwd.canonical_with_rc(rc);
            let h = can.fast_hash();
            if let Some(f) = filter {
                if !f.may_repeat(h) {
                    continue;
                }
            }
            let si = shard_of_hash(h);
            let buf = &mut bufs[si];
            buf.push(can);
            if buf.len() == buf.capacity() {
                flush_buf_typed(&shards[si], buf);
            }
        }
    }
}

#[inline]
fn insert_read_edges_direct<K: KmerKey>(
    seq: &[u8],
    ek: usize,
    filter: Option<&SeenFilter>,
    shards: &mut [FlatCountTable<K>],
) {
    if seq.len() < ek {
        return;
    }
    let mut fwd = K::zero();
    let mut rc = K::zero();
    let mut valid = 0usize;
    for &b in seq {
        if b >= 4 {
            fwd = K::zero();
            rc = K::zero();
            valid = 0;
            continue;
        }
        fwd = fwd.push_right_masked(b, ek);
        rc = rc.push_left_masked(3u8 - b, ek);
        valid += 1;
        if valid >= ek {
            let (can, _) = fwd.canonical_with_rc(rc);
            let h = can.fast_hash();
            if let Some(f) = filter {
                if !f.may_repeat(h) {
                    continue;
                }
            }
            let si = shard_of_hash(h);
            shards[si].add_one(can);
        }
    }
}

#[inline]
fn insert_seed_edges_direct<K: KmerKey>(
    seq: &[u8],
    ek: usize,
    weight: u32,
    shards: &mut [FlatCountTable<K>],
) {
    if seq.len() < ek {
        return;
    }
    let mut fwd = K::zero();
    let mut rc = K::zero();
    let mut valid = 0usize;
    for &b in seq {
        if b >= 4 {
            fwd = K::zero();
            rc = K::zero();
            valid = 0;
            continue;
        }
        fwd = fwd.push_right_masked(b, ek);
        rc = rc.push_left_masked(3u8 - b, ek);
        valid += 1;
        if valid >= ek {
            let (can, _) = fwd.canonical_with_rc(rc);
            let si = shard_of_hash(can.fast_hash());
            shards[si].insert_max(can, weight);
        }
    }
}

fn count_seed_edges_typed<K: KmerKey>(seqs: &[Vec<u8>], k: usize, weight: u32) -> Vec<(K, u32)> {
    let ek = k + 1;
    let mut tbl = FlatCountTable::<K>::with_capacity(4096);
    for seq in seqs {
        if seq.len() < ek {
            continue;
        }
        let mut fwd = K::zero();
        let mut rc = K::zero();
        let mut valid = 0usize;
        for &b in seq {
            if b >= 4 {
                fwd = K::zero();
                rc = K::zero();
                valid = 0;
                continue;
            }
            fwd = fwd.push_right_masked(b, ek);
            rc = rc.push_left_masked(3u8 - b, ek);
            valid += 1;
            if valid >= ek {
                let (can, _) = fwd.canonical_with_rc(rc);
                tbl.insert_max(can, weight);
            }
        }
    }
    let mut out = tbl.drain_filtered(1);
    out.sort_unstable_by(|a, b| a.0.cmp_key(&b.0));
    out
}

fn merge_sorted_edges_typed<K: KmerKey>(a: Vec<(K, u32)>, b: Vec<(K, u32)>) -> Vec<(K, u32)> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].0.cmp_key(&b[j].0) {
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

#[derive(Clone, Copy)]
struct HalfEdge<K: KmerKey> {
    key: K,
    slot: u8,
    cnt: u32,
}

/// One L2/L3-cache-friendly shard of the canonical bidirected de Bruijn graph.
struct DbgShard<K: KmerKey> {
    keys: Vec<K>,
    edges: Vec<[u32; 8]>,
    ht: Vec<u32>,
    ht_mask: usize,
}

impl<K: KmerKey> DbgShard<K> {
    fn with_capacity(est_nodes: usize) -> Self {
        let cap = (est_nodes + est_nodes / 2).next_power_of_two().max(64);
        Self {
            keys: Vec::with_capacity(est_nodes),
            edges: Vec::with_capacity(est_nodes),
            ht: vec![EMPTY; cap],
            ht_mask: cap - 1,
        }
    }

    fn grow_ht(&mut self) {
        let new_cap = (self.ht.len() << 1).max(64);
        let new_mask = new_cap - 1;
        let mut new_ht = vec![EMPTY; new_cap];
        for (i, &key) in self.keys.iter().enumerate() {
            let mut slot = (key.fast_hash() as usize) & new_mask;
            while new_ht[slot] != EMPTY {
                slot = (slot + 1) & new_mask;
            }
            new_ht[slot] = i as u32;
        }
        self.ht = new_ht;
        self.ht_mask = new_mask;
    }

    #[inline(always)]
    fn add_half_edge(&mut self, he: HalfEdge<K>) {
        if self.keys.len() * 10 >= self.ht.len() * 7 {
            self.grow_ht();
        }
        let mut slot = (he.key.fast_hash() as usize) & self.ht_mask;
        loop {
            let idx = self.ht[slot];
            if idx == EMPTY {
                let new_id = self.keys.len() as u32;
                let mut e = [0u32; 8];
                e[he.slot as usize] = he.cnt;
                self.keys.push(he.key);
                self.edges.push(e);
                self.ht[slot] = new_id;
                return;
            }
            if self.keys[idx as usize] == he.key {
                let es = &mut self.edges[idx as usize][he.slot as usize];
                *es = es.saturating_add(he.cnt);
                return;
            }
            slot = (slot + 1) & self.ht_mask;
        }
    }

    /// Deterministically sorts keys within the shard and rebuilds its compact hash table
    /// so `1t` and `Nt` produce identical graph traversal order.
    fn canonicalize_order(&mut self) {
        let n = self.keys.len();
        if n <= 1 {
            return;
        }
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_unstable_by(|&a, &b| self.keys[a as usize].cmp_key(&self.keys[b as usize]));
        let mut new_keys = Vec::with_capacity(n);
        let mut new_edges = Vec::with_capacity(n);
        for idx in order {
            new_keys.push(self.keys[idx as usize]);
            new_edges.push(self.edges[idx as usize]);
        }
        self.keys = new_keys;
        self.edges = new_edges;

        let new_cap = (n + n / 2).next_power_of_two().max(64);
        let new_mask = new_cap - 1;
        let mut new_ht = vec![EMPTY; new_cap];
        for (i, &key) in self.keys.iter().enumerate() {
            let mut slot = (key.fast_hash() as usize) & new_mask;
            while new_ht[slot] != EMPTY {
                slot = (slot + 1) & new_mask;
            }
            new_ht[slot] = i as u32;
        }
        self.ht = new_ht;
        self.ht_mask = new_mask;
    }

    #[inline(always)]
    fn find(&self, key: K, h: u64) -> Option<u32> {
        let mut slot = (h as usize) & self.ht_mask;
        loop {
            let idx = self.ht[slot];
            if idx == EMPTY {
                return None;
            }
            if self.keys[idx as usize] == key {
                return Some(idx);
            }
            slot = (slot + 1) & self.ht_mask;
        }
    }
}

/// Parallel 64-shard canonical bidirected de Bruijn graph (each shard fits in L2/L3 cache).
struct ShardedDbg<K: KmerKey> {
    k: usize,
    shards: Vec<DbgShard<K>>,
}

#[inline(always)]
fn flush_he_buf<K: KmerKey>(shard: &Mutex<DbgShard<K>>, buf: &mut Vec<HalfEdge<K>>) {
    let mut s = shard.lock().unwrap();
    for he in buf.drain(..) {
        s.add_half_edge(he);
    }
}

impl<K: KmerKey> ShardedDbg<K> {
    fn from_count_shards(
        k: usize,
        count_shards: Vec<FlatCountTable<K>>,
        min_count: u32,
        num_threads: usize,
    ) -> (Self, usize) {
        let est_total: usize = count_shards.iter().map(|s| s.len).sum();
        let est_per_shard = (est_total / NUM_SHARDS).max(64);
        let dbg_shards: Vec<Mutex<DbgShard<K>>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(DbgShard::with_capacity(est_per_shard)))
            .collect();
        let n_edges = AtomicUsize::new(0);
        let n_threads = num_threads.clamp(1, 64);

        if n_threads <= 1 {
            let mut owned: Vec<DbgShard<K>> = dbg_shards
                .into_iter()
                .map(|m| m.into_inner().unwrap())
                .collect();
            let mut total_e = 0usize;
            for cs in count_shards {
                for (can, cnt) in cs.keys.into_iter().zip(cs.counts.into_iter()) {
                    if cnt == 0 || cnt < min_count {
                        continue;
                    }
                    total_e += 1;
                    let rc_edge = can.revcomp(k + 1);
                    let u_raw = can.edge_prefix();
                    let u_rc = rc_edge.edge_suffix(k);
                    let (u_can, u_fwd) = u_raw.canonical_with_rc(u_rc);
                    let u_base = can.last_base();
                    let usi = shard_of_hash(u_can.fast_hash());
                    owned[usi].add_half_edge(HalfEdge { key: u_can, slot: (if u_fwd { 0 } else { 4 }) + u_base, cnt });
                    if u_raw == u_rc {
                        owned[usi].add_half_edge(HalfEdge { key: u_can, slot: (if u_fwd { 4 } else { 0 }) + u_base, cnt });
                    }

                    if rc_edge != can {
                        let v_raw = can.edge_suffix(k);
                        let v_rc = rc_edge.edge_prefix();
                        let (v_can, v_fwd) = v_raw.canonical_with_rc(v_rc);
                        let v_base = revcomp_base(can.first_base(k + 1));
                        let vsi = shard_of_hash(v_can.fast_hash());
                        owned[vsi].add_half_edge(HalfEdge { key: v_can, slot: (if !v_fwd { 0 } else { 4 }) + v_base, cnt });
                        if v_raw == v_rc {
                            owned[vsi].add_half_edge(HalfEdge { key: v_can, slot: (if !v_fwd { 4 } else { 0 }) + v_base, cnt });
                        }
                    }
                }
            }
            for s in &mut owned {
                s.canonicalize_order();
            }
            return (Self { k, shards: owned }, total_e);
        }

        let n_groups = n_threads.min(count_shards.len().max(1));
        let per = count_shards.len().div_ceil(n_groups);
        let mut iter = count_shards.into_iter();
        let mut groups: Vec<Vec<FlatCountTable<K>>> = Vec::with_capacity(n_groups);
        for _ in 0..n_groups {
            let g: Vec<FlatCountTable<K>> = iter.by_ref().take(per).collect();
            if !g.is_empty() {
                groups.push(g);
            }
        }

        std::thread::scope(|sc| {
            let dbg_ref = &dbg_shards;
            let n_edges_ref = &n_edges;
            for g in groups {
                sc.spawn(move || {
                    let mut bufs: Vec<Vec<HalfEdge<K>>> = (0..NUM_SHARDS)
                        .map(|_| Vec::with_capacity(512))
                        .collect();
                    let mut local_e = 0usize;
                    for cs in g {
                        for (can, cnt) in cs.keys.into_iter().zip(cs.counts.into_iter()) {
                            if cnt == 0 || cnt < min_count {
                                continue;
                            }
                            local_e += 1;
                            let rc_edge = can.revcomp(k + 1);
                            let u_raw = can.edge_prefix();
                            let u_rc = rc_edge.edge_suffix(k);
                            let (u_can, u_fwd) = u_raw.canonical_with_rc(u_rc);
                            let u_base = can.last_base();
                            let usi = shard_of_hash(u_can.fast_hash());
                            bufs[usi].push(HalfEdge { key: u_can, slot: (if u_fwd { 0 } else { 4 }) + u_base, cnt });
                            if bufs[usi].len() == bufs[usi].capacity() {
                                flush_he_buf(&dbg_ref[usi], &mut bufs[usi]);
                            }
                            if u_raw == u_rc {
                                bufs[usi].push(HalfEdge { key: u_can, slot: (if u_fwd { 4 } else { 0 }) + u_base, cnt });
                                if bufs[usi].len() == bufs[usi].capacity() {
                                    flush_he_buf(&dbg_ref[usi], &mut bufs[usi]);
                                }
                            }

                            if rc_edge != can {
                                let v_raw = can.edge_suffix(k);
                                let v_rc = rc_edge.edge_prefix();
                                let (v_can, v_fwd) = v_raw.canonical_with_rc(v_rc);
                                let v_base = revcomp_base(can.first_base(k + 1));
                                let vsi = shard_of_hash(v_can.fast_hash());
                                bufs[vsi].push(HalfEdge { key: v_can, slot: (if !v_fwd { 0 } else { 4 }) + v_base, cnt });
                                if bufs[vsi].len() == bufs[vsi].capacity() {
                                    flush_he_buf(&dbg_ref[vsi], &mut bufs[vsi]);
                                }
                                if v_raw == v_rc {
                                    bufs[vsi].push(HalfEdge { key: v_can, slot: (if !v_fwd { 4 } else { 0 }) + v_base, cnt });
                                    if bufs[vsi].len() == bufs[vsi].capacity() {
                                        flush_he_buf(&dbg_ref[vsi], &mut bufs[vsi]);
                                    }
                                }
                            }
                        }
                    }
                    for (si, buf) in bufs.iter_mut().enumerate() {
                        if !buf.is_empty() {
                            flush_he_buf(&dbg_ref[si], buf);
                        }
                    }
                    n_edges_ref.fetch_add(local_e, Ordering::Relaxed);
                });
            }
        });

        let mut owned: Vec<DbgShard<K>> = dbg_shards
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();

        // Canonicalize each shard in parallel so 1t == Nt bit-for-bit.
        let chunk = owned.len().div_ceil(n_threads);
        std::thread::scope(|sc| {
            for slice in owned.chunks_mut(chunk) {
                sc.spawn(move || {
                    for s in slice {
                        s.canonicalize_order();
                    }
                });
            }
        });

        (Self { k, shards: owned }, n_edges.load(Ordering::Relaxed))
    }

    fn from_edge_vec(k: usize, edges_in: Vec<(K, u32)>, num_threads: usize) -> Self {
        let est_per_shard = (edges_in.len() / NUM_SHARDS).max(64);
        let mut owned: Vec<DbgShard<K>> = (0..NUM_SHARDS)
            .map(|_| DbgShard::with_capacity(est_per_shard))
            .collect();
        for (can, cnt) in edges_in {
            if cnt == 0 {
                continue;
            }
            let rc_edge = can.revcomp(k + 1);
            let u_raw = can.edge_prefix();
            let u_rc = rc_edge.edge_suffix(k);
            let (u_can, u_fwd) = u_raw.canonical_with_rc(u_rc);
            let u_base = can.last_base();
            let usi = shard_of_hash(u_can.fast_hash());
            owned[usi].add_half_edge(HalfEdge { key: u_can, slot: (if u_fwd { 0 } else { 4 }) + u_base, cnt });
            if u_raw == u_rc {
                owned[usi].add_half_edge(HalfEdge { key: u_can, slot: (if u_fwd { 4 } else { 0 }) + u_base, cnt });
            }
            if rc_edge != can {
                let v_raw = can.edge_suffix(k);
                let v_rc = rc_edge.edge_prefix();
                let (v_can, v_fwd) = v_raw.canonical_with_rc(v_rc);
                let v_base = revcomp_base(can.first_base(k + 1));
                let vsi = shard_of_hash(v_can.fast_hash());
                owned[vsi].add_half_edge(HalfEdge { key: v_can, slot: (if !v_fwd { 0 } else { 4 }) + v_base, cnt });
                if v_raw == v_rc {
                    owned[vsi].add_half_edge(HalfEdge { key: v_can, slot: (if !v_fwd { 4 } else { 0 }) + v_base, cnt });
                }
            }
        }
        let n_threads = num_threads.clamp(1, 64);
        let chunk = owned.len().div_ceil(n_threads);
        std::thread::scope(|sc| {
            for slice in owned.chunks_mut(chunk) {
                sc.spawn(move || {
                    for s in slice {
                        s.canonicalize_order();
                    }
                });
            }
        });
        Self { k, shards: owned }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.shards.iter().all(|s| s.keys.is_empty())
    }

    #[inline(always)]
    fn find(&self, key: K) -> Option<(usize, usize)> {
        let h = key.fast_hash();
        let si = shard_of_hash(h);
        self.shards[si].find(key, h).map(|li| (si, li as usize))
    }

    #[inline(always)]
    fn deg(&self, si: usize, li: usize, fwd: bool) -> u8 {
        let e = &self.shards[si].edges[li];
        let off = if fwd { 0 } else { 4 };
        ((e[off] > 0) as u8)
            + ((e[off + 1] > 0) as u8)
            + ((e[off + 2] > 0) as u8)
            + ((e[off + 3] > 0) as u8)
    }

    #[inline(always)]
    fn first_base(&self, si: usize, li: usize, fwd: bool) -> (u8, u32) {
        let e = &self.shards[si].edges[li];
        let off = if fwd { 0 } else { 4 };
        for b in 0..4usize {
            let c = e[off + b];
            if c > 0 {
                return (b as u8, c);
            }
        }
        (0, 0)
    }

    #[inline(always)]
    fn step(&self, si: usize, li: usize, fwd: bool, b: u8) -> (K, bool, u8) {
        let raw = if fwd {
            self.shards[si].keys[li]
        } else {
            self.shards[si].keys[li].revcomp(self.k)
        };
        let first_b = raw.first_base(self.k);
        let next_raw = raw.push_right_masked(b, self.k);
        let (nkey, nfwd) = next_raw.canonical(self.k);
        (nkey, nfwd, revcomp_base(first_b))
    }

    #[inline]
    fn clear_edge_sym(&mut self, si: usize, li: usize, fwd: bool, b: u8) {
        let off = (if fwd { 0 } else { 4 }) + (b as usize);
        if self.shards[si].edges[li][off] == 0 {
            return;
        }
        self.shards[si].edges[li][off] = 0;
        let cur_k = self.shards[si].keys[li];
        if cur_k == cur_k.revcomp(self.k) {
            let other_off = (if fwd { 4 } else { 0 }) + (b as usize);
            self.shards[si].edges[li][other_off] = 0;
        }
        let (nkey, nfwd, back_b) = self.step(si, li, fwd, b);
        if let Some((nsi, nli)) = self.find(nkey) {
            let noff = (if !nfwd { 0 } else { 4 }) + (back_b as usize);
            self.shards[nsi].edges[nli][noff] = 0;
            if nkey == nkey.revcomp(self.k) {
                let other_noff = (if !nfwd { 4 } else { 0 }) + (back_b as usize);
                self.shards[nsi].edges[nli][other_noff] = 0;
            }
        }
    }

    fn prune_relative_coverage(&mut self, min_count: u32) -> bool {
        let mut to_remove: Vec<(usize, usize, bool, u8)> = Vec::new();
        for (si, shard) in self.shards.iter().enumerate() {
            for (li, &e) in shard.edges.iter().enumerate() {
                for fwd in [true, false] {
                    let off = if fwd { 0 } else { 4 };
                    let c0 = e[off];
                    let c1 = e[off + 1];
                    let c2 = e[off + 2];
                    let c3 = e[off + 3];
                    let deg = (c0 > 0) as u8 + (c1 > 0) as u8 + (c2 > 0) as u8 + (c3 > 0) as u8;
                    if deg < 2 {
                        continue;
                    }
                    let max_c = c0.max(c1).max(c2).max(c3);
                    if max_c < 8 {
                        continue;
                    }
                    let thresh = (max_c / 8).max(min_count);
                    for b in 0..4u8 {
                        let c = e[off + b as usize];
                        if c > 0 && c < thresh && c <= 16 {
                            to_remove.push((si, li, fwd, b));
                        }
                    }
                }
            }
        }
        if to_remove.is_empty() {
            return false;
        }
        for (si, li, fwd, b) in to_remove {
            self.clear_edge_sym(si, li, fwd, b);
        }
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UEdge {
    to: u32,
    to_fwd: bool,
    cnt: u32,
}

#[derive(Clone)]
struct UNode {
    seq: Vec<u8>,
    cov_sum: u64,
    edge_cnt: u64,
    alive: bool,
    fwd_out: Vec<UEdge>,
    rev_out: Vec<UEdge>,
}

impl UNode {
    #[inline(always)]
    fn kmer_len(&self, k: usize) -> usize {
        self.seq.len().saturating_sub(k - 1)
    }

    #[inline(always)]
    fn mean_cov(&self) -> f64 {
        if self.edge_cnt == 0 {
            0.0
        } else {
            self.cov_sum as f64 / self.edge_cnt as f64
        }
    }

    #[inline(always)]
    fn out_edges(&self, fwd: bool) -> &[UEdge] {
        if fwd { &self.fwd_out } else { &self.rev_out }
    }

    #[inline(always)]
    fn out_edges_mut(&mut self, fwd: bool) -> &mut Vec<UEdge> {
        if fwd { &mut self.fwd_out } else { &mut self.rev_out }
    }
}

struct UnitigGraph {
    k: usize,
    nodes: Vec<UNode>,
}

impl UnitigGraph {
    fn from_sharded_dbg<K: KmerKey>(dbg: &ShardedDbg<K>) -> Self {
        let k = dbg.k;
        let mut node_of: Vec<Vec<u32>> = dbg
            .shards
            .iter()
            .map(|s| vec![EMPTY; s.keys.len()])
            .collect();
        let mut node_fwd: Vec<Vec<bool>> = dbg
            .shards
            .iter()
            .map(|s| vec![true; s.keys.len()])
            .collect();
        let mut nodes: Vec<UNode> = Vec::new();

        // Pass 1: start maximal linear unitigs from non-(1,1) boundary k-mers.
        for start_si in 0..NUM_SHARDS {
            let slen = dbg.shards[start_si].keys.len();
            for start_li in 0..slen {
                if node_of[start_si][start_li] != EMPTY {
                    continue;
                }
                let in_d = dbg.deg(start_si, start_li, false);
                let out_d = dbg.deg(start_si, start_li, true);
                if (in_d == 1 && out_d == 1) || (in_d == 0 && out_d == 0) {
                    continue;
                }

                let uid = nodes.len() as u32;
                let mut kmer_seq: Vec<(usize, usize, bool, u32)> = vec![(start_si, start_li, true, 0)];
                node_of[start_si][start_li] = uid;
                node_fwd[start_si][start_li] = true;

                if out_d == 1 {
                    let mut csi = start_si;
                    let mut cli = start_li;
                    let mut cf = true;
                    let mut raw = dbg.shards[csi].keys[cli];
                    let mut raw_rc = raw.revcomp(k);
                    loop {
                        let (b, ecnt) = dbg.first_base(csi, cli, cf);
                        raw = raw.push_right_masked(b, k);
                        raw_rc = raw_rc.push_left_masked(3u8 - b, k);
                        let (nkey, nf) = raw.canonical_with_rc(raw_rc);
                        let Some((nsi, nli)) = dbg.find(nkey) else { break };
                        if node_of[nsi][nli] != EMPTY || dbg.deg(nsi, nli, !nf) != 1 {
                            break;
                        }
                        node_of[nsi][nli] = uid;
                        node_fwd[nsi][nli] = nf;
                        kmer_seq.push((nsi, nli, nf, ecnt));
                        csi = nsi;
                        cli = nli;
                        cf = nf;
                        if dbg.deg(csi, cli, cf) != 1 {
                            break;
                        }
                    }
                }

                let mut prefix: Vec<(usize, usize, bool, u32)> = Vec::new();
                if in_d == 1 {
                    let mut csi = start_si;
                    let mut cli = start_li;
                    let mut cf = false;
                    let mut raw_rc = dbg.shards[csi].keys[cli];
                    let mut raw = raw_rc.revcomp(k);
                    loop {
                        let (b, ecnt) = dbg.first_base(csi, cli, cf);
                        raw = raw.push_right_masked(b, k);
                        raw_rc = raw_rc.push_left_masked(3u8 - b, k);
                        let (nkey, nf) = raw.canonical_with_rc(raw_rc);
                        let Some((nsi, nli)) = dbg.find(nkey) else { break };
                        if node_of[nsi][nli] != EMPTY || dbg.deg(nsi, nli, !nf) != 1 {
                            break;
                        }
                        node_of[nsi][nli] = uid;
                        node_fwd[nsi][nli] = !nf;
                        prefix.push((nsi, nli, !nf, ecnt));
                        csi = nsi;
                        cli = nli;
                        cf = nf;
                        if dbg.deg(csi, cli, cf) != 1 {
                            break;
                        }
                    }
                }

                let mut full: Vec<(usize, usize, bool, u32)> =
                    Vec::with_capacity(prefix.len() + kmer_seq.len());
                for item in prefix.into_iter().rev() {
                    full.push(item);
                }
                full.extend_from_slice(&kmer_seq);

                let (fsi, fli, ff, _) = full[0];
                let first_km = if ff {
                    dbg.shards[fsi].keys[fli]
                } else {
                    dbg.shards[fsi].keys[fli].revcomp(k)
                };
                let mut seq = first_km.to_2bit_vec(k);
                seq.reserve(full.len() - 1);
                let mut cov_sum = 0u64;
                let mut edge_cnt = 0u64;
                for &(ksi, kli, kf, ecnt) in &full[1..] {
                    let km = if kf {
                        dbg.shards[ksi].keys[kli]
                    } else {
                        dbg.shards[ksi].keys[kli].revcomp(k)
                    };
                    seq.push(km.last_base());
                    if ecnt > 0 {
                        cov_sum += ecnt as u64;
                        edge_cnt += 1;
                    }
                }
                if full.len() > 1 && full[0].3 > 0 {
                    cov_sum += full[0].3 as u64;
                    edge_cnt += 1;
                }
                nodes.push(UNode {
                    seq,
                    cov_sum,
                    edge_cnt,
                    alive: true,
                    fwd_out: Vec::new(),
                    rev_out: Vec::new(),
                });
            }
        }

        // Pass 2: isolated cycles.
        for start_si in 0..NUM_SHARDS {
            let slen = dbg.shards[start_si].keys.len();
            for start_li in 0..slen {
                if node_of[start_si][start_li] != EMPTY {
                    continue;
                }
                if dbg.deg(start_si, start_li, false) == 0 && dbg.deg(start_si, start_li, true) == 0 {
                    continue;
                }
                let uid = nodes.len() as u32;
                let mut full: Vec<(usize, usize, bool, u32)> = Vec::new();
                let mut csi = start_si;
                let mut cli = start_li;
                let mut cf = true;
                let mut prev_ecnt = 0u32;
                let mut closing_edge: Option<(u8, u32)> = None;
                loop {
                    if node_of[csi][cli] != EMPTY {
                        break;
                    }
                    node_of[csi][cli] = uid;
                    node_fwd[csi][cli] = cf;
                    full.push((csi, cli, cf, prev_ecnt));
                    if dbg.deg(csi, cli, cf) != 1 {
                        break;
                    }
                    let (b, ecnt) = dbg.first_base(csi, cli, cf);
                    let (nkey, nf, _) = dbg.step(csi, cli, cf, b);
                    let Some((nsi, nli)) = dbg.find(nkey) else { break };
                    if node_of[nsi][nli] == uid {
                        closing_edge = Some((b, ecnt));
                        break;
                    }
                    csi = nsi;
                    cli = nli;
                    cf = nf;
                    prev_ecnt = ecnt;
                }
                if full.is_empty() {
                    continue;
                }
                let (fsi, fli, ff, _) = full[0];
                let first_km = if ff {
                    dbg.shards[fsi].keys[fli]
                } else {
                    dbg.shards[fsi].keys[fli].revcomp(k)
                };
                let mut seq = first_km.to_2bit_vec(k);
                seq.reserve(full.len());
                let mut cov_sum = 0u64;
                let mut edge_cnt = 0u64;
                for &(ksi, kli, kf, ecnt) in &full[1..] {
                    let km = if kf {
                        dbg.shards[ksi].keys[kli]
                    } else {
                        dbg.shards[ksi].keys[kli].revcomp(k)
                    };
                    seq.push(km.last_base());
                    cov_sum += ecnt as u64;
                    edge_cnt += 1;
                }
                if let Some((cb, ecnt)) = closing_edge {
                    seq.push(cb);
                    cov_sum += ecnt as u64;
                    edge_cnt += 1;
                }
                nodes.push(UNode {
                    seq,
                    cov_sum,
                    edge_cnt,
                    alive: true,
                    fwd_out: Vec::new(),
                    rev_out: Vec::new(),
                });
            }
        }

        // Wire symmetric bidirected adjacency edges between UNodes.
        let end_kmer = |seq: &[u8], at_3p: bool| -> (K, bool) {
            let slice = if at_3p { &seq[seq.len() - k..] } else { &seq[..k] };
            let mut fwd = K::zero();
            let mut rc = K::zero();
            for &b in slice {
                fwd = fwd.push_right_masked(b, k);
                rc = rc.push_left_masked(3u8 - b, k);
            }
            fwd.canonical_with_rc(rc)
        };

        for uid in 0..nodes.len() {
            let (end_k_fwd, end_f_fwd) = end_kmer(&nodes[uid].seq, true);
            let (end_k_rev, end_f_rev) = end_kmer(&nodes[uid].seq, false);

            for (at_fwd, ek, ef) in [(true, end_k_fwd, end_f_fwd), (false, end_k_rev, !end_f_rev)] {
                let Some((ksi, kli)) = dbg.find(ek) else { continue };
                let e_arr = dbg.shards[ksi].edges[kli];
                let off = if ef { 0 } else { 4 };
                for b in 0..4u8 {
                    let cnt = e_arr[off + b as usize];
                    if cnt == 0 {
                        continue;
                    }
                    let (nkey, nf, _) = dbg.step(ksi, kli, ef, b);
                    let Some((nsi, nli)) = dbg.find(nkey) else { continue };
                    let to = node_of[nsi][nli];
                    if to == EMPTY {
                        continue;
                    }
                    let to_fwd = node_fwd[nsi][nli] == nf;
                    let edge = UEdge { to, to_fwd, cnt };
                    let list = nodes[uid].out_edges_mut(at_fwd);
                    if let Some(ex) = list.iter_mut().find(|x| x.to == to && x.to_fwd == to_fwd) {
                        if cnt > ex.cnt {
                            ex.cnt = cnt;
                        }
                    } else {
                        list.push(edge);
                    }
                }
            }
        }

        for nd in &mut nodes {
            nd.fwd_out.sort_by_key(|e| (e.to, e.to_fwd));
            nd.rev_out.sort_by_key(|e| (e.to, e.to_fwd));
            if nd.edge_cnt == 0 {
                let max_e = nd
                    .fwd_out
                    .iter()
                    .chain(nd.rev_out.iter())
                    .map(|e| e.cnt as u64)
                    .max()
                    .unwrap_or(1);
                nd.cov_sum = max_e;
                nd.edge_cnt = 1;
            }
        }

        Self { k, nodes }
    }

    #[inline]
    fn is_palindromic_node(&self, id: u32) -> bool {
        let s = &self.nodes[id as usize].seq;
        let len = s.len();
        if len == 0 || (len & 1) != 0 {
            return false;
        }
        for i in 0..len / 2 {
            if s[i] != (3u8 - s[len - 1 - i]) {
                return false;
            }
        }
        true
    }

    #[inline]
    fn remove_edge_sym(&mut self, from: u32, from_fwd: bool, target_to: u32, target_fwd: bool) {
        self.nodes[from as usize]
            .out_edges_mut(from_fwd)
            .retain(|e| !(e.to == target_to && e.to_fwd == target_fwd));
        if self.is_palindromic_node(from) {
            self.nodes[from as usize]
                .out_edges_mut(!from_fwd)
                .retain(|e| !(e.to == target_to && e.to_fwd == target_fwd));
        }
        self.nodes[target_to as usize]
            .out_edges_mut(!target_fwd)
            .retain(|e| !(e.to == from && e.to_fwd == !from_fwd));
        if self.is_palindromic_node(target_to) {
            self.nodes[target_to as usize]
                .out_edges_mut(target_fwd)
                .retain(|e| !(e.to == from && e.to_fwd == !from_fwd));
        }
    }

    fn delete_node(&mut self, id: u32) {
        if !self.nodes[id as usize].alive {
            return;
        }
        self.nodes[id as usize].alive = false;
        let fwd_list = std::mem::take(&mut self.nodes[id as usize].fwd_out);
        let rev_list = std::mem::take(&mut self.nodes[id as usize].rev_out);
        for e in fwd_list.into_iter().chain(rev_list.into_iter()) {
            let nb = &mut self.nodes[e.to as usize];
            nb.fwd_out.retain(|x| x.to != id);
            nb.rev_out.retain(|x| x.to != id);
        }
    }

    fn concatenate(&mut self) -> usize {
        let k = self.k;
        let mut merges = 0usize;
        let n = self.nodes.len();
        for u in 0..n {
            if !self.nodes[u].alive {
                continue;
            }
            for u_fwd in [true, false] {
                loop {
                    if !self.nodes[u].alive {
                        break;
                    }
                    let outs = self.nodes[u].out_edges(u_fwd);
                    if outs.len() != 1 {
                        break;
                    }
                    let edge = outs[0];
                    let v = edge.to as usize;
                    let v_fwd = edge.to_fwd;
                    if v == u || !self.nodes[v].alive {
                        break;
                    }
                    let v_in = self.nodes[v].out_edges(!v_fwd);
                    if v_in.len() != 1 || v_in[0].to != u as u32 || v_in[0].to_fwd != !u_fwd {
                        break;
                    }

                    let v_out = std::mem::take(&mut self.nodes[v].fwd_out);
                    let v_rev = std::mem::take(&mut self.nodes[v].rev_out);
                    let v_new_out = if v_fwd { v_out } else { v_rev };
                    let v_seq = std::mem::take(&mut self.nodes[v].seq);
                    let v_cov = self.nodes[v].cov_sum;
                    let v_ec = self.nodes[v].edge_cnt;
                    self.nodes[v].alive = false;

                    let v_oriented: Vec<u8> = if v_fwd {
                        v_seq
                    } else {
                        simd::revcomp_2bit(&v_seq)
                    };
                    if v_oriented.len() < k {
                        break;
                    }
                    let tail = &v_oriented[k - 1..];

                    if u_fwd {
                        self.nodes[u].seq.extend_from_slice(tail);
                    } else {
                        let mut pre = simd::revcomp_2bit(tail);
                        pre.extend_from_slice(&self.nodes[u].seq);
                        self.nodes[u].seq = pre;
                    }
                    self.nodes[u].cov_sum += v_cov + edge.cnt as u64;
                    self.nodes[u].edge_cnt += v_ec + 1;

                    self.nodes[u].out_edges_mut(u_fwd).clear();
                    for e2 in &v_new_out {
                        let mut target = *e2;
                        if target.to == v as u32 {
                            target.to = u as u32;
                            target.to_fwd = if target.to_fwd == v_fwd { u_fwd } else { !u_fwd };
                        } else {
                            let adj = self.nodes[target.to as usize].out_edges_mut(!target.to_fwd);
                            for ae in adj.iter_mut() {
                                if ae.to == v as u32 && ae.to_fwd == !v_fwd {
                                    ae.to = u as u32;
                                    ae.to_fwd = !u_fwd;
                                }
                            }
                            adj.sort_by_key(|e| (e.to, e.to_fwd));
                            adj.dedup_by_key(|e| (e.to, e.to_fwd));
                        }
                        let ulist = self.nodes[u].out_edges_mut(u_fwd);
                        if !ulist.iter().any(|x| x.to == target.to && x.to_fwd == target.to_fwd) {
                            ulist.push(target);
                        }
                    }
                    self.nodes[u]
                        .out_edges_mut(u_fwd)
                        .sort_by_key(|e| (e.to, e.to_fwd));
                    merges += 1;
                }
            }
        }
        merges
    }

    fn prune_relative_coverage(&mut self, min_count: u32) -> bool {
        let mut to_remove: Vec<(u32, bool, u32, bool)> = Vec::new();
        for u in 0..self.nodes.len() {
            if !self.nodes[u].alive {
                continue;
            }
            for u_fwd in [true, false] {
                let outs = self.nodes[u].out_edges(u_fwd);
                if outs.len() < 2 {
                    continue;
                }
                let max_c = outs.iter().map(|e| e.cnt).max().unwrap_or(0);
                if max_c < 8 {
                    continue;
                }
                let thresh = (max_c / 8).max(min_count);
                for e in outs {
                    let c = e.cnt;
                    if c > 0 && c < thresh && c <= 16 {
                        to_remove.push((u as u32, u_fwd, e.to, e.to_fwd));
                    }
                }
            }
        }
        if to_remove.is_empty() {
            return false;
        }
        for (u, uf, t, tf) in to_remove {
            self.remove_edge_sym(u, uf, t, tf);
        }
        true
    }

    fn clip_tips(&mut self, max_tip_len: usize, min_count: u32) -> bool {
        let mut to_del: Vec<u32> = Vec::new();
        for u in 0..self.nodes.len() {
            let nd = &self.nodes[u];
            if !nd.alive || nd.kmer_len(self.k) > max_tip_len {
                continue;
            }
            let f_deg = nd.fwd_out.len();
            let r_deg = nd.rev_out.len();
            let attach = if f_deg == 0 && r_deg == 1 {
                Some(nd.rev_out[0])
            } else if r_deg == 0 && f_deg == 1 {
                Some(nd.fwd_out[0])
            } else {
                None
            };
            let Some(edge) = attach else { continue };
            let parent = &self.nodes[edge.to as usize];
            if !parent.alive {
                continue;
            }
            let siblings = parent.out_edges(!edge.to_fwd);
            if siblings.len() < 2 {
                continue;
            }
            let max_out = siblings.iter().map(|e| e.cnt as f64).fold(0.0f64, f64::max);
            let avg_c = nd.mean_cov().min(edge.cnt as f64);
            if avg_c <= (min_count as f64 * 2.5) || avg_c < (max_out * 0.25) {
                to_del.push(u as u32);
            }
        }
        if to_del.is_empty() {
            return false;
        }
        for id in to_del {
            self.delete_node(id);
        }
        true
    }

    fn merge_bubbles(&mut self, max_len: usize, similar: f64) -> bool {
        let mut changed = false;
        for f in 0..self.nodes.len() {
            if !self.nodes[f].alive {
                continue;
            }
            for f_fwd in [true, false] {
                let outs = self.nodes[f].out_edges(f_fwd).to_vec();
                if outs.len() < 2 {
                    continue;
                }
                for i in 0..outs.len() {
                    let a_e = outs[i];
                    if !self.nodes[a_e.to as usize].alive {
                        continue;
                    }
                    if self.nodes[a_e.to as usize].kmer_len(self.k) > max_len {
                        continue;
                    }
                    let a_in = self.nodes[a_e.to as usize].out_edges(!a_e.to_fwd);
                    let a_next = self.nodes[a_e.to as usize].out_edges(a_e.to_fwd);
                    if a_in.len() != 1 || a_next.len() != 1 {
                        continue;
                    }
                    let target = (a_next[0].to, a_next[0].to_fwd);

                    for j in (i + 1)..outs.len() {
                        let b_e = outs[j];
                        if b_e.to == a_e.to || !self.nodes[b_e.to as usize].alive {
                            continue;
                        }
                        if self.nodes[b_e.to as usize].kmer_len(self.k) > max_len {
                            continue;
                        }
                        let b_in = self.nodes[b_e.to as usize].out_edges(!b_e.to_fwd);
                        let b_next = self.nodes[b_e.to as usize].out_edges(b_e.to_fwd);
                        if b_in.len() != 1
                            || b_next.len() != 1
                            || (b_next[0].to, b_next[0].to_fwd) != target
                        {
                            continue;
                        }

                        let sa = &self.nodes[a_e.to as usize].seq;
                        let sb = &self.nodes[b_e.to as usize].seq;
                        let min_l = sa.len().min(sb.len());
                        let max_l = sa.len().max(sb.len());
                        if max_l == 0 || (min_l as f64) / (max_l as f64) < similar {
                            continue;
                        }
                        let mut matches = 0usize;
                        for p in 0..min_l {
                            let ba = if a_e.to_fwd {
                                sa[p]
                            } else {
                                revcomp_base(sa[sa.len() - 1 - p])
                            };
                            let bb = if b_e.to_fwd {
                                sb[p]
                            } else {
                                revcomp_base(sb[sb.len() - 1 - p])
                            };
                            if ba == bb {
                                matches += 1;
                            }
                        }
                        if (matches as f64) / (max_l as f64) < similar {
                            continue;
                        }
                        let ca = self.nodes[a_e.to as usize].mean_cov();
                        let cb = self.nodes[b_e.to as usize].mean_cov();
                        let lose = if ca < cb || (ca == cb && sa > sb) {
                            a_e.to
                        } else {
                            b_e.to
                        };
                        self.delete_node(lose);
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    fn into_canonical_unitigs(self) -> Vec<AssembledUnitig> {
        let mut out: Vec<AssembledUnitig> = self
            .nodes
            .into_iter()
            .filter(|n| n.alive)
            .map(|n| {
                let rc = simd::revcomp_2bit(&n.seq);
                let can = if n.seq <= rc { n.seq } else { rc };
                AssembledUnitig {
                    seq: can,
                    cov_sum: n.cov_sum,
                }
            })
            .collect();
        out.sort_unstable_by(|a, b| b.seq.len().cmp(&a.seq.len()).then_with(|| a.seq.cmp(&b.seq)));
        out.dedup_by(|a, b| a.seq == b.seq);
        out
    }
}

fn assemble_from_sharded_dbg<K: KmerKey>(
    mut dbg: ShardedDbg<K>,
    cfg: &IdbaConfig,
) -> Vec<AssembledUnitig> {
    if dbg.is_empty() {
        return Vec::new();
    }
    let k = dbg.k;
    if !cfg.no_coverage {
        dbg.prune_relative_coverage(cfg.min_count);
    }
    let mut ug = UnitigGraph::from_sharded_dbg(&dbg);
    drop(dbg);

    let tip_len = (2 * k + 10).max(100);
    for _pass in 0..8 {
        let mut changed = false;
        if !cfg.no_coverage {
            changed |= ug.prune_relative_coverage(cfg.min_count);
        }
        changed |= ug.clip_tips(tip_len, cfg.min_count);
        if !cfg.no_bubble {
            changed |= ug.merge_bubbles(tip_len * 2, cfg.similar);
        }
        let m = ug.concatenate();
        changed |= m > 0;
        if !changed {
            break;
        }
    }

    ug.into_canonical_unitigs()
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
