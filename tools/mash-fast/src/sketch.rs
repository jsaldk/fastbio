//! High-speed MinHash sketching engine with SIMD 4/8-way MurmurHash3_x64_128,
//! threshold-pruned max-heap, Bloom/exact read noise filtering, and deterministic multi-threading.

use crate::capnp::{SketchEntry, SketchFile, AA_ALPHABET, DEFAULT_SEED, DNA_ALPHABET};
use crate::seqio::{SeqEvent, SeqReader, SeqRecord};
use crate::simd;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

#[derive(Debug, Clone)]
pub struct SketchParams {
    pub kmer_size: u32,
    pub sketch_size: u32,
    pub seed: u32,
    pub individual: bool,
    pub reads: bool,
    pub min_copies: u32,
    pub bloom_size: u64,
    pub target_cov: f64,
    pub genome_size: u64,
    pub noncanonical: bool,
    pub preserve_case: bool,
    pub alphabet: String,
    pub use64: bool,
    pub threads: usize,
    pub id_override: Option<String>,
    pub comment_override: Option<String>,
    pub warning_prob: f64,
}

impl Default for SketchParams {
    fn default() -> Self {
        let alphabet = DNA_ALPHABET.to_string();
        let kmer_size = 21;
        let use64 = SketchFile::compute_use64(alphabet.len(), kmer_size);
        Self {
            kmer_size,
            sketch_size: 1000,
            seed: DEFAULT_SEED,
            individual: false,
            reads: false,
            min_copies: 1,
            bloom_size: 0,
            target_cov: 0.0,
            genome_size: 0,
            noncanonical: false,
            preserve_case: false,
            alphabet,
            use64,
            threads: 1,
            id_override: None,
            comment_override: None,
            warning_prob: 0.01,
        }
    }
}

impl SketchParams {
    pub fn recompute_use64(&mut self) {
        self.use64 = SketchFile::compute_use64(self.alphabet.len(), self.kmer_size);
    }

    pub fn is_canonical_dna(&self) -> bool {
        !self.noncanonical && !self.preserve_case && self.alphabet == DNA_ALPHABET
    }

    pub fn build_alphabet_lut(&self) -> [u8; 256] {
        let mut lut = [0u8; 256];
        for &b in self.alphabet.as_bytes() {
            if self.preserve_case {
                lut[b as usize] = b;
            } else {
                let up = b.to_ascii_uppercase();
                lut[up as usize] = up;
                lut[up.to_ascii_lowercase() as usize] = up;
            }
        }
        lut
    }
}

/// Bounded MinHash accumulator storing the smallest `max_size` unique hashes.
/// Once full, `threshold()` returns `max_hash - 1`, allowing SIMD kernels to reject
/// >99.9% of k-mers in a single vector compare before ever touching the heap or set.
pub struct MinHashAcc {
    max_size: usize,
    heap: BinaryHeap<u64>,
    set: HashSet<u64>,
    threshold: u64,
}

impl MinHashAcc {
    pub fn new(max_size: usize) -> Self {
        Self {
            max_size,
            heap: BinaryHeap::with_capacity(max_size + 1),
            set: HashSet::with_capacity(max_size * 2),
            threshold: u64::MAX,
        }
    }

    #[inline]
    pub fn threshold(&self) -> u64 {
        self.threshold
    }

    #[inline]
    pub fn insert(&mut self, h: u64) {
        if self.max_size == 0 || h > self.threshold {
            return;
        }
        if self.set.len() < self.max_size {
            if self.set.insert(h) {
                self.heap.push(h);
                if self.set.len() == self.max_size {
                    let top = *self.heap.peek().unwrap();
                    self.threshold = top.saturating_sub(1);
                }
            }
        } else if self.set.insert(h) {
            // Evict current maximum
            if let Some(old_max) = self.heap.pop() {
                self.set.remove(&old_max);
            }
            self.heap.push(h);
            let top = *self.heap.peek().unwrap();
            self.threshold = top.saturating_sub(1);
        }
    }

    pub fn merge_from(&mut self, other: &MinHashAcc) {
        for &h in &other.set {
            self.insert(h);
        }
    }

    pub fn into_sorted(self) -> Vec<u64> {
        let mut v: Vec<u64> = self.set.into_iter().collect();
        v.sort_unstable();
        v
    }
}

/// Counting MinHash accumulator for `-r` reads mode (tracks exact counts or Bloom-filtered counts).
pub struct ReadMinHashAcc {
    max_size: usize,
    min_copies: u32,
    heap: BinaryHeap<u64>,
    counts: HashMap<u64, u32>,
    /// Tracks exact counts of k-mers not yet reaching `min_copies` (when `min_copies > 1` & no Bloom).
    pending: HashMap<u64, u32>,
    /// Optional Bloom filter (when `-b` is specified).
    bloom: Option<SimpleBloom>,
    threshold: u64,
    sum_counts: u64,
}

struct SimpleBloom {
    bits: Vec<u64>,
    num_bits: u64,
}

impl SimpleBloom {
    fn new(bytes: u64) -> Self {
        let n_u64 = bytes.div_ceil(8).max(16) as usize;
        Self {
            bits: vec![0u64; n_u64],
            num_bits: (n_u64 as u64) * 64,
        }
    }

    #[inline]
    fn check_and_insert(&mut self, h: u64) -> bool {
        // 3 independent bit probes derived from 64-bit hash
        let h1 = h;
        let h2 = h.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(27);
        let h3 = h.wrapping_mul(0xbf58476d1ce4e5b9).rotate_left(41);
        let b1 = (h1 % self.num_bits) as usize;
        let b2 = (h2 % self.num_bits) as usize;
        let b3 = (h3 % self.num_bits) as usize;
        let m1 = 1u64 << (b1 & 63);
        let m2 = 1u64 << (b2 & 63);
        let m3 = 1u64 << (b3 & 63);
        let present = (self.bits[b1 >> 6] & m1) != 0
            && (self.bits[b2 >> 6] & m2) != 0
            && (self.bits[b3 >> 6] & m3) != 0;
        self.bits[b1 >> 6] |= m1;
        self.bits[b2 >> 6] |= m2;
        self.bits[b3 >> 6] |= m3;
        present
    }
}

impl ReadMinHashAcc {
    pub fn new(max_size: usize, min_copies: u32, bloom_size: u64) -> Self {
        let bloom = if bloom_size > 0 {
            Some(SimpleBloom::new(bloom_size))
        } else {
            None
        };
        let eff_min = if bloom.is_some() {
            min_copies.max(2)
        } else {
            min_copies.max(1)
        };
        Self {
            max_size,
            min_copies: eff_min,
            heap: BinaryHeap::with_capacity(max_size + 1),
            counts: HashMap::with_capacity(max_size * 2),
            pending: HashMap::new(),
            bloom,
            threshold: u64::MAX,
            sum_counts: 0,
        }
    }

    #[inline]
    pub fn threshold(&self) -> u64 {
        self.threshold
    }

    #[inline]
    pub fn insert(&mut self, h: u64) {
        if self.max_size == 0 || h > self.threshold {
            return;
        }
        // Already in active sketch? Increment multiplicity!
        if let Some(cnt) = self.counts.get_mut(&h) {
            *cnt = cnt.saturating_add(1);
            self.sum_counts += 1;
            return;
        }

        // Check noise filter (min_copies / Bloom)
        let init_count = if let Some(ref mut bf) = self.bloom {
            if !bf.check_and_insert(h) {
                return;
            }
            2u32
        } else if self.min_copies > 1 {
            let e = self.pending.entry(h).or_insert(0);
            *e = e.saturating_add(1);
            if *e < self.min_copies {
                return;
            }
            let c = *e;
            self.pending.remove(&h);
            c
        } else {
            1u32
        };

        // Insert into active MinHash sketch
        if self.counts.len() < self.max_size {
            self.counts.insert(h, init_count);
            self.heap.push(h);
            self.sum_counts += init_count as u64;
            if self.counts.len() == self.max_size {
                // Keep <= max_hash so existing hashes still update their counts!
                self.threshold = *self.heap.peek().unwrap();
            }
        } else {
            let cur_max = *self.heap.peek().unwrap();
            if h < cur_max {
                if let Some(old_max) = self.heap.pop() {
                    if let Some(old_cnt) = self.counts.remove(&old_max) {
                        self.sum_counts = self.sum_counts.saturating_sub(old_cnt as u64);
                    }
                }
                self.counts.insert(h, init_count);
                self.heap.push(h);
                self.sum_counts += init_count as u64;
                self.threshold = *self.heap.peek().unwrap();
            }
        }
    }

    #[inline]
    pub fn estimated_coverage(&self) -> f64 {
        if self.counts.is_empty() {
            0.0
        } else {
            (self.sum_counts as f64) / (self.counts.len() as f64)
        }
    }

    pub fn into_sorted_with_counts(self, use64: bool) -> (Vec<u64>, Vec<u32>, f64, f64) {
        let mut pairs: Vec<(u64, u32)> = self.counts.into_iter().collect();
        pairs.sort_unstable_by_key(|&(h, _)| h);
        let n = pairs.len();
        let sum_c: u64 = pairs.iter().map(|&(_, c)| c as u64).sum();
        let cov = if n > 0 { sum_c as f64 / n as f64 } else { 0.0 };
        let est_genome = if n == 0 {
            0.0
        } else if n < self.max_size {
            n as f64
        } else {
            let max_h = pairs.last().unwrap().0 as f64;
            let max_space = if use64 {
                18446744073709551616.0f64 // 2^64
            } else {
                4294967296.0f64 // 2^32
            };
            if max_h > 0.0 {
                (n as f64) * max_space / max_h
            } else {
                n as f64
            }
        };
        let hashes: Vec<u64> = pairs.iter().map(|&(h, _)| h).collect();
        let counts: Vec<u32> = pairs.iter().map(|&(_, c)| c).collect();
        (hashes, counts, est_genome, cov)
    }
}

/// Reusable scratch buffers to eliminate per-sequence allocations during sketching.
pub struct SketchWorkspace {
    pub fwd: Vec<u8>,
    pub rev: Vec<u8>,
    pub out_hashes: Vec<u64>,
}

impl SketchWorkspace {
    pub fn new() -> Self {
        Self {
            fwd: Vec::with_capacity(65536),
            rev: Vec::with_capacity(65536),
            out_hashes: vec![0u64; 65536],
        }
    }
}

/// Feed a single sequence into a `MinHashAcc` using L1-resident tiled SIMD kernels!
/// Tiling into 16 KiB slices keeps `fwd` and `rev` strictly in L1d cache (32 KiB)
/// instead of allocating/streaming multi-megabyte buffers through DRAM, while also
/// tightening `acc.threshold()` after the very first tile!
pub fn feed_sequence_minhash(
    seq: &[u8],
    params: &SketchParams,
    lut: &[u8; 256],
    ws: &mut SketchWorkspace,
    acc: &mut MinHashAcc,
) {
    let k = params.kmer_size as usize;
    if seq.len() < k {
        return;
    }

    if params.is_canonical_dna() {
        const TILE_KMERS_INIT: usize = 4096;
        const TILE_KMERS_HOT: usize = 16384;
        let total_kmers = seq.len() - k + 1;
        let mut off = 0usize;

        while off < total_kmers {
            let thresh = acc.threshold();
            let tile_kmers = if thresh == u64::MAX {
                TILE_KMERS_INIT.min(total_kmers - off)
            } else {
                TILE_KMERS_HOT.min(total_kmers - off)
            };
            let slice_len = tile_kmers + k - 1;
            let src = &seq[off..off + slice_len];

            ws.fwd.resize(slice_len, 0);
            ws.rev.resize(slice_len, 0);
            let all_valid = simd::dna_prep_fwd_rev(src, &mut ws.fwd, &mut ws.rev);

            if all_valid {
                if ws.out_hashes.len() < tile_kmers {
                    ws.out_hashes.resize(tile_kmers, 0);
                }
                let n_out = simd::hash_dna_canon_run(
                    &ws.fwd,
                    &ws.rev,
                    params.kmer_size,
                    params.seed,
                    params.use64,
                    thresh,
                    &mut ws.out_hashes,
                );
                for &h in &ws.out_hashes[..n_out] {
                    acc.insert(h);
                }
            } else {
                let n = slice_len;
                let mut pos = 0usize;
                while pos < n {
                    while pos < n && ws.fwd[pos] == 0 {
                        pos += 1;
                    }
                    let start = pos;
                    while pos < n && ws.fwd[pos] != 0 {
                        pos += 1;
                    }
                    if pos - start >= k {
                        let rev_start = n - pos;
                        let rev_end = n - start;
                        let run_kmers = (pos - start) - k + 1;
                        if ws.out_hashes.len() < run_kmers {
                            ws.out_hashes.resize(run_kmers, 0);
                        }
                        let n_out = simd::hash_dna_canon_run(
                            &ws.fwd[start..pos],
                            &ws.rev[rev_start..rev_end],
                            params.kmer_size,
                            params.seed,
                            params.use64,
                            acc.threshold(),
                            &mut ws.out_hashes,
                        );
                        for &h in &ws.out_hashes[..n_out] {
                            acc.insert(h);
                        }
                    }
                }
            }
            off += tile_kmers;
        }
    } else {
        const TILE_KMERS_INIT: usize = 4096;
        const TILE_KMERS_HOT: usize = 16384;
        let total_kmers = seq.len() - k + 1;
        let mut off = 0usize;
        while off < total_kmers {
            let thresh = acc.threshold();
            let tile_kmers = if thresh == u64::MAX {
                TILE_KMERS_INIT.min(total_kmers - off)
            } else {
                TILE_KMERS_HOT.min(total_kmers - off)
            };
            let slice_len = tile_kmers + k - 1;
            let src = &seq[off..off + slice_len];

            ws.fwd.resize(slice_len, 0);
            let mut all_valid = true;
            for (dst, &b) in ws.fwd.iter_mut().zip(src.iter()) {
                let m = lut[b as usize];
                *dst = m;
                if m == 0 {
                    all_valid = false;
                }
            }
            if all_valid {
                if ws.out_hashes.len() < tile_kmers {
                    ws.out_hashes.resize(tile_kmers, 0);
                }
                let n_out = simd::hash_noncanon_run(
                    &ws.fwd,
                    params.kmer_size,
                    params.seed,
                    params.use64,
                    thresh,
                    &mut ws.out_hashes,
                );
                for &h in &ws.out_hashes[..n_out] {
                    acc.insert(h);
                }
            } else {
                let n = ws.fwd.len();
                let mut pos = 0usize;
                while pos < n {
                    while pos < n && ws.fwd[pos] == 0 {
                        pos += 1;
                    }
                    let start = pos;
                    while pos < n && ws.fwd[pos] != 0 {
                        pos += 1;
                    }
                    if pos - start >= k {
                        let run_kmers = (pos - start) - k + 1;
                        if ws.out_hashes.len() < run_kmers {
                            ws.out_hashes.resize(run_kmers, 0);
                        }
                        let n_out = simd::hash_noncanon_run(
                            &ws.fwd[start..pos],
                            params.kmer_size,
                            params.seed,
                            params.use64,
                            acc.threshold(),
                            &mut ws.out_hashes,
                        );
                        for &h in &ws.out_hashes[..n_out] {
                            acc.insert(h);
                        }
                    }
                }
            }
            off += tile_kmers;
        }
    }
}

/// Feed a single sequence into a `ReadMinHashAcc` (for `-r` reads mode).
pub fn feed_sequence_reads(
    seq: &[u8],
    params: &SketchParams,
    lut: &[u8; 256],
    ws: &mut SketchWorkspace,
    acc: &mut ReadMinHashAcc,
) {
    let k = params.kmer_size as usize;
    if seq.len() < k {
        return;
    }
    if params.is_canonical_dna() {
        ws.fwd.resize(seq.len(), 0);
        ws.rev.resize(seq.len(), 0);
        let all_valid = simd::dna_prep_fwd_rev(seq, &mut ws.fwd, &mut ws.rev);
        if all_valid {
            process_dna_run_reads(
                &ws.fwd,
                &ws.rev,
                params.kmer_size,
                params.seed,
                params.use64,
                &mut ws.out_hashes,
                acc,
            );
        } else {
            let n = seq.len();
            let mut pos = 0usize;
            while pos < n {
                while pos < n && ws.fwd[pos] == 0 {
                    pos += 1;
                }
                let start = pos;
                while pos < n && ws.fwd[pos] != 0 {
                    pos += 1;
                }
                if pos - start >= k {
                    process_dna_run_reads(
                        &ws.fwd[start..pos],
                        &ws.rev[n - pos..n - start],
                        params.kmer_size,
                        params.seed,
                        params.use64,
                        &mut ws.out_hashes,
                        acc,
                    );
                }
            }
        }
    } else {
        ws.fwd.clear();
        ws.fwd.reserve(seq.len());
        for &b in seq {
            ws.fwd.push(lut[b as usize]);
        }
        let n = ws.fwd.len();
        let mut pos = 0usize;
        while pos < n {
            while pos < n && ws.fwd[pos] == 0 {
                pos += 1;
            }
            let start = pos;
            while pos < n && ws.fwd[pos] != 0 {
                pos += 1;
            }
            if pos - start >= k {
                let mut kmer_off = 0usize;
                let total_kmers = (pos - start) - k + 1;
                while kmer_off < total_kmers {
                    let chunk = 65536usize.min(total_kmers - kmer_off);
                    let s = start + kmer_off;
                    let e = s + chunk + k - 1;
                    let m = simd::hash_noncanon_run(
                        &ws.fwd[s..e],
                        params.kmer_size,
                        params.seed,
                        params.use64,
                        acc.threshold(),
                        &mut ws.out_hashes,
                    );
                    for &h in &ws.out_hashes[..m] {
                        acc.insert(h);
                    }
                    kmer_off += chunk;
                }
            }
        }
    }
}

fn process_dna_run_reads(
    fwd: &[u8],
    rev: &[u8],
    k: u32,
    seed: u32,
    use64: bool,
    out_buf: &mut Vec<u64>,
    acc: &mut ReadMinHashAcc,
) {
    let ku = k as usize;
    let total_len = fwd.len();
    if total_len < ku {
        return;
    }
    let total_kmers = total_len - ku + 1;
    let mut kmer_off = 0usize;
    while kmer_off < total_kmers {
        let chunk = 65536usize.min(total_kmers - kmer_off);
        let f_s = kmer_off;
        let f_e = f_s + chunk + ku - 1;
        let r_s = total_len - f_e;
        let r_e = total_len - f_s;
        if out_buf.len() < 65536 {
            out_buf.resize(65536, 0);
        }
        let m = simd::hash_dna_canon_run(
            &fwd[f_s..f_e],
            &rev[r_s..r_e],
            k,
            seed,
            use64,
            acc.threshold(),
            out_buf,
        );
        for &h in &out_buf[..m] {
            acc.insert(h);
        }
        kmer_off += chunk;
    }
}

fn format_file_comment(seq_count: u64, first_id: &str, first_comment: &str) -> String {
    if seq_count <= 1 {
        if first_comment.is_empty() {
            format!("{} ", first_id)
        } else {
            format!("{} {}", first_id, first_comment)
        }
    } else if first_comment.is_empty() {
        format!("[{} seqs] {}  [...]", seq_count, first_id)
    } else {
        format!("[{} seqs] {} {} [...]", seq_count, first_id, first_comment)
    }
}

/// Sketch a single sequence file (whole-file mode or `-i` individual sequences mode).
pub fn sketch_single_file(path: &str, params: &SketchParams) -> io::Result<Vec<SketchEntry>> {
    let mut ws = SketchWorkspace::new();
    let mut rec = SeqRecord::default();
    let lut = params.build_alphabet_lut();
    sketch_single_file_reuse(path, params, &lut, &mut ws, &mut rec)
}

fn sketch_single_file_reuse(
    path: &str,
    params: &SketchParams,
    lut: &[u8; 256],
    ws: &mut SketchWorkspace,
    rec: &mut SeqRecord,
) -> io::Result<Vec<SketchEntry>> {
    let mut reader = SeqReader::open(path)?;
    let overlap = (params.kmer_size as usize).saturating_sub(1);
    const STREAM_CHUNK_CAP: usize = 64 * 1024;

    if params.individual {
        let mut entries = Vec::new();
        let mut cur_name = String::new();
        let mut cur_comment = String::new();
        let mut cur_acc = MinHashAcc::new(params.sketch_size as usize);
        reader.stream_records(STREAM_CHUNK_CAP, overlap, |ev| match ev {
            SeqEvent::Start { id, comment } => {
                cur_name = String::from_utf8_lossy(id).into_owned();
                cur_comment = String::from_utf8_lossy(comment).into_owned();
                cur_acc = MinHashAcc::new(params.sketch_size as usize);
            }
            SeqEvent::Chunk(chunk) => {
                feed_sequence_minhash(chunk, params, lut, ws, &mut cur_acc);
            }
            SeqEvent::End(rec_len) => {
                let acc = std::mem::replace(&mut cur_acc, MinHashAcc::new(0));
                entries.push(SketchEntry {
                    name: std::mem::take(&mut cur_name),
                    comment: std::mem::take(&mut cur_comment),
                    length: rec_len,
                    hashes: acc.into_sorted(),
                    counts: None,
                });
            }
        })?;
        return Ok(entries);
    }

    if params.reads {
        let mut acc = ReadMinHashAcc::new(
            params.sketch_size as usize,
            params.min_copies,
            params.bloom_size,
        );
        let mut seq_count = 0u64;
        let mut first_id = String::new();
        let mut first_comment = String::new();
        while reader.next_record(rec)? {
            if seq_count == 0 {
                first_id = String::from_utf8_lossy(&rec.id).into_owned();
                first_comment = String::from_utf8_lossy(&rec.comment).into_owned();
            }
            seq_count += 1;
            feed_sequence_reads(&rec.seq, params, lut, ws, &mut acc);
            if params.target_cov > 0.0 && acc.estimated_coverage() >= params.target_cov {
                break;
            }
        }
        let (hashes, counts, est_genome, est_cov) = acc.into_sorted_with_counts(params.use64);
        eprintln!(
            "Estimated genome size: {}",
            crate::math::fmt_cpp_g6(est_genome)
        );
        eprintln!(
            "Estimated coverage:    {}",
            crate::math::fmt_cpp_g6(est_cov)
        );
        if params.target_cov > 0.0 {
            eprintln!("Reads used:            {}", seq_count);
        }
        let length = if params.genome_size > 0 {
            params.genome_size
        } else {
            est_genome as u64
        };
        let name = params
            .id_override
            .clone()
            .unwrap_or_else(|| if path == "-" { "stdin".to_string() } else { path.to_string() });
        let comment = params
            .comment_override
            .clone()
            .unwrap_or_else(|| format_file_comment(seq_count, &first_id, &first_comment));
        return Ok(vec![SketchEntry {
            name,
            comment,
            length,
            hashes,
            counts: Some(counts),
        }]);
    }

    // Standard whole-file assembly sketching: stream bounded 128 KiB overlapping chunks directly
    // into `feed_sequence_minhash` (never materializes multi-megabyte contigs in RAM!).
    let mut acc = MinHashAcc::new(params.sketch_size as usize);
    let mut seq_count = 0u64;
    let mut total_len = 0u64;
    let mut first_id = String::new();
    let mut first_comment = String::new();
    reader.stream_records(STREAM_CHUNK_CAP, overlap, |ev| match ev {
        SeqEvent::Start { id, comment } => {
            if seq_count == 0 {
                first_id = String::from_utf8_lossy(id).into_owned();
                first_comment = String::from_utf8_lossy(comment).into_owned();
            }
            seq_count += 1;
        }
        SeqEvent::Chunk(chunk) => {
            feed_sequence_minhash(chunk, params, lut, ws, &mut acc);
        }
        SeqEvent::End(rec_len) => {
            total_len += rec_len;
        }
    })?;
    let hashes = acc.into_sorted();
    let name = params
        .id_override
        .clone()
        .unwrap_or_else(|| if path == "-" { "stdin".to_string() } else { path.to_string() });
    let comment = params
        .comment_override
        .clone()
        .unwrap_or_else(|| format_file_comment(seq_count, &first_id, &first_comment));
    Ok(vec![SketchEntry {
        name,
        comment,
        length: total_len,
        hashes,
        counts: None,
    }])
}

#[cfg(unix)]
#[inline]
fn read_at_retry(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    loop {
        match file.read_at(buf, offset) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

#[cfg(unix)]
fn find_next_fasta_header(file: &File, start_pos: u64, file_len: u64) -> io::Result<u64> {
    if start_pos >= file_len {
        return Ok(file_len);
    }
    let mut cursor = start_pos.saturating_sub(1);
    let mut buf = [0u8; 64 * 1024];
    let mut prev_nl = false;
    while cursor < file_len {
        let want = ((file_len - cursor) as usize).min(buf.len());
        let n = read_at_retry(file, &mut buf[..want], cursor)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "input FASTA file truncated during parallel scan",
            ));
        }
        for i in 0..n {
            let b = buf[i];
            if prev_nl && b == b'>' {
                return Ok(cursor + i as u64);
            }
            prev_nl = b == b'\n';
        }
        cursor += n as u64;
    }
    Ok(file_len)
}

#[inline]
fn parse_fasta_header_line(line: &[u8]) -> (String, String) {
    let body = if !line.is_empty() && line[0] == b'>' {
        &line[1..]
    } else {
        line
    };
    if let Some(pos) = body.iter().position(|&b| b == b' ' || b == b'\t') {
        let id = String::from_utf8_lossy(&body[..pos]).into_owned();
        let rest = &body[pos + 1..];
        let start = rest
            .iter()
            .position(|&b| b != b' ' && b != b'\t')
            .unwrap_or(rest.len());
        let comment = String::from_utf8_lossy(&rest[start..]).into_owned();
        (id, comment)
    } else {
        (String::from_utf8_lossy(body).into_owned(), String::new())
    }
}

#[cfg(unix)]
enum FastaEvent<'a> {
    Start(&'a [u8]),
    Chunk(&'a [u8]),
    End(u64),
}

#[cfg(unix)]
fn stream_fasta_range<F>(
    file: &File,
    start: u64,
    end: u64,
    chunk_cap: usize,
    overlap: usize,
    mut on_event: F,
) -> io::Result<()>
where
    F: FnMut(FastaEvent<'_>),
{
    let cap = chunk_cap.max(overlap + 1024);
    let mut raw = vec![0u8; 256 * 1024];
    let mut hdr_buf: Vec<u8> = Vec::with_capacity(256);
    let mut seq_buf: Vec<u8> = Vec::with_capacity(cap + 4096);
    let mut cursor = start;
    let mut in_header = false;
    let mut in_record = false;
    let mut line_start = true;
    let mut rec_len = 0u64;

    let flush_chunk = |buf: &mut Vec<u8>, on_event: &mut F, final_flush: bool| {
        if buf.is_empty() {
            return;
        }
        on_event(FastaEvent::Chunk(buf));
        if final_flush || overlap == 0 {
            buf.clear();
        } else if buf.len() > overlap {
            let len = buf.len();
            buf.copy_within(len - overlap..len, 0);
            buf.truncate(overlap);
        }
    };

    while cursor < end {
        let want = ((end - cursor) as usize).min(raw.len());
        let n = read_at_retry(file, &mut raw[..want], cursor)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "input FASTA file truncated during parallel sketching",
            ));
        }
        cursor += n as u64;
        let buf = &raw[..n];
        let mut idx = 0usize;

        while idx < n {
            if in_header {
                if let Some(rel) = buf[idx..].iter().position(|&b| b == b'\n') {
                    hdr_buf.extend_from_slice(&buf[idx..idx + rel]);
                    while hdr_buf.last() == Some(&b'\r') {
                        hdr_buf.pop();
                    }
                    on_event(FastaEvent::Start(&hdr_buf));
                    hdr_buf.clear();
                    in_header = false;
                    in_record = true;
                    rec_len = 0;
                    line_start = true;
                    idx += rel + 1;
                } else {
                    hdr_buf.extend_from_slice(&buf[idx..]);
                    break;
                }
                continue;
            }
            if line_start {
                let b = buf[idx];
                if b == b'>' {
                    if in_record {
                        flush_chunk(&mut seq_buf, &mut on_event, true);
                        on_event(FastaEvent::End(rec_len));
                        in_record = false;
                    }
                    hdr_buf.clear();
                    hdr_buf.push(b'>');
                    in_header = true;
                    line_start = false;
                    idx += 1;
                    continue;
                }
                if b == b'\n' || b == b'\r' {
                    idx += 1;
                    continue;
                }
                line_start = false;
            }

            let seg = &buf[idx..];
            let avail = cap.saturating_sub(seq_buf.len()).max(1);
            let search = &seg[..seg.len().min(avail)];
            if let Some(rel) = search.iter().position(|&b| b == b'\n' || b == b'\r') {
                if in_record && rel > 0 {
                    rec_len += rel as u64;
                    seq_buf.extend_from_slice(&search[..rel]);
                }
                if search[rel] == b'\n' {
                    line_start = true;
                }
                idx += rel + 1;
            } else {
                if in_record && !search.is_empty() {
                    rec_len += search.len() as u64;
                    seq_buf.extend_from_slice(search);
                }
                idx += search.len();
            }
            if in_record && seq_buf.len() >= cap {
                flush_chunk(&mut seq_buf, &mut on_event, false);
            }
        }
    }

    if in_header {
        while hdr_buf.last() == Some(&b'\r') {
            hdr_buf.pop();
        }
        on_event(FastaEvent::Start(&hdr_buf));
        on_event(FastaEvent::End(0));
    } else if in_record {
        flush_chunk(&mut seq_buf, &mut on_event, true);
        on_event(FastaEvent::End(rec_len));
    }
    Ok(())
}

/// Bounded streaming queue for parallel single-file sketching (gzip/FASTQ/single-giant-contig).
struct SketchChunkQueue<T> {
    state: Mutex<(VecDeque<T>, bool)>,
    not_empty: Condvar,
    not_full: Condvar,
    cap: usize,
}

impl<T> SketchChunkQueue<T> {
    fn new(cap: usize) -> Self {
        Self {
            state: Mutex::new((VecDeque::with_capacity(cap), false)),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            cap: cap.max(1),
        }
    }

    fn push(&self, item: T) -> bool {
        let mut g = self.state.lock().unwrap();
        while g.0.len() >= self.cap && !g.1 {
            g = self.not_full.wait(g).unwrap();
        }
        if g.1 {
            return false;
        }
        g.0.push_back(item);
        self.not_empty.notify_one();
        true
    }

    fn pop(&self) -> Option<T> {
        let mut g = self.state.lock().unwrap();
        while g.0.is_empty() && !g.1 {
            g = self.not_empty.wait(g).unwrap();
        }
        let item = g.0.pop_front();
        if item.is_some() {
            self.not_full.notify_one();
        }
        item
    }

    fn close(&self) {
        let mut g = self.state.lock().unwrap();
        g.1 = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

/// Sketch a single large multi-FASTA/FASTQ file in parallel when `-p > 1` and 1 input is provided.
/// Uses direct `pread` record-boundary parallel workers on plain regular FASTA files (zero serial
/// producer bottleneck, bounded `256 KiB` RAM/worker), falling back to a bounded streaming
/// producer-consumer queue for gzip/FASTQ/stdin or single-giant-contig files.
fn sketch_single_file_parallel(path: &str, params: &SketchParams) -> io::Result<Vec<SketchEntry>> {
    let threads = params.threads.max(1);
    if threads <= 1 || params.reads {
        return sketch_single_file(path, params);
    }

    let lut = Arc::new(params.build_alphabet_lut());
    let overlap = (params.kmer_size as usize).saturating_sub(1);
    const STREAM_CHUNK_CAP: usize = 64 * 1024;

    // Fast path: direct `pread` record-boundary parallel sketching for plain regular FASTA files.
    // Use `std::fs::metadata` BEFORE `File::open` so FIFOs/process substitution are never opened twice.
    #[cfg(unix)]
    if path != "-" {
        if let Ok(meta) = std::fs::metadata(path) {
            let file_len = meta.len();
            if meta.is_file() && file_len >= 512 * 1024 {
                if let Ok(file) = File::open(path) {
                    let mut probe = [0u8; 4096];
                    if let Ok(pn) = read_at_retry(&file, &mut probe, 0) {
                        let is_gz = pn >= 2 && probe[0] == 0x1f && probe[1] == 0x8b;
                        let first_non_ws = probe[..pn]
                            .iter()
                            .copied()
                            .find(|b| !b.is_ascii_whitespace());
                        if !is_gz && first_non_ws == Some(b'>') {
                            let max_chunks = ((file_len / (256 * 1024)) as usize).max(1);
                            let n_chunks = threads.min(max_chunks);
                            let mut bounds = Vec::with_capacity(n_chunks + 1);
                            bounds.push(0u64);
                            for c in 1..n_chunks {
                                let target = (file_len * c as u64) / n_chunks as u64;
                                let prev = *bounds.last().unwrap();
                                let next = if target <= prev {
                                    prev
                                } else {
                                    find_next_fasta_header(&file, target, file_len)?
                                };
                                if next >= file_len {
                                    break;
                                }
                                if next > prev {
                                    bounds.push(next);
                                }
                            }
                            if *bounds.last().unwrap() < file_len {
                                bounds.push(file_len);
                            }
                            let ranges: Vec<(u64, u64)> = bounds
                                .windows(2)
                                .filter(|w| w[1] > w[0])
                                .map(|w| (w[0], w[1]))
                                .collect();

                            if ranges.len() >= 2 {
                                if params.individual {
                                    let file_ref = &file;
                                    let lut_ref = &*lut;
                                    let results: Vec<io::Result<Vec<SketchEntry>>> =
                                        std::thread::scope(|sc| {
                                            let mut handles = Vec::with_capacity(ranges.len());
                                            for (start, end) in ranges {
                                                handles.push(sc.spawn(move || {
                                                    let mut ws = SketchWorkspace::new();
                                                    let mut entries = Vec::new();
                                                    let mut cur_name = String::new();
                                                    let mut cur_comment = String::new();
                                                    let mut cur_acc = MinHashAcc::new(
                                                        params.sketch_size as usize,
                                                    );
                                                    stream_fasta_range(
                                                        file_ref,
                                                        start,
                                                        end,
                                                        STREAM_CHUNK_CAP,
                                                        overlap,
                                                        |ev| match ev {
                                                            FastaEvent::Start(hdr) => {
                                                                let (id, cm) =
                                                                    parse_fasta_header_line(hdr);
                                                                cur_name = id;
                                                                cur_comment = cm;
                                                                cur_acc = MinHashAcc::new(
                                                                    params.sketch_size as usize,
                                                                );
                                                            }
                                                            FastaEvent::Chunk(chunk) => {
                                                                feed_sequence_minhash(
                                                                    chunk, params, lut_ref,
                                                                    &mut ws, &mut cur_acc,
                                                                );
                                                            }
                                                            FastaEvent::End(rec_len) => {
                                                                let acc = std::mem::replace(
                                                                    &mut cur_acc,
                                                                    MinHashAcc::new(0),
                                                                );
                                                                entries.push(SketchEntry {
                                                                    name: std::mem::take(
                                                                        &mut cur_name,
                                                                    ),
                                                                    comment: std::mem::take(
                                                                        &mut cur_comment,
                                                                    ),
                                                                    length: rec_len,
                                                                    hashes: acc.into_sorted(),
                                                                    counts: None,
                                                                });
                                                            }
                                                        },
                                                    )?;
                                                    Ok(entries)
                                                }));
                                            }
                                            handles
                                                .into_iter()
                                                .map(|h| h.join().unwrap())
                                                .collect()
                                        });
                                    let mut all = Vec::new();
                                    for r in results {
                                        all.extend(r?);
                                    }
                                    return Ok(all);
                                } else {
                                    let file_ref = &file;
                                    let lut_ref = &*lut;
                                    let results: Vec<
                                        io::Result<(MinHashAcc, u64, u64, String, String)>,
                                    > = std::thread::scope(|sc| {
                                        let mut handles = Vec::with_capacity(ranges.len());
                                        for (start, end) in ranges {
                                            handles.push(sc.spawn(move || {
                                                let mut ws = SketchWorkspace::new();
                                                let mut acc =
                                                    MinHashAcc::new(params.sketch_size as usize);
                                                let mut local_seqs = 0u64;
                                                let mut local_len = 0u64;
                                                let mut first_id = String::new();
                                                let mut first_comment = String::new();
                                                stream_fasta_range(
                                                    file_ref,
                                                    start,
                                                    end,
                                                    STREAM_CHUNK_CAP,
                                                    overlap,
                                                    |ev| match ev {
                                                        FastaEvent::Start(hdr) => {
                                                            if local_seqs == 0 {
                                                                let (id, cm) =
                                                                    parse_fasta_header_line(hdr);
                                                                first_id = id;
                                                                first_comment = cm;
                                                            }
                                                            local_seqs += 1;
                                                        }
                                                        FastaEvent::Chunk(chunk) => {
                                                            feed_sequence_minhash(
                                                                chunk, params, lut_ref, &mut ws,
                                                                &mut acc,
                                                            );
                                                        }
                                                        FastaEvent::End(rec_len) => {
                                                            local_len += rec_len;
                                                        }
                                                    },
                                                )?;
                                                Ok((
                                                    acc,
                                                    local_seqs,
                                                    local_len,
                                                    first_id,
                                                    first_comment,
                                                ))
                                            }));
                                        }
                                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                                    });

                                    let mut merged = MinHashAcc::new(params.sketch_size as usize);
                                    let mut seq_count = 0u64;
                                    let mut total_len = 0u64;
                                    let mut first_id = String::new();
                                    let mut first_comment = String::new();
                                    for r in results {
                                        let (local, ls, ll, fid, fcm) = r?;
                                        if seq_count == 0 && ls > 0 {
                                            first_id = fid;
                                            first_comment = fcm;
                                        }
                                        seq_count += ls;
                                        total_len += ll;
                                        merged.merge_from(&local);
                                    }
                                    let name = params
                                        .id_override
                                        .clone()
                                        .unwrap_or_else(|| path.to_string());
                                    let comment = params.comment_override.clone().unwrap_or_else(
                                        || format_file_comment(seq_count, &first_id, &first_comment),
                                    );
                                    return Ok(vec![SketchEntry {
                                        name,
                                        comment,
                                        length: total_len,
                                        hashes: merged.into_sorted(),
                                        counts: None,
                                    }]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let params_arc = Arc::new(params.clone());

    if params.individual {
        // Bounded streaming parallel individual sketching for .gz / FASTQ / stdin / small files:
        // batches records into O(threads * 256 KiB) work items; records >1 MiB stream in place
        // without ever materializing giant chromosomes.
        struct IndBatch {
            batch_idx: usize,
            items: Vec<(String, String, Vec<u8>)>,
            precomputed: Vec<(usize, SketchEntry)>,
        }
        let queue: Arc<SketchChunkQueue<IndBatch>> = Arc::new(SketchChunkQueue::new(threads * 2));
        let abort = Arc::new(AtomicBool::new(false));
        let done_batches: Arc<Mutex<Vec<(usize, Vec<SketchEntry>)>>> =
            Arc::new(Mutex::new(Vec::new()));

        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let q = Arc::clone(&queue);
            let ab = Arc::clone(&abort);
            let p = Arc::clone(&params_arc);
            let l = Arc::clone(&lut);
            let done = Arc::clone(&done_batches);
            handles.push(std::thread::spawn(move || {
                let mut ws = SketchWorkspace::new();
                while let Some(batch) = q.pop() {
                    if ab.load(Ordering::Acquire) {
                        break;
                    }
                    let total_items = batch.items.len() + batch.precomputed.len();
                    let mut out: Vec<Option<SketchEntry>> = (0..total_items).map(|_| None).collect();
                    for (pos, entry) in batch.precomputed {
                        out[pos] = Some(entry);
                    }
                    let mut slot = 0usize;
                    for (name, comment, seq) in batch.items {
                        while slot < out.len() && out[slot].is_some() {
                            slot += 1;
                        }
                        let mut acc = MinHashAcc::new(p.sketch_size as usize);
                        feed_sequence_minhash(&seq, &p, &l, &mut ws, &mut acc);
                        out[slot] = Some(SketchEntry {
                            name,
                            comment,
                            length: seq.len() as u64,
                            hashes: acc.into_sorted(),
                            counts: None,
                        });
                        slot += 1;
                    }
                    let entries: Vec<SketchEntry> = out.into_iter().flatten().collect();
                    done.lock().unwrap().push((batch.batch_idx, entries));
                }
            }));
        }

        const INLINE_STREAM_THRESHOLD: usize = 1024 * 1024;
        const BATCH_BYTES: usize = 256 * 1024;
        let read_res: io::Result<()> = (|| {
            let mut reader = SeqReader::open(path)?;
            let mut ws_inline = SketchWorkspace::new();
            let mut batch_idx = 0usize;
            let mut cur_items: Vec<(String, String, Vec<u8>)> = Vec::new();
            let mut cur_pre: Vec<(usize, SketchEntry)> = Vec::new();
            let mut cur_bytes = 0usize;

            let mut cur_name = String::new();
            let mut cur_comment = String::new();
            let mut cur_seq: Vec<u8> = Vec::new();
            let mut cur_acc: Option<MinHashAcc> = None;

            reader.stream_records(STREAM_CHUNK_CAP, overlap, |ev| match ev {
                SeqEvent::Start { id, comment } => {
                    cur_name = String::from_utf8_lossy(id).into_owned();
                    cur_comment = String::from_utf8_lossy(comment).into_owned();
                    cur_seq.clear();
                    cur_acc = None;
                }
                SeqEvent::Chunk(chunk) => {
                    if let Some(acc) = cur_acc.as_mut() {
                        feed_sequence_minhash(chunk, params, &lut, &mut ws_inline, acc);
                    } else if cur_seq.len() + chunk.len() > INLINE_STREAM_THRESHOLD {
                        let mut acc = MinHashAcc::new(params.sketch_size as usize);
                        if !cur_seq.is_empty() {
                            feed_sequence_minhash(&cur_seq, params, &lut, &mut ws_inline, &mut acc);
                            cur_seq.clear();
                            cur_seq.shrink_to_fit();
                        }
                        feed_sequence_minhash(chunk, params, &lut, &mut ws_inline, &mut acc);
                        cur_acc = Some(acc);
                    } else {
                        // First chunk has full data; subsequent chunks start with `overlap` bytes
                        let skip = if cur_seq.is_empty() { 0 } else { overlap.min(chunk.len()) };
                        cur_seq.extend_from_slice(&chunk[skip..]);
                    }
                }
                SeqEvent::End(rec_len) => {
                    let pos = cur_items.len() + cur_pre.len();
                    if let Some(acc) = cur_acc.take() {
                        cur_pre.push((
                            pos,
                            SketchEntry {
                                name: std::mem::take(&mut cur_name),
                                comment: std::mem::take(&mut cur_comment),
                                length: rec_len,
                                hashes: acc.into_sorted(),
                                counts: None,
                            },
                        ));
                    } else {
                        let seq = std::mem::take(&mut cur_seq);
                        cur_bytes += seq.len();
                        cur_items.push((
                            std::mem::take(&mut cur_name),
                            std::mem::take(&mut cur_comment),
                            seq,
                        ));
                    }
                    if cur_bytes >= BATCH_BYTES || cur_items.len() + cur_pre.len() >= 128 {
                        let batch = IndBatch {
                            batch_idx,
                            items: std::mem::take(&mut cur_items),
                            precomputed: std::mem::take(&mut cur_pre),
                        };
                        batch_idx += 1;
                        cur_bytes = 0;
                        let _ = queue.push(batch);
                    }
                }
            })?;
            if !cur_items.is_empty() || !cur_pre.is_empty() {
                let _ = queue.push(IndBatch {
                    batch_idx,
                    items: cur_items,
                    precomputed: cur_pre,
                });
            }
            Ok(())
        })();

        if read_res.is_err() {
            abort.store(true, Ordering::Release);
        }
        queue.close();
        for h in handles {
            let _ = h.join();
        }
        read_res?;

        let mut batches = std::mem::take(&mut *done_batches.lock().unwrap());
        batches.sort_by_key(|(idx, _)| *idx);
        let mut all = Vec::new();
        for (_, entries) in batches {
            all.extend(entries);
        }
        return Ok(all);
    }

    // Bounded streaming producer-consumer for whole-file .gz / FASTQ / stdin / single-giant-contig:
    // overlaps decompression/reading with SIMD hashing while capping RAM to O(threads * 256 KiB).
    struct SeqChunk {
        data: Vec<u8>,
        offsets: Vec<u32>,
    }
    let queue: Arc<SketchChunkQueue<SeqChunk>> = Arc::new(SketchChunkQueue::new(threads.min(8) * 2));
    let abort = Arc::new(AtomicBool::new(false));

    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let q = Arc::clone(&queue);
        let ab = Arc::clone(&abort);
        let p = Arc::clone(&params_arc);
        let l = Arc::clone(&lut);
        handles.push(std::thread::spawn(move || {
            let mut ws = SketchWorkspace::new();
            let mut acc = MinHashAcc::new(p.sketch_size as usize);
            while let Some(batch) = q.pop() {
                if ab.load(Ordering::Acquire) {
                    break;
                }
                for win in batch.offsets.windows(2) {
                    feed_sequence_minhash(
                        &batch.data[win[0] as usize..win[1] as usize],
                        &p,
                        &l,
                        &mut ws,
                        &mut acc,
                    );
                }
            }
            acc
        }));
    }

    let mut seq_count = 0u64;
    let mut total_len = 0u64;
    let mut first_id = String::new();
    let mut first_comment = String::new();

    let read_res: io::Result<()> = (|| {
        let mut reader = SeqReader::open(path)?;
        let mut cur_data = Vec::with_capacity(256 * 1024);
        let mut cur_offsets = Vec::with_capacity(1024);
        cur_offsets.push(0u32);
        reader.stream_records(STREAM_CHUNK_CAP, overlap, |ev| match ev {
            SeqEvent::Start { id, comment } => {
                if seq_count == 0 {
                    first_id = String::from_utf8_lossy(id).into_owned();
                    first_comment = String::from_utf8_lossy(comment).into_owned();
                }
                seq_count += 1;
            }
            SeqEvent::Chunk(chunk) => {
                if !cur_data.is_empty() && cur_data.len() + chunk.len() > 256 * 1024 {
                    let send = SeqChunk {
                        data: std::mem::replace(&mut cur_data, Vec::with_capacity(256 * 1024)),
                        offsets: std::mem::replace(&mut cur_offsets, {
                            let mut v = Vec::with_capacity(1024);
                            v.push(0u32);
                            v
                        }),
                    };
                    let _ = queue.push(send);
                }
                cur_data.extend_from_slice(chunk);
                cur_offsets.push(cur_data.len() as u32);
                if cur_data.len() >= 256 * 1024 {
                    let send = SeqChunk {
                        data: std::mem::replace(&mut cur_data, Vec::with_capacity(256 * 1024)),
                        offsets: std::mem::replace(&mut cur_offsets, {
                            let mut v = Vec::with_capacity(1024);
                            v.push(0u32);
                            v
                        }),
                    };
                    let _ = queue.push(send);
                }
            }
            SeqEvent::End(rec_len) => {
                total_len += rec_len;
            }
        })?;
        if cur_offsets.len() > 1 {
            let _ = queue.push(SeqChunk {
                data: cur_data,
                offsets: cur_offsets,
            });
        }
        Ok(())
    })();

    if read_res.is_err() {
        abort.store(true, Ordering::Release);
    }
    queue.close();

    let mut merged = MinHashAcc::new(params.sketch_size as usize);
    for h in handles {
        let local = h.join().unwrap();
        merged.merge_from(&local);
    }
    read_res?;

    let name = params
        .id_override
        .clone()
        .unwrap_or_else(|| if path == "-" { "stdin".to_string() } else { path.to_string() });
    let comment = params
        .comment_override
        .clone()
        .unwrap_or_else(|| format_file_comment(seq_count, &first_id, &first_comment));
    Ok(vec![SketchEntry {
        name,
        comment,
        length: total_len,
        hashes: merged.into_sorted(),
        counts: None,
    }])
}

/// Sketch a list of input files in deterministic input order using up to `params.threads` workers.
/// Error handling uses an `AtomicBool` abort flag so all workers exit cleanly on the first error
/// with zero deadlocks or leaked threads.
pub fn sketch_files(files: &[String], params: &SketchParams) -> io::Result<SketchFile> {
    if files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "no input files provided",
        ));
    }

    let entries = if files.len() == 1 {
        sketch_single_file_parallel(&files[0], params)?
    } else if params.threads <= 1 {
        let lut = params.build_alphabet_lut();
        let mut ws = SketchWorkspace::new();
        let mut rec = SeqRecord::default();
        let mut all = Vec::new();
        for f in files {
            all.extend(sketch_single_file_reuse(f, params, &lut, &mut ws, &mut rec)?);
        }
        all
    } else {
        let n_files = files.len();
        let files_arc = Arc::new(files.to_vec());
        let params_arc = Arc::new(params.clone());
        let lut_arc = Arc::new(params.build_alphabet_lut());
        let next_idx = Arc::new(AtomicUsize::new(0));
        let abort = Arc::new(AtomicBool::new(false));
        let first_err: Arc<Mutex<Option<io::Error>>> = Arc::new(Mutex::new(None));
        let per_file: Arc<Mutex<Vec<Option<Vec<SketchEntry>>>>> =
            Arc::new(Mutex::new((0..n_files).map(|_| None).collect()));

        let n_workers = params.threads.min(n_files);
        let mut handles = Vec::with_capacity(n_workers);

        for _ in 0..n_workers {
            let fvec = Arc::clone(&files_arc);
            let p = Arc::clone(&params_arc);
            let l = Arc::clone(&lut_arc);
            let idx = Arc::clone(&next_idx);
            let ab = Arc::clone(&abort);
            let err_slot = Arc::clone(&first_err);
            let out_slot = Arc::clone(&per_file);

            handles.push(std::thread::spawn(move || {
                let mut ws = SketchWorkspace::new();
                let mut rec = SeqRecord::default();
                loop {
                    if ab.load(Ordering::Acquire) {
                        break;
                    }
                    let i = idx.fetch_add(1, Ordering::Relaxed);
                    if i >= fvec.len() {
                        break;
                    }
                    match sketch_single_file_reuse(&fvec[i], &p, &l, &mut ws, &mut rec) {
                        Ok(v) => {
                            let mut guard = out_slot.lock().unwrap();
                            guard[i] = Some(v);
                        }
                        Err(e) => {
                            ab.store(true, Ordering::Release);
                            let mut eg = err_slot.lock().unwrap();
                            if eg.is_none() {
                                *eg = Some(io::Error::new(
                                    e.kind(),
                                    format!("{}: {}", fvec[i], e),
                                ));
                            }
                            break;
                        }
                    }
                }
            }));
        }

        for h in handles {
            let _ = h.join();
        }

        if let Some(e) = first_err.lock().unwrap().take() {
            return Err(e);
        }

        let mut guard = per_file.lock().unwrap();
        let mut all = Vec::new();
        for slot in guard.iter_mut() {
            if let Some(v) = slot.take() {
                all.extend(v);
            }
        }
        all
    };

    Ok(SketchFile {
        kmer_size: params.kmer_size,
        min_hashes_per_window: params.sketch_size,
        concat: !params.individual,
        noncanonical: params.noncanonical,
        preserve_case: params.preserve_case,
        hash_seed: params.seed,
        alphabet: params.alphabet.clone(),
        use64: params.use64,
        sketches: entries,
    })
}

/// Standard genetic code 6-frame translation helper for `mash screen` when query is protein (`-a`).
#[inline]
fn codon_to_aa(b0: u8, b1: u8, b2: u8) -> u8 {
    let idx = |b: u8| -> Option<usize> {
        match b | 0x20 {
            b't' | b'u' => Some(0),
            b'c' => Some(1),
            b'a' => Some(2),
            b'g' => Some(3),
            _ => None,
        }
    };
    const TABLE: &[u8; 64] = b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";
    match (idx(b0), idx(b1), idx(b2)) {
        (Some(i0), Some(i1), Some(i2)) => TABLE[(i0 << 4) | (i1 << 2) | i2],
        _ => b'*',
    }
}

/// Translate a DNA sequence into all 6 reading frames (3 forward, 3 reverse-complement).
pub fn translate_6frames(dna: &[u8], frames: &mut [Vec<u8>; 6]) {
    let n = dna.len();
    for f in frames.iter_mut() {
        f.clear();
    }
    if n < 3 {
        return;
    }
    // Forward frames 0, 1, 2
    for (frame, dst) in frames.iter_mut().enumerate().take(3) {
        let mut i = frame;
        while i + 2 < n {
            dst.push(codon_to_aa(dna[i], dna[i + 1], dna[i + 2]));
            i += 3;
        }
    }
    // Reverse complement frames 3, 4, 5
    let comp = |b: u8| -> u8 {
        match b | 0x20 {
            b'a' => b'T',
            b't' | b'u' => b'A',
            b'c' => b'G',
            b'g' => b'C',
            _ => b'N',
        }
    };
    for frame in 0..3 {
        let dst = &mut frames[3 + frame];
        if n < frame + 3 {
            continue;
        }
        let mut i = n - 1 - frame;
        loop {
            let aa = codon_to_aa(comp(dna[i]), comp(dna[i - 1]), comp(dna[i - 2]));
            dst.push(aa);
            if i < 5 {
                break;
            }
            i -= 3;
        }
    }
}

pub fn is_protein_alphabet(alphabet: &str) -> bool {
    alphabet == AA_ALPHABET
}
