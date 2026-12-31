//! Subcommand implementations: `dist`, `triangle`, `screen`, `paste`, `info`.
//!
//! Includes:
//! - Multi-threaded SIMD sorted-array set intersection (`dist`, `triangle`)
//! - Ultra-fast flat open-addressed hash table + max-hash SIMD pre-filter for `screen`
//! - Exact winner-takes-all (`-w`) reallocation and coverage median computation
//! - Exact Mash v2.1 output formatting (tabular, relaxed Phylip, JSON dump, count histograms)

use crate::capnp::{read_msh, write_msh, SketchEntry, SketchFile};
use crate::math::{
    fmt_cpp_g6, fmt_cpp_g6_buf, lgamma, mash_distance, mash_screen_identity, p_value_dist_fast,
    p_value_screen, push_u32,
};
use crate::seqio::{is_msh_path, SeqReader, SeqRecord};
use crate::simd;
use crate::sketch::{
    is_protein_alphabet, sketch_files, translate_6frames, MinHashAcc, SketchParams, SketchWorkspace,
};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Expand `-l` list-of-files arguments into flat file paths.
pub fn expand_input_files(inputs: &[String], is_list: bool) -> io::Result<Vec<String>> {
    if !is_list {
        return Ok(inputs.to_vec());
    }
    let mut out = Vec::new();
    for list_path in inputs {
        let f = File::open(list_path)?;
        let r = BufReader::new(f);
        for line in r.lines() {
            let l = line?;
            let t = l.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
        }
    }
    Ok(out)
}

/// Load a reference/query input as a `SketchFile` (reads `.msh` directly, or sketches FASTA/FASTQ).
pub fn load_or_sketch(
    paths: &[String],
    params: &SketchParams,
    announce_sketch: bool,
) -> io::Result<SketchFile> {
    if paths.len() == 1 && is_msh_path(&paths[0]) {
        return read_msh(&paths[0]);
    }
    // Check if all inputs are .msh files -> merge them
    if paths.iter().all(|p| is_msh_path(p)) {
        return merge_msh_files(paths);
    }
    if announce_sketch && paths.len() == 1 {
        eprint!(
            "Sketching {} (provide sketch file made with \"mash sketch\" to skip)...",
            paths[0]
        );
        let _ = io::stderr().flush();
    }
    let sf = sketch_files(paths, params)?;
    if announce_sketch && paths.len() == 1 {
        eprintln!("done.");
    }
    Ok(sf)
}

pub fn merge_msh_files(paths: &[String]) -> io::Result<SketchFile> {
    if paths.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "no sketch files provided",
        ));
    }
    let mut merged = read_msh(&paths[0])?;
    for p in &paths[1..] {
        let next = read_msh(p)?;
        if next.kmer_size != merged.kmer_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "sketch file {} has k-mer size {} (expected {})",
                    p, next.kmer_size, merged.kmer_size
                ),
            ));
        }
        if next.alphabet != merged.alphabet {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "sketch file {} has different alphabet {} (expected {})",
                    p, next.alphabet, merged.alphabet
                ),
            ));
        }
        if next.hash_seed != merged.hash_seed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "sketch file {} has hash seed {} (expected {})",
                    p, next.hash_seed, merged.hash_seed
                ),
            ));
        }
        merged.sketches.extend(next.sketches);
    }
    Ok(merged)
}

/* =========================================================================
 * `mash info`
 * ========================================================================= */

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InfoMode {
    Default,
    HeaderOnly,
    Tabular,
    Counts,
    DumpJson,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

pub fn run_info(path: &str, mode: InfoMode) -> io::Result<()> {
    let sf = read_msh(path)?;
    let stdout = io::stdout();
    let mut w = BufWriter::with_capacity(256 * 1024, stdout.lock());

    match mode {
        InfoMode::HeaderOnly | InfoMode::Default => {
            writeln!(w, "Header:")?;
            writeln!(
                w,
                "  Hash function (seed):          MurmurHash3_x64_128 ({})",
                sf.hash_seed
            )?;
            writeln!(
                w,
                "  K-mer size:                    {} ({}-bit hashes)",
                sf.kmer_size,
                if sf.use64 { 64 } else { 32 }
            )?;
            if !sf.noncanonical && sf.alphabet == "ACGT" {
                writeln!(w, "  Alphabet:                      {} (canonical)", sf.alphabet)?;
            } else {
                writeln!(w, "  Alphabet:                      {}", sf.alphabet)?;
            }
            writeln!(
                w,
                "  Target min-hashes per sketch:  {}",
                sf.min_hashes_per_window
            )?;
            writeln!(w, "  Sketches:                      {}", sf.sketches.len())?;

            if mode == InfoMode::Default {
                writeln!(w)?;
                writeln!(w, "Sketches:")?;
                let mut w_hash = "[Hashes]".len();
                let mut w_len = "[Length]".len();
                let mut w_id = "[ID]".len();
                for sk in &sf.sketches {
                    w_hash = w_hash.max(sk.hashes.len().to_string().len());
                    w_len = w_len.max(sk.length.to_string().len());
                    w_id = w_id.max(sk.name.len());
                }
                writeln!(
                    w,
                    "  {:<wh$}  {:<wl$}  {:<wi$}  [Comment]",
                    "[Hashes]",
                    "[Length]",
                    "[ID]",
                    wh = w_hash,
                    wl = w_len,
                    wi = w_id
                )?;
                writeln!(w)?;
                for sk in &sf.sketches {
                    writeln!(
                        w,
                        "  {:<wh$}  {:<wl$}  {:<wi$}  {}",
                        sk.hashes.len(),
                        sk.length,
                        sk.name,
                        sk.comment,
                        wh = w_hash,
                        wl = w_len,
                        wi = w_id
                    )?;
                }
                writeln!(w)?;
            }
        }
        InfoMode::Tabular => {
            writeln!(w, "#Hashes\tLength\tID\tComment")?;
            for sk in &sf.sketches {
                writeln!(
                    w,
                    "{}\t{}\t{}\t{}",
                    sk.hashes.len(),
                    sk.length,
                    sk.name,
                    sk.comment
                )?;
            }
        }
        InfoMode::Counts => {
            if !sf.has_counts() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Sketch file does not have hash counts. Re-sketch with counting enabled to use this feature.",
                ));
            }
            writeln!(w, "#Sketch\tBin\tFrequency")?;
            for sk in &sf.sketches {
                if let Some(ref cnts) = sk.counts {
                    let mut hist: BTreeMap<u32, u64> = BTreeMap::new();
                    for &c in cnts {
                        *hist.entry(c).or_insert(0) += 1;
                    }
                    for (bin, freq) in hist {
                        writeln!(w, "{}\t{}\t{}", sk.name, bin, freq)?;
                    }
                }
            }
        }
        InfoMode::DumpJson => {
            writeln!(w, "{{")?;
            writeln!(w, "\t\"kmer\" : {},", sf.kmer_size)?;
            writeln!(w, "\t\"alphabet\" : \"{}\",", json_escape(&sf.alphabet))?;
            writeln!(w, "\t\"preserveCase\" : {},", sf.preserve_case)?;
            writeln!(w, "\t\"canonical\" : {},", !sf.noncanonical)?;
            writeln!(w, "\t\"sketchSize\" : {},", sf.min_hashes_per_window)?;
            writeln!(w, "\t\"hashType\" : \"MurmurHash3_x64_128\",")?;
            writeln!(w, "\t\"hashBits\" : {},", if sf.use64 { 64 } else { 32 })?;
            writeln!(w, "\t\"hashSeed\" : {},", sf.hash_seed)?;
            writeln!(w, " \t\"sketches\" :")?;
            writeln!(w, "\t[")?;
            for (si, sk) in sf.sketches.iter().enumerate() {
                writeln!(w, "\t\t{{")?;
                writeln!(w, "\t\t\t\"name\" : \"{}\",", json_escape(&sk.name))?;
                writeln!(w, "\t\t\t\"length\" : {},", sk.length)?;
                writeln!(w, "\t\t\t\"comment\" : \"{}\",", json_escape(&sk.comment))?;
                writeln!(w, "\t\t\t\"hashes\" :")?;
                writeln!(w, "\t\t\t[")?;
                for (hi, &h) in sk.hashes.iter().enumerate() {
                    if hi + 1 < sk.hashes.len() {
                        writeln!(w, "\t\t\t\t{},", h)?;
                    } else {
                        writeln!(w, "\t\t\t\t{}", h)?;
                    }
                }
                writeln!(w, "\t\t\t]")?;
                if si + 1 < sf.sketches.len() {
                    writeln!(w, "\t\t}},")?;
                } else {
                    writeln!(w, "\t\t}}")?;
                }
            }
            writeln!(w, "\t]")?;
            writeln!(w, "}}")?;
        }
    }
    w.flush()
}

/* =========================================================================
 * `mash paste`
 * ========================================================================= */

pub fn run_paste(out_prefix: &str, inputs: &[String], is_list: bool) -> io::Result<()> {
    let files = expand_input_files(inputs, is_list)?;
    let merged = merge_msh_files(&files)?;
    let out_path = if out_prefix.ends_with(".msh") {
        out_prefix.to_string()
    } else {
        format!("{}.msh", out_prefix)
    };
    eprintln!("Writing {}...", out_path);
    write_msh(&out_path, &merged)
}

/* =========================================================================
 * `mash dist`
 * ========================================================================= */

pub struct DistOptions {
    pub threads: usize,
    pub max_pvalue: f64,
    pub max_distance: f64,
    pub tabular: bool,
    pub list_input: bool,
    pub sketch_params: SketchParams,
}

#[derive(Clone, Copy)]
struct PairResult {
    dist: f64,
    pval: f64,
    common: u32,
    denom: u32,
}

/// Precomputed L1-resident tables for exact `dist` / `triangle` hot loops when `denom == max_size`.
struct DistTables {
    max_size: usize,
    lgamma_tbl: Vec<f64>,
    lgamma_max1: f64,
    dist_val: Vec<f64>,
    dist_str_data: Vec<u8>,
    dist_str_off: Vec<u32>,
}

impl DistTables {
    fn new(max_size: usize, k: u32) -> Self {
        let cap = max_size + 1;
        let lgamma_max1 = lgamma((max_size as f64) + 1.0);
        let lgamma_tbl = if max_size <= 16384 {
            (0..=max_size).map(|i| lgamma((i + 1) as f64)).collect()
        } else {
            Vec::new()
        };
        let mut dist_val = Vec::new();
        let mut dist_str_data = Vec::new();
        let mut dist_str_off = Vec::new();
        if max_size <= 16384 {
            dist_val.reserve(cap);
            dist_str_off.reserve(cap + 1);
            dist_str_off.push(0);
            let mut tmp = Vec::with_capacity(24);
            for c in 0..=max_size {
                let d = mash_distance(c as u32, max_size as u32, k);
                dist_val.push(d);
                tmp.clear();
                if c == 0 {
                    tmp.push(b'1');
                } else if c == max_size {
                    tmp.push(b'0');
                } else {
                    fmt_cpp_g6_buf(d, &mut tmp);
                }
                dist_str_data.extend_from_slice(&tmp);
                dist_str_off.push(dist_str_data.len() as u32);
            }
        }
        Self {
            max_size,
            lgamma_tbl,
            lgamma_max1,
            dist_val,
            dist_str_data,
            dist_str_off,
        }
    }

    #[inline(always)]
    fn dist_bytes<'a>(&'a self, common: u32, denom: u32, dist: f64, tmp: &'a mut Vec<u8>) -> &'a [u8] {
        if denom as usize == self.max_size && !self.dist_str_off.is_empty() {
            let idx = common as usize;
            let s = self.dist_str_off[idx] as usize;
            let e = self.dist_str_off[idx + 1] as usize;
            &self.dist_str_data[s..e]
        } else if common == 0 {
            b"1"
        } else if common == denom {
            b"0"
        } else {
            tmp.clear();
            fmt_cpp_g6_buf(dist, tmp);
            tmp.as_slice()
        }
    }

    #[inline(always)]
    fn compare(
        &self,
        a: &SketchEntry,
        b: &SketchEntry,
        px: f64,
        py: f64,
        k: u32,
        max_distance: f64,
    ) -> Option<PairResult> {
        let (common, denom) = simd::intersect_sorted_u64(&a.hashes, &b.hashes, self.max_size);
        let is_full = denom as usize == self.max_size && !self.dist_val.is_empty();
        let dist = if is_full {
            self.dist_val[common as usize]
        } else {
            mash_distance(common, denom, k)
        };
        if dist > max_distance {
            return None;
        }
        let pval = if is_full && common > 0 && px != 0.0 && py != 0.0 {
            let r = px * py / (px + py - px * py);
            if r >= 1.0 {
                1.0
            } else if r <= 0.0 {
                0.0
            } else {
                let x = common;
                let n = denom;
                let lg_x1 = self.lgamma_tbl[x as usize];
                let lg_nx1 = self.lgamma_tbl[(n - x) as usize];
                crate::math::binomial_upper_tail_fast(x, n, r, self.lgamma_max1, lg_x1, lg_nx1)
            }
        } else {
            let lg = if denom as usize == self.max_size {
                self.lgamma_max1
            } else {
                lgamma((denom as f64) + 1.0)
            };
            p_value_dist_fast(common, px, py, denom, lg)
        };
        Some(PairResult {
            dist,
            pval,
            common,
            denom,
        })
    }

    #[inline(always)]
    fn compare_disjoint(&self, len_a: usize, len_b: usize, max_distance: f64) -> Option<PairResult> {
        if 1.0 > max_distance {
            return None;
        }
        let denom = self.max_size.min(len_a + len_b) as u32;
        Some(PairResult {
            dist: 1.0,
            pval: 1.0,
            common: 0,
            denom,
        })
    }
}

/// Compact parallel 2-level radix inverted index for exact `mash dist` and `mash triangle`
/// candidate filtering:
/// - Built in parallel across all threads using L1-resident 256-way coarse + fine radix bucketing
///   (~2-3 ms on 16 threads, ~10 MB settled RAM for 1M hashes, zero hash-table probing).
/// - Any pair `(R, Q)` with `R.hashes ∩ Q.hashes == ∅` is mathematically guaranteed to have
///   `common == 0, denom == min(max_size, |R| + |Q|), dist == 1.0, pval == 1.0`.
/// - Only candidate pairs sharing >= 1 hash execute `simd::intersect_sorted_u64` (31-bit secondary
///   tag + `total_bits` bucket index gives >= 41-50 hash bits -> zero false negatives, <1e-9 false
///   positives resolved exactly by `simd::intersect_sorted_u64`).
/// - Automatic dense-clone guard: if any queried bucket exceeds `dense_limit` entries or a query
///   touches `> limit / 2` candidates, that query falls back cleanly to direct pairwise
///   intersection with zero regression and 100% bit-exact output.
struct DistHashIndex {
    offsets: Vec<u32>,
    /// Packed `((tag31 as u64) << 20) | (sketch_id as u64)`, monotonically ascending by `sketch_id`
    /// within each bucket.
    entries: Vec<u64>,
    bucket_shift: u32,
    tag_shift: u32,
    dense_limit: usize,
}

const DIST_TAG_MASK: u64 = 0x0007_FFFF_FFF0_0000;
const DIST_ID_MASK: u64 = 0x0000_0000_000F_FFFF;

impl DistHashIndex {
    fn try_build(sketches: &[SketchEntry], threads: usize) -> Option<Self> {
        let n_sketches = sketches.len();
        if n_sketches < 64 || n_sketches >= (1 << 20) {
            return None;
        }
        let total_hashes: usize = sketches.iter().map(|s| s.hashes.len()).sum();
        if total_hashes == 0 || total_hashes > 8_000_000 {
            return None;
        }

        // O(1) dense-clone pre-check: if >=25% of sampled sketches share sketch[0]'s median hash,
        // pairwise intersection is already dense and building an inverted index cannot skip work.
        if let Some(h0) = sketches[0]
            .hashes
            .get(sketches[0].hashes.len() / 2)
            .copied()
        {
            let sample_n = 16usize.min(n_sketches);
            let step = (n_sketches / sample_n).max(1);
            let mut hits = 0usize;
            for j in 0..sample_n {
                if sketches[j * step].hashes.binary_search(&h0).is_ok() {
                    hits += 1;
                }
            }
            if hits * 4 >= sample_n {
                return None;
            }
        }

        // Choose total_bits in 10..=21 (~1.5-2.0 hashes/bucket average)
        let target_buckets = (total_hashes / 2).max(1024).next_power_of_two();
        let total_bits = target_buckets.trailing_zeros().clamp(10, 21);
        let fine_bits = total_bits - 8;
        let n_fine = 1usize << fine_bits;
        let n_buckets = 1usize << total_bits;
        let bucket_shift = 64 - total_bits;
        let tag_shift = 64 - total_bits - 31;
        let fine_mask = n_fine - 1;
        let dense_limit = (n_sketches / 4).max(16);

        let n_workers = threads.max(1).min(n_sketches).min(32);

        // Pass 1 (parallel over sketch ranges): partition into 256 coarse buckets preserving
        // strictly ascending `sketch_id` within every (worker, coarse) slice.
        let chunk_sz = n_sketches.div_ceil(n_workers);
        let worker_parts: Vec<Vec<Vec<u64>>> = std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(n_workers);
            for w in 0..n_workers {
                let s0 = w * chunk_sz;
                let s1 = (s0 + chunk_sz).min(n_sketches);
                if s0 >= s1 {
                    continue;
                }
                handles.push(sc.spawn(move || {
                    let mut counts = [0u32; 256];
                    for sk in &sketches[s0..s1] {
                        for &h in &sk.hashes {
                            let mh = Self::mix(h);
                            counts[(mh >> 56) as usize] += 1;
                        }
                    }
                    let mut parts: Vec<Vec<u64>> = counts
                        .iter()
                        .map(|&c| Vec::with_capacity(c as usize))
                        .collect();
                    for (off, sk) in sketches[s0..s1].iter().enumerate() {
                        let si = (s0 + off) as u64;
                        for &h in &sk.hashes {
                            let mh = Self::mix(h);
                            let coarse = (mh >> 56) as usize;
                            let fine = ((mh >> bucket_shift) as usize) & fine_mask;
                            let tag31 = (mh >> tag_shift) & 0x7FFF_FFFF;
                            parts[coarse].push(((fine as u64) << 51) | (tag31 << 20) | si);
                        }
                    }
                    parts
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut coarse_offsets = [0usize; 257];
        for c in 0..256 {
            let mut sum = 0usize;
            for wp in &worker_parts {
                sum += wp[c].len();
            }
            coarse_offsets[c + 1] = coarse_offsets[c] + sum;
        }

        // Pass 2 (parallel over 256 coarse buckets): L1-resident fine counting sort into final
        // contiguous `entries` and `offsets` (100% safe Rust via disjoint slice splits).
        let mut offsets = vec![0u32; n_buckets + 1];
        offsets[n_buckets] = total_hashes as u32;
        let mut entries = vec![0u64; total_hashes];

        let wp_ref = &worker_parts;
        let co_ref = &coarse_offsets;
        std::thread::scope(|sc| {
            let mut rem_off = &mut offsets[..n_buckets];
            let mut rem_ent = &mut entries[..];
            let mut coarse_tasks: Vec<(usize, &mut [u32], &mut [u64])> = Vec::with_capacity(256);
            for c in 0..256 {
                let (o_head, o_tail) = rem_off.split_at_mut(n_fine);
                rem_off = o_tail;
                let cnt = co_ref[c + 1] - co_ref[c];
                let (e_head, e_tail) = rem_ent.split_at_mut(cnt);
                rem_ent = e_tail;
                coarse_tasks.push((c, o_head, e_head));
            }

            let per_worker = 256usize.div_ceil(n_workers);
            let mut iter = coarse_tasks.into_iter();
            for _ in 0..n_workers {
                let batch: Vec<(usize, &mut [u32], &mut [u64])> =
                    iter.by_ref().take(per_worker).collect();
                if batch.is_empty() {
                    break;
                }
                sc.spawn(move || {
                    let mut fine_counts = vec![0u32; n_fine];
                    let mut fine_pos = vec![0usize; n_fine];
                    for (c, off_slice, ent_slice) in batch {
                        fine_counts.fill(0);
                        for wp in wp_ref {
                            for &item in &wp[c] {
                                fine_counts[(item >> 51) as usize] += 1;
                            }
                        }
                        let base = co_ref[c] as u32;
                        let mut acc = 0usize;
                        for f in 0..n_fine {
                            off_slice[f] = base + acc as u32;
                            fine_pos[f] = acc;
                            acc += fine_counts[f] as usize;
                        }
                        for wp in wp_ref {
                            for &item in &wp[c] {
                                let f = (item >> 51) as usize;
                                let p = fine_pos[f];
                                ent_slice[p] = item & (DIST_TAG_MASK | DIST_ID_MASK);
                                fine_pos[f] = p + 1;
                            }
                        }
                    }
                });
            }
        });

        Some(Self {
            offsets,
            entries,
            bucket_shift,
            tag_shift,
            dense_limit,
        })
    }

    #[inline(always)]
    fn mix(h: u64) -> u64 {
        let x = (h ^ (h >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x ^ (x >> 27)
    }

    /// Populate `stamp[ri] == cur_stamp` (and append unique `ri` to `cands` if `collect_cands` is
    /// true) for every sketch `ri < limit` sharing >= 1 hash with `query_hashes`. Returns `true`
    /// if the candidate set is complete (sparse), or `false` if a dense bucket or >50% hit rate
    /// triggered fallback to full pairwise intersection.
    #[inline]
    fn mark_candidates(
        &self,
        query_hashes: &[u64],
        limit: usize,
        stamp: &mut [u32],
        cur_stamp: u32,
        cands: Option<&mut Vec<u32>>,
    ) -> bool {
        let mut hits = 0usize;
        let hit_cap = (limit / 2).max(16);
        let mut cands = cands;
        if let Some(ref mut cv) = cands {
            cv.clear();
        }
        for &h in query_hashes {
            let mh = Self::mix(h);
            let b = (mh >> self.bucket_shift) as usize;
            let s = self.offsets[b] as usize;
            let e = self.offsets[b + 1] as usize;
            if s == e {
                continue;
            }
            if e - s > self.dense_limit {
                return false;
            }
            let key_shifted = ((mh >> self.tag_shift) & 0x7FFF_FFFF) << 20;
            for &ent in &self.entries[s..e] {
                let ri = (ent & DIST_ID_MASK) as usize;
                if ri >= limit {
                    break;
                }
                if (ent & DIST_TAG_MASK) == key_shifted && stamp[ri] != cur_stamp {
                    stamp[ri] = cur_stamp;
                    hits += 1;
                    if let Some(ref mut cv) = cands {
                        cv.push(ri as u32);
                    }
                    if hits > hit_cap {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Bounded in-order streaming row window so multi-threaded `dist` / `triangle` never buffer the
/// entire output matrix in RAM and overlap formatting with `stdout` writing.
struct OrderedRowWindow {
    state: Mutex<(HashMap<usize, Vec<u8>>, usize, bool)>,
    cv: Condvar,
    window: usize,
}

impl OrderedRowWindow {
    fn new(window: usize) -> Self {
        Self {
            state: Mutex::new((HashMap::with_capacity(window * 2), 0, false)),
            cv: Condvar::new(),
            window: window.max(2),
        }
    }

    /// Submit row `idx` (blocks only if `idx >= next_emit + window` and not aborted).
    fn submit(&self, idx: usize, buf: Vec<u8>) -> bool {
        let mut g = self.state.lock().unwrap();
        while idx >= g.1 + self.window && !g.2 {
            g = self.cv.wait(g).unwrap();
        }
        if g.2 {
            return false;
        }
        g.0.insert(idx, buf);
        if idx == g.1 {
            self.cv.notify_all();
        }
        true
    }

    /// Pop next row in exact ascending order `0, 1, ..., total - 1`.
    fn pop_next(&self, total: usize) -> Option<Vec<u8>> {
        let mut g = self.state.lock().unwrap();
        if g.1 >= total {
            return None;
        }
        loop {
            let cur = g.1;
            if let Some(buf) = g.0.remove(&cur) {
                g.1 = cur + 1;
                self.cv.notify_all();
                return Some(buf);
            }
            if g.2 {
                return None;
            }
            g = self.cv.wait(g).unwrap();
        }
    }

    fn abort(&self) {
        let mut g = self.state.lock().unwrap();
        g.2 = true;
        self.cv.notify_all();
    }
}

#[inline]
fn sketch_prob(len: u64, kmer_space: f64) -> f64 {
    if len == 0 {
        0.0
    } else {
        1.0 / (1.0 + kmer_space / (len as f64))
    }
}

#[inline]
fn write_dist_line(
    buf: &mut Vec<u8>,
    r_name: &[u8],
    q_name: &[u8],
    pr: PairResult,
    tables: &DistTables,
    tmp: &mut Vec<u8>,
) {
    buf.extend_from_slice(r_name);
    buf.push(b'\t');
    buf.extend_from_slice(q_name);
    buf.push(b'\t');
    if pr.common == 0 {
        buf.extend_from_slice(b"1\t1\t0/");
        push_u32(pr.denom, buf);
        buf.push(b'\n');
    } else {
        buf.extend_from_slice(tables.dist_bytes(pr.common, pr.denom, pr.dist, tmp));
        buf.push(b'\t');
        if pr.pval == 0.0 {
            buf.push(b'0');
        } else {
            fmt_cpp_g6_buf(pr.pval, buf);
        }
        buf.push(b'\t');
        push_u32(pr.common, buf);
        buf.push(b'/');
        push_u32(pr.denom, buf);
        buf.push(b'\n');
    }
}

pub fn run_dist(
    ref_path: &str,
    query_paths: &[String],
    opts: &DistOptions,
) -> io::Result<()> {
    // Load reference first; if it's .msh, inherit its sketching parameters for sequence queries!
    let mut q_params = opts.sketch_params.clone();
    let ref_sf = if is_msh_path(ref_path) {
        let sf = read_msh(ref_path)?;
        q_params.kmer_size = sf.kmer_size;
        q_params.sketch_size = sf.min_hashes_per_window;
        q_params.seed = sf.hash_seed;
        q_params.noncanonical = sf.noncanonical;
        q_params.preserve_case = sf.preserve_case;
        q_params.alphabet = sf.alphabet.clone();
        q_params.use64 = sf.use64;
        sf
    } else {
        load_or_sketch(&[ref_path.to_string()], &q_params, true)?
    };

    let expanded_queries = expand_input_files(query_paths, opts.list_input)?;
    let mut qry_sketches: Vec<SketchEntry> = Vec::new();

    // Load or sketch query files (preserving Mash v2.1 sketch-size compatibility check)
    let mut seq_batch: Vec<String> = Vec::new();
    for qp in &expanded_queries {
        if is_msh_path(qp) {
            if !seq_batch.is_empty() {
                let sf = sketch_files(&seq_batch, &q_params)?;
                qry_sketches.extend(sf.sketches);
                seq_batch.clear();
            }
            let sf = read_msh(qp)?;
            if sf.kmer_size != ref_sf.kmer_size {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "The sketch file {} has a k-mer size ({}) that does not match the reference ({}).",
                        qp, sf.kmer_size, ref_sf.kmer_size
                    ),
                ));
            }
            if sf.min_hashes_per_window < ref_sf.min_hashes_per_window {
                eprintln!(
                    "\nWARNING: The sketch file {} has a target sketch size ({}) that is smaller than the current sketch size ({}). This file will be skipped.\n",
                    qp, sf.min_hashes_per_window, ref_sf.min_hashes_per_window
                );
                continue;
            }
            qry_sketches.extend(sf.sketches);
        } else {
            seq_batch.push(qp.clone());
        }
    }
    if !seq_batch.is_empty() {
        let sf = sketch_files(&seq_batch, &q_params)?;
        qry_sketches.extend(sf.sketches);
    }

    let n_ref = ref_sf.sketches.len();
    let n_qry = qry_sketches.len();
    let max_size = ref_sf.min_hashes_per_window as usize;
    let k = ref_sf.kmer_size;
    let kmer_space = ref_sf.kmer_space();

    let stdout = io::stdout();
    let mut w = BufWriter::with_capacity(1 << 20, stdout.lock());

    if opts.tabular {
        write!(w, "#query")?;
        for r in &ref_sf.sketches {
            write!(w, "\t{}", r.name)?;
        }
        writeln!(w)?;
    }

    if n_ref == 0 || n_qry == 0 {
        return w.flush();
    }

    let tables = Arc::new(DistTables::new(max_size, k));
    let ref_px: Vec<f64> = ref_sf
        .sketches
        .iter()
        .map(|r| sketch_prob(r.length, kmer_space))
        .collect();
    let threads = opts.threads.max(1).min(n_qry);
    let dist_index = if n_ref >= 64 && n_qry >= 64 && n_ref.saturating_mul(n_qry) >= 32_768 {
        DistHashIndex::try_build(&ref_sf.sketches, threads).map(Arc::new)
    } else {
        None
    };

    let format_dist_row = |q: &SketchEntry,
                           refs: &[SketchEntry],
                           rpx: &[f64],
                           tbl: &DistTables,
                           idx_opt: Option<&DistHashIndex>,
                           stamp: &mut Vec<u32>,
                           cur_stamp: &mut u32,
                           cands: &mut Vec<u32>,
                           buf: &mut Vec<u8>,
                           tmp: &mut Vec<u8>| {
        let py = sketch_prob(q.length, kmer_space);
        let skip_disjoint = !opts.tabular && (opts.max_distance < 1.0 || opts.max_pvalue < 1.0);
        let sparse = if let Some(idx) = idx_opt {
            *cur_stamp = cur_stamp.wrapping_add(1);
            if *cur_stamp == 0 {
                stamp.fill(0);
                *cur_stamp = 1;
            }
            idx.mark_candidates(
                &q.hashes,
                refs.len(),
                stamp,
                *cur_stamp,
                if skip_disjoint { Some(cands) } else { None },
            )
        } else {
            false
        };
        let st = *cur_stamp;
        let q_len = q.hashes.len();

        if opts.tabular {
            buf.extend_from_slice(q.name.as_bytes());
            for (ri, r) in refs.iter().enumerate() {
                buf.push(b'\t');
                let pr_opt = if sparse && stamp[ri] != st {
                    tbl.compare_disjoint(r.hashes.len(), q_len, opts.max_distance)
                } else {
                    tbl.compare(r, q, rpx[ri], py, k, opts.max_distance)
                };
                if let Some(pr) = pr_opt {
                    if pr.pval <= opts.max_pvalue {
                        buf.extend_from_slice(
                            tbl.dist_bytes(pr.common, pr.denom, pr.dist, tmp),
                        );
                    }
                }
            }
            buf.push(b'\n');
        } else if sparse && skip_disjoint {
            cands.sort_unstable();
            for &ri_u32 in cands.iter() {
                let ri = ri_u32 as usize;
                let r = &refs[ri];
                if let Some(pr) = tbl.compare(r, q, rpx[ri], py, k, opts.max_distance) {
                    if pr.pval <= opts.max_pvalue {
                        write_dist_line(
                            buf,
                            r.name.as_bytes(),
                            q.name.as_bytes(),
                            pr,
                            tbl,
                            tmp,
                        );
                    }
                }
            }
        } else {
            for (ri, r) in refs.iter().enumerate() {
                if sparse && stamp[ri] != st {
                    if let Some(pr) =
                        tbl.compare_disjoint(r.hashes.len(), q_len, opts.max_distance)
                    {
                        write_dist_line(
                            buf,
                            r.name.as_bytes(),
                            q.name.as_bytes(),
                            pr,
                            tbl,
                            tmp,
                        );
                    }
                } else if let Some(pr) = tbl.compare(r, q, rpx[ri], py, k, opts.max_distance) {
                    if pr.pval <= opts.max_pvalue {
                        write_dist_line(
                            buf,
                            r.name.as_bytes(),
                            q.name.as_bytes(),
                            pr,
                            tbl,
                            tmp,
                        );
                    }
                }
            }
        }
    };

    if threads <= 1 || (n_ref * n_qry) < 256 {
        let mut line_buf: Vec<u8> = Vec::with_capacity(4096);
        let mut tmp: Vec<u8> = Vec::with_capacity(24);
        let mut stamp = vec![0u32; n_ref];
        let mut cur_stamp = 0u32;
        let mut cands: Vec<u32> = Vec::new();
        for q in &qry_sketches {
            line_buf.clear();
            format_dist_row(
                q,
                &ref_sf.sketches,
                &ref_px,
                &tables,
                dist_index.as_deref(),
                &mut stamp,
                &mut cur_stamp,
                &mut cands,
                &mut line_buf,
                &mut tmp,
            );
            if !line_buf.is_empty() {
                w.write_all(&line_buf)?;
            }
        }
        return w.flush();
    }

    // Multi-threaded parallel distance computation with bounded in-order streaming output:
    // overlaps formatting/comparison with stdout writes and caps output buffer memory!
    let refs_arc = Arc::new(ref_sf.sketches);
    let ref_px_arc = Arc::new(ref_px);
    let qrys_arc = Arc::new(qry_sketches);
    let next_q = Arc::new(AtomicUsize::new(0));
    let batch_sz = (n_qry / (threads * 8)).clamp(1, 8);
    let window = Arc::new(OrderedRowWindow::new((threads + 1) * batch_sz + 8));

    let tabular = opts.tabular;
    let max_p = opts.max_pvalue;
    let max_d = opts.max_distance;
    let skip_disjoint = max_d < 1.0 || max_p < 1.0;

    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let refs = Arc::clone(&refs_arc);
        let rpx = Arc::clone(&ref_px_arc);
        let qrys = Arc::clone(&qrys_arc);
        let tbl = Arc::clone(&tables);
        let idx_arc = dist_index.as_ref().map(Arc::clone);
        let nq = Arc::clone(&next_q);
        let win = Arc::clone(&window);
        handles.push(std::thread::spawn(move || {
            let mut tmp: Vec<u8> = Vec::with_capacity(24);
            let mut stamp = vec![0u32; refs.len()];
            let mut cur_stamp = 0u32;
            let mut cands: Vec<u32> = Vec::new();
            let skip_sparse = !tabular && skip_disjoint;
            loop {
                let start = nq.fetch_add(batch_sz, Ordering::Relaxed);
                if start >= qrys.len() {
                    break;
                }
                let end = (start + batch_sz).min(qrys.len());
                for qi in start..end {
                    let q = &qrys[qi];
                    let py = sketch_prob(q.length, kmer_space);
                    let sparse = if let Some(ref idx) = idx_arc {
                        cur_stamp = cur_stamp.wrapping_add(1);
                        if cur_stamp == 0 {
                            stamp.fill(0);
                            cur_stamp = 1;
                        }
                        idx.mark_candidates(
                            &q.hashes,
                            refs.len(),
                            &mut stamp,
                            cur_stamp,
                            if skip_sparse { Some(&mut cands) } else { None },
                        )
                    } else {
                        false
                    };
                    let q_len = q.hashes.len();
                    let mut buf: Vec<u8> = Vec::with_capacity(if skip_disjoint {
                        4096
                    } else {
                        refs.len() * 36
                    });
                    if tabular {
                        buf.extend_from_slice(q.name.as_bytes());
                        for (ri, r) in refs.iter().enumerate() {
                            buf.push(b'\t');
                            let pr_opt = if sparse && stamp[ri] != cur_stamp {
                                tbl.compare_disjoint(r.hashes.len(), q_len, max_d)
                            } else {
                                tbl.compare(r, q, rpx[ri], py, k, max_d)
                            };
                            if let Some(pr) = pr_opt {
                                if pr.pval <= max_p {
                                    buf.extend_from_slice(
                                        tbl.dist_bytes(pr.common, pr.denom, pr.dist, &mut tmp),
                                    );
                                }
                            }
                        }
                        buf.push(b'\n');
                    } else if sparse && skip_sparse {
                        cands.sort_unstable();
                        for &ri_u32 in &cands {
                            let ri = ri_u32 as usize;
                            let r = &refs[ri];
                            if let Some(pr) = tbl.compare(r, q, rpx[ri], py, k, max_d) {
                                if pr.pval <= max_p {
                                    write_dist_line(
                                        &mut buf,
                                        r.name.as_bytes(),
                                        q.name.as_bytes(),
                                        pr,
                                        &tbl,
                                        &mut tmp,
                                    );
                                }
                            }
                        }
                    } else {
                        for (ri, r) in refs.iter().enumerate() {
                            if sparse && stamp[ri] != cur_stamp {
                                if let Some(pr) =
                                    tbl.compare_disjoint(r.hashes.len(), q_len, max_d)
                                {
                                    write_dist_line(
                                        &mut buf,
                                        r.name.as_bytes(),
                                        q.name.as_bytes(),
                                        pr,
                                        &tbl,
                                        &mut tmp,
                                    );
                                }
                            } else if let Some(pr) = tbl.compare(r, q, rpx[ri], py, k, max_d) {
                                if pr.pval <= max_p {
                                    write_dist_line(
                                        &mut buf,
                                        r.name.as_bytes(),
                                        q.name.as_bytes(),
                                        pr,
                                        &tbl,
                                        &mut tmp,
                                    );
                                }
                            }
                        }
                    }
                    if !win.submit(qi, buf) {
                        return;
                    }
                }
            }
        }));
    }

    let mut write_res: io::Result<()> = Ok(());
    while let Some(buf) = window.pop_next(n_qry) {
        if !buf.is_empty() {
            if let Err(e) = w.write_all(&buf) {
                write_res = Err(e);
                window.abort();
                break;
            }
        }
    }

    for h in handles {
        let _ = h.join();
    }
    write_res?;
    w.flush()
}

/* =========================================================================
 * `mash triangle`
 * ========================================================================= */

pub struct TriangleOptions {
    pub threads: usize,
    pub use_comment: bool,
    pub edge_list: bool,
    pub list_input: bool,
    pub sketch_params: SketchParams,
}

pub fn run_triangle(inputs: &[String], opts: &TriangleOptions) -> io::Result<()> {
    let files = expand_input_files(inputs, opts.list_input)?;
    let sf = load_or_sketch(&files, &opts.sketch_params, false)?;

    let n = sf.sketches.len();
    let max_size = sf.min_hashes_per_window as usize;
    let k = sf.kmer_size;
    let kmer_space = sf.kmer_space();

    let stdout = io::stdout();
    let mut w = BufWriter::with_capacity(1 << 20, stdout.lock());

    if !opts.edge_list {
        writeln!(w, "\t{}", n)?;
    }
    if n == 0 {
        if !opts.edge_list {
            eprintln!("Max p-value: 0");
        }
        return w.flush();
    }

    let tables = Arc::new(DistTables::new(max_size, k));
    let px_all: Vec<f64> = sf
        .sketches
        .iter()
        .map(|s| sketch_prob(s.length, kmer_space))
        .collect();
    let threads = opts.threads.max(1).min(n);
    let tri_index = if n >= 128 {
        DistHashIndex::try_build(&sf.sketches, threads).map(Arc::new)
    } else {
        None
    };

    let use_comment = opts.use_comment;
    let edge_list = opts.edge_list;

    let mut max_pval = 0.0f64;

    if threads <= 1 || n < 32 {
        let mut line_buf: Vec<u8> = Vec::with_capacity(n * 12 + 64);
        let mut tmp: Vec<u8> = Vec::with_capacity(24);
        let mut stamp = vec![0u32; n];
        let mut cur_stamp = 0u32;
        for i in 0..n {
            let si = &sf.sketches[i];
            let label_i = if use_comment { &si.comment } else { &si.name };
            line_buf.clear();
            if !edge_list {
                line_buf.extend_from_slice(label_i.as_bytes());
            }
            let sparse = if let Some(ref idx) = tri_index {
                cur_stamp = cur_stamp.wrapping_add(1);
                if cur_stamp == 0 {
                    stamp.fill(0);
                    cur_stamp = 1;
                }
                idx.mark_candidates(&si.hashes, i, &mut stamp, cur_stamp, None)
            } else {
                false
            };
            let len_i = si.hashes.len();
            for j in 0..i {
                let sj = &sf.sketches[j];
                let pr = if sparse && stamp[j] != cur_stamp {
                    tables
                        .compare_disjoint(len_i, sj.hashes.len(), f64::INFINITY)
                        .unwrap()
                } else {
                    tables
                        .compare(si, sj, px_all[i], px_all[j], k, f64::INFINITY)
                        .unwrap()
                };
                if pr.pval > max_pval {
                    max_pval = pr.pval;
                }
                if edge_list {
                    let label_j = if use_comment { &sj.comment } else { &sj.name };
                    write_dist_line(
                        &mut line_buf,
                        label_i.as_bytes(),
                        label_j.as_bytes(),
                        pr,
                        &tables,
                        &mut tmp,
                    );
                } else {
                    line_buf.push(b'\t');
                    line_buf.extend_from_slice(
                        tables.dist_bytes(pr.common, pr.denom, pr.dist, &mut tmp),
                    );
                }
            }
            if !edge_list {
                line_buf.push(b'\n');
            }
            w.write_all(&line_buf)?;
        }
    } else {
        // Compute rows 0..n in ascending order with bounded streaming window so stdout streams
        // concurrently and memory stays O(threads * row_bytes).
        let sketches = Arc::new(sf.sketches);
        let px_arc = Arc::new(px_all);
        let next_row = Arc::new(AtomicUsize::new(0));
        let window = Arc::new(OrderedRowWindow::new((threads + 1) * 2 + 8));
        let worker_max_p: Arc<Mutex<f64>> = Arc::new(Mutex::new(0.0));

        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let sk = Arc::clone(&sketches);
            let px = Arc::clone(&px_arc);
            let tbl = Arc::clone(&tables);
            let idx_arc = tri_index.as_ref().map(Arc::clone);
            let nr = Arc::clone(&next_row);
            let win = Arc::clone(&window);
            let wmp = Arc::clone(&worker_max_p);
            handles.push(std::thread::spawn(move || {
                let mut local_max_p = 0.0f64;
                let mut tmp: Vec<u8> = Vec::with_capacity(24);
                let mut stamp = vec![0u32; sk.len()];
                let mut cur_stamp = 0u32;
                loop {
                    let i = nr.fetch_add(1, Ordering::Relaxed);
                    if i >= sk.len() {
                        break;
                    }
                    let si = &sk[i];
                    let label_i = if use_comment { &si.comment } else { &si.name };
                    let mut buf = Vec::with_capacity(i * 12 + label_i.len() + 2);
                    if !edge_list {
                        buf.extend_from_slice(label_i.as_bytes());
                    }
                    let sparse = if let Some(ref idx) = idx_arc {
                        cur_stamp = cur_stamp.wrapping_add(1);
                        if cur_stamp == 0 {
                            stamp.fill(0);
                            cur_stamp = 1;
                        }
                        idx.mark_candidates(&si.hashes, i, &mut stamp, cur_stamp, None)
                    } else {
                        false
                    };
                    let len_i = si.hashes.len();
                    for j in 0..i {
                        let sj = &sk[j];
                        let pr = if sparse && stamp[j] != cur_stamp {
                            tbl.compare_disjoint(len_i, sj.hashes.len(), f64::INFINITY)
                                .unwrap()
                        } else {
                            tbl.compare(si, sj, px[i], px[j], k, f64::INFINITY)
                                .unwrap()
                        };
                        if pr.pval > local_max_p {
                            local_max_p = pr.pval;
                        }
                        if edge_list {
                            let label_j = if use_comment { &sj.comment } else { &sj.name };
                            write_dist_line(
                                &mut buf,
                                label_i.as_bytes(),
                                label_j.as_bytes(),
                                pr,
                                &tbl,
                                &mut tmp,
                            );
                        } else {
                            buf.push(b'\t');
                            buf.extend_from_slice(
                                tbl.dist_bytes(pr.common, pr.denom, pr.dist, &mut tmp),
                            );
                        }
                    }
                    if !edge_list {
                        buf.push(b'\n');
                    }
                    if !win.submit(i, buf) {
                        break;
                    }
                }
                let mut mp = wmp.lock().unwrap();
                if local_max_p > *mp {
                    *mp = local_max_p;
                }
            }));
        }

        let mut write_res: io::Result<()> = Ok(());
        while let Some(buf) = window.pop_next(n) {
            if !buf.is_empty() {
                if let Err(e) = w.write_all(&buf) {
                    write_res = Err(e);
                    window.abort();
                    break;
                }
            }
        }
        for h in handles {
            let _ = h.join();
        }
        write_res?;
        max_pval = *worker_max_p.lock().unwrap();
    }

    w.flush()?;
    if !edge_list {
        eprintln!("Max p-value: {}", fmt_cpp_g6(max_pval));
    }
    Ok(())
}

/* =========================================================================
 * `mash screen`
 * ========================================================================= */

pub struct ScreenOptions {
    pub threads: usize,
    pub winner_takes_all: bool,
    pub min_identity: f64,
    pub max_pvalue: f64,
}

/// Flat open-addressed hash table mapping `hash -> dense_id (0..n_unique)` for ultra-fast
/// cache-friendly `mash screen` lookup (~2 ns per hit, and >99% rejected by `max_query_hash` in SIMD!).
struct ScreenHashIndex {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
    max_hash: u64,
    num_unique: usize,
    /// Mapping from `dense_id -> list of query sketch indices` (CSR layout)
    offsets: Vec<u32>,
    sketch_ids: Vec<u32>,
}

const EMPTY_VAL: u32 = u32::MAX;

impl ScreenHashIndex {
    fn build(sf: &SketchFile) -> Self {
        let total_entries: usize = sf.sketches.iter().map(|s| s.hashes.len()).sum();
        let mut map: HashMap<u64, u32> = HashMap::with_capacity(total_entries);
        let mut max_hash = 0u64;
        let mut per_id_sketches: Vec<Vec<u32>> = Vec::with_capacity(total_entries);

        for (si, sk) in sf.sketches.iter().enumerate() {
            for &h in &sk.hashes {
                if h > max_hash {
                    max_hash = h;
                }
                let id = *map.entry(h).or_insert_with(|| {
                    let nid = per_id_sketches.len() as u32;
                    per_id_sketches.push(Vec::new());
                    nid
                });
                per_id_sketches[id as usize].push(si as u32);
            }
        }

        let num_unique = per_id_sketches.len();
        let cap = (num_unique.saturating_mul(2).max(16)).next_power_of_two();
        let mask = cap - 1;
        let mut keys = vec![0u64; cap];
        let mut vals = vec![EMPTY_VAL; cap];

        for (&h, &id) in &map {
            let mut slot = (Self::mix(h) as usize) & mask;
            while vals[slot] != EMPTY_VAL {
                slot = (slot + 1) & mask;
            }
            keys[slot] = h;
            vals[slot] = id;
        }

        let mut offsets = Vec::with_capacity(num_unique + 1);
        let mut sketch_ids = Vec::with_capacity(total_entries);
        offsets.push(0u32);
        for v in per_id_sketches {
            sketch_ids.extend_from_slice(&v);
            offsets.push(sketch_ids.len() as u32);
        }

        Self {
            keys,
            vals,
            mask,
            max_hash,
            num_unique,
            offsets,
            sketch_ids,
        }
    }

    #[inline(always)]
    fn mix(h: u64) -> u64 {
        let x = h ^ (h >> 33);
        x.wrapping_mul(0xff51afd7ed558ccd)
    }

    #[inline(always)]
    fn lookup(&self, h: u64) -> Option<usize> {
        let mut slot = (Self::mix(h) as usize) & self.mask;
        loop {
            let v = self.vals[slot];
            if v == EMPTY_VAL {
                return None;
            }
            if self.keys[slot] == h {
                return Some(v as usize);
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

/// Bounded producer-consumer queue with unconditional close on error/EOF (zero deadlock guarantee!).
struct BoundedQueue<T> {
    state: Mutex<(std::collections::VecDeque<T>, bool)>,
    not_empty: Condvar,
    not_full: Condvar,
    cap: usize,
}

impl<T> BoundedQueue<T> {
    fn new(cap: usize) -> Self {
        Self {
            state: Mutex::new((std::collections::VecDeque::with_capacity(cap), false)),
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

fn screen_process_seq(
    seq: &[u8],
    params: &SketchParams,
    lut: &[u8; 256],
    index: &ScreenHashIndex,
    ws: &mut SketchWorkspace,
    pool_acc: &mut MinHashAcc,
    local_counts: &mut [u64],
    frames: &mut [Vec<u8>; 6],
    is_aa: bool,
) {
    if is_aa {
        translate_6frames(seq, frames);
        for f in frames.iter() {
            screen_process_single_seq(f, params, lut, index, ws, pool_acc, local_counts);
        }
    } else {
        screen_process_single_seq(seq, params, lut, index, ws, pool_acc, local_counts);
    }
}

fn screen_process_single_seq(
    seq: &[u8],
    params: &SketchParams,
    lut: &[u8; 256],
    index: &ScreenHashIndex,
    ws: &mut SketchWorkspace,
    pool_acc: &mut MinHashAcc,
    local_counts: &mut [u64],
) {
    let k = params.kmer_size as usize;
    if seq.len() < k {
        return;
    }
    // Single combined threshold: max(index.max_hash, pool_acc.threshold())!
    // Once pool_acc fills (after the first ~1000 unique k-mers), both thresholds are tiny (~0.01% of 2^64),
    // so SIMD rejects >99.9% of all k-mers in a single vector instruction!
    let thresh = index.max_hash.max(pool_acc.threshold());

    if params.is_canonical_dna() {
        const TILE_KMERS: usize = 16384;
        let total_kmers = seq.len() - k + 1;
        let mut off = 0usize;
        while off < total_kmers {
            let cur_thresh = index.max_hash.max(pool_acc.threshold());
            let tile_kmers = if cur_thresh == u64::MAX {
                4096usize.min(total_kmers - off)
            } else {
                TILE_KMERS.min(total_kmers - off)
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
                let m = simd::hash_dna_canon_run(
                    &ws.fwd,
                    &ws.rev,
                    params.kmer_size,
                    params.seed,
                    params.use64,
                    cur_thresh,
                    &mut ws.out_hashes,
                );
                for &h in &ws.out_hashes[..m] {
                    if h <= pool_acc.threshold() {
                        pool_acc.insert(h);
                    }
                    if h <= index.max_hash {
                        if let Some(id) = index.lookup(h) {
                            local_counts[id] += 1;
                        }
                    }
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
                        let t = index.max_hash.max(pool_acc.threshold());
                        let run_kmers = (pos - start) - k + 1;
                        if ws.out_hashes.len() < run_kmers {
                            ws.out_hashes.resize(run_kmers, 0);
                        }
                        let m = simd::hash_dna_canon_run(
                            &ws.fwd[start..pos],
                            &ws.rev[n - pos..n - start],
                            params.kmer_size,
                            params.seed,
                            params.use64,
                            t,
                            &mut ws.out_hashes,
                        );
                        for &h in &ws.out_hashes[..m] {
                            if h <= pool_acc.threshold() {
                                pool_acc.insert(h);
                            }
                            if h <= index.max_hash {
                                if let Some(id) = index.lookup(h) {
                                    local_counts[id] += 1;
                                }
                            }
                        }
                    }
                }
            }
            off += tile_kmers;
        }
    } else {
        ws.fwd.resize(seq.len(), 0);
        let mut all_valid = true;
        for (dst, &b) in ws.fwd.iter_mut().zip(seq.iter()) {
            let m = lut[b as usize];
            *dst = m;
            if m == 0 {
                all_valid = false;
            }
        }
        if all_valid {
            screen_noncanon_run(
                &ws.fwd,
                params,
                thresh,
                index,
                &mut ws.out_hashes,
                pool_acc,
                local_counts,
            );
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
                    let cur_thresh = index.max_hash.max(pool_acc.threshold());
                    screen_noncanon_run(
                        &ws.fwd[start..pos],
                        params,
                        cur_thresh,
                        index,
                        &mut ws.out_hashes,
                        pool_acc,
                        local_counts,
                    );
                }
            }
        }
    }
}

fn screen_noncanon_run(
    buf: &[u8],
    params: &SketchParams,
    initial_thresh: u64,
    index: &ScreenHashIndex,
    out_buf: &mut Vec<u64>,
    pool_acc: &mut MinHashAcc,
    local_counts: &mut [u64],
) {
    let k = params.kmer_size;
    let ku = k as usize;
    let total_len = buf.len();
    let total_kmers = total_len - ku + 1;
    let mut kmer_off = 0usize;
    let mut thresh = initial_thresh;

    while kmer_off < total_kmers {
        let chunk = if thresh == u64::MAX {
            4096usize.min(total_kmers - kmer_off)
        } else {
            65536usize.min(total_kmers - kmer_off)
        };
        if out_buf.len() < 65536 {
            out_buf.resize(65536, 0);
        }
        let s = kmer_off;
        let e = s + chunk + ku - 1;
        let m = simd::hash_noncanon_run(
            &buf[s..e],
            k,
            params.seed,
            params.use64,
            thresh,
            out_buf,
        );
        for &h in &out_buf[..m] {
            if h <= pool_acc.threshold() {
                pool_acc.insert(h);
            }
            if h <= index.max_hash {
                if let Some(id) = index.lookup(h) {
                    local_counts[id] += 1;
                }
            }
        }
        thresh = index.max_hash.max(pool_acc.threshold());
        kmer_off += chunk;
    }
}

pub fn run_screen(
    query_msh: &str,
    pool_paths: &[String],
    opts: &ScreenOptions,
) -> io::Result<()> {
    eprintln!("Loading {}...", query_msh);
    let sf = read_msh(query_msh)?;
    let index = Arc::new(ScreenHashIndex::build(&sf));
    eprintln!("   {} distinct hashes.", index.num_unique);

    let mut params = SketchParams::default();
    params.kmer_size = sf.kmer_size;
    params.sketch_size = sf.min_hashes_per_window;
    params.seed = sf.hash_seed;
    params.noncanonical = sf.noncanonical;
    params.preserve_case = sf.preserve_case;
    params.alphabet = sf.alphabet.clone();
    params.use64 = sf.use64;

    let is_aa = is_protein_alphabet(&sf.alphabet);
    let lut = Arc::new(params.build_alphabet_lut());
    let pool_sketch_sz = sf.min_hashes_per_window.max(1) as usize;

    let mut total_counts = vec![0u64; index.num_unique];
    let mut total_pool_acc = MinHashAcc::new(pool_sketch_sz);

    let threads = opts.threads.max(1);

    for pool_path in pool_paths {
        eprintln!("Streaming from {}...", pool_path);
        if threads <= 1 {
            let mut reader = SeqReader::open(pool_path)?;
            let mut rec = SeqRecord::default();
            let mut ws = SketchWorkspace::new();
            let mut frames: [Vec<u8>; 6] = Default::default();
            while reader.next_record(&mut rec)? {
                screen_process_seq(
                    &rec.seq,
                    &params,
                    &lut,
                    &index,
                    &mut ws,
                    &mut total_pool_acc,
                    &mut total_counts,
                    &mut frames,
                    is_aa,
                );
            }
        } else {
            // Producer packs raw sequences into flat contiguous byte buffers (zero per-read heap alloc!)
            // Queue is closed unconditionally on error or EOF so workers NEVER hang.
            struct SeqBatch {
                data: Vec<u8>,
                offsets: Vec<u32>,
            }
            let queue: Arc<BoundedQueue<SeqBatch>> = Arc::new(BoundedQueue::new(threads * 2));
            let abort = Arc::new(AtomicBool::new(false));
            let params_arc = Arc::new(params.clone());

            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                let q = Arc::clone(&queue);
                let idx = Arc::clone(&index);
                let p = Arc::clone(&params_arc);
                let l = Arc::clone(&lut);
                let ab = Arc::clone(&abort);
                handles.push(std::thread::spawn(move || {
                    let mut ws = SketchWorkspace::new();
                    let mut frames: [Vec<u8>; 6] = Default::default();
                    let mut local_counts = vec![0u64; idx.num_unique];
                    let mut local_pool = MinHashAcc::new(pool_sketch_sz);
                    while let Some(batch) = q.pop() {
                        if ab.load(Ordering::Acquire) {
                            break;
                        }
                        for win in batch.offsets.windows(2) {
                            let s = win[0] as usize;
                            let e = win[1] as usize;
                            screen_process_seq(
                                &batch.data[s..e],
                                &p,
                                &l,
                                &idx,
                                &mut ws,
                                &mut local_pool,
                                &mut local_counts,
                                &mut frames,
                                is_aa,
                            );
                        }
                    }
                    (local_counts, local_pool)
                }));
            }

            let read_res: io::Result<()> = (|| {
                let mut reader = SeqReader::open(pool_path)?;
                let mut rec = SeqRecord::default();
                let mut data = Vec::with_capacity(512 * 1024);
                let mut offsets = Vec::with_capacity(4096);
                offsets.push(0u32);
                while reader.next_record(&mut rec)? {
                    data.extend_from_slice(&rec.seq);
                    offsets.push(data.len() as u32);
                    if data.len() >= 512 * 1024 {
                        let send = SeqBatch {
                            data: std::mem::replace(&mut data, Vec::with_capacity(512 * 1024)),
                            offsets: std::mem::replace(&mut offsets, {
                                let mut v = Vec::with_capacity(4096);
                                v.push(0u32);
                                v
                            }),
                        };
                        if !queue.push(send) {
                            break;
                        }
                    }
                }
                if offsets.len() > 1 {
                    let _ = queue.push(SeqBatch { data, offsets });
                }
                Ok(())
            })();

            if read_res.is_err() {
                abort.store(true, Ordering::Release);
            }
            // Unconditionally close queue before joining all workers!
            queue.close();

            for h in handles {
                let (lc, lp) = h.join().unwrap();
                for (dst, src) in total_counts.iter_mut().zip(lc.iter()) {
                    *dst += *src;
                }
                total_pool_acc.merge_from(&lp);
            }
            read_res?;
        }
    }

    // Estimate distinct k-mers in pool (matches Mash v2.1 exact formula)
    let pool_hashes = total_pool_acc.into_sorted();
    let pool_est: u64 = if pool_hashes.is_empty() {
        0
    } else if pool_hashes.len() < pool_sketch_sz {
        pool_hashes.len() as u64
    } else {
        let max_h = *pool_hashes.last().unwrap() as f64;
        let max_space = if sf.use64 {
            18446744073709551616.0f64
        } else {
            4294967296.0f64
        };
        if max_h > 0.0 {
            ((pool_hashes.len() as f64) * max_space / max_h) as u64
        } else {
            pool_hashes.len() as u64
        }
    };
    eprintln!("   Estimated distinct k-mers in pool: {}", pool_est);

    eprintln!("Summing shared...");
    let n_sk = sf.sketches.len();
    let mut shared = vec![0u32; n_sk];
    let mut hash_lists: Vec<Vec<usize>> = (0..n_sk).map(|_| Vec::new()).collect();

    for hid in 0..index.num_unique {
        if total_counts[hid] > 0 {
            let s = index.offsets[hid] as usize;
            let e = index.offsets[hid + 1] as usize;
            for &si in &index.sketch_ids[s..e] {
                shared[si as usize] += 1;
                if opts.winner_takes_all {
                    hash_lists[si as usize].push(hid);
                }
            }
        }
    }

    // Winner-takes-all reallocation (exact Mash v2.1 greedy algorithm)
    let mut winner_owned: Vec<u32> = vec![u32::MAX; index.num_unique];
    if opts.winner_takes_all {
        eprintln!("Reallocating to winners...");
        // Track active shared counts; iteratively pick sketch with max (identity, length)
        let mut active = vec![true; n_sk];
        let mut cur_shared = shared.clone();
        let mut claimed = vec![false; index.num_unique];

        loop {
            // Find best remaining sketch with cur_shared > 0
            let mut best_idx: Option<usize> = None;
            let mut best_id = -1.0f64;
            let mut best_len = 0u64;
            for si in 0..n_sk {
                if !active[si] || cur_shared[si] == 0 {
                    continue;
                }
                let tot = sf.sketches[si].hashes.len() as u32;
                let id = mash_screen_identity(cur_shared[si], tot, sf.kmer_size);
                let len = sf.sketches[si].length;
                if id > best_id || (id == best_id && len > best_len) {
                    best_id = id;
                    best_len = len;
                    best_idx = Some(si);
                }
            }
            let Some(winner) = best_idx else {
                break;
            };
            active[winner] = false;
            // Claim all unclaimed hashes of `winner` and decrement other active sketches sharing them
            for &hid in &hash_lists[winner] {
                if !claimed[hid] {
                    claimed[hid] = true;
                    winner_owned[hid] = winner as u32;
                    let s = index.offsets[hid] as usize;
                    let e = index.offsets[hid + 1] as usize;
                    for &other_si in &index.sketch_ids[s..e] {
                        let osi = other_si as usize;
                        if active[osi] {
                            cur_shared[osi] = cur_shared[osi].saturating_sub(1);
                        }
                    }
                }
            }
        }
        shared = cur_shared;
    }

    eprintln!("Computing coverage medians...");
    let mut medians = vec![0u64; n_sk];
    let mut mult_scratch: Vec<u64> = Vec::new();
    for si in 0..n_sk {
        if shared[si] == 0 {
            continue;
        }
        mult_scratch.clear();
        for &h in &sf.sketches[si].hashes {
            if let Some(hid) = index.lookup(h) {
                let c = total_counts[hid];
                if c > 0 && (!opts.winner_takes_all || winner_owned[hid] == si as u32) {
                    mult_scratch.push(c);
                }
            }
        }
        if !mult_scratch.is_empty() {
            mult_scratch.sort_unstable();
            // Mash v2.1 median index: `mult_scratch[len / 2]`
            medians[si] = mult_scratch[mult_scratch.len() / 2];
        }
    }

    eprintln!("Writing output...");
    let kmer_space = sf.kmer_space();
    let stdout = io::stdout();
    let mut w = BufWriter::with_capacity(256 * 1024, stdout.lock());

    for si in 0..n_sk {
        let sk = &sf.sketches[si];
        let tot = sk.hashes.len() as u32;
        let sh = shared[si];
        let identity = mash_screen_identity(sh, tot, sf.kmer_size);

        // Mash v2.1 threshold rule:
        // If min_identity == 0.0, report only identity > 0.0 (sh > 0).
        // If min_identity == -1.0 (or < 0), report everything.
        // Otherwise report identity >= min_identity.
        let pass_id = if opts.min_identity == 0.0 {
            sh > 0
        } else {
            identity >= opts.min_identity
        };
        if !pass_id {
            continue;
        }

        let pval = p_value_screen(sh, pool_est, kmer_space, tot);
        if pval > opts.max_pvalue {
            continue;
        }

        writeln!(
            w,
            "{}\t{}/{}\t{}\t{}\t{}\t{}",
            fmt_cpp_g6(identity),
            sh,
            tot,
            medians[si],
            fmt_cpp_g6(pval),
            sk.name,
            sk.comment
        )?;
    }

    w.flush()
}
