use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use memchr::memchr;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::io::{default_threads, parse_bed_line, strip_cr, BedError, InputData, OutBuf};

fn print_help() {
    println!(
        "sort-bed (bedops-fast {})\n\
         \n\
         Usage:\n\
         \x20 sort-bed [options] <file1.bed> [file2.bed ...]\n\
         \n\
         Options:\n\
         \x20 --max-mem <val>    Memory budget for external merge sort (e.g. 2G, 512M)\n\
         \x20 --tmpdir <path>    Directory for temporary chunks when --max-mem is exceeded\n\
         \x20 --check-sort       Verify input is already sorted; exit non-zero if unsorted\n\
         \x20 --unique           Suppress duplicate BED lines\n\
         \x20 --duplicates       Emit only duplicate BED lines\n\
         \x20 --threads <N>      Worker threads for parallel sort (default: min(cpus, 16))\n\
         \x20 --help             Show this help message\n\
         \x20 --version          Show version information",
        crate::VERSION
    );
}

fn parse_mem_bytes(s: &str) -> Result<u64, BedError> {
    let s = s.trim();
    if s.is_empty() {
        return Err(BedError::Usage("empty value for --max-mem".into()));
    }
    let (num_str, mult) = match s.as_bytes().last().unwrap() {
        b'K' | b'k' => (&s[..s.len() - 1], 1024u64),
        b'M' | b'm' => (&s[..s.len() - 1], 1024u64 * 1024),
        b'G' | b'g' => (&s[..s.len() - 1], 1024u64 * 1024 * 1024),
        b'T' | b't' => (&s[..s.len() - 1], 1024u64 * 1024 * 1024 * 1024),
        _ => (s, 1u64),
    };
    let v: f64 = num_str
        .parse()
        .map_err(|_| BedError::Usage(format!("invalid --max-mem value '{s}'")))?;
    if !v.is_finite() || v <= 0.0 {
        return Err(BedError::Usage(format!("invalid --max-mem value '{s}'")));
    }
    Ok((v * (mult as f64)) as u64)
}

/// Compact 32-byte per-chromosome record (packs file_idx into upper 16 bits of line_off).
#[derive(Clone, Copy)]
struct ChromRec {
    start: u64,
    end: u64,
    file_and_off: u64, // upper 16 bits = file_idx, lower 48 bits = byte offset
    orig_idx: u32,
    line_len: u32,
}

impl ChromRec {
    #[inline]
    fn new(start: u64, end: u64, file_idx: u32, line_off: usize, line_len: u32, orig_idx: u32) -> Self {
        Self {
            start,
            end,
            file_and_off: ((file_idx as u64) << 48) | ((line_off as u64) & 0x0000_FFFF_FFFF_FFFF),
            orig_idx,
            line_len,
        }
    }

    #[inline]
    fn file_idx(&self) -> usize {
        (self.file_and_off >> 48) as usize
    }

    #[inline]
    fn line_off(&self) -> usize {
        (self.file_and_off & 0x0000_FFFF_FFFF_FFFF) as usize
    }

    #[inline]
    fn line<'a>(&self, bufs: &[&'a [u8]]) -> &'a [u8] {
        let off = self.line_off();
        &bufs[self.file_idx()][off..off + self.line_len as usize]
    }
}

fn check_sort_files(inputs: &[InputData], paths: &[String]) -> Result<(), BedError> {
    let mut prev_chrom: Option<&[u8]> = None;
    let mut prev_start: u64 = 0;
    let mut prev_end: u64 = 0;

    for (data, path) in inputs.iter().zip(paths.iter()) {
        let buf = data.as_bytes();
        let mut pos = 0usize;
        let mut line_no = 0usize;
        while pos < buf.len() {
            let nl = memchr(b'\n', &buf[pos..])
                .map(|i| pos + i)
                .unwrap_or(buf.len());
            let line = strip_cr(&buf[pos..nl]);
            pos = if nl < buf.len() { nl + 1 } else { buf.len() };
            line_no += 1;
            if line.is_empty() {
                continue;
            }
            let rec = parse_bed_line(line, path, line_no)?;
            if let Some(pc) = prev_chrom {
                match rec.chrom.cmp(pc) {
                    Ordering::Less => {
                        return Err(BedError::Order(format!(
                            "in {path}: unsorted chromosome at row {line_no}"
                        )));
                    }
                    Ordering::Equal => {
                        if rec.start < prev_start
                            || (rec.start == prev_start && rec.end < prev_end)
                        {
                            return Err(BedError::Order(format!(
                                "in {path}: unsorted coordinates at row {line_no}"
                            )));
                        }
                    }
                    Ordering::Greater => {}
                }
            }
            prev_chrom = Some(rec.chrom);
            prev_start = rec.start;
            prev_end = rec.end;
        }
    }
    Ok(())
}

fn split_chunks(buf: &[u8], num_chunks: usize) -> Vec<(usize, usize)> {
    if buf.is_empty() {
        return Vec::new();
    }
    let chunks = num_chunks.max(1);
    if chunks == 1 || buf.len() < 64 * 1024 {
        return vec![(0, buf.len())];
    }
    let step = buf.len() / chunks;
    let mut ranges = Vec::with_capacity(chunks);
    let mut start = 0usize;
    for i in 1..chunks {
        let target = i * step;
        if target <= start {
            continue;
        }
        if target >= buf.len() {
            break;
        }
        match memchr(b'\n', &buf[target..]) {
            Some(rel) => {
                let end = target + rel + 1;
                if end > start {
                    ranges.push((start, end));
                    start = end;
                }
            }
            None => break,
        }
    }
    if start < buf.len() {
        ranges.push((start, buf.len()));
    }
    ranges
}

struct ChunkParsed<'a> {
    chroms: Vec<&'a [u8]>,
    buckets: Vec<Vec<ChromRec>>,
    total_recs: u32,
}

/// LSD 8-bit radix sort on `start: u64` (skipping uniform bytes) with tie-break by `(end, orig_idx)`.
fn radix_sort_chrom_recs(recs: &mut [ChromRec]) {
    let n = recs.len();
    if n < 1024 {
        recs.sort_unstable_by_key(|r| (r.start, r.end, r.orig_idx));
        return;
    }

    let mut counts = [[0usize; 256]; 8];
    for r in recs.iter() {
        let s = r.start;
        counts[0][(s & 0xFF) as usize] += 1;
        counts[1][((s >> 8) & 0xFF) as usize] += 1;
        counts[2][((s >> 16) & 0xFF) as usize] += 1;
        counts[3][((s >> 24) & 0xFF) as usize] += 1;
        counts[4][((s >> 32) & 0xFF) as usize] += 1;
        counts[5][((s >> 40) & 0xFF) as usize] += 1;
        counts[6][((s >> 48) & 0xFF) as usize] += 1;
        counts[7][((s >> 56) & 0xFF) as usize] += 1;
    }

    let mut active_passes = [0usize; 8];
    let mut num_passes = 0usize;
    for (byte_idx, hist) in counts.iter().enumerate() {
        if !hist.contains(&n) {
            active_passes[num_passes] = byte_idx;
            num_passes += 1;
        }
    }

    if num_passes > 0 {
        let mut scratch: Vec<ChromRec> = vec![recs[0]; n];
        let mut src_is_recs = true;
        for &byte_idx in &active_passes[..num_passes] {
            let shift = byte_idx * 8;
            let hist = &counts[byte_idx];
            let mut offsets = [0usize; 256];
            let mut sum = 0usize;
            for (i, &c) in hist.iter().enumerate() {
                offsets[i] = sum;
                sum += c;
            }
            if src_is_recs {
                for &r in recs.iter() {
                    let b = ((r.start >> shift) & 0xFF) as usize;
                    let idx = offsets[b];
                    offsets[b] = idx + 1;
                    scratch[idx] = r;
                }
            } else {
                for &r in scratch.iter() {
                    let b = ((r.start >> shift) & 0xFF) as usize;
                    let idx = offsets[b];
                    offsets[b] = idx + 1;
                    recs[idx] = r;
                }
            }
            src_is_recs = !src_is_recs;
        }
        if !src_is_recs {
            recs.copy_from_slice(&scratch);
        }
    }

    // Sort equal-`start` runs by `(end, orig_idx)` to guarantee exact stability.
    let mut i = 0;
    while i < n {
        let s = recs[i].start;
        let mut j = i + 1;
        while j < n && recs[j].start == s {
            j += 1;
        }
        if j - i > 1 {
            recs[i..j].sort_unstable_by_key(|r| (r.end, r.orig_idx));
        }
        i = j;
    }
}

fn parse_chunk<'a>(
    buf: &'a [u8],
    start_off: usize,
    end_off: usize,
    file_idx: u32,
    path: &str,
) -> Result<ChunkParsed<'a>, BedError> {
    let mut chrom_map: FxHashMap<&'a [u8], u32> = FxHashMap::default();
    let mut chroms: Vec<&'a [u8]> = Vec::with_capacity(32);
    let mut buckets: Vec<Vec<ChromRec>> = Vec::with_capacity(32);
    let mut last_chrom: &'a [u8] = &[];
    let mut last_cid: usize = 0;

    let mut pos = start_off;
    let mut local_idx: u32 = 0;
    while pos < end_off {
        let nl = memchr(b'\n', &buf[pos..end_off])
            .map(|i| pos + i)
            .unwrap_or(end_off);
        let line = strip_cr(&buf[pos..nl]);
        let line_off = pos;
        pos = if nl < end_off { nl + 1 } else { end_off };

        if line.is_empty() {
            continue;
        }
        let rec = parse_bed_line(line, path, (local_idx + 1) as usize)?;
        let cid = if rec.chrom == last_chrom && !last_chrom.is_empty() {
            last_cid
        } else if let Some(&id) = chrom_map.get(rec.chrom) {
            last_chrom = rec.chrom;
            last_cid = id as usize;
            last_cid
        } else {
            let id = chroms.len();
            chroms.push(rec.chrom);
            chrom_map.insert(rec.chrom, id as u32);
            buckets.push(Vec::with_capacity(1024));
            last_chrom = rec.chrom;
            last_cid = id;
            id
        };
        buckets[cid].push(ChromRec::new(
            rec.start,
            rec.end,
            file_idx,
            line_off,
            line.len() as u32,
            local_idx,
        ));
        local_idx += 1;
    }
    Ok(ChunkParsed {
        chroms,
        buckets,
        total_recs: local_idx,
    })
}

fn render_chrom_bucket(
    recs: &mut [ChromRec],
    bufs: &[&[u8]],
    unique: bool,
    duplicates: bool,
) -> Vec<u8> {
    if recs.is_empty() {
        return Vec::new();
    }
    if unique || duplicates {
        recs.sort_unstable_by(|a, b| {
            a.start
                .cmp(&b.start)
                .then_with(|| a.end.cmp(&b.end))
                .then_with(|| a.line(bufs).cmp(b.line(bufs)))
                .then_with(|| a.orig_idx.cmp(&b.orig_idx))
        });
    } else {
        radix_sort_chrom_recs(recs);
    }

    let sample_n = recs.len().min(64);
    let sample_bytes: usize = recs[..sample_n]
        .iter()
        .map(|r| r.line_len as usize + 1)
        .sum();
    let est_bytes = (sample_bytes / sample_n.max(1)).saturating_mul(recs.len());
    let mut out = Vec::with_capacity(est_bytes.saturating_add(est_bytes / 16));
    if !unique && !duplicates {
        for r in recs.iter() {
            out.extend_from_slice(r.line(bufs));
            out.push(b'\n');
        }
    } else if unique {
        let mut prev: Option<&[u8]> = None;
        for r in recs.iter() {
            let line = r.line(bufs);
            if prev != Some(line) {
                out.extend_from_slice(line);
                out.push(b'\n');
                prev = Some(line);
            }
        }
    } else {
        let mut i = 0;
        while i < recs.len() {
            let line = recs[i].line(bufs);
            let mut j = i + 1;
            while j < recs.len() && recs[j].line(bufs) == line {
                j += 1;
            }
            if j - i > 1 {
                for _ in i..j {
                    out.extend_from_slice(line);
                    out.push(b'\n');
                }
            }
            i = j;
        }
    }
    out
}

fn sort_in_memory(
    inputs: &[InputData],
    paths: &[String],
    threads: usize,
    unique: bool,
    duplicates: bool,
) -> Result<(), BedError> {
    let eff_threads = threads.max(1);
    let mut tasks: Vec<(u32, usize, usize)> = Vec::new();
    let chunks_per_file = if eff_threads == 1 {
        1
    } else {
        (eff_threads * 2).max(1)
    };
    for (fi, data) in inputs.iter().enumerate() {
        for (s, e) in split_chunks(data.as_bytes(), chunks_per_file) {
            tasks.push((fi as u32, s, e));
        }
    }

    if tasks.is_empty() {
        return Ok(());
    }

    let pool = if eff_threads > 1 {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(eff_threads)
                .build()
                .map_err(|e| BedError::Io(format!("failed to create thread pool: {e}")))?,
        )
    } else {
        None
    };

    let parsed_chunks: Vec<ChunkParsed<'_>> = if let Some(ref pool) = pool {
        pool.install(|| {
            tasks
                .par_iter()
                .map(|&(fi, s, e)| {
                    let buf = inputs[fi as usize].as_bytes();
                    parse_chunk(buf, s, e, fi, &paths[fi as usize])
                })
                .collect::<Result<Vec<_>, BedError>>()
        })?
    } else {
        tasks
            .iter()
            .map(|&(fi, s, e)| {
                let buf = inputs[fi as usize].as_bytes();
                parse_chunk(buf, s, e, fi, &paths[fi as usize])
            })
            .collect::<Result<Vec<_>, BedError>>()?
    };

    // Merge unique chromosome names and sort once in ASCII order.
    let mut global_map: FxHashMap<&[u8], usize> = FxHashMap::default();
    let mut global_chroms: Vec<&[u8]> = Vec::with_capacity(64);
    for ch in &parsed_chunks {
        for &name in &ch.chroms {
            if !global_map.contains_key(name) {
                let id = global_chroms.len();
                global_chroms.push(name);
                global_map.insert(name, id);
            }
        }
    }
    global_chroms.sort_unstable();
    let num_chroms = global_chroms.len();
    global_map.clear();
    for (rank, &name) in global_chroms.iter().enumerate() {
        global_map.insert(name, rank);
    }

    // Prefix offsets for global orig_idx so stability matches sequential input order.
    let mut chunk_base: Vec<u32> = Vec::with_capacity(parsed_chunks.len());
    let mut acc: u32 = 0;
    for ch in &parsed_chunks {
        chunk_base.push(acc);
        acc = acc.saturating_add(ch.total_recs);
    }

    // Precompute per-chrom exact counts and merge chunk buckets into global per-chrom buckets.
    let mut chrom_counts = vec![0usize; num_chroms];
    let chunk_remaps: Vec<Vec<usize>> = parsed_chunks
        .iter()
        .map(|ch| {
            ch.chroms
                .iter()
                .enumerate()
                .map(|(li, &name)| {
                    let gid = global_map[name];
                    chrom_counts[gid] += ch.buckets[li].len();
                    gid
                })
                .collect()
        })
        .collect();

    let mut global_buckets: Vec<Vec<ChromRec>> = vec![Vec::new(); num_chroms];
    let mut reserved = vec![false; num_chroms];

    for (ci, ch) in parsed_chunks.into_iter().enumerate() {
        let base = chunk_base[ci];
        let remap = &chunk_remaps[ci];
        for (li, mut b) in ch.buckets.into_iter().enumerate() {
            let gid = remap[li];
            if base > 0 {
                for r in &mut b {
                    r.orig_idx = r.orig_idx.wrapping_add(base);
                }
            }
            if global_buckets[gid].is_empty() && b.len() == chrom_counts[gid] {
                global_buckets[gid] = b;
                reserved[gid] = true;
            } else {
                if !reserved[gid] {
                    global_buckets[gid].reserve_exact(chrom_counts[gid]);
                    reserved[gid] = true;
                }
                global_buckets[gid].extend_from_slice(&b);
            }
        }
    }

    let bufs: Vec<&[u8]> = inputs.iter().map(|d| d.as_bytes()).collect();
    let stdout = io::stdout();
    let mut lock = stdout.lock();

    if let Some(ref pool) = pool {
        let rendered: Vec<Vec<u8>> = pool.install(|| {
            global_buckets
                .par_iter_mut()
                .map(|recs| {
                    let out = render_chrom_bucket(recs, &bufs, unique, duplicates);
                    recs.clear();
                    recs.shrink_to_fit();
                    out
                })
                .collect()
        });
        for buf in rendered {
            if !buf.is_empty() {
                lock.write_all(&buf)?;
            }
        }
    } else {
        for recs in global_buckets.iter_mut() {
            let buf = render_chrom_bucket(recs, &bufs, unique, duplicates);
            if !buf.is_empty() {
                lock.write_all(&buf)?;
            }
            recs.clear();
            recs.shrink_to_fit();
        }
    }

    lock.flush()?;
    Ok(())
}

#[derive(Eq, PartialEq)]
struct MergeItem {
    chrom: Vec<u8>,
    start: u64,
    end: u64,
    line: Vec<u8>,
    chunk_idx: usize,
    seq: u64,
    sort_by_line: bool,
}

impl Ord for MergeItem {
    fn cmp(&self, other: &Self) -> Ordering {
        let ord = self
            .chrom
            .cmp(&other.chrom)
            .then_with(|| self.start.cmp(&other.start))
            .then_with(|| self.end.cmp(&other.end))
            .then_with(|| {
                if self.sort_by_line {
                    self.line.cmp(&other.line)
                } else {
                    Ordering::Equal
                }
            })
            .then_with(|| self.chunk_idx.cmp(&other.chunk_idx))
            .then_with(|| self.seq.cmp(&other.seq));
        ord.reverse()
    }
}

impl PartialOrd for MergeItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn sort_external(
    inputs: &[InputData],
    paths: &[String],
    max_mem: u64,
    tmpdir: Option<&str>,
    threads: usize,
    unique: bool,
    duplicates: bool,
) -> Result<(), BedError> {
    let base_tmp = tmpdir
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let pid = std::process::id();
    let run_dir = base_tmp.join(format!("bedops_fast_sort_{pid}"));
    fs::create_dir_all(&run_dir)
        .map_err(|e| BedError::Io(format!("cannot create temp dir: {e}")))?;

    let chunk_limit = (max_mem / 2).max(4 * 1024 * 1024) as usize;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| BedError::Io(format!("failed to create thread pool: {e}")))?;

    let mut chunk_files: Vec<PathBuf> = Vec::new();
    let mut run_id: usize = 0;

    let res = (|| -> Result<(), BedError> {
        for (fi, data) in inputs.iter().enumerate() {
            let buf = data.as_bytes();
            let mut pos = 0usize;
            while pos < buf.len() {
                let mut end = (pos + chunk_limit).min(buf.len());
                if end < buf.len() {
                    if let Some(rel) = memchr(b'\n', &buf[end..]) {
                        end = end + rel + 1;
                    } else {
                        end = buf.len();
                    }
                }
                let slice = &buf[pos..end];
                pos = end;
                if slice.is_empty() {
                    continue;
                }
                let mut parsed = parse_chunk(slice, 0, slice.len(), fi as u32, &paths[fi])?;
                let mut order: Vec<usize> = (0..parsed.chroms.len()).collect();
                order.sort_unstable_by(|&a, &b| parsed.chroms[a].cmp(parsed.chroms[b]));
                let slices = [slice];
                pool.install(|| {
                    parsed.buckets.par_iter_mut().for_each(|recs| {
                        if unique || duplicates {
                            recs.par_sort_unstable_by(|a, b| {
                                a.start
                                    .cmp(&b.start)
                                    .then_with(|| a.end.cmp(&b.end))
                                    .then_with(|| {
                                        let la = &slices[0][a.line_off()..a.line_off() + a.line_len as usize];
                                        let lb = &slices[0][b.line_off()..b.line_off() + b.line_len as usize];
                                        la.cmp(lb)
                                    })
                                    .then_with(|| a.orig_idx.cmp(&b.orig_idx))
                            });
                        } else {
                            recs.par_sort_unstable_by_key(|r| (r.start, r.end, r.orig_idx));
                        }
                    });
                });

                let cpath = run_dir.join(format!("chunk_{run_id:05}.bed"));
                run_id += 1;
                let f = File::create(&cpath)?;
                let mut w = BufWriter::with_capacity(256 * 1024, f);
                for &cid in &order {
                    for r in &parsed.buckets[cid] {
                        w.write_all(&slice[r.line_off()..r.line_off() + r.line_len as usize])?;
                        w.write_all(b"\n")?;
                    }
                }
                w.flush()?;
                chunk_files.push(cpath);
            }
        }

        let mut readers: Vec<BufReader<File>> = Vec::with_capacity(chunk_files.len());
        let mut heap: BinaryHeap<MergeItem> = BinaryHeap::new();
        let mut seqs: Vec<u64> = vec![0; chunk_files.len()];
        let sort_by_line = unique || duplicates;

        for (ci, cpath) in chunk_files.iter().enumerate() {
            let mut r = BufReader::with_capacity(64 * 1024, File::open(cpath)?);
            let mut line = Vec::new();
            if r.read_until(b'\n', &mut line)? > 0 {
                if line.last() == Some(&b'\n') {
                    line.pop();
                }
                let rec = parse_bed_line(&line, "chunk", 1)?;
                heap.push(MergeItem {
                    chrom: rec.chrom.to_vec(),
                    start: rec.start,
                    end: rec.end,
                    line,
                    chunk_idx: ci,
                    seq: 0,
                    sort_by_line,
                });
                seqs[ci] = 1;
            }
            readers.push(r);
        }

        let stdout = io::stdout();
        let mut out = OutBuf::new(stdout.lock());
        let mut prev_line: Option<Vec<u8>> = None;
        let mut dup_buf: Vec<Vec<u8>> = Vec::new();

        while let Some(item) = heap.pop() {
            let ci = item.chunk_idx;
            if !unique && !duplicates {
                out.write_line(&item.line)?;
            } else if unique {
                if prev_line.as_deref() != Some(item.line.as_slice()) {
                    out.write_line(&item.line)?;
                    prev_line = Some(item.line);
                }
            } else {
                if let Some(last) = dup_buf.last() {
                    if last != &item.line {
                        if dup_buf.len() > 1 {
                            for l in &dup_buf {
                                out.write_line(l)?;
                            }
                        }
                        dup_buf.clear();
                    }
                }
                dup_buf.push(item.line);
            }

            let mut next_line = Vec::new();
            if readers[ci].read_until(b'\n', &mut next_line)? > 0 {
                if next_line.last() == Some(&b'\n') {
                    next_line.pop();
                }
                let rec = parse_bed_line(&next_line, "chunk", 1)?;
                let seq = seqs[ci];
                seqs[ci] += 1;
                heap.push(MergeItem {
                    chrom: rec.chrom.to_vec(),
                    start: rec.start,
                    end: rec.end,
                    line: next_line,
                    chunk_idx: ci,
                    seq,
                    sort_by_line,
                });
            }
        }
        if duplicates && dup_buf.len() > 1 {
            for l in &dup_buf {
                out.write_line(l)?;
            }
        }
        out.flush()
    })();

    let _ = fs::remove_dir_all(&run_dir);
    res
}

pub fn run(args: &[String]) -> Result<(), BedError> {
    let mut max_mem: Option<u64> = None;
    let mut tmpdir: Option<String> = None;
    let mut check_sort = false;
    let mut unique = false;
    let mut duplicates = false;
    let mut threads = default_threads();
    let mut files: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                print_help();
                return Ok(());
            }
            "--version" | "-V" => {
                println!("sort-bed (bedops-fast {})", crate::VERSION);
                return Ok(());
            }
            "--check-sort" => check_sort = true,
            "--unique" => unique = true,
            "--duplicates" => duplicates = true,
            "--max-mem" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--max-mem requires a value".into()))?;
                max_mem = Some(parse_mem_bytes(v)?);
            }
            "--tmpdir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--tmpdir requires a path".into()))?;
                tmpdir = Some(v.clone());
            }
            "--threads" | "-j" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--threads requires a positive integer".into()))?;
                let n: usize = v
                    .parse()
                    .map_err(|_| BedError::Usage(format!("invalid --threads value '{v}'")))?;
                if n == 0 {
                    return Err(BedError::Usage("--threads must be >= 1".into()));
                }
                threads = n;
            }
            "-" => files.push("-".into()),
            s if s.starts_with("--") => {
                return Err(BedError::Usage(format!("unknown option '{s}' for sort-bed")));
            }
            _ => files.push(args[i].clone()),
        }
        i += 1;
    }

    if unique && duplicates {
        return Err(BedError::Usage(
            "--unique and --duplicates cannot be used together".into(),
        ));
    }

    if files.is_empty() {
        return Err(BedError::Usage(
            "sort-bed requires at least one input BED file (or '-' for stdin)".into(),
        ));
    }

    let mut inputs = Vec::with_capacity(files.len());
    let mut total_bytes: u64 = 0;
    for path in &files {
        let data = InputData::open(path)?;
        total_bytes += data.as_bytes().len() as u64;
        inputs.push(data);
    }

    if check_sort {
        return check_sort_files(&inputs, &files);
    }

    if let Some(limit) = max_mem {
        if total_bytes.saturating_mul(2) > limit {
            return sort_external(
                &inputs,
                &files,
                limit,
                tmpdir.as_deref(),
                threads,
                unique,
                duplicates,
            );
        }
    }

    sort_in_memory(&inputs, &files, threads, unique, duplicates)
}
