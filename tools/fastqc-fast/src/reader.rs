use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Condvar, Mutex};

use flate2::bufread::MultiGzDecoder;
use memchr::memchr;

use crate::config::{Config, SeqFormat};
use crate::stats::{
    build_final_report, FinalReport, FrozenOverRepSet, OverRepBuilder, WorkerStats,
};

const READS_PER_CHUNK: usize = 4000; // divisible by 10 (PerTile) and 50 (Kmer)
const STREAM_BUF_SIZE: usize = 1 << 20; // 1 MiB reusable read buffer
const GZ_BUF_SIZE: usize = 512 * 1024; // 512 KiB compressed input buffer
const PARALLEL_PREAD_MIN_SIZE: u64 = 2 << 20; // 2 MiB threshold for parallel pread sharding

struct FastqChunk {
    data: Vec<u8>,
    start_idx_1based: u64,
}

struct ChunkQueue {
    buf: Mutex<(VecDeque<FastqChunk>, bool)>,
    pool: Mutex<Vec<Vec<u8>>>,
    not_empty: Condvar,
    not_full: Condvar,
    capacity: usize,
}

impl ChunkQueue {
    fn new(capacity: usize) -> Self {
        Self {
            buf: Mutex::new((VecDeque::with_capacity(capacity), false)),
            pool: Mutex::new(Vec::with_capacity(capacity)),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            capacity,
        }
    }

    fn take_buf(&self, min_cap: usize) -> Vec<u8> {
        if let Some(mut v) = self.pool.lock().unwrap().pop() {
            v.clear();
            if v.capacity() < min_cap {
                v.reserve(min_cap - v.capacity());
            }
            v
        } else {
            Vec::with_capacity(min_cap)
        }
    }

    fn recycle_buf(&self, mut v: Vec<u8>) {
        v.clear();
        let mut p = self.pool.lock().unwrap();
        if p.len() < self.capacity + 2 {
            p.push(v);
        }
    }

    fn push(&self, chunk: FastqChunk) -> bool {
        let mut g = self.buf.lock().unwrap();
        while !g.1 && g.0.len() >= self.capacity {
            g = self.not_full.wait(g).unwrap();
        }
        if g.1 {
            drop(g);
            self.recycle_buf(chunk.data);
            return false;
        }
        g.0.push_back(chunk);
        self.not_empty.notify_one();
        true
    }

    fn close(&self) {
        let mut g = self.buf.lock().unwrap();
        g.1 = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }

    fn pop(&self) -> Option<FastqChunk> {
        let mut g = self.buf.lock().unwrap();
        loop {
            if let Some(c) = g.0.pop_front() {
                self.not_full.notify_one();
                return Some(c);
            }
            if g.1 {
                return None;
            }
            g = self.not_empty.wait(g).unwrap();
        }
    }
}

fn resolve_format(input: &str, cfg: &Config) -> SeqFormat {
    if cfg.format != SeqFormat::Auto {
        return cfg.format.clone();
    }
    let lower = input.to_ascii_lowercase();
    if lower.ends_with(".bam") {
        SeqFormat::Bam
    } else if lower.ends_with(".sam") {
        SeqFormat::Sam
    } else {
        SeqFormat::Fastq
    }
}

fn open_input_reader(input: &str) -> io::Result<(Box<dyn Read + Send>, bool)> {
    if input == "stdin" || input == "-" {
        return Ok((Box::new(io::stdin()), false));
    }
    let mut f = File::open(input)?;
    let mut magic = [0u8; 2];
    let n = f.read(&mut magic)?;
    let is_gz = n == 2 && magic[0] == 0x1f && magic[1] == 0x8b;
    let chained = io::Cursor::new(magic[..n].to_vec()).chain(f);
    if is_gz {
        let br = BufReader::with_capacity(GZ_BUF_SIZE, chained);
        Ok((Box::new(MultiGzDecoder::new(br)), true))
    } else {
        Ok((Box::new(chained), false))
    }
}

#[inline(always)]
fn trim_cr(slice: &[u8]) -> &[u8] {
    if slice.last() == Some(&b'\r') {
        &slice[..slice.len() - 1]
    } else {
        slice
    }
}

enum OverRepTarget<'a> {
    Build(&'a mut OverRepBuilder),
    Frozen(&'a FrozenOverRepSet),
}

/// Single-pass zero-copy FASTQ parser over `data[..valid]`.
/// Processes every complete 4-line FASTQ record in-place and returns `(bytes_consumed, next_idx_1based)`.
/// If `eof` is true, also consumes a final record lacking a trailing newline.
#[inline]
fn process_fastq_inplace(
    data: &[u8],
    eof: bool,
    start_idx_1based: u64,
    casava_filter: bool,
    stats: &mut WorkerStats,
    mut overrep: OverRepTarget<'_>,
) -> Result<(usize, u64), String> {
    let mut pos = 0usize;
    let len = data.len();
    let mut idx = start_idx_1based;

    while pos < len {
        // Skip empty lines (matching FastQFile.java)
        let b = data[pos];
        if b == b'\n' || b == b'\r' {
            pos += 1;
            continue;
        }
        let rec_start = pos;

        // Line 1: header
        let nl1 = match memchr(b'\n', &data[pos..]) {
            Some(off) => pos + off,
            None => {
                if eof {
                    return Err("Ran out of data in the middle of a fastq entry".to_string());
                } else {
                    pos = rec_start;
                }
                break;
            }
        };
        let hdr = trim_cr(&data[pos..nl1]);
        if !hdr.starts_with(b"@") {
            return Err("ID line didn't start with '@'".to_string());
        }
        let p2 = nl1 + 1;

        // Line 2: sequence (always scan with SIMD memchr; never skip bytes speculatively)
        let nl2 = match memchr(b'\n', &data[p2..]) {
            Some(off) => p2 + off,
            None => {
                if eof {
                    return Err("Ran out of data in the middle of a fastq entry".to_string());
                }
                pos = rec_start;
                break;
            }
        };
        let seq = trim_cr(&data[p2..nl2]);
        let p3 = nl2 + 1;

        // Line 3: '+' line
        let nl3 = if p3 + 1 < len && data[p3] == b'+' && data[p3 + 1] == b'\n' {
            p3 + 1
        } else {
            match memchr(b'\n', &data[p3..]) {
                Some(off) => p3 + off,
                None => {
                    if eof {
                        return Err("Ran out of data in the middle of a fastq entry".to_string());
                    }
                    pos = rec_start;
                    break;
                }
            }
        };
        if p3 >= nl3 || data[p3] != b'+' {
            return Err("Midline didn't start with '+'".to_string());
        }
        let p4 = nl3 + 1;

        // Line 4: quality (always scan with SIMD memchr; never skip bytes speculatively)
        let nl4 = match memchr(b'\n', &data[p4..]) {
            Some(off) => p4 + off,
            None => {
                if eof {
                    if p4 >= len {
                        return Err("Ran out of data in the middle of a fastq entry".to_string());
                    }
                    len
                } else {
                    pos = rec_start;
                    break;
                }
            }
        };
        let qual = trim_cr(&data[p4..nl4]);
        pos = if nl4 < len { nl4 + 1 } else { len };

        if casava_filter && hdr.windows(3).any(|w| w == b":Y:") {
            stats.filtered_sequences += 1;
            continue;
        }

        match &mut overrep {
            OverRepTarget::Build(b) => {
                stats.process_read(hdr, seq, qual, idx, Some(&mut **b), None);
            }
            OverRepTarget::Frozen(f) => {
                stats.process_read(hdr, seq, qual, idx, None, Some(*f));
            }
        }
        idx += 1;
    }
    Ok((pos, idx))
}

/// Find the byte offset of the first valid FASTQ record starting at or after `approx_off`
/// within `file` (up to `file_size`).
/// Verifies that the candidate line starts with `@`, followed by seq line, followed by `+` line,
/// followed by quality line of the exact same length as seq!
fn find_record_boundary(file: &File, approx_off: u64, file_size: u64) -> io::Result<u64> {
    if approx_off == 0 || approx_off >= file_size {
        return Ok(approx_off.min(file_size));
    }
    let window = 65536usize.min((file_size - approx_off) as usize);
    let mut buf = vec![0u8; window];
    let n = file.read_at(&mut buf, approx_off)?;
    let data = &buf[..n];

    // Candidate line starts: start after each '\n' (since approx_off is mid-file)
    let mut search = 0usize;
    while let Some(nl) = memchr(b'\n', &data[search..]) {
        let cand = search + nl + 1;
        search = cand;
        if cand >= n {
            break;
        }
        if data[cand] != b'@' {
            continue;
        }
        // Check 4-line FASTQ structure: @hdr \n seq \n +... \n qual \n (and next '@' or EOF)
        let Some(e1) = memchr(b'\n', &data[cand..]).map(|o| cand + o) else {
            break;
        };
        let s2 = e1 + 1;
        let Some(e2) = memchr(b'\n', &data[s2..]).map(|o| s2 + o) else {
            break;
        };
        let seq_len = trim_cr(&data[s2..e2]).len();
        let s3 = e2 + 1;
        if s3 >= n || data[s3] != b'+' {
            continue;
        }
        let Some(e3) = memchr(b'\n', &data[s3..]).map(|o| s3 + o) else {
            break;
        };
        let s4 = e3 + 1;
        let Some(e4) = memchr(b'\n', &data[s4..]).map(|o| s4 + o) else {
            break;
        };
        let qual_len = trim_cr(&data[s4..e4]).len();
        if seq_len != qual_len {
            continue;
        }
        let s5 = e4 + 1;
        // Verify next record also begins with '@' (eliminates false positives when qual starts with '@')
        if s5 < n {
            let mut k = s5;
            while k < n && (data[k] == b'\n' || data[k] == b'\r') {
                k += 1;
            }
            if k < n && data[k] != b'@' {
                continue;
            }
        }
        return Ok(approx_off + cand as u64);
    }
    Ok(file_size)
}

/// Count exact number of FASTQ records in `file[start..end]` using fast 1 MiB `pread` chunks.
fn count_records_in_range(file: &File, start: u64, end: u64) -> io::Result<u64> {
    let mut buf = vec![0u8; 256 * 1024];
    let mut off = start;
    let mut non_empty_lines = 0u64;
    let mut line_has_content = false;

    while off < end {
        let to_read = ((end - off) as usize).min(buf.len());
        let n = file.read_at(&mut buf[..to_read], off)?;
        if n == 0 {
            break;
        }
        let data = &buf[..n];
        let mut p = 0usize;
        while let Some(rel) = memchr(b'\n', &data[p..]) {
            let nl = p + rel;
            if nl > p {
                // Check if slice has anything other than '\r'
                if nl - p > 1 || data[p] != b'\r' {
                    line_has_content = true;
                }
            }
            if line_has_content {
                non_empty_lines += 1;
                line_has_content = false;
            }
            p = nl + 1;
        }
        if p < n && (n - p > 1 || data[p] != b'\r') {
            line_has_content = true;
        }
        off += n as u64;
    }
    if line_has_content {
        non_empty_lines += 1;
    }
    Ok(non_empty_lines / 4)
}

/// Process plain FASTQ byte range `file[start..end]` in-place with zero copies!
fn process_plain_range(
    file: &File,
    start: u64,
    end: u64,
    start_idx_1based: u64,
    stats: &mut WorkerStats,
    frozen_overrep: &FrozenOverRepSet,
) -> Result<(), String> {
    const PLAIN_CHUNK: usize = 512 * 1024;
    let mut buf = vec![0u8; PLAIN_CHUNK * 2];
    let mut valid = 0usize;
    let mut off = start;
    let mut next_idx = start_idx_1based;

    while off < end || valid > 0 {
        while off < end && valid < PLAIN_CHUNK {
            if buf.len() < valid + PLAIN_CHUNK {
                buf.resize(valid + PLAIN_CHUNK, 0);
            }
            let to_read = ((end - off) as usize).min(buf.len() - valid);
            let n = file
                .read_at(&mut buf[valid..valid + to_read], off)
                .map_err(|e| format!("pread error: {}", e))?;
            if n == 0 {
                off = end;
                break;
            }
            valid += n;
            off += n as u64;
        }
        let eof = off >= end;
        let (consumed, new_idx) = process_fastq_inplace(
            &buf[..valid],
            eof,
            next_idx,
            false,
            stats,
            OverRepTarget::Frozen(frozen_overrep),
        )?;
        next_idx = new_idx;
        if consumed == 0 {
            if eof {
                break;
            }
            // Need larger buffer for a giant single read
            let new_len = buf.len() * 2;
            buf.resize(new_len, 0);
            let to_read = ((end - off) as usize).min(buf.len() - valid);
            let n = file
                .read_at(&mut buf[valid..valid + to_read], off)
                .map_err(|e| format!("pread error: {}", e))?;
            valid += n;
            off += n as u64;
            continue;
        }
        buf.copy_within(consumed..valid, 0);
        valid -= consumed;
    }
    Ok(())
}

/// Fast zero-copy parallel `pread` path for plain uncompressed FASTQ files when `-t > 1`.
fn analyze_plain_fastq_parallel(
    file: File,
    file_size: u64,
    display_name: String,
    cfg: &Config,
    worker_threads: usize,
) -> Result<FinalReport, String> {
    // Phase A: serially read prefix via pread until OverRep freezes (8,000 unique seqs)
    // and tile_split_pos is determined. Typically takes ~3 MB (<3 ms).
    let mut main_stats = WorkerStats::new(cfg, -2, false);
    let mut overrep = OverRepBuilder::new();
    let mut buf = vec![0u8; STREAM_BUF_SIZE];
    let mut valid = 0usize;
    let mut file_off = 0u64;
    let mut next_idx = 1u64;

    while !overrep.frozen || (main_stats.tile_split_pos == -2 && !main_stats.tile_disabled) {
        if file_off < file_size && valid < STREAM_BUF_SIZE / 2 {
            let to_read = ((file_size - file_off) as usize).min(buf.len() - valid);
            let n = file
                .read_at(&mut buf[valid..valid + to_read], file_off)
                .map_err(|e| format!("Read error: {}", e))?;
            valid += n;
            file_off += n as u64;
        }
        let eof = file_off >= file_size;
        if valid == 0 && eof {
            return Ok(build_final_report(display_name, main_stats, &overrep, cfg));
        }
        let (consumed, new_idx) = process_fastq_inplace(
            &buf[..valid],
            eof,
            next_idx,
            false,
            &mut main_stats,
            OverRepTarget::Build(&mut overrep),
        )?;
        next_idx = new_idx;
        if consumed == 0 {
            if eof {
                return Ok(build_final_report(display_name, main_stats, &overrep, cfg));
            }
            let new_len = buf.len() * 2;
            buf.resize(new_len, 0);
            continue;
        }
        buf.copy_within(consumed..valid, 0);
        valid -= consumed;
    }

    // Exact file offset where Phase A stopped (at a clean FASTQ record boundary!)
    let phase_b_start = file_off - valid as u64;
    if phase_b_start >= file_size {
        return Ok(build_final_report(display_name, main_stats, &overrep, cfg));
    }

    // Compute worker byte boundaries aligned to FASTQ records
    let rem = file_size - phase_b_start;
    let n_shards = worker_threads.min(((rem / (256 * 1024)) as usize).max(1));
    let mut bounds = Vec::with_capacity(n_shards + 1);
    bounds.push(phase_b_start);
    for s in 1..n_shards {
        let approx = phase_b_start + (rem * s as u64) / n_shards as u64;
        let b = find_record_boundary(&file, approx, file_size)
            .map_err(|e| format!("Boundary seek error: {}", e))?;
        if b > *bounds.last().unwrap() && b < file_size {
            bounds.push(b);
        }
    }
    bounds.push(file_size);
    let actual_shards = bounds.len() - 1;

    // Pass 1 (parallel, ~1.5 ms for 165 MB): count exact records per shard to compute exact
    // 1-based global_idx for 100% bit-exact mod-10 (PerTile) and mod-50 (Kmer) sampling!
    let mut shard_counts = vec![0u64; actual_shards];
    if actual_shards > 1 {
        let count_errs: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|scope| {
            let file_ref = &file;
            let bounds_ref = &bounds;
            let errs_ref = &count_errs;
            for (s_idx, cnt_slot) in shard_counts.iter_mut().enumerate() {
                // Last shard doesn't need its count for prefix sum!
                if s_idx + 1 == actual_shards {
                    continue;
                }
                let s0 = bounds_ref[s_idx];
                let s1 = bounds_ref[s_idx + 1];
                scope.spawn(move || match count_records_in_range(file_ref, s0, s1) {
                    Ok(c) => *cnt_slot = c,
                    Err(e) => *errs_ref.lock().unwrap() = Some(format!("Count error: {}", e)),
                });
            }
        });
        if let Some(e) = count_errs.into_inner().unwrap() {
            return Err(e);
        }
    }

    let mut shard_starts = Vec::with_capacity(actual_shards);
    let mut cur_idx = next_idx;
    for &cnt in shard_counts.iter().take(actual_shards) {
        shard_starts.push(cur_idx);
        cur_idx += cnt;
    }

    // Pass 2 (parallel zero-copy pread + SIMD compute across all workers!)
    let frozen = overrep.freeze();
    let locked_tile_split = main_stats.tile_split_pos;
    let worker_results: Mutex<Vec<Result<WorkerStats, String>>> = Mutex::new(Vec::new());

    std::thread::scope(|scope| {
        let file_ref = &file;
        let bounds_ref = &bounds;
        let starts_ref = &shard_starts;
        let fr_ref = &frozen;
        let res_ref = &worker_results;
        for s in 0..actual_shards {
            let s0 = bounds_ref[s];
            let s1 = bounds_ref[s + 1];
            let start_idx = starts_ref[s];
            scope.spawn(move || {
                let mut local = WorkerStats::new(cfg, locked_tile_split, true);
                let r = process_plain_range(file_ref, s0, s1, start_idx, &mut local, fr_ref);
                local.finalize_local();
                let mut g = res_ref.lock().unwrap();
                match r {
                    Ok(()) => g.push(Ok(local)),
                    Err(e) => g.push(Err(e)),
                }
            });
        }
    });

    for r in worker_results.into_inner().unwrap() {
        main_stats.merge_from(r?);
    }

    Ok(build_final_report(display_name, main_stats, &overrep, cfg))
}

/// Streaming FASTQ chunker with pooled buffer recycling (used for `.fastq.gz` `-t > 1`).
struct FastqChunkReader<R: Read> {
    reader: R,
    buf: Vec<u8>,
    valid: usize,
    eof: bool,
    last_seq_len: usize,
}

impl<R: Read> FastqChunkReader<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            buf: vec![0u8; STREAM_BUF_SIZE * 2],
            valid: 0,
            eof: false,
            last_seq_len: 0,
        }
    }

    fn fill(&mut self) -> io::Result<()> {
        if self.eof {
            return Ok(());
        }
        while self.valid < STREAM_BUF_SIZE {
            if self.buf.len() < self.valid + STREAM_BUF_SIZE {
                self.buf.resize(self.valid + STREAM_BUF_SIZE, 0);
            }
            let n = self.reader.read(&mut self.buf[self.valid..])?;
            if n == 0 {
                self.eof = true;
                break;
            }
            self.valid += n;
        }
        Ok(())
    }

    fn next_chunk_into(
        &mut self,
        max_reads: usize,
        out: &mut Vec<u8>,
    ) -> io::Result<Option<usize>> {
        self.fill()?;
        if self.valid == 0 {
            return Ok(None);
        }

        let mut pos = 0usize;
        let mut records = 0usize;

        while records < max_reads {
            if !self.eof && self.valid - pos < 4096 {
                if records == 0 {
                    self.buf.copy_within(pos..self.valid, 0);
                    self.valid -= pos;
                    pos = 0;
                    if self.buf.len() < self.valid + STREAM_BUF_SIZE {
                        self.buf.resize(self.valid + STREAM_BUF_SIZE, 0);
                    }
                    let n = self.reader.read(&mut self.buf[self.valid..])?;
                    if n == 0 {
                        self.eof = true;
                    } else {
                        self.valid += n;
                    }
                } else {
                    break;
                }
            }

            while pos < self.valid && (self.buf[pos] == b'\n' || self.buf[pos] == b'\r') {
                pos += 1;
            }
            if pos >= self.valid {
                break;
            }

            let rec_start = pos;
            let nl1 = match memchr(b'\n', &self.buf[pos..self.valid]) {
                Some(off) => pos + off,
                None => {
                    if self.eof {
                        pos = self.valid;
                        break;
                    }
                    if records == 0 {
                        let old_len = self.buf.len();
                        self.buf.resize(old_len * 2, 0);
                        let n = self.reader.read(&mut self.buf[self.valid..])?;
                        if n == 0 {
                            self.eof = true;
                        } else {
                            self.valid += n;
                        }
                        continue;
                    }
                    pos = rec_start;
                    break;
                }
            };
            let p2 = nl1 + 1;

            let nl2 = match memchr(b'\n', &self.buf[p2..self.valid]) {
                Some(off) => p2 + off,
                None => {
                    if self.eof {
                        pos = rec_start;
                        break;
                    }
                    if records == 0 {
                        let old_len = self.buf.len();
                        self.buf.resize(old_len * 2, 0);
                        let n = self.reader.read(&mut self.buf[self.valid..])?;
                        if n == 0 {
                            self.eof = true;
                        } else {
                            self.valid += n;
                        }
                        continue;
                    }
                    pos = rec_start;
                    break;
                }
            };
            let _ = self.last_seq_len;
            let p3 = nl2 + 1;

            let nl3 = if p3 + 1 < self.valid && self.buf[p3] == b'+' && self.buf[p3 + 1] == b'\n' {
                p3 + 1
            } else {
                match memchr(b'\n', &self.buf[p3..self.valid]) {
                    Some(off) => p3 + off,
                    None => {
                        if self.eof {
                            pos = rec_start;
                            break;
                        }
                        if records == 0 {
                            let old_len = self.buf.len();
                            self.buf.resize(old_len * 2, 0);
                            let n = self.reader.read(&mut self.buf[self.valid..])?;
                            if n == 0 {
                                self.eof = true;
                            } else {
                                self.valid += n;
                            }
                            continue;
                        }
                        pos = rec_start;
                        break;
                    }
                }
            };
            let p4 = nl3 + 1;

            let nl4 = match memchr(b'\n', &self.buf[p4..self.valid]) {
                Some(off) => p4 + off,
                None => {
                    if self.eof {
                        pos = self.valid;
                        records += 1;
                        break;
                    }
                    if records == 0 {
                        let old_len = self.buf.len();
                        self.buf.resize(old_len * 2, 0);
                        let n = self.reader.read(&mut self.buf[self.valid..])?;
                        if n == 0 {
                            self.eof = true;
                        } else {
                            self.valid += n;
                        }
                        continue;
                    }
                    pos = rec_start;
                    break;
                }
            };

            pos = nl4 + 1;
            records += 1;
        }

        if pos == 0 {
            return Ok(None);
        }

        // Zero-copy swap: hand `self.buf[..pos]` directly to the worker and copy only the tiny
        // trailing partial record (`self.valid - pos` bytes) into the recycled buffer `out`.
        let tail_len = self.valid - pos;
        out.clear();
        if tail_len > 0 {
            out.extend_from_slice(&self.buf[pos..self.valid]);
        }
        std::mem::swap(&mut self.buf, out);
        out.truncate(pos);
        self.valid = tail_len;
        Ok(Some(records))
    }
}

fn analyze_fastq(
    input: &str,
    display_name: String,
    cfg: &Config,
    worker_threads: usize,
) -> Result<FinalReport, String> {
    let casava_filter = cfg.casava && !cfg.nofilter;

    // Fast path: plain uncompressed regular FASTQ file with -t > 1 -> parallel zero-copy pread!
    if worker_threads > 1 && !casava_filter && input != "stdin" && input != "-" {
        if let Ok(mut f) = File::open(input) {
            if let Ok(meta) = f.metadata() {
                if meta.is_file() && meta.len() >= PARALLEL_PREAD_MIN_SIZE {
                    let mut magic = [0u8; 2];
                    let n = f.read(&mut magic).unwrap_or(0);
                    let is_gz = n == 2 && magic[0] == 0x1f && magic[1] == 0x8b;
                    if !is_gz {
                        return analyze_plain_fastq_parallel(
                            f,
                            meta.len(),
                            display_name,
                            cfg,
                            worker_threads,
                        );
                    }
                }
            }
        }
    }

    let (mut reader, _is_gz) = open_input_reader(input)
        .map_err(|e| format!("Failed to open '{}': {}", input, e))?;

    // Single-threaded or casava-filtered: zero-copy single-pass in-place streaming!
    if worker_threads <= 1 || casava_filter {
        let mut buf = vec![0u8; STREAM_BUF_SIZE * 2];
        let mut valid = 0usize;
        let mut eof = false;
        let mut stats = WorkerStats::new(cfg, -2, false);
        let mut overrep = OverRepBuilder::new();
        let mut next_idx = 1u64;

        while !eof || valid > 0 {
            while !eof && valid < STREAM_BUF_SIZE {
                if buf.len() < valid + STREAM_BUF_SIZE {
                    buf.resize(valid + STREAM_BUF_SIZE, 0);
                }
                let n = reader
                    .read(&mut buf[valid..])
                    .map_err(|e| format!("Read error on '{}': {}", input, e))?;
                if n == 0 {
                    eof = true;
                    break;
                }
                valid += n;
            }
            if valid == 0 && eof {
                break;
            }
            let (consumed, new_idx) = process_fastq_inplace(
                &buf[..valid],
                eof,
                next_idx,
                casava_filter,
                &mut stats,
                OverRepTarget::Build(&mut overrep),
            )?;
            next_idx = new_idx;
            if consumed == 0 {
                if eof {
                    break;
                }
                let new_len = buf.len() * 2;
                buf.resize(new_len, 0);
                let n = reader
                    .read(&mut buf[valid..])
                    .map_err(|e| format!("Read error on '{}': {}", input, e))?;
                if n == 0 {
                    eof = true;
                } else {
                    valid += n;
                }
                continue;
            }
            buf.copy_within(consumed..valid, 0);
            valid -= consumed;
        }
        return Ok(build_final_report(display_name, stats, &overrep, cfg));
    }

    // Multi-threaded streaming path for `.fastq.gz` / stdin:
    // Decompressor thread overlaps zlib-rs decompression with parallel SIMD workers using pooled buffers!
    let mut chunk_reader = FastqChunkReader::new(reader);
    let mut main_stats = WorkerStats::new(cfg, -2, false);
    let mut overrep = OverRepBuilder::new();
    let mut next_idx = 1u64;
    let mut phase_a_buf = Vec::with_capacity(STREAM_BUF_SIZE);

    while !overrep.frozen || (main_stats.tile_split_pos == -2 && !main_stats.tile_disabled) {
        match chunk_reader
            .next_chunk_into(READS_PER_CHUNK, &mut phase_a_buf)
            .map_err(|e| format!("Read error on '{}': {}", input, e))?
        {
            Some(_recs) => {
                let (_, new_idx) = process_fastq_inplace(
                    &phase_a_buf,
                    true,
                    next_idx,
                    false,
                    &mut main_stats,
                    OverRepTarget::Build(&mut overrep),
                )?;
                next_idx = new_idx;
            }
            None => {
                return Ok(build_final_report(display_name, main_stats, &overrep, cfg));
            }
        }
    }

    // Phase B: fan out chunks with recycled buffer pool (bounded low RSS, zero mmap churn!)
    let frozen = overrep.freeze();
    let locked_tile_split = main_stats.tile_split_pos;
    // Cap queue depth to keep RSS tiny even at -t 16
    let queue_cap = (worker_threads + 2).min(12);
    let queue = Arc::new(ChunkQueue::new(queue_cap));
    let worker_results: Mutex<Vec<Result<WorkerStats, String>>> = Mutex::new(Vec::new());

    // For a single .fastq.gz stream, 3-4 SIMD workers already saturate a single zlib-rs decompressor;
    // cap active consumer workers at min(worker_threads, 6) so we don't spawn idle threads.
    let active_workers = worker_threads.min(6);

    std::thread::scope(|scope| {
        for _ in 0..active_workers {
            let q = Arc::clone(&queue);
            let fr = Arc::clone(&frozen);
            let res_lock = &worker_results;
            scope.spawn(move || {
                let mut local = WorkerStats::new(cfg, locked_tile_split, true);
                let mut err: Option<String> = None;
                while let Some(chunk) = q.pop() {
                    if let Err(e) = process_fastq_inplace(
                        &chunk.data,
                        true,
                        chunk.start_idx_1based,
                        false,
                        &mut local,
                        OverRepTarget::Frozen(&fr),
                    ) {
                        err = Some(e);
                        q.recycle_buf(chunk.data);
                        q.close();
                        break;
                    }
                    q.recycle_buf(chunk.data);
                }
                local.finalize_local();
                let mut guard = res_lock.lock().unwrap();
                if let Some(e) = err {
                    guard.push(Err(e));
                } else {
                    guard.push(Ok(local));
                }
            });
        }

        let mut prod_err: Option<String> = None;
        loop {
            let mut cbuf = queue.take_buf(STREAM_BUF_SIZE);
            match chunk_reader.next_chunk_into(READS_PER_CHUNK, &mut cbuf) {
                Ok(Some(recs)) => {
                    let start = next_idx;
                    next_idx += recs as u64;
                    if !queue.push(FastqChunk {
                        data: cbuf,
                        start_idx_1based: start,
                    }) {
                        break;
                    }
                }
                Ok(None) => {
                    queue.recycle_buf(cbuf);
                    break;
                }
                Err(e) => {
                    queue.recycle_buf(cbuf);
                    prod_err = Some(format!("Read error on '{}': {}", input, e));
                    break;
                }
            }
        }
        queue.close();
        if let Some(e) = prod_err {
            worker_results.lock().unwrap().push(Err(e));
        }
    });

    for r in worker_results.into_inner().unwrap() {
        main_stats.merge_from(r?);
    }

    Ok(build_final_report(display_name, main_stats, &overrep, cfg))
}

fn revcomp_in_place(seq: &mut [u8]) {
    seq.reverse();
    for b in seq.iter_mut() {
        *b = match b.to_ascii_uppercase() {
            b'A' => b'T',
            b'T' => b'A',
            b'C' => b'G',
            b'G' => b'C',
            other => other,
        };
    }
}

#[inline]
fn parse_u16_ascii(bytes: &[u8]) -> u16 {
    let mut val = 0u32;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return 0;
        }
        val = val * 10 + (b - b'0') as u32;
    }
    val.min(u16::MAX as u32) as u16
}

#[inline]
fn next_tab_field<'a>(line: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    if *pos > line.len() {
        return None;
    }
    let start = *pos;
    match memchr(b'\t', &line[start..]) {
        Some(off) => {
            *pos = start + off + 1;
            Some(&line[start..start + off])
        }
        None => {
            *pos = line.len() + 1;
            Some(&line[start..])
        }
    }
}

struct SamScratch {
    seq_buf: Vec<u8>,
    qual_buf: Vec<u8>,
}

impl SamScratch {
    fn new() -> Self {
        Self {
            seq_buf: Vec::new(),
            qual_buf: Vec::new(),
        }
    }
}

/// Process a single SAM line slice in-place. Zero-copy for forward reads (`flag & 16 == 0`).
#[inline]
fn process_sam_line(
    rec: &[u8],
    idx: &mut u64,
    only_mapped: bool,
    scratch: &mut SamScratch,
    stats: &mut WorkerStats,
    mut overrep: OverRepTarget<'_>,
) {
    if rec.is_empty() || rec[0] == b'@' || rec.iter().all(|b| b.is_ascii_whitespace()) {
        return;
    }
    let mut p = 0usize;
    let qname = match next_tab_field(rec, &mut p) {
        Some(s) => s,
        None => return,
    };
    let flag = match next_tab_field(rec, &mut p) {
        Some(s) => parse_u16_ascii(s),
        None => return,
    };
    if only_mapped && (flag & 4) != 0 {
        return;
    }
    // Skip fields 2..8 (RNAME, POS, MAPQ, CIGAR, RNEXT, PNEXT, TLEN)
    for _ in 0..7 {
        if next_tab_field(rec, &mut p).is_none() {
            return;
        }
    }
    let seq_bytes = match next_tab_field(rec, &mut p) {
        Some(s) => s,
        None => return,
    };
    let qual_bytes = match next_tab_field(rec, &mut p) {
        Some(s) => s,
        None => return,
    };
    let qual_missing = qual_bytes == b"*" && seq_bytes.len() != 1;
    let (seq_ref, qual_ref): (&[u8], &[u8]) = if (flag & 16) != 0 {
        scratch.seq_buf.clear();
        scratch.seq_buf.extend_from_slice(seq_bytes);
        revcomp_in_place(&mut scratch.seq_buf);
        scratch.qual_buf.clear();
        if !qual_missing {
            scratch.qual_buf.extend_from_slice(qual_bytes);
            scratch.qual_buf.reverse();
        }
        (scratch.seq_buf.as_slice(), scratch.qual_buf.as_slice())
    } else if qual_missing {
        (seq_bytes, &[])
    } else {
        (seq_bytes, qual_bytes)
    };
    match &mut overrep {
        OverRepTarget::Build(b) => {
            stats.process_read(qname, seq_ref, qual_ref, *idx, Some(b), None);
        }
        OverRepTarget::Frozen(f) => {
            stats.process_read(qname, seq_ref, qual_ref, *idx, None, Some(f));
        }
    }
    *idx += 1;
}

/// Process plain SAM byte slice in-place, returning `(bytes_consumed, next_idx_1based)`.
#[inline]
fn process_sam_inplace(
    data: &[u8],
    eof: bool,
    start_idx_1based: u64,
    only_mapped: bool,
    scratch: &mut SamScratch,
    stats: &mut WorkerStats,
    mut overrep: OverRepTarget<'_>,
) -> (usize, u64) {
    let mut pos = 0usize;
    let len = data.len();
    let mut idx = start_idx_1based;
    while pos < len {
        let nl = match memchr(b'\n', &data[pos..]) {
            Some(off) => pos + off,
            None => {
                if eof {
                    let rec = trim_cr(&data[pos..len]);
                    let target = match &mut overrep {
                        OverRepTarget::Build(b) => OverRepTarget::Build(b),
                        OverRepTarget::Frozen(f) => OverRepTarget::Frozen(f),
                    };
                    process_sam_line(rec, &mut idx, only_mapped, scratch, stats, target);
                    pos = len;
                }
                break;
            }
        };
        let rec = trim_cr(&data[pos..nl]);
        let target = match &mut overrep {
            OverRepTarget::Build(b) => OverRepTarget::Build(b),
            OverRepTarget::Frozen(f) => OverRepTarget::Frozen(f),
        };
        process_sam_line(rec, &mut idx, only_mapped, scratch, stats, target);
        pos = nl + 1;
    }
    (pos, idx)
}

fn find_newline_boundary(file: &File, approx_off: u64, file_size: u64) -> io::Result<u64> {
    if approx_off == 0 || approx_off >= file_size {
        return Ok(approx_off.min(file_size));
    }
    let window = 65536usize.min((file_size - approx_off) as usize);
    let mut buf = vec![0u8; window];
    let n = file.read_at(&mut buf, approx_off)?;
    match memchr(b'\n', &buf[..n]) {
        Some(off) => Ok(approx_off + off as u64 + 1),
        None => Ok(file_size),
    }
}

fn count_sam_records_in_range(file: &File, start: u64, end: u64) -> io::Result<u64> {
    let mut buf = vec![0u8; 256 * 1024];
    let mut carry: Vec<u8> = Vec::new();
    let mut off = start;
    let mut count = 0u64;

    let is_valid = |raw: &[u8]| -> bool {
        let rec = trim_cr(raw);
        if rec.is_empty() || rec[0] == b'@' || rec.iter().all(|b| b.is_ascii_whitespace()) {
            return false;
        }
        let mut p = 0usize;
        for _ in 0..11 {
            if next_tab_field(rec, &mut p).is_none() {
                return false;
            }
        }
        true
    };

    while off < end {
        let to_read = ((end - off) as usize).min(buf.len());
        let n = file.read_at(&mut buf[..to_read], off)?;
        if n == 0 {
            break;
        }
        let data = &buf[..n];
        let mut p = 0usize;
        while let Some(rel) = memchr(b'\n', &data[p..]) {
            let nl = p + rel;
            if carry.is_empty() {
                if is_valid(&data[p..nl]) {
                    count += 1;
                }
            } else {
                carry.extend_from_slice(&data[p..nl]);
                if is_valid(&carry) {
                    count += 1;
                }
                carry.clear();
            }
            p = nl + 1;
        }
        if p < n {
            carry.extend_from_slice(&data[p..n]);
        }
        off += n as u64;
    }
    if !carry.is_empty() && is_valid(&carry) {
        count += 1;
    }
    Ok(count)
}

fn process_sam_range(
    file: &File,
    start: u64,
    end: u64,
    start_idx_1based: u64,
    stats: &mut WorkerStats,
    frozen_overrep: &FrozenOverRepSet,
) -> Result<(), String> {
    const PLAIN_CHUNK: usize = 512 * 1024;
    let mut buf = vec![0u8; PLAIN_CHUNK * 2];
    let mut valid = 0usize;
    let mut off = start;
    let mut next_idx = start_idx_1based;
    let mut scratch = SamScratch::new();

    while off < end || valid > 0 {
        while off < end && valid < PLAIN_CHUNK {
            if buf.len() < valid + PLAIN_CHUNK {
                buf.resize(valid + PLAIN_CHUNK, 0);
            }
            let to_read = ((end - off) as usize).min(buf.len() - valid);
            let n = file
                .read_at(&mut buf[valid..valid + to_read], off)
                .map_err(|e| format!("SAM pread error: {}", e))?;
            if n == 0 {
                off = end;
                break;
            }
            valid += n;
            off += n as u64;
        }
        let eof = off >= end;
        let (consumed, new_idx) = process_sam_inplace(
            &buf[..valid],
            eof,
            next_idx,
            false,
            &mut scratch,
            stats,
            OverRepTarget::Frozen(frozen_overrep),
        );
        next_idx = new_idx;
        if consumed == 0 {
            if eof {
                break;
            }
            let new_len = buf.len() * 2;
            buf.resize(new_len, 0);
            let to_read = ((end - off) as usize).min(buf.len() - valid);
            let n = file
                .read_at(&mut buf[valid..valid + to_read], off)
                .map_err(|e| format!("SAM pread error: {}", e))?;
            valid += n;
            off += n as u64;
            continue;
        }
        buf.copy_within(consumed..valid, 0);
        valid -= consumed;
    }
    Ok(())
}

fn analyze_sam_parallel(
    file: File,
    file_size: u64,
    display_name: String,
    cfg: &Config,
    worker_threads: usize,
) -> Result<FinalReport, String> {
    let mut main_stats = WorkerStats::new(cfg, -2, false);
    let mut overrep = OverRepBuilder::new();
    let mut buf = vec![0u8; STREAM_BUF_SIZE];
    let mut valid = 0usize;
    let mut file_off = 0u64;
    let mut next_idx = 1u64;
    let mut scratch = SamScratch::new();

    while !overrep.frozen || (main_stats.tile_split_pos == -2 && !main_stats.tile_disabled) {
        if file_off < file_size && valid < STREAM_BUF_SIZE / 2 {
            let to_read = ((file_size - file_off) as usize).min(buf.len() - valid);
            let n = file
                .read_at(&mut buf[valid..valid + to_read], file_off)
                .map_err(|e| format!("SAM read error: {}", e))?;
            valid += n;
            file_off += n as u64;
        }
        let eof = file_off >= file_size;
        if valid == 0 && eof {
            return Ok(build_final_report(display_name, main_stats, &overrep, cfg));
        }
        let (consumed, new_idx) = process_sam_inplace(
            &buf[..valid],
            eof,
            next_idx,
            false,
            &mut scratch,
            &mut main_stats,
            OverRepTarget::Build(&mut overrep),
        );
        next_idx = new_idx;
        if consumed == 0 {
            if eof {
                return Ok(build_final_report(display_name, main_stats, &overrep, cfg));
            }
            let new_len = buf.len() * 2;
            buf.resize(new_len, 0);
            continue;
        }
        buf.copy_within(consumed..valid, 0);
        valid -= consumed;
    }

    let phase_b_start = file_off - valid as u64;
    if phase_b_start >= file_size {
        return Ok(build_final_report(display_name, main_stats, &overrep, cfg));
    }

    let rem = file_size - phase_b_start;
    let n_shards = worker_threads.min(((rem / (256 * 1024)) as usize).max(1));
    let mut bounds = Vec::with_capacity(n_shards + 1);
    bounds.push(phase_b_start);
    for s in 1..n_shards {
        let approx = phase_b_start + (rem * s as u64) / n_shards as u64;
        let b = find_newline_boundary(&file, approx, file_size)
            .map_err(|e| format!("SAM boundary seek error: {}", e))?;
        if b > *bounds.last().unwrap() && b < file_size {
            bounds.push(b);
        }
    }
    bounds.push(file_size);
    let actual_shards = bounds.len() - 1;

    let mut shard_counts = vec![0u64; actual_shards];
    if actual_shards > 1 {
        let count_errs: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|scope| {
            let file_ref = &file;
            let bounds_ref = &bounds;
            let errs_ref = &count_errs;
            for (s_idx, cnt_slot) in shard_counts.iter_mut().enumerate() {
                if s_idx + 1 == actual_shards {
                    continue;
                }
                let s0 = bounds_ref[s_idx];
                let s1 = bounds_ref[s_idx + 1];
                scope.spawn(move || match count_sam_records_in_range(file_ref, s0, s1) {
                    Ok(c) => *cnt_slot = c,
                    Err(e) => *errs_ref.lock().unwrap() = Some(format!("SAM count error: {}", e)),
                });
            }
        });
        if let Some(e) = count_errs.into_inner().unwrap() {
            return Err(e);
        }
    }

    let mut shard_starts = Vec::with_capacity(actual_shards);
    let mut cur_idx = next_idx;
    for &cnt in shard_counts.iter().take(actual_shards) {
        shard_starts.push(cur_idx);
        cur_idx += cnt;
    }

    let frozen = overrep.freeze();
    let locked_tile_split = main_stats.tile_split_pos;
    let worker_results: Mutex<Vec<Result<WorkerStats, String>>> = Mutex::new(Vec::new());

    std::thread::scope(|scope| {
        let file_ref = &file;
        let bounds_ref = &bounds;
        let starts_ref = &shard_starts;
        let fr_ref = &frozen;
        let res_ref = &worker_results;
        for s in 0..actual_shards {
            let s0 = bounds_ref[s];
            let s1 = bounds_ref[s + 1];
            let start_idx = starts_ref[s];
            scope.spawn(move || {
                let mut local = WorkerStats::new(cfg, locked_tile_split, true);
                let r = process_sam_range(file_ref, s0, s1, start_idx, &mut local, fr_ref);
                local.finalize_local();
                let mut g = res_ref.lock().unwrap();
                match r {
                    Ok(()) => g.push(Ok(local)),
                    Err(e) => g.push(Err(e)),
                }
            });
        }
    });

    for r in worker_results.into_inner().unwrap() {
        main_stats.merge_from(r?);
    }

    Ok(build_final_report(display_name, main_stats, &overrep, cfg))
}

fn analyze_sam(
    input: &str,
    display_name: String,
    cfg: &Config,
    only_mapped: bool,
    worker_threads: usize,
) -> Result<FinalReport, String> {
    if worker_threads > 1 && !only_mapped && input != "stdin" && input != "-" {
        if let Ok(mut f) = File::open(input) {
            if let Ok(meta) = f.metadata() {
                if meta.is_file() && meta.len() >= PARALLEL_PREAD_MIN_SIZE {
                    let mut magic = [0u8; 2];
                    let n = f.read(&mut magic).unwrap_or(0);
                    let is_gz = n == 2 && magic[0] == 0x1f && magic[1] == 0x8b;
                    if !is_gz {
                        return analyze_sam_parallel(
                            f,
                            meta.len(),
                            display_name,
                            cfg,
                            worker_threads,
                        );
                    }
                }
            }
        }
    }

    let (reader, _) = open_input_reader(input)
        .map_err(|e| format!("Failed to open '{}': {}", input, e))?;
    let mut br = BufReader::with_capacity(1 << 20, reader);
    let mut stats = WorkerStats::new(cfg, -2, false);
    let mut overrep = OverRepBuilder::new();
    let mut line: Vec<u8> = Vec::with_capacity(4096);
    let mut scratch = SamScratch::new();
    let mut idx = 1u64;

    loop {
        line.clear();
        let n = br
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("SAM read error: {}", e))?;
        if n == 0 {
            break;
        }
        let mut rec = line.as_slice();
        while let Some(&b) = rec.last() {
            if b == b'\n' || b == b'\r' {
                rec = &rec[..rec.len() - 1];
            } else {
                break;
            }
        }
        process_sam_line(
            rec,
            &mut idx,
            only_mapped,
            &mut scratch,
            &mut stats,
            OverRepTarget::Build(&mut overrep),
        );
    }

    Ok(build_final_report(display_name, stats, &overrep, cfg))
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> io::Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        let n = r.read(&mut buf[filled..])?;
        if n == 0 {
            if filled == 0 {
                return Ok(false);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Truncated BAM record",
            ));
        }
        filled += n;
    }
    Ok(true)
}

fn analyze_bam(
    input: &str,
    display_name: String,
    cfg: &Config,
    only_mapped: bool,
) -> Result<FinalReport, String> {
    let (mut reader, _) = open_input_reader(input)
        .map_err(|e| format!("Failed to open '{}': {}", input, e))?;
    let mut magic = [0u8; 4];
    reader
        .read_exact(&mut magic)
        .map_err(|e| format!("Failed to read BAM header: {}", e))?;
    if &magic != b"BAM\x01" {
        return Err("Not a valid BAM file (missing BAM\\x01 magic)".to_string());
    }
    let mut u32b = [0u8; 4];
    reader
        .read_exact(&mut u32b)
        .map_err(|e| format!("BAM header error: {}", e))?;
    let l_text = u32::from_le_bytes(u32b) as usize;
    let mut skip_buf = vec![0u8; l_text];
    reader
        .read_exact(&mut skip_buf)
        .map_err(|e| format!("BAM header text error: {}", e))?;
    reader
        .read_exact(&mut u32b)
        .map_err(|e| format!("BAM n_ref error: {}", e))?;
    let n_ref = u32::from_le_bytes(u32b);
    for _ in 0..n_ref {
        reader
            .read_exact(&mut u32b)
            .map_err(|e| format!("BAM ref l_name error: {}", e))?;
        let l_name = u32::from_le_bytes(u32b) as usize;
        skip_buf.resize(l_name + 4, 0);
        reader
            .read_exact(&mut skip_buf)
            .map_err(|e| format!("BAM ref entry error: {}", e))?;
    }

    const BAM_BASES: [u8; 16] = *b"=ACMGRSVTWYHKDBN";
    let mut stats = WorkerStats::new(cfg, -2, false);
    let mut overrep = OverRepBuilder::new();
    let mut rec_buf = Vec::new();
    let mut seq_buf = Vec::new();
    let mut qual_buf = Vec::new();
    let mut idx = 1u64;

    while read_exact_or_eof(&mut reader, &mut u32b).map_err(|e| format!("BAM error: {}", e))? {
        let block_size = u32::from_le_bytes(u32b) as usize;
        if block_size < 32 {
            return Err("Invalid BAM record size".to_string());
        }
        rec_buf.resize(block_size, 0);
        reader
            .read_exact(&mut rec_buf)
            .map_err(|e| format!("BAM record read error: {}", e))?;
        let l_read_name = rec_buf[8] as usize;
        let n_cigar_op = u16::from_le_bytes([rec_buf[12], rec_buf[13]]) as usize;
        let flag = u16::from_le_bytes([rec_buf[14], rec_buf[15]]);
        let l_seq = u32::from_le_bytes([rec_buf[16], rec_buf[17], rec_buf[18], rec_buf[19]]) as usize;

        if only_mapped && (flag & 4) != 0 {
            continue;
        }

        let name_end = (32 + l_read_name).min(block_size);
        let qname = if name_end > 32 && rec_buf[name_end - 1] == 0 {
            &rec_buf[32..name_end - 1]
        } else {
            &rec_buf[32..name_end]
        };
        let seq_off = 32 + l_read_name + n_cigar_op * 4;
        let seq_bytes_len = l_seq.div_ceil(2);
        let qual_off = seq_off + seq_bytes_len;
        if qual_off + l_seq > block_size {
            continue;
        }

        seq_buf.clear();
        seq_buf.reserve(l_seq);
        for i in 0..l_seq {
            let byte = rec_buf[seq_off + (i >> 1)];
            let nibble = if (i & 1) == 0 { byte >> 4 } else { byte & 0x0F };
            seq_buf.push(BAM_BASES[nibble as usize]);
        }

        qual_buf.clear();
        let all_ff = l_seq > 0 && rec_buf[qual_off..qual_off + l_seq].iter().all(|&b| b == 0xFF);
        if !all_ff {
            qual_buf.reserve(l_seq);
            for &q in &rec_buf[qual_off..qual_off + l_seq] {
                qual_buf.push(q.saturating_add(33));
            }
        }

        if (flag & 16) != 0 {
            revcomp_in_place(&mut seq_buf);
            qual_buf.reverse();
        }

        stats.process_read(
            qname,
            &seq_buf,
            &qual_buf,
            idx,
            Some(&mut overrep),
            None,
        );
        idx += 1;
    }

    Ok(build_final_report(display_name, stats, &overrep, cfg))
}

pub fn analyze_file(
    input: &str,
    display_name: String,
    cfg: &Config,
    worker_threads: usize,
) -> Result<FinalReport, String> {
    match resolve_format(input, cfg) {
        SeqFormat::Fastq | SeqFormat::Auto => {
            analyze_fastq(input, display_name, cfg, worker_threads)
        }
        SeqFormat::Sam => analyze_sam(input, display_name, cfg, false, worker_threads),
        SeqFormat::SamMapped => analyze_sam(input, display_name, cfg, true, worker_threads),
        SeqFormat::Bam => analyze_bam(input, display_name, cfg, false),
        SeqFormat::BamMapped => analyze_bam(input, display_name, cfg, true),
    }
}
