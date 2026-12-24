mod align;
mod cli;
mod gzip;
mod index;
mod sam;
mod seqio;
mod simd;

use crate::align::{
    align_batch_gpu_slices, align_encoded_cpu, emit_paired_bytes, emit_single_bytes, encode_read,
    ReadSlice, WorkerScratch,
};
use crate::cli::{AlignArgs, Command, IndexArgs, VERSION};
use crate::index::GenomeIndex;
use crate::sam::write_sam_header;
use crate::simd::{DeviceMode, MmapFile};
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

enum InputBytes {
    Mapped(MmapFile),
    Owned(Vec<u8>),
}

impl InputBytes {
    fn open(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 2];
        let n = f.read(&mut magic)?;
        let is_gz = (n == 2 && gzip::is_gzip_magic(&magic))
            || path.extension().and_then(|e| e.to_str()) == Some("gz");
        if is_gz {
            let mut raw = Vec::new();
            let mut f2 = File::open(path)?;
            f2.read_to_end(&mut raw)?;
            let dec = gzip::decompress_gzip_bytes(&raw)?;
            Ok(InputBytes::Owned(dec))
        } else {
            Ok(InputBytes::Mapped(MmapFile::open(path)?))
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            InputBytes::Mapped(m) => m.as_slice(),
            InputBytes::Owned(v) => v.as_slice(),
        }
    }
}

#[inline(always)]
fn read_line_slice<'a>(data: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    if *pos >= data.len() {
        return None;
    }
    let start = *pos;
    let rel = simd::find_byte(&data[start..], b'\n');
    let end = match rel {
        Some(r) => {
            *pos = start + r + 1;
            if r > 0 && unsafe { *data.get_unchecked(start + r - 1) } == b'\r' {
                start + r - 1
            } else {
                start + r
            }
        }
        None => {
            *pos = data.len();
            if data.len() > start && data[data.len() - 1] == b'\r' {
                data.len() - 1
            } else {
                data.len()
            }
        }
    };
    Some(unsafe { data.get_unchecked(start..end) })
}

#[inline]
fn parse_qname<'a>(header: &'a [u8]) -> &'a [u8] {
    let mut s = if header.first() == Some(&b'@') || header.first() == Some(&b'>') {
        &header[1..]
    } else {
        header
    };
    if let Some(ws) = s.iter().position(|&b| b == b' ' || b == b'\t') {
        s = &s[..ws];
    }
    if s.ends_with(b"/1") || s.ends_with(b"/2") {
        s = &s[..s.len() - 2];
    }
    s
}

#[inline]
fn next_fastq_slice<'a>(data: &'a [u8], pos: &mut usize) -> Option<ReadSlice<'a>> {
    let header = loop {
        let l = read_line_slice(data, pos)?;
        if !l.is_empty() {
            break l;
        }
    };
    let seq = read_line_slice(data, pos)?;
    let _plus = read_line_slice(data, pos)?;
    let qual = read_line_slice(data, pos)?;
    Some(ReadSlice {
        name: parse_qname(header),
        seq,
        qual: if qual.len() == seq.len() { qual } else { seq },
    })
}

fn partition_paired_fast(d1: &[u8], d2: &[u8], target_chunks: usize) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    if d1.is_empty() || d2.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let c1 = partition_fastq_fast(d1, target_chunks);
    let c2 = partition_fastq_fast(d2, target_chunks);
    if c1.len() == c2.len() && c1.iter().zip(c2.iter()).all(|(&(s1, _), &(s2, _))| {
        let mut p1 = s1;
        let mut p2 = s2;
        match (read_line_slice(d1, &mut p1), read_line_slice(d2, &mut p2)) {
            (Some(h1), Some(h2)) => parse_qname(h1) == parse_qname(h2),
            _ => false,
        }
    }) {
        return (c1, c2);
    }
    // Safe lockstep fallback for variable-length paired FASTQs
    let mut r1_chunks = Vec::new();
    let mut r2_chunks = Vec::new();
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    let rpc = 2048usize;
    while p1 < d1.len() && p2 < d2.len() {
        let s1 = p1;
        let s2 = p2;
        let mut n = 0usize;
        while n < rpc && p1 < d1.len() && p2 < d2.len() {
            if next_fastq_slice(d1, &mut p1).is_none() || next_fastq_slice(d2, &mut p2).is_none() {
                break;
            }
            n += 1;
        }
        if n > 0 {
            r1_chunks.push((s1, p1));
            r2_chunks.push((s2, p2));
        }
    }
    (r1_chunks, r2_chunks)
}
/// and advances <=4 lines to a verified 4-line record header (`@` with `+` 2 lines later).
fn partition_fastq_fast(data: &[u8], target_chunks: usize) -> Vec<(usize, usize)> {
    if data.is_empty() {
        return Vec::new();
    }
    if target_chunks <= 1 || data.len() < 65536 {
        return vec![(0, data.len())];
    }
    let mut bounds = Vec::with_capacity(target_chunks + 1);
    bounds.push(0usize);
    let step = data.len() / target_chunks;
    for k in 1..target_chunks {
        let mut p = k * step;
        if p <= *bounds.last().unwrap() {
            continue;
        }
        // Align to next newline
        if let Some(nl) = data[p..].iter().position(|&b| b == b'\n') {
            p += nl + 1;
        } else {
            break;
        }
        // Walk forward up to 8 lines to find a genuine `@` header whose line+2 starts with `+`
        let mut found = None;
        for _ in 0..8 {
            if p >= data.len() {
                break;
            }
            let mut probe = p;
            if data[probe] == b'@' {
                if read_line_slice(data, &mut probe).is_some()
                    && read_line_slice(data, &mut probe).is_some()
                {
                    if let Some(plus_line) = read_line_slice(data, &mut probe) {
                        if plus_line.first() == Some(&b'+') {
                            found = Some(p);
                            break;
                        }
                    }
                }
            }
            if let Some(nl) = data[p..].iter().position(|&b| b == b'\n') {
                p += nl + 1;
            } else {
                break;
            }
        }
        if let Some(off) = found {
            if off > *bounds.last().unwrap() {
                bounds.push(off);
            }
        }
    }
    bounds.push(data.len());
    bounds.windows(2).map(|w| (w[0], w[1])).collect()
}

fn extract_rg_id(rg: Option<&str>) -> Option<String> {
    let s = rg?;
    if s.starts_with("@RG") {
        for field in s.split('\t') {
            if let Some(id) = field.strip_prefix("ID:") {
                return Some(id.to_string());
            }
        }
        None
    } else {
        Some(s.to_string())
    }
}

fn open_output(path: Option<&Path>) -> io::Result<Box<dyn Write + Send>> {
    match path {
        Some(p) => Ok(Box::new(File::create(p)?)),
        None => Ok(Box::new(BufWriter::with_capacity(2 << 20, io::stdout()))),
    }
}

fn run_index(args: IndexArgs) -> Result<(), String> {
    let eff = simd::init(args.simd);
    eprintln!(
        "[snap-fast] index: seed={} slack={} threads={} simd={} device={:?}",
        args.seed_size, args.slack, args.threads, eff, args.device
    );
    let idx = GenomeIndex::build(
        &args.fasta,
        args.seed_size,
        args.slack,
        args.padding,
        &args.term_chars,
        args.break_on_space,
        args.threads,
    )
    .map_err(|e| format!("failed building index: {e}"))?;
    idx.save(&args.out_dir)
        .map_err(|e| format!("failed saving index: {e}"))?;
    eprintln!(
        "[snap-fast] indexed {} chroms, {} bp, {} unique seeds, {} hits -> {}",
        idx.chroms.len(),
        idx.genome().len(),
        idx.num_entries,
        idx.num_hits,
        args.out_dir.display()
    );
    Ok(())
}

fn maybe_init_gpu(idx: &GenomeIndex, device: DeviceMode) -> bool {
    if device != DeviceMode::Gpu {
        return false;
    }
    if !simd::cuda_load_near_exe() {
        eprintln!("[snap-fast] warning: --device gpu requested, no CUDA plugin loaded; falling back to CPU");
        return false;
    }
    if !simd::cuda_upload_index(idx.genome(), &[], &[], 0, &[], idx.seed_size as u32) {
        eprintln!("[snap-fast] warning: CUDA index upload failed; falling back to CPU");
        simd::cuda_free();
        return false;
    }
    eprintln!("[snap-fast] GPU active: {}", simd::cuda_info());
    true
}

fn run_single(args: AlignArgs, cmd_line: &str) -> Result<(), String> {
    let eff = simd::init(args.simd);
    let idx = GenomeIndex::load(&args.index_dir)
        .map_err(|e| format!("failed loading index from {}: {e}", args.index_dir.display()))?;
    let use_gpu = maybe_init_gpu(&idx, args.device);
    let rg_id = extract_rg_id(args.read_group.as_deref());
    let rg_bytes = rg_id.as_deref().map(|s| s.as_bytes());

    let mut out = open_output(args.output.as_deref())
        .map_err(|e| format!("failed opening output: {e}"))?;
    let mut hdr = Vec::with_capacity(1024);
    write_sam_header(&mut hdr, &idx, cmd_line, args.read_group.as_deref());
    out.write_all(&hdr).map_err(|e| format!("write error: {e}"))?;

    let mut total_reads = 0u64;
    let mut total_mapped = 0u64;

    for input_path in &args.inputs {
        let ib = InputBytes::open(input_path)
            .map_err(|e| format!("failed opening {}: {e}", input_path.display()))?;
        let data = ib.as_slice();
        let records_per_chunk = if use_gpu { 16384 } else { 4096 };
        let chunks = if use_gpu {
            partition_fastq_fast(data, (data.len() / (2 * 1024 * 1024)).clamp(1, 32))
        } else {
            partition_fastq_fast(data, (args.threads * 2).max(1))
        };
        if chunks.is_empty() {
            continue;
        }

        if use_gpu {
            let mut ws = WorkerScratch::new();
            for (s, e) in chunks {
                let mut pos = s;
                let mut reads = Vec::with_capacity(records_per_chunk);
                while pos < e {
                    if let Some(r) = next_fastq_slice(data, &mut pos) {
                        reads.push(r);
                    } else {
                        break;
                    }
                }
                total_reads += reads.len() as u64;
                let mut sam_buf = Vec::with_capacity(reads.len() * 220);
                if let Some(results) = align_batch_gpu_slices(&idx, &reads, &args) {
                    for (rec, (enc, enc_rc, res)) in reads.iter().zip(results.iter()) {
                        if res.best.is_some() { total_mapped += 1; }
                        emit_single_bytes(&mut sam_buf, &idx, rec, enc, enc_rc, res, &args, rg_bytes, &mut ws.cigar1);
                    }
                } else {
                    for rec in &reads {
                        encode_read(rec.seq, &mut ws.enc, &mut ws.enc_rc);
                        let res = align_encoded_cpu(&idx, &ws.enc, &ws.enc_rc, &args, &mut ws.counts, &mut ws.cands, &mut ws.dists);
                        if res.best.is_some() { total_mapped += 1; }
                        emit_single_bytes(&mut sam_buf, &idx, rec, &ws.enc, &ws.enc_rc, &res, &args, rg_bytes, &mut ws.cigar1);
                    }
                }
                out.write_all(&sam_buf).map_err(|e| format!("write error: {e}"))?;
            }
        } else if args.threads <= 1 || chunks.len() == 1 {
            let mut ws = WorkerScratch::new();
            let mut sam_buf = Vec::with_capacity(512 << 10);
            for &(s, e) in &chunks {
                let mut pos = s;
                while pos < e {
                    let Some(rec) = next_fastq_slice(data, &mut pos) else { break; };
                    total_reads += 1;
                    encode_read(rec.seq, &mut ws.enc, &mut ws.enc_rc);
                    let res = align_encoded_cpu(&idx, &ws.enc, &ws.enc_rc, &args, &mut ws.counts, &mut ws.cands, &mut ws.dists);
                    if res.best.is_some() { total_mapped += 1; }
                    emit_single_bytes(&mut sam_buf, &idx, &rec, &ws.enc, &ws.enc_rc, &res, &args, rg_bytes, &mut ws.cigar1);
                    if sam_buf.len() >= (256 << 10) {
                        out.write_all(&sam_buf).map_err(|e| format!("write error: {e}"))?;
                        sam_buf.clear();
                    }
                }
            }
            if !sam_buf.is_empty() {
                out.write_all(&sam_buf).map_err(|e| format!("write error: {e}"))?;
            }
        } else {
            let n_chunks = chunks.len();
            let n_workers = args.threads.min(n_chunks).max(1);
            let next_idx = AtomicUsize::new(0);
            let ready_state: (std::sync::Mutex<Vec<Option<(Vec<u8>, u64, u64)>>>, std::sync::Condvar) = (
                std::sync::Mutex::new((0..n_chunks).map(|_| None).collect()),
                std::sync::Condvar::new(),
            );
            let mut wr_err: Option<String> = None;

            thread::scope(|scope| {
                let handles: Vec<_> = (0..n_workers)
                    .map(|_| {
                        let idx_ref = &idx;
                        let args_ref = &args;
                        let chunks_ref = &chunks;
                        let next_ref = &next_idx;
                        let ready_ref = &ready_state;
                        scope.spawn(move || {
                            let mut ws = WorkerScratch::new();
                            loop {
                                let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                                if ci >= chunks_ref.len() {
                                    break;
                                }
                                let (s, e) = chunks_ref[ci];
                                let mut pos = s;
                                let mut sam_buf = Vec::with_capacity((e - s).saturating_mul(2));
                                let mut nr = 0u64;
                                let mut nm = 0u64;
                                while pos < e {
                                    let Some(rec) = next_fastq_slice(data, &mut pos) else { break; };
                                    nr += 1;
                                    encode_read(rec.seq, &mut ws.enc, &mut ws.enc_rc);
                                    let res = align_encoded_cpu(
                                        idx_ref, &ws.enc, &ws.enc_rc, args_ref,
                                        &mut ws.counts, &mut ws.cands, &mut ws.dists,
                                    );
                                    if res.best.is_some() { nm += 1; }
                                    emit_single_bytes(
                                        &mut sam_buf, idx_ref, &rec, &ws.enc, &ws.enc_rc,
                                        &res, args_ref, rg_bytes, &mut ws.cigar1,
                                    );
                                }
                                let (lock, cvar) = ready_ref;
                                {
                                    let mut guard = lock.lock().unwrap();
                                    guard[ci] = Some((sam_buf, nr, nm));
                                }
                                cvar.notify_one();
                            }
                        })
                    })
                    .collect();

                // Pipeline ordered chunk writes while workers are still running.
                let (lock, cvar) = &ready_state;
                for ci in 0..n_chunks {
                    let (buf, nr, nm) = {
                        let mut guard = lock.lock().unwrap();
                        while guard[ci].is_none() {
                            guard = cvar.wait(guard).unwrap();
                        }
                        guard[ci].take().unwrap()
                    };
                    total_reads += nr;
                    total_mapped += nm;
                    if wr_err.is_none() {
                        if let Err(e) = out.write_all(&buf) {
                            wr_err = Some(format!("write error: {e}"));
                        }
                    }
                }
                for h in handles { h.join().unwrap(); }
            });
            if let Some(e) = wr_err {
                return Err(e);
            }
        }
    }

    out.flush().map_err(|e| format!("flush error: {e}"))?;
    if use_gpu {
        simd::cuda_free();
    }
    eprintln!(
        "[snap-fast] single: reads={} mapped={} ({:.2}%) simd={} threads={} device={}",
        total_reads,
        total_mapped,
        if total_reads > 0 { 100.0 * total_mapped as f64 / total_reads as f64 } else { 0.0 },
        eff,
        args.threads,
        if use_gpu { "gpu" } else { "cpu" }
    );
    Ok(())
}

fn run_paired(args: AlignArgs, cmd_line: &str) -> Result<(), String> {
    let eff = simd::init(args.simd);
    let idx = GenomeIndex::load(&args.index_dir)
        .map_err(|e| format!("failed loading index from {}: {e}", args.index_dir.display()))?;
    let use_gpu = maybe_init_gpu(&idx, args.device);
    let rg_id = extract_rg_id(args.read_group.as_deref());
    let rg_bytes = rg_id.as_deref().map(|s| s.as_bytes());

    let mut out = open_output(args.output.as_deref())
        .map_err(|e| format!("failed opening output: {e}"))?;
    let mut hdr = Vec::with_capacity(1024);
    write_sam_header(&mut hdr, &idx, cmd_line, args.read_group.as_deref());
    out.write_all(&hdr).map_err(|e| format!("write error: {e}"))?;

    let ib1 = InputBytes::open(&args.inputs[0])
        .map_err(|e| format!("failed opening {}: {e}", args.inputs[0].display()))?;
    let ib2 = InputBytes::open(&args.inputs[1])
        .map_err(|e| format!("failed opening {}: {e}", args.inputs[1].display()))?;
    let d1 = ib1.as_slice();
    let d2 = ib2.as_slice();

    let rpc = if use_gpu { 8192 } else { 2048 };
    let target_chunks = if use_gpu {
        (d1.len() / (2 * 1024 * 1024)).clamp(1, 32)
    } else {
        (args.threads * 2).max(1)
    };
    let (c1, c2) = partition_paired_fast(d1, d2, target_chunks);
    let n_chunks = c1.len().min(c2.len());
    let mut total_pairs = 0u64;
    let mut mapped_reads = 0u64;

    if n_chunks > 0 {
        let n_workers = if use_gpu { 1 } else { args.threads.min(n_chunks).max(1) };
        let next_idx = AtomicUsize::new(0);

        if use_gpu {
            let mut ws = WorkerScratch::new();
            for ci in 0..n_chunks {
                let (mut p1, e1) = c1[ci];
                let (mut p2, e2) = c2[ci];
                let mut r1s = Vec::with_capacity(rpc);
                let mut r2s = Vec::with_capacity(rpc);
                while p1 < e1 && p2 < e2 {
                    match (next_fastq_slice(d1, &mut p1), next_fastq_slice(d2, &mut p2)) {
                        (Some(a), Some(b)) => { r1s.push(a); r2s.push(b); }
                        _ => break,
                    }
                }
                let mut sam_buf = Vec::with_capacity(r1s.len() * 440);
                let np = r1s.len() as u64;
                let mut nm = 0u64;
                if let (Some(res1), Some(res2)) = (
                    align_batch_gpu_slices(&idx, &r1s, &args),
                    align_batch_gpu_slices(&idx, &r2s, &args),
                ) {
                    for i in 0..r1s.len() {
                        if res1[i].2.best.is_some() { nm += 1; }
                        if res2[i].2.best.is_some() { nm += 1; }
                        emit_paired_bytes(
                            &mut sam_buf, &idx, &r1s[i], &r2s[i],
                            &res1[i].0, &res1[i].1, &res2[i].0, &res2[i].1,
                            &res1[i].2, &res2[i].2, &args, rg_bytes,
                            &mut ws.cigar1, &mut ws.cigar2,
                        );
                    }
                }
                total_pairs += np;
                mapped_reads += nm;
                out.write_all(&sam_buf).map_err(|e| format!("write error: {e}"))?;
            }
        } else {
            let ready_state: (std::sync::Mutex<Vec<Option<(Vec<u8>, u64, u64)>>>, std::sync::Condvar) = (
                std::sync::Mutex::new((0..n_chunks).map(|_| None).collect()),
                std::sync::Condvar::new(),
            );
            let mut wr_err: Option<String> = None;
            thread::scope(|scope| {
                let handles: Vec<_> = (0..n_workers)
                    .map(|_| {
                        let idx_ref = &idx;
                        let args_ref = &args;
                        let c1_ref = &c1;
                        let c2_ref = &c2;
                        let next_ref = &next_idx;
                        let ready_ref = &ready_state;
                        scope.spawn(move || {
                            let mut ws = WorkerScratch::new();
                            loop {
                                let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                                if ci >= n_chunks {
                                    break;
                                }
                                let (mut p1, e1) = c1_ref[ci];
                                let (mut p2, e2) = c2_ref[ci];
                                let mut sam_buf = Vec::with_capacity(((e1 - p1) + (e2 - p2)).saturating_mul(2));
                                let mut np = 0u64;
                                let mut nm = 0u64;
                                while p1 < e1 && p2 < e2 {
                                    let (Some(r1), Some(r2)) = (next_fastq_slice(d1, &mut p1), next_fastq_slice(d2, &mut p2)) else { break; };
                                    np += 1;
                                    encode_read(r1.seq, &mut ws.enc, &mut ws.enc_rc);
                                    encode_read(r2.seq, &mut ws.enc2, &mut ws.enc2_rc);
                                    let res1 = align_encoded_cpu(
                                        idx_ref, &ws.enc, &ws.enc_rc, args_ref,
                                        &mut ws.counts, &mut ws.cands, &mut ws.dists,
                                    );
                                    let res2 = align_encoded_cpu(
                                        idx_ref, &ws.enc2, &ws.enc2_rc, args_ref,
                                        &mut ws.counts, &mut ws.cands2, &mut ws.dists2,
                                    );
                                    if res1.best.is_some() { nm += 1; }
                                    if res2.best.is_some() { nm += 1; }
                                    emit_paired_bytes(
                                        &mut sam_buf, idx_ref, &r1, &r2,
                                        &ws.enc, &ws.enc_rc, &ws.enc2, &ws.enc2_rc,
                                        &res1, &res2, args_ref, rg_bytes,
                                        &mut ws.cigar1, &mut ws.cigar2,
                                    );
                                }
                                let (lock, cvar) = ready_ref;
                                {
                                    let mut guard = lock.lock().unwrap();
                                    guard[ci] = Some((sam_buf, np, nm));
                                }
                                cvar.notify_one();
                            }
                        })
                    })
                    .collect();

                let (lock, cvar) = &ready_state;
                for ci in 0..n_chunks {
                    let (buf, np, nm) = {
                        let mut guard = lock.lock().unwrap();
                        while guard[ci].is_none() {
                            guard = cvar.wait(guard).unwrap();
                        }
                        guard[ci].take().unwrap()
                    };
                    total_pairs += np;
                    mapped_reads += nm;
                    if wr_err.is_none() {
                        if let Err(e) = out.write_all(&buf) {
                            wr_err = Some(format!("write error: {e}"));
                        }
                    }
                }
                for h in handles { h.join().unwrap(); }
            });
            if let Some(e) = wr_err {
                return Err(e);
            }
        }
    }

    out.flush().map_err(|e| format!("flush error: {e}"))?;
    if use_gpu {
        simd::cuda_free();
    }
    eprintln!(
        "[snap-fast] paired: pairs={} mapped_mates={} ({:.2}%) simd={} threads={} device={}",
        total_pairs,
        mapped_reads,
        if total_pairs > 0 { 100.0 * mapped_reads as f64 / (2.0 * total_pairs as f64) } else { 0.0 },
        eff,
        args.threads,
        if use_gpu { "gpu" } else { "cpu" }
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd_line = args.join(" ");
    let parsed = match cli::parse_args(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            cli::print_top_usage();
            std::process::exit(1);
        }
    };
    let res = match parsed {
        Command::Help => {
            cli::print_top_usage();
            Ok(())
        }
        Command::Version => {
            println!("snap-fast {VERSION}");
            Ok(())
        }
        Command::Index(a) => run_index(a),
        Command::Single(a) => run_single(a, &cmd_line),
        Command::Paired(a) => run_paired(a, &cmd_line),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
