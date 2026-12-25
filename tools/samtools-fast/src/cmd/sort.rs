use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

use rayon::prelude::*;

use crate::bam::{strnum_cmp, BamHeader, BamReader, BamRecRef};
use crate::bgzf::{compress_bgzf_block, compress_bgzf_block_into, BgzfWriter, BGZF_BLOCK_SIZE, BGZF_EOF_BLOCK};
use crate::io_util::{init_thread_pool, AlignmentInput};
use crate::sam::format_bam_to_sam;

#[derive(Clone, Copy)]
struct CoordEntry {
    key: u64,
    seq_idx: u32,
    off: u64,
    len: u32,
}

#[derive(Clone, Copy)]
struct NameEntry {
    seq_idx: u32,
    off: u64,
    len: u32,
    qname_len: u8,
    pair_order: u8,
}

#[inline(always)]
pub fn coord_sort_key(tid: i32, pos: i32, flag: u16) -> u64 {
    let tid_key: u32 = if tid < 0 { 0x7FFF_FFFF } else { tid as u32 };
    let pos_key: u32 = (pos.wrapping_add(1)) as u32;
    let rev_bit: u64 = ((flag & 0x10) != 0) as u64;
    ((tid_key as u64) << 33) | ((pos_key as u64) << 1) | rev_bit
}

#[inline(always)]
pub fn pair_read_order(flag: u16) -> u8 {
    ((flag >> 6) & 3) as u8
}

fn parse_mem_spec(s: &str) -> io::Result<usize> {
    let s = s.trim();
    if s.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty -m memory spec"));
    }
    let last = s.as_bytes()[s.len() - 1];
    let (num_str, mult): (&str, usize) = match last {
        b'K' | b'k' => (&s[..s.len() - 1], 1024),
        b'M' | b'm' => (&s[..s.len() - 1], 1024 * 1024),
        b'G' | b'g' => (&s[..s.len() - 1], 1024 * 1024 * 1024),
        _ => (s, 1),
    };
    let v: usize = num_str.parse().map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidInput, format!("invalid memory spec '{}'", s))
    })?;
    Ok(v.saturating_mul(mult).max(16 * 1024 * 1024))
}

pub fn run(args: &[String]) -> io::Result<()> {
    let mut by_name = false;
    let mut out_path: Option<String> = None;
    let mut out_sam = false;
    let mut comp_level: u32 = 6;
    let mut mem_per_thread: usize = 768 * 1024 * 1024;
    let mut tmp_prefix: Option<String> = None;
    let mut threads: usize = 1;
    let mut input_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-n" {
            by_name = true;
        } else if a == "-o" {
            i += 1;
            out_path = Some(args.get(i).ok_or_else(|| missing_arg("-o"))?.clone());
        } else if let Some(rest) = a.strip_prefix("-o") {
            out_path = Some(rest.to_string());
        } else if a == "-O" || a == "--output-fmt" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-O"))?;
            let fmt = v.split(',').next().unwrap_or(v).to_ascii_uppercase();
            match fmt.as_str() {
                "SAM" => out_sam = true,
                "BAM" => out_sam = false,
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("sort: unsupported output format '{}'", v),
                    ));
                }
            }
        } else if a == "-l" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-l"))?;
            comp_level = v.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -l '{}'", v))
            })?;
        } else if let Some(rest) = a.strip_prefix("-l") {
            comp_level = rest.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -l '{}'", rest))
            })?;
        } else if a == "-m" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-m"))?;
            mem_per_thread = parse_mem_spec(v)?;
        } else if let Some(rest) = a.strip_prefix("-m") {
            mem_per_thread = parse_mem_spec(rest)?;
        } else if a == "-T" {
            i += 1;
            tmp_prefix = Some(args.get(i).ok_or_else(|| missing_arg("-T"))?.clone());
        } else if let Some(rest) = a.strip_prefix("-T") {
            tmp_prefix = Some(rest.to_string());
        } else if a == "-@" || a == "--threads" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-@"))?;
            let extra: usize = v.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -@ '{}'", v))
            })?;
            threads = extra + 1;
        } else if let Some(rest) = a.strip_prefix("-@") {
            let extra: usize = rest.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -@ '{}'", rest))
            })?;
            threads = extra + 1;
        } else if a == "--input-fmt-option" || a == "--output-fmt-option" || a == "--reference" {
            i += 1;
        } else if a == "-h" || a == "--help" {
            eprintln!("Usage: samtools sort [options...] [in.bam]");
            return Ok(());
        } else if a.starts_with('-') && a != "-" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("sort: invalid option '{}'", a),
            ));
        } else {
            input_path = Some(a.to_string());
        }
        i += 1;
    }

    let in_file = input_path.unwrap_or_else(|| "-".to_string());
    init_thread_pool(threads);

    let mut input = AlignmentInput::open(&in_file, threads)?;
    let mut hdr = input.header().clone();
    hdr.set_sort_order(if by_name { "queryname" } else { "coordinate" });

    let budget = mem_per_thread.saturating_mul(threads.min(4)).max(64 * 1024 * 1024);
    let prefix = tmp_prefix.unwrap_or_else(|| {
        if let Some(ref op) = out_path {
            format!("{}.tmp", op)
        } else {
            format!("samtools_sort.{}.tmp", std::process::id())
        }
    });

    let mut spill_files: Vec<PathBuf> = Vec::new();
    let mut slab: Vec<u8> = Vec::with_capacity(64 * 1024 * 1024);
    let mut coord_entries: Vec<CoordEntry> = Vec::new();
    let mut name_entries: Vec<NameEntry> = Vec::new();
    let mut global_seq: u32 = 0;

    match &mut input {
        AlignmentInput::Bam(bam) => {
            // Pipelined zero-intermediate-slab ingest into `slab`
            bam.for_each_record_pipelined(|rec| {
                let raw = rec.raw;
                let off = slab.len() as u64;
                slab.extend_from_slice(raw);
                if by_name {
                    name_entries.push(NameEntry {
                        seq_idx: global_seq,
                        off,
                        len: raw.len() as u32,
                        qname_len: rec.qname().len() as u8,
                        pair_order: pair_read_order(rec.flag()),
                    });
                } else {
                    coord_entries.push(CoordEntry {
                        key: coord_sort_key(rec.tid(), rec.pos(), rec.flag()),
                        seq_idx: global_seq,
                        off,
                        len: raw.len() as u32,
                    });
                }
                global_seq = global_seq.wrapping_add(1);
                if slab.len() >= budget {
                    let tmp_path = PathBuf::from(format!("{}.{:04}.bam", prefix, spill_files.len()));
                    sort_and_spill(
                        &slab,
                        &mut coord_entries,
                        &mut name_entries,
                        by_name,
                        &hdr,
                        &tmp_path,
                        threads,
                    )?;
                    spill_files.push(tmp_path);
                    slab.clear();
                    coord_entries.clear();
                    name_entries.clear();
                }
                Ok(())
            })?;
        }
        AlignmentInput::Sam { .. } => {
            let mut batch_slab: Vec<u8> = Vec::with_capacity(8 * 1024 * 1024);
            let mut batch_spans: Vec<(usize, usize)> = Vec::with_capacity(65536);
            while input.next_record_batch(8 * 1024 * 1024, &mut batch_slab, &mut batch_spans)? {
                for &(s, e) in &batch_spans {
                    let raw = &batch_slab[s..e];
                    let rec = BamRecRef::from_validated(raw);
                    let off = slab.len() as u64;
                    slab.extend_from_slice(raw);
                    if by_name {
                        name_entries.push(NameEntry {
                            seq_idx: global_seq,
                            off,
                            len: raw.len() as u32,
                            qname_len: rec.qname().len() as u8,
                            pair_order: pair_read_order(rec.flag()),
                        });
                    } else {
                        coord_entries.push(CoordEntry {
                            key: coord_sort_key(rec.tid(), rec.pos(), rec.flag()),
                            seq_idx: global_seq,
                            off,
                            len: raw.len() as u32,
                        });
                    }
                    global_seq = global_seq.wrapping_add(1);
                }
                if slab.len() >= budget {
                    let tmp_path = PathBuf::from(format!("{}.{:04}.bam", prefix, spill_files.len()));
                    sort_and_spill(
                        &slab,
                        &mut coord_entries,
                        &mut name_entries,
                        by_name,
                        &hdr,
                        &tmp_path,
                        threads,
                    )?;
                    spill_files.push(tmp_path);
                    slab.clear();
                    coord_entries.clear();
                    name_entries.clear();
                }
            }
        }
    }

    let out_writer: Box<dyn Write> = match &out_path {
        Some(p) if p != "-" => Box::new(File::create(p)?),
        _ => Box::new(io::stdout()),
    };

    if spill_files.is_empty() {
        // Pure in-memory sort & write (the fast path for almost all BAMs!)
        if by_name {
            sort_name_entries(&slab, &mut name_entries, threads);
            write_sorted_from_slab_name(&slab, &name_entries, &hdr, out_sam, comp_level, threads, out_writer)?;
        } else {
            sort_coord_entries(&mut coord_entries, threads);
            write_sorted_from_slab_coord(&slab, &coord_entries, &hdr, out_sam, comp_level, threads, out_writer)?;
        }
        return Ok(());
    }

    // Spill any remaining in-memory records
    if !slab.is_empty() {
        let tmp_path = PathBuf::from(format!("{}.{:04}.bam", prefix, spill_files.len()));
        sort_and_spill(
            &slab,
            &mut coord_entries,
            &mut name_entries,
            by_name,
            &hdr,
            &tmp_path,
            threads,
        )?;
        spill_files.push(tmp_path);
        slab.clear();
        coord_entries.clear();
        name_entries.clear();
    }

    let res = merge_spill_files(&spill_files, &hdr, by_name, out_sam, comp_level, threads, out_writer);
    for p in &spill_files {
        let _ = fs::remove_file(p);
    }
    res
}

fn sort_coord_entries(entries: &mut [CoordEntry], threads: usize) {
    if threads > 1 && entries.len() >= 8192 {
        entries.par_sort_unstable_by_key(|e| (e.key, e.seq_idx));
    } else {
        entries.sort_unstable_by_key(|e| (e.key, e.seq_idx));
    }
}

fn sort_name_entries(slab: &[u8], entries: &mut [NameEntry], threads: usize) {
    let cmp = |a: &NameEntry, b: &NameEntry| -> Ordering {
        let qa = &slab[a.off as usize + 32..a.off as usize + 32 + a.qname_len as usize];
        let qb = &slab[b.off as usize + 32..b.off as usize + 32 + b.qname_len as usize];
        strnum_cmp(qa, qb)
            .then_with(|| a.pair_order.cmp(&b.pair_order))
            .then_with(|| a.seq_idx.cmp(&b.seq_idx))
    };
    if threads > 1 && entries.len() >= 4096 {
        entries.par_sort_unstable_by(cmp);
    } else {
        entries.sort_unstable_by(cmp);
    }
}

fn sort_and_spill(
    slab: &[u8],
    coord_entries: &mut [CoordEntry],
    name_entries: &mut [NameEntry],
    by_name: bool,
    hdr: &BamHeader,
    path: &PathBuf,
    threads: usize,
) -> io::Result<()> {
    let f = File::create(path)?;
    // Uncompressed BGZF (level 0) for ultra-fast temp spill & merge
    if by_name {
        sort_name_entries(slab, name_entries, threads);
        write_sorted_from_slab_name(slab, name_entries, hdr, false, 0, threads, Box::new(f))
    } else {
        sort_coord_entries(coord_entries, threads);
        write_sorted_from_slab_coord(slab, coord_entries, hdr, false, 0, threads, Box::new(f))
    }
}

/// Directly gather sorted records from `slab` into `<= BGZF_BLOCK_SIZE` blocks
/// and compress them in parallel with zero intermediate staging copies.
fn write_bam_parallel_direct<F>(
    slab: &[u8],
    n_entries: usize,
    get_off_len: F,
    hdr: &BamHeader,
    comp_level: u32,
    threads: usize,
    out_writer: Box<dyn Write>,
) -> io::Result<()>
where
    F: Fn(usize) -> (u64, u32) + Sync,
{
    let mut w = BufWriter::with_capacity(2 * 1024 * 1024, out_writer);
    let mut hb = Vec::new();
    hdr.encode_bam_header(&mut hb);
    for ch in hb.chunks(BGZF_BLOCK_SIZE) {
        w.write_all(&compress_bgzf_block(ch, comp_level)?)?;
    }

    // Partition entries into independent BGZF blocks of <= BGZF_BLOCK_SIZE bytes
    let mut block_ranges: Vec<(usize, usize)> = Vec::with_capacity(n_entries / 160 + 16);
    let mut b_start = 0usize;
    let mut b_bytes = 0usize;
    for idx in 0..n_entries {
        let (_, len) = get_off_len(idx);
        let rec_bytes = 4 + len as usize;
        if b_bytes > 0 && b_bytes + rec_bytes > BGZF_BLOCK_SIZE {
            block_ranges.push((b_start, idx));
            b_start = idx;
            b_bytes = rec_bytes;
        } else {
            b_bytes += rec_bytes;
        }
    }
    if b_start < n_entries {
        block_ranges.push((b_start, n_entries));
    }

    let compress_range = |start_i: usize, end_i: usize, raw_blk: &mut Vec<u8>, out: &mut Vec<u8>| -> io::Result<()> {
        raw_blk.clear();
        for idx in start_i..end_i {
            let (off, len) = get_off_len(idx);
            raw_blk.extend_from_slice(&len.to_le_bytes());
            raw_blk.extend_from_slice(&slab[off as usize..off as usize + len as usize]);
        }
        out.clear();
        if raw_blk.len() <= BGZF_BLOCK_SIZE {
            compress_bgzf_block_into(raw_blk, comp_level, out)
        } else {
            // Single oversized record (>65280 bytes): split across BGZF blocks
            for ch in raw_blk.chunks(BGZF_BLOCK_SIZE) {
                compress_bgzf_block_into(ch, comp_level, out)?;
            }
            Ok(())
        }
    };

    if threads > 1 && block_ranges.len() > 1 {
        let batch_sz = (threads * 32).clamp(128, 1024);
        for batch in block_ranges.chunks(batch_sz) {
            let compressed: io::Result<Vec<Vec<u8>>> = batch
                .par_iter()
                .map_init(
                    || Vec::with_capacity(BGZF_BLOCK_SIZE),
                    |raw_blk, &(s, e)| {
                        let mut out = Vec::with_capacity(BGZF_BLOCK_SIZE / 2 + 64);
                        compress_range(s, e, raw_blk, &mut out)?;
                        Ok(out)
                    },
                )
                .collect();
            for blk in compressed? {
                w.write_all(&blk)?;
            }
        }
    } else {
        let mut raw_blk = Vec::with_capacity(BGZF_BLOCK_SIZE);
        let mut comp_blk = Vec::with_capacity(BGZF_BLOCK_SIZE / 2 + 64);
        for &(s, e) in &block_ranges {
            compress_range(s, e, &mut raw_blk, &mut comp_blk)?;
            w.write_all(&comp_blk)?;
        }
    }

    w.write_all(&BGZF_EOF_BLOCK)?;
    w.flush()
}

fn write_sorted_from_slab_coord(
    slab: &[u8],
    entries: &[CoordEntry],
    hdr: &BamHeader,
    out_sam: bool,
    comp_level: u32,
    threads: usize,
    out_writer: Box<dyn Write>,
) -> io::Result<()> {
    if out_sam {
        let mut w = BufWriter::with_capacity(2 * 1024 * 1024, out_writer);
        w.write_all(&hdr.text)?;
        if !hdr.text.is_empty() && !hdr.text.ends_with(b"\n") {
            w.write_all(b"\n")?;
        }
        let mut buf = Vec::with_capacity(1024 * 1024);
        for e in entries {
            let rec = BamRecRef::from_validated(&slab[e.off as usize..e.off as usize + e.len as usize]);
            format_bam_to_sam(rec, hdr, &mut buf);
            if buf.len() >= 1024 * 1024 {
                w.write_all(&buf)?;
                buf.clear();
            }
        }
        if !buf.is_empty() {
            w.write_all(&buf)?;
        }
        w.flush()
    } else {
        write_bam_parallel_direct(
            slab,
            entries.len(),
            |i| (entries[i].off, entries[i].len),
            hdr,
            comp_level,
            threads,
            out_writer,
        )
    }
}

fn write_sorted_from_slab_name(
    slab: &[u8],
    entries: &[NameEntry],
    hdr: &BamHeader,
    out_sam: bool,
    comp_level: u32,
    threads: usize,
    out_writer: Box<dyn Write>,
) -> io::Result<()> {
    if out_sam {
        let mut w = BufWriter::with_capacity(2 * 1024 * 1024, out_writer);
        w.write_all(&hdr.text)?;
        if !hdr.text.is_empty() && !hdr.text.ends_with(b"\n") {
            w.write_all(b"\n")?;
        }
        let mut buf = Vec::with_capacity(1024 * 1024);
        for e in entries {
            let rec = BamRecRef::from_validated(&slab[e.off as usize..e.off as usize + e.len as usize]);
            format_bam_to_sam(rec, hdr, &mut buf);
            if buf.len() >= 1024 * 1024 {
                w.write_all(&buf)?;
                buf.clear();
            }
        }
        if !buf.is_empty() {
            w.write_all(&buf)?;
        }
        w.flush()
    } else {
        write_bam_parallel_direct(
            slab,
            entries.len(),
            |i| (entries[i].off, entries[i].len),
            hdr,
            comp_level,
            threads,
            out_writer,
        )
    }
}

struct HeapItem {
    by_name: bool,
    coord_key: u64,
    pair_order: u8,
    file_idx: usize,
    raw: Vec<u8>,
}

impl HeapItem {
    fn qname(&self) -> &[u8] {
        BamRecRef::from_validated(&self.raw).qname()
    }
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: reverse ordering
        let ord = if self.by_name {
            strnum_cmp(self.qname(), other.qname())
                .then_with(|| self.pair_order.cmp(&other.pair_order))
                .then_with(|| self.file_idx.cmp(&other.file_idx))
        } else {
            self.coord_key
                .cmp(&other.coord_key)
                .then_with(|| self.file_idx.cmp(&other.file_idx))
        };
        ord.reverse()
    }
}

fn merge_spill_files(
    paths: &[PathBuf],
    hdr: &BamHeader,
    by_name: bool,
    out_sam: bool,
    comp_level: u32,
    threads: usize,
    out_writer: Box<dyn Write>,
) -> io::Result<()> {
    let mut readers: Vec<BamReader> = Vec::with_capacity(paths.len());
    for p in paths {
        readers.push(BamReader::open(p, 1)?);
    }

    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(readers.len());
    for (idx, r) in readers.iter_mut().enumerate() {
        if let Some((rec, _, _)) = r.next_record_with_voff()? {
            heap.push(HeapItem {
                by_name,
                coord_key: coord_sort_key(rec.tid(), rec.pos(), rec.flag()),
                pair_order: pair_read_order(rec.flag()),
                file_idx: idx,
                raw: rec.raw.to_vec(),
            });
        }
    }

    if out_sam {
        let mut w = BufWriter::with_capacity(2 * 1024 * 1024, out_writer);
        w.write_all(&hdr.text)?;
        if !hdr.text.is_empty() && !hdr.text.ends_with(b"\n") {
            w.write_all(b"\n")?;
        }
        let mut buf = Vec::with_capacity(1024 * 1024);
        while let Some(item) = heap.pop() {
            let rec = BamRecRef::from_validated(&item.raw);
            format_bam_to_sam(rec, hdr, &mut buf);
            if buf.len() >= 1024 * 1024 {
                w.write_all(&buf)?;
                buf.clear();
            }
            let fidx = item.file_idx;
            if let Some((next_rec, _, _)) = readers[fidx].next_record_with_voff()? {
                heap.push(HeapItem {
                    by_name,
                    coord_key: coord_sort_key(next_rec.tid(), next_rec.pos(), next_rec.flag()),
                    pair_order: pair_read_order(next_rec.flag()),
                    file_idx: fidx,
                    raw: next_rec.raw.to_vec(),
                });
            }
        }
        if !buf.is_empty() {
            w.write_all(&buf)?;
        }
        w.flush()
    } else {
        let mut bw = BgzfWriter::new(out_writer, comp_level, threads);
        let mut hb = Vec::new();
        hdr.encode_bam_header(&mut hb);
        bw.write_all_bytes(&hb)?;
        let mut chunk = Vec::with_capacity(4 * 1024 * 1024);
        while let Some(item) = heap.pop() {
            chunk.extend_from_slice(&(item.raw.len() as u32).to_le_bytes());
            chunk.extend_from_slice(&item.raw);
            if chunk.len() >= 4 * 1024 * 1024 {
                bw.write_all_bytes(&chunk)?;
                chunk.clear();
            }
            let fidx = item.file_idx;
            if let Some((next_rec, _, _)) = readers[fidx].next_record_with_voff()? {
                heap.push(HeapItem {
                    by_name,
                    coord_key: coord_sort_key(next_rec.tid(), next_rec.pos(), next_rec.flag()),
                    pair_order: pair_read_order(next_rec.flag()),
                    file_idx: fidx,
                    raw: next_rec.raw.to_vec(),
                });
            }
        }
        if !chunk.is_empty() {
            bw.write_all_bytes(&chunk)?;
        }
        bw.finish()?;
        Ok(())
    }
}

fn missing_arg(flag: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("sort: option '{}' requires an argument", flag),
    )
}
