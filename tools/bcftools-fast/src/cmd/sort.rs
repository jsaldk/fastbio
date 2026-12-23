//! Clean-room parallel coordinate sorter (`bcftools 1.13 sort`).
//! Sorts by `(contig_idx, pos)` with deterministic tie-breaking, automatic external spill when
//! exceeding `-m`/`--max-mem`, and parallel BGZF output.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

use rayon::prelude::*;

use crate::bcf::{encode_vcf_line_to_bcf, BcfEncodeScratch};
use crate::cmd::{init_rayon_pool, split_slab_lines};
use crate::io::{OutputFormat, VariantReader, VariantWriter};
use crate::simd::{find_first_tabs, parse_u64_fast};
use crate::vcf::{VcfHeader, VcfLineView};

struct SortOpts {
    input: PathBuf,
    output: Option<PathBuf>,
    out_fmt: OutputFormat,
    comp_level: u32,
    max_mem: usize,
    temp_dir: Option<PathBuf>,
    threads: usize,
}

fn parse_mem_spec(s: &str) -> io::Result<usize> {
    let s = s.trim();
    if s.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty -m value"));
    }
    let last = s.as_bytes()[s.len() - 1];
    let (num_str, mult): (&str, f64) = match last {
        b'k' | b'K' => (&s[..s.len() - 1], 1024.0),
        b'm' | b'M' => (&s[..s.len() - 1], 1024.0 * 1024.0),
        b'g' | b'G' => (&s[..s.len() - 1], 1024.0 * 1024.0 * 1024.0),
        _ => (s, 1.0),
    };
    let val: f64 = num_str.parse().map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -m '{}'", s))
    })?;
    Ok(((val * mult) as usize).max(16 * 1024 * 1024))
}

fn parse_args(args: &[String]) -> io::Result<SortOpts> {
    let mut opts = SortOpts {
        input: PathBuf::from("-"),
        output: None,
        out_fmt: OutputFormat::Vcf,
        comp_level: 6,
        max_mem: 768 * 1024 * 1024,
        temp_dir: None,
        threads: 1,
    };
    let mut pos = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let next_val = |i: &mut usize, flag: &str| -> io::Result<String> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("missing value for {}", flag),
                )
            })
        };
        match a.as_str() {
            "-m" | "--max-mem" => opts.max_mem = parse_mem_spec(&next_val(&mut i, a)?)?,
            "-T" | "--temp-dir" => opts.temp_dir = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-o" | "--output" => opts.output = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-O" | "--output-type" => {
                let (f, lvl) = OutputFormat::parse(&next_val(&mut i, a)?)?;
                opts.out_fmt = f;
                if let Some(l) = lvl {
                    opts.comp_level = l;
                }
            }
            "-l" | "--compression-level" => {
                let n: i32 = next_val(&mut i, a)?.parse().unwrap_or(6);
                opts.comp_level = if n < 0 { 6 } else { (n as u32).min(9) };
            }
            "--threads" | "-@" => {
                opts.threads = next_val(&mut i, a)?.parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("-m") && s.len() >= 3 => opts.max_mem = parse_mem_spec(&s[2..])?,
            s if s.starts_with("-T") && s.len() >= 3 => {
                opts.temp_dir = Some(PathBuf::from(&s[2..]))
            }
            s if s.starts_with("-o") && s.len() >= 3 => opts.output = Some(PathBuf::from(&s[2..])),
            s if s.starts_with("-O") && s.len() >= 3 => {
                let (f, lvl) = OutputFormat::parse(&s[2..])?;
                opts.out_fmt = f;
                if let Some(l) = lvl {
                    opts.comp_level = l;
                }
            }
            s if s.starts_with("-@") && s.len() >= 3 => {
                opts.threads = s[2..].parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("--threads=") => {
                opts.threads = s["--threads=".len()..].parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("sort: unrecognized option '{}'", s),
                ));
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }
    if let Some(p) = pos.first() {
        opts.input = PathBuf::from(p);
    }
    Ok(opts)
}

#[derive(Clone, Copy)]
struct SortRec {
    tid: u32,
    pos: u64,
    seq: u64,
    off: usize,
    len: usize,
}

impl SortRec {
    #[inline(always)]
    fn key(&self) -> (u32, u64, u64) {
        (self.tid, self.pos, self.seq)
    }
}

pub fn run(args: &[String]) -> io::Result<()> {
    let opts = parse_args(args)?;
    init_rayon_pool(opts.threads);

    let mut reader = VariantReader::open(&opts.input, opts.threads)?;
    let mut header = reader.header.clone();

    let mut slab_store: Vec<u8> = Vec::new();
    let mut recs: Vec<SortRec> = Vec::new();
    let mut spill_files: Vec<PathBuf> = Vec::new();
    let mut temp_dir_created: Option<PathBuf> = None;
    let mut seq_counter: u64 = 0;

    let mut chunk_slab = Vec::with_capacity(4 * 1024 * 1024);
    while reader.next_unified_vcf_slab(&mut chunk_slab, opts.threads)? {
        let base_off = slab_store.len();
        slab_store.extend_from_slice(&chunk_slab);

        // Scan lines in chunk_slab to extract (chrom, pos, off, len)
        let mut cur = 0usize;
        while cur < chunk_slab.len() {
            let end = memchr::memchr(b'\n', &chunk_slab[cur..])
                .map(|r| cur + r)
                .unwrap_or(chunk_slab.len());
            let mut line = &chunk_slab[cur..end];
            let line_off = base_off + cur;
            cur = (end + 1).min(chunk_slab.len());
            if line.ends_with(b"\r") {
                line = &line[..line.len() - 1];
            }
            if line.is_empty() || line[0] == b'#' {
                continue;
            }
            let (tabs, ntabs) = find_first_tabs::<2>(line);
            if ntabs < 2 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "malformed VCF record in sort",
                ));
            }
            let chrom = std::str::from_utf8(&line[..tabs[0]])
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 CHROM"))?;
            let tid = header.ensure_contig(chrom, None) as u32;
            let pos = parse_u64_fast(&line[tabs[0] + 1..tabs[1]]).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid POS in sort")
            })?;
            recs.push(SortRec {
                tid,
                pos,
                seq: seq_counter,
                off: line_off,
                len: line.len(),
            });
            seq_counter += 1;
        }

        // Spill sorted run if memory budget exceeded
        let mem_used = slab_store.len() + recs.len() * std::mem::size_of::<SortRec>();
        if mem_used >= opts.max_mem {
            let tdir = match &opts.temp_dir {
                Some(d) => {
                    fs::create_dir_all(d)?;
                    d.clone()
                }
                None => {
                    if let Some(ref existing) = temp_dir_created {
                        existing.clone()
                    } else {
                        let base = std::env::var("TMPDIR").unwrap_or_else(|_| ".".to_string());
                        let d = PathBuf::from(base)
                            .join(format!("bcftools_sort_{}", std::process::id()));
                        fs::create_dir_all(&d)?;
                        temp_dir_created = Some(d.clone());
                        d
                    }
                }
            };
            let spill_path = tdir.join(format!("run_{:05}.bin", spill_files.len()));
            sort_and_spill(&mut recs, &slab_store, &spill_path, opts.threads)?;
            spill_files.push(spill_path);
            recs.clear();
            slab_store.clear();
        }
    }

    let mut writer = VariantWriter::open(
        opts.output.as_deref(),
        opts.out_fmt,
        opts.comp_level,
        opts.threads,
    )?;
    writer.write_header(&header, opts.out_fmt)?;

    if spill_files.is_empty() {
        // Fast pure in-memory parallel sort + parallel output formatting
        if opts.threads > 1 {
            recs.par_sort_unstable_by_key(|r| r.key());
        } else {
            recs.sort_unstable_by_key(|r| r.key());
        }
        emit_sorted_in_memory(&recs, &slab_store, &header, opts.out_fmt, opts.threads, &mut writer)?;
    } else {
        // Spill remaining records if any, then k-way merge
        if !recs.is_empty() {
            let tdir = opts
                .temp_dir
                .clone()
                .or_else(|| temp_dir_created.clone())
                .unwrap();
            let spill_path = tdir.join(format!("run_{:05}.bin", spill_files.len()));
            sort_and_spill(&mut recs, &slab_store, &spill_path, opts.threads)?;
            spill_files.push(spill_path);
            recs.clear();
            slab_store.clear();
        }
        kway_merge_spills(&spill_files, &header, opts.out_fmt, &mut writer)?;
        for p in &spill_files {
            let _ = fs::remove_file(p);
        }
        if let Some(d) = temp_dir_created {
            let _ = fs::remove_dir(d);
        }
    }

    writer.finish()
}

fn sort_and_spill(
    recs: &mut [SortRec],
    slab: &[u8],
    path: &PathBuf,
    threads: usize,
) -> io::Result<()> {
    if threads > 1 {
        recs.par_sort_unstable_by_key(|r| r.key());
    } else {
        recs.sort_unstable_by_key(|r| r.key());
    }
    let mut w = BufWriter::with_capacity(1024 * 1024, File::create(path)?);
    for r in recs.iter() {
        w.write_all(&r.tid.to_le_bytes())?;
        w.write_all(&r.pos.to_le_bytes())?;
        w.write_all(&r.seq.to_le_bytes())?;
        w.write_all(&(r.len as u32).to_le_bytes())?;
        w.write_all(&slab[r.off..r.off + r.len])?;
    }
    w.flush()
}

fn emit_sorted_in_memory(
    recs: &[SortRec],
    slab: &[u8],
    header: &VcfHeader,
    out_fmt: OutputFormat,
    threads: usize,
    writer: &mut VariantWriter,
) -> io::Result<()> {
    // Emit in 4 MB chunks so peak output memory stays small while BGZF compresses in parallel
    let batch_recs = 32768usize;
    for chunk in recs.chunks(batch_recs) {
        if out_fmt.is_bcf() {
            if threads > 1 && chunk.len() >= 1024 {
                let sub = (chunk.len() + threads - 1) / threads;
                let parts: io::Result<Vec<Vec<u8>>> = chunk
                    .par_chunks(sub)
                    .map(|sc| {
                        let mut buf = Vec::with_capacity(sc.len() * 128);
                        let mut scratch = BcfEncodeScratch::new();
                        for r in sc {
                            let view = VcfLineView::parse(&slab[r.off..r.off + r.len])?;
                            encode_vcf_line_to_bcf(&view, header, &mut scratch, &mut buf)?;
                        }
                        Ok(buf)
                    })
                    .collect();
                for p in parts? {
                    writer.write_bytes(&p)?;
                }
            } else {
                let mut buf = Vec::with_capacity(chunk.len() * 128);
                let mut scratch = BcfEncodeScratch::new();
                for r in chunk {
                    let view = VcfLineView::parse(&slab[r.off..r.off + r.len])?;
                    encode_vcf_line_to_bcf(&view, header, &mut scratch, &mut buf)?;
                }
                writer.write_bytes(&buf)?;
            }
        } else {
            let mut buf = Vec::with_capacity(chunk.len() * 128);
            for r in chunk {
                buf.extend_from_slice(&slab[r.off..r.off + r.len]);
                buf.push(b'\n');
            }
            writer.write_bytes(&buf)?;
        }
    }
    let _ = split_slab_lines;
    Ok(())
}

struct HeapItem {
    tid: u32,
    pos: u64,
    seq: u64,
    run_idx: usize,
    line: Vec<u8>,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        (self.tid, self.pos, self.seq) == (other.tid, other.pos, other.seq)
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
        // Min-heap ordering
        (other.tid, other.pos, other.seq).cmp(&(self.tid, self.pos, self.seq))
    }
}

fn read_spill_item(r: &mut BufReader<File>, run_idx: usize) -> io::Result<Option<HeapItem>> {
    let mut hdr = [0u8; 24];
    match r.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let tid = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let pos = u64::from_le_bytes([
        hdr[4], hdr[5], hdr[6], hdr[7], hdr[8], hdr[9], hdr[10], hdr[11],
    ]);
    let seq = u64::from_le_bytes([
        hdr[12], hdr[13], hdr[14], hdr[15], hdr[16], hdr[17], hdr[18], hdr[19],
    ]);
    let len = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
    let mut line = vec![0u8; len];
    r.read_exact(&mut line)?;
    Ok(Some(HeapItem {
        tid,
        pos,
        seq,
        run_idx,
        line,
    }))
}

fn kway_merge_spills(
    paths: &[PathBuf],
    header: &VcfHeader,
    out_fmt: OutputFormat,
    writer: &mut VariantWriter,
) -> io::Result<()> {
    let mut readers: Vec<BufReader<File>> = Vec::with_capacity(paths.len());
    let mut heap = BinaryHeap::new();
    for (idx, p) in paths.iter().enumerate() {
        let mut r = BufReader::with_capacity(256 * 1024, File::open(p)?);
        if let Some(item) = read_spill_item(&mut r, idx)? {
            heap.push(item);
        }
        readers.push(r);
    }

    let mut out_buf = Vec::with_capacity(1024 * 1024);
    let mut scratch = BcfEncodeScratch::new();
    while let Some(item) = heap.pop() {
        if out_fmt.is_bcf() {
            let view = VcfLineView::parse(&item.line)?;
            encode_vcf_line_to_bcf(&view, header, &mut scratch, &mut out_buf)?;
        } else {
            out_buf.extend_from_slice(&item.line);
            out_buf.push(b'\n');
        }
        if out_buf.len() >= 1024 * 1024 {
            writer.write_bytes(&out_buf)?;
            out_buf.clear();
        }
        if let Some(next) = read_spill_item(&mut readers[item.run_idx], item.run_idx)? {
            heap.push(next);
        }
    }
    if !out_buf.is_empty() {
        writer.write_bytes(&out_buf)?;
    }
    Ok(())
}
