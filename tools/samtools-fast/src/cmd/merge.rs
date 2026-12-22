use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::bam::{strnum_cmp, BamHeader, BamReader, BamRecRef};
use crate::bgzf::BgzfWriter;
use crate::cmd::sort::{coord_sort_key, pair_read_order};
use crate::io_util::init_thread_pool;
use crate::sam::{format_bam_to_sam, parse_sam_header};

struct MergeItem {
    by_name: bool,
    coord_key: u64,
    pair_order: u8,
    file_idx: usize,
    raw: Vec<u8>,
}

impl MergeItem {
    fn qname(&self) -> &[u8] {
        BamRecRef::from_validated(&self.raw).qname()
    }
}

impl PartialEq for MergeItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for MergeItem {}
impl PartialOrd for MergeItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MergeItem {
    fn cmp(&self, other: &Self) -> Ordering {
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

pub fn run(args: &[String]) -> io::Result<()> {
    let mut force_overwrite = false;
    let mut by_name = false;
    let mut comp_level: u32 = 6;
    let mut out_sam = false;
    let mut header_file: Option<String> = None;
    let mut fofn_file: Option<String> = None;
    let mut threads: usize = 1;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-f" {
            force_overwrite = true;
        } else if a == "-n" {
            by_name = true;
        } else if a == "-u" {
            comp_level = 0;
        } else if a == "-1" {
            comp_level = 1;
        } else if a == "-c" || a == "-p" || a == "-r" {
            // accepted compatibility flags
        } else if a == "-l" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-l"))?;
            comp_level = v.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -l '{}'", v))
            })?;
        } else if a == "-h" {
            i += 1;
            header_file = Some(args.get(i).ok_or_else(|| missing_arg("-h"))?.clone());
        } else if a == "-b" {
            i += 1;
            fofn_file = Some(args.get(i).ok_or_else(|| missing_arg("-b"))?.clone());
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
                        format!("merge: unsupported output format '{}'", v),
                    ));
                }
            }
        } else if a == "-@" || a == "--threads" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-@"))?;
            threads = v.parse::<usize>().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -@ '{}'", v))
            })? + 1;
        } else if let Some(rest) = a.strip_prefix("-@") {
            threads = rest.parse::<usize>().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -@ '{}'", rest))
            })? + 1;
        } else if a == "--help" {
            eprintln!("Usage: samtools merge [-f] [-n] [-@ INT] <out.bam> <in1.bam> <in2.bam> [...]");
            return Ok(());
        } else if a.starts_with('-') && a != "-" {
            // Handle simple clustered flags like -fn, -fu, -f1
            let mut ok = true;
            for ch in a[1..].bytes() {
                match ch {
                    b'f' => force_overwrite = true,
                    b'n' => by_name = true,
                    b'u' => comp_level = 0,
                    b'1' => comp_level = 1,
                    b'c' | b'p' | b'r' => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("merge: invalid option '{}'", a),
                ));
            }
        } else {
            positional.push(a.to_string());
        }
        i += 1;
    }

    if positional.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Usage: samtools merge [-f] [-n] [-@ INT] <out.bam> <in1.bam> <in2.bam> [...]",
        ));
    }

    let out_path = positional[0].clone();
    let mut in_paths: Vec<String> = positional[1..].to_vec();

    if let Some(fofn) = fofn_file {
        let f = File::open(fofn)?;
        for line in BufReader::new(f).lines() {
            let l = line?;
            let t = l.trim();
            if !t.is_empty() {
                in_paths.push(t.to_string());
            }
        }
    }

    if in_paths.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "merge: at least one input BAM file is required",
        ));
    }

    if out_path != "-" && !force_overwrite && Path::new(&out_path).exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "samtools merge: file '{}' already exists. Use -f to overwrite.",
                out_path
            ),
        ));
    }

    init_thread_pool(threads);
    let per_reader_threads = (threads / in_paths.len().max(1)).max(1).min(4);

    let mut readers: Vec<BamReader> = Vec::with_capacity(in_paths.len());
    for p in &in_paths {
        readers.push(BamReader::open(p, per_reader_threads)?);
    }

    let mut hdr: BamHeader = if let Some(ref hf) = header_file {
        let data = std::fs::read(hf)?;
        let (h, _) = parse_sam_header(&data)?;
        h
    } else {
        readers[0].header.clone()
    };
    hdr.set_sort_order(if by_name { "queryname" } else { "coordinate" });

    // Build tid remapping tables in case input BAMs have different @SQ orderings
    let mut tid_maps: Vec<Option<Vec<i32>>> = Vec::with_capacity(readers.len());
    for r in &readers {
        let same = r.header.refs.len() == hdr.refs.len()
            && r.header
                .refs
                .iter()
                .zip(hdr.refs.iter())
                .all(|(a, b)| a.0 == b.0);
        if same {
            tid_maps.push(None);
        } else {
            let mut m = Vec::with_capacity(r.header.refs.len());
            for (name, _) in &r.header.refs {
                let target = *hdr.ref_map.get(name).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("merge: reference '{}' missing from target header", name),
                    )
                })?;
                m.push(target);
            }
            tid_maps.push(Some(m));
        }
    }

    let mut heap: BinaryHeap<MergeItem> = BinaryHeap::with_capacity(readers.len());
    for (idx, r) in readers.iter_mut().enumerate() {
        if let Some((rec, _, _)) = r.next_record_with_voff()? {
            let mut raw = rec.raw.to_vec();
            remap_tids(&mut raw, tid_maps[idx].as_deref());
            let rref = BamRecRef::from_validated(&raw);
            heap.push(MergeItem {
                by_name,
                coord_key: coord_sort_key(rref.tid(), rref.pos(), rref.flag()),
                pair_order: pair_read_order(rref.flag()),
                file_idx: idx,
                raw,
            });
        }
    }

    let out_writer: Box<dyn Write> = if out_path == "-" {
        Box::new(io::stdout())
    } else {
        Box::new(File::create(&out_path)?)
    };

    if out_sam {
        let mut w = BufWriter::with_capacity(2 * 1024 * 1024, out_writer);
        w.write_all(&hdr.text)?;
        if !hdr.text.is_empty() && !hdr.text.ends_with(b"\n") {
            w.write_all(b"\n")?;
        }
        let mut buf = Vec::with_capacity(1024 * 1024);
        while let Some(item) = heap.pop() {
            let rec = BamRecRef::from_validated(&item.raw);
            format_bam_to_sam(rec, &hdr, &mut buf);
            if buf.len() >= 1024 * 1024 {
                w.write_all(&buf)?;
                buf.clear();
            }
            let fidx = item.file_idx;
            if let Some((next_rec, _, _)) = readers[fidx].next_record_with_voff()? {
                let mut raw = next_rec.raw.to_vec();
                remap_tids(&mut raw, tid_maps[fidx].as_deref());
                let rref = BamRecRef::from_validated(&raw);
                heap.push(MergeItem {
                    by_name,
                    coord_key: coord_sort_key(rref.tid(), rref.pos(), rref.flag()),
                    pair_order: pair_read_order(rref.flag()),
                    file_idx: fidx,
                    raw,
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
                let mut raw = next_rec.raw.to_vec();
                remap_tids(&mut raw, tid_maps[fidx].as_deref());
                let rref = BamRecRef::from_validated(&raw);
                heap.push(MergeItem {
                    by_name,
                    coord_key: coord_sort_key(rref.tid(), rref.pos(), rref.flag()),
                    pair_order: pair_read_order(rref.flag()),
                    file_idx: fidx,
                    raw,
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

fn remap_tids(raw: &mut [u8], map: Option<&[i32]>) {
    if let Some(m) = map {
        let tid = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if tid >= 0 && (tid as usize) < m.len() {
            raw[0..4].copy_from_slice(&m[tid as usize].to_le_bytes());
        }
        let mtid = i32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
        if mtid >= 0 && (mtid as usize) < m.len() {
            raw[20..24].copy_from_slice(&m[mtid as usize].to_le_bytes());
        }
    }
}

fn missing_arg(flag: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("merge: option '{}' requires an argument", flag),
    )
}
