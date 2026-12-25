use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use rustc_hash::FxHashMap;

#[derive(Clone, Debug)]
struct FaiEntry {
    name: String,
    length: u64,
    offset: u64,
    line_bases: u64,
    line_width: u64,
}

fn fai_path_for(fa_path: &Path) -> PathBuf {
    let mut s = fa_path.as_os_str().to_os_string();
    s.push(".fai");
    PathBuf::from(s)
}

fn build_fai(fa_path: &Path) -> io::Result<Vec<FaiEntry>> {
    let mut file = File::open(fa_path)?;
    let meta = file.metadata()?;
    let entries = if meta.is_file() && meta.len() > 0 {
        index_fasta_stream(&mut file)?
    } else {
        Vec::new()
    };

    let fai_p = fai_path_for(fa_path);
    let mut w = BufWriter::new(File::create(&fai_p)?);
    for e in &entries {
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}",
            e.name, e.length, e.offset, e.line_bases, e.line_width
        )?;
    }
    w.flush()?;
    Ok(entries)
}

fn index_fasta_stream<R: Read>(reader: &mut R) -> io::Result<Vec<FaiEntry>> {
    let mut entries: Vec<FaiEntry> = Vec::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut valid: usize = 0;
    let mut file_offset: u64 = 0;
    let mut eof = false;

    let mut cur_name: Option<String> = None;
    let mut cur_len: u64 = 0;
    let mut cur_offset: u64 = 0;
    let mut cur_line_bases: u64 = 0;
    let mut cur_line_width: u64 = 0;
    let mut saw_short_line = false;

    loop {
        if !eof {
            let n = reader.read(&mut buf[valid..])?;
            if n == 0 {
                eof = true;
            } else {
                valid += n;
            }
        }
        if valid == 0 {
            break;
        }
        let mut pos: usize = 0;
        while pos < valid {
            let line_start = pos;
            let (line_end, next_pos) = match memchr::memchr(b'\n', &buf[pos..valid]) {
                Some(off) => (pos + off, pos + off + 1),
                None if !eof && line_start > 0 => {
                    // Carry incomplete trailing line into next read chunk.
                    break;
                }
                None if !eof => {
                    // Single line larger than current buffer; grow and refill.
                    buf.resize(buf.len() * 2, 0);
                    break;
                }
                None => (valid, valid),
            };
            let raw_line = &buf[line_start..line_end];
            let trimmed_end = if raw_line.last() == Some(&b'\r') {
                raw_line.len() - 1
            } else {
                raw_line.len()
            };
            let line = &raw_line[..trimmed_end];
            let width = (next_pos - line_start) as u64;
            let line_next_file_off = file_offset + next_pos as u64;

            if line.starts_with(b">") {
                if let Some(name) = cur_name.take() {
                    entries.push(FaiEntry {
                        name,
                        length: cur_len,
                        offset: cur_offset,
                        line_bases: cur_line_bases,
                        line_width: cur_line_width,
                    });
                }
                let header = &line[1..];
                let name_end = header
                    .iter()
                    .position(|&b| b == b' ' || b == b'\t')
                    .unwrap_or(header.len());
                let name = std::str::from_utf8(&header[..name_end])
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 FASTA header"))?
                    .to_string();
                cur_name = Some(name);
                cur_len = 0;
                cur_offset = line_next_file_off;
                cur_line_bases = 0;
                cur_line_width = 0;
                saw_short_line = false;
            } else if cur_name.is_some() {
                if line.is_empty() {
                    if cur_len == 0 {
                        cur_offset = line_next_file_off;
                    }
                    pos = next_pos;
                    continue;
                }
                let bases = line.len() as u64;
                if cur_line_bases == 0 {
                    cur_line_bases = bases;
                    cur_line_width = width;
                } else if saw_short_line {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "different line length in FASTA sequence",
                    ));
                } else if bases < cur_line_bases {
                    saw_short_line = true;
                } else if bases != cur_line_bases || width != cur_line_width {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "different line length in FASTA sequence",
                    ));
                }
                cur_len += bases;
            }
            pos = next_pos;
        }
        if pos > 0 {
            let rem = valid - pos;
            if rem > 0 {
                buf.copy_within(pos..valid, 0);
            }
            valid = rem;
            file_offset += pos as u64;
        } else if eof {
            break;
        }
    }

    if let Some(name) = cur_name {
        entries.push(FaiEntry {
            name,
            length: cur_len,
            offset: cur_offset,
            line_bases: cur_line_bases,
            line_width: cur_line_width,
        });
    }

    Ok(entries)
}

fn load_fai(fai_path: &Path) -> io::Result<Vec<FaiEntry>> {
    let f = File::open(fai_path)?;
    let mut entries = Vec::new();
    for line_res in BufReader::new(f).lines() {
        let line = line_res?;
        if line.is_empty() {
            continue;
        }
        let mut cols = line.split('\t');
        let name = cols
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed .fai"))?
            .to_string();
        let length: u64 = cols
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed .fai length"))?;
        let offset: u64 = cols
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed .fai offset"))?;
        let line_bases: u64 = cols
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed .fai line_bases"))?;
        let line_width: u64 = cols
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed .fai line_width"))?;
        entries.push(FaiEntry {
            name,
            length,
            offset,
            line_bases,
            line_width,
        });
    }
    Ok(entries)
}

pub fn run(args: &[String]) -> io::Result<()> {
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            eprintln!("Usage: samtools faidx <file.fa> [<reg> [...]]");
            return Ok(());
        } else if a == "-n" || a == "-o" {
            i += 1;
        } else if a.starts_with('-') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("faidx: unrecognized option '{}'", a),
            ));
        } else {
            positional.push(a.to_string());
        }
        i += 1;
    }

    if positional.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Usage: samtools faidx <file.fa> [<reg> [...]]",
        ));
    }

    let fa_path = Path::new(&positional[0]);
    let fai_path = fai_path_for(fa_path);
    let regions = &positional[1..];

    let entries = if regions.is_empty() || !fai_path.is_file() {
        build_fai(fa_path)?
    } else {
        load_fai(&fai_path)?
    };

    if regions.is_empty() {
        return Ok(());
    }

    let mut map: FxHashMap<&str, &FaiEntry> = FxHashMap::default();
    for e in &entries {
        map.insert(e.name.as_str(), e);
    }

    let mut fa_file = File::open(fa_path)?;
    let mut out = BufWriter::with_capacity(1024 * 1024, io::stdout().lock());
    let mut raw_buf = Vec::new();
    let mut seq_buf = Vec::new();

    for reg in regions {
        let (entry, beg0, end0) = parse_faidx_region(reg, &map)?;
        writeln!(out, ">{}", reg)?;
        if beg0 >= end0 || entry.line_bases == 0 {
            continue;
        }
        let start_byte = entry.offset
            + (beg0 / entry.line_bases) * entry.line_width
            + (beg0 % entry.line_bases);
        let last_base = end0 - 1;
        let end_byte = entry.offset
            + (last_base / entry.line_bases) * entry.line_width
            + (last_base % entry.line_bases)
            + 1;
        let n_bytes = (end_byte - start_byte) as usize;

        raw_buf.resize(n_bytes, 0);
        fa_file.seek(SeekFrom::Start(start_byte))?;
        fa_file.read_exact(&mut raw_buf)?;

        seq_buf.clear();
        seq_buf.reserve((end0 - beg0) as usize);
        for &b in &raw_buf {
            if b != b'\n' && b != b'\r' {
                seq_buf.push(b);
            }
        }

        // Wrap at 60 bases per line (exact samtools faidx format)
        for chunk in seq_buf.chunks(60) {
            out.write_all(chunk)?;
            out.write_all(b"\n")?;
        }
    }
    out.flush()
}

fn parse_faidx_region<'a>(
    spec: &str,
    map: &FxHashMap<&str, &'a FaiEntry>,
) -> io::Result<(&'a FaiEntry, u64, u64)> {
    if let Some(&e) = map.get(spec) {
        return Ok((e, 0, e.length));
    }
    let colon = spec.rfind(':').ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("faidx: sequence '{}' not found", spec),
        )
    })?;
    let name = &spec[..colon];
    let coords = &spec[colon + 1..];
    let &e = map.get(name).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("faidx: sequence '{}' not found", name),
        )
    })?;

    if coords.is_empty() {
        return Ok((e, 0, e.length));
    }
    if let Some(dash) = coords.find('-') {
        let b_str = coords[..dash].replace(',', "");
        let e_str = coords[dash + 1..].replace(',', "");
        let beg1: u64 = if b_str.is_empty() {
            1
        } else {
            b_str.parse().map_err(|_| bad_reg(spec))?
        };
        let end1: u64 = if e_str.is_empty() {
            e.length
        } else {
            e_str.parse().map_err(|_| bad_reg(spec))?
        };
        let beg0 = beg1.saturating_sub(1).min(e.length);
        let end0 = end1.min(e.length).max(beg0);
        Ok((e, beg0, end0))
    } else {
        let b_str = coords.replace(',', "");
        let beg1: u64 = b_str.parse().map_err(|_| bad_reg(spec))?;
        let beg0 = beg1.saturating_sub(1).min(e.length);
        Ok((e, beg0, e.length))
    }
}

fn bad_reg(spec: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("faidx: invalid region '{}'", spec),
    )
}
