//! Drop-in accelerated `extract` and `multi-extract` matching Glimmer 3.02.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};

use crate::dna::read_fasta;
use crate::simd::revcomp_ascii_lower;

fn print_help(multi: bool) {
    let name = if multi { "multi-extract" } else { "extract" };
    eprintln!(
        "USAGE:  {name} [options] <sequence-file> <coords>\n\
         \n\
         Extract subsequences specified by <coords> from FASTA <sequence-file>.\n\
         Specify \"-\" for <coords> to read from standard input.\n\
         \n\
         Options:\n\
          -2, --2_fields    Output each sequence as 2 fields (tag and sequence) on one line\n\
          -d, --dir         Use frame column to specify direction (+ forward, - reverse)\n\
          -h, --help        Print this message\n\
          -l, --minlen <n>  Do not output sequences shorter than <n> bases\n\
          -s, --nostart     Omit the first 3 characters of each output string\n\
          -t, --nostop      Omit the last 3 characters of each output string\n\
          -w, --nowrap      Do not wrap coordinates around circular genome"
    );
}

#[derive(Clone, Debug)]
struct ExtractConfig {
    two_fields: bool,
    use_dir: bool,
    min_len: usize,
    no_start: bool,
    no_stop: bool,
    no_wrap: bool,
    seq_file: String,
    coord_file: String,
}

fn parse_args(args: &[String], multi: bool) -> Result<Option<ExtractConfig>, String> {
    let mut two_fields = false;
    let mut use_dir = false;
    let mut min_len = 0usize;
    let mut no_start = false;
    let mut no_stop = false;
    let mut no_wrap = false;
    let mut pos = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_help(multi);
                return Ok(None);
            }
            "-2" | "--2_fields" | "--2fields" => two_fields = true,
            "-d" | "--dir" => use_dir = true,
            "-s" | "--nostart" => no_start = true,
            "-t" | "-n" | "--nostop" => no_stop = true,
            "-w" | "--nowrap" => no_wrap = true,
            "-l" | "--minlen" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -l/--minlen")?;
                min_len = v
                    .parse::<usize>()
                    .map_err(|_| format!("Bad minlen value {:?}", v))?;
            }
            _ if a.starts_with('-') && a != "-" => {
                if a.starts_with("-l") && a.len() > 2 {
                    min_len = a[2..]
                        .parse::<usize>()
                        .map_err(|_| format!("Bad minlen value {:?}", &a[2..]))?;
                } else {
                    // Support bundled short boolean flags like -tw or -2t.
                    let mut ok = true;
                    for ch in a[1..].chars() {
                        match ch {
                            '2' => two_fields = true,
                            'd' => use_dir = true,
                            's' => no_start = true,
                            't' | 'n' => no_stop = true,
                            'w' => no_wrap = true,
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        return Err(format!("Unrecognized option: {}", a));
                    }
                }
            }
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }

    if pos.len() != 2 {
        let name = if multi { "multi-extract" } else { "extract" };
        return Err(format!("USAGE: {} [options] <sequence-file> <coords>", name));
    }

    Ok(Some(ExtractConfig {
        two_fields,
        use_dir,
        min_len,
        no_start,
        no_stop,
        no_wrap,
        seq_file: pos[0].clone(),
        coord_file: pos[1].clone(),
    }))
}

/// Extract a subsequence from `seq` (lowercase ASCII, 1-based inclusive coordinates `start`, `stop`).
fn extract_subseq(
    seq: &[u8],
    start_1: isize,
    stop_1: isize,
    frame_opt: Option<i32>,
    cfg: &ExtractConfig,
    tmp_fwd: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let n = seq.len() as isize;
    if n == 0 {
        return Err("Empty sequence".to_string());
    }
    if start_1 < 1 || start_1 > n || stop_1 < 1 || stop_1 > n {
        return Err(format!(
            "Coordinates {}..{} out of range 1..{}",
            start_1, stop_1, n
        ));
    }

    let s0 = (start_1 - 1) as usize;
    let e0 = (stop_1 - 1) as usize;
    let nu = seq.len();

    let (is_rev, wraps) = if cfg.no_wrap {
        (start_1 > stop_1, false)
    } else if cfg.use_dir {
        let fr = frame_opt.unwrap_or(if start_1 <= stop_1 { 1 } else { -1 });
        if fr >= 0 {
            (false, start_1 > stop_1)
        } else {
            (true, start_1 < stop_1)
        }
    } else {
        // Shorter arc around the circle.
        let fwd_len = if e0 >= s0 { e0 - s0 + 1 } else { nu - s0 + e0 + 1 };
        let rev_len = if s0 >= e0 { s0 - e0 + 1 } else { s0 + 1 + nu - e0 };
        if fwd_len <= rev_len {
            (false, s0 > e0)
        } else {
            (true, s0 < e0)
        }
    };

    tmp_fwd.clear();
    if !is_rev {
        if !wraps {
            tmp_fwd.extend_from_slice(&seq[s0..=e0]);
        } else {
            tmp_fwd.extend_from_slice(&seq[s0..]);
            tmp_fwd.extend_from_slice(&seq[..=e0]);
        }
        out.clear();
        out.extend_from_slice(tmp_fwd);
    } else {
        if !wraps {
            // Reverse strand linear: e0 <= s0, extract [e0..=s0] then revcomp.
            tmp_fwd.extend_from_slice(&seq[e0..=s0]);
        } else {
            // Reverse strand wraps around 1 -> N: forward segment is [e0..nu) + [0..=s0].
            tmp_fwd.extend_from_slice(&seq[e0..]);
            tmp_fwd.extend_from_slice(&seq[..=s0]);
        }
        out.resize(tmp_fwd.len(), 0);
        revcomp_ascii_lower(tmp_fwd, out);
    }

    // Apply -s (--nostart) and -t (--nostop).
    let mut lo = 0usize;
    let mut hi = out.len();
    if cfg.no_start {
        lo = lo.saturating_add(3).min(hi);
    }
    if cfg.no_stop {
        hi = hi.saturating_sub(3).max(lo);
    }
    if lo > 0 || hi < out.len() {
        out.copy_within(lo..hi, 0);
        out.truncate(hi - lo);
    }
    Ok(())
}

fn write_entry<W: Write>(
    w: &mut W,
    id: &str,
    seq_tag: Option<&str>,
    start_1: isize,
    stop_1: isize,
    subseq: &[u8],
    two_fields: bool,
) -> io::Result<()> {
    if two_fields {
        let label = seq_tag.unwrap_or(id);
        write!(w, "{:<10} ", label)?;
        w.write_all(subseq)?;
        w.write_all(b"\n")?;
    } else {
        match seq_tag {
            Some(tag) => writeln!(
                w,
                ">{}  {}  {} {}  len={}",
                id,
                tag,
                start_1,
                stop_1,
                subseq.len()
            )?,
            None => writeln!(w, ">{}  {} {}  len={}", id, start_1, stop_1, subseq.len())?,
        }
        let mut off = 0usize;
        while off < subseq.len() {
            let end = (off + 60).min(subseq.len());
            w.write_all(&subseq[off..end])?;
            w.write_all(b"\n")?;
            off = end;
        }
    }
    Ok(())
}

pub fn run_extract(args: &[String]) -> Result<(), String> {
    let Some(cfg) = parse_args(args, false)? else {
        return Ok(());
    };
    let records = read_fasta(&cfg.seq_file)
        .map_err(|e| format!("Cannot read sequence file {:?}: {}", cfg.seq_file, e))?;
    if records.is_empty() {
        return Err(format!("No sequences in {:?}", cfg.seq_file));
    }
    let seq = &records[0].seq;

    let reader: Box<dyn BufRead> = if cfg.coord_file == "-" {
        Box::new(BufReader::new(io::stdin()))
    } else {
        let f = File::open(&cfg.coord_file)
            .map_err(|e| format!("Cannot open coords file {:?}: {}", cfg.coord_file, e))?;
        Box::new(BufReader::with_capacity(256 * 1024, f))
    };

    let stdout = io::stdout();
    let mut out_w = BufWriter::with_capacity(256 * 1024, stdout.lock());
    let mut tmp_fwd = Vec::with_capacity(4096);
    let mut subseq = Vec::with_capacity(4096);

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("Error reading coords: {}", e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('>') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_ascii_whitespace().collect();
        if parts.len() < 3 {
            eprintln!("ERROR:  Skipped following coord line\n{}", line);
            continue;
        }
        let Ok(start_1) = parts[1].parse::<isize>() else {
            eprintln!("ERROR:  Skipped following coord line\n{}", line);
            continue;
        };
        let Ok(stop_1) = parts[2].parse::<isize>() else {
            eprintln!("ERROR:  Skipped following coord line\n{}", line);
            continue;
        };
        let frame_opt = parts.get(3).and_then(|s| s.parse::<i32>().ok());
        if let Err(msg) = extract_subseq(seq, start_1, stop_1, frame_opt, &cfg, &mut tmp_fwd, &mut subseq) {
            eprintln!("ERROR:  {} (line: {})", msg, line);
            continue;
        }
        if subseq.len() < cfg.min_len {
            continue;
        }
        write_entry(&mut out_w, parts[0], None, start_1, stop_1, &subseq, cfg.two_fields)
            .map_err(|e| format!("Write error: {}", e))?;
    }

    out_w.flush().map_err(|e| format!("Flush error: {}", e))
}

pub fn run_multi_extract(args: &[String]) -> Result<(), String> {
    let Some(cfg) = parse_args(args, true)? else {
        return Ok(());
    };
    let records = read_fasta(&cfg.seq_file)
        .map_err(|e| format!("Cannot read sequence file {:?}: {}", cfg.seq_file, e))?;
    if records.is_empty() {
        return Err(format!("No sequences in {:?}", cfg.seq_file));
    }

    let mut by_id: HashMap<&str, usize> = HashMap::with_capacity(records.len() * 2);
    for (idx, r) in records.iter().enumerate() {
        by_id.insert(r.id.as_str(), idx);
    }

    let reader: Box<dyn BufRead> = if cfg.coord_file == "-" {
        Box::new(BufReader::new(io::stdin()))
    } else {
        let f = File::open(&cfg.coord_file)
            .map_err(|e| format!("Cannot open coords file {:?}: {}", cfg.coord_file, e))?;
        Box::new(BufReader::with_capacity(256 * 1024, f))
    };

    // Group coordinate entries by FASTA contig index so output streams in FASTA contig order,
    // matching stock Glimmer 3.02 `multi-extract`.
    struct MultiCoord {
        id: String,
        start_1: isize,
        stop_1: isize,
        frame_opt: Option<i32>,
        raw_line: String,
    }
    let mut by_contig: Vec<Vec<MultiCoord>> = (0..records.len()).map(|_| Vec::new()).collect();

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("Error reading coords: {}", e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('>') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_ascii_whitespace().collect();
        if parts.len() < 4 {
            eprintln!("ERROR:  Skipped following coord line\n{}", line);
            continue;
        }
        let id = parts[0];
        let tag = parts[1];
        let Ok(start_1) = parts[2].parse::<isize>() else {
            eprintln!("ERROR:  Skipped following coord line\n{}", line);
            continue;
        };
        let Ok(stop_1) = parts[3].parse::<isize>() else {
            eprintln!("ERROR:  Skipped following coord line\n{}", line);
            continue;
        };
        let frame_opt = parts.get(4).and_then(|s| s.parse::<i32>().ok());
        let Some(&rec_idx) = by_id.get(tag) else {
            eprintln!("ERROR:  Sequence tag {:?} not found", tag);
            continue;
        };
        by_contig[rec_idx].push(MultiCoord {
            id: id.to_string(),
            start_1,
            stop_1,
            frame_opt,
            raw_line: line,
        });
    }

    let stdout = io::stdout();
    let mut out_w = BufWriter::with_capacity(256 * 1024, stdout.lock());
    let mut tmp_fwd = Vec::with_capacity(4096);
    let mut subseq = Vec::with_capacity(4096);

    for (rec, coords) in records.iter().zip(by_contig.iter()) {
        for c in coords {
            if let Err(msg) = extract_subseq(
                &rec.seq,
                c.start_1,
                c.stop_1,
                c.frame_opt,
                &cfg,
                &mut tmp_fwd,
                &mut subseq,
            ) {
                eprintln!("ERROR:  {} (line: {})", msg, c.raw_line);
                continue;
            }
            if subseq.len() < cfg.min_len {
                continue;
            }
            write_entry(
                &mut out_w,
                &c.id,
                Some(rec.id.as_str()),
                c.start_1,
                c.stop_1,
                &subseq,
                cfg.two_fields,
            )
            .map_err(|e| format!("Write error: {}", e))?;
        }
    }

    out_w.flush().map_err(|e| format!("Flush error: {}", e))
}
