use crate::bed::{
    write_record_with_coords, ChromTable, OverlapOpts, ParsedFile,
};
use crate::index::ChromIndex;
use crate::io::FastWriter;
use rayon::prelude::*;
use std::io;

pub struct SubtractArgs {
    pub file_a: String,
    pub file_b: String,
    pub remove_entire: bool,     // -A
    pub remove_entire_sum: bool, // -N
    pub sorted: bool,
    pub header: bool,
    pub opts: OverlapOpts,
}

pub fn parse_subtract_args(args: &[String]) -> io::Result<SubtractArgs> {
    let mut cfg = SubtractArgs {
        file_a: String::new(),
        file_b: String::new(),
        remove_entire: false,
        remove_entire_sum: false,
        sorted: false,
        header: false,
        opts: OverlapOpts::default(),
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-a" => {
                i += 1;
                cfg.file_a = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -a"))?
                    .clone();
            }
            "-b" => {
                i += 1;
                cfg.file_b = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -b"))?
                    .clone();
            }
            "-A" => cfg.remove_entire = true,
            "-N" => cfg.remove_entire_sum = true,
            "-s" => cfg.opts.same_strand = true,
            "-S" => cfg.opts.diff_strand = true,
            "-f" => {
                i += 1;
                cfg.opts.min_f = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -f"))?;
                cfg.opts.has_f = true;
            }
            "-F" => {
                i += 1;
                cfg.opts.min_cap_f = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -F"))?;
                cfg.opts.has_cap_f = true;
            }
            "-r" => cfg.opts.reciprocal = true,
            "-e" => cfg.opts.either = true,
            "-sorted" => cfg.sorted = true,
            "-header" => cfg.header = true,
            "-g" | "-iobuf" => {
                i += 1;
            }
            "-nonamecheck" | "-bed" | "-nobuf" | "-split" => {}
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown subtract option: {}", other),
                ));
            }
        }
        i += 1;
    }
    if cfg.file_a.is_empty() || cfg.file_b.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "subtract requires -a <file> and -b <file>",
        ));
    }
    Ok(cfg)
}

pub fn run(cfg: &SubtractArgs) -> io::Result<()> {
    let mut chroms = ChromTable::new();
    let (file_a, file_b) = ParsedFile::load_pair(&cfg.file_a, &cfg.file_b, &mut chroms)?;

    let stdout = io::stdout();
    let mut writer = FastWriter::new(stdout.lock());

    if cfg.header && !file_a.headers.is_empty() {
        let mut hbuf = Vec::new();
        file_a.write_headers(&mut hbuf);
        writer.write_all(&hbuf)?;
    }

    if file_a.records.is_empty() {
        return writer.flush();
    }

    let indices = ChromIndex::build(&file_b.records, chroms.len());
    let a_bytes = file_a.buf.as_bytes();
    let simple = cfg.opts.is_simple();

    let chunk_size = 8192usize;
    let wave_recs = chunk_size * rayon::current_num_threads().max(1);
    for wave_slice in file_a.records.chunks(wave_recs) {
        let chunks: Vec<Vec<u8>> = wave_slice
            .par_chunks(chunk_size)
            .map(|chunk| {
            let mut out = Vec::with_capacity(chunk.len() * 24);
            let mut spans: Vec<(u64, u64)> = Vec::with_capacity(16);

            for a in chunk {
                let idx = &indices[a.chrom as usize];
                let (as0, ae0) = a.eff_bounds();
                let (lo, hi) = idx.candidate_range(as0, ae0);
                if lo >= hi {
                    out.extend_from_slice(a.line_bytes(a_bytes));
                    out.push(b'\n');
                    continue;
                }

                if cfg.remove_entire {
                    let any = if simple {
                        idx.has_any_overlap_simple(as0, ae0)
                    } else {
                        (lo..hi).any(|k| {
                            idx.ends[k] > as0
                                && cfg.opts.matches(a, &file_b.records[idx.rec_idx[k] as usize]).is_some()
                        })
                    };
                    if !any {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\n');
                    }
                    continue;
                }

                // Collect qualifying overlapping B spans clipped to A
                spans.clear();
                let mut any_hit = false;
                for k in lo..hi {
                    if idx.ends[k] > as0 {
                        let b = &file_b.records[idx.rec_idx[k] as usize];
                        let ok = if cfg.remove_entire_sum {
                            // -N checks strand/F only per-B, then checks sum against -f
                            cfg.opts.strand_ok(a.strand(), b.strand())
                        } else if simple {
                            true
                        } else {
                            cfg.opts.matches(a, b).is_some()
                        };
                        if ok {
                            any_hit = true;
                            if a.is_zero_len() {
                                // 0-length A overlapped by B is completely subtracted
                                spans.push((a.start, a.end));
                            } else {
                                let cs = a.start.max(b.start);
                                let ce = a.end.min(b.end);
                                if ce > cs {
                                    spans.push((cs, ce));
                                }
                            }
                        }
                    }
                }

                if !any_hit {
                    out.extend_from_slice(a.line_bytes(a_bytes));
                    out.push(b'\n');
                    continue;
                }

                if a.is_zero_len() {
                    // Completely removed when overlapped
                    continue;
                }

                if spans.is_empty() {
                    out.extend_from_slice(a.line_bytes(a_bytes));
                    out.push(b'\n');
                    continue;
                }

                // Merge overlapping/adjacent B spans (skip sort when already sorted by start!)
                let mut is_sorted = true;
                for w in spans.windows(2) {
                    if w[1].0 < w[0].0 {
                        is_sorted = false;
                        break;
                    }
                }
                if !is_sorted {
                    spans.sort_unstable();
                }

                if cfg.remove_entire_sum {
                    // Sum of merged covered bases vs -f threshold
                    let mut covered = 0u64;
                    let mut ms = spans[0].0;
                    let mut me = spans[0].1;
                    for &(s, e) in &spans[1..] {
                        if s <= me {
                            if e > me {
                                me = e;
                            }
                        } else {
                            covered += me - ms;
                            ms = s;
                            me = e;
                        }
                    }
                    covered += me - ms;
                    let req = if cfg.opts.has_f { cfg.opts.min_f } else { 1e-9 };
                    let frac = covered as f64 / (a.end - a.start) as f64;
                    if frac <= req {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\n');
                    }
                    continue;
                }

                // Emit uncovered gaps of [a.start, a.end)
                let a_line = a.line_bytes(a_bytes);
                let mut cur = a.start;
                for &(s, e) in &spans {
                    if s > cur {
                        write_record_with_coords(&mut out, a_line, file_a.format, cur, s);
                        out.push(b'\n');
                    }
                    if e > cur {
                        cur = e;
                    }
                }
                if cur < a.end {
                    write_record_with_coords(&mut out, a_line, file_a.format, cur, a.end);
                    out.push(b'\n');
                }
            }
            out
        })
        .collect();

        for ch in chunks {
            if !ch.is_empty() {
                writer.write_all(&ch)?;
            }
        }
    }
    writer.flush()
}
