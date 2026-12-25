use crate::bed::{
    extract_bed12_blocks, ChromTable, GenomeFile, ParsedFile, STRAND_MINUS, STRAND_PLUS,
};
use crate::io::{push_u64, FastWriter};
use crate::simd;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenomeCovMode {
    Hist,
    BedGraph,
    BedGraphAll,
    PerBase1,
    PerBase0NonZero,
}

pub struct GenomeCovArgs {
    pub input: String,
    pub genome: String,
    pub mode: GenomeCovMode,
    pub strand: Option<u8>,
    pub split: bool,
    pub max_depth: Option<u64>,
    pub scale: f64,
    pub has_scale: bool,
    pub only_5p: bool,
    pub only_3p: bool,
}

pub fn parse_genomecov_args(args: &[String]) -> io::Result<GenomeCovArgs> {
    let mut cfg = GenomeCovArgs {
        input: String::new(),
        genome: String::new(),
        mode: GenomeCovMode::Hist,
        strand: None,
        split: false,
        max_depth: None,
        scale: 1.0,
        has_scale: false,
        only_5p: false,
        only_3p: false,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-i" => {
                i += 1;
                cfg.input = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -i"))?
                    .clone();
            }
            "-g" => {
                i += 1;
                cfg.genome = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -g"))?
                    .clone();
            }
            "-bg" => cfg.mode = GenomeCovMode::BedGraph,
            "-bga" => cfg.mode = GenomeCovMode::BedGraphAll,
            "-d" => cfg.mode = GenomeCovMode::PerBase1,
            "-dz" => cfg.mode = GenomeCovMode::PerBase0NonZero,
            "-split" => cfg.split = true,
            "-strand" => {
                i += 1;
                cfg.strand = match args.get(i).map(|s| s.as_str()) {
                    Some("+") => Some(STRAND_PLUS),
                    Some("-") => Some(STRAND_MINUS),
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Invalid -strand (expected + or -)",
                        ))
                    }
                };
            }
            "-max" => {
                i += 1;
                cfg.max_depth = Some(
                    args.get(i)
                        .and_then(|s| s.parse().ok())
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -max"))?,
                );
            }
            "-scale" => {
                i += 1;
                cfg.scale = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -scale"))?;
                cfg.has_scale = true;
            }
            "-5" => cfg.only_5p = true,
            "-3" => cfg.only_3p = true,
            "-trackline" | "-trackopts" => {
                if args[i] == "-trackopts" {
                    i += 1;
                }
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown genomecov option: {}", other),
                ));
            }
        }
        i += 1;
    }
    if cfg.input.is_empty() || cfg.genome.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "genomecov requires -i <file> and -g <genome>",
        ));
    }
    Ok(cfg)
}

#[inline]
fn push_depth(out: &mut Vec<u8>, depth: u64, cfg: &GenomeCovArgs) {
    if cfg.has_scale {
        simd::push_fmt_g(out, (depth as f64) * cfg.scale, 6);
    } else {
        push_u64(out, depth);
    }
}

pub fn run(cfg: &GenomeCovArgs) -> io::Result<()> {
    let genome = GenomeFile::load(&cfg.genome)?;
    let mut chroms = ChromTable::new();
    // Pre-intern genome chromosomes so their IDs match genome.order indices!
    for (name, _) in &genome.order {
        chroms.intern(name);
    }
    let file = ParsedFile::load(&cfg.input, &mut chroms)?;
    let bytes = file.buf.as_bytes();
    let n_g = genome.order.len();

    // Pre-count intervals per genome chromosome to avoid repeated Vec reallocations
    let mut counts = vec![0usize; n_g];
    for r in &file.records {
        let cid = r.chrom as usize;
        if cid < n_g {
            if let Some(req_st) = cfg.strand {
                if r.strand() != req_st {
                    continue;
                }
            }
            counts[cid] += 1;
        }
    }
    let mut starts_by_c: Vec<Vec<u64>> = counts.iter().map(|&c| Vec::with_capacity(c)).collect();
    let mut ends_by_c: Vec<Vec<u64>> = counts.into_iter().map(Vec::with_capacity).collect();
    let mut blocks = Vec::new();

    for r in &file.records {
        let cid = r.chrom as usize;
        if cid >= n_g {
            continue;
        }
        if let Some(req_st) = cfg.strand {
            if r.strand() != req_st {
                continue;
            }
        }
        let clen = genome.order[cid].1;
        if cfg.only_5p || cfg.only_3p {
            let is_minus = r.strand() == STRAND_MINUS;
            let use_start = (cfg.only_5p && !is_minus) || (cfg.only_3p && is_minus);
            let (s, e) = if use_start {
                (r.start, (r.start + 1).min(clen))
            } else {
                (r.end.saturating_sub(1), r.end.min(clen))
            };
            if e > s && s < clen {
                starts_by_c[cid].push(s);
                ends_by_c[cid].push(e);
            }
            continue;
        }
        if cfg.split {
            extract_bed12_blocks(r, bytes, &mut blocks);
            for &(bs, be) in &blocks {
                let s = bs.min(clen);
                let e = be.min(clen);
                if e > s {
                    starts_by_c[cid].push(s);
                    ends_by_c[cid].push(e);
                }
            }
        } else {
            let s = r.start.min(clen);
            let e = r.end.min(clen);
            if e > s {
                starts_by_c[cid].push(s);
                ends_by_c[cid].push(e);
            }
        }
    }

    // Parallel sort & sweep per chromosome (zero-clone move + skip sort if already sorted)!
    let per_chrom: Vec<(Vec<u8>, FxHashMap<u64, u64>, u64)> = starts_by_c
        .into_par_iter()
        .zip(ends_by_c.into_par_iter())
        .enumerate()
        .map(|(cid, (mut starts, mut ends))| {
            let cname = &genome.order[cid].0;
            let clen = genome.order[cid].1;
            if !starts.windows(2).all(|w| w[0] <= w[1]) {
                starts.sort_unstable();
            }
            if !ends.windows(2).all(|w| w[0] <= w[1]) {
                ends.sort_unstable();
            }

            let mut out = match cfg.mode {
                GenomeCovMode::BedGraph | GenomeCovMode::BedGraphAll => {
                    Vec::with_capacity(starts.len().saturating_mul(20).min(16 * 1024 * 1024))
                }
                _ => Vec::new(),
            };
            let mut hist: FxHashMap<u64, u64> = FxHashMap::default();

            let mut si = 0usize;
            let mut ei = 0usize;
            let mut run_start = 0u64;
            let mut depth = 0u64;
            let n = starts.len();

            // Helper closure for emitting a constant-depth run [run_s, run_e)
            let emit_run = |out: &mut Vec<u8>,
                            hist: &mut FxHashMap<u64, u64>,
                            rs: u64,
                            re: u64,
                            d: u64| {
                if re <= rs {
                    return;
                }
                match cfg.mode {
                    GenomeCovMode::Hist => {
                        let key = match cfg.max_depth {
                            Some(m) if d >= m => m,
                            _ => d,
                        };
                        *hist.entry(key).or_insert(0) += re - rs;
                    }
                    GenomeCovMode::BedGraph => {
                        if d > 0 {
                            out.extend_from_slice(cname);
                            out.push(b'\t');
                            push_u64(out, rs);
                            out.push(b'\t');
                            push_u64(out, re);
                            out.push(b'\t');
                            push_depth(out, d, cfg);
                            out.push(b'\n');
                        }
                    }
                    GenomeCovMode::BedGraphAll => {
                        out.extend_from_slice(cname);
                        out.push(b'\t');
                        push_u64(out, rs);
                        out.push(b'\t');
                        push_u64(out, re);
                        out.push(b'\t');
                        push_depth(out, d, cfg);
                        out.push(b'\n');
                    }
                    GenomeCovMode::PerBase1 => {
                        for p in rs..re {
                            out.extend_from_slice(cname);
                            out.push(b'\t');
                            push_u64(out, p + 1);
                            out.push(b'\t');
                            push_depth(out, d, cfg);
                            out.push(b'\n');
                        }
                    }
                    GenomeCovMode::PerBase0NonZero => {
                        if d > 0 {
                            for p in rs..re {
                                out.extend_from_slice(cname);
                                out.push(b'\t');
                                push_u64(out, p);
                                out.push(b'\t');
                                push_depth(out, d, cfg);
                                out.push(b'\n');
                            }
                        }
                    }
                }
            };

            while si < n || ei < n {
                let next_s = if si < n { starts[si] } else { u64::MAX };
                let next_e = if ei < n { ends[ei] } else { u64::MAX };
                let pos = next_s.min(next_e);
                let mut new_depth = depth;
                while si < n && starts[si] == pos {
                    new_depth += 1;
                    si += 1;
                }
                while ei < n && ends[ei] == pos {
                    new_depth -= 1;
                    ei += 1;
                }
                if new_depth != depth {
                    if pos > run_start {
                        emit_run(&mut out, &mut hist, run_start, pos, depth);
                    }
                    run_start = pos;
                    depth = new_depth;
                }
            }
            if run_start < clen {
                emit_run(&mut out, &mut hist, run_start, clen, depth);
            }

            if cfg.mode == GenomeCovMode::Hist && clen > 0 {
                let mut pairs: Vec<(u64, u64)> = hist.iter().map(|(&d, &c)| (d, c)).collect();
                pairs.sort_unstable_by_key(|&(d, _)| d);
                for (d, c) in pairs {
                    let frac = c as f64 / clen as f64;
                    out.extend_from_slice(cname);
                    out.push(b'\t');
                    push_u64(&mut out, d);
                    out.push(b'\t');
                    push_u64(&mut out, c);
                    out.push(b'\t');
                    push_u64(&mut out, clen);
                    out.push(b'\t');
                    simd::push_fmt_g(&mut out, frac, 6);
                    out.push(b'\n');
                }
            }
            (out, hist, clen)
        })
        .collect();

    let stdout = io::stdout();
    let mut writer = FastWriter::new(stdout.lock());
    let mut global_hist: FxHashMap<u64, u64> = FxHashMap::default();
    let mut total_len = 0u64;

    for (ch, hist, clen) in per_chrom {
        if !ch.is_empty() {
            writer.write_all(&ch)?;
        }
        if cfg.mode == GenomeCovMode::Hist {
            total_len += clen;
            for (d, c) in hist {
                *global_hist.entry(d).or_insert(0) += c;
            }
        }
    }

    if cfg.mode == GenomeCovMode::Hist && total_len > 0 {
        let mut pairs: Vec<(u64, u64)> = global_hist.into_iter().collect();
        pairs.sort_unstable_by_key(|&(d, _)| d);
        let mut tail = Vec::new();
        for (d, c) in pairs {
            let frac = c as f64 / total_len as f64;
            tail.extend_from_slice(b"genome\t");
            push_u64(&mut tail, d);
            tail.push(b'\t');
            push_u64(&mut tail, c);
            tail.push(b'\t');
            push_u64(&mut tail, total_len);
            tail.push(b'\t');
            simd::push_fmt_g(&mut tail, frac, 6);
            tail.push(b'\n');
        }
        writer.write_all(&tail)?;
    }

    writer.flush()
}
