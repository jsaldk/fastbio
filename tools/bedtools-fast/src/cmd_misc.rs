use crate::bed::{
    write_record_with_coords, ChromTable, GenomeFile, OverlapOpts, ParsedFile, STRAND_MINUS,
};
use crate::io::{push_u64, FastWriter};
use crate::simd;
use rayon::prelude::*;
use std::io;

// ======================== SLOP & FLANK ========================

pub struct SlopFlankArgs {
    pub input: String,
    pub genome: String,
    pub left: f64,
    pub right: f64,
    pub strand_based: bool,
    pub pct: bool,
    pub header: bool,
    pub is_flank: bool,
}

pub fn parse_slop_flank_args(args: &[String], is_flank: bool) -> io::Result<SlopFlankArgs> {
    let mut cfg = SlopFlankArgs {
        input: String::from("stdin"),
        genome: String::new(),
        left: 0.0,
        right: 0.0,
        strand_based: false,
        pct: false,
        header: false,
        is_flank,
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
            "-b" => {
                i += 1;
                let v: f64 = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -b"))?;
                cfg.left = v;
                cfg.right = v;
            }
            "-l" => {
                i += 1;
                cfg.left = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -l"))?;
            }
            "-r" => {
                i += 1;
                cfg.right = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -r"))?;
            }
            "-s" => cfg.strand_based = true,
            "-pct" => cfg.pct = true,
            "-header" => cfg.header = true,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown slop/flank option: {}", other),
                ));
            }
        }
        i += 1;
    }
    if cfg.genome.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "slop/flank requires -g <genome>",
        ));
    }
    Ok(cfg)
}

pub fn run_slop_flank(cfg: &SlopFlankArgs) -> io::Result<()> {
    let genome = GenomeFile::load(&cfg.genome)?;
    let mut chroms = ChromTable::new();
    let file = ParsedFile::load(&cfg.input, &mut chroms)?;

    let chrom_sizes: Vec<Option<u64>> = (0..chroms.len())
        .map(|cid| genome.sizes.get(chroms.name(cid as u32)).copied())
        .collect();

    let stdout = io::stdout();
    let mut writer = FastWriter::new(stdout.lock());

    if cfg.header && !file.headers.is_empty() {
        let mut hbuf = Vec::new();
        file.write_headers(&mut hbuf);
        writer.write_all(&hbuf)?;
    }

    let bytes = file.buf.as_bytes();
    let chunk_size = 8192usize;
    let wave_recs = chunk_size * rayon::current_num_threads().max(1);
    for wave_slice in file.records.chunks(wave_recs) {
        let chunks: Vec<Vec<u8>> = wave_slice
            .par_chunks(chunk_size)
            .map(|chunk| {
            let mut out = Vec::with_capacity(chunk.len() * 48);
            for r in chunk {
                let clen = match chrom_sizes[r.chrom as usize] {
                    Some(v) => v,
                    None => continue,
                };
                let (mut l_val, mut r_val) = if cfg.strand_based && r.strand() == STRAND_MINUS {
                    (cfg.right, cfg.left)
                } else {
                    (cfg.left, cfg.right)
                };
                if cfg.pct {
                    let (es, ee) = r.eff_bounds();
                    let flen = (ee - es) as f64;
                    l_val = (flen * l_val).trunc();
                    r_val = (flen * r_val).trunc();
                }
                let l_bp = l_val as i64;
                let r_bp = r_val as i64;
                let line = r.line_bytes(bytes);

                if !cfg.is_flank {
                    let ns = (r.start as i64 - l_bp).clamp(0, clen as i64) as u64;
                    let ne = (r.end as i64 + r_bp).clamp(0, clen as i64) as u64;
                    let (ns, ne) = if ns > ne { (ne, ne) } else { (ns, ne) };
                    write_record_with_coords(&mut out, line, file.format, ns, ne);
                    out.push(b'\n');
                } else if r.is_zero_len() && cfg.strand_based && r.strand() == STRAND_MINUS {
                    let p = r.start;
                    if l_bp > 0 {
                        let ls = p.saturating_sub(l_bp as u64);
                        let le = p.saturating_sub(2).min(clen);
                        if le > ls {
                            write_record_with_coords(&mut out, line, file.format, ls, le);
                            out.push(b'\n');
                        }
                    }
                    if r_bp > 0 {
                        let rs = (p.saturating_add(2)).min(clen);
                        let re = (p.saturating_add(r_bp as u64)).min(clen);
                        if re > rs {
                            write_record_with_coords(&mut out, line, file.format, rs, re);
                            out.push(b'\n');
                        }
                    }
                } else {
                    let (es, ee) = r.eff_bounds();
                    if l_bp > 0 {
                        let ls = es.saturating_sub(l_bp as u64);
                        let le = es.min(clen);
                        if le > ls {
                            write_record_with_coords(&mut out, line, file.format, ls, le);
                            out.push(b'\n');
                        }
                    }
                    if r_bp > 0 {
                        let rs = ee.min(clen);
                        let re = (ee.saturating_add(r_bp as u64)).min(clen);
                        if re > rs {
                            write_record_with_coords(&mut out, line, file.format, rs, re);
                            out.push(b'\n');
                        }
                    }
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

// ======================== COMPLEMENT ========================

pub struct ComplementArgs {
    pub input: String,
    pub genome: String,
    pub limit_chroms: bool,
}

pub fn parse_complement_args(args: &[String]) -> io::Result<ComplementArgs> {
    let mut cfg = ComplementArgs {
        input: String::from("stdin"),
        genome: String::new(),
        limit_chroms: false,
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
            "-L" => cfg.limit_chroms = true,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown complement option: {}", other),
                ));
            }
        }
        i += 1;
    }
    if cfg.genome.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "complement requires -g <genome>",
        ));
    }
    Ok(cfg)
}

pub fn run_complement(cfg: &ComplementArgs) -> io::Result<()> {
    let genome = GenomeFile::load(&cfg.genome)?;
    let mut chroms = ChromTable::new();
    for (name, _) in &genome.order {
        chroms.intern(name);
    }
    let file = ParsedFile::load(&cfg.input, &mut chroms)?;
    let n_g = genome.order.len();

    let mut by_chrom: Vec<Vec<(u64, u64)>> = (0..n_g).map(|_| Vec::new()).collect();
    for r in &file.records {
        let cid = r.chrom as usize;
        if cid < n_g {
            by_chrom[cid].push((r.start, r.end));
        }
    }

    let chunks: Vec<Vec<u8>> = by_chrom
        .into_par_iter()
        .enumerate()
        .map(|(cid, mut ivs)| {
            let cname = &genome.order[cid].0;
            let clen = genome.order[cid].1;
            let mut out = Vec::new();
            if ivs.is_empty() {
                if !cfg.limit_chroms && clen > 0 {
                    out.extend_from_slice(cname);
                    out.extend_from_slice(b"\t0\t");
                    push_u64(&mut out, clen);
                    out.push(b'\n');
                }
                return out;
            }
            if !ivs.windows(2).all(|w| w[0] <= w[1]) {
                ivs.sort_unstable();
            }
            let mut cur = 0u64;
            for (s, e) in ivs {
                let s = s.min(clen);
                let e = e.min(clen);
                if s > cur {
                    out.extend_from_slice(cname);
                    out.push(b'\t');
                    push_u64(&mut out, cur);
                    out.push(b'\t');
                    push_u64(&mut out, s);
                    out.push(b'\n');
                }
                if e > cur {
                    cur = e;
                }
            }
            if cur < clen {
                out.extend_from_slice(cname);
                out.push(b'\t');
                push_u64(&mut out, cur);
                out.push(b'\t');
                push_u64(&mut out, clen);
                out.push(b'\n');
            }
            out
        })
        .collect();

    let stdout = io::stdout();
    let mut writer = FastWriter::new(stdout.lock());
    for ch in chunks {
        if !ch.is_empty() {
            writer.write_all(&ch)?;
        }
    }
    writer.flush()
}

// ======================== JACCARD ========================

pub struct JaccardArgs {
    pub file_a: String,
    pub file_b: String,
    pub opts: OverlapOpts,
}

pub fn parse_jaccard_args(args: &[String]) -> io::Result<JaccardArgs> {
    let mut cfg = JaccardArgs {
        file_a: String::new(),
        file_b: String::new(),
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
            "-g" | "-iobuf" => {
                i += 1;
            }
            "-nonamecheck" | "-bed" | "-nobuf" | "-split" | "-header" => {}
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown jaccard option: {}", other),
                ));
            }
        }
        i += 1;
    }
    if cfg.file_a.is_empty() || cfg.file_b.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "jaccard requires -a <file> and -b <file>",
        ));
    }
    Ok(cfg)
}

fn merge_spans(mut spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    if spans.is_empty() {
        return spans;
    }
    if !spans.windows(2).all(|w| w[0] <= w[1]) {
        spans.sort_unstable();
    }
    let mut out = Vec::with_capacity(spans.len());
    let mut cs = spans[0].0;
    let mut ce = spans[0].1;
    for &(s, e) in &spans[1..] {
        if s <= ce {
            if e > ce {
                ce = e;
            }
        } else {
            out.push((cs, ce));
            cs = s;
            ce = e;
        }
    }
    out.push((cs, ce));
    out
}

pub fn run_jaccard(cfg: &JaccardArgs) -> io::Result<()> {
    let mut chroms = ChromTable::new();
    let file_a = ParsedFile::load(&cfg.file_a, &mut chroms)?;
    let file_b = ParsedFile::load(&cfg.file_b, &mut chroms)?;
    let nc = chroms.len();

    let mut a_by_c: Vec<Vec<(u64, u64)>> = (0..nc).map(|_| Vec::new()).collect();
    let mut b_by_c: Vec<Vec<(u64, u64)>> = (0..nc).map(|_| Vec::new()).collect();

    for r in &file_a.records {
        let (s, e) = r.eff_bounds();
        a_by_c[r.chrom as usize].push((s, e));
    }
    for r in &file_b.records {
        let (s, e) = r.eff_bounds();
        b_by_c[r.chrom as usize].push((s, e));
    }

    let totals: Vec<(u64, u64, u64, u64)> = a_by_c
        .into_par_iter()
        .zip(b_by_c.into_par_iter())
        .map(|(a_spans, b_spans)| {
            let ma = merge_spans(a_spans);
            let mb = merge_spans(b_spans);
            let sum_a: u64 = ma.iter().map(|&(s, e)| e - s).sum();
            let sum_b: u64 = mb.iter().map(|&(s, e)| e - s).sum();
            let mut inter = 0u64;
            let mut n_inter = 0u64;
            let mut i = 0;
            let mut j = 0;
            while i < ma.len() && j < mb.len() {
                let (as0, ae0) = ma[i];
                let (bs0, be0) = mb[j];
                let os = as0.max(bs0);
                let oe = ae0.min(be0);
                if oe > os {
                    inter += oe - os;
                    n_inter += 1;
                }
                if ae0 < be0 {
                    i += 1;
                } else {
                    j += 1;
                }
            }
            (sum_a, sum_b, inter, n_inter)
        })
        .collect();

    let mut sum_a = 0u64;
    let mut sum_b = 0u64;
    let mut inter = 0u64;
    let mut n_inter = 0u64;
    for (sa, sb, ov, ni) in totals {
        sum_a += sa;
        sum_b += sb;
        inter += ov;
        n_inter += ni;
    }

    let union = (sum_a + sum_b).saturating_sub(inter);
    let jaccard = if union > 0 {
        inter as f64 / union as f64
    } else {
        0.0
    };

    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(b"intersection\tunion\tjaccard\tn_intersections\n");
    push_u64(&mut out, inter);
    out.push(b'\t');
    push_u64(&mut out, union);
    out.push(b'\t');
    simd::push_fmt_g(&mut out, jaccard, 6);
    out.push(b'\t');
    push_u64(&mut out, n_inter);
    out.push(b'\n');

    let stdout = io::stdout();
    let mut writer = FastWriter::new(stdout.lock());
    writer.write_all(&out)?;
    writer.flush()
}
