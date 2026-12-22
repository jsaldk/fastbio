use crate::bed::{
    extract_bed12_blocks, format_null_record, write_record_with_coords, ChromTable, FileFormat,
    OverlapOpts, ParsedFile, Record, STRAND_MINUS,
};
use crate::index::{ucsc_bin_order, ChromIndex};
use crate::io::{push_u64, FastWriter};
use rayon::prelude::*;
use std::io::{self, Write};

#[derive(Clone, Debug, Default)]
pub struct IntersectArgs {
    pub file_a: String,
    pub files_b: Vec<String>,
    pub wa: bool,
    pub wb: bool,
    pub wo: bool,
    pub wao: bool,
    pub loj: bool,
    pub u: bool,
    pub v: bool,
    pub c: bool,
    pub cap_c: bool,
    pub sorted: bool,
    pub header: bool,
    pub split: bool,
    pub genome: Option<String>,
    pub opts: OverlapOpts,
    // Window-specific fields (when is_window == true)
    pub is_window: bool,
    pub win_l: u64,
    pub win_r: u64,
    pub win_sw: bool,
}

pub fn parse_intersect_args(args: &[String]) -> io::Result<IntersectArgs> {
    let mut cfg = IntersectArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-a" | "-abam" => {
                i += 1;
                cfg.file_a = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -a argument"))?
                    .clone();
            }
            "-b" => {
                i += 1;
                if i >= args.len() {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "Missing -b argument"));
                }
                while i < args.len() && (!args[i].starts_with('-') || args[i] == "-") {
                    cfg.files_b.push(args[i].clone());
                    i += 1;
                }
                continue;
            }
            "-wa" => cfg.wa = true,
            "-wb" => cfg.wb = true,
            "-wo" => cfg.wo = true,
            "-wao" => cfg.wao = true,
            "-loj" => cfg.loj = true,
            "-u" => cfg.u = true,
            "-v" => cfg.v = true,
            "-c" => cfg.c = true,
            "-C" => cfg.cap_c = true,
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
            "-split" => cfg.split = true,
            "-g" => {
                i += 1;
                cfg.genome = args.get(i).cloned();
            }
            "-nonamecheck" | "-bed" | "-nobuf" | "-ubam" => {}
            "-iobuf" => {
                i += 1;
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown intersect option: {}", other),
                ));
            }
        }
        i += 1;
    }
    if cfg.file_a.is_empty() || cfg.files_b.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "intersect requires -a <file> and -b <file>",
        ));
    }
    Ok(cfg)
}

pub fn parse_window_args(args: &[String]) -> io::Result<IntersectArgs> {
    let mut cfg = IntersectArgs {
        is_window: true,
        win_l: 1000,
        win_r: 1000,
        wa: true,
        wb: true,
        ..Default::default()
    };
    let mut saw_l = false;
    let mut saw_r = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-a" | "-abam" => {
                i += 1;
                cfg.file_a = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -a"))?
                    .clone();
            }
            "-b" => {
                i += 1;
                cfg.files_b.push(
                    args.get(i)
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -b"))?
                        .clone(),
                );
            }
            "-w" => {
                i += 1;
                let w: u64 = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -w"))?;
                if !saw_l {
                    cfg.win_l = w;
                }
                if !saw_r {
                    cfg.win_r = w;
                }
            }
            "-l" => {
                i += 1;
                cfg.win_l = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -l"))?;
                saw_l = true;
            }
            "-r" => {
                i += 1;
                cfg.win_r = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -r"))?;
                saw_r = true;
            }
            "-sw" => cfg.win_sw = true,
            "-sm" => cfg.opts.same_strand = true,
            "-Sm" => cfg.opts.diff_strand = true,
            "-u" => cfg.u = true,
            "-c" => cfg.c = true,
            "-v" => cfg.v = true,
            "-header" => cfg.header = true,
            "-bed" | "-ubam" => {}
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown window option: {}", other),
                ));
            }
        }
        i += 1;
    }
    if cfg.file_a.is_empty() || cfg.files_b.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "window requires -a <file> and -b <file>",
        ));
    }
    Ok(cfg)
}

#[inline]
fn window_query_bounds(a: &Record, cfg: &IntersectArgs) -> (u64, u64) {
    let (as0, ae0) = a.eff_bounds();
    if !cfg.is_window {
        return (as0, ae0);
    }
    let (l, r) = if cfg.win_sw && a.strand() == STRAND_MINUS {
        (cfg.win_r, cfg.win_l)
    } else {
        (cfg.win_l, cfg.win_r)
    };
    (as0.saturating_sub(l), ae0.saturating_add(r))
}

#[inline]
fn write_overlap_line(
    out: &mut Vec<u8>,
    a: &Record,
    a_bytes: &[u8],
    a_fmt: FileFormat,
    b: &Record,
    b_bytes: &[u8],
    ov_bp: u64,
    cfg: &IntersectArgs,
    b_file_idx: Option<usize>,
) {
    let a_line = a.line_bytes(a_bytes);
    let b_line = b.line_bytes(b_bytes);

    if cfg.is_window {
        out.extend_from_slice(a_line);
        out.push(b'\t');
        out.extend_from_slice(b_line);
        out.push(b'\n');
        return;
    }

    if cfg.wo || cfg.wao {
        out.extend_from_slice(a_line);
        if let Some(fi) = b_file_idx {
            out.push(b'\t');
            push_u64(out, (fi + 1) as u64);
        }
        out.push(b'\t');
        out.extend_from_slice(b_line);
        out.push(b'\t');
        push_u64(out, ov_bp);
        out.push(b'\n');
    } else if cfg.loj {
        out.extend_from_slice(a_line);
        if let Some(fi) = b_file_idx {
            out.push(b'\t');
            push_u64(out, (fi + 1) as u64);
        }
        out.push(b'\t');
        out.extend_from_slice(b_line);
        out.push(b'\n');
    } else if cfg.wa && cfg.wb {
        out.extend_from_slice(a_line);
        if let Some(fi) = b_file_idx {
            out.push(b'\t');
            push_u64(out, (fi + 1) as u64);
        }
        out.push(b'\t');
        out.extend_from_slice(b_line);
        out.push(b'\n');
    } else if cfg.wa {
        out.extend_from_slice(a_line);
        out.push(b'\n');
    } else if cfg.wb {
        let (cs, ce) = clipped_coords(a, b);
        write_record_with_coords(out, a_line, a_fmt, cs, ce);
        if let Some(fi) = b_file_idx {
            out.push(b'\t');
            push_u64(out, (fi + 1) as u64);
        }
        out.push(b'\t');
        out.extend_from_slice(b_line);
        out.push(b'\n');
    } else {
        let (cs, ce) = clipped_coords(a, b);
        write_record_with_coords(out, a_line, a_fmt, cs, ce);
        out.push(b'\n');
    }
}

#[inline]
fn clipped_coords(a: &Record, b: &Record) -> (u64, u64) {
    if a.is_zero_len() {
        (a.start, a.end)
    } else if b.is_zero_len() {
        (b.start, b.end)
    } else {
        (a.start.max(b.start), a.end.min(b.end))
    }
}

pub fn run(cfg: &IntersectArgs) -> io::Result<()> {
    let mut chroms = ChromTable::new();
    let file_a = ParsedFile::load(&cfg.file_a, &mut chroms)?;
    let mut files_b = Vec::with_capacity(cfg.files_b.len());
    for bp in &cfg.files_b {
        files_b.push(ParsedFile::load(bp, &mut chroms)?);
    }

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

    if files_b.len() == 1 {
        run_single_b(&file_a, &files_b[0], chroms.len(), cfg, &mut writer)?;
    } else {
        run_multi_b(&file_a, &files_b, chroms.len(), cfg, &mut writer)?;
    }
    writer.flush()
}

/// Fast path for `-sorted` single-B intersect: O(N + M) two-pointer sweep per chromosome, parallelized across chromosomes!
fn try_sorted_sweep(
    a_recs: &[Record],
    a_bytes: &[u8],
    a_fmt: FileFormat,
    b_recs: &[Record],
    b_bytes: &[u8],
    b_null: &[u8],
    num_chroms: usize,
    cfg: &IntersectArgs,
    writer: &mut FastWriter<impl Write>,
) -> io::Result<bool> {
    if cfg.is_window || cfg.split {
        return Ok(false);
    }

    // Group contiguous chromosome runs in A and verify sorted by eff_start within each chrom
    let mut a_runs: Vec<(u32, usize, usize)> = Vec::new();
    let mut seen_a = vec![false; num_chroms];
    let mut i = 0;
    while i < a_recs.len() {
        let c = a_recs[i].chrom;
        if seen_a[c as usize] {
            return Ok(false);
        }
        seen_a[c as usize] = true;
        let start_i = i;
        let mut prev_s = a_recs[i].eff_bounds().0;
        i += 1;
        while i < a_recs.len() && a_recs[i].chrom == c {
            let s = a_recs[i].eff_bounds().0;
            if s < prev_s {
                return Ok(false);
            }
            prev_s = s;
            i += 1;
        }
        a_runs.push((c, start_i, i));
    }

    // Group contiguous chromosome runs in B
    let mut b_range: Vec<(usize, usize)> = vec![(0, 0); num_chroms];
    let mut seen_b = vec![false; num_chroms];
    let mut j = 0;
    while j < b_recs.len() {
        let c = b_recs[j].chrom;
        if seen_b[c as usize] {
            return Ok(false);
        }
        seen_b[c as usize] = true;
        let start_j = j;
        let mut prev_s = b_recs[j].eff_bounds().0;
        j += 1;
        while j < b_recs.len() && b_recs[j].chrom == c {
            let s = b_recs[j].eff_bounds().0;
            if s < prev_s {
                return Ok(false);
            }
            prev_s = s;
            j += 1;
        }
        b_range[c as usize] = (start_j, j);
    }

    let simple = cfg.opts.is_simple();
    let wave_size = rayon::current_num_threads().max(1);

    // Process chromosomes in bounded waves to keep output buffers hot in L3 cache and cap RSS!
    for wave in a_runs.chunks(wave_size) {
        let chunks: Vec<Vec<u8>> = wave
            .par_iter()
            .map(|&(c, a0, a1)| {
            let (b0, b1) = b_range[c as usize];
            let a_slice = &a_recs[a0..a1];
            let b_slice = &b_recs[b0..b1];
            let mut out = Vec::with_capacity((a1 - a0).saturating_mul(24).min(16 * 1024 * 1024));

            if b_slice.is_empty() {
                if cfg.v {
                    for a in a_slice {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\n');
                    }
                } else if cfg.c || cfg.cap_c {
                    for a in a_slice {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.extend_from_slice(b"\t0\n");
                    }
                } else if cfg.loj {
                    for a in a_slice {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\t');
                        out.extend_from_slice(b_null);
                        out.push(b'\n');
                    }
                } else if cfg.wao {
                    for a in a_slice {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\t');
                        out.extend_from_slice(b_null);
                        out.extend_from_slice(b"\t0\n");
                    }
                }
                return out;
            }

            // O(N_c + M_c) active-set sweep-line!
            let mut active: Vec<usize> = Vec::with_capacity(64);
            let mut b_ptr = 0usize;

            for a in a_slice {
                let (as0, ae0) = a.eff_bounds();
                // Prune expired intervals from active (preserving sorted order!)
                let mut write_idx = 0;
                for read_idx in 0..active.len() {
                    let bi = active[read_idx];
                    if b_slice[bi].eff_bounds().1 > as0 {
                        active[write_idx] = bi;
                        write_idx += 1;
                    }
                }
                active.truncate(write_idx);

                // Advance b_ptr while b.eff_start < ae0
                while b_ptr < b_slice.len() {
                    let (bs0, be0) = b_slice[b_ptr].eff_bounds();
                    if bs0 >= ae0 {
                        break;
                    }
                    if be0 > as0 {
                        active.push(b_ptr);
                    }
                    b_ptr += 1;
                }

                if simple {
                    if cfg.u {
                        if active.iter().any(|&bi| b_slice[bi].eff_bounds().0 < ae0) {
                            out.extend_from_slice(a.line_bytes(a_bytes));
                            out.push(b'\n');
                        }
                    } else if cfg.v {
                        if !active.iter().any(|&bi| b_slice[bi].eff_bounds().0 < ae0) {
                            out.extend_from_slice(a.line_bytes(a_bytes));
                            out.push(b'\n');
                        }
                    } else if cfg.c || cfg.cap_c {
                        let cnt = active
                            .iter()
                            .filter(|&&bi| b_slice[bi].eff_bounds().0 < ae0)
                            .count() as u64;
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\t');
                        push_u64(&mut out, cnt);
                        out.push(b'\n');
                    } else {
                        let mut emitted = false;
                        for &bi in &active {
                            let b = &b_slice[bi];
                            if b.eff_bounds().0 >= ae0 {
                                continue;
                            }
                            emitted = true;
                            let ov = if a.is_zero_len() || b.is_zero_len() {
                                0
                            } else {
                                a.end.min(b.end).saturating_sub(a.start.max(b.start))
                            };
                            write_overlap_line(&mut out, a, a_bytes, a_fmt, b, b_bytes, ov, cfg, None);
                        }
                        if !emitted {
                            if cfg.loj {
                                out.extend_from_slice(a.line_bytes(a_bytes));
                                out.push(b'\t');
                                out.extend_from_slice(b_null);
                                out.push(b'\n');
                            } else if cfg.wao {
                                out.extend_from_slice(a.line_bytes(a_bytes));
                                out.push(b'\t');
                                out.extend_from_slice(b_null);
                                out.extend_from_slice(b"\t0\n");
                            }
                        }
                    }
                } else {
                    let mut cnt = 0u64;
                    if cfg.u {
                        for &bi in &active {
                            if b_slice[bi].eff_bounds().0 < ae0
                                && cfg.opts.matches(a, &b_slice[bi]).is_some()
                            {
                                out.extend_from_slice(a.line_bytes(a_bytes));
                                out.push(b'\n');
                                break;
                            }
                        }
                    } else if cfg.v {
                        let any = active.iter().any(|&bi| {
                            b_slice[bi].eff_bounds().0 < ae0
                                && cfg.opts.matches(a, &b_slice[bi]).is_some()
                        });
                        if !any {
                            out.extend_from_slice(a.line_bytes(a_bytes));
                            out.push(b'\n');
                        }
                    } else if cfg.c || cfg.cap_c {
                        for &bi in &active {
                            if b_slice[bi].eff_bounds().0 < ae0
                                && cfg.opts.matches(a, &b_slice[bi]).is_some()
                            {
                                cnt += 1;
                            }
                        }
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\t');
                        push_u64(&mut out, cnt);
                        out.push(b'\n');
                    } else {
                        for &bi in &active {
                            let b = &b_slice[bi];
                            if b.eff_bounds().0 >= ae0 {
                                continue;
                            }
                            if let Some(ov) = cfg.opts.matches(a, b) {
                                cnt += 1;
                                write_overlap_line(&mut out, a, a_bytes, a_fmt, b, b_bytes, ov, cfg, None);
                            }
                        }
                        if cnt == 0 {
                            if cfg.loj {
                                out.extend_from_slice(a.line_bytes(a_bytes));
                                out.push(b'\t');
                                out.extend_from_slice(b_null);
                                out.push(b'\n');
                            } else if cfg.wao {
                                out.extend_from_slice(a.line_bytes(a_bytes));
                                out.push(b'\t');
                                out.extend_from_slice(b_null);
                                out.extend_from_slice(b"\t0\n");
                            }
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
    Ok(true)
}

fn run_single_b(
    file_a: &ParsedFile,
    file_b: &ParsedFile,
    num_chroms: usize,
    cfg: &IntersectArgs,
    writer: &mut FastWriter<impl Write>,
) -> io::Result<()> {
    let a_bytes = file_a.buf.as_bytes();
    let b_bytes = file_b.buf.as_bytes();
    let b_null = format_null_record(file_b.ncols, file_b.format);

    let a_recs: &[Record] = &file_a.records;
    let b_recs: &[Record] = &file_b.records;

    if cfg.sorted
        && try_sorted_sweep(
            a_recs,
            a_bytes,
            file_a.format,
            b_recs,
            b_bytes,
            &b_null,
            num_chroms,
            cfg,
            writer,
        )?
    {
        return Ok(());
    }

    let indices = ChromIndex::build(b_recs, num_chroms);
    let simple = cfg.opts.is_simple() && !cfg.split;
    let chunk_size = 8192usize;
    let wave_recs = chunk_size * rayon::current_num_threads().max(1);

    for wave_slice in a_recs.chunks(wave_recs) {
        let chunks: Vec<Vec<u8>> = wave_slice
            .par_chunks(chunk_size)
            .map(|chunk| {
            let mut out = Vec::with_capacity(chunk.len() * 24);
            let mut hits: Vec<((u32, u32), u32, u64)> = Vec::with_capacity(32);
            let mut a_blocks: Vec<(u64, u64)> = Vec::new();
            let mut b_blocks: Vec<(u64, u64)> = Vec::new();

            for a in chunk {
                let idx = &indices[a.chrom as usize];
                let (qs, qe) = window_query_bounds(a, cfg);

                if idx.is_empty() {
                    if cfg.v {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\n');
                    } else if cfg.c || cfg.cap_c {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.extend_from_slice(b"\t0\n");
                    } else if cfg.loj {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\t');
                        out.extend_from_slice(&b_null);
                        out.push(b'\n');
                    } else if cfg.wao {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\t');
                        out.extend_from_slice(&b_null);
                        out.extend_from_slice(b"\t0\n");
                    }
                    continue;
                }

                // Ultra-fast SIMD / O(log M) paths for simple -u / -v / -c
                if simple {
                    if cfg.u {
                        if idx.has_any_overlap_simple(qs, qe) {
                            out.extend_from_slice(a.line_bytes(a_bytes));
                            out.push(b'\n');
                        }
                        continue;
                    }
                    if cfg.v {
                        if !idx.has_any_overlap_simple(qs, qe) {
                            out.extend_from_slice(a.line_bytes(a_bytes));
                            out.push(b'\n');
                        }
                        continue;
                    }
                    if cfg.c || cfg.cap_c {
                        let cnt = idx.count_overlaps_simple(qs, qe);
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\t');
                        push_u64(&mut out, cnt);
                        out.push(b'\n');
                        continue;
                    }
                }

                let (lo, hi) = idx.candidate_range(qs, qe);
                if cfg.u {
                    let mut found = false;
                    for k in lo..hi {
                        if idx.ends[k] > qs {
                            let b = &b_recs[idx.rec_idx[k] as usize];
                            let ok = if cfg.is_window {
                                cfg.opts.strand_ok(a.strand(), b.strand())
                            } else {
                                cfg.opts.matches(a, b).is_some()
                            };
                            if ok {
                                found = true;
                                break;
                            }
                        }
                    }
                    if found {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\n');
                    }
                    continue;
                }
                if cfg.v {
                    let mut found = false;
                    for k in lo..hi {
                        if idx.ends[k] > qs {
                            let b = &b_recs[idx.rec_idx[k] as usize];
                            let ok = if cfg.is_window {
                                cfg.opts.strand_ok(a.strand(), b.strand())
                            } else {
                                cfg.opts.matches(a, b).is_some()
                            };
                            if ok {
                                found = true;
                                break;
                            }
                        }
                    }
                    if !found {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\n');
                    }
                    continue;
                }
                if cfg.c || cfg.cap_c {
                    let mut cnt = 0u64;
                    for k in lo..hi {
                        if idx.ends[k] > qs {
                            let b = &b_recs[idx.rec_idx[k] as usize];
                            let ok = if cfg.is_window {
                                cfg.opts.strand_ok(a.strand(), b.strand())
                            } else {
                                cfg.opts.matches(a, b).is_some()
                            };
                            if ok {
                                cnt += 1;
                            }
                        }
                    }
                    out.extend_from_slice(a.line_bytes(a_bytes));
                    out.push(b'\t');
                    push_u64(&mut out, cnt);
                    out.push(b'\n');
                    continue;
                }

                hits.clear();
                if cfg.split {
                    extract_bed12_blocks(a, a_bytes, &mut a_blocks);
                    let a_block_len: u64 = a_blocks.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
                    for k in lo..hi {
                        if idx.ends[k] > qs {
                            let bi = idx.rec_idx[k];
                            let b = &b_recs[bi as usize];
                            if !cfg.opts.strand_ok(a.strand(), b.strand()) {
                                continue;
                            }
                            extract_bed12_blocks(b, b_bytes, &mut b_blocks);
                            let mut total_ov = 0u64;
                            let mut any_ov = false;
                            for &(as_b, ae_b) in &a_blocks {
                                for &(bs_b, be_b) in &b_blocks {
                                    let os = as_b.max(bs_b);
                                    let oe = ae_b.min(be_b);
                                    if oe > os {
                                        total_ov += oe - os;
                                        any_ov = true;
                                    }
                                }
                            }
                            if !any_ov {
                                continue;
                            }
                            if cfg.opts.has_f || cfg.opts.has_cap_f {
                                let b_block_len: u64 =
                                    b_blocks.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
                                let req_a = if cfg.opts.has_f { cfg.opts.min_f } else { 1e-9 };
                                let req_b = if cfg.opts.reciprocal {
                                    req_a
                                } else if cfg.opts.has_cap_f {
                                    cfg.opts.min_cap_f
                                } else {
                                    1e-9
                                };
                                let ok_a = a_block_len > 0
                                    && (total_ov as f64 / a_block_len as f64) >= req_a;
                                let ok_b = b_block_len > 0
                                    && (total_ov as f64 / b_block_len as f64) >= req_b;
                                let pass = if cfg.opts.either {
                                    ok_a || ok_b
                                } else {
                                    ok_a && ok_b
                                };
                                if !pass {
                                    continue;
                                }
                            }
                            let bin = if cfg.sorted { (0, 0) } else { ucsc_bin_order(idx.starts[k], idx.ends[k]) };
                            hits.push((bin, bi, total_ov));
                        }
                    }
                } else {
                    for k in lo..hi {
                        if idx.ends[k] > qs {
                            let bi = idx.rec_idx[k];
                            let b = &b_recs[bi as usize];
                            if cfg.is_window {
                                if cfg.opts.strand_ok(a.strand(), b.strand()) {
                                    let bin = ucsc_bin_order(idx.starts[k], idx.ends[k]);
                                    hits.push((bin, bi, 0));
                                }
                            } else if simple {
                                let ov = if a.is_zero_len() || b.is_zero_len() {
                                    0
                                } else {
                                    a.end.min(b.end).saturating_sub(a.start.max(b.start))
                                };
                                let bin = if cfg.sorted { (0, 0) } else { ucsc_bin_order(idx.starts[k], idx.ends[k]) };
                                hits.push((bin, bi, ov));
                            } else if let Some(ov) = cfg.opts.matches(a, b) {
                                let bin = if cfg.sorted { (0, 0) } else { ucsc_bin_order(idx.starts[k], idx.ends[k]) };
                                hits.push((bin, bi, ov));
                            }
                        }
                    }
                }

                if hits.is_empty() {
                    if cfg.loj {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\t');
                        out.extend_from_slice(&b_null);
                        out.push(b'\n');
                    } else if cfg.wao {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\t');
                        out.extend_from_slice(&b_null);
                        out.extend_from_slice(b"\t0\n");
                    }
                } else {
                    if hits.len() > 1 {
                        hits.sort_unstable_by_key(|&(bin, bi, _)| (bin, bi));
                    }
                    for &(_, bi, ov) in &hits {
                        let b = &b_recs[bi as usize];
                        write_overlap_line(
                            &mut out,
                            a,
                            a_bytes,
                            file_a.format,
                            b,
                            b_bytes,
                            ov,
                            cfg,
                            None,
                        );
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
    Ok(())
}

fn run_multi_b(
    file_a: &ParsedFile,
    files_b: &[ParsedFile],
    num_chroms: usize,
    cfg: &IntersectArgs,
    writer: &mut FastWriter<impl Write>,
) -> io::Result<()> {
    let a_bytes = file_a.buf.as_bytes();
    let all_indices: Vec<Vec<ChromIndex>> = files_b
        .iter()
        .map(|fb| ChromIndex::build(&fb.records, num_chroms))
        .collect();
    let null_b = format_null_record(files_b[0].ncols, files_b[0].format);
    let simple = cfg.opts.is_simple();

    let chunk_size = 4096usize;
    let wave_recs = chunk_size * rayon::current_num_threads().max(1);
    for wave_slice in file_a.records.chunks(wave_recs) {
        let chunks: Vec<Vec<u8>> = wave_slice
            .par_chunks(chunk_size)
            .map(|chunk| {
            let mut out = Vec::with_capacity(chunk.len() * 32);
            let mut hits: Vec<((u32, u32), u32, u64)> = Vec::new();
            for a in chunk {
                let (qs, qe) = window_query_bounds(a, cfg);
                if cfg.u {
                    let any = all_indices.iter().enumerate().any(|(fi, idxs)| {
                        let idx = &idxs[a.chrom as usize];
                        if simple {
                            idx.has_any_overlap_simple(qs, qe)
                        } else {
                            let (lo, hi) = idx.candidate_range(qs, qe);
                            (lo..hi).any(|k| {
                                idx.ends[k] > qs
                                    && cfg.opts.matches(a, &files_b[fi].records[idx.rec_idx[k] as usize]).is_some()
                            })
                        }
                    });
                    if any {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\n');
                    }
                    continue;
                }
                if cfg.v {
                    let any = all_indices.iter().enumerate().any(|(fi, idxs)| {
                        let idx = &idxs[a.chrom as usize];
                        if simple {
                            idx.has_any_overlap_simple(qs, qe)
                        } else {
                            let (lo, hi) = idx.candidate_range(qs, qe);
                            (lo..hi).any(|k| {
                                idx.ends[k] > qs
                                    && cfg.opts.matches(a, &files_b[fi].records[idx.rec_idx[k] as usize]).is_some()
                            })
                        }
                    });
                    if !any {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\n');
                    }
                    continue;
                }
                if cfg.c {
                    let mut total = 0u64;
                    for (fi, idxs) in all_indices.iter().enumerate() {
                        let idx = &idxs[a.chrom as usize];
                        if simple {
                            total += idx.count_overlaps_simple(qs, qe);
                        } else {
                            let (lo, hi) = idx.candidate_range(qs, qe);
                            for k in lo..hi {
                                if idx.ends[k] > qs
                                    && cfg.opts.matches(a, &files_b[fi].records[idx.rec_idx[k] as usize]).is_some()
                                {
                                    total += 1;
                                }
                            }
                        }
                    }
                    out.extend_from_slice(a.line_bytes(a_bytes));
                    out.push(b'\t');
                    push_u64(&mut out, total);
                    out.push(b'\n');
                    continue;
                }
                if cfg.cap_c {
                    for (fi, idxs) in all_indices.iter().enumerate() {
                        let idx = &idxs[a.chrom as usize];
                        let cnt = if simple {
                            idx.count_overlaps_simple(qs, qe)
                        } else {
                            let (lo, hi) = idx.candidate_range(qs, qe);
                            let mut c = 0u64;
                            for k in lo..hi {
                                if idx.ends[k] > qs
                                    && cfg.opts.matches(a, &files_b[fi].records[idx.rec_idx[k] as usize]).is_some()
                                {
                                    c += 1;
                                }
                            }
                            c
                        };
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.push(b'\t');
                        push_u64(&mut out, (fi + 1) as u64);
                        out.push(b'\t');
                        push_u64(&mut out, cnt);
                        out.push(b'\n');
                    }
                    continue;
                }

                let mut total_hits = 0usize;
                for (fi, idxs) in all_indices.iter().enumerate() {
                    let idx = &idxs[a.chrom as usize];
                    let fb = &files_b[fi];
                    let b_bytes = fb.buf.as_bytes();
                    let (lo, hi) = idx.candidate_range(qs, qe);
                    hits.clear();
                    for k in lo..hi {
                        if idx.ends[k] > qs {
                            let bi = idx.rec_idx[k];
                            let b = &fb.records[bi as usize];
                            if let Some(ov) = cfg.opts.matches(a, b) {
                                let bin = ucsc_bin_order(idx.starts[k], idx.ends[k]);
                                hits.push((bin, bi, ov));
                            }
                        }
                    }
                    if hits.len() > 1 {
                        hits.sort_unstable_by_key(|&(bin, bi, _)| (bin, bi));
                    }
                    for &(_, bi, ov) in &hits {
                        total_hits += 1;
                        let b = &fb.records[bi as usize];
                        write_overlap_line(
                            &mut out,
                            a,
                            a_bytes,
                            file_a.format,
                            b,
                            b_bytes,
                            ov,
                            cfg,
                            Some(fi),
                        );
                    }
                }
                if total_hits == 0 {
                    if cfg.loj {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.extend_from_slice(b"\t.\t");
                        out.extend_from_slice(&null_b);
                        out.push(b'\n');
                    } else if cfg.wao {
                        out.extend_from_slice(a.line_bytes(a_bytes));
                        out.extend_from_slice(b"\t.\t");
                        out.extend_from_slice(&null_b);
                        out.extend_from_slice(b"\t0\n");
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
    Ok(())
}
