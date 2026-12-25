use crate::bed::{
    format_null_record, get_col, ChromTable, ParsedFile, Record, STRAND_MINUS, STRAND_PLUS,
};
use crate::index::ChromIndex;
use crate::io::{push_i64, push_u64, FastWriter};
use rayon::prelude::*;
use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistOrient {
    None,
    Unsigned,
    Ref,
    A,
    B,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieMode {
    All,
    First,
    Last,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MdbMode {
    Each,
    All,
}

pub struct ClosestArgs {
    pub file_a: String,
    pub files_b: Vec<String>,
    pub dist_orient: DistOrient,
    pub ignore_overlaps: bool,
    pub ignore_upstream: bool,
    pub ignore_downstream: bool,
    pub force_upstream: bool,
    pub force_downstream: bool,
    pub same_strand: bool,
    pub diff_strand: bool,
    pub diff_names: bool,
    pub tie_mode: TieMode,
    pub mdb_mode: MdbMode,
    pub k: usize,
    pub header: bool,
}

pub fn parse_closest_args(args: &[String]) -> io::Result<ClosestArgs> {
    let mut cfg = ClosestArgs {
        file_a: String::new(),
        files_b: Vec::new(),
        dist_orient: DistOrient::None,
        ignore_overlaps: false,
        ignore_upstream: false,
        ignore_downstream: false,
        force_upstream: false,
        force_downstream: false,
        same_strand: false,
        diff_strand: false,
        diff_names: false,
        tie_mode: TieMode::All,
        mdb_mode: MdbMode::Each,
        k: 1,
        header: false,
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
                if i >= args.len() {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "Missing -b"));
                }
                while i < args.len() && (!args[i].starts_with('-') || args[i] == "-") {
                    cfg.files_b.push(args[i].clone());
                    i += 1;
                }
                continue;
            }
            "-d" => cfg.dist_orient = DistOrient::Unsigned,
            "-D" => {
                i += 1;
                cfg.dist_orient = match args.get(i).map(|s| s.as_str()) {
                    Some("ref") => DistOrient::Ref,
                    Some("a") => DistOrient::A,
                    Some("b") => DistOrient::B,
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Invalid -D (expected ref, a, or b)",
                        ))
                    }
                };
            }
            "-io" => cfg.ignore_overlaps = true,
            "-iu" => cfg.ignore_upstream = true,
            "-id" => cfg.ignore_downstream = true,
            "-fu" => cfg.force_upstream = true,
            "-fd" => cfg.force_downstream = true,
            "-s" => cfg.same_strand = true,
            "-S" => cfg.diff_strand = true,
            "-N" => cfg.diff_names = true,
            "-t" => {
                i += 1;
                cfg.tie_mode = match args.get(i).map(|s| s.as_str()) {
                    Some("all") => TieMode::All,
                    Some("first") => TieMode::First,
                    Some("last") => TieMode::Last,
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Invalid -t (expected all, first, or last)",
                        ))
                    }
                };
            }
            "-mdb" => {
                i += 1;
                cfg.mdb_mode = match args.get(i).map(|s| s.as_str()) {
                    Some("each") => MdbMode::Each,
                    Some("all") => MdbMode::All,
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Invalid -mdb (expected each or all)",
                        ))
                    }
                };
            }
            "-k" => {
                i += 1;
                cfg.k = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -k"))?;
            }
            "-header" => cfg.header = true,
            "-g" | "-iobuf" => {
                i += 1;
            }
            "-nonamecheck" | "-bed" | "-nobuf" | "-sorted" => {}
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown closest option: {}", other),
                ));
            }
        }
        i += 1;
    }

    if cfg.file_a.is_empty() || cfg.files_b.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "closest requires -a <file> and -b <file>",
        ));
    }
    Ok(cfg)
}

#[inline]
fn strand_match(cfg: &ClosestArgs, sa: u8, sb: u8) -> bool {
    if cfg.same_strand {
        sa == sb && (sa == STRAND_PLUS || sa == STRAND_MINUS)
    } else if cfg.diff_strand {
        (sa == STRAND_PLUS && sb == STRAND_MINUS) || (sa == STRAND_MINUS && sb == STRAND_PLUS)
    } else {
        true
    }
}

#[inline]
fn calc_distance(a: &Record, b: &Record, orient: DistOrient) -> (u64, i64) {
    let (as0, ae0) = a.eff_bounds();
    let (bs0, be0) = b.eff_bounds();
    if as0 < be0 && bs0 < ae0 {
        return (0, 0);
    }
    let (abs_d, ref_sign): (u64, i64) = if be0 <= as0 {
        (as0 - be0 + 1, -1)
    } else {
        (bs0 - ae0 + 1, 1)
    };
    let signed = match orient {
        DistOrient::None | DistOrient::Unsigned => abs_d as i64,
        DistOrient::Ref => ref_sign * (abs_d as i64),
        DistOrient::A => {
            if a.strand() == STRAND_MINUS {
                -ref_sign * (abs_d as i64)
            } else {
                ref_sign * (abs_d as i64)
            }
        }
        DistOrient::B => {
            if b.strand() == STRAND_MINUS {
                ref_sign * (abs_d as i64)
            } else {
                -ref_sign * (abs_d as i64)
            }
        }
    };
    (abs_d, signed)
}

#[inline]
fn candidate_ok(
    cfg: &ClosestArgs,
    a: &Record,
    a_bytes: &[u8],
    b: &Record,
    b_bytes: &[u8],
) -> Option<(u64, i64)> {
    if !strand_match(cfg, a.strand(), b.strand()) {
        return None;
    }
    if cfg.diff_names {
        let na = get_col(a.line_bytes(a_bytes), 4);
        let nb = get_col(b.line_bytes(b_bytes), 4);
        if na.is_some() && na == nb {
            return None;
        }
    }
    let (abs_d, signed_d) = calc_distance(a, b, cfg.dist_orient);
    if cfg.ignore_overlaps && abs_d == 0 {
        return None;
    }
    if cfg.ignore_upstream && signed_d < 0 {
        return None;
    }
    if cfg.ignore_downstream && signed_d > 0 {
        return None;
    }
    Some((abs_d, signed_d))
}

struct ClosestChromIdx {
    idx: ChromIndex,
    /// Sorted by `(eff_end, orig_idx)` for O(log M) upstream search!
    by_end: Vec<(u64, u32)>,
}

impl ClosestChromIdx {
    fn build(records: &[Record], num_chroms: usize) -> Vec<Self> {
        let base = ChromIndex::build(records, num_chroms);
        base.into_par_iter()
            .map(|idx| {
                let mut by_end: Vec<(u64, u32)> = idx
                    .ends
                    .iter()
                    .zip(idx.rec_idx.iter())
                    .map(|(&e, &ri)| (e, ri))
                    .collect();
                by_end.sort_unstable();
                ClosestChromIdx { idx, by_end }
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct Hit {
    abs_d: u64,
    signed_d: i64,
    file_idx: usize,
    rec_idx: u32,
}

fn find_closest_in_b(
    cfg: &ClosestArgs,
    a: &Record,
    a_bytes: &[u8],
    b_file: &ParsedFile,
    b_idx: &ClosestChromIdx,
    file_idx: usize,
    out_hits: &mut Vec<Hit>,
) {
    if b_idx.idx.is_empty() {
        return;
    }
    let b_bytes = b_file.buf.as_bytes();
    let (as0, ae0) = a.eff_bounds();
    let k = cfg.k.max(1);
    let start_len = out_hits.len();

    if !cfg.ignore_overlaps {
        let (lo, hi) = b_idx.idx.candidate_range(as0, ae0);
        for pos in lo..hi {
            if b_idx.idx.ends[pos] > as0 {
                let ri = b_idx.idx.rec_idx[pos];
                let b = &b_file.records[ri as usize];
                if let Some((abs_d, signed_d)) = candidate_ok(cfg, a, a_bytes, b, b_bytes) {
                    out_hits.push(Hit {
                        abs_d,
                        signed_d,
                        file_idx,
                        rec_idx: ri,
                    });
                }
            }
        }
    }

    let ov_count = out_hits.len() - start_len;
    let have_tiers = if ov_count == 0 {
        0
    } else if cfg.tie_mode == TieMode::All {
        ov_count
    } else {
        1
    };

    if have_tiers < k {
        let right_start = b_idx.idx.starts.partition_point(|&s| s < ae0);
        let mut right_tiers = 0usize;
        let mut last_right_d = u64::MAX;
        let mut right_kth_dist = u64::MAX;
        for pos in right_start..b_idx.idx.starts.len() {
            let min_possible_d = b_idx.idx.starts[pos] - ae0 + 1;
            if right_tiers >= k && min_possible_d > right_kth_dist {
                break;
            }
            let ri = b_idx.idx.rec_idx[pos];
            let b = &b_file.records[ri as usize];
            if let Some((abs_d, signed_d)) = candidate_ok(cfg, a, a_bytes, b, b_bytes) {
                out_hits.push(Hit {
                    abs_d,
                    signed_d,
                    file_idx,
                    rec_idx: ri,
                });
                if cfg.tie_mode == TieMode::All || abs_d != last_right_d {
                    right_tiers += 1;
                    last_right_d = abs_d;
                    if right_tiers == k {
                        right_kth_dist = abs_d;
                    }
                }
            }
        }

        let left_end = b_idx.by_end.partition_point(|&(e, _)| e <= as0);
        let mut left_tiers = 0usize;
        let mut last_left_d = u64::MAX;
        let mut left_kth_dist = u64::MAX;
        let mut pos = left_end;
        while pos > 0 {
            pos -= 1;
            let (be, ri) = b_idx.by_end[pos];
            let min_possible_d = as0 - be + 1;
            if left_tiers >= k && min_possible_d > left_kth_dist {
                break;
            }
            if right_tiers >= k && min_possible_d > right_kth_dist && !cfg.force_upstream && !cfg.force_downstream {
                break;
            }
            let b = &b_file.records[ri as usize];
            if let Some((abs_d, signed_d)) = candidate_ok(cfg, a, a_bytes, b, b_bytes) {
                out_hits.push(Hit {
                    abs_d,
                    signed_d,
                    file_idx,
                    rec_idx: ri,
                });
                if cfg.tie_mode == TieMode::All || abs_d != last_left_d {
                    left_tiers += 1;
                    last_left_d = abs_d;
                    if left_tiers == k {
                        left_kth_dist = abs_d;
                    }
                }
            }
        }
    }
}

fn select_hits(cfg: &ClosestArgs, hits: &mut Vec<Hit>) {
    if hits.is_empty() {
        return;
    }
    if cfg.force_upstream {
        if hits.iter().any(|h| h.signed_d < 0) {
            hits.retain(|h| h.signed_d <= 0);
        }
    } else if cfg.force_downstream && hits.iter().any(|h| h.signed_d > 0) {
        hits.retain(|h| h.signed_d >= 0);
    }

    hits.sort_unstable_by_key(|h| (h.abs_d, h.file_idx, h.rec_idx));
    let k = cfg.k.max(1);

    match cfg.tie_mode {
        TieMode::All => {
            if hits.len() > k {
                let kth_d = hits[k - 1].abs_d;
                let keep = hits.iter().take_while(|h| h.abs_d <= kth_d).count();
                hits.truncate(keep);
            }
        }
        TieMode::First => {
            let mut res = Vec::with_capacity(k);
            let mut idx = 0;
            while idx < hits.len() && res.len() < k {
                let d = hits[idx].abs_d;
                res.push(hits[idx]);
                while idx < hits.len() && hits[idx].abs_d == d {
                    idx += 1;
                }
            }
            *hits = res;
        }
        TieMode::Last => {
            let mut res = Vec::with_capacity(k);
            let mut idx = 0;
            while idx < hits.len() && res.len() < k {
                let d = hits[idx].abs_d;
                let mut end = idx;
                while end < hits.len() && hits[end].abs_d == d {
                    end += 1;
                }
                res.push(hits[end - 1]);
                idx = end;
            }
            *hits = res;
        }
    }
}

pub fn run(cfg: &ClosestArgs) -> io::Result<()> {
    let mut chroms = ChromTable::new();
    let (file_a, files_b) = if cfg.files_b.len() == 1 {
        let (a, b) = ParsedFile::load_pair(&cfg.file_a, &cfg.files_b[0], &mut chroms)?;
        (a, vec![b])
    } else {
        let a = ParsedFile::load(&cfg.file_a, &mut chroms)?;
        let mut bs = Vec::with_capacity(cfg.files_b.len());
        for bp in &cfg.files_b {
            bs.push(ParsedFile::load(bp, &mut chroms)?);
        }
        (a, bs)
    };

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

    // Fast O(N + M) sorted sweep-line path for single-B closest with k == 1 and no strand/name/dir filters!
    if files_b.len() == 1
        && cfg.k == 1
        && !cfg.same_strand
        && !cfg.diff_strand
        && !cfg.diff_names
        && !cfg.ignore_overlaps
        && !cfg.ignore_upstream
        && !cfg.ignore_downstream
        && !cfg.force_upstream
        && !cfg.force_downstream
        && try_sorted_closest_sweep(&file_a, &files_b[0], chroms.len(), cfg, &mut writer)?
    {
        return writer.flush();
    }

    let all_idx: Vec<Vec<ClosestChromIdx>> = files_b
        .iter()
        .map(|fb| ClosestChromIdx::build(&fb.records, chroms.len()))
        .collect();
    let null_bs: Vec<Vec<u8>> = files_b
        .iter()
        .map(|fb| format_null_record(fb.ncols, fb.format))
        .collect();
    let a_bytes = file_a.buf.as_bytes();
    let multi_b = files_b.len() > 1;
    let print_dist = cfg.dist_orient != DistOrient::None;

    let chunk_size = 4096usize;
    let wave_recs = chunk_size * rayon::current_num_threads().max(1);
    for wave_slice in file_a.records.chunks(wave_recs) {
        let chunks: Vec<Vec<u8>> = wave_slice
            .par_chunks(chunk_size)
            .map(|chunk| {
            let mut out = Vec::with_capacity(chunk.len() * 64);
            let mut hits: Vec<Hit> = Vec::with_capacity(16);

            for a in chunk {
                let a_line = a.line_bytes(a_bytes);
                if multi_b && cfg.mdb_mode == MdbMode::Each {
                    for fi in 0..files_b.len() {
                        hits.clear();
                        find_closest_in_b(
                            cfg,
                            a,
                            a_bytes,
                            &files_b[fi],
                            &all_idx[fi][a.chrom as usize],
                            fi,
                            &mut hits,
                        );
                        select_hits(cfg, &mut hits);
                        if hits.is_empty() {
                            out.extend_from_slice(a_line);
                            out.push(b'\t');
                            push_u64(&mut out, (fi + 1) as u64);
                            out.push(b'\t');
                            out.extend_from_slice(&null_bs[fi]);
                            if print_dist {
                                out.extend_from_slice(b"\t-1");
                            }
                            out.push(b'\n');
                        } else {
                            let b_bytes = files_b[fi].buf.as_bytes();
                            for h in &hits {
                                out.extend_from_slice(a_line);
                                out.push(b'\t');
                                push_u64(&mut out, (fi + 1) as u64);
                                out.push(b'\t');
                                out.extend_from_slice(files_b[fi].records[h.rec_idx as usize].line_bytes(b_bytes));
                                if print_dist {
                                    out.push(b'\t');
                                    push_i64(&mut out, h.signed_d);
                                }
                                out.push(b'\n');
                            }
                        }
                    }
                } else {
                    hits.clear();
                    for fi in 0..files_b.len() {
                        find_closest_in_b(
                            cfg,
                            a,
                            a_bytes,
                            &files_b[fi],
                            &all_idx[fi][a.chrom as usize],
                            fi,
                            &mut hits,
                        );
                    }
                    select_hits(cfg, &mut hits);
                    if hits.is_empty() {
                        out.extend_from_slice(a_line);
                        if multi_b {
                            out.extend_from_slice(b"\t.");
                        }
                        out.push(b'\t');
                        out.extend_from_slice(&null_bs[0]);
                        if print_dist {
                            out.extend_from_slice(b"\t-1");
                        }
                        out.push(b'\n');
                    } else {
                        for h in &hits {
                            let fb = &files_b[h.file_idx];
                            let b_bytes = fb.buf.as_bytes();
                            out.extend_from_slice(a_line);
                            if multi_b {
                                out.push(b'\t');
                                push_u64(&mut out, (h.file_idx + 1) as u64);
                            }
                            out.push(b'\t');
                            out.extend_from_slice(fb.records[h.rec_idx as usize].line_bytes(b_bytes));
                            if print_dist {
                                out.push(b'\t');
                                push_i64(&mut out, h.signed_d);
                            }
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

/// Ultra-fast O(N + M) per-chrom sweep-line for single-B `closest` when inputs are sorted.
fn try_sorted_closest_sweep(
    file_a: &ParsedFile,
    file_b: &ParsedFile,
    num_chroms: usize,
    cfg: &ClosestArgs,
    writer: &mut FastWriter<impl std::io::Write>,
) -> io::Result<bool> {
    let a_recs = &file_a.records;
    let b_recs = &file_b.records;

    // Verify contiguous sorted runs per chrom in A and B
    let mut a_runs: Vec<(u32, usize, usize)> = Vec::new();
    let mut seen_a = vec![false; num_chroms];
    let mut i = 0;
    while i < a_recs.len() {
        let c = a_recs[i].chrom;
        if seen_a[c as usize] {
            return Ok(false);
        }
        seen_a[c as usize] = true;
        let s0 = i;
        let mut prev = a_recs[i].eff_bounds().0;
        i += 1;
        while i < a_recs.len() && a_recs[i].chrom == c {
            let s = a_recs[i].eff_bounds().0;
            if s < prev {
                return Ok(false);
            }
            prev = s;
            i += 1;
        }
        a_runs.push((c, s0, i));
    }

    let mut b_range: Vec<(usize, usize)> = vec![(0, 0); num_chroms];
    let mut seen_b = vec![false; num_chroms];
    let mut j = 0;
    while j < b_recs.len() {
        let c = b_recs[j].chrom;
        if seen_b[c as usize] {
            return Ok(false);
        }
        seen_b[c as usize] = true;
        let s0 = j;
        let mut prev = b_recs[j].eff_bounds().0;
        j += 1;
        while j < b_recs.len() && b_recs[j].chrom == c {
            let s = b_recs[j].eff_bounds().0;
            if s < prev {
                return Ok(false);
            }
            prev = s;
            j += 1;
        }
        b_range[c as usize] = (s0, j);
    }

    let a_bytes = file_a.buf.as_bytes();
    let b_bytes = file_b.buf.as_bytes();
    let null_b = format_null_record(file_b.ncols, file_b.format);
    let print_dist = cfg.dist_orient != DistOrient::None;

    let wave_size = rayon::current_num_threads().max(1);
    for wave in a_runs.chunks(wave_size) {
        let chunks: Vec<Vec<u8>> = wave
            .par_iter()
            .map(|&(c, a0, a1)| {
            let (b0, b1) = b_range[c as usize];
            let a_slice = &a_recs[a0..a1];
            let b_slice = &b_recs[b0..b1];
            let mut out = Vec::with_capacity((a1 - a0).saturating_mul(72).min(16 * 1024 * 1024));

            if b_slice.is_empty() {
                for a in a_slice {
                    out.extend_from_slice(a.line_bytes(a_bytes));
                    out.push(b'\t');
                    out.extend_from_slice(&null_b);
                    if print_dist {
                        out.extend_from_slice(b"\t-1");
                    }
                    out.push(b'\n');
                }
                return out;
            }

            let mut active: Vec<usize> = Vec::with_capacity(64);
            let mut best_left_end: u64 = 0;
            let mut best_left: Vec<usize> = Vec::with_capacity(8);
            let mut b_ptr = 0usize;
            let mut ov_hits: Vec<usize> = Vec::with_capacity(16);
            let mut right_hits: Vec<usize> = Vec::with_capacity(8);

            for a in a_slice {
                let (as0, ae0) = a.eff_bounds();
                let a_line = a.line_bytes(a_bytes);

                // Prune expired intervals from active, updating best_left (max eff_end <= as0)
                let mut w = 0usize;
                for r in 0..active.len() {
                    let bi = active[r];
                    let be0 = b_slice[bi].eff_bounds().1;
                    if be0 <= as0 {
                        if best_left.is_empty() || be0 > best_left_end {
                            best_left_end = be0;
                            best_left.clear();
                            best_left.push(bi);
                        } else if be0 == best_left_end {
                            best_left.push(bi);
                        }
                    } else {
                        active[w] = bi;
                        w += 1;
                    }
                }
                active.truncate(w);

                // Advance b_ptr while b.eff_start < ae0
                while b_ptr < b_slice.len() {
                    let (bs0, be0) = b_slice[b_ptr].eff_bounds();
                    if bs0 >= ae0 {
                        break;
                    }
                    if be0 <= as0 {
                        if best_left.is_empty() || be0 > best_left_end {
                            best_left_end = be0;
                            best_left.clear();
                            best_left.push(b_ptr);
                        } else if be0 == best_left_end {
                            best_left.push(b_ptr);
                        }
                    } else {
                        active.push(b_ptr);
                    }
                    b_ptr += 1;
                }

                // Check overlapping hits in active (b.eff_start < ae0)
                ov_hits.clear();
                for &bi in &active {
                    if b_slice[bi].eff_bounds().0 < ae0 {
                        ov_hits.push(bi);
                    }
                }

                if !ov_hits.is_empty() {
                    match cfg.tie_mode {
                        TieMode::All => {
                            for &bi in &ov_hits {
                                out.extend_from_slice(a_line);
                                out.push(b'\t');
                                out.extend_from_slice(b_slice[bi].line_bytes(b_bytes));
                                if print_dist {
                                    out.extend_from_slice(b"\t0");
                                }
                                out.push(b'\n');
                            }
                        }
                        TieMode::First => {
                            let bi = ov_hits[0];
                            out.extend_from_slice(a_line);
                            out.push(b'\t');
                            out.extend_from_slice(b_slice[bi].line_bytes(b_bytes));
                            if print_dist {
                                out.extend_from_slice(b"\t0");
                            }
                            out.push(b'\n');
                        }
                        TieMode::Last => {
                            let bi = *ov_hits.last().unwrap();
                            out.extend_from_slice(a_line);
                            out.push(b'\t');
                            out.extend_from_slice(b_slice[bi].line_bytes(b_bytes));
                            if print_dist {
                                out.extend_from_slice(b"\t0");
                            }
                            out.push(b'\n');
                        }
                    }
                    continue;
                }

                // No overlaps: compare best_left (upstream) vs nearest right (active with bs0 >= ae0 OR b_slice[b_ptr..])
                let left_d = if best_left.is_empty() {
                    u64::MAX
                } else {
                    as0 - best_left_end + 1
                };

                // Find minimum right start among active (elements with bs0 >= ae0) and b_slice[b_ptr]
                let mut right_min_s = u64::MAX;
                for &bi in &active {
                    let bs0 = b_slice[bi].eff_bounds().0;
                    if bs0 >= ae0 && bs0 < right_min_s {
                        right_min_s = bs0;
                    }
                }
                if b_ptr < b_slice.len() {
                    let bs0 = b_slice[b_ptr].eff_bounds().0;
                    if bs0 < right_min_s {
                        right_min_s = bs0;
                    }
                }
                let right_d = if right_min_s == u64::MAX {
                    u64::MAX
                } else {
                    right_min_s - ae0 + 1
                };

                let min_d = left_d.min(right_d);
                right_hits.clear();
                if left_d == min_d {
                    right_hits.extend_from_slice(&best_left);
                }
                if right_d == min_d {
                    for &bi in &active {
                        if b_slice[bi].eff_bounds().0 == right_min_s {
                            right_hits.push(bi);
                        }
                    }
                    let mut p = b_ptr;
                    while p < b_slice.len() && b_slice[p].eff_bounds().0 == right_min_s {
                        right_hits.push(p);
                        p += 1;
                    }
                }
                if right_hits.len() > 1 {
                    right_hits.sort_unstable();
                }

                let emit_one = |out: &mut Vec<u8>, bi: usize| {
                    let b = &b_slice[bi];
                    out.extend_from_slice(a_line);
                    out.push(b'\t');
                    out.extend_from_slice(b.line_bytes(b_bytes));
                    if print_dist {
                        let (_, sd) = calc_distance(a, b, cfg.dist_orient);
                        out.push(b'\t');
                        push_i64(out, sd);
                    }
                    out.push(b'\n');
                };

                match cfg.tie_mode {
                    TieMode::All => {
                        for &bi in &right_hits {
                            emit_one(&mut out, bi);
                        }
                    }
                    TieMode::First => emit_one(&mut out, right_hits[0]),
                    TieMode::Last => emit_one(&mut out, *right_hits.last().unwrap()),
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
