//! Drop-in accelerated `long-orfs` matching Glimmer 3.02.
//! Uses SIMD 6-frame stop scanning, Rayon parallel AA-entropy filtering,
//! and an exact O(M log M) sweep-line optimal minimum-length solver.

use std::fs::File;
use std::io::{self, BufWriter, Write};

use rayon::prelude::*;

use crate::dna::{
    codon_6bit_to_string, codons_to_masks, default_start_codons, intersects_ignore,
    parse_codon_list, read_fasta, read_ignore_regions, stop_codons_for_table, EncodedSeq,
    IgnoreRegion,
};
use crate::entropy::EntropyProfile;
use crate::simd::scan_stops_6frame;

const DEFAULT_MIN_LEN: usize = 90;
const DEFAULT_MAX_OLAP: usize = 30;
const DEFAULT_ENTROPY_CUTOFF: f64 = f64::INFINITY;

fn print_help() {
    eprintln!(
        "USAGE:  long-orfs [options] <sequence-file> <output-file>\n\
         \n\
         Read DNA sequence in <sequence-file> and find and output the\n\
         coordinates of long, non-overlapping orfs in it.\n\
         Output goes to <output-file> or stdout if <output-file> is \"-\".\n\
         \n\
         Options:\n\
          -A, --start_codons <list>     Comma-separated start codons (default atg,gtg,ttg)\n\
          -E, --entropy <file>          Custom 20-AA entropy profile file\n\
          -f, --fixed                   Do NOT optimize minimum gene length\n\
          -g, --min_len <n>             Initial minimum gene length (default 90)\n\
          -h, --help                    Print this message\n\
          -i, --ignore <file>           Excluded regions file\n\
          -l, --linear                  Assume linear rather than circular genome\n\
          -L, --length_opt              Maximize total length instead of gene count\n\
          -n, --no_header               Omit header lines from output\n\
          -o, --max_olap <n>            Maximum allowed overlap bases (default 30)\n\
          -p, --min_olap_percent <x>    Minimum overlap percentage (optional)\n\
          -t, --cutoff <x>              Max entropy distance score (default 1.15)\n\
          -w, --without_stops           Exclude stop codon from output coordinates\n\
          -z, --trans_table <n>         GenBank translation table (default 11)\n\
          -Z, --stop_codons <list>      Comma-separated stop codons\n\
          --threads <n>                 Number of worker threads"
    );
}

#[derive(Clone, Debug)]
struct CandidateOrf {
    /// 1-based inclusive output start coordinate.
    start_1: usize,
    /// 1-based inclusive output stop coordinate (includes stop unless `-w`).
    stop_1: usize,
    /// Reading frame in {+1,+2,+3,-1,-2,-3}.
    frame: i32,
    /// Coding length in bases (excluding stop codon).
    coding_len: usize,
    /// 0-based inclusive start and exclusive end on linearized genome (may exceed seq_len if wraps).
    span_lo: usize,
    span_hi_excl: usize,
    /// Whether this ORF wraps across the origin of a circular genome.
    wraps: bool,
    /// AA entropy distance score.
    entropy_score: f64,
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut start_codons = default_start_codons();
    let mut custom_stops: Option<Vec<u8>> = None;
    let mut trans_table = 11u32;
    let mut entropy_file: Option<String> = None;
    let mut ignore_file: Option<String> = None;
    let mut fixed_min_len = false;
    let mut min_len = DEFAULT_MIN_LEN;
    let mut linear = false;
    let mut length_opt = false;
    let mut no_header = false;
    let mut max_olap = DEFAULT_MAX_OLAP;
    let mut min_olap_pct: Option<f64> = None;
    let mut cutoff = DEFAULT_ENTROPY_CUTOFF;
    let mut without_stops = false;
    let mut pos = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-A" | "--start_codons" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -A/--start_codons")?;
                start_codons = parse_codon_list(v)?;
            }
            "-E" | "--entropy" => {
                i += 1;
                entropy_file = Some(args.get(i).ok_or("Missing argument for -E")?.clone());
            }
            "-f" | "--fixed" => fixed_min_len = true,
            "-g" | "--min_len" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -g/--min_len")?;
                min_len = v
                    .parse::<usize>()
                    .map_err(|_| format!("Bad min_len {:?}", v))?;
            }
            "-i" | "--ignore" => {
                i += 1;
                ignore_file = Some(args.get(i).ok_or("Missing argument for -i")?.clone());
            }
            "-l" | "--linear" => linear = true,
            "-L" | "--length_opt" => length_opt = true,
            "-n" | "--no_header" => no_header = true,
            "-o" | "--max_olap" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -o/--max_olap")?;
                max_olap = v
                    .parse::<usize>()
                    .map_err(|_| format!("Bad max_olap {:?}", v))?;
            }
            "-p" | "--min_olap_percent" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -p")?;
                min_olap_pct = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("Bad min_olap_percent {:?}", v))?,
                );
            }
            "-t" | "--cutoff" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -t/--cutoff")?;
                cutoff = v
                    .parse::<f64>()
                    .map_err(|_| format!("Bad cutoff {:?}", v))?;
            }
            "-w" | "--without_stops" => without_stops = true,
            "-z" | "--trans_table" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -z")?;
                trans_table = v
                    .parse::<u32>()
                    .map_err(|_| format!("Bad trans_table {:?}", v))?;
            }
            "-Z" | "--stop_codons" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -Z")?;
                custom_stops = Some(parse_codon_list(v)?);
            }
            _ if a.starts_with('-') && a != "-" => {
                return Err(format!("Unrecognized option: {}", a));
            }
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }

    if pos.len() != 2 {
        return Err("USAGE: long-orfs [options] <sequence-file> <output-file>".to_string());
    }

    let seq_file = &pos[0];
    let out_file = &pos[1];

    let stop_codons = match custom_stops {
        Some(v) => v,
        None => stop_codons_for_table(trans_table)?,
    };

    let profile = match &entropy_file {
        Some(p) => EntropyProfile::from_file(p)
            .map_err(|e| format!("Cannot read entropy profile {:?}: {}", p, e))?,
        None => EntropyProfile::default(),
    };

    let ignore_regions: Vec<IgnoreRegion> = match &ignore_file {
        Some(p) => read_ignore_regions(p)
            .map_err(|e| format!("Cannot read ignore file {:?}: {}", p, e))?,
        None => Vec::new(),
    };

    let records =
        read_fasta(seq_file).map_err(|e| format!("Cannot read sequence {:?}: {}", seq_file, e))?;
    if records.is_empty() {
        return Err(format!("No sequences in {:?}", seq_file));
    }

    let rec = &records[0];
    let seq_len = rec.seq.len();
    let circular = !linear;
    let wrap_pad = if circular && seq_len > 0 { seq_len } else { 0 };
    let enc = EncodedSeq::from_ascii(&rec.seq, wrap_pad);

    let (fwd_stops, rev_stops) = codons_to_masks(&stop_codons);
    let (fwd_starts, rev_starts) = codons_to_masks(&start_codons);

    let mut candidates = find_candidate_orfs(
        &enc,
        circular,
        min_len,
        without_stops,
        fwd_stops,
        rev_stops,
        fwd_starts,
        rev_starts,
        &ignore_regions,
    );

    // Parallel AA entropy filtering.
    let bases = &enc.bases;
    candidates.par_iter_mut().for_each(|c| {
        let is_fwd = c.frame > 0;
        let coding_lo = if is_fwd {
            c.span_lo
        } else if without_stops {
            c.span_lo
        } else {
            c.span_lo + 3
        };
        c.entropy_score = profile.score_orf(bases, coding_lo, c.coding_len, is_fwd);
    });
    if cutoff.is_finite() {
        candidates.retain(|c| c.entropy_score.is_finite() && c.entropy_score < cutoff);
    }

    // Sort candidates by genomic low coordinate for deterministic sweep-line overlap analysis.
    candidates.sort_unstable_by_key(|c| (c.span_lo % seq_len.max(1), c.span_hi_excl, c.frame));

    let (final_min_len, kept_indices) = select_non_overlapping(
        &candidates,
        seq_len,
        circular,
        min_len,
        max_olap,
        min_olap_pct,
        fixed_min_len,
        length_opt,
    );

    let mut final_orfs: Vec<&CandidateOrf> = kept_indices.iter().map(|&idx| &candidates[idx]).collect();
    final_orfs.sort_unstable_by_key(|c| (c.start_1.min(c.stop_1), c.start_1, c.stop_1));

    let total_bases: usize = final_orfs.iter().map(|c| c.coding_len).sum();
    let start_str = start_codons
        .iter()
        .map(|&c| codon_6bit_to_string(c))
        .collect::<Vec<_>>()
        .join(",");
    let stop_str = stop_codons
        .iter()
        .map(|&c| codon_6bit_to_string(c))
        .collect::<Vec<_>>()
        .join(",");

    let header_block = format!(
        "Sequence file = {}\n\
         Excluded regions file = {}\n\
         Circular genome = {}\n\
         Initial minimum gene length = {} bp\n\
         {}\n\
         Maximum overlap bases = {}\n\
         Start codons = {}\n\
         Stop codons = {}\n\
         Sequence length = {}\n\
         Final minimum gene length = {}\n",
        seq_file,
        ignore_file.as_deref().unwrap_or("none"),
        circular,
        min_len,
        if fixed_min_len {
            "Use fixed minimum gene length"
        } else if length_opt {
            "Determine optimal min gene length to maximize total length of genes"
        } else {
            "Determine optimal min gene length to maximize number of genes"
        },
        max_olap,
        start_str,
        stop_str,
        seq_len,
        final_min_len
    );

    eprint!(
        "{}Number of genes = {}\nTotal bases = {}\n",
        header_block,
        final_orfs.len(),
        total_bases
    );

    let mut out_w: Box<dyn Write> = if out_file == "-" {
        Box::new(BufWriter::with_capacity(256 * 1024, io::stdout()))
    } else {
        let f = File::create(out_file)
            .map_err(|e| format!("Cannot create output file {:?}: {}", out_file, e))?;
        Box::new(BufWriter::with_capacity(256 * 1024, f))
    };

    if !no_header {
        write!(out_w, "{}\nPutative Genes:\n", header_block)
            .map_err(|e| format!("Write error: {}", e))?;
    }

    for (idx, orf) in final_orfs.iter().enumerate() {
        let fsign = if orf.frame > 0 { '+' } else { '-' };
        let fabs = orf.frame.unsigned_abs();
        writeln!(
            out_w,
            "{:05} {:>7} {:>7}  {}{}  {:6.3}",
            idx + 1,
            orf.start_1,
            orf.stop_1,
            fsign,
            fabs,
            orf.entropy_score
        )
        .map_err(|e| format!("Write error: {}", e))?;
    }
    out_w.flush().map_err(|e| format!("Flush error: {}", e))
}

#[allow(clippy::too_many_arguments)]
fn find_candidate_orfs(
    enc: &EncodedSeq,
    circular: bool,
    min_len: usize,
    without_stops: bool,
    fwd_stops: u64,
    rev_stops: u64,
    fwd_starts: u64,
    rev_starts: u64,
    ignore_regions: &[IgnoreRegion],
) -> Vec<CandidateOrf> {
    let n = enc.len;
    if n < 6 {
        return Vec::new();
    }
    let bases = &enc.bases;
    let scan_limit = if circular { n } else { n.saturating_sub(2) };
    let stops = scan_stops_6frame(bases, scan_limit, fwd_stops, rev_stops);

    let mut out = Vec::new();

    // Forward frames 0, 1, 2.
    for fr in 0..3usize {
        let st = &stops[fr];
        if circular && !st.is_empty() {
            let m = st.len();
            for k in 0..m {
                let prev_stop = st[k] as usize;
                let mut next_stop = if k + 1 < m {
                    st[k + 1] as usize
                } else {
                    st[0] as usize + n
                };
                if next_stop <= prev_stop + 3 {
                    continue;
                }
                // Ensure frame alignment when n % 3 != 0 across wrap-around.
                let orf_start = prev_stop + 3;
                if (next_stop - orf_start) % 3 != 0 {
                    // For circular genomes with n % 3 != 0, scan explicitly past origin to find actual in-frame stop.
                    let mut p = orf_start;
                    let max_p = orf_start + n;
                    let mut found = None;
                    while p + 2 < bases.len() && p <= max_p {
                        let c = ((bases[p] as usize) << 4)
                            | ((bases[p + 1] as usize) << 2)
                            | (bases[p + 2] as usize);
                        if (fwd_stops & (1u64 << c)) != 0 {
                            found = Some(p);
                            break;
                        }
                        p += 3;
                    }
                    match found {
                        Some(fs) => next_stop = fs,
                        None => continue,
                    }
                }
                if next_stop < orf_start + min_len {
                    continue;
                }
                // Find first start codon in [orf_start, next_stop - min_len].
                let mut p = orf_start;
                let mut gene_start = None;
                while p + min_len <= next_stop {
                    let c = ((bases[p] as usize) << 4)
                        | ((bases[p + 1] as usize) << 2)
                        | (bases[p + 2] as usize);
                    if (fwd_starts & (1u64 << c)) != 0 {
                        gene_start = Some(p);
                        break;
                    }
                    p += 3;
                }
                if let Some(gs) = gene_start {
                    let coding_len = next_stop - gs;
                    let span_hi_excl = if without_stops {
                        next_stop
                    } else {
                        next_stop + 3
                    };
                    let wraps = (gs < n) && (span_hi_excl > n);
                    let start_1 = (gs % n) + 1;
                    let stop_1 = ((span_hi_excl - 1) % n) + 1;
                    let frame = ((stop_1 % 3) + 1) as i32;
                    if !intersects_ignore(start_1, stop_1, n, wraps, ignore_regions) {
                        out.push(CandidateOrf {
                            start_1,
                            stop_1,
                            frame,
                            coding_len,
                            span_lo: gs,
                            span_hi_excl,
                            wraps,
                            entropy_score: 0.0,
                        });
                    }
                }
            }
        } else {
            // Linear genome (or circular with zero stops in frame).
            let mut prev_end = fr;
            for &s_u32 in st {
                let s = s_u32 as usize;
                if s >= prev_end + min_len {
                    let mut p = prev_end;
                    while p + min_len <= s {
                        let c = ((bases[p] as usize) << 4)
                            | ((bases[p + 1] as usize) << 2)
                            | (bases[p + 2] as usize);
                        if (fwd_starts & (1u64 << c)) != 0 {
                            let coding_len = s - p;
                            let span_hi_excl = if without_stops { s } else { s + 3 };
                            let start_1 = p + 1;
                            let stop_1 = span_hi_excl;
                            let frame = ((stop_1 % 3) + 1) as i32;
                            if !intersects_ignore(start_1, stop_1, n, false, ignore_regions) {
                                out.push(CandidateOrf {
                                    start_1,
                                    stop_1,
                                    frame,
                                    coding_len,
                                    span_lo: p,
                                    span_hi_excl,
                                    wraps: false,
                                    entropy_score: 0.0,
                                });
                            }
                            break;
                        }
                        p += 3;
                    }
                }
                prev_end = s + 3;
            }
        }
    }

    // Reverse frames 3, 4, 5.
    for fr in 0..3usize {
        let st = &stops[3 + fr];
        if circular && !st.is_empty() {
            let m = st.len();
            for k in 0..m {
                let stop_lo = st[k] as usize;
                let mut next_stop = if k + 1 < m {
                    st[k + 1] as usize
                } else {
                    st[0] as usize + n
                };
                let coding_lo = stop_lo + 3;
                if next_stop <= coding_lo {
                    continue;
                }
                if (next_stop - coding_lo) % 3 != 0 {
                    let mut p = coding_lo;
                    let max_p = coding_lo + n;
                    let mut found = None;
                    while p + 2 < bases.len() && p <= max_p {
                        let c = ((bases[p] as usize) << 4)
                            | ((bases[p + 1] as usize) << 2)
                            | (bases[p + 2] as usize);
                        if (rev_stops & (1u64 << c)) != 0 {
                            found = Some(p);
                            break;
                        }
                        p += 3;
                    }
                    match found {
                        Some(fs) => next_stop = fs,
                        None => continue,
                    }
                }
                if next_stop < coding_lo + min_len {
                    continue;
                }
                // On reverse strand, the 5'-most start codon is the HIGHEST coordinate codon < next_stop!
                let mut p = next_stop - 3;
                let mut gene_start_codon = None;
                while p + 3 >= coding_lo + min_len {
                    let c = ((bases[p] as usize) << 4)
                        | ((bases[p + 1] as usize) << 2)
                        | (bases[p + 2] as usize);
                    if (rev_starts & (1u64 << c)) != 0 {
                        gene_start_codon = Some(p);
                        break;
                    }
                    if p < 3 {
                        break;
                    }
                    p -= 3;
                }
                if let Some(gsc) = gene_start_codon {
                    let span_lo = if without_stops { coding_lo } else { stop_lo };
                    let span_hi_excl = gsc + 3;
                    let coding_len = span_hi_excl - coding_lo;
                    let wraps = (span_lo < n) && (span_hi_excl > n);
                    let stop_1 = (span_lo % n) + 1;
                    let start_1 = ((span_hi_excl - 1) % n) + 1;
                    let frame = -((((stop_1 - 1) % 3) + 1) as i32);
                    if !intersects_ignore(stop_1, start_1, n, wraps, ignore_regions) {
                        out.push(CandidateOrf {
                            start_1,
                            stop_1,
                            frame,
                            coding_len,
                            span_lo,
                            span_hi_excl,
                            wraps,
                            entropy_score: 0.0,
                        });
                    }
                }
            }
        } else {
            // Linear genome reverse strand.
            for k in 0..st.len() {
                let stop_lo = st[k] as usize;
                let coding_lo = stop_lo + 3;
                let limit_hi = if k + 1 < st.len() {
                    st[k + 1] as usize
                } else {
                    // Highest in-frame codon fitting inside `n`.
                    let rem = (n - coding_lo) % 3;
                    n.saturating_sub(rem)
                };
                if limit_hi < coding_lo + min_len {
                    continue;
                }
                let mut p = limit_hi - 3;
                while p + 3 >= coding_lo + min_len {
                    let c = ((bases[p] as usize) << 4)
                        | ((bases[p + 1] as usize) << 2)
                        | (bases[p + 2] as usize);
                    if (rev_starts & (1u64 << c)) != 0 {
                        let span_lo = if without_stops { coding_lo } else { stop_lo };
                        let span_hi_excl = p + 3;
                        let coding_len = span_hi_excl - coding_lo;
                        let stop_1 = span_lo + 1;
                        let start_1 = span_hi_excl;
                        let frame = -((((stop_1 - 1) % 3) + 1) as i32);
                        if !intersects_ignore(stop_1, start_1, n, false, ignore_regions) {
                            out.push(CandidateOrf {
                                start_1,
                                stop_1,
                                frame,
                                coding_len,
                                span_lo,
                                span_hi_excl,
                                wraps: false,
                                entropy_score: 0.0,
                            });
                        }
                        break;
                    }
                    if p < 3 {
                        break;
                    }
                    p -= 3;
                }
            }
        }
    }

    out
}

/// Effective linear interval for overlap checks matching Glimmer 3.02 `long-orfs`.
/// On circular genomes, wrapping forward ORFs are checked on their `[0, wrap_end)` segment
/// and wrapping reverse ORFs on their `[span_lo, seq_len)` segment.
#[inline]
fn orf_check_interval(c: &CandidateOrf, seq_len: usize, circular: bool) -> (usize, usize) {
    if circular && c.wraps {
        if c.frame > 0 {
            (0, c.span_hi_excl - seq_len)
        } else {
            (c.span_lo, seq_len)
        }
    } else {
        (c.span_lo, c.span_hi_excl)
    }
}

/// Compute overlap length in bp between two candidate ORFs on a circular or linear genome.
#[inline]
fn orf_overlap(a: &CandidateOrf, b: &CandidateOrf, seq_len: usize, circular: bool) -> usize {
    let (a_lo, a_hi) = orf_check_interval(a, seq_len, circular);
    let (b_lo, b_hi) = orf_check_interval(b, seq_len, circular);
    a_hi.min(b_hi).saturating_sub(a_lo.max(b_lo))
}

#[inline]
fn conflicts(
    a: &CandidateOrf,
    b: &CandidateOrf,
    seq_len: usize,
    circular: bool,
    max_olap: usize,
    min_olap_pct: Option<f64>,
) -> bool {
    let ov = orf_overlap(a, b, seq_len, circular);
    if ov > max_olap {
        return true;
    }
    if let Some(pct) = min_olap_pct {
        let min_l = a.coding_len.min(b.coding_len) as f64;
        if min_l > 0.0 && (ov as f64 / min_l) > pct {
            return true;
        }
    }
    false
}

/// Exact O(M log M) sweep-line algorithm to compute `max_conflict_len[i]` for every ORF,
/// find optimal `final_min_len` (unless `fixed`), and return indices of surviving ORFs.
#[allow(clippy::too_many_arguments)]
fn select_non_overlapping(
    cands: &[CandidateOrf],
    seq_len: usize,
    circular: bool,
    init_min_len: usize,
    max_olap: usize,
    min_olap_pct: Option<f64>,
    fixed: bool,
    length_opt: bool,
) -> (usize, Vec<usize>) {
    let m = cands.len();
    if m == 0 {
        return (init_min_len, Vec::new());
    }

    let mut segs: Vec<(usize, usize, usize)> = Vec::with_capacity(m);
    for (idx, c) in cands.iter().enumerate() {
        let (lo, hi) = orf_check_interval(c, seq_len, circular);
        segs.push((lo, hi, idx));
    }
    segs.sort_unstable_by_key(|&(lo, hi, _)| (lo, hi));

    // Active-set sweep to find all overlapping pairs cleanly in O(M log M + K) where K = overlapping pairs.
    let mut max_conflict_len = vec![0usize; m];
    let mut active: Vec<(usize, usize)> = Vec::with_capacity(64); // (seg_hi, orf_idx)
    for &(lo, hi, idx) in &segs {
        // Drop segments that ended at or before `lo`.
        active.retain(|&(a_hi, _)| a_hi > lo);
        let c_i = &cands[idx];
        for &(_, j) in &active {
            if j == idx {
                continue;
            }
            let c_j = &cands[j];
            if conflicts(c_i, c_j, seq_len, circular, max_olap, min_olap_pct) {
                if c_j.coding_len > max_conflict_len[idx] {
                    max_conflict_len[idx] = c_j.coding_len;
                }
                if c_i.coding_len > max_conflict_len[j] {
                    max_conflict_len[j] = c_i.coding_len;
                }
            }
        }
        active.push((hi, idx));
    }

    if fixed {
        let kept: Vec<usize> = (0..m)
            .filter(|&i| cands[i].coding_len >= init_min_len && max_conflict_len[i] < init_min_len)
            .collect();
        return (init_min_len, kept);
    }

    // Sweep-line over thresholds T >= init_min_len:
    // ORF i survives at threshold T iff `max(init_min_len, max_conflict_len[i] + 1) <= T <= coding_len[i]`.
    let mut events: Vec<(usize, i64)> = Vec::with_capacity(m * 2);
    for i in 0..m {
        let enter_t = init_min_len.max(max_conflict_len[i] + 1);
        let exit_t = cands[i].coding_len;
        if enter_t <= exit_t {
            let w = if length_opt {
                cands[i].coding_len as i64
            } else {
                1i64
            };
            events.push((enter_t, w));
            events.push((exit_t + 1, -w));
        }
    }
    events.sort_unstable_by_key(|&(t, _)| t);

    let mut best_t = init_min_len;
    let mut best_val = -1i64;
    let mut cur_val = 0i64;
    let mut ei = 0usize;
    while ei < events.len() {
        let t = events[ei].0;
        while ei < events.len() && events[ei].0 == t {
            cur_val += events[ei].1;
            ei += 1;
        }
        // Only consider thresholds >= init_min_len where at least one ORF could enter.
        if t >= init_min_len && cur_val > best_val {
            best_val = cur_val;
            best_t = t;
        }
    }

    let kept: Vec<usize> = (0..m)
        .filter(|&i| cands[i].coding_len >= best_t && max_conflict_len[i] < best_t)
        .collect();
    (best_t, kept)
}
