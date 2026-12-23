// Copyright (c) 2026 jsaldk
// Licensed under GPL-3.0-or-later
//
// Drop-in implementations of kaijuReport, addTaxonNames, and mergeOutputs
// matching stock Kaiju TSV output byte-for-byte.

use crate::taxonomy::{
    load_scientific_names_filtered, NeededTaxonSet, RankTaxonomy, Taxonomy,
};
use memchr::memchr;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

// ============================================================================
// kaijuReport
// ============================================================================

pub struct ReportArgs {
    pub nodes_filename: String,
    pub names_filename: String,
    pub in_filename: String,
    pub out_filename: String,
    pub rank: String,
    pub min_percent: f32,
    pub min_read_count: i32,
    pub filter_unclassified: bool,
}

pub fn run_kaiju_report(args: &ReportArgs) -> Result<(), String> {
    let tax = RankTaxonomy::load(Path::new(&args.nodes_filename))?;
    let target_rank_id = tax.lookup_rank_id(&args.rank).unwrap_or(u16::MAX);

    let in_file = File::open(&args.in_filename)
        .map_err(|e| format!("Could not open file {}: {}", args.in_filename, e))?;
    let mut reader = BufReader::with_capacity(1 << 20, in_file);

    let mut node2hitcount: BTreeMap<u64, u64> = BTreeMap::new();
    let mut unclassified: u64 = 0;
    let mut totalreads: u64 = 0;
    let mut line = String::with_capacity(256);

    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let s = line.trim_end_matches(&['\r', '\n'][..]);
        if s.is_empty() {
            continue;
        }
        totalreads += 1;
        if !s.starts_with('C') {
            unclassified += 1;
            continue;
        }
        if let Some(tid) = parse_third_col_u64(s) {
            if !tax.contains(tid) {
                eprintln!(
                    "Warning: Taxon ID {} in output file is not contained in taxonomic tree file {}.",
                    tid, args.nodes_filename
                );
                continue;
            }
            *node2hitcount.entry(tid).or_insert(0) += 1;
        } else {
            eprintln!("Found bad taxon id in line: {}", s);
        }
    }

    let mut node2summarizedhits: BTreeMap<u64, u64> = BTreeMap::new();
    for (&id_init, &reads) in &node2hitcount {
        let mut id = id_init;
        let mut guard = 0usize;
        while let Some(parent) = tax.parent_of(id) {
            if parent == id || guard > 2048 {
                break;
            }
            *node2summarizedhits.entry(id).or_insert(0) += reads;
            id = parent;
            guard += 1;
        }
    }

    if args.filter_unclassified {
        totalreads = totalreads.saturating_sub(unclassified);
    }

    let mut sum: u64 = 0;
    let mut below_percent: u64 = 0;
    let mut below_reads: u64 = 0;
    let mut sorted_rows: Vec<(u64, u64)> = Vec::new();
    let mut needed = NeededTaxonSet::new(tax.max_dense_id());

    for (&id, &count) in &node2summarizedhits {
        if tax.rank_id_of(id) == target_rank_id {
            if (count as i64) >= (args.min_read_count as i64) {
                let percent = (count as f32) / (totalreads as f32) * 100.0f32;
                if percent >= args.min_percent {
                    sorted_rows.push((count, id));
                    needed.insert(id);
                } else {
                    below_percent += count;
                }
            } else {
                below_reads += count;
            }
            sum += count;
        }
    }
    // Load ONLY the scientific names needed for the reported rows!
    let node2name = load_scientific_names_filtered(Path::new(&args.names_filename), &needed)?;
    // Sort by count descending, then taxon ID ascending (exact match to C++ std::multimap<u64,u64,greater> populated from std::map)
    sorted_rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let above_base = if args.filter_unclassified {
        totalreads.saturating_sub(sum)
    } else {
        totalreads.saturating_sub(unclassified).saturating_sub(sum)
    };
    let viruses: u64 = node2summarizedhits.get(&10239).copied().unwrap_or(0);
    let above = above_base.wrapping_sub(viruses);

    let out_file = File::create(&args.out_filename)
        .map_err(|e| format!("Could not open file {} for writing: {}", args.out_filename, e))?;
    let mut w = BufWriter::with_capacity(1 << 18, out_file);

    writeln!(w, "        %\t    reads\t{}", args.rank).map_err(|e| e.to_string())?;
    writeln!(w, "-------------------------------------------").map_err(|e| e.to_string())?;

    for (count, id) in sorted_rows {
        let name = match node2name.get(&id) {
            Some(nm) => nm.as_str(),
            None => {
                eprintln!(
                    "Warning: Taxon ID {} in output file is not contained in names file {}.",
                    id, args.names_filename
                );
                ""
            }
        };
        let percent = (count as f32) / (totalreads as f32) * 100.0f32;
        if name.is_empty() {
            writeln!(w, "{:9.6}\t{:9}\ttaxonid:{}", percent as f64, count, id)
                .map_err(|e| e.to_string())?;
        } else {
            writeln!(w, "{:9.6}\t{:9}\t{}", percent as f64, count, name)
                .map_err(|e| e.to_string())?;
        }
    }

    writeln!(w, "-------------------------------------------").map_err(|e| e.to_string())?;
    writeln!(
        w,
        "{:9.6}\t{:9}\tViruses",
        ((viruses as f32) / (totalreads as f32)) as f64 * 100.0,
        viruses
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "{:9.6}\t{:9}\tclassified above rank {} ",
        ((above as f32) / (totalreads as f32)) as f64 * 100.0,
        above,
        args.rank
    )
    .map_err(|e| e.to_string())?;
    if args.min_read_count > 0 {
        writeln!(
            w,
            "{:9.6}\t{:9}\tbelong to a {} having less than {} reads",
            ((below_reads as f32) / (totalreads as f32)) as f64 * 100.0,
            below_reads,
            args.rank,
            args.min_read_count
        )
        .map_err(|e| e.to_string())?;
    }
    if args.min_percent > 0.0 {
        // Match C %g formatting for min_percent
        let pct_str = format_c_percent_g(args.min_percent as f64);
        writeln!(
            w,
            "{:9.6}\t{:9}\tbelong to a {} with less than {}% of all reads",
            ((below_percent as f32) / (totalreads as f32)) as f64 * 100.0,
            below_percent,
            args.rank,
            pct_str
        )
        .map_err(|e| e.to_string())?;
    }
    writeln!(w, "-------------------------------------------").map_err(|e| e.to_string())?;
    let uncl_denom = if args.filter_unclassified {
        totalreads + unclassified
    } else {
        totalreads
    };
    writeln!(
        w,
        "{:9.6}\t{:9}\tunclassified",
        ((unclassified as f32) / (uncl_denom as f32)) as f64 * 100.0,
        unclassified
    )
    .map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn format_c_percent_g(v: f64) -> String {
    let s = format!("{:.6}", v);
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    trimmed.to_string()
}

// ============================================================================
// addTaxonNames
// ============================================================================

pub struct AddNamesArgs {
    pub nodes_filename: String,
    pub names_filename: String,
    pub in_filename: String,
    pub out_filename: Option<String>,
    pub filter_unclassified: bool,
    pub full_path: bool,
    pub ranks: Option<String>,
}

pub fn run_add_taxon_names(args: &AddNamesArgs) -> Result<(), String> {
    let mut ranks_set: FxHashSet<String> = FxHashSet::default();
    let specified_ranks = if let Some(ref rstr) = args.ranks {
        for tok in rstr.split(',') {
            ranks_set.insert(tok.to_string());
        }
        true
    } else {
        false
    };

    let tax = RankTaxonomy::load(Path::new(&args.nodes_filename))?;

    // Fast raw-byte pass 1 over input to collect ONLY the taxon IDs (+ ancestors) actually present!
    let mut needed = NeededTaxonSet::new(tax.max_dense_id());
    {
        let mut f = File::open(&args.in_filename)
            .map_err(|e| format!("Could not open file {}: {}", args.in_filename, e))?;
        let mut buf = vec![0u8; 2 * 1024 * 1024];
        let mut filled = 0usize;
        let mut eof = false;
        let mut seen: FxHashSet<u64> = FxHashSet::default();
        loop {
            if !eof {
                loop {
                    match f.read(&mut buf[filled..]) {
                        Ok(0) => {
                            eof = true;
                            break;
                        }
                        Ok(n) => {
                            filled += n;
                            if filled == buf.len() {
                                break;
                            }
                        }
                        Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e.to_string()),
                    }
                }
            }
            if filled == 0 {
                break;
            }
            let mut pos = 0usize;
            while pos < filled {
                let line_end = match memchr(b'\n', &buf[pos..filled]) {
                    Some(off) => pos + off,
                    None => {
                        if eof {
                            filled
                        } else {
                            break;
                        }
                    }
                };
                let mut end = line_end;
                if end > pos && buf[end - 1] == b'\r' {
                    end -= 1;
                }
                let line = &buf[pos..end];
                if line.first() == Some(&b'C') {
                    if let Some(tid) = parse_third_col_u64_bytes(line) {
                        if seen.insert(tid) && tax.contains(tid) {
                            needed.insert(tid);
                            if args.full_path || specified_ranks {
                                let mut cur = tid;
                                let mut guard = 0usize;
                                while let Some(parent) = tax.parent_of(cur) {
                                    needed.insert(parent);
                                    if parent == cur || guard > 2048 {
                                        break;
                                    }
                                    cur = parent;
                                    guard += 1;
                                }
                            }
                        }
                    }
                }
                pos = if line_end < filled { line_end + 1 } else { filled };
            }
            let rem = filled - pos;
            if rem > 0 {
                if pos == 0 {
                    let nl = buf.len() * 2;
                    buf.resize(nl, 0);
                } else {
                    buf.copy_within(pos..filled, 0);
                    filled = rem;
                }
            } else {
                filled = 0;
            }
            if eof && filled == 0 {
                break;
            }
        }
    }

    let node2name = load_scientific_names_filtered(Path::new(&args.names_filename), &needed)?;

    let in_file = File::open(&args.in_filename)
        .map_err(|e| format!("Could not open file {}: {}", args.in_filename, e))?;
    let mut reader = BufReader::with_capacity(1 << 20, in_file);

    let mut out: Box<dyn Write> = match &args.out_filename {
        Some(p) => {
            let f = File::create(p)
                .map_err(|e| format!("Could not open file {} for writing: {}", p, e))?;
            Box::new(BufWriter::with_capacity(1 << 20, f))
        }
        None => Box::new(BufWriter::with_capacity(1 << 20, io::stdout())),
    };

    let mut node2path: FxHashMap<u64, String> = FxHashMap::default();
    let mut line = String::with_capacity(512);

    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let s = line.trim_end_matches(&['\r', '\n'][..]);
        if s.is_empty() {
            continue;
        }
        if !s.starts_with('C') {
            if !args.filter_unclassified {
                out.write_all(s.as_bytes()).map_err(|e| e.to_string())?;
                out.write_all(b"\n").map_err(|e| e.to_string())?;
            }
            continue;
        }

        let Some(taxonid) = parse_third_col_u64(s) else {
            eprintln!("Found bad taxon id in line: {}", s);
            continue;
        };
        if !tax.contains(taxonid) {
            eprintln!(
                "Warning: Taxon ID {} in output file is not contained in taxonomic tree file {}.",
                taxonid, args.nodes_filename
            );
            continue;
        }
        if !node2name.contains_key(&taxonid) {
            eprintln!(
                "Warning: Taxon ID {} in output file is not found in file {}.",
                taxonid, args.names_filename
            );
            continue;
        }

        if args.full_path || specified_ranks {
            let path_str = if let Some(cached) = node2path.get(&taxonid) {
                cached.as_str()
            } else {
                let mut lineage: VecDeque<&str> = VecDeque::new();
                let mut id = taxonid;
                let mut guard = 0usize;
                while let Some(parent) = tax.parent_of(id) {
                    if parent == id || guard > 2048 {
                        break;
                    }
                    guard += 1;
                    if specified_ranks {
                        match tax.rank_of(id) {
                            None => {
                                id = parent;
                                continue;
                            }
                            Some(rk) if rk == "no rank" || !ranks_set.contains(rk) => {
                                id = parent;
                                continue;
                            }
                            _ => {}
                        }
                    }
                    let nm = if !node2name.contains_key(&parent) {
                        eprintln!(
                            "Warning: Taxon ID {} is not found in file {}.",
                            parent, args.names_filename
                        );
                        "n/a"
                    } else {
                        node2name.get(&id).map(|v| v.as_str()).unwrap_or("n/a")
                    };
                    id = parent;
                    lineage.push_front(nm);
                }
                let mut lineage_text = String::new();
                for part in lineage {
                    lineage_text.push_str(part);
                    lineage_text.push_str("; ");
                }
                node2path.insert(taxonid, lineage_text);
                node2path.get(&taxonid).unwrap().as_str()
            };
            out.write_all(s.as_bytes()).map_err(|e| e.to_string())?;
            out.write_all(b"\t").map_err(|e| e.to_string())?;
            out.write_all(path_str.as_bytes()).map_err(|e| e.to_string())?;
            out.write_all(b"\n").map_err(|e| e.to_string())?;
        } else {
            let nm = &node2name[&taxonid];
            out.write_all(s.as_bytes()).map_err(|e| e.to_string())?;
            out.write_all(b"\t").map_err(|e| e.to_string())?;
            out.write_all(nm.as_bytes()).map_err(|e| e.to_string())?;
            out.write_all(b"\n").map_err(|e| e.to_string())?;
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}

// ============================================================================
// mergeOutputs
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ConflictMode {
    First,
    Second,
    Lca,
}

pub struct MergeArgs {
    pub in1_filename: String,
    pub in2_filename: String,
    pub out_filename: Option<String>,
    pub nodes_filename: Option<String>,
    pub conflict: ConflictMode,
    pub verbose: bool,
}

fn parse_merge_line(s: &str) -> Option<(u8, &str, &str)> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let status = b[0];
    let idx1 = s.find('\t')?;
    let rest1 = &s[idx1 + 1..];
    let idx2_rel = rest1.find('\t')?;
    let name = &rest1[..idx2_rel];
    let rest2 = &rest1[idx2_rel + 1..];
    if rest2.is_empty() {
        return None;
    }
    let mut end = 0usize;
    for &ch in rest2.as_bytes() {
        if ch.is_ascii_digit() {
            end += 1;
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    Some((status, name, &rest2[..end]))
}

fn calc_merge_lca(tax: &Taxonomy, id1_str: &str, id2_str: &str) -> Option<u64> {
    let mut node1: u64 = id1_str.parse().ok()?;
    let node2: u64 = id2_str.parse().ok()?;
    let mut lineage1: FxHashSet<u64> = FxHashSet::default();
    lineage1.insert(node1);
    let mut guard = 0usize;
    while let Some(p) = tax.parent_of(node1) {
        if p == node1 || guard > 2048 {
            break;
        }
        lineage1.insert(p);
        node1 = p;
        guard += 1;
    }
    // Exact match to stock mergeOutputs.cpp lines 311-315 (do-while stepping parent first)
    let mut lca = node2;
    let mut g2 = 0usize;
    loop {
        let p = tax.parent_of(lca)?;
        lca = p;
        g2 += 1;
        if lineage1.contains(&lca) || g2 > 2048 {
            break;
        }
        if let Some(pp) = tax.parent_of(lca) {
            if pp == lca {
                break;
            }
        } else {
            break;
        }
    }
    Some(lca)
}

pub fn run_merge_outputs(args: &MergeArgs) -> Result<(), String> {
    let tax = match &args.nodes_filename {
        Some(p) => Some(Taxonomy::load_nodes(Path::new(p))?),
        None => None,
    };

    let f1 = File::open(&args.in1_filename)
        .map_err(|e| format!("Could not open file {}: {}", args.in1_filename, e))?;
    let f2 = File::open(&args.in2_filename)
        .map_err(|e| format!("Could not open file {}: {}", args.in2_filename, e))?;
    let mut r1 = BufReader::with_capacity(1 << 20, f1);
    let mut r2 = BufReader::with_capacity(1 << 20, f2);

    let mut out: Box<dyn Write> = match &args.out_filename {
        Some(p) => {
            let f = File::create(p)
                .map_err(|e| format!("Could not open file {} for writing: {}", p, e))?;
            Box::new(BufWriter::with_capacity(1 << 20, f))
        }
        None => Box::new(BufWriter::with_capacity(1 << 20, io::stdout())),
    };

    let mut line1 = String::with_capacity(512);
    let mut line2 = String::with_capacity(512);
    let mut count: u64 = 0;
    let mut count_c1: u64 = 0;
    let mut count_c2: u64 = 0;
    let mut count_c12: u64 = 0;
    let mut count_c3: u64 = 0;
    let mut count_c1_not_c2: u64 = 0;
    let mut count_c2_not_c1: u64 = 0;

    loop {
        line1.clear();
        let n1 = r1.read_line(&mut line1).map_err(|e| e.to_string())?;
        if n1 == 0 {
            break;
        }
        count += 1;
        let s1 = line1.trim_end_matches(&['\r', '\n'][..]);
        let Some((c1, name1, tid1)) = parse_merge_line(s1) else {
            eprintln!("Error Could not parse line {} in file {}", count, args.in1_filename);
            break;
        };

        line2.clear();
        let n2 = r2.read_line(&mut line2).map_err(|e| e.to_string())?;
        if n2 == 0 {
            eprintln!(
                "Error: File {} has more lines then file {}",
                args.in1_filename, args.in2_filename
            );
            break;
        }
        let s2 = line2.trim_end_matches(&['\r', '\n'][..]);
        let Some((c2, name2, tid2)) = parse_merge_line(s2) else {
            eprintln!("Error Could not parse line {} in file {}", count, args.in2_filename);
            break;
        };

        if name1 != name2 {
            eprintln!("Error: Read names are not identical between the two input files");
            break;
        }
        if c1 != b'C' && c1 != b'U' {
            eprintln!(
                "Error: Line {} in file {} does not start with C or U. ",
                count, args.in1_filename
            );
            break;
        }
        if c2 != b'C' && c2 != b'U' {
            eprintln!(
                "Error: Line {} in file {} does not start with C or U. ",
                count, args.in2_filename
            );
            break;
        }

        if c1 == b'C' && c2 == b'C' {
            count_c1 += 1;
            count_c2 += 1;
            count_c12 += 1;
            count_c3 += 1;
            if tid1 == tid2 || args.conflict == ConflictMode::First {
                writeln!(out, "C\t{}\t{}", name1, tid1).map_err(|e| e.to_string())?;
            } else if args.conflict == ConflictMode::Second {
                writeln!(out, "C\t{}\t{}", name1, tid2).map_err(|e| e.to_string())?;
            } else {
                let lca = calc_merge_lca(tax.as_ref().unwrap(), tid1, tid2).unwrap_or(0);
                if lca == 0 {
                    eprintln!(
                        "Error while calculating LCA of {} and {} in line {}",
                        tid1, tid2, count
                    );
                    break;
                }
                writeln!(out, "C\t{}\t{}", name1, lca).map_err(|e| e.to_string())?;
            }
        } else if c1 == b'C' {
            count_c1 += 1;
            count_c1_not_c2 += 1;
            count_c3 += 1;
            writeln!(out, "C\t{}\t{}", name1, tid1).map_err(|e| e.to_string())?;
        } else if c2 == b'C' {
            count_c2 += 1;
            count_c2_not_c1 += 1;
            count_c3 += 1;
            writeln!(out, "C\t{}\t{}", name1, tid2).map_err(|e| e.to_string())?;
        } else {
            writeln!(out, "U\t{}\t0", name1).map_err(|e| e.to_string())?;
        }
    }

    line2.clear();
    if r2.read_line(&mut line2).unwrap_or(0) > 0 && !line2.trim_end_matches(&['\r', '\n'][..]).is_empty() {
        eprintln!(
            "Warning: File {} has more lines then file {}",
            args.in2_filename, args.in1_filename
        );
    }

    out.flush().map_err(|e| e.to_string())?;

    if args.verbose && count > 0 {
        let cf = count as f64;
        eprintln!("Number of all reads in input:\t{:10}", count);
        eprintln!("         classified in file1:\t{:10}  {:6.2}%", count_c1, (count_c1 as f64) / cf * 100.0);
        eprintln!("            but not in file2:\t{:10}  {:6.2}%", count_c1_not_c2, (count_c1_not_c2 as f64) / cf * 100.0);
        eprintln!("         classified in file2:\t{:10}  {:6.2}%", count_c2, (count_c2 as f64) / cf * 100.0);
        eprintln!("            but not in file1:\t{:10}  {:6.2}%", count_c2_not_c1, (count_c2_not_c1 as f64) / cf * 100.0);
        eprintln!("          classified in both:\t{:10}  {:6.2}%", count_c12, (count_c12 as f64) / cf * 100.0);
        eprintln!("         combined classified:\t{:10}  {:6.2}%", count_c3, (count_c3 as f64) / cf * 100.0);
    }

    Ok(())
}

#[inline]
fn parse_third_col_u64_bytes(bytes: &[u8]) -> Option<u64> {
    let t1 = memchr(b'\t', bytes)?;
    let rest1 = &bytes[t1 + 1..];
    let t2 = memchr(b'\t', rest1)?;
    let col3 = &rest1[t2 + 1..];
    let mut i = 0usize;
    let mut val = 0u64;
    while i < col3.len() && col3[i].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add((col3[i] - b'0') as u64)?;
        i += 1;
    }
    if i == 0 {
        return None;
    }
    Some(val)
}

#[inline]
fn parse_third_col_u64(s: &str) -> Option<u64> {
    parse_third_col_u64_bytes(s.as_bytes())
}
