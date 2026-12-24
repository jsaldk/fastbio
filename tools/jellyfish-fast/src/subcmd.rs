//! Implementations of `dump`, `histo`, `stats`, `query`, `merge`, and `info`.

use crate::cli::{
    DumpOpts, HistoOpts, InfoOpts, MergeMode, MergeOpts, QueryOpts, StatsOpts,
};
use crate::db::{self, DbReader};
use crate::kmer::{canonical_kmer, decode_kmer, encode_kmer_lossy};
use crate::seqio::AutoReader;
use crate::simd::{extract_kmers, JfKmerState};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;

fn open_output(path: &Option<String>) -> Result<BufWriter<Box<dyn Write>>, String> {
    let w: Box<dyn Write> = match path {
        Some(p) if p != "-" => {
            let f = File::create(p).map_err(|e| format!("cannot create output '{p}': {e}"))?;
            Box::new(f)
        }
        _ => Box::new(io::stdout()),
    };
    Ok(BufWriter::with_capacity(4 * 1024 * 1024, w))
}

pub fn run_dump(opts: &DumpOpts) -> Result<(), String> {
    let db = DbReader::open(Path::new(&opts.db))
        .map_err(|e| format!("failed to open '{}': {e}", opts.db))?;
    let mut out = open_output(&opts.output)?;
    let k = db.header.k as usize;
    let lo = opts.lower_count.unwrap_or(0);
    let hi = opts.upper_count.unwrap_or(u64::MAX);
    let sep = if opts.tab { b'\t' } else { b' ' };
    let mut kbuf = [0u8; 32];

    for i in 0..db.len() {
        let c = db.count_at(i);
        if c < lo || c > hi {
            continue;
        }
        let km = db.key_at(i);
        decode_kmer(km, k, &mut kbuf[..k]);
        if opts.column {
            out.write_all(&kbuf[..k]).map_err(|e| e.to_string())?;
            out.write_all(&[sep]).map_err(|e| e.to_string())?;
            writeln!(out, "{c}").map_err(|e| e.to_string())?;
        } else {
            writeln!(out, ">{c}").map_err(|e| e.to_string())?;
            out.write_all(&kbuf[..k]).map_err(|e| e.to_string())?;
            out.write_all(b"\n").map_err(|e| e.to_string())?;
        }
    }
    out.flush().map_err(|e| e.to_string())
}

pub fn run_histo(opts: &HistoOpts) -> Result<(), String> {
    let db = DbReader::open(Path::new(&opts.db))
        .map_err(|e| format!("failed to open '{}': {e}", opts.db))?;
    let inc = opts.increment;
    let base = opts.low.max(inc);
    let nb_buckets = if opts.high < base {
        2usize
    } else {
        let span = (opts.high - base) / inc;
        usize::try_from(span + 3).map_err(|_| "histo bucket count overflow".to_string())?
    };

    let n = db.len();
    let threads = opts.threads.min(64).max(1);
    let mut hist = vec![0u64; nb_buckets];

    if threads == 1 || n < 262144 {
        for i in 0..n {
            let c = db.count_at(i);
            let b = if c < base {
                0
            } else {
                let idx = ((c - base) / inc) as usize + 1;
                if idx >= nb_buckets {
                    nb_buckets - 1
                } else {
                    idx
                }
            };
            hist[b] += 1;
        }
    } else {
        let chunk = (n + threads - 1) / threads;
        let partials: Vec<Mutex<Vec<u64>>> = (0..threads)
            .map(|_| Mutex::new(vec![0u64; nb_buckets]))
            .collect();
        std::thread::scope(|s| {
            for t in 0..threads {
                let start = t * chunk;
                let end = (start + chunk).min(n);
                let db_ref = &db;
                let part_ref = &partials[t];
                s.spawn(move || {
                    if start >= end {
                        return;
                    }
                    let mut local = part_ref.lock().unwrap();
                    for i in start..end {
                        let c = db_ref.count_at(i);
                        let b = if c < base {
                            0
                        } else {
                            let idx = ((c - base) / inc) as usize + 1;
                            if idx >= nb_buckets {
                                nb_buckets - 1
                            } else {
                                idx
                            }
                        };
                        local[b] += 1;
                    }
                });
            }
        });
        for m in partials {
            let local = m.into_inner().unwrap();
            for b in 0..nb_buckets {
                hist[b] += local[b];
            }
        }
    }

    let mut out = open_output(&opts.output)?;
    let first_label = base - inc;
    for (i, &freq) in hist.iter().enumerate() {
        if freq > 0 || opts.full {
            let label = first_label + (i as u64) * inc;
            writeln!(out, "{label} {freq}").map_err(|e| e.to_string())?;
        }
    }
    out.flush().map_err(|e| e.to_string())
}

pub fn run_stats(opts: &StatsOpts) -> Result<(), String> {
    let db = DbReader::open(Path::new(&opts.db))
        .map_err(|e| format!("failed to open '{}': {e}", opts.db))?;

    let (unique, distinct, total, max_count) =
        if opts.lower_count == 0 && opts.upper_count == u64::MAX {
            (
                db.header.unique,
                db.header.distinct,
                db.header.total,
                db.header.max_count,
            )
        } else {
            let mut u = 0u64;
            let mut d = 0u64;
            let mut t = 0u64;
            let mut m = 0u64;
            for i in 0..db.len() {
                let c = db.count_at(i);
                if c < opts.lower_count || c > opts.upper_count {
                    continue;
                }
                d += 1;
                t += c;
                if c == 1 {
                    u += 1;
                }
                if c > m {
                    m = c;
                }
            }
            (u, d, t, m)
        };

    let mut out = open_output(&opts.output)?;
    writeln!(out, "Unique:    {unique}").map_err(|e| e.to_string())?;
    writeln!(out, "Distinct:  {distinct}").map_err(|e| e.to_string())?;
    writeln!(out, "Total:     {total}").map_err(|e| e.to_string())?;
    writeln!(out, "Max_count: {max_count}").map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())
}

pub fn run_query(opts: &QueryOpts) -> Result<(), String> {
    let db = DbReader::open(Path::new(&opts.db))
        .map_err(|e| format!("failed to open '{}': {e}", opts.db))?;
    let k = db.header.k as usize;
    let canonical = db.header.canonical;
    let mut out = open_output(&opts.output)?;
    let mut kbuf = [0u8; 32];

    let query_one = |raw: &str,
                     interactive: bool,
                     out: &mut BufWriter<Box<dyn Write>>,
                     kbuf: &mut [u8; 32]|
     -> Result<(), String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let mut km = encode_kmer_lossy(trimmed.as_bytes(), k).ok_or_else(|| {
            format!(
                "queried mer '{}' has length {} (expected k={k})",
                trimmed,
                trimmed.len()
            )
        })?;
        if canonical {
            km = canonical_kmer(km, k);
        }
        let cnt = db.query_kmer(km);
        if interactive {
            writeln!(out, "{cnt}").map_err(|e| e.to_string())?;
            out.flush().map_err(|e| e.to_string())?;
        } else {
            decode_kmer(km, k, &mut kbuf[..k]);
            out.write_all(&kbuf[..k]).map_err(|e| e.to_string())?;
            writeln!(out, " {cnt}").map_err(|e| e.to_string())?;
        }
        Ok(())
    };

    if !opts.sequence_files.is_empty() {
        let mut state = JfKmerState::default();
        let mut tmp = Vec::with_capacity(65536);
        for sf in &opts.sequence_files {
            let mut reader = AutoReader::open(sf)
                .map_err(|e| format!("failed to open sequence file '{sf}': {e}"))?;
            let mut err: Option<String> = None;
            reader
                .read_all_into_records(|seq, _qual, is_new| {
                    if err.is_some() {
                        return;
                    }
                    if is_new {
                        state.reset();
                    }
                    let n = extract_kmers(seq, None, 0, k, canonical, &mut state, &mut tmp);
                    for &km in &tmp[..n] {
                        let cnt = db.query_kmer(km);
                        decode_kmer(km, k, &mut kbuf[..k]);
                        if let Err(e) = out
                            .write_all(&kbuf[..k])
                            .and_then(|_| writeln!(out, " {cnt}"))
                        {
                            err = Some(e.to_string());
                            return;
                        }
                    }
                })
                .map_err(|e| format!("failed reading sequence file '{sf}': {e}"))?;
            if let Some(e) = err {
                return Err(e);
            }
        }
    }

    for mer in &opts.mers {
        query_one(mer, opts.interactive, &mut out, &mut kbuf)?;
    }

    if opts.interactive || (opts.mers.is_empty() && opts.sequence_files.is_empty()) {
        let stdin = io::stdin();
        let mut br = BufReader::new(stdin.lock());
        let mut line = String::new();
        loop {
            line.clear();
            let n = br.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            query_one(&line, opts.interactive, &mut out, &mut kbuf)?;
        }
    }

    out.flush().map_err(|e| e.to_string())
}

pub fn run_merge(opts: &MergeOpts) -> Result<(), String> {
    if opts.inputs.len() < 2 {
        return Err("merge requires at least 2 input databases".into());
    }
    let mut readers = Vec::with_capacity(opts.inputs.len());
    for p in &opts.inputs {
        let r = DbReader::open(Path::new(p))
            .map_err(|e| format!("failed to open '{}': {e}", p))?;
        readers.push(r);
    }

    let k = readers[0].header.k;
    let canonical = readers[0].header.canonical;
    for (idx, r) in readers.iter().enumerate().skip(1) {
        if r.header.k != k {
            return Err(format!(
                "mismatched mer length: '{}' has k={}, expected k={k}",
                opts.inputs[idx], r.header.k
            ));
        }
        if r.header.canonical != canonical {
            return Err(format!(
                "mismatched canonical mode in '{}'",
                opts.inputs[idx]
            ));
        }
    }

    let n_db = readers.len();
    let mut pos = vec![0usize; n_db];
    let lo = opts.lower_count.unwrap_or(0);
    let hi = opts.upper_count.unwrap_or(u64::MAX);

    let mut merged: Vec<(u64, u64)> = Vec::new();
    let mut jac_inter_unw = 0u64;
    let mut jac_union_unw = 0u64;
    let mut jac_inter_w = 0u64;
    let mut jac_union_w = 0u64;

    loop {
        // Find smallest current key across all readers
        let mut min_key = u64::MAX;
        for d in 0..n_db {
            if pos[d] < readers[d].len() {
                let km = readers[d].key_at(pos[d]);
                if km < min_key {
                    min_key = km;
                }
            }
        }
        if min_key == u64::MAX {
            break;
        }

        let mut sum_c = 0u64;
        let mut min_c = u64::MAX;
        let mut max_c = 0u64;
        let mut present = 0usize;

        for d in 0..n_db {
            if pos[d] < readers[d].len() && readers[d].key_at(pos[d]) == min_key {
                let c = readers[d].count_at(pos[d]);
                pos[d] += 1;
                present += 1;
                sum_c = sum_c.saturating_add(c);
                if c < min_c {
                    min_c = c;
                }
                if c > max_c {
                    max_c = c;
                }
            } else {
                min_c = 0;
            }
        }

        if opts.jaccard {
            if max_c > 0 {
                jac_union_unw += 1;
                jac_union_w += max_c;
            }
            if present == n_db && min_c > 0 {
                jac_inter_unw += 1;
                jac_inter_w += min_c;
            }
            continue;
        }

        let val = match opts.mode {
            MergeMode::Sum => sum_c,
            MergeMode::Min => {
                if present < n_db || min_c == 0 {
                    continue;
                }
                min_c
            }
            MergeMode::Max => max_c,
        };

        if val >= lo && val <= hi {
            merged.push((min_key, val));
        }
    }

    if opts.jaccard {
        let j_unw = if jac_union_unw > 0 {
            jac_inter_unw as f64 / jac_union_unw as f64
        } else {
            0.0
        };
        let j_w = if jac_union_w > 0 {
            jac_inter_w as f64 / jac_union_w as f64
        } else {
            0.0
        };
        println!("Jaccard:          {j_unw:.6} ({jac_inter_unw}/{jac_union_unw})");
        println!("Weighted jaccard: {j_w:.6} ({jac_inter_w}/{jac_union_w})");
        return Ok(());
    }

    db::write_partitioned_db(Path::new(&opts.output), k, canonical, &[merged])
        .map_err(|e| format!("failed to write merged database '{}': {e}", opts.output))?;
    Ok(())
}

pub fn run_info(opts: &InfoOpts) -> Result<(), String> {
    let db = DbReader::open(Path::new(&opts.db))
        .map_err(|e| format!("failed to open '{}': {e}", opts.db))?;
    let h = db.header;
    if opts.json {
        println!(
            "{{\"format\":\"JFST/v1\",\"k\":{},\"canonical\":{},\"distinct\":{},\"total\":{},\"unique\":{},\"max_count\":{},\"counter_bytes\":{}}}",
            h.k,
            h.canonical,
            h.distinct,
            h.total,
            h.unique,
            h.max_count,
            if h.counts_u64 { 8 } else { 4 }
        );
    } else if opts.cmd {
        if h.canonical {
            println!("jellyfish-fast count -m {} -C", h.k);
        } else {
            println!("jellyfish-fast count -m {}", h.k);
        }
    } else {
        println!("format: JFST v1");
        println!("k: {}", h.k);
        println!("canonical: {}", if h.canonical { "yes" } else { "no" });
        println!("distinct: {}", h.distinct);
        println!("total: {}", h.total);
        println!("unique: {}", h.unique);
        println!("max_count: {}", h.max_count);
    }
    Ok(())
}
