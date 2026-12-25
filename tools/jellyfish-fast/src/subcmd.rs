//! Implementations of `dump`, `histo`, `stats`, `query`, `merge`, and `info`.

use crate::cli::{
    DumpOpts, HistoOpts, InfoOpts, MergeMode, MergeOpts, QueryOpts, StatsOpts,
};
use crate::db::{self, DbReader};
use crate::kmer::{canonical_kmer, decode_kmer, encode_kmer_lossy, push_u64_ascii};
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
    let mut buf = Vec::with_capacity(4 * 1024 * 1024 + 128);
    let mut kbuf = [0u8; 32];

    let flush_buf = |out: &mut BufWriter<Box<dyn Write>>, buf: &mut Vec<u8>| -> Result<(), String> {
        if !buf.is_empty() {
            out.write_all(buf).map_err(|e| e.to_string())?;
            buf.clear();
        }
        Ok(())
    };

    if let (Some(keys), Some(counts)) = (db.keys_slice(), db.counts_u32_slice()) {
        if lo <= u32::MAX as u64 {
            let lo32 = lo as u32;
            let hi32 = hi.min(u32::MAX as u64) as u32;
            if opts.column {
                for i in 0..keys.len() {
                    let c = unsafe { *counts.get_unchecked(i) };
                    if c < lo32 || c > hi32 {
                        continue;
                    }
                    let km = unsafe { *keys.get_unchecked(i) };
                    decode_kmer(km, k, &mut kbuf[..k]);
                    buf.extend_from_slice(&kbuf[..k]);
                    buf.push(sep);
                    push_u64_ascii(c as u64, &mut buf);
                    buf.push(b'\n');
                    if buf.len() >= 4 * 1024 * 1024 {
                        flush_buf(&mut out, &mut buf)?;
                    }
                }
            } else {
                for i in 0..keys.len() {
                    let c = unsafe { *counts.get_unchecked(i) };
                    if c < lo32 || c > hi32 {
                        continue;
                    }
                    let km = unsafe { *keys.get_unchecked(i) };
                    decode_kmer(km, k, &mut kbuf[..k]);
                    buf.push(b'>');
                    push_u64_ascii(c as u64, &mut buf);
                    buf.push(b'\n');
                    buf.extend_from_slice(&kbuf[..k]);
                    buf.push(b'\n');
                    if buf.len() >= 4 * 1024 * 1024 {
                        flush_buf(&mut out, &mut buf)?;
                    }
                }
            }
        }
    } else {
        for i in 0..db.len() {
            let c = db.count_at(i);
            if c < lo || c > hi {
                continue;
            }
            let km = db.key_at(i);
            decode_kmer(km, k, &mut kbuf[..k]);
            if opts.column {
                buf.extend_from_slice(&kbuf[..k]);
                buf.push(sep);
                push_u64_ascii(c, &mut buf);
                buf.push(b'\n');
            } else {
                buf.push(b'>');
                push_u64_ascii(c, &mut buf);
                buf.push(b'\n');
                buf.extend_from_slice(&kbuf[..k]);
                buf.push(b'\n');
            }
            if buf.len() >= 4 * 1024 * 1024 {
                flush_buf(&mut out, &mut buf)?;
            }
        }
    }
    flush_buf(&mut out, &mut buf)?;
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
    let threads = opts.threads.clamp(1, 64);
    let mut hist = vec![0u64; nb_buckets];
    let counts_u32 = db.counts_u32_slice();

    if threads == 1 || n < 262144 {
        if let Some(cs) = counts_u32 {
            for &c32 in cs {
                let c = c32 as u64;
                let b = if c < base {
                    0
                } else {
                    let idx = ((c - base) / inc) as usize + 1;
                    idx.min(nb_buckets - 1)
                };
                hist[b] += 1;
            }
        } else {
            for i in 0..n {
                let c = db.count_at(i);
                let b = if c < base {
                    0
                } else {
                    let idx = ((c - base) / inc) as usize + 1;
                    idx.min(nb_buckets - 1)
                };
                hist[b] += 1;
            }
        }
    } else {
        let chunk = n.div_ceil(threads);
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
                    if let Some(cs) = counts_u32 {
                        for &c32 in &cs[start..end] {
                            let c = c32 as u64;
                            let b = if c < base {
                                0
                            } else {
                                let idx = ((c - base) / inc) as usize + 1;
                                idx.min(nb_buckets - 1)
                            };
                            local[b] += 1;
                        }
                    } else {
                        for i in start..end {
                            let c = db_ref.count_at(i);
                            let b = if c < base {
                                0
                            } else {
                                let idx = ((c - base) / inc) as usize + 1;
                                idx.min(nb_buckets - 1)
                            };
                            local[b] += 1;
                        }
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
    let mut buf = Vec::with_capacity(1024 * 1024 + 128);
    let mut kbuf = [0u8; 32];
    let mut batch_keys: Vec<u64> = Vec::with_capacity(4096);
    let mut batch_cnts: Vec<u64> = Vec::with_capacity(4096);

    let flush_batch = |db: &DbReader,
                       keys: &mut Vec<u64>,
                       cnts: &mut Vec<u64>,
                       out: &mut BufWriter<Box<dyn Write>>,
                       buf: &mut Vec<u8>,
                       kbuf: &mut [u8; 32]|
     -> Result<(), String> {
        if keys.is_empty() {
            return Ok(());
        }
        cnts.resize(keys.len(), 0);
        db.query_kmers_batch(keys, cnts);
        for (&km, &cnt) in keys.iter().zip(cnts.iter()) {
            decode_kmer(km, k, &mut kbuf[..k]);
            buf.extend_from_slice(&kbuf[..k]);
            buf.push(b' ');
            push_u64_ascii(cnt, buf);
            buf.push(b'\n');
            if buf.len() >= 1024 * 1024 {
                out.write_all(buf).map_err(|e| e.to_string())?;
                buf.clear();
            }
        }
        keys.clear();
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
                    batch_keys.extend_from_slice(&tmp[..n]);
                    if batch_keys.len() >= 4096 {
                        if let Err(e) = flush_batch(
                            &db,
                            &mut batch_keys,
                            &mut batch_cnts,
                            &mut out,
                            &mut buf,
                            &mut kbuf,
                        ) {
                            err = Some(e);
                        }
                    }
                })
                .map_err(|e| format!("failed reading sequence file '{sf}': {e}"))?;
            if let Some(e) = err {
                return Err(e);
            }
        }
        flush_batch(
            &db,
            &mut batch_keys,
            &mut batch_cnts,
            &mut out,
            &mut buf,
            &mut kbuf,
        )?;
    }

    for mer in &opts.mers {
        let trimmed = mer.trim();
        if trimmed.is_empty() {
            continue;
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
        if opts.interactive {
            let cnt = db.query_kmer(km);
            buf.clear();
            push_u64_ascii(cnt, &mut buf);
            buf.push(b'\n');
            out.write_all(&buf).map_err(|e| e.to_string())?;
            out.flush().map_err(|e| e.to_string())?;
            buf.clear();
        } else {
            batch_keys.push(km);
            if batch_keys.len() >= 4096 {
                flush_batch(
                    &db,
                    &mut batch_keys,
                    &mut batch_cnts,
                    &mut out,
                    &mut buf,
                    &mut kbuf,
                )?;
            }
        }
    }

    if opts.interactive || (opts.mers.is_empty() && opts.sequence_files.is_empty()) {
        let stdin = io::stdin();
        let mut br = BufReader::with_capacity(262144, stdin.lock());
        let mut line = Vec::with_capacity(256);
        loop {
            line.clear();
            let n = br.read_until(b'\n', &mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            let mut start = 0usize;
            let mut end = line.len();
            while start < end && line[start].is_ascii_whitespace() {
                start += 1;
            }
            while end > start && line[end - 1].is_ascii_whitespace() {
                end -= 1;
            }
            let trimmed = &line[start..end];
            if trimmed.is_empty() {
                continue;
            }
            let mut km = encode_kmer_lossy(trimmed, k).ok_or_else(|| {
                format!(
                    "queried mer '{}' has length {} (expected k={k})",
                    String::from_utf8_lossy(trimmed),
                    trimmed.len()
                )
            })?;
            if canonical {
                km = canonical_kmer(km, k);
            }
            if opts.interactive {
                let cnt = db.query_kmer(km);
                buf.clear();
                push_u64_ascii(cnt, &mut buf);
                buf.push(b'\n');
                out.write_all(&buf).map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
                buf.clear();
            } else {
                batch_keys.push(km);
                if batch_keys.len() >= 4096 {
                    flush_batch(
                        &db,
                        &mut batch_keys,
                        &mut batch_cnts,
                        &mut out,
                        &mut buf,
                        &mut kbuf,
                    )?;
                }
            }
        }
    }

    flush_batch(
        &db,
        &mut batch_keys,
        &mut batch_cnts,
        &mut out,
        &mut buf,
        &mut kbuf,
    )?;
    if !buf.is_empty() {
        out.write_all(&buf).map_err(|e| e.to_string())?;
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
