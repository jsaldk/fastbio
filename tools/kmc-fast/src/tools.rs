//! Blazing-fast parallel `kmc_dump` and `kmc_tools` (`simple`, `transform`, `info`).

use crate::cli::{
    CounterMode, DbFilter, DumpOpts, SimpleCmd, SimpleOpKind, SimpleOutputSpec, ToolsCmd,
    TransformCmd, TransformOpSpec,
};
use crate::db::{self, MmapDb, SortedBucket128, SortedBucket64, NUM_BUCKETS};
use crate::kmer::{decode_kmer_u128, decode_kmer_u64, write_u64_ascii};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

#[inline]
fn passes_filter(c: u64, f: &DbFilter) -> bool {
    if let Some(lo) = f.min_count {
        if c < lo {
            return false;
        }
    }
    if let Some(hi) = f.max_count {
        if c > hi {
            return false;
        }
    }
    true
}

fn format_bucket_dump(
    db: &MmapDb,
    bucket: usize,
    lo: u64,
    hi: u64,
    out: &mut Vec<u8>,
) {
    out.clear();
    let (a, b) = db.bucket_range(bucket);
    if a >= b {
        return;
    }
    let k = db.meta.k as usize;
    let est = (b - a) * (k + 6);
    if out.capacity() < est {
        out.reserve(est - out.capacity());
    }
    let mut kbuf = [0u8; 64];

    if !db.meta.wide128() {
        let keys = db.keys_u64();
        if !db.meta.count64() {
            let counts = db.counts_u32();
            let lo32 = lo.min(u32::MAX as u64) as u32;
            let hi32 = hi.min(u32::MAX as u64) as u32;
            if lo <= u32::MAX as u64 {
                for i in a..b {
                    let c = unsafe { *counts.get_unchecked(i) };
                    if c >= lo32 && c <= hi32 {
                        let km = unsafe { *keys.get_unchecked(i) };
                        decode_kmer_u64(km, k, &mut kbuf);
                        out.extend_from_slice(&kbuf[..k]);
                        out.push(b'\t');
                        write_u64_ascii(c as u64, out);
                        out.push(b'\n');
                    }
                }
            }
        } else {
            let counts = db.counts_u64();
            for i in a..b {
                let c = unsafe { *counts.get_unchecked(i) };
                if c >= lo && c <= hi {
                    let km = unsafe { *keys.get_unchecked(i) };
                    decode_kmer_u64(km, k, &mut kbuf);
                    out.extend_from_slice(&kbuf[..k]);
                    out.push(b'\t');
                    write_u64_ascii(c, out);
                    out.push(b'\n');
                }
            }
        }
    } else {
        let keys = db.keys_u128();
        for i in a..b {
            let c = db.count_at(i);
            if c >= lo && c <= hi {
                let km = unsafe { *keys.get_unchecked(i) };
                decode_kmer_u128(km, k, &mut kbuf);
                out.extend_from_slice(&kbuf[..k]);
                out.push(b'\t');
                write_u64_ascii(c, out);
                out.push(b'\n');
            }
        }
    }
}

fn dump_db_to_file(
    db: &MmapDb,
    output_file: &str,
    min_count: Option<u64>,
    max_count: Option<u64>,
    threads: usize,
) -> Result<(), String> {
    let lo = min_count.unwrap_or(0);
    let hi = max_count.unwrap_or(u64::MAX);

    let writer_box: Box<dyn Write> = if output_file == "-" || output_file == "/dev/stdout" {
        Box::new(io::stdout())
    } else {
        let f = File::create(output_file)
            .map_err(|e| format!("failed to create '{output_file}': {e}"))?;
        Box::new(f)
    };
    let mut w = BufWriter::with_capacity(1 << 22, writer_box);

    let nw = threads.clamp(1, 32);
    if nw == 1 || db.meta.distinct_kmers < 50_000 {
        let mut buf = Vec::with_capacity(1 << 20);
        for b in 0..NUM_BUCKETS {
            format_bucket_dump(db, b, lo, hi, &mut buf);
            if !buf.is_empty() {
                w.write_all(&buf)
                    .map_err(|e| format!("write error '{output_file}': {e}"))?;
            }
        }
    } else {
        // Chunk buckets into large waves (~5M k-mers/wave) to keep thread spawns minimal & RAM bounded
        let target_wave_kmers = 5_000_000usize;
        let buckets_per_wave = if db.meta.distinct_kmers as usize <= target_wave_kmers {
            NUM_BUCKETS
        } else {
            let waves = (db.meta.distinct_kmers as usize).div_ceil(target_wave_kmers);
            NUM_BUCKETS.div_ceil(waves).max(nw)
        };
        let mut base = 0usize;
        while base < NUM_BUCKETS {
            let wave_end = (base + buckets_per_wave).min(NUM_BUCKETS);
            let wave_len = wave_end - base;
            let n_workers = nw.min(wave_len);
            let per_w = wave_len.div_ceil(n_workers);
            let mut worker_bufs: Vec<Vec<u8>> = (0..n_workers).map(|_| Vec::new()).collect();
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_workers);
                for (wi, buf) in worker_bufs.iter_mut().enumerate() {
                    let b_start = base + wi * per_w;
                    let b_end = (b_start + per_w).min(wave_end);
                    handles.push(s.spawn(move || {
                        if b_start >= b_end {
                            return;
                        }
                        let mut tmp = Vec::new();
                        for b_idx in b_start..b_end {
                            format_bucket_dump(db, b_idx, lo, hi, &mut tmp);
                            if !tmp.is_empty() {
                                buf.extend_from_slice(&tmp);
                            }
                        }
                    }));
                }
                for h in handles {
                    h.join().unwrap();
                }
            });
            for buf in &worker_bufs {
                if !buf.is_empty() {
                    w.write_all(buf)
                        .map_err(|e| format!("write error '{output_file}': {e}"))?;
                }
            }
            base = wave_end;
        }
    }

    w.flush()
        .map_err(|e| format!("flush error '{output_file}': {e}"))?;
    Ok(())
}

pub fn run_dump(opts: &DumpOpts) -> Result<(), String> {
    let db = MmapDb::open(&opts.input_db)?;
    dump_db_to_file(
        &db,
        &opts.output_file,
        opts.min_count,
        opts.max_count,
        opts.threads,
    )
}

pub fn run_tools(cmd: &ToolsCmd) -> Result<(), String> {
    match cmd {
        ToolsCmd::Info { db } => run_info(db),
        ToolsCmd::Transform(t) => run_transform(t),
        ToolsCmd::Simple(s) => run_simple(s),
    }
}

fn run_info(prefix: &str) -> Result<(), String> {
    let meta = db::read_meta(prefix)?;
    println!("k-mer length             : {}", meta.k);
    println!(
        "canonical mode           : {}",
        if meta.canonical() { "yes" } else { "no" }
    );
    println!("min count (-ci)          : {}", meta.min_count);
    println!("max count (-cx)          : {}", meta.max_count);
    println!("max counter (-cs)        : {}", meta.max_counter);
    println!("distinct k-mers          : {}", meta.distinct_kmers);
    println!("total k-mers             : {}", meta.total_kmers);
    println!("below min threshold      : {}", meta.below_min);
    println!("above max threshold      : {}", meta.above_max);
    Ok(())
}

fn run_histogram(
    db: &MmapDb,
    input_filter: &DbFilter,
    output_file: &str,
    op_min: Option<u64>,
    op_max: Option<u64>,
    threads: usize,
) -> Result<(), String> {
    let lo = op_min
        .or(input_filter.min_count)
        .unwrap_or_else(|| db.meta.min_count.max(1));
    let hi = op_max
        .or(input_filter.max_count)
        .unwrap_or_else(|| db.meta.max_counter.min(10_000));

    if lo > hi {
        return Err(format!("histogram range invalid: -ci{lo} > -cx{hi}"));
    }
    let span = (hi - lo + 1) as usize;
    if span > 100_000_000 {
        return Err(format!("histogram span {span} exceeds safe limit"));
    }

    let n = db.meta.distinct_kmers as usize;
    let in_lo = input_filter.min_count.unwrap_or(0);
    let in_hi = input_filter.max_count.unwrap_or(u64::MAX);

    let nw = if n < 100_000 { 1 } else { threads.clamp(1, 32) };
    let mut hist = vec![0u64; span];

    if nw == 1 {
        if !db.meta.count64() {
            let counts = db.counts_u32();
            for &c32 in counts {
                let c = c32 as u64;
                if c >= in_lo && c <= in_hi && c >= lo && c <= hi {
                    hist[(c - lo) as usize] += 1;
                }
            }
        } else {
            let counts = db.counts_u64();
            for &c in counts {
                if c >= in_lo && c <= in_hi && c >= lo && c <= hi {
                    hist[(c - lo) as usize] += 1;
                }
            }
        }
    } else {
        let chunk = (n + nw - 1) / nw;
        let mut locals: Vec<Vec<u64>> = (0..nw).map(|_| vec![0u64; span]).collect();
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(nw);
            for (wi, lh) in locals.iter_mut().enumerate() {
                let a = wi * chunk;
                let b = ((wi + 1) * chunk).min(n);
                handles.push(s.spawn(move || {
                    if a >= b {
                        return;
                    }
                    if !db.meta.count64() {
                        let counts = db.counts_u32();
                        for &c32 in &counts[a..b] {
                            let c = c32 as u64;
                            if c >= in_lo && c <= in_hi && c >= lo && c <= hi {
                                lh[(c - lo) as usize] += 1;
                            }
                        }
                    } else {
                        let counts = db.counts_u64();
                        for &c in &counts[a..b] {
                            if c >= in_lo && c <= in_hi && c >= lo && c <= hi {
                                lh[(c - lo) as usize] += 1;
                            }
                        }
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
        for lh in locals {
            for i in 0..span {
                hist[i] += lh[i];
            }
        }
    }

    let f = File::create(output_file)
        .map_err(|e| format!("failed to create '{output_file}': {e}"))?;
    let mut w = BufWriter::with_capacity(1 << 18, f);
    let mut line = Vec::with_capacity(64);
    for (idx, &cnt) in hist.iter().enumerate() {
        line.clear();
        write_u64_ascii(lo + idx as u64, &mut line);
        line.push(b'\t');
        write_u64_ascii(cnt, &mut line);
        line.push(b'\n');
        w.write_all(&line)
            .map_err(|e| format!("write error '{output_file}': {e}"))?;
    }
    w.flush()
        .map_err(|e| format!("flush error '{output_file}': {e}"))?;
    Ok(())
}

fn run_transform_db_copy(
    db: &MmapDb,
    input_filter: &DbFilter,
    output_db: &str,
    op_min: Option<u64>,
    op_max: Option<u64>,
    op_cs: Option<u64>,
    compact_to_one: bool,
    threads: usize,
) -> Result<(), String> {
    let eff_min = match (input_filter.min_count, op_min) {
        (Some(a), Some(b)) => a.max(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => 0,
    };
    let eff_max = match (input_filter.max_count, op_max) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => u64::MAX,
    };
    let eff_cs = if compact_to_one {
        1
    } else {
        op_cs.unwrap_or(db.meta.max_counter)
    };
    let out_min_meta = op_min
        .or(input_filter.min_count)
        .unwrap_or(db.meta.min_count);
    let out_max_meta = op_max
        .or(input_filter.max_count)
        .unwrap_or(db.meta.max_count);

    let nw = threads.min(NUM_BUCKETS).max(1);
    let total_km = AtomicU64::new(0);

    if !db.meta.wide128() {
        let keys = db.keys_u64();
        let results: Vec<Mutex<SortedBucket64>> = (0..NUM_BUCKETS)
            .map(|_| Mutex::new(SortedBucket64::empty()))
            .collect();
        let next_b = AtomicUsize::new(0);

        std::thread::scope(|s| {
            for _ in 0..nw {
                s.spawn(|| loop {
                    let b = next_b.fetch_add(1, Ordering::Relaxed);
                    if b >= NUM_BUCKETS {
                        break;
                    }
                    let (start, end) = db.bucket_range(b);
                    if start >= end {
                        continue;
                    }
                    let mut ok = Vec::with_capacity(end - start);
                    let mut oc32 = Vec::new();
                    let mut oc64 = Vec::new();
                    let use64 = eff_cs > u32::MAX as u64 && db.meta.count64();
                    if use64 {
                        oc64.reserve(end - start);
                    } else {
                        oc32.reserve(end - start);
                    }
                    let mut local_tot = 0u64;
                    for i in start..end {
                        let c = db.count_at(i);
                        if c >= eff_min && c <= eff_max {
                            let v = if compact_to_one { 1 } else { c.min(eff_cs) };
                            ok.push(keys[i]);
                            if use64 {
                                oc64.push(v);
                            } else {
                                oc32.push(v as u32);
                            }
                            local_tot += v;
                        }
                    }
                    total_km.fetch_add(local_tot, Ordering::Relaxed);
                    *results[b].lock().unwrap() = SortedBucket64 {
                        keys: ok,
                        counts_u32: oc32,
                        counts_u64: oc64,
                    };
                });
            }
        });

        let buckets: Vec<SortedBucket64> = results
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        db::write_db_u64(
            output_db,
            db.meta.k as usize,
            db.meta.canonical(),
            out_min_meta,
            out_max_meta,
            eff_cs,
            total_km.load(Ordering::Relaxed),
            0,
            0,
            &buckets,
        )?;
    } else {
        let keys = db.keys_u128();
        let results: Vec<Mutex<SortedBucket128>> = (0..NUM_BUCKETS)
            .map(|_| Mutex::new(SortedBucket128::empty()))
            .collect();
        let next_b = AtomicUsize::new(0);

        std::thread::scope(|s| {
            for _ in 0..nw {
                s.spawn(|| loop {
                    let b = next_b.fetch_add(1, Ordering::Relaxed);
                    if b >= NUM_BUCKETS {
                        break;
                    }
                    let (start, end) = db.bucket_range(b);
                    if start >= end {
                        continue;
                    }
                    let mut ok = Vec::with_capacity(end - start);
                    let mut oc32 = Vec::new();
                    let mut oc64 = Vec::new();
                    let use64 = eff_cs > u32::MAX as u64 && db.meta.count64();
                    if use64 {
                        oc64.reserve(end - start);
                    } else {
                        oc32.reserve(end - start);
                    }
                    let mut local_tot = 0u64;
                    for i in start..end {
                        let c = db.count_at(i);
                        if c >= eff_min && c <= eff_max {
                            let v = if compact_to_one { 1 } else { c.min(eff_cs) };
                            ok.push(keys[i]);
                            if use64 {
                                oc64.push(v);
                            } else {
                                oc32.push(v as u32);
                            }
                            local_tot += v;
                        }
                    }
                    total_km.fetch_add(local_tot, Ordering::Relaxed);
                    *results[b].lock().unwrap() = SortedBucket128 {
                        keys: ok,
                        counts_u32: oc32,
                        counts_u64: oc64,
                    };
                });
            }
        });

        let buckets: Vec<SortedBucket128> = results
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        db::write_db_u128(
            output_db,
            db.meta.k as usize,
            db.meta.canonical(),
            out_min_meta,
            out_max_meta,
            eff_cs,
            total_km.load(Ordering::Relaxed),
            0,
            0,
            &buckets,
        )?;
    }

    Ok(())
}

fn run_transform(cmd: &TransformCmd) -> Result<(), String> {
    let db = MmapDb::open(&cmd.input_db)?;
    for op in &cmd.ops {
        match op {
            TransformOpSpec::Histogram {
                output_file,
                min_count,
                max_count,
            } => {
                run_histogram(
                    &db,
                    &cmd.input_filter,
                    output_file,
                    *min_count,
                    *max_count,
                    cmd.threads,
                )?;
            }
            TransformOpSpec::Dump {
                output_file,
                sorted: _,
            } => {
                dump_db_to_file(
                    &db,
                    output_file,
                    cmd.input_filter.min_count,
                    cmd.input_filter.max_count,
                    cmd.threads,
                )?;
            }
            TransformOpSpec::Sort {
                output_db,
                min_count,
                max_count,
                max_counter,
            }
            | TransformOpSpec::Reduce {
                output_db,
                min_count,
                max_count,
                max_counter,
            } => {
                run_transform_db_copy(
                    &db,
                    &cmd.input_filter,
                    output_db,
                    *min_count,
                    *max_count,
                    *max_counter,
                    false,
                    cmd.threads,
                )?;
            }
            TransformOpSpec::Compact { output_db } => {
                run_transform_db_copy(
                    &db,
                    &cmd.input_filter,
                    output_db,
                    None,
                    None,
                    Some(1),
                    true,
                    cmd.threads,
                )?;
            }
        }
    }
    Ok(())
}

#[inline(always)]
fn combine_equal(c1: u64, c2: u64, mode: CounterMode) -> Option<u64> {
    match mode {
        CounterMode::Min => Some(c1.min(c2)),
        CounterMode::Max => Some(c1.max(c2)),
        CounterMode::Sum => Some(c1.saturating_add(c2)),
        CounterMode::Diff => {
            if c1 > c2 {
                Some(c1 - c2)
            } else {
                None
            }
        }
        CounterMode::Left => Some(c1),
        CounterMode::Right => Some(c2),
    }
}

/// Effective byte-width counter cap matching KMC's counter storage width (1B=255, 2B=65535, 3B=16777215, 4B=u32::MAX).
#[inline]
fn kmc_counter_width_cap(cs: u64) -> u64 {
    if cs <= 0xFF {
        0xFF
    } else if cs <= 0xFFFF {
        0xFFFF
    } else if cs <= 0xFF_FFFF {
        0xFF_FFFF
    } else if cs <= 0xFFFF_FFFF {
        0xFFFF_FFFF
    } else {
        u64::MAX
    }
}

fn run_simple_one(
    db1: &MmapDb,
    f1: &DbFilter,
    db2: &MmapDb,
    f2: &DbFilter,
    spec: &SimpleOutputSpec,
    threads: usize,
) -> Result<(), String> {
    let (lhs, lf, rhs, rf, norm_op) = match spec.op {
        SimpleOpKind::ReverseKmersSubtract => (db2, f2, db1, f1, SimpleOpKind::KmersSubtract),
        SimpleOpKind::ReverseCountersSubtract => {
            (db2, f2, db1, f1, SimpleOpKind::CountersSubtract)
        }
        other => (db1, f1, db2, f2, other),
    };

    let out_lo = spec.min_count.unwrap_or(1);
    let out_hi = spec.max_count.unwrap_or(u64::MAX);
    let default_cs = kmc_counter_width_cap(lhs.meta.max_counter.max(rhs.meta.max_counter));
    let out_cs = spec.max_counter.unwrap_or(default_cs);
    let meta_cs = out_cs;
    let meta_ci = spec
        .min_count
        .unwrap_or_else(|| lhs.meta.min_count.min(rhs.meta.min_count));
    let meta_cx = spec
        .max_count
        .unwrap_or_else(|| lhs.meta.max_count.max(rhs.meta.max_count));

    let nw = threads.min(NUM_BUCKETS).max(1);
    let total_km = AtomicU64::new(0);
    let oc = spec.oc_mode;

    if !lhs.meta.wide128() {
        let k1 = lhs.keys_u64();
        let k2 = rhs.keys_u64();
        let results: Vec<Mutex<SortedBucket64>> = (0..NUM_BUCKETS)
            .map(|_| Mutex::new(SortedBucket64::empty()))
            .collect();
        let next_b = AtomicUsize::new(0);

        std::thread::scope(|s| {
            for _ in 0..nw {
                s.spawn(|| loop {
                    let b = next_b.fetch_add(1, Ordering::Relaxed);
                    if b >= NUM_BUCKETS {
                        break;
                    }
                    let (mut i, e1) = lhs.bucket_range(b);
                    let (mut j, e2) = rhs.bucket_range(b);

                    let cap = match norm_op {
                        SimpleOpKind::Intersect => (e1 - i).min(e2 - j),
                        SimpleOpKind::Union => (e1 - i) + (e2 - j),
                        _ => e1 - i,
                    };
                    let mut out_k = Vec::with_capacity(cap);
                    let mut out_c = Vec::with_capacity(cap);
                    let mut any_u64 = false;
                    let mut local_tot = 0u64;

                    let mut emit = |km: u64, val: u64| {
                        if val >= out_lo && val <= out_hi {
                            let capped = val.min(out_cs);
                            if capped > u32::MAX as u64 {
                                any_u64 = true;
                            }
                            out_k.push(km);
                            out_c.push(capped);
                            local_tot += capped;
                        }
                    };

                    while i < e1 && j < e2 {
                        let a = unsafe { *k1.get_unchecked(i) };
                        let bv = unsafe { *k2.get_unchecked(j) };
                        if a < bv {
                            let c1 = lhs.count_at(i);
                            if passes_filter(c1, lf) {
                                match norm_op {
                                    SimpleOpKind::Union
                                    | SimpleOpKind::KmersSubtract
                                    | SimpleOpKind::CountersSubtract => emit(a, c1),
                                    SimpleOpKind::Intersect => {}
                                    _ => unreachable!(),
                                }
                            }
                            i += 1;
                        } else if bv < a {
                            let c2 = rhs.count_at(j);
                            if passes_filter(c2, rf) && norm_op == SimpleOpKind::Union {
                                emit(bv, c2);
                            }
                            j += 1;
                        } else {
                            let c1 = lhs.count_at(i);
                            let c2 = rhs.count_at(j);
                            let ok1 = passes_filter(c1, lf);
                            let ok2 = passes_filter(c2, rf);
                            match (ok1, ok2) {
                                (true, true) => match norm_op {
                                    SimpleOpKind::Intersect | SimpleOpKind::Union => {
                                        if let Some(v) = combine_equal(c1, c2, oc) {
                                            emit(a, v);
                                        }
                                    }
                                    SimpleOpKind::KmersSubtract => {}
                                    SimpleOpKind::CountersSubtract => {
                                        if let Some(v) = combine_equal(c1, c2, CounterMode::Diff) {
                                            emit(a, v);
                                        }
                                    }
                                    _ => unreachable!(),
                                },
                                (true, false) => match norm_op {
                                    SimpleOpKind::Union
                                    | SimpleOpKind::KmersSubtract
                                    | SimpleOpKind::CountersSubtract => emit(a, c1),
                                    SimpleOpKind::Intersect => {}
                                    _ => unreachable!(),
                                },
                                (false, true) => {
                                    if norm_op == SimpleOpKind::Union {
                                        emit(a, c2);
                                    }
                                }
                                (false, false) => {}
                            }
                            i += 1;
                            j += 1;
                        }
                    }

                    while i < e1 {
                        let c1 = lhs.count_at(i);
                        if passes_filter(c1, lf) {
                            match norm_op {
                                SimpleOpKind::Union
                                | SimpleOpKind::KmersSubtract
                                | SimpleOpKind::CountersSubtract => emit(k1[i], c1),
                                SimpleOpKind::Intersect => {}
                                _ => unreachable!(),
                            }
                        }
                        i += 1;
                    }

                    if norm_op == SimpleOpKind::Union {
                        while j < e2 {
                            let c2 = rhs.count_at(j);
                            if passes_filter(c2, rf) {
                                emit(k2[j], c2);
                            }
                            j += 1;
                        }
                    }

                    total_km.fetch_add(local_tot, Ordering::Relaxed);
                    let bucket_res = if any_u64 {
                        SortedBucket64 {
                            keys: out_k,
                            counts_u32: Vec::new(),
                            counts_u64: out_c,
                        }
                    } else {
                        SortedBucket64 {
                            keys: out_k,
                            counts_u32: out_c.into_iter().map(|v| v as u32).collect(),
                            counts_u64: Vec::new(),
                        }
                    };
                    *results[b].lock().unwrap() = bucket_res;
                });
            }
        });

        let buckets: Vec<SortedBucket64> = results
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        db::write_db_u64(
            &spec.output_db,
            lhs.meta.k as usize,
            lhs.meta.canonical(),
            meta_ci,
            meta_cx,
            meta_cs,
            total_km.load(Ordering::Relaxed),
            0,
            0,
            &buckets,
        )?;
    } else {
        let k1 = lhs.keys_u128();
        let k2 = rhs.keys_u128();
        let results: Vec<Mutex<SortedBucket128>> = (0..NUM_BUCKETS)
            .map(|_| Mutex::new(SortedBucket128::empty()))
            .collect();
        let next_b = AtomicUsize::new(0);

        std::thread::scope(|s| {
            for _ in 0..nw {
                s.spawn(|| loop {
                    let b = next_b.fetch_add(1, Ordering::Relaxed);
                    if b >= NUM_BUCKETS {
                        break;
                    }
                    let (mut i, e1) = lhs.bucket_range(b);
                    let (mut j, e2) = rhs.bucket_range(b);
                    let mut out_k = Vec::new();
                    let mut out_c = Vec::new();
                    let mut any_u64 = false;
                    let mut local_tot = 0u64;

                    let mut emit = |km: u128, val: u64| {
                        if val >= out_lo && val <= out_hi {
                            let capped = val.min(out_cs);
                            if capped > u32::MAX as u64 {
                                any_u64 = true;
                            }
                            out_k.push(km);
                            out_c.push(capped);
                            local_tot += capped;
                        }
                    };

                    while i < e1 && j < e2 {
                        let a = k1[i];
                        let bv = k2[j];
                        if a < bv {
                            let c1 = lhs.count_at(i);
                            if passes_filter(c1, lf) && norm_op != SimpleOpKind::Intersect {
                                emit(a, c1);
                            }
                            i += 1;
                        } else if bv < a {
                            let c2 = rhs.count_at(j);
                            if passes_filter(c2, rf) && norm_op == SimpleOpKind::Union {
                                emit(bv, c2);
                            }
                            j += 1;
                        } else {
                            let c1 = lhs.count_at(i);
                            let c2 = rhs.count_at(j);
                            match (passes_filter(c1, lf), passes_filter(c2, rf)) {
                                (true, true) => match norm_op {
                                    SimpleOpKind::Intersect | SimpleOpKind::Union => {
                                        if let Some(v) = combine_equal(c1, c2, oc) {
                                            emit(a, v);
                                        }
                                    }
                                    SimpleOpKind::KmersSubtract => {}
                                    SimpleOpKind::CountersSubtract => {
                                        if let Some(v) = combine_equal(c1, c2, CounterMode::Diff) {
                                            emit(a, v);
                                        }
                                    }
                                    _ => unreachable!(),
                                },
                                (true, false) => {
                                    if norm_op != SimpleOpKind::Intersect {
                                        emit(a, c1);
                                    }
                                }
                                (false, true) => {
                                    if norm_op == SimpleOpKind::Union {
                                        emit(a, c2);
                                    }
                                }
                                (false, false) => {}
                            }
                            i += 1;
                            j += 1;
                        }
                    }

                    while i < e1 {
                        let c1 = lhs.count_at(i);
                        if passes_filter(c1, lf) && norm_op != SimpleOpKind::Intersect {
                            emit(k1[i], c1);
                        }
                        i += 1;
                    }
                    if norm_op == SimpleOpKind::Union {
                        while j < e2 {
                            let c2 = rhs.count_at(j);
                            if passes_filter(c2, rf) {
                                emit(k2[j], c2);
                            }
                            j += 1;
                        }
                    }

                    total_km.fetch_add(local_tot, Ordering::Relaxed);
                    let bucket_res = if any_u64 {
                        SortedBucket128 {
                            keys: out_k,
                            counts_u32: Vec::new(),
                            counts_u64: out_c,
                        }
                    } else {
                        SortedBucket128 {
                            keys: out_k,
                            counts_u32: out_c.into_iter().map(|v| v as u32).collect(),
                            counts_u64: Vec::new(),
                        }
                    };
                    *results[b].lock().unwrap() = bucket_res;
                });
            }
        });

        let buckets: Vec<SortedBucket128> = results
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        db::write_db_u128(
            &spec.output_db,
            lhs.meta.k as usize,
            lhs.meta.canonical(),
            meta_ci,
            meta_cx,
            meta_cs,
            total_km.load(Ordering::Relaxed),
            0,
            0,
            &buckets,
        )?;
    }

    Ok(())
}

fn run_simple(cmd: &SimpleCmd) -> Result<(), String> {
    let db1 = MmapDb::open(&cmd.db1)?;
    let db2 = MmapDb::open(&cmd.db2)?;
    if db1.meta.k != db2.meta.k {
        return Err(format!(
            "cannot combine databases with different k: {} vs {}",
            db1.meta.k, db2.meta.k
        ));
    }
    if db1.meta.canonical() != db2.meta.canonical() {
        return Err("cannot combine canonical and non-canonical databases".into());
    }
    for spec in &cmd.outputs {
        run_simple_one(
            &db1,
            &cmd.db1_filter,
            &db2,
            &cmd.db2_filter,
            spec,
            cmd.threads,
        )?;
    }
    Ok(())
}
