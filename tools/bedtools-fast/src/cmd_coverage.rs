use crate::bed::{ChromTable, OverlapOpts, ParsedFile, Record};
use crate::index::ChromIndex;
use crate::io::{push_u64, FastWriter};
use crate::simd;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::io::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CovMode {
    Default,
    Hist,
    PerBase,
    Counts,
    Mean,
}

pub struct CoverageArgs {
    pub file_a: String,
    pub file_b: String,
    pub mode: CovMode,
    pub sorted: bool,
    pub header: bool,
    pub opts: OverlapOpts,
}

pub fn parse_coverage_args(args: &[String]) -> io::Result<CoverageArgs> {
    let mut cfg = CoverageArgs {
        file_a: String::new(),
        file_b: String::new(),
        mode: CovMode::Default,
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
            "-hist" => cfg.mode = CovMode::Hist,
            "-d" => cfg.mode = CovMode::PerBase,
            "-counts" => cfg.mode = CovMode::Counts,
            "-mean" => cfg.mode = CovMode::Mean,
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
                    format!("Unknown coverage option: {}", other),
                ));
            }
        }
        i += 1;
    }
    if cfg.file_a.is_empty() || cfg.file_b.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "coverage requires -a <file> and -b <file>",
        ));
    }
    Ok(cfg)
}

pub fn run(cfg: &CoverageArgs) -> io::Result<()> {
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

    if (cfg.mode == CovMode::Default || cfg.mode == CovMode::Counts)
        && try_sorted_coverage_sweep(&file_a, &file_b, chroms.len(), cfg, &mut writer)?
    {
        return writer.flush();
    }

    let indices = ChromIndex::build(&file_b.records, chroms.len());
    let a_bytes = file_a.buf.as_bytes();
    let simple = cfg.opts.is_simple();

    let mut global_hist: FxHashMap<u64, u64> = FxHashMap::default();
    let mut global_bases = 0u64;
    let chunk_size = 4096usize;
    let wave_recs = chunk_size * rayon::current_num_threads().max(1);

    type CovChunkOut = (Vec<u8>, Option<FxHashMap<u64, u64>>, u64);
    let is_hist = cfg.mode == CovMode::Hist;
    for wave_slice in file_a.records.chunks(wave_recs) {
        let results: Vec<CovChunkOut> = wave_slice
            .par_chunks(chunk_size)
            .map(|chunk| {
            let mut out = Vec::with_capacity(chunk.len() * 48);
            let mut all_hist: Option<FxHashMap<u64, u64>> = if is_hist {
                Some(FxHashMap::default())
            } else {
                None
            };
            let mut total_bases = 0u64;
            let mut events: Vec<(u64, i32)> = if cfg.mode == CovMode::Default || cfg.mode == CovMode::Counts {
                Vec::new()
            } else {
                Vec::with_capacity(64)
            };
            let mut local_hist: FxHashMap<u64, u64> = FxHashMap::default();

            for a in chunk {
                let a_line = a.line_bytes(a_bytes);
                let (as0, ae0) = a.eff_bounds();
                let a_len = ae0 - as0;
                let idx = &indices[a.chrom as usize];

                if cfg.mode == CovMode::Counts {
                    let cnt = if simple {
                        idx.count_overlaps_simple(as0, ae0)
                    } else {
                        let (lo, hi) = idx.candidate_range(as0, ae0);
                        let mut c = 0u64;
                        for k in lo..hi {
                            if idx.ends[k] > as0
                                && cfg.opts.matches(a, &file_b.records[idx.rec_idx[k] as usize]).is_some()
                            {
                                c += 1;
                            }
                        }
                        c
                    };
                    out.extend_from_slice(a_line);
                    out.push(b'\t');
                    push_u64(&mut out, cnt);
                    out.push(b'\n');
                    continue;
                }

                // Fast zero-alloc O(k) linear union for CovMode::Default!
                // ChromIndex yields B intervals sorted by eff_bounds().0, so cs = max(as0, bs0) is non-decreasing.
                if cfg.mode == CovMode::Default {
                    let (lo, hi) = idx.candidate_range(as0, ae0);
                    let mut n_ov = 0u64;
                    let mut cov_bases = 0u64;
                    let mut cur_s = 0u64;
                    let mut cur_e = 0u64;
                    for k in lo..hi {
                        let be0 = idx.ends[k];
                        if be0 > as0 {
                            let ok = if simple {
                                true
                            } else {
                                cfg.opts.matches(a, &file_b.records[idx.rec_idx[k] as usize]).is_some()
                            };
                            if ok {
                                n_ov += 1;
                                let cs = as0.max(idx.starts[k]);
                                let ce = ae0.min(be0);
                                if ce > cs {
                                    if cur_e == 0 {
                                        cur_s = cs;
                                        cur_e = ce;
                                    } else if cs <= cur_e {
                                        if ce > cur_e {
                                            cur_e = ce;
                                        }
                                    } else {
                                        cov_bases += cur_e - cur_s;
                                        cur_s = cs;
                                        cur_e = ce;
                                    }
                                }
                            }
                        }
                    }
                    if cur_e > cur_s {
                        cov_bases += cur_e - cur_s;
                    }
                    let frac_f32 = if a_len > 0 { cov_bases as f32 / a_len as f32 } else { 0.0 };
                    out.extend_from_slice(a_line);
                    out.push(b'\t');
                    push_u64(&mut out, n_ov);
                    out.push(b'\t');
                    push_u64(&mut out, cov_bases);
                    out.push(b'\t');
                    push_u64(&mut out, a_len);
                    out.push(b'\t');
                    simd::push_fmt_f7_f32(&mut out, frac_f32);
                    out.push(b'\n');
                    continue;
                }

                let (lo, hi) = idx.candidate_range(as0, ae0);
                events.clear();
                let mut n_ov = 0u64;
                for k in lo..hi {
                    if idx.ends[k] > as0 {
                        let b = &file_b.records[idx.rec_idx[k] as usize];
                        let ok = if simple {
                            true
                        } else {
                            cfg.opts.matches(a, b).is_some()
                        };
                        if ok {
                            n_ov += 1;
                            let (bs0, be0) = b.eff_bounds();
                            let cs = as0.max(bs0);
                            let ce = ae0.min(be0);
                            if ce > cs {
                                events.push((cs, 1));
                                events.push((ce, -1));
                            }
                        }
                    }
                }

                match cfg.mode {
                    CovMode::Default => unreachable!(),
                    CovMode::Mean => {
                        let mut depth_sum = 0u128;
                        if n_ov == 1 && events.len() == 2 {
                            depth_sum = (events[1].0 - events[0].0) as u128;
                        } else if !events.is_empty() {
                            events.sort_unstable_by_key(|&(p, _)| p);
                            let mut depth = 0i64;
                            let mut prev = as0;
                            let mut ei = 0;
                            while ei < events.len() {
                                let pos = events[ei].0;
                                if depth > 0 && pos > prev {
                                    depth_sum += (depth as u128) * ((pos - prev) as u128);
                                }
                                while ei < events.len() && events[ei].0 == pos {
                                    depth += events[ei].1 as i64;
                                    ei += 1;
                                }
                                prev = pos;
                            }
                        }
                        let mean_f32 = if a_len > 0 { depth_sum as f32 / a_len as f32 } else { 0.0 };
                        out.extend_from_slice(a_line);
                        out.push(b'\t');
                        simd::push_fmt_f7_f32(&mut out, mean_f32);
                        out.push(b'\n');
                    }
                    CovMode::Hist => {
                        total_bases += a_len;
                        local_hist.clear();
                        if events.is_empty() {
                            if a_len > 0 {
                                local_hist.insert(0, a_len);
                            }
                        } else {
                            events.sort_unstable_by_key(|&(p, _)| p);
                            let mut depth = 0i64;
                            let mut prev = as0;
                            let mut ei = 0;
                            while ei < events.len() {
                                let pos = events[ei].0;
                                if pos > prev {
                                    *local_hist.entry(depth as u64).or_insert(0) += pos - prev;
                                }
                                while ei < events.len() && events[ei].0 == pos {
                                    depth += events[ei].1 as i64;
                                    ei += 1;
                                }
                                prev = pos;
                            }
                            if ae0 > prev {
                                *local_hist.entry(depth as u64).or_insert(0) += ae0 - prev;
                            }
                        }
                        let mut keys: Vec<(u64, u64)> = local_hist.iter().map(|(&d, &c)| (d, c)).collect();
                        keys.sort_unstable_by_key(|&(d, _)| d);
                        let ah = all_hist.as_mut().unwrap();
                        for (d, c) in keys {
                            *ah.entry(d).or_insert(0) += c;
                            let frac_f32 = if a_len > 0 { c as f32 / a_len as f32 } else { 0.0 };
                            out.extend_from_slice(a_line);
                            out.push(b'\t');
                            push_u64(&mut out, d);
                            out.push(b'\t');
                            push_u64(&mut out, c);
                            out.push(b'\t');
                            push_u64(&mut out, a_len);
                            out.push(b'\t');
                            simd::push_fmt_f7_f32(&mut out, frac_f32);
                            out.push(b'\n');
                        }
                    }
                    CovMode::PerBase => {
                        if !events.is_empty() {
                            events.sort_unstable_by_key(|&(p, _)| p);
                        }
                        let mut depth = 0i64;
                        let mut ei = 0;
                        for offset in 0..a_len {
                            let pos = as0 + offset;
                            while ei < events.len() && events[ei].0 == pos {
                                depth += events[ei].1 as i64;
                                ei += 1;
                            }
                            out.extend_from_slice(a_line);
                            out.push(b'\t');
                            push_u64(&mut out, offset + 1);
                            out.push(b'\t');
                            push_u64(&mut out, depth.max(0) as u64);
                            out.push(b'\n');
                        }
                    }
                    CovMode::Counts => unreachable!(),
                }
            }
            (out, all_hist, total_bases)
        })
        .collect();

        for (ch, h, tb) in results {
            if !ch.is_empty() {
                writer.write_all(&ch)?;
            }
            if let Some(hist) = h {
                global_bases += tb;
                for (d, c) in hist {
                    *global_hist.entry(d).or_insert(0) += c;
                }
            }
        }
    }

    if cfg.mode == CovMode::Hist && global_bases > 0 {
        let mut keys: Vec<(u64, u64)> = global_hist.into_iter().collect();
        keys.sort_unstable_by_key(|&(d, _)| d);
        let mut tail = Vec::new();
        for (d, c) in keys {
            let frac_f32 = c as f32 / global_bases as f32;
            tail.extend_from_slice(b"all\t");
            push_u64(&mut tail, d);
            tail.push(b'\t');
            push_u64(&mut tail, c);
            tail.push(b'\t');
            push_u64(&mut tail, global_bases);
            tail.push(b'\t');
            simd::push_fmt_f7_f32(&mut tail, frac_f32);
            tail.push(b'\n');
        }
        writer.write_all(&tail)?;
    }

    writer.flush()
}

/// Fast zero-index O(N + M) two-pointer sweep for default and `-counts` coverage
/// when A and B consist of contiguous chromosome runs sorted by effective start.
fn try_sorted_coverage_sweep(
    file_a: &ParsedFile,
    file_b: &ParsedFile,
    num_chroms: usize,
    cfg: &CoverageArgs,
    writer: &mut FastWriter<impl Write>,
) -> io::Result<bool> {
    let a_recs: &[Record] = &file_a.records;
    let b_recs: &[Record] = &file_b.records;
    let a_bytes = file_a.buf.as_bytes();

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
        b_range[c as usize] = (s0, j);
    }

    let simple = cfg.opts.is_simple();
    let is_counts = cfg.mode == CovMode::Counts;
    let wave_size = rayon::current_num_threads().clamp(1, 8);

    for wave in a_runs.chunks(wave_size) {
        let chunks: Vec<Vec<u8>> = wave
            .par_iter()
            .map(|&(c, a0, a1)| {
                let (b0, b1) = b_range[c as usize];
                let a_slice = &a_recs[a0..a1];
                let b_slice = &b_recs[b0..b1];
                let mut out = Vec::with_capacity((a1 - a0).saturating_mul(48).min(16 * 1024 * 1024));
                let mut active: Vec<usize> = Vec::with_capacity(64);
                let mut b_ptr = 0usize;

                for a in a_slice {
                    let a_line = a.line_bytes(a_bytes);
                    let (as0, ae0) = a.eff_bounds();
                    let a_len = ae0 - as0;

                    let mut w = 0;
                    for r in 0..active.len() {
                        let bi = active[r];
                        if b_slice[bi].eff_bounds().1 > as0 {
                            active[w] = bi;
                            w += 1;
                        }
                    }
                    active.truncate(w);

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

                    if is_counts {
                        let mut cnt = 0u64;
                        for &bi in &active {
                            let b = &b_slice[bi];
                            if b.eff_bounds().0 < ae0
                                && (simple || cfg.opts.matches(a, b).is_some())
                            {
                                cnt += 1;
                            }
                        }
                        out.extend_from_slice(a_line);
                        out.push(b'\t');
                        push_u64(&mut out, cnt);
                        out.push(b'\n');
                    } else {
                        let mut n_ov = 0u64;
                        let mut cov_bases = 0u64;
                        let mut cur_s = 0u64;
                        let mut cur_e = 0u64;
                        for &bi in &active {
                            let b = &b_slice[bi];
                            let (bs0, be0) = b.eff_bounds();
                            if bs0 < ae0 && (simple || cfg.opts.matches(a, b).is_some()) {
                                n_ov += 1;
                                let cs = as0.max(bs0);
                                let ce = ae0.min(be0);
                                if ce > cs {
                                    if cur_e == 0 {
                                        cur_s = cs;
                                        cur_e = ce;
                                    } else if cs <= cur_e {
                                        if ce > cur_e {
                                            cur_e = ce;
                                        }
                                    } else {
                                        cov_bases += cur_e - cur_s;
                                        cur_s = cs;
                                        cur_e = ce;
                                    }
                                }
                            }
                        }
                        if cur_e > cur_s {
                            cov_bases += cur_e - cur_s;
                        }
                        let frac_f32 = if a_len > 0 {
                            cov_bases as f32 / a_len as f32
                        } else {
                            0.0
                        };
                        out.extend_from_slice(a_line);
                        out.push(b'\t');
                        push_u64(&mut out, n_ov);
                        out.push(b'\t');
                        push_u64(&mut out, cov_bases);
                        out.push(b'\t');
                        push_u64(&mut out, a_len);
                        out.push(b'\t');
                        simd::push_fmt_f7_f32(&mut out, frac_f32);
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
    Ok(true)
}
