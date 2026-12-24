use crate::cdb::{
    CdbReader, RecordSpan, IDX_FLAG_FULL_AND_SHORTCUT, IDX_FLAG_MULTIKEY, IDX_FLAG_SHORTCUT_ONLY,
};
use crate::cli::{DeviceMode, YankArgs};
use crate::gpu::CudaBackend;
use crate::mmap::MmapFile;
use crate::simd::{find_byte, scan_newlines, SimdMode};
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const OUT_BUF_BYTES: usize = 4 * 1024 * 1024;
const RANGE_WRAP_COLS: usize = 60;

fn resolve_db_path(args: &YankArgs, trailer_db_name: &str) -> Result<PathBuf, String> {
    if let Some(ref d) = args.db_file {
        return Ok(PathBuf::from(d));
    }
    if let Some(stripped) = args.index_file.strip_suffix(".cidx") {
        let p = PathBuf::from(stripped);
        if p.exists() {
            return Ok(p);
        }
    }
    if !trailer_db_name.is_empty() {
        let tp = PathBuf::from(trailer_db_name);
        if tp.exists() {
            return Ok(tp);
        }
        if let Some(parent) = Path::new(&args.index_file).parent() {
            let rel = parent.join(trailer_db_name);
            if rel.exists() {
                return Ok(rel);
            }
            if let Some(fname) = tp.file_name() {
                let beside = parent.join(fname);
                if beside.exists() {
                    return Ok(beside);
                }
            }
        }
        return Ok(tp);
    }
    Err(format!(
        "cannot resolve database file for index '{}'; specify -d <fasta_file>",
        args.index_file
    ))
}

fn open_output(out_file: Option<&str>) -> Result<BufWriter<Box<dyn Write>>, String> {
    let sink: Box<dyn Write> = match out_file {
        Some(p) => Box::new(
            File::create(p).map_err(|e| format!("failed to create output file '{p}': {e}"))?,
        ),
        None => Box::new(io::stdout()),
    };
    Ok(BufWriter::with_capacity(OUT_BUF_BYTES, sink))
}

fn write_query_prefix(w: &mut dyn Write, key: &[u8], qchar: Option<u8>) -> io::Result<()> {
    if let Some(c) = qchar {
        w.write_all(&[c])?;
        w.write_all(key)?;
        w.write_all(&[c, b'\t'])?;
    }
    Ok(())
}

fn write_record_span(
    w: &mut dyn Write,
    db: &[u8],
    span: RecordSpan,
    key: &[u8],
    args: &YankArgs,
    range: Option<(usize, usize)>,
    simd: SimdMode,
) -> Result<(), String> {
    let off = span.offset as usize;
    let end = off
        .checked_add(span.length as usize)
        .ok_or_else(|| "record offset overflow".to_string())?;
    if end > db.len() {
        return Err(format!(
            "record span [{off}..{end}) exceeds database size {}",
            db.len()
        ));
    }

    if args.pos_only {
        let mut line = [0u8; 32];
        let s = format!("{}\n", span.offset);
        let b = s.as_bytes();
        if b.len() <= line.len() {
            line[..b.len()].copy_from_slice(b);
            w.write_all(&line[..b.len()])
                .map_err(|e| format!("write error: {e}"))?;
        } else {
            w.write_all(b).map_err(|e| format!("write error: {e}"))?;
        }
        return Ok(());
    }

    let rec = &db[off..end];

    if args.defline_only {
        write_query_prefix(w, key, args.query_char).map_err(|e| format!("write error: {e}"))?;
        let nl = find_byte(rec, b'\n', simd).unwrap_or(rec.len());
        let def = &rec[..nl];
        if def.len() > 1 {
            w.write_all(&def[1..])
                .map_err(|e| format!("write error: {e}"))?;
        }
        w.write_all(b"\n")
            .map_err(|e| format!("write error: {e}"))?;
        return Ok(());
    }

    if let Some((start_1, end_1)) = range {
        write_query_prefix(w, key, args.query_char).map_err(|e| format!("write error: {e}"))?;
        let nl = find_byte(rec, b'\n', simd);
        let (defline_with_nl, seq_raw) = match nl {
            Some(pos) => (&rec[..pos + 1], &rec[pos + 1..]),
            None => (rec, &[][..]),
        };
        w.write_all(defline_with_nl)
            .map_err(|e| format!("write error: {e}"))?;
        if nl.is_none() {
            w.write_all(b"\n")
                .map_err(|e| format!("write error: {e}"))?;
        }
        if start_1 <= end_1 && !seq_raw.is_empty() {
            let mut seq_idx = 0usize;
            let mut col = 0usize;
            let mut out_line = [0u8; RANGE_WRAP_COLS + 1];
            for &b in seq_raw {
                if b == b'\n' || b == b'\r' {
                    continue;
                }
                seq_idx += 1;
                if seq_idx < start_1 {
                    continue;
                }
                if seq_idx > end_1 {
                    break;
                }
                out_line[col] = b;
                col += 1;
                if col == RANGE_WRAP_COLS {
                    out_line[col] = b'\n';
                    w.write_all(&out_line[..col + 1])
                        .map_err(|e| format!("write error: {e}"))?;
                    col = 0;
                }
            }
            if col > 0 {
                out_line[col] = b'\n';
                w.write_all(&out_line[..col + 1])
                    .map_err(|e| format!("write error: {e}"))?;
            }
        }
        return Ok(());
    }

    write_query_prefix(w, key, args.query_char).map_err(|e| format!("write error: {e}"))?;
    w.write_all(rec).map_err(|e| format!("write error: {e}"))?;
    w.write_all(b"\n")
        .map_err(|e| format!("write error: {e}"))?;
    Ok(())
}

fn parse_range_line(line: &[u8]) -> Result<(&[u8], usize, usize), String> {
    let mut parts = line
        .split(|&b| b == b' ' || b == b'\t' || b == b'\r')
        .filter(|s| !s.is_empty());
    let key = parts
        .next()
        .ok_or_else(|| "Sequence range parsing error for empty line".to_string())?;
    let key_str = String::from_utf8_lossy(key);
    let s_str = parts
        .next()
        .and_then(|b| std::str::from_utf8(b).ok())
        .ok_or_else(|| format!("Sequence range parsing error for key '{key_str}'"))?;
    let e_str = parts
        .next()
        .and_then(|b| std::str::from_utf8(b).ok())
        .ok_or_else(|| format!("Sequence range parsing error for key '{key_str}'"))?;
    let start: usize = s_str
        .parse()
        .map_err(|_| format!("Sequence range parsing error for key '{key_str}'"))?;
    let end: usize = e_str
        .parse()
        .map_err(|_| format!("Sequence range parsing error for key '{key_str}'"))?;
    if start == 0 || end == 0 {
        return Err(format!("Sequence range parsing error for key '{key_str}'"));
    }
    Ok((key, start, end))
}

fn trim_query_line(mut line: &[u8]) -> &[u8] {
    while let Some(&b) = line.last() {
        if b == b'\r' || b == b'\n' {
            line = &line[..line.len() - 1];
        } else {
            break;
        }
    }
    while let Some(&b) = line.first() {
        if b == b' ' || b == b'\t' {
            line = &line[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = line.last() {
        if b == b' ' || b == b'\t' {
            line = &line[..line.len() - 1];
        } else {
            break;
        }
    }
    line
}

pub fn run_cdbyank(args: &YankArgs) -> Result<(), String> {
    let gpu: Option<CudaBackend> = match args.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(CudaBackend::try_load()?),
        DeviceMode::Auto => CudaBackend::try_load().ok(),
    };

    let idx_mmap = MmapFile::open(&args.index_file, false)
        .map_err(|e| format!("Error: cannot open file {}: {e}", args.index_file))?;
    let reader = CdbReader::parse(idx_mmap.as_slice())?;

    // Index-only modes (-n, -l, -s) do not require opening the FASTA database
    if args.mode_count {
        let mut out = open_output(args.out_file.as_deref())?;
        writeln!(out, "{}", reader.stats().num_records)
            .map_err(|e| format!("write error: {e}"))?;
        out.flush().map_err(|e| format!("flush error: {e}"))?;
        return Ok(());
    }
    if args.mode_list {
        let mut out = open_output(args.out_file.as_deref())?;
        reader
            .for_each_key(|k| {
                out.write_all(k)?;
                out.write_all(b"\n")
            })
            .map_err(|e| format!("write error: {e}"))?;
        out.flush().map_err(|e| format!("flush error: {e}"))?;
        return Ok(());
    }
    if args.mode_stats {
        let st = reader.stats();
        let mut out = open_output(args.out_file.as_deref())?;
        writeln!(out, "-= Indexing information: =-").map_err(|e| format!("write error: {e}"))?;
        writeln!(out, "Number of records: {:>11}", st.num_records)
            .map_err(|e| format!("write error: {e}"))?;
        writeln!(out, "Number of keys   : {:>11}", st.num_keys)
            .map_err(|e| format!("write error: {e}"))?;
        if (st.idx_flags & IDX_FLAG_MULTIKEY) != 0 {
            writeln!(out, "Index was built with \"multi-key\" option enabled.")
                .map_err(|e| format!("write error: {e}"))?;
        } else if (st.idx_flags & IDX_FLAG_SHORTCUT_ONLY) != 0 {
            writeln!(out, "Index was built with \"shortcut keys\" only.")
                .map_err(|e| format!("write error: {e}"))?;
        } else if (st.idx_flags & IDX_FLAG_FULL_AND_SHORTCUT) != 0 {
            writeln!(
                out,
                "The index was built with full keys and \"shortcut keys\"."
            )
            .map_err(|e| format!("write error: {e}"))?;
        }
        writeln!(out, "Database file: {}", st.db_name)
            .map_err(|e| format!("write error: {e}"))?;
        writeln!(out, "Database size: {} bytes", st.db_size)
            .map_err(|e| format!("write error: {e}"))?;
        out.flush().map_err(|e| format!("flush error: {e}"))?;
        return Ok(());
    }

    let db_path = resolve_db_path(args, &reader.stats().db_name)?;
    let db_mmap = MmapFile::open(&db_path, false)
        .map_err(|e| format!("Error: cannot open database file '{}': {e}", db_path.display()))?;
    let db = db_mmap.as_slice();
    let mut out = open_output(args.out_file.as_deref())?;

    // Single-key mode (-a)
    if let Some(ref raw_key) = args.single_key {
        let (key_bytes, range) = if args.range_mode {
            let (k, s, e) = parse_range_line(raw_key.as_bytes())?;
            (k, Some((s, e)))
        } else {
            (raw_key.as_bytes(), None)
        };

        let multi = args.allow_multi && !args.pos_only;
        let mut hits = Vec::new();
        if let Some(ref backend) = gpu {
            let offs = [0u64];
            let lens = [key_bytes.len() as u32];
            let gres = backend.yank_probe(
                reader.as_bytes(),
                reader.sig(),
                key_bytes,
                &offs,
                &lens,
                args.case_insensitive,
                multi,
            )?;
            let cnt = gres.counts[0] as usize;
            let h0 = gres.hit_offsets[0] as usize;
            for j in 0..cnt {
                hits.push(RecordSpan {
                    offset: gres.db_offs[h0 + j],
                    length: gres.db_lens[h0 + j],
                });
            }
        } else if multi {
            reader.lookup_all(key_bytes, args.case_insensitive, &mut hits);
        } else if let Some(sp) = reader.lookup_first(key_bytes, args.case_insensitive) {
            hits.push(sp);
        }

        if hits.is_empty() {
            if args.warn_missing {
                eprintln!(
                    "cdbyank: key \"{}\" not found in {}",
                    String::from_utf8_lossy(key_bytes),
                    args.index_file
                );
                return Err(String::new());
            }
            if args.error_on_missing {
                return Err(format!(
                    "cdbyank: key \"{}\" not found in {}",
                    String::from_utf8_lossy(key_bytes),
                    args.index_file
                ));
            }
            return Ok(());
        }
        for sp in hits {
            write_record_span(&mut out, db, sp, key_bytes, args, range, args.simd)?;
        }
        out.flush().map_err(|e| format!("flush error: {e}"))?;
        return Ok(());
    }

    // Batch stdin query mode
    let mut stdin_buf = Vec::new();
    io::stdin()
        .read_to_end(&mut stdin_buf)
        .map_err(|e| format!("failed to read stdin: {e}"))?;
    if stdin_buf.is_empty() {
        return Ok(());
    }

    let nls = scan_newlines(&stdin_buf, 0, args.simd);
    let mut raw_lines: Vec<&[u8]> = Vec::with_capacity(nls.len() + 1);
    let mut prev = 0usize;
    for &nl in &nls {
        let end = nl as usize;
        let line = trim_query_line(&stdin_buf[prev..end]);
        if !line.is_empty() {
            raw_lines.push(line);
        }
        prev = end + 1;
    }
    if prev < stdin_buf.len() {
        let line = trim_query_line(&stdin_buf[prev..]);
        if !line.is_empty() {
            raw_lines.push(line);
        }
    }
    if raw_lines.is_empty() {
        return Ok(());
    }

    let nq = raw_lines.len();
    let mut queries: Vec<&[u8]> = Vec::with_capacity(nq);
    let mut ranges: Vec<Option<(usize, usize)>> = Vec::with_capacity(if args.range_mode { nq } else { 0 });

    let multi = args.allow_multi && !args.pos_only;
    let dedup_consecutive = !args.allow_multi && !args.pos_only;

    if args.range_mode {
        let mut prev_key: Option<&[u8]> = None;
        for line in &raw_lines {
            let (k, s, e) = parse_range_line(line)?;
            if dedup_consecutive && prev_key == Some(k) {
                continue;
            }
            prev_key = Some(k);
            queries.push(k);
            ranges.push(Some((s, e)));
        }
    } else {
        let mut prev_key: Option<&[u8]> = None;
        for line in &raw_lines {
            // Take first whitespace-delimited token if extra columns exist on line
            let mut end = 0usize;
            while end < line.len() && line[end] != b' ' && line[end] != b'\t' {
                end += 1;
            }
            let k = &line[..end];
            if dedup_consecutive && prev_key == Some(k) {
                continue;
            }
            prev_key = Some(k);
            queries.push(k);
        }
    }
    let nq = queries.len();
    let mut missing_count = 0usize;

    if let Some(ref backend) = gpu {
        let base_ptr = stdin_buf.as_ptr() as usize;
        let mut q_offs = Vec::with_capacity(nq);
        let mut q_lens = Vec::with_capacity(nq);
        for q in &queries {
            q_offs.push((q.as_ptr() as usize - base_ptr) as u64);
            q_lens.push(q.len() as u32);
        }
        let gres = backend.yank_probe(
            reader.as_bytes(),
            reader.sig(),
            &stdin_buf,
            &q_offs,
            &q_lens,
            args.case_insensitive,
            multi,
        )?;
        for i in 0..nq {
            let cnt = gres.counts[i] as usize;
            if cnt == 0 {
                missing_count += 1;
                if args.warn_missing {
                    eprintln!(
                        "cdbyank: key \"{}\" not found in {}",
                        String::from_utf8_lossy(queries[i]),
                        args.index_file
                    );
                }
                continue;
            }
            let h0 = gres.hit_offsets[i] as usize;
            let rng = if args.range_mode { ranges[i] } else { None };
            for j in 0..cnt {
                let sp = RecordSpan {
                    offset: gres.db_offs[h0 + j],
                    length: gres.db_lens[h0 + j],
                };
                write_record_span(&mut out, db, sp, queries[i], args, rng, args.simd)?;
            }
        }
    } else if !multi {
        let nt = args.threads.max(1).min(32);
        let mut results: Vec<Option<RecordSpan>> = vec![None; nq];
        if nt <= 1 || nq < 1024 {
            for i in 0..nq {
                results[i] = reader.lookup_first(queries[i], args.case_insensitive);
            }
        } else {
            let chunk = (nq + nt - 1) / nt;
            let reader_ref = &reader;
            let q_ref = &queries;
            let ci = args.case_insensitive;
            std::thread::scope(|s| {
                for (t, out_slice) in results.chunks_mut(chunk).enumerate() {
                    let start = t * chunk;
                    s.spawn(move || {
                        for (j, slot) in out_slice.iter_mut().enumerate() {
                            *slot = reader_ref.lookup_first(q_ref[start + j], ci);
                        }
                    });
                }
            });
        }
        for i in 0..nq {
            match results[i] {
                None => {
                    missing_count += 1;
                    if args.warn_missing {
                        eprintln!(
                            "cdbyank: key \"{}\" not found in {}",
                            String::from_utf8_lossy(queries[i]),
                            args.index_file
                        );
                    }
                }
                Some(sp) => {
                    let rng = if args.range_mode { ranges[i] } else { None };
                    write_record_span(&mut out, db, sp, queries[i], args, rng, args.simd)?;
                }
            }
        }
    } else {
        let nt = args.threads.max(1).min(32);
        let results: Vec<Vec<RecordSpan>> = if nt <= 1 || nq < 1024 {
            queries
                .iter()
                .map(|q| {
                    let mut v = Vec::new();
                    reader.lookup_all(q, args.case_insensitive, &mut v);
                    v
                })
                .collect()
        } else {
            let chunk = (nq + nt - 1) / nt;
            let reader_ref = &reader;
            let q_ref = &queries;
            let ci = args.case_insensitive;
            let parts: Vec<Vec<Vec<RecordSpan>>> = std::thread::scope(|s| {
                let mut hs = Vec::new();
                for t in 0..nt {
                    let a = t * chunk;
                    if a >= nq {
                        break;
                    }
                    let b = (a + chunk).min(nq);
                    hs.push(s.spawn(move || {
                        let mut block = Vec::with_capacity(b - a);
                        for idx in a..b {
                            let mut v = Vec::new();
                            reader_ref.lookup_all(q_ref[idx], ci, &mut v);
                            block.push(v);
                        }
                        block
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut flat = Vec::with_capacity(nq);
            for p in parts {
                flat.extend(p);
            }
            flat
        };
        for i in 0..nq {
            if results[i].is_empty() {
                missing_count += 1;
                if args.warn_missing {
                    eprintln!(
                        "cdbyank: key \"{}\" not found in {}",
                        String::from_utf8_lossy(queries[i]),
                        args.index_file
                    );
                }
                continue;
            }
            let rng = if args.range_mode { ranges[i] } else { None };
            for &sp in &results[i] {
                write_record_span(&mut out, db, sp, queries[i], args, rng, args.simd)?;
            }
        }
    }

    out.flush().map_err(|e| format!("flush error: {e}"))?;
    if args.error_on_missing && missing_count > 0 {
        return Err(format!(
            "cdbyank: {missing_count} key(s) not found in {}",
            args.index_file
        ));
    }
    Ok(())
}
