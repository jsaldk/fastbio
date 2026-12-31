use crate::cdb::{
    read_exact_at, CdbFileReader, CdbReader, RecordSpan, IDX_FLAG_FULL_AND_SHORTCUT,
    IDX_FLAG_MULTIKEY, IDX_FLAG_SHORTCUT_ONLY,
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
const BATCH_QUERY_LIMIT: usize = 8192;

#[inline]
fn format_u64_line(val: u64, buf: &mut [u8; 24]) -> &[u8] {
    let mut i = buf.len();
    i -= 1;
    buf[i] = b'\n';
    let mut v = val;
    if v == 0 {
        i -= 1;
        buf[i] = b'0';
    } else {
        while v > 0 {
            i -= 1;
            buf[i] = b'0' + (v % 10) as u8;
            v /= 10;
        }
    }
    &buf[i..]
}

fn write_record_bytes<W: Write + ?Sized>(
    w: &mut W,
    rec: &[u8],
    offset: u64,
    key: &[u8],
    args: &YankArgs,
    range: Option<(usize, usize)>,
    simd: SimdMode,
) -> Result<(), String> {
    if args.pos_only {
        let mut line = [0u8; 24];
        let bytes = format_u64_line(offset, &mut line);
        w.write_all(bytes)
            .map_err(|e| format!("write error: {e}"))?;
        return Ok(());
    }

    if args.defline_only {
        write_query_prefix_generic(w, key, args.query_char)
            .map_err(|e| format!("write error: {e}"))?;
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
        write_query_prefix_generic(w, key, args.query_char)
            .map_err(|e| format!("write error: {e}"))?;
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

    write_query_prefix_generic(w, key, args.query_char)
        .map_err(|e| format!("write error: {e}"))?;
    w.write_all(rec).map_err(|e| format!("write error: {e}"))?;
    w.write_all(b"\n")
        .map_err(|e| format!("write error: {e}"))?;
    Ok(())
}

fn write_query_prefix_generic<W: Write + ?Sized>(
    w: &mut W,
    key: &[u8],
    qchar: Option<u8>,
) -> io::Result<()> {
    if let Some(c) = qchar {
        w.write_all(&[c])?;
        w.write_all(key)?;
        w.write_all(&[c, b'\t'])?;
    }
    Ok(())
}

fn pread_and_write_span<W: Write + ?Sized>(
    w: &mut W,
    db_file: &File,
    db_size: u64,
    rec_buf: &mut Vec<u8>,
    span: RecordSpan,
    key: &[u8],
    args: &YankArgs,
    range: Option<(usize, usize)>,
    simd: SimdMode,
) -> Result<(), String> {
    let end = span
        .offset
        .checked_add(span.length as u64)
        .ok_or_else(|| "record offset overflow".to_string())?;
    if end > db_size {
        return Err(format!(
            "record span [{}..{end}) exceeds database size {db_size}",
            span.offset
        ));
    }
    if args.pos_only {
        return write_record_bytes(w, &[], span.offset, key, args, range, simd);
    }
    let len = span.length as usize;
    if rec_buf.len() < len {
        rec_buf.resize(len, 0);
    }
    read_exact_at(db_file, &mut rec_buf[..len], span.offset)
        .map_err(|e| format!("failed to read database record: {e}"))?;
    write_record_bytes(w, &rec_buf[..len], span.offset, key, args, range, simd)
}

fn open_db_file(db_path: &Path) -> Result<(File, u64), String> {
    let f = File::open(db_path)
        .map_err(|e| format!("Error: cannot open database file '{}': {e}", db_path.display()))?;
    let meta = f
        .metadata()
        .map_err(|e| format!("Error: cannot stat database file '{}': {e}", db_path.display()))?;
    if meta.is_dir() {
        return Err(format!(
            "Error: cannot open database file '{}': path is a directory",
            db_path.display()
        ));
    }
    Ok((f, meta.len()))
}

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
        let mut line = [0u8; 24];
        let b = format_u64_line(span.offset, &mut line);
        w.write_all(b).map_err(|e| format!("write error: {e}"))?;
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

    // Fast zero-mmap path for metadata (-n, -s) and single-key (-a) CPU queries
    if gpu.is_none() && (args.mode_count || args.mode_stats || args.single_key.is_some()) {
        let file_reader = CdbFileReader::open(&args.index_file)?;
        if args.mode_count {
            let mut out = open_output(args.out_file.as_deref())?;
            writeln!(out, "{}", file_reader.stats().num_records)
                .map_err(|e| format!("write error: {e}"))?;
            out.flush().map_err(|e| format!("flush error: {e}"))?;
            return Ok(());
        }
        if args.mode_stats {
            let st = file_reader.stats();
            let mut out = open_output(args.out_file.as_deref())?;
            writeln!(out, "-= Indexing information: =-")
                .map_err(|e| format!("write error: {e}"))?;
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
        if let Some(ref raw_key) = args.single_key {
            let db_path = resolve_db_path(args, &file_reader.stats().db_name)?;
            let (db_file, db_size) = open_db_file(&db_path)?;
            let mut out = open_output(args.out_file.as_deref())?;
            let (key_bytes, range) = if args.range_mode {
                let (k, s, e) = parse_range_line(raw_key.as_bytes())?;
                (k, Some((s, e)))
            } else {
                (raw_key.as_bytes(), None)
            };
            let multi = args.allow_multi && !args.pos_only;
            let mut hits = Vec::new();
            file_reader.lookup(key_bytes, args.case_insensitive, multi, &mut hits)?;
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
            let mut rec_buf = Vec::new();
            for sp in hits {
                pread_and_write_span(
                    &mut out,
                    &db_file,
                    db_size,
                    &mut rec_buf,
                    sp,
                    key_bytes,
                    args,
                    range,
                    args.simd,
                )?;
            }
            out.flush().map_err(|e| format!("flush error: {e}"))?;
            return Ok(());
        }
    }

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

    // Fast bounded-RSS CPU streaming batch stdin path:
    // - Uses positional pread on the FASTA database for small/medium batches (<= 16,384 queries)
    //   and very large databases (> 1 GiB) to keep peak RSS O(1) vs DB size.
    // - Lazily switches to read-only mmap when streaming > 16,384 queries against a <= 1 GiB DB
    //   to eliminate per-record syscall overhead while parallelizing lookup + copy + formatting.
    if gpu.is_none() && args.single_key.is_none() {
        const LAZY_MMAP_QUERY_THRESHOLD: usize = 16_384;
        const LAZY_MMAP_MAX_DB_BYTES: u64 = 1024 * 1024 * 1024;
        const STDIN_SLAB_BYTES: usize = 512 * 1024;

        let db_path = resolve_db_path(args, &reader.stats().db_name)?;
        let (db_file, db_size) = open_db_file(&db_path)?;
        let mut db_mmap: Option<MmapFile> = None;
        let mut out = open_output(args.out_file.as_deref())?;

        let multi = args.allow_multi && !args.pos_only;
        let dedup_consecutive = !args.allow_multi && !args.pos_only;
        let nt = args.threads.clamp(1, 32);

        let stdin = io::stdin();
        let mut stdin_lock = stdin.lock();
        let mut raw_slab: Vec<u8> = vec![0u8; STDIN_SLAB_BYTES];
        let mut carry: Vec<u8> = Vec::new();
        let mut prev_key: Vec<u8> = Vec::new();
        let mut has_prev_key = false;

        let mut key_arena: Vec<u8> = Vec::with_capacity(BATCH_QUERY_LIMIT * 24);
        let mut q_spans: Vec<(usize, usize)> = Vec::with_capacity(BATCH_QUERY_LIMIT);
        let mut q_ranges: Vec<Option<(usize, usize)>> =
            Vec::with_capacity(if args.range_mode { BATCH_QUERY_LIMIT } else { 0 });

        let mut missing_count = 0usize;
        let mut rec_buf: Vec<u8> = Vec::with_capacity(64 * 1024);
        let mut hits_scratch: Vec<RecordSpan> = Vec::new();

        #[inline]
        fn emit_span_from_src<W: Write + ?Sized>(
            w: &mut W,
            db_slice: Option<&[u8]>,
            db_file: &File,
            db_size: u64,
            rec_buf: &mut Vec<u8>,
            span: RecordSpan,
            key: &[u8],
            args: &YankArgs,
            range: Option<(usize, usize)>,
            simd: SimdMode,
        ) -> Result<(), String> {
            if let Some(db) = db_slice {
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
                write_record_bytes(w, &db[off..end], span.offset, key, args, range, simd)
            } else {
                pread_and_write_span(w, db_file, db_size, rec_buf, span, key, args, range, simd)
            }
        }

        let flush_batch = |key_arena: &[u8],
                           q_spans: &[(usize, usize)],
                           q_ranges: &[Option<(usize, usize)>],
                           db_slice: Option<&[u8]>,
                           out: &mut BufWriter<Box<dyn Write>>,
                           rec_buf: &mut Vec<u8>,
                           hits_scratch: &mut Vec<RecordSpan>,
                           missing_count: &mut usize|
         -> Result<(), String> {
            let nq = q_spans.len();
            if nq == 0 {
                return Ok(());
            }

            if nt <= 1 || nq < 256 {
                if !multi {
                    let mut spans: Vec<Option<RecordSpan>> = Vec::with_capacity(nq);
                    for &(ks, ke) in q_spans {
                        spans.push(reader.lookup_first(&key_arena[ks..ke], args.case_insensitive));
                    }
                    for i in 0..nq {
                        let (ks, ke) = q_spans[i];
                        let q = &key_arena[ks..ke];
                        match spans[i] {
                            None => {
                                *missing_count += 1;
                                if args.warn_missing {
                                    eprintln!(
                                        "cdbyank: key \"{}\" not found in {}",
                                        String::from_utf8_lossy(q),
                                        args.index_file
                                    );
                                }
                            }
                            Some(sp) => {
                                let rng = if args.range_mode { q_ranges[i] } else { None };
                                emit_span_from_src(
                                    out, db_slice, &db_file, db_size, rec_buf, sp, q, args, rng,
                                    args.simd,
                                )?;
                            }
                        }
                    }
                } else {
                    for i in 0..nq {
                        let (ks, ke) = q_spans[i];
                        let q = &key_arena[ks..ke];
                        let rng = if args.range_mode { q_ranges[i] } else { None };
                        hits_scratch.clear();
                        reader.lookup_all(q, args.case_insensitive, hits_scratch);
                        if hits_scratch.is_empty() {
                            *missing_count += 1;
                            if args.warn_missing {
                                eprintln!(
                                    "cdbyank: key \"{}\" not found in {}",
                                    String::from_utf8_lossy(q),
                                    args.index_file
                                );
                            }
                        } else {
                            for &sp in hits_scratch.iter() {
                                emit_span_from_src(
                                    out, db_slice, &db_file, db_size, rec_buf, sp, q, args, rng,
                                    args.simd,
                                )?;
                            }
                        }
                    }
                }
                return Ok(());
            }

            // Multi-thread: each worker handles an ordered slice of queries:
            // lookup + read/slice + format into a local byte buffer.
            let chunk = nq.div_ceil(nt);
            let reader_ref = &reader;
            let db_ref = &db_file;
            let ci = args.case_insensitive;
            let simd = args.simd;

            struct WorkerOut {
                buf: Vec<u8>,
                missing: usize,
                warn_keys: Vec<(usize, usize)>,
            }

            let parts: Vec<Result<WorkerOut, String>> = std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(nt);
                for t in 0..nt {
                    let a = t * chunk;
                    if a >= nq {
                        break;
                    }
                    let b = (a + chunk).min(nq);
                    hs.push(s.spawn(move || -> Result<WorkerOut, String> {
                        let mut out_buf: Vec<u8> = Vec::with_capacity((b - a) * 256);
                        let mut l_rec: Vec<u8> = Vec::with_capacity(if db_slice.is_some() { 0 } else { 16 * 1024 });
                        let mut l_hits: Vec<RecordSpan> = Vec::new();
                        let mut l_missing = 0usize;
                        let mut warn_keys: Vec<(usize, usize)> = Vec::new();
                        for i in a..b {
                            let (ks, ke) = q_spans[i];
                            let q = &key_arena[ks..ke];
                            let rng = if args.range_mode { q_ranges[i] } else { None };
                            if !multi {
                                match reader_ref.lookup_first(q, ci) {
                                    None => {
                                        l_missing += 1;
                                        if args.warn_missing {
                                            warn_keys.push((ks, ke));
                                        }
                                    }
                                    Some(sp) => {
                                        emit_span_from_src(
                                            &mut out_buf,
                                            db_slice,
                                            db_ref,
                                            db_size,
                                            &mut l_rec,
                                            sp,
                                            q,
                                            args,
                                            rng,
                                            simd,
                                        )?;
                                    }
                                }
                            } else {
                                l_hits.clear();
                                reader_ref.lookup_all(q, ci, &mut l_hits);
                                if l_hits.is_empty() {
                                    l_missing += 1;
                                    if args.warn_missing {
                                        warn_keys.push((ks, ke));
                                    }
                                } else {
                                    for &sp in &l_hits {
                                        emit_span_from_src(
                                            &mut out_buf,
                                            db_slice,
                                            db_ref,
                                            db_size,
                                            &mut l_rec,
                                            sp,
                                            q,
                                            args,
                                            rng,
                                            simd,
                                        )?;
                                    }
                                }
                            }
                        }
                        Ok(WorkerOut {
                            buf: out_buf,
                            missing: l_missing,
                            warn_keys,
                        })
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });

            for r in parts {
                let wout = r?;
                *missing_count += wout.missing;
                for (ks, ke) in wout.warn_keys {
                    eprintln!(
                        "cdbyank: key \"{}\" not found in {}",
                        String::from_utf8_lossy(&key_arena[ks..ke]),
                        args.index_file
                    );
                }
                if !wout.buf.is_empty() {
                    out.write_all(&wout.buf)
                        .map_err(|e| format!("write error: {e}"))?;
                }
            }
            Ok(())
        };

        let push_query_line = |raw_line: &[u8],
                                   prev_key: &mut Vec<u8>,
                                   has_prev_key: &mut bool,
                                   key_arena: &mut Vec<u8>,
                                   q_spans: &mut Vec<(usize, usize)>,
                                   q_ranges: &mut Vec<Option<(usize, usize)>>|
         -> Result<(), String> {
            let line = trim_query_line(raw_line);
            if line.is_empty() {
                return Ok(());
            }
            if args.range_mode {
                let (k, s, e) = parse_range_line(line)?;
                if !dedup_consecutive || !*has_prev_key || prev_key.as_slice() != k {
                    if dedup_consecutive {
                        prev_key.clear();
                        prev_key.extend_from_slice(k);
                        *has_prev_key = true;
                    }
                    let ks = key_arena.len();
                    key_arena.extend_from_slice(k);
                    q_spans.push((ks, key_arena.len()));
                    q_ranges.push(Some((s, e)));
                }
            } else {
                let mut tend = 0usize;
                while tend < line.len() && line[tend] != b' ' && line[tend] != b'\t' {
                    tend += 1;
                }
                let k = &line[..tend];
                if !dedup_consecutive || !*has_prev_key || prev_key.as_slice() != k {
                    if dedup_consecutive {
                        prev_key.clear();
                        prev_key.extend_from_slice(k);
                        *has_prev_key = true;
                    }
                    let ks = key_arena.len();
                    key_arena.extend_from_slice(k);
                    q_spans.push((ks, key_arena.len()));
                }
            }
            Ok(())
        };

        let mut first_slab = true;
        let mut eof = false;
        while !eof {
            // Fill up to STDIN_SLAB_BYTES from stdin
            let mut nread = 0usize;
            while nread < STDIN_SLAB_BYTES {
                let r = stdin_lock
                    .read(&mut raw_slab[nread..STDIN_SLAB_BYTES])
                    .map_err(|e| format!("failed to read stdin: {e}"))?;
                if r == 0 {
                    eof = true;
                    break;
                }
                nread += r;
            }
            if nread == 0 && carry.is_empty() {
                break;
            }

            let used_carry = !carry.is_empty();
            let data_slice: &[u8] = if !used_carry {
                &raw_slab[..nread]
            } else {
                carry.extend_from_slice(&raw_slab[..nread]);
                &carry
            };

            let nls = scan_newlines(data_slice, 0, args.simd);
            if first_slab {
                first_slab = false;
                // Choose mmap immediately for bulk streams (> 512 KiB or > 16,384 queries)
                // against <= 1 GiB DBs; keep bounded-RSS pread for smaller batches and > 1 GiB DBs.
                if !args.pos_only
                    && db_size > 0
                    && db_size <= LAZY_MMAP_MAX_DB_BYTES
                    && (!eof || nls.len() > LAZY_MMAP_QUERY_THRESHOLD)
                {
                    if let Ok(mm) = MmapFile::open(&db_path, false) {
                        if mm.len() as u64 == db_size {
                            db_mmap = Some(mm);
                        }
                    }
                }
            }

            let db_slice = db_mmap.as_ref().map(|m| m.as_slice());
            let mut prev = 0usize;
            for &nl_u64 in &nls {
                let end = nl_u64 as usize;
                push_query_line(
                    &data_slice[prev..end],
                    &mut prev_key,
                    &mut has_prev_key,
                    &mut key_arena,
                    &mut q_spans,
                    &mut q_ranges,
                )?;
                prev = end + 1;
                if q_spans.len() >= BATCH_QUERY_LIMIT {
                    flush_batch(
                        &key_arena,
                        &q_spans,
                        &q_ranges,
                        db_slice,
                        &mut out,
                        &mut rec_buf,
                        &mut hits_scratch,
                        &mut missing_count,
                    )?;
                    key_arena.clear();
                    q_spans.clear();
                    q_ranges.clear();
                }
            }

            if eof {
                if prev < data_slice.len() {
                    push_query_line(
                        &data_slice[prev..],
                        &mut prev_key,
                        &mut has_prev_key,
                        &mut key_arena,
                        &mut q_spans,
                        &mut q_ranges,
                    )?;
                }
                carry.clear();
            } else {
                // Keep partial trailing line for next slab
                let rem_len = data_slice.len() - prev;
                if !used_carry {
                    carry.extend_from_slice(&raw_slab[prev..nread]);
                } else {
                    carry.copy_within(prev.., 0);
                    carry.truncate(rem_len);
                }
            }
        }

        let db_slice = db_mmap.as_ref().map(|m| m.as_slice());
        flush_batch(
            &key_arena,
            &q_spans,
            &q_ranges,
            db_slice,
            &mut out,
            &mut rec_buf,
            &mut hits_scratch,
            &mut missing_count,
        )?;
        out.flush().map_err(|e| format!("flush error: {e}"))?;
        if args.error_on_missing && missing_count > 0 {
            return Err(format!(
                "cdbyank: {missing_count} key(s) not found in {}",
                args.index_file
            ));
        }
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
    let est_q = nls.len() + 1;
    let mut queries: Vec<&[u8]> = Vec::with_capacity(est_q);
    let mut ranges: Vec<Option<(usize, usize)>> =
        Vec::with_capacity(if args.range_mode { est_q } else { 0 });

    let multi = args.allow_multi && !args.pos_only;
    let dedup_consecutive = !args.allow_multi && !args.pos_only;
    let mut prev_key: Option<&[u8]> = None;
    let mut prev = 0usize;

    for i in 0..=nls.len() {
        let end = if i < nls.len() {
            nls[i] as usize
        } else {
            stdin_buf.len()
        };
        if end > prev {
            let line = trim_query_line(&stdin_buf[prev..end]);
            if !line.is_empty() {
                if args.range_mode {
                    let (k, s, e) = parse_range_line(line)?;
                    if !dedup_consecutive || prev_key != Some(k) {
                        prev_key = Some(k);
                        queries.push(k);
                        ranges.push(Some((s, e)));
                    }
                } else {
                    let mut tend = 0usize;
                    while tend < line.len() && line[tend] != b' ' && line[tend] != b'\t' {
                        tend += 1;
                    }
                    let k = &line[..tend];
                    if !dedup_consecutive || prev_key != Some(k) {
                        prev_key = Some(k);
                        queries.push(k);
                    }
                }
            }
        }
        prev = end.saturating_add(1);
    }
    if queries.is_empty() {
        return Ok(());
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
        let nt = args.threads.clamp(1, 32);
        let mut results: Vec<Option<RecordSpan>> = vec![None; nq];
        if nt <= 1 || nq < 1024 {
            for i in 0..nq {
                results[i] = reader.lookup_first(queries[i], args.case_insensitive);
            }
        } else {
            let chunk = nq.div_ceil(nt);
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
        let nt = args.threads.clamp(1, 32);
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
            let chunk = nq.div_ceil(nt);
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
                        for q in q_ref.iter().take(b).skip(a) {
                            let mut v = Vec::new();
                            reader_ref.lookup_all(q, ci, &mut v);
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
