use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Auto,
    Pickle,
    Json,
    Tsv,
    Csv,
}

fn resolve_format(path: &Path, fmt: OutputFormat) -> OutputFormat {
    if fmt != OutputFormat::Auto {
        return fmt;
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "json" => OutputFormat::Json,
        "tsv" => OutputFormat::Tsv,
        "csv" => OutputFormat::Csv,
        _ => OutputFormat::Pickle,
    }
}

pub fn write_results(
    path: &Path,
    target_names: &[String],
    component_names: &[String],
    data: &[Vec<Vec<f64>>],
    fmt: OutputFormat,
    threads: usize,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!("Failed to create parent dir {}: {}", parent.display(), e)
            })?;
        }
    }
    let file =
        File::create(path).map_err(|e| format!("Failed to create {}: {}", path.display(), e))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);

    match resolve_format(path, fmt) {
        OutputFormat::Pickle | OutputFormat::Auto => {
            write_pickle_v2(&mut w, target_names, component_names, data)
        }
        OutputFormat::Json => write_json(&mut w, target_names, component_names, data),
        OutputFormat::Tsv => {
            write_delimited(&mut w, target_names, component_names, data, '\t', threads)
        }
        OutputFormat::Csv => {
            write_delimited(&mut w, target_names, component_names, data, ',', threads)
        }
    }
    .map_err(|e| format!("Failed to write {}: {}", path.display(), e))?;

    w.flush()
        .map_err(|e| format!("Failed to flush {}: {}", path.display(), e))
}

/// Pure-Rust Python Pickle Protocol 2 writer for `dict[str, dict[str, list[float]]]`.
/// 100% compatible with Python `pickle.load()` with zero Python/numpy dependency.
fn write_pickle_v2<W: Write>(
    w: &mut W,
    target_names: &[String],
    component_names: &[String],
    data: &[Vec<Vec<f64>>],
) -> std::io::Result<()> {
    // PROTO 2
    w.write_all(&[0x80, 0x02])?;
    // EMPTY_DICT
    w.write_all(b"}")?;

    for (ti, tname) in target_names.iter().enumerate() {
        write_pickle_unicode(w, tname)?;
        // EMPTY_DICT (inner dict)
        w.write_all(b"}")?;

        for (ci, cname) in component_names.iter().enumerate() {
            write_pickle_unicode(w, cname)?;
            // EMPTY_LIST + MARK + BINFLOAT* + APPENDS
            w.write_all(b"](")?;
            let vals = &data[ti][ci];
            let mut buf = [0u8; 9 * 64];
            for chunk in vals.chunks(64) {
                let mut pos = 0;
                for &val in chunk {
                    buf[pos] = b'G';
                    buf[pos + 1..pos + 9].copy_from_slice(&val.to_be_bytes());
                    pos += 9;
                }
                w.write_all(&buf[..pos])?;
            }
            w.write_all(b"es")?; // APPENDS, SETITEM
        }
        w.write_all(b"s")?; // SETITEM on outer dict
    }

    // STOP
    w.write_all(b".")
}

#[inline]
fn write_pickle_unicode<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    let bytes = s.as_bytes();
    w.write_all(b"X")?; // BINUNICODE (4-byte little-endian length + UTF-8 bytes)
    w.write_all(&(bytes.len() as u32).to_le_bytes())?;
    w.write_all(bytes)
}

fn write_json<W: Write>(
    w: &mut W,
    target_names: &[String],
    component_names: &[String],
    data: &[Vec<Vec<f64>>],
) -> std::io::Result<()> {
    w.write_all(b"{\n")?;
    for (ti, tname) in target_names.iter().enumerate() {
        if ti > 0 {
            w.write_all(b",\n")?;
        }
        writeln!(w, "  {:?}: {{", tname)?;
        for (ci, cname) in component_names.iter().enumerate() {
            if ci > 0 {
                w.write_all(b",\n")?;
            }
            write!(w, "    {:?}: [", cname)?;
            for (fi, &val) in data[ti][ci].iter().enumerate() {
                if fi > 0 {
                    w.write_all(b", ")?;
                }
                write!(w, "{:.15}", val)?;
            }
            w.write_all(b"]")?;
        }
        w.write_all(b"\n  }")?;
    }
    w.write_all(b"\n}\n")
}

fn format_delimited_row(
    out: &mut String,
    tname: &str,
    cname: &str,
    vals: &[f64],
    sep: char,
) {
    out.push_str(tname);
    out.push(sep);
    out.push_str(cname);
    for &val in vals {
        out.push(sep);
        let _ = write!(out, "{:.12}", val);
    }
    out.push('\n');
}

fn write_delimited<W: Write>(
    w: &mut W,
    target_names: &[String],
    component_names: &[String],
    data: &[Vec<Vec<f64>>],
    sep: char,
    threads: usize,
) -> std::io::Result<()> {
    let n_frames = data
        .first()
        .and_then(|t| t.first())
        .map(|v| v.len())
        .unwrap_or(0);
    write!(w, "target{}component", sep)?;
    for f in 0..n_frames {
        write!(w, "{}frame_{}", sep, f)?;
    }
    w.write_all(b"\n")?;

    let n_targets = target_names.len();
    let n_comp = component_names.len();
    let total_rows = n_targets * n_comp;
    let workers = threads.max(1).min(total_rows.max(1)).min(16);

    if workers <= 1 || total_rows * n_frames < 4096 {
        let mut row_buf = String::with_capacity(n_frames * 18 + 64);
        for ti in 0..n_targets {
            for ci in 0..n_comp {
                row_buf.clear();
                format_delimited_row(&mut row_buf, &target_names[ti], &component_names[ci], &data[ti][ci], sep);
                w.write_all(row_buf.as_bytes())?;
            }
        }
        return Ok(());
    }

    // Bounded-memory parallel row formatting (100% byte-identical order and formatting).
    const ROW_BATCH: usize = 64;
    let mut row_start = 0usize;
    while row_start < total_rows {
        let row_end = (row_start + ROW_BATCH).min(total_rows);
        let batch_n = row_end - row_start;
        let w_now = workers.min(batch_n);
        let mut chunks: Vec<String> = Vec::with_capacity(w_now);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(w_now);
            for wid in 0..w_now {
                let r0 = row_start + wid * batch_n / w_now;
                let r1 = row_start + (wid + 1) * batch_n / w_now;
                handles.push(s.spawn(move || {
                    let mut buf = String::with_capacity((r1 - r0) * (n_frames * 18 + 64));
                    for r in r0..r1 {
                        let ti = r / n_comp;
                        let ci = r % n_comp;
                        format_delimited_row(&mut buf, &target_names[ti], &component_names[ci], &data[ti][ci], sep);
                    }
                    buf
                }));
            }
            for h in handles {
                chunks.push(h.join().unwrap());
            }
        });
        for c in &chunks {
            w.write_all(c.as_bytes())?;
        }
        row_start = row_end;
    }
    Ok(())
}
