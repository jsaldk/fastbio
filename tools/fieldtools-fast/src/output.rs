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
    let mut w = BufWriter::with_capacity(1 << 16, file);

    match resolve_format(path, fmt) {
        OutputFormat::Pickle | OutputFormat::Auto => {
            write_pickle_v2(&mut w, target_names, component_names, data)
        }
        OutputFormat::Json => write_json(&mut w, target_names, component_names, data),
        OutputFormat::Tsv => write_delimited(&mut w, target_names, component_names, data, '\t'),
        OutputFormat::Csv => write_delimited(&mut w, target_names, component_names, data, ','),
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

fn write_delimited<W: Write>(
    w: &mut W,
    target_names: &[String],
    component_names: &[String],
    data: &[Vec<Vec<f64>>],
    sep: char,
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
    for (ti, tname) in target_names.iter().enumerate() {
        for (ci, cname) in component_names.iter().enumerate() {
            write!(w, "{}{}{}", tname, sep, cname)?;
            for &val in &data[ti][ci] {
                write!(w, "{}{:.12}", sep, val)?;
            }
            w.write_all(b"\n")?;
        }
    }
    Ok(())
}
