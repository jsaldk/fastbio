//! Fast I/O for FASTA MSAs, JET `.res` trace files, mutation lists, and R-compatible `write.table` outputs.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::tables::{aa_to_idx, AA, AA_PARSE_LUT, GAP_IDX, WS_IDX};

/// Parsed MSA in flat row-major layout (`n_seqs * npos` bytes, values `0..=19` for AA, `20` for gap).
pub struct Alignment {
    pub prot: String,
    pub n_seqs: usize,
    pub npos: usize,
    /// Flat row-major matrix of length `n_seqs * npos`.
    pub data: Vec<u8>,
    /// Query sequence indices (first sequence, length `npos`).
    pub wt: Vec<u8>,
}

/// Extract protein name from first FASTA header using the exact regex `[^A-Z0-9a-z]` split in `gemmeAnal.py`.
pub fn extract_prot_name(header: &str) -> String {
    let h = header.strip_prefix('>').unwrap_or(header);
    let end = h
        .bytes()
        .position(|b| !b.is_ascii_alphanumeric())
        .unwrap_or(h.len());
    h[..end].to_string()
}

/// Read FASTA MSA matching `seqinr::read.alignment(aliFile, format="fasta")` + `ali[!ali %in% aa] = "-"`.
/// Uses a streaming 1 MiB raw byte buffer and 256-byte LUT with no UTF-8 validation overhead.
pub fn read_fasta_alignment(path: &Path) -> Result<Alignment, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open alignment {}: {}", path.display(), e))?;
    let file_len = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let mut reader = BufReader::with_capacity(1 << 20, file);

    let mut prot = String::new();
    let mut data: Vec<u8> = Vec::with_capacity(file_len.max(1 << 16));
    let mut header_buf: Vec<u8> = Vec::with_capacity(256);
    let mut in_header = false;
    let mut line_start = true;
    let mut started = false;
    let mut n_seqs = 0usize;
    let mut npos = 0usize;
    let mut cur_len = 0usize;

    let finalize_header = |hdr: &[u8], prot: &mut String, started: &mut bool| {
        if !*started {
            let s = String::from_utf8_lossy(hdr);
            *prot = extract_prot_name(s.trim());
            *started = true;
        }
    };

    loop {
        let buf = reader
            .fill_buf()
            .map_err(|e| format!("I/O error reading {}: {}", path.display(), e))?;
        if buf.is_empty() {
            break;
        }
        let buf_len = buf.len();
        let mut idx = 0usize;

        while idx < buf_len {
            if in_header {
                if let Some(rel) = buf[idx..].iter().position(|&b| b == b'\n') {
                    if !started {
                        header_buf.extend_from_slice(&buf[idx..idx + rel]);
                        finalize_header(&header_buf, &mut prot, &mut started);
                        header_buf.clear();
                    }
                    in_header = false;
                    line_start = true;
                    idx += rel + 1;
                } else {
                    if !started {
                        header_buf.extend_from_slice(&buf[idx..]);
                    }
                    idx = buf_len;
                }
                continue;
            }

            if line_start {
                let b = buf[idx];
                if b == b'>' {
                    if started {
                        if n_seqs == 1 {
                            npos = cur_len;
                        } else if cur_len != npos {
                            return Err(format!(
                                "inconsistent alignment length at sequence {}: expected {}, got {}",
                                n_seqs, npos, cur_len
                            ));
                        }
                    }
                    n_seqs += 1;
                    cur_len = 0;
                    in_header = true;
                    line_start = false;
                    idx += 1;
                    continue;
                }
                if b == b'\n' || b == b'\r' || b == b' ' || b == b'\t' {
                    idx += 1;
                    continue;
                }
                if !started {
                    return Err(format!("bad FASTA format in {}: missing '>' header", path.display()));
                }
                line_start = false;
            }

            // Single-pass scan over sequence bytes using 256-byte LUT (no separate newline pre-scan).
            let seg = &buf[idx..];
            let old_len = data.len();
            data.reserve(seg.len());
            let mut written = 0usize;
            let mut consumed = seg.len();
            let mut hit_nl = false;
            unsafe {
                let dst = data.as_mut_ptr().add(old_len);
                for (k, &b) in seg.iter().enumerate() {
                    let v = *AA_PARSE_LUT.get_unchecked(b as usize);
                    if v != WS_IDX {
                        *dst.add(written) = v;
                        written += 1;
                    } else if b == b'\n' {
                        consumed = k + 1;
                        hit_nl = true;
                        break;
                    }
                }
                data.set_len(old_len + written);
            }
            cur_len += written;
            idx += consumed;
            if hit_nl {
                line_start = true;
            }
        }

        reader.consume(buf_len);
    }

    if in_header && !started {
        finalize_header(&header_buf, &mut prot, &mut started);
    }

    if !started || n_seqs == 0 {
        return Err(format!("empty FASTA alignment: {}", path.display()));
    }
    if n_seqs == 1 {
        npos = cur_len;
    } else if cur_len != npos {
        return Err(format!(
            "inconsistent alignment length at final sequence {}: expected {}, got {}",
            n_seqs, npos, cur_len
        ));
    }
    if npos == 0 {
        return Err(format!("zero-length sequences in {}", path.display()));
    }

    let wt = data[..npos].to_vec();
    for (i, &c) in wt.iter().enumerate() {
        if c == GAP_IDX {
            return Err(format!(
                "query sequence (first record) contains gap/non-standard AA at 1-based position {}",
                i + 1
            ));
        }
    }

    Ok(Alignment {
        prot,
        n_seqs,
        npos,
        data,
        wt,
    })
}

/// Read JET trace values from `<prot>_jet.res`.
/// Matches `computePred.R` lines 43-44: uses `traceMax` column if present, else `trace`.
pub fn read_jet_trace(path: &Path) -> Result<Vec<f64>, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open JET file {}: {}", path.display(), e))?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    let header_line = lines
        .next()
        .ok_or_else(|| format!("empty JET file: {}", path.display()))?
        .map_err(|e| format!("I/O error reading {}: {}", path.display(), e))?;

    let cols: Vec<&str> = header_line.split_whitespace().collect();
    let col_idx = cols
        .iter()
        .position(|&c| c == "traceMax")
        .or_else(|| cols.iter().position(|&c| c == "trace"))
        .ok_or_else(|| {
            format!(
                "neither 'traceMax' nor 'trace' column found in JET header of {}",
                path.display()
            )
        })?;

    let mut trace = Vec::new();
    for (lineno, line_res) in lines.enumerate() {
        let line = line_res
            .map_err(|e| format!("I/O error reading {}: {}", path.display(), e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if col_idx >= fields.len() {
            return Err(format!(
                "line {} in {} has only {} columns (need index {})",
                lineno + 2,
                path.display(),
                fields.len(),
                col_idx
            ));
        }
        let val: f64 = fields[col_idx].parse().map_err(|e| {
            format!(
                "failed to parse float '{}' at line {} in {}: {}",
                fields[col_idx],
                lineno + 2,
                path.display(),
                e
            )
        })?;
        trace.push(val);
    }

    Ok(trace)
}

/// Parsed mutation entry from `-m <mutFile>`.
#[derive(Clone, Debug)]
pub struct MutationSpec {
    pub raw: String,
    /// 0-based positions in query sequence.
    pub positions: Vec<usize>,
    /// Target AA indices (`0..20`).
    pub target_aas: Vec<u8>,
}

/// Parse mutation list matching `readMut` in `pred.R`.
pub fn read_mutations(path: &Path, npos: usize) -> Result<Vec<MutationSpec>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to open mutations file {}: {}", path.display(), e))?;
    let mut out = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let raw = line.split_whitespace().next().unwrap_or("");
        if raw.is_empty() {
            continue;
        }
        let mut positions = Vec::new();
        let mut target_aas = Vec::new();
        for tok in raw.split(',') {
            let t = tok.trim();
            if t.len() < 3 {
                return Err(format!(
                    "invalid mutation token '{}' on line {} of {}",
                    t,
                    lineno + 1,
                    path.display()
                ));
            }
            let pos_1based: usize = t[1..t.len() - 1].parse().map_err(|_| {
                format!(
                    "invalid position in mutation '{}' on line {} of {}",
                    t,
                    lineno + 1,
                    path.display()
                )
            })?;
            if pos_1based == 0 || pos_1based > npos {
                return Err(format!(
                    "mutation position {} out of range 1..={} in '{}' on line {}",
                    pos_1based,
                    npos,
                    t,
                    lineno + 1
                ));
            }
            let aa_byte = t.as_bytes()[t.len() - 1];
            let aa_idx = aa_to_idx(aa_byte);
            if aa_idx >= 20 {
                return Err(format!(
                    "invalid target amino acid '{}' in '{}' on line {}",
                    aa_byte as char,
                    t,
                    lineno + 1
                ));
            }
            positions.push(pos_1based - 1);
            target_aas.push(aa_idx);
        }
        out.push(MutationSpec {
            raw: raw.to_string(),
            positions,
            target_aas,
        });
    }
    Ok(out)
}

#[inline]
fn fmt_r_float<W: Write>(w: &mut W, v: f64) -> std::io::Result<()> {
    if v.is_nan() {
        w.write_all(b"NA")
    } else if v == 0.0 {
        // Avoid "-0"
        w.write_all(b"0")
    } else {
        write!(w, "{:.15}", v)
    }
}

/// Write a `20 x npos` matrix in R `write.table` format (`"V1" "V2" ...`, rows `"a"`..`"y"`).
/// Matrix layout is `mat[a * npos + j]` (row-major 20 x npos).
pub fn write_matrix_20x_npos(path: &Path, mat: &[f64], npos: usize) -> Result<(), String> {
    let file = File::create(path)
        .map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);

    for j in 1..=npos {
        if j > 1 {
            w.write_all(b" ").map_err(|e| e.to_string())?;
        }
        write!(w, "\"V{}\"", j).map_err(|e| e.to_string())?;
    }
    w.write_all(b"\n").map_err(|e| e.to_string())?;

    for a in 0..20 {
        write!(w, "\"{}\"", AA[a] as char).map_err(|e| e.to_string())?;
        let row = &mat[a * npos..(a + 1) * npos];
        for &v in row {
            w.write_all(b" ").map_err(|e| e.to_string())?;
            fmt_r_float(&mut w, v).map_err(|e| e.to_string())?;
        }
        w.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Write a named vector in R `write.table` format (`"x"` header, then `"mut" val`).
pub fn write_named_vector(
    path: &Path,
    names: &[MutationSpec],
    vals: &[f64],
) -> Result<(), String> {
    let file = File::create(path)
        .map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    let mut w = BufWriter::with_capacity(1 << 18, file);

    w.write_all(b"\"x\"\n").map_err(|e| e.to_string())?;
    for (spec, &v) in names.iter().zip(vals.iter()) {
        write!(w, "\"{}\" ", spec.raw).map_err(|e| e.to_string())?;
        fmt_r_float(&mut w, v).map_err(|e| e.to_string())?;
        w.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Write `<prot>_conservation.txt` matching `computePred.R` lines 69-70.
pub fn write_conservation_table(
    path: &Path,
    rows: &[(&str, &[f64])],
    npos: usize,
) -> Result<(), String> {
    let file = File::create(path)
        .map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    let mut w = BufWriter::with_capacity(1 << 18, file);

    for j in 1..=npos {
        if j > 1 {
            w.write_all(b" ").map_err(|e| e.to_string())?;
        }
        write!(w, "\"{}\"", j).map_err(|e| e.to_string())?;
    }
    w.write_all(b"\n").map_err(|e| e.to_string())?;

    for &(name, vals) in rows {
        write!(w, "\"{}\"", name).map_err(|e| e.to_string())?;
        for &v in vals {
            w.write_all(b" ").map_err(|e| e.to_string())?;
            fmt_r_float(&mut w, v).map_err(|e| e.to_string())?;
        }
        w.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}
