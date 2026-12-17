use anyhow::{bail, Context, Result};
use flate2::read::GzDecoder;
use half::{bf16, f16};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct PairRecord {
    pub fasta_id: String,
    pub sequence: String,
    pub smiles: String,
}

#[derive(Debug, Clone)]
pub struct FastaRecord {
    pub id: String,
    pub sequence: String,
}

/// Minimal RFC-4180 CSV line parser supporting quoted fields and escaped quotes.
pub fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    cur.push('"');
                    i += 2;
                } else {
                    in_quotes = false;
                    i += 1;
                }
            } else {
                cur.push(b as char);
                i += 1;
            }
        } else {
            match b {
                b',' => {
                    fields.push(std::mem::take(&mut cur));
                    i += 1;
                }
                b'"' if cur.is_empty() => {
                    in_quotes = true;
                    i += 1;
                }
                b'\r' | b'\n' => {
                    i += 1;
                }
                _ => {
                    cur.push(b as char);
                    i += 1;
                }
            }
        }
    }
    fields.push(cur);
    fields
}

fn open_reader(path: &Path) -> Result<Box<dyn BufRead>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    if path.extension().and_then(|s| s.to_str()) == Some("gz") {
        Ok(Box::new(BufReader::new(GzDecoder::new(file))))
    } else {
        Ok(Box::new(BufReader::new(file)))
    }
}

/// Read CataPro CSV (exact `samples/sample_inp.csv` format or BRENDA/SABIO-RK dataset CSV).
pub fn read_catapro_csv(path: &Path) -> Result<Vec<PairRecord>> {
    let mut reader = open_reader(path)?;
    let mut header_line = String::new();
    if reader.read_line(&mut header_line)? == 0 {
        bail!("empty CSV file: {}", path.display());
    }
    let cols: Vec<String> = parse_csv_line(&header_line)
        .into_iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();

    let find_col = |names: &[&str]| -> Option<usize> {
        for &n in names {
            if let Some(pos) = cols.iter().position(|c| c == n) {
                return Some(pos);
            }
        }
        None
    };

    let seq_col = find_col(&["sequence", "seq", "protein_sequence"])
        .ok_or_else(|| anyhow::anyhow!("CSV missing 'sequence' column (found {:?})", cols))?;
    let smi_col = find_col(&["smiles", "smi", "substrate_smiles"])
        .ok_or_else(|| anyhow::anyhow!("CSV missing 'smiles' column (found {:?})", cols))?;
    let id_col = find_col(&["enzyme_id", "fasta_id", "uniprotid", "id", "name"]);
    let type_col = find_col(&["type", "enzymetype"]);

    let mut records = Vec::new();
    let mut line = String::new();
    let mut row_idx = 0usize;
    while {
        line.clear();
        reader.read_line(&mut line)? > 0
    } {
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_line(&line);
        if seq_col >= fields.len() || smi_col >= fields.len() {
            bail!("row {row_idx} has {} fields, expected at least {}", fields.len(), seq_col.max(smi_col) + 1);
        }
        let seq = fields[seq_col].trim().to_string();
        let smi = fields[smi_col].trim().to_string();
        let eid = id_col
            .and_then(|c| fields.get(c))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("seq_{row_idx}"));
        let fasta_id = if let Some(tc) = type_col {
            if let Some(t) = fields.get(tc).map(|s| s.trim()).filter(|s| !s.is_empty()) {
                format!("{eid}_{t}")
            } else {
                eid
            }
        } else {
            eid
        };
        records.push(PairRecord {
            fasta_id,
            sequence: seq,
            smiles: smi,
        });
        row_idx += 1;
    }
    Ok(records)
}

/// Write exact CataPro CSV output format matching upstream `CataPro/inference/predict.py`.
pub fn write_catapro_csv(path: &Path, pairs: &[PairRecord], preds: &[[f32; 3]]) -> Result<()> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)?;
        }
    }
    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(w, ",fasta_id,smiles,pred_log10[kcat(s^-1)],pred_log10[Km(mM)],pred_log10[kcat/Km(s^-1mM^-1)]")?;
    for (i, (rec, pr)) in pairs.iter().zip(preds.iter()).enumerate() {
        let needs_quote_id = rec.fasta_id.contains(',') || rec.fasta_id.contains('"');
        let needs_quote_smi = rec.smiles.contains(',') || rec.smiles.contains('"');
        if needs_quote_id {
            write!(w, "{i},\"{}\",", rec.fasta_id.replace('"', "\"\""))?;
        } else {
            write!(w, "{i},{},", rec.fasta_id)?;
        }
        if needs_quote_smi {
            write!(w, "\"{}\",", rec.smiles.replace('"', "\"\""))?;
        } else {
            write!(w, "{},", rec.smiles)?;
        }
        writeln!(w, "{},{},{}", pr[0], pr[1], pr[2])?;
    }
    w.flush()?;
    Ok(())
}

/// Read FASTA (`.fa`, `.fasta`, `.faa`, `.fa.gz`) or CSV containing protein sequences.
pub fn read_sequences(path: &Path) -> Result<Vec<FastaRecord>> {
    let mut reader = open_reader(path)?;
    let mut content = String::new();
    reader.read_to_string(&mut content)?;
    let first_non_empty = content.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    if first_non_empty.trim_start().starts_with('>') {
        let mut records = Vec::new();
        let mut cur_id: Option<String> = None;
        let mut cur_seq = String::new();
        for line in content.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if let Some(rest) = t.strip_prefix('>') {
                if let Some(id) = cur_id.take() {
                    records.push(FastaRecord { id, sequence: std::mem::take(&mut cur_seq) });
                }
                cur_id = Some(rest.split_whitespace().next().unwrap_or("seq").to_string());
            } else {
                cur_seq.push_str(t);
            }
        }
        if let Some(id) = cur_id.take() {
            records.push(FastaRecord { id, sequence: cur_seq });
        }
        Ok(records)
    } else {
        // Treat as CSV with sequence column
        let mut lines = content.lines();
        let hdr = lines.next().unwrap_or("");
        let cols: Vec<String> = parse_csv_line(hdr).into_iter().map(|s| s.trim().to_ascii_lowercase()).collect();
        let seq_col = cols
            .iter()
            .position(|c| matches!(c.as_str(), "sequence" | "seq" | "protein_sequence"))
            .ok_or_else(|| anyhow::anyhow!("file {} is neither FASTA nor CSV with 'sequence' column", path.display()))?;
        let id_col = cols
            .iter()
            .position(|c| matches!(c.as_str(), "enzyme_id" | "fasta_id" | "uniprotid" | "id" | "name"));
        let mut out = Vec::new();
        for (idx, line) in lines.enumerate() {
            if line.trim().is_empty() { continue; }
            let fields = parse_csv_line(line);
            if seq_col >= fields.len() { continue; }
            let id = id_col
                .and_then(|c| fields.get(c))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("seq_{idx}"));
            out.push(FastaRecord { id, sequence: fields[seq_col].trim().to_string() });
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutDtype {
    F32,
    F16,
    Bf16,
}

/// Write a standard NumPy v1.0 `.npy` 2D array `[rows, cols]`.
pub fn write_npy_2d(path: &Path, data: &[f32], rows: usize, cols: usize, dtype: OutDtype) -> Result<()> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)?;
        }
    }
    let descr = match dtype {
        OutDtype::F32 => "<f4",
        OutDtype::F16 => "<f2",
        OutDtype::Bf16 => "|V2",
    };
    let mut hdr = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': ({rows}, {cols}), }}"
    );
    // Align total header (10 + hdr.len() + 1) to 64 bytes
    let preamble = 10usize;
    let total = preamble + hdr.len() + 1;
    let pad = (64 - (total % 64)) % 64;
    for _ in 0..pad {
        hdr.push(' ');
    }
    hdr.push('\n');

    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(b"\x93NUMPY")?;
    w.write_all(&[1u8, 0u8])?;
    w.write_all(&(hdr.len() as u16).to_le_bytes())?;
    w.write_all(hdr.as_bytes())?;

    match dtype {
        OutDtype::F32 => {
            w.write_all(bytemuck::cast_slice(data))?;
        }
        OutDtype::F16 => {
            let conv: Vec<u16> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            w.write_all(bytemuck::cast_slice(&conv))?;
        }
        OutDtype::Bf16 => {
            let conv: Vec<u16> = data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
            w.write_all(bytemuck::cast_slice(&conv))?;
        }
    }
    w.flush()?;
    Ok(())
}
