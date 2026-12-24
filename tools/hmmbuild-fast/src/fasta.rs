/// Fast unaligned FASTA reader for `hmmalign`.
use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct SeqRecord {
    pub name: String,
    pub seq: Vec<u8>,
}

pub fn read_fasta(path: &Path) -> Result<Vec<SeqRecord>, String> {
    let data = fs::read_to_string(path)
        .map_err(|e| format!("failed to read sequence file '{}': {e}", path.display()))?;
    let mut out = Vec::new();
    let mut name: Option<String> = None;
    let mut seq: Vec<u8> = Vec::new();

    for raw in data.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('>') {
            if let Some(nm) = name.take() {
                out.push(SeqRecord {
                    name: nm,
                    seq: std::mem::take(&mut seq),
                });
            }
            let nm = rest.split_whitespace().next().unwrap_or("seq").to_string();
            name = Some(nm);
        } else if name.is_some() {
            for &b in line.as_bytes() {
                if !b.is_ascii_whitespace() && !matches!(b, b'-' | b'.') {
                    seq.push(b);
                }
            }
        }
    }
    if let Some(nm) = name.take() {
        out.push(SeqRecord { name: nm, seq });
    }
    if out.is_empty() {
        return Err(format!("no sequences found in '{}'", path.display()));
    }
    Ok(out)
}
