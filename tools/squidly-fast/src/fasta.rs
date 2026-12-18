use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct FastaRecord {
    pub id: String,
    pub seq: String,
}

pub fn read_fasta(path: &Path) -> Result<Vec<FastaRecord>> {
    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.eq_ignore_ascii_case("gz"))
        .unwrap_or(false);

    let reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::new(GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };

    let mut records = Vec::new();
    let mut cur_id: Option<String> = None;
    let mut cur_seq = String::new();

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(hdr) = trimmed.strip_prefix('>') {
            if let Some(id) = cur_id.take() {
                records.push(FastaRecord {
                    id,
                    seq: std::mem::take(&mut cur_seq),
                });
            }
            // Match ESM FastaBatchedDataset: label is the first whitespace-delimited token
            let id = hdr.split_whitespace().next().unwrap_or("").to_string();
            cur_id = Some(id);
        } else {
            cur_seq.push_str(trimmed);
        }
    }
    if let Some(id) = cur_id {
        records.push(FastaRecord { id, seq: cur_seq });
    }
    Ok(records)
}
