//! Streaming FASTA and FASTA.gz parser for protein queries, subjects, and aligned MSAs.

use std::fs::File;
use std::io::{self, BufReader};
use std::path::Path;

use crate::alphabet::{ascii_to_aa, AA_SENTINEL};
use crate::gzip::read_maybe_gzip;

#[derive(Clone, Debug)]
pub struct FastaRecord {
    pub id: String,
    pub title: String,
    /// Compact-encoded protein sequence (`0..24`, or `AA_SENTINEL=25` for gaps in MSA mode).
    pub seq: Vec<u8>,
}

/// Parse a protein FASTA or FASTA.gz file (or stdin when path == "-").
pub fn read_protein_fasta(path: &Path) -> Result<Vec<FastaRecord>, String> {
    let bytes = if path.as_os_str() == "-" {
        read_maybe_gzip(BufReader::new(io::stdin()))
            .map_err(|e| format!("Failed reading stdin: {e}"))?
    } else {
        let file = File::open(path).map_err(|e| format!("Cannot open '{}': {e}", path.display()))?;
        read_maybe_gzip(BufReader::new(file))
            .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?
    };
    parse_fasta_bytes(&bytes, false, &path.display().to_string())
}

/// Parse an aligned protein MSA FASTA or FASTA.gz file (preserving `-` / `.` gaps as `AA_SENTINEL`).
pub fn read_msa_fasta(path: &Path) -> Result<Vec<FastaRecord>, String> {
    let file = File::open(path).map_err(|e| format!("Cannot open '{}': {e}", path.display()))?;
    let bytes = read_maybe_gzip(BufReader::new(file))
        .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
    let recs = parse_fasta_bytes(&bytes, true, &path.display().to_string())?;
    let expected_len = recs[0].seq.len();
    for r in &recs[1..] {
        if r.seq.len() != expected_len {
            return Err(format!(
                "{}: MSA sequence '{}' length {} != master alignment length {}",
                path.display(),
                r.id,
                r.seq.len(),
                expected_len
            ));
        }
    }
    Ok(recs)
}

pub fn parse_fasta_bytes(
    bytes: &[u8],
    keep_gaps: bool,
    source_name: &str,
) -> Result<Vec<FastaRecord>, String> {
    let mut records = Vec::new();
    let mut cur_id: Option<String> = None;
    let mut cur_title = String::new();
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut saw_non_ws = false;

    for raw_line in bytes.split(|&b| b == b'\n') {
        let line = if raw_line.last() == Some(&b'\r') {
            &raw_line[..raw_line.len() - 1]
        } else {
            raw_line
        };
        if line.is_empty() || line.iter().all(|b| b.is_ascii_whitespace()) {
            continue;
        }
        saw_non_ws = true;
        if line[0] == b'>' {
            if let Some(id) = cur_id.take() {
                if cur_seq.is_empty() {
                    return Err(format!("{source_name}: empty sequence for '{id}'"));
                }
                records.push(FastaRecord {
                    id,
                    title: std::mem::take(&mut cur_title),
                    seq: std::mem::take(&mut cur_seq),
                });
            }
            let header = std::str::from_utf8(&line[1..])
                .map_err(|_| format!("{source_name}: non-UTF-8 FASTA header"))?
                .trim();
            if header.is_empty() {
                return Err(format!("{source_name}: empty FASTA header"));
            }
            let (id, title) = split_fasta_header(header);
            cur_id = Some(id);
            cur_title = title;
        } else {
            if cur_id.is_none() {
                return Err(format!(
                    "{source_name}: malformed FASTA (sequence data before '>' header)"
                ));
            }
            for &b in line {
                if b.is_ascii_whitespace() {
                    continue;
                }
                if b == b'-' || b == b'.' {
                    if keep_gaps {
                        cur_seq.push(AA_SENTINEL);
                    }
                    continue;
                }
                if !b.is_ascii_alphabetic() && b != b'*' {
                    return Err(format!(
                        "{source_name}: invalid protein character '{}' in '{}'",
                        b as char,
                        cur_id.as_deref().unwrap_or("")
                    ));
                }
                cur_seq.push(ascii_to_aa(b));
            }
        }
    }

    if let Some(id) = cur_id {
        if cur_seq.is_empty() {
            return Err(format!("{source_name}: empty sequence for '{id}'"));
        }
        records.push(FastaRecord {
            id,
            title: cur_title,
            seq: cur_seq,
        });
    }

    if !saw_non_ws || records.is_empty() {
        return Err(format!("{source_name}: no FASTA sequences found"));
    }
    Ok(records)
}

/// Split FASTA header into `(qseqid/sseqid, full_title)` matching BLAST+ conventions.
pub fn split_fasta_header(header: &str) -> (String, String) {
    let id = header
        .split_ascii_whitespace()
        .next()
        .unwrap_or("")
        .to_string();
    (id, header.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_valid_and_reject_malformed() {
        let recs = parse_fasta_bytes(b">seq1 my desc\nMKTLL\nIFVAG\n", false, "mem").unwrap();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].id, "seq1");
        assert_eq!(recs[0].title, "seq1 my desc");
        assert_eq!(recs[0].seq.len(), 10);

        assert!(parse_fasta_bytes(b"MKTLL\n", false, "bad").is_err());
        assert!(parse_fasta_bytes(b"", false, "empty").is_err());
        assert!(parse_fasta_bytes(b">empty_seq\n", false, "empty_seq").is_err());
        assert!(parse_fasta_bytes(b">bad\n12345\n", false, "digits").is_err());
    }
}
