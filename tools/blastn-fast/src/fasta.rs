//! Streaming nucleotide FASTA and FASTA.gz parser with strict fail-closed validation.

use std::fs::File;
use std::io::{self, BufReader};
use std::path::Path;

use crate::alphabet::ascii_to_nt;
use crate::gzip::read_maybe_gzip;

#[derive(Clone, Debug)]
pub struct FastaRecord {
    pub id: String,
    pub title: String,
    /// Compact nucleotide sequence: `A=0, C=1, G=2, T=3, N=4`.
    pub seq: Vec<u8>,
}

/// Read nucleotide FASTA or gzip-compressed FASTA from a path or `"-"` (stdin).
pub fn read_nucl_fasta(path_str: &str) -> Result<Vec<FastaRecord>, String> {
    let bytes = if path_str == "-" {
        read_maybe_gzip(io::stdin().lock())
            .map_err(|e| format!("Failed reading stdin: {e}"))?
    } else {
        let path = Path::new(path_str);
        let file = File::open(path).map_err(|e| format!("Cannot open '{}': {e}", path.display()))?;
        read_maybe_gzip(BufReader::new(file))
            .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?
    };
    parse_nucl_fasta_bytes(&bytes, path_str)
}

pub fn parse_nucl_fasta_bytes(bytes: &[u8], source_name: &str) -> Result<Vec<FastaRecord>, String> {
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
                if !b.is_ascii_alphabetic() && b != b'-' && b != b'*' {
                    return Err(format!(
                        "{source_name}: invalid nucleotide character '{}'",
                        b as char
                    ));
                }
                cur_seq.push(ascii_to_nt(b));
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

/// Split FASTA header into `(seqid, full_title)` matching BLAST+ conventions.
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
        let recs = parse_nucl_fasta_bytes(b">seq1 my desc\nACGT\nTGCA\n", "mem").unwrap();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].id, "seq1");
        assert_eq!(recs[0].title, "seq1 my desc");
        assert_eq!(recs[0].seq, vec![0, 1, 2, 3, 3, 2, 1, 0]);

        assert!(parse_nucl_fasta_bytes(b"ACGT\n", "bad").is_err());
        assert!(parse_nucl_fasta_bytes(b"", "empty").is_err());
        assert!(parse_nucl_fasta_bytes(b">empty_seq\n", "empty_seq").is_err());
        assert!(parse_nucl_fasta_bytes(b">badchar\nACGT123\n", "badchar").is_err());
    }
}
