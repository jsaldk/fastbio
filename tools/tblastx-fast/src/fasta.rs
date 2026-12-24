//! Streaming nucleotide FASTA / FASTA.gz parser (supports `-` for stdin).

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

pub fn read_nucl_fasta(path_str: &str) -> Result<Vec<FastaRecord>, String> {
    let bytes = if path_str == "-" {
        read_maybe_gzip(BufReader::new(io::stdin()))
            .map_err(|e| format!("Failed reading stdin: {e}"))?
    } else {
        let p = Path::new(path_str);
        let file = File::open(p).map_err(|e| format!("Cannot open '{}': {e}", p.display()))?;
        read_maybe_gzip(BufReader::new(file))
            .map_err(|e| format!("Failed reading '{}': {e}", p.display()))?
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

pub fn split_fasta_header(header: &str) -> (String, String) {
    let id = header
        .split_ascii_whitespace()
        .next()
        .unwrap_or("")
        .to_string();
    (id, header.to_string())
}
