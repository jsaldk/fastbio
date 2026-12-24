//! Fast FASTA reader supporting plain text, `.gz`, stdin (`-`), `query_loc`, and `lcase_masking`.

use std::fs::File;
use std::io::{self, BufReader};
use std::path::Path;

use crate::gzip::read_maybe_gzip;

#[derive(Clone, Debug)]
pub struct FastaRecord {
    pub id: String,
    pub acc: String,
    pub title: String,
    pub raw_defline: String,
    pub seq: Vec<u8>,       // uppercase ASCII bytes
    pub lcase_mask: Vec<bool>, // true if lowercase in original FASTA
}

pub fn read_fasta(path: &str, parse_deflines: bool) -> io::Result<Vec<FastaRecord>> {
    let bytes = if path == "-" {
        read_maybe_gzip(io::stdin().lock())?
    } else {
        let f = File::open(Path::new(path))?;
        read_maybe_gzip(BufReader::new(f))?
    };
    parse_fasta_bytes(&bytes, parse_deflines)
}

pub fn parse_fasta_bytes(bytes: &[u8], parse_deflines: bool) -> io::Result<Vec<FastaRecord>> {
    let mut records = Vec::new();
    let mut cur_hdr: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut cur_lcase: Vec<bool> = Vec::new();

    for raw_line in bytes.split(|&b| b == b'\n') {
        let line = match raw_line.last() {
            Some(b'\r') => &raw_line[..raw_line.len() - 1],
            _ => raw_line,
        };
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if let Some(hdr) = cur_hdr.take() {
                records.push(build_record(hdr, cur_seq, cur_lcase, parse_deflines));
                cur_seq = Vec::new();
                cur_lcase = Vec::new();
            }
            cur_hdr = Some(String::from_utf8_lossy(&line[1..]).trim().to_string());
        } else {
            if cur_hdr.is_none() {
                // Allow raw sequence without '>' header (same as NCBI BLAST+)
                cur_hdr = Some("Query_1".to_string());
            }
            for &b in line {
                if b.is_ascii_whitespace() {
                    continue;
                }
                cur_lcase.push(b.is_ascii_lowercase());
                cur_seq.push(b.to_ascii_uppercase());
            }
        }
    }
    if let Some(hdr) = cur_hdr.take() {
        records.push(build_record(hdr, cur_seq, cur_lcase, parse_deflines));
    }
    Ok(records)
}

fn build_record(
    hdr: String,
    seq: Vec<u8>,
    lcase_mask: Vec<bool>,
    parse_deflines: bool,
) -> FastaRecord {
    let mut parts = hdr.splitn(2, char::is_whitespace);
    let first = parts.next().unwrap_or("Query_1").to_string();
    let rest = parts.next().unwrap_or("").trim();
    let (id, acc) = if parse_deflines {
        parse_ncbi_defline(&first)
    } else {
        (first.clone(), extract_accession(&first))
    };
    let title = if rest.is_empty() {
        first.clone()
    } else {
        format!("{first} {rest}")
    };
    FastaRecord {
        id,
        acc,
        title,
        raw_defline: hdr,
        seq,
        lcase_mask,
    }
}

fn parse_ncbi_defline(token: &str) -> (String, String) {
    let parts: Vec<&str> = token.split('|').collect();
    if parts.len() >= 2 {
        match parts[0] {
            "lcl" | "gnl" => {
                let id = parts.last().unwrap_or(&token).to_string();
                return (id.clone(), id);
            }
            "sp" | "tr" | "ref" | "gb" | "emb" | "dbj" | "pir" | "prf" | "pdb" => {
                let acc = parts[1].to_string();
                return (token.to_string(), acc);
            }
            "gi" if parts.len() >= 4 => {
                let acc = parts[3].to_string();
                return (token.to_string(), acc);
            }
            _ => {}
        }
    }
    (token.to_string(), extract_accession(token))
}

fn extract_accession(id: &str) -> String {
    let parts: Vec<&str> = id.split('|').collect();
    if parts.len() >= 2 {
        for p in parts.iter().rev() {
            if !p.is_empty() {
                return p.split('.').next().unwrap_or(p).to_string();
            }
        }
    }
    id.split('.').next().unwrap_or(id).to_string()
}

pub fn apply_query_loc(rec: &mut FastaRecord, start_1: usize, stop_1: usize) -> Result<(), String> {
    if start_1 == 0 || stop_1 < start_1 || stop_1 > rec.seq.len() {
        return Err(format!(
            "query_loc {start_1}-{stop_1} out of range for sequence {} (len {})",
            rec.id,
            rec.seq.len()
        ));
    }
    rec.seq = rec.seq[start_1 - 1..stop_1].to_vec();
    rec.lcase_mask = rec.lcase_mask[start_1 - 1..stop_1].to_vec();
    Ok(())
}
