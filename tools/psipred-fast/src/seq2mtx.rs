//! Single-sequence FASTA/EMBL/GCG/OWL to .mtx converter and multi-FASTA reader.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::alphabet::{aanum23, BLOSUM62, NCBI_CODES_26};
use crate::mtx::MtxProfile;

pub const MAX_SINGLE_SEQLEN: usize = 65536;

#[derive(Clone, Debug)]
pub struct FastaRecord {
    pub id: String,
    pub seq: Vec<u8>,
}

/// Read a single sequence file (FASTA, GCG, EMBL, OWL, or plain text),
/// matching stock `seq2mtx` parsing rules.
pub fn read_single_sequence(path: &Path) -> Result<Vec<u8>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Unable to open sequence file '{}': {e}", path.display()))?;
    parse_single_sequence_str(&raw)
}

pub fn parse_single_sequence_str(raw: &str) -> Result<Vec<u8>, String> {
    let mut lines = raw.split_inclusive('\n');
    let first = match lines.next() {
        Some(l) => l,
        None => return Err("Sequence length error!".to_string()),
    };

    #[derive(PartialEq, Eq)]
    enum Fmt {
        Unknown,
        Embl,
        Fasta,
        Owl,
        Gcg,
    }

    let fmt = if first.contains("of:") && first.contains("check:") {
        Fmt::Gcg
    } else if first.starts_with("ID   ") {
        Fmt::Embl
    } else if first.starts_with(">>")
        || (first.starts_with('>') && first.as_bytes().get(3) == Some(&b';'))
    {
        Fmt::Owl
    } else if first.starts_with('>') {
        Fmt::Fasta
    } else {
        eprintln!("WARNING: Attempting to interpret input file with unknown format");
        Fmt::Unknown
    };

    let mut cur_line: Option<&str> = match fmt {
        Fmt::Gcg => {
            let mut l = Some(first);
            while let Some(s) = l {
                if s.contains("..") {
                    break;
                }
                l = lines.next();
            }
            lines.next()
        }
        Fmt::Embl => {
            let mut l = Some(first);
            while let Some(s) = l {
                if s.starts_with(' ') {
                    break;
                }
                l = lines.next();
            }
            l
        }
        Fmt::Owl => {
            let _ = lines.next();
            lines.next()
        }
        Fmt::Fasta => lines.next(),
        Fmt::Unknown => {
            let mut l = Some(first);
            while let Some(s) = l {
                let bad = s.bytes().any(|b| b"JjOoUu<>#$%&@".contains(&b));
                if !bad {
                    break;
                }
                l = lines.next();
            }
            l
        }
    };

    let mut seq = Vec::new();
    while let Some(line) = cur_line {
        if line.starts_with("//") {
            break;
        }
        for &b in line.as_bytes() {
            if seq.len() >= MAX_SINGLE_SEQLEN {
                break;
            }
            let up = b.to_ascii_uppercase();
            if up == b'@' || (fmt == Fmt::Owl && up == b'*') {
                return validate_single_seq(seq);
            }
            if up.is_ascii_alphabetic() {
                seq.push(up);
            } else if b == b'\n' {
                break;
            }
        }
        cur_line = lines.next();
    }

    validate_single_seq(seq)
}

fn validate_single_seq(seq: Vec<u8>) -> Result<Vec<u8>, String> {
    if seq.len() < 5 || seq.len() >= MAX_SINGLE_SEQLEN {
        return Err("Sequence length error!".to_string());
    }
    Ok(seq)
}

/// Format a sequence into exact PSIPRED `.mtx` format.
pub fn format_mtx(seq: &[u8]) -> String {
    let mut out = String::with_capacity(seq.len() * 140 + 64);
    let _ = writeln!(out, "{}", seq.len());
    for &b in seq {
        out.push(b as char);
    }
    out.push_str("\n0\n0\n0\n0\n0\n0\n0\n0\n0\n0\n0\n0\n");

    let mut col_aa = [0usize; 26];
    for j in 0..26 {
        col_aa[j] = aanum23(NCBI_CODES_26[j]);
    }

    for &res in seq {
        let row = &BLOSUM62[aanum23(res)];
        for j in 0..26 {
            if NCBI_CODES_26[j] != b'X' {
                let _ = write!(out, "{}  ", (row[col_aa[j]] as i32) * 100);
            } else {
                out.push_str("-32768  ");
            }
        }
        out.push('\n');
    }
    out
}

/// Direct in-memory conversion from raw sequence to `MtxProfile` (identical to `seq2mtx | parse_mtx`).
pub fn seq_to_mtx_profile(seq: Vec<u8>) -> MtxProfile {
    let mut profile = Vec::with_capacity(seq.len());
    for &res in &seq {
        let row = &BLOSUM62[aanum23(res)];
        let mut p = [0i32; 20];
        for aa in 0..20 {
            p[aa] = (row[aa] as i32) * 100;
        }
        profile.push(p);
    }
    MtxProfile { seq, profile }
}

/// Read multi-FASTA records for batch prediction.
pub fn read_multi_fasta(path: &Path) -> Result<Vec<FastaRecord>, String> {
    let data = fs::read(path)
        .map_err(|e| format!("Unable to open FASTA file '{}': {e}", path.display()))?;
    parse_multi_fasta_bytes(&data)
}

pub fn parse_multi_fasta_bytes(data: &[u8]) -> Result<Vec<FastaRecord>, String> {
    let mut records = Vec::new();
    let mut cur_id: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut unnamed_idx = 0usize;

    for line in data.split(|&b| b == b'\n') {
        let line = if line.ends_with(b"\r") {
            &line[..line.len() - 1]
        } else {
            line
        };
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if let Some(id) = cur_id.take() {
                if !cur_seq.is_empty() {
                    records.push(FastaRecord {
                        id,
                        seq: std::mem::take(&mut cur_seq),
                    });
                }
            }
            let hdr = String::from_utf8_lossy(&line[1..]);
            let tok = hdr.split_whitespace().next().unwrap_or("");
            let id = if tok.is_empty() {
                unnamed_idx += 1;
                format!("seq_{unnamed_idx}")
            } else {
                tok.to_string()
            };
            cur_id = Some(id);
        } else {
            if cur_id.is_none() {
                unnamed_idx += 1;
                cur_id = Some(format!("seq_{unnamed_idx}"));
            }
            for &b in line {
                if b.is_ascii_alphabetic() {
                    cur_seq.push(b.to_ascii_uppercase());
                }
            }
        }
    }
    if let Some(id) = cur_id.take() {
        if !cur_seq.is_empty() {
            records.push(FastaRecord { id, seq: cur_seq });
        }
    }
    if records.is_empty() {
        return Err("No valid protein sequences found in FASTA input!".to_string());
    }
    Ok(records)
}
