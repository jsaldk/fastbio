use crate::simd::{to_lower_in_place, to_upper_in_place, LineIter};
use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct FastaRecord {
    pub id: String,
    pub seq: Vec<u8>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SeqCase {
    Lower,
    Upper,
}

pub fn read_fasta(path: &Path, case: SeqCase) -> Result<Vec<FastaRecord>, String> {
    let data = fs::read(path)
        .map_err(|e| format!("failed to read FASTA '{}': {}", path.display(), e))?;
    parse_fasta_bytes(&data, case, &path.display().to_string())
}

pub fn parse_fasta_bytes(
    data: &[u8],
    case: SeqCase,
    label: &str,
) -> Result<Vec<FastaRecord>, String> {
    if data.is_empty() {
        return Err(format!("empty FASTA file: {}", label));
    }
    let mut records: Vec<FastaRecord> = Vec::new();
    let mut cur_id: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut saw_header = false;

    for (line_no, line) in LineIter::new(data).enumerate() {
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            saw_header = true;
            if let Some(id) = cur_id.take() {
                if cur_seq.is_empty() {
                    return Err(format!("empty sequence '{}' in FASTA '{}'", id, label));
                }
                match case {
                    SeqCase::Lower => to_lower_in_place(&mut cur_seq),
                    SeqCase::Upper => to_upper_in_place(&mut cur_seq),
                }
                records.push(FastaRecord {
                    id,
                    seq: std::mem::take(&mut cur_seq),
                });
            }
            let header = &line[1..];
            let trimmed = trim_leading_ws(header);
            let id_end = trimmed
                .iter()
                .position(|&b| b == b' ' || b == b'\t')
                .unwrap_or(trimmed.len());
            let id_bytes = &trimmed[..id_end];
            if id_bytes.is_empty() {
                return Err(format!(
                    "missing sequence identifier at line {} in FASTA '{}'",
                    line_no + 1,
                    label
                ));
            }
            let id = String::from_utf8(id_bytes.to_vec()).map_err(|_| {
                format!(
                    "non-UTF8 sequence identifier at line {} in FASTA '{}'",
                    line_no + 1,
                    label
                )
            })?;
            cur_id = Some(id);
            cur_seq.clear();
        } else {
            if !saw_header {
                return Err(format!(
                    "malformed FASTA '{}': data before first '>' header at line {}",
                    label,
                    line_no + 1
                ));
            }
            for &b in line {
                if b == b' ' || b == b'\t' {
                    continue;
                }
                if !b.is_ascii_graphic() {
                    return Err(format!(
                        "invalid byte 0x{:02x} at line {} in FASTA '{}'",
                        b,
                        line_no + 1,
                        label
                    ));
                }
                cur_seq.push(b);
            }
        }
    }

    if let Some(id) = cur_id.take() {
        if cur_seq.is_empty() {
            return Err(format!("empty sequence '{}' in FASTA '{}'", id, label));
        }
        match case {
            SeqCase::Lower => to_lower_in_place(&mut cur_seq),
            SeqCase::Upper => to_upper_in_place(&mut cur_seq),
        }
        records.push(FastaRecord { id, seq: cur_seq });
    }

    if records.is_empty() {
        return Err(format!("no FASTA records found in '{}'", label));
    }
    Ok(records)
}

#[inline]
fn trim_leading_ws(s: &[u8]) -> &[u8] {
    let start = s
        .iter()
        .position(|&b| b != b' ' && b != b'\t')
        .unwrap_or(s.len());
    &s[start..]
}
