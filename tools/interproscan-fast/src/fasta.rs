use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::sha256::Sha256;

#[derive(Clone, Debug)]
pub struct SequenceRecord {
    pub index: usize,
    pub id: String,
    pub seq: Vec<u8>,
    pub sha256: String,
}

pub fn read_fasta(path: &Path) -> Result<Vec<SequenceRecord>, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open FASTA '{}': {e}", path.display()))?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    read_fasta_from_reader(reader)
}

pub fn read_fasta_from_reader<R: BufRead>(mut reader: R) -> Result<Vec<SequenceRecord>, String> {
    let mut records = Vec::new();
    let mut cur_id: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut line = String::new();
    let mut line_no = 0usize;

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("FASTA read error at line {}: {e}", line_no + 1))?;
        if n == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('>') {
            if let Some(id) = cur_id.take() {
                records.push(finish_record(records.len(), id, std::mem::take(&mut cur_seq)));
            }
            let id = rest
                .split_whitespace()
                .next()
                .ok_or_else(|| format!("empty FASTA header at line {line_no}"))?
                .to_string();
            cur_id = Some(id);
        } else {
            if cur_id.is_none() {
                return Err(format!("sequence data before FASTA header at line {line_no}"));
            }
            for b in trimmed.bytes() {
                if !b.is_ascii_whitespace() {
                    cur_seq.push(b.to_ascii_uppercase());
                }
            }
        }
    }

    if let Some(id) = cur_id.take() {
        records.push(finish_record(records.len(), id, cur_seq));
    }

    Ok(records)
}

fn finish_record(index: usize, id: String, seq: Vec<u8>) -> SequenceRecord {
    let mut h = Sha256::new();
    h.update(&seq);
    let sha256 = h.finalize_hex();
    SequenceRecord {
        index,
        id,
        seq,
        sha256,
    }
}

pub fn chunk_indices(indices: &[usize], batch_size: usize) -> Vec<&[usize]> {
    let step = batch_size.max(1);
    indices.chunks(step).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parses_multiline_duplicates_and_normalizes_case() {
        let data = ">sp|P001|SEQ1 description here\n\
                    mkkll\n\
                    AACGX\n\
                    >sp|P001|SEQ1 duplicate id\n\
                    MKKLLAACGX\n\
                    >seq2\n\
                    acdefg*\n";
        let recs = read_fasta_from_reader(Cursor::new(data.as_bytes())).unwrap();
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[0].id, "sp|P001|SEQ1");
        assert_eq!(recs[1].id, "sp|P001|SEQ1");
        assert_eq!(recs[0].seq, b"MKKLLAACGX");
        assert_eq!(recs[0].sha256, recs[1].sha256);
        assert_eq!(recs[2].seq, b"ACDEFG*");
    }

    #[test]
    fn rejects_data_without_header() {
        let err = read_fasta_from_reader(Cursor::new(b"MKKLL\n".as_slice())).unwrap_err();
        assert!(err.contains("before FASTA header"));
    }
}
