use crate::gzip;
use std::io;

#[derive(Clone)]
pub struct SeqRecord {
    pub id: Vec<u8>,
    pub seq: Vec<u8>,
    pub qual: Option<Vec<u8>>,
}

pub fn read_records(path: &str) -> io::Result<Vec<SeqRecord>> {
    let data = gzip::read_maybe_gzip(path)?;
    parse_records(&data)
}

pub fn parse_records(data: &[u8]) -> io::Result<Vec<SeqRecord>> {
    let mut records = Vec::new();
    let n = data.len();
    let mut i = 0usize;

    while i < n && (data[i] == b'\n' || data[i] == b'\r' || data[i] == b' ' || data[i] == b'\t') {
        i += 1;
    }
    if i >= n {
        return Ok(records);
    }

    if data[i] == b'@' {
        // FASTQ
        while i < n {
            while i < n && (data[i] == b'\n' || data[i] == b'\r') {
                i += 1;
            }
            if i >= n {
                break;
            }
            if data[i] != b'@' {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "expected '@' in FASTQ"));
            }
            i += 1;
            let id_start = i;
            while i < n && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
            let id_end = i;
            let id_slice = &data[id_start..id_end];
            let id_tok = first_token(id_slice);
            skip_eol(data, &mut i);

            let seq_start = i;
            while i < n && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
            let seq = data[seq_start..i].to_vec();
            skip_eol(data, &mut i);

            // '+' line
            while i < n && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
            skip_eol(data, &mut i);

            let qual_start = i;
            while i < n && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
            let qual = data[qual_start..i].to_vec();
            skip_eol(data, &mut i);

            records.push(SeqRecord {
                id: id_tok.to_vec(),
                seq,
                qual: Some(qual),
            });
        }
    } else if data[i] == b'>' {
        // FASTA
        while i < n {
            while i < n && (data[i] == b'\n' || data[i] == b'\r') {
                i += 1;
            }
            if i >= n {
                break;
            }
            if data[i] != b'>' {
                break;
            }
            i += 1;
            let id_start = i;
            while i < n && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
            let id_tok = first_token(&data[id_start..i]);
            skip_eol(data, &mut i);

            let mut seq = Vec::with_capacity(160);
            while i < n && data[i] != b'>' {
                let line_start = i;
                while i < n && data[i] != b'\n' && data[i] != b'\r' {
                    i += 1;
                }
                if i > line_start {
                    seq.extend_from_slice(&data[line_start..i]);
                }
                skip_eol(data, &mut i);
            }
            records.push(SeqRecord {
                id: id_tok.to_vec(),
                seq,
                qual: None,
            });
        }
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unrecognized sequence format (expected FASTA '>' or FASTQ '@')",
        ));
    }

    Ok(records)
}

#[inline]
fn first_token(line: &[u8]) -> &[u8] {
    let mut end = 0usize;
    while end < line.len() && line[end] != b' ' && line[end] != b'\t' {
        end += 1;
    }
    &line[..end]
}

#[inline]
fn skip_eol(data: &[u8], i: &mut usize) {
    if *i < data.len() && data[*i] == b'\r' {
        *i += 1;
    }
    if *i < data.len() && data[*i] == b'\n' {
        *i += 1;
    }
}

pub fn format_records(records: &[SeqRecord], force_fasta: bool) -> Vec<u8> {
    let mut cap = 0usize;
    for r in records {
        cap += r.id.len() + r.seq.len() + 8;
        if !force_fasta && r.qual.is_some() {
            cap += r.seq.len() + 4;
        }
    }
    let mut out = Vec::with_capacity(cap);
    for r in records {
        if !force_fasta {
            if let Some(ref q) = r.qual {
                out.push(b'@');
                out.extend_from_slice(&r.id);
                out.push(b'\n');
                out.extend_from_slice(&r.seq);
                out.extend_from_slice(b"\n+\n");
                out.extend_from_slice(q);
                out.push(b'\n');
                continue;
            }
        }
        out.push(b'>');
        out.extend_from_slice(&r.id);
        out.push(b'\n');
        out.extend_from_slice(&r.seq);
        out.push(b'\n');
    }
    out
}

pub fn default_prefix(reads_path: &str) -> String {
    let base = reads_path
        .rsplit('/')
        .next()
        .unwrap_or(reads_path);
    let base = base
        .strip_suffix(".gz")
        .unwrap_or(base);
    for ext in [".fastq", ".fasta", ".fq", ".fa", ".ffn", ".fna"] {
        if let Some(stem) = base.strip_suffix(ext) {
            return stem.to_string();
        }
    }
    base.to_string()
}

pub fn dust_score(seq: &[u8]) -> f64 {
    if seq.len() < 3 {
        return 0.0;
    }
    let mut counts = [0u32; 64];
    let mut total_tri = 0usize;
    let mut i = 0usize;
    while i + 2 < seq.len() {
        let b0 = base_code(seq[i]);
        let b1 = base_code(seq[i + 1]);
        let b2 = base_code(seq[i + 2]);
        if b0 < 4 && b1 < 4 && b2 < 4 {
            let tri = ((b0 as usize) << 4) | ((b1 as usize) << 2) | (b2 as usize);
            counts[tri] += 1;
            total_tri += 1;
        }
        i += 1;
    }
    if total_tri <= 1 {
        return 0.0;
    }
    let mut s = 0u64;
    for &c in &counts {
        if c > 1 {
            s += (c as u64) * (c as u64 - 1) / 2;
        }
    }
    (s as f64) / ((total_tri as f64) - 1.0)
}

#[inline]
pub fn base_code(c: u8) -> u8 {
    match c & 0xDF {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' | b'U' => 3,
        _ => 4,
    }
}
