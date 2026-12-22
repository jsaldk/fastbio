//! FASTA / FASTA.gz sequence reader into compact digital RNA representation.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use crate::alphabet::encode_rna;
use crate::gzip::decompress_gzip;

#[derive(Debug, Clone)]
pub struct Sequence {
    pub name: String,
    pub desc: String,
    /// Digital RNA sequence (0=A, 1=C, 2=G, 3=U/T, 4=N/degenerate).
    pub seq: Vec<u8>,
}

impl Sequence {
    #[inline]
    pub fn len(&self) -> usize {
        self.seq.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.seq.is_empty()
    }
}

/// Read all sequences from a FASTA or gzipped FASTA file (or stdin if path == "-").
pub fn read_fasta<P: AsRef<Path>>(path: P) -> io::Result<Vec<Sequence>> {
    let path_ref = path.as_ref();
    let raw = if path_ref.to_str() == Some("-") {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        buf
    } else {
        let mut file = BufReader::new(File::open(path_ref)?);
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;
        buf
    };

    let bytes = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        decompress_gzip(&raw[..])?
    } else {
        raw
    };

    parse_fasta_bytes(&bytes)
}

pub fn parse_fasta_bytes(bytes: &[u8]) -> io::Result<Vec<Sequence>> {
    let mut seqs = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_desc = String::new();
    let mut cur_seq: Vec<u8> = Vec::new();

    for line in bytes.split(|&b| b == b'\n') {
        let line = match line.last() {
            Some(&b'\r') => &line[..line.len() - 1],
            _ => line,
        };
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if let Some(name) = cur_name.take() {
                seqs.push(Sequence {
                    name,
                    desc: std::mem::take(&mut cur_desc),
                    seq: std::mem::take(&mut cur_seq),
                });
            }
            let header = std::str::from_utf8(&line[1..])
                .unwrap_or("")
                .trim_start();
            let mut parts = header.splitn(2, |c: char| c.is_whitespace());
            let name = parts.next().unwrap_or("").to_string();
            let desc = parts.next().unwrap_or("").trim().to_string();
            cur_name = Some(name);
            cur_desc = desc;
        } else if cur_name.is_some() {
            for &b in line {
                if let Some(sym) = encode_rna(b) {
                    cur_seq.push(sym);
                }
            }
        }
    }

    if let Some(name) = cur_name {
        seqs.push(Sequence {
            name,
            desc: cur_desc,
            seq: cur_seq,
        });
    }

    Ok(seqs)
}
