//! Fast streaming FASTA and `.fa.gz` sequence database reader.

use std::fs::File;
use std::io::{self, BufReader};

use crate::gzip::read_maybe_gzip;
use crate::matrix::{encode_dna_byte, encode_protein_byte, SeqKind};

#[derive(Clone, Debug)]
pub struct SeqMeta {
    pub id: String,
    pub desc: String,
    pub offset: u64,
    pub len: u32,
}

#[derive(Clone, Debug)]
pub struct SeqDb {
    pub kind: SeqKind,
    pub concat: Vec<u8>,
    pub offsets: Vec<u64>,
    pub lens: Vec<u32>,
    pub metas: Vec<SeqMeta>,
    pub total_residues: u64,
}

impl SeqDb {
    pub fn len(&self) -> usize {
        self.metas.len()
    }

    pub fn is_empty(&self) -> bool {
        self.metas.is_empty()
    }

    #[inline]
    pub fn seq(&self, idx: usize) -> &[u8] {
        let off = self.offsets[idx] as usize;
        let len = self.lens[idx] as usize;
        &self.concat[off..off + len]
    }
}

pub fn load_fasta(path: &str, kind: SeqKind) -> Result<SeqDb, String> {
    let raw = if path == "-" {
        read_maybe_gzip(BufReader::new(io::stdin()))?
    } else {
        let f = File::open(path).map_err(|e| format!("cannot open '{path}': {e}"))?;
        read_maybe_gzip(BufReader::new(f))?
    };
    parse_fasta_bytes(&raw, kind)
}

pub fn parse_fasta_bytes(raw: &[u8], kind: SeqKind) -> Result<SeqDb, String> {
    let mut concat = Vec::with_capacity(raw.len());
    let mut offsets = Vec::new();
    let mut lens = Vec::new();
    let mut metas = Vec::new();

    let mut cur_id = String::new();
    let mut cur_desc = String::new();
    let mut cur_start: u64 = 0;
    let mut in_seq = false;

    for line in raw.split(|&b| b == b'\n') {
        let line = match line.last() {
            Some(&b'\r') => &line[..line.len() - 1],
            _ => line,
        };
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if in_seq {
                let seq_len = (concat.len() as u64 - cur_start) as u32;
                offsets.push(cur_start);
                lens.push(seq_len);
                metas.push(SeqMeta {
                    id: std::mem::take(&mut cur_id),
                    desc: std::mem::take(&mut cur_desc),
                    offset: cur_start,
                    len: seq_len,
                });
            }
            let header = String::from_utf8_lossy(&line[1..]);
            let trimmed = header.trim();
            if let Some(sp) = trimmed.find(|c: char| c.is_ascii_whitespace()) {
                cur_id = trimmed[..sp].to_string();
                cur_desc = trimmed[sp..].trim().to_string();
            } else {
                cur_id = trimmed.to_string();
                cur_desc = String::new();
            }
            if cur_id.is_empty() {
                cur_id = format!("seq_{}", metas.len() + 1);
            }
            cur_start = concat.len() as u64;
            in_seq = true;
        } else {
            if !in_seq {
                // Allow raw headerless sequence as a single record
                cur_id = "query_1".to_string();
                cur_desc = String::new();
                cur_start = concat.len() as u64;
                in_seq = true;
            }
            match kind {
                SeqKind::Protein => {
                    for &b in line {
                        let code = encode_protein_byte(b);
                        if code != 255 {
                            concat.push(code);
                        }
                    }
                }
                SeqKind::Dna => {
                    for &b in line {
                        let code = encode_dna_byte(b);
                        if code != 255 {
                            concat.push(code);
                        }
                    }
                }
            }
        }
    }

    if in_seq {
        let seq_len = (concat.len() as u64 - cur_start) as u32;
        offsets.push(cur_start);
        lens.push(seq_len);
        metas.push(SeqMeta {
            id: cur_id,
            desc: cur_desc,
            offset: cur_start,
            len: seq_len,
        });
    }

    let total_residues = concat.len() as u64;
    Ok(SeqDb {
        kind,
        concat,
        offsets,
        lens,
        metas,
        total_residues,
    })
}
