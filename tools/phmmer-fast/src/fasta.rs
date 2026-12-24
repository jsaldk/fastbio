/// Fast buffered FASTA reader and digital encoders for Amino (K=20) and DNA/RNA (K=4).
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

pub const AA_ORDER: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";
pub const DNA_ORDER: &[u8; 4] = b"ACGT";

#[derive(Clone, Debug)]
pub struct FastaRecord {
    pub name: String,
    pub desc: String,
    pub seq: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct FlatSeqDb {
    pub names: Vec<String>,
    pub descs: Vec<String>,
    pub seqs_flat: Vec<u8>,
    pub offsets: Vec<u64>,
    pub tag: u64,
}

impl FlatSeqDb {
    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    pub fn seq(&self, idx: usize) -> &[u8] {
        let s = self.offsets[idx] as usize;
        let e = self.offsets[idx + 1] as usize;
        &self.seqs_flat[s..e]
    }
}

#[inline]
pub fn encode_aa(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => 0,
        b'C' => 1,
        b'D' => 2,
        b'E' => 3,
        b'F' => 4,
        b'G' => 5,
        b'H' => 6,
        b'I' => 7,
        b'K' => 8,
        b'L' => 9,
        b'M' => 10,
        b'N' => 11,
        b'P' => 12,
        b'Q' => 13,
        b'R' => 14,
        b'S' => 15,
        b'T' => 16,
        b'V' => 17,
        b'W' => 18,
        b'Y' => 19,
        _ => 20,
    }
}

#[inline]
pub fn encode_dna(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' | b'U' => 3,
        _ => 4,
    }
}

pub fn revcomp_dna_encoded(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &c in seq.iter().rev() {
        let rc = match c {
            0 => 3,
            1 => 2,
            2 => 1,
            3 => 0,
            _ => 4,
        };
        out.push(rc);
    }
    out
}

pub fn decode_aa(c: u8) -> u8 {
    if (c as usize) < 20 { AA_ORDER[c as usize] } else { b'X' }
}

pub fn decode_dna(c: u8) -> u8 {
    if (c as usize) < 4 { DNA_ORDER[c as usize] } else { b'N' }
}

fn split_header(line: &str) -> (String, String) {
    let trimmed = line.trim_start_matches('>').trim();
    match trimmed.find(|c: char| c.is_ascii_whitespace()) {
        Some(pos) => (trimmed[..pos].to_string(), trimmed[pos..].trim().to_string()),
        None => (trimmed.to_string(), String::new()),
    }
}

pub fn read_fasta<P: AsRef<Path>>(path: P) -> io::Result<Vec<FastaRecord>> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(1 << 20, file);
    let mut records = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_desc = String::new();
    let mut cur_seq: Vec<u8> = Vec::new();

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('>') {
            if let Some(name) = cur_name.take() {
                records.push(FastaRecord {
                    name,
                    desc: std::mem::take(&mut cur_desc),
                    seq: std::mem::take(&mut cur_seq),
                });
            }
            let (n, d) = split_header(trimmed);
            cur_name = Some(n);
            cur_desc = d;
        } else {
            for b in trimmed.bytes() {
                if !b.is_ascii_whitespace() {
                    cur_seq.push(b.to_ascii_uppercase());
                }
            }
        }
    }
    if let Some(name) = cur_name {
        records.push(FastaRecord {
            name,
            desc: cur_desc,
            seq: cur_seq,
        });
    }
    Ok(records)
}

pub fn read_fasta_flat_aa<P: AsRef<Path>>(path: P) -> io::Result<FlatSeqDb> {
    let recs = read_fasta(path)?;
    let mut names = Vec::with_capacity(recs.len());
    let mut descs = Vec::with_capacity(recs.len());
    let total: usize = recs.iter().map(|r| r.seq.len()).sum();
    let mut seqs_flat = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(recs.len() + 1);
    offsets.push(0u64);
    let mut hash: u64 = 0xcbf29ce484222325u64;
    for r in recs {
        names.push(r.name);
        descs.push(r.desc);
        for b in r.seq {
            let e = encode_aa(b);
            seqs_flat.push(e);
            hash ^= e as u64;
            hash = hash.wrapping_mul(0x100000001b3u64);
        }
        offsets.push(seqs_flat.len() as u64);
    }
    Ok(FlatSeqDb { names, descs, seqs_flat, offsets, tag: hash | 1 })
}

pub fn read_fasta_flat_dna<P: AsRef<Path>>(path: P) -> io::Result<FlatSeqDb> {
    let recs = read_fasta(path)?;
    let mut names = Vec::with_capacity(recs.len());
    let mut descs = Vec::with_capacity(recs.len());
    let total: usize = recs.iter().map(|r| r.seq.len()).sum();
    let mut seqs_flat = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(recs.len() + 1);
    offsets.push(0u64);
    let mut hash: u64 = 0xcbf29ce484222325u64;
    for r in recs {
        names.push(r.name);
        descs.push(r.desc);
        for b in r.seq {
            let e = encode_dna(b);
            seqs_flat.push(e);
            hash ^= e as u64;
            hash = hash.wrapping_mul(0x100000001b3u64);
        }
        offsets.push(seqs_flat.len() as u64);
    }
    Ok(FlatSeqDb { names, descs, seqs_flat, offsets, tag: hash | 1 })
}
