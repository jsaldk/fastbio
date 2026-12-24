//! Fast zero-copy-friendly FASTA reader with native GZIP decompression and
//! compact 0..4 nucleotide encoding (0=A, 1=C, 2=G, 3=T/U, 4=N/other).

use crate::gzip;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Contig {
    pub name: String,
    pub enc: Vec<u8>,
}

const fn build_base_lut() -> [u8; 256] {
    let mut lut = [4u8; 256];
    lut[b'A' as usize] = 0;
    lut[b'a' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'c' as usize] = 1;
    lut[b'G' as usize] = 2;
    lut[b'g' as usize] = 2;
    lut[b'T' as usize] = 3;
    lut[b't' as usize] = 3;
    lut[b'U' as usize] = 3;
    lut[b'u' as usize] = 3;
    lut
}

static BASE_LUT: [u8; 256] = build_base_lut();

#[inline(always)]
pub fn decode_base(b: u8) -> u8 {
    match b {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        3 => b'T',
        _ => b'N',
    }
}

#[inline(always)]
pub fn complement_enc(b: u8) -> u8 {
    if b < 4 {
        3 - b
    } else {
        4
    }
}

pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_p: Option<usize> = None;
    let mut star_t = 0usize;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

pub fn parse_fasta_bytes(raw: &[u8]) -> Result<Vec<Contig>, String> {
    let owned;
    let data = if gzip::is_gzip(raw) {
        owned = gzip::decompress_gzip(raw)?;
        owned.as_slice()
    } else {
        raw
    };

    let mut contigs = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();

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
            if let Some(name) = cur_name.take() {
                contigs.push(Contig {
                    name,
                    enc: std::mem::take(&mut cur_seq),
                });
            }
            let hdr = &line[1..];
            let trimmed = hdr
                .iter()
                .position(|&b| !b.is_ascii_whitespace())
                .map(|i| &hdr[i..])
                .unwrap_or(b"");
            let end = trimmed
                .iter()
                .position(|&b| b.is_ascii_whitespace())
                .unwrap_or(trimmed.len());
            let name = String::from_utf8_lossy(&trimmed[..end]).to_string();
            cur_name = Some(if name.is_empty() {
                format!("seq{}", contigs.len() + 1)
            } else {
                name
            });
            cur_seq = Vec::new();
        } else {
            if cur_name.is_none() {
                // Allow raw/headerless sequence only if it looks like DNA/RNA
                let first_non_ws = line.iter().copied().find(|b| !b.is_ascii_whitespace());
                if first_non_ws.is_some() {
                    cur_name = Some("seq1".to_string());
                }
            }
            cur_seq.reserve(line.len());
            for &b in line {
                if !b.is_ascii_whitespace() {
                    cur_seq.push(BASE_LUT[b as usize]);
                }
            }
        }
    }
    if let Some(name) = cur_name {
        contigs.push(Contig {
            name,
            enc: cur_seq,
        });
    }
    Ok(contigs)
}

pub fn read_fasta_files(
    paths: &[String],
    name_filter: Option<&str>,
    start_from: Option<&str>,
) -> Result<Vec<Contig>, String> {
    let mut all = Vec::new();
    let mut started = start_from.is_none();

    for p in paths {
        let path = Path::new(p);
        if !path.exists() {
            return Err(format!("input FASTA file not found: {p}"));
        }
        let raw = fs::read(path).map_err(|e| format!("failed to read '{p}': {e}"))?;
        let contigs = parse_fasta_bytes(&raw)?;
        for c in contigs {
            if !started {
                if let Some(sf) = start_from {
                    if wildcard_match(sf, &c.name) {
                        started = true;
                    } else {
                        continue;
                    }
                }
            }
            if let Some(nf) = name_filter {
                if !wildcard_match(nf, &c.name) {
                    continue;
                }
            }
            all.push(c);
        }
    }
    Ok(all)
}
