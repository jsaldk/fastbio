//! Fast FASTA / FASTA.gz parser with pre-encoded SIMD-padded alphabet arrays and genomic coord parsing.

use crate::gzip::read_file_or_stdin;
use crate::meme::Alphabet;

pub const SIMD_TAIL_PAD: usize = 64;

#[derive(Clone, Debug)]
pub struct Sequence {
    pub name: String,
    pub display_name: String,
    pub coord_offset: usize, // 0 normally, or (genomic_start - 1) if --parse-genomic-coord matched
    pub desc: String,
    pub len: usize,
    /// Uppercase ASCII letters (length == `len`), kept for matched-sequence reporting.
    pub raw_ascii: Vec<u8>,
    /// Encoded alphabet bytes (`0..alen-1`, ambig=`alen`), padded with `SIMD_TAIL_PAD` ambig bytes.
    pub encoded: Vec<u8>,
    /// Maximal runs of non-ambiguous residues (lengths), for O(runs) valid-window counting.
    pub clean_runs: Vec<usize>,
}

impl Sequence {
    /// Count number of windows of width `w` containing zero ambiguous residues.
    pub fn count_valid_windows(&self, w: usize) -> u64 {
        if w == 0 || self.len < w {
            return 0;
        }
        let mut total = 0u64;
        for &r in &self.clean_runs {
            if r >= w {
                total += (r - w + 1) as u64;
            }
        }
        total
    }

    /// Extract matched subsequence on `+` (`strand == 0`) or `-` (`strand == 1`, DNA reverse complement).
    pub fn matched_subseq(&self, pos: usize, width: usize, strand: u8) -> String {
        let slice = &self.raw_ascii[pos..pos + width];
        if strand == 0 {
            String::from_utf8_lossy(slice).into_owned()
        } else {
            let mut s = String::with_capacity(width);
            for &b in slice.iter().rev() {
                let c = match b {
                    b'A' => 'T',
                    b'C' => 'G',
                    b'G' => 'C',
                    b'T' | b'U' => 'A',
                    b'R' => 'Y',
                    b'Y' => 'R',
                    b'S' => 'S',
                    b'W' => 'W',
                    b'K' => 'M',
                    b'M' => 'K',
                    b'B' => 'V',
                    b'D' => 'H',
                    b'H' => 'D',
                    b'V' => 'B',
                    _ => b as char,
                };
                s.push(c);
            }
            s
        }
    }
}

/// Parse UCSC-style `chr:start-end` genomic coordinates (1-based inclusive).
/// Returns `(base_name, offset)` where `offset = start - 1`.
pub fn parse_genomic_coord(name: &str) -> Option<(String, usize)> {
    let colon = name.rfind(':')?;
    let base = &name[..colon];
    if base.is_empty() {
        return None;
    }
    let range = &name[colon + 1..];
    let dash = range.find('-')?;
    let start_str = &range[..dash];
    let end_str = &range[dash + 1..];
    let start: usize = start_str.parse().ok()?;
    let end: usize = end_str.parse().ok()?;
    if start == 0 || end < start {
        return None;
    }
    Some((base.to_string(), start - 1))
}

pub fn parse_fasta_file(
    path: &str,
    alpha: Alphabet,
    parse_coords: bool,
) -> Result<Vec<Sequence>, String> {
    let bytes = read_file_or_stdin(path)?;
    parse_fasta_bytes(&bytes, path, alpha, parse_coords)
}

const fn build_upper_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        lut[i] = if b >= b'a' && b <= b'z' { b - 32 } else { b };
        i += 1;
    }
    lut
}

const fn build_dna_lut() -> [u8; 256] {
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

const fn build_prot_lut() -> [u8; 256] {
    let mut lut = [20u8; 256];
    let letters = b"ACDEFGHIKLMNPQRSTVWY";
    let mut i = 0;
    while i < letters.len() {
        let u = letters[i];
        lut[u as usize] = i as u8;
        lut[(u + 32) as usize] = i as u8;
        i += 1;
    }
    lut
}

const UPPER_LUT: [u8; 256] = build_upper_lut();
const DNA_ENC_LUT: [u8; 256] = build_dna_lut();
const PROT_ENC_LUT: [u8; 256] = build_prot_lut();

pub fn parse_fasta_bytes(
    bytes: &[u8],
    label: &str,
    alpha: Alphabet,
    parse_coords: bool,
) -> Result<Vec<Sequence>, String> {
    let mut seqs: Vec<Sequence> = Vec::new();
    let ambig = alpha.len() as u8;
    let enc_lut = match alpha {
        Alphabet::Dna => &DNA_ENC_LUT,
        Alphabet::Protein => &PROT_ENC_LUT,
    };

    let mut cur_name: Option<String> = None;
    let mut cur_desc = String::new();
    let mut cur_raw: Vec<u8> = Vec::new();
    let mut cur_enc: Vec<u8> = Vec::new();
    let mut cur_runs: Vec<usize> = Vec::new();
    let mut run_len = 0usize;

    let flush = |seqs: &mut Vec<Sequence>,
                 name: String,
                 desc: String,
                 raw: &mut Vec<u8>,
                 enc: &mut Vec<u8>,
                 runs: &mut Vec<usize>,
                 run_len: &mut usize| {
        if *run_len > 0 {
            runs.push(*run_len);
            *run_len = 0;
        }
        let len = raw.len();
        enc.resize(len + SIMD_TAIL_PAD, ambig);
        let (display_name, coord_offset) = if parse_coords {
            parse_genomic_coord(&name).unwrap_or_else(|| (name.clone(), 0))
        } else {
            (name.clone(), 0)
        };
        seqs.push(Sequence {
            name,
            display_name,
            coord_offset,
            desc,
            len,
            raw_ascii: std::mem::take(raw),
            encoded: std::mem::take(enc),
            clean_runs: std::mem::take(runs),
        });
    };

    let mut saw_header = false;
    for raw_line in bytes.split(|&b| b == b'\n') {
        let mut line = raw_line;
        if let Some(&b'\r') = line.last() {
            line = &line[..line.len() - 1];
        }
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            saw_header = true;
            if let Some(prev_name) = cur_name.take() {
                flush(
                    &mut seqs,
                    prev_name,
                    std::mem::take(&mut cur_desc),
                    &mut cur_raw,
                    &mut cur_enc,
                    &mut cur_runs,
                    &mut run_len,
                );
            }
            let hdr = String::from_utf8_lossy(&line[1..]);
            let hdr = hdr.trim();
            if hdr.is_empty() {
                return Err(format!("empty FASTA header in '{label}'"));
            }
            let mut split = hdr.splitn(2, |c: char| c.is_ascii_whitespace());
            let name = split.next().unwrap().to_string();
            let desc = split.next().unwrap_or("").trim().to_string();
            cur_name = Some(name);
            cur_desc = desc;
        } else {
            if !saw_header {
                if line.iter().all(|b| b.is_ascii_whitespace()) {
                    continue;
                }
                return Err(format!(
                    "malformed FASTA file '{label}': sequence data before '>' header"
                ));
            }
            if !line.iter().any(|&b| b <= b' ') {
                let start = cur_raw.len();
                let n = line.len();
                cur_raw.resize(start + n, 0);
                cur_enc.resize(start + n, 0);
                let raw_dst = &mut cur_raw[start..start + n];
                let enc_dst = &mut cur_enc[start..start + n];
                for i in 0..n {
                    let b = line[i];
                    let c = enc_lut[b as usize];
                    raw_dst[i] = UPPER_LUT[b as usize];
                    enc_dst[i] = c;
                    if c < ambig {
                        run_len += 1;
                    } else if run_len > 0 {
                        cur_runs.push(run_len);
                        run_len = 0;
                    }
                }
            } else {
                cur_raw.reserve(line.len());
                cur_enc.reserve(line.len());
                for &b in line {
                    if b.is_ascii_whitespace() {
                        continue;
                    }
                    let u = UPPER_LUT[b as usize];
                    let c = enc_lut[b as usize];
                    cur_raw.push(u);
                    cur_enc.push(c);
                    if c < ambig {
                        run_len += 1;
                    } else if run_len > 0 {
                        cur_runs.push(run_len);
                        run_len = 0;
                    }
                }
            }
        }
    }

    if let Some(prev_name) = cur_name.take() {
        flush(
            &mut seqs,
            prev_name,
            std::mem::take(&mut cur_desc),
            &mut cur_raw,
            &mut cur_enc,
            &mut cur_runs,
            &mut run_len,
        );
    }

    if seqs.is_empty() {
        return Err(format!("no FASTA sequences found in '{label}'"));
    }
    Ok(seqs)
}

/// Build two-LUT split arrays (`seq_lo`, `seq_hi`) for 20-letter protein AVX2/AVX-512 `vpshufb`.
pub fn build_protein_split(encoded: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut lo = Vec::with_capacity(encoded.len());
    let mut hi = Vec::with_capacity(encoded.len());
    for &c in encoded {
        if c < 16 {
            lo.push(c);
            hi.push(0x80);
        } else if c <= 20 {
            lo.push(0x80);
            hi.push(c - 16);
        } else {
            lo.push(0x80);
            hi.push(0x80);
        }
    }
    (lo, hi)
}
