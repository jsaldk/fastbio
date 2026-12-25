//! BLAST+ ASN.1 checkpoint (`PssmWithParameters`) and ASCII PSSM parser -> PSIPRED `.mtx`.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::alphabet::{aanum23, BLAST_AAFREQ, BLOSUM62, NCBI_CODES_28};
use crate::seq2mtx::MAX_SINGLE_SEQLEN;

const EPSILON: f32 = 1e-6;

#[inline]
fn roundint(x: f64) -> i32 {
    (x + if x >= 0.0 { 0.5 } else { -0.5 }) as i32
}

struct TokenScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> TokenScanner<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn next_token(&mut self) -> Option<&'a str> {
        let n = self.bytes.len();
        while self.pos < n && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        if self.pos >= n {
            return None;
        }
        let start = self.pos;
        while self.pos < n && !self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        std::str::from_utf8(&self.bytes[start..self.pos]).ok()
    }

    fn find_token(&mut self, target: &str) -> Result<&'a str, String> {
        loop {
            let tok = self
                .next_token()
                .ok_or_else(|| "Cannot find token in checkpoint file!".to_string())?;
            if target.is_empty() || tok == target {
                return Ok(tok);
            }
        }
    }

    fn read_hex_seq(&mut self) -> Result<Vec<u8>, String> {
        let n = self.bytes.len();
        while self.pos < n && self.bytes[self.pos] != b'\'' {
            self.pos += 1;
        }
        if self.pos >= n {
            return Err("Bad sequence record in checkpoint file!".to_string());
        }
        self.pos += 1; // skip opening quote

        let mut seq = Vec::new();
        loop {
            if self.pos >= n {
                return Err("Bad sequence record in checkpoint file!".to_string());
            }
            let c1 = self.bytes[self.pos];
            self.pos += 1;
            if c1 == b'\'' {
                break;
            }
            if c1.is_ascii_whitespace() {
                continue;
            }
            let hi = hex_nibble(c1)
                .ok_or_else(|| "Bad sequence record in checkpoint file!".to_string())?;
            if self.pos >= n {
                return Err("Bad sequence record in checkpoint file!".to_string());
            }
            let c2 = self.bytes[self.pos];
            self.pos += 1;
            let lo = hex_nibble(c2)
                .ok_or_else(|| "Bad sequence record in checkpoint file!".to_string())?;
            let aa = (hi << 4) | lo;
            if seq.len() <= MAX_SINGLE_SEQLEN {
                seq.push(aa);
            }
        }
        Ok(seq)
    }
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(10 + b - b'A'),
        b'a'..=b'f' => Some(10 + b - b'a'),
        _ => None,
    }
}

#[inline]
fn parse_leading_f32(tok: &str) -> Result<f32, String> {
    let trimmed = tok.trim_end_matches([',', '}', '{', ';']);
    trimmed
        .parse::<f32>()
        .map_err(|_| "Unknown checkpoint file format!".to_string())
}

#[inline]
fn parse_leading_i32(tok: &str) -> Result<i32, String> {
    let trimmed = tok.trim_end_matches([',', '}', '{', ';']);
    trimmed
        .parse::<i32>()
        .map_err(|_| "Unknown checkpoint file format!".to_string())
}

/// Parse either a BLAST+ ASN.1 `PssmWithParameters` checkpoint or a BLAST+ ASCII PSSM
/// and return PSIPRED `.mtx` text.
pub fn parse_checkpoint_file(path: &Path) -> Result<String, String> {
    let data = fs::read(path)
        .map_err(|e| format!("Unable to open checkpoint file '{}': {e}", path.display()))?;
    parse_checkpoint_bytes(&data)
}

pub fn parse_checkpoint_bytes(data: &[u8]) -> Result<String, String> {
    let mut scan = TokenScanner::new(data);
    let first = scan
        .next_token()
        .ok_or_else(|| "Unknown checkpoint file format!".to_string())?;

    if first == "PssmWithParameters" {
        parse_asn1_pssm(&mut scan)
    } else if first == "Last" {
        // NCBI BLAST+ ASCII PSSM ("Last position-specific scoring matrix computed...")
        let text = std::str::from_utf8(data)
            .map_err(|_| "Invalid UTF-8 in ASCII PSSM file!".to_string())?;
        parse_ascii_pssm(text)
    } else {
        Err("Unknown checkpoint file format!".to_string())
    }
}

fn parse_asn1_pssm(scan: &mut TokenScanner<'_>) -> Result<String, String> {
    scan.find_token("numColumns")?;
    let len_tok = scan
        .next_token()
        .ok_or_else(|| "Unknown checkpoint file format!".to_string())?;
    let seqlen = parse_leading_i32(len_tok)? as usize;

    scan.find_token("ncbistdaa")?;
    let seq_codes = scan.read_hex_seq()?;
    if seq_codes.len() != seqlen {
        return Err("Mismatching sequence length in checkpoint file!".to_string());
    }
    if !(5..MAX_SINGLE_SEQLEN).contains(&seqlen) {
        return Err("Sequence length error!".to_string());
    }

    scan.find_token("freqRatios")?;
    scan.find_token("")?;

    let mut fratio = vec![[0.0f32; 28]; seqlen];
    for row in fratio.iter_mut().take(seqlen) {
        for cell in row.iter_mut() {
            scan.find_token("")?;
            let val_s = scan.find_token("")?;
            let val = parse_leading_f32(val_s)?;
            let base_s = scan.find_token("")?;
            let base = parse_leading_f32(base_s)?;
            let pow_s = scan.find_token("")?;
            let power = parse_leading_f32(pow_s)?;
            scan.find_token("")?;
            *cell = ((val as f64) * (base as f64).powf(power as f64)) as f32;
        }
    }

    scan.find_token("scores")?;
    scan.find_token("")?;
    let mut pssm = vec![[0.0f32; 28]; seqlen];
    for row in pssm.iter_mut().take(seqlen) {
        for cell in row.iter_mut() {
            let val_s = scan.find_token("")?;
            *cell = parse_leading_f32(val_s)?;
        }
    }

    let mut sxx = 0.0f64;
    let mut sxy = 0.0f64;
    for i in 0..seqlen {
        for j in 0..26 {
            if fratio[i][j] > EPSILON && BLAST_AAFREQ[j] > EPSILON {
                let x = ((fratio[i][j] / BLAST_AAFREQ[j]) as f64).ln();
                let y = pssm[i][j] as f64;
                sxx += (y * y) * x * x;
                sxy += (y * y) * x * y;
            }
        }
    }
    let scale = 100.0 * sxy / sxx;

    let mut out = String::with_capacity(seqlen * 150 + 64);
    let _ = writeln!(out, "{seqlen}");
    for &c in &seq_codes {
        let ch = if (c as usize) < 28 {
            NCBI_CODES_28[c as usize] as char
        } else {
            '*'
        };
        out.push(ch);
    }
    out.push_str("\n0\n0\n0\n0\n0\n0\n0\n0\n0\n0\n0\n0\n");

    for i in 0..seqlen {
        let seq_ch = if (seq_codes[i] as usize) < 28 {
            NCBI_CODES_28[seq_codes[i] as usize]
        } else {
            b'X'
        };
        let row_aa = aanum23(seq_ch);
        for j in 0..28 {
            if NCBI_CODES_28[j] != b'*' {
                if fratio[i][j] > EPSILON {
                    let v = roundint(scale * ((fratio[i][j] / BLAST_AAFREQ[j]) as f64).ln());
                    let _ = write!(out, "{v}  ");
                } else {
                    let v = 100 * (BLOSUM62[row_aa][aanum23(NCBI_CODES_28[j])] as i32);
                    let _ = write!(out, "{v}  ");
                }
            } else {
                out.push_str("-32768  ");
            }
        }
        out.push('\n');
    }
    Ok(out)
}

/// Support standard NCBI BLAST+ ASCII PSSM (`-out_ascii_pssm`).
/// Columns in ASCII PSSM are `A R N D C Q E G H I L K M F P S T W Y V` (first 20 integers).
fn parse_ascii_pssm(text: &str) -> Result<String, String> {
    // Map NCBI_CODES_28 index -> ASCII PSSM 20-col index (ARNDCQEGHILKMFPSTWYV)
    const COL_MAP: [Option<usize>; 28] = [
        None,     // 0 *
        Some(0),  // 1 A
        None,     // 2 *
        Some(4),  // 3 C
        Some(3),  // 4 D
        Some(6),  // 5 E
        Some(13), // 6 F
        Some(7),  // 7 G
        Some(8),  // 8 H
        Some(9),  // 9 I
        Some(11), // 10 K
        Some(10), // 11 L
        Some(12), // 12 M
        Some(2),  // 13 N
        Some(14), // 14 P
        Some(5),  // 15 Q
        Some(1),  // 16 R
        Some(15), // 17 S
        Some(16), // 18 T
        Some(19), // 19 V
        Some(17), // 20 W
        None,     // 21 X
        Some(18), // 22 Y
        None,
        None,
        None,
        None,
        None,
    ];

    let mut seq = Vec::new();
    let mut rows: Vec<[i32; 20]> = Vec::new();

    for line in text.lines() {
        let mut toks = line.split_whitespace();
        let Some(pos_tok) = toks.next() else {
            continue;
        };
        if pos_tok.parse::<usize>().is_err() {
            continue;
        }
        let Some(aa_tok) = toks.next() else {
            continue;
        };
        if aa_tok.len() != 1 || !aa_tok.as_bytes()[0].is_ascii_alphabetic() {
            continue;
        }
        let mut vals = [0i32; 20];
        let mut ok = true;
        for v in vals.iter_mut() {
            match toks.next().and_then(|s| s.parse::<i32>().ok()) {
                Some(x) => *v = x * 100,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            seq.push(aa_tok.as_bytes()[0].to_ascii_uppercase());
            rows.push(vals);
        }
    }

    if seq.len() < 5 || seq.len() >= MAX_SINGLE_SEQLEN {
        return Err("Sequence length error in ASCII PSSM!".to_string());
    }

    let mut out = String::with_capacity(seq.len() * 150 + 64);
    let _ = writeln!(out, "{}", seq.len());
    for &b in &seq {
        out.push(b as char);
    }
    out.push_str("\n0\n0\n0\n0\n0\n0\n0\n0\n0\n0\n0\n0\n");

    for (i, row) in rows.iter().enumerate() {
        let row_aa = aanum23(seq[i]);
        for j in 0..28 {
            if let Some(idx) = COL_MAP[j] {
                let _ = write!(out, "{}  ", row[idx]);
            } else if NCBI_CODES_28[j] == b'X' {
                let v = 100 * (BLOSUM62[row_aa][22] as i32);
                let _ = write!(out, "{v}  ");
            } else {
                out.push_str("-32768  ");
            }
        }
        out.push('\n');
    }
    Ok(out)
}
