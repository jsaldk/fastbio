//! Multiple Sequence Alignment (MSA) parser & encoder.
//! Supports PSICOV `.aln` (one sequence per line), `.a3m`/`.a2m` (lowercase
//! insertion stripping), and aligned `.fa`/`.fas`/`.fasta`, plus transparent
//! `.gz` decompression.
//!
//! Alphabet encoding (21 states):
//!   0..19 = A R N D C Q E G H I L K M F P S T W Y V
//!   20    = gap (`-`) and any unknown/non-standard residue (`X`, `B`, `Z`, `J`, `O`, `U`, `*`, `.`)

use crate::gzip;

pub struct Msa {
    pub nrow: usize,
    pub ncol: usize,
    /// Row-major encoded MSA `[nrow * ncol]` with values in `0..=20`.
    pub seqs: Vec<u8>,
}

#[inline]
pub fn encode_aa(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => 0,
        b'R' => 1,
        b'N' => 2,
        b'D' => 3,
        b'C' => 4,
        b'Q' => 5,
        b'E' => 6,
        b'G' => 7,
        b'H' => 8,
        b'I' => 9,
        b'L' => 10,
        b'K' => 11,
        b'M' => 12,
        b'F' => 13,
        b'P' => 14,
        b'S' => 15,
        b'T' => 16,
        b'W' => 17,
        b'Y' => 18,
        b'V' => 19,
        _ => 20,
    }
}

fn is_a3m_hint(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let base = lower.strip_suffix(".gz").unwrap_or(&lower);
    base.ends_with(".a3m") || base.ends_with(".a2m")
}

pub fn load_msa(path: &str) -> Result<Msa, String> {
    let raw = gzip::read_maybe_gz(path)?;
    parse_msa_bytes(&raw, is_a3m_hint(path))
}

pub fn parse_msa_bytes(raw: &[u8], a3m_hint: bool) -> Result<Msa, String> {
    // Strip UTF-8 BOM if present
    let data = if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
        &raw[3..]
    } else {
        raw
    };

    // Detect FASTA/A3M/A2M by first non-empty line starting with '>'
    let mut first_nonempty: Option<&[u8]> = None;
    for line in data.split(|&b| b == b'\n') {
        let trimmed = trim_ascii(line);
        if !trimmed.is_empty() {
            first_nonempty = Some(trimmed);
            break;
        }
    }
    let first = first_nonempty.ok_or_else(|| "Empty alignment file".to_string())?;

    if first[0] == b'>' {
        parse_fasta_or_a3m(data, a3m_hint)
    } else {
        parse_psicov_aln(data)
    }
}

fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if b.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

fn parse_psicov_aln(data: &[u8]) -> Result<Msa, String> {
    let mut nrow = 0usize;
    let mut ncol = 0usize;
    let mut seqs = Vec::with_capacity(data.len());
    for (line_idx, line) in data.split(|&b| b == b'\n').enumerate() {
        let s = trim_ascii(line);
        if s.is_empty() {
            continue;
        }
        if s[0] == b'>' || s[0] == b'#' {
            return Err(format!(
                "Unexpected header character '{}' on line {} of flat .aln alignment",
                s[0] as char,
                line_idx + 1
            ));
        }
        if ncol == 0 {
            ncol = s.len();
            if ncol < 2 {
                return Err(format!(
                    "Alignment length L={} is too short (must be >= 2)",
                    ncol
                ));
            }
        } else if s.len() != ncol {
            return Err(format!(
                "Inconsistent sequence length at line {}: got {}, expected {}",
                line_idx + 1,
                s.len(),
                ncol
            ));
        }
        for &b in s {
            seqs.push(encode_aa(b));
        }
        nrow += 1;
    }
    if nrow == 0 {
        return Err("No sequences found in alignment".to_string());
    }
    Ok(Msa { nrow, ncol, seqs })
}

fn parse_fasta_or_a3m(data: &[u8], a3m_hint: bool) -> Result<Msa, String> {
    let mut raw_seqs: Vec<Vec<u8>> = Vec::new();
    let mut cur: Option<Vec<u8>> = None;
    for line in data.split(|&b| b == b'\n') {
        let s = trim_ascii(line);
        if s.is_empty() {
            continue;
        }
        if s[0] == b'>' {
            if let Some(prev) = cur.take() {
                if !prev.is_empty() {
                    raw_seqs.push(prev);
                }
            }
            cur = Some(Vec::new());
        } else {
            let buf = cur.as_mut().ok_or_else(|| {
                "Sequence data appeared before first FASTA '>' header".to_string()
            })?;
            for &b in s {
                if !b.is_ascii_whitespace() {
                    buf.push(b);
                }
            }
        }
    }
    if let Some(prev) = cur {
        if !prev.is_empty() {
            raw_seqs.push(prev);
        }
    }
    if raw_seqs.is_empty() {
        return Err("No sequences found in FASTA/A3M alignment".to_string());
    }

    // Decide whether to strip lowercase + '.' insertions (A3M/A2M) or keep all columns (aligned FASTA).
    let strip_insertions = if a3m_hint {
        true
    } else {
        let l0 = raw_seqs[0].len();
        let all_same_raw = raw_seqs.iter().all(|s| s.len() == l0);
        if all_same_raw {
            false
        } else {
            let m0 = count_match_cols(&raw_seqs[0]);
            m0 >= 2 && raw_seqs.iter().all(|s| count_match_cols(s) == m0)
        }
    };

    let ncol = if strip_insertions {
        count_match_cols(&raw_seqs[0])
    } else {
        raw_seqs[0].len()
    };
    if ncol < 2 {
        return Err(format!(
            "Alignment match length L={} is too short (must be >= 2)",
            ncol
        ));
    }

    let nrow = raw_seqs.len();
    let mut seqs = Vec::with_capacity(nrow * ncol);
    for (idx, s) in raw_seqs.iter().enumerate() {
        let start_len = seqs.len();
        if strip_insertions {
            for &b in s {
                if b.is_ascii_lowercase() || b == b'.' {
                    continue;
                }
                seqs.push(encode_aa(b));
            }
        } else {
            for &b in s {
                seqs.push(encode_aa(b));
            }
        }
        let got = seqs.len() - start_len;
        if got != ncol {
            return Err(format!(
                "Inconsistent sequence length at record {}: got {}, expected {}",
                idx + 1,
                got,
                ncol
            ));
        }
    }
    Ok(Msa { nrow, ncol, seqs })
}

#[inline]
fn count_match_cols(s: &[u8]) -> usize {
    s.iter().filter(|&&b| !b.is_ascii_lowercase() && b != b'.').count()
}
