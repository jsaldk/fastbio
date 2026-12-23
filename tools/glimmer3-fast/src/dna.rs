//! DNA sequence utilities, fast FASTA I/O, genetic code tables, and ignore regions.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

use memchr::memchr;

use crate::simd::encode_dna_and_count_gc;

#[derive(Clone, Debug)]
pub struct FastaRecord {
    pub id: String,
    pub header: String,
    pub seq: Vec<u8>, // lowercase ASCII
}

/// Fast streaming FASTA reader supporting file paths or `-` for stdin.
pub fn read_fasta<P: AsRef<Path>>(path: P) -> io::Result<Vec<FastaRecord>> {
    let p = path.as_ref();
    if p == Path::new("-") {
        let stdin = io::stdin();
        read_fasta_from_reader(stdin.lock())
    } else {
        let f = File::open(p)?;
        read_fasta_from_reader(f)
    }
}

pub fn read_fasta_from_reader<R: Read>(mut reader: R) -> io::Result<Vec<FastaRecord>> {
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw)?;
    parse_fasta_bytes(&raw)
}

pub fn parse_fasta_bytes(raw: &[u8]) -> io::Result<Vec<FastaRecord>> {
    let mut records = Vec::new();
    let mut i = 0usize;
    let n = raw.len();

    // Skip leading whitespace.
    while i < n && raw[i].is_ascii_whitespace() {
        i += 1;
    }
    if i == n {
        return Ok(records);
    }

    // Support headerless raw DNA only if it does not start with '>'? Glimmer requires FASTA '>'.
    if raw[i] != b'>' {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid FASTA file: missing '>' header",
        ));
    }

    while i < n {
        if raw[i] != b'>' {
            i += 1;
            continue;
        }
        let hdr_start = i + 1;
        let nl = memchr(b'\n', &raw[hdr_start..])
            .map(|off| hdr_start + off)
            .unwrap_or(n);
        let mut hdr_end = nl;
        if hdr_end > hdr_start && raw[hdr_end - 1] == b'\r' {
            hdr_end -= 1;
        }
        let header = String::from_utf8_lossy(&raw[hdr_start..hdr_end])
            .trim()
            .to_string();
        let id = header
            .split_ascii_whitespace()
            .next()
            .unwrap_or("")
            .to_string();

        let seq_start = if nl < n { nl + 1 } else { n };
        // Find next '>' at start of a line.
        let mut next_hdr = n;
        let mut scan = seq_start;
        while scan < n {
            if raw[scan] == b'>' && (scan == 0 || raw[scan - 1] == b'\n') {
                next_hdr = scan;
                break;
            }
            match memchr(b'>', &raw[scan + 1..]) {
                Some(off) => scan = scan + 1 + off,
                None => break,
            }
        }

        let chunk = &raw[seq_start..next_hdr];
        let mut seq = Vec::with_capacity(chunk.len());
        let mut pos = 0usize;
        while pos < chunk.len() {
            let line_end = memchr(b'\n', &chunk[pos..])
                .map(|o| pos + o)
                .unwrap_or(chunk.len());
            for &b in &chunk[pos..line_end] {
                if !b.is_ascii_whitespace() {
                    seq.push(b.to_ascii_lowercase());
                }
            }
            pos = if line_end < chunk.len() {
                line_end + 1
            } else {
                chunk.len()
            };
        }

        records.push(FastaRecord { id, header, seq });
        i = next_hdr;
    }

    Ok(records)
}

/// Encoded sequence (2-bit `0=A, 1=C, 2=G, 3=T`) with optional circular wrap padding.
#[derive(Clone, Debug)]
pub struct EncodedSeq {
    pub len: usize,
    /// Length `len + wrap_pad` (when circular, first `wrap_pad` bases are duplicated at the end).
    pub bases: Vec<u8>,
}

impl EncodedSeq {
    pub fn from_ascii(seq: &[u8], wrap_pad: usize) -> Self {
        let len = seq.len();
        let pad = if len > 0 { wrap_pad.min(len + 64) } else { 0 };
        let mut bases = vec![0u8; len + pad];
        let _gc_count = encode_dna_and_count_gc(seq, &mut bases[..len]);
        if len > 0 && pad > 0 {
            for i in 0..pad {
                bases[len + i] = bases[i % len];
            }
        }
        Self { len, bases }
    }
}

/// Encode a 3-base codon string into a 6-bit integer `0..64`.
pub fn parse_codon_6bit(s: &str) -> Result<u8, String> {
    let b = s.trim().as_bytes();
    if b.len() != 3 {
        return Err(format!("Invalid codon {:?}: expected length 3", s));
    }
    let mut v = 0u8;
    for &ch in b {
        let code = match ch | 0x20 {
            b'a' => 0u8,
            b'c' => 1u8,
            b'g' => 2u8,
            b't' | b'u' => 3u8,
            _ => return Err(format!("Invalid base {:?} in codon {:?}", ch as char, s)),
        };
        v = (v << 2) | code;
    }
    Ok(v)
}

/// Reverse-complement a 6-bit codon value `(b0<<4)|(b1<<2)|b2`.
#[inline]
pub const fn revcomp_codon_6bit(c: u8) -> u8 {
    let b0 = (c >> 4) & 3;
    let b1 = (c >> 2) & 3;
    let b2 = c & 3;
    ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0)
}

/// Convert a 6-bit codon back to 3 lowercase ASCII chars.
pub fn codon_6bit_to_string(c: u8) -> String {
    const MAP: [char; 4] = ['a', 'c', 'g', 't'];
    let mut s = String::with_capacity(3);
    s.push(MAP[((c >> 4) & 3) as usize]);
    s.push(MAP[((c >> 2) & 3) as usize]);
    s.push(MAP[(c & 3) as usize]);
    s
}

/// Parse a comma-separated codon list like `atg,gtg,ttg`.
pub fn parse_codon_list(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        out.push(parse_codon_6bit(t)?);
    }
    if out.is_empty() {
        return Err("Empty codon list".to_string());
    }
    Ok(out)
}

/// Build forward and reverse 64-bit codon masks from a list of 6-bit codons.
pub fn codons_to_masks(codons: &[u8]) -> (u64, u64) {
    let mut fwd = 0u64;
    let mut rev = 0u64;
    for &c in codons {
        fwd |= 1u64 << c;
        rev |= 1u64 << revcomp_codon_6bit(c);
    }
    (fwd, rev)
}

/// Standard bacterial default start codons: atg, gtg, ttg.
pub fn default_start_codons() -> Vec<u8> {
    vec![
        parse_codon_6bit("atg").unwrap(),
        parse_codon_6bit("gtg").unwrap(),
        parse_codon_6bit("ttg").unwrap(),
    ]
}

/// Stop codons for GenBank translation table `trans_table` (default 11 = Bacterial).
pub fn stop_codons_for_table(trans_table: u32) -> Result<Vec<u8>, String> {
    let list: &[&str] = match trans_table {
        1 | 11 => &["taa", "tag", "tga"],
        2 => &["taa", "tag", "aga", "agg"],
        3 | 4 | 5 | 9 | 13 | 14 | 21 | 24 | 25 => &["taa", "tag"],
        6 | 15 => &["tga"],
        10 => &["taa", "tag"],
        12 => &["taa", "tag", "tga"],
        16 => &["taa", "tga"],
        22 => &["tca", "taa", "tga"],
        23 => &["tta", "taa", "tag", "tga"],
        _ => {
            return Err(format!(
                "Unsupported GenBank translation table: {}",
                trans_table
            ))
        }
    };
    list.iter().map(|s| parse_codon_6bit(s)).collect()
}

/// Standard genetic code 6-bit codon -> amino acid index `0..20` in alphabetical order
/// `A,C,D,E,F,G,H,I,K,L,M,N,P,Q,R,S,T,V,W,Y`, or `255` for stop.
/// Index order: A=0, C=1, G=2, T=3 => `(b0<<4)|(b1<<2)|b2`.
pub const CODON_TO_AA: [u8; 64] = {
    // Alphabetical AA indices:
    // A=0, C=1, D=2, E=3, F=4, G=5, H=6, I=7, K=8, L=9,
    // M=10, N=11, P=12, Q=13, R=14, S=15, T=16, V=17, W=18, Y=19, *=255
    const A: u8 = 0;
    const C: u8 = 1;
    const D: u8 = 2;
    const E: u8 = 3;
    const F: u8 = 4;
    const G: u8 = 5;
    const H: u8 = 6;
    const I: u8 = 7;
    const K: u8 = 8;
    const L: u8 = 9;
    const M: u8 = 10;
    const N: u8 = 11;
    const P: u8 = 12;
    const Q: u8 = 13;
    const R: u8 = 14;
    const S: u8 = 15;
    const T: u8 = 16;
    const V: u8 = 17;
    const W: u8 = 18;
    const Y: u8 = 19;
    const X: u8 = 255;
    [
        // AA* (0..4): AAA=K, AAC=N, AAG=K, AAT=N
        K, N, K, N,
        // AC* (4..8): ACA=T, ACC=T, ACG=T, ACT=T
        T, T, T, T,
        // AG* (8..12): AGA=R, AGC=S, AGG=R, AGT=S
        R, S, R, S,
        // AT* (12..16): ATA=I, ATC=I, ATG=M, ATT=I
        I, I, M, I,
        // CA* (16..20): CAA=Q, CAC=H, CAG=Q, CAT=H
        Q, H, Q, H,
        // CC* (20..24): CCA=P, CCC=P, CCG=P, CCT=P
        P, P, P, P,
        // CG* (24..28): CGA=R, CGC=R, CGG=R, CGT=R
        R, R, R, R,
        // CT* (28..32): CTA=L, CTC=L, CTG=L, CTT=L
        L, L, L, L,
        // GA* (32..36): GAA=E, GAC=D, GAG=E, GAT=D
        E, D, E, D,
        // GC* (36..40): GCA=A, GCC=A, GCG=A, GCT=A
        A, A, A, A,
        // GG* (40..44): GGA=G, GGC=G, GGG=G, GGT=G
        G, G, G, G,
        // GT* (44..48): GTA=V, GTC=V, GTG=V, GTT=V
        V, V, V, V,
        // TA* (48..52): TAA=*, TAC=Y, TAG=*, TAT=Y
        X, Y, X, Y,
        // TC* (52..56): TCA=S, TCC=S, TCG=S, TCT=S
        S, S, S, S,
        // TG* (56..60): TGA=*, TGC=C, TGG=W, TGT=C
        X, C, W, C,
        // TT* (60..64): TTA=L, TTC=F, TTG=L, TTT=F
        L, F, L, F,
    ]
};

/// Excluded genomic region (1-based inclusive `[lo, hi]`).
#[derive(Clone, Copy, Debug)]
pub struct IgnoreRegion {
    pub lo: usize,
    pub hi: usize,
}

/// Parse a Glimmer3 `-i` ignore regions file (`<start> <stop> [comment]`).
pub fn read_ignore_regions<P: AsRef<Path>>(path: P) -> io::Result<Vec<IgnoreRegion>> {
    let f = File::open(path)?;
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut it = trimmed.split_ascii_whitespace();
        let a = it.next().and_then(|s| s.parse::<usize>().ok());
        let b = it.next().and_then(|s| s.parse::<usize>().ok());
        if let (Some(u), Some(v)) = (a, b) {
            let (lo, hi) = if u <= v { (u, v) } else { (v, u) };
            out.push(IgnoreRegion { lo, hi });
        }
    }
    out.sort_unstable_by_key(|r| (r.lo, r.hi));
    Ok(out)
}

/// Check if a 1-based inclusive interval `[a, b]` (possibly circular if `wrap` is true)
/// intersects any excluded region.
pub fn intersects_ignore(
    lo_1based: usize,
    hi_1based: usize,
    seq_len: usize,
    wraps: bool,
    regions: &[IgnoreRegion],
) -> bool {
    if regions.is_empty() {
        return false;
    }
    if !wraps {
        for r in regions {
            if r.lo <= hi_1based && lo_1based <= r.hi {
                return true;
            }
        }
        false
    } else {
        // Wraps around origin: covers [lo_1based..=seq_len] and [1..=hi_1based].
        for r in regions {
            if (r.lo <= seq_len && lo_1based <= r.hi) || (r.lo <= hi_1based && 1 <= r.hi) {
                return true;
            }
        }
        false
    }
}
