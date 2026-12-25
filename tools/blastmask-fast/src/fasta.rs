//! Fast contiguous-arena FASTA parser with optional transparent gzip support.

use crate::gzip;
use crate::simd::{self, SimdLevel};
use std::fs::File;
use std::io::{self, Read};

/// Compact arena storing all parsed FASTA headers and sequences contiguously.
/// Minimizes heap allocations (only 3 buffers total, even for 575,000+ SwissProt entries)
/// and makes GPU H2D batch upload zero-copy!
pub struct FastaArena {
    pub headers: Vec<u8>,
    pub hdr_offsets: Vec<(usize, usize)>,
    pub seqs: Vec<u8>,
    pub seq_offsets: Vec<u64>,
    pub seq_lens: Vec<u32>,
}

impl FastaArena {
    pub fn len(&self) -> usize {
        self.seq_lens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seq_lens.is_empty()
    }

    #[inline]
    pub fn header(&self, idx: usize) -> &[u8] {
        let (s, e) = self.hdr_offsets[idx];
        &self.headers[s..e]
    }

    #[inline]
    pub fn seq(&self, idx: usize) -> &[u8] {
        let s = self.seq_offsets[idx] as usize;
        let l = self.seq_lens[idx] as usize;
        &self.seqs[s..s + l]
    }

    pub fn total_residues(&self) -> usize {
        self.seqs.len()
    }
}

pub fn read_input_bytes(path: &str) -> io::Result<Vec<u8>> {
    let raw = if path == "-" {
        let mut buf = Vec::with_capacity(1 << 20);
        io::stdin().read_to_end(&mut buf)?;
        buf
    } else {
        let mut f = File::open(path)?;
        let meta_len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
        let mut buf = Vec::with_capacity(meta_len);
        f.read_to_end(&mut buf)?;
        buf
    };
    if gzip::is_gzip(&raw) {
        gzip::decompress_gzip(&raw)
    } else {
        Ok(raw)
    }
}

/// Parse FASTA bytes into a contiguous `FastaArena`.
/// Preserves exact header bytes (after `>`, stripping trailing `\r`/`\n`)
/// and strips whitespace/newlines inside sequence lines.
pub fn parse_fasta(data: &[u8]) -> FastaArena {
    let est_seqs = (data.len() / 350).max(16);
    let mut headers = Vec::with_capacity(data.len() / 8 + 64);
    let mut hdr_offsets = Vec::with_capacity(est_seqs);
    let mut seqs = Vec::with_capacity(data.len());
    let mut seq_offsets = Vec::with_capacity(est_seqs);
    let mut seq_lens = Vec::with_capacity(est_seqs);

    let simd_level = SimdLevel::detect();
    let mut pos = 0usize;
    let n = data.len();
    let mut in_record = false;
    let mut cur_seq_start = 0usize;

    while pos < n {
        // SIMD AVX-512/AVX2 newline scan
        let line_start = pos;
        let rel = simd::find_newline(&data[line_start..], simd_level);
        let line_end = line_start + rel;
        pos = if line_end < n { line_end + 1 } else { n };

        let mut end = line_end;
        if end > line_start && data[end - 1] == b'\r' {
            end -= 1;
        }
        let line = &data[line_start..end];
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if in_record {
                seq_offsets.push(cur_seq_start as u64);
                seq_lens.push((seqs.len() - cur_seq_start) as u32);
            }
            let h_start = headers.len();
            headers.extend_from_slice(&line[1..]);
            let h_end = headers.len();
            hdr_offsets.push((h_start, h_end));
            cur_seq_start = seqs.len();
            in_record = true;
        } else if in_record {
            // Fast path: most FASTA lines contain no internal spaces/tabs
            let mut has_ws = false;
            for &b in line {
                if b <= b' ' {
                    has_ws = true;
                    break;
                }
            }
            if !has_ws {
                seqs.extend_from_slice(line);
            } else {
                for &b in line {
                    if b > b' ' {
                        seqs.push(b);
                    }
                }
            }
        }
    }

    if in_record {
        seq_offsets.push(cur_seq_start as u64);
        seq_lens.push((seqs.len() - cur_seq_start) as u32);
    }

    FastaArena {
        headers,
        hdr_offsets,
        seqs,
        seq_offsets,
        seq_lens,
    }
}
