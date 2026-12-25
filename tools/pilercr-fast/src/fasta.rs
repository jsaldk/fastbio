//! Fast streaming multi-FASTA reader supporting plain and `.gz` files.
//! Encodes DNA bases into a single flat byte buffer:
//!   A/a -> 0, C/c -> 1, G/g -> 2, T/t/U/u -> 3
//!   Other IUPAC letters -> 0x80 | uppercase ASCII (always >= 0x80)
//!   Contig separator / tail padding -> 0xFF (never matches any base).

use crate::gzip::{decompress_gzip_streaming, is_gzip};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

pub struct ContigMeta {
    pub header: String,
    pub offset: usize,
    pub len: usize,
}

pub struct PackedFasta {
    pub contigs: Vec<ContigMeta>,
    /// Flat packed sequence buffer with inter-contig separator padding and end padding.
    pub seq: Vec<u8>,
    /// Logical length before final tail padding.
    pub logical_len: usize,
    /// Total nucleotide count across all contigs (excluding separators/padding).
    pub total_bases: usize,
}

const ENCODE_LUT: [u8; 256] = {
    let mut lut = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 256 {
        let c = i as u8;
        lut[i] = match c {
            b'A' | b'a' => 0,
            b'C' | b'c' => 1,
            b'G' | b'g' => 2,
            b'T' | b't' | b'U' | b'u' => 3,
            b' ' | b'\t' | b'\r' | b'\n' => 0xFE, // whitespace sentinel
            b'A'..=b'Z' => 0x80 | c,
            b'a'..=b'z' => 0x80 | (c - 32),
            _ => 0x80 | b'N',
        };
        i += 1;
    }
    lut
};

#[inline(always)]
pub fn decode_base(b: u8) -> u8 {
    match b {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        3 => b'T',
        0xFF => b'N',
        x => x & 0x7F,
    }
}

pub fn decode_slice(slice: &[u8]) -> String {
    let mut s = String::with_capacity(slice.len());
    for &b in slice {
        s.push(decode_base(b) as char);
    }
    s
}

struct FastaStreamParser {
    sep_pad: usize,
    contigs: Vec<ContigMeta>,
    seq: Vec<u8>,
    total_bases: usize,
    in_header: bool,
    at_line_start: bool,
    has_any_header: bool,
    cur_header_buf: Vec<u8>,
    cur_start: usize,
}

impl FastaStreamParser {
    fn new(est_bytes: usize, d_max: usize) -> Self {
        let sep_pad = d_max + 64;
        let tail_pad = d_max + 1280;
        Self {
            sep_pad,
            contigs: Vec::new(),
            seq: Vec::with_capacity(est_bytes + tail_pad),
            total_bases: 0,
            in_header: false,
            at_line_start: true,
            has_any_header: false,
            cur_header_buf: Vec::with_capacity(128),
            cur_start: 0,
        }
    }

    fn flush_contig(&mut self) {
        if self.has_any_header {
            let clen = self.seq.len() - self.cur_start;
            self.total_bases += clen;
            let hdr = String::from_utf8_lossy(&self.cur_header_buf)
                .trim()
                .to_string();
            self.contigs.push(ContigMeta {
                header: hdr,
                offset: self.cur_start,
                len: clen,
            });
            self.cur_header_buf.clear();
            self.seq.resize(self.seq.len() + self.sep_pad, 0xFF);
        }
    }

    #[inline]
    fn feed(&mut self, buf: &[u8]) -> Result<(), String> {
        let mut i = 0usize;
        let n = buf.len();
        while i < n {
            if self.in_header {
                let start = i;
                while i < n && buf[i] != b'\n' {
                    i += 1;
                }
                self.cur_header_buf.extend_from_slice(&buf[start..i]);
                if i < n {
                    i += 1; // skip '\n'
                    self.in_header = false;
                    self.at_line_start = true;
                    self.cur_start = self.seq.len();
                }
                continue;
            }

            if self.at_line_start {
                let c = buf[i];
                if c == b'\n' || c == b'\r' || c == b' ' || c == b'\t' {
                    i += 1;
                    continue;
                }
                if c == b'>' {
                    self.flush_contig();
                    self.has_any_header = true;
                    self.in_header = true;
                    self.at_line_start = false;
                    i += 1;
                    continue;
                }
                if !self.has_any_header {
                    return Err("FASTA input missing initial '>' header line".into());
                }
                self.at_line_start = false;
            }

            // Tight fast-path encoding for sequence bytes until '\n'
            let start = i;
            while i < n && buf[i] != b'\n' {
                i += 1;
            }
            let mut chunk = &buf[start..i];
            while let Some(&last) = chunk.last() {
                if last == b'\r' {
                    chunk = &chunk[..chunk.len() - 1];
                } else {
                    break;
                }
            }
            let old_len = self.seq.len();
            self.seq.reserve(chunk.len());
            unsafe {
                let dst = self.seq.as_mut_ptr().add(old_len);
                let mut w = 0usize;
                for &ch in chunk {
                    let code = *ENCODE_LUT.get_unchecked(ch as usize);
                    *dst.add(w) = code;
                    w += (code != 0xFE) as usize;
                }
                self.seq.set_len(old_len + w);
            }
            if i < n {
                i += 1; // skip '\n'
                self.at_line_start = true;
            }
        }
        Ok(())
    }

    fn finish(mut self, d_max: usize) -> PackedFasta {
        if self.has_any_header {
            let clen = self.seq.len() - self.cur_start;
            self.total_bases += clen;
            let hdr = String::from_utf8_lossy(&self.cur_header_buf)
                .trim()
                .to_string();
            self.contigs.push(ContigMeta {
                header: hdr,
                offset: self.cur_start,
                len: clen,
            });
        }
        let logical_len = self.seq.len();
        let tail_pad = d_max + 1280;
        self.seq.resize(logical_len + tail_pad, 0xFF);
        PackedFasta {
            contigs: self.contigs,
            seq: self.seq,
            logical_len,
            total_bases: self.total_bases,
        }
    }
}

pub fn load_fasta(path: &Path, d_max: usize) -> Result<PackedFasta, String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
    let file_size = meta.len() as usize;

    let mut file = File::open(path)
        .map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
    let mut magic = [0u8; 2];
    let n_magic = file
        .read(&mut magic)
        .map_err(|e| format!("cannot read '{}': {e}", path.display()))?;

    if n_magic == 2 && is_gzip(&magic) {
        let mut raw = Vec::with_capacity(file_size);
        raw.extend_from_slice(&magic);
        file.read_to_end(&mut raw)
            .map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
        let mut parser = FastaStreamParser::new(file_size.saturating_mul(3), d_max);
        decompress_gzip_streaming(&raw, |chunk| parser.feed(chunk))
            .map_err(|e| format!("failed to decompress gzip '{}': {e}", path.display()))?;
        return Ok(parser.finish(d_max));
    }

    // Stream plain FASTA directly into 2 MiB chunk buffer (zero BufReader double-copy)
    let mut parser = FastaStreamParser::new(file_size, d_max);
    if n_magic > 0 {
        parser.feed(&magic[..n_magic])?;
    }
    let mut chunk = vec![0u8; 2 * 1024 * 1024];
    loop {
        let n = file
            .read(&mut chunk)
            .map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
        if n == 0 {
            break;
        }
        parser.feed(&chunk[..n])?;
    }
    Ok(parser.finish(d_max))
}

pub fn parse_fasta_bytes(bytes: &[u8], d_max: usize) -> Result<PackedFasta, String> {
    let mut parser = FastaStreamParser::new(bytes.len(), d_max);
    parser.feed(bytes)?;
    Ok(parser.finish(d_max))
}
