//! Zero-copy flat-arena FASTA/FASTQ (.gz supported) reader and DNA 2-bit encoding utilities.

use crate::inflate::{gunzip, is_gzip};
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Lookup table mapping ASCII byte -> 2-bit DNA code (A=0, C=1, G=2, T=3, N/other=4).
pub const NT4_TABLE: [u8; 256] = {
    let mut t = [4u8; 256];
    t[b'A' as usize] = 0;
    t[b'a' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'c' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'g' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b't' as usize] = 3;
    t[b'U' as usize] = 3;
    t[b'u' as usize] = 3;
    t
};

pub const CODE_TO_ASCII: [u8; 5] = [b'A', b'C', b'G', b'T', b'N'];

pub const COMP_ASCII: [u8; 256] = {
    let mut t = [b'N'; 256];
    t[b'A' as usize] = b'T';
    t[b'a' as usize] = b'T';
    t[b'C' as usize] = b'G';
    t[b'c' as usize] = b'G';
    t[b'G' as usize] = b'C';
    t[b'g' as usize] = b'C';
    t[b'T' as usize] = b'A';
    t[b't' as usize] = b'A';
    t[b'U' as usize] = b'A';
    t[b'u' as usize] = b'A';
    t
};

#[inline]
pub fn encode_seq_nt4(ascii: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(ascii.len());
    let tbl = &NT4_TABLE;
    for &b in ascii {
        out.push(tbl[b as usize]);
    }
}

#[inline]
pub fn revcomp_nt4(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &c in seq.iter().rev() {
        out.push(if c < 4 { 3 - c } else { 4 });
    }
    out
}

#[inline]
pub fn revcomp_ascii_into(seq: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(seq.len());
    let tbl = &COMP_ASCII;
    for &b in seq.iter().rev() {
        out.push(tbl[b as usize]);
    }
}

#[inline]
pub fn revcomp_ascii(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    revcomp_ascii_into(seq, &mut out);
    out
}

#[derive(Clone, Debug)]
pub struct SeqRecord {
    pub name: String,
    pub seq: Vec<u8>,
    pub qual: Option<Vec<u8>>,
}

/// Compact 32-byte zero-copy span referencing `FastxStore` buffers (zero per-read heap allocs!).
#[derive(Clone, Copy, Debug)]
pub struct RecSpan {
    pub name_off: u64,
    pub name_len: u32,
    pub seq_off: u64,
    pub seq_len: u32,
    pub qual_off: u64,
    pub qual_len: u32, // 0 if FASTA (no qual)
}

/// Flat-arena FASTA/FASTQ store: 1–2 contiguous allocations total regardless of read count!
pub struct FastxStore {
    pub raw: Vec<u8>,
    /// Compacted sequence buffer for multi-line FASTA (empty for single-line FASTQ where raw is used directly!)
    pub fasta_seq_buf: Vec<u8>,
    pub is_fasta: bool,
    pub spans: Vec<RecSpan>,
}

impl FastxStore {
    #[inline]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    #[inline]
    pub fn name_bytes(&self, i: usize) -> &[u8] {
        let s = self.spans[i];
        let o = s.name_off as usize;
        &self.raw[o..o + s.name_len as usize]
    }

    #[inline]
    pub fn name(&self, i: usize) -> &str {
        std::str::from_utf8(self.name_bytes(i)).unwrap_or("")
    }

    #[inline]
    pub fn seq(&self, i: usize) -> &[u8] {
        let s = self.spans[i];
        let o = s.seq_off as usize;
        if self.is_fasta {
            &self.fasta_seq_buf[o..o + s.seq_len as usize]
        } else {
            &self.raw[o..o + s.seq_len as usize]
        }
    }

    #[inline]
    pub fn qual(&self, i: usize) -> Option<&[u8]> {
        let s = self.spans[i];
        if s.qual_len == 0 {
            None
        } else {
            let o = s.qual_off as usize;
            Some(&self.raw[o..o + s.qual_len as usize])
        }
    }
}

pub fn read_file_maybe_gz(path: &Path) -> Result<Vec<u8>, String> {
    let raw = if path.to_str() == Some("-") {
        let mut buf = Vec::new();
        std::io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        buf
    } else {
        let mut f =
            File::open(path).map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
        let meta_len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
        let mut buf = Vec::with_capacity(meta_len);
        f.read_to_end(&mut buf)
            .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
        buf
    };
    if is_gzip(&raw) {
        gunzip(&raw).map_err(|e| format!("failed to decompress '{}': {e}", path.display()))
    } else {
        Ok(raw)
    }
}

/// Fast zero-copy parser for FASTA / FASTQ into a flat arena.
pub fn parse_fastx_store(data: Vec<u8>, source_label: &str) -> Result<FastxStore, String> {
    let mut pos = 0usize;
    let n = data.len();
    while pos < n && matches!(data[pos], b' ' | b'\t' | b'\r' | b'\n') {
        pos += 1;
    }
    if pos >= n {
        return Ok(FastxStore {
            raw: data,
            fasta_seq_buf: Vec::new(),
            is_fasta: false,
            spans: Vec::new(),
        });
    }
    match data[pos] {
        b'>' => parse_fasta_store(data, pos, source_label),
        b'@' => parse_fastq_store(data, pos, source_label),
        c => Err(format!(
            "malformed FASTA/FASTQ input '{}' (unexpected leading byte 0x{:02x})",
            source_label, c
        )),
    }
}

#[inline]
fn find_byte(haystack: &[u8], start: usize, needle: u8) -> usize {
    let n = haystack.len();
    let mut p = start;
    let rep = (needle as u64).wrapping_mul(0x0101_0101_0101_0101u64);
    const LO: u64 = 0x0101_0101_0101_0101u64;
    const HI: u64 = 0x8080_8080_8080_8080u64;
    let ptr = haystack.as_ptr();
    while p + 8 <= n {
        let w = unsafe { (ptr.add(p) as *const u64).read_unaligned() };
        let x = w ^ rep;
        let has_zero = (x.wrapping_sub(LO)) & !x & HI;
        if has_zero != 0 {
            return p + (has_zero.trailing_zeros() as usize >> 3);
        }
        p += 8;
    }
    while p < n {
        if unsafe { *ptr.add(p) } == needle {
            return p;
        }
        p += 1;
    }
    n
}

fn parse_fasta_store(data: Vec<u8>, mut pos: usize, source_label: &str) -> Result<FastxStore, String> {
    let n = data.len();
    let mut fasta_seq_buf = Vec::with_capacity(n);
    let mut spans = Vec::new();

    while pos < n {
        if data[pos] != b'>' {
            return Err(format!(
                "malformed FASTA record in '{}' at byte {}",
                source_label, pos
            ));
        }
        pos += 1;
        let line_start = pos;
        pos = find_byte(&data, pos, b'\n');
        let mut line_end = pos;
        if line_end > line_start && data[line_end - 1] == b'\r' {
            line_end -= 1;
        }
        let mut name_end = line_start;
        while name_end < line_end && data[name_end] != b' ' && data[name_end] != b'\t' {
            name_end += 1;
        }
        if name_end == line_start {
            return Err(format!("empty FASTA sequence name in '{}'", source_label));
        }
        if pos < n {
            pos += 1;
        }

        let seq_off = fasta_seq_buf.len() as u64;
        while pos < n && data[pos] != b'>' {
            let s_start = pos;
            pos = find_byte(&data, pos, b'\n');
            let mut s_end = pos;
            if s_end > s_start && data[s_end - 1] == b'\r' {
                s_end -= 1;
            }
            let slice = &data[s_start..s_end];
            if slice.iter().all(|&b| b > b' ') {
                fasta_seq_buf.extend_from_slice(slice);
            } else {
                for &b in slice {
                    if b > b' ' {
                        fasta_seq_buf.push(b);
                    }
                }
            }
            if pos < n {
                pos += 1;
            }
        }
        let seq_len = (fasta_seq_buf.len() as u64 - seq_off) as u32;
        spans.push(RecSpan {
            name_off: line_start as u64,
            name_len: (name_end - line_start) as u32,
            seq_off,
            seq_len,
            qual_off: 0,
            qual_len: 0,
        });
    }

    Ok(FastxStore {
        raw: data,
        fasta_seq_buf,
        is_fasta: true,
        spans,
    })
}

fn parse_fastq_store(data: Vec<u8>, mut pos: usize, source_label: &str) -> Result<FastxStore, String> {
    let n = data.len();
    let mut spans = Vec::with_capacity((n / 300).max(16));

    while pos < n {
        while pos < n && (data[pos] == b'\r' || data[pos] == b'\n') {
            pos += 1;
        }
        if pos >= n {
            break;
        }
        if data[pos] != b'@' {
            return Err(format!(
                "malformed FASTQ record in '{}' at byte {}",
                source_label, pos
            ));
        }
        pos += 1;
        let h_start = pos;
        pos = find_byte(&data, pos, b'\n');
        let mut h_end = pos;
        if h_end > h_start && data[h_end - 1] == b'\r' {
            h_end -= 1;
        }
        let mut name_end = h_start;
        while name_end < h_end && data[name_end] != b' ' && data[name_end] != b'\t' {
            name_end += 1;
        }
        if pos < n {
            pos += 1;
        }

        let s_start = pos;
        pos = find_byte(&data, pos, b'\n');
        let mut s_end = pos;
        if s_end > s_start && data[s_end - 1] == b'\r' {
            s_end -= 1;
        }
        let seq_len = s_end - s_start;
        if pos < n {
            pos += 1;
        }

        if pos >= n || data[pos] != b'+' {
            let name = String::from_utf8_lossy(&data[h_start..name_end]);
            return Err(format!(
                "malformed FASTQ '+' line in '{}' for read '{}'",
                source_label, name
            ));
        }
        pos = find_byte(&data, pos, b'\n');
        if pos < n {
            pos += 1;
        }

        let q_start = pos;
        pos = find_byte(&data, pos, b'\n');
        let mut q_end = pos;
        if q_end > q_start && data[q_end - 1] == b'\r' {
            q_end -= 1;
        }
        let qual_len = q_end - q_start;
        if qual_len != seq_len {
            let name = String::from_utf8_lossy(&data[h_start..name_end]);
            return Err(format!(
                "FASTQ seq/qual length mismatch in '{}' for read '{}' ({} vs {})",
                source_label, name, seq_len, qual_len
            ));
        }
        if pos < n {
            pos += 1;
        }

        spans.push(RecSpan {
            name_off: h_start as u64,
            name_len: (name_end - h_start) as u32,
            seq_off: s_start as u64,
            seq_len: seq_len as u32,
            qual_off: q_start as u64,
            qual_len: qual_len as u32,
        });
    }

    Ok(FastxStore {
        raw: data,
        fasta_seq_buf: Vec::new(),
        is_fasta: false,
        spans,
    })
}

pub fn read_fastx_store(path: &Path) -> Result<FastxStore, String> {
    let data = read_file_maybe_gz(path)?;
    parse_fastx_store(data, &path.display().to_string())
}

/// Convenience wrapper for unit tests.
pub fn store_from_records(records: &[SeqRecord]) -> FastxStore {
    let mut raw = Vec::new();
    let mut fasta_seq_buf = Vec::new();
    let mut spans = Vec::with_capacity(records.len());
    for r in records {
        let name_off = raw.len() as u64;
        raw.extend_from_slice(r.name.as_bytes());
        let seq_off = fasta_seq_buf.len() as u64;
        fasta_seq_buf.extend_from_slice(&r.seq);
        let (qual_off, qual_len) = if let Some(ref q) = r.qual {
            let qo = raw.len() as u64;
            raw.extend_from_slice(q);
            (qo, q.len() as u32)
        } else {
            (0, 0)
        };
        spans.push(RecSpan {
            name_off,
            name_len: r.name.len() as u32,
            seq_off,
            seq_len: r.seq.len() as u32,
            qual_off,
            qual_len,
        });
    }
    FastxStore {
        raw,
        fasta_seq_buf,
        is_fasta: true,
        spans,
    }
}
