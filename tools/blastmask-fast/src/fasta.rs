//! Fast contiguous-arena FASTA parser with bounded-memory streaming & transparent gzip support.

use crate::gzip::{self, GzipReader};
use crate::simd::{self, SimdLevel};
use std::fs::File;
use std::io::{self, Read};

/// Compact arena storing parsed FASTA headers and sequences contiguously.
/// Reusable across streaming batches to keep peak RSS bounded and heap churn near zero.
pub struct FastaArena {
    pub headers: Vec<u8>,
    pub hdr_offsets: Vec<(usize, usize)>,
    pub seqs: Vec<u8>,
    pub seq_offsets: Vec<u64>,
    pub seq_lens: Vec<u32>,
}

impl FastaArena {
    pub fn new() -> Self {
        Self {
            headers: Vec::new(),
            hdr_offsets: Vec::new(),
            seqs: Vec::new(),
            seq_offsets: Vec::new(),
            seq_lens: Vec::new(),
        }
    }

    pub fn with_capacity(bytes_est: usize) -> Self {
        let est_seqs = (bytes_est / 350).max(16);
        Self {
            headers: Vec::with_capacity(bytes_est / 8 + 64),
            hdr_offsets: Vec::with_capacity(est_seqs),
            seqs: Vec::with_capacity(bytes_est),
            seq_offsets: Vec::with_capacity(est_seqs),
            seq_lens: Vec::with_capacity(est_seqs),
        }
    }

    pub fn clear(&mut self) {
        self.headers.clear();
        self.hdr_offsets.clear();
        self.seqs.clear();
        self.seq_offsets.clear();
        self.seq_lens.clear();
    }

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

impl Default for FastaArena {
    fn default() -> Self {
        Self::new()
    }
}

struct PrefixReader<R: Read> {
    prefix: [u8; 2],
    prefix_pos: usize,
    prefix_len: usize,
    inner: R,
}

impl<R: Read> Read for PrefixReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.prefix_pos < self.prefix_len {
            let take = (self.prefix_len - self.prefix_pos).min(buf.len());
            buf[..take].copy_from_slice(&self.prefix[self.prefix_pos..self.prefix_pos + take]);
            self.prefix_pos += take;
            return Ok(take);
        }
        self.inner.read(buf)
    }
}

fn read_exact_or_eof<R: Read>(r: &mut R, dst: &mut [u8]) -> io::Result<usize> {
    let mut got = 0usize;
    while got < dst.len() {
        match r.read(&mut dst[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(got)
}

/// Open an input file or stdin (`"-"`) with transparent streaming gzip decompression.
pub fn open_input_reader(path: &str) -> io::Result<Box<dyn Read + Send>> {
    let mut base: Box<dyn Read + Send> = if path == "-" {
        Box::new(io::stdin())
    } else {
        // Safe open + fstat on the open descriptor (no TOCTOU exists check).
        let f = File::open(path)?;
        let _ = f.metadata()?;
        Box::new(f)
    };
    let mut magic = [0u8; 2];
    let n = read_exact_or_eof(&mut base, &mut magic)?;
    let prefixed = PrefixReader {
        prefix: magic,
        prefix_pos: 0,
        prefix_len: n,
        inner: base,
    };
    if n == 2 && gzip::is_gzip(&magic) {
        Ok(Box::new(GzipReader::new(prefixed)))
    } else {
        Ok(Box::new(prefixed))
    }
}

pub fn read_input_bytes(path: &str) -> io::Result<Vec<u8>> {
    let mut r = open_input_reader(path)?;
    let mut buf = Vec::with_capacity(1 << 20);
    r.read_to_end(&mut buf)?;
    Ok(buf)
}

/// Streams raw FASTA bytes split cleanly at record boundaries (`\n>`).
/// Guarantees every emitted chunk contains complete records and never splits a record.
pub struct FastaChunkReader<R: Read> {
    reader: R,
    carry: Vec<u8>,
    eof: bool,
    seen_record: bool,
}

impl<R: Read> FastaChunkReader<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            carry: Vec::with_capacity(256 * 1024),
            eof: false,
            seen_record: false,
        }
    }

    /// Fill `out` with the next complete-record raw FASTA chunk of approximately `target_bytes`.
    /// Returns `Ok(true)` if a non-empty chunk was produced, `Ok(false)` at EOF.
    pub fn next_chunk(&mut self, out: &mut Vec<u8>, target_bytes: usize) -> io::Result<bool> {
        out.clear();
        if !self.carry.is_empty() {
            out.extend_from_slice(&self.carry);
            self.carry.clear();
        }
        if self.eof {
            return Ok(!out.is_empty());
        }

        let target = target_bytes.max(64 * 1024);
        let mut scan_from = 0usize;

        loop {
            // If we have reached the target size, look for a record boundary `\n>` to split cleanly.
            if out.len() >= target {
                if !self.seen_record {
                    if let Some(first_rec) = find_first_header(out) {
                        if first_rec > 0 {
                            out.drain(..first_rec);
                        }
                        self.seen_record = true;
                        scan_from = 1;
                    } else {
                        // Still before first `>`, discard preamble except possible trailing `\n`.
                        let keep_nl = out.last() == Some(&b'\n');
                        out.clear();
                        if keep_nl {
                            out.push(b'\n');
                        }
                        scan_from = 0;
                    }
                }
                if self.seen_record && out.len() >= target {
                    // Prefer splitting at the last `\n>` in `out[1..]` to maximize batch fullness,
                    // or if none yet (single record > target_bytes), search forward from `scan_from`.
                    if let Some(split_pos) = rfind_record_boundary(out, scan_from.max(1)) {
                        self.carry.extend_from_slice(&out[split_pos..]);
                        out.truncate(split_pos);
                        return Ok(true);
                    }
                    // No `\n>` found in current buffer yet: keep scanning only new tail next iteration.
                    scan_from = out.len().saturating_sub(1);
                }
            }

            let old_len = out.len();
            let read_size = (target.saturating_sub(old_len)).clamp(64 * 1024, 512 * 1024);
            out.resize(old_len + read_size, 0);
            let n = loop {
                match self.reader.read(&mut out[old_len..old_len + read_size]) {
                    Ok(n) => break n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        out.truncate(old_len);
                        return Err(e);
                    }
                }
            };
            out.truncate(old_len + n);
            if n == 0 {
                self.eof = true;
                if !self.seen_record {
                    if let Some(first_rec) = find_first_header(out) {
                        if first_rec > 0 {
                            out.drain(..first_rec);
                        }
                        self.seen_record = true;
                    } else {
                        out.clear();
                    }
                }
                return Ok(!out.is_empty());
            }
        }
    }
}

/// Find the byte index of the first `>` that appears at start-of-file or immediately after `\n`.
fn find_first_header(data: &[u8]) -> Option<usize> {
    if data.is_empty() {
        return None;
    }
    if data[0] == b'>' {
        return Some(0);
    }
    let mut i = 0usize;
    while i + 1 < data.len() {
        if data[i] == b'\n' && data[i + 1] == b'>' {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

/// Find the last `>` at index `>= min_pos` that immediately follows `\n`.
/// Returns the byte index of `>` (so `data[..idx]` ends with `\n` and `data[idx..]` begins with `>`).
fn rfind_record_boundary(data: &[u8], min_pos: usize) -> Option<usize> {
    if data.len() <= min_pos {
        return None;
    }
    let mut i = data.len() - 1;
    while i >= min_pos {
        if data[i] == b'>' && data[i - 1] == b'\n' {
            return Some(i);
        }
        i -= 1;
    }
    None
}

/// Fast 8-byte SWAR check: returns `true` iff every byte in `line` is strictly `> b' '` (0x20).
#[inline(always)]
fn line_has_no_ws(line: &[u8]) -> bool {
    let mut i = 0usize;
    let n = line.len();
    const SUB: u64 = 0x2121_2121_2121_2121;
    const HI: u64 = 0x8080_8080_8080_8080;
    while i + 8 <= n {
        let w = u64::from_ne_bytes(unsafe { *(line.as_ptr().add(i) as *const [u8; 8]) });
        // Any byte <= 0x20 sets high bit in `(w - 0x21) & !w & 0x80`.
        // Non-ASCII bytes (>= 0x80) are > 0x20, so `!w & 0x80` is 0 for them — exact!
        if (w.wrapping_sub(SUB) & !w & HI) != 0 {
            return false;
        }
        i += 8;
    }
    while i < n {
        if unsafe { *line.get_unchecked(i) } <= b' ' {
            return false;
        }
        i += 1;
    }
    true
}

/// Count FASTA records in a complete-record chunk (lines starting with `>`).
pub fn count_records_in_chunk(data: &[u8], simd_level: SimdLevel) -> usize {
    let mut count = 0usize;
    let mut pos = 0usize;
    let n = data.len();
    while pos < n {
        let line_start = pos;
        let rel = simd::find_newline(&data[line_start..], simd_level);
        let line_end = line_start + rel;
        pos = if line_end < n { line_end + 1 } else { n };
        let mut end = line_end;
        if end > line_start && data[end - 1] == b'\r' {
            end -= 1;
        }
        if end > line_start && data[line_start] == b'>' {
            count += 1;
        }
    }
    count
}

/// Parse FASTA bytes into an existing `FastaArena`, reusing its backing allocations.
/// Fails closed if any sequence exceeds `u32::MAX` residues.
pub fn parse_fasta_into(
    data: &[u8],
    arena: &mut FastaArena,
    simd_level: SimdLevel,
) -> Result<(), String> {
    arena.clear();
    let n = data.len();
    if n == 0 {
        return Ok(());
    }
    let est_seqs = (n / 350).max(16);
    if arena.headers.capacity() < n / 8 + 64 {
        arena.headers.reserve(n / 8 + 64 - arena.headers.capacity());
    }
    if arena.seqs.capacity() < n {
        arena.seqs.reserve(n - arena.seqs.capacity());
    }
    if arena.hdr_offsets.capacity() < est_seqs {
        arena.hdr_offsets.reserve(est_seqs - arena.hdr_offsets.capacity());
    }
    if arena.seq_offsets.capacity() < est_seqs {
        arena.seq_offsets.reserve(est_seqs - arena.seq_offsets.capacity());
    }
    if arena.seq_lens.capacity() < est_seqs {
        arena.seq_lens.reserve(est_seqs - arena.seq_lens.capacity());
    }

    let mut pos = 0usize;
    let mut in_record = false;
    let mut cur_seq_start = 0usize;

    while pos < n {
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
                let slen = arena.seqs.len() - cur_seq_start;
                if slen > u32::MAX as usize {
                    return Err(format!(
                        "FASTA sequence length {slen} exceeds 32-bit coordinate limit"
                    ));
                }
                arena.seq_offsets.push(cur_seq_start as u64);
                arena.seq_lens.push(slen as u32);
            }
            let h_start = arena.headers.len();
            arena.headers.extend_from_slice(&line[1..]);
            let h_end = arena.headers.len();
            arena.hdr_offsets.push((h_start, h_end));
            cur_seq_start = arena.seqs.len();
            in_record = true;
        } else if in_record {
            if line_has_no_ws(line) {
                arena.seqs.extend_from_slice(line);
            } else {
                for &b in line {
                    if b > b' ' {
                        arena.seqs.push(b);
                    }
                }
            }
        }
    }

    if in_record {
        let slen = arena.seqs.len() - cur_seq_start;
        if slen > u32::MAX as usize {
            return Err(format!(
                "FASTA sequence length {slen} exceeds 32-bit coordinate limit"
            ));
        }
        arena.seq_offsets.push(cur_seq_start as u64);
        arena.seq_lens.push(slen as u32);
    }

    Ok(())
}

/// Parse FASTA bytes into a newly allocated contiguous `FastaArena`.
pub fn parse_fasta(data: &[u8]) -> FastaArena {
    let mut arena = FastaArena::with_capacity(data.len());
    parse_fasta_into(data, &mut arena, SimdLevel::detect())
        .expect("FASTA sequence exceeded u32::MAX residues");
    arena
}
