//! High-throughput, zero-copy-fast-path FASTQ / FASTQ.GZ batch reader
//! with strict format validation (fail-closed on malformed records).

use crate::gzip::MaybeGzipReader;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

pub struct FastqBatch {
    pub hdr_data: Vec<u8>,
    pub hdr_off: Vec<u32>,
    pub hdr_len: Vec<u32>,
    pub seq_data: Vec<u8>,
    pub seq_off: Vec<u32>,
    pub seq_len: Vec<u32>,
    pub qual_data: Vec<u8>,
}

impl FastqBatch {
    pub fn with_capacity(max_reads: usize) -> Self {
        Self {
            hdr_data: Vec::with_capacity(max_reads * 48),
            hdr_off: Vec::with_capacity(max_reads),
            hdr_len: Vec::with_capacity(max_reads),
            seq_data: Vec::with_capacity(max_reads * 160),
            seq_off: Vec::with_capacity(max_reads),
            seq_len: Vec::with_capacity(max_reads),
            qual_data: Vec::with_capacity(max_reads * 160),
        }
    }

    pub fn clear(&mut self) {
        self.hdr_data.clear();
        self.hdr_off.clear();
        self.hdr_len.clear();
        self.seq_data.clear();
        self.seq_off.clear();
        self.seq_len.clear();
        self.qual_data.clear();
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.seq_len.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.seq_len.is_empty()
    }

    #[inline(always)]
    pub fn header(&self, i: usize) -> &[u8] {
        let o = self.hdr_off[i] as usize;
        let l = self.hdr_len[i] as usize;
        &self.hdr_data[o..o + l]
    }

    #[inline(always)]
    pub fn seq(&self, i: usize) -> &[u8] {
        let o = self.seq_off[i] as usize;
        let l = self.seq_len[i] as usize;
        &self.seq_data[o..o + l]
    }

    #[inline(always)]
    pub fn qual(&self, i: usize) -> &[u8] {
        let o = self.seq_off[i] as usize;
        let l = self.seq_len[i] as usize;
        &self.qual_data[o..o + l]
    }
}

pub struct FastqReader {
    reader: BufReader<MaybeGzipReader>,
    line_buf: Vec<u8>,
    record_idx: u64,
    path_label: String,
}

#[inline(always)]
fn trim_eol(mut slice: &[u8]) -> &[u8] {
    while let Some(&last) = slice.last() {
        if last == b'\n' || last == b'\r' {
            slice = &slice[..slice.len() - 1];
        } else {
            break;
        }
    }
    slice
}

#[inline(always)]
fn trim_cr(slice: &[u8]) -> &[u8] {
    if slice.last() == Some(&b'\r') {
        &slice[..slice.len() - 1]
    } else {
        slice
    }
}

impl FastqReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        let inner = MaybeGzipReader::open(path)?;
        Ok(Self {
            reader: BufReader::with_capacity(524_288, inner),
            line_buf: Vec::with_capacity(1024),
            record_idx: 0,
            path_label: path.display().to_string(),
        })
    }

    /// Zero-copy fast path: append the next line directly into `dst` if it fits in `fill_buf()`.
    /// Returns `Ok(None)` at EOF, otherwise `Ok(Some(trimmed_len))`.
    #[inline(always)]
    fn read_line_into(&mut self, dst: &mut Vec<u8>) -> io::Result<Option<usize>> {
        {
            let avail = self.reader.fill_buf()?;
            if avail.is_empty() {
                return Ok(None);
            }
            if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
                let line = trim_cr(&avail[..pos]);
                let len = line.len();
                dst.extend_from_slice(line);
                self.reader.consume(pos + 1);
                return Ok(Some(len));
            }
        }
        let start = dst.len();
        let n = self.reader.read_until(b'\n', dst)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = trim_eol(&dst[start..]).len();
        dst.truncate(start + trimmed);
        Ok(Some(trimmed))
    }

    /// Zero-copy fast path for peeking/skipping a line when we only need to inspect its first byte and length.
    #[inline(always)]
    fn read_line_temp(&mut self) -> io::Result<Option<(u8, usize)>> {
        {
            let avail = self.reader.fill_buf()?;
            if avail.is_empty() {
                return Ok(None);
            }
            if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
                let line = trim_cr(&avail[..pos]);
                let first = line.first().copied().unwrap_or(0);
                let len = line.len();
                self.reader.consume(pos + 1);
                return Ok(Some((first, len)));
            }
        }
        self.line_buf.clear();
        let n = self.reader.read_until(b'\n', &mut self.line_buf)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = trim_eol(&self.line_buf);
        Ok(Some((trimmed.first().copied().unwrap_or(0), trimmed.len())))
    }

    /// Fast zero-copy pass to count A/C/G/T/N bases and total records without copying headers/quals.
    pub fn count_bases_file(path: &Path, counts: &mut [u64; 5]) -> Result<u64, String> {
        let mut r = Self::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let mut n_rec = 0u64;
        loop {
            let (h0, hlen) = loop {
                match r
                    .read_line_temp()
                    .map_err(|e| format!("{}: I/O error: {e}", r.path_label))?
                {
                    None => return Ok(n_rec),
                    Some((_, 0)) => continue,
                    Some(v) => break v,
                }
            };
            if h0 != b'@' {
                return Err(format!(
                    "{}: malformed FASTQ at record {}: expected '@' header (len {hlen})",
                    r.path_label,
                    n_rec + 1
                ));
            }
            let slen = {
                let fast = {
                    let avail = r
                        .reader
                        .fill_buf()
                        .map_err(|e| format!("{}: I/O error: {e}", r.path_label))?;
                    if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
                        let line = trim_cr(&avail[..pos]);
                        let len = line.len();
                        if len > 0 {
                            crate::simd::count_bases_simd(line, counts);
                        }
                        Some((pos + 1, len))
                    } else {
                        None
                    }
                };
                if let Some((consume, len)) = fast {
                    r.reader.consume(consume);
                    if len == 0 {
                        return Err(format!(
                            "{}: malformed FASTQ at record {}: missing or empty sequence line",
                            r.path_label,
                            n_rec + 1
                        ));
                    }
                    len
                } else {
                    r.line_buf.clear();
                    let n = r
                        .reader
                        .read_until(b'\n', &mut r.line_buf)
                        .map_err(|e| format!("{}: I/O error: {e}", r.path_label))?;
                    if n == 0 {
                        return Err(format!(
                            "{}: malformed FASTQ at record {}: missing or empty sequence line",
                            r.path_label,
                            n_rec + 1
                        ));
                    }
                    let line = trim_eol(&r.line_buf);
                    if line.is_empty() {
                        return Err(format!(
                            "{}: malformed FASTQ at record {}: missing or empty sequence line",
                            r.path_label,
                            n_rec + 1
                        ));
                    }
                    crate::simd::count_bases_simd(line, counts);
                    line.len()
                }
            };

            let (p0, plen) = match r
                .read_line_temp()
                .map_err(|e| format!("{}: I/O error: {e}", r.path_label))?
            {
                Some((b, n)) if n > 0 => (b, n),
                _ => {
                    return Err(format!(
                        "{}: malformed FASTQ at record {}: truncated before '+' line",
                        r.path_label,
                        n_rec + 1
                    ))
                }
            };
            if p0 != b'+' {
                return Err(format!(
                    "{}: malformed FASTQ at record {}: expected '+' separator (len {plen})",
                    r.path_label,
                    n_rec + 1
                ));
            }
            let qlen = match r
                .read_line_temp()
                .map_err(|e| format!("{}: I/O error: {e}", r.path_label))?
            {
                Some((_, n)) => n,
                None => {
                    return Err(format!(
                        "{}: malformed FASTQ at record {}: truncated before quality line",
                        r.path_label,
                        n_rec + 1
                    ))
                }
            };
            if qlen != slen {
                return Err(format!(
                    "{}: malformed FASTQ at record {}: sequence length ({slen}) != quality length ({qlen})",
                    r.path_label,
                    n_rec + 1
                ));
            }
            n_rec += 1;
        }
    }

    /// Read up to `max_reads` FASTQ records into `batch`. Returns number of reads read.
    pub fn read_batch(&mut self, batch: &mut FastqBatch, max_reads: usize) -> Result<usize, String> {
        batch.clear();
        while batch.len() < max_reads {
            // Line 1: header (skip any trailing empty lines at EOF)
            let hdr_off = batch.hdr_data.len();
            let hlen = loop {
                match self
                    .read_line_into(&mut batch.hdr_data)
                    .map_err(|e| format!("{}: I/O error: {e}", self.path_label))?
                {
                    None => return Ok(batch.len()),
                    Some(0) => continue,
                    Some(n) => break n,
                }
            };
            if batch.hdr_data[hdr_off] != b'@' {
                let b = batch.hdr_data[hdr_off];
                batch.hdr_data.truncate(hdr_off);
                return Err(format!(
                    "{}: malformed FASTQ at record {}: expected '@' header, got byte 0x{:02x}",
                    self.path_label,
                    self.record_idx + 1,
                    b
                ));
            }
            batch.hdr_off.push(hdr_off as u32);
            batch.hdr_len.push(hlen as u32);

            // Line 2: sequence
            let seq_off = batch.seq_data.len();
            let slen = match self
                .read_line_into(&mut batch.seq_data)
                .map_err(|e| format!("{}: I/O error: {e}", self.path_label))?
            {
                Some(n) if n > 0 => n,
                _ => {
                    return Err(format!(
                        "{}: malformed FASTQ at record {}: missing or empty sequence line",
                        self.path_label,
                        self.record_idx + 1
                    ))
                }
            };
            batch.seq_off.push(seq_off as u32);
            batch.seq_len.push(slen as u32);

            // Line 3: '+' separator
            let (p0, plen) = match self
                .read_line_temp()
                .map_err(|e| format!("{}: I/O error: {e}", self.path_label))?
            {
                Some((b, n)) if n > 0 => (b, n),
                _ => {
                    return Err(format!(
                        "{}: malformed FASTQ at record {}: truncated before '+' line",
                        self.path_label,
                        self.record_idx + 1
                    ))
                }
            };
            if p0 != b'+' {
                return Err(format!(
                    "{}: malformed FASTQ at record {}: expected '+' separator (len {plen})",
                    self.path_label,
                    self.record_idx + 1
                ));
            }

            // Line 4: quality
            let qlen = match self
                .read_line_into(&mut batch.qual_data)
                .map_err(|e| format!("{}: I/O error: {e}", self.path_label))?
            {
                Some(n) => n,
                None => {
                    return Err(format!(
                        "{}: malformed FASTQ at record {}: truncated before quality line",
                        self.path_label,
                        self.record_idx + 1
                    ))
                }
            };
            if qlen != slen {
                return Err(format!(
                    "{}: malformed FASTQ at record {}: sequence length ({slen}) != quality length ({qlen})",
                    self.path_label,
                    self.record_idx + 1
                ));
            }
            self.record_idx += 1;
        }
        Ok(batch.len())
    }
}
